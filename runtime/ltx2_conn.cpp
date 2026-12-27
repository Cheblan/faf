// The LTX-2.5 text connector forward. See runtime/ltx2_conn.hpp for the semantics; this file mirrors
// diffusers 0.44.0.dev0 condition_embedder_ltx2.py (LTX2TextConnectors, per_modality_projections) +
// transformer_ltx2.py (LTX2ConnectorTransformer1d / LTX2TransformerBlock1d / LTX2Attention /
// LTX2RotaryPosEmbed1d) op-for-op at BF16 (FP32 math inside each kernel, one rounding at each store).
//
// Per forward (batch 1):
//   per_token_rmsnorm (strided over the 3840 dim of the packed [seq, 3840, 49] view, masked rows
//   zeroed) -> per-modality scalar rescale -> biased Linear proj -> learnable-register tail
//   replacement (valid tokens stable-argsort to the front, tail <- registers tiled by position) ->
//   8 blocks (affine-free RMSNorm -> gated attention [full-dim QK-RMSNorm + split rope + per-head
//   2*sigmoid gate] -> residual; affine-free RMSNorm -> FF [Linear -> gelu_tanh -> Linear] ->
//   residual) -> affine-free norm_out. The register path overwrites the attention mask with all
//   zeros, so the blocks run full (unmasked) attention and the returned binary mask is all ones.
//
// The video attention (hd=128) uses the DiT's parity-verified pixtral split kernel; the audio
// attention (hd=64) uses ltx2_attn_scalar - the same pairing runtime/ltx2_gen.cpp uses.

#include "runtime/ltx2_conn.hpp"

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/ltx2_dit.hpp"
#include "kernels/norm.hpp"
#include "kernels/vision.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>

namespace strix {

namespace {

int64_t meta_i64(const std::map<std::string, std::string> &m, const std::string &k, int64_t def) {
    auto it = m.find(k);
    return it == m.end() ? def : std::stoll(it->second);
}

double meta_f64(const std::map<std::string, std::string> &m, const std::string &k, double def) {
    auto it = m.find(k);
    return it == m.end() ? def : std::stod(it->second);
}

std::string meta_str(const std::map<std::string, std::string> &m, const std::string &k, const std::string &def) {
    auto it = m.find(k);
    return it == m.end() ? def : it->second;
}

}  // namespace

// ---------------------------------------------------------------- arena

void Ltx2Conn::arena_reset(size_t need) {
    need = need + need / 2 + (1u << 20);
    if (!arena_ || arena_->size() < need) {
        size_t cap = std::max(need, arena_ ? arena_->size() * 2 : (size_t)1 << 22);
        arena_ = std::make_unique<DeviceBuffer<uint8_t>>(cap, "ltx2 conn scratch");
    }
    arena_off_ = 0;
}

void *Ltx2Conn::sb(size_t bytes) {
    arena_off_ = (arena_off_ + 255) & ~(size_t)255;
    STRIX_CHECK(arena_off_ + bytes <= arena_->size(), "Ltx2Conn: scratch overflow (want ", bytes, " B, cap ",
                arena_->size(), " B)");
    void *p = arena_->get() + arena_off_;
    arena_off_ += bytes;
    return p;
}

// ---------------------------------------------------------------- loader

const uint16_t *Ltx2Conn::tensor(const std::string &name, std::vector<int64_t> shape) const {
    return w_->bf16(name, std::move(shape));
}

float *Ltx2Conn::upload_norm(const std::string &name, int64_t n) {
    const uint16_t *bits = tensor(name, {n});
    std::vector<float> f((size_t)n);
    for (int64_t i = 0; i < n; ++i) f[(size_t)i] = bf16_bits_to_f32(bits[i]);
    norm_bufs_.push_back(DeviceBuffer<float>::from_host(f, name));
    return norm_bufs_.back().get();
}

Ltx2Conn::Ltx2Conn(const std::string &faf, kernels::Act act) : act_(act) {
    const char *fn = "Ltx2Conn::Ltx2Conn";
    w_ = std::make_unique<FafDevice>(faf, 8);
    const FafFile &f = w_->file();
    const auto &meta = f.meta();

    STRIX_CHECK(meta_str(meta, "conn.per_modality_projections", "") == "true", fn,
                ": per_modality_projections must be true (LTX-2.3+ path)");
    STRIX_CHECK(meta_str(meta, "conn.rope_type", "") == "split", fn, ": rope_type must be split");
    STRIX_CHECK(meta_str(meta, "conn.proj_bias", "") == "true", fn, ": proj_bias must be true");

    d_.caption_channels = meta_i64(meta, "conn.caption_channels", 0);
    d_.proj_factor = meta_i64(meta, "conn.text_proj_in_factor", 0);
    d_.vdim = meta_i64(meta, "conn.video_hidden_dim", 0);
    d_.adim = meta_i64(meta, "conn.audio_hidden_dim", 0);
    d_.vheads = meta_i64(meta, "conn.video_connector_num_attention_heads", 0);
    d_.vhd = meta_i64(meta, "conn.video_connector_attention_head_dim", 0);
    d_.aheads = meta_i64(meta, "conn.audio_connector_num_attention_heads", 0);
    d_.ahd = meta_i64(meta, "conn.audio_connector_attention_head_dim", 0);
    d_.layers = meta_i64(meta, "conn.video_connector_num_layers", 0);
    d_.registers = meta_i64(meta, "conn.video_connector_num_learnable_registers", 0);
    d_.theta = meta_f64(meta, "conn.rope_theta", 10000.0);
    d_.base_seq_len = meta_i64(meta, "conn.connector_rope_base_seq_len", 4096);
    d_.eps = (float)meta_f64(meta, "conn.rms_norm_eps", 1e-6);
    STRIX_CHECK(d_.caption_channels > 0 && d_.proj_factor > 0, fn, ": caption_channels/proj_factor missing");
    d_.packed = d_.caption_channels * d_.proj_factor;
    STRIX_CHECK(d_.vdim == d_.vheads * d_.vhd, fn, ": vdim != vheads*vhd");
    STRIX_CHECK(d_.adim == d_.aheads * d_.ahd, fn, ": adim != aheads*ahd");
    STRIX_CHECK(meta_i64(meta, "conn.audio_connector_num_layers", d_.layers) == d_.layers, fn,
                ": video/audio connector layer counts differ");
    STRIX_CHECK(meta_i64(meta, "conn.audio_connector_num_learnable_registers", d_.registers) == d_.registers, fn,
                ": video/audio register counts differ");
    d_.video_scale = std::sqrt((double)d_.vdim / (double)d_.caption_channels);
    d_.audio_scale = std::sqrt((double)d_.adim / (double)d_.caption_channels);

    // affine-free norms: a shared zero gain (max of the two dims)
    {
        const int64_t n = std::max(d_.vdim, d_.adim);
        std::vector<float> z((size_t)n, 0.0f);
        zero_buf_ = DeviceBuffer<float>::from_host(z, "ltx2 conn zero");
        zero_ = zero_buf_.get();
    }

    vproj_w_ = tensor("video_text_proj_in.weight", {d_.vdim, d_.packed});
    vproj_b_ = tensor("video_text_proj_in.bias", {d_.vdim});
    aproj_w_ = tensor("audio_text_proj_in.weight", {d_.adim, d_.packed});
    aproj_b_ = tensor("audio_text_proj_in.bias", {d_.adim});
    vreg_ = tensor("video_connector.learnable_registers", {d_.registers, d_.vdim});
    areg_ = tensor("audio_connector.learnable_registers", {d_.registers, d_.adim});

    auto load_blocks = [&](const std::string &prefix, int64_t dim, int64_t heads, std::vector<BlockW> &out) {
        out.resize((size_t)d_.layers);
        const int64_t ff = 4 * dim;
        for (int64_t i = 0; i < d_.layers; ++i) {
            const std::string P = prefix + ".transformer_blocks." + std::to_string(i) + ".attn1.";
            BlockW &b = out[(size_t)i];
            b.q = tensor(P + "to_q.weight", {dim, dim});
            b.qb = tensor(P + "to_q.bias", {dim});
            b.k = tensor(P + "to_k.weight", {dim, dim});
            b.kb = tensor(P + "to_k.bias", {dim});
            b.v = tensor(P + "to_v.weight", {dim, dim});
            b.vb = tensor(P + "to_v.bias", {dim});
            b.nq = upload_norm(P + "norm_q.weight", dim);
            b.nk = upload_norm(P + "norm_k.weight", dim);
            b.gate = tensor(P + "to_gate_logits.weight", {heads, dim});
            b.gateb = tensor(P + "to_gate_logits.bias", {heads});
            b.out = tensor(P + "to_out.0.weight", {dim, dim});
            b.outb = tensor(P + "to_out.0.bias", {dim});
            const std::string F = prefix + ".transformer_blocks." + std::to_string(i) + ".ff.";
            b.ff1 = tensor(F + "net.0.proj.weight", {ff, dim});
            b.ff1b = tensor(F + "net.0.proj.bias", {ff});
            b.ff2 = tensor(F + "net.2.weight", {dim, ff});
            b.ff2b = tensor(F + "net.2.bias", {dim});
        }
    };
    load_blocks("video_connector", d_.vdim, d_.vheads, vblocks_);
    load_blocks("audio_connector", d_.adim, d_.aheads, ablocks_);
}

// ---------------------------------------------------------------- rope

void Ltx2Conn::build_rope(int64_t seq, int64_t dim, int64_t heads, int64_t hd, std::vector<float> &cos,
                          std::vector<float> &sin) const {
    // LTX2RotaryPosEmbed1d (rope_type "split"): freqs_vec[i] = theta^(i/(dim/2-1)) * pi/2 (float64
    // -> float32); angle[s, i] = (2*s/base_seq_len - 1) * freqs_vec[i] (float32); head h takes the
    // contiguous slice [h*per, (h+1)*per) (per = hd/2). Stored [seq, heads, hd/2] FP32.
    const int64_t half = dim / 2;
    const int64_t per = hd / 2;
    STRIX_CHECK(half == heads * per, "Ltx2Conn::build_rope: dim/2 ", half, " != heads*per ", heads * per);
    std::vector<float> freqs_vec((size_t)half);
    for (int64_t i = 0; i < half; ++i)
        freqs_vec[(size_t)i] = (float)(std::pow(d_.theta, (double)i / (double)(half - 1)) * (M_PI / 2.0));
    cos.assign((size_t)seq * heads * per, 0.0f);
    sin.assign((size_t)seq * heads * per, 0.0f);
    for (int64_t s = 0; s < seq; ++s) {
        const float grid = (float)s / (float)d_.base_seq_len;
        const float m = grid * 2.0f - 1.0f;
        for (int64_t h = 0; h < heads; ++h) {
            for (int64_t j = 0; j < per; ++j) {
                const float angle = m * freqs_vec[(size_t)(h * per + j)];
                const size_t off = ((size_t)s * heads + h) * per + j;
                cos[off] = std::cosf(angle);
                sin[off] = std::sinf(angle);
            }
        }
    }
}

// ---------------------------------------------------------------- forward

void Ltx2Conn::forward(const Ltx2ConnInput &in) {
    const char *fn = "Ltx2Conn::forward";
    hipStream_t stream = in.stream;
    STRIX_CHECK(stream != nullptr, fn, ": null stream");
    const int64_t seq = in.seq;
    STRIX_CHECK(seq >= 1, fn, ": seq=", seq);
    STRIX_CHECK(in.pe && in.vt_out && in.at_out, fn, ": null input/output pointer");
    const int64_t PACKED = d_.packed, V = d_.vdim, A = d_.adim;
    STRIX_CHECK(seq % d_.registers == 0, fn, ": seq=", seq, " not divisible by registers=", d_.registers);

    // ---- host-side mask handling: upload the mask + build the register-gather order
    std::vector<int32_t> order((size_t)seq);
    std::iota(order.begin(), order.end(), 0);
    int64_t n_valid = 0;
    if (in.mask != nullptr) {
        for (int64_t s = 0; s < seq; ++s)
            if (in.mask[s] != 0.0f) ++n_valid;
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            return (1.0f - in.mask[a]) < (1.0f - in.mask[b]);  // valid (key 0) first, stable
        });
    } else {
        n_valid = seq;  // all valid
    }
    STRIX_CHECK(n_valid <= seq, fn, ": n_valid=", n_valid, " > seq=", seq);

    // ---- arena sizing
    size_t need = 0;
    const auto addb = [&](int64_t elems) { need += (size_t)elems * 2 + 512; };
    const auto addf = [&](size_t n) { need += n * 4 + 512; };
    addb(seq * PACKED);  // normed
    addb(seq * PACKED);  // scaled (video then audio, reused)
    addb(seq * V);       // vte
    addb(seq * A);       // ate
    addb(seq * V);       // vhid
    addb(seq * A);       // ahid
    addb(seq * V * 6 + seq * d_.vheads + seq * 4 * V);  // video block scratch
    addb(seq * A * 6 + seq * d_.aheads + seq * 4 * A);  // audio block scratch
    addf((size_t)seq * d_.vheads * (d_.vhd / 2));       // video rope cos
    addf((size_t)seq * d_.vheads * (d_.vhd / 2));       // video rope sin
    addf((size_t)seq * d_.aheads * (d_.ahd / 2));       // audio rope cos
    addf((size_t)seq * d_.aheads * (d_.ahd / 2));       // audio rope sin
    addf((size_t)seq);                                  // mask (device)
    addf((size_t)seq);                                  // amask (device, all ones)
    need += (size_t)seq * 4 + 512;                      // order (int32)
    arena_reset(need);

    auto bf = [&](size_t elems) -> void * { return sb(elems * 2); };
    auto fp32 = [&](size_t n) -> float * { return (float *)sb(n * 4); };

    uint16_t *normed = (uint16_t *)bf(seq * PACKED);
    uint16_t *scaled = (uint16_t *)bf(seq * PACKED);
    uint16_t *vte = (uint16_t *)bf(seq * V);
    uint16_t *ate = (uint16_t *)bf(seq * A);
    uint16_t *vhid = (uint16_t *)bf(seq * V);
    uint16_t *ahid = (uint16_t *)bf(seq * A);
    // video block scratch
    uint16_t *vn1 = (uint16_t *)bf(seq * V), *vq = (uint16_t *)bf(seq * V), *vk = (uint16_t *)bf(seq * V);
    uint16_t *vv = (uint16_t *)bf(seq * V), *vattn = (uint16_t *)bf(seq * V), *vproj = (uint16_t *)bf(seq * V);
    uint16_t *vqr = (uint16_t *)bf(seq * V), *vkr = (uint16_t *)bf(seq * V);
    uint16_t *vgate = (uint16_t *)bf(seq * d_.vheads), *vff = (uint16_t *)bf(seq * 4 * V);
    // audio block scratch
    uint16_t *an1 = (uint16_t *)bf(seq * A), *aq = (uint16_t *)bf(seq * A), *ak = (uint16_t *)bf(seq * A);
    uint16_t *av = (uint16_t *)bf(seq * A), *aattn = (uint16_t *)bf(seq * A), *aproj = (uint16_t *)bf(seq * A);
    uint16_t *aqr = (uint16_t *)bf(seq * A), *akr = (uint16_t *)bf(seq * A);
    uint16_t *agate = (uint16_t *)bf(seq * d_.aheads), *aff = (uint16_t *)bf(seq * 4 * A);
    float *cos_v = fp32((size_t)seq * d_.vheads * (d_.vhd / 2)), *sin_v = fp32((size_t)seq * d_.vheads * (d_.vhd / 2));
    float *cos_a = fp32((size_t)seq * d_.aheads * (d_.ahd / 2)), *sin_a = fp32((size_t)seq * d_.aheads * (d_.ahd / 2));
    float *mask_dev = fp32((size_t)seq);
    float *amask_dev = fp32((size_t)seq);
    int32_t *order_dev = (int32_t *)sb((size_t)seq * 4);

    // ---- optional stage dumps (STRIX_LTX2_CONN_DBG=<dir>) for parity localization
    const char *dbg = std::getenv("STRIX_LTX2_CONN_DBG");
    auto dump_dev = [&](const std::string &name, const void *dev, size_t elems) {
        if (!dbg) return;
        std::vector<uint16_t> h(elems);
        STRIX_HIP_CHECK(hipMemcpy(h.data(), dev, elems * 2, hipMemcpyDeviceToHost), "conn dbg: readback ",
                        name.c_str());
        std::string path = std::string(dbg) + "/" + name;
        FILE *f = std::fopen(path.c_str(), "wb");
        STRIX_CHECK(f != nullptr, "conn dbg: cannot open ", path);
        std::fwrite(h.data(), 2, elems, f);
        std::fclose(f);
    };

    // ---- uploads: mask (device), order (device), amask (all ones), rope
    {
        std::vector<float> hmask((size_t)seq, 0.0f);
        if (in.mask != nullptr)
            for (int64_t s = 0; s < seq; ++s) hmask[(size_t)s] = in.mask[s];
        STRIX_HIP_CHECK(hipMemcpy(mask_dev, hmask.data(), (size_t)seq * 4, hipMemcpyHostToDevice), "conn: up mask");
        std::vector<float> hamask((size_t)seq, 1.0f);
        STRIX_HIP_CHECK(hipMemcpy(amask_dev, hamask.data(), (size_t)seq * 4, hipMemcpyHostToDevice), "conn: up amask");
        STRIX_HIP_CHECK(hipMemcpy(order_dev, order.data(), (size_t)seq * 4, hipMemcpyHostToDevice), "conn: up order");
        std::vector<float> cv, sv, ca, sa;
        build_rope(seq, V, d_.vheads, d_.vhd, cv, sv);
        build_rope(seq, A, d_.aheads, d_.ahd, ca, sa);
        STRIX_HIP_CHECK(hipMemcpy(cos_v, cv.data(), cv.size() * 4, hipMemcpyHostToDevice), "conn: up cos v");
        STRIX_HIP_CHECK(hipMemcpy(sin_v, sv.data(), sv.size() * 4, hipMemcpyHostToDevice), "conn: up sin v");
        STRIX_HIP_CHECK(hipMemcpy(cos_a, ca.data(), ca.size() * 4, hipMemcpyHostToDevice), "conn: up cos a");
        STRIX_HIP_CHECK(hipMemcpy(sin_a, sa.data(), sa.size() * 4, hipMemcpyHostToDevice), "conn: up sin a");
    }

    // ---- per-token RMS norm (masked rows zeroed) + per-modality rescale + proj
    kernels::ltx2_per_token_rmsnorm(in.pe, mask_dev, normed, seq, d_.caption_channels, d_.proj_factor, d_.eps,
                                    act_, stream);
    kernels::ltx2_scale_const(normed, (float)d_.video_scale, scaled, seq * PACKED, act_, stream);
    kernels::vision_linear_bias(scaled, vproj_w_, vproj_b_, vte, seq, V, PACKED, act_, stream);
    dump_dev("conn_vte.bin", vte, (size_t)seq * V);
    kernels::ltx2_scale_const(normed, (float)d_.audio_scale, scaled, seq * PACKED, act_, stream);
    kernels::vision_linear_bias(scaled, aproj_w_, aproj_b_, ate, seq, A, PACKED, act_, stream);
    dump_dev("conn_ate.bin", ate, (size_t)seq * A);

    // ---- the 8 blocks per modality (register tail replacement, then full-attention blocks)
    const int64_t vstride = V;
    // video
    kernels::ltx2_registers_gather(vte, order_dev, n_valid, vreg_, vhid, seq, V, d_.registers, act_, stream);
    dump_dev("conn_vhid_reg.bin", vhid, (size_t)seq * V);
    for (int64_t i = 0; i < d_.layers; ++i) {
        const BlockW &b = vblocks_[(size_t)i];
        kernels::rmsnorm_zc(vhid, zero_, vn1, seq, V, d_.eps, act_, stream);
        kernels::vision_linear_bias(vn1, b.gate, b.gateb, vgate, seq, d_.vheads, V, act_, stream);
        kernels::vision_linear_bias(vn1, b.q, b.qb, vq, seq, V, V, act_, stream);
        kernels::vision_linear_bias(vn1, b.k, b.kb, vk, seq, V, V, act_, stream);
        kernels::vision_linear_bias(vn1, b.v, b.vb, vv, seq, V, V, act_, stream);
        kernels::rmsnorm_standard(vq, b.nq, vq, seq, V, d_.eps, act_, stream);
        kernels::rmsnorm_standard(vk, b.nk, vk, seq, V, d_.eps, act_, stream);
        kernels::ltx2_rope_split(vq, cos_v, sin_v, vqr, seq, d_.vheads, d_.vhd, act_, stream);
        kernels::ltx2_rope_split(vk, cos_v, sin_v, vkr, seq, d_.vheads, d_.vhd, act_, stream);
        if (i == 0) {
            dump_dev("conn_v_blk0_qn.bin", vq, (size_t)seq * V);
            dump_dev("conn_v_blk0_qr.bin", vqr, (size_t)seq * V);
            dump_dev("conn_v_blk0_gate.bin", vgate, (size_t)seq * d_.vheads);
        }
        kernels::pixtral_vision_attn_split(vqr, vkr, vv, vattn, seq, seq, d_.vheads, d_.vhd, vstride, vstride,
                                           vstride, vstride, false, act_, stream, 0);
        kernels::ltx2_head_gate(vattn, vgate, vattn, seq, d_.vheads, d_.vhd, act_, stream);
        if (i == 0) dump_dev("conn_v_blk0_attn.bin", vattn, (size_t)seq * V);
        kernels::vision_linear_bias(vattn, b.out, b.outb, vproj, seq, V, V, act_, stream);
        kernels::ltx2_add(vhid, vproj, vhid, seq * V, act_, stream);
        kernels::rmsnorm_zc(vhid, zero_, vn1, seq, V, d_.eps, act_, stream);
        kernels::vision_linear_bias(vn1, b.ff1, b.ff1b, vff, seq, 4 * V, V, act_, stream);
        kernels::vision_gelu(vff, seq * 4 * V, kernels::VisionGelu::Tanh, act_, stream);
        kernels::vision_linear_bias(vff, b.ff2, b.ff2b, vn1, seq, V, 4 * V, act_, stream);
        kernels::ltx2_add(vhid, vn1, vhid, seq * V, act_, stream);
    }
    kernels::rmsnorm_zc(vhid, zero_, vhid, seq, V, d_.eps, act_, stream);  // norm_out
    dump_dev("conn_v_out.bin", vhid, (size_t)seq * V);
    STRIX_HIP_CHECK(hipMemcpy(in.vt_out, vhid, (size_t)seq * V * 2, hipMemcpyDeviceToDevice), "conn: copy vt");

    // audio
    kernels::ltx2_registers_gather(ate, order_dev, n_valid, areg_, ahid, seq, A, d_.registers, act_, stream);
    dump_dev("conn_ahid_reg.bin", ahid, (size_t)seq * A);
    for (int64_t i = 0; i < d_.layers; ++i) {
        const BlockW &b = ablocks_[(size_t)i];
        kernels::rmsnorm_zc(ahid, zero_, an1, seq, A, d_.eps, act_, stream);
        kernels::vision_linear_bias(an1, b.gate, b.gateb, agate, seq, d_.aheads, A, act_, stream);
        kernels::vision_linear_bias(an1, b.q, b.qb, aq, seq, A, A, act_, stream);
        kernels::vision_linear_bias(an1, b.k, b.kb, ak, seq, A, A, act_, stream);
        kernels::vision_linear_bias(an1, b.v, b.vb, av, seq, A, A, act_, stream);
        kernels::rmsnorm_standard(aq, b.nq, aq, seq, A, d_.eps, act_, stream);
        kernels::rmsnorm_standard(ak, b.nk, ak, seq, A, d_.eps, act_, stream);
        kernels::ltx2_rope_split(aq, cos_a, sin_a, aqr, seq, d_.aheads, d_.ahd, act_, stream);
        kernels::ltx2_rope_split(ak, cos_a, sin_a, akr, seq, d_.aheads, d_.ahd, act_, stream);
        if (i == 0) {
            dump_dev("conn_a_blk0_qn.bin", aq, (size_t)seq * A);
            dump_dev("conn_a_blk0_qr.bin", aqr, (size_t)seq * A);
            dump_dev("conn_a_blk0_kr.bin", akr, (size_t)seq * A);
            dump_dev("conn_a_blk0_v.bin", av, (size_t)seq * A);
            dump_dev("conn_a_blk0_gate.bin", agate, (size_t)seq * d_.aheads);
        }
        kernels::ltx2_attn_scalar(aqr, akr, av, aattn, seq, seq, d_.aheads, d_.ahd, stream);
        if (i == 0) dump_dev("conn_a_blk0_attn_pre.bin", aattn, (size_t)seq * A);
        kernels::ltx2_head_gate(aattn, agate, aattn, seq, d_.aheads, d_.ahd, act_, stream);
        if (i == 0) dump_dev("conn_a_blk0_attn.bin", aattn, (size_t)seq * A);
        kernels::vision_linear_bias(aattn, b.out, b.outb, aproj, seq, A, A, act_, stream);
        if (i == 0) dump_dev("conn_a_blk0_proj.bin", aproj, (size_t)seq * A);
        kernels::ltx2_add(ahid, aproj, ahid, seq * A, act_, stream);
        if (i == 0) dump_dev("conn_a_blk0_res.bin", ahid, (size_t)seq * A);
        kernels::rmsnorm_zc(ahid, zero_, an1, seq, A, d_.eps, act_, stream);
        kernels::vision_linear_bias(an1, b.ff1, b.ff1b, aff, seq, 4 * A, A, act_, stream);
        kernels::vision_gelu(aff, seq * 4 * A, kernels::VisionGelu::Tanh, act_, stream);
        kernels::vision_linear_bias(aff, b.ff2, b.ff2b, an1, seq, A, 4 * A, act_, stream);
        kernels::ltx2_add(ahid, an1, ahid, seq * A, act_, stream);
        if (i == 0) dump_dev("conn_a_blk0_out.bin", ahid, (size_t)seq * A);
    }
    kernels::rmsnorm_zc(ahid, zero_, ahid, seq, A, d_.eps, act_, stream);  // norm_out
    dump_dev("conn_a_out.bin", ahid, (size_t)seq * A);
    STRIX_HIP_CHECK(hipMemcpy(in.at_out, ahid, (size_t)seq * A * 2, hipMemcpyDeviceToDevice), "conn: copy at");

    // ---- the binary mask the register path returns is all ones (the additive mask was zeroed)
    if (in.amask_out != nullptr)
        STRIX_HIP_CHECK(hipMemcpy(in.amask_out, amask_dev, (size_t)seq * 4, hipMemcpyDeviceToDevice),
                        "conn: copy amask");
}

}  // namespace strix
