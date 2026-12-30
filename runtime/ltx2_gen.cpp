// The LTX-2.5 joint video+audio DiT forward. See runtime/ltx2_gen.hpp for the semantics; this file
// mirrors diffusers 0.44.0.dev0 ltx2_transformer_ltx2.py op-for-op at BF16 (FP32 math inside each
// kernel, one rounding at each store - the same contract as runtime/flux2_gen.cpp).
//
// Per-block order (validated against the reference source):
//   ada params = table[9,dim] + temb[T,9*dim] reshaped [T,9,dim]
//     -> (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp, shift_text_q,
//         scale_text_q, gate_text_q)
//   video self:  RMSNorm -> mod -> {q,k,v} -> full-dim QK-RMSNorm -> split rope -> attn ->
//                per-head 2*sigmoid(gate) -> to_out -> h += gate_msa * attn
//   cross text:  RMSNorm -> mod(text_q) -> q; text tokens modded by the STATIC prompt table rows
//                (the reference computes temb_prompt then overwrites it with the table rows, so the
//                prompt_adaln GEMMs are dead and skipped) -> k/v -> attn -> * gate_text_q -> h +=
//   a2v/v2a:     audio_to_video_norm(h) / video_to_audio_norm(a) -> mod by the [:4] rows of the
//                a2v table + temb_ca_scale_shift (per token) -> cross attention in the 2048-wide
//                (32x64) geometry with the frame-axis cross ropes -> * elementwise gate from the
//                [4:] row + temb_ca_gate -> residual
//   ff:          RMSNorm -> mod(mlp) -> [4*dim] -> gelu_tanh -> [dim] (video bias-free, audio
//                biased) -> h += gate_mlp * ff
//   tail:        LayerNorm(affine-free) -> mod by scale_shift_table + embedded_timestep ->
//                proj_out [128, dim] -> the velocity.

#include "runtime/ltx2_gen.hpp"

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/dit_adaln.hpp"
#include "kernels/ltx2_dit.hpp"
#include "kernels/linear_wmma.hpp"
#include "kernels/norm.hpp"
#include "kernels/vision.hpp"
#include "common/ltx2_profile.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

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

std::vector<int64_t> parse_csv(const std::string &s) {
    std::vector<int64_t> out;
    size_t pos = 0;
    while (pos < s.size()) {
        size_t comma = s.find(',', pos);
        if (comma == std::string::npos) comma = s.size();
        out.push_back(std::stoll(s.substr(pos, comma - pos)));
        pos = comma + 1;
    }
    return out;
}

// diffusers Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0):
// freqs = exp(-log(10000) * arange(128)/128); emb = [cos(t*f) | sin(t*f)] (FP32, then bf16).
void sinusoid256(float t, uint16_t *out) {
    for (int i = 0; i < 128; ++i) {
        double f = std::exp(-std::log(10000.0) * (double)i / 128.0);
        double a = (double)t * f;
        out[i] = f32_to_bf16_bits((float)std::cos(a));
        out[128 + i] = f32_to_bf16_bits((float)std::sin(a));
    }
}

// Split-rope cos/sin. vec[s*naxes + a] = (2*mid[r][a]/maxpos[a] - 1) * theta^(s/(steps-1)) * pi/2,
// then `pad` identity entries (cos 1, sin 0) are prepended; head h takes slice
// [h*per_head, (h+1)*per_head) of the padded vector (per_head = (steps*naxes + pad)/heads).
// Computed in double (the reference's rope_double_precision=True) and stored FP32.
void build_rope(int64_t rows, int64_t naxes, const double *mids, const int64_t *maxpos, int64_t steps, int64_t pad,
                int64_t heads, double theta, std::vector<float> &cos_out, std::vector<float> &sin_out) {
    const int64_t total = steps * naxes + pad;
    STRIX_CHECK(total % heads == 0, "build_rope: total ", total, " not divisible by heads ", heads);
    const int64_t per = total / heads;
    std::vector<double> base(steps);
    for (int64_t s = 0; s < steps; ++s) base[s] = std::pow(theta, (double)s / (double)(steps - 1)) * (M_PI / 2.0);
    cos_out.assign((size_t)rows * heads * per, 0.0f);
    sin_out.assign((size_t)rows * heads * per, 0.0f);
    std::vector<double> vec((size_t)total);
    for (int64_t p = 0; p < pad; ++p) vec[p] = 1.0;  // cos padding ones, sin padding zeros
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t s = 0; s < steps; ++s)
            for (int64_t a = 0; a < naxes; ++a) {
                double g = mids[(size_t)r * naxes + a] / (double)maxpos[a];
                vec[pad + s * naxes + a] = (2.0 * g - 1.0) * base[s];
            }
        for (size_t j = 0; j < vec.size(); ++j) {
            // every head sees the same padded vector
            cos_out[(size_t)r * (size_t)total + j] = (float)std::cos(vec[j]);
            sin_out[(size_t)r * (size_t)total + j] = (float)std::sin(vec[j]);
        }
    }
}

}  // namespace

// ---------------------------------------------------------------- arena

void Ltx2Gen::arena_reset(size_t need) {
    // 50% headroom over the computed sum: the sizing is hand-mirrored from the allocations below and
    // sb() still throws on any real overflow, so the margin only absorbs small accounting slips.
    need = need + need / 2 + (1u << 20);
    if (!arena_ || arena_->size() < need) {
        size_t cap = std::max(need, arena_ ? arena_->size() * 2 : (size_t)1 << 22);
        arena_ = std::make_unique<DeviceBuffer<uint8_t>>(cap, "ltx2 scratch");
    }
    arena_off_ = 0;
}

void *Ltx2Gen::sb(size_t bytes) {
    arena_off_ = (arena_off_ + 255) & ~(size_t)255;
    STRIX_CHECK(arena_off_ + bytes <= arena_->size(), "Ltx2Gen: scratch overflow (want ", bytes, " B, cap ",
                arena_->size(), " B)");
    void *p = arena_->get() + arena_off_;
    arena_off_ += bytes;
    return p;
}

// ---------------------------------------------------------------- loader

const uint16_t *Ltx2Gen::tensor(const std::string &name, std::vector<int64_t> shape) const {
    return w_->bf16(name, std::move(shape));
}

float *Ltx2Gen::upload_norm(const std::string &name, int64_t n) {
    const uint16_t *bits = tensor(name, {n});
    std::vector<float> f((size_t)n);
    for (int64_t i = 0; i < n; ++i) f[(size_t)i] = bf16_bits_to_f32(bits[i]);
    norm_bufs_.push_back(DeviceBuffer<float>::from_host(f, name));
    return norm_bufs_.back().get();
}

Ltx2Gen::Ltx2Gen(const std::string &faf, kernels::Act act) : act_(act) {
    const char *fn = "Ltx2Gen::Ltx2Gen";
    w_ = std::make_unique<FafDevice>(faf, 8);
    const FafFile &f = w_->file();
    const auto &meta = f.meta();
    const auto &T = [&](const std::string &n) -> const FafTensor & { return f.get(n); };

    d_.layers = meta_i64(meta, "dit.num_layers", 0);
    d_.vheads = meta_i64(meta, "dit.num_attention_heads", 32);
    d_.vhd = meta_i64(meta, "dit.attention_head_dim", 128);
    d_.aheads = meta_i64(meta, "dit.audio_num_attention_heads", 32);
    d_.ahd = meta_i64(meta, "dit.audio_attention_head_dim", 64);
    d_.theta = meta_f64(meta, "dit.rope_theta", 10000.0);
    d_.eps = (float)meta_f64(meta, "dit.norm_eps", 1e-6);
    d_.t_mult = meta_i64(meta, "dit.timestep_scale_multiplier", 1000);
    STRIX_CHECK(meta_i64(meta, "dit.patch_size", 1) == 1 && meta_i64(meta, "dit.patch_size_t", 1) == 1, fn,
                ": only patch_size 1 is supported");
    const std::string sf_s = meta.count("dit.vae_scale_factors") ? meta.at("dit.vae_scale_factors")
                                                                 : std::string("8,32,32");
    const std::vector<int64_t> sf = parse_csv(sf_s);
    STRIX_CHECK(sf.size() == 3, fn, ": vae_scale_factors must have 3 entries");
    d_.scale0 = sf[0];
    d_.scale1 = sf[1];
    d_.scale2 = sf[2];

    // dims from the weights
    d_.latent_ch = T("proj_in.weight").shape[1];
    d_.vdim = T("proj_in.weight").shape[0];
    d_.adim = T("audio_proj_in.weight").shape[0];
    STRIX_CHECK(T("audio_proj_in.weight").shape[1] == d_.latent_ch, fn, ": audio_proj_in in-ch mismatch");
    d_.vtxt = d_.vdim;   // cross-attn text dims equal the stream dims (connectors project to them)
    d_.atxt = d_.adim;
    d_.vff = T("transformer_blocks.0.ff.net.2.weight").shape[1];
    d_.aff = T("transformer_blocks.0.audio_ff.net.2.weight").shape[1];
    STRIX_CHECK(d_.vdim == d_.vheads * d_.vhd, fn, ": vdim != heads*head_dim");
    STRIX_CHECK(d_.adim == d_.aheads * d_.ahd, fn, ": adim != heads*head_dim");

    // affine-free norms: zero gains for RMSNorm, ones/zeros for the tail LayerNorms
    {
        std::vector<float> z((size_t)d_.vdim, 0.0f);
        zero_v_buf_ = DeviceBuffer<float>::from_host(z, "ltx2 zero v");
        zero_v_ = zero_v_buf_.get();
        std::vector<float> za((size_t)d_.adim, 0.0f);
        zero_a_buf_ = DeviceBuffer<float>::from_host(za, "ltx2 zero a");
        zero_a_ = zero_a_buf_.get();
        std::vector<float> o((size_t)d_.vdim, 1.0f);
        ones_v_buf_ = DeviceBuffer<float>::from_host(o, "ltx2 ones v");
        ones_v_ = ones_v_buf_.get();
        std::vector<float> oa((size_t)d_.adim, 1.0f);
        ones_a_buf_ = DeviceBuffer<float>::from_host(oa, "ltx2 ones a");
        ones_a_ = ones_a_buf_.get();
        std::vector<float> zb((size_t)d_.vdim, 0.0f);
        zero_ln_buf_ = DeviceBuffer<float>::from_host(zb, "ltx2 ln zeros");
        zero_ln_ = zero_ln_buf_.get();
        std::vector<float> ob((size_t)d_.vdim, 1.0f);
        ones_ln_buf_ = DeviceBuffer<float>::from_host(ob, "ltx2 ln ones");
        ones_ln_ = ones_ln_buf_.get();
    }

    auto load_time = [&](const std::string &p, TimeEmbW &tw, int64_t n_out) {
        tw.h1 = T(p + "emb.timestep_embedder.linear_1.weight").shape[0];
        tw.l1 = tensor(p + "emb.timestep_embedder.linear_1.weight", {tw.h1, 256});
        tw.l1b = tensor(p + "emb.timestep_embedder.linear_1.bias", {tw.h1});
        tw.l2 = tensor(p + "emb.timestep_embedder.linear_2.weight", {T(p + "emb.timestep_embedder.linear_2.weight").shape[0], tw.h1});
        tw.mid = T(p + "emb.timestep_embedder.linear_2.weight").shape[0];
        tw.l2b = tensor(p + "emb.timestep_embedder.linear_2.bias", {T(p + "emb.timestep_embedder.linear_2.weight").shape[0]});
        tw.lin = tensor(p + "linear.weight", {n_out, T(p + "linear.weight").shape[1]});
        tw.linb = tensor(p + "linear.bias", {n_out});
    };
    const int64_t mid_dim = T("time_embed.emb.timestep_embedder.linear_2.weight").shape[0];
    STRIX_CHECK(mid_dim == d_.vdim, fn, ": time embedder dim ", mid_dim, " != vdim");
    load_time("time_embed.", temb_v_, 9 * d_.vdim);
    load_time("audio_time_embed.", temb_a_, 9 * d_.adim);
    // prompt adaLN (use_prompt_adaln_single): per-step [2*dim] shift/scale for the cross-attn K/V text modulation
    load_time("prompt_adaln.", temb_prompt_, 2 * d_.vdim);
    load_time("audio_prompt_adaln.", temb_aprompt_, 2 * d_.adim);
    load_time("av_cross_attn_video_scale_shift.", temb_ca_v_, 4 * d_.vdim);
    load_time("av_cross_attn_video_a2v_gate.", temb_ca_gate_v_, d_.vdim);
    load_time("av_cross_attn_audio_scale_shift.", temb_ca_a_, 4 * d_.adim);
    load_time("av_cross_attn_audio_v2a_gate.", temb_ca_gate_a_, d_.adim);

    proj_in_w_ = tensor("proj_in.weight", {d_.vdim, d_.latent_ch});
    proj_in_b_ = tensor("proj_in.bias", {d_.vdim});
    aproj_in_w_ = tensor("audio_proj_in.weight", {d_.adim, d_.latent_ch});
    aproj_in_b_ = tensor("audio_proj_in.bias", {d_.adim});
    proj_out_w_ = tensor("proj_out.weight", {d_.latent_ch, d_.vdim});
    proj_out_b_ = tensor("proj_out.bias", {d_.latent_ch});
    aproj_out_w_ = tensor("audio_proj_out.weight", {d_.latent_ch, d_.adim});
    aproj_out_b_ = tensor("audio_proj_out.bias", {d_.latent_ch});
    final_table_ = tensor("scale_shift_table", {2, d_.vdim});
    afinal_table_ = tensor("audio_scale_shift_table", {2, d_.adim});

    auto load_attn = [&](const std::string &p, AttnW &a, int64_t qdim, int64_t kdim, int64_t heads, int64_t hd) {
        a.q = tensor(p + "to_q.weight", {qdim, qdim});
        a.qb = tensor(p + "to_q.bias", {qdim});
        a.k = tensor(p + "to_k.weight", {heads * hd, kdim});
        a.kb = tensor(p + "to_k.bias", {heads * hd});
        a.v = tensor(p + "to_v.weight", {heads * hd, kdim});
        a.vb = tensor(p + "to_v.bias", {heads * hd});
        a.gate = tensor(p + "to_gate_logits.weight", {heads, qdim});
        a.gateb = tensor(p + "to_gate_logits.bias", {heads});
        a.out = tensor(p + "to_out.0.weight", {qdim, heads * hd});
        a.outb = tensor(p + "to_out.0.bias", {qdim});
        // QK-norms are torch RMSNorm with elementwise_affine=True (learned gains)
        a.nqw = upload_norm(p + "norm_q.weight", qdim);
        a.nkw = upload_norm(p + "norm_k.weight", kdim);
    };

    blocks_.reserve((size_t)d_.layers);
    for (int64_t i = 0; i < d_.layers; ++i) {
        const std::string P = "transformer_blocks." + std::to_string(i) + ".";
        BlockW b;
        load_attn(P + "attn1.", b.self, d_.vdim, d_.vdim, d_.vheads, d_.vhd);
        load_attn(P + "audio_attn1.", b.aself, d_.adim, d_.adim, d_.aheads, d_.ahd);
        load_attn(P + "attn2.", b.cross, d_.vdim, d_.vdim, d_.vheads, d_.vhd);
        load_attn(P + "audio_attn2.", b.across, d_.adim, d_.adim, d_.aheads, d_.ahd);
        // a2v/v2a live in the 2048-wide (audio) geometry: query_dim = 4096 for a2v (video q input),
        // 2048 for v2a; k/v always project from the other stream into heads*ahd.
        const std::string avp = P + "audio_to_video_attn.";
        b.a2v.q = tensor(avp + "to_q.weight", {d_.adim, d_.vdim});
        b.a2v.qb = tensor(avp + "to_q.bias", {d_.adim});
        b.a2v.k = tensor(avp + "to_k.weight", {d_.adim, d_.adim});
        b.a2v.kb = tensor(avp + "to_k.bias", {d_.adim});
        b.a2v.v = tensor(avp + "to_v.weight", {d_.adim, d_.adim});
        b.a2v.vb = tensor(avp + "to_v.bias", {d_.adim});
        b.a2v.gate = tensor(avp + "to_gate_logits.weight", {d_.aheads, d_.vdim});
        b.a2v.gateb = tensor(avp + "to_gate_logits.bias", {d_.aheads});
        b.a2v.out = tensor(avp + "to_out.0.weight", {d_.vdim, d_.adim});
        b.a2v.outb = tensor(avp + "to_out.0.bias", {d_.vdim});
        b.a2v.nqw = upload_norm(avp + "norm_q.weight", d_.adim);
        b.a2v.nkw = upload_norm(avp + "norm_k.weight", d_.adim);
        const std::string vap = P + "video_to_audio_attn.";
        b.v2a.q = tensor(vap + "to_q.weight", {d_.adim, d_.adim});
        b.v2a.qb = tensor(vap + "to_q.bias", {d_.adim});
        b.v2a.k = tensor(vap + "to_k.weight", {d_.adim, d_.vdim});
        b.v2a.kb = tensor(vap + "to_k.bias", {d_.adim});
        b.v2a.v = tensor(vap + "to_v.weight", {d_.adim, d_.vdim});
        b.v2a.vb = tensor(vap + "to_v.bias", {d_.adim});
        b.v2a.gate = tensor(vap + "to_gate_logits.weight", {d_.aheads, d_.adim});
        b.v2a.gateb = tensor(vap + "to_gate_logits.bias", {d_.aheads});
        b.v2a.out = tensor(vap + "to_out.0.weight", {d_.adim, d_.adim});
        b.v2a.outb = tensor(vap + "to_out.0.bias", {d_.adim});
        b.v2a.nqw = upload_norm(vap + "norm_q.weight", d_.adim);
        b.v2a.nkw = upload_norm(vap + "norm_k.weight", d_.adim);

        b.ff1 = tensor(P + "ff.net.0.proj.weight", {d_.vff, d_.vdim});
        b.ff2 = tensor(P + "ff.net.2.weight", {d_.vdim, d_.vff});
        b.aff1 = tensor(P + "audio_ff.net.0.proj.weight", {d_.aff, d_.adim});
        b.aff1b = tensor(P + "audio_ff.net.0.proj.bias", {d_.aff});
        b.aff2 = tensor(P + "audio_ff.net.2.weight", {d_.adim, d_.aff});
        b.aff2b = tensor(P + "audio_ff.net.2.bias", {d_.adim});
        b.table = tensor(P + "scale_shift_table", {9, d_.vdim});
        b.atable = tensor(P + "audio_scale_shift_table", {9, d_.adim});
        b.ptable = tensor(P + "prompt_scale_shift_table", {2, d_.vdim});
        b.aptable = tensor(P + "audio_prompt_scale_shift_table", {2, d_.adim});
        b.a2vtable = tensor(P + "video_a2v_cross_attn_scale_shift_table", {5, d_.vdim});
        b.aa2vtable = tensor(P + "audio_a2v_cross_attn_scale_shift_table", {5, d_.adim});
        blocks_.push_back(std::move(b));
    }
}

// ---------------------------------------------------------------- forward

namespace {
struct RopeSet {
    std::vector<float> cos, sin;
};
}  // namespace

void Ltx2Gen::forward(const Ltx2FwdInput &in) {
    const char *fn = "Ltx2Gen::forward";
    hipStream_t stream = in.stream;
    auto &prof = Ltx2Profiler::get();
    STRIX_CHECK(stream != nullptr, fn, ": null stream");
    const int64_t Tv = in.frames * in.height * in.width;
    const int64_t Ta = in.audio_frames;
    const int64_t Nt = in.text_rows;
    STRIX_CHECK(Tv > 0 && Ta > 0 && Nt > 0, fn, ": empty grid (Tv=", Tv, " Ta=", Ta, " Nt=", Nt, ")");
    STRIX_CHECK(in.vid && in.aud && in.vt && in.at && in.vid_t && in.aud_t && in.out_vid && in.out_aud, fn,
                ": null input/output pointer");
    const int64_t V = d_.vdim, A = d_.adim, CH = d_.latent_ch;
    const double fps = in.fps > 0.0 ? in.fps : d_.fps;
    const int64_t mid_dim = V;  // time-embedder hidden dim == vdim (checked at load)

    const char *dbg = std::getenv("STRIX_LTX2_DBG");
    // Extra block whose per-op stage dumps fire in addition to block 0 (e.g. STRIX_LTX2_DBG_BLK=37).
    const int64_t dbg_blk = std::getenv("STRIX_LTX2_DBG_BLK") ? std::atoll(std::getenv("STRIX_LTX2_DBG_BLK")) : 0;
    auto dump_dev = [&](const std::string &name, const void *dev, size_t elems) {
        if (!dbg) return;
        std::vector<uint16_t> h(elems);
        STRIX_HIP_CHECK(hipMemcpy(h.data(), dev, elems * 2, hipMemcpyDeviceToHost), "ltx2 dbg: readback ",
                        name.c_str());
        std::string path = std::string(dbg) + "/" + name;
        FILE *f = std::fopen(path.c_str(), "wb");
        STRIX_CHECK(f != nullptr, "ltx2 dbg: cannot open ", path);
        std::fwrite(h.data(), 2, elems, f);
        std::fclose(f);
    };

    // Block-level teacher-forcing (known-input test): when STRIX_LTX2_TF_DIR is set, EVERY block is
    // computed from the golden's exact dumped input (blk{i}_in_v/in_a, fp32 -> bf16) instead of the
    // previous block's output. Each block then sees a known input, so comparing the engine's
    // blk{i}_video_hidden against the golden's attributes every deviation to that block alone,
    // with no compounding drift. STRIX_LTX2_TF_STEP=0 loads the golden's preserved step-0 dumps
    // (blk{i}_step0_in_v.bin); unset loads the last step's (the blk{i}_*.bin files a gold_ltx2.py
    // run leaves on disk).
    const char *tf_dir = std::getenv("STRIX_LTX2_TF_DIR");
    const bool tf_step0 =
        tf_dir != nullptr && std::getenv("STRIX_LTX2_TF_STEP") != nullptr &&
        std::string(std::getenv("STRIX_LTX2_TF_STEP")) == "0";
    auto tf_load = [&](const std::string &blk, const std::string &suffix, void *dev, int64_t elems) {
        if (!tf_dir) return;
        std::string name = blk + (tf_step0 ? "_step0_" : "_") + suffix + ".bin";
        std::string path = std::string(tf_dir) + "/" + name;
        std::FILE *f = std::fopen(path.c_str(), "rb");
        STRIX_CHECK(f != nullptr, "ltx2 tf: cannot open ", path);
        std::vector<float> g((size_t)elems);
        size_t rd = std::fread(g.data(), 4, (size_t)elems, f);
        std::fclose(f);
        STRIX_CHECK(rd == (size_t)elems, "ltx2 tf: ", path, " short read");
        std::vector<uint16_t> h((size_t)elems);
        for (int64_t k = 0; k < elems; ++k) h[(size_t)k] = f32_to_bf16_bits(g[(size_t)k]);
        STRIX_HIP_CHECK(hipMemcpy(dev, h.data(), (size_t)elems * 2, hipMemcpyHostToDevice), "ltx2 tf: upload ",
                        name.c_str());
    };

    // ---- arena sizing: sum every buffer (bf16 elems *2, fp32 *4) + alignment slack
    size_t need = 0;
    const auto addb = [&](int64_t elems) { need += (size_t)elems * 2 + 512; };
    const auto addf = [&](size_t n) { need += n * 4 + 512; };
    addb(Tv * V * 2 + Ta * A * 2);                       // hv/ha + nh/nah
    addb(7 * Tv * V + Tv * d_.vheads);                   // video self + gate
    addb(7 * Ta * A + Ta * d_.aheads);                   // audio self + gate
    addb(3 * Nt * V + 3 * Nt * A);                       // cross text k/v
    addb(Tv * V * 2 + Ta * A * 2);                       // amodv/amoda + amv2/amoda2
    addb(Tv * A * 3 + Ta * A * 3 + Tv * V);              // a2v q/k/v + rope + attn + proj
    addb(Tv * A * 3 + Ta * A * 4);                       // v2a q + k/v + rope + attn + proj
    addb(Tv * d_.vff + Ta * d_.aff);                     // ff
    addb(Tv * 9 * V + Ta * 9 * A + Tv * 4 * V + Tv * V + Ta * 4 * A + Ta * A);   // temb
    addb(Tv * 9 * V + Ta * 9 * A + Tv * 4 * V + Ta * 4 * A + Tv * V + Ta * A);   // param bufs
    addb(Tv * 2 * V + Ta * 2 * A + Tv * V + Ta * A);     // fv/fa + emb_v/emb_a
    addb(2 * std::max(Tv, Ta) * 256 + 4 * std::max(Tv, Ta) * V);  // sin + e1 + e2 (e1/e2 each 2*max*V)
    addb(256);                                                     // global-sigma sinusoid for the prompt adaLN
    addf((size_t)Tv + Ta);                               // timesteps
    addf((size_t)Tv * V * 2);                            // cos/sin video
    addf((size_t)Ta * (A / 2) * 2 + (size_t)Tv * (A / 2) * 2);  // cos/sin audio + cross video
    arena_reset(need);

    auto bf = [&](size_t elems) -> void * { return sb(elems * 2); };
    auto fp32 = [&](size_t n) -> float * { return (float *)sb(n * 4); };

    uint16_t *hv = (uint16_t *)bf(Tv * V), *ha = (uint16_t *)bf(Ta * A);
    uint16_t *nh = (uint16_t *)bf(Tv * V), *nah = (uint16_t *)bf(Ta * A);
    uint16_t *vq = (uint16_t *)bf(Tv * V), *vk = (uint16_t *)bf(Tv * V), *vv = (uint16_t *)bf(Tv * V);
    uint16_t *vqr = (uint16_t *)bf(Tv * V), *vkr = (uint16_t *)bf(Tv * V);
    uint16_t *vattn = (uint16_t *)bf(Tv * V), *vproj = (uint16_t *)bf(Tv * V);
    uint16_t *vgate = (uint16_t *)bf(Tv * d_.vheads);
    uint16_t *aq = (uint16_t *)bf(Ta * A), *ak = (uint16_t *)bf(Ta * A), *av = (uint16_t *)bf(Ta * A);
    uint16_t *aqr = (uint16_t *)bf(Ta * A), *akr = (uint16_t *)bf(Ta * A);
    uint16_t *aattn = (uint16_t *)bf(Ta * A), *aproj = (uint16_t *)bf(Ta * A);
    uint16_t *agate = (uint16_t *)bf(Ta * d_.aheads);
    uint16_t *vt2 = (uint16_t *)bf(Nt * V), *vtk = (uint16_t *)bf(Nt * V), *vtv = (uint16_t *)bf(Nt * V);
    uint16_t *at2 = (uint16_t *)bf(Nt * A), *atk = (uint16_t *)bf(Nt * A), *atv = (uint16_t *)bf(Nt * A);
    uint16_t *ptp = (uint16_t *)bf(2 * V), *ptpa = (uint16_t *)bf(2 * A);  // prompt-adaLN rows
    uint16_t *sev = (uint16_t *)bf(V), *shv = (uint16_t *)bf(V);           // table+temb_prompt rows
    uint16_t *sea = (uint16_t *)bf(A), *sha = (uint16_t *)bf(A);
    // a2v (video query side projected into the 2048-wide geometry)
    uint16_t *amodv = (uint16_t *)bf(Tv * V), *amoda = (uint16_t *)bf(Ta * A);
    uint16_t *amv2_buf = (uint16_t *)bf(Tv * V), *amoda2_buf = (uint16_t *)bf(Ta * A);
    uint16_t *aq2 = (uint16_t *)bf(Tv * A), *ak2 = (uint16_t *)bf(Ta * A), *av2 = (uint16_t *)bf(Ta * A);
    uint16_t *aq2r = (uint16_t *)bf(Tv * A), *ak2r = (uint16_t *)bf(Ta * A), *aattn2 = (uint16_t *)bf(Tv * A);
    uint16_t *avproj = (uint16_t *)bf(Tv * V);
    // v2a (audio query side)
    uint16_t *avq2 = (uint16_t *)bf(Ta * A), *avk2 = (uint16_t *)bf(Tv * A), *avv2 = (uint16_t *)bf(Tv * A);
    uint16_t *avq2r = (uint16_t *)bf(Ta * A), *avk2r = (uint16_t *)bf(Tv * A), *aattn3 = (uint16_t *)bf(Ta * A);
    uint16_t *avproj2 = (uint16_t *)bf(Ta * A);
    uint16_t *ffv = (uint16_t *)bf(Tv * d_.vff), *ffa = (uint16_t *)bf(Ta * d_.aff);
    uint16_t *pv = (uint16_t *)bf(Tv * 9 * V), *pa = (uint16_t *)bf(Ta * 9 * A);
    uint16_t *cav = (uint16_t *)bf(Tv * 4 * V), *cag = (uint16_t *)bf(Tv * V);
    uint16_t *caa = (uint16_t *)bf(Ta * 4 * A), *cag_a = (uint16_t *)bf(Ta * A);
    uint16_t *pbuf_v = (uint16_t *)bf(Tv * 9 * V), *pbuf_a = (uint16_t *)bf(Ta * 9 * A);
    uint16_t *cpbuf_v = (uint16_t *)bf(Tv * 4 * V), *cpbuf_a = (uint16_t *)bf(Ta * 4 * A);
    uint16_t *cgbuf_v = (uint16_t *)bf(Tv * V), *cgbuf_a = (uint16_t *)bf(Ta * A);
    uint16_t *fv = (uint16_t *)bf(Tv * 2 * V), *fa = (uint16_t *)bf(Ta * 2 * A);
    uint16_t *emb_v = (uint16_t *)bf(Tv * V), *emb_a = (uint16_t *)bf(Ta * A);
    uint16_t *sinb = (uint16_t *)bf(2 * std::max(Tv, Ta) * 256);
    uint16_t *gsinb = (uint16_t *)bf(256);  // sinusoid(global sigma) for the prompt adaLN
    uint16_t *e1 = (uint16_t *)bf(2 * std::max(Tv, Ta) * mid_dim);
    uint16_t *e2 = (uint16_t *)bf(2 * std::max(Tv, Ta) * mid_dim);
    float *tv_f = fp32(Tv), *ta_f = fp32(Ta);
    float *cos_v = fp32(Tv * V), *sin_v = fp32(Tv * V);
    float *cos_a = fp32(Ta * A / 2), *sin_a = fp32(Ta * A / 2);
    float *cos_cv = fp32(Tv * A / 2), *sin_cv = fp32(Tv * A / 2);

    // ---- host-side uploads: timesteps + rope
    bool uni_v = true, uni_a = true;  // per-sample timestep? then every token's adaLN params are identical
    {
        std::vector<float> htv((size_t)Tv), hta((size_t)Ta);
        for (int64_t r = 0; r < Tv; ++r) htv[r] = in.vid_t[r];
        for (int64_t r = 0; r < Ta; ++r) hta[r] = in.aud_t[r];
        for (int64_t r = 1; r < Tv; ++r)
            if (htv[r] != htv[0]) {
                uni_v = false;
                break;
            }
        for (int64_t r = 1; r < Ta; ++r)
            if (hta[r] != hta[0]) {
                uni_a = false;
                break;
            }
        STRIX_HIP_CHECK(hipMemcpy(tv_f, htv.data(), (size_t)Tv * 4, hipMemcpyHostToDevice), "ltx2: upload vid_t");
        STRIX_HIP_CHECK(hipMemcpy(ta_f, hta.data(), (size_t)Ta * 4, hipMemcpyHostToDevice), "ltx2: upload aud_t");
        std::vector<uint16_t> hsin((size_t)std::max(Tv, Ta) * 256);
        for (int64_t r = 0; r < Tv; ++r) sinusoid256(htv[r], hsin.data() + r * 256);
        STRIX_HIP_CHECK(hipMemcpy(sinb, hsin.data(), (size_t)Tv * 256 * 2, hipMemcpyHostToDevice),
                        "ltx2: upload sin v");
        for (int64_t r = 0; r < Ta; ++r) sinusoid256(hta[r], hsin.data() + r * 256);
        STRIX_HIP_CHECK(hipMemcpy(sinb + (size_t)std::max(Tv, Ta) * 256, hsin.data(), (size_t)Ta * 256 * 2,
                                  hipMemcpyHostToDevice),
                        "ltx2: upload sin a");
        // Prompt adaLN takes the GLOBAL sigma (diffusers passes sigma=timestep), not the per-token timestep.
        // For I2V the per-token frame-0 timestep is 0, so sinb row 0 would be sinusoid(0); use max(vid_t)
        // (= the global sigma*1000, carried by the non-conditioned frames) for the prompt-adaLN sinusoid.
        float global_t = htv[0];
        for (float v : htv)
            if (v > global_t) global_t = v;
        sinusoid256(global_t, hsin.data());
        STRIX_HIP_CHECK(hipMemcpy(gsinb, hsin.data(), 256 * 2, hipMemcpyHostToDevice), "ltx2: upload sin gs");

        // video self rope: 3 axes, steps = V/(3*2), pad 2
        const int64_t vsteps = V / 6;
        std::vector<double> vmids((size_t)Tv * 3);
        std::vector<double> vcmids((size_t)Tv);
        const int64_t H = in.height, W = in.width;
        for (int64_t r = 0; r < Tv; ++r) {
            int64_t f = r / (H * W), h = (r / W) % H, w = r % W;
            double ts = std::max(8.0 * f - 7.0, 0.0), te = std::max(8.0 * f + 1.0, 0.0);
            double tmid = (ts + te) / 2.0 / fps;
            vmids[r * 3 + 0] = tmid;
            vmids[r * 3 + 1] = d_.scale1 * h + d_.scale1 / 2.0;
            vmids[r * 3 + 2] = d_.scale2 * w + d_.scale2 / 2.0;
            vcmids[r] = tmid;
        }
        const int64_t vmp[3] = {20, 2048, 2048};
        RopeSet rv, rcv;
        build_rope(Tv, 3, vmids.data(), vmp, vsteps, 2, d_.vheads, d_.theta, rv.cos, rv.sin);
        build_rope(Tv, 1, vcmids.data(), vmp, A / 2, 0, d_.aheads, d_.theta, rcv.cos, rcv.sin);
        // the rope kernel reads rows*heads*(hd/2) = Tv*V/2 floats (k_rope_split cbase < rows*heads*r);
        // build_rope emits exactly that (Tv*vheads*per, per==hd/2). Uploading Tv*V floats over-read the
        // host vector by 2x -- harmless at toy sizes (heap slack) but a segfault once rv.cos is mmap'd.
        STRIX_HIP_CHECK(hipMemcpy(cos_v, rv.cos.data(), rv.cos.size() * 4, hipMemcpyHostToDevice),
                        "ltx2: upload cos v");
        STRIX_HIP_CHECK(hipMemcpy(sin_v, rv.sin.data(), rv.sin.size() * 4, hipMemcpyHostToDevice),
                        "ltx2: upload sin v");
        STRIX_HIP_CHECK(hipMemcpy(cos_cv, rcv.cos.data(), (size_t)Tv * (A / 2) * 4, hipMemcpyHostToDevice),
                        "ltx2: upload cos cv");
        STRIX_HIP_CHECK(hipMemcpy(sin_cv, rcv.sin.data(), (size_t)Tv * (A / 2) * 4, hipMemcpyHostToDevice),
                        "ltx2: upload sin cv");
        // audio rope: 1 axis (seconds), steps = A/2, pad 0; also the audio cross rope (same coords)
        const int64_t asteps = A / 2;
        std::vector<double> amids((size_t)Ta);
        for (int64_t k = 0; k < Ta; ++k) {
            double ts = std::max(4.0 * k - 3.0, 0.0), te = std::max(4.0 * k + 1.0, 0.0);
            amids[k] = (ts + te) / 2.0 / 100.0;
        }
        const int64_t amp[1] = {20};
        RopeSet ra;
        build_rope(Ta, 1, amids.data(), amp, asteps, 0, d_.aheads, d_.theta, ra.cos, ra.sin);
        STRIX_HIP_CHECK(hipMemcpy(cos_a, ra.cos.data(), (size_t)Ta * (A / 2) * 4, hipMemcpyHostToDevice),
                        "ltx2: upload cos a");
        STRIX_HIP_CHECK(hipMemcpy(sin_a, ra.sin.data(), (size_t)Ta * (A / 2) * 4, hipMemcpyHostToDevice),
                        "ltx2: upload sin a");
    }

    // ---- input projections (or accept the golden's post-proj hidden states for parity)
    if (in.pre_projected) {
        STRIX_HIP_CHECK(hipMemcpy(hv, in.vid, (size_t)Tv * V * 2, hipMemcpyDeviceToDevice), "ltx2: copy hv");
        STRIX_HIP_CHECK(hipMemcpy(ha, in.aud, (size_t)Ta * A * 2, hipMemcpyDeviceToDevice), "ltx2: copy ha");
    } else {
        kernels::vision_linear_bias(in.vid, proj_in_w_, proj_in_b_, hv, Tv, V, CH, act_, stream);
        kernels::vision_linear_bias(in.aud, aproj_in_w_, aproj_in_b_, ha, Ta, A, CH, act_, stream);
    }
    dump_dev("blk00_in_v.bin", hv, (size_t)Tv * V);
    dump_dev("blk00_in_a.bin", ha, (size_t)Ta * A);

    // ---- time embedders. sin_v half holds the video sinusoids, sin_a the audio ones.
    auto time_mlp = [&](const TimeEmbW &tw, const uint16_t *sin_in, int64_t rows, uint16_t *emb_out,
                        uint16_t *temb_out, int64_t n_out, bool uni = false) {
        // uni: the timestep is per-sample, so every token's adaLN params are identical - run the MLP on
        // one row and replicate it (ltx2_bcast_row) instead of over all rows.
        const int64_t r = uni ? 1 : rows;
        kernels::vision_linear_bias(sin_in, tw.l1, tw.l1b, e1, r, tw.h1, 256, act_, stream);
        kernels::act_silu(e1, r * tw.h1, act_, stream);  // TimestepEmbedding act_fn="silu"
        kernels::vision_linear_bias(e1, tw.l2, tw.l2b, e2, r, tw.mid, tw.h1, act_, stream);
        if (emb_out) {
            if (uni)
                kernels::ltx2_bcast_row(e2, emb_out, rows, tw.mid, act_, stream);  // [1,mid] -> [rows,mid]
            else
                STRIX_HIP_CHECK(hipMemcpy(emb_out, e2, (size_t)rows * tw.mid * 2, hipMemcpyDeviceToDevice),
                                "ltx2: save embedded_timestep");
        }
        kernels::act_silu(e2, r * tw.mid, act_, stream);
        kernels::vision_linear_bias(e2, tw.lin, tw.linb, temb_out, r, n_out, tw.mid, act_, stream);
        if (uni) kernels::ltx2_bcast_row(temb_out, temb_out, rows, n_out, act_, stream);  // [1,n_out] -> [rows,n_out]
    };
    prof.tick("time_mlp", [&] {
        time_mlp(temb_v_, sinb, Tv, emb_v, pv, 9 * V, uni_v);
        time_mlp(temb_a_, sinb + (size_t)std::max(Tv, Ta) * 256, Ta, emb_a, pa, 9 * A, uni_a);
        // prompt adaLN takes the sigma input (the pipeline passes sigma=timestep), one row
        time_mlp(temb_prompt_, gsinb, 1, nullptr, ptp, 2 * V);
        time_mlp(temb_aprompt_, sinb + (size_t)std::max(Tv, Ta) * 256, 1, nullptr, ptpa, 2 * A);
        dump_dev("blk00_s_temb_prompt.bin", ptp, (size_t)2 * V);
        dump_dev("blk00_s_temb_prompt_a.bin", ptpa, (size_t)2 * A);
        time_mlp(temb_ca_v_, sinb, Tv, nullptr, cav, 4 * V, uni_v);
        time_mlp(temb_ca_gate_v_, sinb, Tv, nullptr, cag, V, uni_v);
        time_mlp(temb_ca_a_, sinb + (size_t)std::max(Tv, Ta) * 256, Ta, nullptr, caa, 4 * A, uni_a);
        time_mlp(temb_ca_gate_a_, sinb + (size_t)std::max(Tv, Ta) * 256, Ta, nullptr, cag_a, A, uni_a);
    });

    // ---- (the static cross-attn KV modulation is per-block: each block has its own prompt table)

    const int64_t vstride = V;
    for (int64_t i = 0; i < d_.layers; ++i) {
        const BlockW &b = blocks_[(size_t)i];
        const std::string bn = "blk" + std::string(i < 10 ? "0" : "") + std::to_string(i);
        const std::string bp = bn + "_s_";
        const bool dbg_here = (i == 0 || i == dbg_blk);
        // known-input test: in TF mode this block starts from the golden's exact dumped input
        tf_load(bn, "in_v", hv, (size_t)Tv * V);
        tf_load(bn, "in_a", ha, (size_t)Ta * A);
        // prompt-adaLN text modulation: shift/scale rows = table + temb_prompt halves
        prof.tick("glue_in_mod", [&] {
            kernels::ltx2_row_add((const uint16_t *)b.ptable + V, ptp + V, sev, V, act_, stream);
            kernels::ltx2_row_add((const uint16_t *)b.ptable, ptp, shv, V, act_, stream);
            kernels::ltx2_row_add((const uint16_t *)b.aptable + A, ptpa + A, sea, A, act_, stream);
            kernels::ltx2_row_add((const uint16_t *)b.aptable, ptpa, sha, A, act_, stream);
            kernels::ltx2_mod_ss_col(in.vt, sev, shv, vt2, Nt * V, V, 0, act_, stream);
            kernels::ltx2_mod_ss_col(in.at, sea, sha, at2, Nt * A, A, 0, act_, stream);
            if (dbg_here) dump_dev(bp + "cross_a_at2.bin", at2, (size_t)Nt * A);
            // ---- adaLN params: table + temb into per-block param buffers (the temb itself is shared)
            kernels::ltx2_mod_add(pv, b.table, pbuf_v, Tv, 9, V, act_, stream);
            kernels::ltx2_mod_add(pa, b.atable, pbuf_a, Ta, 9, A, act_, stream);
            kernels::ltx2_mod_add(cav, b.a2vtable, cpbuf_v, Tv, 4, V, act_, stream);
            kernels::ltx2_mod_add(caa, b.aa2vtable, cpbuf_a, Ta, 4, A, act_, stream);
            kernels::ltx2_mod_add(cag, (const uint16_t *)b.a2vtable + 4 * V, cgbuf_v, Tv, 1, V, act_, stream);
            kernels::ltx2_mod_add(cag_a, (const uint16_t *)b.aa2vtable + 4 * A, cgbuf_a, Ta, 1, A, act_, stream);
        });
        const uint16_t *p = pbuf_v;    // [9, V] per token
        const uint16_t *ap = pbuf_a;   // [9, A]
        const uint16_t *cp = cpbuf_v;  // [4, V]: a2v scale, a2v shift, v2a scale, v2a shift
        const uint16_t *cqa = cpbuf_a; // [4, A]

        // ---- video self-attn
        kernels::rmsnorm_zc(hv, zero_v_, nh, Tv, V, d_.eps, act_, stream);
        if (dbg_here) dump_dev(bp + "norm1.bin", nh, (size_t)Tv * V);
        kernels::ltx2_mod_ss_col(nh, p + V, p, nh, Tv * V, V, 9 * V, act_, stream);  // scale=p[1], shift=p[0]
        if (dbg_here) {
            dump_dev(bp + "norm1_mod.bin", nh, (size_t)Tv * V);
            dump_dev(bp + "temb_p0.bin", p, (size_t)9 * V);  // row 0's params (uniform temb)
        }
        prof.tick("video_self_qkv", [&] {
            kernels::vision_linear_bias(nh, b.self.q, b.self.qb, vq, Tv, V, V, act_, stream);
            kernels::vision_linear_bias(nh, b.self.k, b.self.kb, vk, Tv, V, V, act_, stream);
            kernels::vision_linear_bias(nh, b.self.v, b.self.vb, vv, Tv, V, V, act_, stream);
            kernels::vision_linear_bias(nh, b.self.gate, b.self.gateb, vgate, Tv, d_.vheads, V, act_, stream);
        });
        kernels::rmsnorm_standard(vq, b.self.nqw, vq, Tv, V, d_.eps, act_, stream);
        kernels::rmsnorm_standard(vk, b.self.nkw, vk, Tv, V, d_.eps, act_, stream);
        if (dbg_here) {
            dump_dev(bp + "qn.bin", vq, (size_t)Tv * V);
            dump_dev(bp + "kn.bin", vk, (size_t)Tv * V);
        }
        kernels::ltx2_rope_split(vq, cos_v, sin_v, vqr, Tv, d_.vheads, d_.vhd, act_, stream);
        kernels::ltx2_rope_split(vk, cos_v, sin_v, vkr, Tv, d_.vheads, d_.vhd, act_, stream);
        if (dbg_here) {
            dump_dev(bp + "qr.bin", vqr, (size_t)Tv * V);
            dump_dev(bp + "kr.bin", vkr, (size_t)Tv * V);
            dump_dev(bp + "gate_logits.bin", vgate, (size_t)Tv * d_.vheads);
        }
        prof.tick("attn_video_self", [&] {
            kernels::pixtral_vision_attn_split(vqr, vkr, vv, vattn, Tv, Tv, d_.vheads, d_.vhd, vstride, vstride,
                                               vstride, vstride, false, act_, stream, 0);
        });
        if (dbg_here) dump_dev(bp + "attn.bin", vattn, (size_t)Tv * V);
        prof.tick("video_self_out", [&] {
            kernels::ltx2_head_gate(vattn, vgate, vattn, Tv, d_.vheads, d_.vhd, act_, stream);
            if (dbg_here) dump_dev(bp + "attn_gated.bin", vattn, (size_t)Tv * V);
            kernels::vision_linear_bias(vattn, b.self.out, b.self.outb, vproj, Tv, V, V, act_, stream);
            if (dbg_here) dump_dev(bp + "proj.bin", vproj, (size_t)Tv * V);
            kernels::ltx2_add_scaled_col(hv, vproj, p + 2 * V, hv, Tv * V, V, 9 * V, act_, stream);  // gate_msa
            if (dbg_here) dump_dev(bp + "after_self.bin", hv, (size_t)Tv * V);
        });

        // ---- audio self-attn
        kernels::rmsnorm_zc(ha, zero_a_, nah, Ta, A, d_.eps, act_, stream);
        if (dbg_here) dump_dev(bp + "norm1_a.bin", nah, (size_t)Ta * A);
        kernels::ltx2_mod_ss_col(nah, ap + A, ap, nah, Ta * A, A, 9 * A, act_, stream);
        if (dbg_here) {
            dump_dev(bp + "norm1_mod_a.bin", nah, (size_t)Ta * A);
            dump_dev(bp + "temb_p0_a.bin", ap, (size_t)9 * A);
        }
        kernels::vision_linear_bias(nah, b.aself.q, b.aself.qb, aq, Ta, A, A, act_, stream);
        kernels::vision_linear_bias(nah, b.aself.k, b.aself.kb, ak, Ta, A, A, act_, stream);
        kernels::vision_linear_bias(nah, b.aself.v, b.aself.vb, av, Ta, A, A, act_, stream);
        kernels::vision_linear_bias(nah, b.aself.gate, b.aself.gateb, agate, Ta, d_.aheads, A, act_, stream);
        kernels::rmsnorm_standard(aq, b.aself.nqw, aq, Ta, A, d_.eps, act_, stream);
        kernels::rmsnorm_standard(ak, b.aself.nkw, ak, Ta, A, d_.eps, act_, stream);
        kernels::ltx2_rope_split(aq, cos_a, sin_a, aqr, Ta, d_.aheads, d_.ahd, act_, stream);
        kernels::ltx2_rope_split(ak, cos_a, sin_a, akr, Ta, d_.aheads, d_.ahd, act_, stream);
        prof.tick("attn_audio_self", [&] { kernels::ltx2_attn_scalar(aqr, akr, av, aattn, Ta, Ta, d_.aheads, d_.ahd, stream); });
        kernels::ltx2_head_gate(aattn, agate, aattn, Ta, d_.aheads, d_.ahd, act_, stream);
        kernels::vision_linear_bias(aattn, b.aself.out, b.aself.outb, aproj, Ta, A, A, act_, stream);
        kernels::ltx2_add_scaled_col(ha, aproj, ap + 2 * A, ha, Ta * A, A, 9 * A, act_, stream);
        if (dbg_here) dump_dev(bp + "after_self_a.bin", ha, (size_t)Ta * A);

        // ---- text cross-attn (video): q from modded norm2, k/v from the statically modded tokens;
        // internal gate -> to_out -> * gate_text_q -> residual
        kernels::rmsnorm_zc(hv, zero_v_, nh, Tv, V, d_.eps, act_, stream);
        if (dbg_here) dump_dev(bp + "norm2.bin", nh, (size_t)Tv * V);
        prof.tick("video_cross_proj", [&] {
            kernels::ltx2_mod_ss_col(nh, p + 7 * V, p + 6 * V, nh, Tv * V, V, 9 * V, act_, stream);  // scale_text_q=p[7], shift_text_q=p[6]
            if (dbg_here) dump_dev(bp + "norm2_mod.bin", nh, (size_t)Tv * V);
            kernels::vision_linear_bias(nh, b.cross.q, b.cross.qb, vq, Tv, V, V, act_, stream);
            kernels::rmsnorm_standard(vq, b.cross.nqw, vq, Tv, V, d_.eps, act_, stream);
            if (dbg_here) dump_dev(bp + "cross_qn.bin", vq, (size_t)Tv * V);
            kernels::vision_linear_bias(vt2, b.cross.k, b.cross.kb, vtk, Nt, V, V, act_, stream);
            kernels::rmsnorm_standard(vtk, b.cross.nkw, vtk, Nt, V, d_.eps, act_, stream);
            if (dbg_here) dump_dev(bp + "cross_kn.bin", vtk, (size_t)Nt * V);
            kernels::vision_linear_bias(vt2, b.cross.v, b.cross.vb, vtv, Nt, V, V, act_, stream);
            if (dbg_here) dump_dev(bp + "cross_v.bin", vtv, (size_t)Nt * V);
            kernels::vision_linear_bias(nh, b.cross.gate, b.cross.gateb, vgate, Tv, d_.vheads, V, act_, stream);
        });
        // cross-attn applies the text mask when one is supplied (padded prompts); the unmasked
        // kernels match the bf16 golden's SDPA numerics more closely, so parity runs without it.
        prof.tick("attn_video_cross", [&] {
            if (in.text_mask != nullptr) {
                kernels::ltx2_attn_masked(vq, vtk, vtv, vattn, Tv, Nt, d_.vheads, d_.vhd, in.text_mask, stream);
            } else {
                kernels::pixtral_vision_attn_split(vq, vtk, vtv, vattn, Tv, Nt, d_.vheads, d_.vhd, vstride, vstride,
                                                   vstride, vstride, false, act_, stream, 0);
            }
        });
        if (dbg_here) dump_dev(bp + "cross_attn.bin", vattn, (size_t)Tv * V);
        prof.tick("video_cross_out", [&] {
            kernels::ltx2_head_gate(vattn, vgate, vattn, Tv, d_.vheads, d_.vhd, act_, stream);
            kernels::vision_linear_bias(vattn, b.cross.out, b.cross.outb, vproj, Tv, V, V, act_, stream);
            if (dbg_here) dump_dev(bp + "cross_proj.bin", vproj, (size_t)Tv * V);
            kernels::ltx2_add_scaled_col(hv, vproj, p + 8 * V, hv, Tv * V, V, 9 * V, act_, stream);  // h += gate_text_q * attn
            if (dbg_here) dump_dev(bp + "after_cross.bin", hv, (size_t)Tv * V);
        });

        // ---- text cross-attn (audio)
        kernels::rmsnorm_zc(ha, zero_a_, nah, Ta, A, d_.eps, act_, stream);
        kernels::ltx2_mod_ss_col(nah, ap + 7 * A, ap + 6 * A, nah, Ta * A, A, 9 * A, act_, stream);
        if (dbg_here) dump_dev(bp + "norm2_mod_a.bin", nah, (size_t)Ta * A);
        kernels::vision_linear_bias(nah, b.across.q, b.across.qb, aq, Ta, A, A, act_, stream);
        kernels::rmsnorm_standard(aq, b.across.nqw, aq, Ta, A, d_.eps, act_, stream);
        kernels::vision_linear_bias(at2, b.across.k, b.across.kb, atk, Nt, A, A, act_, stream);
        kernels::rmsnorm_standard(atk, b.across.nkw, atk, Nt, A, d_.eps, act_, stream);
        kernels::vision_linear_bias(at2, b.across.v, b.across.vb, atv, Nt, A, A, act_, stream);
        if (dbg_here) {
            dump_dev(bp + "cross_a_qn.bin", aq, (size_t)Ta * A);
            dump_dev(bp + "cross_a_kn.bin", atk, (size_t)Nt * A);
            dump_dev(bp + "cross_a_v.bin", atv, (size_t)Nt * A);
        }
        kernels::vision_linear_bias(nah, b.across.gate, b.across.gateb, agate, Ta, d_.aheads, A, act_, stream);
        prof.tick("attn_audio_cross", [&] {
            if (in.text_mask != nullptr) {
                kernels::ltx2_attn_masked(aq, atk, atv, aattn, Ta, Nt, d_.aheads, d_.ahd, in.text_mask, stream);
            } else {
                kernels::ltx2_attn_scalar(aq, atk, atv, aattn, Ta, Nt, d_.aheads, d_.ahd, stream);
            }
        });
        if (dbg_here) dump_dev(bp + "cross_a_attn.bin", aattn, (size_t)Ta * A);
        kernels::ltx2_head_gate(aattn, agate, aattn, Ta, d_.aheads, d_.ahd, act_, stream);
        kernels::vision_linear_bias(aattn, b.across.out, b.across.outb, aproj, Ta, A, A, act_, stream);
        if (dbg_here) dump_dev(bp + "cross_a_proj.bin", aproj, (size_t)Ta * A);
        kernels::ltx2_add_scaled_col(ha, aproj, ap + 8 * A, ha, Ta * A, A, 9 * A, act_, stream);
        if (dbg_here) dump_dev(bp + "after_cross_a.bin", ha, (size_t)Ta * A);

        // ---- a2v: video query (modded norm of h) x audio key/value (modded norm of a). The raw
        // norms stay in amodv/amoda; a2v and v2a each write their own mod into amv2/amoda2.
        kernels::rmsnorm_zc(hv, zero_v_, amodv, Tv, V, d_.eps, act_, stream);  // audio_to_video_norm
        kernels::rmsnorm_zc(ha, zero_a_, amoda, Ta, A, d_.eps, act_, stream);  // video_to_audio_norm
        uint16_t *amv2 = amv2_buf, *amoda2 = amoda2_buf;
        kernels::ltx2_mod_ss_col(amodv, cp, cp + V, amv2, Tv * V, V, 4 * V, act_, stream);  // a2v scale/shift
        kernels::ltx2_mod_ss_col(amoda, cqa, cqa + A, amoda2, Ta * A, A, 4 * A, act_, stream);
        if (dbg_here) {
            dump_dev(bp + "a2v_normv.bin", amv2, (size_t)Tv * V);
            dump_dev(bp + "a2v_norma.bin", amoda2, (size_t)Ta * A);
        }
        kernels::vision_linear_bias(amv2, b.a2v.q, b.a2v.qb, aq2, Tv, A, V, act_, stream);
        kernels::vision_linear_bias(amoda2, b.a2v.k, b.a2v.kb, ak2, Ta, A, A, act_, stream);
        kernels::vision_linear_bias(amoda2, b.a2v.v, b.a2v.vb, av2, Ta, A, A, act_, stream);
        kernels::rmsnorm_standard(aq2, b.a2v.nqw, aq2, Tv, A, d_.eps, act_, stream);
        kernels::rmsnorm_standard(ak2, b.a2v.nkw, ak2, Ta, A, d_.eps, act_, stream);
        if (dbg_here) {  // a2v q/k/v post-QK-norm (pre-rope) + v: compare vs golden attnop_a2v_{qn,kn,v}
            dump_dev(bp + "a2v_qn.bin", aq2, (size_t)Tv * A);
            dump_dev(bp + "a2v_kn.bin", ak2, (size_t)Ta * A);
            dump_dev(bp + "a2v_v.bin", av2, (size_t)Ta * A);
        }
        kernels::ltx2_rope_split(aq2, cos_cv, sin_cv, aq2r, Tv, d_.aheads, d_.ahd, act_, stream);
        kernels::ltx2_rope_split(ak2, cos_a, sin_a, ak2r, Ta, d_.aheads, d_.ahd, act_, stream);
        if (dbg_here) {  // a2v q/k post-rope
            dump_dev(bp + "a2v_qr.bin", aq2r, (size_t)Tv * A);
            dump_dev(bp + "a2v_kr.bin", ak2r, (size_t)Ta * A);
        }
        prof.tick("attn_a2v", [&] {
            kernels::pixtral_vision_attn_split(aq2r, ak2r, av2, aattn2, Tv, Ta, d_.aheads, d_.ahd, A, A, A, A, false,
                                               act_, stream, 1);
        });
        if (dbg_here) dump_dev(bp + "a2v_attn.bin", aattn2, (size_t)Tv * A);  // pre-head-gate
        kernels::vision_linear_bias(amv2, b.a2v.gate, b.a2v.gateb, vgate, Tv, d_.aheads, V, act_, stream);
        kernels::ltx2_head_gate(aattn2, vgate, aattn2, Tv, d_.aheads, d_.ahd, act_, stream);
        kernels::vision_linear_bias(aattn2, b.a2v.out, b.a2v.outb, avproj, Tv, V, A, act_, stream);
        if (dbg_here) dump_dev(bp + "a2v_proj.bin", avproj, (size_t)Tv * V);
        kernels::ltx2_add_scaled(hv, avproj, cgbuf_v, hv, Tv * V, act_, stream);  // gate = a2vtable[4] + temb_ca_gate
        if (dbg_here) dump_dev(bp + "after_a2v.bin", hv, (size_t)Tv * V);

        // ---- v2a: audio query x video key/value (the same raw norms, modded with the v2a params)
        kernels::ltx2_mod_ss_col(amodv, cp + 2 * V, cp + 3 * V, amv2, Tv * V, V, 4 * V, act_, stream);
        kernels::ltx2_mod_ss_col(amoda, cqa + 2 * A, cqa + 3 * A, amoda2, Ta * A, A, 4 * A, act_, stream);
        if (dbg_here) {  // v2a modded norms: compare vs golden attnop_v2a_{normv,norma}
            dump_dev(bp + "v2a_normv.bin", amv2, (size_t)Tv * V);
            dump_dev(bp + "v2a_norma.bin", amoda2, (size_t)Ta * A);
        }
        kernels::vision_linear_bias(amoda2, b.v2a.q, b.v2a.qb, avq2, Ta, A, A, act_, stream);
        kernels::vision_linear_bias(amv2, b.v2a.k, b.v2a.kb, avk2, Tv, A, V, act_, stream);
        kernels::vision_linear_bias(amv2, b.v2a.v, b.v2a.vb, avv2, Tv, A, V, act_, stream);
        kernels::rmsnorm_standard(avq2, b.v2a.nqw, avq2, Ta, A, d_.eps, act_, stream);
        kernels::rmsnorm_standard(avk2, b.v2a.nkw, avk2, Tv, A, d_.eps, act_, stream);
        if (dbg_here) {  // v2a q/k/v post-QK-norm (pre-rope) + v: compare vs golden attnop_v2a_{qn,kn,v}
            dump_dev(bp + "v2a_qn.bin", avq2, (size_t)Ta * A);
            dump_dev(bp + "v2a_kn.bin", avk2, (size_t)Tv * A);
            dump_dev(bp + "v2a_v.bin", avv2, (size_t)Tv * A);
        }
        kernels::ltx2_rope_split(avq2, cos_a, sin_a, avq2r, Ta, d_.aheads, d_.ahd, act_, stream);
        kernels::ltx2_rope_split(avk2, cos_cv, sin_cv, avk2r, Tv, d_.aheads, d_.ahd, act_, stream);
        if (dbg_here) {  // v2a q/k post-rope
            dump_dev(bp + "v2a_qr.bin", avq2r, (size_t)Ta * A);
            dump_dev(bp + "v2a_kr.bin", avk2r, (size_t)Tv * A);
        }
        prof.tick("attn_v2a", [&] {
            kernels::pixtral_vision_attn_split(avq2r, avk2r, avv2, aattn3, Ta, Tv, d_.aheads, d_.ahd, A, A, A, A,
                                               false, act_, stream, 1);
        });
        if (dbg_here) dump_dev(bp + "v2a_attn.bin", aattn3, (size_t)Ta * A);  // pre-head-gate
        kernels::vision_linear_bias(amoda2, b.v2a.gate, b.v2a.gateb, agate, Ta, d_.aheads, A, act_, stream);
        kernels::ltx2_head_gate(aattn3, agate, aattn3, Ta, d_.aheads, d_.ahd, act_, stream);
        kernels::vision_linear_bias(aattn3, b.v2a.out, b.v2a.outb, avproj2, Ta, A, A, act_, stream);
        if (dbg_here) dump_dev(bp + "v2a_proj.bin", avproj2, (size_t)Ta * A);
        kernels::ltx2_add_scaled(ha, avproj2, cgbuf_a, ha, Ta * A, act_, stream);  // gate = aa2vtable[4] + temb_ca_gate
        if (dbg_here) dump_dev(bp + "after_v2a.bin", ha, (size_t)Ta * A);

        // ---- ff
        prof.tick("glue_ff_norm", [&] {
            kernels::rmsnorm_zc(hv, zero_v_, nh, Tv, V, d_.eps, act_, stream);
            if (dbg_here) dump_dev(bp + "ff_norm.bin", nh, (size_t)Tv * V);
            kernels::ltx2_mod_ss_col(nh, p + 4 * V, p + 3 * V, nh, Tv * V, V, 9 * V, act_, stream);
            if (dbg_here) dump_dev(bp + "ff_mod.bin", nh, (size_t)Tv * V);
        });
        prof.tick("ff_video", [&] {
            kernels::linear_bf16w_wmma(nh, b.ff1, ffv, Tv, d_.vff, V, act_, act_, stream, true);
            if (dbg_here) dump_dev(bp + "ff_gelu.bin", ffv, (size_t)Tv * d_.vff);
            kernels::linear_bf16w_wmma(ffv, b.ff2, nh, Tv, V, d_.vff, act_, act_, stream);
        });
        if (dbg_here) dump_dev(bp + "ff_w2.bin", nh, (size_t)Tv * V);
        kernels::ltx2_add_scaled_col(hv, nh, p + 5 * V, hv, Tv * V, V, 9 * V, act_, stream);

        kernels::rmsnorm_zc(ha, zero_a_, nah, Ta, A, d_.eps, act_, stream);
        kernels::ltx2_mod_ss_col(nah, ap + 4 * A, ap + 3 * A, nah, Ta * A, A, 9 * A, act_, stream);
        prof.tick("ff_audio", [&] {
            kernels::vision_linear_bias(nah, b.aff1, b.aff1b, ffa, Ta, d_.aff, A, act_, stream);
            kernels::vision_gelu(ffa, Ta * d_.aff, kernels::VisionGelu::Tanh, act_, stream);
            kernels::vision_linear_bias(ffa, b.aff2, b.aff2b, nah, Ta, A, d_.aff, act_, stream);
        });
        kernels::ltx2_add_scaled_col(ha, nah, ap + 5 * A, ha, Ta * A, A, 9 * A, act_, stream);
        if (dbg_here) {
            dump_dev(bp + "after_ff.bin", hv, (size_t)Tv * V);
            dump_dev(bp + "after_ff_a.bin", ha, (size_t)Ta * A);
        }

        dump_dev(bn + "_video_hidden.bin", hv, (size_t)Tv * V);
        dump_dev(bn + "_audio_hidden.bin", ha, (size_t)Ta * A);
    }

    // ---- tail: LayerNorm + final modulation + proj_out
    kernels::layernorm_f32(hv, ones_v_, zero_ln_, nh, Tv, V, d_.eps, act_, act_, stream);
    kernels::ltx2_mod_add2(emb_v, final_table_, fv, Tv, 2, V, act_, stream);
    kernels::ltx2_mod_ss_col(nh, fv + V, fv, nh, Tv * V, V, 2 * V, act_, stream);
    kernels::vision_linear_bias(nh, proj_out_w_, proj_out_b_, in.out_vid, Tv, CH, V, act_, stream);

    kernels::layernorm_f32(ha, ones_a_, zero_a_, nah, Ta, A, d_.eps, act_, act_, stream);
    kernels::ltx2_mod_add2(emb_a, afinal_table_, fa, Ta, 2, A, act_, stream);
    kernels::ltx2_mod_ss_col(nah, fa + A, fa, nah, Ta * A, A, 2 * A, act_, stream);
    kernels::vision_linear_bias(nah, aproj_out_w_, aproj_out_b_, in.out_aud, Ta, CH, A, act_, stream);

    dump_dev("final_video.bin", in.out_vid, (size_t)Tv * CH);
    dump_dev("final_audio.bin", in.out_aud, (size_t)Ta * CH);
}

}  // namespace strix
