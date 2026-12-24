#include "runtime/flux2_gen.hpp"

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/dit_adaln.hpp"
#include "kernels/dit_rope.hpp"
#include "kernels/linear_wmma.hpp"
#include "kernels/norm.hpp"
#include "kernels/swiglu.hpp"
#include "kernels/vision.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/flux2_txt.hpp"  // kFlux2TxtMaxSeq (the conditioning-length cap)

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>

namespace strix {

namespace {

uint16_t rtne_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

std::vector<int64_t> parse_axes(const std::string &s) {
    std::vector<int64_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) out.push_back(std::stoll(item));
    return out;
}

// The initial noise: N(0, 1) over [n] BF16, seeded (the house init_noise pattern). A fixed seed makes
// samples reproducible; the exact draws differ from torch's RNG, which only changes which sample of
// the prompt is rendered. Parity runs inject the reference's latents via Flux2GenOptions instead.
void init_noise_bf16(std::vector<uint16_t> &x, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (auto &v : x) v = f32_to_bf16_bits(dist(rng));
}

// Parity debugging: STRIX_FLUX2_DBG=<dir> dumps intermediate device tensors (BF16 raw bits, one
// file per tensor) for stage-by-stage comparison against the diffusers golden (the golden side's
// hooks live in tools/gold_flux2_gen.py --dump-int; tools/cmp_flux2_dbg.py compares the two).
// The dumps are blocking hipMemcpys on the caller's stream, so they see the forward's state.
void flux2_dbg_dump(const std::string &dir, const std::string &name, const void *dev, size_t bytes,
                    hipStream_t stream) {
    std::vector<uint8_t> host(bytes);
    STRIX_HIP_CHECK(hipMemcpy(host.data(), dev, bytes, hipMemcpyDeviceToHost), "flux2 dbg: readback", name.c_str());
    const std::string path = dir + "/" + name;
    FILE *f = std::fopen(path.c_str(), "wb");
    STRIX_CHECK(f != nullptr, "flux2 dbg: cannot open", path.c_str());
    std::fwrite(host.data(), 1, bytes, f);
    std::fclose(f);
}

}  // namespace

void flux2_euler_update(std::vector<uint16_t> &x, const std::vector<uint16_t> &v, float dt) {
    STRIX_CHECK(x.size() == v.size(), "flux2_euler_update: size mismatch", x.size(), " vs ", v.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const float vf = bf16_bits_to_f32(v[i]);
        const uint16_t vb = f32_to_bf16_bits(dt * vf);
        const float xf = bf16_bits_to_f32(x[i]);
        x[i] = f32_to_bf16_bits(xf + bf16_bits_to_f32(vb));
    }
}

Flux2Gen::Flux2Gen(const std::string &path, kernels::Act act) : path_(path), act_(act) {
    const char *fn0 = "Flux2Gen";
    STRIX_CHECK(act == kernels::Act::BF16, fn0, ": the FLUX.2 DiT forward is BF16-only (act=", (int)act, ")");
    w_ = std::make_unique<FafDevice>(path, 8);
    const FafFile &f = w_->file();
    const char *fn = "Flux2Gen";

    // Metadata (the converter writes it).
    const std::string patch = f.meta("patch_size");
    STRIX_CHECK(patch == "1", fn, ": patch_size=", patch, ", expected 1 (the DiT patchifies nothing)");
    const std::string guidance = f.meta("guidance_embeds");
    STRIX_CHECK(guidance == "false" || guidance == "0", fn, ": guidance_embeds=", guidance,
                " - this class implements the distilled no-guidance path only");
    dims_.hidden = std::stoll(f.meta("hidden"));
    dims_.heads = std::stoll(f.meta("heads"));
    dims_.head_dim = std::stoll(f.meta("head_dim"));
    dims_.inter = std::stoll(f.meta("mlp"));
    dims_.double_layers = std::stoll(f.meta("num_layers"));
    dims_.single_layers = std::stoll(f.meta("num_single_layers"));
    dims_.in_ch = std::stoll(f.meta("in_channels"));
    dims_.joint_dim = std::stoll(f.meta("joint_attention_dim"));
    dims_.t_dim = std::stoll(f.meta("timestep_guidance_channels"));
    dims_.eps = std::stof(f.meta("eps"));
    dims_.rope_theta = std::stof(f.meta("rope_theta"));
    const std::vector<int64_t> axes = parse_axes(f.meta("axes_dims_rope"));
    STRIX_CHECK(axes.size() == 4, fn, ": axes_dims_rope=", f.meta("axes_dims_rope"), ", expected four axis dims");
    for (int i = 0; i < 4; ++i) {
        dims_.axes[i] = axes[i];
        STRIX_CHECK(axes[i] % 2 == 0, fn, ": axes_dims_rope[", i, "]=", axes[i], " must be even");
    }
    const int64_t pairs = (axes[0] + axes[1] + axes[2] + axes[3]) / 2;
    STRIX_CHECK(pairs == dims_.head_dim / 2, fn, ": rope axes sum to ", pairs * 2, " dims, head_dim=", dims_.head_dim);

    // Shapes, checked against the metadata as we go (bf16() throws, naming the tensor).
    const int64_t H = dims_.hidden;
    x_in_w_ = w_->bf16("x_embedder", {H, dims_.in_ch});
    ctx_w_ = w_->bf16("context_embedder", {H, dims_.joint_dim});
    po_w_ = w_->bf16("proj_out", {dims_.in_ch, H});
    no_w_ = w_->bf16("norm_out.linear", {2 * H, H});
    mod_img_w_ = w_->bf16("double_stream_modulation_img.linear", {6 * H, H});
    mod_txt_w_ = w_->bf16("double_stream_modulation_txt.linear", {6 * H, H});
    mod_single_w_ = w_->bf16("single_stream_modulation.linear", {3 * H, H});
    t1_w_ = w_->bf16("time_guidance_embed.timestep_embedder.linear_1", {H, dims_.t_dim});
    t2_w_ = w_->bf16("time_guidance_embed.timestep_embedder.linear_2", {H, H});

    doubles_.resize(dims_.double_layers);
    for (int64_t b = 0; b < dims_.double_layers; ++b) {
        const std::string P = "transformer_blocks." + std::to_string(b) + ".";
        PerDouble &l = doubles_[b];
        l.qkv = w_->bf16(P + "attn.qkv", {3 * H, H});
        l.add_qkv = w_->bf16(P + "attn.add_qkv", {3 * H, H});
        l.to_out = w_->bf16(P + "attn.to_out", {H, H});
        l.to_add_out = w_->bf16(P + "attn.to_add_out", {H, H});
        l.norm_q = upload_wide(P + "attn.norm_q", dims_.head_dim);
        l.norm_k = upload_wide(P + "attn.norm_k", dims_.head_dim);
        l.norm_added_q = upload_wide(P + "attn.norm_added_q", dims_.head_dim);
        l.norm_added_k = upload_wide(P + "attn.norm_added_k", dims_.head_dim);
        l.ff_in = w_->bf16(P + "ff.linear_in", {2 * dims_.inter, H});
        l.ff_out = w_->bf16(P + "ff.linear_out", {H, dims_.inter});
        l.ffc_in = w_->bf16(P + "ff_context.linear_in", {2 * dims_.inter, H});
        l.ffc_out = w_->bf16(P + "ff_context.linear_out", {H, dims_.inter});
    }
    singles_.resize(dims_.single_layers);
    for (int64_t b = 0; b < dims_.single_layers; ++b) {
        const std::string P = "single_transformer_blocks." + std::to_string(b) + ".";
        PerSingle &l = singles_[b];
        l.qkv_mlp = w_->bf16(P + "attn.to_qkv_mlp_proj", {3 * H + 2 * dims_.inter, H});
        l.to_out = w_->bf16(P + "attn.to_out", {H, H + dims_.inter});
        l.norm_q = upload_wide(P + "attn.norm_q", dims_.head_dim);
        l.norm_k = upload_wide(P + "attn.norm_k", dims_.head_dim);
    }

    // The 4-axis rope frequencies in the reference's pair order [T | H | W | L]: Flux2PosEmbed
    // cats the per-axis cos/sin in ids-column order (T, H, W, L; axes_dims_rope 32/32/32/32 -> 16
    // pairs each), so the head's pair p rotates elements (2p, 2p+1) with the T freq for p < 16,
    // H for 16 <= p < 32, W for 32 <= p < 48, L for p >= 48. The T axis sits at position 0 for
    // every token, so its pairs are the identity - zero frequencies (pos-agnostic). dit_norm_rope
    // takes 3 position axes over contiguous pair segments: axis0 = pairs [0, T+H) carries the
    // T-identity pairs and the H pairs together, sharing pos3[0] = the H position (the identity
    // pairs ignore it); axis1 = W, axis2 = L.
    std::vector<float> inv_freq(dims_.head_dim / 2, 0.0f);
    {
        int64_t j = dims_.axes[0] / 2;  // the T axis: zero frequencies (identity rotation)
        for (int a = 1; a < 4; ++a) {
            const int64_t half = axes[a] / 2;
            for (int64_t i = 0; i < half; ++i)
                inv_freq[j++] = std::pow(dims_.rope_theta, -2.0f * (float)i / (float)axes[a]);
        }
        STRIX_CHECK(j == dims_.head_dim / 2, fn, ": inv_freq fill ", j, " of ", dims_.head_dim / 2);
    }
    inv_freq_ = DeviceBuffer<float>::from_host(inv_freq, "flux2 dit inv_freq");

    // layernorm_f32 wants real gain/bias pointers; the DiT's LNs are affine-free.
    std::vector<float> ones(H, 1.0f), zeros(H, 0.0f);
    ln_ones_ = DeviceBuffer<float>::from_host(ones, "flux2 dit ln ones");
    ln_zeros_ = DeviceBuffer<float>::from_host(zeros, "flux2 dit ln zeros");
}

float *Flux2Gen::upload_wide(const std::string &name, int64_t n) {
    const char *fn = "Flux2Gen::upload_wide";
    const uint16_t *bits = w_->bf16(name, {n});
    DeviceBuffer<float> buf = DeviceBuffer<float>::from_host(read_back_wide(bits, n, fn), name);
    float *p = buf.get();
    widened_.push_back(std::move(buf));
    return p;
}

std::vector<float> Flux2Gen::read_back_wide(const uint16_t *dev_bits, int64_t n, const char *fn) {
    std::vector<uint16_t> bits(n);
    STRIX_HIP_CHECK(hipMemcpy(bits.data(), dev_bits, (size_t)n * 2, hipMemcpyDeviceToHost), fn, ": read back ", n,
                    " bf16");
    std::vector<float> out(n);
    for (int64_t j = 0; j < n; ++j) {
        uint32_t u = (uint32_t)bits[j] << 16;
        std::memcpy(&out[j], &u, 4);
    }
    return out;
}

void Flux2ScratchBuffers::ensure(const Flux2Gen &V, int64_t rows) {
    const auto &D = V.dims();
    if (rows_ == rows && x.size() == (size_t)rows * D.hidden * 2 &&
        qkvm.size() == (size_t)rows * (3 * D.hidden + 2 * D.inter) * 2)
        return;
    rows_ = rows;
    const size_t es = 2;  // BF16 only (the DiT forward is BF16; F32 would need the act plumbed through)
    x = DeviceBuffer<uint8_t>((size_t)rows * D.hidden * es, "flux2 dit x");
    ln = DeviceBuffer<uint8_t>((size_t)rows * D.hidden * es, "flux2 dit ln");
    attn = DeviceBuffer<uint8_t>((size_t)rows * D.hidden * es, "flux2 dit attn");
    proj = DeviceBuffer<uint8_t>((size_t)rows * D.hidden * es, "flux2 dit proj");
    qkv = DeviceBuffer<uint8_t>((size_t)rows * 3 * D.hidden * es, "flux2 dit qkv");
    gu = DeviceBuffer<uint8_t>((size_t)rows * 2 * D.inter * es, "flux2 dit gu");
    h = DeviceBuffer<uint8_t>((size_t)rows * D.inter * es, "flux2 dit h");
    qkvm = DeviceBuffer<uint8_t>((size_t)rows * (3 * D.hidden + 2 * D.inter) * es, "flux2 dit qkvm");
    cat = DeviceBuffer<uint8_t>((size_t)rows * (D.hidden + D.inter) * es, "flux2 dit cat");
    temb1 = DeviceBuffer<uint8_t>((size_t)D.hidden * es, "flux2 dit temb1");
    temb2 = DeviceBuffer<uint8_t>((size_t)D.hidden * es, "flux2 dit temb2");
    mod_img = DeviceBuffer<uint8_t>((size_t)6 * D.hidden * es, "flux2 dit mod_img");
    mod_txt = DeviceBuffer<uint8_t>((size_t)6 * D.hidden * es, "flux2 dit mod_txt");
    mod_single = DeviceBuffer<uint8_t>((size_t)3 * D.hidden * es, "flux2 dit mod_single");
    no_scale = DeviceBuffer<uint8_t>((size_t)2 * D.hidden * es, "flux2 dit no_scale");
    sin_emb = DeviceBuffer<uint8_t>((size_t)D.t_dim * es, "flux2 dit sin_emb");
    pos3 = DeviceBuffer<int64_t>((size_t)rows * 3, "flux2 dit pos3");
}

void Flux2Gen::forward(const Flux2GenStep &step, int64_t grid_h, int64_t grid_w, const Flux2Scratch &scratch,
                       hipStream_t stream) const {
    const char *fn = "Flux2Gen::forward";
    const int64_t H = dims_.hidden, heads = dims_.heads, hd = dims_.head_dim, inter = dims_.inter;
    const int64_t l_img = grid_h * grid_w;
    const int64_t P = step.txt_len;
    const int64_t rows = P + l_img;
    constexpr int64_t es = 2;  // BF16
    STRIX_CHECK(step.latents != nullptr && step.noise_pred != nullptr && step.txt_emb != nullptr, fn,
                ": null latents/noise_pred/txt_emb");
    STRIX_CHECK(P >= 1 && P <= kFlux2TxtMaxSeq, fn, ": txt_len ", P);
    STRIX_CHECK(grid_h >= 1 && grid_w >= 1, fn, ": grid ", grid_h, "x", grid_w);
    const char *dbg_dir = std::getenv("STRIX_FLUX2_DBG");
    const bool dbg = dbg_dir != nullptr && dbg_dir[0] != '\0';

    // ---- timestep: sigma -> the reference's bf16(t)/1000/*1000 chain -> the 256-wide sinusoid
    // (cos|sin, max_period 10000, downscale_freq_shift 0) -> the two bias-free linears -> temb;
    // silu(temb) then feeds every modulation head and norm_out.
    {
        const float t_ref = step.timestep * 1000.0f;
        const uint16_t b1 = rtne_to_bf16(t_ref);
        const uint16_t b2 = rtne_to_bf16(bf16_bits_to_f32(b1) / 1000.0f);
        const uint16_t b3 = rtne_to_bf16(bf16_bits_to_f32(b2) * 1000.0f);
        const float t = bf16_bits_to_f32(b3);
        const int64_t half = dims_.t_dim / 2;
        std::vector<uint8_t> host((size_t)dims_.t_dim * es);
        for (int64_t j = 0; j < half; ++j) {
            const float args = t * std::exp(-std::log(10000.0f) * (float)j / (float)half);
            const uint16_t bc = rtne_to_bf16(std::cos(args)), bs = rtne_to_bf16(std::sin(args));
            std::memcpy(host.data() + j * es, &bc, 2);
            std::memcpy(host.data() + (half + j) * es, &bs, 2);
        }
        STRIX_HIP_CHECK(hipMemcpy(scratch.sin_emb, host.data(), host.size(), hipMemcpyHostToDevice), fn,
                        ": sin_emb upload");
        kernels::linear_bf16w_wmma(scratch.sin_emb, t1_w_, scratch.temb1, 1, H, dims_.t_dim, act_, act_, stream);
        kernels::act_silu(scratch.temb1, H, act_, stream);
        kernels::linear_bf16w_wmma(scratch.temb1, t2_w_, scratch.temb2, 1, H, H, act_, act_, stream);
        kernels::act_silu(scratch.temb2, H, act_, stream);  // temb2 is now silu(temb)
        kernels::linear_bf16w_wmma(scratch.temb2, mod_img_w_, scratch.mod_img, 1, 6 * H, H, act_, act_, stream);
        kernels::linear_bf16w_wmma(scratch.temb2, mod_txt_w_, scratch.mod_txt, 1, 6 * H, H, act_, act_, stream);
        kernels::linear_bf16w_wmma(scratch.temb2, mod_single_w_, scratch.mod_single, 1, 3 * H, H, act_, act_, stream);
        kernels::linear_bf16w_wmma(scratch.temb2, no_w_, scratch.no_scale, 1, 2 * H, H, act_, act_, stream);
        if (dbg) {
            flux2_dbg_dump(dbg_dir, "sin_emb.bin", scratch.sin_emb, (size_t)dims_.t_dim * es, stream);
            flux2_dbg_dump(dbg_dir, "temb.bin", scratch.temb2, (size_t)H * es, stream);  // silu(temb)
            flux2_dbg_dump(dbg_dir, "mod_img.bin", scratch.mod_img, (size_t)6 * H * es, stream);
            flux2_dbg_dump(dbg_dir, "mod_txt.bin", scratch.mod_txt, (size_t)6 * H * es, stream);
            flux2_dbg_dump(dbg_dir, "mod_single.bin", scratch.mod_single, (size_t)3 * H * es, stream);
            flux2_dbg_dump(dbg_dir, "no_scale.bin", scratch.no_scale, (size_t)2 * H * es, stream);
        }
    }

    // ---- rope positions (host-built, uploaded): text rows (0, 0, l); image rows (h, w, 0).
    // dit_norm_rope's axes: pos3[0] drives the T-identity + H pairs (the constructor's inv_freq
    // layout), pos3[1] the W pairs, pos3[2] the L pairs.
    {
        std::vector<int64_t> pos3((size_t)rows * 3);
        for (int64_t p = 0; p < P; ++p) pos3[p * 3 + 2] = p;
        for (int64_t r = 0; r < l_img; ++r) {
            const int64_t o = (P + r) * 3;
            pos3[o] = r / grid_w;
            pos3[o + 1] = r % grid_w;
        }
        STRIX_HIP_CHECK(hipMemcpy(scratch.pos3, pos3.data(), (size_t)rows * 3 * sizeof(int64_t),
                                  hipMemcpyHostToDevice),
                        fn, ": pos3 upload");
    }

    // ---- inputs: context_embedder (txt rows) then x_embedder (img rows) into the joint stream.
    kernels::linear_bf16w_wmma(step.txt_emb, ctx_w_, scratch.x, P, H, dims_.joint_dim, act_, act_, stream);
    kernels::linear_bf16w_wmma(step.latents, x_in_w_, (uint8_t *)scratch.x + (size_t)P * H * es, l_img, H, dims_.in_ch,
                               act_, act_, stream);
    if (dbg) flux2_dbg_dump(dbg_dir, "x_emb.bin", scratch.x, (size_t)rows * H * es, stream);

    const uint8_t *mod_img = (const uint8_t *)scratch.mod_img;
    const uint8_t *mod_txt = (const uint8_t *)scratch.mod_txt;
    const uint8_t *mod_single = (const uint8_t *)scratch.mod_single;
    const uint8_t *no_scale = (const uint8_t *)scratch.no_scale;
    // dit_norm_rope segment boundaries over the 64 pairs: axis0 = T-identity + H, axis1 = W,
    // axis2 = L (the constructor's inv_freq layout; the T pairs are pos-agnostic at zero freq).
    const int64_t rope_a0 = (dims_.axes[0] + dims_.axes[1]) / 2;
    const int64_t rope_a1 = dims_.axes[2] / 2;

    // ---- the double blocks: per-stream LN + adaLN (shift_msa/scale_msa), per-stream qkv
    // (add_qkv for txt), per-stream QK-norm + rope, FULL joint attention, to_add_out (txt) /
    // to_out (img), plain gate residual; then per-stream LN + adaLN (shift_mlp/scale_mlp),
    // per-stream SwiGLU FF, gate residual.
    for (int64_t b = 0; b < dims_.double_layers; ++b) {
        const PerDouble &l = doubles_[b];
        const uint8_t *qkv = (const uint8_t *)scratch.qkv;

        kernels::layernorm_f32(scratch.x, ln_ones_.get(), ln_zeros_.get(), scratch.ln, rows, H, dims_.eps, act_, act_,
                               stream);
        kernels::flux2_modulate(scratch.ln, (const uint16_t *)mod_txt, (const uint16_t *)(mod_txt + H * es),
                                (const uint16_t *)mod_img, (const uint16_t *)(mod_img + H * es), scratch.ln, P, rows, H, act_, stream);
        if (dbg && b == 0) flux2_dbg_dump(dbg_dir, "b0_ln_msa.bin", scratch.ln, (size_t)rows * H * es, stream);
        kernels::linear_bf16w_wmma(scratch.ln, l.add_qkv, scratch.qkv, P, 3 * H, H, act_, act_, stream);
        kernels::linear_bf16w_wmma((const uint8_t *)scratch.ln + (size_t)P * H * es, l.qkv,
                                   (uint8_t *)scratch.qkv + (size_t)P * 3 * H * es, l_img, 3 * H, H, act_, act_,
                                   stream);
        if (dbg && b == 0) flux2_dbg_dump(dbg_dir, "b0_qkv_pre.bin", scratch.qkv, (size_t)rows * 3 * H * es, stream);
        kernels::dit_norm_rope(scratch.qkv, l.norm_added_q, scratch.qkv, P, heads, hd, dims_.eps, scratch.pos3,
                               inv_freq_.get(), rope_a0, rope_a1, 3 * H, 3 * H, act_, stream);
        kernels::dit_norm_rope((const uint8_t *)scratch.qkv + (size_t)P * 3 * H * es, l.norm_q,
                               (uint8_t *)scratch.qkv + (size_t)P * 3 * H * es, l_img, heads, hd, dims_.eps,
                               scratch.pos3 + P * 3, inv_freq_.get(), rope_a0, rope_a1, 3 * H, 3 * H, act_, stream);
        kernels::dit_norm_rope(qkv + H * es, l.norm_added_k, (uint8_t *)qkv + H * es, P, heads, hd, dims_.eps,
                               scratch.pos3, inv_freq_.get(), rope_a0, rope_a1, 3 * H, 3 * H, act_, stream);
        kernels::dit_norm_rope(qkv + (size_t)P * 3 * H * es + H * es, l.norm_k,
                               (uint8_t *)qkv + (size_t)P * 3 * H * es + H * es, l_img, heads, hd, dims_.eps,
                               scratch.pos3 + P * 3, inv_freq_.get(), rope_a0, rope_a1, 3 * H, 3 * H, act_, stream);
        if (dbg && b == 0) flux2_dbg_dump(dbg_dir, "b0_qkv_rope.bin", scratch.qkv, (size_t)rows * 3 * H * es, stream);

        kernels::pixtral_vision_attn_split(scratch.qkv, qkv + H * es, qkv + 2 * H * es, scratch.attn, rows, rows,
                                           heads, hd, 3 * H, 3 * H, 3 * H, H, false, act_, stream);
        if (dbg && b == 0) flux2_dbg_dump(dbg_dir, "b0_attn.bin", scratch.attn, (size_t)rows * H * es, stream);
        kernels::linear_bf16w_wmma(scratch.attn, l.to_add_out, scratch.proj, P, H, H, act_, act_, stream);
        kernels::linear_bf16w_wmma((const uint8_t *)scratch.attn + (size_t)P * H * es, l.to_out,
                                   (uint8_t *)scratch.proj + (size_t)P * H * es, l_img, H, H, act_, act_, stream);
        if (dbg && b == 0) flux2_dbg_dump(dbg_dir, "b0_proj_msa.bin", scratch.proj, (size_t)rows * H * es, stream);
        kernels::flux2_gate_residual(scratch.x, scratch.proj, (const uint16_t *)(mod_txt + 2 * H * es), (const uint16_t *)(mod_img + 2 * H * es), scratch.x, P, rows, H, act_, stream);
        if (dbg && b == 0) flux2_dbg_dump(dbg_dir, "b0_x_msa.bin", scratch.x, (size_t)rows * H * es, stream);

        kernels::layernorm_f32(scratch.x, ln_ones_.get(), ln_zeros_.get(), scratch.ln, rows, H, dims_.eps, act_, act_,
                               stream);
        kernels::flux2_modulate(scratch.ln, (const uint16_t *)(mod_txt + 3 * H * es),
                                (const uint16_t *)(mod_txt + 4 * H * es), (const uint16_t *)(mod_img + 3 * H * es),
                                (const uint16_t *)(mod_img + 4 * H * es), scratch.ln, P, rows, H, act_, stream);
        if (dbg && b == 0) flux2_dbg_dump(dbg_dir, "b0_ln_mlp.bin", scratch.ln, (size_t)rows * H * es, stream);
        kernels::linear_bf16w_wmma(scratch.ln, l.ffc_in, scratch.gu, P, 2 * inter, H, act_, act_, stream);
        kernels::linear_bf16w_wmma((const uint8_t *)scratch.ln + (size_t)P * H * es, l.ff_in,
                                   (uint8_t *)scratch.gu + (size_t)P * 2 * inter * es, l_img, 2 * inter, H, act_,
                                   act_, stream);
        kernels::swiglu(scratch.gu, scratch.h, P, inter, act_, stream);
        kernels::swiglu((const uint8_t *)scratch.gu + (size_t)P * 2 * inter * es,
                        (uint8_t *)scratch.h + (size_t)P * inter * es, l_img, inter, act_, stream);
        kernels::linear_bf16w_wmma(scratch.h, l.ffc_out, scratch.proj, P, H, inter, act_, act_, stream);
        kernels::linear_bf16w_wmma((const uint8_t *)scratch.h + (size_t)P * inter * es, l.ff_out,
                                   (uint8_t *)scratch.proj + (size_t)P * H * es, l_img, H, inter, act_, act_, stream);
        if (dbg && b == 0) flux2_dbg_dump(dbg_dir, "b0_proj_ff.bin", scratch.proj, (size_t)rows * H * es, stream);
        kernels::flux2_gate_residual(scratch.x, scratch.proj, (const uint16_t *)(mod_txt + 5 * H * es), (const uint16_t *)(mod_img + 5 * H * es), scratch.x, P, rows, H, act_, stream);
        if (dbg)
            flux2_dbg_dump(dbg_dir, "x_dbl" + std::to_string(b) + ".bin", scratch.x, (size_t)rows * H * es, stream);
    }

    // ---- the single blocks: one shared LN + adaLN over the joint stream, the fused qkv+mlp
    // projection, QK-norm + rope, full attention into the [attn | mlp] cat buffer (the swiglu
    // result written in place), the fused to_out, the gate residual.
    for (int64_t b = 0; b < dims_.single_layers; ++b) {
        const PerSingle &l = singles_[b];
        const int64_t qts = 3 * H + 2 * inter;
        const uint8_t *qkvm = (const uint8_t *)scratch.qkvm;

        kernels::layernorm_f32(scratch.x, ln_ones_.get(), ln_zeros_.get(), scratch.ln, rows, H, dims_.eps, act_, act_,
                               stream);
        kernels::flux2_modulate(scratch.ln, (const uint16_t *)mod_single, (const uint16_t *)(mod_single + H * es),
                                (const uint16_t *)mod_single, (const uint16_t *)(mod_single + H * es), scratch.ln, 0, rows, H, act_, stream);
        kernels::linear_bf16w_wmma(scratch.ln, l.qkv_mlp, scratch.qkvm, rows, qts, H, act_, act_, stream);
        kernels::dit_norm_rope(scratch.qkvm, l.norm_q, scratch.qkvm, rows, heads, hd, dims_.eps, scratch.pos3,
                               inv_freq_.get(), rope_a0, rope_a1, qts, qts, act_, stream);
        kernels::dit_norm_rope(qkvm + H * es, l.norm_k, (uint8_t *)qkvm + H * es, rows, heads, hd, dims_.eps,
                               scratch.pos3, inv_freq_.get(), rope_a0, rope_a1, qts, qts, act_, stream);
        kernels::pixtral_vision_attn_split(scratch.qkvm, qkvm + H * es, qkvm + 2 * H * es, scratch.cat, rows, rows,
                                           heads, hd, qts, qts, qts, H + inter, false, act_, stream);
        kernels::swiglu_strided(qkvm + 3 * H * es, qts, (uint8_t *)scratch.cat + (size_t)H * es, H + inter, rows, inter,
                                act_, stream);
        kernels::linear_bf16w_wmma(scratch.cat, l.to_out, scratch.proj, rows, H, H + inter, act_, act_, stream);
        kernels::flux2_gate_residual(scratch.x, scratch.proj, (const uint16_t *)(mod_single + 2 * H * es),
                                     (const uint16_t *)(mod_single + 2 * H * es), scratch.x, 0, rows, H, act_, stream);
        if (dbg)
            flux2_dbg_dump(dbg_dir, "x_sgl" + std::to_string(b) + ".bin", scratch.x, (size_t)rows * H * es, stream);
    }

    // ---- out: norm_out (LN -> (1+scale)*x + shift, scale first per AdaLayerNormContinuous's
    // chunk) on the image rows, then proj_out.
    kernels::layernorm_f32((const uint8_t *)scratch.x + (size_t)P * H * es, ln_ones_.get(), ln_zeros_.get(),
                           scratch.ln, l_img, H, dims_.eps, act_, act_, stream);
    kernels::flux2_modulate(scratch.ln, (const uint16_t *)(no_scale + H * es), (const uint16_t *)no_scale,
                            (const uint16_t *)(no_scale + H * es), (const uint16_t *)no_scale, scratch.ln, 0, l_img,
                            H, act_, stream);
    if (dbg) flux2_dbg_dump(dbg_dir, "ln_out.bin", scratch.ln, (size_t)l_img * H * es, stream);
    kernels::linear_bf16w_wmma(scratch.ln, po_w_, step.noise_pred, l_img, dims_.in_ch, H, act_, act_, stream);
}

std::vector<uint16_t> Flux2Gen::generate(const void *emb_dev, int64_t txt_len, int64_t grid_h, int64_t grid_w,
                                         const Flux2GenOptions &opt, hipStream_t stream) const {
    const char *fn = "Flux2Gen::generate";
    const int64_t l_img = grid_h * grid_w;
    STRIX_CHECK(opt.num_steps >= 1, fn, ": num_steps must be >= 1");
    STRIX_CHECK(txt_len >= 1 && txt_len <= kFlux2TxtMaxSeq, fn, ": bad txt_len ", txt_len);

    const std::vector<float> sigmas = flux2_flow_schedule(opt.num_steps, l_img);
    STRIX_CHECK((int64_t)sigmas.size() == opt.num_steps + 1, fn, ": schedule sigma count");

    std::vector<uint16_t> latents_host((size_t)l_img * dims_.in_ch);
    if (opt.latents_init) {
        STRIX_CHECK(opt.latents_init->size() == latents_host.size(), fn, ": latents_init must hold ",
                    latents_host.size(), " bf16, got ", opt.latents_init->size());
        latents_host = *opt.latents_init;
    } else {
        init_noise_bf16(latents_host, opt.seed);
    }
    DeviceBuffer<uint16_t> lat_dev(latents_host.size(), "flux2 gen latents");
    lat_dev.upload(latents_host);
    DeviceBuffer<uint16_t> np_dev((size_t)l_img * dims_.in_ch, "flux2 gen noise_pred");
    std::vector<uint16_t> np_host(np_dev.size());

    Flux2ScratchBuffers sb;
    sb.ensure(*this, txt_len + l_img);

    for (int64_t i = 0; i < opt.num_steps; ++i) {
        Flux2GenStep st;
        st.latents = lat_dev.get();
        st.txt_emb = emb_dev;
        st.txt_len = txt_len;
        st.timestep = sigmas[(size_t)i];
        st.noise_pred = np_dev.get();
        forward(st, grid_h, grid_w, sb.scratch(), stream);
        STRIX_HIP_CHECK(hipStreamSynchronize(stream), fn, ": forward sync at step ", i);
        STRIX_HIP_CHECK(hipMemcpy(np_host.data(), np_dev.get(), np_host.size() * sizeof(uint16_t),
                                  hipMemcpyDeviceToHost),
                        fn, ": noise_pred readback at step ", i);
        const float dt = sigmas[(size_t)i + 1] - sigmas[(size_t)i];
        flux2_euler_update(latents_host, np_host, dt);
        lat_dev.upload(latents_host);
    }
    return latents_host;
}

double flux2_compute_empirical_mu(int64_t image_seq_len, int64_t num_steps) {
    const double a1 = 8.73809524e-05, b1 = 1.89833333;
    const double a2 = 0.00016927, b2 = 0.45666666;
    if (image_seq_len > 4300) return a2 * (double)image_seq_len + b2;
    const double m200 = a2 * (double)image_seq_len + b2;
    const double m10 = a1 * (double)image_seq_len + b1;
    const double a = (m200 - m10) / 190.0;
    const double b = m200 - 200.0 * a;
    return a * (double)num_steps + b;
}

std::vector<float> flux2_flow_schedule(int64_t num_steps, int64_t image_seq_len) {
    STRIX_CHECK(num_steps >= 1, "flux2_flow_schedule: num_steps must be >= 1");
    const double mu = flux2_compute_empirical_mu(image_seq_len, num_steps);
    const float e_mu = (float)std::exp(mu);
    std::vector<float> sig((size_t)num_steps + 1, 0.0f);
    for (int64_t i = 0; i < num_steps; ++i) {
        // np.linspace(1.0, 1/num_steps, num_steps) in fp64, then the scheduler's astype(float32).
        double s64;
        if (num_steps == 1)
            s64 = 1.0;
        else
            s64 = 1.0 + (1.0 / (double)num_steps - 1.0) * ((double)i / (double)(num_steps - 1));
        const float s = (float)s64;
        // _time_shift_exponential(mu, 1.0, t) = e^mu / (e^mu + (1/t - 1)), the fp32 tensor op order.
        sig[(size_t)i] = e_mu / (e_mu + (1.0f / s - 1.0f));
    }
    sig[(size_t)num_steps] = 0.0f;  // the appended terminal sigma
    return sig;
}

}  // namespace strix
