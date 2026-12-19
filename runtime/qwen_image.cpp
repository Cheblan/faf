#include "runtime/qwen_image.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/dit_adaln.hpp"
#include "kernels/dit_rope.hpp"
#include "kernels/linear_wmma.hpp"
#include "kernels/norm.hpp"
#include "kernels/swiglu.hpp"
#include "kernels/vision.hpp"

#include <cmath>
#include <cstring>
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

}  // namespace

QwenImageDiT::QwenImageDiT(const std::string &path, kernels::Act act) : path_(path), act_(act) {
    w_ = std::make_unique<FafDevice>(path, 8);
    const FafFile &f = w_->file();
    const char *fn = "QwenImageDiT";

    // Metadata (the converter writes it; the vision tower reads its meta the same way).
    const std::string causal = f.meta("causal_condition");
    STRIX_CHECK(causal == "1", fn, ": causal_condition=", causal,
                " - the prefix KV cache is only valid for a causal-conditioned DiT");
    STRIX_CHECK(f.meta("patch_size") == "1", fn, ": patch_size=", f.meta("patch_size"), ", expected 1");
    dims_.hidden = std::stoll(f.meta("hidden"));
    dims_.heads = std::stoll(f.meta("heads"));
    dims_.head_dim = std::stoll(f.meta("head_dim"));
    dims_.inter = std::stoll(f.meta("mlp"));
    dims_.layers = std::stoll(f.meta("num_layers"));
    dims_.in_ch = std::stoll(f.meta("in_channels"));
    dims_.eps = std::stof(f.meta("eps"));
    dims_.rope_theta = std::stof(f.meta("rope_theta"));
    const std::vector<int64_t> axes = parse_axes(f.meta("rope_axes"));
    STRIX_CHECK(axes.size() == 3 && axes[0] % 2 == 0 && axes[1] % 2 == 0 && axes[2] % 2 == 0, fn,
                ": rope_axes=", f.meta("rope_axes"), ", expected three even axis dims");
    dims_.rope_a0 = axes[0] / 2;
    dims_.rope_a1 = axes[1] / 2;
    STRIX_CHECK(dims_.rope_a0 + dims_.rope_a1 <= dims_.head_dim / 2, fn, ": rope axes overflow the head dim");

    // Shapes, checked against the metadata as we go (bf16() throws, naming the tensor).
    const int64_t H = dims_.hidden;
    img_in_w_ = w_->bf16("img_in", {H, dims_.in_ch});
    txt_in_w_ = w_->bf16("txt_in.in_layer", {H, H});
    txt_out_w_ = w_->bf16("txt_in.out_layer", {H, H});
    text_norm_w_ = upload_wide("txt_in.text_norm", H);
    t1_w_ = w_->bf16("time_text_embed.timestep_embedder.linear_1", {H, dims_.t_dim});
    t2_w_ = w_->bf16("time_text_embed.timestep_embedder.linear_2", {H, H});
    mod_w_ = w_->bf16("modulation", {4 * H, H});
    no_w_ = w_->bf16("norm_out.linear", {H, H});
    po_w_ = w_->bf16("proj_out", {dims_.in_ch, H});

    layers_.resize(dims_.layers);
    for (int64_t b = 0; b < dims_.layers; ++b) {
        const std::string P = "transformer_blocks." + std::to_string(b) + ".";
        PerLayer &l = layers_[b];
        l.qkv = w_->bf16(P + "attn.qkv", {3 * H, H});
        l.to_out = w_->bf16(P + "attn.to_out", {H, H});
        l.gate_up = w_->bf16(P + "img_mlp.gate_up", {2 * dims_.inter, H});
        l.mlp_out = w_->bf16(P + "img_mlp.out", {H, dims_.inter});
        l.norm_q = upload_wide(P + "attn.norm_q", dims_.head_dim);
        l.norm_k = upload_wide(P + "attn.norm_k", dims_.head_dim);
    }

    // The 3-axis rope frequencies: axis a contributes axes[a]/2 entries theta^(-2i/axes[a]),
    // axes in order (the DiT's contiguous-segment convention).
    std::vector<float> inv_freq(dims_.head_dim / 2);
    {
        int64_t j = 0;
        for (int a = 0; a < 3; ++a) {
            const int64_t half = axes[a] / 2;
            for (int64_t i = 0; i < half; ++i)
                inv_freq[j++] = std::pow(dims_.rope_theta, -2.0f * (float)i / (float)axes[a]);
        }
    }
    inv_freq_ = DeviceBuffer<float>::from_host(inv_freq, "dit inv_freq");

    // layernorm_f32 wants real gain/bias pointers; the DiT's block norms are affine-free.
    std::vector<float> ones(H, 1.0f), zeros(H, 0.0f);
    ln_ones_ = DeviceBuffer<float>::from_host(ones, "dit ln ones");
    ln_zeros_ = DeviceBuffer<float>::from_host(zeros, "dit ln zeros");
}

float *QwenImageDiT::upload_wide(const std::string &name, int64_t n) {
    const char *fn = "QwenImageDiT::upload_wide";
    const uint16_t *bits = w_->bf16(name, {n});
    DeviceBuffer<float> buf = DeviceBuffer<float>::from_host(read_back_wide(bits, n, fn), name);
    float *p = buf.get();
    widened_.push_back(std::move(buf));
    return p;
}

std::vector<float> QwenImageDiT::read_back_wide(const uint16_t *dev_bits, int64_t n, const char *fn) {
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

QwenImageScratchBytes QwenImageDiT::scratch_bytes(int64_t grid_h, int64_t grid_w, int64_t prefix, bool full) const {
    QwenImageScratchBytes b;
    const int64_t H = dims_.hidden;
    b.l_img = grid_h * grid_w;
    b.prefix = prefix;
    b.rows = full ? prefix + b.l_img : b.l_img;
    b.x = b.ln = b.attn = b.proj = (size_t)b.rows * H;
    b.qkv = (size_t)b.rows * 3 * H;
    b.gu = (size_t)b.rows * 2 * dims_.inter;
    b.h = (size_t)b.rows * dims_.inter;
    b.txt_normed = full ? (size_t)prefix * H : 0;
    b.temb1 = b.temb2 = 2 * (size_t)H;
    b.mod = 2 * (size_t)(4 * H);
    b.no_scale = 2 * (size_t)H;
    b.sin_emb = 2 * (size_t)dims_.t_dim;
    b.pos3 = (size_t)(full ? prefix + b.l_img : b.l_img) * 3;
    b.kv_layer = (size_t)(prefix + b.l_img) * H;
    return b;
}

void QwenImageScratchBuffers::ensure(const QwenImageDiT &V, int64_t grid_h, int64_t grid_w, int64_t prefix) {
    // Always joint-sequence sized: the extract step and the cached steps of one request share the
    // buffers (the cached steps use the first L_img rows), so a request allocates once.
    const auto &D = V.dims();
    const int64_t l_img = grid_h * grid_w;
    const int64_t rows = prefix + l_img;
    const size_t es = V.act() == kernels::Act::BF16 ? 2 : 4;
    const size_t need_txt = (size_t)prefix * D.hidden * es;
    if (rows_ == rows && x.size() == (size_t)rows * D.hidden * es &&
        qkv.size() == (size_t)rows * 3 * D.hidden * es && txt_normed.size() >= need_txt)
        return;
    rows_ = rows;
    x = DeviceBuffer<uint8_t>((size_t)rows * D.hidden * es, "dit x");
    ln = DeviceBuffer<uint8_t>((size_t)rows * D.hidden * es, "dit ln");
    attn = DeviceBuffer<uint8_t>((size_t)rows * D.hidden * es, "dit attn");
    proj = DeviceBuffer<uint8_t>((size_t)rows * D.hidden * es, "dit proj");
    qkv = DeviceBuffer<uint8_t>((size_t)rows * 3 * D.hidden * es, "dit qkv");
    gu = DeviceBuffer<uint8_t>((size_t)rows * 2 * D.inter * es, "dit gu");
    h = DeviceBuffer<uint8_t>((size_t)rows * D.inter * es, "dit h");
    txt_normed = DeviceBuffer<uint8_t>((size_t)(prefix > 0 ? prefix : 1) * D.hidden * es, "dit txt_normed");
    temb1 = DeviceBuffer<uint8_t>(2 * (size_t)D.hidden * es, "dit temb1");
    temb2 = DeviceBuffer<uint8_t>(2 * (size_t)D.hidden * es, "dit temb2");
    mod = DeviceBuffer<uint8_t>(2 * (size_t)(4 * D.hidden) * es, "dit mod");
    no_scale = DeviceBuffer<uint8_t>(2 * (size_t)D.hidden * es, "dit no_scale");
    sin_emb = DeviceBuffer<uint8_t>(2 * (size_t)D.t_dim * es, "dit sin_emb");
    pos3 = DeviceBuffer<int64_t>((size_t)rows * 3, "dit pos3");
}

void QwenImageKVCache::ensure(const QwenImageDiT &V, int64_t grid_h, int64_t grid_w, int64_t prefix) {
    const int64_t l_img = grid_h * grid_w;
    const int64_t cap = prefix + l_img;
    const size_t es = V.act() == kernels::Act::BF16 ? 2 : 4;
    if (k.size() == (size_t)V.dims().layers && cap_ == cap && prefix_ == prefix && l_img_ == l_img &&
        k[0].size() == (size_t)cap * V.dims().hidden * es)
        return;
    k.clear();
    v.clear();
    for (int64_t b = 0; b < V.dims().layers; ++b) {
        k.push_back(DeviceBuffer<uint8_t>((size_t)cap * V.dims().hidden * es, "dit kv k " + std::to_string(b)));
        v.push_back(DeviceBuffer<uint8_t>((size_t)cap * V.dims().hidden * es, "dit kv v " + std::to_string(b)));
    }
    cap_ = cap;
    prefix_ = prefix;
    l_img_ = l_img;
}

void QwenImageDiT::forward(const QwenImageStep &step, int64_t grid_h, int64_t grid_w, bool extract,
                           const QwenImageKVCache &cache, const QwenImageScratch &scratch,
                           hipStream_t stream) const {
    const char *fn = "QwenImageDiT::forward";
    const int64_t H = dims_.hidden, heads = dims_.heads, hd = dims_.head_dim, inter = dims_.inter;
    const int64_t l_img = grid_h * grid_w;
    // P_txt: the text prefix length - the rope frame position of the image tokens and the cache
    // offset of the frozen prefix. rows_p: the row split inside the block buffers (0 when the
    // cached steps run the image rows alone). block_rows: what the blocks process this step.
    const int64_t P_txt = extract ? step.txt_len : cache.prefix_;
    const int64_t rows_p = extract ? step.txt_len : 0;
    const int64_t block_rows = rows_p + l_img;
    const size_t es = act_ == kernels::Act::BF16 ? 2 : 4;
    STRIX_CHECK(step.latents != nullptr && step.noise_pred != nullptr, fn, ": null latents/noise_pred");
    STRIX_CHECK(grid_h >= 1 && grid_w >= 1, fn, ": grid ", grid_h, "x", grid_w);
    if (extract) {
        STRIX_CHECK(step.txt_emb != nullptr && step.txt_len > 0, fn, ": extract step needs txt_emb + txt_len > 0");
        STRIX_CHECK(cache.prefix_ == step.txt_len && cache.l_img_ == l_img && cache.cap_ == step.txt_len + l_img, fn,
                    ": cache ", cache.prefix_, "+", cache.l_img_, " != step ", step.txt_len, "+", l_img);
    } else {
        STRIX_CHECK(cache.cap_ > 0 && cache.l_img_ == l_img, fn, ": cache missing or built for another grid");
    }

    // ---- timestep: the sinusoidal rows [t, 0] uploaded straight into the scratch, then the
    // two-layer MLP and the shared modulation / norm_out-scale tables.
    {
        const float tf = std::stof(w_->file().meta("time_factor"));
        const float mp = std::stof(w_->file().meta("max_period"));
        const int64_t half = dims_.t_dim / 2;
        std::vector<uint8_t> host(2 * (size_t)dims_.t_dim * es);
        for (int r = 0; r < 2; ++r) {
            const float t = r == 0 ? step.timestep : 0.0f;
            for (int64_t j = 0; j < half; ++j) {
                const float args = tf * t * std::exp(-std::log(mp) * (float)j / (float)half);
                const float cv = std::cos(args), sv = std::sin(args);
                uint8_t *dst = host.data() + ((size_t)r * dims_.t_dim + j) * es;
                uint8_t *dst2 = host.data() + ((size_t)r * dims_.t_dim + half + j) * es;
                if (es == 2) {
                    const uint16_t b1 = rtne_to_bf16(cv), b2 = rtne_to_bf16(sv);
                    std::memcpy(dst, &b1, 2);
                    std::memcpy(dst2, &b2, 2);
                } else {
                    std::memcpy(dst, &cv, 4);
                    std::memcpy(dst2, &sv, 4);
                }
            }
        }
        STRIX_HIP_CHECK(hipMemcpy(scratch.sin_emb, host.data(), host.size(), hipMemcpyHostToDevice), fn,
                        ": sin_emb upload");
        kernels::linear_bf16w_wmma(scratch.sin_emb, t1_w_, scratch.temb1, 2, H, dims_.t_dim, act_, act_, stream);
        kernels::act_silu(scratch.temb1, 2 * H, act_, stream);
        kernels::linear_bf16w_wmma(scratch.temb1, t2_w_, scratch.temb2, 2, H, H, act_, act_, stream);
        kernels::act_silu(scratch.temb2, 2 * H, act_, stream);  // temb2 is now silu(temb)
        kernels::linear_bf16w_wmma(scratch.temb2, mod_w_, scratch.mod, 2, 4 * H, H, act_, act_, stream);
        kernels::linear_bf16w_wmma(scratch.temb2, no_w_, scratch.no_scale, 2, H, H, act_, act_, stream);
    }

    // ---- rope positions (host-built, uploaded): text rows advance all three axes together;
    // image rows pin the frame axis at P_txt and lay h/w on the zero-centred grid.
    {
        std::vector<int64_t> pos3((size_t)block_rows * 3);
        for (int64_t p = 0; p < rows_p; ++p) {
            pos3[p * 3] = p;
            pos3[p * 3 + 1] = p;
            pos3[p * 3 + 2] = p;
        }
        const int64_t gh = grid_h, gw = grid_w;
        const int64_t h0 = -(gh - gh / 2), w0 = -(gw - gw / 2);
        for (int64_t r = 0; r < l_img; ++r) {
            const int64_t o = (rows_p + r) * 3;
            pos3[o] = P_txt;
            pos3[o + 1] = h0 + r / gw;
            pos3[o + 2] = w0 + r % gw;
        }
        STRIX_HIP_CHECK(hipMemcpy(scratch.pos3, pos3.data(), (size_t)block_rows * 3 * sizeof(int64_t),
                                  hipMemcpyHostToDevice),
                        fn, ": pos3 upload");
    }

    // ---- inputs: txt_in (extract) then img_in into the stream.
    if (extract) {
        kernels::rmsnorm_zc(step.txt_emb, text_norm_w_, scratch.txt_normed, P_txt, H, dims_.eps, act_, stream);
        kernels::linear_bf16w_wmma(scratch.txt_normed, txt_in_w_, scratch.ln, P_txt, H, H, act_, act_, stream);
        kernels::vision_gelu(scratch.ln, (int64_t)P_txt * H, kernels::VisionGelu::Tanh, act_, stream);
        kernels::linear_bf16w_wmma(scratch.ln, txt_out_w_, scratch.x, P_txt, H, H, act_, act_, stream);
    }
    kernels::linear_bf16w_wmma(step.latents, img_in_w_, (uint8_t *)scratch.x + (size_t)rows_p * H * es, l_img, H,
                               dims_.in_ch, act_, act_, stream);

    // ---- the blocks. Row 1 of the modulation table is t=0 (the text stream), row 0 is t (the
    // image stream); scale1/gate1 wrap the attention leg, scale2/gate2 the MLP leg, and both
    // gates are tanh'd per channel before they scale the residual delta.
    const uint8_t *mod = (const uint8_t *)scratch.mod;
    const uint8_t *no_scale = (const uint8_t *)scratch.no_scale;
    const int64_t mod_row = 4 * H;
    for (int64_t b = 0; b < dims_.layers; ++b) {
        const PerLayer &l = layers_[b];
        const uint16_t *scale1_t = (const uint16_t *)(mod + 1 * mod_row * es);
        const uint16_t *scale1_i = (const uint16_t *)(mod);
        const uint16_t *gate1_t = (const uint16_t *)(mod + (1 * mod_row + H) * es);
        const uint16_t *gate1_i = (const uint16_t *)(mod + H * es);
        const uint16_t *scale2_t = (const uint16_t *)(mod + (1 * mod_row + 2 * H) * es);
        const uint16_t *scale2_i = (const uint16_t *)(mod + 2 * H * es);
        const uint16_t *gate2_t = (const uint16_t *)(mod + (1 * mod_row + 3 * H) * es);
        const uint16_t *gate2_i = (const uint16_t *)(mod + 3 * H * es);

        kernels::layernorm_f32(scratch.x, ln_ones_.get(), ln_zeros_.get(), scratch.ln, block_rows, H, dims_.eps, act_,
                               act_, stream);
        kernels::dit_modulate(scratch.ln, scale1_t, scale1_i, scratch.ln, rows_p, block_rows, H, act_, stream);
        kernels::linear_bf16w_wmma(scratch.ln, l.qkv, scratch.qkv, block_rows, 3 * H, H, act_, act_, stream);
        kernels::dit_norm_rope(scratch.qkv, l.norm_q, scratch.qkv, block_rows, heads, hd, dims_.eps, scratch.pos3,
                               inv_freq_.get(), dims_.rope_a0, dims_.rope_a1, 3 * H, 3 * H, act_, stream);
        kernels::dit_norm_rope((const uint8_t *)scratch.qkv + (size_t)H * es, l.norm_k,
                               (uint8_t *)scratch.qkv + (size_t)H * es, block_rows, heads, hd, dims_.eps,
                               scratch.pos3, inv_freq_.get(), dims_.rope_a0, dims_.rope_a1, 3 * H, 3 * H, act_,
                               stream);

        const uint8_t *k_src = (const uint8_t *)scratch.qkv + (size_t)H * es;
        const uint8_t *v_src = (const uint8_t *)scratch.qkv + (size_t)2 * H * es;
        if (extract) {
            // Cache this layer's post-rope prefix K/V, then: text attends to the prefix strictly
            // causally (the 2.1 block-causal mask); image attends to prefix + its own block in
            // full (both passes pixtral_vision_attn_split).
            kernels::dit_copy_rows(k_src, cache.k[b].get(), P_txt, H, 3 * H, H, act_, stream);
            kernels::dit_copy_rows(v_src, cache.v[b].get(), P_txt, H, 3 * H, H, act_, stream);
            kernels::pixtral_vision_attn_split(scratch.qkv, k_src, v_src, scratch.attn, P_txt, P_txt, heads, hd, 3 * H,
                                               3 * H, 3 * H, H, true, act_, stream);
            kernels::pixtral_vision_attn_split((const uint8_t *)scratch.qkv + (size_t)P_txt * 3 * H * es, k_src, v_src,
                                               (uint8_t *)scratch.attn + (size_t)P_txt * H * es, l_img, block_rows,
                                               heads, hd, 3 * H, 3 * H, 3 * H, H, false, act_, stream);
        } else {
            // Own k/v into the cache behind the frozen prefix; attention reads the whole cache.
            kernels::dit_copy_rows(k_src, (uint8_t *)cache.k[b].get() + (size_t)P_txt * H * es, l_img, H, 3 * H, H,
                                   act_, stream);
            kernels::dit_copy_rows(v_src, (uint8_t *)cache.v[b].get() + (size_t)P_txt * H * es, l_img, H, 3 * H, H,
                                   act_, stream);
            kernels::pixtral_vision_attn_split(scratch.qkv, cache.k[b].get(), cache.v[b].get(), scratch.attn, l_img,
                                               cache.cap_, heads, hd, 3 * H, H, H, H, false, act_, stream);
        }
        kernels::linear_bf16w_wmma(scratch.attn, l.to_out, scratch.proj, block_rows, H, H, act_, act_, stream);
        kernels::dit_gate_residual(scratch.x, scratch.proj, gate1_t, gate1_i, scratch.x, rows_p, block_rows, H, act_,
                                   stream);

        kernels::layernorm_f32(scratch.x, ln_ones_.get(), ln_zeros_.get(), scratch.ln, block_rows, H, dims_.eps, act_,
                               act_, stream);
        kernels::dit_modulate(scratch.ln, scale2_t, scale2_i, scratch.ln, rows_p, block_rows, H, act_, stream);
        kernels::linear_bf16w_wmma(scratch.ln, l.gate_up, scratch.gu, block_rows, 2 * inter, H, act_, act_, stream);
        kernels::swiglu(scratch.gu, scratch.h, block_rows, inter, act_, stream);
        kernels::linear_bf16w_wmma(scratch.h, l.mlp_out, scratch.proj, block_rows, H, inter, act_, act_, stream);
        kernels::dit_gate_residual(scratch.x, scratch.proj, gate2_t, gate2_i, scratch.x, rows_p, block_rows, H, act_,
                                   stream);
    }

    // ---- out: norm_out (scale-only adaLN, image rows on the t row) + proj_out.
    kernels::layernorm_f32((const uint8_t *)scratch.x + (size_t)rows_p * H * es, ln_ones_.get(), ln_zeros_.get(),
                           scratch.ln, l_img, H, dims_.eps, act_, act_, stream);
    kernels::dit_modulate(scratch.ln, (const uint16_t *)no_scale, (const uint16_t *)no_scale, scratch.ln, 0, l_img,
                          H, act_, stream);
    kernels::linear_bf16w_wmma(scratch.ln, po_w_, step.noise_pred, l_img, dims_.in_ch, H, act_, act_, stream);
}

}  // namespace strix
