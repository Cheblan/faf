#include "runtime/wan_dit.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/dit_adaln.hpp"   // act_silu
#include "kernels/norm.hpp"        // rmsnorm_standard, layernorm_f32
#include "kernels/vision.hpp"      // vision_linear_bias, vision_gelu, pixtral_vision_attn(_split)
#include "kernels/wan_dit.hpp"     // dit_rope_apply, wan_modulate, wan_gated_add, wan_add

#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace faf {

// ---------------------------------------------------------------- load

WanDiT::WanDiT(const std::string &path, kernels::Act act) : path_(path), act_(act) {
    const char *fn = "WanDiT";
    FAF_CHECK(act == kernels::Act::BF16, fn, ": only BF16 is supported, got ", kernels::act_name(act));
    w_ = std::make_unique<FafDevice>(path, 8);
    const auto &f = w_->file();
    FAF_CHECK(f.meta("model").find("WanTransformer3DModel") != std::string::npos, fn, ": model=", f.meta("model"));

    std::unordered_map<std::string, std::vector<int64_t>> shape_of;
    for (const auto &t : f.tensors()) shape_of[t.name] = t.shape;

    // Load every tensor. Norm weights (the qk norms and cross-attn norm2's affine pair) are widened
    // to FP32 (rmsnorm_standard / layernorm_f32 want FP32 weights); everything else stays BF16
    // (vision_linear_bias adds the bias on the FP32 accumulator).
    for (const auto &t : f.tensors()) {
        const std::string &name = t.name;
        const auto &sh = shape_of[name];
        if (name.find("norm") != std::string::npos) {
            gammas_[name] = upload_wide(w_->bf16(name, sh), sh[0], name);
        } else {
            weights_[name] = w_->bf16(name, sh);
        }
    }

    // Derive + validate the dimensions from the weights / metadata.
    auto dim0 = [&](const char *n) {
        FAF_CHECK(shape_of.count(n), fn, ": missing tensor ", n);
        return shape_of[n][0];
    };
    dims_.hidden = dim0("patch_embedding.weight");
    dims_.patch_in = shape_of.at("patch_embedding.weight")[1] * shape_of.at("patch_embedding.weight")[2] *
                      shape_of.at("patch_embedding.weight")[3] * shape_of.at("patch_embedding.weight")[4];
    dims_.in_ch = shape_of.at("patch_embedding.weight")[1];
    dims_.ffn_dim = dim0("blocks.0.ffn.net.0.proj.weight");
    dims_.text_dim = shape_of.at("condition_embedder.text_embedder.linear_1.weight")[1];
    dims_.freq_dim = shape_of.at("condition_embedder.time_embedder.linear_1.weight")[1];
    const std::string lay = f.meta("layers");
    dims_.layers = lay.empty() ? 30 : std::stoll(lay);
    const std::string hd = f.meta("head_dim");
    dims_.head_dim = hd.empty() ? 128 : std::stoll(hd);
    const std::string hds = f.meta("heads");
    dims_.heads = hds.empty() ? (dims_.hidden / dims_.head_dim) : std::stoll(hds);
    const std::vector<int64_t> sst_block_expected = {1, 6, dims_.hidden};
    const std::vector<int64_t> sst_model_expected = {1, 2, dims_.hidden};
    FAF_CHECK(dims_.heads * dims_.head_dim == dims_.hidden, fn, ": heads*head_dim=", dims_.heads * dims_.head_dim,
                " != hidden=", dims_.hidden);
    for (int64_t i = 0; i < dims_.layers; ++i) {
        const std::string b = "blocks." + std::to_string(i) + ".";
        FAF_CHECK(shape_of.count(b + "scale_shift_table"), fn, ": missing ", b, "scale_shift_table");
        FAF_CHECK(shape_of[b + "scale_shift_table"] == sst_block_expected, fn, ": ", b, "scale_shift_table shape");
    }
    FAF_CHECK(shape_of.at("scale_shift_table") == sst_model_expected, fn, ": model scale_shift_table shape");

    // The 3-axis rope: h_dim = w_dim = 2*(head_dim//6), t_dim = head_dim - h_dim - w_dim; the
    // frequency for pair j of a segment of dim D is 10000^(-2j/D). a0/a1 are the t/h pair counts.
    const int64_t hdim = dims_.head_dim;
    const int64_t h_dim = 2 * (hdim / 6), w_dim = h_dim, t_dim = hdim - h_dim - w_dim;
    dims_.a0 = t_dim / 2;
    dims_.a1 = h_dim / 2;
    std::vector<float> inv_freq((size_t)(hdim / 2));
    for (int64_t j = 0; j < t_dim / 2; ++j) inv_freq[j] = (float)std::pow(10000.0, -2.0 * (double)j / (double)t_dim);
    for (int64_t j = 0; j < h_dim / 2; ++j)
        inv_freq[t_dim / 2 + j] = (float)std::pow(10000.0, -2.0 * (double)j / (double)h_dim);
    for (int64_t j = 0; j < w_dim / 2; ++j)
        inv_freq[t_dim / 2 + h_dim / 2 + j] = (float)std::pow(10000.0, -2.0 * (double)j / (double)w_dim);
    inv_freq_ = DeviceBuffer<float>::from_host(std::move(inv_freq), "wan inv_freq");

    // Per-layer weight pointers.
    layers_.resize((size_t)dims_.layers);
    for (int64_t i = 0; i < dims_.layers; ++i) {
        const std::string b = "blocks." + std::to_string(i) + ".";
        PerLayer &L = layers_[(size_t)i];
        L.sst = weight(b + "scale_shift_table");
        L.q1 = weight(b + "attn1.to_q.weight");
        L.k1 = weight(b + "attn1.to_k.weight");
        L.v1 = weight(b + "attn1.to_v.weight");
        L.o1 = weight(b + "attn1.to_out.0.weight");
        L.q2 = weight(b + "attn2.to_q.weight");
        L.k2 = weight(b + "attn2.to_k.weight");
        L.v2 = weight(b + "attn2.to_v.weight");
        L.o2 = weight(b + "attn2.to_out.0.weight");
        L.ffn_up = weight(b + "ffn.net.0.proj.weight");
        L.ffn_up_b = weight(b + "ffn.net.0.proj.bias");
        L.ffn_dn = weight(b + "ffn.net.2.weight");
        L.ffn_dn_b = weight(b + "ffn.net.2.bias");
        L.norm_q = gamma(b + "attn1.norm_q.weight");
        L.norm_k = gamma(b + "attn1.norm_k.weight");
        L.nq2 = gamma(b + "attn2.norm_q.weight");
        L.nk2 = gamma(b + "attn2.norm_k.weight");
        L.ln2_w = gamma(b + "norm2.weight");
        L.ln2_b = gamma(b + "norm2.bias");
    }

    // layernorm_f32's affine for the affine-free norms (norm1 / norm3 / norm_out).
    {
        std::vector<float> ones((size_t)dims_.hidden, 1.0f), zeros((size_t)dims_.hidden, 0.0f);
        ln_ones_ = DeviceBuffer<float>::from_host(std::move(ones), "wan ln_ones");
        ln_zeros_ = DeviceBuffer<float>::from_host(std::move(zeros), "wan ln_zeros");
    }
}

float *WanDiT::upload_wide(const uint16_t *dev_bits, int64_t n, const std::string &name) {
    DeviceBuffer<float> buf = DeviceBuffer<float>::from_host(read_back_wide(dev_bits, n, "WanDiT::upload_wide"), name);
    float *p = buf.get();
    widened_.push_back(std::move(buf));
    return p;
}

std::vector<float> WanDiT::read_back_wide(const uint16_t *dev_bits, int64_t n, const char *fn) {
    std::vector<uint16_t> bits((size_t)n);
    FAF_HIP_CHECK(hipMemcpy(bits.data(), dev_bits, (size_t)n * 2, hipMemcpyDeviceToHost), fn, ": read back ", n,
                    " bf16");
    std::vector<float> out((size_t)n);
    for (int64_t j = 0; j < n; ++j) {
        uint32_t u = (uint32_t)bits[j] << 16;
        std::memcpy(&out[j], &u, 4);
    }
    return out;
}

bool WanDiT::ends_with(const std::string &s, const std::string &suf) {
    return s.size() >= suf.size() && std::equal(suf.rbegin(), suf.rend(), s.rbegin());
}

const uint16_t *WanDiT::weight(const std::string &name) const {
    auto it = weights_.find(name);
    FAF_CHECK(it != weights_.end(), "WanDiT: missing weight ", name);
    return it->second;
}

const float *WanDiT::gamma(const std::string &name) const {
    auto it = gammas_.find(name);
    FAF_CHECK(it != gammas_.end(), "WanDiT: missing gamma ", name);
    return it->second;
}

// ---------------------------------------------------------------- forward

void WanDiT::forward(const WanDiTStep &step, hipStream_t stream) const {
    const char *fn = "WanDiT::forward";
    const int64_t H = dims_.hidden, F = dims_.ffn_dim, PI = dims_.patch_in;
    const int64_t tokens = step.ppf * step.pph * step.ppw;
    FAF_CHECK(step.z_patch && step.text && step.out_patch, fn, ": null pointer");
    FAF_CHECK(tokens >= 1 && step.text_len >= 1, fn, ": tokens=", tokens, " text_len=", step.text_len);

    auto w = [&](const char *n) { return weight(n); };
    auto b = [&](const char *n) { return weight(n); };  // biases are BF16 weights too

    // --- rope positions (token r -> (r/(pph*ppw), (r/ppw)%pph, r%ppw)), uploaded as int64 [tokens,3]
    std::vector<int64_t> pos3((size_t)tokens * 3);
    for (int64_t r = 0; r < tokens; ++r) {
        pos3[(size_t)r * 3 + 0] = r / (step.pph * step.ppw);
        pos3[(size_t)r * 3 + 1] = (r / step.ppw) % step.pph;
        pos3[(size_t)r * 3 + 2] = r % step.ppw;
    }
    DeviceBuffer<int64_t> pos3_dev = DeviceBuffer<int64_t>::from_host(std::move(pos3), "wan pos3");

    // --- sinusoidal timestep projection [freq_dim], uploaded as BF16
    const int64_t half = dims_.freq_dim / 2;
    std::vector<uint16_t> ts_proj((size_t)dims_.freq_dim);
    {
        auto f32_to_bf16 = [](float x) {
            uint32_t u;
            std::memcpy(&u, &x, 4);
            return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        };
        for (int64_t i = 0; i < half; ++i) {
            const double embf = std::exp(-(double)i * (std::log(10000.0) / (double)half));
            const double ang = (double)step.timestep * embf;
            ts_proj[i] = f32_to_bf16((float)std::cos(ang));
            ts_proj[half + i] = f32_to_bf16((float)std::sin(ang));
        }
    }
    DeviceBuffer<uint16_t> ts_proj_dev = DeviceBuffer<uint16_t>::from_host(std::move(ts_proj), "wan ts_proj");

    // --- scratch. k/v hold BOTH the self-attention keys/values (tokens rows) and the cross-attention
    // keys/values (text_len rows), so they need max(tokens, text_len) rows.
    const int64_t kv_rows = tokens > step.text_len ? tokens : step.text_len;
    DeviceBuffer<uint16_t> x((size_t)tokens * H, "wan x"), ln((size_t)tokens * H, "wan ln"),
        q((size_t)tokens * H, "wan q"), k((size_t)kv_rows * H, "wan k"), v((size_t)kv_rows * H, "wan v"),
        attn((size_t)tokens * H, "wan attn"), proj((size_t)tokens * H, "wan proj"),
        ffn_h((size_t)tokens * F, "wan ffn_h"), enc((size_t)step.text_len * H, "wan enc"),
        enc2((size_t)step.text_len * H, "wan enc2"), temb((size_t)H, "wan temb"), temb2((size_t)H, "wan temb2"),
        tproj((size_t)6 * H, "wan tproj"), table((size_t)6 * H, "wan table"),
        head_scale((size_t)H, "wan head_scale"), head_shift((size_t)H, "wan head_shift");

    // --- patch embedding: [tokens, patch_in] -> [tokens, hidden]
    kernels::vision_linear_bias(step.z_patch, w("patch_embedding.weight"), b("patch_embedding.bias"), x.get(), tokens,
                                H, PI, act_, stream);

    // --- time embedder: ts_proj -> linear_1 -> silu -> linear_2 -> temb2 [hidden]
    kernels::vision_linear_bias(ts_proj_dev.get(), w("condition_embedder.time_embedder.linear_1.weight"),
                                b("condition_embedder.time_embedder.linear_1.bias"), temb.get(), 1, H, dims_.freq_dim,
                                act_, stream);
    kernels::act_silu(temb.get(), H, act_, stream);
    kernels::vision_linear_bias(temb.get(), w("condition_embedder.time_embedder.linear_2.weight"),
                                b("condition_embedder.time_embedder.linear_2.bias"), temb2.get(), 1, H, H, act_,
                                stream);

    // --- head modulation rows: sst_model row + temb2 (broadcast over the single row).
    //     Source head adds RAW temb (not act_fn(temb)), so this must run BEFORE the silu below.
    kernels::wan_add(weight("scale_shift_table"), temb2.get(), head_shift.get(), H, act_, stream);
    kernels::wan_add(weight("scale_shift_table") + H, temb2.get(), head_scale.get(), H, act_, stream);

    // --- source: timestep_proj = time_proj(act_fn(temb)) with act_fn=SiLU -> silu(temb2) first
    kernels::act_silu(temb2.get(), H, act_, stream);

    // --- timestep projection [6*hidden] (shared by every block's modulation table)
    kernels::vision_linear_bias(temb2.get(), w("condition_embedder.time_proj.weight"),
                                b("condition_embedder.time_proj.bias"), tproj.get(), 1, 6 * H, H, act_, stream);

    // --- text embedder: [text_len, text_dim] -> linear_1 -> gelu_tanh -> linear_2 -> enc2
    kernels::vision_linear_bias(step.text, w("condition_embedder.text_embedder.linear_1.weight"),
                                b("condition_embedder.text_embedder.linear_1.bias"), enc.get(), step.text_len, H,
                                dims_.text_dim, act_, stream);
    kernels::vision_gelu(enc.get(), step.text_len * H, kernels::VisionGelu::Tanh, act_, stream);
    kernels::vision_linear_bias(enc.get(), w("condition_embedder.text_embedder.linear_2.weight"),
                                b("condition_embedder.text_embedder.linear_2.bias"), enc2.get(), step.text_len, H, H,
                                act_, stream);

    // --- 30 blocks
    const int64_t ts = H;  // row stride for q/k/v/attn/proj (contiguous [., H])
    for (int64_t i = 0; i < dims_.layers; ++i) {
        const PerLayer &L = layers_[(size_t)i];
        const std::string bp = "blocks." + std::to_string(i) + ".";
        // modulation table = sst_block + timestep_proj; rows: shift, scale, gate, c_shift, c_scale, c_gate
        kernels::wan_add(L.sst, tproj.get(), table.get(), 6 * H, act_, stream);
        const uint16_t *shift_msa = table.get(), *scale_msa = table.get() + H, *gate_msa = table.get() + 2 * H;
        const uint16_t *c_shift = table.get() + 3 * H, *c_scale = table.get() + 4 * H, *c_gate = table.get() + 5 * H;

        // self-attention (rope'd, across-heads qk norm, gated residual)
        kernels::layernorm_f32(x.get(), ln_ones_.get(), ln_zeros_.get(), ln.get(), tokens, H, dims_.eps, act_, act_,
                               stream);
        kernels::wan_modulate(ln.get(), scale_msa, shift_msa, ln.get(), tokens, H, act_, stream);
        kernels::vision_linear_bias(ln.get(), L.q1, weight((bp + "attn1.to_q.bias").c_str()), q.get(), tokens, H, H,
                                    act_, stream);
        kernels::vision_linear_bias(ln.get(), L.k1, weight((bp + "attn1.to_k.bias").c_str()), k.get(), tokens, H, H,
                                    act_, stream);
        kernels::vision_linear_bias(ln.get(), L.v1, weight((bp + "attn1.to_v.bias").c_str()), v.get(), tokens, H, H,
                                    act_, stream);
        kernels::rmsnorm_standard(q.get(), L.norm_q, q.get(), tokens, H, dims_.eps, act_, stream);
        kernels::rmsnorm_standard(k.get(), L.norm_k, k.get(), tokens, H, dims_.eps, act_, stream);
        kernels::dit_rope_apply(q.get(), q.get(), tokens, dims_.heads, dims_.head_dim, pos3_dev.get(),
                                inv_freq_.get(), dims_.a0, dims_.a1, ts, ts, act_, stream);
        kernels::dit_rope_apply(k.get(), k.get(), tokens, dims_.heads, dims_.head_dim, pos3_dev.get(), inv_freq_.get(),
                                dims_.a0, dims_.a1, ts, ts, act_, stream);
        // Self-attention through the split entry with force_attn=1: the video-role WMMA kernel (parity-verified
        // at these n), not the shared pixtral_vision_attn entry whose WMMA path upstream tuned for pixtral vision.
        kernels::pixtral_vision_attn_split(q.get(), k.get(), v.get(), attn.get(), tokens, tokens, dims_.heads,
                                           dims_.head_dim, ts, ts, ts, ts, false, act_, stream, 1);
        kernels::vision_linear_bias(attn.get(), L.o1, weight((bp + "attn1.to_out.0.bias").c_str()), proj.get(), tokens,
                                    H, H, act_, stream);
        kernels::wan_gated_add(x.get(), proj.get(), gate_msa, x.get(), tokens, H, act_, stream);

        // cross-attention (text context, no rope, plain residual)
        kernels::layernorm_f32(x.get(), L.ln2_w, L.ln2_b, ln.get(), tokens, H, dims_.eps, act_, act_, stream);
        kernels::vision_linear_bias(ln.get(), L.q2, weight((bp + "attn2.to_q.bias").c_str()), q.get(), tokens, H, H,
                                    act_, stream);
        kernels::vision_linear_bias(enc2.get(), L.k2, weight((bp + "attn2.to_k.bias").c_str()), k.get(), step.text_len,
                                    H, H, act_, stream);
        kernels::vision_linear_bias(enc2.get(), L.v2, weight((bp + "attn2.to_v.bias").c_str()), v.get(), step.text_len,
                                    H, H, act_, stream);
        kernels::rmsnorm_standard(q.get(), L.nq2, q.get(), tokens, H, dims_.eps, act_, stream);
        kernels::rmsnorm_standard(k.get(), L.nk2, k.get(), step.text_len, H, dims_.eps, act_, stream);
        kernels::pixtral_vision_attn_split(q.get(), k.get(), v.get(), attn.get(), tokens, step.text_len, dims_.heads,
                                           dims_.head_dim, ts, ts, ts, ts, false, act_, stream);
        kernels::vision_linear_bias(attn.get(), L.o2, weight((bp + "attn2.to_out.0.bias").c_str()), proj.get(), tokens,
                                    H, H, act_, stream);
        kernels::wan_add(x.get(), proj.get(), x.get(), tokens * H, act_, stream);

        // FFN (adaLN-modulated, gelu_tanh, gated residual)
        kernels::layernorm_f32(x.get(), ln_ones_.get(), ln_zeros_.get(), ln.get(), tokens, H, dims_.eps, act_, act_,
                               stream);
        kernels::wan_modulate(ln.get(), c_scale, c_shift, ln.get(), tokens, H, act_, stream);
        kernels::vision_linear_bias(ln.get(), L.ffn_up, L.ffn_up_b, ffn_h.get(), tokens, F, H, act_, stream);
        kernels::vision_gelu(ffn_h.get(), tokens * F, kernels::VisionGelu::Tanh, act_, stream);
        kernels::vision_linear_bias(ffn_h.get(), L.ffn_dn, L.ffn_dn_b, proj.get(), tokens, H, F, act_, stream);
        kernels::wan_gated_add(x.get(), proj.get(), c_gate, x.get(), tokens, H, act_, stream);
    }

    // --- head: norm_out (affine-free) -> adaLN(scale, shift) -> proj_out -> [tokens, patch_in]
    kernels::layernorm_f32(x.get(), ln_ones_.get(), ln_zeros_.get(), ln.get(), tokens, H, dims_.eps, act_, act_,
                           stream);
    kernels::wan_modulate(ln.get(), head_scale.get(), head_shift.get(), ln.get(), tokens, H, act_, stream);
    kernels::vision_linear_bias(ln.get(), w("proj_out.weight"), b("proj_out.bias"), step.out_patch, tokens, PI, H, act_,
                                stream);
}

}  // namespace faf
