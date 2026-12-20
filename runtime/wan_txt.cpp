#include "runtime/wan_txt.hpp"

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/norm.hpp"      // rmsnorm_standard
#include "kernels/vision.hpp"    // vision_linear_bias
#include "kernels/wan_dit.hpp"   // wan_add (elementwise residual)
#include "kernels/wan_txt.hpp"   // umt5_embed, umt5_gelu_mul, umt5_attn

#include <algorithm>
#include <cmath>
#include <cstring>

namespace strix {

WanTxt::WanTxt(const std::string &path, kernels::Act act) : path_(path), act_(act) {
    const char *fn = "WanTxt";
    STRIX_CHECK(act == kernels::Act::BF16, fn, ": only BF16 is supported, got ", kernels::act_name(act));
    w_ = std::make_unique<FafDevice>(path, 8);
    const auto &f = w_->file();
    STRIX_CHECK(f.meta("model").find("UMT5") != std::string::npos, fn, ": model=", f.meta("model"));

    std::unordered_map<std::string, std::vector<int64_t>> shape_of;
    for (const auto &t : f.tensors()) shape_of[t.name] = t.shape;

    // Load every tensor. The layer-norm / final-norm weights are widened to FP32 (rmsnorm_standard
    // wants FP32); everything else (embedding, attention/FFN projections, relative_attention_bias) stays
    // BF16. The UMT5 linears have no bias, so the GEMMs share a zero bias buffer.
    for (const auto &t : f.tensors()) {
        const std::string &name = t.name;
        const auto &sh = shape_of[name];
        if (name.find("layer_norm") != std::string::npos) {
            gammas_[name] = upload_wide(w_->bf16(name, sh), sh[0], name);
        } else {
            weights_[name] = w_->bf16(name, sh);
        }
    }

    // Derive + validate the dimensions.
    auto need = [&](const char *n) {
        STRIX_CHECK(shape_of.count(n), fn, ": missing tensor ", n);
        return shape_of[n];
    };
    const auto sw = need("shared.weight");
    dims_.vocab = sw[0];
    dims_.d_model = sw[1];
    const auto rb0 = need("encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight");
    dims_.num_buckets = rb0[0];
    dims_.heads = rb0[1];
    dims_.d_kv = dims_.d_model / dims_.heads;
    const auto wi0 = need("encoder.block.0.layer.1.DenseReluDense.wi_0.weight");
    dims_.d_ff = wi0[0];
    STRIX_CHECK(wi0[1] == dims_.d_model, fn, ": wi_0 in-dim ", wi0[1], " != d_model ", dims_.d_model);
    STRIX_CHECK(dims_.heads * dims_.d_kv == dims_.d_model, fn, ": heads*d_kv != d_model");
    int64_t layers = 0;
    while (shape_of.count("encoder.block." + std::to_string(layers) + ".layer.0.layer_norm.weight")) ++layers;
    STRIX_CHECK(layers >= 1, fn, ": no encoder blocks found");
    dims_.layers = layers;

    // Per-layer weight pointers.
    layers_.resize((size_t)layers);
    for (int64_t i = 0; i < layers; ++i) {
        const std::string b = "encoder.block." + std::to_string(i) + ".layer.";
        PerLayer &L = layers_[(size_t)i];
        L.ln_attn = gamma(b + "0.layer_norm.weight");
        L.ln_ff = gamma(b + "1.layer_norm.weight");
        L.q = weight(b + "0.SelfAttention.q.weight");
        L.k = weight(b + "0.SelfAttention.k.weight");
        L.v = weight(b + "0.SelfAttention.v.weight");
        L.o = weight(b + "0.SelfAttention.o.weight");
        L.rel_bias = weight(b + "0.SelfAttention.relative_attention_bias.weight");
        L.wi0 = weight(b + "1.DenseReluDense.wi_0.weight");
        L.wi1 = weight(b + "1.DenseReluDense.wi_1.weight");
        L.wo = weight(b + "1.DenseReluDense.wo.weight");
    }

    embed_ = weight("shared.weight");
    final_ln_ = gamma("encoder.final_layer_norm.weight");

    // Zero bias buffer for the bias-free linears (largest output width is d_ff). The UMT5 linears have
    // no bias; vision_linear_bias reads the bias in the activation dtype, so this is BF16 zero (0x0000).
    {
        const int64_t n = std::max(dims_.d_model, dims_.d_ff);
        std::vector<uint16_t> zeros((size_t)n, 0);
        zero_bias_ = DeviceBuffer<uint16_t>::from_host(std::move(zeros), "wan_txt zero_bias");
    }
}

float *WanTxt::upload_wide(const uint16_t *dev_bits, int64_t n, const std::string &name) {
    DeviceBuffer<float> buf = DeviceBuffer<float>::from_host(read_back_wide(dev_bits, n, "WanTxt::upload_wide"), name);
    float *p = buf.get();
    widened_.push_back(std::move(buf));
    return p;
}

std::vector<float> WanTxt::read_back_wide(const uint16_t *dev_bits, int64_t n, const char *fn) {
    std::vector<uint16_t> bits((size_t)n);
    STRIX_HIP_CHECK(hipMemcpy(bits.data(), dev_bits, (size_t)n * 2, hipMemcpyDeviceToHost), fn, ": read back ", n,
                    " bf16");
    std::vector<float> out((size_t)n);
    for (int64_t j = 0; j < n; ++j) {
        uint32_t u = (uint32_t)bits[j] << 16;
        std::memcpy(&out[j], &u, 4);
    }
    return out;
}

const uint16_t *WanTxt::weight(const std::string &name) const {
    auto it = weights_.find(name);
    STRIX_CHECK(it != weights_.end(), "WanTxt: missing weight ", name);
    return it->second;
}

const float *WanTxt::gamma(const std::string &name) const {
    auto it = gammas_.find(name);
    STRIX_CHECK(it != gammas_.end(), "WanTxt: missing gamma ", name);
    return it->second;
}

// UMT5 relative-position bucketing (mirrors UMT5Attention._relative_position_bucket for the encoder:
// buckets are halved, a positive relative position offsets by half, then small distances use exact
// buckets and large ones a log-spaced bucket capped at the last). rel_pos = key - query.
int32_t WanTxt::relative_position_bucket(int64_t rel_pos, int64_t num_buckets, int64_t max_distance) {
    num_buckets /= 2;
    const int64_t rel_buckets = (rel_pos > 0) ? num_buckets : 0;
    const int64_t abs_rp = rel_pos < 0 ? -rel_pos : rel_pos;
    const int64_t max_exact = num_buckets / 2;
    int64_t bucket;
    if (abs_rp < max_exact) {
        bucket = abs_rp;
    } else {
        const double log_ratio =
            std::log((double)abs_rp / (double)max_exact) / std::log((double)max_distance / (double)max_exact);
        const double lr = log_ratio * (double)(num_buckets - max_exact);
        int64_t large = max_exact + (int64_t)lr;  // truncation toward zero (matches .to(torch.long))
        if (large > num_buckets - 1) large = num_buckets - 1;
        if (large < 0) large = 0;
        bucket = large;
    }
    return (int32_t)(rel_buckets + bucket);
}

void WanTxt::encode(const int32_t *token_ids, const int32_t *attention_mask, int64_t seq, void *out,
                    hipStream_t stream) const {
    const char *fn = "WanTxt::encode";
    STRIX_CHECK(token_ids && attention_mask && out && seq >= 1, fn, ": bad args");
    const int64_t D = dims_.d_model, F = dims_.d_ff, H = dims_.heads, HD = dims_.d_kv;
    const float finfo_min = -3.38953139e38f;  // torch.finfo(bfloat16).min

    // Host-side derivations: the per-key mask contribution and the relative-position bucket matrix.
    std::vector<float> mask_eff((size_t)seq);
    for (int64_t k = 0; k < seq; ++k) mask_eff[(size_t)k] = (1.0f - (float)attention_mask[k]) * finfo_min;
    std::vector<int32_t> bucket((size_t)seq * seq);
    for (int64_t qi = 0; qi < seq; ++qi)
        for (int64_t ki = 0; ki < seq; ++ki)
            bucket[(size_t)qi * seq + ki] = relative_position_bucket(ki - qi, dims_.num_buckets, dims_.max_distance);

    DeviceBuffer<int32_t> ids_dev = DeviceBuffer<int32_t>::from_host(
        std::vector<int32_t>(token_ids, token_ids + seq), "wan_txt ids");
    DeviceBuffer<float> mask_dev = DeviceBuffer<float>::from_host(std::move(mask_eff), "wan_txt mask");
    DeviceBuffer<int32_t> bucket_dev = DeviceBuffer<int32_t>::from_host(std::move(bucket), "wan_txt bucket");

    // Scratch.
    DeviceBuffer<uint16_t> x((size_t)seq * D, "wan_txt x");
    DeviceBuffer<uint16_t> h((size_t)seq * D, "wan_txt h");
    DeviceBuffer<uint16_t> q((size_t)seq * D, "wan_txt q");
    DeviceBuffer<uint16_t> k((size_t)seq * D, "wan_txt k");
    DeviceBuffer<uint16_t> v((size_t)seq * D, "wan_txt v");
    DeviceBuffer<uint16_t> attn((size_t)seq * D, "wan_txt attn");
    DeviceBuffer<uint16_t> o((size_t)seq * D, "wan_txt o");
    DeviceBuffer<uint16_t> h0((size_t)seq * F, "wan_txt h0");
    DeviceBuffer<uint16_t> h1((size_t)seq * F, "wan_txt h1");
    DeviceBuffer<uint16_t> p((size_t)seq * F, "wan_txt p");

    kernels::umt5_embed(embed_, ids_dev.get(), x.get(), seq, D, stream);

    for (int64_t li = 0; li < dims_.layers; ++li) {
        const PerLayer &L = layers_[(size_t)li];
        // pre-norm self-attention + relative-position bias, then residual.
        kernels::rmsnorm_standard(x.get(), L.ln_attn, h.get(), seq, D, dims_.eps, act_, stream);
        kernels::vision_linear_bias(h.get(), L.q, zero_bias_.get(), q.get(), seq, D, D, act_, stream);
        kernels::vision_linear_bias(h.get(), L.k, zero_bias_.get(), k.get(), seq, D, D, act_, stream);
        kernels::vision_linear_bias(h.get(), L.v, zero_bias_.get(), v.get(), seq, D, D, act_, stream);
        kernels::umt5_attn(q.get(), k.get(), v.get(), bucket_dev.get(), L.rel_bias, mask_dev.get(), attn.get(), seq, H,
                           HD, stream);
        kernels::vision_linear_bias(attn.get(), L.o, zero_bias_.get(), o.get(), seq, D, D, act_, stream);
        kernels::wan_add(x.get(), o.get(), x.get(), seq * D, act_, stream);
        // pre-norm gated GEGLU FFN, then residual.
        kernels::rmsnorm_standard(x.get(), L.ln_ff, h.get(), seq, D, dims_.eps, act_, stream);
        kernels::vision_linear_bias(h.get(), L.wi0, zero_bias_.get(), h0.get(), seq, F, D, act_, stream);
        kernels::vision_linear_bias(h.get(), L.wi1, zero_bias_.get(), h1.get(), seq, F, D, act_, stream);
        kernels::umt5_gelu_mul(h0.get(), h1.get(), p.get(), seq * F, stream);
        kernels::vision_linear_bias(p.get(), L.wo, zero_bias_.get(), o.get(), seq, D, F, act_, stream);
        kernels::wan_add(x.get(), o.get(), x.get(), seq * D, act_, stream);
    }

    kernels::rmsnorm_standard(x.get(), final_ln_, out, seq, D, dims_.eps, act_, stream);
}

}  // namespace strix
