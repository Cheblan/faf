#include "runtime/qwen_image_txt.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/embedding.hpp"
#include "kernels/linear_wmma.hpp"
#include "kernels/norm.hpp"
#include "kernels/residual.hpp"
#include "kernels/swiglu.hpp"
#include "kernels/txt_attn.hpp"
#include "kernels/vision.hpp"

#include <cmath>
#include <cstring>

namespace strix {

namespace {

// The shape of a tensor by name, or nullptr. Used to derive `inter` (the FFN width is not in the
// text-side metadata; it is half of layer 0's merged gate_up rows).
const std::vector<int64_t> *faf_shape(const FafFile &f, const std::string &name) {
    for (const auto &t : f.tensors())
        if (t.name == name) return &t.shape;
    return nullptr;
}

}  // namespace

QwenImageTxt::QwenImageTxt(const std::string &path, kernels::Act act) : path_(path), act_(act) {
    w_ = std::make_unique<FafDevice>(path, 8);
    const FafFile &f = w_->file();
    const char *fn = "QwenImageTxt";

    const std::string arch = f.meta("arch");
    STRIX_CHECK(arch == "qwen_image_txt", fn, ": arch=", arch, ", expected qwen_image_txt");

    dims_.hidden = std::stoll(f.meta("hidden"));
    dims_.heads = std::stoll(f.meta("heads"));
    dims_.kv_heads = std::stoll(f.meta("kv_heads"));
    dims_.head_dim = std::stoll(f.meta("head_dim"));
    dims_.layers = std::stoll(f.meta("num_layers"));
    dims_.vocab = std::stoll(f.meta("vocab"));
    dims_.eps = std::stof(f.meta("rms_norm_eps"));
    dims_.rope_theta = std::stof(f.meta("rope_theta"));

    // inter is not in the metadata; derive it from layer 0's merged gate_up ([2*inter, hidden]).
    const std::vector<int64_t> *gu = faf_shape(f, "layers.0.mlp.gate_up");
    STRIX_CHECK(gu != nullptr && gu->size() == 2, fn, ": layers.0.mlp.gate_up missing or not rank-2");
    STRIX_CHECK((*gu)[1] == dims_.hidden, fn, ": gate_up in_features=", (*gu)[1], " != hidden=", dims_.hidden);
    dims_.inter = (*gu)[0] / 2;
    STRIX_CHECK(dims_.inter > 0, fn, ": derived inter=", dims_.inter);

    const int64_t H = dims_.hidden;
    const int64_t kv_hidden = dims_.kv_heads * dims_.head_dim;
    const int64_t q_dim = dims_.heads * dims_.head_dim;

    embed_w_ = w_->bf16("embed_tokens", {dims_.vocab, H});
    emb_err_ = DeviceBuffer<uint8_t>(sizeof(kernels::EmbeddingError), "txt emb_err");

    layers_.resize(dims_.layers);
    for (int64_t L = 0; L < dims_.layers; ++L) {
        const std::string P = "layers." + std::to_string(L) + ".";
        PerLayer &l = layers_[L];
        l.input_ln = upload_wide(P + "input_layernorm", H);
        l.post_ln = upload_wide(P + "post_attention_layernorm", H);
        l.q_norm = upload_wide(P + "self_attn.q_norm", dims_.head_dim);
        l.k_norm = upload_wide(P + "self_attn.k_norm", dims_.head_dim);
        l.q_proj = w_->bf16(P + "self_attn.q_proj", {q_dim, H});
        l.kv = w_->bf16(P + "self_attn.kv", {2 * kv_hidden, H});
        l.o_proj = w_->bf16(P + "self_attn.o_proj", {H, q_dim});
        l.gate_up = w_->bf16(P + "mlp.gate_up", {2 * dims_.inter, H});
        l.down = w_->bf16(P + "mlp.down_proj", {H, dims_.inter});
    }

    // inv_freq[i] = theta^(-2i/head_dim) - HF's 1/(base^(arange(0, dim, 2)/dim)), in FP32.
    std::vector<float> inv_freq(dims_.head_dim / 2);
    for (int64_t i = 0; i < dims_.head_dim / 2; ++i)
        inv_freq[i] = std::pow(dims_.rope_theta, -2.0f * (float)i / (float)dims_.head_dim);
    inv_freq_ = DeviceBuffer<float>::from_host(inv_freq, "txt inv_freq");
}

float *QwenImageTxt::upload_wide(const std::string &name, int64_t n) {
    const char *fn = "QwenImageTxt::upload_wide";
    const uint16_t *bits = w_->bf16(name, {n});
    DeviceBuffer<float> buf = DeviceBuffer<float>::from_host(read_back_wide(bits, n, fn), name);
    float *p = buf.get();
    widened_.push_back(std::move(buf));
    return p;
}

std::vector<float> QwenImageTxt::read_back_wide(const uint16_t *dev_bits, int64_t n, const char *fn) {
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

void QwenImageTxt::forward(const int32_t *ids, int64_t n, void *emb_out, const QwenImageTxtScratch &s,
                          hipStream_t stream) const {
    const char *fn = "QwenImageTxt::forward";
    STRIX_CHECK(ids != nullptr && emb_out != nullptr && n >= 1, fn, ": null pointer or n=", n);
    const int64_t H = dims_.hidden;
    const int64_t kv_hidden = dims_.kv_heads * dims_.head_dim;
    const int64_t q_dim = dims_.heads * dims_.head_dim;

    // Embedding lookup; the error slot is reset then checked so a bad id fails before the layers run.
    kernels::reset_embedding_error(reinterpret_cast<kernels::EmbeddingError *>(emb_err_.get()), stream);
    kernels::embedding_lookup(ids, n, embed_w_, dims_.vocab, H, s.x, act_,
                              reinterpret_cast<kernels::EmbeddingError *>(emb_err_.get()), stream);
    kernels::EmbeddingError err{};
    STRIX_HIP_CHECK(hipMemcpy(&err, emb_err_.get(), sizeof(err), hipMemcpyDeviceToHost), fn, ": emb err readback");
    STRIX_CHECK(err.packed == ~0ull, fn, ": token id out of range (packed=", err.packed, ")");

    for (int64_t L = 0; L < dims_.layers; ++L) {
        const PerLayer &l = layers_[L];
        // Attention: norm -> q/k/v -> per-head q/k norm -> rope -> GQA repeat -> causal MHA -> o_proj.
        kernels::rmsnorm_standard(s.x, l.input_ln, s.ln, n, H, dims_.eps, act_, stream);
        kernels::linear_bf16w_wmma(s.ln, l.q_proj, s.q, n, q_dim, H, act_, act_, stream);
        kernels::linear_bf16w_wmma(s.ln, l.kv, s.k, n, kv_hidden, H, act_, act_, stream);
        kernels::linear_bf16w_wmma(s.ln, l.kv + (size_t)kv_hidden * H, s.v, n, kv_hidden, H, act_, act_, stream);
        kernels::rmsnorm_standard(s.q, l.q_norm, s.q, n * dims_.heads, dims_.head_dim, dims_.eps, act_, stream);
        kernels::rope_apply_half(s.q, s.q, inv_freq_.get(), n, dims_.heads, dims_.head_dim, 0, act_, stream);
        kernels::rmsnorm_standard(s.k, l.k_norm, s.k, n * dims_.kv_heads, dims_.head_dim, dims_.eps, act_, stream);
        kernels::rope_apply_half(s.k, s.k, inv_freq_.get(), n, dims_.kv_heads, dims_.head_dim, 0, act_, stream);
        kernels::kv_repeat_heads(s.k, s.v, s.k_rep, s.v_rep, n, dims_.kv_heads, dims_.heads, dims_.head_dim, act_,
                                 stream);
        kernels::pixtral_vision_attn_split(s.q, s.k_rep, s.v_rep, s.attn, n, n, dims_.heads, dims_.head_dim, q_dim,
                                           q_dim, q_dim, q_dim, true, act_, stream);
        kernels::linear_bf16w_wmma(s.attn, l.o_proj, s.proj, n, H, q_dim, act_, act_, stream);
        kernels::residual_add(s.x, s.proj, n * H, act_, stream);
        // MLP: norm -> gate_up -> swiglu -> down -> residual (the last layer writes emb_out).
        kernels::rmsnorm_standard(s.x, l.post_ln, s.ln, n, H, dims_.eps, act_, stream);
        kernels::linear_bf16w_wmma(s.ln, l.gate_up, s.gu, n, 2 * dims_.inter, H, act_, act_, stream);
        kernels::swiglu(s.gu, s.h, n, dims_.inter, act_, stream);
        kernels::linear_bf16w_wmma(s.h, l.down, s.proj, n, H, dims_.inter, act_, act_, stream);
        if (L == dims_.layers - 1)
            kernels::residual_add(s.x, s.proj, emb_out, n * H, act_, stream);
        else
            kernels::residual_add(s.x, s.proj, n * H, act_, stream);
    }
}

void QwenImageTxtScratchBuffers::ensure(const QwenImageTxt &V, int64_t rows) {
    const auto &D = V.dims();
    const size_t es = V.act() == kernels::Act::BF16 ? 2 : 4;
    const int64_t kv_hidden = D.kv_heads * D.head_dim;
    if (rows_ == rows && x.size() == (size_t)rows * D.hidden * es) return;
    rows_ = rows;
    x = DeviceBuffer<uint8_t>((size_t)rows * D.hidden * es, "txt x");
    ln = DeviceBuffer<uint8_t>((size_t)rows * D.hidden * es, "txt ln");
    q = DeviceBuffer<uint8_t>((size_t)rows * D.hidden * es, "txt q");
    attn = DeviceBuffer<uint8_t>((size_t)rows * D.hidden * es, "txt attn");
    proj = DeviceBuffer<uint8_t>((size_t)rows * D.hidden * es, "txt proj");
    k_rep = DeviceBuffer<uint8_t>((size_t)rows * D.hidden * es, "txt k_rep");
    v_rep = DeviceBuffer<uint8_t>((size_t)rows * D.hidden * es, "txt v_rep");
    k = DeviceBuffer<uint8_t>((size_t)rows * kv_hidden * es, "txt k");
    v = DeviceBuffer<uint8_t>((size_t)rows * kv_hidden * es, "txt v");
    gu = DeviceBuffer<uint8_t>((size_t)rows * 2 * D.inter * es, "txt gu");
    h = DeviceBuffer<uint8_t>((size_t)rows * D.inter * es, "txt h");
}

}  // namespace strix
