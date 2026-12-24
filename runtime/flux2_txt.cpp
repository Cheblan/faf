#include "runtime/flux2_txt.hpp"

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

// The shape of a tensor by name, or nullptr. Used to cross-check the meta's mlp against layer 0's
// merged gate_up ([2*inter, hidden]).
const std::vector<int64_t> *faf_shape(const FafFile &f, const std::string &name) {
    for (const auto &t : f.tensors())
        if (t.name == name) return &t.shape;
    return nullptr;
}

}  // namespace

bool Flux2Txt::is_tap(int64_t L, int64_t *slot_out) {
    for (int64_t i = 0; i < kFlux2TxtNumTaps; ++i) {
        if (kFlux2TxtTapLayers[i] == L) {
            *slot_out = i;
            return true;
        }
    }
    return false;
}

Flux2Txt::Flux2Txt(const std::string &path, kernels::Act act) : path_(path), act_(act) {
    w_ = std::make_unique<FafDevice>(path, 8);
    const FafFile &f = w_->file();
    const char *fn = "Flux2Txt";

    const std::string arch = f.meta("arch");
    STRIX_CHECK(arch == "flux2_txt", fn, ": arch=", arch, ", expected flux2_txt");

    dims_.hidden = std::stoll(f.meta("hidden"));
    dims_.heads = std::stoll(f.meta("heads"));
    dims_.kv_heads = std::stoll(f.meta("kv_heads"));
    dims_.head_dim = std::stoll(f.meta("head_dim"));
    dims_.layers = std::stoll(f.meta("num_layers"));
    dims_.vocab = std::stoll(f.meta("vocab"));
    dims_.inter = std::stoll(f.meta("mlp"));
    dims_.eps = std::stof(f.meta("rms_norm_eps"));
    dims_.rope_theta = std::stof(f.meta("rope_theta"));
    // The tapped layers must exist (the pipeline conditions on hidden_states of deep layers).
    STRIX_CHECK(dims_.layers > kFlux2TxtTapLayers[kFlux2TxtNumTaps - 1], fn, ": num_layers=", dims_.layers,
                ", but the taps need layer ", kFlux2TxtTapLayers[kFlux2TxtNumTaps - 1]);

    // The meta's mlp must agree with layer 0's merged gate_up ([2*inter, hidden]) - the two sources
    // of the FFN width, checked against each other rather than trusting either alone.
    const std::vector<int64_t> *gu = faf_shape(f, "layers.0.mlp.gate_up");
    STRIX_CHECK(gu != nullptr && gu->size() == 2, fn, ": layers.0.mlp.gate_up missing or not rank-2");
    STRIX_CHECK((*gu)[1] == dims_.hidden, fn, ": gate_up in_features=", (*gu)[1], " != hidden=", dims_.hidden);
    STRIX_CHECK((*gu)[0] == 2 * dims_.inter, fn, ": gate_up out_features=", (*gu)[0], " != 2*mlp=", 2 * dims_.inter);

    const int64_t H = dims_.hidden;
    const int64_t kv_hidden = dims_.kv_heads * dims_.head_dim;
    const int64_t q_dim = dims_.heads * dims_.head_dim;

    embed_w_ = w_->bf16("embed_tokens", {dims_.vocab, H});
    emb_err_ = DeviceBuffer<uint8_t>(sizeof(kernels::EmbeddingError), "flux2_txt emb_err");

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
    inv_freq_ = DeviceBuffer<float>::from_host(inv_freq, "flux2_txt inv_freq");
}

float *Flux2Txt::upload_wide(const std::string &name, int64_t n) {
    const char *fn = "Flux2Txt::upload_wide";
    const uint16_t *bits = w_->bf16(name, {n});
    DeviceBuffer<float> buf = DeviceBuffer<float>::from_host(read_back_wide(bits, n, fn), name);
    float *p = buf.get();
    widened_.push_back(std::move(buf));
    return p;
}

std::vector<float> Flux2Txt::read_back_wide(const uint16_t *dev_bits, int64_t n, const char *fn) {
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

void Flux2Txt::forward(const int32_t *ids, int64_t n, void *emb_out, const Flux2TxtScratch &s,
                       hipStream_t stream) const {
    const char *fn = "Flux2Txt::forward";
    STRIX_CHECK(ids != nullptr && emb_out != nullptr, fn, ": null pointer");
    STRIX_CHECK(n >= 1 && n <= kFlux2TxtMaxSeq, fn, ": n=", n, ", expected 1..", kFlux2TxtMaxSeq,
                " (the FLUX.2 pipeline truncates prompts at ", kFlux2TxtMaxSeq, " tokens)");
    const int64_t H = dims_.hidden;
    const int64_t kv_hidden = dims_.kv_heads * dims_.head_dim;
    const int64_t q_dim = dims_.heads * dims_.head_dim;
    const size_t es = act_ == kernels::Act::BF16 ? 2 : 4;  // activation element size (bytes)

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
        // MLP: norm -> gate_up -> swiglu -> down -> residual.
        kernels::rmsnorm_standard(s.x, l.post_ln, s.ln, n, H, dims_.eps, act_, stream);
        kernels::linear_bf16w_wmma(s.ln, l.gate_up, s.gu, n, 2 * dims_.inter, H, act_, act_, stream);
        kernels::swiglu(s.gu, s.h, n, dims_.inter, act_, stream);
        kernels::linear_bf16w_wmma(s.h, l.down, s.proj, n, H, dims_.inter, act_, act_, stream);
        // Tapped layer: hidden_states[kTapIndices[slot]] IS this layer's post-residual stream, so
        // write the identical x + proj into the output's feature slice too (out-of-place add -
        // same values, second destination - before the in-place add moves the stream on).
        // The output is ROW-MAJOR [n, 3*hidden]: row t's feature slice `slot` lives at element
        // (t*3 + slot)*hidden, so the tap is written per row (one out-of-place add each); a
        // single contiguous n*hidden write at emb_out + slot*hidden would overlap the other
        // slots' blocks for n > 1 (only row 0 would survive).
        int64_t slot = 0;
        if (is_tap(L, &slot)) {
            const uint8_t *xs = static_cast<const uint8_t *>(s.x);
            const uint8_t *ps = static_cast<const uint8_t *>(s.proj);
            uint8_t *dst = static_cast<uint8_t *>(emb_out) + (size_t)slot * H * es;
            for (int64_t t = 0; t < n; ++t)
                kernels::residual_add(xs + (size_t)t * H * es, ps + (size_t)t * H * es,
                                      dst + (size_t)t * 3 * H * es, H, act_, stream);
        }
        kernels::residual_add(s.x, s.proj, n * H, act_, stream);
    }
}

void Flux2TxtScratchBuffers::ensure(const Flux2Txt &V, int64_t rows) {
    const auto &D = V.dims();
    const size_t es = V.act() == kernels::Act::BF16 ? 2 : 4;
    const int64_t kv_hidden = D.kv_heads * D.head_dim;
    if (rows_ == rows && x.size() == (size_t)rows * D.hidden * es) return;
    rows_ = rows;
    x = DeviceBuffer<uint8_t>((size_t)rows * D.hidden * es, "flux2_txt x");
    ln = DeviceBuffer<uint8_t>((size_t)rows * D.hidden * es, "flux2_txt ln");
    q = DeviceBuffer<uint8_t>((size_t)rows * D.hidden * es, "flux2_txt q");
    attn = DeviceBuffer<uint8_t>((size_t)rows * D.hidden * es, "flux2_txt attn");
    proj = DeviceBuffer<uint8_t>((size_t)rows * D.hidden * es, "flux2_txt proj");
    k_rep = DeviceBuffer<uint8_t>((size_t)rows * D.hidden * es, "flux2_txt k_rep");
    v_rep = DeviceBuffer<uint8_t>((size_t)rows * D.hidden * es, "flux2_txt v_rep");
    k = DeviceBuffer<uint8_t>((size_t)rows * kv_hidden * es, "flux2_txt k");
    v = DeviceBuffer<uint8_t>((size_t)rows * kv_hidden * es, "flux2_txt v");
    gu = DeviceBuffer<uint8_t>((size_t)rows * 2 * D.inter * es, "flux2_txt gu");
    h = DeviceBuffer<uint8_t>((size_t)rows * D.inter * es, "flux2_txt h");
}

}  // namespace strix
