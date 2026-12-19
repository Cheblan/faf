#pragma once

// The Qwen-Image-2.1 text encoder (Qwen3-VL text side) inside the engine: prompt token ids ->
// [seq, hidden] conditioning embeddings for the DiT. A plain causal Qwen3 decoder (36 layers,
// GQA 32:8, per-head QK norm, half-split rope theta 5e6, SwiGLU FFN) with no lm_head.
//
// The output is the last decoder layer's output *before* the encoder's final RMSNorm - exactly what
// diffusers' QwenImage21Pipeline conditions on. That pipeline hooks text_model.norm to neutralise the
// norm (the DiT was trained on the pre-norm hidden states; a wrong norm is "a third of the signal"
// and shows up first in rendered text), so the "norm" tensor is deliberately NOT applied here.
//
// Weights arrive bit-exact as BF16 rows (formats/convert_qwen_image.cpp build_txt; merged
// self_attn.kv [2*kv_hidden, hidden] and mlp.gate_up [2*inter, hidden]); everything the forward
// reads is shape-checked at load. Norms are widened to FP32 (the engine convention). BF16, batch 1,
// a single forward - no KV cache across calls (the DiT caches the text K/V for its own steps).
//
// Per layer:
//   x = x + o_proj( causal_gqa( rmsnorm_std(x) ) )      q/k: rmsnorm_std then rope_apply_half;
//   x = x + down( swiglu( gate_up( rmsnorm_std(x) ) ) ) GQA via kv_repeat_heads + pixtral attn.
// The trunk's fused attention is zero-centred + gated (Qwen4), so it is not used here; the encoder
// normalises with rmsnorm_standard and attends with pixtral_vision_attn_split (causal, MHA).

#include "common/hip_runtime.hpp"
#include "formats/faf.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/faf_loader.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strix {

struct QwenImageTxtDims {
    int64_t hidden = 0;      // 4096
    int64_t heads = 0;       // 32 query heads
    int64_t kv_heads = 0;    // 8
    int64_t head_dim = 128;
    int64_t inter = 0;       // 12288
    int64_t layers = 0;      // 36
    int64_t vocab = 0;       // 151936
    float eps = 1e-6f;
    float rope_theta = 5e6f;
};

// Scratch pointers for one forward (the caller owns the memory - the tower pattern).
struct QwenImageTxtScratch {
    void *x = nullptr;       // [rows, hidden]: the persistent residual stream
    void *ln = nullptr;      // [rows, hidden]: norm scratch (input + post-attn layernorm)
    void *q = nullptr;       // [rows, hidden]: q GEMM out, then norm+rope in place
    void *k = nullptr;       // [rows, kv_hidden]: k GEMM out, then norm+rope in place
    void *v = nullptr;       // [rows, kv_hidden]
    void *k_rep = nullptr;   // [rows, hidden]: k repeated to the query head count
    void *v_rep = nullptr;   // [rows, hidden]
    void *attn = nullptr;    // [rows, hidden]: attention output
    void *proj = nullptr;    // [rows, hidden]: o_proj / mlp output
    void *gu = nullptr;      // [rows, 2*inter]: gate_up output
    void *h = nullptr;       // [rows, inter]: swiglu output
};

struct QwenImageTxtScratchBuffers {
    DeviceBuffer<uint8_t> x, ln, q, k, v, k_rep, v_rep, attn, proj, gu, h;
    int64_t rows_ = 0;

    void ensure(const class QwenImageTxt &V, int64_t rows);
    QwenImageTxtScratch scratch() const {
        return {x.get(),     ln.get(),    q.get(),    k.get(),     v.get(),
                k_rep.get(), v_rep.get(), attn.get(), proj.get(),  gu.get(), h.get()};
    }
};

class QwenImageTxt {
public:
    // path: a qwen_image_txt.faf from convert_qwen_image's BF16 pass. Loads the whole file to the
    // device (FafDevice) and shape-checks every tensor the forward reads, naming the first miss.
    explicit QwenImageTxt(const std::string &path, kernels::Act act = kernels::Act::BF16);

    const QwenImageTxtDims &dims() const { return dims_; }
    kernels::Act act() const { return act_; }
    const std::string &path() const { return path_; }

    // Encode token ids [n] (device int32) to embeddings [n, hidden] (activation dtype). Resets and
    // checks the embedding error slot (an out-of-range id throws). The stream is synced by the caller.
    void forward(const int32_t *ids, int64_t n, void *emb_out, const QwenImageTxtScratch &scratch,
                 hipStream_t stream) const;

    // The rope inverse frequencies [head_dim/2] (device) - exposed for tools/tests.
    const DeviceBuffer<float> &inv_freq() const { return inv_freq_; }

private:
    struct PerLayer {
        const float *input_ln = nullptr;    // [hidden]
        const float *post_ln = nullptr;     // [hidden]
        const float *q_norm = nullptr;      // [head_dim]
        const float *k_norm = nullptr;      // [head_dim]
        const uint16_t *q_proj = nullptr;   // [heads*head_dim, hidden]
        const uint16_t *kv = nullptr;       // [2*kv_heads*head_dim, hidden] (k|v merged)
        const uint16_t *o_proj = nullptr;   // [hidden, heads*head_dim]
        const uint16_t *gate_up = nullptr;  // [2*inter, hidden]
        const uint16_t *down = nullptr;     // [hidden, inter]
    };

    float *upload_wide(const std::string &name, int64_t n);
    std::vector<float> read_back_wide(const uint16_t *dev_bits, int64_t n, const char *fn);

    std::string path_;
    kernels::Act act_;
    std::unique_ptr<FafDevice> w_;
    QwenImageTxtDims dims_;
    const uint16_t *embed_w_ = nullptr;  // [vocab, hidden]
    std::vector<PerLayer> layers_;
    std::vector<DeviceBuffer<float>> widened_;  // keeps the FP32 norm weights alive
    DeviceBuffer<float> inv_freq_;              // [head_dim/2]
    DeviceBuffer<uint8_t> emb_err_;             // one EmbeddingError slot (8 bytes)
};

}  // namespace strix
