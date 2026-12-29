#pragma once

// The LTX-2.5 Gemma4Unified text encoder inside the engine: prompt token ids -> the packed
// per-layer hidden states [seq, 188160] the LTX2 connectors consume. This is the one stage the
// LTX video backend was missing (see the PLUG-IN POINT in serve/video_backend_ltx.cpp); with it
// wired, text_encode() runs in-process and any prompt works live.
//
// Architecture (transformers gemma4_unified, text side, "gemma4-12b-ltx-v1"):
//   48 layers, 5:1 sliding:full (full at 5,11,...,47). Per-layer attention geometry VARIES:
//     sliding (x40): head_dim 256, 16 query : 8 kv heads, has v_proj,  RoPE theta 1e4
//     full    ( x8): head_dim 512, 16 query : 1 kv  heads, v = k,      RoPE theta 1e6
//   sliding_window 1024 >= the 1024-token prompt, so sliding layers are mask-identical to causal
//   full attention -- one causal kernel serves both; only the RoPE theta differs. num_kv_shared_
//   layers = 0, so KV sharing is inactive (every layer computes its own q/k/v). scaling = 1.0.
//
// Per-layer block (the Gemma3 sandwich -- the post-norms sit AFTER attn/mlp, before the residual):
//   x = x + post_attention_ln(  attn( input_ln(x) ) )            q/k/v per-head RMSnorm, RoPE, causal
//   x = x + post_feedforward_ln( mlp( pre_feedforward_ln(x) ) )  SwiGLU with gelu_pytorch_tanh
//   x = x * layer_scalar
// Embedding is scaled by sqrt(hidden)=sqrt(3840). The connectors pack the embedding + all 48 layer
// outputs = 49 hidden states [seq,3840] each, stacked layer-fastest: packed[t, c*49 + l] =
// hidden[l][t, c] -> [seq, 3840*49 = 188160].
//
// Weights arrive BF16 verbatim from convert_ltx2 (names as-is under model.language_model.*). Norms
// are widened to FP32 (the engine convention). Batch 1, a single forward, no KV cache. The MLP
// activation is gelu_pytorch_tanh, so the gate/up product uses kernels::umt5_gelu_mul (the UMT5
// GEGLU kernel), not the silu swiglu.

#include "common/hip_runtime.hpp"
#include "formats/faf.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/faf_loader.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strix {

struct Ltx2TxtDims {
    int64_t hidden = 3840;
    int64_t inter = 15360;
    int64_t layers = 48;
    int64_t vocab = 262144;
    int64_t heads = 16;             // query heads (uniform)
    float eps = 1e-6f;
    float embed_scale = 0.0f;       // sqrt(hidden), applied to the embedding lookup
    // Per-layer-type rope inverse frequencies [head_dim/2], device. Full layers use proportional
    // RoPE with partial_rotary_factor 0.25: only the first head_dim*0.25/2 frequencies rotate, the
    // rest are zero (no rotation). Sliding layers are default RoPE (all frequencies rotate).
    int64_t sliding_head_dim = 256;
    int64_t full_head_dim = 512;
    int64_t sliding_kv_heads = 8;
    int64_t full_kv_heads = 1;
    double sliding_rope_theta = 1e4;
    double full_rope_theta = 1e6;
    double full_rope_proportion = 0.25;
};

// One layer's weights + geometry. head_dim / kv_heads / has_v differ between sliding and full.
struct Ltx2TxtLayer {
    const float *input_ln = nullptr;         // [hidden]
    const float *post_attention_ln = nullptr; // [hidden]
    const float *pre_ff_ln = nullptr;         // [hidden]
    const float *post_ff_ln = nullptr;        // [hidden]
    const float *q_norm = nullptr;            // [head_dim]
    const float *k_norm = nullptr;            // [head_dim]
    const float *v_norm = nullptr;            // [head_dim] (with_scale=False in the reference)
    float layer_scalar_val = 1.0f;            // the per-layer scalar (host value; x *= it after the MLP)
    const uint16_t *q_proj = nullptr;         // [heads*head_dim, hidden]
    const uint16_t *k_proj = nullptr;         // [kv_heads*head_dim, hidden]
    const uint16_t *v_proj = nullptr;         // [kv_heads*head_dim, hidden] OR null (full layers: v=k)
    const uint16_t *o_proj = nullptr;         // [hidden, heads*head_dim]
    const uint16_t *gate_proj = nullptr;      // [inter, hidden]
    const uint16_t *up_proj = nullptr;        // [inter, hidden]
    const uint16_t *down_proj = nullptr;      // [hidden, inter]
    bool sliding = false;
    int64_t head_dim = 0;
    int64_t kv_heads = 0;
};

// Scratch for one forward (the caller owns the memory - the tower pattern). Sizes depend on the
// largest per-layer geometry (full layers: head_dim 512). A plain void* view handed to forward/pack.
struct Ltx2TxtScratch {
    void *x = nullptr;        // [rows, hidden]: the persistent residual stream
    void *ln = nullptr;       // [rows, hidden]: norm scratch
    void *q = nullptr;        // [rows, heads*head_dim]: q GEMM out, then norm+rope in place
    void *k = nullptr;        // [rows, kv_heads*head_dim]: k GEMM out, then norm+rope in place
    void *v = nullptr;        // [rows, kv_heads*head_dim]
    void *k_rep = nullptr;    // [rows, heads*head_dim]: k repeated to the query head count
    void *v_rep = nullptr;    // [rows, heads*head_dim]
    void *attn = nullptr;     // [rows, heads*head_dim]: attention output (pre o_proj)
    void *proj = nullptr;     // [rows, hidden]: o_proj / down_proj output
    void *gate = nullptr;     // [rows, inter]
    void *up = nullptr;       // [rows, inter]
    void *h = nullptr;        // [rows, inter]: gelu(gate)*up
    void *hs = nullptr;       // [49, rows, hidden]: the captured hidden states (embedding + 48 layers)
};

// Owning allocation for one forward's scratch. ensure() (re)allocates for `rows` tokens; scratch()
// hands the void* view to Ltx2Txt::forward / pack.
class Ltx2Txt;
struct Ltx2TxtScratchBuffers {
    DeviceBuffer<uint8_t> x, ln, q, k, v, k_rep, v_rep, attn, proj, gate, up, h, hs;
    int64_t rows_ = 0;

    void ensure(const Ltx2Txt &V, int64_t rows);
    Ltx2TxtScratch scratch() const {
        return {x.get(),      ln.get(),     q.get(),      k.get(),      v.get(),
                k_rep.get(),  v_rep.get(),  attn.get(),   proj.get(),   gate.get(),
                up.get(),     h.get(),      hs.get()};
    }
};

class Ltx2Txt {
public:
    // path: an ltx2_txt.faf from convert_ltx2's BF16 pass. Loads the whole file to the device
    // (FafDevice) and shape-checks every tensor the forward reads, naming the first miss.
    explicit Ltx2Txt(const std::string &path, kernels::Act act = kernels::Act::BF16);

    const Ltx2TxtDims &dims() const { return dims_; }
    kernels::Act act() const { return act_; }

    // Run the 48-layer decoder over token ids [n] (device int32), capturing the embedding + all 48
    // layer outputs into scratch.hs ([49, n, hidden], activation dtype). Resets and checks the
    // embedding error slot (an out-of-range id throws). The stream is synced by the caller.
    void forward(const int32_t *ids, int64_t n, const Ltx2TxtScratch &scratch, hipStream_t stream) const;

    // Pack scratch.hs ([49, n, hidden] device) to the connector input pe [n, 188160] on the HOST as
    // FP32: pe[t, c*49 + l] = hidden[l][t, c] (layer index fastest-varying), matching diffusers'
    // stack(dim=-1).flatten(2,3). Runs its own D2H copy; the caller syncs the stream.
    void pack(const Ltx2TxtScratch &scratch, int64_t n, std::vector<float> &pe_out, hipStream_t stream) const;

    // The rope inverse frequencies [head_dim/2] (device), one per layer type - exposed for tools.
    const DeviceBuffer<float> &inv_freq_sliding() const { return inv_freq_sliding_; }
    const DeviceBuffer<float> &inv_freq_full() const { return inv_freq_full_; }

private:
    float *upload_wide(const std::string &name, int64_t n);
    std::vector<float> read_back_wide(const uint16_t *dev_bits, int64_t n, const char *fn);
    DeviceBuffer<float> make_inv_freq(int64_t head_dim, double theta);

    std::string path_;
    kernels::Act act_;
    std::unique_ptr<FafDevice> w_;
    Ltx2TxtDims dims_;
    const uint16_t *embed_w_ = nullptr;  // [vocab, hidden]
    const float *final_norm_ = nullptr;  // [hidden] model.language_model.norm: applied to the LAST hidden state
    std::vector<Ltx2TxtLayer> layers_;
    std::vector<DeviceBuffer<float>> widened_;  // keeps the FP32 norm weights alive
    DeviceBuffer<float> inv_freq_sliding_;      // [sliding_head_dim/2]
    DeviceBuffer<float> inv_freq_full_;         // [full_head_dim/2]
    DeviceBuffer<uint8_t> emb_err_;             // one EmbeddingError slot
};

}  // namespace strix
