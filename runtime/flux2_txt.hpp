#pragma once

// The FLUX.2 (klein) text encoder inside the engine: prompt string -> the DiT's conditioning
// embedding. The encoder is a plain Qwen3-8B causal decoder (36 layers, hidden 4096, GQA 32:8,
// head_dim 128, SwiGLU FFN 12288, vocab 151936; rope_theta / rms_norm_eps read from the .faf meta)
// with no lm_head. Flux2KleinPipeline._get_qwen3_prompt_embeds (diffusers) runs it with
// output_hidden_states=True and conditions on hidden_states[9], [18], [27] CONCATENATED along the
// feature dim: 3 x 4096 = 12288 = the DiT's joint_attention_dim / context_embedder input, shaped
// [1, seq, 12288] (batch 1 here).
//
// Hidden-state indexing (the subtle part): transformers' hidden_states[0] is the EMBEDDING output
// and hidden_states[k] (k >= 1) is the output of decoder layer k-1 - 4.x appends the pre-layer
// state inside the layer loop, and 5.x's output_capturing hook (transformers/utils/
// output_capturing.py, on Qwen3DecoderLayer) prepends layer 0's input; both give the same tuple of
// length num_layers + 1. The pipeline's (9, 18, 27) therefore select the residual stream AFTER
// 0-based decoder layers 8, 17, 26 - kTapLayers below - and NOT after layers 9/18/27. The final
// RMSNorm ("norm" in the .faf) is NOT applied: it sits on the logits path only, and the pipeline
// takes the raw pre-norm hidden states (verified against transformers 5.27.1's hook behaviour and
// diffusers 0.43.0's pipeline_flux2_klein.py; the parity run against the HF forward confirms it).
//
// Prompt formatting: the pipeline applies the tokenizer's chat template with a single user message,
// add_generation_prompt=True and enable_thinking=False. The exact jinja lives in the checkpoint's
// tokenizer dir (FLUX.2-klein-9B/tokenizer/chat_template.jinja); for this message shape it renders
// verbatim to flux2_txt_chat_template() below (hardcoded; the smoke tool + the parity script check
// the token ids against AutoTokenizer(tokenizer dir).encode of the templated string). The pipeline
// truncates the templated sequence at max_sequence_length = 512 tokens - forward() refuses more.
// Padding is irrelevant to the result: the pipeline right-pads to 512 with an attention mask, and
// Qwen3 positions real tokens 0..n-1 either way (5.x: position_ids = arange; 4.x: mask cumsum), so
// the runtime encodes exactly n real tokens with no padding.
//
// Weights arrive bit-exact as BF16 rows (formats/convert_flux2.cpp's build_txt; merged
// self_attn.kv [2*kv_hidden, hidden] and mlp.gate_up [2*inter, hidden], "model." prefix dropped);
// everything the forward reads is shape-checked at load. Norms are widened to FP32 (the engine
// convention). BF16, batch 1, a single forward - no KV cache across calls.
//
// Per layer (identical kernel set to runtime/qwen_image_txt.cpp - same Qwen3-family forward):
//   x = x + o_proj( causal_gqa( rmsnorm_std(x) ) )      q/k: rmsnorm_std then rope_apply_half;
//   x = x + down( swiglu( gate_up( rmsnorm_std(x) ) ) ) GQA via kv_repeat_heads + pixtral attn.
// After the tapped layers' residual the stream is ALSO written (out-of-place, same add) into the
// output's feature slice - the tap is a second destination for the identical x + proj values.

#include "common/hip_runtime.hpp"
#include "formats/faf.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/faf_loader.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strix {

// The pipeline's prompt cap: Flux2KleinPipeline tokenizes with truncation=True, max_length=512.
inline constexpr int64_t kFlux2TxtMaxSeq = 512;

// The pipeline's hidden-state indices (hidden_states_layers=(9, 18, 27) in
// _get_qwen3_prompt_embeds) and the 0-based decoder layers they select (hidden_states[k] is the
// output of layer k-1 - see the header comment). Feature slice i of the output holds tap i.
inline constexpr int64_t kFlux2TxtTapIndices[3] = {9, 18, 27};
inline constexpr int64_t kFlux2TxtTapLayers[3] = {8, 17, 26};
inline constexpr int64_t kFlux2TxtNumTaps = 3;

// The chat template exactly as the checkpoint's tokenizer renders a single user message with
// add_generation_prompt=True, enable_thinking=False (FLUX.2-klein-9B/tokenizer/
// chat_template.jinja: the user-message branch emits '<|im_start|>user\n{prompt}\n<|im_end|>\n',
// then the generation-prompt tail emits '<|im_start|>assistant\n' followed - because thinking is
// disabled - by the empty '<think>\n\n</think>\n\n' block). Verified token-for-token against
// AutoTokenizer(FLUX.2-klein-9B/tokenizer).apply_chat_template(...) + encode.
inline std::string flux2_txt_chat_template(const std::string &prompt) {
    return std::string("<|im_start|>user\n") + prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
}

struct Flux2TxtDims {
    int64_t hidden = 0;   // 4096
    int64_t heads = 0;    // 32 query heads
    int64_t kv_heads = 0; // 8
    int64_t head_dim = 128;
    int64_t inter = 0;    // 12288
    int64_t layers = 0;   // 36
    int64_t vocab = 0;    // 151936
    float eps = 1e-6f;
    float rope_theta = 1e6f;
};

// Scratch pointers for one forward (the caller owns the memory - the tower pattern).
struct Flux2TxtScratch {
    void *x = nullptr;     // [rows, hidden]: the persistent residual stream
    void *ln = nullptr;    // [rows, hidden]: norm scratch (input + post-attn layernorm)
    void *q = nullptr;     // [rows, hidden]: q GEMM out, then norm+rope in place
    void *k = nullptr;     // [rows, kv_hidden]: k GEMM out, then norm+rope in place
    void *v = nullptr;     // [rows, kv_hidden]
    void *k_rep = nullptr; // [rows, hidden]: k repeated to the query head count
    void *v_rep = nullptr; // [rows, hidden]
    void *attn = nullptr;  // [rows, hidden]: attention output
    void *proj = nullptr;  // [rows, hidden]: o_proj / mlp output
    void *gu = nullptr;    // [rows, 2*inter]: gate_up output
    void *h = nullptr;     // [rows, inter]: swiglu output
};

struct Flux2TxtScratchBuffers {
    DeviceBuffer<uint8_t> x, ln, q, k, v, k_rep, v_rep, attn, proj, gu, h;
    int64_t rows_ = 0;

    void ensure(const class Flux2Txt &V, int64_t rows);
    Flux2TxtScratch scratch() const {
        return {x.get(),     ln.get(),    q.get(),    k.get(),     v.get(),
                k_rep.get(), v_rep.get(), attn.get(), proj.get(),  gu.get(), h.get()};
    }
};

class Flux2Txt {
public:
    // path: a flux2_txt.faf from convert_flux2's BF16 pass. Loads the whole file to the device
    // (FafDevice) and shape-checks every tensor the forward reads, naming the first miss.
    explicit Flux2Txt(const std::string &path, kernels::Act act = kernels::Act::BF16);

    const Flux2TxtDims &dims() const { return dims_; }
    kernels::Act act() const { return act_; }
    const std::string &path() const { return path_; }

    // Encode token ids [n] (device int32, 1 <= n <= kFlux2TxtMaxSeq) to the conditioning embedding
    // [n, 3*hidden] ROW-MAJOR (activation dtype): row t = [tap0_t | tap1_t | tap2_t], i.e. feature
    // slice i of row t holds hidden_states[kFlux2TxtTapIndices[i]][t] = the residual stream after
    // decoder layer kFlux2TxtTapLayers[i] - the pipeline's stack+permute+reshape layout. Resets and checks the
    // embedding error slot (an out-of-range id throws). The stream is synced by the caller.
    void forward(const int32_t *ids, int64_t n, void *emb_out, const Flux2TxtScratch &scratch,
                 hipStream_t stream) const;

    // The rope inverse frequencies [head_dim/2] (device) - exposed for tools/tests.
    const DeviceBuffer<float> &inv_freq() const { return inv_freq_; }

private:
    struct PerLayer {
        const float *input_ln = nullptr;   // [hidden]
        const float *post_ln = nullptr;    // [hidden]
        const float *q_norm = nullptr;     // [head_dim]
        const float *k_norm = nullptr;     // [head_dim]
        const uint16_t *q_proj = nullptr;  // [heads*head_dim, hidden]
        const uint16_t *kv = nullptr;      // [2*kv_heads*head_dim, hidden] (k|v merged)
        const uint16_t *o_proj = nullptr;  // [hidden, heads*head_dim]
        const uint16_t *gate_up = nullptr; // [2*inter, hidden]
        const uint16_t *down = nullptr;    // [hidden, inter]
    };

    float *upload_wide(const std::string &name, int64_t n);
    std::vector<float> read_back_wide(const uint16_t *dev_bits, int64_t n, const char *fn);
    // True for the decoder layers whose post-residual stream is tapped into emb_out.
    static bool is_tap(int64_t L, int64_t *slot_out);

    std::string path_;
    kernels::Act act_;
    std::unique_ptr<FafDevice> w_;
    Flux2TxtDims dims_;
    const uint16_t *embed_w_ = nullptr;  // [vocab, hidden]
    std::vector<PerLayer> layers_;
    std::vector<DeviceBuffer<float>> widened_;  // keeps the FP32 norm weights alive
    DeviceBuffer<float> inv_freq_;              // [head_dim/2]
    DeviceBuffer<uint8_t> emb_err_;             // one EmbeddingError slot (8 bytes)
};

}  // namespace strix
