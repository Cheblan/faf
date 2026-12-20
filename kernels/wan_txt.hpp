#pragma once

// Wan2.2-TI2V-5B UMT5-XXL text encoder (UMT5EncoderModel) kernels. Encoder-only transformer: shared
// word embedding, 24 blocks of {pre-norm self-attention with a binned relative-position bias added to
// the UNscaled q·k scores, pre-norm gated GEGLU FFN}, final RMSNorm. BF16 activations, FP32 math, one
// rounding where an op stores - the engine's usual convention. The GEMM / RMSNorm / GELU primitives are
// reused from the trunk (vision.hpp / norm.hpp); these are the UMT5-specific pieces.

#include "kernels/types.hpp"

#include "common/hip_runtime.hpp"

#include <cstdint>

namespace strix::kernels {

// Embedding gather: out[r, :] = weight[token_ids[r], :] for r in [0, seq). weight [vocab, d] BF16
// (checkpoint layout), token_ids [seq] int32 (device), out [seq, d] BF16.
void umt5_embed(const void *weight, const int32_t *token_ids, void *out, int64_t seq, int64_t d, hipStream_t stream);

// Gated GEGLU product: out[i] = gelu_tanh(gate[i]) * up[i] over n elements (the UMT5 FFN's
// wo(gelu(wi_0(x)) * wi_1(x))). gate/up/out BF16; the gelu and the product are computed in FP32 and
// rounded once on the store.
void umt5_gelu_mul(const void *gate, const void *up, void *out, int64_t n, hipStream_t stream);

// UMT5 self-attention with the binned relative-position bias, NO 1/sqrt(d) scaling (Mesh-TF
// initialization). q/k/v [seq, heads*hd] BF16 channels-last; bucket [seq, seq] int32 (the relative
// position bucket per (query, key), key - query); bias_w [num_buckets, heads] BF16 (this layer's
// relative_attention_bias); mask_eff [seq] FP32 (per-key mask contribution, (1-mask)*finfo_min, 0 for
// valid); out [seq, heads*hd] BF16. Softmax is FP32. One block per (query row, head).
void umt5_attn(const void *q, const void *k, const void *v, const int32_t *bucket, const void *bias_w,
               const float *mask_eff, void *out, int64_t seq, int64_t heads, int64_t hd, hipStream_t stream);

}  // namespace strix::kernels
