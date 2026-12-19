#pragma once

// Text-encoder (Qwen3-VL text side) attention helpers.
//
// The trunk's fused attention (kernels/attention_gqa) is zero-centred-norm + gated + decode-oriented
// (Qwen4's conventions). The Qwen-Image text encoder is a plain causal GQA decoder - standard RMSNorm
// (w * x_norm, done by rmsnorm_standard), half-split rope, no gate - so it normalises with
// rmsnorm_standard and attends with pixtral_vision_attn_split (causal, MHA). Two small kernels fill
// the gaps the trunk's fused attention leaves:
//   - rope_apply_half: standalone half-split rope (the trunk only fuses rope into its gated attention);
//   - kv_repeat_heads: repeat kv heads up to the query count (the MHA attention kernel needs equal heads).
// Both run on the activation dtype with the trunk's FP32-math / one-rounding convention, and the rope
// uses rope_math so its BF16 rounding matches transformers bit for bit.

#include "kernels/types.hpp"
#include "common/hip_runtime.hpp"

#include <cstdint>

namespace strix::kernels {

// Half-split rope on x [rows, heads * D]: token `row` sits at position pos0 + row; each head's pair
// (j, j + D/2) rotates by angle (pos0 + row) * inv_freq[j] (inv_freq has D / 2 entries). Same
// arithmetic as the trunk's rotate-half (rope_math). out may equal x (in place).
void rope_apply_half(const void *x, void *out, const float *inv_freq, int64_t rows, int64_t heads, int64_t D,
                     int64_t pos0, Act act, hipStream_t stream);

// Repeat kv heads Hk -> Hq (Hq a positive multiple of Hk): out[t, h, :] = in[t, h / (Hq/Hk), :].
// k and v are repeated independently in one call (two plain copies, no math).
void kv_repeat_heads(const void *k, const void *v, void *k_out, void *v_out, int64_t rows, int64_t Hk, int64_t Hq,
                     int64_t D, Act act, hipStream_t stream);

}  // namespace strix::kernels
