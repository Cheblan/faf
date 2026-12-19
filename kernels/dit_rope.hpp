#pragma once

// Qwen-Image-2.1 DiT: fused per-head RMSNorm + 3-axis rotary embedding over the joint
// text/image sequence, one call per side (q, then k) per block.
//
// The DiT's QK norms are plain RMSNorm - the weight is used as-is (diffusers' RMSNorm, not the
// engine's zero-centred trunk convention) - and its rope is 3-axis with CONTIGUOUS axis
// segments (axes_dim 16/56/56 -> 8/28/28 frequency pairs), which differs from the interleaved
// j%3 mRoPE that attention_gqa's qk_norm_rope_jobs implements for the VL models, hence this
// kernel. Positions come from a device int64 [rows, 3] (frame, height, width) per token: text
// tokens advance all three axes together; image tokens pin the frame axis and lay h/w on a
// zero-centred grid. Negative positions are fine - the reference's negative-frequency table
// equals sincos of the negative position (cos even, sin odd).
//
// Per (row, head): y = x * rsqrt(mean(x^2) + eps) * w over the head's d dims (FP32 math),
// staged through shared memory, then interleaved-pair rope (Qwen-Image's apply_rotary_emb_qwen
// convention, rope_math): pair (2i, 2i+1), axis = i < a0 ? 0 : (i < a0 + a1 ? 1 : 2), angle =
// pos3[row, axis] * inv_freq[i]. out == x is allowed: the shared-memory staging makes the pair
// writes race-free.
//
// x/out are row-strided: a q or k slice of the fused qkv buffer has row stride 3 * heads * d, so
// the strides are passed explicitly (x_ts/out_ts, in activation elements) and default-checked to
// be >= one row.

#include "kernels/types.hpp"

#include "common/hip_runtime.hpp"

#include <cstdint>

namespace strix::kernels {

// x/out rows of heads * d elements at row strides x_ts / out_ts (d = head dim, checked == 128).
// w FP32 [d] (the norm weight, as stored). pos3 device int64 [rows, 3], 8-byte aligned.
// inv_freq FP32 [d/2]: axis-0 freqs (a0 of them), then axis-1 (a1), then axis-2.
void dit_norm_rope(const void *x, const float *w, void *out, int64_t rows, int64_t heads, int64_t d, float eps,
                   const int64_t *pos3, const float *inv_freq, int64_t a0, int64_t a1, int64_t x_ts, int64_t out_ts,
                   Act act, hipStream_t stream);

}  // namespace strix::kernels
