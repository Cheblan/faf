#pragma once

// Wan2.2-TI2V-5B DiT (WanTransformer3DModel) kernels. The Qwen-Image DiT kernels (dit_rope.hpp /
// dit_adaln.hpp) are close but pinned to that model's conventions - a per-head fused qk RMSNorm,
// contiguous 8/28/28 rope segments, a two-row (t, t=0) modulation table and a tanh gate - while Wan
// needs: an across-heads qk RMSNorm (over the full hidden, done separately by rmsnorm_standard), a
// 3-axis (t/h/w) rotate-half rope with 44/42/42 segments, and linear (not tanh) scale/shift/gate
// modulation from a per-block [6, hidden] table. These are the Wan-side primitives; the Linear /
// LayerNorm / GELU / SiLU / attention kernels are reused from the trunk (vision.hpp, norm.hpp).
//
// All run on the activation dtype (BF16) with the engine's FP32-math / one-rounding convention.

#include "kernels/types.hpp"

#include "common/hip_runtime.hpp"

#include <cstdint>

namespace strix::kernels {

// Standalone 3-axis rotate-half rope (the rope half of dit_norm_rope, without the fused per-head
// RMSNorm - Wan normalises q/k across the whole hidden with rmsnorm_standard first). x/out rows of
// heads * d elements at row strides x_ts / out_ts (d = head dim, checked == 128); pair (2i, 2i+1)
// rotates by pos3[row, axis] * inv_freq[i], axis = i < a0 ? 0 : (i < a0 + a1 ? 1 : 2). out == x is
// allowed (each pair is read and written by one thread).
void dit_rope_apply(const void *x, void *out, int64_t rows, int64_t heads, int64_t d, const int64_t *pos3,
                    const float *inv_freq, int64_t a0, int64_t a1, int64_t x_ts, int64_t out_ts, Act act,
                    hipStream_t stream);

// adaLN scale+shift: out[r, j] = cast(f32(x[r, j]) * (1 + f32(scale[j])) + f32(shift[j])). scale and
// shift are one [d] vector shared by every row (Wan's modulation is a single timestep, not the
// Qwen-Image two-row table). x/out [rows, d]; in-place (out == x) allowed.
void wan_modulate(const void *x, const void *scale, const void *shift, void *out, int64_t rows, int64_t d, Act act,
                  hipStream_t stream);

// Gated residual: out[r, j] = cast(f32(x[r, j]) + f32(delta[r, j]) * f32(gate[j])). gate is one [d]
// vector shared by every row; x/delta/out [rows, d]. (Wan's gate is linear - no tanh.)
void wan_gated_add(const void *x, const void *delta, const void *gate, void *out, int64_t rows, int64_t d, Act act,
                   hipStream_t stream);

// Elementwise add: out[i] = cast(f32(a[i]) + f32(b[i])) over n elements (the head's modulation rows:
// sst row + temb). a/b/out are the activation dtype.
void wan_add(const void *a, const void *b, void *out, int64_t n, Act act, hipStream_t stream);

}  // namespace strix::kernels
