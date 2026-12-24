#pragma once

// Qwen-Image-2.1 DiT modulation/gating kernels (Phase 1). The DiT's adaLN applies a
// scale/gate vector per stream: with causal_condition the modulation table carries two rows
// (the sampled t and t=0), text-prefix tokens read the t=0 row and target-image tokens their
// own - so every token of a stream shares one [d] vector. The kernels take the two vectors
// plus the row split (rows < rows_p are the text/prefix stream) instead of a per-row table.
//
// Scale/gate vectors are BF16 (raw uint16_t bits), as the modulation GEMM stores them; the
// activation x/out are F32 or BF16 (raw bits). Math is FP32, one rounding where the output is
// stored. In-place (out == x) is allowed: every element is read and written by one thread.

#include "kernels/types.hpp"

#include "common/hip_runtime.hpp"

#include <cstdint>

namespace strix::kernels {

// out[r, j] = cast( f32(x[r, j]) * (1 + f32(scale[r < rows_p ? t : i][j])) ).
void dit_modulate(const void *x, const uint16_t *scale_t, const uint16_t *scale_i, void *out, int64_t rows_p,
                  int64_t rows, int64_t d, Act act, hipStream_t stream);

// out[r, j] = cast( f32(x[r, j]) + tanh(f32(gate[r < rows_p ? t : i][j])) * f32(delta[r, j]) ).
void dit_gate_residual(const void *x, const void *delta, const uint16_t *gate_t, const uint16_t *gate_i, void *out,
                       int64_t rows_p, int64_t rows, int64_t d, Act act, hipStream_t stream);

// out[r, j] = cast( f32(x[r, j]) + f32(delta[r, j]) ) - the plain MLP-leg residual add.
void dit_add(const void *x, const void *delta, void *out, int64_t rows, int64_t d, Act act, hipStream_t stream);

// Strided row copy: dst[r, j] = src[r, j] for j < row_w, rows r, src rows src_ts elements apart,
// dst rows dst_ts apart (element units). The DiT's prefix-cache write reads the k/v slices of a
// fused qkv buffer (src_ts = 3 * hidden) into the contiguous per-layer cache (dst_ts = hidden).
void dit_copy_rows(const void *src, void *dst, int64_t rows, int64_t row_w, int64_t src_ts, int64_t dst_ts, Act act,
                   hipStream_t stream);

// In-place SiLU over n elements: x[i] = cast( f32(x[i]) * sigmoid(f32(x[i])) ).
void act_silu(void *x, int64_t n, Act act, hipStream_t stream);

// ---- FLUX.2 DiT modulation variants (no tanh on the gates, and the modulate leg carries a shift).
//
// FLUX.2's adaLN is out = (1 + scale) * x + shift with plain gates x + gate * delta (the qwen-image
// kernels above zero-centre the scale and tanh the gates). The img / txt streams keep SEPARATE
// modulation tables (double_stream_modulation_img / _txt), selected by the same row split: rows <
// rows_p read the t (text) table, the rest the i (image) table; rows_p = 0 selects the i table for
// every row (the single-stream blocks and norm_out, one table for the whole joint sequence).
// Scale/gate/shift vectors are BF16 raw bits, one [d] vector per stream; math FP32, one rounding
// where the output stores. In-place (out == x, or out == delta) is allowed.

// out[r, j] = cast( f32(x[r, j]) * (1 + f32(scale[sel(r)][j])) + f32(shift[sel(r)][j]) ).
void flux2_modulate(const void *x, const uint16_t *shift_t, const uint16_t *scale_t, const uint16_t *shift_i,
                    const uint16_t *scale_i, void *out, int64_t rows_p, int64_t rows, int64_t d, Act act,
                    hipStream_t stream);

// out[r, j] = cast( f32(x[r, j]) + f32(gate[sel(r)][j]) * f32(delta[r, j]) ) - no tanh.
void flux2_gate_residual(const void *x, const void *delta, const uint16_t *gate_t, const uint16_t *gate_i, void *out,
                         int64_t rows_p, int64_t rows, int64_t d, Act act, hipStream_t stream);

}  // namespace strix::kernels
