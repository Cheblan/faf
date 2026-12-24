#pragma once

// Elementwise + rope kernels for the LTX-2.5 joint video+audio DiT (runtime/ltx2_gen). BF16 rows in
// and out, FP32 math with one rounding at the store - the same contract as residual.hip / norm.hpp.
//
//   ltx2_mod_ss        out = x * (1 + scale) + shift        (adaLN modulation, elementwise)
//   ltx2_mod_ss_col    same but scale/shift are [d] (static table rows broadcast over rows)
//   ltx2_mod_add       out[r, p*d+j] = temb[r, p*d+j] + table[p*d+j]  (table + per-token temb)
//   ltx2_add_scaled    out = x + y * g                      (g elementwise, e.g. gate_msa rows)
//   ltx2_add_scaled_col out = x + y * g[i % d]              (g a single [d] row broadcast over rows)
//   ltx2_add_scaled_row out = x + y * g[row]                (g per token, e.g. the a2v/v2a gates)
//   ltx2_add           out = a + b
//   ltx2_head_gate     out[row, h*hd+i] = x[...] * 2*sigmoid(gate[row, h])   (gated attention)
//   ltx2_rope_split    split-half rope rotation per head; cos/sin FP32 [rows, heads, hd/2]

#include "kernels/types.hpp"

#include "common/hip_runtime.hpp"

#include <cstdint>

namespace strix::kernels {

void ltx2_mod_ss(const void *x, const void *scale, const void *shift, void *out, int64_t n, Act act,
                 hipStream_t stream);

// scale/shift are [d] rows broadcast over the n elements (column index i % d).
void ltx2_mod_ss_col(const void *x, const void *scale, const void *shift, void *out, int64_t n, int64_t d,
                     Act act, hipStream_t stream);

// adaLN parameter split: temb [rows, n*d] + table [n*d] -> out [rows, n*d] (per-token + per-param).
void ltx2_mod_add(const void *temb, const void *table, void *out, int64_t rows, int64_t n, int64_t d,
                  Act act, hipStream_t stream);

// Tail modulation: emb [rows, d] + table [n*d] -> out [rows, n*d]; out[(r*n+p)*d+j] = emb[r*d+j] +
// table[p*d+j] (the scale_shift_table + embedded_timestep broadcast of the model tail).
void ltx2_mod_add2(const void *emb, const void *table, void *out, int64_t rows, int64_t n, int64_t d,
                   Act act, hipStream_t stream);

// Three-way row concat: out[r, 0:d]=q, [d:2d)=k, [2d:3d)=v (the fused-qkv layout vision_attn wants;
// the hd=64 attention paths have no split kernel, so the three projections land in one buffer).
void ltx2_qkv_cat(const void *q, const void *k, const void *v, void *out, int64_t rows, int64_t d,
                  Act act, hipStream_t stream);

// Scalar online-softmax attention for the hd=64 (audio / cross-modal) paths: warp per (query row,
// head), FP32 accumulation, 1/sqrt(hd) scale, no causal mask. hd <= 64 only; the parity canvas is
// small enough that the matrix-core hd=128 kernel's absence does not matter (a proper hd-64 kernel
// is follow-up work for the 720p runs).
void ltx2_attn_scalar(const void *q, const void *k, const void *v, void *out, int64_t n_q, int64_t n_kv,
                      int64_t heads, int64_t hd, hipStream_t stream);

void ltx2_add_scaled(const void *x, const void *y, const void *g, void *out, int64_t n, Act act,
                     hipStream_t stream);
void ltx2_add_scaled_col(const void *x, const void *y, const void *g, void *out, int64_t n, int64_t d, Act act,
                         hipStream_t stream);
void ltx2_row_add(const void *a, const void *b, void *out, int64_t n, Act act, hipStream_t stream);

// Masked scalar attention: tmask [n_kv] fp32 (0 = pad, excluded), hd <= 128, tmask may be null.
void ltx2_attn_masked(const void *q, const void *k, const void *v, void *out, int64_t n_q, int64_t n_kv,
                      int64_t heads, int64_t hd, const float *tmask, hipStream_t stream);

void ltx2_add_scaled_row(const void *x, const void *y, const void *g, void *out, int64_t rows, int64_t d,
                         Act act, hipStream_t stream);

void ltx2_add(const void *a, const void *b, void *out, int64_t n, Act act, hipStream_t stream);

void ltx2_head_gate(const void *x, const void *gate, void *out, int64_t rows, int64_t heads, int64_t hd,
                    Act act, hipStream_t stream);

void ltx2_rope_split(const void *q, const float *cos, const float *sin, void *out, int64_t rows,
                     int64_t heads, int64_t hd, Act act, hipStream_t stream);

// Upsampler pixel shuffle (channel-to-space + temporal crop), channels-last:
// x [T, H, W, Cp*st*sh*sw] -> out [T*st-(st-1), H*sh, W*sw, Cp].
void ltx2_up_shuffle(const void *x, void *out, int64_t T, int64_t H, int64_t W, int64_t Cp, int64_t st, int64_t sh,
                     int64_t sw, Act act, hipStream_t stream);

}  // namespace strix::kernels
