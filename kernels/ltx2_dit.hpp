#pragma once

// Elementwise + rope kernels for the LTX-2.5 joint video+audio DiT (runtime/ltx2_gen). BF16 rows in
// and out, FP32 math with one rounding at the store - the same contract as residual.hip / norm.hpp.
//
//   ltx2_mod_ss        out = x * (1 + scale) + shift        (adaLN modulation, elementwise)
//   ltx2_mod_ss_col    same but scale/shift are [d] broadcast, or [rows,stride] per-token (stride>0)
//   ltx2_mod_add       out[r, p*d+j] = temb[r, p*d+j] + table[p*d+j]  (table + per-token temb)
//   ltx2_add_scaled    out = x + y * g                      (g elementwise, e.g. gate_msa rows)
//   ltx2_add_scaled_col out = x + y * g[(i/d)*stride + i%d]  (g [d] broadcast, or [rows,stride] per-token)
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

// scale/shift are [d] broadcast over the n elements when stride==0 (column index i % d); when stride>0
// they are a [rows, stride] per-token adaLN buffer indexed by (i/d)*stride + i%d (per-token timestep).
void ltx2_mod_ss_col(const void *x, const void *scale, const void *shift, void *out, int64_t n, int64_t d,
                     int64_t stride, Act act, hipStream_t stream);

// adaLN parameter split: temb [rows, n*d] + table [n*d] -> out [rows, n*d] (per-token + per-param).
void ltx2_mod_add(const void *temb, const void *table, void *out, int64_t rows, int64_t n, int64_t d,
                  Act act, hipStream_t stream);

// Tail modulation: emb [rows, d] + table [n*d] -> out [rows, n*d]; out[(r*n+p)*d+j] = emb[r*d+j] +
// table[p*d+j] (the scale_shift_table + embedded_timestep broadcast of the model tail).
void ltx2_mod_add2(const void *emb, const void *table, void *out, int64_t rows, int64_t n, int64_t d,
                   Act act, hipStream_t stream);

// Uniform-adaLN fast path: replicate the single computed row in [n] over `rows` rows
// (out[r*n+j] = in[j]); in may equal out. Used when the timestep is per-sample so a time_mlp output
// is identical for every token (runtime/ltx2_gen) - one MLP row + a copy instead of rows MLP rows.
void ltx2_bcast_row(const void *in, void *out, int64_t rows, int64_t n, Act act, hipStream_t stream);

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

// Generic CAUSAL MHA attention for wide head dims (hd 256/512; the Gemma4 text encoder). q/k/v/out
// are [n, heads*hd] with row strides q_ts/k_ts/v_ts/o_ts. BF16 in/out, FP32 online-softmax.
void ltx2_attn_causal_wide(const void *q, const void *k, const void *v, void *out, int64_t n_q, int64_t n_kv,
                           int64_t heads, int64_t hd, int64_t q_ts, int64_t k_ts, int64_t v_ts, int64_t o_ts,
                           float scale, hipStream_t stream);

void ltx2_add_scaled(const void *x, const void *y, const void *g, void *out, int64_t n, Act act,
                     hipStream_t stream);
void ltx2_add_scaled_col(const void *x, const void *y, const void *g, void *out, int64_t n, int64_t d,
                         int64_t stride, Act act, hipStream_t stream);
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

// ---- LTX-2.5 VAE encoder kernels (runtime/ltx2_vae's encode; the decoder's mirror image) ----

// Patchify p x p (p_t = 1): a channels-last fp32 image -> channels-last BF16 patches.
// x [H, W, 3] fp32 ([-1,1]); out [H/p, W/p, 3*p*p] BF16:
// out[(hh*(W/p) + ww)*(3*p*p) + c*p*p + pw*p + ph] = x[((hh*p+ph)*W + (ww*p+pw))*3 + c].
// The channel order (c, pw, ph) matches diffusers LTX2VideoEncoder3d's
// reshape(b,c,f',p_t,h',p,w',p).permute(0,1,3,7,5,2,4,6).flatten(1,4).
void ltx2_patchify(const float *x, void *out, int64_t H, int64_t W, int64_t p, hipStream_t stream);

// Space-to-depth: ltx2_up_shuffle's channel mapping inverted, without its temporal crop (the
// caller prepends st-1 frames first). x [T, H, W, C] -> out [T/st, H/sh, W/sw, C*st*sh*sw]:
// out[t2, h2, w2, c*S + it*sh*sw + ih*sw + iw] = x[t2*st+it, h2*sh+ih, w2*sw+iw, c], S = st*sh*sw.
void ltx2_space_to_depth(const void *x, void *out, int64_t T, int64_t H, int64_t W, int64_t C, int64_t st,
                         int64_t sh, int64_t sw, Act act, hipStream_t stream);

// Group mean: x [rows, G*gs] -> out [rows, G]; out[r, g] = the mean of x[r, g*gs .. g*gs+gs-1]
// (LTX2VideoDownsampler3d's residual: unflatten(1, (-1, group_size)).mean(dim=2)).
void ltx2_group_mean(const void *x, void *out, int64_t rows, int64_t G, int64_t gs, Act act, hipStream_t stream);

// Temporal prepend: x [T, H, W, C] -> out [T+st-1, H, W, C]; out[t] = x[t < st-1 ? t : t-(st-1)]
// (LTX2VideoDownsampler3d's cat([x[:, :, :st-1], x], dim=2)).
void ltx2_temporal_prepend(const void *x, void *out, int64_t T, int64_t H, int64_t W, int64_t C, int64_t st,
                           Act act, hipStream_t stream);

// Per-channel affine normalize + fp32 store (the encoder's final normalize + frame-0 pack):
// x [rows, C] BF16 -> out [rows, C] fp32; out[i] = (bf16(x[i]) - mean[i%C]) / std[i%C].
void ltx2_norm_pack(const void *x, const float *mean, const float *std, float *out, int64_t rows, int64_t C,
                    hipStream_t stream);

// ---- LTX-2.5 text-connector kernels (runtime/ltx2_conn) ----

// per_token_rms_norm over the packed TE hidden states. pe is the 4D [seq, C, L] tensor flattened
// (L innermost, row stride C*L): for each (s, l) the variance is the mean of pe[s, c*L+l]^2 over
// c in [0, C); out[s, c*L+l] = mask[s] ? pe * rsqrt(var + eps) : 0 (mask may be null = all valid).
// The C stride makes this a strided reduction - one thread per (s, l), serial loop over C.
void ltx2_per_token_rmsnorm(const void *pe, const float *mask, void *out, int64_t seq, int64_t C, int64_t L,
                            float eps, Act act, hipStream_t stream);

// out[i] = x[i] * scale (a single scalar broadcast over all n elements).
void ltx2_scale_const(const void *x, float scale, void *out, int64_t n, Act act, hipStream_t stream);

// Learnable-register tail replacement (LTX2ConnectorTransformer1d): out[r] = (r < n_valid) ?
// in[order[r]] : registers[r % n_reg], for dim-wide rows. order [seq] int32 is the host-computed
// stable argsort of (1 - mask) that gathers the valid tokens to the front in their original order.
void ltx2_registers_gather(const void *in, const int32_t *order, int64_t n_valid, const void *registers,
                           void *out, int64_t seq, int64_t dim, int64_t n_reg, Act act, hipStream_t stream);

}  // namespace strix::kernels
