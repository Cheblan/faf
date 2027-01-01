#pragma once

// Vision tower kernels: the pieces
// around the BF16 GEMMs - vision_linear_bias is its own dev-stage kernel, not kernels/linear (the tower
// needs the bias added on the FP32 accumulator, with BF16 weights). Activations are F32 or BF16 (raw bits); math is
// FP32, one rounding where the output is stored. Tower weights are BF16 in vision.faf; the norm
// gains/biases reach these kernels widened to FP32 by the loader (the engine's convention).

#include "kernels/types.hpp"

#include "common/hip_runtime.hpp"

#include <cstdint>

namespace faf::kernels {

// LayerNorm (mean-centred, unlike the trunk's RMSNorms): out = (x - mean) / sqrt(var + eps) * g + beta,
// over rows of d. g/beta FP32 [d]. out == x is allowed (one block per row, reads finish before writes).
void vision_layernorm(const void *x, const float *g, const float *beta, void *out, int64_t rows, int64_t d,
                      float eps, Act act, hipStream_t stream);

// The two GELUs of the tower: the block MLP's gelu_pytorch_tanh and the merger's plain (erf) GELU.
enum class VisionGelu { Tanh, Erf };
void vision_gelu(void *x, int64_t n, VisionGelu gelu, Act act, hipStream_t stream);

// out[r, :] = in[r, :] + sum_t w[r][t] * table[idx[r][t], :] - the learned 48x48 position table
// bilinear-resampled (4 taps). table is the tower's BF16 rows of d; idx int32 [rows, taps], w FP32
// [rows, taps]. out == in is allowed (per-row, reads before writes).
void vision_pos_add(const void *in, const uint16_t *table, const int32_t *idx, const float *w, void *out,
                    int64_t rows, int64_t d, int64_t taps, Act act, hipStream_t stream);

// Axial 2D rope on the q and k slices of the fused qkv rows [n, 3*heads*hd] in place. Rows are in the
// merge-block order, so (h, w) follow from the grid arithmetically - no position table. theta is the
// checkpoint's (1e4); head_dim must be even; angles are the [h | w | h | w] recomposition (rotate_half
// pairs i, i + hd/2).
void vision_rope_qk(void *qkv, int64_t n, int64_t heads, int64_t hd, int64_t grid_h, int64_t grid_w,
                    int64_t merge, float theta, Act act, hipStream_t stream);

// Dense, non-causal attention for ONE image (one temporal segment - cu_seqlens is [0, n] for t = 1;
// video segments are a later step and must extend this). q/k/v are the head-h columns of the fused rope'd
// qkv rows [n, 3*h]; out is [n, heads*hd] with head-major columns (the layout the output-projection GEMM
// takes). One block per (row, head); FP32 scores/softmax; scale 1/sqrt(hd). n <= kMaxVisionSeq (the
// per-block shared scores array is n FP32 = 32 KiB at the cap; a 1080p screenshot is 8160). out must not
// overlap qkv (every row of qkv is still read while earlier rows' outputs are written).
constexpr int64_t kMaxVisionSeq = 8192;
// The DiT attention cap (pixtral_vision_attn_split). Above kDitAttnMinWmma the split kernel takes the
// tiled matrix-core path (dit_attn_split_wmma_kernel: fixed 128-row x 32-key LDS tiles, online softmax
// over key tiles), whose shared memory is independent of n_kv - so the 8192 scalar-kernel cap (an
// n-sized FP32 score array) does not apply. LTX-2.5 720p video self-attention is n_kv = 16*22*40 =
// 14080; Wan2.2 720p/121f is 31*22*40 = 27280; 32768 leaves headroom. flux2/qwen stay bounded by
// their own kMaxVisionSeq checks.
constexpr int64_t kMaxDitAttnSeq = 32768;
// BF16 runs a one-pass WMMA kernel (online softmax, 64-row x 64-key tiles) and needs head_dim % 8 == 0, <= 80 and
// a 16-byte aligned qkv; F32 stays the per-row form above.
void vision_attn(const void *qkv, void *out, int64_t n, int64_t heads, int64_t hd, Act act, hipStream_t stream);

// y = x @ W^T + bias, W [N,K] raw BF16 bits (checkpoint layout), bias stored in the activation dtype.
// The bias is added on the FP32 accumulator before the single rounding to the output dtype - the same
// rounding points as torch's F.linear; the separate vision_bias_add keeps a double rounding (measured:
// 7% worse than the oracle's own BF16 deviation over a 27-layer tower).
// BF16 runs on the matrix cores and needs K % 16 == 0 and 16-byte aligned x and w; F32 stays the scalar form.
// sync = true forces the sync-staged kernel (upstream 3.0.0's accumulation order): the LLM vision towers run
// on it so their outputs stay bit-identical to upstream; the DiT/VAE (video/image) shapes keep the pipelined
// fast path (their goldens were cut with it).
void vision_linear_bias(const void *x, const uint16_t *w, const void *bias, void *y, int64_t M, int64_t N,
                        int64_t K, Act act, hipStream_t stream, bool sync = false);

// The merger's 2x2 spatial regroup: rows are in merge-block order, so m*m consecutive input rows form one
// output row: out[u, slot * d + :] = in[u * m*m + slot, :] (a copy, no arithmetic).
void vision_merge_regroup(const void *in, void *out, int64_t rows, int64_t d, int64_t merge, Act act,
                          hipStream_t stream);

// Replace rows of the embedding written into the hyper-connection streams (the same row layout as
// kernels::embedding_lookup's copies: stream copy c of target row t at x + t * out_ts + c * d): for each
// image row r (sequence order), x[row_dev[r] * out_ts + c * d + col] = merged[r * d + col] for every copy
// c < copies - the tower's merged rows take the place of the image-token embeddings in all streams.
// One block per output row (the merger rows are read-only, the target rows are distinct, so no races);
// a pure copy, bit-exact in both dtypes. row_dev: int32 device indices into [0, total_rows).
void vision_embedding_scatter(void *x, const int32_t *row_dev, int64_t rows, const void *merged, int64_t d,
                              int64_t total_rows, int64_t copies, int64_t out_ts, Act act, hipStream_t stream);

// Elementwise SwiGLU product for separate gate/up buffers: out[i] = silu(gate[i]) * up[i].
void vision_silu_mul(const void *gate, const void *up, void *out, int64_t n, Act act, hipStream_t stream);

// Pixtral patch convolution (no bias, K = patch_in e.g. 588): out[p, o] = sum_k pixels[p, k] * w[o, k].
void pixtral_patch_embed(const void *pixels, const uint16_t *w, void *out, int64_t n_patches, int64_t out_d,
                         int64_t patch_in, Act act, hipStream_t stream);

// Pixtral axial 2D RoPE in-place on separate q and k [n_patches, heads * hd] (row-major grid_h x grid_w).
void pixtral_rope_qk(void *q, void *k, int64_t n_patches, int64_t heads, int64_t hd, int64_t grid_h, int64_t grid_w,
                     float theta, Act act, hipStream_t stream);

// Pixtral non-causal bidirectional attention (online softmax, hd=128, separate q/k/v [n, heads * hd]).
void pixtral_vision_attn(const void *q, const void *k, const void *v, void *out, int64_t n, int64_t heads, int64_t hd,
                         Act act, hipStream_t stream);

// The same attention with an asymmetric query/key count and per-tensor row strides (elements of
// the activation dtype), for the Qwen-Image DiT: q/k/v slices of one fused qkv buffer and a
// prefix KV cache (see kernels/vision.hip). out == q is allowed (each row writes only its own);
// out must not overlap k or v (keys are read across all output rows).
// force_attn: 0 = auto dispatch (matrix core when n_kv > kDitAttnMinWmma or the query count is
// large enough that the scalar warp-per-row kernel would dominate), 1 = force matrix core,
// -1 = force scalar. The bench uses the overrides to A/B the two paths at one shape.
void pixtral_vision_attn_split(const void *q, const void *k, const void *v, void *out, int64_t n_q, int64_t n_kv,
                               int64_t heads, int64_t hd, int64_t q_ts, int64_t k_ts, int64_t v_ts, int64_t o_ts,
                               bool causal, Act act, hipStream_t stream, int force_attn = 0);

// Pixtral channel-major F.unfold spatial merger:
// out[bh * (grid_w/merge) + bw, c * merge*merge + dh * merge + dw] = in[(bh*merge+dh)*grid_w + bw*merge+dw, c].
void pixtral_patch_merger_unfold(const void *in, void *out, int64_t grid_h, int64_t grid_w, int64_t d, int64_t merge,
                                 Act act, hipStream_t stream);

}  // namespace faf::kernels
