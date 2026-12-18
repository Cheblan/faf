#pragma once

// Mistral 5 primitive HIP kernels: Wide Residual, Clamped Squared-ReLU,
// Sigmoid+Bias Top-K Router, LayerNorm, DSA Indexer, and Sparse MQA Attention.

#include "kernels/types.hpp"

#include "common/hip_runtime.hpp"

#include <cstdint>

namespace strix::kernels {

// Mix S residual streams with sigmoid(read_logit) and apply RMSNorm:
//   mix[t, d] = sum_s round_act(sigmoid(read_logit[s])) * streams[t, s, d]
//   out[t, d] = (mix[t, d] * rsqrt(mean_d(mix^2) + eps)) * norm_w[d]
void wide_residual_read_rmsnorm(const void *streams, const float *read_logit, const float *norm_w, void *out,
                                int64_t T, int64_t S, int64_t D, float eps, Act act, hipStream_t stream);

// Fused wide_residual_read_rmsnorm + optional act output + fwht128_in_f16 (when out_act != nullptr writes both).
void wide_residual_read_rmsnorm_fwht128_in_f16(const void *streams, const float *read_logit, const float *norm_w,
                                               const float *su, void *out_act, uint16_t *out_rot_f16, int64_t T,
                                               int64_t S, int64_t D, float eps, Act act, hipStream_t stream);

// Update S residual streams in place:
//   u = update + (extra_update ? extra_update : 0)
//   streams[t, s, d] = (1 - max_forget * sigmoid(-retention_logit[s])) * streams[t, s, d]
//                    + (2 * sigmoid(write_logit[s])) * u[t, d]
void wide_residual_write(void *streams, const void *update, const void *extra_update, const float *write_logit,
                         const float *retention_logit, float max_forget, int64_t T, int64_t S, int64_t D, Act act,
                         hipStream_t stream);

// Fused fwht128_out(y_rot, sv) + wide_residual_write (+ optional extra_update).
void fwht128_out_wide_residual_write(void *streams, const float *y_rot, const float *sv, const void *extra_update,
                                     const float *write_logit, const float *retention_logit, float max_forget,
                                     int64_t T, int64_t S, int64_t D, Act act, hipStream_t stream);

// Elementwise clamped squared-ReLU: out[i] = relu(clamp_scale * tanh(x[i] / clamp_scale))^2
void clamped_relu2(const void *x, void *out, int64_t N, float clamp_scale, Act act, hipStream_t stream);

// Fused fwht128_out(y_rot, sv) -> clamped_relu2 -> fwht128_in_f16(next_su) between HT4 w1 and w2.
void fwht128_out_clamped_relu2_fwht128_in_f16(const float *y_rot, const float *sv, const float *next_su,
                                              uint16_t *out_rot_f16, int64_t M, int64_t N, float clamp_scale, Act act,
                                              hipStream_t stream);

// Fused sigmoid + load-balancing bias Top-K router:
//   scores[t, e] = sigmoid(logits[t, e]) + bias[e]
//   topk_ids[t, k] = arg-top-K(scores[t])
//   w[t, k] = sigmoid(logits[t, topk_ids[t, k]]), normalized by sum(w[t]) * routed_scale
void sigmoid_bias_router_topk(const float *logits, const float *bias, int32_t *topk_ids, float *topk_weights,
                              int64_t T, int64_t E, int64_t K, float routed_scale, hipStream_t stream);

// Standard LayerNorm: out[t, d] = ((x[t, d] - mean) * rsqrt(var + eps)) * w[d] + b[d]
void layernorm_f32(const void *x, const float *w, const float *b, void *out, int64_t T, int64_t D, float eps,
                   Act act_in, Act act_out, hipStream_t stream);

// Copy T rows of K [T, D] and V [T, D] into [cap, D] MQA KV cache at rows [pos0, pos0 + T).
void copy_kv_mqa(const void *k_in, const void *v_in, void *k_cache, void *v_cache, int64_t T, int64_t pos0,
                 int64_t D, Act act, hipStream_t stream);

// Workspace bytes for parallel multi-block DSA Top-K selection.
size_t dsa_topk_workspace_bytes(int64_t max_T);

// DSA Indexer scores + top-K selection (H_idx=4, D_idx=128).
// scores_ws: scratch [T, scores_ld] ordered_u16 (only needed when pos0 + T > topk; scores_ld >= pos0 + T).
// topk_ws: optional scratch (dsa_topk_workspace_bytes(T)) for multi-block parallel radix select on long contexts.
void dsa_indexer_scores_topk(const void *q_idx, const void *k_cache, const float *w_idx, int32_t *topk_out,
                             uint16_t *scores_ws, int64_t scores_ld, int64_t T, int64_t pos0, int64_t H_idx,
                             int64_t D_idx, int64_t topk, float weights_scale, Act act, hipStream_t stream,
                             void *topk_ws = nullptr);

// Workspace bytes for Split-K DSA MQA decode attention.
size_t dsa_mqa_split_workspace_bytes(int64_t max_T, int64_t Hq, int64_t D);

// NoPE Sparse/Dense MQA Attention (Hq query heads, 1 KV head, D=256).
// When topk_idx == nullptr (or pos0 + t + 1 <= topk), attends densely over [0, pos0 + t].
// split_ws: optional scratch (dsa_mqa_split_workspace_bytes(T, Hq, D)) for Split-K decode parallelism.
void dsa_mqa_attention(const void *q, const void *k_cache, const void *v_cache, const int32_t *topk_idx, void *out,
                       int64_t T, int64_t pos0, int64_t Hq, int64_t D, int64_t topk, float scale, Act act,
                       hipStream_t stream, float *split_ws = nullptr);

// Standard RMSNorm: out[r, d] = (x[r, d] * rsqrt(mean_d(x^2) + eps)) * w[d] (in-place allowed).
void rmsnorm_standard(const void *x, const float *w, void *out, int64_t rows, int64_t D, float eps, Act act,
                      hipStream_t stream);

// Indexer head weights projection: out_f32[t, h] = dot(x[t], w_f32[h]) * scale.
void dsa_indexer_weights_proj(const void *x, const float *w_f32, float *out_f32, int64_t T, int64_t H_idx, int64_t D,
                              float scale, Act act, hipStream_t stream);

// Elementwise residual add: out[i] = a[i] + b[i].
void residual_add(const void *a, const void *b, void *out, int64_t N, Act act, hipStream_t stream);

// Concatenate along last dim: out[t, 0..D-1] = a[t], out[t, D..2D-1] = b[t].
void concat_last_dim(const void *a, const void *b, void *out, int64_t T, int64_t D, Act act, hipStream_t stream);

// Copy indexer K [T, D] into [cap, D] at rows [pos0, pos0 + T).
void copy_k_idx(const void *k_in, void *k_cache, int64_t T, int64_t pos0, int64_t D, Act act, hipStream_t stream);

// Split merged attn_qkv [T, q_dim + 2*kv_dim] -> q_out [T, q_dim], k_cache[pos0..], v_cache[pos0..].
void split_dsa_qkv_and_cache(const void *qkv, void *q_out, void *k_cache, void *v_cache, int64_t T, int64_t pos0,
                             int64_t q_dim, int64_t kv_dim, Act act, hipStream_t stream);

}  // namespace strix::kernels
