#pragma once

// NoPE Sparse/Dense MQA Attention HIP kernels for mistral5 (Hq=16, Hkv=1, D=256).

#include "kernels/attention_gqa.hpp"
#include "kernels/kv8.hpp"
#include "kernels/rot6.hpp"
#include "kernels/types.hpp"

#include "common/hip_runtime.hpp"

#include <cstddef>
#include <cstdint>

namespace faf::kernels {

// Workspace bytes for Split-K DSA MQA decode attention.
size_t dsa_mqa_split_workspace_bytes(int64_t max_T, int64_t Hq, int64_t D);

// NoPE Sparse/Dense MQA Attention (Hq query heads, 1 KV head, D=256).
// When topk_idx == nullptr (or pos0 + t + 1 <= topk), attends densely over [0, pos0 + t].
// split_ws: optional scratch (dsa_mqa_split_workspace_bytes(T, Hq, D)) for Split-K decode parallelism.
// precision: retained for API compatibility and ignored (always uses exact BF16x2 P_hi + P_lo on BF16 prefill, T >= 32).
// q_ts: elements between two rows of q (0 = Hq * D). Only the v2 BF16 prefill kernel (T >= 32) accepts another stride.
void dsa_mqa_attention(const void *q, const void *k_cache, const void *v_cache, const int32_t *topk_idx, void *out,
                       int64_t T, int64_t pos0, int64_t Hq, int64_t D, int64_t topk, float scale, Act act,
                       hipStream_t stream, float *split_ws = nullptr, const int32_t *block_table = nullptr,
                       int64_t page_stride_bytes = 0, AttnPrecision precision = AttnPrecision::Exact,
                       int64_t q_ts = 0);

// NoPE Sparse/Dense MQA Attention over 8-bit quantized KV cache (Kv8View, strictly BF16/F32 — never FP16 K).
// Unconditionally dispatches the exact BF16x2 Bc=128 register-K WMMA v2 kernel on prefill (BF16, T >= 32).
// precision is retained for API compatibility and ignored.
// q_ts: elements between two rows of q (0 = Hq * D). Only the v2 BF16 prefill kernel (T >= 32) accepts another stride.
void dsa_mqa_attention_kv8(const void *q, const Kv8View &kv, const int32_t *topk_idx, void *out, int64_t T,
                           int64_t pos0, int64_t Hq, int64_t D, int64_t topk, float scale, Act act,
                           hipStream_t stream, float *split_ws = nullptr,
                           AttnPrecision precision = AttnPrecision::Exact, int64_t q_ts = 0);

// The same over a rot6 store: q and out are rotated (rot6_rotate before, rot6_unrotate after), BF16 only. Any T and
// any number of keys, one key at a time in every wave, so it is for what dsa_mqa_attention_rot6_tiled leaves (17 to 31
// rows, fewer than 32 keys). From 32 rows on rot6_expand and dsa_mqa_attention on the copy are much faster.
void dsa_mqa_attention_rot6(const void *q, const Rot6View &kv, const int32_t *topk_idx, void *out, int64_t T,
                            int64_t pos0, int64_t Hq, int64_t D, int64_t topk, float scale, Act act,
                            hipStream_t stream);

// Split merged attn_qkv [T, q_dim + 2*kv_dim] -> q_out [T, q_dim], k_cache[pos0..], v_cache[pos0..].
void split_dsa_qkv_and_cache(const void *qkv, void *q_out, void *k_cache, void *v_cache, int64_t T, int64_t pos0,
                             int64_t q_dim, int64_t kv_dim, Act act, hipStream_t stream,
                             const int32_t *block_table = nullptr, int64_t page_stride_bytes = 0);

// Split merged attn_qkv [T, q_dim + 2*kv_dim] -> q_out [T, q_dim] (+ optional verify K|V [T, 2*kv_dim]).
void split_dsa_q_kv8(const void *qkv, void *q_out, void *verify_kv_out, int64_t T, int64_t q_dim, int64_t kv_dim,
                     Act act, hipStream_t stream);

}  // namespace faf::kernels
