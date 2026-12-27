#pragma once

#include "kernels/kv8.hpp"
#include "kernels/types.hpp"

#include "common/hip_runtime.hpp"

#include <cstdint>

namespace faf::kernels {

struct MtpCacheRows;

// dsa_mqa_attention / dsa_mqa_attention_kv8 for decode and verify sizes with many keys in flight, the same result bit
// for bit. The shipped split kernels read one key at a time in every one of their 128 waves a row; here the 8 waves of
// a workgroup (8 heads of one row and split) load a tile of 16 keys together, share it through LDS and have the next
// tile on its way while they work on this one.
// Return false, with nothing launched, for the calls they don't cover: all but BF16 activations, 16 heads of 256,
// 1 to 16 rows, 32 to 2048 keys a row (with topk_idx: topk <= 2048) and a split_ws. The caller then takes the shipped
// functions.
bool dsa_mqa_attention_tiled(const void *q, const void *k_cache, const void *v_cache, const int32_t *topk_idx,
                             void *out, int64_t T, int64_t pos0, int64_t Hq, int64_t D, int64_t topk, float scale,
                             Act act, hipStream_t stream, float *split_ws, const int32_t *block_table = nullptr,
                             int64_t page_stride_bytes = 0);
bool dsa_mqa_attention_kv8_tiled(const void *q, const Kv8View &kv, const int32_t *topk_idx, void *out, int64_t T,
                                 int64_t pos0, int64_t Hq, int64_t D, int64_t topk, float scale, Act act,
                                 hipStream_t stream, float *split_ws);

// One dense BF16 MTP query per sequence, Q still in [Q|K|V]. The entire batch must be covered before
// any cache writes. idx_scratch holds T * D_idx BF16 values and split_ws must cover T rows.
bool dsa_mqa_mtp_batch_tiled(const MtpCacheRows &batch, const void *qkv, const void *idx_k, const float *norm_w,
                             const float *norm_b, float eps, void *idx_scratch, void *k_cache, void *v_cache,
                             void *idx_cache, void *out, int64_t T, int64_t Hq, int64_t D, int64_t D_idx,
                             int64_t topk, float scale, Act act, hipStream_t stream, float *split_ws,
                             int64_t page_stride_bytes);

}  // namespace faf::kernels
