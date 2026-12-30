#pragma once

// Generalized low-rank linear projection LoRA delta on the GPU (runtime/lm_head_lora.hpp):
//
//   z[t, j] = sum_k A[j, k] * x[t, k]                        A: [rank, in_dim] BF16, z: [rows, rank] FP32
//   y[t, col_offset + o] += scale * sum_j B_t[j, o] * z[t, j]  B_t: [rank, out_dim] BF16
//
// Deterministic across all row counts M (decode, verify, prefill):
// - lora_proj_a assigns one 32-lane warp per (row, j) with fixed k-stride and butterfly shuffle reduction.
// - lora_proj_b_add assigns one thread per output column with ascending FP32 FMA matching
//   lora_linear_delta_reference_f32_fma bit-for-bit (and matching kernels/logits_lora.hip).

#include "common/hip_runtime.hpp"
#include "kernels/types.hpp"

#include <cstdint>

namespace faf::kernels {

constexpr int64_t kLoraLinearMaxRank = 256;

void lora_proj_a(const void *x, const uint16_t *a_bf16, float *z, int64_t rows, int64_t rank, int64_t in_dim,
                 Act in_act, hipStream_t stream);

void lora_proj_b_add(void *y, int64_t rows, int64_t ld, int64_t col_offset, int64_t out_dim,
                     const uint16_t *b_t_bf16, int64_t b_t_ld, const float *z, int64_t rank, float scale, Act y_act,
                     hipStream_t stream);

}  // namespace faf::kernels
