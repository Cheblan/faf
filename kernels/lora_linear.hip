#include "kernels/lora_linear.hpp"
#include "kernels/math_utils.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"

#include <climits>
#include <cmath>

namespace faf::kernels {

namespace {

constexpr int kProjAThreads = 256;  // 8 warps/block, 1 warp per (row, r)
constexpr int kProjBThreads = 256;
constexpr int kRowTile = 8;

template <bool InBf16>
__global__ void __launch_bounds__(kProjAThreads)
    lora_proj_a_kernel(const void *__restrict__ x, const uint16_t *__restrict__ a_bf16, float *__restrict__ z,
                       int64_t rows, int rank, int64_t in_dim) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t idx = (int64_t)blockIdx.x * (kProjAThreads >> 5) + warp_in_block;
    const int64_t total = rows * (int64_t)rank;
    if (idx >= total) return;
    const int64_t t = idx / rank;
    const int j = (int)(idx - t * rank);
    const uint16_t *a_row = a_bf16 + (int64_t)j * in_dim;
    float acc = 0.f;
    if constexpr (InBf16) {
        const uint16_t *x_row = static_cast<const uint16_t *>(x) + t * in_dim;
        for (int64_t k = lane; k < in_dim; k += 32)
            acc = fmaf(bf16_bits_to_f32(a_row[k]), bf16_bits_to_f32(x_row[k]), acc);
    } else {
        const float *x_row = static_cast<const float *>(x) + t * in_dim;
        for (int64_t k = lane; k < in_dim; k += 32)
            acc = fmaf(bf16_bits_to_f32(a_row[k]), x_row[k], acc);
    }
    // Fixed deterministic reduction tree independent of M.
    acc += __shfl_down(acc, 16, 32);
    acc += __shfl_down(acc, 8, 32);
    acc += __shfl_down(acc, 4, 32);
    acc += __shfl_down(acc, 2, 32);
    acc += __shfl_down(acc, 1, 32);
    if (lane == 0) z[idx] = acc;
}

template <bool OutBf16>
__global__ void __launch_bounds__(kProjBThreads)
    lora_proj_b_add_kernel(void *__restrict__ y, int64_t ld, int64_t col_offset, int64_t out_dim,
                           const uint16_t *__restrict__ b_t, int64_t b_t_ld, const float *__restrict__ z,
                           int64_t rows, int rank, float scale) {
    const int64_t col = (int64_t)blockIdx.x * kProjBThreads + threadIdx.x;
    if (col >= out_dim) return;
    for (int64_t r0 = 0; r0 < rows; r0 += kRowTile) {
        const int nr = (int)((rows - r0) < kRowTile ? (rows - r0) : kRowTile);
        float acc[kRowTile];
#pragma unroll
        for (int t = 0; t < kRowTile; ++t) acc[t] = 0.f;
        const float *zr = z + r0 * (int64_t)rank;
        for (int j = 0; j < rank; ++j) {
            const float bj = bf16_bits_to_f32(b_t[(int64_t)j * b_t_ld + col]);
#pragma unroll
            for (int t = 0; t < kRowTile; ++t)
                if (t < nr) acc[t] = fmaf(bj, zr[(int64_t)t * rank + j], acc[t]);
        }
#pragma unroll
        for (int t = 0; t < kRowTile; ++t) {
            if (t < nr) {
                const int64_t pos = (r0 + t) * ld + col_offset + col;
                if constexpr (OutBf16) {
                    uint16_t *p = static_cast<uint16_t *>(y) + pos;
                    *p = f32_to_bf16_bits(fmaf(scale, acc[t], bf16_bits_to_f32(*p)));
                } else {
                    float *p = static_cast<float *>(y) + pos;
                    *p = fmaf(scale, acc[t], *p);
                }
            }
        }
    }
}

}  // namespace

void lora_proj_a(const void *x, const uint16_t *a_bf16, float *z, int64_t rows, int64_t rank, int64_t in_dim,
                 Act in_act, hipStream_t stream) {
    const char *fn = "kernels::lora_proj_a";
    FAF_CHECK(x != nullptr && a_bf16 != nullptr && z != nullptr, fn, ": null buffer pointer");
    FAF_CHECK(rows >= 1 && rows <= INT32_MAX, fn, ": rows=", rows, " out of range");
    FAF_CHECK(rank >= 1 && rank <= kLoraLinearMaxRank, fn, ": rank=", rank, " out of range 1..", kLoraLinearMaxRank);
    FAF_CHECK(in_dim >= 1 && in_dim <= INT32_MAX, fn, ": in_dim=", in_dim, " out of range");
    FAF_CHECK(in_act == Act::BF16 || in_act == Act::F32, fn, ": unsupported in_act");
    const int64_t total_warps = rows * rank;
    const int64_t warps_per_block = kProjAThreads >> 5;
    const int64_t blocks = (total_warps + warps_per_block - 1) / warps_per_block;
    FAF_CHECK(blocks >= 1 && blocks <= INT32_MAX, fn, ": grid size overflow");
    if (in_act == Act::BF16) {
        lora_proj_a_kernel<true><<<(unsigned)blocks, kProjAThreads, 0, stream>>>(x, a_bf16, z, rows, (int)rank, in_dim);
    } else {
        lora_proj_a_kernel<false><<<(unsigned)blocks, kProjAThreads, 0, stream>>>(x, a_bf16, z, rows, (int)rank, in_dim);
    }
    FAF_HIP_CHECK_LAUNCH("lora_proj_a rows=", rows, " rank=", rank, " in_dim=", in_dim);
}

void lora_proj_b_add(void *y, int64_t rows, int64_t ld, int64_t col_offset, int64_t out_dim,
                     const uint16_t *b_t_bf16, int64_t b_t_ld, const float *z, int64_t rank, float scale, Act y_act,
                     hipStream_t stream) {
    const char *fn = "kernels::lora_proj_b_add";
    FAF_CHECK(y != nullptr && b_t_bf16 != nullptr && z != nullptr, fn, ": null buffer pointer");
    FAF_CHECK(rows >= 1 && rows <= INT32_MAX, fn, ": rows=", rows, " out of range");
    FAF_CHECK(ld >= 1 && ld <= INT32_MAX, fn, ": ld=", ld, " out of range");
    FAF_CHECK(out_dim >= 1 && out_dim <= ld, fn, ": out_dim=", out_dim, " exceeds ld=", ld);
    FAF_CHECK(col_offset >= 0 && col_offset + out_dim <= ld, fn, ": slice [", col_offset, ", ",
              col_offset + out_dim, ") outside ld=", ld);
    FAF_CHECK(b_t_ld >= out_dim, fn, ": b_t_ld=", b_t_ld, " < out_dim=", out_dim);
    FAF_CHECK(rank >= 1 && rank <= kLoraLinearMaxRank, fn, ": rank=", rank, " out of range 1..", kLoraLinearMaxRank);
    FAF_CHECK(std::isfinite(scale), fn, ": non-finite scale=", scale);
    FAF_CHECK(y_act == Act::BF16 || y_act == Act::F32, fn, ": unsupported y_act");
    const int64_t blocks = (out_dim + kProjBThreads - 1) / kProjBThreads;
    FAF_CHECK(blocks >= 1 && blocks <= INT32_MAX, fn, ": grid size overflow");
    if (y_act == Act::BF16) {
        lora_proj_b_add_kernel<true><<<(unsigned)blocks, kProjBThreads, 0, stream>>>(
            y, ld, col_offset, out_dim, b_t_bf16, b_t_ld, z, rows, (int)rank, scale);
    } else {
        lora_proj_b_add_kernel<false><<<(unsigned)blocks, kProjBThreads, 0, stream>>>(
            y, ld, col_offset, out_dim, b_t_bf16, b_t_ld, z, rows, (int)rank, scale);
    }
    FAF_HIP_CHECK_LAUNCH("lora_proj_b_add rows=", rows, " out_dim=", out_dim, " rank=", rank);
}

}  // namespace faf::kernels
