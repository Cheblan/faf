#include "kernels/lora_linear.hpp"
#include "kernels/math_utils.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace faf::kernels {

namespace {

__device__ __forceinline__ float bf16_lo_f32(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf16_hi_f32(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

// ---------------------------------------------------------------------------
// lora_proj_a: z[t, j] = sum_k A[j, k] * x[t, k]
//
// Exact determinism invariant across ALL row counts M (decode, verify, prefill):
// - When in_dim is even and x/A are 4-byte aligned (all standard model dims),
//   every (t, j) uses the exact same paired u32 k-order: lane l accumulates
//   k = 2*l, 2*l+1, 2*(l+32), 2*(l+32)+1, ... in ascending order via FP32 fmaf,
//   followed by butterfly __shfl_down(16, 8, 4, 2, 1).
// - When in_dim is odd or pointers are misaligned, every (t, j) falls back to
//   scalar k = l, l+32, ... ascending FP32 fmaf + butterfly shuffle.
//
// No LDS and no __syncthreads(): warps share x via L1/L2 directly while
// RowTile=4 amortizes A loads 4x and JTile=8 amortizes x loads 8x in registers.
// On gfx1151 (M=8192, r=64, in=4096) this hits ~6.9 TF/s FP32 FMA (~13x faster
// than the naive 1-warp-per-(row,j) kernel) with 0 spills.
// ---------------------------------------------------------------------------

template <bool InBf16, int RowTile, int JTile, int WarpsPerBlk, int Unroll>
__global__ void __launch_bounds__(WarpsPerBlk * 32)
    lora_proj_a_u32_kernel(const void *__restrict__ x, const uint16_t *__restrict__ a_bf16, float *__restrict__ z,
                           int64_t rows, int rank, int64_t in_dim) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int j0 = (int)(blockIdx.x * (WarpsPerBlk * JTile) + warp_id * JTile);
    if (j0 >= rank) return;
    const int valid_j = (rank - j0) < JTile ? (rank - j0) : JTile;

    const int64_t in_u32 = in_dim >> 1;
    // Typed as global memory: the compiler loses the address space of pointers kept in an array and emits flat_load.
    // One pointer (JTile = 1) keeps it, and the plain type compiles shorter there.
    using AU = std::conditional_t<(JTile > 1), const __attribute__((address_space(1))) uint32_t *, const uint32_t *>;
    AU au[JTile];
    if (valid_j == JTile) {
#pragma unroll
        for (int jj = 0; jj < JTile; ++jj) au[jj] = (AU)(a_bf16 + (int64_t)(j0 + jj) * in_dim);
    }

    const int64_t y_step = (int64_t)gridDim.y * RowTile;
    for (int64_t r0 = (int64_t)blockIdx.y * RowTile; r0 < rows; r0 += y_step) {
        const int nr = (int)((rows - r0) < RowTile ? (rows - r0) : RowTile);
        if (valid_j == JTile && nr == RowTile) {
            float acc[RowTile][JTile];
#pragma unroll
            for (int t = 0; t < RowTile; ++t)
#pragma unroll
                for (int jj = 0; jj < JTile; ++jj) acc[t][jj] = 0.f;

            if constexpr (InBf16) {
                const uint32_t *xu = reinterpret_cast<const uint32_t *>(x) + r0 * in_u32;
#pragma unroll Unroll
                for (int64_t k = lane; k < in_u32; k += 32) {
                    float a0[JTile], a1[JTile];
#pragma unroll
                    for (int jj = 0; jj < JTile; ++jj) {
                        const uint32_t ua = au[jj][k];
                        a0[jj] = bf16_lo_f32(ua);
                        a1[jj] = bf16_hi_f32(ua);
                    }
#pragma unroll
                    for (int t = 0; t < RowTile; ++t) {
                        const uint32_t ux = xu[t * in_u32 + k];
                        const float x0 = bf16_lo_f32(ux);
                        const float x1 = bf16_hi_f32(ux);
#pragma unroll
                        for (int jj = 0; jj < JTile; ++jj) {
                            acc[t][jj] = fmaf(a0[jj], x0, acc[t][jj]);
                            acc[t][jj] = fmaf(a1[jj], x1, acc[t][jj]);
                        }
                    }
                }
            } else {
                const float2 *xf2 = reinterpret_cast<const float2 *>(x) + r0 * in_u32;
#pragma unroll Unroll
                for (int64_t k = lane; k < in_u32; k += 32) {
                    float a0[JTile], a1[JTile];
#pragma unroll
                    for (int jj = 0; jj < JTile; ++jj) {
                        const uint32_t ua = au[jj][k];
                        a0[jj] = bf16_lo_f32(ua);
                        a1[jj] = bf16_hi_f32(ua);
                    }
#pragma unroll
                    for (int t = 0; t < RowTile; ++t) {
                        const float2 xv = xf2[t * in_u32 + k];
#pragma unroll
                        for (int jj = 0; jj < JTile; ++jj) {
                            acc[t][jj] = fmaf(a0[jj], xv.x, acc[t][jj]);
                            acc[t][jj] = fmaf(a1[jj], xv.y, acc[t][jj]);
                        }
                    }
                }
            }

#pragma unroll
            for (int t = 0; t < RowTile; ++t) {
#pragma unroll
                for (int jj = 0; jj < JTile; ++jj) {
                    float v = acc[t][jj];
                    v += __shfl_down(v, 16, 32);
                    v += __shfl_down(v, 8, 32);
                    v += __shfl_down(v, 4, 32);
                    v += __shfl_down(v, 2, 32);
                    v += __shfl_down(v, 1, 32);
                    if (lane == 0) z[(r0 + t) * (int64_t)rank + j0 + jj] = v;
                }
            }
        } else {
            // Tail path: scalar-accumulator loop avoids dynamic array indexing (0 private scratch bytes).
            for (int t = 0; t < nr; ++t) {
                for (int jj = 0; jj < valid_j; ++jj) {
                    const uint32_t *ap =
                        reinterpret_cast<const uint32_t *>(a_bf16 + (int64_t)(j0 + jj) * in_dim);
                    float a = 0.f;
                    if constexpr (InBf16) {
                        const uint32_t *xu = reinterpret_cast<const uint32_t *>(x) + (r0 + t) * in_u32;
                        for (int64_t k = lane; k < in_u32; k += 32) {
                            const uint32_t ua = ap[k];
                            const uint32_t ux = xu[k];
                            a = fmaf(bf16_lo_f32(ua), bf16_lo_f32(ux), a);
                            a = fmaf(bf16_hi_f32(ua), bf16_hi_f32(ux), a);
                        }
                    } else {
                        const float2 *xf2 = reinterpret_cast<const float2 *>(x) + (r0 + t) * in_u32;
                        for (int64_t k = lane; k < in_u32; k += 32) {
                            const uint32_t ua = ap[k];
                            const float2 xv = xf2[k];
                            a = fmaf(bf16_lo_f32(ua), xv.x, a);
                            a = fmaf(bf16_hi_f32(ua), xv.y, a);
                        }
                    }
                    a += __shfl_down(a, 16, 32);
                    a += __shfl_down(a, 8, 32);
                    a += __shfl_down(a, 4, 32);
                    a += __shfl_down(a, 2, 32);
                    a += __shfl_down(a, 1, 32);
                    if (lane == 0) z[(r0 + t) * (int64_t)rank + j0 + jj] = a;
                }
            }
        }
    }
}

// Scalar fallback for odd in_dim or unaligned x/A pointers (100% deterministic across M).
template <bool InBf16>
__global__ void __launch_bounds__(32)
    lora_proj_a_scalar_kernel(const void *__restrict__ x, const uint16_t *__restrict__ a_bf16,
                              float *__restrict__ z, int64_t rows, int rank, int64_t in_dim) {
    const int lane = threadIdx.x & 31;
    const int j = (int)blockIdx.x;
    if (j >= rank) return;
    const uint16_t *ar = a_bf16 + (int64_t)j * in_dim;
    for (int64_t t = (int64_t)blockIdx.y; t < rows; t += (int64_t)gridDim.y) {
        float acc = 0.f;
        if constexpr (InBf16) {
            const uint16_t *xr = static_cast<const uint16_t *>(x) + t * in_dim;
            for (int64_t k = lane; k < in_dim; k += 32)
                acc = fmaf(bf16_bits_to_f32(ar[k]), bf16_bits_to_f32(xr[k]), acc);
        } else {
            const float *xr = static_cast<const float *>(x) + t * in_dim;
            for (int64_t k = lane; k < in_dim; k += 32)
                acc = fmaf(bf16_bits_to_f32(ar[k]), xr[k], acc);
        }
        acc += __shfl_down(acc, 16, 32);
        acc += __shfl_down(acc, 8, 32);
        acc += __shfl_down(acc, 4, 32);
        acc += __shfl_down(acc, 2, 32);
        acc += __shfl_down(acc, 1, 32);
        if (lane == 0) z[t * (int64_t)rank + j] = acc;
    }
}

// ---------------------------------------------------------------------------
// lora_proj_b_add: y[t, col_offset + o] += scale * sum_j B_t[j, o] * z[t, j]
//
// Exact 0-ULP invariant: ascending j = 0..rank-1 FP32 fmaf(bj, z[t, j], acc),
// then fmaf(scale, acc, y). Bit-exact vs lora_linear_delta_reference_f32_fma
// and across all M, all Vec widths, and both BF16 and F32 outputs.
//
// No LDS and no __syncthreads(): warps broadcast z[t, j] from L1/scalar cache
// while fetching B_t and RMW-ing y via coalesced uint2 (Vec=4) / uint32 (Vec=2)
// transactions. On gfx1151 (M=8192, r=64) this hits ~208 GB/s on 64 MiB out=4096
// (~30x faster than baseline) and ~340–376 GB/s (MALL-hot) on out=512/1024.
// ---------------------------------------------------------------------------

template <bool OutBf16, int Threads, int RowTile, int Vec, int Unroll>
__global__ void __launch_bounds__(Threads)
    lora_proj_b_add_vec_kernel(void *__restrict__ y, int64_t ld, int64_t col_offset, int64_t out_dim,
                               const uint16_t *__restrict__ b_t, int64_t b_t_ld,
                               const float *__restrict__ z, int64_t rows, int rank, float scale) {
    const int64_t col = ((int64_t)blockIdx.x * Threads + threadIdx.x) * Vec;
    if (col >= out_dim) return;

    const int64_t y_step = (int64_t)gridDim.y * RowTile;
    for (int64_t r0 = (int64_t)blockIdx.y * RowTile; r0 < rows; r0 += y_step) {
        const int nr = (int)((rows - r0) < RowTile ? (rows - r0) : RowTile);
        float acc[RowTile][Vec];
#pragma unroll
        for (int t = 0; t < RowTile; ++t)
#pragma unroll
            for (int v = 0; v < Vec; ++v) acc[t][v] = 0.f;

        const uint16_t *bp = b_t + col;
        if (nr == RowTile) {
#pragma unroll Unroll
            for (int j = 0; j < rank; ++j) {
                float bv[Vec];
                if constexpr (Vec == 1) {
                    bv[0] = bf16_bits_to_f32(*bp);
                } else if constexpr (Vec == 2) {
                    const uint32_t u = *reinterpret_cast<const uint32_t *>(bp);
                    bv[0] = bf16_lo_f32(u);
                    bv[1] = bf16_hi_f32(u);
                } else if constexpr (Vec == 4) {
                    const uint2 u = *reinterpret_cast<const uint2 *>(bp);
                    bv[0] = bf16_lo_f32(u.x);
                    bv[1] = bf16_hi_f32(u.x);
                    bv[2] = bf16_lo_f32(u.y);
                    bv[3] = bf16_hi_f32(u.y);
                }
                bp += b_t_ld;
#pragma unroll
                for (int t = 0; t < RowTile; ++t) {
                    const float zv = z[(r0 + t) * (int64_t)rank + j];
#pragma unroll
                    for (int v = 0; v < Vec; ++v)
                        acc[t][v] = fmaf(bv[v], zv, acc[t][v]);
                }
            }

            if constexpr (OutBf16) {
                if constexpr (Vec == 1) {
                    uint16_t ys[RowTile];
#pragma unroll
                    for (int t = 0; t < RowTile; ++t)
                        ys[t] = static_cast<const uint16_t *>(y)[(r0 + t) * ld + col_offset + col];
#pragma unroll
                    for (int t = 0; t < RowTile; ++t)
                        static_cast<uint16_t *>(y)[(r0 + t) * ld + col_offset + col] =
                            f32_to_bf16_bits(fmaf(scale, acc[t][0], bf16_bits_to_f32(ys[t])));
                } else if constexpr (Vec == 2) {
                    uint32_t ys[RowTile];
#pragma unroll
                    for (int t = 0; t < RowTile; ++t)
                        ys[t] = *reinterpret_cast<const uint32_t *>(
                            static_cast<const uint16_t *>(y) + (r0 + t) * ld + col_offset + col);
#pragma unroll
                    for (int t = 0; t < RowTile; ++t) {
                        const uint16_t y0 = f32_to_bf16_bits(fmaf(scale, acc[t][0], bf16_lo_f32(ys[t])));
                        const uint16_t y1 = f32_to_bf16_bits(fmaf(scale, acc[t][1], bf16_hi_f32(ys[t])));
                        *reinterpret_cast<uint32_t *>(
                            static_cast<uint16_t *>(y) + (r0 + t) * ld + col_offset + col) =
                            (uint32_t)y0 | ((uint32_t)y1 << 16);
                    }
                } else if constexpr (Vec == 4) {
                    uint2 ys[RowTile];
#pragma unroll
                    for (int t = 0; t < RowTile; ++t)
                        ys[t] = *reinterpret_cast<const uint2 *>(
                            static_cast<const uint16_t *>(y) + (r0 + t) * ld + col_offset + col);
#pragma unroll
                    for (int t = 0; t < RowTile; ++t) {
                        uint2 o;
                        const uint16_t y0 = f32_to_bf16_bits(fmaf(scale, acc[t][0], bf16_lo_f32(ys[t].x)));
                        const uint16_t y1 = f32_to_bf16_bits(fmaf(scale, acc[t][1], bf16_hi_f32(ys[t].x)));
                        const uint16_t y2 = f32_to_bf16_bits(fmaf(scale, acc[t][2], bf16_lo_f32(ys[t].y)));
                        const uint16_t y3 = f32_to_bf16_bits(fmaf(scale, acc[t][3], bf16_hi_f32(ys[t].y)));
                        o.x = (uint32_t)y0 | ((uint32_t)y1 << 16);
                        o.y = (uint32_t)y2 | ((uint32_t)y3 << 16);
                        *reinterpret_cast<uint2 *>(
                            static_cast<uint16_t *>(y) + (r0 + t) * ld + col_offset + col) = o;
                    }
                }
            } else {
#pragma unroll
                for (int t = 0; t < RowTile; ++t) {
                    float *p = static_cast<float *>(y) + (r0 + t) * ld + col_offset + col;
#pragma unroll
                    for (int v = 0; v < Vec; ++v) p[v] = fmaf(scale, acc[t][v], p[v]);
                }
            }
        } else {
            for (int j = 0; j < rank; ++j) {
                float bv[Vec];
                if constexpr (Vec == 1) {
                    bv[0] = bf16_bits_to_f32(*bp);
                } else if constexpr (Vec == 2) {
                    const uint32_t u = *reinterpret_cast<const uint32_t *>(bp);
                    bv[0] = bf16_lo_f32(u);
                    bv[1] = bf16_hi_f32(u);
                } else if constexpr (Vec == 4) {
                    const uint2 u = *reinterpret_cast<const uint2 *>(bp);
                    bv[0] = bf16_lo_f32(u.x);
                    bv[1] = bf16_hi_f32(u.x);
                    bv[2] = bf16_lo_f32(u.y);
                    bv[3] = bf16_hi_f32(u.y);
                }
                bp += b_t_ld;
                for (int t = 0; t < nr; ++t) {
                    const float zv = z[(r0 + t) * (int64_t)rank + j];
#pragma unroll
                    for (int v = 0; v < Vec; ++v)
                        acc[t][v] = fmaf(bv[v], zv, acc[t][v]);
                }
            }
            for (int t = 0; t < nr; ++t) {
                const int64_t pos = (r0 + t) * ld + col_offset + col;
                if constexpr (OutBf16) {
                    uint16_t *p = static_cast<uint16_t *>(y) + pos;
#pragma unroll
                    for (int v = 0; v < Vec; ++v)
                        p[v] = f32_to_bf16_bits(fmaf(scale, acc[t][v], bf16_bits_to_f32(p[v])));
                } else {
                    float *p = static_cast<float *>(y) + pos;
#pragma unroll
                    for (int v = 0; v < Vec; ++v) p[v] = fmaf(scale, acc[t][v], p[v]);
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

    const size_t x_align = (in_act == Act::BF16) ? 3u : 7u;
    const bool aligned_even = ((in_dim & 1) == 0) && (((uintptr_t)x & x_align) == 0) &&
                              (((uintptr_t)a_bf16 & 3u) == 0);

    if (!aligned_even) {
        const unsigned gy = (unsigned)std::min<int64_t>(rows, 65535);
        const dim3 grid((unsigned)rank, gy, 1);
        if (in_act == Act::BF16)
            lora_proj_a_scalar_kernel<true><<<grid, 32, 0, stream>>>(x, a_bf16, z, rows, (int)rank, in_dim);
        else
            lora_proj_a_scalar_kernel<false><<<grid, 32, 0, stream>>>(x, a_bf16, z, rows, (int)rank, in_dim);
    } else if (rows >= 32 && rank >= 8) {
        constexpr int kRT = 4, kJ = 8, kW = 4;
        const unsigned gx = (unsigned)((rank + (kW * kJ) - 1) / (kW * kJ));
        const unsigned gy = (unsigned)std::min<int64_t>((rows + kRT - 1) / kRT, 65535);
        const dim3 grid(gx, gy, 1);
        if (in_act == Act::BF16)
            lora_proj_a_u32_kernel<true, kRT, kJ, kW, 4><<<grid, kW * 32, 0, stream>>>(
                x, a_bf16, z, rows, (int)rank, in_dim);
        else
            lora_proj_a_u32_kernel<false, kRT, kJ, kW, 4><<<grid, kW * 32, 0, stream>>>(
                x, a_bf16, z, rows, (int)rank, in_dim);
    } else {
        // Small M or small rank: 1 warp per (row, j) saturates all 40 CUs / 80 SIMD32s.
        constexpr int kRT = 1, kJ = 1, kW = 1;
        const unsigned gx = (unsigned)rank;
        const unsigned gy = (unsigned)std::min<int64_t>(rows, 65535);
        const dim3 grid(gx, gy, 1);
        if (in_act == Act::BF16)
            lora_proj_a_u32_kernel<true, kRT, kJ, kW, 4><<<grid, 32, 0, stream>>>(
                x, a_bf16, z, rows, (int)rank, in_dim);
        else
            lora_proj_a_u32_kernel<false, kRT, kJ, kW, 4><<<grid, 32, 0, stream>>>(
                x, a_bf16, z, rows, (int)rank, in_dim);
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
    if (scale == 0.0f) return;

    const bool bf16 = (y_act == Act::BF16);
    const bool align4 = bf16 && ((out_dim & 3) == 0) && ((col_offset & 3) == 0) && ((ld & 3) == 0) &&
                        ((b_t_ld & 3) == 0) &&
                        ((((uintptr_t)y | (uintptr_t)b_t_bf16) & 7u) == 0);
    const bool align2 = bf16 && ((out_dim & 1) == 0) && ((col_offset & 1) == 0) && ((ld & 1) == 0) &&
                        ((b_t_ld & 1) == 0) &&
                        ((((uintptr_t)y | (uintptr_t)b_t_bf16) & 3u) == 0);

    if (rows >= 16) {
        constexpr int kThreads = 128;
        if (align4) {
            constexpr int kVec = 4;
            const int64_t gx = (out_dim + kThreads * kVec - 1) / (kThreads * kVec);
            if (out_dim <= 1024 && rows >= 64) {
                constexpr int kRT = 8;
                const unsigned gy = (unsigned)std::min<int64_t>((rows + kRT - 1) / kRT, 65535);
                FAF_CHECK(gx >= 1 && gx <= INT32_MAX, fn, ": grid size overflow");
                lora_proj_b_add_vec_kernel<true, kThreads, kRT, kVec, 4>
                    <<<dim3((unsigned)gx, gy, 1), kThreads, 0, stream>>>(
                        y, ld, col_offset, out_dim, b_t_bf16, b_t_ld, z, rows, (int)rank, scale);
            } else {
                constexpr int kRT = 4;
                const unsigned gy = (unsigned)std::min<int64_t>((rows + kRT - 1) / kRT, 65535);
                FAF_CHECK(gx >= 1 && gx <= INT32_MAX, fn, ": grid size overflow");
                lora_proj_b_add_vec_kernel<true, kThreads, kRT, kVec, 8>
                    <<<dim3((unsigned)gx, gy, 1), kThreads, 0, stream>>>(
                        y, ld, col_offset, out_dim, b_t_bf16, b_t_ld, z, rows, (int)rank, scale);
            }
        } else {
            constexpr int kRT = 4, kVec = 1;
            const int64_t gx = (out_dim + kThreads - 1) / kThreads;
            const unsigned gy = (unsigned)std::min<int64_t>((rows + kRT - 1) / kRT, 65535);
            FAF_CHECK(gx >= 1 && gx <= INT32_MAX, fn, ": grid size overflow");
            if (bf16)
                lora_proj_b_add_vec_kernel<true, kThreads, kRT, kVec, 4>
                    <<<dim3((unsigned)gx, gy, 1), kThreads, 0, stream>>>(
                        y, ld, col_offset, out_dim, b_t_bf16, b_t_ld, z, rows, (int)rank, scale);
            else
                lora_proj_b_add_vec_kernel<false, kThreads, kRT, kVec, 4>
                    <<<dim3((unsigned)gx, gy, 1), kThreads, 0, stream>>>(
                        y, ld, col_offset, out_dim, b_t_bf16, b_t_ld, z, rows, (int)rank, scale);
        }
    } else {
        constexpr int kThreads = 64, kRT = 1;
        const unsigned gy = (unsigned)std::min<int64_t>(rows, 65535);
        if (align2) {
            constexpr int kVec = 2;
            const int64_t gx = (out_dim + kThreads * kVec - 1) / (kThreads * kVec);
            FAF_CHECK(gx >= 1 && gx <= INT32_MAX, fn, ": grid size overflow");
            lora_proj_b_add_vec_kernel<true, kThreads, kRT, kVec, 4>
                <<<dim3((unsigned)gx, gy, 1), kThreads, 0, stream>>>(
                    y, ld, col_offset, out_dim, b_t_bf16, b_t_ld, z, rows, (int)rank, scale);
        } else {
            constexpr int kVec = 1;
            const int64_t gx = (out_dim + kThreads - 1) / kThreads;
            FAF_CHECK(gx >= 1 && gx <= INT32_MAX, fn, ": grid size overflow");
            if (bf16)
                lora_proj_b_add_vec_kernel<true, kThreads, kRT, kVec, 4>
                    <<<dim3((unsigned)gx, gy, 1), kThreads, 0, stream>>>(
                        y, ld, col_offset, out_dim, b_t_bf16, b_t_ld, z, rows, (int)rank, scale);
            else
                lora_proj_b_add_vec_kernel<false, kThreads, kRT, kVec, 4>
                    <<<dim3((unsigned)gx, gy, 1), kThreads, 0, stream>>>(
                        y, ld, col_offset, out_dim, b_t_bf16, b_t_ld, z, rows, (int)rank, scale);
        }
    }
    FAF_HIP_CHECK_LAUNCH("lora_proj_b_add rows=", rows, " out_dim=", out_dim, " rank=", rank);
}

}  // namespace faf::kernels
