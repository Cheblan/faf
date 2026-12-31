#include "kernels/linear_ht4.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/fwht.hpp"
#include "kernels/fwht_device.hpp"
#include "kernels/ht4_device.hpp"
#include "kernels/math_utils.hpp"
#include "kernels/wmma.hpp"
#include "kernels/wmma_gemm.hpp"

#include <cstdint>
#include <type_traits>

namespace faf::kernels {

namespace {

// ============================================================================
// Path 1: Decode kernel (M <= 16, 0-ULP split-invariant across all M = 1..16)
// Software-pipelined weight tile prefetch across K tiles with split-K waves.
// ============================================================================

__device__ __forceinline__ uint32_t ht4_prev_lane_dpp(uint32_t x, int lane) {
    uint32_t shr;
    asm("v_mov_b32_dpp %0, %1 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(shr) : "v"(x));
    const uint32_t seam = (uint32_t)__builtin_amdgcn_permlanex16((int)x, (int)x, 0x0000000fu, 0x0000000fu, true, false);
    return ((lane & 15) == 0) ? seam : shr;
}

__device__ __forceinline__ float ht4_xor16_f32(float v) {
    const int i = __float_as_int(v);
    return __int_as_float(__builtin_amdgcn_permlanex16(i, i, 0x76543210u, 0xfedcba98u, true, false));
}

template <int MR, int KS, bool ExactM = false, bool DualTile = false>
__global__ void __launch_bounds__(KS * 32, (KS <= 8 ? 4 : 2)) HT4_CUMODE
    linear_ht4_decode_kernel(const uint16_t *__restrict__ x_rot_f16, const uint32_t *__restrict__ q_u32,
                             float *__restrict__ y_rot, int64_t M, int64_t N, int64_t K) {
    const int64_t n_tile = (int64_t)blockIdx.x;
    const int64_t m0 = (int64_t)blockIdx.y * MR;
    const int wave_id = ht4_uniform_i32((int)(threadIdx.x >> 5));
    const int lane = (int)(threadIdx.x & 31);
    const int64_t k_tiles = K >> 4;
    const uint32_t w_lane_off = (uint32_t)lane * 4u;
    const uint32_t x_lane_off = (lane >= 16) ? 16u : 0u;

    float acc_g[MR];
    float acc_u[DualTile ? MR : 1];
#pragma unroll
    for (int m = 0; m < MR; ++m) {
        acc_g[m] = 0.0f;
        if constexpr (DualTile) acc_u[m] = 0.0f;
    }

    const uint32_t *w_g_ptr = ht4_uniform_ptr(q_u32 + (n_tile * k_tiles + wave_id) * 32);
    const uint32_t *w_u_ptr = DualTile ? ht4_uniform_ptr(w_g_ptr + (N >> 5) * k_tiles * 32) : nullptr;
    const uint16_t *x_ptr[MR];
#pragma unroll
    for (int m = 0; m < MR; ++m) {
        if constexpr (ExactM) {
            x_ptr[m] = ht4_uniform_ptr(x_rot_f16 + (m0 + m) * K + ((int64_t)wave_id << 4));
        } else {
            x_ptr[m] = (MR == 1 || (m0 + m < M)) ? ht4_uniform_ptr(x_rot_f16 + (m0 + m) * K + ((int64_t)wave_id << 4))
                                                 : nullptr;
        }
    }

    auto step = [&](uint32_t cg, uint32_t cu) {
        uint4 xvs[MR];
#pragma unroll
        for (int m = 0; m < MR; ++m) {
            if constexpr (ExactM) {
                xvs[m] = ht4_load_u4_saddr(x_ptr[m], x_lane_off);
            } else if (x_ptr[m]) {
                xvs[m] = ht4_load_u4_saddr(x_ptr[m], x_lane_off);
            }
        }
        const uint32_t pg = ht4_prev_lane_dpp(cg, lane);
        uint32_t g01, g23, g45, g67;
        ht4_decode_u32_to_f16x2_4<true>(pg, cg, g01, g23, g45, g67);
        uint32_t u01 = 0u, u23 = 0u, u45 = 0u, u67 = 0u;
        if constexpr (DualTile) {
            const uint32_t pu = ht4_prev_lane_dpp(cu, lane);
            ht4_decode_u32_to_f16x2_4<true>(pu, cu, u01, u23, u45, u67);
        }
#pragma unroll
        for (int m = 0; m < MR; ++m) {
            if (ExactM || x_ptr[m]) {
                acc_g[m] = ht4_fdot2_u32(g01, xvs[m].x, acc_g[m]);
                acc_g[m] = ht4_fdot2_u32(g23, xvs[m].y, acc_g[m]);
                acc_g[m] = ht4_fdot2_u32(g45, xvs[m].z, acc_g[m]);
                acc_g[m] = ht4_fdot2_u32(g67, xvs[m].w, acc_g[m]);
                if constexpr (DualTile) {
                    acc_u[m] = ht4_fdot2_u32(u01, xvs[m].x, acc_u[m]);
                    acc_u[m] = ht4_fdot2_u32(u23, xvs[m].y, acc_u[m]);
                    acc_u[m] = ht4_fdot2_u32(u45, xvs[m].z, acc_u[m]);
                    acc_u[m] = ht4_fdot2_u32(u67, xvs[m].w, acc_u[m]);
                }
            }
        }
    };

    int64_t kt = wave_id;
    if (kt < k_tiles) {
        uint32_t cg = ht4_load_u32_saddr(w_g_ptr, w_lane_off);
        uint32_t cu = DualTile ? ht4_load_u32_saddr(w_u_ptr, w_lane_off) : 0u;
        for (; kt + KS < k_tiles; kt += KS) {
            w_g_ptr += KS * 32;
            if constexpr (DualTile) w_u_ptr += KS * 32;
            const uint32_t ncg = ht4_load_u32_saddr(w_g_ptr, w_lane_off);
            const uint32_t ncu = DualTile ? ht4_load_u32_saddr(w_u_ptr, w_lane_off) : 0u;
            step(cg, cu);
            cg = ncg;
            cu = ncu;
#pragma unroll
            for (int m = 0; m < MR; ++m) {
                if (ExactM || x_ptr[m]) x_ptr[m] += KS * 16;
            }
        }
        step(cg, cu);
    }

#pragma unroll
    for (int m = 0; m < MR; ++m) {
        acc_g[m] += ht4_xor16_f32(acc_g[m]);
        if constexpr (DualTile) acc_u[m] += ht4_xor16_f32(acc_u[m]);
    }

    __shared__ float lds[DualTile ? 2 : 1][KS][MR][16];
    if (lane < 16) {
#pragma unroll
        for (int m = 0; m < MR; ++m) {
            lds[0][wave_id][m][lane] = acc_g[m];
            if constexpr (DualTile) lds[1][wave_id][m][lane] = acc_u[m];
        }
    }
    __syncthreads();
    if (wave_id == 0 && lane < 16) {
        const int64_t n = n_tile * 16 + lane;
#pragma unroll
        for (int m = 0; m < MR; ++m) {
            if (ExactM || (m0 + m < M)) {
                float sg = 0.0f;
#pragma unroll
                for (int w = 0; w < KS; ++w) sg += lds[0][w][m][lane];
                y_rot[(m0 + m) * N + n] = sg;
                if constexpr (DualTile) {
                    float su = 0.0f;
#pragma unroll
                    for (int w = 0; w < KS; ++w) su += lds[1][w][m][lane];
                    y_rot[(m0 + m) * N + (N >> 1) + n] = su;
                }
            }
        }
    }
}

// No-LDS-x, DPP, software-pipelined 2-N-tile (or DualTile) decode kernel for M = 9..16 (and M = 8 N-tile-batched).
// Preserves the exact KS-wave ht4_fdot2_u32 accumulation order -> 0-ULP bit-identical to M = 1.
// The second launch bound is the minimum of waves per SIMD and so caps the VGPRs: 16 waves = 96 VGPRs. With more, only
// 12 waves fit and a CU can't hold two KS = 16 groups any more.
template <int MR, int KS, int XB, bool DualTile>
__global__ void __launch_bounds__(KS * 32, 16) HT4_CUMODE
    linear_ht4_decode_m9_16_kernel(const uint16_t *__restrict__ x_rot_f16, const uint32_t *__restrict__ q_u32,
                                   float *__restrict__ y_rot, int64_t M, int64_t N, int64_t K) {
    (void)M;
    constexpr int kT = 2;
    const int64_t nt0 = DualTile ? (int64_t)blockIdx.x : ((int64_t)blockIdx.x * 2);
    const int wave_id = ht4_uniform_i32((int)(threadIdx.x >> 5));
    const int lane = (int)(threadIdx.x & 31);
    const int64_t k_tiles = K >> 4;
    const uint32_t w_lane_off = (uint32_t)lane * 4u;
    const uint32_t x_lane_off = (lane >= 16) ? 16u : 0u;

    float acc0[MR], acc1[MR];
#pragma unroll
    for (int m = 0; m < MR; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    const uint32_t *w0 = ht4_uniform_ptr(q_u32 + (nt0 * k_tiles + wave_id) * 32);
    const uint32_t *w1 = DualTile ? ht4_uniform_ptr(w0 + (N >> 5) * k_tiles * 32)
                                  : ht4_uniform_ptr(q_u32 + ((nt0 + 1) * k_tiles + wave_id) * 32);
    const uint16_t *x_base = ht4_uniform_ptr(x_rot_f16 + ((int64_t)wave_id << 4));

    auto step = [&](uint32_t c0, uint32_t c1) {
        const uint32_t p0 = ht4_prev_lane_dpp(c0, lane);
        uint32_t a01, a23, a45, a67;
        ht4_decode_u32_to_f16x2_4<true>(p0, c0, a01, a23, a45, a67);
        const uint32_t p1 = ht4_prev_lane_dpp(c1, lane);
        uint32_t b01, b23, b45, b67;
        ht4_decode_u32_to_f16x2_4<true>(p1, c1, b01, b23, b45, b67);
#pragma unroll
        for (int mb = 0; mb < MR; mb += XB) {
            uint4 xvs[XB];
#pragma unroll
            for (int i = 0; i < XB; ++i) {
                if (mb + i < MR) {
                    xvs[i] = ht4_load_u4_saddr(x_base + (int64_t)(mb + i) * K, x_lane_off);
                }
            }
#pragma unroll
            for (int i = 0; i < XB; ++i) {
                if (mb + i < MR) {
                    acc0[mb + i] = ht4_fdot2_u32(a01, xvs[i].x, acc0[mb + i]);
                    acc0[mb + i] = ht4_fdot2_u32(a23, xvs[i].y, acc0[mb + i]);
                    acc0[mb + i] = ht4_fdot2_u32(a45, xvs[i].z, acc0[mb + i]);
                    acc0[mb + i] = ht4_fdot2_u32(a67, xvs[i].w, acc0[mb + i]);
                    acc1[mb + i] = ht4_fdot2_u32(b01, xvs[i].x, acc1[mb + i]);
                    acc1[mb + i] = ht4_fdot2_u32(b23, xvs[i].y, acc1[mb + i]);
                    acc1[mb + i] = ht4_fdot2_u32(b45, xvs[i].z, acc1[mb + i]);
                    acc1[mb + i] = ht4_fdot2_u32(b67, xvs[i].w, acc1[mb + i]);
                }
            }
        }
    };

    int64_t kt = wave_id;
    if (kt < k_tiles) {
        uint32_t c0 = ht4_load_u32_saddr(w0, w_lane_off);
        uint32_t c1 = ht4_load_u32_saddr(w1, w_lane_off);
        for (; kt + KS < k_tiles; kt += KS) {
            w0 += KS * 32;
            w1 += KS * 32;
            const uint32_t n0 = ht4_load_u32_saddr(w0, w_lane_off);
            const uint32_t n1 = ht4_load_u32_saddr(w1, w_lane_off);
            step(c0, c1);
            c0 = n0;
            c1 = n1;
            x_base += KS * 16;
        }
        step(c0, c1);
    }

#pragma unroll
    for (int m = 0; m < MR; ++m) {
        acc0[m] += ht4_xor16_f32(acc0[m]);
        acc1[m] += ht4_xor16_f32(acc1[m]);
    }
    __shared__ float lds[kT][KS][MR][16];
    if (lane < 16) {
#pragma unroll
        for (int m = 0; m < MR; ++m) {
            lds[0][wave_id][m][lane] = acc0[m];
            lds[1][wave_id][m][lane] = acc1[m];
        }
    }
    __syncthreads();
    if (wave_id == 0 && lane < 16) {
        const int64_t n = nt0 * 16 + lane;
#pragma unroll
        for (int m = 0; m < MR; ++m) {
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int w = 0; w < KS; ++w) {
                s0 += lds[0][w][m][lane];
                s1 += lds[1][w][m][lane];
            }
            y_rot[(int64_t)m * N + n] = s0;
            y_rot[(int64_t)m * N + (DualTile ? (N >> 1) : 16) + n] = s1;
        }
    }
}

// ============================================================================
// Path 2: Small-M WMMA kernel (M <= 32): BM=16 or 32, BN=32, BK=64, 8 waves = 2 N-cols x 4 K-split waves.
// ============================================================================

template <int BM>
__global__ void __launch_bounds__(256, 4) HT4_CUMODE
    linear_ht4_smallm_wmma_kernel(const uint16_t *__restrict__ x_rot_f16, const uint32_t *__restrict__ q_u32,
                                  float *__restrict__ y_rot, int64_t M, int64_t N, int64_t K) {
    static_assert(BM == 16 || BM == 32, "BM must be 16 or 32");
    constexpr int TM = BM / 16;
    constexpr int BN = 32;
    constexpr int BK = 64;
    constexpr int kLd = BK + 8;  // 72
    constexpr int KS = 4;

    __shared__ union {
        __attribute__((aligned(16))) uint16_t xs_pp[2][BM * kLd];
        float red[KS][2][16][16];  // [ks][col_tile 0..1][m 0..15][n 0..15] = 8192 B
    } smem;

    const int tid = (int)threadIdx.x;
    const int wave = ht4_uniform_i32(tid >> 5);
    const int lane = tid & 31;
    const int w_col = wave & 1;   // 0..1 (16 cols each)
    const int w_ks = wave >> 1;   // 0..3 (16 K each)

    const int64_t bn_base = (int64_t)blockIdx.x * BN;
    const int64_t n_tile = (bn_base >> 4) + w_col;
    const int64_t k_tiles = K >> 4;
    const uint32_t w_lane_off = (uint32_t)lane * 4u;

    wmma_f32x8 acc[TM];
#pragma unroll
    for (int tm = 0; tm < TM; ++tm) acc[tm] = wmma_f32x8{0, 0, 0, 0, 0, 0, 0, 0};

    constexpr int kXVecs = BM * (BK / 8);  // 128 for BM=16, 256 for BM=32
    uint4 x_pf{0, 0, 0, 0};
    if (tid < kXVecs) {
        const int r = tid >> 3;
        const int c8 = (tid & 7) << 3;
        if (r < M) x_pf = *reinterpret_cast<const uint4 *>(x_rot_f16 + (int64_t)r * K + c8);
    }
    const uint32_t *q_ptr = ht4_uniform_ptr(q_u32 + (n_tile * k_tiles + w_ks) * 32);
    uint32_t cur = ht4_load_u32_saddr(q_ptr, w_lane_off);

    int buf = 0;
    for (int64_t k0 = 0; k0 < K; k0 += BK) {
        if (tid < kXVecs) {
            const int r = tid >> 3;
            const int c8 = (tid & 7) << 3;
            *reinterpret_cast<uint4 *>(smem.xs_pp[buf] + r * kLd + c8) = x_pf;
        }
        lds_barrier();

        const bool has_next = (k0 + BK < K);
        uint32_t cur_next = 0u;
        if (has_next) {
            q_ptr += 4 * 32;
            cur_next = ht4_load_u32_saddr(q_ptr, w_lane_off);
            if (tid < kXVecs) {
                const int r = tid >> 3;
                const int c8 = (tid & 7) << 3;
                x_pf = (r < M) ? *reinterpret_cast<const uint4 *>(x_rot_f16 + (int64_t)r * K + k0 + BK + c8)
                               : make_uint4(0, 0, 0, 0);
            }
        }

        const uint32_t prev = ht4_prev_lane_dpp(cur, lane);
        uint32_t p01, p23, p45, p67;
        ht4_decode_u32_to_f16x2_4<true>(prev, cur, p01, p23, p45, p67);

        const uint32_t q01 = (uint32_t)__builtin_amdgcn_permlanex16((int)p01, (int)p01, 0x76543210u, 0xfedcba98u, true, false);
        const uint32_t q23 = (uint32_t)__builtin_amdgcn_permlanex16((int)p23, (int)p23, 0x76543210u, 0xfedcba98u, true, false);
        const uint32_t q45 = (uint32_t)__builtin_amdgcn_permlanex16((int)p45, (int)p45, 0x76543210u, 0xfedcba98u, true, false);
        const uint32_t q67 = (uint32_t)__builtin_amdgcn_permlanex16((int)p67, (int)p67, 0x76543210u, 0xfedcba98u, true, false);

        const bool lo_half = (lane < 16);
        const wmma_u32x8 bv = {
            lo_half ? p01 : q01, lo_half ? p23 : q23, lo_half ? p45 : q45, lo_half ? p67 : q67,
            lo_half ? q01 : p01, lo_half ? q23 : p23, lo_half ? q45 : p45, lo_half ? q67 : p67,
        };
        const wmma_f16x16 b = __builtin_bit_cast(wmma_f16x16, bv);

#pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            const wmma_f16x16 a = wmma_load_rows_a16_f16(smem.xs_pp[buf] + tm * 16 * kLd + w_ks * 16, kLd);
            acc[tm] = wmma_f16(a, b, acc[tm]);
        }

        cur = cur_next;
        buf ^= 1;
    }

    const int col = lane & 15;
#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        const int m_base = tm * 16;
        if (m_base >= (int)M) break;
        const int m_rem = ((int)M - m_base < 16) ? ((int)M - m_base) : 16;
        lds_barrier();
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int r = wmma_c_row(v);
            smem.red[w_ks][w_col][r][col] = acc[tm][v];
        }
        lds_barrier();

        for (int idx = tid; idx < m_rem * BN; idx += 256) {
            const int r = idx >> 5;
            const int c = idx & 31;
            const int ct = c >> 4;
            const int cl = c & 15;
            float sum = smem.red[0][ct][r][cl] + smem.red[1][ct][r][cl] + smem.red[2][ct][r][cl] + smem.red[3][ct][r][cl];
            y_rot[(int64_t)(m_base + r) * N + bn_base + c] = sum;
        }
    }
}

// ============================================================================
// Path 3: Large-M WMMA kernel (BM=64 or 128, BN=128, BK=32).
// ============================================================================

// 10 waves per SIMD = at most 144 VGPRs.
template <int BM, int BK, bool FusedOut, typename OutT = float, bool FusedClampedRelu2Rot = false, bool Bf16Act = true>
__global__ void __launch_bounds__(256, 10) HT4_CUMODE
    linear_ht4_wmma_large_kernel(const uint16_t *__restrict__ x_rot_f16, const uint32_t *__restrict__ q_u32,
                                 const float *__restrict__ sv, OutT *__restrict__ y_out, int64_t M, int64_t N,
                                 int64_t K, const float *__restrict__ down_su = nullptr, float clamp_scale = 0.0f) {
    static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");
    static_assert(BK == 32, "BK must be 32");
    constexpr int BN = 128;
    constexpr int kLd = BK + 8;
    constexpr int kFwLd = BN + 4;
    constexpr int TM = BM / 32;  // 2 for BM=64, 4 for BM=128
    constexpr int TN = 2;
    constexpr int kKTilesPerStep = BK / 16;  // 2

    __shared__ union {
        struct {
            __attribute__((aligned(16))) uint16_t xs[BM * kLd];
            __attribute__((aligned(16))) uint16_t ws[BN * kLd];
        };
        float fw[16 * kFwLd];
    } smem;

    const int tid = (int)threadIdx.x;
    const int wave = ht4_uniform_i32(tid >> 5);
    const int lane = tid & 31;
    const int w_row = wave >> 2;  // 0..1
    const int w_col = wave & 3;   // 0..3

    const int64_t bm_base = (int64_t)blockIdx.y * BM;
    const int64_t bn_base = (int64_t)blockIdx.x * BN;
    const int wr0 = w_row * (TM * 16);
    const int wc0 = w_col * 32;

    wmma_f32x8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = wmma_f32x8{0, 0, 0, 0, 0, 0, 0, 0};

    constexpr int kXVecsPerRow = BK / 8;
    constexpr int kTotalXVecs = BM * kXVecsPerRow;
    constexpr int kXPerThread = kTotalXVecs / 256;

    const int64_t my_n_tile = (bn_base >> 4) + wave;
    const int64_t k_tiles = K >> 4;
    const uint32_t w_lane_off = (uint32_t)lane * 4u;
    const uint32_t *w_tile_ptr = ht4_uniform_ptr(q_u32 + my_n_tile * k_tiles * 32);

    auto load_x_pf = [&](int64_t k_off, uint4 (&dst)[kXPerThread]) {
#pragma unroll
        for (int s = 0; s < kXPerThread; ++s) {
            const int idx = tid + s * 256;
            const int r = idx / kXVecsPerRow;
            const int c8 = (idx % kXVecsPerRow) * 8;
            dst[s] = (bm_base + r < M) ? *reinterpret_cast<const uint4 *>(x_rot_f16 + (bm_base + r) * K + k_off + c8)
                                       : make_uint4(0, 0, 0, 0);
        }
    };

    uint32_t q_cur[kKTilesPerStep];
#pragma unroll
    for (int ks = 0; ks < kKTilesPerStep; ++ks) q_cur[ks] = ht4_load_u32_saddr(w_tile_ptr + ks * 32, w_lane_off);
    uint4 x_pf[kXPerThread];
    load_x_pf(0, x_pf);

    const int w_row_in_tile = lane & 15;
    const int w_k_half = (lane >= 16) ? 8 : 0;

    auto decode_w_pf = [&](const uint32_t (&qc)[kKTilesPerStep], uint4 (&wp)[kKTilesPerStep]) {
#pragma unroll
        for (int ks = 0; ks < kKTilesPerStep; ++ks) {
            const uint32_t cur = qc[ks];
            const uint32_t prev = __shfl(cur, (lane - 1) & 31, 32);
            uint32_t a0, a1, a2, a3;
            ht4_decode_u32_to_f16x2_4<true>(prev, cur, a0, a1, a2, a3);
            wp[ks] = make_uint4(a0, a1, a2, a3);
        }
    };

    uint4 w_pf[kKTilesPerStep];
    decode_w_pf(q_cur, w_pf);

    const int ws_row = wave * 16 + w_row_in_tile;
    for (int64_t k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
        for (int s = 0; s < kXPerThread; ++s) {
            const int idx = tid + s * 256;
            const int r = idx / kXVecsPerRow;
            const int c8 = (idx % kXVecsPerRow) * 8;
            *reinterpret_cast<uint4 *>(smem.xs + r * kLd + c8) = x_pf[s];
        }
#pragma unroll
        for (int ks = 0; ks < kKTilesPerStep; ++ks) {
            *reinterpret_cast<uint4 *>(smem.ws + ws_row * kLd + ks * 16 + w_k_half) = w_pf[ks];
        }
        lds_barrier();

        const bool has_next = (k0 + BK < K);
        if (has_next) {
            w_tile_ptr += kKTilesPerStep * 32;
#pragma unroll
            for (int ks = 0; ks < kKTilesPerStep; ++ks) q_cur[ks] = ht4_load_u32_saddr(w_tile_ptr + ks * 32, w_lane_off);
            load_x_pf(k0 + BK, x_pf);
        }

#pragma unroll
        for (int kk = 0; kk < kKTilesPerStep; ++kk) {
            wmma_f16x16 b[TN];
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                b[j] = wmma_load_rows_a16_f16(smem.ws + (wc0 + 16 * j) * kLd + kk * 16, kLd);
            }
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const wmma_f16x16 a = wmma_load_rows_a16_f16(smem.xs + (wr0 + 16 * i) * kLd + kk * 16, kLd);
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] = wmma_f16(a, b[j], acc[i][j]);
                }
            }
            if (kk == 0 && has_next) {
                decode_w_pf(q_cur, w_pf);
            }
        }
        lds_barrier();
    }

    if constexpr (!FusedOut) {
        const int col_in_tile = lane & 15;
#pragma unroll
        for (int i = 0; i < TM; ++i) {
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int64_t col = bn_base + wc0 + 16 * j + col_in_tile;
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int64_t row = bm_base + wr0 + 16 * i + wmma_c_row(v);
                    if (row < M && col < N) {
                        y_out[row * N + col] = acc[i][j][v];
                    }
                }
            }
        }
    } else {
        const int col_in_tile = lane & 15;
        const int64_t fw_col0 = bn_base + (int64_t)lane * 4;
        float4 sv4 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        if (sv != nullptr) sv4 = *reinterpret_cast<const float4 *>(sv + fw_col0);
        float4 dsu4 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        if constexpr (FusedClampedRelu2Rot) {
            if (down_su != nullptr) dsu4 = *reinterpret_cast<const float4 *>(down_su + fw_col0);
        }

        constexpr int kStrips = BM / 16;  // 4 for BM=64, 8 for BM=128
#pragma unroll
        for (int cm = 0; cm < kStrips; ++cm) {
            const int target_w_row = cm / TM;
            const int target_i = cm % TM;
            if (w_row == target_w_row) {
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const int lc = wc0 + 16 * j + col_in_tile;
#pragma unroll
                    for (int v = 0; v < 8; ++v) {
                        const int lr = wmma_c_row(v);
                        smem.fw[lr * kFwLd + lc] = acc[target_i][j][v];
                    }
                }
            }
            lds_barrier();

#pragma unroll
            for (int sr = 0; sr < 2; ++sr) {
                const int lr = wave * 2 + sr;
                const int64_t row = bm_base + cm * 16 + lr;
                if (row < M) {
                    const float4 raw = *reinterpret_cast<const float4 *>(smem.fw + lr * kFwLd + lane * 4);
                    float v0 = raw.x, v1 = raw.y, v2 = raw.z, v3 = raw.w;
                    fwht128_wave(v0, v1, v2, v3, lane);
                    v0 *= kInvSqrt128 * sv4.x;
                    v1 *= kInvSqrt128 * sv4.y;
                    v2 *= kInvSqrt128 * sv4.z;
                    v3 *= kInvSqrt128 * sv4.w;
                    OutT *yp = y_out + row * N + fw_col0;
                    if constexpr (FusedClampedRelu2Rot) {
                        auto act_fn = [&](float x) {
                            x = ht4_as_stored<Bf16Act>(x);
                            if (x <= 0.0f) return 0.0f;
                            const float c = clamp_scale * tanhf(x / clamp_scale);
                            const float r = fmaxf(0.0f, c);
                            return ht4_as_stored<Bf16Act>(r * r);
                        };
                        v0 = act_fn(v0) * dsu4.x;
                        v1 = act_fn(v1) * dsu4.y;
                        v2 = act_fn(v2) * dsu4.z;
                        v3 = act_fn(v3) * dsu4.w;
                        fwht128_wave(v0, v1, v2, v3, lane);
                        v0 *= kInvSqrt128;
                        v1 *= kInvSqrt128;
                        v2 *= kInvSqrt128;
                        v3 *= kInvSqrt128;
                        uint2 out;
                        out.x = (uint32_t)fwht_f32_to_f16(v0) | ((uint32_t)fwht_f32_to_f16(v1) << 16);
                        out.y = (uint32_t)fwht_f32_to_f16(v2) | ((uint32_t)fwht_f32_to_f16(v3) << 16);
                        *reinterpret_cast<uint2 *>(yp) = out;
                    } else if constexpr (sizeof(OutT) == 2) {
                        uint2 out;
                        out.x = (uint32_t)fwht_f32_to_bf16(v0) | ((uint32_t)fwht_f32_to_bf16(v1) << 16);
                        out.y = (uint32_t)fwht_f32_to_bf16(v2) | ((uint32_t)fwht_f32_to_bf16(v3) << 16);
                        *reinterpret_cast<uint2 *>(yp) = out;
                    } else {
                        *reinterpret_cast<float4 *>(yp) = make_float4(v0, v1, v2, v3);
                    }
                }
            }
            if (cm + 1 < kStrips) lds_barrier();
        }
    }
}

// ============================================================================
// Path 3b: MALL-resident HT4 Strip-Expand-to-FP16 + 4x4 reg pure FP16 WMMA (M >= 512)
// ============================================================================

__global__ void __launch_bounds__(256)
expand_ht4_f16_kernel(const uint32_t *__restrict__ q_u32, uint16_t *__restrict__ out_f16,
                      int64_t n0, int64_t N_strip, int64_t K) {
    const int64_t np_s = N_strip >> 4;
    const int64_t kt = K >> 4;
    // Each block writes eight adjacent 16 x 16 FP16 tiles in the same K slice (4 KiB).
    const int lane = (int)(threadIdx.x & 31);
    const int64_t k_t = blockIdx.y;
    const int64_t p_local = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 5);
    const int64_t p = (n0 >> 4) + p_local;

    const uint32_t cur = q_u32[(p * kt + k_t) * 32 + lane];
    const uint32_t prev = __shfl(cur, (lane - 1) & 31, 32);
    uint32_t a0, a1, a2, a3;
    ht4_decode_u32_to_f16x2_4<true>(prev, cur, a0, a1, a2, a3);

    const int rr = lane & 15;
    const int half = lane >> 4;
    uint4 *dst = reinterpret_cast<uint4 *>(out_f16 + (k_t * np_s + p_local) * 256) + rr * 2 + half;
    *dst = make_uint4(a0, a1, a2, a3);
}

__global__ void __launch_bounds__(256)
ht4_pack_f16_kernel(const uint16_t *__restrict__ x, uint16_t *__restrict__ xp,
                    int64_t M, int64_t R_pad, int64_t K) {
    // One wave writes 16 consecutive packed rows for a single 16-column K tile.
    const int64_t m = (int64_t)blockIdx.y * 16 + ((threadIdx.x >> 1) & 15);
    const int64_t c8 = (int64_t)blockIdx.x * 16 + (threadIdx.x >> 5) * 2 + (threadIdx.x & 1);
    const int64_t kb = c8 >> 1, half = c8 & 1;
    const uint4 v = (m < M) ? *reinterpret_cast<const uint4 *>(x + m * K + c8 * 8) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4 *>(xp + (kb * R_pad + m) * 16 + half * 8) = v;
}

template <typename OutT, bool FusedClampedRelu2Rot, bool Bf16Act, int SW_MODE, int SW_COLS, bool FullM,
          bool PackOut = false>
__global__ void __launch_bounds__(128, 2)
linear_ht4_half_4x4_kernel(const uint16_t *__restrict__ xp, const uint16_t *__restrict__ wb,
                           const float *__restrict__ sv, OutT *__restrict__ y_out,
                           int64_t M, int64_t R_pad, int64_t N_full, int64_t n0_strip, int64_t Ns, int64_t K,
                           const float *__restrict__ down_su = nullptr, float clamp_scale = 0.0f) {
    int64_t bx = (int64_t)blockIdx.x;
    int64_t by = (int64_t)blockIdx.y;
    if constexpr (SW_MODE == 1 && SW_COLS > 0) {
        const int64_t gx = (int64_t)gridDim.x, gy = (int64_t)gridDim.y;
        const int64_t pid = by * gx + bx, gs = gy * SW_COLS;
        const int64_t gid = pid / gs, fc = gid * SW_COLS;
        const int64_t cw = (gx - fc < SW_COLS) ? (gx - fc) : SW_COLS;
        const int64_t rem = pid - gid * gs;
        by = rem / cw;
        bx = fc + (rem - by * cw);
    } else if constexpr (SW_MODE == 2 && SW_COLS > 0) {
        const int64_t gx = (int64_t)gridDim.x, gy = (int64_t)gridDim.y;
        const int64_t pid = by * gx + bx, gs = gx * SW_COLS;
        const int64_t gid = pid / gs, fr = gid * SW_COLS;
        const int64_t rw = (gy - fr < SW_COLS) ? (gy - fr) : SW_COLS;
        const int64_t rem = pid - gid * gs;
        bx = rem / rw;
        by = fr + (rem - bx * rw);
    }
    const int wave = (int)(threadIdx.x >> 5), lane = (int)(threadIdx.x & 31);
    const int wm = wave >> 1, wn = wave & 1;
    const int64_t bm_base = by * 128;
    const int64_t m0 = bm_base + (int64_t)wm * 64;
    const int64_t n_tile_w = bx * 8 + wn * 4;
    const int64_t ns_tiles = Ns >> 4, K16 = K >> 4;
    if (bm_base >= M) return;

    wmma_f32x8 acc[4][4] = {};
    if (m0 < R_pad) {
#if defined(__gfx1151__)
        const int live_r = FullM ? 4 : (int)(((R_pad - m0) >> 4) < 4 ? ((R_pad - m0) >> 4) : 4);
        wmma_f16_4x4_packed_kloop_3bank(
            xp + (m0 + (lane & 15)) * 16, wb + (n_tile_w * 16 + (lane & 15)) * 16,
            (uint64_t)R_pad * 32, (uint64_t)ns_tiles * 512, K16, acc, live_r);
#else
        const int live_r = FullM ? 4 : (int)(((R_pad - m0) >> 4) < 4 ? ((R_pad - m0) >> 4) : 4);
        for (int64_t k = 0; k < K16; ++k) {
            wmma_f16x16 af[4], bf[4];
            const uint16_t *ap = xp + (k * R_pad + m0) * 16;
            const uint16_t *bp = wb + (k * ns_tiles + n_tile_w) * 256;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (r < live_r) af[r] = wmma_load_rows_a16_f16(ap + r * 256, 16);
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) bf[c] = wmma_load_rows_a16_f16(bp + c * 256, 16);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (r >= live_r) break;
#pragma unroll
                for (int c = 0; c < 4; ++c)
                    acc[r][c] = wmma_f16(af[r], bf[c], acc[r][c]);
            }
        }
#endif
    }

    // 16,384 B exact (4 WG/WGP = 2 WG/CU): 4 iterations, 7 barriers, all 4 waves active, XOR 0-conflict writes.
    __shared__ __attribute__((aligned(16))) float fw[32 * 128];
    const int64_t bn_base = n0_strip + bx * 128;
    const int64_t fw_col0 = bn_base + (int64_t)lane * 4;
    const int col_in_tile = lane & 15;
    const int r_grp = wave >> 1;   // 0 handles wm=0 rows [0..63], 1 handles wm=1 rows [64..127]
    const int w_half = wave & 1;
    if constexpr (FusedClampedRelu2Rot) {
        const float4 sv4 = sv ? *reinterpret_cast<const float4 *>(sv + fw_col0) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        const float4 dsu4 = down_su ? *reinterpret_cast<const float4 *>(down_su + fw_col0) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        const float inv_cs = 1.0f / clamp_scale;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            if (bm_base + it * 16 >= M) break;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int lc = wn * 64 + c * 16 + col_in_tile;
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int cr = wmma_c_row(v);
                    fw[(wm * 16 + cr) * 128 + (lc ^ ((cr & 1) << 4))] = acc[it][c][v];
                }
            }
            lds_barrier();
#pragma unroll 1
            for (int sr = 0; sr < 8; ++sr) {
                const int cr = w_half * 8 + sr;
                const int lr = r_grp * 16 + cr;
                const int64_t row = bm_base + r_grp * 64 + it * 16 + cr;
                if (row < M) {
                    const float4 raw = *reinterpret_cast<const float4 *>(fw + lr * 128 + ((lane * 4) ^ ((cr & 1) << 4)));
                    float v0 = raw.x, v1 = raw.y, v2 = raw.z, v3 = raw.w;
                    fwht128_wave(v0, v1, v2, v3, lane);
                    v0 *= kInvSqrt128 * sv4.x;
                    v1 *= kInvSqrt128 * sv4.y;
                    v2 *= kInvSqrt128 * sv4.z;
                    v3 *= kInvSqrt128 * sv4.w;
                    auto act_fn = [&](float x) {
                        x = ht4_as_stored<Bf16Act>(x);
                        if (x <= 0.0f) return 0.0f;
                        if constexpr (Bf16Act) {
                            bool ne = false;
                            const uint16_t bv = clamped_relu2_bf16_fast_ex(x, clamp_scale, inv_cs, ne);
                            if (__builtin_expect(!ne, 1)) return bf16_bits_to_f32(bv);
                        }
                        const float c = clamp_scale * tanhf(x / clamp_scale);
                        const float r = fmaxf(0.0f, c);
                        return ht4_as_stored<Bf16Act>(r * r);
                    };
                    v0 = act_fn(v0) * dsu4.x;
                    v1 = act_fn(v1) * dsu4.y;
                    v2 = act_fn(v2) * dsu4.z;
                    v3 = act_fn(v3) * dsu4.w;
                    fwht128_wave(v0, v1, v2, v3, lane);
                    v0 *= kInvSqrt128;
                    v1 *= kInvSqrt128;
                    v2 *= kInvSqrt128;
                    v3 *= kInvSqrt128;
                    uint2 out;
                    out.x = (uint32_t)fwht_f32_to_f16(v0) | ((uint32_t)fwht_f32_to_f16(v1) << 16);
                    out.y = (uint32_t)fwht_f32_to_f16(v2) | ((uint32_t)fwht_f32_to_f16(v3) << 16);
                    if constexpr (PackOut) {
                        const int64_t kb = fw_col0 >> 4;
                        *reinterpret_cast<uint2 *>(y_out + (kb * R_pad + row) * 16 + (fw_col0 & 15)) = out;
                    } else {
                        *reinterpret_cast<uint2 *>(y_out + row * N_full + fw_col0) = out;
                    }
                } else if constexpr (PackOut) {
                    if (row < R_pad) {
                        const int64_t kb = fw_col0 >> 4;
                        *reinterpret_cast<uint2 *>(y_out + (kb * R_pad + row) * 16 + (fw_col0 & 15)) = make_uint2(0u, 0u);
                    }
                }
            }
            if (it + 1 < 4) lds_barrier();
        }
        return;
    }
    const float4 sv4 = sv ? *reinterpret_cast<const float4 *>(sv + fw_col0) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        if (bm_base + it * 16 >= M) break;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int lc = wn * 64 + c * 16 + col_in_tile;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int cr = wmma_c_row(v);
                fw[(wm * 16 + cr) * 128 + (lc ^ ((cr & 1) << 4))] = acc[it][c][v];
            }
        }
        lds_barrier();
#pragma unroll 1
        for (int sr = 0; sr < 8; ++sr) {
            const int cr = w_half * 8 + sr;
            const int lr = r_grp * 16 + cr;
            const int64_t row = bm_base + r_grp * 64 + it * 16 + cr;
            if (row < M) {
                const float4 raw = *reinterpret_cast<const float4 *>(fw + lr * 128 + ((lane * 4) ^ ((cr & 1) << 4)));
                float v0 = raw.x, v1 = raw.y, v2 = raw.z, v3 = raw.w;
                fwht128_wave(v0, v1, v2, v3, lane);
                v0 *= kInvSqrt128 * sv4.x;
                v1 *= kInvSqrt128 * sv4.y;
                v2 *= kInvSqrt128 * sv4.z;
                v3 *= kInvSqrt128 * sv4.w;
                OutT *yp = y_out + row * N_full + fw_col0;
                if constexpr (sizeof(OutT) == 2) {
                    uint2 out;
                    out.x = (uint32_t)fwht_f32_to_bf16(v0) | ((uint32_t)fwht_f32_to_bf16(v1) << 16);
                    out.y = (uint32_t)fwht_f32_to_bf16(v2) | ((uint32_t)fwht_f32_to_bf16(v3) << 16);
                    *reinterpret_cast<uint2 *>(yp) = out;
                } else {
                    *reinterpret_cast<float4 *>(yp) = make_float4(v0, v1, v2, v3);
                }
            }
        }
        if (it + 1 < 4) lds_barrier();
    }
}

template <typename OutT, bool FusedClampedRelu2Rot, bool Bf16Act, bool PackOut = false>
bool try_launch_ht4_strip_expand_4x4(const uint16_t *x_rot_f16, const Ht4DeviceView &w, OutT *y_out, int64_t M,
                                     Ht4Scratch *sc, hipStream_t stream,
                                     const float *down_su = nullptr, float clamp_scale = 0.0f,
                                     bool skip_pack = false) {
    const int64_t strip_n = ht4_strip_rows(w, M, skip_pack);
    if (!sc || strip_n == 0) return false;
    const int64_t R_pad = (M + 15) & ~int64_t(15);
    const int64_t m_blks = (M + 127) / 128;

    const uint16_t *xp_use = x_rot_f16;
    if (skip_pack) {
        sc->ensure_prefill_ws(0, kHt4StripElems);
    } else {
        sc->ensure_prefill_ws(R_pad * w.K, kHt4StripElems);
        // K is a multiple of 128. Keep the full destination stride when splitting a large grid.y.
        constexpr int64_t rows_per_grid = 65535LL * 16;
        for (int64_t row = 0; row < R_pad; row += rows_per_grid) {
            const int64_t rows = std::min(rows_per_grid, R_pad - row);
            const dim3 pack_grid((unsigned)(w.K / 128), (unsigned)(rows / 16));
            ht4_pack_f16_kernel<<<pack_grid, 256, 0, stream>>>(
                x_rot_f16 + row * w.K, sc->x_packed_f16 + row * 16, M - row, R_pad, w.K);
        }
        xp_use = sc->x_packed_f16;
    }
    const auto *q_u32 = reinterpret_cast<const uint32_t *>(w.q);
    const bool full_m = (M % 128 == 0);
    const int sw_mode = (w.N > 12288) ? 2 : ((strip_n / 128 <= 32) ? 0 : 1);

    for (int64_t n0 = 0; n0 < w.N; n0 += strip_n) {
        const int64_t ns = (n0 + strip_n <= w.N) ? strip_n : (w.N - n0);
        const dim3 expand_grid((unsigned)(ns / 128), (unsigned)(w.K / 16));
        expand_ht4_f16_kernel<<<expand_grid, 256, 0, stream>>>(
            q_u32, sc->w_exp_f16, n0, ns, w.K);
        const dim3 grid((unsigned)(ns / 128), (unsigned)m_blks);
        if (full_m) {
            if (sw_mode == 2)
                linear_ht4_half_4x4_kernel<OutT, FusedClampedRelu2Rot, Bf16Act, 2, 8, true, PackOut><<<grid, 128, 0, stream>>>(
                    xp_use, sc->w_exp_f16, w.sv, y_out, M, R_pad, w.N, n0, ns, w.K, down_su, clamp_scale);
            else if (sw_mode == 1)
                linear_ht4_half_4x4_kernel<OutT, FusedClampedRelu2Rot, Bf16Act, 1, 32, true, PackOut><<<grid, 128, 0, stream>>>(
                    xp_use, sc->w_exp_f16, w.sv, y_out, M, R_pad, w.N, n0, ns, w.K, down_su, clamp_scale);
            else
                linear_ht4_half_4x4_kernel<OutT, FusedClampedRelu2Rot, Bf16Act, 0, 0, true, PackOut><<<grid, 128, 0, stream>>>(
                    xp_use, sc->w_exp_f16, w.sv, y_out, M, R_pad, w.N, n0, ns, w.K, down_su, clamp_scale);
        } else {
            if (sw_mode == 2)
                linear_ht4_half_4x4_kernel<OutT, FusedClampedRelu2Rot, Bf16Act, 2, 8, false, PackOut><<<grid, 128, 0, stream>>>(
                    xp_use, sc->w_exp_f16, w.sv, y_out, M, R_pad, w.N, n0, ns, w.K, down_su, clamp_scale);
            else if (sw_mode == 1)
                linear_ht4_half_4x4_kernel<OutT, FusedClampedRelu2Rot, Bf16Act, 1, 32, false, PackOut><<<grid, 128, 0, stream>>>(
                    xp_use, sc->w_exp_f16, w.sv, y_out, M, R_pad, w.N, n0, ns, w.K, down_su, clamp_scale);
            else
                linear_ht4_half_4x4_kernel<OutT, FusedClampedRelu2Rot, Bf16Act, 0, 0, false, PackOut><<<grid, 128, 0, stream>>>(
                    xp_use, sc->w_exp_f16, w.sv, y_out, M, R_pad, w.N, n0, ns, w.K, down_su, clamp_scale);
        }
    }
    return true;
}

// ============================================================================
// Path 4: Fused dense gate_up + SwiGLU (+ optional downstream FWHT-128 -> F16) WMMA kernel (M > 16)
// BM=64, BK=32: stages x_rot_f16 ONCE for both gate[0..I-1] and up[I..2I-1], reuses 10240 B ws LDS!
// Total LDS: 5120 + 10240 = 15360 B (50.0% occupancy on gfx1151). Epilogue fits two 8-row FWHT strips (8448 B).
// ============================================================================

template <typename OutT, bool OutRotF16>
__global__ void __launch_bounds__(256, 2) HT4_CUMODE
    linear_ht4_wmma_swiglu_kernel(const uint16_t *__restrict__ x_rot_f16, const uint32_t *__restrict__ q_u32,
                                  const float *__restrict__ sv, const float *__restrict__ down_su,
                                  OutT *__restrict__ h_out, int64_t M, int64_t I, int64_t K) {
    static_assert(!OutRotF16 || sizeof(OutT) == 2, "OutRotF16 requires 16-bit h output");
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int kLd = BK + 8;   // 40
    constexpr int kFwLd = BN + 4; // 132
    constexpr int TM = 2;
    constexpr int TN = 2;

    __shared__ union {
        struct {
            __attribute__((aligned(16))) uint16_t xs[BM * kLd];  // 5120 B
            __attribute__((aligned(16))) uint16_t ws_g[BN * kLd];  // 10240 B
            __attribute__((aligned(16))) uint16_t ws_u[BN * kLd];  // 10240 B -> 25600 B (50% occ)
        };
        struct {
            float fw_g[16 * kFwLd];  // 8448 B
            float fw_u[16 * kFwLd];  // 8448 B -> 16896 B <= 25600 B
        };
    } smem;

    const int tid = (int)threadIdx.x;
    const int wave = ht4_uniform_i32(tid >> 5);
    const int lane = tid & 31;
    const int w_row = wave >> 2;  // 0..1
    const int w_col = wave & 3;   // 0..3

    const int64_t bm_base = (int64_t)blockIdx.y * BM;
    const int64_t bi_base = (int64_t)blockIdx.x * BN;
    const int wr0 = w_row * (TM * 16);
    const int wc0 = w_col * 32;

    wmma_f32x8 acc_g[TM][TN], acc_u[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            acc_g[i][j] = wmma_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
            acc_u[i][j] = wmma_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
        }

    const int64_t k_tiles = K >> 4;
    const int64_t g_tile = (bi_base >> 4) + wave;
    const int64_t u_tile = ((I + bi_base) >> 4) + wave;
    const uint32_t w_lane_off = (uint32_t)lane * 4u;
    const uint32_t *wg_ptr = ht4_uniform_ptr(q_u32 + g_tile * k_tiles * 32);
    const uint32_t *wu_ptr = ht4_uniform_ptr(q_u32 + u_tile * k_tiles * 32);

    const int x_r = tid >> 2;
    const int x_c8 = (tid & 3) * 8;
    const uint16_t *x_ptr = (bm_base + x_r < M) ? (x_rot_f16 + (bm_base + x_r) * K + x_c8) : nullptr;

    uint32_t qg_cur[2] = {ht4_load_u32_saddr(wg_ptr, w_lane_off), ht4_load_u32_saddr(wg_ptr + 32, w_lane_off)};
    uint32_t qu_cur[2] = {ht4_load_u32_saddr(wu_ptr, w_lane_off), ht4_load_u32_saddr(wu_ptr + 32, w_lane_off)};
    uint4 x_pf = x_ptr ? *reinterpret_cast<const uint4 *>(x_ptr) : make_uint4(0, 0, 0, 0);

    const int w_row_in_tile = lane & 15;
    const int w_k_half = (lane >= 16) ? 8 : 0;
    const int ws_row = wave * 16 + w_row_in_tile;

    auto decode_pair = [&](const uint32_t (&qc)[2], uint4 (&wp)[2]) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t cur = qc[ks];
            const uint32_t prev = __shfl(cur, (lane - 1) & 31, 32);
            uint32_t a0, a1, a2, a3;
            ht4_decode_u32_to_f16x2_4<false>(prev, cur, a0, a1, a2, a3);
            wp[ks] = make_uint4(a0, a1, a2, a3);
        }
    };

    uint4 wg_pf[2];
    decode_pair(qg_cur, wg_pf);

    for (int64_t k0 = 0; k0 < K; k0 += BK) {
        uint4 wu_reg[2];
        decode_pair(qu_cur, wu_reg);
        *reinterpret_cast<uint4 *>(smem.xs + x_r * kLd + x_c8) = x_pf;
        *reinterpret_cast<uint4 *>(smem.ws_g + ws_row * kLd + w_k_half) = wg_pf[0];
        *reinterpret_cast<uint4 *>(smem.ws_g + ws_row * kLd + 16 + w_k_half) = wg_pf[1];
        *reinterpret_cast<uint4 *>(smem.ws_u + ws_row * kLd + w_k_half) = wu_reg[0];
        *reinterpret_cast<uint4 *>(smem.ws_u + ws_row * kLd + 16 + w_k_half) = wu_reg[1];
        lds_barrier();

        const bool has_next = (k0 + BK < K);
        if (has_next) {
            wg_ptr += 64;
            wu_ptr += 64;
            qg_cur[0] = ht4_load_u32_saddr(wg_ptr, w_lane_off);
            qg_cur[1] = ht4_load_u32_saddr(wg_ptr + 32, w_lane_off);
            qu_cur[0] = ht4_load_u32_saddr(wu_ptr, w_lane_off);
            qu_cur[1] = ht4_load_u32_saddr(wu_ptr + 32, w_lane_off);
            x_pf = x_ptr ? *reinterpret_cast<const uint4 *>(x_ptr + k0 + BK) : make_uint4(0, 0, 0, 0);
        }

#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            wmma_f16x16 bg[TN], bu[TN];
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                bg[j] = wmma_load_rows_a16_f16(smem.ws_g + (wc0 + 16 * j) * kLd + kk * 16, kLd);
                bu[j] = wmma_load_rows_a16_f16(smem.ws_u + (wc0 + 16 * j) * kLd + kk * 16, kLd);
            }
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const wmma_f16x16 a = wmma_load_rows_a16_f16(smem.xs + (wr0 + 16 * i) * kLd + kk * 16, kLd);
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc_g[i][j] = wmma_f16(a, bg[j], acc_g[i][j]);
                    acc_u[i][j] = wmma_f16(a, bu[j], acc_u[i][j]);
                }
            }
            if (kk == 0 && has_next) decode_pair(qg_cur, wg_pf);
        }
        lds_barrier();
    }

    // Epilogue: 16 rows per strip -> 8 waves x 2 rows each -> fw_g + fw_u!
    const int col_in_tile = lane & 15;
    const int64_t fw_col0 = bi_base + (int64_t)lane * 4;
    float4 svg4 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    float4 svu4 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    if (sv != nullptr) {
        svg4 = *reinterpret_cast<const float4 *>(sv + fw_col0);
        svu4 = *reinterpret_cast<const float4 *>(sv + I + fw_col0);
    }
    float4 dsu4 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    if constexpr (OutRotF16) {
        if (down_su != nullptr) dsu4 = *reinterpret_cast<const float4 *>(down_su + fw_col0);
    }

    constexpr int kStrips = BM / 16;  // 4
#pragma unroll
    for (int cm = 0; cm < kStrips; ++cm) {
        const int target_w_row = cm / TM;
        const int target_i = cm % TM;
        if (w_row == target_w_row) {
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int lc = wc0 + 16 * j + col_in_tile;
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int lr = wmma_c_row(v);
                    smem.fw_g[lr * kFwLd + lc] = acc_g[target_i][j][v];
                    smem.fw_u[lr * kFwLd + lc] = acc_u[target_i][j][v];
                }
            }
        }
        lds_barrier();

#pragma unroll
        for (int sr = 0; sr < 2; ++sr) {
            const int lr = wave * 2 + sr;
            const int64_t row = bm_base + cm * 16 + lr;
            if (row < M) {
                const float4 rg = *reinterpret_cast<const float4 *>(smem.fw_g + lr * kFwLd + lane * 4);
                const float4 ru = *reinterpret_cast<const float4 *>(smem.fw_u + lr * kFwLd + lane * 4);
                float g0 = rg.x, g1 = rg.y, g2 = rg.z, g3 = rg.w;
                float u0 = ru.x, u1 = ru.y, u2 = ru.z, u3 = ru.w;
                fwht128_wave(g0, g1, g2, g3, lane);
                fwht128_wave(u0, u1, u2, u3, lane);
                g0 *= kInvSqrt128 * svg4.x;
                g1 *= kInvSqrt128 * svg4.y;
                g2 *= kInvSqrt128 * svg4.z;
                g3 *= kInvSqrt128 * svg4.w;
                u0 *= kInvSqrt128 * svu4.x;
                u1 *= kInvSqrt128 * svu4.y;
                u2 *= kInvSqrt128 * svu4.z;
                u3 *= kInvSqrt128 * svu4.w;

                constexpr bool kBf16Round = (sizeof(OutT) == 2);
                float h0 = ht4_swiglu_val<kBf16Round>(g0, u0);
                float h1 = ht4_swiglu_val<kBf16Round>(g1, u1);
                float h2 = ht4_swiglu_val<kBf16Round>(g2, u2);
                float h3 = ht4_swiglu_val<kBf16Round>(g3, u3);

                OutT *hp = h_out + row * I + fw_col0;
                if constexpr (OutRotF16) {
                    h0 = ht4_as_stored<true>(h0) * dsu4.x;
                    h1 = ht4_as_stored<true>(h1) * dsu4.y;
                    h2 = ht4_as_stored<true>(h2) * dsu4.z;
                    h3 = ht4_as_stored<true>(h3) * dsu4.w;
                    fwht128_wave(h0, h1, h2, h3, lane);
                    h0 *= kInvSqrt128;
                    h1 *= kInvSqrt128;
                    h2 *= kInvSqrt128;
                    h3 *= kInvSqrt128;
                    uint2 out;
                    out.x = (uint32_t)fwht_f32_to_f16(h0) | ((uint32_t)fwht_f32_to_f16(h1) << 16);
                    out.y = (uint32_t)fwht_f32_to_f16(h2) | ((uint32_t)fwht_f32_to_f16(h3) << 16);
                    *reinterpret_cast<uint2 *>(hp) = out;
                } else if constexpr (sizeof(OutT) == 2) {
                    uint2 out;
                    out.x = (uint32_t)fwht_f32_to_bf16(h0) | ((uint32_t)fwht_f32_to_bf16(h1) << 16);
                    out.y = (uint32_t)fwht_f32_to_bf16(h2) | ((uint32_t)fwht_f32_to_bf16(h3) << 16);
                    *reinterpret_cast<uint2 *>(hp) = out;
                } else {
                    *reinterpret_cast<float4 *>(hp) = make_float4(h0, h1, h2, h3);
                }
            }
        }
        if (cm + 1 < kStrips) lds_barrier();
    }
}

__global__ void ht4_dump_codebook_kernel(uint16_t *out) {
    const uint32_t idx = (uint32_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 65536u) out[idx] = ht4_codebook_f16_bits_u16(idx);
}

template <int MR, int KS, bool ExactM = false, bool DualTile = false>
void launch_decode_mr(const uint16_t *x_rot_f16, const uint32_t *q_u32, float *y_rot, int64_t M, int64_t N,
                      int64_t K, hipStream_t stream) {
    const int64_t n_tiles = DualTile ? (N / 32) : (N / 16);
    const dim3 grid((unsigned int)n_tiles, (unsigned int)((M + MR - 1) / MR));
    hipLaunchKernelGGL((linear_ht4_decode_kernel<MR, KS, ExactM, DualTile>), grid, dim3(KS * 32), 0, stream,
                       x_rot_f16, q_u32, y_rot, M, N, K);
    FAF_HIP_CHECK_LAUNCH("linear_ht4_decode M=", M, " N=", N, " K=", K);
}

template <int KS, bool DualTile>
void launch_raw_decode_rows(const uint16_t *x_rot_f16, const uint32_t *q_u32, float *y_rot, int64_t M, int64_t N,
                            int64_t K, hipStream_t stream) {
    if (M == 1) launch_decode_mr<1, KS, true, DualTile>(x_rot_f16, q_u32, y_rot, M, N, K, stream);
    else if (M == 2) launch_decode_mr<2, KS, true, DualTile>(x_rot_f16, q_u32, y_rot, M, N, K, stream);
    else if (M == 3) launch_decode_mr<3, KS, true, DualTile>(x_rot_f16, q_u32, y_rot, M, N, K, stream);
    else if (M == 4) launch_decode_mr<4, KS, true, DualTile>(x_rot_f16, q_u32, y_rot, M, N, K, stream);
    else if (M == 5) launch_decode_mr<5, KS, true, DualTile>(x_rot_f16, q_u32, y_rot, M, N, K, stream);
    else if (M == 6) launch_decode_mr<6, KS, true, DualTile>(x_rot_f16, q_u32, y_rot, M, N, K, stream);
    else if (M == 7) launch_decode_mr<7, KS, true, DualTile>(x_rot_f16, q_u32, y_rot, M, N, K, stream);
    else if (M == 8) launch_decode_mr<8, KS, true, DualTile>(x_rot_f16, q_u32, y_rot, M, N, K, stream);
    else if (M >= 9 && M <= 16) {
        const dim3 grid((unsigned int)(N / 32), 1), block(KS * 32);
        switch (M) {
            case 9: hipLaunchKernelGGL((linear_ht4_decode_m9_16_kernel<9, KS, 3, DualTile>), grid, block, 0, stream, x_rot_f16, q_u32, y_rot, M, N, K); break;
            case 10: hipLaunchKernelGGL((linear_ht4_decode_m9_16_kernel<10, KS, 4, DualTile>), grid, block, 0, stream, x_rot_f16, q_u32, y_rot, M, N, K); break;
            case 11: hipLaunchKernelGGL((linear_ht4_decode_m9_16_kernel<11, KS, 4, DualTile>), grid, block, 0, stream, x_rot_f16, q_u32, y_rot, M, N, K); break;
            case 12: hipLaunchKernelGGL((linear_ht4_decode_m9_16_kernel<12, KS, 4, DualTile>), grid, block, 0, stream, x_rot_f16, q_u32, y_rot, M, N, K); break;
            case 13: hipLaunchKernelGGL((linear_ht4_decode_m9_16_kernel<13, KS, 4, DualTile>), grid, block, 0, stream, x_rot_f16, q_u32, y_rot, M, N, K); break;
            case 14: hipLaunchKernelGGL((linear_ht4_decode_m9_16_kernel<14, KS, 4, DualTile>), grid, block, 0, stream, x_rot_f16, q_u32, y_rot, M, N, K); break;
            case 15: hipLaunchKernelGGL((linear_ht4_decode_m9_16_kernel<15, KS, 4, DualTile>), grid, block, 0, stream, x_rot_f16, q_u32, y_rot, M, N, K); break;
            default: hipLaunchKernelGGL((linear_ht4_decode_m9_16_kernel<16, KS, 4, DualTile>), grid, block, 0, stream, x_rot_f16, q_u32, y_rot, M, N, K); break;
        }
        FAF_HIP_CHECK_LAUNCH("linear_ht4_decode_m9_16 M=", M, " N=", N, " K=", K);
    } else if ((M % 8) == 0) launch_decode_mr<8, KS, true, DualTile>(x_rot_f16, q_u32, y_rot, M, N, K, stream);
    else launch_decode_mr<8, KS, false, DualTile>(x_rot_f16, q_u32, y_rot, M, N, K, stream);
}

void check_ht4_view(const char *fn, const Ht4DeviceView &w) {
    FAF_CHECK(w.N > 0 && (w.N % 128) == 0, fn, ": N (", w.N, ") must be a positive multiple of 128");
    FAF_CHECK(w.K > 0 && (w.K % 128) == 0, fn, ": K (", w.K, ") must be a positive multiple of 128");
    ht4_check_aligned16(fn, "w.q", w.q);
    if (w.su != nullptr) ht4_check_aligned16(fn, "w.su", w.su);
    if (w.sv != nullptr) ht4_check_aligned16(fn, "w.sv", w.sv);
}

}  // namespace

void ht4_dump_codebook_f16(uint16_t *out65536, hipStream_t stream) {
    FAF_CHECK(out65536 != nullptr, "ht4_dump_codebook_f16: null out65536");
    hipLaunchKernelGGL(ht4_dump_codebook_kernel, dim3(256), dim3(256), 0, stream, out65536);
    FAF_HIP_CHECK_LAUNCH("ht4_dump_codebook_f16");
}

void linear_ht4_raw_decode(const uint16_t *x_rot_f16, const Ht4DeviceView &w, float *y_rot, int64_t M,
                           hipStream_t stream) {
    check_ht4_view("linear_ht4_raw_decode", w);
    if (M <= 0) return;
    ht4_check_aligned16("linear_ht4_raw_decode", "x_rot_f16", x_rot_f16);
    ht4_check_aligned16("linear_ht4_raw_decode", "y_rot", y_rot);
    ht4_check_no_overlap("linear_ht4_raw_decode", "y_rot", y_rot, M * w.N * 4, "x_rot_f16", x_rot_f16, M * w.K * 2);

    const auto *q_u32 = reinterpret_cast<const uint32_t *>(w.q);
    // Avoid DualTile's huge N/2 DRAM stride except for narrow-N, wide-K matrices (e.g. M5 dense2 3072x12288),
    // where DualTile keeps more blocks resident per wave. SingleTile KS=16 + DPP reaches ~189-194 GB/s (95% ceiling).
    if (w.N <= 4096 && w.K >= 8192 && (w.N % 32) == 0) {
        launch_raw_decode_rows<8, true>(x_rot_f16, q_u32, y_rot, M, w.N, w.K, stream);
    } else {
        launch_raw_decode_rows<16, false>(x_rot_f16, q_u32, y_rot, M, w.N, w.K, stream);
    }
}

// BN=64 variant for M=33..64 (doubles grid on 40 CUs: attn_o 16->32 blocks -36.9%, attn_qkv 77->154 -10.0%).
template <int BM_T>
__global__ void __launch_bounds__(256, 2) HT4_CUMODE
    linear_ht4_wmma_bn64_kernel(const uint16_t *__restrict__ x_rot_f16, const uint32_t *__restrict__ q_u32,
                                float *__restrict__ y_out, int64_t M, int64_t N, int64_t K) {
    static_assert(BM_T == 64, "BM_T must be 64");
    constexpr int BK = 32, BN = 64, kLd = BK + 8, WN = 2, TM = 1, TN = 2, kNTiles = BN / 16;
    __shared__ struct {
        __attribute__((aligned(16))) uint16_t xs[BM_T * kLd];
        __attribute__((aligned(16))) uint16_t ws[BN * kLd];
    } smem;
    const int tid = (int)threadIdx.x;
    const int wave = ht4_uniform_i32(tid >> 5);
    const int lane = tid & 31;
    const int w_row = wave / WN;
    const int w_col = wave % WN;
    const int64_t bm_base = (int64_t)blockIdx.y * BM_T;
    const int64_t bn_base = (int64_t)blockIdx.x * BN;
    const int wr0 = w_row * (TM * 16);
    const int wc0 = w_col * (TN * 16);
    wmma_f32x8 acc[TM][TN];
    for (int j = 0; j < TN; ++j) acc[0][j] = wmma_f32x8{0, 0, 0, 0, 0, 0, 0, 0};

    constexpr int kXVecsPerRow = BK / 8;
    const int64_t k_tiles = K >> 4;
    const bool loads_w = (wave < kNTiles);
    const uint32_t w_lane_off = (uint32_t)lane * 4u;
    const uint32_t *w_tile_ptr = ht4_uniform_ptr(q_u32 + ((bn_base >> 4) + (loads_w ? wave : 0)) * k_tiles * 32);

    auto load_x_pf = [&](int64_t k_off) -> uint4 {
        const int r = tid / kXVecsPerRow;
        const int c8 = (tid % kXVecsPerRow) * 8;
        return (bm_base + r < M) ? *reinterpret_cast<const uint4 *>(x_rot_f16 + (bm_base + r) * K + k_off + c8)
                                 : make_uint4(0, 0, 0, 0);
    };
    uint32_t q_cur[2];
    if (loads_w) {
        q_cur[0] = ht4_load_u32_saddr(w_tile_ptr, w_lane_off);
        q_cur[1] = ht4_load_u32_saddr(w_tile_ptr + 32, w_lane_off);
    }
    uint4 x_pf = load_x_pf(0);
    const int w_row_in_tile = lane & 15;
    const int w_k_half = (lane >= 16) ? 8 : 0;
    auto decode_w_pf = [&](const uint32_t (&qc)[2], uint4 (&wp)[2]) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t cur = qc[ks];
            const uint32_t prev = __shfl(cur, (lane - 1) & 31, 32);
            uint32_t a0, a1, a2, a3;
            ht4_decode_u32_to_f16x2_4<true>(prev, cur, a0, a1, a2, a3);
            wp[ks] = make_uint4(a0, a1, a2, a3);
        }
    };
    uint4 w_pf[2];
    if (loads_w) decode_w_pf(q_cur, w_pf);
    const int ws_row = wave * 16 + w_row_in_tile;
    const int xr = tid / kXVecsPerRow, xc8 = (tid % kXVecsPerRow) * 8;
    for (int64_t k0 = 0; k0 < K; k0 += BK) {
        *reinterpret_cast<uint4 *>(smem.xs + xr * kLd + xc8) = x_pf;
        if (loads_w) {
            *reinterpret_cast<uint4 *>(smem.ws + ws_row * kLd + w_k_half) = w_pf[0];
            *reinterpret_cast<uint4 *>(smem.ws + ws_row * kLd + 16 + w_k_half) = w_pf[1];
        }
        lds_barrier();
        const bool has_next = (k0 + BK < K);
        if (has_next) {
            if (loads_w) {
                w_tile_ptr += 64;
                q_cur[0] = ht4_load_u32_saddr(w_tile_ptr, w_lane_off);
                q_cur[1] = ht4_load_u32_saddr(w_tile_ptr + 32, w_lane_off);
            }
            x_pf = load_x_pf(k0 + BK);
        }
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            wmma_f16x16 b[TN];
#pragma unroll
            for (int j = 0; j < TN; ++j) b[j] = wmma_load_rows_a16_f16(smem.ws + (wc0 + 16 * j) * kLd + kk * 16, kLd);
            const wmma_f16x16 a = wmma_load_rows_a16_f16(smem.xs + wr0 * kLd + kk * 16, kLd);
#pragma unroll
            for (int j = 0; j < TN; ++j) acc[0][j] = wmma_f16(a, b[j], acc[0][j]);
            if (kk == 0 && has_next && loads_w) decode_w_pf(q_cur, w_pf);
        }
        lds_barrier();
    }
    const int col_in_tile = lane & 15;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
        const int64_t col = bn_base + wc0 + 16 * j + col_in_tile;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int64_t row = bm_base + wr0 + wmma_c_row(v);
            if (row < M && col < N) y_out[row * N + col] = acc[0][j][v];
        }
    }
}

void linear_ht4_raw_wmma(const uint16_t *x_rot_f16, const Ht4DeviceView &w, float *y_rot, int64_t M,
                         hipStream_t stream) {
    check_ht4_view("linear_ht4_raw_wmma", w);
    if (M <= 0) return;
    ht4_check_aligned16("linear_ht4_raw_wmma", "x_rot_f16", x_rot_f16);
    ht4_check_aligned16("linear_ht4_raw_wmma", "y_rot", y_rot);
    ht4_check_no_overlap("linear_ht4_raw_wmma", "y_rot", y_rot, M * w.N * 4, "x_rot_f16", x_rot_f16, M * w.K * 2);

    const auto *q_u32 = reinterpret_cast<const uint32_t *>(w.q);
    if (M <= 16) {
        const dim3 grid((unsigned int)(w.N / 32), 1);
        hipLaunchKernelGGL((linear_ht4_smallm_wmma_kernel<16>), grid, dim3(256), 0, stream, x_rot_f16, q_u32, y_rot, M,
                           w.N, w.K);
    } else if (M <= 32) {
        const dim3 grid((unsigned int)(w.N / 32), 1);
        hipLaunchKernelGGL((linear_ht4_smallm_wmma_kernel<32>), grid, dim3(256), 0, stream, x_rot_f16, q_u32, y_rot, M,
                           w.N, w.K);
    } else if (M <= 64) {
        if ((w.N & 63) == 0) {
            const dim3 grid((unsigned int)(w.N / 64), 1);
            hipLaunchKernelGGL((linear_ht4_wmma_bn64_kernel<64>), grid, dim3(256), 0, stream,
                               x_rot_f16, q_u32, y_rot, M, w.N, w.K);
        } else {
            const dim3 grid((unsigned int)(w.N / 128), (unsigned int)((M + 63) / 64));
            hipLaunchKernelGGL((linear_ht4_wmma_large_kernel<64, 32, false, float>), grid, dim3(256), 0, stream,
                               x_rot_f16, q_u32, nullptr, y_rot, M, w.N, w.K);
        }
    } else {
        const dim3 grid((unsigned int)(w.N / 128), (unsigned int)((M + 127) / 128));
        hipLaunchKernelGGL((linear_ht4_wmma_large_kernel<128, 32, false, float>), grid, dim3(256), 0, stream,
                           x_rot_f16, q_u32, nullptr, y_rot, M, w.N, w.K);
    }
    FAF_HIP_CHECK_LAUNCH("linear_ht4_raw_wmma M=", M, " N=", w.N, " K=", w.K);
}

void linear_ht4_raw(const uint16_t *x_rot_f16, const Ht4DeviceView &w, float *y_rot, int64_t M, hipStream_t stream) {
    if (M <= 16) {
        linear_ht4_raw_decode(x_rot_f16, w, y_rot, M, stream);
    } else {
        linear_ht4_raw_wmma(x_rot_f16, w, y_rot, M, stream);
    }
}

void linear_ht4_from_rot(const uint16_t *x_rot_f16, const Ht4DeviceView &w, void *y, float *scratch_y_f32, int64_t M,
                         Act out_act, hipStream_t stream, Ht4Scratch *sc) {
    check_ht4_view("linear_ht4_from_rot", w);
    FAF_CHECK(out_act == Act::BF16 || out_act == Act::F32, "linear_ht4_from_rot: unsupported out_act ",
                (int)out_act);
    if (M <= 0) return;
    ht4_check_aligned16("linear_ht4_from_rot", "x_rot_f16", x_rot_f16);
    ht4_check_aligned16("linear_ht4_from_rot", "y", y);
    const int64_t es_out = out_act == Act::BF16 ? 2 : 4;
    ht4_check_no_overlap("linear_ht4_from_rot", "y", y, M * w.N * es_out, "x_rot_f16", x_rot_f16, M * w.K * 2);

    if (M <= 16) {
        ht4_check_aligned16("linear_ht4_from_rot", "scratch_y_f32", scratch_y_f32);
        ht4_check_no_overlap("linear_ht4_from_rot", "scratch_y_f32", scratch_y_f32, M * w.N * 4, "y", y,
                             M * w.N * es_out);
        linear_ht4_raw(x_rot_f16, w, scratch_y_f32, M, stream);
        fwht128_out(scratch_y_f32, w.sv, y, M, w.N, out_act, stream);
        return;
    }
    if (M <= 64 && scratch_y_f32 != nullptr) {
        ht4_check_aligned16("linear_ht4_from_rot", "scratch_y_f32", scratch_y_f32);
        ht4_check_no_overlap("linear_ht4_from_rot", "scratch_y_f32", scratch_y_f32, M * w.N * 4, "y", y,
                             M * w.N * es_out);
        linear_ht4_raw_wmma(x_rot_f16, w, scratch_y_f32, M, stream);
        fwht128_out(scratch_y_f32, w.sv, y, M, w.N, out_act, stream);
        return;
    }
    if (out_act == Act::BF16 &&
        try_launch_ht4_strip_expand_4x4<uint16_t, false, true>(x_rot_f16, w, static_cast<uint16_t *>(y), M, sc,
                                                               stream)) {
        FAF_HIP_CHECK_LAUNCH("linear_ht4_from_rot half4x4 bf16 M=", M, " N=", w.N, " K=", w.K);
        return;
    }
    if (out_act == Act::F32 &&
        try_launch_ht4_strip_expand_4x4<float, false, true>(x_rot_f16, w, static_cast<float *>(y), M, sc, stream)) {
        FAF_HIP_CHECK_LAUNCH("linear_ht4_from_rot half4x4 f32 M=", M, " N=", w.N, " K=", w.K);
        return;
    }

    const auto *q_u32 = reinterpret_cast<const uint32_t *>(w.q);
    auto launch_fused = [&](auto bm_c) {
        constexpr int BM = decltype(bm_c)::value;
        const dim3 grid((unsigned int)(w.N / 128), (unsigned int)((M + BM - 1) / BM));
        if (out_act == Act::BF16) {
            hipLaunchKernelGGL((linear_ht4_wmma_large_kernel<BM, 32, true, uint16_t>), grid, dim3(256), 0, stream,
                               x_rot_f16, q_u32, w.sv, static_cast<uint16_t *>(y), M, w.N, w.K);
        } else {
            hipLaunchKernelGGL((linear_ht4_wmma_large_kernel<BM, 32, true, float>), grid, dim3(256), 0, stream,
                               x_rot_f16, q_u32, w.sv, static_cast<float *>(y), M, w.N, w.K);
        }
    };
    if (M <= 64) {
        launch_fused(std::integral_constant<int, 64>{});
    } else {
        launch_fused(std::integral_constant<int, 128>{});
    }
    FAF_HIP_CHECK_LAUNCH("linear_ht4_from_rot ", act_name(out_act), " M=", M, " N=", w.N, " K=", w.K);
}

bool linear_ht4_from_packed_rot(const uint16_t *x_packed_f16, const Ht4DeviceView &w, void *y, int64_t M,
                                Act out_act, hipStream_t stream, Ht4Scratch *sc) {
    check_ht4_view("linear_ht4_from_packed_rot", w);
    FAF_CHECK(out_act == Act::BF16 || out_act == Act::F32, "linear_ht4_from_packed_rot: unsupported out_act ",
                (int)out_act);
    ht4_check_aligned16("linear_ht4_from_packed_rot", "x_packed_f16", x_packed_f16);
    ht4_check_aligned16("linear_ht4_from_packed_rot", "y", y);
    const bool ok = (out_act == Act::BF16)
        ? try_launch_ht4_strip_expand_4x4<uint16_t, false, true, false>(
              x_packed_f16, w, static_cast<uint16_t *>(y), M, sc, stream, nullptr, 0.0f, /*skip_pack=*/true)
        : try_launch_ht4_strip_expand_4x4<float, false, true, false>(
              x_packed_f16, w, static_cast<float *>(y), M, sc, stream, nullptr, 0.0f, /*skip_pack=*/true);
    if (ok) {
        FAF_HIP_CHECK_LAUNCH("linear_ht4_from_packed_rot ", act_name(out_act), " M=", M, " N=", w.N, " K=", w.K);
    }
    return ok;
}

void linear_ht4(const void *x, const Ht4DeviceView &w, void *y, uint16_t *scratch_x_f16, float *scratch_y_f32,
                int64_t M, Act act, Act out_act, hipStream_t stream, Ht4Scratch *sc) {
    ht4_check_acts("linear_ht4", act, out_act);
    check_ht4_view("linear_ht4", w);
    if (M <= 0) return;
    ht4_check_aligned16("linear_ht4", "x", x);
    ht4_check_aligned16("linear_ht4", "y", y);
    const int64_t es_in = act == Act::BF16 ? 2 : 4, es_out = out_act == Act::BF16 ? 2 : 4;
    ht4_check_no_overlap("linear_ht4", "y", y, M * w.N * es_out, "x", x, M * w.K * es_in);

    fwht128_in_f16(x, w.su, scratch_x_f16, M, w.K, act, stream);
    linear_ht4_from_rot(scratch_x_f16, w, y, scratch_y_f32, M, out_act, stream, sc);
}

void linear_ht4(const void *x, const Ht4DeviceView &w, void *y, uint16_t *scratch_x_f16, float *scratch_y_f32,
                int64_t M, Act act, hipStream_t stream) {
    linear_ht4(x, w, y, scratch_x_f16, scratch_y_f32, M, act, act, stream);
}

void Ht4Scratch::ensure_x(int64_t n) {
    if (n <= x_cap && x_f16) return;
    if (x_f16) { (void)hipFree(x_f16); x_f16 = nullptr; x_cap = 0; }
    FAF_HIP_CHECK(hipMalloc(&x_f16, (size_t)n * 2), "Ht4Scratch: hipMalloc ", n, " uint16");
    x_cap = n;
}
void Ht4Scratch::ensure_y(int64_t n) {
    if (n <= y_cap && y_f32) return;
    if (y_f32) { (void)hipFree(y_f32); y_f32 = nullptr; y_cap = 0; }
    FAF_HIP_CHECK(hipMalloc(&y_f32, (size_t)n * 4), "Ht4Scratch: hipMalloc ", n, " float");
    y_cap = n;
}
void Ht4Scratch::ensure_prefill_ws(int64_t x_packed_elems, int64_t w_exp_elems) {
    if (x_packed_elems > 0 && (x_packed_elems > x_packed_cap || !x_packed_f16)) {
        if (x_packed_f16) { (void)hipFree(x_packed_f16); x_packed_f16 = nullptr; x_packed_cap = 0; }
        FAF_HIP_CHECK(hipMalloc(&x_packed_f16, (size_t)x_packed_elems * 2), "Ht4Scratch: hipMalloc x_packed_f16");
        x_packed_cap = x_packed_elems;
    }
    if (w_exp_elems > 0 && (w_exp_elems > w_exp_cap || !w_exp_f16)) {
        if (w_exp_f16) { (void)hipFree(w_exp_f16); w_exp_f16 = nullptr; w_exp_cap = 0; }
        FAF_HIP_CHECK(hipMalloc(&w_exp_f16, (size_t)w_exp_elems * 2), "Ht4Scratch: hipMalloc w_exp_f16");
        w_exp_cap = w_exp_elems;
    }
}
void Ht4Scratch::free_all() {
    if (x_f16) (void)hipFree(x_f16);
    if (y_f32) (void)hipFree(y_f32);
    if (x_packed_f16) (void)hipFree(x_packed_f16);
    if (w_exp_f16) (void)hipFree(w_exp_f16);
    x_f16 = nullptr, y_f32 = nullptr, x_packed_f16 = nullptr, w_exp_f16 = nullptr;
    x_cap = 0, y_cap = 0, x_packed_cap = 0, w_exp_cap = 0;
}

void linear_ht4_swiglu_from_rot(const uint16_t *x_rot_f16, const Ht4DeviceView &w_gate_up, void *h,
                                float *scratch_y_f32, int64_t M, Act out_act, hipStream_t stream,
                                const float *down_su, bool force_down_rot_f16) {
    check_ht4_view("linear_ht4_swiglu_from_rot", w_gate_up);
    FAF_CHECK(out_act == Act::BF16 || out_act == Act::F32, "linear_ht4_swiglu_from_rot: unsupported out_act ",
                (int)out_act);
    FAF_CHECK((w_gate_up.N % 256) == 0, "linear_ht4_swiglu_from_rot: N (", w_gate_up.N,
                ") must be a multiple of 256 so I = N/2 is a multiple of 128");
    const bool out_rot = force_down_rot_f16 || (down_su != nullptr);
    FAF_CHECK(!out_rot || out_act == Act::BF16,
                "linear_ht4_swiglu_from_rot: downstream FWHT F16 output requires BF16 out_act");
    if (M <= 0) return;

    const int64_t I = w_gate_up.N / 2;
    ht4_check_aligned16("linear_ht4_swiglu_from_rot", "x_rot_f16", x_rot_f16);
    ht4_check_aligned16("linear_ht4_swiglu_from_rot", "h", h);
    if (down_su != nullptr) ht4_check_aligned16("linear_ht4_swiglu_from_rot", "down_su", down_su);
    const int64_t es_out = out_act == Act::BF16 ? 2 : 4;
    ht4_check_no_overlap("linear_ht4_swiglu_from_rot", "h", h, M * I * es_out, "x_rot_f16", x_rot_f16,
                         M * w_gate_up.K * 2);

    if (M <= 16) {
        ht4_check_aligned16("linear_ht4_swiglu_from_rot", "scratch_y_f32", scratch_y_f32);
        ht4_check_no_overlap("linear_ht4_swiglu_from_rot", "scratch_y_f32", scratch_y_f32, M * w_gate_up.N * 4, "h", h,
                             M * I * es_out);
        const auto *q_u32 = reinterpret_cast<const uint32_t *>(w_gate_up.q);
        launch_raw_decode_rows<8, true>(x_rot_f16, q_u32, scratch_y_f32, M, w_gate_up.N, w_gate_up.K, stream);
        fwht128_out_swiglu(scratch_y_f32, w_gate_up.sv, h, M, I, out_act, stream, nullptr, 0, nullptr, down_su, false,
                           force_down_rot_f16);
        return;
    }

    const auto *q_u32 = reinterpret_cast<const uint32_t *>(w_gate_up.q);
    const dim3 grid((unsigned int)(I / 128), (unsigned int)((M + 63) / 64));
    if (out_act == Act::BF16) {
        if (out_rot) {
            hipLaunchKernelGGL((linear_ht4_wmma_swiglu_kernel<uint16_t, true>), grid, dim3(256), 0, stream, x_rot_f16,
                               q_u32, w_gate_up.sv, down_su, static_cast<uint16_t *>(h), M, I, w_gate_up.K);
        } else {
            hipLaunchKernelGGL((linear_ht4_wmma_swiglu_kernel<uint16_t, false>), grid, dim3(256), 0, stream,
                               x_rot_f16, q_u32, w_gate_up.sv, nullptr, static_cast<uint16_t *>(h), M, I,
                               w_gate_up.K);
        }
    } else {
        hipLaunchKernelGGL((linear_ht4_wmma_swiglu_kernel<float, false>), grid, dim3(256), 0, stream, x_rot_f16, q_u32,
                           w_gate_up.sv, nullptr, static_cast<float *>(h), M, I, w_gate_up.K);
    }
    FAF_HIP_CHECK_LAUNCH("linear_ht4_swiglu_from_rot ", act_name(out_act), out_rot ? " +rot_f16" : "", " M=", M,
                           " I=", I, " K=", w_gate_up.K);
}

void linear_ht4_swiglu(const void *x, const Ht4DeviceView &w_gate_up, void *h, uint16_t *scratch_x_f16,
                       float *scratch_y_f32, int64_t M, Act act, Act out_act, hipStream_t stream,
                       const float *down_su, bool force_down_rot_f16) {
    ht4_check_acts("linear_ht4_swiglu", act, out_act);
    check_ht4_view("linear_ht4_swiglu", w_gate_up);
    if (M <= 0) return;
    const int64_t I = w_gate_up.N / 2;
    ht4_check_aligned16("linear_ht4_swiglu", "x", x);
    ht4_check_aligned16("linear_ht4_swiglu", "h", h);
    const int64_t es_in = act == Act::BF16 ? 2 : 4, es_out = out_act == Act::BF16 ? 2 : 4;
    ht4_check_no_overlap("linear_ht4_swiglu", "h", h, M * I * es_out, "x", x, M * w_gate_up.K * es_in);

    fwht128_in_f16(x, w_gate_up.su, scratch_x_f16, M, w_gate_up.K, act, stream);
    linear_ht4_swiglu_from_rot(scratch_x_f16, w_gate_up, h, scratch_y_f32, M, out_act, stream, down_su,
                               force_down_rot_f16);
}

bool linear_ht4_clamped_relu2_rot_from_rot(const uint16_t *x_rot_f16, const Ht4DeviceView &w, const float *down_su,
                                           void *h_rot_f16, int64_t M, float clamp_scale, Act act, hipStream_t stream,
                                           Ht4Scratch *sc, bool pack_out) {
    check_ht4_view("linear_ht4_clamped_relu2_rot_from_rot", w);
    FAF_CHECK(act == Act::BF16 || act == Act::F32, "linear_ht4_clamped_relu2_rot_from_rot: unsupported act ",
                (int)act);
    FAF_CHECK(M > 16, "linear_ht4_clamped_relu2_rot_from_rot: requires M > 16, got ", M);
    ht4_check_aligned16("linear_ht4_clamped_relu2_rot_from_rot", "x_rot_f16", x_rot_f16);
    ht4_check_aligned16("linear_ht4_clamped_relu2_rot_from_rot", "h_rot_f16", h_rot_f16);
    if (down_su != nullptr) ht4_check_aligned16("linear_ht4_clamped_relu2_rot_from_rot", "down_su", down_su);
    ht4_check_no_overlap("linear_ht4_clamped_relu2_rot_from_rot", "h_rot_f16", h_rot_f16, M * w.N * 2, "x_rot_f16",
                         x_rot_f16, M * w.K * 2);

    if (pack_out && act == Act::BF16 &&
        try_launch_ht4_strip_expand_4x4<uint16_t, true, true, true>(x_rot_f16, w, static_cast<uint16_t *>(h_rot_f16),
                                                                    M, sc, stream, down_su, clamp_scale)) {
        FAF_HIP_CHECK_LAUNCH("linear_ht4_clamped_relu2_rot_from_rot half4x4 pack bf16 M=", M, " N=", w.N, " K=", w.K);
        return true;
    }
    if (pack_out && act == Act::F32 &&
        try_launch_ht4_strip_expand_4x4<uint16_t, true, false, true>(x_rot_f16, w, static_cast<uint16_t *>(h_rot_f16),
                                                                     M, sc, stream, down_su, clamp_scale)) {
        FAF_HIP_CHECK_LAUNCH("linear_ht4_clamped_relu2_rot_from_rot half4x4 pack f32 M=", M, " N=", w.N, " K=", w.K);
        return true;
    }
    if (act == Act::BF16 &&
        try_launch_ht4_strip_expand_4x4<uint16_t, true, true, false>(x_rot_f16, w, static_cast<uint16_t *>(h_rot_f16),
                                                                     M, sc, stream, down_su, clamp_scale)) {
        FAF_HIP_CHECK_LAUNCH("linear_ht4_clamped_relu2_rot_from_rot half4x4 bf16 M=", M, " N=", w.N, " K=", w.K);
        return false;
    }
    if (act == Act::F32 &&
        try_launch_ht4_strip_expand_4x4<uint16_t, true, false, false>(x_rot_f16, w, static_cast<uint16_t *>(h_rot_f16),
                                                                      M, sc, stream, down_su, clamp_scale)) {
        FAF_HIP_CHECK_LAUNCH("linear_ht4_clamped_relu2_rot_from_rot half4x4 f32 M=", M, " N=", w.N, " K=", w.K);
        return false;
    }

    const auto *q_u32 = reinterpret_cast<const uint32_t *>(w.q);
    auto launch = [&](auto bm_c) {
        constexpr int BM = decltype(bm_c)::value;
        const dim3 grid((unsigned int)(w.N / 128), (unsigned int)((M + BM - 1) / BM));
        if (act == Act::BF16) {
            hipLaunchKernelGGL((linear_ht4_wmma_large_kernel<BM, 32, true, uint16_t, true, true>), grid, dim3(256), 0,
                               stream, x_rot_f16, q_u32, w.sv, static_cast<uint16_t *>(h_rot_f16), M, w.N, w.K,
                               down_su, clamp_scale);
        } else {
            hipLaunchKernelGGL((linear_ht4_wmma_large_kernel<BM, 32, true, uint16_t, true, false>), grid, dim3(256), 0,
                               stream, x_rot_f16, q_u32, w.sv, static_cast<uint16_t *>(h_rot_f16), M, w.N, w.K,
                               down_su, clamp_scale);
        }
    };
    if (M <= 64) {
        launch(std::integral_constant<int, 64>{});
    } else {
        launch(std::integral_constant<int, 128>{});
    }
    FAF_HIP_CHECK_LAUNCH("linear_ht4_clamped_relu2_rot_from_rot M=", M, " N=", w.N, " K=", w.K);
    return false;
}

bool linear_ht4_clamped_relu2_rot_from_packed_rot(const uint16_t *x_packed_f16, const Ht4DeviceView &w,
                                                  const float *down_su, void *h_rot_f16, int64_t M, float clamp_scale,
                                                  Act act, hipStream_t stream, Ht4Scratch *sc, bool pack_out) {
    check_ht4_view("linear_ht4_clamped_relu2_rot_from_packed_rot", w);
    FAF_CHECK(act == Act::BF16, "linear_ht4_clamped_relu2_rot_from_packed_rot: BF16 only");
    ht4_check_aligned16("linear_ht4_clamped_relu2_rot_from_packed_rot", "x_packed_f16", x_packed_f16);
    ht4_check_aligned16("linear_ht4_clamped_relu2_rot_from_packed_rot", "h_rot_f16", h_rot_f16);
    if (pack_out) {
        const bool ok = try_launch_ht4_strip_expand_4x4<uint16_t, true, true, true>(
            x_packed_f16, w, static_cast<uint16_t *>(h_rot_f16), M, sc, stream, down_su, clamp_scale,
            /*skip_pack=*/true);
        FAF_CHECK(ok, "linear_ht4_clamped_relu2_rot_from_packed_rot: declined pack_out");
        FAF_HIP_CHECK_LAUNCH("linear_ht4_clamped_relu2_rot_from_packed_rot pack M=", M, " N=", w.N, " K=", w.K);
        return true;
    }
    const bool ok = try_launch_ht4_strip_expand_4x4<uint16_t, true, true, false>(
        x_packed_f16, w, static_cast<uint16_t *>(h_rot_f16), M, sc, stream, down_su, clamp_scale,
        /*skip_pack=*/true);
    FAF_CHECK(ok, "linear_ht4_clamped_relu2_rot_from_packed_rot: declined");
    FAF_HIP_CHECK_LAUNCH("linear_ht4_clamped_relu2_rot_from_packed_rot M=", M, " N=", w.N, " K=", w.K);
    return false;
}

}  // namespace faf::kernels
