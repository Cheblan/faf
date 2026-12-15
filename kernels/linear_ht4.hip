#include "kernels/linear_ht4.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/fwht.hpp"
#include "kernels/fwht_device.hpp"
#include "kernels/ht4_device.hpp"
#include "kernels/wmma.hpp"
#include "kernels/wmma_gemm.hpp"

#include <cstdint>
#include <type_traits>

namespace strix::kernels {

namespace {

// ============================================================================
// Path 1: Decode kernel (M <= 8)
// Software-pipelined weight tile prefetch across K tiles with split-K waves.
// ============================================================================

template <int MR, int KS, bool ExactM = false>
__global__ void __launch_bounds__(KS * 32, 4)
    linear_ht4_decode_kernel(const uint16_t *__restrict__ x_rot_f16, const uint32_t *__restrict__ q_u32,
                             float *__restrict__ y_rot, int64_t M, int64_t N, int64_t K) {
    const int64_t n_tile = (int64_t)blockIdx.x;
    const int64_t m0 = (int64_t)blockIdx.y * MR;
    const int wave_id = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int64_t k_tiles = K >> 4;
    const int64_t x_col_off = (lane >= 16) ? 8 : 0;

    float acc[MR];
#pragma unroll
    for (int m = 0; m < MR; ++m) acc[m] = 0.0f;

    const uint32_t *tile_row_base = q_u32 + n_tile * k_tiles * 32;
    const uint16_t *x_base[MR];
#pragma unroll
    for (int m = 0; m < MR; ++m) {
        if constexpr (ExactM) {
            x_base[m] = x_rot_f16 + (m0 + m) * K + x_col_off;
        } else {
            x_base[m] = (MR == 1 || (m0 + m < M)) ? (x_rot_f16 + (m0 + m) * K + x_col_off) : nullptr;
        }
    }

    auto step = [&](uint32_t w_cur, int64_t kt_cur) {
        uint4 xvs[MR];
#pragma unroll
        for (int m = 0; m < MR; ++m) {
            if constexpr (ExactM) {
                xvs[m] = *reinterpret_cast<const uint4 *>(x_base[m] + (kt_cur << 4));
            } else {
                if (x_base[m]) xvs[m] = *reinterpret_cast<const uint4 *>(x_base[m] + (kt_cur << 4));
            }
        }
        const uint32_t prev = __shfl(w_cur, (lane - 1) & 31, 32);
        uint32_t w01, w23, w45, w67;
        ht4_decode_u32_to_f16x2_4<true>(prev, w_cur, w01, w23, w45, w67);
#pragma unroll
        for (int m = 0; m < MR; ++m) {
            if constexpr (ExactM) {
                acc[m] = ht4_fdot2_u32(w01, xvs[m].x, acc[m]);
                acc[m] = ht4_fdot2_u32(w23, xvs[m].y, acc[m]);
                acc[m] = ht4_fdot2_u32(w45, xvs[m].z, acc[m]);
                acc[m] = ht4_fdot2_u32(w67, xvs[m].w, acc[m]);
            } else if (x_base[m]) {
                acc[m] = ht4_fdot2_u32(w01, xvs[m].x, acc[m]);
                acc[m] = ht4_fdot2_u32(w23, xvs[m].y, acc[m]);
                acc[m] = ht4_fdot2_u32(w45, xvs[m].z, acc[m]);
                acc[m] = ht4_fdot2_u32(w67, xvs[m].w, acc[m]);
            }
        }
    };

    int64_t kt = wave_id;
    if (kt < k_tiles) {
        uint32_t cur = tile_row_base[kt * 32 + lane];
        for (; kt + KS < k_tiles; kt += KS) {
            const uint32_t next_cur = tile_row_base[(kt + KS) * 32 + lane];
            step(cur, kt);
            cur = next_cur;
        }
        step(cur, kt);
    }

#pragma unroll
    for (int m = 0; m < MR; ++m) {
        acc[m] += __shfl_xor(acc[m], 16, 32);
    }

    if constexpr (KS == 1) {
        if (lane < 16) {
            const int64_t n = n_tile * 16 + lane;
#pragma unroll
            for (int m = 0; m < MR; ++m) {
                if constexpr (ExactM) {
                    y_rot[(m0 + m) * N + n] = acc[m];
                } else if (m0 + m < M) {
                    y_rot[(m0 + m) * N + n] = acc[m];
                }
            }
        }
    } else {
        __shared__ float lds[KS][MR][16];
        if (lane < 16) {
#pragma unroll
            for (int m = 0; m < MR; ++m) lds[wave_id][m][lane] = acc[m];
        }
        __syncthreads();
        if (wave_id == 0 && lane < 16) {
            const int64_t n = n_tile * 16 + lane;
#pragma unroll
            for (int m = 0; m < MR; ++m) {
                if constexpr (ExactM) {
                    float sum = 0.0f;
#pragma unroll
                    for (int w = 0; w < KS; ++w) sum += lds[w][m][lane];
                    y_rot[(m0 + m) * N + n] = sum;
                } else if (m0 + m < M) {
                    float sum = 0.0f;
#pragma unroll
                    for (int w = 0; w < KS; ++w) sum += lds[w][m][lane];
                    y_rot[(m0 + m) * N + n] = sum;
                }
            }
        }
    }
}

// ============================================================================
// Path 2: Small-M WMMA kernel (M = 9..16): BM=16, BN=32, BK=64, 8 waves = 2 N-cols x 4 K-split waves.
// ============================================================================

__global__ void __launch_bounds__(256, 4)
    linear_ht4_smallm_wmma_kernel(const uint16_t *__restrict__ x_rot_f16, const uint32_t *__restrict__ q_u32,
                                  float *__restrict__ y_rot, int64_t M, int64_t N, int64_t K) {
    constexpr int BM = 16;
    constexpr int BN = 32;
    constexpr int BK = 64;
    constexpr int kLd = BK + 8;  // 72
    constexpr int KS = 4;

    __shared__ union {
        __attribute__((aligned(16))) uint16_t xs[BM * kLd];
        float red[KS][2][16][16];  // [ks][col_tile 0..1][m 0..15][n 0..15] = 8192 B
    } smem;

    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int w_col = wave & 1;   // 0..1 (16 cols each)
    const int w_ks = wave >> 1;   // 0..3 (16 K each)

    const int64_t bn_base = (int64_t)blockIdx.x * BN;
    const int64_t n_tile = (bn_base >> 4) + w_col;
    const int64_t k_tiles = K >> 4;

    wmma_f32x8 acc = wmma_f32x8{0, 0, 0, 0, 0, 0, 0, 0};

    constexpr int kXVecs = BM * (BK / 8);  // 128 vecs, 256 threads
    uint4 x_pf{0, 0, 0, 0};
    if (tid < kXVecs) {
        const int r = tid >> 3;
        const int c8 = (tid & 7) << 3;
        if (r < M) x_pf = *reinterpret_cast<const uint4 *>(x_rot_f16 + (int64_t)r * K + c8);
    }
    const uint32_t *q_base = q_u32 + n_tile * k_tiles * 32;
    uint32_t cur = q_base[w_ks * 32 + lane];

    for (int64_t k0 = 0; k0 < K; k0 += BK) {
        if (tid < kXVecs) {
            const int r = tid >> 3;
            const int c8 = (tid & 7) << 3;
            *reinterpret_cast<uint4 *>(smem.xs + r * kLd + c8) = x_pf;
        }
        lds_barrier();

        const int64_t kt_next = (k0 + BK < K) ? ((k0 + BK) >> 4) + w_ks : -1;
        uint32_t cur_next = 0u;
        if (kt_next >= 0) {
            cur_next = q_base[kt_next * 32 + lane];
            if (tid < kXVecs) {
                const int r = tid >> 3;
                const int c8 = (tid & 7) << 3;
                x_pf = (r < M) ? *reinterpret_cast<const uint4 *>(x_rot_f16 + (int64_t)r * K + k0 + BK + c8)
                               : make_uint4(0, 0, 0, 0);
            }
        }

        const wmma_f16x16 a = wmma_load_rows_a16_f16(smem.xs + w_ks * 16, kLd);

        const uint32_t prev = __shfl(cur, (lane - 1) & 31, 32);
        uint32_t p01, p23, p45, p67;
        ht4_decode_u32_to_f16x2_4<false>(prev, cur, p01, p23, p45, p67);

        const uint32_t q01 = __shfl_xor(p01, 16, 32);
        const uint32_t q23 = __shfl_xor(p23, 16, 32);
        const uint32_t q45 = __shfl_xor(p45, 16, 32);
        const uint32_t q67 = __shfl_xor(p67, 16, 32);

        const bool lo_half = (lane < 16);
        const wmma_u32x8 bv = {
            lo_half ? p01 : q01, lo_half ? p23 : q23, lo_half ? p45 : q45, lo_half ? p67 : q67,
            lo_half ? q01 : p01, lo_half ? q23 : p23, lo_half ? q45 : p45, lo_half ? q67 : p67,
        };
        const wmma_f16x16 b = __builtin_bit_cast(wmma_f16x16, bv);
        acc = wmma_f16(a, b, acc);

        cur = cur_next;
        lds_barrier();
    }

    const int col = lane & 15;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const int r = wmma_c_row(v);
        smem.red[w_ks][w_col][r][col] = acc[v];
    }
    lds_barrier();

    for (int idx = tid; idx < (int)M * BN; idx += 256) {
        const int r = idx >> 5;
        const int c = idx & 31;
        const int ct = c >> 4;
        const int cl = c & 15;
        float sum = smem.red[0][ct][r][cl] + smem.red[1][ct][r][cl] + smem.red[2][ct][r][cl] + smem.red[3][ct][r][cl];
        y_rot[(int64_t)r * N + bn_base + c] = sum;
    }
}

// ============================================================================
// Path 3: Large-M WMMA kernel (BM=64 or 128, BN=128, BK=32).
// ============================================================================

template <int BM, int BK, bool FusedOut, typename OutT = float>
__global__ void __launch_bounds__(256, 1)
    linear_ht4_wmma_large_kernel(const uint16_t *__restrict__ x_rot_f16, const uint32_t *__restrict__ q_u32,
                                 const float *__restrict__ sv, OutT *__restrict__ y_out, int64_t M, int64_t N,
                                 int64_t K) {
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
    const int wave = tid >> 5;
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
    const uint32_t *w_tile_row = q_u32 + my_n_tile * k_tiles * 32;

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
    for (int ks = 0; ks < kKTilesPerStep; ++ks) q_cur[ks] = w_tile_row[ks * 32 + lane];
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
            ht4_decode_u32_to_f16x2_4<false>(prev, cur, a0, a1, a2, a3);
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
            const int64_t kt = (k0 + BK) >> 4;
#pragma unroll
            for (int ks = 0; ks < kKTilesPerStep; ++ks) q_cur[ks] = w_tile_row[(kt + ks) * 32 + lane];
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
            if (cm + 1 < kStrips) lds_barrier();
        }
    }
}

__global__ void ht4_dump_codebook_kernel(uint16_t *out) {
    const uint32_t idx = (uint32_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 65536u) out[idx] = ht4_codebook_f16_bits_u16(idx);
}

template <int MR, bool ExactM = false>
void launch_decode_mr(const uint16_t *x_rot_f16, const uint32_t *q_u32, float *y_rot, int64_t M, int64_t N,
                      int64_t K, hipStream_t stream) {
    constexpr int kKS = 8;
    const dim3 grid((unsigned int)(N / 16), (unsigned int)((M + MR - 1) / MR));
    hipLaunchKernelGGL((linear_ht4_decode_kernel<MR, kKS, ExactM>), grid, dim3(kKS * 32), 0, stream, x_rot_f16, q_u32,
                       y_rot, M, N, K);
    STRIX_HIP_CHECK_LAUNCH("linear_ht4_decode M=", M, " N=", N, " K=", K);
}

void check_ht4_view(const char *fn, const Ht4DeviceView &w) {
    STRIX_CHECK(w.N > 0 && (w.N % 128) == 0, fn, ": N (", w.N, ") must be a positive multiple of 128");
    STRIX_CHECK(w.K > 0 && (w.K % 128) == 0, fn, ": K (", w.K, ") must be a positive multiple of 128");
    ht4_check_aligned16(fn, "w.q", w.q);
    if (w.su != nullptr) ht4_check_aligned16(fn, "w.su", w.su);
    if (w.sv != nullptr) ht4_check_aligned16(fn, "w.sv", w.sv);
}

}  // namespace

void ht4_dump_codebook_f16(uint16_t *out65536, hipStream_t stream) {
    STRIX_CHECK(out65536 != nullptr, "ht4_dump_codebook_f16: null out65536");
    hipLaunchKernelGGL(ht4_dump_codebook_kernel, dim3(256), dim3(256), 0, stream, out65536);
    STRIX_HIP_CHECK_LAUNCH("ht4_dump_codebook_f16");
}

void linear_ht4_raw_decode(const uint16_t *x_rot_f16, const Ht4DeviceView &w, float *y_rot, int64_t M,
                           hipStream_t stream) {
    check_ht4_view("linear_ht4_raw_decode", w);
    if (M <= 0) return;
    ht4_check_aligned16("linear_ht4_raw_decode", "x_rot_f16", x_rot_f16);
    ht4_check_aligned16("linear_ht4_raw_decode", "y_rot", y_rot);
    ht4_check_no_overlap("linear_ht4_raw_decode", "y_rot", y_rot, M * w.N * 4, "x_rot_f16", x_rot_f16, M * w.K * 2);

    const auto *q_u32 = reinterpret_cast<const uint32_t *>(w.q);
    for (int64_t m0 = 0; m0 < M;) {
        const int64_t rem = M - m0;
        const uint16_t *xp = x_rot_f16 + m0 * w.K;
        float *yp = y_rot + m0 * w.N;
        if (rem == 1) { launch_decode_mr<1, true>(xp, q_u32, yp, 1, w.N, w.K, stream); m0 += 1; }
        else if (rem == 2) { launch_decode_mr<2, true>(xp, q_u32, yp, 2, w.N, w.K, stream); m0 += 2; }
        else if (rem == 3) { launch_decode_mr<3, true>(xp, q_u32, yp, 3, w.N, w.K, stream); m0 += 3; }
        else if (rem == 4) { launch_decode_mr<4, true>(xp, q_u32, yp, 4, w.N, w.K, stream); m0 += 4; }
        else if (rem == 5) { launch_decode_mr<5, true>(xp, q_u32, yp, 5, w.N, w.K, stream); m0 += 5; }
        else if (rem == 6) { launch_decode_mr<6, true>(xp, q_u32, yp, 6, w.N, w.K, stream); m0 += 6; }
        else if (rem == 7) { launch_decode_mr<7, true>(xp, q_u32, yp, 7, w.N, w.K, stream); m0 += 7; }
        else { launch_decode_mr<8, true>(xp, q_u32, yp, 8, w.N, w.K, stream); m0 += 8; }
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
        hipLaunchKernelGGL(linear_ht4_smallm_wmma_kernel, grid, dim3(256), 0, stream, x_rot_f16, q_u32, y_rot, M,
                           w.N, w.K);
    } else if (M <= 64) {
        const dim3 grid((unsigned int)(w.N / 128), (unsigned int)((M + 63) / 64));
        hipLaunchKernelGGL((linear_ht4_wmma_large_kernel<64, 32, false, float>), grid, dim3(256), 0, stream,
                           x_rot_f16, q_u32, nullptr, y_rot, M, w.N, w.K);
    } else {
        const dim3 grid((unsigned int)(w.N / 128), (unsigned int)((M + 127) / 128));
        hipLaunchKernelGGL((linear_ht4_wmma_large_kernel<128, 32, false, float>), grid, dim3(256), 0, stream,
                           x_rot_f16, q_u32, nullptr, y_rot, M, w.N, w.K);
    }
    STRIX_HIP_CHECK_LAUNCH("linear_ht4_raw_wmma M=", M, " N=", w.N, " K=", w.K);
}

void linear_ht4_raw(const uint16_t *x_rot_f16, const Ht4DeviceView &w, float *y_rot, int64_t M, hipStream_t stream) {
    if (M <= 16) {
        linear_ht4_raw_decode(x_rot_f16, w, y_rot, M, stream);
    } else {
        linear_ht4_raw_wmma(x_rot_f16, w, y_rot, M, stream);
    }
}

void linear_ht4_from_rot(const uint16_t *x_rot_f16, const Ht4DeviceView &w, void *y, float *scratch_y_f32, int64_t M,
                         Act out_act, hipStream_t stream) {
    check_ht4_view("linear_ht4_from_rot", w);
    STRIX_CHECK(out_act == Act::BF16 || out_act == Act::F32, "linear_ht4_from_rot: unsupported out_act ",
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
    STRIX_HIP_CHECK_LAUNCH("linear_ht4_from_rot ", act_name(out_act), " M=", M, " N=", w.N, " K=", w.K);
}

void linear_ht4(const void *x, const Ht4DeviceView &w, void *y, uint16_t *scratch_x_f16, float *scratch_y_f32,
                int64_t M, Act act, Act out_act, hipStream_t stream) {
    ht4_check_acts("linear_ht4", act, out_act);
    check_ht4_view("linear_ht4", w);
    if (M <= 0) return;
    ht4_check_aligned16("linear_ht4", "x", x);
    ht4_check_aligned16("linear_ht4", "y", y);
    const int64_t es_in = act == Act::BF16 ? 2 : 4, es_out = out_act == Act::BF16 ? 2 : 4;
    ht4_check_no_overlap("linear_ht4", "y", y, M * w.N * es_out, "x", x, M * w.K * es_in);

    fwht128_in_f16(x, w.su, scratch_x_f16, M, w.K, act, stream);
    linear_ht4_from_rot(scratch_x_f16, w, y, scratch_y_f32, M, out_act, stream);
}

void linear_ht4(const void *x, const Ht4DeviceView &w, void *y, uint16_t *scratch_x_f16, float *scratch_y_f32,
                int64_t M, Act act, hipStream_t stream) {
    linear_ht4(x, w, y, scratch_x_f16, scratch_y_f32, M, act, act, stream);
}

void Ht4Scratch::ensure_x(int64_t n) {
    if (n <= x_cap) return;
    free_all();  // the y plane is sized per call too; freeing both keeps the caps honest
    STRIX_HIP_CHECK(hipMalloc(&x_f16, (size_t)n * 2), "Ht4Scratch: hipMalloc ", n, " uint16");
    x_cap = n;
}
void Ht4Scratch::ensure_y(int64_t n) {
    if (n <= y_cap && y_f32) return;
    if (y_f32) { (void)hipFree(y_f32); y_f32 = nullptr; y_cap = 0; }
    STRIX_HIP_CHECK(hipMalloc(&y_f32, (size_t)n * 4), "Ht4Scratch: hipMalloc ", n, " float");
    y_cap = n;
}
void Ht4Scratch::free_all() {
    if (x_f16) (void)hipFree(x_f16);
    if (y_f32) (void)hipFree(y_f32);
    x_f16 = nullptr, y_f32 = nullptr, x_cap = 0, y_cap = 0;
}

}  // namespace strix::kernels
