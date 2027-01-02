#include "kernels/rabitq_head.hpp"

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/linear_q_common.hpp"
#include "kernels/logits_lora_math.hpp"
#include "kernels/math_utils.hpp"
#include "kernels/types.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace faf::kernels {

namespace {

constexpr int kBlock = 256;
constexpr int kWave = 32;
constexpr int kRotBlock = 512;
constexpr int kSubLoBlock = 64;
constexpr int kRotRounds = 3;
constexpr uint64_t kSubLoSeedXor = 0x51A74F29D3B16E07ull;
constexpr int kSeedShards = 64;
constexpr int kSeedPerShard = 2;  // up to 128 seed rows per token -> tight exact top-1 / top-20 lower bound
constexpr int kSeedMaxRows = kSeedShards * kSeedPerShard;

constexpr size_t align_up(size_t n, size_t align = 256) { return (n + align - 1) & ~(align - 1); }

__host__ __device__ __forceinline__ uint32_t order_key_hd(float v) {
    uint32_t u;
#if defined(__HIP_DEVICE_COMPILE__)
    u = __float_as_uint(v);
#else
    __builtin_memcpy(&u, &v, sizeof(u));
#endif
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__host__ __device__ __forceinline__ float decode_order_key_hd(uint32_t k) {
    const uint32_t u = (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k;
#if defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(u);
#else
    float f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

__host__ __device__ __forceinline__ uint32_t splitmix32(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return static_cast<uint32_t>(x ^ (x >> 31));
}

// Uniform [0, 1) stateless draw depending ONLY on (seed, k) — never on slot index t.
__device__ __forceinline__ float uniform01_k(uint64_t seed, int64_t k) {
    const uint32_t h =
        splitmix32(seed ^ 0xA5A5A5A55A5A5A5Aull ^ (static_cast<uint64_t>(k) * 0xD2B74407B1CE6E93ull));
    return static_cast<float>(h >> 8) * (1.0f / 16777216.0f);
}

// Bijective inter-block permutation across nb = K / 512 blocks.
__host__ __device__ __forceinline__ int rot_perm_dst(int b, int i, int nb) {
    const int nb_dst = (b + (i & 31)) % nb;
    return nb_dst * kRotBlock + i;
}

__host__ __device__ __forceinline__ int rot64_perm_dst(int b, int i, int nb) {
    const int nb_dst = (b + (i & 31)) % nb;
    return nb_dst * kSubLoBlock + i;
}

static void rabitq_rotate64_host(float *v, int64_t R_lo, const float *signs) {
    const int nb = static_cast<int>(R_lo / kSubLoBlock);
    constexpr float kInvSqrt64 = 0.125f;
    std::vector<float> tmp(static_cast<size_t>(R_lo));
    for (int r = 0; r < kRotRounds; ++r) {
        const float *rs = signs + static_cast<int64_t>(r) * R_lo;
        for (int64_t k = 0; k < R_lo; ++k) v[k] *= rs[k];
        for (int b = 0; b < nb; ++b) {
            float *blk = v + b * kSubLoBlock;
            for (int step = 1; step < kSubLoBlock; step <<= 1) {
                for (int g = 0; g < kSubLoBlock; g += step * 2) {
                    for (int i = 0; i < step; ++i) {
                        const float a = blk[g + i];
                        const float c = blk[g + i + step];
                        blk[g + i] = a + c;
                        blk[g + i + step] = a - c;
                    }
                }
            }
            for (int i = 0; i < kSubLoBlock; ++i) {
                tmp[static_cast<size_t>(rot64_perm_dst(b, i, nb))] = blk[i] * kInvSqrt64;
            }
        }
        std::memcpy(v, tmp.data(), static_cast<size_t>(R_lo) * sizeof(float));
    }
}

__device__ __forceinline__ uint32_t and_popc_add(uint32_t bits, uint32_t plane, uint32_t acc) {
#if defined(__gfx1151__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__)
    uint32_t tmp;
    asm("v_and_b32 %0, %2, %3\n\tv_bcnt_u32_b32 %1, %0, %1"
        : "=&v"(tmp), "+v"(acc)
        : "v"(bits), "v"(plane));
    return acc;
#else
    return acc + static_cast<uint32_t>(__popc(bits & plane));
#endif
}

__device__ __forceinline__ uint32_t q8_code_pair(const uint32_t (&words)[4], int p) {
    const uint32_t w = words[p / 2], sh = 16 * (p % 2);
    return pack_bf16_pair_exact((float)((w >> sh) & 0xFFu), (float)((w >> (sh + 8)) & 0xFFu));
}

// Exact Q8 partial dot product of one row for split-K slice ks in [0..KS)
// (bit-identical to linear_q_dense_kernel<8> and stage3_q8_exact_kernel<KS>).
template <int KS>
__device__ __forceinline__ float q8_row_dot_ks_wave(const uint16_t *__restrict__ x_row, const Q8DeviceView &w,
                                                    int32_t row_id, int ks, int lane) {
    constexpr int kChunk = 16;
    const int64_t n_grp = w.K / w.G;
    const int64_t stride = static_cast<int64_t>(KS) * kWave * kChunk;
    const uint8_t *w_row = w.q + static_cast<int64_t>(row_id) * w.K;
    const uint16_t *s_row = w.scale + static_cast<int64_t>(row_id) * n_grp;
    const uint16_t *m_row = w.minv + static_cast<int64_t>(row_id) * n_grp;
    float acc = 0.0f;
    for (int64_t k = (static_cast<int64_t>(ks) * kWave + lane) * kChunk; k < w.K; k += stride) {
        const uint4 lo = reinterpret_cast<const uint4 *>(w_row)[k / kChunk];
        const int64_t grp = k / w.G;
        const float s = bf16_bits_to_f32(s_row[grp]);
        const float mn = bf16_bits_to_f32(m_row[grp]);
        const uint32_t w0[4] = {lo.x, lo.y, lo.z, lo.w};
        uint32_t cp[8];
#pragma unroll
        for (int p = 0; p < 8; ++p) cp[p] = q8_code_pair(w0, p);
        const uint4 *xp = reinterpret_cast<const uint4 *>(x_row + k);
        const uint4 u0 = xp[0], u1 = xp[1];
        const uint32_t xw[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
        float dot = 0.f, xsum = 0.f;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            dot = dot2(xw[p], cp[p], dot);
            xsum = dot2(xw[p], kOnePair, xsum);
        }
        acc = fmaf(s, dot, fmaf(mn, xsum, acc));
    }
    for (int off = kWave / 2; off > 0; off >>= 1) acc += __shfl_xor(acc, off);
    return acc;
}

// Revert DLC bypass (measured -0.07..-0.24 tok/s vs normal coalesced loads on gfx1151).
__device__ __forceinline__ uint4 rq_load_u4_dlc(const uint4 *__restrict__ base, uint32_t idx) {
    return base[idx];
}

using ConstU32Ptr = const __attribute__((address_space(4))) uint32_t *;

// Signed 5-bit k = 2*h + l (k in [-15, 15], l in {0, 1}, h in [-8, 7]) Stage-0 dot product using RDNA 3.5
// v_dot8_i32_iu4 + unbreakable v_and_b32_e32/v_bcnt_u32_b32 inline asm, with wave-uniform SGPR loads (AS4).
// Returns sum_{j: b_j == 1} k_j = 2 * high + low for one uint4 (128 dims = 4 words).
template <int MR>
__device__ __forceinline__ void accum_k5_uint4_dot_mr(uint4 bits, ConstU32Ptr planes_c, int64_t plane_stride,
                                                      int n_words, int word_base, int t0, int n_active_t,
                                                      int32_t (&high_acc)[MR], uint32_t (&low_acc)[MR]) {
    const uint32_t bw[4] = {bits.x, bits.y, bits.z, bits.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t b = bw[w];
        const int wi = word_base + w;
        // 1. Low bit (l in {0,1}): unbreakable v_and_b32_e32 + v_bcnt_u32_b32 so LLVM keeps VGPR pressure minimal.
#pragma unroll
        for (int r = 0; r < MR; ++r) {
            if (t0 + r < n_active_t) {
                const uint32_t plane_l = planes_c[static_cast<int64_t>(t0 + r) * plane_stride + wi];
#if defined(__gfx1151__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__)
                uint32_t tmp;
                asm("v_and_b32_e32 %1, %2, %3\n\t"
                    "v_bcnt_u32_b32 %0, %1, %0"
                    : "+v"(low_acc[r]), "=&v"(tmp)
                    : "s"(plane_l), "v"(b));
#else
                low_acc[r] += static_cast<uint32_t>(__popc(b & plane_l));
#endif
            }
        }
        // 2. High 4-bit signed h in [-8, 7]: extract ones[g] ONCE and reuse across all MR tokens!
        uint32_t bg = b;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t ones = bg & 0x11111111u;
            bg >>= 1;
            const int h_off = (1 + g) * n_words + wi;
#pragma unroll
            for (int r = 0; r < MR; ++r) {
                if (t0 + r < n_active_t) {
                    const uint32_t hw = planes_c[static_cast<int64_t>(t0 + r) * plane_stride + h_off];
#if defined(__gfx1151__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__)
                    asm("v_dot8_i32_iu4 %0, %1, %2, %0 neg_lo:[0,1,0]"
                        : "+v"(high_acc[r])
                        : "v"(ones), "s"(hw));
#else
                    for (int j = 0; j < 8; ++j) {
                        const int32_t u1 = static_cast<int32_t>((ones >> (j * 4)) & 1u);
                        int32_t hs = static_cast<int32_t>((hw >> (j * 4)) & 0xFu);
                        if (hs & 8) hs -= 16;
                        high_acc[r] += u1 * hs;
                    }
#endif
                }
            }
        }
    }
}

__device__ __forceinline__ int32_t dot_k5_word(uint32_t b, const uint32_t *__restrict__ planes_base, int n_words,
                                               int wi) {
    uint32_t low = static_cast<uint32_t>(__popc(b & planes_base[wi]));
    int32_t high = 0;
    uint32_t bg = b;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t ones = bg & 0x11111111u;
        bg >>= 1;
        const uint32_t hw = planes_base[(1 + g) * n_words + wi];
#if defined(__gfx1151__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__)
        asm("v_dot8_i32_iu4 %0, %1, %2, %0 neg_lo:[0,1,0]" : "+v"(high) : "v"(ones), "v"(hw));
#else
        for (int j = 0; j < 8; ++j) {
            const int32_t u1 = static_cast<int32_t>((ones >> (j * 4)) & 1u);
            int32_t hs = static_cast<int32_t>((hw >> (j * 4)) & 0xFu);
            if (hs & 8) hs -= 16;
            high += u1 * hs;
        }
#endif
    }
    return 2 * high + static_cast<int32_t>(low);
}

// Compute exact Split-RaBitQ dot product of one row's uint4 word (128 bits = 4 x uint32) against XBITS bit-planes.
// Chains 4x (v_and_b32 + v_bcnt_u32_b32) per bit-plane and shifts once per plane per uint4 word.
// Uses only 1 temp VGPR so multi-row kernels (MR=4, 8) keep maximum occupancy and 0 spills on gfx1151.
template <int XBITS>
__device__ __forceinline__ uint32_t accum_prefix_uint4_dot(uint4 bits, const uint32_t *__restrict__ planes_base,
                                                           int n_words, int word_base) {
    const uint32_t bw[4] = {bits.x, bits.y, bits.z, bits.w};
    uint32_t dot = 0u;
#pragma unroll
    for (int j = 0; j < XBITS; ++j) {
        const uint32_t *pj = planes_base + j * n_words + word_base;
        uint32_t c = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            c = and_popc_add(bw[i], pj[i], c);
        }
        dot += c << j;
    }
    return dot;
}

template <int XBITS>
__device__ __forceinline__ uint32_t dot_1bit_word(uint32_t w, const uint32_t *__restrict__ planes_base, int n_words,
                                                  int wi) {
    uint32_t acc = 0u;
#pragma unroll
    for (int j = 0; j < XBITS; ++j) {
        const uint32_t pj = planes_base[j * n_words + wi];
        acc += and_popc_add(w, pj, 0u) << j;
    }
    return acc;
}

template <int XBITS>
__device__ __forceinline__ void dot_1bit_pair(uint32_t w0, uint32_t w1, const uint32_t *__restrict__ planes_base,
                                              int n_words, int wi, int32_t &acc0, int32_t &acc1) {
    uint32_t a0 = 0u, a1 = 0u;
#pragma unroll
    for (int j = 0; j < XBITS; ++j) {
        const uint32_t pj = planes_base[j * n_words + wi];
        a0 += and_popc_add(w0, pj, 0u) << j;
        a1 += and_popc_add(w1, pj, 0u) << j;
    }
    acc0 += static_cast<int32_t>(a0);
    acc1 += static_cast<int32_t>(a1);
}

// Shared per-token constants computed by prepare_inputs_kernel.
struct alignas(16) TokenPrep {
    float x_min;
    float delta;
    float xm;
    float q_prefix_sum;
    float q_full_sum;
    float a_rot;        // z^2 * ||x_perp_c||^2 / (K - 1)
    float b_prefix;     // z^2 * P * delta^2 / 4
    float b_full;       // z^2 * K * delta^2 / 4
    float slack_scale;  // conservative FP32 rounding slack factor
    float margin;       // <= 0
    float z_norm;       // ||E_hi x||_2 (0 when sub_hi == 0)
    float a_rot_lo;     // z^2 * ||E_lo x||_2^2 / max(1, sub_lo - 1) (0 when sub_lo == 0)
    float z_lo_sum;     // sum(Q_lo (E_lo x)) for mid-rise u - 7.5 offset
    uint32_t is_nan;
};

struct Surv0Entry {
    int32_t row_id;
    int32_t dot0;
    float ub0;
    float y_base;      // y_sub + alpha * xm (eliminates meta0 load in Stage 1/2!)
    float sub_err;     // ||c_hi - c_hi_hat||_2 * ||z_hi||_2
    float sub_lo_var;  // a_rot_lo * e_lo^2 (added in quadrature with w_perp variance)
};

struct Surv1Entry {
    int32_t row_id;
    int32_t dot1;
    float y_base;
    float sub_err;
    float sub_lo_var;
};

struct SeedEntry {
    float est;
    int32_t row_id;
};

// Project x_bf16 [T, K] onto orthonormal basis E [sub_R, K] -> z_out [T, sub_R] (vectorized uint4 + dot2).
// Writes NAN to z_out on any non-finite x/E element (eliminates hipMemsetAsync(row_nan)).
__global__ void __launch_bounds__(kBlock)
    subspace_project_z_kernel(const uint16_t *__restrict__ x_bf16, const uint16_t *__restrict__ E_bf16,
                              int64_t K, int64_t sub_R, float *__restrict__ z_out) {
    const int t = blockIdx.y;
    const int lane = threadIdx.x % kWave;
    const int wave = threadIdx.x / kWave;
    const int r = static_cast<int>(blockIdx.x) * 8 + wave;
    if (r >= sub_R) return;
    const uint4 *xp = reinterpret_cast<const uint4 *>(x_bf16 + static_cast<int64_t>(t) * K);
    const uint4 *er = reinterpret_cast<const uint4 *>(E_bf16 + static_cast<int64_t>(r) * K);
    const int64_t n_u4 = K / 8;
    float acc = 0.0f;
    uint32_t bad = 0u;
    for (int64_t i = lane; i < n_u4; i += kWave) {
        const uint4 xv = xp[i];
        const uint4 ev = er[i];
        const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
        const uint32_t ew[4] = {ev.x, ev.y, ev.z, ev.w};
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (!isfinite(bf16_bits_to_f32(xw[p] & 0xFFFFu)) || !isfinite(bf16_bits_to_f32(xw[p] >> 16)) ||
                !isfinite(bf16_bits_to_f32(ew[p] & 0xFFFFu)) || !isfinite(bf16_bits_to_f32(ew[p] >> 16))) {
                bad = 1u;
            }
            acc = dot2(xw[p], ew[p], acc);
        }
    }
    for (int off = kWave / 2; off > 0; off >>= 1) acc += __shfl_xor(acc, off);
    bad = __any(bad != 0u) ? 1u : 0u;
    if (lane == 0) {
        z_out[static_cast<int64_t>(t) * sub_R + r] = (bad || !isfinite(acc)) ? NAN : acc;
    }
}

// Rotate z_lo = z[sub_hi..sub_R) via 3-round orthogonal FWHT-64, and compute ||z_lo||^2, sum(z_lo_rot).
__global__ void __launch_bounds__(kBlock)
    subspace_lo_rot_kernel(const float *__restrict__ z_in, const float *__restrict__ lo_signs, int64_t sub_R,
                           int64_t sub_hi, int64_t sub_lo, float *__restrict__ z_lo_rot_out,
                           float *__restrict__ z_lo_norm2_out, float *__restrict__ z_lo_sum_out) {
    extern __shared__ float smem[];
    float *buf0 = smem;
    float *buf1 = smem + sub_lo;
    __shared__ float w_sum[8];
    const int t = blockIdx.x;
    const int lane = threadIdx.x % kWave;
    const int wave = threadIdx.x / kWave;
    const float *zt = z_in + static_cast<int64_t>(t) * sub_R;

    // Load z_lo & apply 3-round exact orthogonal FWHT-64 + inter-block perm.
    for (int64_t i = threadIdx.x; i < sub_lo; i += kBlock) buf0[i] = zt[sub_hi + i];
    __syncthreads();
    const int nb = static_cast<int>(sub_lo / kSubLoBlock);
    constexpr float kInvSqrt64 = 0.125f;
    float *src = buf0;
    float *dst = buf1;
    for (int r = 0; r < kRotRounds; ++r) {
        const float *rs = lo_signs + static_cast<int64_t>(r) * sub_lo;
        for (int64_t k = threadIdx.x; k < sub_lo; k += kBlock) src[k] *= rs[k];
        __syncthreads();
        for (int b = 0; b < nb; ++b) {
            float *blk = src + b * kSubLoBlock;
            for (int step = 1; step < kSubLoBlock; step <<= 1) {
                if (threadIdx.x < 32) {
                    const int pair = threadIdx.x;
                    const int group = pair / step;
                    const int pos = pair % step;
                    const int idx0 = group * (step * 2) + pos;
                    const int idx1 = idx0 + step;
                    const float a = blk[idx0];
                    const float c = blk[idx1];
                    blk[idx0] = a + c;
                    blk[idx1] = a - c;
                }
                __syncthreads();
            }
            if (threadIdx.x < kSubLoBlock) {
                dst[rot64_perm_dst(b, threadIdx.x, nb)] = blk[threadIdx.x] * kInvSqrt64;
            }
        }
        __syncthreads();
        float *tmp = src;
        src = dst;
        dst = tmp;
    }

    float l_sum = 0.0f, l_n2 = 0.0f;
    float *out_t = z_lo_rot_out + static_cast<int64_t>(t) * sub_lo;
    for (int64_t i = threadIdx.x; i < sub_lo; i += kBlock) {
        const float v = src[i];
        out_t[i] = v;
        l_sum += v;
        l_n2 = fmaf(v, v, l_n2);
    }
    for (int off = kWave / 2; off > 0; off >>= 1) {
        l_sum += __shfl_xor(l_sum, off);
        l_n2 += __shfl_xor(l_n2, off);
    }
    if (lane == 0) w_sum[wave] = l_sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int w = 0; w < 8; ++w) s += w_sum[w];
        z_lo_sum_out[t] = s;
    }
    __syncthreads();
    if (lane == 0) w_sum[wave] = l_n2;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int w = 0; w < 8; ++w) s += w_sum[w];
        z_lo_norm2_out[t] = s;
    }
}

// Compute coalesced int8 (sub_hi, uint4 = 16 int8s/load) + rot-Q4 (sub_lo) subspace dot products for MR tokens.
template <int MR>
__device__ __forceinline__ void sub_dot_row_mr(const uint4 *__restrict__ sub_q8,
                                               const uint4 *__restrict__ sub_q4, int64_t blk, int lr,
                                               int64_t sub_R, int64_t sub_hi, int64_t sub_lo, float scale_hi,
                                               float f_lo, const float *__restrict__ sub_z_base,
                                               const float *__restrict__ sub_lo_rot_base,
                                               const float *__restrict__ sub_lo_sum_base, int t0, int n_active_t,
                                               float (&y_out)[MR]) {
#pragma unroll
    for (int r = 0; r < MR; ++r) y_out[r] = 0.0f;
    if (sub_hi > 0) {
        const int n_ch16 = static_cast<int>(sub_hi / 16);
        const int64_t row_base = blk * n_ch16 * kBlock + lr;
        for (int ch = 0; ch < n_ch16; ++ch) {
            const uint4 pv = rq_load_u4_dlc(sub_q8, static_cast<uint32_t>(row_base + ch * kBlock));
            const uint32_t pw[4] = {pv.x, pv.y, pv.z, pv.w};
            float bv[16];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                bv[w * 4 + 0] = static_cast<float>(static_cast<int8_t>(pw[w] & 0xFFu));
                bv[w * 4 + 1] = static_cast<float>(static_cast<int8_t>((pw[w] >> 8) & 0xFFu));
                bv[w * 4 + 2] = static_cast<float>(static_cast<int8_t>((pw[w] >> 16) & 0xFFu));
                bv[w * 4 + 3] = static_cast<float>(static_cast<int8_t>((pw[w] >> 24) & 0xFFu));
            }
            const int r0 = ch * 16;
#pragma unroll
            for (int r = 0; r < MR; ++r) {
                if (t0 + r < n_active_t) {
                    const float *zt = sub_z_base + static_cast<int64_t>(t0 + r) * sub_R + r0;
                    float a = y_out[r];
#pragma unroll
                    for (int i = 0; i < 16; ++i) a = fmaf(bv[i], zt[i], a);
                    y_out[r] = a;
                }
            }
        }
#pragma unroll
        for (int r = 0; r < MR; ++r) y_out[r] *= scale_hi;
    }
    if (sub_lo > 0) {
        float lo_dot[MR];
#pragma unroll
        for (int r = 0; r < MR; ++r) lo_dot[r] = 0.0f;
        const int n_ch32 = static_cast<int>(sub_lo / 32);
        const int64_t row_base4 = blk * n_ch32 * kBlock + lr;
        for (int ch = 0; ch < n_ch32; ++ch) {
            const uint4 pv = rq_load_u4_dlc(sub_q4, static_cast<uint32_t>(row_base4 + ch * kBlock));
            const uint32_t pks[4] = {pv.x, pv.y, pv.z, pv.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t pk = pks[w];
                const float u0 = static_cast<float>(pk & 0xFu);
                const float u1 = static_cast<float>((pk >> 4) & 0xFu);
                const float u2 = static_cast<float>((pk >> 8) & 0xFu);
                const float u3 = static_cast<float>((pk >> 12) & 0xFu);
                const float u4 = static_cast<float>((pk >> 16) & 0xFu);
                const float u5 = static_cast<float>((pk >> 20) & 0xFu);
                const float u6 = static_cast<float>((pk >> 24) & 0xFu);
                const float u7 = static_cast<float>((pk >> 28) & 0xFu);
                const int r0 = ch * 32 + w * 8;
#pragma unroll
                for (int r = 0; r < MR; ++r) {
                    if (t0 + r < n_active_t) {
                        const float *zt = sub_lo_rot_base + static_cast<int64_t>(t0 + r) * sub_lo + r0;
                        float a = fmaf(u0, zt[0], fmaf(u1, zt[1], fmaf(u2, zt[2], fmaf(u3, zt[3], lo_dot[r]))));
                        lo_dot[r] = fmaf(u4, zt[4], fmaf(u5, zt[5], fmaf(u6, zt[6], fmaf(u7, zt[7], a))));
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < MR; ++r) {
            if (t0 + r < n_active_t) {
                y_out[r] = fmaf(f_lo, fmaf(-7.5f, sub_lo_sum_base[t0 + r], lo_dot[r]), y_out[r]);
            }
        }
    }
}

// Parallel subspace deflation x_perp = x - E^T z across dim3(K / kBlock, T) so prepare_inputs_kernel
// never reads sub_e_bf16 serially on 1 CU. Preserves exact r = 0..sub_R-1 fmaf order (0-ULP bit-identical).
__global__ void __launch_bounds__(kBlock)
    subspace_deflate_x_kernel(const uint16_t *__restrict__ x_bf16, const uint16_t *__restrict__ sub_e_bf16,
                              const float *__restrict__ sub_z_in, int64_t K, int64_t sub_R,
                              float *__restrict__ x_perp_out) {
    const int t = blockIdx.y;
    const int64_t k = static_cast<int64_t>(blockIdx.x) * kBlock + threadIdx.x;
    if (k >= K) return;
    const float *zt = sub_z_in + static_cast<int64_t>(t) * sub_R;
    float p = 0.0f;
    for (int64_t r = 0; r < sub_R; ++r) {
        p = fmaf(zt[r], bf16_bits_to_f32(sub_e_bf16[r * K + k]), p);
    }
    x_perp_out[static_cast<int64_t>(t) * K + k] = bf16_bits_to_f32(x_bf16[static_cast<int64_t>(t) * K + k]) - p;
}

// Stage 0 preparation: optional fused subspace residual (x_perp = x - E^T z, ||z_hi||), scale, mean-dot,
// 3-round exact orthogonal FWHT-512 rotation, unbiased randomized rounding to XBITS bit-planes.
template <int XBITS, bool DOT8_K5 = false>
__global__ void __launch_bounds__(kBlock)
    prepare_inputs_kernel(const uint16_t *__restrict__ x_bf16, const uint16_t *__restrict__ sub_e_bf16,
                          const float *__restrict__ x_perp_in, const float *__restrict__ sub_z_in, int64_t sub_R,
                          int64_t sub_hi, const float *__restrict__ z_lo_norm2_in,
                          const float *__restrict__ z_lo_sum_in, int64_t sub_lo, const float *__restrict__ mean_vec,
                          float mean_scale, const float *__restrict__ inv_col_scale,
                          const float *__restrict__ rot_signs, int64_t K, int64_t P, float z, float margin,
                          uint64_t seed, uint32_t *__restrict__ planes_out, TokenPrep *__restrict__ prep_out,
                          uint32_t *__restrict__ row_nan, uint32_t *__restrict__ thr_key,
                          int32_t *__restrict__ surv0_cnt, int32_t *__restrict__ surv1_cnt,
                          int32_t *__restrict__ surv2_cnt, int32_t *__restrict__ overflow,
                          float *__restrict__ u_miss_out, int64_t T) {
    extern __shared__ float smem[];
    // Need 2 * K floats for ping-pong during 3-round rotation (K <= 4096 -> 32 KiB max).
    float *buf0 = smem;
    float *buf1 = smem + K;
    __shared__ float w_sum[8];
    __shared__ float w_xm[8];
    __shared__ float w_min[8];
    __shared__ float w_max[8];
    __shared__ uint32_t w_nan[8];
    __shared__ float s_x_norm2;
    __shared__ float s_xm;
    __shared__ float s_xmin;
    __shared__ float s_delta;
    __shared__ float s_z_norm;
    __shared__ uint32_t s_nan;

    const int t = blockIdx.x;
    const uint16_t *xp = x_bf16 + static_cast<int64_t>(t) * K;
    const float *zt = (sub_R > 0) ? (sub_z_in + static_cast<int64_t>(t) * sub_R) : nullptr;
    const int lane = threadIdx.x % kWave;
    const int wave = threadIdx.x / kWave;

    float l_norm2 = 0.0f;
    float l_xm = 0.0f;
    uint32_t l_nan = 0u;
    float l_zhi2 = 0.0f;
    if (sub_R > 0) {
        for (int64_t r = threadIdx.x; r < sub_R; r += kBlock) {
            const float zv = zt[r];
            if (!isfinite(zv)) l_nan = 1u;
            if (r < sub_hi) l_zhi2 = fmaf(zv, zv, l_zhi2);
        }
        for (int off = kWave / 2; off > 0; off >>= 1) l_zhi2 += __shfl_xor(l_zhi2, off);
        if (lane == 0) w_xm[wave] = l_zhi2;
        __syncthreads();
        if (threadIdx.x == 0) {
            float sz = 0.0f;
            uint32_t z_bad = 0u;
            for (int w = 0; w < 8; ++w) sz += w_xm[w];
            if (sub_hi > 0 && (!isfinite(sz) || sz < 0.0f)) {
                s_z_norm = 0.0f;
                z_bad = 1u;
            } else {
                s_z_norm = (sub_hi > 0) ? sqrtf(sz) : 0.0f;
            }
            s_nan = z_bad;
        }
        __syncthreads();
    } else if (threadIdx.x == 0) {
        s_z_norm = 0.0f;
        s_nan = 0u;
    }

    const float *xpt = (x_perp_in != nullptr) ? (x_perp_in + static_cast<int64_t>(t) * K) : nullptr;
    for (int64_t k = threadIdx.x; k < K; k += kBlock) {
        float v;
        if (xpt != nullptr) {
            v = xpt[k];
        } else {
            v = bf16_bits_to_f32(xp[k]);
            if (sub_R > 0) {
                float p = 0.0f;
                for (int64_t r = 0; r < sub_R; ++r) {
                    p = fmaf(zt[r], bf16_bits_to_f32(sub_e_bf16[r * K + k]), p);
                }
                v -= p;
            }
        }
        if (!isfinite(v)) l_nan = 1u;
        if (inv_col_scale != nullptr) v *= inv_col_scale[k];
        if (!isfinite(v)) l_nan = 1u;
        buf0[k] = v;
        l_norm2 = fmaf(v, v, l_norm2);
        if (mean_vec != nullptr) l_xm = fmaf(v, mean_vec[k], l_xm);
    }
    for (int off = kWave / 2; off > 0; off >>= 1) {
        l_norm2 += __shfl_xor(l_norm2, off);
        l_xm += __shfl_xor(l_xm, off);
    }
    l_nan = __any(l_nan != 0u) ? 1u : 0u;
    if (lane == 0) {
        w_sum[wave] = l_norm2;
        w_xm[wave] = l_xm;
        w_nan[wave] = l_nan;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float sn = 0.0f, sxm = 0.0f;
        uint32_t bad = 0u;
        for (int w = 0; w < 8; ++w) {
            sn += w_sum[w];
            sxm += w_xm[w];
            bad |= w_nan[w];
        }
        if (!isfinite(sn) || !isfinite(sxm) || sn < 0.0f) bad = 1u;
        bad |= s_nan;
        s_x_norm2 = sn;
        s_xm = sxm;
        s_nan = bad;
        row_nan[t] = bad;
        surv0_cnt[t] = 0;
        surv1_cnt[t] = 0;
        surv2_cnt[t] = 0;
        overflow[t] = 0;
        thr_key[t] = order_key_hd(-INFINITY);
        if (u_miss_out != nullptr) u_miss_out[t] = bad ? INFINITY : -INFINITY;
    }
    __syncthreads();

    if (s_nan) {
        if (threadIdx.x == 0) {
            TokenPrep p{};
            p.is_nan = 1u;
            prep_out[t] = p;
        }
        return;
    }

    // Subtract projection onto unit mean vector u:
    //   mean_scale == 0.0: x_c = x - (x.u)*u, keep xm for separate alpha*xm term.
    //   mean_scale >  0.0: x'  = x + (1/mean_scale - 1)*(x.u)*u (folded; w' has (mean_scale - 1)*(w.u)*u -> exact!).
    if (mean_vec != nullptr) {
        const float coeff = (mean_scale > 0.0f) ? (1.0f / mean_scale - 1.0f) : -1.0f;
        const float xm_v = s_xm * coeff;
        float lc2 = 0.0f;
        for (int64_t k = threadIdx.x; k < K; k += kBlock) {
            const float vc = fmaf(xm_v, mean_vec[k], buf0[k]);
            buf0[k] = vc;
            lc2 = fmaf(vc, vc, lc2);
        }
        for (int off = kWave / 2; off > 0; off >>= 1) lc2 += __shfl_xor(lc2, off);
        if (lane == 0) w_sum[wave] = lc2;
        __syncthreads();
        if (threadIdx.x == 0) {
            float sc2 = 0.0f;
            for (int w = 0; w < 8; ++w) sc2 += w_sum[w];
            if (isfinite(sc2) && sc2 >= 0.0f) {
                s_x_norm2 = sc2;
            } else {
                s_nan = 1u;
                row_nan[t] = 1u;
                if (u_miss_out != nullptr) u_miss_out[t] = INFINITY;
            }
            if (mean_scale > 0.0f) s_xm = 0.0f;
        }
        __syncthreads();
        if (s_nan) {
            if (threadIdx.x == 0) {
                TokenPrep p{};
                p.is_nan = 1u;
                prep_out[t] = p;
            }
            return;
        }
    }

    // 3-round exact orthogonal rotation: sign_r + FWHT-512 + bijective block permutation.
    const int nb = static_cast<int>(K / kRotBlock);
    constexpr float kInvSqrt512 = 0.04419417382415922f;  // 1 / sqrt(512)
    float *src = buf0;
    float *dst = buf1;
    for (int r = 0; r < kRotRounds; ++r) {
        const float *rs = rot_signs + static_cast<int64_t>(r) * K;
        for (int64_t k = threadIdx.x; k < K; k += kBlock) {
            src[k] *= rs[k];
        }
        __syncthreads();
        // FWHT-512 per block: 9 butterfly stages, cooperative across all 256 threads (2 elems/thread per block).
        for (int b = 0; b < nb; ++b) {
            float *blk = src + b * kRotBlock;
            for (int step = 1; step < kRotBlock; step <<= 1) {
                const int pair = threadIdx.x;  // 0..255
                const int group = pair / step;
                const int pos = pair % step;
                const int idx0 = group * (step * 2) + pos;
                const int idx1 = idx0 + step;
                const float a = blk[idx0];
                const float c = blk[idx1];
                blk[idx0] = a + c;
                blk[idx1] = a - c;
                __syncthreads();
            }
            for (int i = threadIdx.x; i < kRotBlock; i += kBlock) {
                dst[rot_perm_dst(b, i, nb)] = blk[i] * kInvSqrt512;
            }
        }
        __syncthreads();
        float *tmp = src;
        src = dst;
        dst = tmp;
    }
    // After 3 rounds, rotated vector sits in `src`. Find min / max.
    float lmin = INFINITY, lmax = -INFINITY;
    for (int64_t k = threadIdx.x; k < K; k += kBlock) {
        const float v = src[k];
        lmin = fminf(lmin, v);
        lmax = fmaxf(lmax, v);
    }
    for (int off = kWave / 2; off > 0; off >>= 1) {
        lmin = fminf(lmin, __shfl_xor(lmin, off));
        lmax = fmaxf(lmax, __shfl_xor(lmax, off));
    }
    if (lane == 0) {
        w_min[wave] = lmin;
        w_max[wave] = lmax;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mn = w_min[0], mx = w_max[0];
        for (int w = 1; w < 8; ++w) {
            mn = fminf(mn, w_min[w]);
            mx = fmaxf(mx, w_max[w]);
        }
        constexpr float kLevels = static_cast<float>((1 << XBITS) - 1);
        float dl = 0.0f;
        if constexpr (DOT8_K5) {
            const float ma = fmaxf(fabsf(mn), fabsf(mx));
            dl = (ma > 0.0f && isfinite(ma)) ? (ma / 15.0f) : 0.0f;
        } else {
            const float span = mx - mn;
            dl = (span > 0.0f && isfinite(span)) ? (span / kLevels) : 0.0f;
        }
        s_xmin = mn;
        s_delta = dl;
        if (!isfinite(mn) || !isfinite(mx) || !isfinite(dl)) {
            s_nan = 1u;
            row_nan[t] = 1u;
            if (u_miss_out != nullptr) u_miss_out[t] = INFINITY;
        }
    }
    __syncthreads();
    if (s_nan) {
        if (threadIdx.x == 0) {
            TokenPrep p{};
            p.is_nan = 1u;
            prep_out[t] = p;
        }
        return;
    }

    // Quantize to XBITS bit-planes: layout [T][XBITS][K / 32] uint32_t.
    const int n_words = static_cast<int>(K / 32);
    const int p_words = static_cast<int>(P / 32);
    uint32_t *t_planes = planes_out + static_cast<int64_t>(t) * XBITS * n_words;
    const float xmin = s_xmin;
    const float delta = s_delta;
    const float inv_delta = (delta > 0.0f) ? (1.0f / delta) : 0.0f;
    constexpr int kMaxQ = (1 << XBITS) - 1;

    // 1 thread per 32-element word (n_words <= 128).
    float l_q_pref = 0.0f, l_q_full = 0.0f;
    for (int wi = threadIdx.x; wi < n_words; wi += kBlock) {
        if constexpr (DOT8_K5) {
            uint32_t pl_l = 0u;
            uint32_t pl_h[4] = {};
            int32_t wsum = 0;
            const int64_t k0 = static_cast<int64_t>(wi) * 32;
            for (int b = 0; b < 32; ++b) {
                const int64_t k = k0 + b;
                int q = 0;
                if (delta > 0.0f) {
                    const float u = uniform01_k(seed, k);
                    const float qf = floorf(src[k] * inv_delta + u);
                    q = static_cast<int>(qf);
                    if (q < -15) q = -15;
                    if (q > 15) q = 15;
                }
                wsum += q;
                if (q & 1) pl_l |= (1u << b);
                const uint32_t hn = static_cast<uint32_t>((q >> 1) & 0xF);
                pl_h[b & 3] |= (hn << ((b >> 2) << 2));
            }
            t_planes[wi] = pl_l;
#pragma unroll
            for (int g = 0; g < 4; ++g) t_planes[(1 + g) * n_words + wi] = pl_h[g];
            l_q_full += static_cast<float>(wsum);
            if (wi < p_words) l_q_pref += static_cast<float>(wsum);
        } else {
            uint32_t pl[XBITS] = {};
            uint32_t wsum = 0u;
            const int64_t k0 = static_cast<int64_t>(wi) * 32;
            for (int b = 0; b < 32; ++b) {
                const int64_t k = k0 + b;
                int q = 0;
                if (delta > 0.0f) {
                    const float u = uniform01_k(seed, k);
                    const float qf = floorf((src[k] - xmin) * inv_delta + u);
                    q = static_cast<int>(qf);
                    if (q < 0) q = 0;
                    if (q > kMaxQ) q = kMaxQ;
                }
                wsum += static_cast<uint32_t>(q);
                const uint32_t bit = 1u << b;
#pragma unroll
                for (int j = 0; j < XBITS; ++j) {
                    if ((q >> j) & 1) pl[j] |= bit;
                }
            }
#pragma unroll
            for (int j = 0; j < XBITS; ++j) {
                t_planes[j * n_words + wi] = pl[j];
            }
            l_q_full += static_cast<float>(wsum);
            if (wi < p_words) l_q_pref += static_cast<float>(wsum);
        }
    }
    for (int off = kWave / 2; off > 0; off >>= 1) {
        l_q_pref += __shfl_xor(l_q_pref, off);
        l_q_full += __shfl_xor(l_q_full, off);
    }
    if (lane == 0) {
        w_sum[wave] = l_q_pref;
        w_xm[wave] = l_q_full;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float qp = 0.0f, qf = 0.0f;
        for (int w = 0; w < 8; ++w) {
            qp += w_sum[w];
            qf += w_xm[w];
        }
        TokenPrep p{};
        p.x_min = DOT8_K5 ? sqrtf(s_x_norm2) : xmin;  // for DOT8_K5, x_min stores ||x||_2 for 2e-5*||c||*||x|| slack!
        p.delta = delta;
        p.xm = s_xm;
        p.q_prefix_sum = qp;
        p.q_full_sum = qf;
        const float z2 = z * z;
        p.a_rot = z2 * (s_x_norm2 / static_cast<float>(K - 1));
        const float d2_4 = z2 * (delta * delta * 0.25f);
        p.b_prefix = d2_4 * static_cast<float>(P);
        p.b_full = d2_4 * static_cast<float>(K);
        p.slack_scale = DOT8_K5 ? 2e-5f : 1e-4f;
        p.margin = (margin < 0.0f) ? margin : 0.0f;
        p.z_norm = s_z_norm;
        const float zlo2 = (sub_lo > 1 && z_lo_norm2_in != nullptr) ? z_lo_norm2_in[t] : 0.0f;
        const float zlo_s = (sub_lo > 0 && z_lo_sum_in != nullptr) ? z_lo_sum_in[t] : 0.0f;
        if (!isfinite(zlo2) || zlo2 < 0.0f || !isfinite(zlo_s)) {
            row_nan[t] = 1u;
            if (u_miss_out != nullptr) u_miss_out[t] = INFINITY;
            TokenPrep p{};
            p.is_nan = 1u;
            prep_out[t] = p;
            return;
        }
        p.a_rot_lo = (sub_lo > 1 && z_lo_norm2_in != nullptr)
                         ? (z2 * (zlo2 / static_cast<float>(sub_lo - 1)))
                         : 0.0f;
        p.z_lo_sum = zlo_s;
        p.is_nan = 0u;
        prep_out[t] = p;
    }
}

// Fast seed pass: evaluate n_shards evenly spaced 256-row blocks to establish a tight exact Q8 lower bound
// `thr_exact` before Stage 0 scans the full vocabulary. Multi-row over MR tokens reads prefix_bits once.
template <int XBITS, int MR, bool DOT8_K5 = false>
__global__ void __launch_bounds__(kBlock)
    stage0_seed_mr_kernel(const uint4 *__restrict__ prefix_bits, const float4 *__restrict__ meta0,
                          const uint4 *__restrict__ sub_q8, const float2 *__restrict__ sub_meta,
                          const uint4 *__restrict__ sub_q4, const float2 *__restrict__ sub_lo_meta,
                          const float *__restrict__ sub_z, const float *__restrict__ sub_lo_rot,
                          const float *__restrict__ sub_lo_sum, int64_t sub_R, int64_t sub_hi, int64_t sub_lo,
                          const uint32_t *__restrict__ planes, const TokenPrep *__restrict__ preps, int64_t K,
                          int64_t P, int64_t n_valid, int32_t n_shards, int32_t seeds_per_shard,
                          int32_t n_active_t, SeedEntry *__restrict__ seed_out) {
    __shared__ float s_wval[8];
    __shared__ int32_t s_wid[8];
    __shared__ int32_t s_win_id;
    const int shard = blockIdx.x;
    const int t0 = static_cast<int>(blockIdx.y) * MR;
    const int lane = threadIdx.x % kWave;
    const int wave = threadIdx.x / kWave;
    const int64_t n_blocks_valid = (n_valid + kBlock - 1) / kBlock;
    const int64_t blk = (static_cast<int64_t>(shard) * n_blocks_valid) / n_shards;
    const int64_t row = blk * kBlock + threadIdx.x;
    const int n_words = static_cast<int>(K / 32);
    const int p_chunks = static_cast<int>(P / 128);
    const int64_t plane_stride = static_cast<int64_t>(XBITS) * n_words;

    uint32_t dot0[MR];
    int32_t high_acc[MR];
    float y_sub_mr[MR];
#pragma unroll
    for (int r = 0; r < MR; ++r) { dot0[r] = 0u; high_acc[r] = 0; y_sub_mr[r] = 0.0f; }
    float4 m0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (row < n_valid) {
        const int64_t pb_base = static_cast<int64_t>(blk) * p_chunks * kBlock + threadIdx.x;
        if constexpr (DOT8_K5) {
            const ConstU32Ptr planes_c =
                reinterpret_cast<ConstU32Ptr>(reinterpret_cast<uintptr_t>(planes));
#pragma nounroll
            for (int ch = 0; ch < p_chunks; ++ch) {
                const uint4 bits = rq_load_u4_dlc(prefix_bits, static_cast<uint32_t>(pb_base + ch * kBlock));
                accum_k5_uint4_dot_mr<MR>(bits, planes_c, plane_stride, n_words, ch * 4, t0, n_active_t, high_acc, dot0);
            }
        } else {
            for (int ch = 0; ch < p_chunks; ++ch) {
                const uint4 bits = rq_load_u4_dlc(prefix_bits, static_cast<uint32_t>(pb_base + ch * kBlock));
#pragma unroll
                for (int r = 0; r < MR; ++r) {
                    if (t0 + r < n_active_t) {
                        dot0[r] += accum_prefix_uint4_dot<XBITS>(bits, planes + (t0 + r) * plane_stride, n_words, ch * 4);
                    }
                }
            }
        }
        m0 = meta0[row];  // (f0, e0_norm, alpha, float(c0_sum))
        if (sub_R > 0) {
            const float sc_hi = (sub_hi > 0) ? sub_meta[row].x : 0.0f;
            const float f_lo = (sub_lo > 0) ? sub_lo_meta[row].x : 0.0f;
            sub_dot_row_mr<MR>(sub_q8, sub_q4, blk, threadIdx.x, sub_R, sub_hi, sub_lo, sc_hi, f_lo, sub_z, sub_lo_rot,
                               sub_lo_sum, t0, n_active_t, y_sub_mr);
        }
    }

#pragma unroll
    for (int r = 0; r < MR; ++r) {
        const int t = t0 + r;
        if (t >= n_active_t) continue;
        const TokenPrep tp = preps[t];
        const int64_t out_base = (static_cast<int64_t>(t) * n_shards + shard) * seeds_per_shard;
        if (tp.is_nan) {
            if (static_cast<int>(threadIdx.x) < seeds_per_shard) seed_out[out_base + threadIdx.x] = {-INFINITY, -1};
            continue;
        }
        float est = -INFINITY;
        int32_t rid = -1;
        if (row < n_valid) {
            const float c_x = DOT8_K5
                                  ? (tp.delta * (2.0f * static_cast<float>(2 * high_acc[r] + static_cast<int32_t>(dot0[r])) -
                                                 tp.q_prefix_sum))
                                  : (tp.x_min * m0.w + tp.delta * (2.0f * static_cast<float>(dot0[r]) - tp.q_prefix_sum));
            est = y_sub_mr[r] + fmaf(m0.x, c_x, m0.z * tp.xm);
            rid = static_cast<int32_t>(row);
        }
        // Warp-shuffle top-seeds_per_shard selection (replaces serial 256-iter loop!).
        for (int s = 0; s < seeds_per_shard; ++s) {
            float bv = est;
            int32_t bi = rid;
            for (int off = kWave / 2; off > 0; off >>= 1) {
                const float ov = __shfl_xor(bv, off);
                const int32_t oi = __shfl_xor(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                s_wval[wave] = bv;
                s_wid[wave] = bi;
            }
            __syncthreads();
            int32_t win_id = -1;
            if (threadIdx.x == 0) {
                float fv = s_wval[0];
                int32_t fid = s_wid[0];
                for (int w = 1; w < 8; ++w) {
                    if (s_wval[w] > fv || (s_wval[w] == fv && s_wid[w] < fid)) {
                        fv = s_wval[w];
                        fid = s_wid[w];
                    }
                }
                seed_out[out_base + s] = {fv, fid};
                s_win_id = fid;
            }
            __syncthreads();
            win_id = s_win_id;
            if (rid == win_id) est = -INFINITY;
        }
    }
}

// Parallel multi-block exact Q8 seed threshold kernel for k_thr <= 1 (exact ascending KS split-K parity with
// stage3_q8_exact_kernel<KS> and linear_q_dense_kernel<8>, eliminating KS=1 vs KS=2 ULP mismatch on K=3072!).
template <int KS>
__global__ void __launch_bounds__(kBlock)
    seed_exact_thr_k1_kernel(const uint16_t *__restrict__ x_bf16, const Q8DeviceView w,
                             const SeedEntry *__restrict__ seeds, int32_t n_seeds,
                             const TokenPrep *__restrict__ preps, uint32_t *__restrict__ thr_key) {
    constexpr int kWaves = kBlock / kWave;  // 8
    constexpr int kRowsPerBlock = kWaves / KS;
    __shared__ float part[kRowsPerBlock][KS];
    const int t = blockIdx.y;
    const TokenPrep tp = preps[t];
    if (tp.is_nan) return;
    const int lane = threadIdx.x % kWave;
    const int wave = threadIdx.x / kWave;
    const int lr = wave / KS;
    const int ks = wave % KS;
    const int s = static_cast<int>(blockIdx.x) * kRowsPerBlock + lr;
    const bool active = (s < n_seeds);
    int32_t rid = -1;
    float acc = 0.0f;
    if (active) {
        rid = seeds[static_cast<int64_t>(t) * n_seeds + s].row_id;
        if (rid >= 0 && rid < w.N) {
            const uint16_t *x_row = x_bf16 + static_cast<int64_t>(t) * w.K;
            acc = q8_row_dot_ks_wave<KS>(x_row, w, rid, ks, lane);
        }
    }
    if constexpr (KS > 1) {
        if (active && lane == 0) part[lr][ks] = acc;
        __syncthreads();
    }
    if (active && rid >= 0 && rid < w.N && ks == 0 && lane == 0) {
        float v = acc;
        if constexpr (KS > 1) {
            v = 0.0f;
            for (int i = 0; i < KS; ++i) v += part[lr][i];
        }
        if (isfinite(v)) {
            atomicMax(&thr_key[t], order_key_hd(v + tp.margin));
        }
    }
}

// Parallel multi-block exact Q8 seed scoring kernel (exact ascending KS split-K parity with stage3_q8_exact_kernel
// and linear_q_dense_kernel<8>), writing exact logits in-place into seeds[].est for seed_exact_reduce_kernel.
template <int KS>
__global__ void __launch_bounds__(kBlock)
    seed_exact_scores_kernel(const uint16_t *__restrict__ x_bf16, const Q8DeviceView w,
                             SeedEntry *__restrict__ seeds, int32_t n_seeds,
                             const TokenPrep *__restrict__ preps) {
    constexpr int kWaves = kBlock / kWave;  // 8
    constexpr int kRowsPerBlock = kWaves / KS;
    __shared__ float part[kRowsPerBlock][KS];
    const int t = blockIdx.y;
    const TokenPrep tp = preps[t];
    if (tp.is_nan) return;
    const int lane = threadIdx.x % kWave;
    const int wave = threadIdx.x / kWave;
    const int lr = wave / KS;
    const int ks = wave % KS;
    const int s = static_cast<int>(blockIdx.x) * kRowsPerBlock + lr;
    const bool active = (s < n_seeds);
    int32_t rid = -1;
    float acc = 0.0f;
    if (active) {
        rid = seeds[static_cast<int64_t>(t) * n_seeds + s].row_id;
        if (rid >= 0 && rid < w.N) {
            const uint16_t *x_row = x_bf16 + static_cast<int64_t>(t) * w.K;
            acc = q8_row_dot_ks_wave<KS>(x_row, w, rid, ks, lane);
        }
    }
    if constexpr (KS > 1) {
        if (active && lane == 0) part[lr][ks] = acc;
        __syncthreads();
    }
    if (active && ks == 0 && lane == 0) {
        float v = -INFINITY;
        if (rid >= 0 && rid < w.N) {
            v = acc;
            if constexpr (KS > 1) {
                v = 0.0f;
                for (int i = 0; i < KS; ++i) v += part[lr][i];
            }
        }
        seeds[static_cast<int64_t>(t) * n_seeds + s].est = v;
    }
}

// Pure-LDS top-k / clamp reduction over exact seed logits produced by seed_exact_scores_kernel.
__global__ void __launch_bounds__(kBlock)
    seed_exact_reduce_kernel(const SeedEntry *__restrict__ seeds, int32_t n_seeds, int32_t k_thr,
                             int32_t seed_clamp_k, const TokenPrep *__restrict__ preps,
                             uint32_t *__restrict__ thr_key) {
    static_assert(kSeedMaxRows <= kBlock, "seed_exact_reduce_kernel assumes kSeedMaxRows <= kBlock");
    __shared__ float s_val[kSeedMaxRows];
    __shared__ float s_wval[8];
    __shared__ int32_t s_wpos[8];
    __shared__ int32_t s_bp;
    __shared__ float s_bv;
    const int t = blockIdx.x;
    const TokenPrep tp = preps[t];
    if (tp.is_nan) return;
    const int lane = threadIdx.x % kWave;
    const int wave = threadIdx.x / kWave;
    const SeedEntry *my_seeds = seeds + static_cast<int64_t>(t) * n_seeds;
    for (int s = threadIdx.x; s < n_seeds; s += kBlock) {
        const SeedEntry e = my_seeds[s];
        s_val[s] = (e.row_id >= 0) ? e.est : -INFINITY;
    }
    __syncthreads();
    const int want = (seed_clamp_k > 0) ? seed_clamp_k : max(1, min(k_thr, n_seeds));
    const int iters = min(want, n_seeds);
    float best = -INFINITY;
    float kth = -INFINITY;
    for (int r = 0; r < iters; ++r) {
        float lv = (static_cast<int32_t>(threadIdx.x) < n_seeds) ? s_val[threadIdx.x] : -INFINITY;
        int32_t lp = (static_cast<int32_t>(threadIdx.x) < n_seeds) ? static_cast<int32_t>(threadIdx.x) : -1;
        for (int off = kWave / 2; off > 0; off >>= 1) {
            const float ov = __shfl_xor(lv, off);
            const int32_t op = __shfl_xor(lp, off);
            if (ov > lv || (ov == lv && op < lp && op >= 0)) {
                lv = ov;
                lp = op;
            }
        }
        if (lane == 0) {
            s_wval[wave] = lv;
            s_wpos[wave] = lp;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float bv = -INFINITY;
            int32_t bp = -1;
            for (int w = 0; w < 8; ++w) {
                if (s_wval[w] > bv || (s_wval[w] == bv && s_wpos[w] < bp && s_wpos[w] >= 0)) {
                    bv = s_wval[w];
                    bp = s_wpos[w];
                }
            }
            s_bv = bv;
            s_bp = bp;
            if (bp >= 0) s_val[bp] = -INFINITY;
        }
        __syncthreads();
        if (s_bp < 0) {
            kth = -INFINITY;
            break;
        }
        if (r == 0) best = s_bv;
        kth = s_bv;
    }
    if (threadIdx.x == 0) {
        if (seed_clamp_k > 0) {
            float pub = isfinite(best) ? (best + tp.margin) : -INFINITY;
            if (seed_clamp_k <= n_seeds && isfinite(kth) && kth > pub) pub = kth;
            if (isfinite(pub)) atomicMax(&thr_key[t], order_key_hd(pub));
        } else if (k_thr <= n_seeds && isfinite(kth)) {
            atomicMax(&thr_key[t], order_key_hd(kth + tp.margin));
        }
    }
}

// Stage 0: single coalesced pass over prefix_bits [N_pad / 256][P / 128][256] uint4 and packed float4 meta0,
// shared across MR tokens simultaneously so MALL/DRAM bandwidth scales 1/MR!
template <int XBITS, int MR, bool UPDATE_LB, bool DOT8_K5 = false>
__global__ void __launch_bounds__(kBlock)
    stage0_prefix_mr_kernel(const uint4 *__restrict__ prefix_bits, const float4 *__restrict__ meta0,
                            const uint4 *__restrict__ sub_q8, const float2 *__restrict__ sub_meta,
                            const uint4 *__restrict__ sub_q4, const float2 *__restrict__ sub_lo_meta,
                            const float *__restrict__ sub_z, const float *__restrict__ sub_lo_rot,
                            const float *__restrict__ sub_lo_sum, int64_t sub_R, int64_t sub_hi, int64_t sub_lo,
                            const uint32_t *__restrict__ planes, const TokenPrep *__restrict__ preps, int64_t K,
                            int64_t P, int64_t n_valid, int32_t surv0_cap, int32_t n_active_t,
                            uint32_t *__restrict__ thr_key, Surv0Entry *__restrict__ surv0_out,
                            int32_t *__restrict__ surv0_cnt, int32_t *__restrict__ overflow) {
    __shared__ uint32_t s_wave_off[8];
    __shared__ int32_t s_base;
    __shared__ uint32_t s_blk_cnt;
    __shared__ float s_thr[MR];

    const int blk = blockIdx.x;
    const int t0 = static_cast<int>(blockIdx.y) * MR;
    if (threadIdx.x < MR) {
        const int t = t0 + threadIdx.x;
        s_thr[threadIdx.x] = (t < n_active_t) ? decode_order_key_hd(thr_key[t]) : INFINITY;
    }
    __syncthreads();

    const int64_t row = static_cast<int64_t>(blk) * kBlock + threadIdx.x;
    const int n_words = static_cast<int>(K / 32);
    const int p_chunks = static_cast<int>(P / 128);
    const int64_t plane_stride = static_cast<int64_t>(XBITS) * n_words;

    uint32_t dot0[MR];
    int32_t high_acc[MR];
    float y_sub_mr[MR];
#pragma unroll
    for (int r = 0; r < MR; ++r) { dot0[r] = 0u; high_acc[r] = 0; y_sub_mr[r] = 0.0f; }
    float4 m0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float sub_err_base = 0.0f;
    float sub_lo_e2 = 0.0f;

    if (row < n_valid) {
        const int64_t pb_base = static_cast<int64_t>(blk) * p_chunks * kBlock + threadIdx.x;
        if constexpr (DOT8_K5) {
            const ConstU32Ptr planes_c =
                reinterpret_cast<ConstU32Ptr>(reinterpret_cast<uintptr_t>(planes));
            // Outer nounroll + chunked step keeps loop body inside gfx1151's 32 KiB I-cache.
            const int k_chunk = (n_active_t <= 4) ? p_chunks : ((n_active_t <= 8) ? max(1, p_chunks / 2) : max(1, p_chunks / 4));
#pragma nounroll
            for (int c0 = 0; c0 < p_chunks; c0 += k_chunk) {
                const int c1 = min(p_chunks, c0 + k_chunk);
#pragma nounroll
                for (int ch = c0; ch < c1; ++ch) {
                    const uint4 bits = rq_load_u4_dlc(prefix_bits, static_cast<uint32_t>(pb_base + ch * kBlock));
                    accum_k5_uint4_dot_mr<MR>(bits, planes_c, plane_stride, n_words, ch * 4, t0, n_active_t, high_acc, dot0);
                }
            }
        } else {
            for (int ch = 0; ch < p_chunks; ++ch) {
                const uint4 bits = rq_load_u4_dlc(prefix_bits, static_cast<uint32_t>(pb_base + ch * kBlock));
#pragma unroll
                for (int r = 0; r < MR; ++r) {
                    if (t0 + r < n_active_t) {
                        dot0[r] += accum_prefix_uint4_dot<XBITS>(bits, planes + (t0 + r) * plane_stride, n_words, ch * 4);
                    }
                }
            }
        }
        m0 = meta0[row];  // (f0, e0_norm, alpha, float(c0_sum))
        if (sub_R > 0) {
            float sc_hi = 0.0f, f_lo = 0.0f;
            if (sub_hi > 0) {
                const float2 sm = sub_meta[row];
                sc_hi = sm.x;
                sub_err_base = sm.y;
            }
            if (sub_lo > 0) {
                const float2 lm = sub_lo_meta[row];
                f_lo = lm.x;
                sub_lo_e2 = lm.y * lm.y;
            }
            sub_dot_row_mr<MR>(sub_q8, sub_q4, blk, threadIdx.x, sub_R, sub_hi, sub_lo, sc_hi, f_lo, sub_z, sub_lo_rot,
                               sub_lo_sum, t0, n_active_t, y_sub_mr);
        }
    }

    const int lane = threadIdx.x % kWave;
    const int wave = threadIdx.x / kWave;
    const uint64_t lower = (lane == 0) ? 0ull : ((1ull << lane) - 1ull);
    const float sqrt_P = DOT8_K5 ? sqrtf(static_cast<float>(P)) : 0.0f;

#pragma unroll
    for (int r = 0; r < MR; ++r) {
        const int t = t0 + r;
        if (t >= n_active_t) continue;
        const TokenPrep tp = preps[t];
        if (tp.is_nan) continue;

        bool keep = false;
        float ub0 = INFINITY;
        float lb0_local = -INFINITY;
        float y_base = y_sub_mr[r];
        float sub_err = sub_err_base * tp.z_norm;
        float sub_lo_var = sub_lo_e2 * tp.a_rot_lo;
        const int32_t dot0_s = DOT8_K5 ? (2 * high_acc[r] + static_cast<int32_t>(dot0[r])) : static_cast<int32_t>(dot0[r]);
        if (row < n_valid) {
            y_base += m0.z * tp.xm;
            const float c_x = DOT8_K5 ? (tp.delta * (2.0f * static_cast<float>(dot0_s) - tp.q_prefix_sum))
                                      : (tp.x_min * m0.w + tp.delta * (2.0f * static_cast<float>(dot0_s) - tp.q_prefix_sum));
            const float est0 = fmaf(m0.x, c_x, y_base);
            const float var0 = fmaf(tp.a_rot, m0.y * m0.y, fmaf(tp.b_prefix, m0.x * m0.x, sub_lo_var));
            const float rel_slack = DOT8_K5 ? (tp.slack_scale * m0.x * sqrt_P * tp.x_min + 2e-5f * (1.0f + fabsf(est0)))
                                            : (tp.slack_scale * (1.0f + fabsf(est0)) + 1e-4f);
            const float rad0 = sqrtf(fmaxf(0.0f, var0)) + sub_err + rel_slack;
            ub0 = est0 + rad0;
            if constexpr (UPDATE_LB) lb0_local = est0 - rad0 + tp.margin;
        }
        if constexpr (UPDATE_LB) {
            for (int off = kWave / 2; off > 0; off >>= 1) lb0_local = fmaxf(lb0_local, __shfl_xor(lb0_local, off));
            if (lane == 0 && isfinite(lb0_local)) atomicMax(&thr_key[t], order_key_hd(lb0_local));
            __syncthreads();  // ensure thread 0 sees atomicMax updates from waves 1..7 of this block
            if (threadIdx.x == 0) s_thr[r] = decode_order_key_hd(thr_key[t]);
            __syncthreads();
        }
        if (row < n_valid) {
            keep = !(ub0 < s_thr[r]);  // NaN fails open (keep)
        }

        // Fast skip when no row in the block passed s_thr.
        const uint64_t b = __ballot(keep);
        const uint32_t wcnt = static_cast<uint32_t>(__popcll(b));
        if (lane == 0) s_wave_off[wave] = wcnt;
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t tot = 0u;
            for (int w = 0; w < 8; ++w) {
                const uint32_t c = s_wave_off[w];
                s_wave_off[w] = tot;
                tot += c;
            }
            s_blk_cnt = tot;
            if (tot > 0u) s_base = atomicAdd(&surv0_cnt[t], static_cast<int32_t>(tot));
        }
        __syncthreads();
        if (keep && s_blk_cnt > 0u) {
            const int32_t pos = s_base + static_cast<int32_t>(s_wave_off[wave]) + static_cast<int32_t>(__popcll(b & lower));
            if (pos < surv0_cap) {
                surv0_out[static_cast<int64_t>(t) * surv0_cap + pos] = {static_cast<int32_t>(row), dot0_s, ub0, y_base,
                                                                        sub_err, sub_lo_var};
            } else {
                atomicOr(&overflow[t], 1);
            }
        }
        if constexpr (MR > 1) __syncthreads();
    }
}

// Stage 1: evaluate full 1-bit tail [P..K) ONLY for Stage-0 survivors, reusing dot0 & y_base (zero meta0 load).
template <int XBITS, bool DOT8_K5 = false>
__global__ void __launch_bounds__(kBlock)
    stage1_tail_kernel(const uint32_t *__restrict__ tail_bits, const float2 *__restrict__ meta1,
                       const int32_t *__restrict__ c1_sum, const uint32_t *__restrict__ planes,
                       const TokenPrep *__restrict__ preps, int64_t K, int64_t P,
                       const Surv0Entry *__restrict__ surv0_in, const int32_t *__restrict__ surv0_cnt,
                       int32_t surv0_cap, int32_t surv1_cap, const uint32_t *__restrict__ thr_key,
                       const int32_t *__restrict__ overflow_in, Surv1Entry *__restrict__ surv1_out,
                       int32_t *__restrict__ surv1_cnt, int32_t *__restrict__ overflow_out) {
    const int t = blockIdx.y;
    const TokenPrep tp = preps[t];
    if (tp.is_nan || overflow_in[t]) return;
    const int n_surv = min(surv0_cnt[t], surv0_cap);
    const float thr = decode_order_key_hd(thr_key[t]);
    const int n_words = static_cast<int>(K / 32);
    const int p_words = static_cast<int>(P / 32);
    const int tail_words = n_words - p_words;
    const uint32_t *t_planes = planes + static_cast<int64_t>(t) * XBITS * n_words;
    const float sqrt_K = DOT8_K5 ? sqrtf(static_cast<float>(K)) : 0.0f;
    const int stride = static_cast<int>(gridDim.x) * kBlock;
    for (int i = static_cast<int>(blockIdx.x) * kBlock + threadIdx.x; i < n_surv; i += stride) {
        const Surv0Entry e = surv0_in[static_cast<int64_t>(t) * surv0_cap + i];
        // Re-check against the final global Stage-0 threshold: drops ~98% of stale early-block survivors
        // with ZERO random gather reads from tail_bits / meta1!
        if (e.ub0 < thr) continue;
        const int32_t row = e.row_id;
        if (row < 0) continue;
        const uint32_t *tb = tail_bits + static_cast<int64_t>(row) * tail_words;

        int32_t dot1 = e.dot0;
        for (int wi = 0; wi < tail_words; ++wi) {
            if constexpr (DOT8_K5) dot1 += dot_k5_word(tb[wi], t_planes, n_words, p_words + wi);
            else dot1 += static_cast<int32_t>(dot_1bit_word<XBITS>(tb[wi], t_planes, n_words, p_words + wi));
        }

        const float2 m1 = meta1[row];  // (f1, e1_norm)
        const float c_x = DOT8_K5 ? (tp.delta * (2.0f * static_cast<float>(dot1) - tp.q_full_sum))
                                  : (tp.x_min * static_cast<float>(c1_sum[row]) +
                                     tp.delta * (2.0f * static_cast<float>(dot1) - tp.q_full_sum));
        const float est1 = fmaf(m1.x, c_x, e.y_base);
        const float var1 = fmaf(tp.a_rot, m1.y * m1.y, fmaf(tp.b_full, m1.x * m1.x, e.sub_lo_var));
        const float rel_slack = DOT8_K5 ? (tp.slack_scale * m1.x * sqrt_K * tp.x_min + 2e-5f * (1.0f + fabsf(est1)))
                                        : (tp.slack_scale * (1.0f + fabsf(est1)) + 1e-4f);
        const float rad1 = sqrtf(fmaxf(0.0f, var1)) + e.sub_err + rel_slack;
        if (!(est1 + rad1 < thr)) {
            const int32_t pos = atomicAdd(&surv1_cnt[t], 1);
            if (pos < surv1_cap) {
                surv1_out[static_cast<int64_t>(t) * surv1_cap + pos] = {row, dot1, e.y_base, e.sub_err, e.sub_lo_var};
            } else {
                atomicOr(&overflow_out[t], 2);
            }
        }
    }
}

// Stage 2 (coalesced RowMajor interleaved (prefix, mag) pairs for P == K):
// Half-wave (16 lanes/row, 2 rows/Wave32, 16 rows/block) when ROWS_PER_WAVE == 2 (p_chunks <= 16, e.g. Qwen4 P=2048),
// or full-wave (32 lanes/row, 1 row/Wave32, 8 rows/block) for larger P (Qwen3.8 P=2560, M5 P=3072).
// Each row reads one strictly contiguous [p_chunks * 32 B] burst (0% wasted cache lines vs 4 KiB-strided pb[]).
template <int XBITS, int ROWS_PER_WAVE, bool DOT8_K5 = false>
__global__ void __launch_bounds__(kBlock)
    stage2_mag_rm_kernel(const uint4 *__restrict__ prefix_mag_rm, const float4 *__restrict__ meta2,
                         const uint32_t *__restrict__ planes, const TokenPrep *__restrict__ preps, int64_t K, int64_t P,
                         const Surv0Entry *__restrict__ surv0_in, const int32_t *__restrict__ surv_cnt,
                         int32_t surv_cap, int32_t surv2_cap, const uint32_t *__restrict__ thr_key,
                         const int32_t *__restrict__ overflow_in, int32_t *__restrict__ surv2_out,
                         int32_t *__restrict__ surv2_cnt, int32_t *__restrict__ overflow_out) {
    constexpr int kLanesPerRow = kWave / ROWS_PER_WAVE;
    constexpr int kRowsPerBlock = kBlock / kLanesPerRow;
    const int t = blockIdx.y;
    const TokenPrep tp = preps[t];
    if (tp.is_nan || overflow_in[t]) return;
    const int n_surv = min(surv_cnt[t], surv_cap);
    const float thr = decode_order_key_hd(thr_key[t]);
    const int group_id = threadIdx.x / kLanesPerRow;
    const int sub_lane = threadIdx.x % kLanesPerRow;
    const int n_words = static_cast<int>(K / 32);
    const int p_chunks = static_cast<int>(P / 128);
    const uint32_t *t_planes = planes + static_cast<int64_t>(t) * XBITS * n_words;
    const int stride = static_cast<int>(gridDim.x) * kRowsPerBlock;

    for (int i = static_cast<int>(blockIdx.x) * kRowsPerBlock + group_id; i < n_surv; i += stride) {
        const Surv0Entry e0 = surv0_in[static_cast<int64_t>(t) * surv_cap + i];
        // Re-check against final global Stage-0 threshold before touching prefix_mag_rm!
        if (e0.ub0 < thr || e0.row_id < 0) continue;
        const int32_t row = e0.row_id;
        const uint4 *pm_row = prefix_mag_rm + static_cast<int64_t>(row) * p_chunks * 2;

        int32_t sm_dot = 0, m_dot = 0;
        for (int ch = sub_lane; ch < p_chunks; ch += kLanesPerRow) {
            const uint4 pv = pm_row[ch * 2];
            const uint4 mv = pm_row[ch * 2 + 1];
            const uint32_t sw[4] = {pv.x, pv.y, pv.z, pv.w};
            const uint32_t mw[4] = {mv.x, mv.y, mv.z, mv.w};
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int wi = ch * 4 + sub;
                const uint32_t smw = sw[sub] & mw[sub];
                if constexpr (DOT8_K5) {
                    sm_dot += dot_k5_word(smw, t_planes, n_words, wi);
                    m_dot += dot_k5_word(mw[sub], t_planes, n_words, wi);
                } else {
                    dot_1bit_pair<XBITS>(smw, mw[sub], t_planes, n_words, wi, sm_dot, m_dot);
                }
            }
        }
        for (int off = kLanesPerRow / 2; off > 0; off >>= 1) {
            sm_dot += __shfl_xor(sm_dot, off);
            m_dot += __shfl_xor(m_dot, off);
        }
        if (sub_lane == 0) {
            const float4 m2 = meta2[row];  // (f2, e2_norm, c2_norm2, float(c2_sum))
            const float c1_q = 2.0f * static_cast<float>(e0.dot0) - tp.q_full_sum;
            const float extra_q = 2.0f * (2.0f * static_cast<float>(sm_dot) - static_cast<float>(m_dot));
            const float c_x = DOT8_K5 ? (tp.delta * (c1_q + extra_q))
                                      : (tp.x_min * m2.w + tp.delta * (c1_q + extra_q));
            const float est2 = fmaf(m2.x, c_x, e0.y_base);
            const float b2_scale = (tp.b_full / static_cast<float>(K)) * m2.z;
            const float var2 = fmaf(tp.a_rot, m2.y * m2.y, fmaf(b2_scale, m2.x * m2.x, e0.sub_lo_var));
            const float rel_slack = DOT8_K5 ? (tp.slack_scale * m2.x * sqrtf(m2.z) * tp.x_min + 2e-5f * (1.0f + fabsf(est2)))
                                            : (tp.slack_scale * (1.0f + fabsf(est2)) + 1e-4f);
            const float rad2 = sqrtf(fmaxf(0.0f, var2)) + e0.sub_err + rel_slack;
            if (!(est2 + rad2 < thr)) {
                const int32_t pos = atomicAdd(&surv2_cnt[t], 1);
                if (pos < surv2_cap) {
                    surv2_out[static_cast<int64_t>(t) * surv2_cap + pos] = row;
                } else {
                    atomicOr(&overflow_out[t], 4);
                }
            }
        }
    }
}

// Stage 2 (wave-cooperative: 1 survivor row per Wave32, 8 rows/block):
// evaluate 2nd magnitude bit ONLY for Stage-1 (or Stage-0 when P == K) survivors using packed float4 meta2
// and Surv0Entry/Surv1Entry.y_base (1 single metadata load, zero meta0 read, coalesced uint4 mag_bits loads).
template <int XBITS, bool FROM_S0, bool DOT8_K5 = false>
__global__ void __launch_bounds__(kBlock)
    stage2_mag_kernel(const uint4 *__restrict__ prefix_bits, const uint32_t *__restrict__ tail_bits,
                      const uint32_t *__restrict__ mag_bits, const float4 *__restrict__ meta2,
                      const uint32_t *__restrict__ planes, const TokenPrep *__restrict__ preps, int64_t K, int64_t P,
                      const Surv0Entry *__restrict__ surv0_in, const Surv1Entry *__restrict__ surv1_in,
                      const int32_t *__restrict__ surv_cnt, int32_t surv_cap, int32_t surv2_cap,
                      const uint32_t *__restrict__ thr_key, const int32_t *__restrict__ overflow_in,
                      int32_t *__restrict__ surv2_out, int32_t *__restrict__ surv2_cnt,
                      int32_t *__restrict__ overflow_out) {
    constexpr int kWaves = kBlock / kWave;  // 8 survivor rows per block
    const int t = blockIdx.y;
    const TokenPrep tp = preps[t];
    if (tp.is_nan || overflow_in[t]) return;
    const int n_surv = min(surv_cnt[t], surv_cap);
    const float thr = decode_order_key_hd(thr_key[t]);
    const int lane = threadIdx.x % kWave;
    const int wave = threadIdx.x / kWave;
    const int n_words = static_cast<int>(K / 32);
    const int p_words = static_cast<int>(P / 32);
    const int p_chunks = static_cast<int>(P / 128);
    const int tail_words = n_words - p_words;
    const uint32_t *t_planes = planes + static_cast<int64_t>(t) * XBITS * n_words;
    const int stride = static_cast<int>(gridDim.x) * kWaves;

    for (int i = static_cast<int>(blockIdx.x) * kWaves + wave; i < n_surv; i += stride) {
        int32_t row = -1;
        int32_t dot1_i = 0;
        float y_base = 0.0f;
        float sub_err = 0.0f;
        float sub_lo_var = 0.0f;
        bool skip = false;
        if constexpr (FROM_S0) {
            const Surv0Entry e0 = surv0_in[static_cast<int64_t>(t) * surv_cap + i];
            // Re-check against final global Stage-0 threshold before touching prefix_bits/mag_bits!
            if (e0.ub0 < thr || e0.row_id < 0) {
                skip = true;
            } else {
                row = e0.row_id;
                dot1_i = e0.dot0;
                y_base = e0.y_base;
                sub_err = e0.sub_err;
                sub_lo_var = e0.sub_lo_var;
            }
        } else {
            const Surv1Entry e1 = surv1_in[static_cast<int64_t>(t) * surv_cap + i];
            if (e1.row_id < 0) {
                skip = true;
            } else {
                row = e1.row_id;
                dot1_i = e1.dot1;
                y_base = e1.y_base;
                sub_err = e1.sub_err;
                sub_lo_var = e1.sub_lo_var;
            }
        }
        if (skip) continue;

        const int blk = row / kBlock;
        const int local_r = row % kBlock;
        const uint4 *pb = prefix_bits + static_cast<int64_t>(blk) * p_chunks * kBlock + local_r;
        const uint4 *mb4 = reinterpret_cast<const uint4 *>(mag_bits + static_cast<int64_t>(row) * n_words);

        int32_t sm_dot = 0, m_dot = 0;
        for (int ch = lane; ch < p_chunks; ch += kWave) {
            const uint4 pv = pb[ch * kBlock];
            const uint4 mv = mb4[ch];
            const uint32_t sw[4] = {pv.x, pv.y, pv.z, pv.w};
            const uint32_t mw[4] = {mv.x, mv.y, mv.z, mv.w};
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int wi = ch * 4 + sub;
                const uint32_t smw = sw[sub] & mw[sub];
                if constexpr (DOT8_K5) {
                    sm_dot += dot_k5_word(smw, t_planes, n_words, wi);
                    m_dot += dot_k5_word(mw[sub], t_planes, n_words, wi);
                } else {
                    dot_1bit_pair<XBITS>(smw, mw[sub], t_planes, n_words, wi, sm_dot, m_dot);
                }
            }
        }
        if constexpr (!FROM_S0) {
            const uint32_t *tb = tail_bits + static_cast<int64_t>(row) * tail_words;
            const uint32_t *mb = mag_bits + static_cast<int64_t>(row) * n_words;
            for (int ti = lane; ti < tail_words; ti += kWave) {
                const int wi = p_words + ti;
                const uint32_t mw = mb[wi];
                const uint32_t smw = tb[ti] & mw;
                if constexpr (DOT8_K5) {
                    sm_dot += dot_k5_word(smw, t_planes, n_words, wi);
                    m_dot += dot_k5_word(mw, t_planes, n_words, wi);
                } else {
                    sm_dot += static_cast<int32_t>(dot_1bit_word<XBITS>(smw, t_planes, n_words, wi));
                    m_dot += static_cast<int32_t>(dot_1bit_word<XBITS>(mw, t_planes, n_words, wi));
                }
            }
        }
        for (int off = kWave / 2; off > 0; off >>= 1) {
            sm_dot += __shfl_xor(sm_dot, off);
            m_dot += __shfl_xor(m_dot, off);
        }
        if (lane == 0) {
            const float4 m2 = meta2[row];  // (f2, e2_norm, c2_norm2, float(c2_sum))
            const float c1_q = 2.0f * static_cast<float>(dot1_i) - tp.q_full_sum;
            const float extra_q = 2.0f * (2.0f * static_cast<float>(sm_dot) - static_cast<float>(m_dot));
            const float c_x = DOT8_K5 ? (tp.delta * (c1_q + extra_q))
                                      : (tp.x_min * m2.w + tp.delta * (c1_q + extra_q));
            const float est2 = fmaf(m2.x, c_x, y_base);
            // Note: b_full = z^2 * K * delta^2 / 4; divide by K and multiply by c2_norm2 for exact ||c2||^2!
            const float b2_scale = (tp.b_full / static_cast<float>(K)) * m2.z;
            const float var2 = fmaf(tp.a_rot, m2.y * m2.y, fmaf(b2_scale, m2.x * m2.x, sub_lo_var));
            const float rel_slack = DOT8_K5 ? (tp.slack_scale * m2.x * sqrtf(m2.z) * tp.x_min + 2e-5f * (1.0f + fabsf(est2)))
                                            : (tp.slack_scale * (1.0f + fabsf(est2)) + 1e-4f);
            const float rad2 = sqrtf(fmaxf(0.0f, var2)) + sub_err + rel_slack;
            if (!(est2 + rad2 < thr)) {
                const int32_t pos = atomicAdd(&surv2_cnt[t], 1);
                if (pos < surv2_cap) {
                    surv2_out[static_cast<int64_t>(t) * surv2_cap + pos] = row;
                } else {
                    atomicOr(&overflow_out[t], 4);
                }
            }
        }
    }
}

// Stage 3: exact Q8 dot products on Stage-2 survivors (0-ULP parity with linear_q_dense_kernel<8>).
template <int KS>
__global__ void __launch_bounds__(kBlock)
    stage3_q8_exact_kernel(const uint16_t *__restrict__ x, const Q8DeviceView w,
                           const int32_t *__restrict__ surv2_ids, const int32_t *__restrict__ surv2_cnt,
                           int32_t surv2_cap, const TokenPrep *__restrict__ preps,
                           const int32_t *__restrict__ overflow, uint32_t *__restrict__ row_nan_out,
                           float *__restrict__ out_vals, int32_t *__restrict__ out_ids) {
    constexpr int kWaves = kBlock / kWave;  // 8
    constexpr int kRowsPerBlock = kWaves / KS;
    constexpr int kChunk = 16;
    __shared__ float part[kRowsPerBlock][KS];

    const int t = blockIdx.y;
    if (preps[t].is_nan || overflow[t]) return;
    const int n_live = min(surv2_cnt[t], surv2_cap);
    const int lane = threadIdx.x % kWave;
    const int wave = threadIdx.x / kWave;
    const int lr = wave / KS;
    const int ks = wave % KS;
    const int m_stride = static_cast<int>(gridDim.x) * kRowsPerBlock;
    const int64_t n_grp = w.K / w.G;
    const int64_t stride = static_cast<int64_t>(KS) * kWave * kChunk;
    for (int m_base = static_cast<int>(blockIdx.x) * kRowsPerBlock; m_base < n_live; m_base += m_stride) {
        const int m = m_base + lr;
        const bool active = (m < n_live);
        int32_t orig_id = 0;
        float acc = 0.0f;
        if (active) {
            orig_id = surv2_ids[static_cast<int64_t>(t) * surv2_cap + m];
            for (int64_t k = (static_cast<int64_t>(ks) * kWave + lane) * kChunk; k < w.K; k += stride) {
                const uint4 lo = reinterpret_cast<const uint4 *>(w.q + static_cast<int64_t>(orig_id) * w.K)[k / kChunk];
                const int64_t grp = k / w.G;
                const float s = bf16_bits_to_f32(w.scale[static_cast<int64_t>(orig_id) * n_grp + grp]);
                const float mn = bf16_bits_to_f32(w.minv[static_cast<int64_t>(orig_id) * n_grp + grp]);
                const uint32_t w0[4] = {lo.x, lo.y, lo.z, lo.w};
                uint32_t cp[8];
#pragma unroll
                for (int p = 0; p < 8; ++p) cp[p] = q8_code_pair(w0, p);
                const uint4 *xp = reinterpret_cast<const uint4 *>(x + static_cast<int64_t>(t) * w.K + k);
                const uint4 u0 = xp[0], u1 = xp[1];
                const uint32_t xw[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
                float dot = 0.f, xsum = 0.f;
#pragma unroll
                for (int p = 0; p < 8; ++p) {
                    dot = dot2(xw[p], cp[p], dot);
                    xsum = dot2(xw[p], kOnePair, xsum);
                }
                acc = fmaf(s, dot, fmaf(mn, xsum, acc));
            }
            for (int off = kWave / 2; off > 0; off >>= 1) acc += __shfl_xor(acc, off);
        }
        if constexpr (KS > 1) {
            if (active && lane == 0) part[lr][ks] = acc;
            __syncthreads();
        }
        if (active && ks == 0 && lane == 0) {
            float tot = acc;
            if constexpr (KS > 1) {
                tot = 0.0f;
                for (int i = 0; i < KS; ++i) tot += part[lr][i];
            }
            if (isnan(tot)) atomicOr(&row_nan_out[t], 1u);
            out_vals[static_cast<int64_t>(t) * surv2_cap + m] = tot;
            out_ids[static_cast<int64_t>(t) * surv2_cap + m] = orig_id;
        }
        if constexpr (KS > 1) __syncthreads();
    }
}

__global__ void __launch_bounds__(kBlock)
    rabitq_top20_and_pick_kernel(const float *__restrict__ vals, const int32_t *__restrict__ ids,
                                 const int32_t *__restrict__ surv2_cnt, const uint32_t *__restrict__ row_nan,
                                 const int32_t *__restrict__ overflow, const uint32_t *__restrict__ thr_key,
                                 int32_t surv2_cap, const float *__restrict__ inv_T_dev,
                                 const uint32_t *__restrict__ router_err, const uint32_t *__restrict__ expert_err,
                                 const uint32_t *__restrict__ attn_err, const EmbeddingError *__restrict__ emb_err,
                                 LogitCand *__restrict__ out_cands, uint32_t *__restrict__ out_cands_nan,
                                 MtpPick *__restrict__ out_picks, float *__restrict__ out_u_miss) {
    // Fixed ~2.2 KiB LDS regardless of surv2_cap (removes the old 64 KiB / 8128-row LDS ceiling).
    __shared__ float s_top_v[kLogitCands];
    __shared__ int32_t s_top_id[kLogitCands];
    __shared__ float s_cand_v[kBlock];
    __shared__ int32_t s_cand_id[kBlock];
    __shared__ uint32_t s_cand_cnt;
    __shared__ float s_kth_v;
    __shared__ int32_t s_kth_id;
    __shared__ float w_best_v[8];
    __shared__ float w_sum[8];
    __shared__ float s_max_v;
    __shared__ float s_sum_exp;

    const int t = blockIdx.x;
    const uint32_t has_nan = row_nan[t] ? 1u : 0u;
    const bool ovf = overflow[t] != 0;
    const int n = min(surv2_cnt[t], surv2_cap);

    if (threadIdx.x == 0 && out_u_miss != nullptr) {
        if (has_nan || ovf || n <= 0) {
            out_u_miss[t] = INFINITY;
        } else {
            const uint32_t k = thr_key[t];
            const uint32_t neg_inf_k = order_key_hd(-INFINITY);
            // Every skipped row satisfied ub < thr (strictly less), so nextafter(thr, -inf) is a tight valid upper
            // bound even when a seed row happens to equal top0 or the k_thr-th exact logit.
            out_u_miss[t] = (k <= neg_inf_k) ? -INFINITY : decode_order_key_hd(k - 1u);
        }
    }
    if (has_nan || ovf || n <= 0) {
        if (out_cands != nullptr && threadIdx.x < kLogitCands) {
            out_cands[static_cast<int64_t>(t) * kLogitCands + threadIdx.x] = {-INFINITY, INT32_MAX};
        }
        if (threadIdx.x == 0) {
            if (out_cands_nan != nullptr) out_cands_nan[t] = has_nan;
            if (out_picks != nullptr) {
                MtpPick &pk = out_picks[t];
                pk.best = 0;
                pk.best_v = -INFINITY;
                pk.second_v = -INFINITY;
                pk.nan = has_nan;
                pk.p_top1 = 0.0f;
                for (int i = 0; i < 3; ++i) {
                    pk.err[i] = router_err[i];
                    pk.err[3 + i] = expert_err[i];
                    pk.err[6 + i] = attn_err[i];
                }
                pk.emb = *emb_err;
            }
        }
        return;
    }

    const float *vals_t = vals + static_cast<int64_t>(t) * surv2_cap;
    const int32_t *ids_t = ids + static_cast<int64_t>(t) * surv2_cap;
    const int lane = threadIdx.x % kWave;
    const int wave = threadIdx.x / kWave;

    if (out_picks != nullptr) {
        float lmax = -INFINITY;
        for (int i = threadIdx.x; i < n; i += kBlock) lmax = fmaxf(lmax, vals_t[i]);
        for (int off = kWave / 2; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, off));
        if (lane == 0) w_best_v[wave] = lmax;
        __syncthreads();
        if (threadIdx.x == 0) {
            float gm = w_best_v[0];
            for (int w = 1; w < 8; ++w) gm = fmaxf(gm, w_best_v[w]);
            s_max_v = gm;
        }
        __syncthreads();
        const float max_v = s_max_v;
        const float inv_T = inv_T_dev[t];
        float lsum = 0.0f;
        for (int i = threadIdx.x; i < n; i += kBlock) {
            const float v = vals_t[i];
            const float diff = (v == max_v) ? 0.0f : (v - max_v) * inv_T;
            lsum += isfinite(diff) ? __expf(diff) : 0.0f;
        }
        for (int off = kWave / 2; off > 0; off >>= 1) lsum += __shfl_xor(lsum, off);
        if (lane == 0) w_sum[wave] = lsum;
        __syncthreads();
        if (threadIdx.x == 0) {
            float gs = 0.0f;
            for (int w = 0; w < 8; ++w) gs += w_sum[w];
            s_sum_exp = gs;
        }
        __syncthreads();
    }

    const int k_want = (out_cands != nullptr) ? kLogitCands : 2;
    if (threadIdx.x < kLogitCands) {
        s_top_v[threadIdx.x] = -INFINITY;
        s_top_id[threadIdx.x] = INT32_MAX;
    }
    if (threadIdx.x == 0) {
        s_cand_cnt = 0u;
        s_kth_v = -INFINITY;
        s_kth_id = INT32_MAX;
    }
    __syncthreads();

    for (int base = 0; base < n; base += kBlock) {
        const int i = base + threadIdx.x;
        float v = -INFINITY;
        int32_t id = INT32_MAX;
        bool pass = false;
        if (i < n) {
            v = vals_t[i];
            id = ids_t[i];
            const float kv = s_kth_v;
            const int32_t kid = s_kth_id;
            pass = (v > kv) || (v == kv && id < kid);
        }
        if (__syncthreads_or(pass)) {
            if (pass) {
                const uint32_t p = atomicAdd(&s_cand_cnt, 1u);
                s_cand_v[p] = v;
                s_cand_id[p] = id;
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                const uint32_t cnt = s_cand_cnt;
                for (uint32_t c = 0; c < cnt; ++c) {
                    const float cv = s_cand_v[c];
                    const int32_t cid = s_cand_id[c];
                    const float kv = s_top_v[k_want - 1];
                    const int32_t kid = s_top_id[k_want - 1];
                    if (cv > kv || (cv == kv && cid < kid)) {
                        int pos = k_want - 1;
                        while (pos > 0) {
                            const float pv = s_top_v[pos - 1];
                            const int32_t pid = s_top_id[pos - 1];
                            if (cv > pv || (cv == pv && cid < pid)) {
                                s_top_v[pos] = pv;
                                s_top_id[pos] = pid;
                                --pos;
                            } else {
                                break;
                            }
                        }
                        s_top_v[pos] = cv;
                        s_top_id[pos] = cid;
                    }
                }
                s_cand_cnt = 0u;
                s_kth_v = s_top_v[k_want - 1];
                s_kth_id = s_top_id[k_want - 1];
            }
            __syncthreads();
        }
    }

    if (out_cands != nullptr && threadIdx.x < kLogitCands) {
        out_cands[static_cast<int64_t>(t) * kLogitCands + threadIdx.x] = {s_top_v[threadIdx.x], s_top_id[threadIdx.x]};
    }
    if (threadIdx.x == 0) {
        if (out_cands_nan != nullptr) out_cands_nan[t] = 0u;
        if (out_picks != nullptr) {
            MtpPick &pk = out_picks[t];
            pk.best = s_top_id[0];
            pk.best_v = s_top_v[0];
            pk.second_v = s_top_v[1];
            pk.nan = 0u;
            pk.p_top1 = (s_sum_exp > 0.0f && isfinite(s_sum_exp)) ? (1.0f / s_sum_exp) : 0.0f;
            for (int i = 0; i < 3; ++i) {
                pk.err[i] = router_err[i];
                pk.err[3 + i] = expert_err[i];
                pk.err[6 + i] = attn_err[i];
            }
            pk.emb = *emb_err;
        }
    }
}

struct WsLayout {
    size_t off_planes = 0;
    size_t off_prep = 0;
    size_t off_nan = 0;
    size_t off_thr_key = 0;
    size_t off_seeds = 0;
    size_t off_surv0 = 0;
    size_t off_surv0_cnt = 0;
    size_t off_surv1 = 0;
    size_t off_surv1_cnt = 0;
    size_t off_surv2 = 0;
    size_t off_surv2_cnt = 0;
    size_t off_overflow = 0;
    size_t off_exact_vals = 0;
    size_t off_exact_ids = 0;
    size_t off_u_miss = 0;
    size_t off_sub_z = 0;
    size_t off_sub_lo_rot = 0;
    size_t off_sub_lo_norm2 = 0;
    size_t off_sub_lo_sum = 0;
    size_t off_x_perp = 0;
    size_t total = 0;
};

WsLayout compute_ws_layout(int64_t T, int64_t K, int x_bits, int32_t s0, int32_t s1, int32_t s2, int64_t sub_R = 0,
                           int64_t sub_lo = 0) {
    WsLayout l;
    size_t cur = 0;
    auto alloc = [&](size_t bytes) {
        size_t o = align_up(cur);
        cur = o + bytes;
        return o;
    };
    const int64_t n_words = K / 32;
    l.off_planes = alloc(static_cast<size_t>(T * x_bits * n_words) * sizeof(uint32_t));
    l.off_prep = alloc(static_cast<size_t>(T) * sizeof(TokenPrep));
    l.off_nan = alloc(static_cast<size_t>(T) * sizeof(uint32_t));
    l.off_thr_key = alloc(static_cast<size_t>(T) * sizeof(uint32_t));
    l.off_seeds = alloc(static_cast<size_t>(T * kSeedMaxRows) * sizeof(SeedEntry));
    l.off_surv0 = alloc(static_cast<size_t>(T * s0) * sizeof(Surv0Entry));
    l.off_surv0_cnt = alloc(static_cast<size_t>(T) * sizeof(int32_t));
    l.off_surv1 = alloc(static_cast<size_t>(T * s1) * sizeof(Surv1Entry));
    l.off_surv1_cnt = alloc(static_cast<size_t>(T) * sizeof(int32_t));
    l.off_surv2 = alloc(static_cast<size_t>(T * s2) * sizeof(int32_t));
    l.off_surv2_cnt = alloc(static_cast<size_t>(T) * sizeof(int32_t));
    l.off_overflow = alloc(static_cast<size_t>(T) * sizeof(int32_t));
    l.off_exact_vals = alloc(static_cast<size_t>(T * s2) * sizeof(float));
    l.off_exact_ids = alloc(static_cast<size_t>(T * s2) * sizeof(int32_t));
    l.off_u_miss = alloc(static_cast<size_t>(T) * sizeof(float));
    if (sub_R > 0) {
        l.off_sub_z = alloc(static_cast<size_t>(T * sub_R) * sizeof(float));
        l.off_x_perp = alloc(static_cast<size_t>(T * K) * sizeof(float));
        if (sub_lo > 0) {
            l.off_sub_lo_rot = alloc(static_cast<size_t>(T * sub_lo) * sizeof(float));
            l.off_sub_lo_norm2 = alloc(static_cast<size_t>(T) * sizeof(float));
            l.off_sub_lo_sum = alloc(static_cast<size_t>(T) * sizeof(float));
        }
    }
    l.total = align_up(cur);
    return l;
}

int64_t pick_default_prefix(int64_t N_pad, int64_t K) {
    // Target <= 32 MiB MALL for Stage-0 prefix_bits (N_pad * P / 8 bytes).
    constexpr int64_t kTargetBytes = 32LL * 1024 * 1024;
    int64_t p_max = (kTargetBytes * 8) / N_pad;
    p_max = (p_max / kRotBlock) * kRotBlock;
    // Also prefer at least K/3..K/2 (for K=2048/2560/3072 -> 1024, fitting inside 32 MiB MALL).
    if (p_max < kRotBlock) p_max = kRotBlock;
    if (p_max > K) p_max = K;
    return p_max;
}

}  // namespace

void rabitq_rotate_host(float *v, int64_t K, const float *signs) {
    const int nb = static_cast<int>(K / kRotBlock);
    constexpr float kInvSqrt512 = 0.04419417382415922f;
    std::vector<float> tmp(static_cast<size_t>(K));
    for (int r = 0; r < kRotRounds; ++r) {
        const float *rs = signs + static_cast<int64_t>(r) * K;
        for (int64_t k = 0; k < K; ++k) v[k] *= rs[k];
        for (int b = 0; b < nb; ++b) {
            float *blk = v + b * kRotBlock;
            for (int step = 1; step < kRotBlock; step <<= 1) {
                for (int g = 0; g < kRotBlock; g += step * 2) {
                    for (int i = 0; i < step; ++i) {
                        const float a = blk[g + i];
                        const float c = blk[g + i + step];
                        blk[g + i] = a + c;
                        blk[g + i + step] = a - c;
                    }
                }
            }
            for (int i = 0; i < kRotBlock; ++i) {
                tmp[static_cast<size_t>(rot_perm_dst(b, i, nb))] = blk[i] * kInvSqrt512;
            }
        }
        std::memcpy(v, tmp.data(), static_cast<size_t>(K) * sizeof(float));
    }
}

void check_rabitq_subspace(const char *who, int64_t sub_R, int64_t sub_hi) {
    FAF_CHECK(sub_R >= 0 && sub_R <= 1024 && (sub_R % 32) == 0, who, ": bad sub_R=", sub_R,
              " (must be a multiple of 32 in [0, 1024])");
    FAF_CHECK(sub_hi >= 0 && sub_hi <= sub_R && (sub_hi % 32) == 0, who, ": bad sub_hi=", sub_hi,
              " (must be a multiple of 32 in [0, sub_R=", sub_R, "])");
    const int64_t sub_lo = sub_hi > 0 ? sub_R - sub_hi : 0;
    FAF_CHECK((sub_lo % kSubLoBlock) == 0, who, ": bad sub_lo = sub_R - sub_hi = ", sub_R, " - ", sub_hi, " = ", sub_lo,
              " (must be 0 or a multiple of ", kSubLoBlock, ")");
}

void check_rabitq_config(const char *who, int64_t K, const RabitqHeadConfig &cfg) {
    const int x_bits = cfg.use_dot8_k5 ? 5 : cfg.x_bits;
    FAF_CHECK(x_bits == 4 || x_bits == 5 || x_bits == 6 || x_bits == 8, who, ": bad x_bits=", x_bits,
              " (must be 4, 5, 6 or 8)");
    FAF_CHECK(std::isfinite(cfg.z) && cfg.z > 0.0f && std::isfinite(cfg.mag_tau) && cfg.mag_tau >= 0.0f, who,
              ": bad z=", cfg.z, " mag_tau=", cfg.mag_tau, " (must be finite, z > 0, mag_tau >= 0)");
    FAF_CHECK(cfg.mean_scale == 0.0f || (std::isfinite(cfg.mean_scale) && cfg.mean_scale > 0.0f && cfg.mean_scale <= 1.0f),
              who, ": bad mean_scale=", cfg.mean_scale);
    FAF_CHECK(cfg.prefix_dim <= 0 || (cfg.prefix_dim <= K && (cfg.prefix_dim % kRotBlock) == 0), who, ": bad prefix_dim=",
              cfg.prefix_dim, " (must be 0 = auto or a multiple of ", kRotBlock, " up to K=", K, ")");
}

size_t rabitq_head_bytes(int64_t N, int64_t K, const RabitqHeadConfig &cfg) {
    const int64_t N_pad = ((N + kBlock - 1) / kBlock) * kBlock;
    const int64_t P = (cfg.prefix_dim > 0) ? cfg.prefix_dim : pick_default_prefix(N_pad, K);
    const bool has_tail = P < K;
    int64_t row = P / 8 + 2 * sizeof(float4);                                          // prefix_bits, meta0, meta2
    if (has_tail) row += (K - P) / 8 + sizeof(float2) + sizeof(int32_t);               // tail_bits, meta1, c1_sum
    else row += P / 4;                                                                 // prefix_mag_rm
    if (has_tail || cfg.keep_mag_bits) row += K / 8;                                   // mag_bits
    int64_t fixed = kRotRounds * K * sizeof(float);                                    // rot_signs
    if (cfg.use_mean) fixed += K * sizeof(float);                                      // mean_vec
    if (cfg.use_col_scale || cfg.x_rms_hint != nullptr) fixed += K * sizeof(float);    // inv_col_scale
    if (cfg.sub_R > 0) {
        const int64_t sub_hi = cfg.sub_hi > 0 ? cfg.sub_hi : cfg.sub_R, sub_lo = cfg.sub_R - sub_hi;
        row += sub_hi + sizeof(float2);                                                // sub_q8, sub_meta
        fixed += cfg.sub_R * K * sizeof(uint16_t);                                     // sub_e_bf16
        if (sub_lo > 0) {
            row += sub_lo / 2 + sizeof(float2);                                        // sub_q4, sub_lo_meta
            fixed += kRotRounds * sub_lo * sizeof(float);                              // sub_lo_signs
        }
    }
    return static_cast<size_t>(N_pad * row + fixed);
}

RabitqHead build_rabitq_head(const Q8DeviceView &w_q8, const RabitqHeadConfig &cfg, int threads) {
    const char *fn = "build_rabitq_head";
    FAF_CHECK(w_q8.q && w_q8.scale && w_q8.minv, fn, ": null Q8DeviceView");
    FAF_CHECK(w_q8.layout == WeightLayout::RowMajor, fn, ": Q8 head must be RowMajor");
    FAF_CHECK(w_q8.N >= 1 && w_q8.K >= kRotBlock && w_q8.K <= 4096 && (w_q8.K % kRotBlock) == 0, fn, ": invalid N=",
              w_q8.N, " K=", w_q8.K, " (must be multiple of 512 in [512, 4096])");
    FAF_CHECK(w_q8.K % w_q8.G == 0 && w_q8.G >= 1, fn, ": invalid G=", w_q8.G);
    check_rabitq_config(fn, w_q8.K, cfg);
    const int eff_x_bits = cfg.use_dot8_k5 ? 5 : cfg.x_bits;
    const bool eff_use_col = cfg.use_col_scale || (cfg.x_rms_hint != nullptr);
    FAF_CHECK(threads >= 1 && threads <= 64, fn, ": bad threads=", threads);

    const int64_t N = w_q8.N;
    const int64_t K = w_q8.K;
    const int64_t N_pad = ((N + kBlock - 1) / kBlock) * kBlock;
    const int64_t P = (cfg.prefix_dim > 0) ? cfg.prefix_dim : pick_default_prefix(N_pad, K);
    const int64_t sub_R = cfg.sub_R;
    const int64_t sub_hi = (sub_R > 0) ? ((cfg.sub_hi > 0) ? cfg.sub_hi : sub_R) : 0;
    const int64_t sub_lo = sub_R - sub_hi;
    if (sub_R != 0 || cfg.sub_hi != 0) {
        check_rabitq_subspace(fn, sub_R, cfg.sub_hi);
    }
    if (sub_R > 0) {
        FAF_CHECK(cfg.sub_e_bf16 != nullptr && sub_R < K, fn, ": sub_R=", sub_R, " needs a basis and K > sub_R, K=", K);
    }
    std::vector<float> h_sub_E;
    std::vector<float> h_sub_lo_signs;
    if (sub_R > 0) {
        h_sub_E.resize(static_cast<size_t>(sub_R * K));
        for (size_t i = 0; i < h_sub_E.size(); ++i) h_sub_E[i] = faf::bf16_bits_to_f32(cfg.sub_e_bf16[i]);
        if (sub_lo > 0) {
            h_sub_lo_signs.resize(static_cast<size_t>(kRotRounds * sub_lo));
            const uint64_t lseed = cfg.seed ^ kSubLoSeedXor;
            for (int r = 0; r < kRotRounds; ++r) {
                for (int64_t k = 0; k < sub_lo; ++k) {
                    const uint32_t rnd = splitmix32(lseed ^ (static_cast<uint64_t>(r) * 0x9E3779B97F4A7C15ull) ^
                                                    (static_cast<uint64_t>(k) * 0xBF58476D1CE4E5B9ull));
                    h_sub_lo_signs[static_cast<size_t>(r * sub_lo + k)] = (rnd & 1u) ? 1.0f : -1.0f;
                }
            }
        }
    }

    // Pull Q8 head to host once (load-time only).
    const int64_t gpr = K / w_q8.G;
    std::vector<uint8_t> h_q(static_cast<size_t>(N * K));
    std::vector<uint16_t> h_s(static_cast<size_t>(N * gpr));
    std::vector<uint16_t> h_m(static_cast<size_t>(N * gpr));
    FAF_HIP_CHECK(hipMemcpy(h_q.data(), w_q8.q, h_q.size(), hipMemcpyDeviceToHost), fn, ": copy Q8 q");
    FAF_HIP_CHECK(hipMemcpy(h_s.data(), w_q8.scale, h_s.size() * 2, hipMemcpyDeviceToHost), fn, ": copy Q8 scale");
    FAF_HIP_CHECK(hipMemcpy(h_m.data(), w_q8.minv, h_m.size() * 2, hipMemcpyDeviceToHost), fn, ": copy Q8 minv");

    // Deterministic rotation signs [3][K].
    std::vector<float> h_signs(static_cast<size_t>(kRotRounds * K));
    for (int r = 0; r < kRotRounds; ++r) {
        for (int64_t k = 0; k < K; ++k) {
            const uint32_t rnd = splitmix32(cfg.seed ^ (static_cast<uint64_t>(r) * 0x9E3779B97F4A7C15ull) ^
                                            (static_cast<uint64_t>(k) * 0xBF58476D1CE4E5B9ull));
            h_signs[static_cast<size_t>(r * K + k)] = (rnd & 1u) ? 1.0f : -1.0f;
        }
    }

    auto decode_row = [&](int64_t row, float *out) {
        const uint8_t *qr = h_q.data() + row * K;
        const uint16_t *sr = h_s.data() + row * gpr;
        const uint16_t *mr = h_m.data() + row * gpr;
        for (int64_t gi = 0; gi < gpr; ++gi) {
            const float sc = faf::bf16_bits_to_f32(sr[gi]);
            const float mn = faf::bf16_bits_to_f32(mr[gi]);
            const int64_t k0 = gi * w_q8.G;
            for (int64_t i = 0; i < w_q8.G; ++i) {
                out[k0 + i] = static_cast<float>(qr[k0 + i]) * sc + mn;
            }
        }
    };

    // Optional column scaling (from W itself — zero calibration corpus needed) & mean row vector.
    std::vector<float> h_col(static_cast<size_t>(K), 1.0f);
    std::vector<float> h_inv_col(static_cast<size_t>(K), 1.0f);
    std::vector<float> h_mean(static_cast<size_t>(K), 0.0f);
    if (eff_use_col || cfg.use_mean) {
        std::vector<std::vector<double>> t_mean(static_cast<size_t>(threads), std::vector<double>(static_cast<size_t>(K), 0.0));
        std::vector<std::vector<double>> t_sq(static_cast<size_t>(threads), std::vector<double>(static_cast<size_t>(K), 0.0));
        std::vector<std::thread> workers;
        for (int ti = 0; ti < threads; ++ti) {
            workers.emplace_back([&, ti]() {
                const int64_t r0 = (N * ti) / threads;
                const int64_t r1 = (N * (ti + 1)) / threads;
                std::vector<float> row(static_cast<size_t>(K));
                auto &tm = t_mean[static_cast<size_t>(ti)];
                auto &ts = t_sq[static_cast<size_t>(ti)];
                for (int64_t r = r0; r < r1; ++r) {
                    decode_row(r, row.data());
                    if (sub_R > 0) {
                        for (int64_t j = 0; j < sub_R; ++j) {
                            double d = 0.0;
                            const float *ej = h_sub_E.data() + j * K;
                            for (int64_t k = 0; k < K; ++k) d += row[static_cast<size_t>(k)] * ej[k];
                            const float cf = static_cast<float>(d);
                            for (int64_t k = 0; k < K; ++k) row[static_cast<size_t>(k)] -= cf * ej[k];
                        }
                    }
                    for (int64_t k = 0; k < K; ++k) {
                        const double v = row[static_cast<size_t>(k)];
                        if (cfg.use_mean) tm[static_cast<size_t>(k)] += v;
                        if (eff_use_col) ts[static_cast<size_t>(k)] += v * v;
                    }
                }
            });
        }
        for (auto &w : workers) w.join();
        if (eff_use_col) {
            if (cfg.x_rms_hint != nullptr) {
                // SmoothQuant diagonal pre-scaling: col[i] = clamp(sqrt(rms(x_i) / rms(w_i)), 1/32, 32), median-normalized.
                std::vector<double> raw_col(static_cast<size_t>(K), 1.0);
                std::vector<double> finite_vals;
                finite_vals.reserve(static_cast<size_t>(K));
                for (int64_t k = 0; k < K; ++k) {
                    double sq = 0.0;
                    for (int ti = 0; ti < threads; ++ti) sq += t_sq[static_cast<size_t>(ti)][static_cast<size_t>(k)];
                    const double wrms = std::sqrt(std::max(1e-12, sq / static_cast<double>(N)));
                    const double xrms = static_cast<double>(cfg.x_rms_hint[k]);
                    if (std::isfinite(xrms) && xrms > 0.0 && std::isfinite(wrms) && wrms > 0.0) {
                        const double c = std::sqrt(xrms / wrms);
                        raw_col[static_cast<size_t>(k)] = c;
                        finite_vals.push_back(c);
                    }
                }
                double med = 1.0;
                if (!finite_vals.empty()) {
                    std::nth_element(finite_vals.begin(), finite_vals.begin() + finite_vals.size() / 2, finite_vals.end());
                    med = finite_vals[finite_vals.size() / 2];
                    if (!std::isfinite(med) || med <= 0.0) med = 1.0;
                }
                for (int64_t k = 0; k < K; ++k) {
                    double sc = std::isfinite(raw_col[static_cast<size_t>(k)]) ? (raw_col[static_cast<size_t>(k)] / med) : 1.0;
                    sc = std::max(1.0 / 32.0, std::min(32.0, sc));
                    if (!std::isfinite(sc) || sc <= 0.0) sc = 1.0;
                    h_col[static_cast<size_t>(k)] = static_cast<float>(sc);
                    h_inv_col[static_cast<size_t>(k)] = static_cast<float>(1.0 / sc);
                }
            } else {
                for (int64_t k = 0; k < K; ++k) {
                    double sq = 0.0;
                    for (int ti = 0; ti < threads; ++ti) sq += t_sq[static_cast<size_t>(ti)][static_cast<size_t>(k)];
                    const double rms = std::sqrt(std::max(1e-12, sq / static_cast<double>(N)));
                    const float sc = static_cast<float>(1.0 / rms);
                    h_col[static_cast<size_t>(k)] = sc;
                    h_inv_col[static_cast<size_t>(k)] = 1.0f / sc;
                }
            }
        }
        if (cfg.use_mean) {
            double mn2 = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                double s = 0.0;
                for (int ti = 0; ti < threads; ++ti) s += t_mean[static_cast<size_t>(ti)][static_cast<size_t>(k)];
                const double m = (s / static_cast<double>(N)) * static_cast<double>(h_col[static_cast<size_t>(k)]);
                h_mean[static_cast<size_t>(k)] = static_cast<float>(m);
                mn2 += m * m;
            }
            const double mn = std::sqrt(mn2);
            // Mean subtraction vector computed (no debug stdout).
            if (mn > 1e-12) {
                for (int64_t k = 0; k < K; ++k) h_mean[static_cast<size_t>(k)] = static_cast<float>(h_mean[static_cast<size_t>(k)] / mn);
            } else {
                std::fill(h_mean.begin(), h_mean.end(), 0.0f);
            }
        }
    }

    const int64_t n_blocks = N_pad / kBlock;
    const int64_t p_chunks = P / 128;
    const int64_t p_words = P / 32;
    const int64_t n_words = K / 32;
    const int64_t tail_words = n_words - p_words;

    const bool has_tail = (P < K);
    std::vector<uint4> h_prefix(static_cast<size_t>(n_blocks * p_chunks * kBlock), make_uint4(0u, 0u, 0u, 0u));
    std::vector<uint32_t> h_tail(has_tail ? static_cast<size_t>(N_pad * tail_words) : 0, 0u);
    std::vector<uint32_t> h_mag(static_cast<size_t>(N_pad * n_words), 0u);
    std::vector<uint4> h_pm_rm(!has_tail ? static_cast<size_t>(N_pad * p_chunks * 2) : 0, make_uint4(0u, 0u, 0u, 0u));
    std::vector<float4> h_meta0(static_cast<size_t>(N_pad), make_float4(0.0f, 0.0f, 0.0f, 0.0f));
    std::vector<float4> h_meta2(static_cast<size_t>(N_pad), make_float4(0.0f, 0.0f, static_cast<float>(K), 0.0f));
    std::vector<float2> h_meta1(has_tail ? static_cast<size_t>(N_pad) : 0, make_float2(0.0f, 0.0f));
    std::vector<int32_t> h_c1_sum(has_tail ? static_cast<size_t>(N_pad) : 0, 0);
    std::vector<uint4> h_sub_q8(sub_hi > 0 ? static_cast<size_t>(n_blocks * (sub_hi / 16) * kBlock) : 0,
                                make_uint4(0u, 0u, 0u, 0u));
    std::vector<float2> h_sub_meta(sub_hi > 0 ? static_cast<size_t>(N_pad) : 0, make_float2(0.0f, 0.0f));
    std::vector<uint4> h_sub_q4(sub_lo > 0 ? static_cast<size_t>(n_blocks * (sub_lo / 32) * kBlock) : 0,
                                make_uint4(0u, 0u, 0u, 0u));
    std::vector<float2> h_sub_lo_meta(sub_lo > 0 ? static_cast<size_t>(N_pad) : 0, make_float2(0.0f, 0.0f));

    {
        std::vector<std::thread> workers;
        for (int ti = 0; ti < threads; ++ti) {
            workers.emplace_back([&, ti]() {
                const int64_t r0 = (N * ti) / threads;
                const int64_t r1 = (N * (ti + 1)) / threads;
                std::vector<float> v(static_cast<size_t>(K));
                std::vector<double> vd(static_cast<size_t>(K));
                std::vector<float> c_sub(static_cast<size_t>(std::max<int64_t>(sub_R, 1)));
                std::vector<int8_t> q_sub(static_cast<size_t>(std::max<int64_t>(sub_R, 1)));
                for (int64_t r = r0; r < r1; ++r) {
                    decode_row(r, v.data());
                    if (sub_R > 0) {
                        // Exact orthogonal subspace deflation in FP64 (avoids O(R * eps_f32) drift):
                        // w = w_perp + E^T c_MGS.
                        for (int64_t k = 0; k < K; ++k) vd[static_cast<size_t>(k)] = static_cast<double>(v[static_cast<size_t>(k)]);
                        for (int64_t j = 0; j < sub_R; ++j) {
                            double d = 0.0;
                            const float *ej = h_sub_E.data() + j * K;
                            for (int64_t k = 0; k < K; ++k) d += vd[static_cast<size_t>(k)] * static_cast<double>(ej[k]);
                            c_sub[static_cast<size_t>(j)] = static_cast<float>(d);
                            for (int64_t k = 0; k < K; ++k) vd[static_cast<size_t>(k)] -= d * static_cast<double>(ej[k]);
                        }
                        // Fold E w_perp into c_sub so w_perp . (x - E^T E x) + (c_MGS + E w_perp) . (E x) == w . x
                        // holds algebraically even when BF16 E is not strictly orthonormal (E E^T != I)!
                        for (int64_t j = 0; j < sub_R; ++j) {
                            double corr = 0.0;
                            const float *ej = h_sub_E.data() + j * K;
                            for (int64_t k = 0; k < K; ++k) corr += vd[static_cast<size_t>(k)] * static_cast<double>(ej[k]);
                            c_sub[static_cast<size_t>(j)] += static_cast<float>(corr);
                        }
                        for (int64_t k = 0; k < K; ++k) v[static_cast<size_t>(k)] = static_cast<float>(vd[static_cast<size_t>(k)]);
                        float cmax_hi = 0.0f;
                        for (int64_t j = 0; j < sub_hi; ++j) cmax_hi = std::max(cmax_hi, std::abs(c_sub[static_cast<size_t>(j)]));
                        const int64_t blk = r / kBlock;
                        const int64_t lr = r % kBlock;
                        if (sub_hi > 0) {
                            const float sc = (cmax_hi > 0.0f) ? (cmax_hi / 127.0f) : 0.0f;
                            const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                            double en2 = 0.0;
                            for (int64_t j = 0; j < sub_hi; ++j) {
                                const float cf = c_sub[static_cast<size_t>(j)];
                                int qi = (sc > 0.0f) ? static_cast<int>(std::lrint(cf * inv_sc)) : 0;
                                qi = std::max(-127, std::min(127, qi));
                                q_sub[static_cast<size_t>(j)] = static_cast<int8_t>(qi);
                                const double diff = static_cast<double>(cf) - static_cast<double>(qi) * sc;
                                en2 += diff * diff;
                            }
                            const int64_t n_ch16 = sub_hi / 16;
                            for (int64_t ch = 0; ch < n_ch16; ++ch) {
                                uint32_t pw[4] = {};
                                for (int w = 0; w < 4; ++w) {
                                    const int64_t j0 = ch * 16 + w * 4;
                                    const uint32_t b0 = static_cast<uint8_t>(q_sub[static_cast<size_t>(j0 + 0)]);
                                    const uint32_t b1 = static_cast<uint8_t>(q_sub[static_cast<size_t>(j0 + 1)]);
                                    const uint32_t b2 = static_cast<uint8_t>(q_sub[static_cast<size_t>(j0 + 2)]);
                                    const uint32_t b3 = static_cast<uint8_t>(q_sub[static_cast<size_t>(j0 + 3)]);
                                    pw[w] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                                }
                                h_sub_q8[static_cast<size_t>((blk * n_ch16 + ch) * kBlock + lr)] =
                                    make_uint4(pw[0], pw[1], pw[2], pw[3]);
                            }
                            h_sub_meta[static_cast<size_t>(r)] = make_float2(sc, static_cast<float>(std::sqrt(en2)));
                        }
                        if (sub_lo > 0) {
                            float *clo = c_sub.data() + sub_hi;
                            rabitq_rotate64_host(clo, sub_lo, h_sub_lo_signs.data());
                            double vn2_l = 0.0;
                            for (int64_t j = 0; j < sub_lo; ++j) vn2_l += static_cast<double>(clo[j]) * clo[j];
                            const double rms_l = std::sqrt(vn2_l / static_cast<double>(sub_lo));
                            const float sc_l = static_cast<float>((2.5 * rms_l) / 7.5);
                            const float inv_sc_l = (sc_l > 0.0f) ? (1.0f / sc_l) : 0.0f;
                            double qv = 0.0, qq = 0.0;
                            const int64_t n_ch32 = sub_lo / 32;
                            for (int64_t ch = 0; ch < n_ch32; ++ch) {
                                uint32_t pks[4] = {};
                                for (int w = 0; w < 4; ++w) {
                                    uint32_t pk = 0u;
                                    for (int s = 0; s < 8; ++s) {
                                        const int64_t j = ch * 32 + w * 8 + s;
                                        int u = 8;
                                        if (sc_l > 0.0f) {
                                            const float qf = std::max(-7.5f, std::min(7.5f, std::rint(clo[j] * inv_sc_l - 0.5f) + 0.5f));
                                            u = std::max(0, std::min(15, static_cast<int>(qf + 7.5f)));
                                        }
                                        const double qd = static_cast<double>(u) - 7.5;
                                        qv += qd * static_cast<double>(clo[j]);
                                        qq += qd * qd;
                                        pk |= (static_cast<uint32_t>(u) << (s * 4));
                                    }
                                    pks[w] = pk;
                                }
                                h_sub_q4[static_cast<size_t>((blk * n_ch32 + ch) * kBlock + lr)] =
                                    make_uint4(pks[0], pks[1], pks[2], pks[3]);
                            }
                            const double f_lo = (qv > 1e-12) ? (vn2_l / qv) : 0.0;
                            const double e_lo = (qv > 1e-12) ? std::sqrt(std::max(0.0, f_lo * f_lo * qq - vn2_l))
                                                             : std::sqrt(vn2_l);
                            h_sub_lo_meta[static_cast<size_t>(r)] = make_float2(static_cast<float>(f_lo), static_cast<float>(e_lo));
                        }
                    }
                    if (eff_use_col) {
                        for (int64_t k = 0; k < K; ++k) v[static_cast<size_t>(k)] *= h_col[static_cast<size_t>(k)];
                    }
                    double al = 0.0;
                    if (cfg.use_mean) {
                        for (int64_t k = 0; k < K; ++k) al += static_cast<double>(v[static_cast<size_t>(k)]) * h_mean[static_cast<size_t>(k)];
                        const float m_coeff = (cfg.mean_scale > 0.0f) ? (cfg.mean_scale - 1.0f) : -1.0f;
                        const float shift = static_cast<float>(al) * m_coeff;
                        for (int64_t k = 0; k < K; ++k) v[static_cast<size_t>(k)] += shift * h_mean[static_cast<size_t>(k)];
                    }
                    const float alpha_r = (cfg.mean_scale > 0.0f) ? 0.0f : static_cast<float>(al);

                    rabitq_rotate_host(v.data(), K, h_signs.data());

                    double vn2 = 0.0, c0v = 0.0, c1v = 0.0;
                    int32_t c0s = 0, c1s = 0;
                    for (int64_t k = 0; k < K; ++k) {
                        const double vk = v[static_cast<size_t>(k)];
                        vn2 += vk * vk;
                        const bool sgn = (vk >= 0.0);
                        const double av = std::abs(vk);
                        c1v += av;
                        c1s += sgn ? 1 : -1;
                        if (k < P) {
                            c0v += av;
                            c0s += sgn ? 1 : -1;
                        }
                    }

                    // Store prefix signs coalesced: [blk][chunk][local_r].
                    const int64_t blk = r / kBlock;
                    const int64_t lr = r % kBlock;
                    for (int64_t ch = 0; ch < p_chunks; ++ch) {
                        uint32_t sw[4] = {};
                        for (int sub = 0; sub < 4; ++sub) {
                            uint32_t w = 0u;
                            const int64_t k0 = (ch * 4 + sub) * 32;
                            for (int b = 0; b < 32; ++b) {
                                if (v[static_cast<size_t>(k0 + b)] >= 0.0f) w |= (1u << b);
                            }
                            sw[sub] = w;
                        }
                        h_prefix[static_cast<size_t>((blk * p_chunks + ch) * kBlock + lr)] =
                            make_uint4(sw[0], sw[1], sw[2], sw[3]);
                    }
                    // Store tail signs row-major: [r][tail_words].
                    for (int64_t ti_w = 0; ti_w < tail_words; ++ti_w) {
                        uint32_t w = 0u;
                        const int64_t k0 = (p_words + ti_w) * 32;
                        for (int b = 0; b < 32; ++b) {
                            if (v[static_cast<size_t>(k0 + b)] >= 0.0f) w |= (1u << b);
                        }
                        h_tail[static_cast<size_t>(r * tail_words + ti_w)] = w;
                    }

                    // 2nd magnitude bit: |v_k| >= mag_tau * rms_v.
                    const double rms_v = std::sqrt(vn2 / static_cast<double>(K));
                    const float thr_mag = static_cast<float>(cfg.mag_tau * rms_v);
                    double c2v = 0.0, c2n2 = 0.0;
                    int32_t c2s = 0;
                    for (int64_t wi = 0; wi < n_words; ++wi) {
                        uint32_t mw = 0u;
                        const int64_t k0 = wi * 32;
                        for (int b = 0; b < 32; ++b) {
                            const float vk = v[static_cast<size_t>(k0 + b)];
                            const bool sgn = (vk >= 0.0f);
                            const bool mag = (std::abs(vk) >= thr_mag);
                            if (mag) mw |= (1u << b);
                            const int c2 = (sgn ? 1 : -1) * (mag ? 3 : 1);
                            c2v += static_cast<double>(c2) * static_cast<double>(vk);
                            c2n2 += static_cast<double>(c2 * c2);
                            c2s += c2;
                        }
                        h_mag[static_cast<size_t>(r * n_words + wi)] = mw;
                    }
                    if (!has_tail) {
                        for (int64_t ch = 0; ch < p_chunks; ++ch) {
                            const uint4 pv = h_prefix[static_cast<size_t>((blk * p_chunks + ch) * kBlock + lr)];
                            const uint32_t *mp = h_mag.data() + static_cast<size_t>(r * n_words + ch * 4);
                            h_pm_rm[static_cast<size_t>((r * p_chunks + ch) * 2)] = pv;
                            h_pm_rm[static_cast<size_t>((r * p_chunks + ch) * 2 + 1)] = make_uint4(mp[0], mp[1], mp[2], mp[3]);
                        }
                    }

                    // Exact orthogonal scaling factors f_s = ||v||^2 / (c_s . v), ||e_s|| = sqrt(f_s^2 ||c_s||^2 - ||v||^2).
                    const double vn_norm = std::sqrt(vn2);
                    const double f0 = (c0v > 1e-12) ? (vn2 / c0v) : 0.0;
                    const double e0 = (c0v > 1e-12) ? std::sqrt(std::max(0.0, f0 * f0 * static_cast<double>(P) - vn2)) : vn_norm;
                    const double f1 = (c1v > 1e-12) ? (vn2 / c1v) : 0.0;
                    const double e1 = (c1v > 1e-12) ? std::sqrt(std::max(0.0, f1 * f1 * static_cast<double>(K) - vn2)) : vn_norm;
                    const double f2 = (c2v > 1e-12) ? (vn2 / c2v) : 0.0;
                    const double e2 = (c2v > 1e-12) ? std::sqrt(std::max(0.0, f2 * f2 * c2n2 - vn2)) : vn_norm;

                    h_meta0[static_cast<size_t>(r)] = make_float4(static_cast<float>(f0), static_cast<float>(e0),
                                                                  alpha_r, static_cast<float>(c0s));
                    h_meta2[static_cast<size_t>(r)] = make_float4(static_cast<float>(f2), static_cast<float>(e2),
                                                                  static_cast<float>(c2n2), static_cast<float>(c2s));
                    if (has_tail) {
                        h_meta1[static_cast<size_t>(r)] = make_float2(static_cast<float>(f1), static_cast<float>(e1));
                        h_c1_sum[static_cast<size_t>(r)] = c1s;
                    }
                }
            });
        }
        for (auto &w : workers) w.join();
    }

    RabitqHead out;
    out.N = N;
    out.N_pad = N_pad;
    out.K = K;
    out.P = P;
    out.x_bits = eff_x_bits;
    out.z = cfg.z;
    out.use_mean = cfg.use_mean;
    out.mean_scale = cfg.mean_scale;
    out.use_col_scale = eff_use_col;
    out.use_dot8_k5 = cfg.use_dot8_k5;
    out.seed = cfg.seed;

    out.prefix_bits = DeviceBuffer<uint4>::from_host(h_prefix, "rabitq.prefix_bits");
    if (!h_tail.empty()) out.tail_bits = DeviceBuffer<uint32_t>::from_host(h_tail, "rabitq.tail_bits");
    if (has_tail || cfg.keep_mag_bits) out.mag_bits = DeviceBuffer<uint32_t>::from_host(h_mag, "rabitq.mag_bits");
    if (!h_pm_rm.empty()) out.prefix_mag_rm = DeviceBuffer<uint4>::from_host(h_pm_rm, "rabitq.prefix_mag_rm");
    out.meta0 = DeviceBuffer<float4>::from_host(h_meta0, "rabitq.meta0");
    out.meta2 = DeviceBuffer<float4>::from_host(h_meta2, "rabitq.meta2");
    if (has_tail) {
        out.meta1 = DeviceBuffer<float2>::from_host(h_meta1, "rabitq.meta1");
        out.c1_sum = DeviceBuffer<int32_t>::from_host(h_c1_sum, "rabitq.c1_sum");
    }
    if (cfg.use_mean) out.mean_vec = DeviceBuffer<float>::from_host(h_mean, "rabitq.mean");
    if (eff_use_col) out.inv_col_scale = DeviceBuffer<float>::from_host(h_inv_col, "rabitq.inv_col");
    out.rot_signs = DeviceBuffer<float>::from_host(h_signs, "rabitq.rot_signs");
    out.sub_R = sub_R;
    out.sub_hi = sub_hi;
    out.sub_lo = sub_lo;
    if (sub_R > 0) {
        std::vector<uint16_t> h_e_copy(cfg.sub_e_bf16, cfg.sub_e_bf16 + static_cast<size_t>(sub_R * K));
        out.sub_e_bf16 = DeviceBuffer<uint16_t>::from_host(h_e_copy, "rabitq.sub_e");
        if (sub_hi > 0) {
            out.sub_q8 = DeviceBuffer<uint4>::from_host(h_sub_q8, "rabitq.sub_q8");
            out.sub_meta = DeviceBuffer<float2>::from_host(h_sub_meta, "rabitq.sub_meta");
        }
        if (sub_lo > 0) {
            out.sub_q4 = DeviceBuffer<uint4>::from_host(h_sub_q4, "rabitq.sub_q4");
            out.sub_lo_meta = DeviceBuffer<float2>::from_host(h_sub_lo_meta, "rabitq.sub_lo_meta");
            out.sub_lo_signs = DeviceBuffer<float>::from_host(h_sub_lo_signs, "rabitq.sub_lo_signs");
        }
    }

    out.bytes = rabitq_head_bytes(N, K, cfg);
    return out;
}

size_t rabitq_workspace_bytes(int64_t max_T, int64_t /*N_pad*/, int64_t K, int x_bits, int32_t surv0_cap,
                              int32_t surv1_cap, int32_t surv2_cap, int64_t sub_R, int64_t sub_lo) {
    FAF_CHECK(max_T >= 1 && max_T <= kRabitqMaxBatchT && K >= kRotBlock && (K % kRotBlock) == 0,
              "rabitq_workspace_bytes: invalid dims T=", max_T, " K=", K);
    return compute_ws_layout(max_T, K, x_bits, surv0_cap, surv1_cap, surv2_cap, sub_R, sub_lo).total;
}

RabitqShortlist rabitq_shortlist(const void *ws, int64_t T, int64_t /*N_pad*/, int64_t K, int x_bits,
                                 int32_t surv0_cap, int32_t surv1_cap, int32_t surv2_cap, int64_t sub_R,
                                 int64_t sub_lo) {
    const WsLayout l = compute_ws_layout(T, K, x_bits, surv0_cap, surv1_cap, surv2_cap, sub_R, sub_lo);
    const auto *base = static_cast<const uint8_t *>(ws);
    RabitqShortlist s;
    s.vals = reinterpret_cast<const float *>(base + l.off_exact_vals);
    s.ids = reinterpret_cast<const int32_t *>(base + l.off_exact_ids);
    s.cnt = reinterpret_cast<const int32_t *>(base + l.off_surv2_cnt);
    s.u_miss = reinterpret_cast<const float *>(base + l.off_u_miss);
    s.nan = reinterpret_cast<const uint32_t *>(base + l.off_nan);
    return s;
}

RabitqHeadStats rabitq_stats(const void *ws, int64_t T, int64_t /*N_pad*/, int64_t K, int x_bits,
                             int32_t surv0_cap, int32_t surv1_cap, int32_t surv2_cap, int64_t sub_R, int64_t sub_lo) {
    const WsLayout l = compute_ws_layout(T, K, x_bits, surv0_cap, surv1_cap, surv2_cap, sub_R, sub_lo);
    const auto *base = static_cast<const uint8_t *>(ws);
    RabitqHeadStats st;
    st.surv0_cnt = reinterpret_cast<const int32_t *>(base + l.off_surv0_cnt);
    st.surv1_cnt = reinterpret_cast<const int32_t *>(base + l.off_surv1_cnt);
    st.surv2_cnt = reinterpret_cast<const int32_t *>(base + l.off_surv2_cnt);
    st.overflow = reinterpret_cast<const int32_t *>(base + l.off_overflow);
    return st;
}

void rabitq_head_forward(const void *x_bf16, const RabitqHead &h, const Q8DeviceView &w_q8, int64_t T,
                         int64_t n_valid, int32_t k_thr, float margin, const float *inv_T_dev,
                         const uint32_t *router_err, const uint32_t *expert_err, const uint32_t *attn_err,
                         const EmbeddingError *emb_err, LogitCand *out_cands, uint32_t *out_cands_nan,
                         MtpPick *out_picks, void *ws, size_t ws_bytes, hipStream_t stream, float *out_u_miss,
                         const LogitsLora *lora, int32_t surv0_cap, int32_t surv1_cap, int32_t surv2_cap,
                         int32_t seed_clamp_k) {
    const char *fn = "rabitq_head_forward";
    FAF_CHECK(x_bf16 && h.valid() && w_q8.q && ws, fn, ": null pointer");
    FAF_CHECK(w_q8.layout == WeightLayout::RowMajor, fn, ": Q8 head must be RowMajor");
    FAF_CHECK(T >= 1 && T <= kRabitqMaxBatchT && n_valid >= 1 && n_valid <= h.N, fn, ": bad T/n_valid");
    FAF_CHECK(k_thr >= 1 && k_thr <= kSeedMaxRows, fn, ": bad k_thr=", k_thr);
    FAF_CHECK(w_q8.N == h.N && w_q8.K == h.K, fn, ": Q8 shape mismatch");
    FAF_CHECK(surv0_cap >= 1 && surv1_cap >= 1 && surv2_cap >= 1, fn, ": invalid surv caps");
    FAF_CHECK(lora == nullptr, fn, ": LoRA not yet supported directly in rabitq_head_forward");
    FAF_CHECK(out_cands != nullptr || out_picks != nullptr, fn, ": output required");
    if (out_picks != nullptr) {
        FAF_CHECK(inv_T_dev && router_err && expert_err && attn_err && emb_err, fn,
                    ": inv_T_dev and error slots required for out_picks");
    }

    const WsLayout l = compute_ws_layout(T, h.K, h.x_bits, surv0_cap, surv1_cap, surv2_cap, h.sub_R, h.sub_lo);
    FAF_CHECK(ws_bytes >= l.total, fn, ": workspace ", ws_bytes, " < ", l.total);

    auto *base = static_cast<uint8_t *>(ws);
    auto *planes = reinterpret_cast<uint32_t *>(base + l.off_planes);
    auto *preps = reinterpret_cast<TokenPrep *>(base + l.off_prep);
    auto *row_nan = reinterpret_cast<uint32_t *>(base + l.off_nan);
    auto *thr_key = reinterpret_cast<uint32_t *>(base + l.off_thr_key);
    auto *seeds = reinterpret_cast<SeedEntry *>(base + l.off_seeds);
    auto *surv0 = reinterpret_cast<Surv0Entry *>(base + l.off_surv0);
    auto *surv0_cnt = reinterpret_cast<int32_t *>(base + l.off_surv0_cnt);
    auto *surv1 = reinterpret_cast<Surv1Entry *>(base + l.off_surv1);
    auto *surv1_cnt = reinterpret_cast<int32_t *>(base + l.off_surv1_cnt);
    auto *surv2 = reinterpret_cast<int32_t *>(base + l.off_surv2);
    auto *surv2_cnt = reinterpret_cast<int32_t *>(base + l.off_surv2_cnt);
    auto *overflow = reinterpret_cast<int32_t *>(base + l.off_overflow);
    auto *exact_vals = reinterpret_cast<float *>(base + l.off_exact_vals);
    auto *exact_ids = reinterpret_cast<int32_t *>(base + l.off_exact_ids);
    auto *u_miss = out_u_miss ? out_u_miss : reinterpret_cast<float *>(base + l.off_u_miss);
    float *sub_z = (h.sub_R > 0) ? reinterpret_cast<float *>(base + l.off_sub_z) : nullptr;
    float *x_perp = (h.sub_R > 0) ? reinterpret_cast<float *>(base + l.off_x_perp) : nullptr;
    float *sub_lo_rot = (h.sub_lo > 0) ? reinterpret_cast<float *>(base + l.off_sub_lo_rot) : nullptr;
    float *sub_lo_norm2 = (h.sub_lo > 0) ? reinterpret_cast<float *>(base + l.off_sub_lo_norm2) : nullptr;
    float *sub_lo_sum = (h.sub_lo > 0) ? reinterpret_cast<float *>(base + l.off_sub_lo_sum) : nullptr;
    const uint4 *sub_q8_p = (h.sub_hi > 0) ? h.sub_q8.get() : nullptr;
    const float2 *sub_meta_p = (h.sub_hi > 0) ? h.sub_meta.get() : nullptr;
    const uint4 *sub_q4_p = (h.sub_lo > 0) ? h.sub_q4.get() : nullptr;
    const float2 *sub_lo_meta_p = (h.sub_lo > 0) ? h.sub_lo_meta.get() : nullptr;
    const uint16_t *sub_e_p = (h.sub_R > 0) ? h.sub_e_bf16.get() : nullptr;

    const float *mean_p = h.use_mean ? h.mean_vec.get() : nullptr;
    const float *icol_p = h.use_col_scale ? h.inv_col_scale.get() : nullptr;
    const uint32_t *tail_p = (h.P < h.K) ? h.tail_bits.get() : nullptr;
    const float2 *meta1_p = (h.P < h.K) ? h.meta1.get() : nullptr;
    const int32_t *c1_sum_p = (h.P < h.K) ? h.c1_sum.get() : nullptr;
    const int64_t n_blocks = h.N_pad / kBlock;
    const int64_t n_blocks_valid = (n_valid + kBlock - 1) / kBlock;
    const bool use_clamp = (seed_clamp_k > 0 && k_thr <= 1);
    const bool update_lb = (k_thr <= 1);
    const int64_t want_shards = use_clamp ? kSeedShards : (update_lb ? ((margin < 0.0f) ? 128 : 32) : kSeedShards);
    const int32_t eff_shards = static_cast<int32_t>(std::min<int64_t>(want_shards, n_blocks_valid));
    const int32_t seeds_per_shard = (use_clamp || !update_lb) ? kSeedPerShard : 1;
    const int32_t n_seeds = eff_shards * seeds_per_shard;
    const size_t prep_lds = static_cast<size_t>(2 * h.K) * sizeof(float);
    const int ks = (w_q8.K % 16 == 0 && w_q8.G >= 16 && (w_q8.G % 16) == 0) ? linear_q_split_k<8>(w_q8.K) : 1;

    if (h.sub_R > 0) {
        subspace_project_z_kernel<<<dim3((unsigned)((h.sub_R + 7) / 8), (unsigned)T), kBlock, 0, stream>>>(
            static_cast<const uint16_t *>(x_bf16), sub_e_p, h.K, h.sub_R, sub_z);
        subspace_deflate_x_kernel<<<dim3((unsigned)((h.K + kBlock - 1) / kBlock), (unsigned)T), kBlock, 0, stream>>>(
            static_cast<const uint16_t *>(x_bf16), sub_e_p, sub_z, h.K, h.sub_R, x_perp);
        if (h.sub_lo > 0) {
            const size_t lo_lds = static_cast<size_t>(2 * h.sub_lo) * sizeof(float);
            subspace_lo_rot_kernel<<<(unsigned)T, kBlock, lo_lds, stream>>>(
                sub_z, h.sub_lo_signs.get(), h.sub_R, h.sub_hi, h.sub_lo, sub_lo_rot, sub_lo_norm2, sub_lo_sum);
        }
    }

    auto launch_seed_thr = [&](auto ks_c) {
        constexpr int KS = decltype(ks_c)::value;
        constexpr int kRowsPerBlock = (kBlock / kWave) / KS;
        const unsigned sblocks = static_cast<unsigned>((n_seeds + kRowsPerBlock - 1) / kRowsPerBlock);
        if (update_lb && !use_clamp) {
            seed_exact_thr_k1_kernel<KS><<<dim3(sblocks, (unsigned)T), kBlock, 0, stream>>>(
                static_cast<const uint16_t *>(x_bf16), w_q8, seeds, n_seeds, preps, thr_key);
        } else {
            seed_exact_scores_kernel<KS><<<dim3(sblocks, (unsigned)T), kBlock, 0, stream>>>(
                static_cast<const uint16_t *>(x_bf16), w_q8, seeds, n_seeds, preps);
            seed_exact_reduce_kernel<<<(unsigned)T, kBlock, 0, stream>>>(
                seeds, n_seeds, k_thr, use_clamp ? seed_clamp_k : 0, preps, thr_key);
        }
    };

    auto launch_bits = [&](auto xb_c, auto k5_c) {
        constexpr int XB = decltype(xb_c)::value;
        constexpr bool K5 = decltype(k5_c)::value;
        prepare_inputs_kernel<XB, K5><<<(unsigned)T, kBlock, prep_lds, stream>>>(
            static_cast<const uint16_t *>(x_bf16), sub_e_p, x_perp, sub_z, h.sub_R, h.sub_hi, sub_lo_norm2,
            sub_lo_sum, h.sub_lo, mean_p, h.mean_scale, icol_p, h.rot_signs.get(), h.K, h.P, h.z, margin, h.seed,
            planes, preps, row_nan, thr_key, surv0_cnt, surv1_cnt, surv2_cnt, overflow, u_miss, T);
        auto launch_mr = [&](auto mr_c) {
            constexpr int MR = decltype(mr_c)::value;
            const unsigned gy = static_cast<unsigned>((T + MR - 1) / MR);
            stage0_seed_mr_kernel<XB, MR, K5><<<dim3((unsigned)eff_shards, gy), kBlock, 0, stream>>>(
                h.prefix_bits.get(), h.meta0.get(), sub_q8_p, sub_meta_p, sub_q4_p, sub_lo_meta_p, sub_z, sub_lo_rot,
                sub_lo_sum, h.sub_R, h.sub_hi, h.sub_lo, planes, preps, h.K, h.P, n_valid, eff_shards,
                seeds_per_shard, static_cast<int32_t>(T), seeds);
            if (ks == 1) launch_seed_thr(std::integral_constant<int, 1>{});
            else if (ks == 2) launch_seed_thr(std::integral_constant<int, 2>{});
            else if (ks == 4) launch_seed_thr(std::integral_constant<int, 4>{});
            else launch_seed_thr(std::integral_constant<int, 8>{});
            if (update_lb) {
                stage0_prefix_mr_kernel<XB, MR, true, K5><<<dim3((unsigned)n_blocks, gy), kBlock, 0, stream>>>(
                    h.prefix_bits.get(), h.meta0.get(), sub_q8_p, sub_meta_p, sub_q4_p, sub_lo_meta_p, sub_z,
                    sub_lo_rot, sub_lo_sum, h.sub_R, h.sub_hi, h.sub_lo, planes, preps, h.K, h.P, n_valid, surv0_cap,
                    static_cast<int32_t>(T), thr_key, surv0, surv0_cnt, overflow);
            } else {
                stage0_prefix_mr_kernel<XB, MR, false, K5><<<dim3((unsigned)n_blocks, gy), kBlock, 0, stream>>>(
                    h.prefix_bits.get(), h.meta0.get(), sub_q8_p, sub_meta_p, sub_q4_p, sub_lo_meta_p, sub_z,
                    sub_lo_rot, sub_lo_sum, h.sub_R, h.sub_hi, h.sub_lo, planes, preps, h.K, h.P, n_valid, surv0_cap,
                    static_cast<int32_t>(T), thr_key, surv0, surv0_cnt, overflow);
            }
        };
        if (T <= 1) launch_mr(std::integral_constant<int, 1>{});
        else if (T <= 2) launch_mr(std::integral_constant<int, 2>{});
        else if (T <= 4) launch_mr(std::integral_constant<int, 4>{});
        else launch_mr(std::integral_constant<int, 8>{});
        if (h.P == h.K) {
            // Skip stage1_tail_kernel entirely when prefix covers full K (dot0 == dot1)!
            if (h.prefix_mag_rm.get() != nullptr && (h.P / 128) <= 16) {
                const unsigned s2_blocks = static_cast<unsigned>(std::min<int64_t>(160, (surv0_cap + 15) / 16));
                stage2_mag_rm_kernel<XB, 2, K5><<<dim3(s2_blocks, (unsigned)T), kBlock, 0, stream>>>(
                    h.prefix_mag_rm.get(), h.meta2.get(), planes, preps, h.K, h.P, surv0, surv0_cnt, surv0_cap,
                    surv2_cap, thr_key, overflow, surv2, surv2_cnt, overflow);
            } else if (h.prefix_mag_rm.get() != nullptr) {
                const unsigned s2_blocks = static_cast<unsigned>(std::min<int64_t>(160, (surv0_cap + 7) / 8));
                stage2_mag_rm_kernel<XB, 1, K5><<<dim3(s2_blocks, (unsigned)T), kBlock, 0, stream>>>(
                    h.prefix_mag_rm.get(), h.meta2.get(), planes, preps, h.K, h.P, surv0, surv0_cnt, surv0_cap,
                    surv2_cap, thr_key, overflow, surv2, surv2_cnt, overflow);
            } else {
                const unsigned s2_blocks = static_cast<unsigned>(std::min<int64_t>(128, (surv0_cap + 7) / 8));
                stage2_mag_kernel<XB, true, K5><<<dim3(s2_blocks, (unsigned)T), kBlock, 0, stream>>>(
                    h.prefix_bits.get(), nullptr, h.mag_bits.get(), h.meta2.get(), planes, preps, h.K, h.P, surv0,
                    nullptr, surv0_cnt, surv0_cap, surv2_cap, thr_key, overflow, surv2, surv2_cnt, overflow);
            }
        } else {
            const unsigned s1_blocks = static_cast<unsigned>(std::min<int64_t>(64, (surv0_cap + kBlock - 1) / kBlock));
            stage1_tail_kernel<XB, K5><<<dim3(s1_blocks, (unsigned)T), kBlock, 0, stream>>>(
                tail_p, meta1_p, c1_sum_p, planes, preps, h.K, h.P, surv0, surv0_cnt, surv0_cap, surv1_cap, thr_key,
                overflow, surv1, surv1_cnt, overflow);
            const unsigned s2_blocks = static_cast<unsigned>(std::min<int64_t>(128, (surv1_cap + 7) / 8));
            stage2_mag_kernel<XB, false, K5><<<dim3(s2_blocks, (unsigned)T), kBlock, 0, stream>>>(
                h.prefix_bits.get(), tail_p, h.mag_bits.get(), h.meta2.get(), planes, preps, h.K, h.P, nullptr, surv1,
                surv1_cnt, surv1_cap, surv2_cap, thr_key, overflow, surv2, surv2_cnt, overflow);
        }
    };
    // Keep full h.x_bits by default: XB=4 inflates delta^2 by 17.6x vs XB=6 and explodes Stage-0/2 survivors
    // on flat rows (measured s0=25->16045, s2=23->5927 overflow in test_rabitq_head). Optional env override for A/B.
    static const int rq_xb4_min_t = [] {
        const char *e = std::getenv("FAF_RABITQ_XB4_MIN_T");
        return (e && e[0]) ? std::stoi(e) : 0;
    }();
    const int eff_xb = (!h.use_dot8_k5 && h.x_bits >= 6 && rq_xb4_min_t > 0 && T >= rq_xb4_min_t) ? 4 : h.x_bits;
    if (h.use_dot8_k5) launch_bits(std::integral_constant<int, 5>{}, std::true_type{});
    else if (eff_xb == 4) launch_bits(std::integral_constant<int, 4>{}, std::false_type{});
    else if (eff_xb == 5) launch_bits(std::integral_constant<int, 5>{}, std::false_type{});
    else if (eff_xb == 6) launch_bits(std::integral_constant<int, 6>{}, std::false_type{});
    else launch_bits(std::integral_constant<int, 8>{}, std::false_type{});

    auto launch_s3 = [&](auto ks_c) {
        constexpr int KS = decltype(ks_c)::value;
        constexpr int kRowsPerBlock = (kBlock / kWave) / KS;
        const int64_t s3_cap = (T == 1) ? 80 : 32;
        const unsigned s3_blocks = static_cast<unsigned>(std::min<int64_t>(s3_cap, (surv2_cap + kRowsPerBlock - 1) / kRowsPerBlock));
        const dim3 ggrid(s3_blocks, (unsigned)T);
        stage3_q8_exact_kernel<KS><<<ggrid, kBlock, 0, stream>>>(
            static_cast<const uint16_t *>(x_bf16), w_q8, surv2, surv2_cnt, surv2_cap, preps, overflow, row_nan,
            exact_vals, exact_ids);
    };
    if (ks == 1) launch_s3(std::integral_constant<int, 1>{});
    else if (ks == 2) launch_s3(std::integral_constant<int, 2>{});
    else if (ks == 4) launch_s3(std::integral_constant<int, 4>{});
    else launch_s3(std::integral_constant<int, 8>{});

    rabitq_top20_and_pick_kernel<<<(unsigned)T, kBlock, 0, stream>>>(
        exact_vals, exact_ids, surv2_cnt, row_nan, overflow, thr_key, surv2_cap, inv_T_dev, router_err, expert_err,
        attn_err, emb_err, out_cands, out_cands_nan, out_picks, u_miss);

    FAF_HIP_CHECK(hipGetLastError(), fn, ": kernel launch");
}

}  // namespace faf::kernels
