#include "kernels/rabitq_tail_audit.hpp"

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/linear_q_common.hpp"
#include "kernels/math_utils.hpp"
#include "kernels/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace faf::kernels {

namespace {

constexpr int kBlock = 256;
constexpr int kWave = 32;
constexpr int kRotBlock = 512;
constexpr int kSubLoBlock = 64;
constexpr int kRotRounds = 3;
constexpr int kXBits = 6;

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

__device__ __forceinline__ float uniform01_k(uint64_t seed, int64_t k) {
    const uint32_t h =
        splitmix32(seed ^ 0xA5A5A5A55A5A5A5Aull ^ (static_cast<uint64_t>(k) * 0xD2B74407B1CE6E93ull));
    return static_cast<float>(h >> 8) * (1.0f / 16777216.0f);
}

__host__ __device__ __forceinline__ int rot_perm_dst(int b, int i, int nb) {
    const int nb_dst = (b + (i & 31)) % nb;
    return nb_dst * kRotBlock + i;
}

__host__ __device__ __forceinline__ int rot64_perm_dst(int b, int i, int nb) {
    const int nb_dst = (b + (i & 31)) % nb;
    return nb_dst * kSubLoBlock + i;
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
        for (int i = 0; i < 4; ++i) c = and_popc_add(bw[i], pj[i], c);
        dot += c << j;
    }
    return dot;
}

template <int XBITS>
__device__ __forceinline__ uint32_t dot_1bit_word(uint32_t w, const uint32_t *__restrict__ planes_base, int n_words,
                                                  int wi) {
    uint32_t dot = 0u;
#pragma unroll
    for (int j = 0; j < XBITS; ++j) {
        dot += static_cast<uint32_t>(__popc(w & planes_base[j * n_words + wi])) << j;
    }
    return dot;
}

struct alignas(16) AuditTokenPrep {
    float x_min;
    float delta;
    float xm;
    float q_prefix_sum;
    float q_full_sum;
    float a_rot;
    float b_prefix;
    float b_full;
    float slack_scale;
    float z_norm;
    float a_rot_lo;
    float z_lo_sum;
    float x_raw_norm;
    float x_perp_norm;
    uint32_t is_nan;
};

struct AuditWsLayout {
    size_t off_planes = 0;
    size_t off_prep = 0;
    size_t off_sub_z = 0;
    size_t off_sub_lo_rot = 0;
    size_t off_sub_lo_norm2 = 0;
    size_t off_sub_lo_sum = 0;
    size_t total = 0;
};

AuditWsLayout compute_audit_ws_layout(int64_t T, int64_t K, int64_t sub_R, int64_t sub_lo) {
    AuditWsLayout l;
    size_t cur = 0;
    l.off_planes = cur;
    cur = align_up(cur + static_cast<size_t>(T * kXBits * (K / 32)) * sizeof(uint32_t));
    l.off_prep = cur;
    cur = align_up(cur + static_cast<size_t>(T) * sizeof(AuditTokenPrep));
    if (sub_R > 0) {
        l.off_sub_z = cur;
        cur = align_up(cur + static_cast<size_t>(T * sub_R) * sizeof(float));
    }
    if (sub_lo > 0) {
        l.off_sub_lo_rot = cur;
        cur = align_up(cur + static_cast<size_t>(T * sub_lo) * sizeof(float));
        l.off_sub_lo_norm2 = cur;
        cur = align_up(cur + static_cast<size_t>(T) * sizeof(float));
        l.off_sub_lo_sum = cur;
        cur = align_up(cur + static_cast<size_t>(T) * sizeof(float));
    }
    l.total = cur;
    return l;
}

__global__ void __launch_bounds__(kBlock)
    audit_compute_c_hi_kernel(Q8DeviceView w, const uint16_t *__restrict__ E_hi, int64_t sub_hi, int64_t N,
                              float *__restrict__ c_hi_out) {
    const int64_t row = static_cast<int64_t>(blockIdx.x) * kBlock + threadIdx.x;
    if (row >= N) return;
    const int64_t blk = blockIdx.x;
    const int64_t local_r = threadIdx.x;
    const int64_t n_grp = w.K / w.G;
    const uint8_t *w_row = w.q + row * w.K;
    const uint16_t *s_row = w.scale + row * n_grp;
    const uint16_t *m_row = w.minv + row * n_grp;
    for (int64_t r = static_cast<int64_t>(blockIdx.y); r < sub_hi; r += gridDim.y) {
        const uint16_t *er = E_hi + r * w.K;
        double acc = 0.0;
        for (int64_t k = 0; k < w.K; ++k) {
            const int64_t g = k / w.G;
            const float s = bf16_bits_to_f32(s_row[g]);
            const float mn = bf16_bits_to_f32(m_row[g]);
            const float wv = static_cast<float>(w_row[k]) * s + mn;
            acc += static_cast<double>(wv) * static_cast<double>(bf16_bits_to_f32(er[k]));
        }
        c_hi_out[(blk * sub_hi + r) * kBlock + local_r] = static_cast<float>(acc);
    }
}

__global__ void __launch_bounds__(kBlock)
    audit_subspace_project_z_kernel(const uint16_t *__restrict__ x_bf16, const uint16_t *__restrict__ E_bf16,
                                    int64_t K, int64_t sub_R, float *__restrict__ z_out) {
    constexpr int kWaves = kBlock / kWave;
    const int t = blockIdx.y;
    const int wave = threadIdx.x / kWave;
    const int lane = threadIdx.x % kWave;
    const int64_t r = static_cast<int64_t>(blockIdx.x) * kWaves + wave;
    if (r >= sub_R) return;
    const uint16_t *xt = x_bf16 + static_cast<int64_t>(t) * K;
    const uint16_t *er = E_bf16 + r * K;
    float acc = 0.0f;
    for (int64_t k = lane * 8; k < K; k += kWave * 8) {
        const uint4 xv = *reinterpret_cast<const uint4 *>(xt + k);
        const uint4 ev = *reinterpret_cast<const uint4 *>(er + k);
        const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
        const uint32_t ew[4] = {ev.x, ev.y, ev.z, ev.w};
#pragma unroll
        for (int p = 0; p < 4; ++p) acc = dot2(xw[p], ew[p], acc);
    }
    for (int off = kWave / 2; off > 0; off >>= 1) acc += __shfl_xor(acc, off);
    if (lane == 0) z_out[static_cast<int64_t>(t) * sub_R + r] = acc;
}

__global__ void __launch_bounds__(kBlock)
    audit_subspace_lo_rot_kernel(const float *__restrict__ z_in, const float *__restrict__ lo_signs, int64_t sub_R,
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
    for (int64_t i = threadIdx.x; i < sub_lo; i += kBlock) buf0[i] = zt[sub_hi + i];
    __syncthreads();
    const int nb = static_cast<int>(sub_lo / kSubLoBlock);
    constexpr float kInvSqrt64 = 0.125f;
    float *src = buf0, *dst = buf1;
    for (int r = 0; r < kRotRounds; ++r) {
        const float *rs = lo_signs + static_cast<int64_t>(r) * sub_lo;
        for (int64_t i = threadIdx.x; i < sub_lo; i += kBlock) src[i] *= rs[i];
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

__global__ void __launch_bounds__(kBlock)
    audit_prepare_inputs_kernel(const uint16_t *__restrict__ x_bf16, const uint16_t *__restrict__ sub_e_bf16,
                                const float *__restrict__ sub_z_in, int64_t sub_R, int64_t sub_hi,
                                const float *__restrict__ z_lo_norm2_in, const float *__restrict__ z_lo_sum_in,
                                int64_t sub_lo, const float *__restrict__ mean_vec, float mean_scale,
                                const float *__restrict__ inv_col_scale, const float *__restrict__ rot_signs,
                                int64_t K, int64_t P, float z, uint64_t seed,
                                uint32_t *__restrict__ planes_out, AuditTokenPrep *__restrict__ prep_out) {
    extern __shared__ float smem[];
    float *buf0 = smem;
    float *buf1 = smem + K;
    __shared__ float w_sum[8], w_xm[8], w_min[8], w_max[8];
    __shared__ uint32_t w_nan[8];
    __shared__ float s_x_raw2, s_x_norm2, s_xm, s_xmin, s_delta, s_z_norm;
    __shared__ uint32_t s_nan;

    const int t = blockIdx.x;
    const uint16_t *xp = x_bf16 + static_cast<int64_t>(t) * K;
    const float *zt = (sub_R > 0) ? (sub_z_in + static_cast<int64_t>(t) * sub_R) : nullptr;
    const int lane = threadIdx.x % kWave;
    const int wave = threadIdx.x / kWave;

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
            for (int w = 0; w < 8; ++w) sz += w_xm[w];
            s_z_norm = (sub_hi > 0 && isfinite(sz) && sz >= 0.0f) ? sqrtf(sz) : 0.0f;
            s_nan = (sub_hi > 0 && (!isfinite(sz) || sz < 0.0f)) ? 1u : 0u;
        }
        __syncthreads();
    } else if (threadIdx.x == 0) {
        s_z_norm = 0.0f;
        s_nan = 0u;
    }

    float l_raw2 = 0.0f, l_norm2 = 0.0f, l_xm = 0.0f;
    for (int64_t k = threadIdx.x; k < K; k += kBlock) {
        const float xv = bf16_bits_to_f32(xp[k]);
        l_raw2 = fmaf(xv, xv, l_raw2);
        float v = xv;
        if (sub_R > 0) {
            float p = 0.0f;
            for (int64_t r = 0; r < sub_R; ++r) p = fmaf(zt[r], bf16_bits_to_f32(sub_e_bf16[r * K + k]), p);
            v -= p;
        }
        if (!isfinite(v)) l_nan = 1u;
        if (inv_col_scale != nullptr) v *= inv_col_scale[k];
        if (!isfinite(v)) l_nan = 1u;
        buf0[k] = v;
        l_norm2 = fmaf(v, v, l_norm2);
        if (mean_vec != nullptr) l_xm = fmaf(v, mean_vec[k], l_xm);
    }
    for (int off = kWave / 2; off > 0; off >>= 1) {
        l_raw2 += __shfl_xor(l_raw2, off);
        l_norm2 += __shfl_xor(l_norm2, off);
        l_xm += __shfl_xor(l_xm, off);
    }
    l_nan = __any(l_nan != 0u) ? 1u : 0u;
    if (lane == 0) { w_min[wave] = l_raw2; w_sum[wave] = l_norm2; w_xm[wave] = l_xm; w_nan[wave] = l_nan; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float sr = 0.0f, sn = 0.0f, sxm = 0.0f;
        uint32_t bad = s_nan;
        for (int w = 0; w < 8; ++w) { sr += w_min[w]; sn += w_sum[w]; sxm += w_xm[w]; bad |= w_nan[w]; }
        if (!isfinite(sn) || !isfinite(sxm) || sn < 0.0f) bad = 1u;
        s_x_raw2 = sr;
        s_x_norm2 = sn;
        s_xm = sxm;
        s_nan = bad;
    }
    __syncthreads();
    if (s_nan) {
        if (threadIdx.x == 0) { AuditTokenPrep p{}; p.is_nan = 1u; prep_out[t] = p; }
        return;
    }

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
            if (isfinite(sc2) && sc2 >= 0.0f) s_x_norm2 = sc2;
            else s_nan = 1u;
            if (mean_scale > 0.0f) s_xm = 0.0f;
        }
        __syncthreads();
        if (s_nan) {
            if (threadIdx.x == 0) { AuditTokenPrep p{}; p.is_nan = 1u; prep_out[t] = p; }
            return;
        }
    }

    const int nb = static_cast<int>(K / kRotBlock);
    constexpr float kInvSqrt512 = 0.04419417382415922f;
    float *src = buf0, *dst = buf1;
    for (int r = 0; r < kRotRounds; ++r) {
        const float *rs = rot_signs + static_cast<int64_t>(r) * K;
        for (int64_t k = threadIdx.x; k < K; k += kBlock) src[k] *= rs[k];
        __syncthreads();
        for (int b = 0; b < nb; ++b) {
            float *blk = src + b * kRotBlock;
            for (int step = 1; step < kRotBlock; step <<= 1) {
                const int pair = threadIdx.x;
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
    if (lane == 0) { w_min[wave] = lmin; w_max[wave] = lmax; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mn = w_min[0], mx = w_max[0];
        for (int w = 1; w < 8; ++w) { mn = fminf(mn, w_min[w]); mx = fmaxf(mx, w_max[w]); }
        constexpr float kLevels = static_cast<float>((1 << kXBits) - 1);
        const float span = mx - mn;
        const float dl = (span > 0.0f && isfinite(span)) ? (span / kLevels) : 0.0f;
        s_xmin = mn;
        s_delta = dl;
        if (!isfinite(mn) || !isfinite(mx) || !isfinite(dl)) s_nan = 1u;
    }
    __syncthreads();
    if (s_nan) {
        if (threadIdx.x == 0) { AuditTokenPrep p{}; p.is_nan = 1u; prep_out[t] = p; }
        return;
    }

    const int n_words = static_cast<int>(K / 32);
    const int p_words = static_cast<int>(P / 32);
    uint32_t *t_planes = planes_out + static_cast<int64_t>(t) * kXBits * n_words;
    const float xmin = s_xmin, delta = s_delta;
    const float inv_delta = (delta > 0.0f) ? (1.0f / delta) : 0.0f;
    constexpr int kMaxQ = (1 << kXBits) - 1;
    float l_q_pref = 0.0f, l_q_full = 0.0f;
    for (int wi = threadIdx.x; wi < n_words; wi += kBlock) {
        uint32_t pl[kXBits] = {};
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
            for (int j = 0; j < kXBits; ++j) if ((q >> j) & 1) pl[j] |= bit;
        }
#pragma unroll
        for (int j = 0; j < kXBits; ++j) t_planes[j * n_words + wi] = pl[j];
        l_q_full += static_cast<float>(wsum);
        if (wi < p_words) l_q_pref += static_cast<float>(wsum);
    }
    for (int off = kWave / 2; off > 0; off >>= 1) {
        l_q_pref += __shfl_xor(l_q_pref, off);
        l_q_full += __shfl_xor(l_q_full, off);
    }
    if (lane == 0) { w_sum[wave] = l_q_pref; w_xm[wave] = l_q_full; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float qp = 0.0f, qf = 0.0f;
        for (int w = 0; w < 8; ++w) { qp += w_sum[w]; qf += w_xm[w]; }
        const float zlo2 = (sub_lo > 1 && z_lo_norm2_in != nullptr) ? z_lo_norm2_in[t] : 0.0f;
        const float zlo_s = (sub_lo > 0 && z_lo_sum_in != nullptr) ? z_lo_sum_in[t] : 0.0f;
        AuditTokenPrep p{};
        if (!isfinite(zlo2) || zlo2 < 0.0f || !isfinite(zlo_s)) {
            p.is_nan = 1u;
            prep_out[t] = p;
            return;
        }
        p.x_min = xmin;
        p.delta = delta;
        p.xm = s_xm;
        p.q_prefix_sum = qp;
        p.q_full_sum = qf;
        const float z2 = z * z;
        p.a_rot = z2 * (s_x_norm2 / static_cast<float>(K - 1));
        const float d2_4 = z2 * (delta * delta * 0.25f);
        p.b_prefix = d2_4 * static_cast<float>(P);
        p.b_full = d2_4 * static_cast<float>(K);
        p.slack_scale = 1e-4f;
        p.z_norm = s_z_norm;
        p.a_rot_lo = (sub_lo > 1 && z_lo_norm2_in != nullptr) ? (z2 * (zlo2 / static_cast<float>(sub_lo - 1))) : 0.0f;
        p.z_lo_sum = zlo_s;
        p.x_raw_norm = sqrtf(fmaxf(0.0f, s_x_raw2));
        p.x_perp_norm = sqrtf(fmaxf(0.0f, s_x_norm2));
        p.is_nan = 0u;
        prep_out[t] = p;
    }
}

template <int KS>
__global__ void __launch_bounds__(kBlock)
    audit_exact_q8_rows_kernel(const uint16_t *__restrict__ x_bf16, Q8DeviceView w, int64_t n_valid,
                               float *__restrict__ out_logits) {
    constexpr int kWaves = kBlock / kWave;
    constexpr int kRowsPerBlock = kWaves / KS;
    __shared__ float part[kRowsPerBlock][KS];
    const int t = blockIdx.y;
    const int lane = threadIdx.x % kWave;
    const int wave = threadIdx.x / kWave;
    const int lr = wave / KS;
    const int ks = wave % KS;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock + lr;
    const bool active = (row < n_valid);
    float acc = 0.0f;
    if (active) {
        acc = q8_row_dot_ks_wave<KS>(x_bf16 + static_cast<int64_t>(t) * w.K, w, static_cast<int32_t>(row), ks, lane);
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
        out_logits[static_cast<int64_t>(t) * w.N + row] = tot;
    }
}

template <int KS>
__global__ void __launch_bounds__(kBlock)
    audit_repro_q8_row_kernel(const uint16_t *__restrict__ x_row, Q8DeviceView w, int32_t token_id, float *out) {
    __shared__ float part[KS];
    const int lane = threadIdx.x % kWave;
    const int wave = threadIdx.x / kWave;
    if (wave < KS) {
        const float acc = q8_row_dot_ks_wave<KS>(x_row, w, token_id, wave, lane);
        if (lane == 0) part[wave] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int i = 0; i < KS; ++i) tot += part[i];
        *out = tot;
    }
}

__global__ void __launch_bounds__(kBlock)
    audit_rank_in_row_kernel(const float *__restrict__ row_logits, int64_t n_valid, float target_val,
                             int32_t *__restrict__ rank_out) {
    uint32_t cnt = 0u;
    for (int64_t i = threadIdx.x; i < n_valid; i += kBlock) {
        if (row_logits[i] > target_val) ++cnt;
    }
    for (int off = kWave / 2; off > 0; off >>= 1) cnt += __shfl_xor(cnt, off);
    __shared__ uint32_t wsum[8];
    if ((threadIdx.x % kWave) == 0) wsum[threadIdx.x / kWave] = cnt;
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t tot = 1u;
        for (int w = 0; w < 8; ++w) tot += wsum[w];
        *rank_out = static_cast<int32_t>(tot);
    }
}

struct CounterOffsets {
    static constexpr uint32_t hist_pos = 0;
    static constexpr uint32_t underflow_pos = hist_pos + kAuditStages * kAuditHistBins;
    static constexpr uint32_t overflow_pos = underflow_pos + kAuditStages;
    static constexpr uint32_t nonfinite_pos = overflow_pos + kAuditStages;
    static constexpr uint32_t hist_abs = nonfinite_pos + kAuditStages;
    static constexpr uint32_t overflow_abs = hist_abs + kAuditStages * kAuditHistBins;
    static constexpr uint32_t argmax_miss = overflow_abs + kAuditStages;
    static constexpr uint32_t topk_miss = argmax_miss + kAuditStages * kAuditZCount;
    static constexpr uint32_t minp005_miss = topk_miss + kAuditStages * kAuditZCount * kAuditTopKs;
    static constexpr uint32_t minp05_miss = minp005_miss + kAuditStages * kAuditZCount;
    static constexpr uint32_t topp95_miss = minp05_miss + kAuditStages * kAuditZCount;
    static constexpr uint32_t sub_hi_cs_viol = topp95_miss + kAuditStages * kAuditZCount;
    static constexpr uint32_t pairs = sub_hi_cs_viol + 1;
    static constexpr uint32_t total = pairs + kAuditStages;
};
constexpr CounterOffsets get_counter_offsets() { return {}; }

__device__ __forceinline__ void emit_outlier(AuditOutlier *out, int32_t *out_cnt, int32_t t, int32_t stage,
                                             int32_t token_id, int32_t is_argmax, float true_dot, float est,
                                             float sigma, float sub_err, float ub85, float z_err, float x_norm,
                                             float x_perp_norm, float e_norm, uint32_t flags) {
    const int32_t pos = atomicAdd(out_cnt, 1);
    if (pos < kAuditMaxOutliersPerBatch) {
        out[pos] = {t, stage, token_id, is_argmax, true_dot, est, sigma, sub_err, ub85, z_err, x_norm, x_perp_norm,
                    e_norm, flags};
    }
}

__device__ __forceinline__ void record_stage_stats(
    int s, int32_t t, int32_t row, const AuditRowRef &ref, float true_dot, float est, float var_z2, float sub_err,
    float rel_slack, float z_prod, float x_raw_norm, float x_perp_norm, float e_norm,
    uint32_t *lds_pos, uint32_t *lds_abs, uint64_t *__restrict__ counters, AuditOutlier *__restrict__ outliers,
    int32_t *__restrict__ outlier_cnt, float &max_z_out, float &min_z_out, double &s1, double &s2, double &s3,
    double &s4, uint32_t &pair_cnt, CounterOffsets co) {
    const float sigma = sqrtf(fmaxf(0.0f, var_z2)) / z_prod;
    if (sigma <= 1e-12f || !isfinite(sigma) || !isfinite(est) || !isfinite(true_dot)) {
        if (!isfinite(sigma) || !isfinite(est) || !isfinite(true_dot)) {
            atomicAdd(reinterpret_cast<unsigned long long *>(&counters[co.nonfinite_pos + s]), 1ull);
            emit_outlier(outliers, outlier_cnt, t, s, row, row == ref.argmax_id ? 1 : 0, true_dot, est, sigma,
                         sub_err, INFINITY, INFINITY, x_raw_norm, x_perp_norm, e_norm, 2u);
        }
        return;
    }
    const float z_err = (true_dot - est) / sigma;
    const float az = fabsf(z_err);
    pair_cnt += 1u;
    if (z_err > max_z_out) max_z_out = z_err;
    if (z_err < min_z_out) min_z_out = z_err;

    if (z_err < 0.0f) {
        atomicAdd(reinterpret_cast<unsigned long long *>(&counters[co.underflow_pos + s]), 1ull);
    } else if (z_err >= kAuditHistMax) {
        atomicAdd(reinterpret_cast<unsigned long long *>(&counters[co.overflow_pos + s]), 1ull);
    } else {
        const int b = static_cast<int>(z_err * (1.0f / kAuditBinWidth));
        if (b >= 0 && b < kAuditHistBins) atomicAdd(&lds_pos[b], 1u);
    }
    if (az >= kAuditHistMax) {
        atomicAdd(reinterpret_cast<unsigned long long *>(&counters[co.overflow_abs + s]), 1ull);
    } else {
        const int b = static_cast<int>(az * (1.0f / kAuditBinWidth));
        if (b >= 0 && b < kAuditHistBins) atomicAdd(&lds_abs[b], 1u);
    }

    const double zd = static_cast<double>(z_err);
    const double z2 = zd * zd;
    s1 += zd;
    s2 += z2;
    s3 += z2 * zd;
    s4 += z2 * z2;

    uint32_t flags = 0u;
    const bool is_am = (row == ref.argmax_id);
    const float ub85 = est + 8.5f * sigma + sub_err + rel_slack;
#pragma nounroll
    for (int zi = 0; zi < kAuditZCount; ++zi) {
        const float zt = kAuditZThrs[zi];
        const float ub = est + zt * sigma + sub_err + rel_slack;
        if (is_am && ub < ref.v_max) {
            atomicAdd(reinterpret_cast<unsigned long long *>(&counters[co.argmax_miss + s * kAuditZCount + zi]), 1ull);
            if (zi == kAuditZCount - 1) flags |= 4u;
        }
#pragma nounroll
        for (int ki = 0; ki < kAuditTopKs; ++ki) {
            if (true_dot >= ref.v_topk[ki] && ub < ref.v_topk[ki]) {
                atomicAdd(reinterpret_cast<unsigned long long *>(
                              &counters[co.topk_miss + (s * kAuditZCount + zi) * kAuditTopKs + ki]),
                          1ull);
                if (zi == kAuditZCount - 1) flags |= 4u;
            }
        }
        if (true_dot >= ref.cutoff_minp005 && ub < ref.cutoff_minp005) {
            atomicAdd(reinterpret_cast<unsigned long long *>(&counters[co.minp005_miss + s * kAuditZCount + zi]), 1ull);
            if (zi == kAuditZCount - 1) flags |= 4u;
        }
        if (true_dot >= ref.cutoff_minp05 && ub < ref.cutoff_minp05) {
            atomicAdd(reinterpret_cast<unsigned long long *>(&counters[co.minp05_miss + s * kAuditZCount + zi]), 1ull);
            if (zi == kAuditZCount - 1) flags |= 4u;
        }
        if (true_dot >= ref.cutoff_topp95 && ub < ref.cutoff_topp95) {
            atomicAdd(reinterpret_cast<unsigned long long *>(&counters[co.topp95_miss + s * kAuditZCount + zi]), 1ull);
            if (zi == kAuditZCount - 1) flags |= 4u;
        }
    }
    if (z_err >= 6.5f) flags |= 8u;
    if (z_err >= 5.5f || (flags & 4u)) {
        emit_outlier(outliers, outlier_cnt, t, s, row, is_am ? 1 : 0, true_dot, est, sigma, sub_err, ub85, z_err,
                     x_raw_norm, x_perp_norm, e_norm, flags);
    }
}

__device__ __forceinline__ void record_one_stage_blocks(
    int s, int t, int blk, int64_t n_blocks, int lane, int wave, float lmax, float lmin, uint32_t lp,
    double ls1, double ls2, double ls3, double ls4,
    uint32_t *lds_pos, uint32_t *lds_abs, float *s_wmax, float *s_wmin, uint32_t *s_wpair, double *s_wmom,
    const AuditKernelArgs *__restrict__ a) {
    constexpr CounterOffsets co{};
    __syncthreads();
    for (int i = threadIdx.x; i < kAuditHistBins; i += kBlock) {
        const uint32_t cp = lds_pos[i];
        const uint32_t ca = lds_abs[i];
        if (cp > 0u) atomicAdd(reinterpret_cast<unsigned long long *>(&a->counters[co.hist_pos + s * kAuditHistBins + i]), (unsigned long long)cp);
        if (ca > 0u) atomicAdd(reinterpret_cast<unsigned long long *>(&a->counters[co.hist_abs + s * kAuditHistBins + i]), (unsigned long long)ca);
    }
    for (int off = kWave / 2; off > 0; off >>= 1) {
        lmax = fmaxf(lmax, __shfl_xor(lmax, off));
        lmin = fminf(lmin, __shfl_xor(lmin, off));
        lp += __shfl_xor(lp, off);
    }
    if (lane == 0) { s_wmax[wave] = lmax; s_wmin[wave] = lmin; s_wpair[wave] = lp; }
    __syncthreads();
    const int64_t bidx = static_cast<int64_t>(t) * n_blocks + blk;
    if (threadIdx.x == 0) {
        float mx = -INFINITY, mn = INFINITY;
        uint32_t ptot = 0u;
        for (int w = 0; w < 8; ++w) { mx = fmaxf(mx, s_wmax[w]); mn = fminf(mn, s_wmin[w]); ptot += s_wpair[w]; }
        a->block_minmax[(bidx * 3 + s) * 2 + 0] = mn;
        a->block_minmax[(bidx * 3 + s) * 2 + 1] = mx;
        if (isfinite(mx)) atomicMax(&a->row_max_bits[t * 3 + s], order_key_hd(mx));
        if (ptot > 0u) atomicAdd(reinterpret_cast<unsigned long long *>(&a->counters[co.pairs + s]), (unsigned long long)ptot);
    }
    auto rsum = [&](int slot, double v) {
        for (int off = kWave / 2; off > 0; off >>= 1) v += __shfl_xor(v, off);
        if (lane == 0) s_wmom[wave] = v;
        __syncthreads();
        if (threadIdx.x == 0) {
            double tot = 0.0;
            for (int w = 0; w < 8; ++w) tot += s_wmom[w];
            a->block_moments[(bidx * 3 + s) * 4 + slot] = tot;
        }
        __syncthreads();
    };
    rsum(0, ls1);
    rsum(1, ls2);
    rsum(2, ls3);
    rsum(3, ls4);
}

__global__ void __launch_bounds__(kBlock)
    audit_subspace_s0_kernel(const AuditKernelArgs *__restrict__ a, float4 *__restrict__ s0_out) {
    constexpr CounterOffsets co{};
    __shared__ uint32_t lds_pos[kAuditHistBins];
    __shared__ uint32_t lds_abs[kAuditHistBins];
    __shared__ float s_wmax[8], s_wmin[8];
    __shared__ uint32_t s_wpair[8];
    __shared__ double s_wmom[8];

    for (int i = threadIdx.x; i < kAuditHistBins; i += kBlock) { lds_pos[i] = 0u; lds_abs[i] = 0u; }
    __syncthreads();

    const int blk = blockIdx.x;
    const int t = blockIdx.y;
    const AuditTokenPrep tp = static_cast<const AuditTokenPrep *>(a->preps)[t];
    const int64_t row = static_cast<int64_t>(blk) * kBlock + threadIdx.x;
    float lmax = -INFINITY, lmin = INFINITY;
    double ls1 = 0.0, ls2 = 0.0, ls3 = 0.0, ls4 = 0.0;
    uint32_t lp = 0u;

    if (!tp.is_nan && row < a->n_valid) {
        const int n_words = static_cast<int>(a->K / 32);
        const int p_chunks = static_cast<int>(a->P / 128);
        const uint32_t *t_planes = a->planes + static_cast<int64_t>(t) * kXBits * n_words;
        const AuditRowRef ref = a->refs[t];
        const float true_dot = a->true_logits[static_cast<int64_t>(t) * a->N + row];

        const int64_t pb_base = static_cast<int64_t>(blk) * p_chunks * kBlock + threadIdx.x;
        uint32_t dot0 = 0u;
        for (int ch = 0; ch < p_chunks; ++ch) {
            dot0 += accum_prefix_uint4_dot<kXBits>(a->prefix_bits[pb_base + ch * kBlock], t_planes, n_words, ch * 4);
        }

        float y_sub = 0.0f, sub_err = 0.0f, sub_lo_var = 0.0f;
        if (a->sub_R > 0) {
            const float *zt = a->sub_z + static_cast<int64_t>(t) * a->sub_R;
            if (a->sub_hi > 0) {
                const float2 sm = a->sub_meta[row];
                sub_err = sm.y * tp.z_norm;
                const int n_ch16 = static_cast<int>(a->sub_hi / 16);
                const int64_t row_base = static_cast<int64_t>(blk) * n_ch16 * kBlock + threadIdx.x;
                float y_hi = 0.0f;
                for (int ch = 0; ch < n_ch16; ++ch) {
                    const uint4 pv = a->sub_q8[row_base + ch * kBlock];
                    const uint32_t pw[4] = {pv.x, pv.y, pv.z, pv.w};
                    const int r0 = ch * 16;
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        y_hi = fmaf(static_cast<float>(static_cast<int8_t>(pw[w] & 0xFFu)), zt[r0 + w * 4 + 0], y_hi);
                        y_hi = fmaf(static_cast<float>(static_cast<int8_t>((pw[w] >> 8) & 0xFFu)), zt[r0 + w * 4 + 1], y_hi);
                        y_hi = fmaf(static_cast<float>(static_cast<int8_t>((pw[w] >> 16) & 0xFFu)), zt[r0 + w * 4 + 2], y_hi);
                        y_hi = fmaf(static_cast<float>(static_cast<int8_t>((pw[w] >> 24) & 0xFFu)), zt[r0 + w * 4 + 3], y_hi);
                    }
                }
                y_hi *= sm.x;
                y_sub = y_hi;
                if (a->c_hi_coal != nullptr) {
                    float exact_hi = 0.0f;
                    const float *cbase = a->c_hi_coal + static_cast<int64_t>(blk) * a->sub_hi * kBlock + threadIdx.x;
                    for (int64_t r = 0; r < a->sub_hi; ++r) exact_hi = fmaf(cbase[r * kBlock], zt[r], exact_hi);
                    const float diff = fabsf(exact_hi - y_hi);
                    const float bound = sub_err + 1e-4f * (1.0f + fabsf(exact_hi));
                    if (!(diff <= bound)) {
                        atomicAdd(reinterpret_cast<unsigned long long *>(&a->counters[co.sub_hi_cs_viol]), 1ull);
                        emit_outlier(a->outliers, a->outlier_cnt, t, 3, static_cast<int32_t>(row),
                                     row == ref.argmax_id ? 1 : 0, exact_hi, y_hi, 0.0f, sub_err, bound,
                                     diff - bound, tp.x_raw_norm, tp.x_perp_norm, sm.y, 1u);
                    }
                }
            }
            if (a->sub_lo > 0) {
                const float2 lm = a->sub_lo_meta[row];
                sub_lo_var = lm.y * lm.y * tp.a_rot_lo;
                const int n_ch32 = static_cast<int>(a->sub_lo / 32);
                const int64_t row_base4 = static_cast<int64_t>(blk) * n_ch32 * kBlock + threadIdx.x;
                const float *zlo = a->sub_lo_rot + static_cast<int64_t>(t) * a->sub_lo;
                float lo_dot = 0.0f;
                for (int ch = 0; ch < n_ch32; ++ch) {
                    const uint4 pv = a->sub_q4[row_base4 + ch * kBlock];
                    const uint32_t pks[4] = {pv.x, pv.y, pv.z, pv.w};
                    for (int w = 0; w < 4; ++w) {
                        const uint32_t pk = pks[w];
                        const int r0 = ch * 32 + w * 8;
                        lo_dot = fmaf(static_cast<float>(pk & 0xFu), zlo[r0 + 0], lo_dot);
                        lo_dot = fmaf(static_cast<float>((pk >> 4) & 0xFu), zlo[r0 + 1], lo_dot);
                        lo_dot = fmaf(static_cast<float>((pk >> 8) & 0xFu), zlo[r0 + 2], lo_dot);
                        lo_dot = fmaf(static_cast<float>((pk >> 12) & 0xFu), zlo[r0 + 3], lo_dot);
                        lo_dot = fmaf(static_cast<float>((pk >> 16) & 0xFu), zlo[r0 + 4], lo_dot);
                        lo_dot = fmaf(static_cast<float>((pk >> 20) & 0xFu), zlo[r0 + 5], lo_dot);
                        lo_dot = fmaf(static_cast<float>((pk >> 24) & 0xFu), zlo[r0 + 6], lo_dot);
                        lo_dot = fmaf(static_cast<float>((pk >> 28) & 0xFu), zlo[r0 + 7], lo_dot);
                    }
                }
                y_sub = fmaf(lm.x, fmaf(-7.5f, a->sub_lo_sum[t], lo_dot), y_sub);
            }
        }

        const float4 m0 = a->meta0[row];
        const float y_base = y_sub + m0.z * tp.xm;
        const float c_x0 = tp.x_min * m0.w + tp.delta * (2.0f * static_cast<float>(dot0) - tp.q_prefix_sum);
        const float est0 = fmaf(m0.x, c_x0, y_base);
        const float var0 = fmaf(tp.a_rot, m0.y * m0.y, fmaf(tp.b_prefix, m0.x * m0.x, sub_lo_var));
        const float rel0 = tp.slack_scale * (1.0f + fabsf(est0)) + 1e-4f;
        record_stage_stats(0, t, static_cast<int32_t>(row), ref, true_dot, est0, var0, sub_err, rel0, a->z_prod,
                           tp.x_raw_norm, tp.x_perp_norm, m0.y, lds_pos, lds_abs, a->counters, a->outliers,
                           a->outlier_cnt, lmax, lmin, ls1, ls2, ls3, ls4, lp, co);
        s0_out[static_cast<int64_t>(t) * a->N + row] = make_float4(y_base, sub_err, sub_lo_var, __uint_as_float(dot0));
    }
    record_one_stage_blocks(0, t, blk, gridDim.x, threadIdx.x % kWave, threadIdx.x / kWave, lmax, lmin, lp,
                            ls1, ls2, ls3, ls4, lds_pos, lds_abs, s_wmax, s_wmin, s_wpair, s_wmom, a);
}

__global__ void __launch_bounds__(kBlock)
    audit_stage2_kernel(const AuditKernelArgs *__restrict__ a, const float4 *__restrict__ s0_in) {
    constexpr CounterOffsets co{};
    __shared__ uint32_t lds_pos[kAuditHistBins];
    __shared__ uint32_t lds_abs[kAuditHistBins];
    __shared__ float s_wmax[8], s_wmin[8];
    __shared__ uint32_t s_wpair[8];
    __shared__ double s_wmom[8];

    for (int i = threadIdx.x; i < kAuditHistBins; i += kBlock) { lds_pos[i] = 0u; lds_abs[i] = 0u; }
    __syncthreads();

    const int blk = blockIdx.x;
    const int t = blockIdx.y;
    const AuditTokenPrep tp = static_cast<const AuditTokenPrep *>(a->preps)[t];
    const int64_t row = static_cast<int64_t>(blk) * kBlock + threadIdx.x;
    float lmax = -INFINITY, lmin = INFINITY;
    double ls1 = 0.0, ls2 = 0.0, ls3 = 0.0, ls4 = 0.0;
    uint32_t lp = 0u;

    if (!tp.is_nan && row < a->n_valid) {
        const float4 s0 = s0_in[static_cast<int64_t>(t) * a->N + row];
        const float y_base = s0.x;
        const float sub_err = s0.y;
        const float sub_lo_var = s0.z;
        int32_t dot1 = static_cast<int32_t>(__float_as_uint(s0.w));
        const int n_words = static_cast<int>(a->K / 32);
        const int p_words = static_cast<int>(a->P / 32);
        const int p_chunks = static_cast<int>(a->P / 128);
        const int tail_words = n_words - p_words;
        const uint32_t *t_planes = a->planes + static_cast<int64_t>(t) * kXBits * n_words;
        const AuditRowRef ref = a->refs[t];
        const float true_dot = a->true_logits[static_cast<int64_t>(t) * a->N + row];

        if (a->P < a->K) {
            const uint32_t *tb = a->tail_bits + row * tail_words;
            for (int wi = 0; wi < tail_words; ++wi) {
                dot1 += static_cast<int32_t>(dot_1bit_word<kXBits>(tb[wi], t_planes, n_words, p_words + wi));
            }
        }
        const int64_t pb_base = static_cast<int64_t>(blk) * p_chunks * kBlock + threadIdx.x;
        int32_t sm_dot = 0, m_dot = 0;
        const uint4 *mb4 = reinterpret_cast<const uint4 *>(a->mag_bits + row * n_words);
        for (int ch = 0; ch < p_chunks; ++ch) {
            const uint4 pv = a->prefix_bits[pb_base + ch * kBlock];
            const uint4 mv = mb4[ch];
            const uint32_t sw[4] = {pv.x, pv.y, pv.z, pv.w};
            const uint32_t mw[4] = {mv.x, mv.y, mv.z, mv.w};
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int wi = ch * 4 + sub;
                sm_dot += static_cast<int32_t>(dot_1bit_word<kXBits>(sw[sub] & mw[sub], t_planes, n_words, wi));
                m_dot += static_cast<int32_t>(dot_1bit_word<kXBits>(mw[sub], t_planes, n_words, wi));
            }
        }
        if (a->P < a->K) {
            const uint32_t *tb = a->tail_bits + row * tail_words;
            const uint32_t *mb = a->mag_bits + row * n_words;
            for (int ti = 0; ti < tail_words; ++ti) {
                const int wi = p_words + ti;
                const uint32_t mw = mb[wi];
                sm_dot += static_cast<int32_t>(dot_1bit_word<kXBits>(tb[ti] & mw, t_planes, n_words, wi));
                m_dot += static_cast<int32_t>(dot_1bit_word<kXBits>(mw, t_planes, n_words, wi));
            }
        }
        const float4 m2 = a->meta2[row];
        const float c1_q = 2.0f * static_cast<float>(dot1) - tp.q_full_sum;
        const float extra_q = 2.0f * (2.0f * static_cast<float>(sm_dot) - static_cast<float>(m_dot));
        const float c_x2 = tp.x_min * m2.w + tp.delta * (c1_q + extra_q);
        const float est2 = fmaf(m2.x, c_x2, y_base);
        const float b2_scale = (tp.b_full / static_cast<float>(a->K)) * m2.z;
        const float var2 = fmaf(tp.a_rot, m2.y * m2.y, fmaf(b2_scale, m2.x * m2.x, sub_lo_var));
        const float rel2 = tp.slack_scale * (1.0f + fabsf(est2)) + 1e-4f;
        record_stage_stats(2, t, static_cast<int32_t>(row), ref, true_dot, est2, var2, sub_err, rel2, a->z_prod,
                           tp.x_raw_norm, tp.x_perp_norm, m2.y, lds_pos, lds_abs, a->counters, a->outliers,
                           a->outlier_cnt, lmax, lmin, ls1, ls2, ls3, ls4, lp, co);
    }
    record_one_stage_blocks(2, t, blk, gridDim.x, threadIdx.x % kWave, threadIdx.x / kWave, lmax, lmin, lp,
                            ls1, ls2, ls3, ls4, lds_pos, lds_abs, s_wmax, s_wmin, s_wpair, s_wmom, a);
}

}  // namespace

void audit_init_state(AuditStageState &st, const RabitqHead &h, const Q8DeviceView &w_q8, int64_t max_T,
                      hipStream_t stream) {
    FAF_CHECK(h.valid() && h.x_bits == kXBits && !h.use_dot8_k5,
              "audit_init_state: expected production Split-RaBitQ (x_bits=6, dot8_k5=false)");
    FAF_CHECK(max_T >= 1 && max_T <= kAuditMaxBatchT, "audit_init_state: bad max_T=", max_T);
    st.max_T = max_T;
    st.N = h.N;
    st.N_pad = h.N_pad;
    st.K = h.K;
    st.sub_hi = h.sub_hi;
    st.n_blocks_max = h.N_pad / kBlock;
    st.ks = (w_q8.K % 16 == 0 && w_q8.G >= 16 && (w_q8.G % 16) == 0) ? linear_q_split_k<8>(w_q8.K) : 1;

    if (h.sub_hi > 0) {
        st.c_hi_coalesced = DeviceBuffer<float>(static_cast<size_t>(st.N_pad * h.sub_hi), "audit_c_hi");
        const dim3 grid(static_cast<unsigned>(st.n_blocks_max), static_cast<unsigned>(std::min<int64_t>(h.sub_hi, 32)));
        audit_compute_c_hi_kernel<<<grid, kBlock, 0, stream>>>(
            w_q8, h.sub_e_bf16.get(), h.sub_hi, h.N, st.c_hi_coalesced.get());
        FAF_HIP_CHECK(hipGetLastError(), "audit_compute_c_hi_kernel launch");
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "audit_compute_c_hi_kernel sync");
    }

    const AuditWsLayout l = compute_audit_ws_layout(max_T, h.K, h.sub_R, h.sub_lo);
    st.ws_bytes = l.total;
    st.ws = DeviceBuffer<uint8_t>(l.total, "audit_ws");
    st.true_logits = DeviceBuffer<float>(static_cast<size_t>(max_T * h.N), "audit_true_logits");
    st.row_refs = DeviceBuffer<AuditRowRef>(static_cast<size_t>(max_T), "audit_row_refs");
    const CounterOffsets co = get_counter_offsets();
    st.counters_dev = DeviceBuffer<uint64_t>(co.total, "audit_counters");
    st.row_max_bits = DeviceBuffer<uint32_t>(static_cast<size_t>(max_T * 3), "audit_row_max_bits");
    st.block_moments = DeviceBuffer<double>(static_cast<size_t>(st.n_blocks_max * max_T * 3 * 4), "audit_blk_mom");
    st.block_minmax = DeviceBuffer<float>(static_cast<size_t>(st.n_blocks_max * max_T * 3 * 2), "audit_blk_mm");
    st.outliers = DeviceBuffer<AuditOutlier>(static_cast<size_t>(kAuditMaxOutliersPerBatch), "audit_outliers");
    st.outlier_cnt = DeviceBuffer<int32_t>(1, "audit_outlier_cnt");
    st.repro_out = DeviceBuffer<float>(1, "audit_repro_out");
    st.rank_out = DeviceBuffer<int32_t>(1, "audit_rank_out");
    st.args_dev = DeviceBuffer<AuditKernelArgs>(1, "audit_kargs");
    st.s01_buf = DeviceBuffer<float4>(static_cast<size_t>(max_T * h.N), "audit_s01");
}

void audit_compute_true_logits(AuditStageState &st, const void *x_bf16, const Q8DeviceView &w_q8, int64_t T,
                               int64_t n_valid, hipStream_t stream) {
    FAF_CHECK(T >= 1 && T <= st.max_T && n_valid >= 1 && n_valid <= st.N, "audit_compute_true_logits: bad shape");
    auto launch = [&](auto ks_c) {
        constexpr int KS = decltype(ks_c)::value;
        constexpr int kRowsPerBlock = (kBlock / kWave) / KS;
        const unsigned grid_x = static_cast<unsigned>((n_valid + kRowsPerBlock - 1) / kRowsPerBlock);
        audit_exact_q8_rows_kernel<KS><<<dim3(grid_x, static_cast<unsigned>(T)), kBlock, 0, stream>>>(
            static_cast<const uint16_t *>(x_bf16), w_q8, n_valid, st.true_logits.get());
    };
    if (st.ks == 1) launch(std::integral_constant<int, 1>{});
    else if (st.ks == 2) launch(std::integral_constant<int, 2>{});
    else if (st.ks == 4) launch(std::integral_constant<int, 4>{});
    else launch(std::integral_constant<int, 8>{});
    FAF_HIP_CHECK(hipGetLastError(), "audit_exact_q8_rows_kernel launch");
}

void audit_collect_batch(AuditStageState &st, const void *x_bf16, const RabitqHead &h, const Q8DeviceView &w_q8,
                         int64_t T, int64_t n_valid, const AuditRowRef *host_refs, AuditBatchCounters &out_counts,
                         std::vector<AuditOutlier> &out_outliers, hipStream_t stream) {
    (void)w_q8;
    std::memset(&out_counts, 0, sizeof(out_counts));
    for (int s = 0; s < kAuditStages; ++s) {
        out_counts.min_z[s] = std::numeric_limits<double>::infinity();
        out_counts.max_z[s] = -std::numeric_limits<double>::infinity();
    }
    out_outliers.clear();

    const CounterOffsets co = get_counter_offsets();
    const AuditWsLayout l = compute_audit_ws_layout(T, h.K, h.sub_R, h.sub_lo);
    auto *base = st.ws.get();
    auto *planes = reinterpret_cast<uint32_t *>(base + l.off_planes);
    auto *preps = reinterpret_cast<AuditTokenPrep *>(base + l.off_prep);
    float *sub_z = (h.sub_R > 0) ? reinterpret_cast<float *>(base + l.off_sub_z) : nullptr;
    float *sub_lo_rot = (h.sub_lo > 0) ? reinterpret_cast<float *>(base + l.off_sub_lo_rot) : nullptr;
    float *sub_lo_norm2 = (h.sub_lo > 0) ? reinterpret_cast<float *>(base + l.off_sub_lo_norm2) : nullptr;
    float *sub_lo_sum = (h.sub_lo > 0) ? reinterpret_cast<float *>(base + l.off_sub_lo_sum) : nullptr;

    FAF_HIP_CHECK(hipMemsetAsync(st.counters_dev.get(), 0, co.total * sizeof(uint64_t), stream), "audit zero counters");
    FAF_HIP_CHECK(hipMemsetAsync(st.outlier_cnt.get(), 0, sizeof(int32_t), stream), "audit zero outlier_cnt");
    FAF_HIP_CHECK(hipMemsetAsync(st.row_max_bits.get(), 0, static_cast<size_t>(T * 3) * sizeof(uint32_t), stream),
                  "audit zero row_max_bits");
    FAF_HIP_CHECK(hipMemcpyAsync(st.row_refs.get(), host_refs, static_cast<size_t>(T) * sizeof(AuditRowRef),
                                 hipMemcpyHostToDevice, stream), "audit upload row_refs");

    if (h.sub_R > 0) {
        audit_subspace_project_z_kernel<<<dim3(static_cast<unsigned>((h.sub_R + 7) / 8), static_cast<unsigned>(T)),
                                          kBlock, 0, stream>>>(
            static_cast<const uint16_t *>(x_bf16), h.sub_e_bf16.get(), h.K, h.sub_R, sub_z);
        if (h.sub_lo > 0) {
            const size_t lo_lds = static_cast<size_t>(2 * h.sub_lo) * sizeof(float);
            audit_subspace_lo_rot_kernel<<<static_cast<unsigned>(T), kBlock, lo_lds, stream>>>(
                sub_z, h.sub_lo_signs.get(), h.sub_R, h.sub_hi, h.sub_lo, sub_lo_rot, sub_lo_norm2, sub_lo_sum);
        }
    }
    const size_t prep_lds = static_cast<size_t>(2 * h.K) * sizeof(float);
    audit_prepare_inputs_kernel<<<static_cast<unsigned>(T), kBlock, prep_lds, stream>>>(
        static_cast<const uint16_t *>(x_bf16), h.sub_R > 0 ? h.sub_e_bf16.get() : nullptr, sub_z, h.sub_R, h.sub_hi,
        sub_lo_norm2, sub_lo_sum, h.sub_lo, h.use_mean ? h.mean_vec.get() : nullptr, h.mean_scale,
        h.use_col_scale ? h.inv_col_scale.get() : nullptr, h.rot_signs.get(), h.K, h.P, h.z, h.seed, planes, preps);

    const int64_t n_blocks = (n_valid + kBlock - 1) / kBlock;
    AuditKernelArgs kargs{
        h.prefix_bits.get(), h.meta0.get(), h.P < h.K ? h.tail_bits.get() : nullptr,
        h.P < h.K ? h.meta1.get() : nullptr, h.P < h.K ? h.c1_sum.get() : nullptr, h.mag_bits.get(), h.meta2.get(),
        h.sub_hi > 0 ? h.sub_q8.get() : nullptr, h.sub_hi > 0 ? h.sub_meta.get() : nullptr,
        h.sub_lo > 0 ? h.sub_q4.get() : nullptr, h.sub_lo > 0 ? h.sub_lo_meta.get() : nullptr,
        h.sub_hi > 0 ? st.c_hi_coalesced.get() : nullptr, sub_z, sub_lo_rot, sub_lo_sum, h.sub_R, h.sub_hi, h.sub_lo,
        planes, preps, st.true_logits.get(), st.row_refs.get(), h.N, h.K, h.P, n_valid, h.z, st.counters_dev.get(),
        st.row_max_bits.get(), st.block_moments.get(), st.block_minmax.get(), st.outliers.get(), st.outlier_cnt.get()};
    FAF_HIP_CHECK(hipMemcpyAsync(st.args_dev.get(), &kargs, sizeof(kargs), hipMemcpyHostToDevice, stream), "audit upload kargs");
    audit_subspace_s0_kernel<<<dim3(static_cast<unsigned>(n_blocks), static_cast<unsigned>(T)), kBlock, 0, stream>>>(st.args_dev.get(), st.s01_buf.get());
    audit_stage2_kernel<<<dim3(static_cast<unsigned>(n_blocks), static_cast<unsigned>(T)), kBlock, 0, stream>>>(st.args_dev.get(), st.s01_buf.get());
    FAF_HIP_CHECK(hipGetLastError(), "audit_stages_kernel launch");

    std::vector<uint64_t> hc(co.total);
    std::vector<uint32_t> hrm(static_cast<size_t>(T * 3));
    std::vector<AuditTokenPrep> hp(static_cast<size_t>(T));
    std::vector<double> hmom(static_cast<size_t>(n_blocks * T * 3 * 4));
    std::vector<float> hmm(static_cast<size_t>(n_blocks * T * 3 * 2));
    int32_t h_ocnt = 0;

    FAF_HIP_CHECK(hipMemcpyAsync(hc.data(), st.counters_dev.get(), co.total * sizeof(uint64_t), hipMemcpyDeviceToHost, stream), "audit d2h c");
    FAF_HIP_CHECK(hipMemcpyAsync(hrm.data(), st.row_max_bits.get(), hrm.size() * sizeof(uint32_t), hipMemcpyDeviceToHost, stream), "audit d2h rm");
    FAF_HIP_CHECK(hipMemcpyAsync(hp.data(), preps, hp.size() * sizeof(AuditTokenPrep), hipMemcpyDeviceToHost, stream), "audit d2h prep");
    FAF_HIP_CHECK(hipMemcpyAsync(hmom.data(), st.block_moments.get(), hmom.size() * sizeof(double), hipMemcpyDeviceToHost, stream), "audit d2h mom");
    FAF_HIP_CHECK(hipMemcpyAsync(hmm.data(), st.block_minmax.get(), hmm.size() * sizeof(float), hipMemcpyDeviceToHost, stream), "audit d2h mm");
    FAF_HIP_CHECK(hipMemcpyAsync(&h_ocnt, st.outlier_cnt.get(), sizeof(int32_t), hipMemcpyDeviceToHost, stream), "audit d2h ocnt");
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "audit sync");

    std::memcpy(out_counts.hist_pos, &hc[co.hist_pos], sizeof(out_counts.hist_pos));
    std::memcpy(out_counts.underflow_pos, &hc[co.underflow_pos], sizeof(out_counts.underflow_pos));
    std::memcpy(out_counts.overflow_pos, &hc[co.overflow_pos], sizeof(out_counts.overflow_pos));
    std::memcpy(out_counts.nonfinite_pos, &hc[co.nonfinite_pos], sizeof(out_counts.nonfinite_pos));
    std::memcpy(out_counts.hist_abs, &hc[co.hist_abs], sizeof(out_counts.hist_abs));
    std::memcpy(out_counts.overflow_abs, &hc[co.overflow_abs], sizeof(out_counts.overflow_abs));
    std::memcpy(out_counts.argmax_miss, &hc[co.argmax_miss], sizeof(out_counts.argmax_miss));
    std::memcpy(out_counts.topk_miss, &hc[co.topk_miss], sizeof(out_counts.topk_miss));
    std::memcpy(out_counts.minp005_miss, &hc[co.minp005_miss], sizeof(out_counts.minp005_miss));
    std::memcpy(out_counts.minp05_miss, &hc[co.minp05_miss], sizeof(out_counts.minp05_miss));
    std::memcpy(out_counts.topp95_miss, &hc[co.topp95_miss], sizeof(out_counts.topp95_miss));
    out_counts.sub_hi_cs_violations = hc[co.sub_hi_cs_viol];
    std::memcpy(out_counts.pairs_evaluated, &hc[co.pairs], sizeof(out_counts.pairs_evaluated));

    for (int64_t t = 0; t < T; ++t) {
        if (hp[static_cast<size_t>(t)].is_nan) {
            out_counts.nan_inf_rows += 1;
            continue;
        }
        out_counts.rows_evaluated += 1;
        for (int s = 0; s < kAuditStages; ++s) {
            if (s == 1 && h.P >= h.K) continue;
            const uint32_t bits = hrm[static_cast<size_t>(t * 3 + s)];
            if (bits == 0u) continue;
            const float rm = decode_order_key_hd(bits);
            if (!std::isfinite(rm)) continue;
            if (rm < 0.0f) out_counts.rowmax_under[s] += 1;
            else if (rm >= kAuditHistMax) out_counts.rowmax_over[s] += 1;
            else {
                const int b = static_cast<int>(rm * (1.0f / kAuditBinWidth));
                if (b >= 0 && b < kAuditHistBins) out_counts.hist_rowmax[s][b] += 1;
            }
        }
    }

    for (int64_t t = 0; t < T; ++t) {
        if (hp[static_cast<size_t>(t)].is_nan) continue;
        for (int64_t blk = 0; blk < n_blocks; ++blk) {
            const int64_t bidx = t * n_blocks + blk;
            for (int s = 0; s < kAuditStages; ++s) {
                if (s == 1 && h.P >= h.K) continue;
                out_counts.mom_s1[s] += hmom[static_cast<size_t>((bidx * 3 + s) * 4 + 0)];
                out_counts.mom_s2[s] += hmom[static_cast<size_t>((bidx * 3 + s) * 4 + 1)];
                out_counts.mom_s3[s] += hmom[static_cast<size_t>((bidx * 3 + s) * 4 + 2)];
                out_counts.mom_s4[s] += hmom[static_cast<size_t>((bidx * 3 + s) * 4 + 3)];
                const float mn = hmm[static_cast<size_t>((bidx * 3 + s) * 2 + 0)];
                const float mx = hmm[static_cast<size_t>((bidx * 3 + s) * 2 + 1)];
                if (std::isfinite(mn) && mn < out_counts.min_z[s]) out_counts.min_z[s] = mn;
                if (std::isfinite(mx) && mx > out_counts.max_z[s]) out_counts.max_z[s] = mx;
            }
        }
    }

    const int n_o = std::min(h_ocnt, kAuditMaxOutliersPerBatch);
    if (n_o > 0) {
        out_outliers.resize(static_cast<size_t>(n_o));
        FAF_HIP_CHECK(hipMemcpy(out_outliers.data(), st.outliers.get(), static_cast<size_t>(n_o) * sizeof(AuditOutlier),
                                hipMemcpyDeviceToHost), "audit d2h outliers");
    }
}

float audit_repro_q8_gpu(AuditStageState &st, const void *x_row_bf16, const Q8DeviceView &w_q8, int32_t token_id,
                         hipStream_t stream) {
    auto launch = [&](auto ks_c) {
        constexpr int KS = decltype(ks_c)::value;
        audit_repro_q8_row_kernel<KS><<<1, kBlock, 0, stream>>>(
            static_cast<const uint16_t *>(x_row_bf16), w_q8, token_id, st.repro_out.get());
    };
    if (st.ks == 1) launch(std::integral_constant<int, 1>{});
    else if (st.ks == 2) launch(std::integral_constant<int, 2>{});
    else if (st.ks == 4) launch(std::integral_constant<int, 4>{});
    else launch(std::integral_constant<int, 8>{});
    float v = 0.0f;
    FAF_HIP_CHECK(hipMemcpyAsync(&v, st.repro_out.get(), sizeof(float), hipMemcpyDeviceToHost, stream), "audit repro d2h");
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "audit repro sync");
    return v;
}

int32_t audit_rank_in_row(AuditStageState &st, int64_t t, int64_t n_valid, float target_val, hipStream_t stream) {
    audit_rank_in_row_kernel<<<1, kBlock, 0, stream>>>(st.true_logits.get() + t * st.N, n_valid, target_val,
                                                       st.rank_out.get());
    int32_t r = 1;
    FAF_HIP_CHECK(hipMemcpyAsync(&r, st.rank_out.get(), sizeof(int32_t), hipMemcpyDeviceToHost, stream), "audit rank d2h");
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "audit rank sync");
    return r;
}

}  // namespace faf::kernels
