#include "kernels/moe_mxfp4.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/linear_q4.hpp"
#include "kernels/math_utils.hpp"
#include "kernels/moe_grouped.hpp"
#include "kernels/wmma.hpp"

namespace faf::kernels {

namespace {

// Fast bit-trick OCP E2M1 + E8M0 -> BF16 bits (exact for s in [2, 253]; s==0 -> 0).
__device__ __forceinline__ uint32_t mxfp4_nibble_bf16(uint32_t v, uint32_t base, uint32_t keep) {
    const uint32_t t = v & 7u;
    const uint32_t r = base + ((t >= 2u) ? (t << 6) : 0u);
    return t ? (((r | ((v & 8u) << 12)) & keep)) : 0u;
}

__device__ __forceinline__ uint32_t mxfp4_pair_bf16(uint32_t byte, uint32_t base, uint32_t keep) {
    return mxfp4_nibble_bf16(byte & 15u, base, keep) | (mxfp4_nibble_bf16(byte >> 4, base, keep) << 16);
}

__device__ __forceinline__ float e2m1_decode_f32(uint32_t nib) {
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kLut[nib & 0xFu];
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t s) {
    return s == 0 ? 5.8774717541114375e-39f : __uint_as_float(static_cast<uint32_t>(s) << 23);
}

__device__ __forceinline__ float clamped_relu2_f32(float x, float clamp_scale) {
    if (x <= 0.0f) return 0.0f;
    const float c = clamp_scale * tanhf(x / clamp_scale);
    const float r = fmaxf(0.0f, c);
    return r * r;
}

__device__ __forceinline__ float wave32_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down(v, off, 32);
    }
    return v;
}

constexpr int kDecodeChunk = 1024;
constexpr int kDecodeWaves = 8;
constexpr int kDecodeThreads = kDecodeWaves * 32;  // 256
constexpr int kDedupThreads = 128;                // 4 waves = 16 rows/block (w1 8-lane) or 4 rows/block (w2 32-lane)

__device__ __forceinline__ void init_e2m1_lut_lds(uint32_t *__restrict__ s_lut, int tid, int nthreads) {
    constexpr uint32_t c_lo0 = 0xC0800000u;
    constexpr uint32_t c_lo1 = 0xC0804000u;
    constexpr uint32_t c_hi0 = 0x3F3F3F00u;
    constexpr uint32_t c_hi1 = 0x40404040u;
    for (int i = tid; i < 256; i += nthreads) {
        const uint32_t a_mag = static_cast<uint32_t>(i) & 7u;
        const uint32_t b_mag = (static_cast<uint32_t>(i) >> 4) & 7u;
        const uint32_t sel_lo = a_mag | (b_mag << 16);
        const uint32_t lo_b = __builtin_amdgcn_perm(c_lo1, c_lo0, sel_lo);
        const uint32_t hi_b = __builtin_amdgcn_perm(c_hi1, c_hi0, sel_lo << 8);
        const uint32_t sgn = ((static_cast<uint32_t>(i) & 0x08u) << 12) | ((static_cast<uint32_t>(i) & 0x80u) << 24);
        s_lut[i] = lo_b | hi_b | sgn;
    }
}

template <typename T, int NThreads = kDecodeThreads>
__device__ __forceinline__ void stage_vec_lds(const T *__restrict__ src, uint16_t *__restrict__ lds, int64_t kc,
                                              int tid) {
    if constexpr (sizeof(T) == 2) {
        const int64_t vecs = kc >> 3;
        for (int64_t i = tid; i < vecs; i += NThreads) {
            *reinterpret_cast<uint4 *>(lds + i * 8) = *reinterpret_cast<const uint4 *>(src + i * 8);
        }
        for (int64_t i = vecs * 8 + tid; i < kc; i += NThreads) {
            lds[i] = src[i];
        }
    } else {
        float *lds_f = reinterpret_cast<float *>(lds);
        const int64_t vecs = kc >> 2;
        for (int64_t i = tid; i < vecs; i += NThreads) {
            *reinterpret_cast<float4 *>(lds_f + i * 4) = *reinterpret_cast<const float4 *>(src + i * 4);
        }
        for (int64_t i = vecs * 4 + tid; i < kc; i += NThreads) {
            lds_f[i] = src[i];
        }
    }
}

__device__ __forceinline__ void unpack_mxfp4_q4(const uint32_t *__restrict__ s_lut, uint4 q4, uint32_t (&p)[16]) {
    const uint32_t words[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t word = words[w];
        p[w * 4 + 0] = s_lut[word & 0xFFu];
        p[w * 4 + 1] = s_lut[(word >> 8) & 0xFFu];
        p[w * 4 + 2] = s_lut[(word >> 16) & 0xFFu];
        p[w * 4 + 3] = s_lut[(word >> 24) & 0xFFu];
    }
}

template <typename T>
__device__ __forceinline__ float dot_mxfp4_unpacked_lds(const uint32_t (&p)[16], float sc,
                                                        const uint16_t *__restrict__ x_lds, int64_t lk, float acc) {
    float bsum = 0.0f;
    if constexpr (sizeof(T) == 2) {
        const uint32_t *x32 = reinterpret_cast<const uint32_t *>(x_lds + lk);
#pragma unroll
        for (int j = 0; j < 16; ++j) bsum = dot2(p[j], x32[j], bsum);
    } else {
        const float *xf = reinterpret_cast<const float *>(x_lds) + lk;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint32_t pv = p[j];
            bsum += __uint_as_float((pv & 0xFFFFu) << 16) * xf[j * 2 + 0];
            bsum += __uint_as_float(pv & 0xFFFF0000u) * xf[j * 2 + 1];
        }
    }
    return fmaf(bsum, sc, acc);
}

template <typename T>
__device__ __forceinline__ float dot_mxfp4_row_lds_wave32(const uint32_t *__restrict__ s_lut,
                                                          const uint16_t *__restrict__ x_lds,
                                                          const uint8_t *__restrict__ q_row,
                                                          const uint8_t *__restrict__ sc_row, int64_t k0, int64_t kc,
                                                          int lane) {
    const int64_t num_blk = kc >> 5;
    float acc = 0.0f;
    for (int64_t blk = lane; blk < num_blk; blk += 32) {
        const int64_t gk = k0 + (blk << 5);
        const float sc = ue8m0_to_f32(sc_row[gk >> 5]);
        const uint4 q4 = *reinterpret_cast<const uint4 *>(q_row + (gk >> 1));
        uint32_t p[16];
        unpack_mxfp4_q4(s_lut, q4, p);
        acc = dot_mxfp4_unpacked_lds<T>(p, sc, x_lds, blk << 5, acc);
    }
    return acc;
}

// 8-lane per row (4 rows/Wave32, 16 rows/block) for K % 256 == 0 (e.g. K=768 -> 24 blocks, 3 blocks/lane).
template <typename T>
__launch_bounds__(kDedupThreads) FAF_CUMODE __global__
void mxfp4_gather_clamped_relu2_8lane_kernel(const T *__restrict__ x, const uint8_t *__restrict__ w_q,
                                             const uint8_t *__restrict__ w_sc, int64_t E, const int32_t *__restrict__ ids,
                                             int64_t M, int64_t A, int64_t I, int64_t K, T *__restrict__ h,
                                             float clamp_scale) {
    __shared__ __align__(16) uint16_t s_x[sizeof(T) == 2 ? kDecodeChunk : kDecodeChunk * 2];
    __shared__ uint32_t s_lut[256];
    const int tid = threadIdx.x;
    init_e2m1_lut_lds(s_lut, tid, kDedupThreads);

    const int ma = static_cast<int>(blockIdx.y);
    if (ma >= M * A) return;
    const int lane = tid & 31;
    const int sub_row = lane >> 3;   // 0..3
    const int sub_lane = lane & 7;   // 0..7
    const int64_t n = static_cast<int64_t>(blockIdx.x) * 16 + (tid >> 5) * 4 + sub_row;

    const int32_t eid = faf_uniform_i32(ids[ma]);
    if (eid < 0 || eid >= E) {
        if (n < I && sub_lane == 0) store(h, static_cast<int64_t>(ma) * I + n, 0.0f);
        return;
    }

    const int64_t m = ma / A;
    const int64_t row = static_cast<int64_t>(eid) * I + n;
    const uint8_t *q_row = w_q + row * (K >> 1);
    const uint8_t *sc_row = w_sc + row * (K >> 5);
    const bool live = (n < I);

    float acc = 0.0f;
    for (int64_t k0 = 0; k0 < K; k0 += kDecodeChunk) {
        const int64_t kc = (K - k0 < kDecodeChunk) ? (K - k0) : kDecodeChunk;
        stage_vec_lds<T, kDedupThreads>(x + m * K + k0, s_x, kc, tid);
        __syncthreads();
        if (live) {
            const int64_t num_blk = kc >> 5;
            for (int64_t blk = sub_lane; blk < num_blk; blk += 8) {
                const int64_t gk = k0 + (blk << 5);
                const float sc = ue8m0_to_f32(sc_row[gk >> 5]);
                const uint4 q4 = *reinterpret_cast<const uint4 *>(q_row + (gk >> 1));
                uint32_t p[16];
                unpack_mxfp4_q4(s_lut, q4, p);
                acc = dot_mxfp4_unpacked_lds<T>(p, sc, s_x, blk << 5, acc);
            }
        }
        __syncthreads();
    }
    if (live) {
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) acc += __shfl_down(acc, off, 32);
        if (sub_lane == 0) {
            store(h, static_cast<int64_t>(ma) * I + n, clamped_relu2_f32(acc, clamp_scale));
        }
    }
}

// Small-T deduplicated gather + clamped_relu2 (uses moe_dedup_small workspace, bit-identical to 8-lane M=1).
template <typename T, int SlotBatch = 4, int Chunk = 768>
__launch_bounds__(kDedupThreads) FAF_CUMODE __global__
void mxfp4_gather_clamped_relu2_dedup_kernel(const T *__restrict__ x, const uint8_t *__restrict__ w_q,
                                             const uint8_t *__restrict__ w_sc, int64_t E,
                                             const int32_t *__restrict__ ws, int64_t M, int64_t A, int64_t I, int64_t K,
                                             T *__restrict__ h, float clamp_scale) {
    const int32_t n_unique = faf_uniform_i32(ws[0]);
    const int u = static_cast<int>(blockIdx.y);
    if (u >= n_unique) return;

    const int64_t S = M * A;
    const int32_t *u_expert = ws + 1;
    const int32_t *u_count = u_expert + S;
    const int32_t *u_slots = u_count + S;

    const int32_t eid = faf_uniform_i32(u_expert[u]);
    const int cnt = faf_uniform_i32(u_count[u]);
    const int32_t *slots = u_slots + u * kSmallDedupMaxM;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int sub_row = lane >> 3;
    const int sub_lane = lane & 7;
    const int64_t n = static_cast<int64_t>(blockIdx.x) * 16 + (tid >> 5) * 4 + sub_row;
    const bool live = (n < I);

    if (eid < 0 || eid >= E) {
        if (live && sub_lane == 0) {
            for (int r = 0; r < cnt; ++r) store(h, static_cast<int64_t>(slots[r]) * I + n, 0.0f);
        }
        return;
    }

    __shared__ __align__(16) uint16_t s_x[SlotBatch * (sizeof(T) == 2 ? Chunk : Chunk * 2)];
    __shared__ uint32_t s_lut[256];
    init_e2m1_lut_lds(s_lut, tid, kDedupThreads);

    const int64_t row = static_cast<int64_t>(eid) * I + n;
    const uint8_t *q_row = w_q + row * (K >> 1);
    const uint8_t *sc_row = w_sc + row * (K >> 5);
    constexpr int64_t kLdsStride = (sizeof(T) == 2) ? Chunk : (Chunk * 2);

    for (int r0 = 0; r0 < cnt; r0 += SlotBatch) {
        const int batch = (cnt - r0 < SlotBatch) ? (cnt - r0) : SlotBatch;
        float acc[SlotBatch];
#pragma unroll
        for (int r = 0; r < SlotBatch; ++r) acc[r] = 0.0f;

        for (int64_t k0 = 0; k0 < K; k0 += Chunk) {
            const int64_t kc = (K - k0 < Chunk) ? (K - k0) : Chunk;
            for (int r = 0; r < batch; ++r) {
                const int64_t m = slots[r0 + r] / A;
                stage_vec_lds<T, kDedupThreads>(x + m * K + k0, s_x + r * kLdsStride, kc, tid);
            }
            __syncthreads();
            if (live) {
                const int64_t num_blk = kc >> 5;
                for (int64_t blk = sub_lane; blk < num_blk; blk += 8) {
                    const int64_t gk = k0 + (blk << 5);
                    const float sc = ue8m0_to_f32(sc_row[gk >> 5]);
                    const uint4 q4 = *reinterpret_cast<const uint4 *>(q_row + (gk >> 1));
                    uint32_t p[16];
                    unpack_mxfp4_q4(s_lut, q4, p);
                    for (int r = 0; r < batch; ++r) {
                        acc[r] = dot_mxfp4_unpacked_lds<T>(p, sc, s_x + r * kLdsStride, blk << 5, acc[r]);
                    }
                }
            }
            if (k0 + Chunk < K || r0 + SlotBatch < cnt) __syncthreads();
        }
        if (live) {
            for (int r = 0; r < batch; ++r) {
                float v = acc[r];
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
                if (sub_lane == 0) {
                    store(h, static_cast<int64_t>(slots[r0 + r]) * I + n, clamped_relu2_f32(v, clamp_scale));
                }
            }
        }
    }
}

template <typename T>
__launch_bounds__(kDecodeThreads) FAF_CUMODE __global__
void mxfp4_gather_clamped_relu2_kernel(const T *__restrict__ x, const uint8_t *__restrict__ w_q,
                                       const uint8_t *__restrict__ w_sc, int64_t E, const int32_t *__restrict__ ids,
                                       int64_t M, int64_t A, int64_t I, int64_t K, T *__restrict__ h,
                                       float clamp_scale) {
    __shared__ __align__(16) uint16_t s_x[sizeof(T) == 2 ? kDecodeChunk : kDecodeChunk * 2];
    __shared__ uint32_t s_lut[256];
    const int tid = threadIdx.x;
    init_e2m1_lut_lds(s_lut, tid, kDecodeThreads);
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t n = static_cast<int64_t>(blockIdx.x) * kDecodeWaves + wave_id;
    const int64_t ma = static_cast<int64_t>(blockIdx.y);
    if (ma >= M * A) return;

    const int64_t m = ma / A;
    const int32_t eid = faf_uniform_i32(ids[ma]);
    if (eid < 0 || eid >= E) {
        if (n < I && lane == 0) store(h, ma * I + n, 0.0f);
        return;
    }

    const int64_t row = static_cast<int64_t>(eid) * I + n;
    const uint8_t *q_row = w_q + row * (K >> 1);
    const uint8_t *sc_row = w_sc + row * (K >> 5);
    const bool live = (n < I);

    float acc = 0.0f;
    for (int64_t k0 = 0; k0 < K; k0 += kDecodeChunk) {
        const int64_t kc = (K - k0 < kDecodeChunk) ? (K - k0) : kDecodeChunk;
        stage_vec_lds(x + m * K + k0, s_x, kc, tid);
        __syncthreads();
        if (live) {
            acc += dot_mxfp4_row_lds_wave32<T>(s_lut, s_x, q_row, sc_row, k0, kc, lane);
        }
        __syncthreads();
    }
    if (live) {
        acc = wave32_sum(acc);
        if (lane == 0) {
            store(h, ma * I + n, clamped_relu2_f32(acc, clamp_scale));
        }
    }
}

// 32-lane per row (4 rows/block), NO s_h LDS staging and NO inner-loop __syncthreads().
// Reads h directly from L0/L1 cache via uint4 loads.

template <typename T>
__device__ __forceinline__ float dot_mxfp4_q4_global(const uint32_t *__restrict__ s_lut, uint4 q4, float sc,
                                                     const T *__restrict__ h_row, int64_t gk, float acc) {
    float bsum = 0.0f;
    const uint32_t words[4] = {q4.x, q4.y, q4.z, q4.w};
    if constexpr (sizeof(T) == 2) {
        const uint4 *hp = reinterpret_cast<const uint4 *>(h_row + gk);
        const uint4 h0 = hp[0], h1 = hp[1], h2 = hp[2], h3 = hp[3];
        const uint32_t hw[16] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w,
                                 h2.x, h2.y, h2.z, h2.w, h3.x, h3.y, h3.z, h3.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t wd = words[w];
            bsum = dot2(s_lut[wd & 0xFFu], hw[w * 4 + 0], bsum);
            bsum = dot2(s_lut[(wd >> 8) & 0xFFu], hw[w * 4 + 1], bsum);
            bsum = dot2(s_lut[(wd >> 16) & 0xFFu], hw[w * 4 + 2], bsum);
            bsum = dot2(s_lut[(wd >> 24) & 0xFFu], hw[w * 4 + 3], bsum);
        }
    } else {
        const float *hf = h_row + gk;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t wd = words[w];
            const uint32_t p0 = s_lut[wd & 0xFFu];
            const uint32_t p1 = s_lut[(wd >> 8) & 0xFFu];
            const uint32_t p2 = s_lut[(wd >> 16) & 0xFFu];
            const uint32_t p3 = s_lut[(wd >> 24) & 0xFFu];
            bsum += __uint_as_float((p0 & 0xFFFFu) << 16) * hf[w * 8 + 0];
            bsum += __uint_as_float(p0 & 0xFFFF0000u) * hf[w * 8 + 1];
            bsum += __uint_as_float((p1 & 0xFFFFu) << 16) * hf[w * 8 + 2];
            bsum += __uint_as_float(p1 & 0xFFFF0000u) * hf[w * 8 + 3];
            bsum += __uint_as_float((p2 & 0xFFFFu) << 16) * hf[w * 8 + 4];
            bsum += __uint_as_float(p2 & 0xFFFF0000u) * hf[w * 8 + 5];
            bsum += __uint_as_float((p3 & 0xFFFFu) << 16) * hf[w * 8 + 6];
            bsum += __uint_as_float(p3 & 0xFFFF0000u) * hf[w * 8 + 7];
        }
    }
    return fmaf(bsum, sc, acc);
}

__device__ __forceinline__ uint4 mxfp4_load_nt_u4(const uint4 *p) {
    using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
    const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4 *>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

// 32-lane per row (4 rows/block), NO s_h LDS staging and NO inner-loop __syncthreads().
// Reads h directly from L0/L1 cache via uint4 loads; exact 0-ULP order vs mxfp4_combine_partial_kernel.
template <typename T>
__launch_bounds__(kDedupThreads) FAF_CUMODE __global__
void mxfp4_combine_partial_nolds_kernel(const T *__restrict__ h, const uint8_t *__restrict__ w_q,
                                        const uint8_t *__restrict__ w_sc, int64_t E, const int32_t *__restrict__ ids,
                                        int64_t M, int64_t A, int64_t K_out, int64_t I, float *__restrict__ partial) {
    __shared__ uint32_t s_lut[256];
    const int tid = threadIdx.x;
    init_e2m1_lut_lds(s_lut, tid, kDedupThreads);
    __syncthreads();

    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t n = static_cast<int64_t>(blockIdx.x) * 4 + wave_id;
    const int64_t ma = static_cast<int64_t>(blockIdx.y);
    if (ma >= M * A || n >= K_out) return;

    const int32_t eid = faf_uniform_i32(ids[ma]);
    if (eid < 0 || eid >= E) {
        if (lane == 0) partial[ma * K_out + n] = 0.0f;
        return;
    }

    const int64_t row = static_cast<int64_t>(eid) * K_out + n;
    const uint8_t *q_row = w_q + row * (I >> 1);
    const uint8_t *sc_row = w_sc + row * (I >> 5);
    const T *h_row = h + ma * I;
    const int64_t num_blk = I >> 5;

    float acc = 0.0f;
    for (int64_t blk = lane; blk < num_blk; blk += 32) {
        const float sc = ue8m0_to_f32(__builtin_nontemporal_load(sc_row + blk));
        const uint4 q4 = mxfp4_load_nt_u4(reinterpret_cast<const uint4 *>(q_row + (blk << 4)));
        acc = dot_mxfp4_q4_global<T>(s_lut, q4, sc, h_row, blk << 5, acc);
    }
    acc = wave32_sum(acc);
    if (lane == 0) partial[ma * K_out + n] = acc;
}

// Fast BF16 K=768 dedup gather: non-temporal streaming loads for w1_q/w1_sc keep x (<=48 KiB at M=32) pinned
// in L1/L2 without s_x LDS staging or barriers. All 3 blocks/lane are unpacked once across all routed tokens
// per unique expert. Exact 0-ULP order vs mxfp4_gather_clamped_relu2_dedup_kernel.
__launch_bounds__(kDedupThreads) FAF_CUMODE __global__
void mxfp4_gather_clamped_relu2_dedup_k768_nt_kernel(const uint16_t *__restrict__ x, const uint8_t *__restrict__ w_q,
                                                     const uint8_t *__restrict__ w_sc, int64_t E,
                                                     const int32_t *__restrict__ ws, int64_t M, int64_t A, int64_t I,
                                                     uint16_t *__restrict__ h, float clamp_scale) {
    constexpr int64_t K = 768;
    const int32_t n_unique = faf_uniform_i32(ws[0]);
    const int u = static_cast<int>(blockIdx.y);
    if (u >= n_unique) return;

    const int64_t S = M * A;
    const int32_t *u_expert = ws + 1;
    const int32_t *u_count = u_expert + S;
    const int32_t *u_slots = u_count + S;

    const int32_t eid = faf_uniform_i32(u_expert[u]);
    const int cnt = faf_uniform_i32(u_count[u]);
    const int32_t *slots = u_slots + u * kSmallDedupMaxM;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int sub_row = lane >> 3;
    const int sub_lane = lane & 7;
    const int64_t n = static_cast<int64_t>(blockIdx.x) * 16 + (tid >> 5) * 4 + sub_row;
    if (n >= I) return;

    if (eid < 0 || eid >= E) {
        if (sub_lane == 0) {
            for (int r = 0; r < cnt; ++r) store(h, static_cast<int64_t>(slots[r]) * I + n, 0.0f);
        }
        return;
    }

    __shared__ uint32_t s_lut[256];
    init_e2m1_lut_lds(s_lut, tid, kDedupThreads);
    __syncthreads();

    const int64_t row = static_cast<int64_t>(eid) * I + n;
    const uint4 *qb = reinterpret_cast<const uint4 *>(w_q + row * (K >> 1));
    const uint8_t *sc_row = w_sc + row * (K >> 5);

    uint4 q4s[3];
    float scs[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int blk = sub_lane + k * 8;
        q4s[k] = mxfp4_load_nt_u4(qb + blk);
        scs[k] = ue8m0_to_f32(__builtin_nontemporal_load(sc_row + blk));
    }
    uint32_t p[3][16];
#pragma unroll
    for (int k = 0; k < 3; ++k) unpack_mxfp4_q4(s_lut, q4s[k], p[k]);

    for (int r = 0; r < cnt; ++r) {
        const int32_t sl = slots[r];
        const uint16_t *xp = x + static_cast<int64_t>(sl / A) * K;
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int blk = sub_lane + k * 8;
            const uint4 *xv = reinterpret_cast<const uint4 *>(xp + (blk << 5));
            float bs = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 x4 = xv[i];
                bs = dot2(p[k][i * 4 + 0], x4.x, bs);
                bs = dot2(p[k][i * 4 + 1], x4.y, bs);
                bs = dot2(p[k][i * 4 + 2], x4.z, bs);
                bs = dot2(p[k][i * 4 + 3], x4.w, bs);
            }
            acc = fmaf(bs, scs[k], acc);
        }
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) acc += __shfl_down(acc, off, 32);
        if (sub_lane == 0) {
            store(h, static_cast<int64_t>(sl) * I + n, clamped_relu2_f32(acc, clamp_scale));
        }
    }
}

// Fast BF16 I=4096 non-dedup combine partial (M=1 decode): 4 blocks/lane issued upfront with NT loads.
__launch_bounds__(kDedupThreads) FAF_CUMODE __global__
void mxfp4_combine_partial_i4096_nt_kernel(const uint16_t *__restrict__ h, const uint8_t *__restrict__ w_q,
                                             const uint8_t *__restrict__ w_sc, int64_t E,
                                             const int32_t *__restrict__ ids, int64_t M, int64_t A, int64_t K_out,
                                             float *__restrict__ partial) {
    constexpr int64_t I = 4096;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t n = static_cast<int64_t>(blockIdx.x) * 4 + wave_id;
    const int64_t ma = static_cast<int64_t>(blockIdx.y);
    if (ma >= M * A) return;

    const int32_t eid = faf_uniform_i32(ids[ma]);
    if (eid < 0 || eid >= E) {
        if (n < K_out && lane == 0) partial[ma * K_out + n] = 0.0f;
        return;
    }

    __shared__ uint32_t s_lut[256];
    init_e2m1_lut_lds(s_lut, tid, kDedupThreads);
    __syncthreads();
    if (n >= K_out) return;

    const int64_t row = static_cast<int64_t>(eid) * K_out + n;
    const uint4 *qb = reinterpret_cast<const uint4 *>(w_q + row * (I >> 1));
    const uint8_t *sc_row = w_sc + row * (I >> 5);
    const uint16_t *hp = h + ma * I;

    uint4 q4s[4];
    float scs[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int blk = lane + k * 32;
        q4s[k] = mxfp4_load_nt_u4(qb + blk);
        scs[k] = ue8m0_to_f32(__builtin_nontemporal_load(sc_row + blk));
    }
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint32_t p[16];
        unpack_mxfp4_q4(s_lut, q4s[k], p);
        const int blk = lane + k * 32;
        const uint4 *xv = reinterpret_cast<const uint4 *>(hp + (blk << 5));
        float bs = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 x4 = xv[i];
            bs = dot2(p[i * 4 + 0], x4.x, bs);
            bs = dot2(p[i * 4 + 1], x4.y, bs);
            bs = dot2(p[i * 4 + 2], x4.z, bs);
            bs = dot2(p[i * 4 + 3], x4.w, bs);
        }
        acc = fmaf(bs, scs[k], acc);
    }
    acc = wave32_sum(acc);
    if (lane == 0) partial[ma * K_out + n] = acc;
}

// Fast BF16 I=4096 dedup combine partial: non-temporal streaming loads for w2_q/w2_sc keep h pinned in
// L2/MALL, all 4 blocks/lane issued upfront and unpacked once across all routed tokens for each expert.
// Exact 0-ULP order vs mxfp4_combine_partial_nolds_kernel.
__launch_bounds__(kDedupThreads) FAF_CUMODE __global__
void mxfp4_combine_partial_dedup_i4096_nt_kernel(const uint16_t *__restrict__ h, const uint8_t *__restrict__ w_q,
                                                   const uint8_t *__restrict__ w_sc, int64_t E,
                                                   const int32_t *__restrict__ ws, int64_t M, int64_t A,
                                                   int64_t K_out, float *__restrict__ partial) {
    constexpr int64_t I = 4096;
    const int32_t n_unique = faf_uniform_i32(ws[0]);
    const int u = static_cast<int>(blockIdx.y);
    if (u >= n_unique) return;

    const int64_t S = M * A;
    const int32_t *u_expert = ws + 1;
    const int32_t *u_count = u_expert + S;
    const int32_t *u_slots = u_count + S;

    const int32_t eid = faf_uniform_i32(u_expert[u]);
    const int cnt = faf_uniform_i32(u_count[u]);
    const int32_t *slots = u_slots + u * kSmallDedupMaxM;

    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t n = static_cast<int64_t>(blockIdx.x) * 4 + wave_id;

    if (eid < 0 || eid >= E) {
        if (n < K_out && lane == 0) {
            for (int r = 0; r < cnt; ++r) partial[static_cast<int64_t>(slots[r]) * K_out + n] = 0.0f;
        }
        return;
    }

    __shared__ uint32_t s_lut[256];
    init_e2m1_lut_lds(s_lut, tid, kDedupThreads);
    __syncthreads();
    if (n >= K_out) return;

    const int64_t row = static_cast<int64_t>(eid) * K_out + n;
    const uint4 *qb = reinterpret_cast<const uint4 *>(w_q + row * (I >> 1));
    const uint8_t *sc_row = w_sc + row * (I >> 5);

    uint4 q4s[4];
    float scs[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int blk = lane + k * 32;
        q4s[k] = mxfp4_load_nt_u4(qb + blk);
        scs[k] = ue8m0_to_f32(__builtin_nontemporal_load(sc_row + blk));
    }
    uint32_t p[4][16];
#pragma unroll
    for (int k = 0; k < 4; ++k) unpack_mxfp4_q4(s_lut, q4s[k], p[k]);

    for (int r = 0; r < cnt; ++r) {
        const uint16_t *hp = h + static_cast<int64_t>(slots[r]) * I;
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int blk = lane + k * 32;
            const uint4 *xv = reinterpret_cast<const uint4 *>(hp + (blk << 5));
            float bs = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 x4 = xv[i];
                bs = dot2(p[k][i * 4 + 0], x4.x, bs);
                bs = dot2(p[k][i * 4 + 1], x4.y, bs);
                bs = dot2(p[k][i * 4 + 2], x4.z, bs);
                bs = dot2(p[k][i * 4 + 3], x4.w, bs);
            }
            acc = fmaf(bs, scs[k], acc);
        }
        const float v = wave32_sum(acc);
        if (lane == 0) partial[static_cast<int64_t>(slots[r]) * K_out + n] = v;
    }
}

// 32-lane per row (4 rows/block) dedup combine partial, NO s_h LDS staging and NO inner-loop __syncthreads().
// Uses inline LUT lookup (no p[16] live across slots) with SlotBatch = 2; measured fastest on M=8 (nu=43).
template <typename T, int SlotBatch = 2>
__launch_bounds__(kDedupThreads) FAF_CUMODE __global__
void mxfp4_combine_partial_dedup_nolds_kernel(const T *__restrict__ h, const uint8_t *__restrict__ w_q,
                                              const uint8_t *__restrict__ w_sc, int64_t E,
                                              const int32_t *__restrict__ ws, int64_t M, int64_t A, int64_t K_out,
                                              int64_t I, float *__restrict__ partial) {
    const int32_t n_unique = faf_uniform_i32(ws[0]);
    const int u = static_cast<int>(blockIdx.y);
    if (u >= n_unique) return;

    const int64_t S = M * A;
    const int32_t *u_expert = ws + 1;
    const int32_t *u_count = u_expert + S;
    const int32_t *u_slots = u_count + S;

    const int32_t eid = faf_uniform_i32(u_expert[u]);
    const int cnt = faf_uniform_i32(u_count[u]);
    const int32_t *slots = u_slots + u * kSmallDedupMaxM;

    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t n = static_cast<int64_t>(blockIdx.x) * 4 + wave_id;

    if (eid < 0 || eid >= E) {
        if (n < K_out && lane == 0) {
            for (int r = 0; r < cnt; ++r) partial[static_cast<int64_t>(slots[r]) * K_out + n] = 0.0f;
        }
        return;
    }

    __shared__ uint32_t s_lut[256];
    init_e2m1_lut_lds(s_lut, tid, kDedupThreads);
    __syncthreads();
    if (n >= K_out) return;

    const int64_t row = static_cast<int64_t>(eid) * K_out + n;
    const uint8_t *q_row = w_q + row * (I >> 1);
    const uint8_t *sc_row = w_sc + row * (I >> 5);
    const int64_t num_blk = I >> 5;

    for (int r0 = 0; r0 < cnt; r0 += SlotBatch) {
        const int batch = (cnt - r0 < SlotBatch) ? (cnt - r0) : SlotBatch;
        float acc[SlotBatch];
#pragma unroll
        for (int r = 0; r < SlotBatch; ++r) acc[r] = 0.0f;

        for (int64_t blk = lane; blk < num_blk; blk += 32) {
            const float sc = ue8m0_to_f32(sc_row[blk]);
            const uint4 q4 = *reinterpret_cast<const uint4 *>(q_row + (blk << 4));
            const int64_t gk = blk << 5;
            for (int r = 0; r < batch; ++r) {
                acc[r] = dot_mxfp4_q4_global<T>(s_lut, q4, sc, h + static_cast<int64_t>(slots[r0 + r]) * I, gk, acc[r]);
            }
        }
        for (int r = 0; r < batch; ++r) {
            const float v = wave32_sum(acc[r]);
            if (lane == 0) partial[static_cast<int64_t>(slots[r0 + r]) * K_out + n] = v;
        }
    }
}

template <typename PartialT>
__device__ __forceinline__ float load_partial_f32(const PartialT *p, int64_t idx) {
    if constexpr (sizeof(PartialT) == 2) {
        return __uint_as_float(static_cast<uint32_t>(p[idx]) << 16);
    } else {
        return p[idx];
    }
}

template <typename T, typename PartialT = float>
__launch_bounds__(256) __global__
void mxfp4_combine_reduce_kernel(const PartialT *__restrict__ partial, const int32_t *__restrict__ ids,
                                 const float *__restrict__ coef, int64_t E, int64_t M, int64_t A, int64_t K_out,
                                 T *__restrict__ y) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = M * K_out;
    if (idx >= total) return;
    const int64_t m = idx / K_out;
    const int64_t n = idx - m * K_out;

    float acc = 0.0f;
    for (int64_t a = 0; a < A; ++a) {
        const int64_t ma = m * A + a;
        const int32_t eid = ids[ma];
        const float c = coef[ma];
        if (eid >= 0 && eid < E && c != 0.0f) {
            acc += c * load_partial_f32(partial, ma * K_out + n);
        }
    }
    store(y, idx, acc);
}

__device__ __forceinline__ uint16_t bf16_bits_to_f16_rtz(uint16_t b) {
    const uint32_t pair = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(bf16_bits_to_f32(b), 0.0f));
    return static_cast<uint16_t>(pair & 0xFFFFu);
}

template <typename T, bool Decode = false, typename PartialT = float>
__launch_bounds__(256) __global__
void mxfp4_combine_reduce_rmsnorm_kernel(const PartialT *__restrict__ partial, const int32_t *__restrict__ ids,
                                         const float *__restrict__ coef, int64_t E, int64_t M, int64_t A,
                                         int64_t K_out, const float *__restrict__ norm_w, float eps,
                                         T *__restrict__ y, uint16_t *__restrict__ y_packed_f16 = nullptr,
                                         int64_t R_pad = 0) {
    __shared__ float s_red[8];
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    constexpr int kMaxPerThread = Decode ? 3 : 8;
    float vals[kMaxPerThread];
    float ss = 0.0f;
    int k = 0;
    if constexpr (Decode) {
        // The 768-wide decode row has exactly three elements per lane. Visit each
        // route once, preserving both the expert order and the sum of squares.
        float acc[3] = {};
        for (int64_t a = 0; a < 10; ++a) {
            const int64_t ma = m * 10 + a;
            const int32_t eid = ids[ma];
            const float c = coef[ma];
            if (eid >= 0 && eid < E && c != 0.0f) {
#pragma unroll
                for (int j = 0; j < 3; ++j) acc[j] += c * load_partial_f32(partial, ma * 768 + tid + 256 * j);
            }
        }
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const float v = as_stored<T>(acc[j]);
            vals[j] = v;
            ss += v * v;
        }
    } else {
        for (int64_t n = tid; n < K_out; n += 256, ++k) {
            float acc = 0.0f;
            for (int64_t a = 0; a < A; ++a) {
                const int64_t ma = m * A + a;
                const int32_t eid = ids[ma];
                const float c = coef[ma];
                if (eid >= 0 && eid < E && c != 0.0f) {
                    acc += c * load_partial_f32(partial, ma * K_out + n);
                }
            }
            const float v = (sizeof(T) == 2) ? bf16_bits_to_f32(f32_to_bf16_bits(acc)) : acc;
            vals[k] = v;
            ss += v * v;
        }
    }
    ss = wave32_sum(ss);
    if (lane == 0) s_red[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float s = (lane < 8) ? s_red[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) s += __shfl_down(s, off, 32);
        if (lane == 0) s_red[0] = rsqrtf(s / static_cast<float>(K_out) + eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    const int64_t width = Decode ? 768 : K_out;
    k = 0;
    for (int64_t n = tid; n < width; n += 256, ++k) {
        const float out_f = vals[k] * inv * norm_w[n];
        if constexpr (!Decode && sizeof(T) == 2) {
            const uint16_t b = f32_to_bf16_bits(out_f);
            if (y != nullptr) y[m * width + n] = b;
            if (y_packed_f16 != nullptr) {
                const int64_t kb = n >> 4;
                const int64_t col16 = n & 15;
                y_packed_f16[(kb * R_pad + m) * 16 + col16] = bf16_bits_to_f16_rtz(b);
                if (m == M - 1 && M < R_pad) {
                    for (int64_t r = M; r < R_pad; ++r) {
                        y_packed_f16[(kb * R_pad + r) * 16 + col16] = 0;
                    }
                }
            }
        } else {
            store(y, m * width + n, out_f);
        }
    }
}

template <typename T, typename PartialT = float>
inline void launch_mxfp4_combine_reduce_t(const PartialT *partial, const int32_t *ids, const float *coef, int64_t E,
                                          int64_t M, int64_t A, int64_t K_out, T *y, const float *norm_w,
                                          float norm_eps, hipStream_t stream, uint16_t *y_packed_f16 = nullptr) {
    if (norm_w != nullptr && K_out <= 2048) {
        if constexpr (sizeof(T) == 2) {
            if (y_packed_f16 == nullptr && M <= 64 && A == 10 && K_out == 768) {
                hipLaunchKernelGGL((mxfp4_combine_reduce_rmsnorm_kernel<T, true, PartialT>),
                                   dim3(static_cast<unsigned>(M)), dim3(256), 0, stream, partial, ids, coef, E, M, A,
                                   K_out, norm_w, norm_eps, y, nullptr, 0);
                return;
            }
        }
        const int64_t r_pad = (M + 15) & ~int64_t(15);
        hipLaunchKernelGGL((mxfp4_combine_reduce_rmsnorm_kernel<T, false, PartialT>), dim3(static_cast<unsigned>(M)),
                           dim3(256), 0, stream, partial, ids, coef, E, M, A, K_out, norm_w, norm_eps, y,
                           y_packed_f16, r_pad);
    } else {
        FAF_CHECK(y_packed_f16 == nullptr && y != nullptr, "mxfp4_combine_reduce: y_packed_f16 requires norm_w and K_out<=2048");
        const dim3 rgrid(static_cast<unsigned>((M * K_out + 255) / 256));
        hipLaunchKernelGGL((mxfp4_combine_reduce_kernel<T, PartialT>), rgrid, dim3(256), 0, stream, partial, ids, coef,
                           E, M, A, K_out, y);
    }
}

template <typename T>
__launch_bounds__(kDecodeThreads) __global__
void mxfp4_combine_kernel(const T *__restrict__ h, const uint8_t *__restrict__ w_q, const uint8_t *__restrict__ w_sc,
                          int64_t E, const int32_t *__restrict__ ids, const float *__restrict__ coef, int64_t M,
                          int64_t A, int64_t K_out, int64_t I, T *__restrict__ y) {
    __shared__ __align__(16) uint16_t s_h[sizeof(T) == 2 ? kDecodeChunk : kDecodeChunk * 2];
    __shared__ uint32_t s_lut[256];
    const int tid = threadIdx.x;
    init_e2m1_lut_lds(s_lut, tid, kDecodeThreads);
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t n = static_cast<int64_t>(blockIdx.x) * kDecodeWaves + wave_id;
    const int64_t m = static_cast<int64_t>(blockIdx.y);
    if (m >= M) return;
    const bool live = (n < K_out);

    float acc = 0.0f;
    for (int64_t a = 0; a < A; ++a) {
        const int64_t ma = m * A + a;
        const int32_t eid = ids[ma];
        const float c = coef[ma];
        if (eid < 0 || eid >= E || c == 0.0f) continue;

        const int64_t row = static_cast<int64_t>(eid) * K_out + n;
        const uint8_t *q_row = w_q + row * (I >> 1);
        const uint8_t *sc_row = w_sc + row * (I >> 5);
        float sub = 0.0f;
        for (int64_t k0 = 0; k0 < I; k0 += kDecodeChunk) {
            const int64_t kc = (I - k0 < kDecodeChunk) ? (I - k0) : kDecodeChunk;
            stage_vec_lds(h + ma * I + k0, s_h, kc, tid);
            __syncthreads();
            if (live) {
                sub += dot_mxfp4_row_lds_wave32<T>(s_lut, s_h, q_row, sc_row, k0, kc, lane);
            }
            __syncthreads();
        }
        if (live) {
            sub = wave32_sum(sub);
            if (lane == 0) acc += c * sub;
        }
    }
    if (live && lane == 0) {
        store(y, m * K_out + n, acc);
    }
}

// ---- Grouped WMMA Prefill Kernels (BM=64 / BM=128, BN=64, BK=64) ----------------------------

constexpr int kWmBN = 64;
constexpr int kWmBK = 64;
constexpr int kWmPad = 8;
constexpr int kWmLd = kWmBK + kWmPad;  // 72 uint16_t = 144 bytes (16B aligned)

// Matches RouteLayout in kernels/moe_grouped.hip
template <int BM>
__device__ __forceinline__ void read_grouped_tile(const int32_t *ws, int64_t S, int64_t E, int64_t tid_y,
                                                  int32_t &n_tiles, int32_t &eid, int32_t &tile_s0,
                                                  int32_t &rows_in_tile) {
    const int64_t Tmax = S <= 0 ? 0 : (S < S / kMoeTileRows + E + 2 ? S : S / kMoeTileRows + E + 2);
    const int64_t WTmax = S <= 0 ? 0 : (S < S / kMoeWmmaTileRows + E + 2 ? S : S / kMoeWmmaTileRows + E + 2);
    const int64_t XTmax = S <= 0 ? 0 : (S < S / kMoeWmmaWideRows + E + 2 ? S : S / kMoeWmmaWideRows + E + 2);
    const int32_t *offsets = ws + 4;
    if constexpr (BM == kMoeWmmaTileRows) {
        n_tiles = faf_uniform_i32(ws[3]);
        if (tid_y >= n_tiles) return;
        const int32_t *wtile_bucket = ws + 4 + (E + 2) + S + 2 * Tmax;
        const int32_t *wtile_start = wtile_bucket + WTmax;
        eid = faf_uniform_i32(wtile_bucket[tid_y]);
        tile_s0 = faf_uniform_i32(wtile_start[tid_y]);
    } else {
        const int32_t *xtile_bucket = ws + 4 + (E + 2) + S + 2 * Tmax + 2 * WTmax;
        const int32_t *xtile_start = xtile_bucket + XTmax;
        n_tiles = faf_uniform_i32(xtile_start[XTmax]);
        if (tid_y >= n_tiles) return;
        eid = faf_uniform_i32(xtile_bucket[tid_y]);
        tile_s0 = faf_uniform_i32(xtile_start[tid_y]);
    }
    const int32_t bucket_end = faf_uniform_i32(offsets[eid + 1]);
    const int32_t rem = bucket_end - tile_s0;
    rows_in_tile = rem < BM ? rem : BM;
}

template <typename T>
__launch_bounds__(256) __global__
void mxfp4_pregather_x_kernel(const T *__restrict__ x, const int32_t *__restrict__ ws, int64_t E, int64_t A, int64_t K,
                              T *__restrict__ x_grouped) {
    const int32_t valid_s = ws[4 + E];
    const int32_t *slots = ws + 4 + (E + 2);
    constexpr int64_t kVecW = (sizeof(T) == 2) ? 8 : 4;
    const int64_t vecs_per_row = K / kVecW;
    const int64_t total_vecs = static_cast<int64_t>(valid_s) * vecs_per_row;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total_vecs;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t s_idx = idx / vecs_per_row;
        const int64_t v_col = (idx - s_idx * vecs_per_row) * kVecW;
        const int64_t tok = static_cast<int64_t>(slots[s_idx]) / A;
        if constexpr (sizeof(T) == 2) {
            *reinterpret_cast<uint4 *>(x_grouped + s_idx * K + v_col) =
                *reinterpret_cast<const uint4 *>(x + tok * K + v_col);
        } else {
            *reinterpret_cast<float4 *>(x_grouped + s_idx * K + v_col) =
                *reinterpret_cast<const float4 *>(x + tok * K + v_col);
        }
    }
}

struct Mxfp4Bf16Perm {
    uint32_t lo0, lo1, hi0, hi1;

    __device__ __forceinline__ explicit Mxfp4Bf16Perm(uint32_t s) {
        uint32_t m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u, m4 = 0u, m5 = 0u, m6 = 0u, m7 = 0u;
        if (s >= 2u && s < 253u) {
            m1 = (s - 1u) << 7;
            m2 = s << 7;
            m3 = m2 | 0x40u;
            m4 = (s + 1u) << 7;
            m5 = m4 | 0x40u;
            m6 = (s + 2u) << 7;
            m7 = m6 | 0x40u;
        } else if (s != 0u) {
            const float sc = ue8m0_to_f32(static_cast<uint8_t>(s));
            m1 = f32_to_bf16_bits(0.5f * sc);
            m2 = f32_to_bf16_bits(1.0f * sc);
            m3 = f32_to_bf16_bits(1.5f * sc);
            m4 = f32_to_bf16_bits(2.0f * sc);
            m5 = f32_to_bf16_bits(3.0f * sc);
            m6 = f32_to_bf16_bits(4.0f * sc);
            m7 = f32_to_bf16_bits(6.0f * sc);
        }
        lo0 = (m0 & 0xFFu) | ((m1 & 0xFFu) << 8) | ((m2 & 0xFFu) << 16) | ((m3 & 0xFFu) << 24);
        lo1 = (m4 & 0xFFu) | ((m5 & 0xFFu) << 8) | ((m6 & 0xFFu) << 16) | ((m7 & 0xFFu) << 24);
        hi0 = ((m0 >> 8) & 0xFFu) | (((m1 >> 8) & 0xFFu) << 8) | (((m2 >> 8) & 0xFFu) << 16) |
              (((m3 >> 8) & 0xFFu) << 24);
        hi1 = ((m4 >> 8) & 0xFFu) | (((m5 >> 8) & 0xFFu) << 8) | (((m6 >> 8) & 0xFFu) << 16) |
              (((m7 >> 8) & 0xFFu) << 24);
    }

    __device__ __forceinline__ uint32_t decode_byte(uint32_t bv) const {
        const uint32_t sel_lo = (bv & 7u) | (((bv >> 4) & 7u) << 16);
        const uint32_t lo_b = __builtin_amdgcn_perm(lo1, lo0, sel_lo);
        const uint32_t hi_b = __builtin_amdgcn_perm(hi1, hi0, sel_lo << 8);
        const uint32_t sgn = ((bv & 0x08u) << 12) | ((bv & 0x80u) << 24);
        return lo_b | hi_b | sgn;
    }

    __device__ __forceinline__ uint4 decode_word(uint32_t word) const {
        return make_uint4(decode_byte(word & 0xFFu), decode_byte((word >> 8) & 0xFFu),
                          decode_byte((word >> 16) & 0xFFu), decode_byte((word >> 24) & 0xFFu));
    }
};

template <typename T, bool LinearInput>
__device__ __forceinline__ uint4 load_grouped_a_vec(const T *__restrict__ x, const int32_t *__restrict__ slots,
                                                      int64_t A, int64_t K, int32_t tile_s0, int32_t rows_in_tile,
                                                      int64_t k0, int idx) {
    const int r = idx >> 3;
    const int c8 = (idx & 7) << 3;
    if (r >= rows_in_tile || (k0 + c8) >= K) return make_uint4(0u, 0u, 0u, 0u);
    const int64_t src_row =
        LinearInput ? static_cast<int64_t>(tile_s0 + r) : (static_cast<int64_t>(slots[tile_s0 + r]) / A);
    const T *src = x + src_row * K + k0 + c8;
    if constexpr (sizeof(T) == 2) {
        return *reinterpret_cast<const uint4 *>(src);
    } else {
        const float4 f0 = *reinterpret_cast<const float4 *>(src);
        const float4 f1 = *reinterpret_cast<const float4 *>(src + 4);
        return make_uint4(
            static_cast<uint32_t>(f32_to_bf16_bits(f0.x)) | (static_cast<uint32_t>(f32_to_bf16_bits(f0.y)) << 16),
            static_cast<uint32_t>(f32_to_bf16_bits(f0.z)) | (static_cast<uint32_t>(f32_to_bf16_bits(f0.w)) << 16),
            static_cast<uint32_t>(f32_to_bf16_bits(f1.x)) | (static_cast<uint32_t>(f32_to_bf16_bits(f1.y)) << 16),
            static_cast<uint32_t>(f32_to_bf16_bits(f1.z)) | (static_cast<uint32_t>(f32_to_bf16_bits(f1.w)) << 16));
    }
}

template <typename T, bool IsGather, int BM, bool LinearInput>
__launch_bounds__(BM == 128 ? 256 : 128) FAF_CUMODE __global__
void mxfp4_wmma_grouped_kernel(const T *__restrict__ x, const uint8_t *__restrict__ w_q,
                               const uint8_t *__restrict__ w_sc, int64_t E, const int32_t *__restrict__ ws, int64_t M,
                               int64_t A, int64_t N, int64_t K, void *__restrict__ out, float clamp_scale) {
    constexpr int kWmThreads = (BM == 128) ? 256 : 128;
    const int64_t S = M * A;
    const int64_t wt = static_cast<int64_t>(blockIdx.y);
    int32_t n_tiles = 0, eid = 0, tile_s0 = 0, rows_in_tile = 0;
    read_grouped_tile<BM>(ws, S, E, wt, n_tiles, eid, tile_s0, rows_in_tile);
    if (wt >= n_tiles || eid < 0 || eid >= E || rows_in_tile <= 0) return;

    const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kWmBN;
    if (n0 >= N) return;

    const int32_t *slots = ws + 4 + (E + 2);

    __shared__ __align__(16) uint16_t s_A[BM * kWmLd];     // BM=64: 9216 B, BM=128: 18432 B
    __shared__ __align__(16) uint16_t s_B[kWmBN * kWmLd];  // 64 * 72 * 2 = 9216 B

    const int tid = threadIdx.x;  // 0..kWmThreads-1
    const int wid = tid >> 5;     // 0..3 (BM=64) or 0..7 (BM=128)
    const int wm = wid >> 1;      // 0..1 (BM=64) or 0..3 (BM=128) -> m_off = wm * 32
    const int wn = wid & 1;       // 0..1 -> n_off = wn * 32

    wmma_f32x8 acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) acc[i][j] = wmma_f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int64_t num_blk_k = K >> 5;
    const int64_t exp_row_base = static_cast<int64_t>(eid) * N + n0;

    const int b_r = (kWmThreads == 256) ? (tid >> 2) : (tid >> 1);
    const int b_q_half = (kWmThreads == 256) ? (tid & 3) : ((tid & 1) * 2);
    const int b_blk = b_q_half >> 1;
    const bool b_row_live = (n0 + b_r) < N;
    const int64_t b_wrow = exp_row_base + b_r;

    if constexpr (BM == 128) {
        // Software-pipelined K-loop for BM=128 (256 threads): hides DRAM latency behind 4x WMMA
        const int idx0 = tid + 0 * kWmThreads;
        const int idx1 = tid + 1 * kWmThreads;
        const int idx2 = tid + 2 * kWmThreads;
        const int idx3 = tid + 3 * kWmThreads;
        uint4 a0 = load_grouped_a_vec<T, LinearInput>(x, slots, A, K, tile_s0, rows_in_tile, 0, idx0);
        uint4 a1 = load_grouped_a_vec<T, LinearInput>(x, slots, A, K, tile_s0, rows_in_tile, 0, idx1);
        uint4 a2 = load_grouped_a_vec<T, LinearInput>(x, slots, A, K, tile_s0, rows_in_tile, 0, idx2);
        uint4 a3 = load_grouped_a_vec<T, LinearInput>(x, slots, A, K, tile_s0, rows_in_tile, 0, idx3);

        uint2 b_q_reg = make_uint2(0u, 0u);
        uint32_t b_s_reg = 0u;
        if (b_row_live && (b_q_half * 16) < K) {
            b_s_reg = w_sc[b_wrow * num_blk_k + b_blk];
            b_q_reg = *reinterpret_cast<const uint2 *>(w_q + b_wrow * (K >> 1) + b_q_half * 8);
        }

        for (int64_t k0 = 0; k0 < K; k0 += kWmBK) {
            *reinterpret_cast<uint4 *>(s_A + (idx0 >> 3) * kWmLd + ((idx0 & 7) << 3)) = a0;
            *reinterpret_cast<uint4 *>(s_A + (idx1 >> 3) * kWmLd + ((idx1 & 7) << 3)) = a1;
            *reinterpret_cast<uint4 *>(s_A + (idx2 >> 3) * kWmLd + ((idx2 & 7) << 3)) = a2;
            *reinterpret_cast<uint4 *>(s_A + (idx3 >> 3) * kWmLd + ((idx3 & 7) << 3)) = a3;

            uint4 *b_dst4 = reinterpret_cast<uint4 *>(s_B + b_r * kWmLd + b_q_half * 16);
            if (b_s_reg == 0u) {
                b_dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                b_dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            } else {
                const Mxfp4Bf16Perm perm(b_s_reg);
                b_dst4[0] = perm.decode_word(b_q_reg.x);
                b_dst4[1] = perm.decode_word(b_q_reg.y);
            }
            lds_barrier();

            const int64_t next_k0 = k0 + kWmBK;
            if (next_k0 < K) {
                a0 = load_grouped_a_vec<T, LinearInput>(x, slots, A, K, tile_s0, rows_in_tile, next_k0, idx0);
                a1 = load_grouped_a_vec<T, LinearInput>(x, slots, A, K, tile_s0, rows_in_tile, next_k0, idx1);
                a2 = load_grouped_a_vec<T, LinearInput>(x, slots, A, K, tile_s0, rows_in_tile, next_k0, idx2);
                a3 = load_grouped_a_vec<T, LinearInput>(x, slots, A, K, tile_s0, rows_in_tile, next_k0, idx3);
                if (b_row_live && (next_k0 + b_q_half * 16) < K) {
                    b_s_reg = w_sc[b_wrow * num_blk_k + ((next_k0 >> 5) + b_blk)];
                    b_q_reg = *reinterpret_cast<const uint2 *>(w_q + b_wrow * (K >> 1) + ((next_k0 + b_q_half * 16) >> 1));
                } else {
                    b_s_reg = 0u;
                }
            }

            const bool live0 = (wm * 32 + 0) < rows_in_tile;
            const bool live1 = (wm * 32 + 16) < rows_in_tile;
#pragma unroll
            for (int kk = 0; kk < kWmBK; kk += 16) {
                if (live0 || live1) {
                    const wmma_bf16x16 wm_b0 = wmma_load_rows_a16(s_B + (wn * 32 + 0) * kWmLd + kk, kWmLd);
                    const wmma_bf16x16 wm_b1 = wmma_load_rows_a16(s_B + (wn * 32 + 16) * kWmLd + kk, kWmLd);
                    if (live0) {
                        const wmma_bf16x16 wm_a0 = wmma_load_rows_a16(s_A + (wm * 32 + 0) * kWmLd + kk, kWmLd);
                        acc[0][0] = wmma_bf16(wm_a0, wm_b0, acc[0][0]);
                        acc[0][1] = wmma_bf16(wm_a0, wm_b1, acc[0][1]);
                    }
                    if (live1) {
                        const wmma_bf16x16 wm_a1 = wmma_load_rows_a16(s_A + (wm * 32 + 16) * kWmLd + kk, kWmLd);
                        acc[1][0] = wmma_bf16(wm_a1, wm_b0, acc[1][0]);
                        acc[1][1] = wmma_bf16(wm_a1, wm_b1, acc[1][1]);
                    }
                }
            }
            if (next_k0 < K) lds_barrier();
        }
    } else {
        for (int64_t k0 = 0; k0 < K; k0 += kWmBK) {
            for (int idx = tid; idx < BM * (kWmBK / 8); idx += kWmThreads) {
                const int r = idx >> 3;
                const int c8 = (idx & 7) << 3;
                *reinterpret_cast<uint4 *>(s_A + r * kWmLd + c8) =
                    load_grouped_a_vec<T, LinearInput>(x, slots, A, K, tile_s0, rows_in_tile, k0, idx);
            }

            uint32_t *dst32 = reinterpret_cast<uint32_t *>(s_B + b_r * kWmLd + b_q_half * 16);
            if (b_row_live && (k0 + b_q_half * 16) < K) {
                const uint32_t s = w_sc[b_wrow * num_blk_k + ((k0 >> 5) + b_blk)];
                const uint4 q4 =
                    *reinterpret_cast<const uint4 *>(w_q + b_wrow * (K >> 1) + ((k0 + b_q_half * 16) >> 1));
                const uint32_t words[4] = {q4.x, q4.y, q4.z, q4.w};
                if (s >= 2u && s < 253u) {
                    const uint32_t base = (s - 1u) << 7;
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const uint32_t word = words[w];
                        dst32[w * 4 + 0] = mxfp4_pair_bf16(word & 0xFFu, base, 0xFFFFFFFFu);
                        dst32[w * 4 + 1] = mxfp4_pair_bf16((word >> 8) & 0xFFu, base, 0xFFFFFFFFu);
                        dst32[w * 4 + 2] = mxfp4_pair_bf16((word >> 16) & 0xFFu, base, 0xFFFFFFFFu);
                        dst32[w * 4 + 3] = mxfp4_pair_bf16((word >> 24) & 0xFFu, base, 0xFFFFFFFFu);
                    }
                } else if (s != 0u) {
                    const float sc = ue8m0_to_f32(static_cast<uint8_t>(s));
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const uint32_t word = words[w];
#pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const uint32_t bv = (word >> (b * 8)) & 0xFFu;
                            const uint16_t b0 = f32_to_bf16_bits(e2m1_decode_f32(bv) * sc);
                            const uint16_t b1 = f32_to_bf16_bits(e2m1_decode_f32(bv >> 4) * sc);
                            dst32[w * 4 + b] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
                        }
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 16; ++i) dst32[i] = 0u;
                }
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) dst32[i] = 0u;
            }

            lds_barrier();

            const bool live0 = (wm * 32 + 0) < rows_in_tile;
            const bool live1 = (wm * 32 + 16) < rows_in_tile;
#pragma unroll
            for (int kk = 0; kk < kWmBK; kk += 16) {
                if (live0 || live1) {
                    const wmma_bf16x16 wm_b0 = wmma_load_rows_a16(s_B + (wn * 32 + 0) * kWmLd + kk, kWmLd);
                    const wmma_bf16x16 wm_b1 = wmma_load_rows_a16(s_B + (wn * 32 + 16) * kWmLd + kk, kWmLd);
                    if (live0) {
                        const wmma_bf16x16 wm_a0 = wmma_load_rows_a16(s_A + (wm * 32 + 0) * kWmLd + kk, kWmLd);
                        acc[0][0] = wmma_bf16(wm_a0, wm_b0, acc[0][0]);
                        acc[0][1] = wmma_bf16(wm_a0, wm_b1, acc[0][1]);
                    }
                    if (live1) {
                        const wmma_bf16x16 wm_a1 = wmma_load_rows_a16(s_A + (wm * 32 + 16) * kWmLd + kk, kWmLd);
                        acc[1][0] = wmma_bf16(wm_a1, wm_b0, acc[1][0]);
                        acc[1][1] = wmma_bf16(wm_a1, wm_b1, acc[1][1]);
                    }
                }
            }
            lds_barrier();
        }
    }

    // 4. Epilogue: w1 writes linearly in grouped slot order; w2 scatters to ma for combine_reduce
    const int col_in_tile = tid & 15;
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
        for (int jn = 0; jn < 2; ++jn) {
            const int64_t gn = n0 + wn * 32 + jn * 16 + col_in_tile;
            if (gn >= N) continue;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int rm = wm * 32 + im * 16 + wmma_c_row(v);
                if (rm >= rows_in_tile) continue;
                const float val = acc[im][jn][v];
                if constexpr (IsGather) {
                    store(static_cast<T *>(out), static_cast<int64_t>(tile_s0 + rm) * N + gn,
                          clamped_relu2_f32(val, clamp_scale));
                } else {
                    const int32_t ma = slots[tile_s0 + rm];
                    static_cast<float *>(out)[static_cast<int64_t>(ma) * N + gn] = val;
                }
            }
        }
    }
}

// ---- XOR-swizzled Grouped WMMA Prefill Kernels (0 LDS bank conflicts, 0-ULP) ---------------
//
// Each 64-element K strip is laid out as 8 planes x 8 BF16 elements (uint4), with row/col XOR'd
// by the plane index so both vector loads/stores and WMMA A/B fragment reads are conflict-free.
// All kernels preserve the exact k-accumulation order (0, 16, 32, 48, 64, ...) and Mxfp4Bf16Perm
// decode as mxfp4_wmma_grouped_kernel, so outputs are bit-identical (0-ULP).

template <bool IsGather, typename OutT>
__device__ __forceinline__ void mxfp4_swz_store_val(void *__restrict__ out, const int32_t *__restrict__ slots,
                                                    int64_t row, int64_t N, int64_t gn, float val, float clamp_scale) {
    if constexpr (IsGather) {
        store(static_cast<uint16_t *>(out), row * N + gn, clamped_relu2_f32(val, clamp_scale));
    } else {
        const int32_t ma = slots[row];
        if constexpr (sizeof(OutT) == 2) {
            store(static_cast<uint16_t *>(out), static_cast<int64_t>(ma) * N + gn, val);
        } else {
            static_cast<float *>(out)[static_cast<int64_t>(ma) * N + gn] = val;
        }
    }
}

// BM=64, BN=64, BK=64, 128 threads (4 waves: 2x2), 16 KiB LDS, 1-thread-per-scale uint4.
// Optimal for W1 at small batch (S / E < 64, e.g. T = 512..2048).
template <bool IsGather, typename OutT>
__launch_bounds__(128) FAF_CUMODE __global__
void mxfp4_swz_64x64_2x2_kernel(const uint16_t *__restrict__ x, const uint8_t *__restrict__ w_q,
                                const uint8_t *__restrict__ w_sc, int64_t E, const int32_t *__restrict__ ws, int64_t M,
                                int64_t A, int64_t N, int64_t K, int64_t x_ld, int64_t o_ld, void *__restrict__ out,
                                float clamp_scale) {
    const int64_t S = M * A;
    const int64_t wt = static_cast<int64_t>(blockIdx.y);
    int32_t n_tiles = 0, eid = 0, tile_s0 = 0, rows = 0;
    read_grouped_tile<64>(ws, S, E, wt, n_tiles, eid, tile_s0, rows);
    if (wt >= n_tiles || eid < 0 || eid >= E || rows <= 0) return;
    const int64_t n0 = static_cast<int64_t>(blockIdx.x) * 64;
    if (n0 >= N) return;
    const int32_t *slots = ws + 4 + (E + 2);

    __shared__ __align__(16) uint4 s_a[8][64];
    __shared__ __align__(16) uint4 s_b[8][64];

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int wm = wid >> 1, wn = wid & 1, col = lane & 15;
    wmma_f32x8 acc[2][2] = {};
    const int64_t nbk = K >> 5;
    const int64_t exp_base = static_cast<int64_t>(eid) * N + n0;

    const int a_p = tid & 7, a_r = tid >> 3;
    auto load_a = [&](int64_t k0, int r) -> uint4 {
        if (r >= rows) return make_uint4(0u, 0u, 0u, 0u);
        return *reinterpret_cast<const uint4 *>(x + static_cast<int64_t>(tile_s0 + r) * x_ld + k0 + a_p * 8);
    };
    const int b_r = tid >> 1, b_blk = tid & 1;
    const bool b_live = (n0 + b_r) < N;
    const int64_t b_wrow = exp_base + b_r;

    uint4 a0 = load_a(0, a_r), a1 = load_a(0, a_r + 16), a2 = load_a(0, a_r + 32), a3 = load_a(0, a_r + 48);
    uint32_t bs = b_live ? w_sc[b_wrow * nbk + b_blk] : 0u;
    uint4 bq4 = b_live ? *reinterpret_cast<const uint4 *>(w_q + b_wrow * (K >> 1) + b_blk * 16) : make_uint4(0, 0, 0, 0);

    const bool l0 = (wm * 32) < rows, l1 = (wm * 32 + 16) < rows;
    for (int64_t k0 = 0; k0 < K; k0 += 64) {
        if (k0) lds_barrier();
        s_a[a_p][a_r ^ a_p] = a0;
        s_a[a_p][(a_r + 16) ^ a_p] = a1;
        s_a[a_p][(a_r + 32) ^ a_p] = a2;
        s_a[a_p][(a_r + 48) ^ a_p] = a3;
        const int bp0 = b_blk * 4;
        if (bs == 0u) {
            s_b[bp0][b_r ^ bp0] = make_uint4(0u, 0u, 0u, 0u);
            s_b[bp0 + 1][b_r ^ (bp0 + 1)] = make_uint4(0u, 0u, 0u, 0u);
            s_b[bp0 + 2][b_r ^ (bp0 + 2)] = make_uint4(0u, 0u, 0u, 0u);
            s_b[bp0 + 3][b_r ^ (bp0 + 3)] = make_uint4(0u, 0u, 0u, 0u);
        } else {
            const Mxfp4Bf16Perm perm(bs);
            s_b[bp0][b_r ^ bp0] = perm.decode_word(bq4.x);
            s_b[bp0 + 1][b_r ^ (bp0 + 1)] = perm.decode_word(bq4.y);
            s_b[bp0 + 2][b_r ^ (bp0 + 2)] = perm.decode_word(bq4.z);
            s_b[bp0 + 3][b_r ^ (bp0 + 3)] = perm.decode_word(bq4.w);
        }
        const int64_t nk0 = k0 + 64;
        if (nk0 < K) {
            a0 = load_a(nk0, a_r);
            a1 = load_a(nk0, a_r + 16);
            a2 = load_a(nk0, a_r + 32);
            a3 = load_a(nk0, a_r + 48);
            if (b_live) {
                bs = w_sc[b_wrow * nbk + ((nk0 >> 5) + b_blk)];
                bq4 = *reinterpret_cast<const uint4 *>(w_q + b_wrow * (K >> 1) + (nk0 >> 1) + b_blk * 16);
            }
        }
        lds_barrier();
        if (l0 || l1) {
#pragma unroll
            for (int p = 0; p < 8; p += 2) {
                const uint4 ub0[2] = {s_b[p][(wn * 32 + col) ^ p], s_b[p + 1][(wn * 32 + col) ^ (p + 1)]};
                const uint4 ub1[2] = {s_b[p][(wn * 32 + 16 + col) ^ p], s_b[p + 1][(wn * 32 + 16 + col) ^ (p + 1)]};
                const wmma_bf16x16 wb0 = __builtin_bit_cast(wmma_bf16x16, ub0);
                const wmma_bf16x16 wb1 = __builtin_bit_cast(wmma_bf16x16, ub1);
                if (l0) {
                    const uint4 ua0[2] = {s_a[p][(wm * 32 + col) ^ p], s_a[p + 1][(wm * 32 + col) ^ (p + 1)]};
                    const wmma_bf16x16 wa0 = __builtin_bit_cast(wmma_bf16x16, ua0);
                    acc[0][0] = wmma_bf16(wa0, wb0, acc[0][0]);
                    acc[0][1] = wmma_bf16(wa0, wb1, acc[0][1]);
                }
                if (l1) {
                    const uint4 ua1[2] = {s_a[p][(wm * 32 + 16 + col) ^ p], s_a[p + 1][(wm * 32 + 16 + col) ^ (p + 1)]};
                    const wmma_bf16x16 wa1 = __builtin_bit_cast(wmma_bf16x16, ua1);
                    acc[1][0] = wmma_bf16(wa1, wb0, acc[1][0]);
                    acc[1][1] = wmma_bf16(wa1, wb1, acc[1][1]);
                }
            }
        }
    }
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
        for (int jn = 0; jn < 2; ++jn) {
            const int64_t gn = n0 + wn * 32 + jn * 16 + col;
            if (gn >= N) continue;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int rm = wm * 32 + im * 16 + wmma_c_row(v);
                if (rm >= rows) continue;
                mxfp4_swz_store_val<IsGather, OutT>(out, slots, tile_s0 + rm, IsGather ? o_ld : N, gn,
                                                    acc[im][jn][v], clamp_scale);
            }
        }
    }
}

// BM=128, BN=64, BK=64, 256 threads (8 waves: 4x2), 24 KiB LDS, 4-threads-per-row (2 thr/scale uint2).
// Optimal for W2 around S / E in [32, 64) (e.g. T = 2048) where all 8 waves issuing w_q hide latency.
template <bool IsGather, typename OutT>
__launch_bounds__(256) FAF_CUMODE __global__
void mxfp4_swz_128x64_bk64_4ts_kernel(const uint16_t *__restrict__ x, const uint8_t *__restrict__ w_q,
                                      const uint8_t *__restrict__ w_sc, int64_t E, const int32_t *__restrict__ ws,
                                      int64_t M, int64_t A, int64_t N, int64_t K, int64_t x_ld, int64_t o_ld,
                                      void *__restrict__ out, float clamp_scale) {
    const int64_t S = M * A;
    const int64_t wt = static_cast<int64_t>(blockIdx.y);
    int32_t n_tiles = 0, eid = 0, tile_s0 = 0, rows = 0;
    read_grouped_tile<128>(ws, S, E, wt, n_tiles, eid, tile_s0, rows);
    if (wt >= n_tiles || eid < 0 || eid >= E || rows <= 0) return;
    const int64_t n0 = static_cast<int64_t>(blockIdx.x) * 64;
    if (n0 >= N) return;
    const int32_t *slots = ws + 4 + (E + 2);

    __shared__ __align__(16) uint4 s_a[8][128];
    __shared__ __align__(16) uint4 s_b[8][64];

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int wm = wid >> 1, wn = wid & 1, col = lane & 15;
    wmma_f32x8 acc[2][2] = {};
    const int64_t nbk = K >> 5;
    const int64_t exp_base = static_cast<int64_t>(eid) * N + n0;

    const int a_p = tid & 7, a_r = tid >> 3;
    auto load_a = [&](int64_t k0, int r) -> uint4 {
        if (r >= rows) return make_uint4(0u, 0u, 0u, 0u);
        return *reinterpret_cast<const uint4 *>(x + static_cast<int64_t>(tile_s0 + r) * x_ld + k0 + a_p * 8);
    };
    const int b_r = tid >> 2, b_qh = tid & 3, b_blk = b_qh >> 1;
    const bool b_live = (n0 + b_r) < N;
    const int64_t b_wrow = exp_base + b_r;

    uint4 a0 = load_a(0, a_r), a1 = load_a(0, a_r + 32), a2 = load_a(0, a_r + 64), a3 = load_a(0, a_r + 96);
    uint32_t bs = b_live ? w_sc[b_wrow * nbk + b_blk] : 0u;
    uint2 q2 = b_live ? *reinterpret_cast<const uint2 *>(w_q + b_wrow * (K >> 1) + b_qh * 8) : make_uint2(0u, 0u);

    const bool l0 = (wm * 32) < rows, l1 = (wm * 32 + 16) < rows;
    for (int64_t k0 = 0; k0 < K; k0 += 64) {
        if (k0) lds_barrier();
        s_a[a_p][a_r ^ a_p] = a0;
        s_a[a_p][(a_r + 32) ^ a_p] = a1;
        s_a[a_p][(a_r + 64) ^ a_p] = a2;
        s_a[a_p][(a_r + 96) ^ a_p] = a3;
        const int bp0 = b_qh * 2;
        if (bs == 0u) {
            s_b[bp0][b_r ^ bp0] = make_uint4(0u, 0u, 0u, 0u);
            s_b[bp0 + 1][b_r ^ (bp0 + 1)] = make_uint4(0u, 0u, 0u, 0u);
        } else {
            const Mxfp4Bf16Perm perm(bs);
            s_b[bp0][b_r ^ bp0] = perm.decode_word(q2.x);
            s_b[bp0 + 1][b_r ^ (bp0 + 1)] = perm.decode_word(q2.y);
        }
        const int64_t nk0 = k0 + 64;
        if (nk0 < K) {
            a0 = load_a(nk0, a_r);
            a1 = load_a(nk0, a_r + 32);
            a2 = load_a(nk0, a_r + 64);
            a3 = load_a(nk0, a_r + 96);
            if (b_live) {
                bs = w_sc[b_wrow * nbk + ((nk0 >> 5) + b_blk)];
                q2 = *reinterpret_cast<const uint2 *>(w_q + b_wrow * (K >> 1) + ((nk0 + b_qh * 16) >> 1));
            }
        }
        lds_barrier();
        if (l0 || l1) {
#pragma unroll
            for (int p = 0; p < 8; p += 2) {
                const uint4 ub0[2] = {s_b[p][(wn * 32 + col) ^ p], s_b[p + 1][(wn * 32 + col) ^ (p + 1)]};
                const uint4 ub1[2] = {s_b[p][(wn * 32 + 16 + col) ^ p], s_b[p + 1][(wn * 32 + 16 + col) ^ (p + 1)]};
                const wmma_bf16x16 wb0 = __builtin_bit_cast(wmma_bf16x16, ub0);
                const wmma_bf16x16 wb1 = __builtin_bit_cast(wmma_bf16x16, ub1);
                if (l0) {
                    const uint4 ua0[2] = {s_a[p][(wm * 32 + col) ^ p], s_a[p + 1][(wm * 32 + col) ^ (p + 1)]};
                    const wmma_bf16x16 wa0 = __builtin_bit_cast(wmma_bf16x16, ua0);
                    acc[0][0] = wmma_bf16(wa0, wb0, acc[0][0]);
                    acc[0][1] = wmma_bf16(wa0, wb1, acc[0][1]);
                }
                if (l1) {
                    const uint4 ua1[2] = {s_a[p][(wm * 32 + 16 + col) ^ p], s_a[p + 1][(wm * 32 + 16 + col) ^ (p + 1)]};
                    const wmma_bf16x16 wa1 = __builtin_bit_cast(wmma_bf16x16, ua1);
                    acc[1][0] = wmma_bf16(wa1, wb0, acc[1][0]);
                    acc[1][1] = wmma_bf16(wa1, wb1, acc[1][1]);
                }
            }
        }
    }
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
        for (int jn = 0; jn < 2; ++jn) {
            const int64_t gn = n0 + wn * 32 + jn * 16 + col;
            if (gn >= N) continue;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int rm = wm * 32 + im * 16 + wmma_c_row(v);
                if (rm >= rows) continue;
                mxfp4_swz_store_val<IsGather, OutT>(out, slots, tile_s0 + rm, N, gn, acc[im][jn][v], clamp_scale);
            }
        }
    }
}

// BM=128, BN=64, BK=64, 256 threads (8 waves: 4x2), 24 KiB LDS, 1-thread-per-scale uint4.
// Optimal for W2 at small/medium batch (S / E < 128, e.g. T = 512..4096).
template <bool IsGather, typename OutT>
__launch_bounds__(256) FAF_CUMODE __global__
void mxfp4_swz_128x64_bk64_1ts_kernel(const uint16_t *__restrict__ x, const uint8_t *__restrict__ w_q,
                                      const uint8_t *__restrict__ w_sc, int64_t E, const int32_t *__restrict__ ws,
                                      int64_t M, int64_t A, int64_t N, int64_t K, int64_t x_ld, int64_t o_ld,
                                      void *__restrict__ out, float clamp_scale) {
    const int64_t S = M * A;
    const int64_t wt = static_cast<int64_t>(blockIdx.y);
    int32_t n_tiles = 0, eid = 0, tile_s0 = 0, rows = 0;
    read_grouped_tile<128>(ws, S, E, wt, n_tiles, eid, tile_s0, rows);
    if (wt >= n_tiles || eid < 0 || eid >= E || rows <= 0) return;
    const int64_t n0 = static_cast<int64_t>(blockIdx.x) * 64;
    if (n0 >= N) return;
    const int32_t *slots = ws + 4 + (E + 2);

    __shared__ __align__(16) uint4 s_a[8][128];
    __shared__ __align__(16) uint4 s_b[8][64];

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int wm = wid >> 1, wn = wid & 1, col = lane & 15;
    wmma_f32x8 acc[2][2] = {};
    const int64_t nbk = K >> 5;
    const int64_t exp_base = static_cast<int64_t>(eid) * N + n0;

    const int a_p = tid & 7, a_r = tid >> 3;
    auto load_a = [&](int64_t k0, int r) -> uint4 {
        if (r >= rows) return make_uint4(0u, 0u, 0u, 0u);
        return *reinterpret_cast<const uint4 *>(x + static_cast<int64_t>(tile_s0 + r) * x_ld + k0 + a_p * 8);
    };
    const int b_r = tid >> 1, b_blk = tid & 1;
    const bool b_active = (tid < 128) && ((n0 + b_r) < N);
    const int64_t b_wrow = exp_base + b_r;

    uint4 a0 = load_a(0, a_r), a1 = load_a(0, a_r + 32), a2 = load_a(0, a_r + 64), a3 = load_a(0, a_r + 96);
    uint32_t bs = b_active ? w_sc[b_wrow * nbk + b_blk] : 0u;
    uint4 bq4 = b_active ? *reinterpret_cast<const uint4 *>(w_q + b_wrow * (K >> 1) + b_blk * 16) : make_uint4(0, 0, 0, 0);

    const bool l0 = (wm * 32) < rows, l1 = (wm * 32 + 16) < rows;
    for (int64_t k0 = 0; k0 < K; k0 += 64) {
        if (k0) lds_barrier();
        s_a[a_p][a_r ^ a_p] = a0;
        s_a[a_p][(a_r + 32) ^ a_p] = a1;
        s_a[a_p][(a_r + 64) ^ a_p] = a2;
        s_a[a_p][(a_r + 96) ^ a_p] = a3;
        if (tid < 128) {
            const int bp0 = b_blk * 4;
            if (bs == 0u) {
                s_b[bp0][b_r ^ bp0] = make_uint4(0u, 0u, 0u, 0u);
                s_b[bp0 + 1][b_r ^ (bp0 + 1)] = make_uint4(0u, 0u, 0u, 0u);
                s_b[bp0 + 2][b_r ^ (bp0 + 2)] = make_uint4(0u, 0u, 0u, 0u);
                s_b[bp0 + 3][b_r ^ (bp0 + 3)] = make_uint4(0u, 0u, 0u, 0u);
            } else {
                const Mxfp4Bf16Perm perm(bs);
                s_b[bp0][b_r ^ bp0] = perm.decode_word(bq4.x);
                s_b[bp0 + 1][b_r ^ (bp0 + 1)] = perm.decode_word(bq4.y);
                s_b[bp0 + 2][b_r ^ (bp0 + 2)] = perm.decode_word(bq4.z);
                s_b[bp0 + 3][b_r ^ (bp0 + 3)] = perm.decode_word(bq4.w);
            }
        }
        const int64_t nk0 = k0 + 64;
        if (nk0 < K) {
            a0 = load_a(nk0, a_r);
            a1 = load_a(nk0, a_r + 32);
            a2 = load_a(nk0, a_r + 64);
            a3 = load_a(nk0, a_r + 96);
            if (b_active) {
                bs = w_sc[b_wrow * nbk + ((nk0 >> 5) + b_blk)];
                bq4 = *reinterpret_cast<const uint4 *>(w_q + b_wrow * (K >> 1) + (nk0 >> 1) + b_blk * 16);
            }
        }
        lds_barrier();
        if (l0 || l1) {
#pragma unroll
            for (int p = 0; p < 8; p += 2) {
                const uint4 ub0[2] = {s_b[p][(wn * 32 + col) ^ p], s_b[p + 1][(wn * 32 + col) ^ (p + 1)]};
                const uint4 ub1[2] = {s_b[p][(wn * 32 + 16 + col) ^ p], s_b[p + 1][(wn * 32 + 16 + col) ^ (p + 1)]};
                const wmma_bf16x16 wb0 = __builtin_bit_cast(wmma_bf16x16, ub0);
                const wmma_bf16x16 wb1 = __builtin_bit_cast(wmma_bf16x16, ub1);
                if (l0) {
                    const uint4 ua0[2] = {s_a[p][(wm * 32 + col) ^ p], s_a[p + 1][(wm * 32 + col) ^ (p + 1)]};
                    const wmma_bf16x16 wa0 = __builtin_bit_cast(wmma_bf16x16, ua0);
                    acc[0][0] = wmma_bf16(wa0, wb0, acc[0][0]);
                    acc[0][1] = wmma_bf16(wa0, wb1, acc[0][1]);
                }
                if (l1) {
                    const uint4 ua1[2] = {s_a[p][(wm * 32 + 16 + col) ^ p], s_a[p + 1][(wm * 32 + 16 + col) ^ (p + 1)]};
                    const wmma_bf16x16 wa1 = __builtin_bit_cast(wmma_bf16x16, ua1);
                    acc[1][0] = wmma_bf16(wa1, wb0, acc[1][0]);
                    acc[1][1] = wmma_bf16(wa1, wb1, acc[1][1]);
                }
            }
        }
    }
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
        for (int jn = 0; jn < 2; ++jn) {
            const int64_t gn = n0 + wn * 32 + jn * 16 + col;
            if (gn >= N) continue;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int rm = wm * 32 + im * 16 + wmma_c_row(v);
                if (rm >= rows) continue;
                mxfp4_swz_store_val<IsGather, OutT>(out, slots, tile_s0 + rm, N, gn, acc[im][jn][v], clamp_scale);
            }
        }
    }
}

// BM=128, BN=128, BK=32, 256 threads (8 waves: 2x4 -> 4x2 tiles/wave), 16 KiB LDS, 1-thread-per-scale uint4.
// Optimal for W1 at medium/large batch (S / E >= 64, e.g. T = 4096..16384).
template <bool IsGather, typename OutT>
__launch_bounds__(256) FAF_CUMODE __global__
void mxfp4_swz_128x128_bk32_1ts_kernel(const uint16_t *__restrict__ x, const uint8_t *__restrict__ w_q,
                                       const uint8_t *__restrict__ w_sc, int64_t E, const int32_t *__restrict__ ws,
                                       int64_t M, int64_t A, int64_t N, int64_t K, void *__restrict__ out,
                                       float clamp_scale) {
    const int64_t S = M * A;
    const int64_t wt = static_cast<int64_t>(blockIdx.y);
    int32_t n_tiles = 0, eid = 0, tile_s0 = 0, rows = 0;
    read_grouped_tile<128>(ws, S, E, wt, n_tiles, eid, tile_s0, rows);
    if (wt >= n_tiles || eid < 0 || eid >= E || rows <= 0) return;
    const int64_t n0 = static_cast<int64_t>(blockIdx.x) * 128;
    if (n0 >= N) return;
    const int32_t *slots = ws + 4 + (E + 2);

    __shared__ __align__(16) uint4 s_a[4][128];
    __shared__ __align__(16) uint4 s_b[4][128];

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int wm = wid >> 2, wn = wid & 3, col = lane & 15;
    wmma_f32x8 acc[4][2] = {};
    const int64_t nbk = K >> 5;
    const int64_t exp_base = static_cast<int64_t>(eid) * N + n0;

    const int a_p = tid & 3, a_r0 = tid >> 2;
    auto load_a = [&](int64_t k0, int r) -> uint4 {
        if (r >= rows) return make_uint4(0u, 0u, 0u, 0u);
        return *reinterpret_cast<const uint4 *>(x + static_cast<int64_t>(tile_s0 + r) * K + k0 + a_p * 8);
    };
    const bool b_active = (tid < 128) && ((n0 + tid) < N);
    const int64_t b_wrow = exp_base + tid;

    uint4 a0 = load_a(0, a_r0), a1 = load_a(0, a_r0 + 64);
    uint32_t bs = b_active ? w_sc[b_wrow * nbk] : 0u;
    uint4 bq4 = b_active ? *reinterpret_cast<const uint4 *>(w_q + b_wrow * (K >> 1)) : make_uint4(0, 0, 0, 0);

    const int lrm = min(4, max(0, (rows - wm * 64 + 15) >> 4));
    for (int64_t k0 = 0; k0 < K; k0 += 32) {
        if (k0) lds_barrier();
        s_a[a_p][a_r0 ^ a_p] = a0;
        s_a[a_p][(a_r0 + 64) ^ a_p] = a1;
        if (tid < 128) {
            if (bs == 0u) {
                s_b[0][tid ^ 0] = make_uint4(0u, 0u, 0u, 0u);
                s_b[1][tid ^ 1] = make_uint4(0u, 0u, 0u, 0u);
                s_b[2][tid ^ 2] = make_uint4(0u, 0u, 0u, 0u);
                s_b[3][tid ^ 3] = make_uint4(0u, 0u, 0u, 0u);
            } else {
                const Mxfp4Bf16Perm perm(bs);
                s_b[0][tid ^ 0] = perm.decode_word(bq4.x);
                s_b[1][tid ^ 1] = perm.decode_word(bq4.y);
                s_b[2][tid ^ 2] = perm.decode_word(bq4.z);
                s_b[3][tid ^ 3] = perm.decode_word(bq4.w);
            }
        }
        const int64_t nk0 = k0 + 32;
        if (nk0 < K) {
            a0 = load_a(nk0, a_r0);
            a1 = load_a(nk0, a_r0 + 64);
            if (b_active) {
                bs = w_sc[b_wrow * nbk + (nk0 >> 5)];
                bq4 = *reinterpret_cast<const uint4 *>(w_q + b_wrow * (K >> 1) + (nk0 >> 1));
            }
        }
        lds_barrier();
        if (lrm > 0) {
#pragma unroll
            for (int p = 0; p < 4; p += 2) {
                const uint4 ub0[2] = {s_b[p][(wn * 32 + col) ^ p], s_b[p + 1][(wn * 32 + col) ^ (p + 1)]};
                const uint4 ub1[2] = {s_b[p][(wn * 32 + 16 + col) ^ p], s_b[p + 1][(wn * 32 + 16 + col) ^ (p + 1)]};
                const wmma_bf16x16 wb0 = __builtin_bit_cast(wmma_bf16x16, ub0);
                const wmma_bf16x16 wb1 = __builtin_bit_cast(wmma_bf16x16, ub1);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    if (r < lrm) {
                        const uint4 ua[2] = {s_a[p][(wm * 64 + r * 16 + col) ^ p],
                                             s_a[p + 1][(wm * 64 + r * 16 + col) ^ (p + 1)]};
                        const wmma_bf16x16 wa = __builtin_bit_cast(wmma_bf16x16, ua);
                        acc[r][0] = wmma_bf16(wa, wb0, acc[r][0]);
                        acc[r][1] = wmma_bf16(wa, wb1, acc[r][1]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r >= lrm) break;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int64_t gn = n0 + wn * 32 + j * 16 + col;
            if (gn >= N) continue;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int rm = wm * 64 + r * 16 + wmma_c_row(v);
                if (rm >= rows) continue;
                mxfp4_swz_store_val<IsGather, OutT>(out, slots, tile_s0 + rm, N, gn, acc[r][j][v], clamp_scale);
            }
        }
    }
}

// BM=128, BN=128, BK=64, 256 threads (8 waves: 2x4 -> 4x2 tiles/wave), 32 KiB LDS (2 blocks/WGP), 1-thread-per-scale uint4.
// Optimal for W1 (with CoalStore=true, BF16 uint4 store via reused s_a LDS) and W2 at S / E >= 64..128.
template <bool IsGather, typename OutT, bool CoalStore = false>
__launch_bounds__(256) FAF_CUMODE __global__
void mxfp4_swz_128x128_bk64_kernel(const uint16_t *__restrict__ x, const uint8_t *__restrict__ w_q,
                                   const uint8_t *__restrict__ w_sc, int64_t E, const int32_t *__restrict__ ws,
                                   int64_t M, int64_t A, int64_t N, int64_t K, int64_t x_ld, int64_t o_ld,
                                   void *__restrict__ out, float clamp_scale) {
    const int64_t S = M * A;
    const int64_t wt = static_cast<int64_t>(blockIdx.y);
    int32_t n_tiles = 0, eid = 0, tile_s0 = 0, rows = 0;
    read_grouped_tile<128>(ws, S, E, wt, n_tiles, eid, tile_s0, rows);
    if (wt >= n_tiles || eid < 0 || eid >= E || rows <= 0) return;
    const int64_t n0 = static_cast<int64_t>(blockIdx.x) * 128;
    if (n0 >= N) return;
    const int32_t *slots = ws + 4 + (E + 2);

    __shared__ __align__(16) uint4 s_a[8][128];
    __shared__ __align__(16) uint4 s_b[8][128];

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int wm = wid >> 2, wn = wid & 3, col = lane & 15;
    wmma_f32x8 acc[4][2] = {};
    const int64_t nbk = K >> 5;
    const int64_t exp_base = static_cast<int64_t>(eid) * N + n0;

    const int a_p = tid & 7, a_r0 = tid >> 3;
    auto load_a = [&](int64_t k0, int r) -> uint4 {
        if (r >= rows) return make_uint4(0u, 0u, 0u, 0u);
        return *reinterpret_cast<const uint4 *>(x + static_cast<int64_t>(tile_s0 + r) * x_ld + k0 + a_p * 8);
    };
    const int b_r = tid >> 1, b_blk = tid & 1;
    const bool b_live = (n0 + b_r) < N;
    const int64_t b_wrow = exp_base + b_r;

    uint4 a0 = load_a(0, a_r0), a1 = load_a(0, a_r0 + 32), a2 = load_a(0, a_r0 + 64), a3 = load_a(0, a_r0 + 96);
    uint32_t bs = b_live ? w_sc[b_wrow * nbk + b_blk] : 0u;
    uint4 bq4 = b_live ? *reinterpret_cast<const uint4 *>(w_q + b_wrow * (K >> 1) + b_blk * 16) : make_uint4(0, 0, 0, 0);

    const int lrm = min(4, max(0, (rows - wm * 64 + 15) >> 4));
    for (int64_t k0 = 0; k0 < K; k0 += 64) {
        if (k0) lds_barrier();
        s_a[a_p][a_r0 ^ a_p] = a0;
        s_a[a_p][(a_r0 + 32) ^ a_p] = a1;
        s_a[a_p][(a_r0 + 64) ^ a_p] = a2;
        s_a[a_p][(a_r0 + 96) ^ a_p] = a3;
        const int bp0 = b_blk * 4;
        if (bs == 0u) {
            s_b[bp0][b_r ^ bp0] = make_uint4(0u, 0u, 0u, 0u);
            s_b[bp0 + 1][b_r ^ (bp0 + 1)] = make_uint4(0u, 0u, 0u, 0u);
            s_b[bp0 + 2][b_r ^ (bp0 + 2)] = make_uint4(0u, 0u, 0u, 0u);
            s_b[bp0 + 3][b_r ^ (bp0 + 3)] = make_uint4(0u, 0u, 0u, 0u);
        } else {
            const Mxfp4Bf16Perm perm(bs);
            s_b[bp0][b_r ^ bp0] = perm.decode_word(bq4.x);
            s_b[bp0 + 1][b_r ^ (bp0 + 1)] = perm.decode_word(bq4.y);
            s_b[bp0 + 2][b_r ^ (bp0 + 2)] = perm.decode_word(bq4.z);
            s_b[bp0 + 3][b_r ^ (bp0 + 3)] = perm.decode_word(bq4.w);
        }
        const int64_t nk0 = k0 + 64;
        if (nk0 < K) {
            a0 = load_a(nk0, a_r0);
            a1 = load_a(nk0, a_r0 + 32);
            a2 = load_a(nk0, a_r0 + 64);
            a3 = load_a(nk0, a_r0 + 96);
            if (b_live) {
                bs = w_sc[b_wrow * nbk + ((nk0 >> 5) + b_blk)];
                bq4 = *reinterpret_cast<const uint4 *>(w_q + b_wrow * (K >> 1) + (nk0 >> 1) + b_blk * 16);
            }
        }
        lds_barrier();
        if (lrm > 0) {
#if defined(__gfx1151__)
            if (lrm == 4) {
                // 3-bank VGPR operand layout with A0/A1 ping-pong and partial lgkmcnt(2) (0-ULP):
                // C in v[80..143] (bank 0), A0/A1 in v[145..160] (bank 1), B0/B1 in v[162..177] (bank 2).
                auto lds_off = [](const __attribute__((address_space(3))) void *ptr) -> uint32_t {
                    return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(ptr));
                };
                const uint32_t oa0 = lds_off((const __attribute__((address_space(3))) void *)&s_a[0][(wm * 64 + col) ^ 0]);
                const uint32_t oa1 = lds_off((const __attribute__((address_space(3))) void *)&s_a[1][(wm * 64 + col) ^ 1]);
                const uint32_t oa2 = lds_off((const __attribute__((address_space(3))) void *)&s_a[2][(wm * 64 + col) ^ 2]);
                const uint32_t oa3 = lds_off((const __attribute__((address_space(3))) void *)&s_a[3][(wm * 64 + col) ^ 3]);
                const uint32_t oa4 = lds_off((const __attribute__((address_space(3))) void *)&s_a[4][(wm * 64 + col) ^ 4]);
                const uint32_t oa5 = lds_off((const __attribute__((address_space(3))) void *)&s_a[5][(wm * 64 + col) ^ 5]);
                const uint32_t oa6 = lds_off((const __attribute__((address_space(3))) void *)&s_a[6][(wm * 64 + col) ^ 6]);
                const uint32_t oa7 = lds_off((const __attribute__((address_space(3))) void *)&s_a[7][(wm * 64 + col) ^ 7]);
                const uint32_t ob0 = lds_off((const __attribute__((address_space(3))) void *)&s_b[0][(wn * 32 + col) ^ 0]);
                const uint32_t ob1 = lds_off((const __attribute__((address_space(3))) void *)&s_b[1][(wn * 32 + col) ^ 1]);
                const uint32_t ob2 = lds_off((const __attribute__((address_space(3))) void *)&s_b[2][(wn * 32 + col) ^ 2]);
                const uint32_t ob3 = lds_off((const __attribute__((address_space(3))) void *)&s_b[3][(wn * 32 + col) ^ 3]);
                const uint32_t ob4 = lds_off((const __attribute__((address_space(3))) void *)&s_b[4][(wn * 32 + col) ^ 4]);
                const uint32_t ob5 = lds_off((const __attribute__((address_space(3))) void *)&s_b[5][(wn * 32 + col) ^ 5]);
                const uint32_t ob6 = lds_off((const __attribute__((address_space(3))) void *)&s_b[6][(wn * 32 + col) ^ 6]);
                const uint32_t ob7 = lds_off((const __attribute__((address_space(3))) void *)&s_b[7][(wn * 32 + col) ^ 7]);
#define FAF_W1_PP(OA0, OA1, OB0, OB1) \
    "ds_load_b128 v[162:165], %" #OB0 " offset:0\n" \
    "ds_load_b128 v[166:169], %" #OB1 " offset:0\n" \
    "ds_load_b128 v[170:173], %" #OB0 " offset:256\n" \
    "ds_load_b128 v[174:177], %" #OB1 " offset:256\n" \
    "ds_load_b128 v[145:148], %" #OA0 " offset:0\n" \
    "ds_load_b128 v[149:152], %" #OA1 " offset:0\n" \
    "ds_load_b128 v[153:156], %" #OA0 " offset:256\n" \
    "ds_load_b128 v[157:160], %" #OA1 " offset:256\n" \
    "s_waitcnt lgkmcnt(2)\n" \
    "v_wmma_f32_16x16x16_bf16 v[80:87],   v[145:152], v[162:169], v[80:87]\n" \
    "v_wmma_f32_16x16x16_bf16 v[88:95],   v[145:152], v[170:177], v[88:95]\n" \
    "ds_load_b128 v[145:148], %" #OA0 " offset:512\n" \
    "ds_load_b128 v[149:152], %" #OA1 " offset:512\n" \
    "s_waitcnt lgkmcnt(2)\n" \
    "v_wmma_f32_16x16x16_bf16 v[96:103],  v[153:160], v[162:169], v[96:103]\n" \
    "v_wmma_f32_16x16x16_bf16 v[104:111], v[153:160], v[170:177], v[104:111]\n" \
    "ds_load_b128 v[153:156], %" #OA0 " offset:768\n" \
    "ds_load_b128 v[157:160], %" #OA1 " offset:768\n" \
    "s_waitcnt lgkmcnt(2)\n" \
    "v_wmma_f32_16x16x16_bf16 v[112:119], v[145:152], v[162:169], v[112:119]\n" \
    "v_wmma_f32_16x16x16_bf16 v[120:127], v[145:152], v[170:177], v[120:127]\n" \
    "s_waitcnt lgkmcnt(0)\n" \
    "v_wmma_f32_16x16x16_bf16 v[128:135], v[153:160], v[162:169], v[128:135]\n" \
    "v_wmma_f32_16x16x16_bf16 v[136:143], v[153:160], v[170:177], v[136:143]\n"
                asm volatile(
                    FAF_W1_PP(8, 9, 16, 17)
                    FAF_W1_PP(10, 11, 18, 19)
                    FAF_W1_PP(12, 13, 20, 21)
                    FAF_W1_PP(14, 15, 22, 23)
                    : "+{v[80:87]}"(acc[0][0]),   "+{v[88:95]}"(acc[0][1]),
                      "+{v[96:103]}"(acc[1][0]),  "+{v[104:111]}"(acc[1][1]),
                      "+{v[112:119]}"(acc[2][0]), "+{v[120:127]}"(acc[2][1]),
                      "+{v[128:135]}"(acc[3][0]), "+{v[136:143]}"(acc[3][1])
                    : "v"(oa0), "v"(oa1), "v"(oa2), "v"(oa3), "v"(oa4), "v"(oa5), "v"(oa6), "v"(oa7),
                      "v"(ob0), "v"(ob1), "v"(ob2), "v"(ob3), "v"(ob4), "v"(ob5), "v"(ob6), "v"(ob7)
                    : "memory",
                      "v145","v146","v147","v148","v149","v150","v151","v152",
                      "v153","v154","v155","v156","v157","v158","v159","v160",
                      "v162","v163","v164","v165","v166","v167","v168","v169",
                      "v170","v171","v172","v173","v174","v175","v176","v177"
                );
#undef FAF_W1_PP
            } else
#endif
            {
#pragma unroll
                for (int p = 0; p < 8; p += 2) {
                    const uint4 ub0[2] = {s_b[p][(wn * 32 + col) ^ p], s_b[p + 1][(wn * 32 + col) ^ (p + 1)]};
                    const uint4 ub1[2] = {s_b[p][(wn * 32 + 16 + col) ^ p], s_b[p + 1][(wn * 32 + 16 + col) ^ (p + 1)]};
                    const wmma_bf16x16 wb0 = __builtin_bit_cast(wmma_bf16x16, ub0);
                    const wmma_bf16x16 wb1 = __builtin_bit_cast(wmma_bf16x16, ub1);
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        if (r < lrm) {
                            const uint4 ua[2] = {s_a[p][(wm * 64 + r * 16 + col) ^ p],
                                                 s_a[p + 1][(wm * 64 + r * 16 + col) ^ (p + 1)]};
                            const wmma_bf16x16 wa = __builtin_bit_cast(wmma_bf16x16, ua);
                            acc[r][0] = wmma_bf16(wa, wb0, acc[r][0]);
                            acc[r][1] = wmma_bf16(wa, wb1, acc[r][1]);
                        }
                    }
                }
            }
        }
    }
    if constexpr (IsGather && CoalStore) {
        if ((N % 8) == 0 && (o_ld % 8) == 0) {
            lds_barrier();
            uint16_t (*out_lds)[16][24] = reinterpret_cast<uint16_t (*)[16][24]>(s_a);
            uint16_t *ob = static_cast<uint16_t *>(out);
            const int out_r = lane >> 1;
            const int out_c = (lane & 1) * 8;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (r >= lrm) break;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int64_t gn = n0 + wn * 32 + j * 16 + out_c;
                    if (gn >= N) continue;
#pragma unroll
                    for (int v = 0; v < 8; ++v) {
                        out_lds[wid][wmma_c_row(v)][col] = f32_to_bf16_bits(clamped_relu2_f32(acc[r][j][v], clamp_scale));
                    }
                    const int rm = wm * 64 + r * 16 + out_r;
                    if (rm < rows) {
                        *reinterpret_cast<uint4 *>(ob + static_cast<int64_t>(tile_s0 + rm) * o_ld + gn) =
                            *reinterpret_cast<const uint4 *>(&out_lds[wid][out_r][out_c]);
                    }
                }
            }
            return;
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r >= lrm) break;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int64_t gn = n0 + wn * 32 + j * 16 + col;
            if (gn >= N) continue;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int rm = wm * 64 + r * 16 + wmma_c_row(v);
                if (rm >= rows) continue;
                mxfp4_swz_store_val<IsGather, OutT>(out, slots, tile_s0 + rm, IsGather ? o_ld : N, gn,
                                                    acc[r][j][v], clamp_scale);
            }
        }
    }
}

// ---- Clean-room column-major MXFP4 W2 layout & single-zero scalar FP32 kernels --------------
//
// Row-major W2 stores [E, K_out, I/2] bytes (low nibble = even k, high nibble = odd k) and
// [E, K_out, I/32] UE8M0 scales. Because Mistral 5's experts apply clamped squared-ReLU before
// W2, every exact zero activation h[k] == 0.0 contributes zero to all K_out output channels.
//
// Column-major layout transposes each expert (same exact byte footprint, zero extra VRAM) to:
//   q_col[(eid * I + k) * (K_out/2) + j]    (low nibble = n=2j, high nibble = n=2j+1)
//   sc_col[(eid * B + b) * K_out + n]       (B = I / 32)
// For K_out = 768, each active neuron k is 384 contiguous bytes (3 exact 128B cache lines).
// Both M=1 and M=2..32 run the exact same split-8 scalar IEEE-754 FP32/FMA schedule and
// s_red[0..7] reduction order -> exact 0-ULP bare (M=1) == MTP (M=2..8) == suffix (M=9..16).

__launch_bounds__(256) __global__
void mxfp4_transpose_bytes_3d_kernel(const uint8_t *__restrict__ src, uint8_t *__restrict__ dst,
                                     int64_t E, int64_t rows, int64_t cols) {
    __shared__ uint8_t tile[32][33];
    const int64_t eid = static_cast<int64_t>(blockIdx.z);
    if (eid >= E) return;
    const int64_t r0 = static_cast<int64_t>(blockIdx.y) * 32;
    const int64_t c0 = static_cast<int64_t>(blockIdx.x) * 32;
    const int tx = threadIdx.x;  // 0..31
    const int ty = threadIdx.y;  // 0..7
    const int64_t mat_off = eid * rows * cols;
    const uint8_t *s_mat = src + mat_off;
    uint8_t *d_mat = dst + mat_off;

    const int64_t gc = c0 + tx;
    if (gc < cols) {
#pragma unroll
        for (int j = 0; j < 32; j += 8) {
            const int64_t gr = r0 + ty + j;
            if (gr < rows) {
                tile[ty + j][tx] = s_mat[gr * cols + gc];
            }
        }
    }
    __syncthreads();

    const int64_t dr = r0 + tx;
    if (dr < rows) {
#pragma unroll
        for (int j = 0; j < 32; j += 8) {
            const int64_t dc = c0 + ty + j;
            if (dc < cols) {
                d_mat[dc * rows + dr] = tile[tx][ty + j];
            }
        }
    }
}

// Transposes 2x2 packed E2M1 nibbles: src [E, K_out, I/2] -> dst [E, I, K_out/2].
// Tile covers 32 output-pairs (64 channels) x 32 input-pairs (64 k values).
__launch_bounds__(256) __global__
void mxfp4_repack_col_q_kernel(const uint8_t *__restrict__ src, uint8_t *__restrict__ dst,
                               int64_t E, int64_t K_out, int64_t I) {
    __shared__ uint8_t t_even[32][33];  // k = 2*p
    __shared__ uint8_t t_odd[32][33];   // k = 2*p + 1
    const int64_t eid = static_cast<int64_t>(blockIdx.z);
    if (eid >= E) return;
    const int64_t P = I >> 1;
    const int64_t halfK = K_out >> 1;
    const int64_t j0 = static_cast<int64_t>(blockIdx.y) * 32;
    const int64_t p0 = static_cast<int64_t>(blockIdx.x) * 32;
    const int tx = threadIdx.x;  // 0..31
    const int ty = threadIdx.y;  // 0..7
    const uint8_t *s_mat = src + eid * K_out * P;
    uint8_t *d_mat = dst + eid * I * halfK;

    const int64_t gp = p0 + tx;
    if (gp < P) {
#pragma unroll
        for (int s = 0; s < 32; s += 8) {
            const int64_t gj = j0 + ty + s;
            if (gj < halfK) {
                const uint8_t b0 = s_mat[(gj * 2) * P + gp];
                const uint8_t b1 = s_mat[(gj * 2 + 1) * P + gp];
                t_even[ty + s][tx] = static_cast<uint8_t>((b0 & 0x0Fu) | ((b1 & 0x0Fu) << 4));
                t_odd[ty + s][tx] = static_cast<uint8_t>((b0 >> 4) | (b1 & 0xF0u));
            }
        }
    }
    __syncthreads();

    const int64_t dj = j0 + tx;
    if (dj < halfK) {
#pragma unroll
        for (int s = 0; s < 32; s += 8) {
            const int64_t dp = p0 + ty + s;
            if (dp < P) {
                d_mat[(dp * 2) * halfK + dj] = t_even[tx][ty + s];
                d_mat[(dp * 2 + 1) * halfK + dj] = t_odd[tx][ty + s];
            }
        }
    }
}

__device__ __forceinline__ void init_e2m1_f32_lds(float *__restrict__ s_lut, int tid) {
    if (tid < 16) {
        static constexpr float kLut[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
        };
        s_lut[tid] = kLut[tid];
    }
}

constexpr int kColSplit = 8;
constexpr int kColThreads = kColSplit * 32;  // 256
constexpr int kColChPerLane = 8;             // 4 bytes (uint32_t) = 8 packed E2M1 channels
constexpr int kColBlockN = 32 * kColChPerLane;  // 256 output channels (128B full cache line per wave)
constexpr int kColSlotBatch = 4;

template <int R>
__device__ __forceinline__ void mxfp4_col_wave_i4096_u32(const float *__restrict__ s_lut,
                                                         const uint16_t *const (&hp)[R],
                                                         const uint8_t *__restrict__ qb,
                                                         const uint8_t *__restrict__ sb, int64_t K_out,
                                                         int b_start, int lane, float (&a)[R][kColChPerLane]) {
    constexpr int kBlocksPerWave = 128 / kColSplit;  // 16
    const int64_t halfK = K_out >> 1;
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < kColChPerLane; ++c) a[r][c] = 0.0f;
    }

    for (int b = b_start; b < b_start + kBlocksPerWave; ++b) {
        const int k_base = b << 5;
        uint32_t mask = 0u;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint16_t hv = hp[r][k_base + lane];
            mask |= __ballot((hv & 0x7FFFu) != 0u);
        }
        if (mask == 0u) continue;

        const uint2 sc8 = *reinterpret_cast<const uint2 *>(sb + static_cast<int64_t>(b) * K_out);
        float ba[R][kColChPerLane] = {};
        while (mask != 0u) {
            int o[8];
            uint32_t w[8];
            bool hs[8];
            hs[0] = true;
            o[0] = __ffs(mask) - 1;
            mask &= mask - 1u;
#pragma unroll
            for (int i = 1; i < 8; ++i) {
                hs[i] = (mask != 0u);
                o[i] = hs[i] ? (__ffs(mask) - 1) : 0;
                if (hs[i]) mask &= mask - 1u;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                w[i] = hs[i] ? *reinterpret_cast<const uint32_t *>(qb + static_cast<int64_t>(k_base + o[i]) * halfK)
                             : 0u;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (!hs[i]) break;
                float wf[kColChPerLane];
#pragma unroll
                for (int c = 0; c < kColChPerLane; ++c) wf[c] = s_lut[(w[i] >> (4 * c)) & 0xFu];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float hk = bf16_bits_to_f32(hp[r][k_base + o[i]]);
                    if (hk != 0.0f) {
#pragma unroll
                        for (int c = 0; c < kColChPerLane; ++c) ba[r][c] = fmaf(wf[c], hk, ba[r][c]);
                    }
                }
            }
        }
        float fs[kColChPerLane];
#pragma unroll
        for (int c = 0; c < 4; ++c) fs[c] = ue8m0_to_f32(static_cast<uint8_t>((sc8.x >> (8 * c)) & 0xFFu));
#pragma unroll
        for (int c = 0; c < 4; ++c) fs[4 + c] = ue8m0_to_f32(static_cast<uint8_t>((sc8.y >> (8 * c)) & 0xFFu));
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int c = 0; c < kColChPerLane; ++c) a[r][c] = fmaf(ba[r][c], fs[c], a[r][c]);
        }
    }
}

template <int R>
__device__ __forceinline__ void mxfp4_col_wave_i4096_tail(const float *__restrict__ s_lut,
                                                          const uint16_t *const (&hp)[R],
                                                          const uint8_t *__restrict__ q_exp,
                                                          const uint8_t *__restrict__ sc_exp, int64_t K_out,
                                                          int64_t n0, int b_start, int lane,
                                                          float (&a)[R][kColChPerLane]) {
    constexpr int kBlocksPerWave = 128 / kColSplit;
    const int64_t halfK = K_out >> 1;
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < kColChPerLane; ++c) a[r][c] = 0.0f;
    }

    for (int b = b_start; b < b_start + kBlocksPerWave; ++b) {
        const int k_base = b << 5;
        uint32_t mask = 0u;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint16_t hv = hp[r][k_base + lane];
            mask |= __ballot((hv & 0x7FFFu) != 0u);
        }
        if (mask == 0u || n0 >= K_out) continue;

        float fs[kColChPerLane] = {};
#pragma unroll
        for (int c = 0; c < kColChPerLane; ++c) {
            if (n0 + c < K_out) fs[c] = ue8m0_to_f32(sc_exp[static_cast<int64_t>(b) * K_out + n0 + c]);
        }
        float ba[R][kColChPerLane] = {};
        while (mask != 0u) {
            const int o = __ffs(mask) - 1;
            mask &= mask - 1u;
            const int64_t row_q = static_cast<int64_t>(k_base + o) * halfK;
            float wf[kColChPerLane] = {};
#pragma unroll
            for (int c = 0; c < kColChPerLane; ++c) {
                if (n0 + c < K_out) {
                    const uint8_t qbyte = q_exp[row_q + ((n0 + c) >> 1)];
                    const uint32_t nib = ((n0 + c) & 1) ? (qbyte >> 4) : (qbyte & 0x0Fu);
                    wf[c] = s_lut[nib];
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float hk = bf16_bits_to_f32(hp[r][k_base + o]);
                if (hk != 0.0f) {
#pragma unroll
                    for (int c = 0; c < kColChPerLane; ++c) ba[r][c] = fmaf(wf[c], hk, ba[r][c]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int c = 0; c < kColChPerLane; ++c) a[r][c] = fmaf(ba[r][c], fs[c], a[r][c]);
        }
    }
}

__launch_bounds__(kColThreads) FAF_CUMODE __global__
void mxfp4_combine_partial_col_i4096_kernel(const uint16_t *__restrict__ h, const uint8_t *__restrict__ w_q,
                                            const uint8_t *__restrict__ w_sc, int64_t E,
                                            const int32_t *__restrict__ ids, int64_t M, int64_t A, int64_t K_out,
                                            float *__restrict__ partial) {
    constexpr int64_t I = 4096;
    constexpr int64_t B = I >> 5;
    const int64_t halfK = K_out >> 1;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int64_t n0 = (static_cast<int64_t>(blockIdx.x) * 32 + lane) * kColChPerLane;
    const int64_t ma = static_cast<int64_t>(blockIdx.y);
    if (ma >= M * A) return;

    const int32_t eid = faf_uniform_i32(ids[ma]);
    if (eid < 0 || eid >= E) {
        if (wid == 0) {
#pragma unroll
            for (int c = 0; c < kColChPerLane; ++c) {
                if (n0 + c < K_out) partial[ma * K_out + n0 + c] = 0.0f;
            }
        }
        return;
    }

    __shared__ float s_lut[16];
    __shared__ float s_red[kColSplit][32][kColChPerLane];  // 8 KiB LDS
    init_e2m1_f32_lds(s_lut, tid);
    __syncthreads();

    const uint8_t *q_exp = w_q + static_cast<int64_t>(eid) * I * halfK;
    const uint8_t *sc_exp = w_sc + static_cast<int64_t>(eid) * B * K_out;
    const uint16_t *hp[1] = {h + ma * I};
    const int b_start = wid * (128 / kColSplit);
    const bool aligned8 = ((K_out & 7) == 0) && ((static_cast<int64_t>(blockIdx.x) + 1) * kColBlockN <= K_out);

    float a[1][kColChPerLane] = {};
    if (aligned8) {
        mxfp4_col_wave_i4096_u32<1>(s_lut, hp, q_exp + (n0 >> 1), sc_exp + n0, K_out, b_start, lane, a);
    } else {
        mxfp4_col_wave_i4096_tail<1>(s_lut, hp, q_exp, sc_exp, K_out, n0, b_start, lane, a);
    }
#pragma unroll
    for (int c = 0; c < kColChPerLane; ++c) s_red[wid][lane][c] = a[0][c];
    __syncthreads();

    if (wid == 0 && n0 < K_out) {
        float *dst = partial + ma * K_out + n0;
        if (aligned8) {
            float4 o0, o1;
            o0.x = o0.y = o0.z = o0.w = 0.0f;
            o1.x = o1.y = o1.z = o1.w = 0.0f;
#pragma unroll
            for (int w = 0; w < kColSplit; ++w) {
                o0.x += s_red[w][lane][0];
                o0.y += s_red[w][lane][1];
                o0.z += s_red[w][lane][2];
                o0.w += s_red[w][lane][3];
                o1.x += s_red[w][lane][4];
                o1.y += s_red[w][lane][5];
                o1.z += s_red[w][lane][6];
                o1.w += s_red[w][lane][7];
            }
            *reinterpret_cast<float4 *>(dst) = o0;
            *reinterpret_cast<float4 *>(dst + 4) = o1;
        } else {
#pragma unroll
            for (int c = 0; c < kColChPerLane; ++c) {
                if (n0 + c < K_out) {
                    float s = 0.0f;
#pragma unroll
                    for (int w = 0; w < kColSplit; ++w) s += s_red[w][lane][c];
                    dst[c] = s;
                }
            }
        }
    }
}

template <int SlotBatch = kColSlotBatch>
__launch_bounds__(kColThreads) FAF_CUMODE __global__
void mxfp4_combine_partial_dedup_col_i4096_kernel(const uint16_t *__restrict__ h, const uint8_t *__restrict__ w_q,
                                                  const uint8_t *__restrict__ w_sc, int64_t E,
                                                  const int32_t *__restrict__ ws, int64_t M, int64_t A,
                                                  int64_t K_out, float *__restrict__ partial) {
    constexpr int64_t I = 4096;
    constexpr int64_t B = I >> 5;
    const int64_t halfK = K_out >> 1;

    const int32_t n_unique = faf_uniform_i32(ws[0]);
    const int u = static_cast<int>(blockIdx.y);
    if (u >= n_unique) return;

    const int64_t S = M * A;
    const int32_t *u_expert = ws + 1;
    const int32_t *u_count = u_expert + S;
    const int32_t *u_slots = u_count + S;

    const int32_t eid = faf_uniform_i32(u_expert[u]);
    const int raw_cnt = faf_uniform_i32(u_count[u]);
    const int cnt = (raw_cnt < kSmallDedupMaxM) ? raw_cnt : kSmallDedupMaxM;
    const int32_t *slots = u_slots + u * kSmallDedupMaxM;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int64_t n0 = (static_cast<int64_t>(blockIdx.x) * 32 + lane) * kColChPerLane;

    if (eid < 0 || eid >= E) {
        if (wid == 0) {
            for (int r = 0; r < cnt; ++r) {
                const int64_t row = static_cast<int64_t>(slots[r]) * K_out;
#pragma unroll
                for (int c = 0; c < kColChPerLane; ++c) {
                    if (n0 + c < K_out) partial[row + n0 + c] = 0.0f;
                }
            }
        }
        return;
    }

    __shared__ float s_lut[16];
    // Reuse a single 8 KiB reduction slice across rows in the batch -> keeps LDS tiny for high CU occupancy.
    __shared__ float s_red[kColSplit][32][kColChPerLane];
    init_e2m1_f32_lds(s_lut, tid);
    __syncthreads();

    const uint8_t *q_exp = w_q + static_cast<int64_t>(eid) * I * halfK;
    const uint8_t *sc_exp = w_sc + static_cast<int64_t>(eid) * B * K_out;
    const int b_start = wid * (128 / kColSplit);
    const bool aligned8 = ((K_out & 7) == 0) && ((static_cast<int64_t>(blockIdx.x) + 1) * kColBlockN <= K_out);

    for (int r0 = 0; r0 < cnt; r0 += SlotBatch) {
        const int batch = (cnt - r0 < SlotBatch) ? (cnt - r0) : SlotBatch;
        float out_a[SlotBatch][kColChPerLane] = {};

        {
            auto run_batch = [&](auto tag) {
                constexpr int R = decltype(tag)::value;
                const uint16_t *hp[R];
#pragma unroll
                for (int r = 0; r < R; ++r) hp[r] = h + static_cast<int64_t>(slots[r0 + r]) * I;
                float a[R][kColChPerLane];
                if (aligned8) {
                    mxfp4_col_wave_i4096_u32<R>(s_lut, hp, q_exp + (n0 >> 1), sc_exp + n0, K_out, b_start, lane, a);
                } else {
                    mxfp4_col_wave_i4096_tail<R>(s_lut, hp, q_exp, sc_exp, K_out, n0, b_start, lane, a);
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
#pragma unroll
                    for (int c = 0; c < kColChPerLane; ++c) out_a[r][c] = a[r][c];
                }
            };
            if (batch == 1) run_batch(std::integral_constant<int, 1>{});
            else if (batch == 2) run_batch(std::integral_constant<int, 2>{});
            else if (batch == 3) run_batch(std::integral_constant<int, 3>{});
            else run_batch(std::integral_constant<int, 4>{});
        }

        for (int r = 0; r < batch; ++r) {
#pragma unroll
            for (int c = 0; c < kColChPerLane; ++c) s_red[wid][lane][c] = out_a[r][c];
            __syncthreads();
            if (wid == 0 && n0 < K_out) {
                float *dst = partial + static_cast<int64_t>(slots[r0 + r]) * K_out + n0;
                if (aligned8) {
                    float4 o0, o1;
                    o0.x = o0.y = o0.z = o0.w = 0.0f;
                    o1.x = o1.y = o1.z = o1.w = 0.0f;
#pragma unroll
                    for (int w = 0; w < kColSplit; ++w) {
                        o0.x += s_red[w][lane][0];
                        o0.y += s_red[w][lane][1];
                        o0.z += s_red[w][lane][2];
                        o0.w += s_red[w][lane][3];
                        o1.x += s_red[w][lane][4];
                        o1.y += s_red[w][lane][5];
                        o1.z += s_red[w][lane][6];
                        o1.w += s_red[w][lane][7];
                    }
                    *reinterpret_cast<float4 *>(dst) = o0;
                    *reinterpret_cast<float4 *>(dst + 4) = o1;
                } else {
#pragma unroll
                    for (int c = 0; c < kColChPerLane; ++c) {
                        if (n0 + c < K_out) {
                            float s = 0.0f;
#pragma unroll
                            for (int w = 0; w < kColSplit; ++w) s += s_red[w][lane][c];
                            dst[c] = s;
                        }
                    }
                }
            }
            if (r + 1 < batch || r0 + SlotBatch < cnt) __syncthreads();
        }
    }
}

// Grouped WMMA prefill reading column-major W2 [E, I, K_out/2] with coalesced loads.
// Populates the exact same XOR-swizzled s_b[8][BN] layout and WMMA loop as mxfp4_swz_* -> 0-ULP.
template <int BN, typename OutT>
__launch_bounds__(256) FAF_CUMODE __global__
void mxfp4_swz_col_128xBN_bk64_kernel(const uint16_t *__restrict__ x, const uint8_t *__restrict__ w_q,
                                      const uint8_t *__restrict__ w_sc, int64_t E, const int32_t *__restrict__ ws,
                                      int64_t M, int64_t A, int64_t N, int64_t K, int64_t x_ld,
                                      void *__restrict__ out) {
    static_assert(BN == 64 || BN == 128, "BN must be 64 or 128");
    const int64_t S = M * A;
    const int64_t wt = static_cast<int64_t>(blockIdx.y);
    int32_t n_tiles = 0, eid = 0, tile_s0 = 0, rows = 0;
    read_grouped_tile<128>(ws, S, E, wt, n_tiles, eid, tile_s0, rows);
    if (wt >= n_tiles || eid < 0 || eid >= E || rows <= 0) return;
    const int64_t n0 = static_cast<int64_t>(blockIdx.x) * BN;
    if (n0 >= N) return;
    const int32_t *slots = ws + 4 + (E + 2);

    __shared__ __align__(16) uint4 s_a[8][128];
    __shared__ __align__(16) uint4 s_b[8][BN];

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int col = lane & 15;
    const int64_t halfN = N >> 1;
    const int64_t B = K >> 5;
    const uint8_t *q_exp = w_q + static_cast<int64_t>(eid) * K * halfN;
    const uint8_t *sc_exp = w_sc + static_cast<int64_t>(eid) * B * N;

    const int a_p = tid & 7, a_r = tid >> 3;
    auto load_a = [&](int64_t k0, int r) -> uint4 {
        if (r >= rows) return make_uint4(0u, 0u, 0u, 0u);
        return *reinterpret_cast<const uint4 *>(x + static_cast<int64_t>(tile_s0 + r) * x_ld + k0 + a_p * 8);
    };

    // 256 threads = 8 planes (bp=0..7, 8 consecutive k values per plane) x 32 channel lanes.
    constexpr int kChPerLane = BN / 32;  // 2 for BN=64 (1 byte/lane), 4 for BN=128 (2 bytes/lane)
    const int bp = tid >> 5;
    const int c0 = lane * kChPerLane;
    const bool aligned_vec = ((N % kChPerLane) == 0) && ((n0 + c0 + kChPerLane) <= N);

    auto load_b_plane = [&](int64_t k0, uint32_t &sc_pack, uint16_t (&qk)[8]) {
        const int64_t k_base = k0 + bp * 8;
        const int64_t sc_blk = (k0 >> 5) + (bp >> 2);
        const int64_t gn = n0 + c0;
        if (aligned_vec) {
            if constexpr (kChPerLane == 4) {
                sc_pack = *reinterpret_cast<const uint32_t *>(sc_exp + sc_blk * N + gn);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    qk[i] = *reinterpret_cast<const uint16_t *>(q_exp + (k_base + i) * halfN + (gn >> 1));
                }
            } else {
                sc_pack = *reinterpret_cast<const uint16_t *>(sc_exp + sc_blk * N + gn);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    qk[i] = q_exp[(k_base + i) * halfN + (gn >> 1)];
                }
            }
        } else {
            sc_pack = 0u;
#pragma unroll
            for (int i = 0; i < 8; ++i) qk[i] = 0u;
#pragma unroll
            for (int c = 0; c < kChPerLane; ++c) {
                if (gn + c < N) {
                    sc_pack |= static_cast<uint32_t>(sc_exp[sc_blk * N + gn + c]) << (8 * c);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint8_t qb = q_exp[(k_base + i) * halfN + ((gn + c) >> 1)];
                        const uint16_t nib = ((gn + c) & 1) ? (qb >> 4) : (qb & 0x0Fu);
                        qk[i] |= static_cast<uint16_t>(nib << (4 * c));
                    }
                }
            }
        }
    };

    uint4 a0 = load_a(0, a_r), a1 = load_a(0, a_r + 32), a2 = load_a(0, a_r + 64), a3 = load_a(0, a_r + 96);
    uint32_t sc_pack = 0u;
    uint16_t qk[8] = {};
    load_b_plane(0, sc_pack, qk);

    constexpr int kWmDiv = (BN == 128) ? 2 : 1;
    constexpr int kWnMask = (BN == 128) ? 3 : 1;
    constexpr int kRmTiles = (BN == 128) ? 4 : 2;
    const int wm = wid >> kWmDiv;
    const int wn = wid & kWnMask;
    wmma_f32x8 acc[kRmTiles][2] = {};
    const int lrm = min(kRmTiles, max(0, (rows - wm * (kRmTiles * 16) + 15) >> 4));

    for (int64_t k0 = 0; k0 < K; k0 += 64) {
        if (k0) lds_barrier();
        s_a[a_p][a_r ^ a_p] = a0;
        s_a[a_p][(a_r + 32) ^ a_p] = a1;
        s_a[a_p][(a_r + 64) ^ a_p] = a2;
        s_a[a_p][(a_r + 96) ^ a_p] = a3;
#pragma unroll
        for (int c = 0; c < kChPerLane; ++c) {
            const uint32_t sc_c = (sc_pack >> (8 * c)) & 0xFFu;
            if (sc_c == 0u) {
                s_b[bp][(c0 + c) ^ bp] = make_uint4(0u, 0u, 0u, 0u);
            } else {
                const uint32_t sh = 4u * static_cast<uint32_t>(c);
                const uint32_t word = (((qk[0] >> sh) & 0xFu) << 0) | (((qk[1] >> sh) & 0xFu) << 4) |
                                      (((qk[2] >> sh) & 0xFu) << 8) | (((qk[3] >> sh) & 0xFu) << 12) |
                                      (((qk[4] >> sh) & 0xFu) << 16) | (((qk[5] >> sh) & 0xFu) << 20) |
                                      (((qk[6] >> sh) & 0xFu) << 24) | (((qk[7] >> sh) & 0xFu) << 28);
                const Mxfp4Bf16Perm perm(sc_c);
                s_b[bp][(c0 + c) ^ bp] = perm.decode_word(word);
            }
        }
        const int64_t nk0 = k0 + 64;
        if (nk0 < K) {
            a0 = load_a(nk0, a_r);
            a1 = load_a(nk0, a_r + 32);
            a2 = load_a(nk0, a_r + 64);
            a3 = load_a(nk0, a_r + 96);
            load_b_plane(nk0, sc_pack, qk);
        }
        lds_barrier();
        if (lrm > 0) {
#pragma unroll
            for (int p = 0; p < 8; p += 2) {
                const uint4 ub0[2] = {s_b[p][(wn * 32 + col) ^ p], s_b[p + 1][(wn * 32 + col) ^ (p + 1)]};
                const uint4 ub1[2] = {s_b[p][(wn * 32 + 16 + col) ^ p], s_b[p + 1][(wn * 32 + 16 + col) ^ (p + 1)]};
                const wmma_bf16x16 wb0 = __builtin_bit_cast(wmma_bf16x16, ub0);
                const wmma_bf16x16 wb1 = __builtin_bit_cast(wmma_bf16x16, ub1);
#pragma unroll
                for (int r = 0; r < kRmTiles; ++r) {
                    if (r < lrm) {
                        const uint4 ua[2] = {s_a[p][(wm * (kRmTiles * 16) + r * 16 + col) ^ p],
                                             s_a[p + 1][(wm * (kRmTiles * 16) + r * 16 + col) ^ (p + 1)]};
                        const wmma_bf16x16 wa = __builtin_bit_cast(wmma_bf16x16, ua);
                        acc[r][0] = wmma_bf16(wa, wb0, acc[r][0]);
                        acc[r][1] = wmma_bf16(wa, wb1, acc[r][1]);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int im = 0; im < kRmTiles; ++im) {
        if (im >= lrm) break;
#pragma unroll
        for (int jn = 0; jn < 2; ++jn) {
            const int64_t gn = n0 + wn * 32 + jn * 16 + col;
            if (gn >= N) continue;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int rm = wm * (kRmTiles * 16) + im * 16 + wmma_c_row(v);
                if (rm >= rows) continue;
                mxfp4_swz_store_val<false, OutT>(out, slots, tile_s0 + rm, N, gn, acc[im][jn][v], 0.0f);
            }
        }
    }
}

// Fast 32 KiB LDS ColMajor W2 WMMA kernel (BN=128, BK=64, 1x uint4 global load/thread, 1x Mxfp4Bf16Perm/thread).
// Exact 0-ULP match to mxfp4_swz_col_128xBN_bk64_kernel<128, OutT>. Supports N % 128 == 0, I % 64 == 0, x_ld % 8 == 0.
template <typename OutT>
__launch_bounds__(256) FAF_CUMODE __global__
void mxfp4_swz_col_128x128_u4_kernel(const uint16_t *__restrict__ x, const uint8_t *__restrict__ w_q,
                                     const uint8_t *__restrict__ w_sc, int64_t E, const int32_t *__restrict__ ws,
                                     int64_t M, int64_t A, int64_t N, int64_t K, int64_t x_ld,
                                     void *__restrict__ out) {
    const int64_t S = M * A, wt = static_cast<int64_t>(blockIdx.y);
    int32_t n_tiles = 0, eid = 0, tile_s0 = 0, rows = 0;
    read_grouped_tile<128>(ws, S, E, wt, n_tiles, eid, tile_s0, rows);
    if (wt >= n_tiles || eid < 0 || eid >= E || rows <= 0) return;
    const int64_t n0 = static_cast<int64_t>(blockIdx.x) * 128;
    if (n0 >= N) return;
    const int32_t *slots = ws + 4 + (E + 2);

    __shared__ __align__(16) uint4 s_a[8][128];
    __shared__ __align__(16) uint4 s_b[8][128];
    uint8_t *s_qb = reinterpret_cast<uint8_t *>(&s_b[0][0]);  // 4 KiB staging aliased in s_b

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, col = lane & 15;
    const int64_t halfN = N >> 1, B = K >> 5;
    const uint8_t *q_exp = w_q + static_cast<int64_t>(eid) * K * halfN;
    const uint8_t *sc_exp = w_sc + static_cast<int64_t>(eid) * B * N;

    const int a_p = tid & 7, a_r = tid >> 3;
    auto load_a = [&](int64_t k0, int r) -> uint4 {
        if (r >= rows) return make_uint4(0u, 0u, 0u, 0u);
        return *reinterpret_cast<const uint4 *>(x + static_cast<int64_t>(tile_s0 + r) * x_ld + k0 + a_p * 8);
    };

    const int bk_r = tid >> 2, bk_c = tid & 3;
    const int sb = tid >> 7, ch = tid & 127;
    const int ch_nib = (ch & 1) * 4, ch_byte = ch >> 1;
    const int64_t q_col0 = (n0 >> 1) + bk_c * 16;

    uint4 a0 = load_a(0, a_r), a1 = load_a(0, a_r + 32), a2 = load_a(0, a_r + 64), a3 = load_a(0, a_r + 96);
    uint4 bq = *reinterpret_cast<const uint4 *>(q_exp + static_cast<int64_t>(bk_r) * halfN + q_col0);
    uint32_t bs = sc_exp[static_cast<int64_t>(sb) * N + n0 + ch];

    const int wm = wid >> 2, wn = wid & 3;
    wmma_f32x8 acc[4][2] = {};
    const int lrm = min(4, max(0, (rows - wm * 64 + 15) >> 4));

    for (int64_t k0 = 0; k0 < K; k0 += 64) {
        if (k0) lds_barrier();
        s_a[a_p][a_r ^ a_p] = a0;
        s_a[a_p][(a_r + 32) ^ a_p] = a1;
        s_a[a_p][(a_r + 64) ^ a_p] = a2;
        s_a[a_p][(a_r + 96) ^ a_p] = a3;
        *reinterpret_cast<uint4 *>(s_qb + bk_r * 64 + bk_c * 16) = bq;
        lds_barrier();

        uint4 dec[4];
        if (bs == 0u) {
#pragma unroll
            for (int p = 0; p < 4; ++p) dec[p] = make_uint4(0u, 0u, 0u, 0u);
        } else {
            const Mxfp4Bf16Perm perm(bs);
            const uint8_t *qcol = s_qb + ch_byte;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int kr = (sb * 4 + p) * 8;
                const uint32_t word = (((qcol[(kr + 0) * 64] >> ch_nib) & 0xFu) << 0) |
                                      (((qcol[(kr + 1) * 64] >> ch_nib) & 0xFu) << 4) |
                                      (((qcol[(kr + 2) * 64] >> ch_nib) & 0xFu) << 8) |
                                      (((qcol[(kr + 3) * 64] >> ch_nib) & 0xFu) << 12) |
                                      (((qcol[(kr + 4) * 64] >> ch_nib) & 0xFu) << 16) |
                                      (((qcol[(kr + 5) * 64] >> ch_nib) & 0xFu) << 20) |
                                      (((qcol[(kr + 6) * 64] >> ch_nib) & 0xFu) << 24) |
                                      (((qcol[(kr + 7) * 64] >> ch_nib) & 0xFu) << 28);
                dec[p] = perm.decode_word(word);
            }
        }
        const int64_t nk0 = k0 + 64;
        if (nk0 < K) {
            a0 = load_a(nk0, a_r);
            a1 = load_a(nk0, a_r + 32);
            a2 = load_a(nk0, a_r + 64);
            a3 = load_a(nk0, a_r + 96);
            bq = *reinterpret_cast<const uint4 *>(q_exp + (nk0 + bk_r) * halfN + q_col0);
            bs = sc_exp[((nk0 >> 5) + sb) * N + n0 + ch];
        }
        lds_barrier();
        const int bp0 = sb * 4;
#pragma unroll
        for (int p = 0; p < 4; ++p) s_b[bp0 + p][ch ^ (bp0 + p)] = dec[p];
        lds_barrier();
        if (lrm > 0) {
#pragma unroll
            for (int p = 0; p < 8; p += 2) {
                const uint4 ub0[2] = {s_b[p][(wn * 32 + col) ^ p], s_b[p + 1][(wn * 32 + col) ^ (p + 1)]};
                const uint4 ub1[2] = {s_b[p][(wn * 32 + 16 + col) ^ p], s_b[p + 1][(wn * 32 + 16 + col) ^ (p + 1)]};
                const wmma_bf16x16 wb0 = __builtin_bit_cast(wmma_bf16x16, ub0);
                const wmma_bf16x16 wb1 = __builtin_bit_cast(wmma_bf16x16, ub1);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    if (r < lrm) {
                        const uint4 ua[2] = {s_a[p][(wm * 64 + r * 16 + col) ^ p],
                                             s_a[p + 1][(wm * 64 + r * 16 + col) ^ (p + 1)]};
                        const wmma_bf16x16 wa = __builtin_bit_cast(wmma_bf16x16, ua);
                        acc[r][0] = wmma_bf16(wa, wb0, acc[r][0]);
                        acc[r][1] = wmma_bf16(wa, wb1, acc[r][1]);
                    }
                }
            }
        }
    }
    if constexpr (sizeof(OutT) == 2) {
        lds_barrier();
        uint16_t (*out_lds)[16][24] = reinterpret_cast<uint16_t (*)[16][24]>(s_a);
        uint16_t *ob = static_cast<uint16_t *>(out);
        const int out_r = lane >> 1, out_c = (lane & 1) * 8;
#pragma unroll
        for (int im = 0; im < 4; ++im) {
            if (im >= lrm) break;
            const int rm = wm * 64 + im * 16 + out_r;
            const int32_t ma = (rm < rows) ? slots[tile_s0 + rm] : -1;
#pragma unroll
            for (int jn = 0; jn < 2; ++jn) {
                const int64_t gn = n0 + wn * 32 + jn * 16 + out_c;
#pragma unroll
                for (int v = 0; v < 8; ++v) out_lds[wid][wmma_c_row(v)][col] = f32_to_bf16_bits(acc[im][jn][v]);
                if (ma >= 0) {
                    *reinterpret_cast<uint4 *>(ob + static_cast<int64_t>(ma) * N + gn) =
                        *reinterpret_cast<const uint4 *>(&out_lds[wid][out_r][out_c]);
                }
            }
        }
        return;
    }
#pragma unroll
    for (int im = 0; im < 4; ++im) {
        if (im >= lrm) break;
#pragma unroll
        for (int jn = 0; jn < 2; ++jn) {
            const int64_t gn = n0 + wn * 32 + jn * 16 + col;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int rm = wm * 64 + im * 16 + wmma_c_row(v);
                if (rm >= rows) continue;
                mxfp4_swz_store_val<false, OutT>(out, slots, tile_s0 + rm, N, gn, acc[im][jn][v], 0.0f);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 0-ULP pair-dot2 prefill W2 kernel for ColMajor BF16 MXFP4 MoE (BN=384, BK=32, 16 waves, 52 KiB DB LDS).
// Each wave owns 8 rows of a 128-row expert tile and skips every (2p, 2p+1) pair that is zero in that row
// via wave-uniform ballot masks + v_dot2_f32_bf16 in ascending pair order, matching v_wmma_f32_16x16x16_bf16
// bit-for-bit (0-ULP) and remaining strictly independent of intra-expert slot placement.
// ---------------------------------------------------------------------------
constexpr int kPairDot2LutBaseExp = 119;

__device__ __forceinline__ uint32_t mxfp4_pair_dot2_nib_fast(uint32_t n, uint32_t s) {
    const uint32_t mag = n & 7u;
    const uint32_t sgn = (n & 8u) << 12;
    const uint32_t de_p1 = (0xFA50u >> (mag * 2)) & 3u;
    const uint32_t mant = ((0xA8u >> mag) & 1u) << 6;
    const uint32_t exp = (s + de_p1 - 1u) << 7;
    const uint32_t nz = (mag != 0u && s != 0u) ? 0x7FFFu : 0u;
    return sgn | ((exp | mant) & nz);
}

__device__ __forceinline__ uint32_t mxfp4_pair_dot2_nib_exact(uint32_t n, uint32_t s) {
    if (s == 0u) return (n & 8u) << 12;
    if (s >= 2u && s < 253u) return mxfp4_pair_dot2_nib_fast(n, s);
    const uint32_t mag = n & 7u;
    const uint32_t sgn = (n & 8u) << 12;
    if (mag == 0u) return sgn;
    const float sc = ue8m0_to_f32(static_cast<uint8_t>(s));
    const uint32_t bf = f32_to_bf16_bits(e2m1_decode_f32(mag) * sc);
    return sgn | (bf & 0x7FFFu);
}

__device__ __forceinline__ void mxfp4_fill_pair_lut_lds(uint32_t *__restrict__ s_lut, int tid, int nthreads) {
    for (int i = tid; i < 256; i += nthreads) {
        uint32_t w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = i * 4 + j;
            const uint32_t s = static_cast<uint32_t>(kPairDot2LutBaseExp + (idx >> 8));
            w[j] = mxfp4_pair_dot2_nib_exact(static_cast<uint32_t>(idx & 15), s) |
                   (mxfp4_pair_dot2_nib_exact(static_cast<uint32_t>((idx >> 4) & 15), s) << 16);
        }
        reinterpret_cast<uint4 *>(s_lut)[i] = make_uint4(w[0], w[1], w[2], w[3]);
    }
}

__device__ __forceinline__ bool mxfp4_sc4_in_lut(uint32_t sc4) {
    const uint32_t d = sc4 - (static_cast<uint32_t>(kPairDot2LutBaseExp) * 0x01010101u);
    return (d & 0xFCFCFCFCu) == 0u;
}

__device__ __forceinline__ void mxfp4_unpack_pair12_lut(const uint32_t *__restrict__ s_lut, uint32_t qe, uint32_t qo,
                                                        uint2 sc8, uint32_t qe2, uint32_t qo2, uint32_t sc4,
                                                        uint4 &w0, uint4 &w1, uint4 &w2) {
    constexpr uint32_t bias = static_cast<uint32_t>(kPairDot2LutBaseExp) * 0x01010101u;
    constexpr uint32_t low = 0x0f0f0f0fu;
    const bool fast = mxfp4_sc4_in_lut(sc8.x) && mxfp4_sc4_in_lut(sc8.y) && mxfp4_sc4_in_lut(sc4);
    uint32_t o0[4], o1[4], o2[4];
    auto lookup = [&]() {
        const uint32_t d0 = sc8.x - bias, d1 = sc8.y - bias, d2 = sc4 - bias;
        const uint32_t z0 = (qe & low) | ((qo << 4) & ~low);
        const uint32_t z1 = ((qe >> 4) & low) | (qo & ~low);
        const uint32_t y0 = (qe2 & 0x0F0Fu) | ((qo2 << 4) & 0xF0F0u);
        const uint32_t y1 = ((qe2 >> 4) & 0x0F0Fu) | (qo2 & 0xF0F0u);
        o0[0] = s_lut[((d0 & 3u) << 8) | (z0 & 0xFFu)];
        o0[1] = s_lut[(((d0 >> 8) & 3u) << 8) | (z1 & 0xFFu)];
        o0[2] = s_lut[(((d0 >> 16) & 3u) << 8) | ((z0 >> 8) & 0xFFu)];
        o0[3] = s_lut[(((d0 >> 24) & 3u) << 8) | ((z1 >> 8) & 0xFFu)];
        o1[0] = s_lut[((d1 & 3u) << 8) | ((z0 >> 16) & 0xFFu)];
        o1[1] = s_lut[(((d1 >> 8) & 3u) << 8) | ((z1 >> 16) & 0xFFu)];
        o1[2] = s_lut[(((d1 >> 16) & 3u) << 8) | (z0 >> 24)];
        o1[3] = s_lut[(((d1 >> 24) & 3u) << 8) | (z1 >> 24)];
        o2[0] = s_lut[((d2 & 3u) << 8) | (y0 & 0xFFu)];
        o2[1] = s_lut[(((d2 >> 8) & 3u) << 8) | (y1 & 0xFFu)];
        o2[2] = s_lut[(((d2 >> 16) & 3u) << 8) | ((y0 >> 8) & 0xFFu)];
        o2[3] = s_lut[(((d2 >> 24) & 3u) << 8) | ((y1 >> 8) & 0xFFu)];
    };
    if (__builtin_expect(__all(fast), 1)) {
        lookup();
    } else if (fast) {
        lookup();
    } else {
#pragma unroll 1
        for (int i = 0; i < 4; ++i) {
            const uint32_t s0 = (sc8.x >> (8 * i)) & 0xFFu;
            o0[i] = mxfp4_pair_dot2_nib_exact((qe >> (4 * i)) & 0xFu, s0) |
                    (mxfp4_pair_dot2_nib_exact((qo >> (4 * i)) & 0xFu, s0) << 16);
            const uint32_t s1 = (sc8.y >> (8 * i)) & 0xFFu;
            o1[i] = mxfp4_pair_dot2_nib_exact((qe >> (16 + 4 * i)) & 0xFu, s1) |
                    (mxfp4_pair_dot2_nib_exact((qo >> (16 + 4 * i)) & 0xFu, s1) << 16);
            const uint32_t s2 = (sc4 >> (8 * i)) & 0xFFu;
            o2[i] = mxfp4_pair_dot2_nib_exact((qe2 >> (4 * i)) & 0xFu, s2) |
                    (mxfp4_pair_dot2_nib_exact((qo2 >> (4 * i)) & 0xFu, s2) << 16);
        }
    }
    w0 = make_uint4(o0[0], o0[1], o0[2], o0[3]);
    w1 = make_uint4(o1[0], o1[1], o1[2], o1[3]);
    w2 = make_uint4(o2[0], o2[1], o2[2], o2[3]);
}

__launch_bounds__(512) FAF_CUMODE __global__
void mxfp4_swz_col_128x384_pair_dot2_kernel(const uint16_t *__restrict__ h, const uint8_t *__restrict__ w_q,
                                            const uint8_t *__restrict__ w_sc, int64_t E,
                                            const int32_t *__restrict__ ws, int64_t M, int64_t A, int64_t N,
                                            int64_t K, int64_t h_ld, uint16_t *__restrict__ out) {
    const int64_t S = M * A, wt = static_cast<int64_t>(blockIdx.y);
    int32_t n_tiles = 0, eid = 0, tile_s0 = 0, rows = 0;
    read_grouped_tile<128>(ws, S, E, wt, n_tiles, eid, tile_s0, rows);
    if (wt >= n_tiles || eid < 0 || eid >= E || rows <= 0) return;
    const int64_t n0 = static_cast<int64_t>(blockIdx.x) * 384;
    if (n0 >= N) return;
    const int32_t *slots = ws + 4 + (E + 2);

    // 48 KiB conflict-free planar double-buffered weights + 4 KiB 4-exp bf16x2 LUT = 52 KiB LDS.
    __shared__ __align__(16) uint4 s_w[2][3][16][32];
    __shared__ __align__(16) uint32_t s_lut[1024];

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    mxfp4_fill_pair_lut_lds(s_lut, tid, 512);
    lds_barrier();

    const int64_t halfN = N >> 1, B = K >> 5;
    const uint8_t *q_exp = w_q + static_cast<int64_t>(eid) * K * halfN;
    const uint8_t *sc_exp = w_sc + static_cast<int64_t>(eid) * B * N;

    const int64_t gn_p0 = n0 + lane * 4;
    const int64_t q_row_off = (wid * 2) * halfN;

    const int r_base = wid * 8;
    const int half_row = lane >> 4;
    const int pair_lane = lane & 15;
    int64_t h_off[4];
    bool r_live[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int r = r_base + q * 2 + half_row;
        r_live[q] = (r < rows);
        h_off[q] = r_live[q] ? (static_cast<int64_t>(tile_s0 + r) * h_ld + pair_lane * 2) : 0;
    }

    auto load_w = [&](int64_t k0, uint32_t &qe, uint32_t &qo, uint2 &sc8, uint32_t &qe2, uint32_t &qo2,
                      uint32_t &sc4) {
        const int64_t row_e = k0 * halfN + q_row_off;
        const int64_t row_o = row_e + halfN;
        const int64_t srow = (k0 >> 5) * N;
        const uint32_t pe0 = *reinterpret_cast<const uint16_t *>(q_exp + row_e + ((gn_p0 + 0) >> 1));
        const uint32_t pe1 = *reinterpret_cast<const uint16_t *>(q_exp + row_e + ((gn_p0 + 128) >> 1));
        const uint32_t pe2 = *reinterpret_cast<const uint16_t *>(q_exp + row_e + ((gn_p0 + 256) >> 1));
        const uint32_t po0 = *reinterpret_cast<const uint16_t *>(q_exp + row_o + ((gn_p0 + 0) >> 1));
        const uint32_t po1 = *reinterpret_cast<const uint16_t *>(q_exp + row_o + ((gn_p0 + 128) >> 1));
        const uint32_t po2 = *reinterpret_cast<const uint16_t *>(q_exp + row_o + ((gn_p0 + 256) >> 1));
        qe = pe0 | (pe1 << 16);
        qo = po0 | (po1 << 16);
        qe2 = pe2;
        qo2 = po2;
        sc8.x = *reinterpret_cast<const uint32_t *>(sc_exp + srow + gn_p0 + 0);
        sc8.y = *reinterpret_cast<const uint32_t *>(sc_exp + srow + gn_p0 + 128);
        sc4 = *reinterpret_cast<const uint32_t *>(sc_exp + srow + gn_p0 + 256);
    };
    auto store_w = [&](int b, uint32_t qe, uint32_t qo, uint2 sc8, uint32_t qe2, uint32_t qo2, uint32_t sc4) {
        uint4 w0, w1, w2;
        mxfp4_unpack_pair12_lut(s_lut, qe, qo, sc8, qe2, qo2, sc4, w0, w1, w2);
        s_w[b][0][wid][lane] = w0;
        s_w[b][1][wid][lane] = w1;
        s_w[b][2][wid][lane] = w2;
    };
    auto load_h = [&](int64_t k0, uint32_t (&hv)[4]) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            hv[q] = r_live[q] ? *reinterpret_cast<const uint32_t *>(h + h_off[q] + k0) : 0u;
        }
    };

    float acc[8][12] = {};
    uint32_t qe = 0, qo = 0, qe2 = 0, qo2 = 0, sc4 = 0, hv[4];
    uint2 sc8 = make_uint2(0, 0);
    load_w(0, qe, qo, sc8, qe2, qo2, sc4);
    load_h(0, hv);
    store_w(0, qe, qo, sc8, qe2, qo2, sc4);
    if (32 < K) load_w(32, qe, qo, sc8, qe2, qo2, sc4);
    lds_barrier();

    int buf = 0;
    const int n_steps = static_cast<int>(K >> 5);
    for (int st = 0; st < n_steps; ++st) {
        const int64_t nk0 = static_cast<int64_t>(st + 1) * 32;
        uint32_t hv_next[4];
        if (nk0 < K) load_h(nk0, hv_next);

        if (r_base < rows) {
            uint32_t m[4], any_p = 0u;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                m[q] = static_cast<uint32_t>(__ballot((hv[q] & 0x7fff7fffu) != 0u));
                any_p |= m[q];
            }
            any_p = (any_p | (any_p >> 16)) & 0xffffu;
            while (any_p != 0u) {
                const int p = __ffs(any_p) - 1;
                any_p &= any_p - 1u;
                const uint4 a0 = s_w[buf][0][p][lane];
                const uint4 a1 = s_w[buf][1][p][lane];
                const uint4 a2 = s_w[buf][2][p][lane];
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int sl = p + (r & 1) * 16;
                    if (!((m[r >> 1] >> sl) & 1u)) continue;
                    const uint32_t xv = __builtin_amdgcn_readlane(hv[r >> 1], sl);
                    acc[r][0] = dot2(xv, a0.x, acc[r][0]);
                    acc[r][1] = dot2(xv, a0.y, acc[r][1]);
                    acc[r][2] = dot2(xv, a0.z, acc[r][2]);
                    acc[r][3] = dot2(xv, a0.w, acc[r][3]);
                    acc[r][4] = dot2(xv, a1.x, acc[r][4]);
                    acc[r][5] = dot2(xv, a1.y, acc[r][5]);
                    acc[r][6] = dot2(xv, a1.z, acc[r][6]);
                    acc[r][7] = dot2(xv, a1.w, acc[r][7]);
                    acc[r][8] = dot2(xv, a2.x, acc[r][8]);
                    acc[r][9] = dot2(xv, a2.y, acc[r][9]);
                    acc[r][10] = dot2(xv, a2.z, acc[r][10]);
                    acc[r][11] = dot2(xv, a2.w, acc[r][11]);
                }
            }
        }
        if (nk0 < K) {
            store_w(buf ^ 1, qe, qo, sc8, qe2, qo2, sc4);
            if (nk0 + 32 < K) load_w(nk0 + 32, qe, qo, sc8, qe2, qo2, sc4);
#pragma unroll
            for (int q = 0; q < 4; ++q) hv[q] = hv_next[q];
        }
        buf ^= 1;
        if (nk0 < K) lds_barrier();
    }

#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int gr = r_base + r;
        if (gr >= rows) break;
        const int64_t row_off = static_cast<int64_t>(slots[tile_s0 + gr]) * N;
        uint2 p0, p1, p2;
        p0.x = static_cast<uint32_t>(f32_to_bf16_bits(acc[r][0])) |
               (static_cast<uint32_t>(f32_to_bf16_bits(acc[r][1])) << 16);
        p0.y = static_cast<uint32_t>(f32_to_bf16_bits(acc[r][2])) |
               (static_cast<uint32_t>(f32_to_bf16_bits(acc[r][3])) << 16);
        p1.x = static_cast<uint32_t>(f32_to_bf16_bits(acc[r][4])) |
               (static_cast<uint32_t>(f32_to_bf16_bits(acc[r][5])) << 16);
        p1.y = static_cast<uint32_t>(f32_to_bf16_bits(acc[r][6])) |
               (static_cast<uint32_t>(f32_to_bf16_bits(acc[r][7])) << 16);
        p2.x = static_cast<uint32_t>(f32_to_bf16_bits(acc[r][8])) |
               (static_cast<uint32_t>(f32_to_bf16_bits(acc[r][9])) << 16);
        p2.y = static_cast<uint32_t>(f32_to_bf16_bits(acc[r][10])) |
               (static_cast<uint32_t>(f32_to_bf16_bits(acc[r][11])) << 16);
        *reinterpret_cast<uint2 *>(out + row_off + gn_p0 + 0) = p0;
        *reinterpret_cast<uint2 *>(out + row_off + gn_p0 + 128) = p1;
        *reinterpret_cast<uint2 *>(out + row_off + gn_p0 + 256) = p2;
    }
}

}  // namespace

void repack_mxfp4_to_col_major(const uint8_t *q_in, const uint8_t *sc_in, uint8_t *q_out, uint8_t *sc_out,
                               int64_t E, int64_t K_out, int64_t I, hipStream_t stream) {
    FAF_CHECK(q_in != nullptr && sc_in != nullptr && q_out != nullptr && sc_out != nullptr,
              "repack_mxfp4_to_col_major: null pointer");
    FAF_CHECK(q_in != q_out && sc_in != sc_out, "repack_mxfp4_to_col_major: input and output must not alias");
    FAF_CHECK(E >= 1 && K_out >= 2 && (K_out & 1) == 0 && I >= 32 && (I % 32) == 0,
              "repack_mxfp4_to_col_major: invalid shape");
    const dim3 block(32, 8);
    {
        const int64_t P = I >> 1;
        const int64_t halfK = K_out >> 1;
        const dim3 grid(static_cast<unsigned>((P + 31) / 32), static_cast<unsigned>((halfK + 31) / 32),
                        static_cast<unsigned>(E));
        hipLaunchKernelGGL(mxfp4_repack_col_q_kernel, grid, block, 0, stream, q_in, q_out, E, K_out, I);
    }
    {
        const int64_t B = I >> 5;
        const dim3 grid(static_cast<unsigned>((B + 31) / 32), static_cast<unsigned>((K_out + 31) / 32),
                        static_cast<unsigned>(E));
        hipLaunchKernelGGL(mxfp4_transpose_bytes_3d_kernel, grid, block, 0, stream, sc_in, sc_out, E, K_out, B);
    }
    FAF_HIP_CHECK(hipGetLastError(), "repack_mxfp4_to_col_major launch");
}

void linear_mxfp4_experts_gather_clamped_relu2(const void *x, const Mxfp4DeviceView &w1, int64_t E,
                                               const int32_t *ids, int64_t M, int64_t A, void *h,
                                               float clamp_scale, Act act, hipStream_t stream) {
    if (M <= 0 || A <= 0) return;
    FAF_CHECK(E >= 1 && w1.G == 32 && w1.K % 32 == 0 && w1.N % E == 0 && w1.layout == WeightLayout::RowMajor,
                "linear_mxfp4_experts_gather_clamped_relu2: invalid w1 shape");
    const int64_t I = w1.N / E;
    const int64_t K = w1.K;
    if (K % 256 == 0) {
        const dim3 grid(static_cast<unsigned>((I + 15) / 16), static_cast<unsigned>(M * A));
        const dim3 block(kDedupThreads);
        if (act == Act::BF16) {
            hipLaunchKernelGGL(mxfp4_gather_clamped_relu2_8lane_kernel<uint16_t>, grid, block, 0, stream,
                               static_cast<const uint16_t *>(x), w1.q, w1.scale, E, ids, M, A, I, K,
                               static_cast<uint16_t *>(h), clamp_scale);
        } else {
            hipLaunchKernelGGL(mxfp4_gather_clamped_relu2_8lane_kernel<float>, grid, block, 0, stream,
                               static_cast<const float *>(x), w1.q, w1.scale, E, ids, M, A, I, K,
                               static_cast<float *>(h), clamp_scale);
        }
    } else {
        const dim3 grid(static_cast<unsigned>((I + kDecodeWaves - 1) / kDecodeWaves), static_cast<unsigned>(M * A));
        const dim3 block(kDecodeThreads);
        if (act == Act::BF16) {
            hipLaunchKernelGGL(mxfp4_gather_clamped_relu2_kernel<uint16_t>, grid, block, 0, stream,
                               static_cast<const uint16_t *>(x), w1.q, w1.scale, E, ids, M, A, I, K,
                               static_cast<uint16_t *>(h), clamp_scale);
        } else {
            hipLaunchKernelGGL(mxfp4_gather_clamped_relu2_kernel<float>, grid, block, 0, stream,
                               static_cast<const float *>(x), w1.q, w1.scale, E, ids, M, A, I, K,
                               static_cast<float *>(h), clamp_scale);
        }
    }
    FAF_HIP_CHECK(hipGetLastError(), "moe_mxfp4 launch");
}

void linear_mxfp4_experts_gather_clamped_relu2_dedup(const void *x, const Mxfp4DeviceView &w1, int64_t E,
                                                     const void *ws, size_t ws_bytes, int64_t M, int64_t A, void *h,
                                                     float clamp_scale, Act act, hipStream_t stream) {
    if (M <= 0 || A <= 0) return;
    FAF_CHECK(E >= 1 && w1.G == 32 && w1.K % 256 == 0 && w1.N % E == 0 && w1.layout == WeightLayout::RowMajor,
                "linear_mxfp4_experts_gather_clamped_relu2_dedup: invalid w1 shape");
    FAF_CHECK(ws != nullptr && ws_bytes >= moe_dedup_small_bytes(M, A),
                "linear_mxfp4_experts_gather_clamped_relu2_dedup: invalid workspace");
    const int64_t I = w1.N / E;
    const int64_t K = w1.K;
    const dim3 grid(static_cast<unsigned>((I + 15) / 16), static_cast<unsigned>(M * A));
    const dim3 block(kDedupThreads);
    if (act == Act::BF16) {
        if (K == 768) {
            hipLaunchKernelGGL(mxfp4_gather_clamped_relu2_dedup_k768_nt_kernel, grid, block, 0, stream,
                               static_cast<const uint16_t *>(x), w1.q, w1.scale, E, static_cast<const int32_t *>(ws),
                               M, A, I, static_cast<uint16_t *>(h), clamp_scale);
        } else if (M <= 2) {
            hipLaunchKernelGGL((mxfp4_gather_clamped_relu2_dedup_kernel<uint16_t, 2, 768>), grid, block, 0, stream,
                               static_cast<const uint16_t *>(x), w1.q, w1.scale, E, static_cast<const int32_t *>(ws),
                               M, A, I, K, static_cast<uint16_t *>(h), clamp_scale);
        } else {
            hipLaunchKernelGGL((mxfp4_gather_clamped_relu2_dedup_kernel<uint16_t, 4, 768>), grid, block, 0, stream,
                               static_cast<const uint16_t *>(x), w1.q, w1.scale, E, static_cast<const int32_t *>(ws),
                               M, A, I, K, static_cast<uint16_t *>(h), clamp_scale);
        }
    } else {
        if (M <= 2) {
            hipLaunchKernelGGL((mxfp4_gather_clamped_relu2_dedup_kernel<float, 2, 768>), grid, block, 0, stream,
                               static_cast<const float *>(x), w1.q, w1.scale, E, static_cast<const int32_t *>(ws), M,
                               A, I, K, static_cast<float *>(h), clamp_scale);
        } else {
            hipLaunchKernelGGL((mxfp4_gather_clamped_relu2_dedup_kernel<float, 4, 768>), grid, block, 0, stream,
                               static_cast<const float *>(x), w1.q, w1.scale, E, static_cast<const int32_t *>(ws), M,
                               A, I, K, static_cast<float *>(h), clamp_scale);
        }
    }
    FAF_HIP_CHECK(hipGetLastError(), "moe_mxfp4 dedup gather launch");
}

void linear_mxfp4_experts_combine(const void *h, const Mxfp4DeviceView &w2, int64_t E, const int32_t *ids,
                                  const float *coef, int64_t M, int64_t A, void *y, Act act, hipStream_t stream,
                                  float *partial, const float *norm_w, float norm_eps) {
    if (M <= 0 || A <= 0) return;
    FAF_CHECK(E >= 1 && w2.G == 32 && w2.K % 32 == 0 && w2.N % E == 0,
                "linear_mxfp4_experts_combine: invalid w2 shape");
    const int64_t K_out = w2.N / E;
    const int64_t I = w2.K;
    if (partial != nullptr) {
        if (act == Act::BF16) {
            if (w2.layout == WeightLayout::ColMajor) {
                FAF_CHECK(I == 4096 && (K_out & 1) == 0,
                          "linear_mxfp4_experts_combine: ColMajor requires I=4096 and even K_out");
                const dim3 cgrid(static_cast<unsigned>((K_out + kColBlockN - 1) / kColBlockN),
                                 static_cast<unsigned>(M * A));
                hipLaunchKernelGGL(mxfp4_combine_partial_col_i4096_kernel, cgrid, dim3(kColThreads), 0, stream,
                                   static_cast<const uint16_t *>(h), w2.q, w2.scale, E, ids, M, A, K_out, partial);
            } else {
                const dim3 grid(static_cast<unsigned>((K_out + 3) / 4), static_cast<unsigned>(M * A));
                if (I == 4096) {
                    hipLaunchKernelGGL(mxfp4_combine_partial_i4096_nt_kernel, grid, dim3(kDedupThreads), 0, stream,
                                       static_cast<const uint16_t *>(h), w2.q, w2.scale, E, ids, M, A, K_out,
                                       partial);
                } else {
                    hipLaunchKernelGGL(mxfp4_combine_partial_nolds_kernel<uint16_t>, grid, dim3(kDedupThreads), 0,
                                       stream, static_cast<const uint16_t *>(h), w2.q, w2.scale, E, ids, M, A, K_out,
                                       I, partial);
                }
            }
            launch_mxfp4_combine_reduce_t<uint16_t>(partial, ids, coef, E, M, A, K_out, static_cast<uint16_t *>(y),
                                                    norm_w, norm_eps, stream);
        } else {
            FAF_CHECK(w2.layout == WeightLayout::RowMajor, "linear_mxfp4_experts_combine: ColMajor requires BF16");
            const dim3 grid(static_cast<unsigned>((K_out + 3) / 4), static_cast<unsigned>(M * A));
            hipLaunchKernelGGL(mxfp4_combine_partial_nolds_kernel<float>, grid, dim3(kDedupThreads), 0, stream,
                               static_cast<const float *>(h), w2.q, w2.scale, E, ids, M, A, K_out, I, partial);
            launch_mxfp4_combine_reduce_t<float>(partial, ids, coef, E, M, A, K_out, static_cast<float *>(y), norm_w,
                                                 norm_eps, stream);
        }
    } else {
        FAF_CHECK(w2.layout == WeightLayout::RowMajor, "linear_mxfp4_experts_combine: ColMajor requires partial");
        const dim3 grid(static_cast<unsigned>((K_out + kDecodeWaves - 1) / kDecodeWaves), static_cast<unsigned>(M));
        if (act == Act::BF16) {
            hipLaunchKernelGGL(mxfp4_combine_kernel<uint16_t>, grid, dim3(kDecodeThreads), 0, stream,
                               static_cast<const uint16_t *>(h), w2.q, w2.scale, E, ids, coef, M, A, K_out, I,
                               static_cast<uint16_t *>(y));
        } else {
            hipLaunchKernelGGL(mxfp4_combine_kernel<float>, grid, dim3(kDecodeThreads), 0, stream,
                               static_cast<const float *>(h), w2.q, w2.scale, E, ids, coef, M, A, K_out, I,
                               static_cast<float *>(y));
        }
    }
    FAF_HIP_CHECK(hipGetLastError(), "moe_mxfp4 launch");
}

void linear_mxfp4_experts_combine_dedup(const void *h, const Mxfp4DeviceView &w2, int64_t E, const int32_t *ids,
                                        const float *coef, const void *ws, size_t ws_bytes, float *partial, int64_t M,
                                        int64_t A, void *y, Act act, hipStream_t stream, const float *norm_w,
                                        float norm_eps) {
    if (M <= 0 || A <= 0) return;
    FAF_CHECK(E >= 1 && w2.G == 32 && w2.K % 32 == 0 && w2.N % E == 0,
                "linear_mxfp4_experts_combine_dedup: invalid w2 shape");
    FAF_CHECK(ws != nullptr && ws_bytes >= moe_dedup_small_bytes(M, A) && partial != nullptr,
                "linear_mxfp4_experts_combine_dedup: invalid workspace/partial");
    const int64_t K_out = w2.N / E;
    const int64_t I = w2.K;
    const dim3 grid(static_cast<unsigned>((K_out + 3) / 4), static_cast<unsigned>(M * A));
    if (act == Act::BF16) {
        if (w2.layout == WeightLayout::ColMajor) {
            FAF_CHECK(I == 4096 && (K_out & 1) == 0,
                      "linear_mxfp4_experts_combine_dedup: ColMajor requires I=4096 and even K_out");
            const dim3 cgrid(static_cast<unsigned>((K_out + kColBlockN - 1) / kColBlockN),
                             static_cast<unsigned>(M * A));
            hipLaunchKernelGGL((mxfp4_combine_partial_dedup_col_i4096_kernel<kColSlotBatch>), cgrid,
                               dim3(kColThreads), 0, stream, static_cast<const uint16_t *>(h), w2.q, w2.scale, E,
                               static_cast<const int32_t *>(ws), M, A, K_out, partial);
        } else if (I == 4096) {
            hipLaunchKernelGGL(mxfp4_combine_partial_dedup_i4096_nt_kernel, grid, dim3(kDedupThreads), 0, stream,
                               static_cast<const uint16_t *>(h), w2.q, w2.scale, E,
                               static_cast<const int32_t *>(ws), M, A, K_out, partial);
        } else {
            hipLaunchKernelGGL((mxfp4_combine_partial_dedup_nolds_kernel<uint16_t, 2>), grid, dim3(kDedupThreads), 0,
                               stream, static_cast<const uint16_t *>(h), w2.q, w2.scale, E,
                               static_cast<const int32_t *>(ws), M, A, K_out, I, partial);
        }
        launch_mxfp4_combine_reduce_t<uint16_t>(partial, ids, coef, E, M, A, K_out, static_cast<uint16_t *>(y), norm_w,
                                                norm_eps, stream);
    } else {
        FAF_CHECK(w2.layout == WeightLayout::RowMajor, "linear_mxfp4_experts_combine_dedup: ColMajor requires BF16");
        hipLaunchKernelGGL((mxfp4_combine_partial_dedup_nolds_kernel<float, 2>), grid, dim3(kDedupThreads), 0,
                           stream, static_cast<const float *>(h), w2.q, w2.scale, E,
                           static_cast<const int32_t *>(ws), M, A, K_out, I, partial);
        launch_mxfp4_combine_reduce_t<float>(partial, ids, coef, E, M, A, K_out, static_cast<float *>(y), norm_w,
                                             norm_eps, stream);
    }
    FAF_HIP_CHECK(hipGetLastError(), "moe_mxfp4 dedup combine launch");
}

void linear_mxfp4_experts_gather_clamped_relu2_grouped(const void *x, const Mxfp4DeviceView &w1, int64_t E,
                                                       const void *ws, size_t ws_bytes, int64_t M, int64_t A,
                                                       void *h, float clamp_scale, Act act, hipStream_t stream,
                                                       void *x_grouped, int64_t h_ld) {
    if (M <= 0 || A <= 0) return;
    FAF_CHECK(E >= 1 && w1.G == 32 && w1.K % 64 == 0 && w1.N % E == 0 && w1.layout == WeightLayout::RowMajor,
                "linear_mxfp4_experts_gather_clamped_relu2_grouped: invalid w1 shape");
    FAF_CHECK(ws != nullptr && ws_bytes >= moe_route_workspace_bytes(M, A, E),
                "linear_mxfp4_experts_gather_clamped_relu2_grouped: invalid workspace");
    const int64_t I = w1.N / E;
    const int64_t K = w1.K;
    const int64_t S = M * A;
    const int64_t o_ld = (h_ld > 0) ? h_ld : I;
    FAF_CHECK(o_ld >= I && (o_ld == I || (act == Act::BF16 && x_grouped != nullptr && (o_ld % 8) == 0)),
              "linear_mxfp4_experts_gather_clamped_relu2_grouped: invalid h_ld=", o_ld);
    const void *x_in = x;
    const bool use_linear_x = (x_grouped != nullptr);
    if (use_linear_x) {
        const int64_t vec_w = (act == Act::BF16) ? 8 : 4;
        const int64_t total_vecs = S * (K / vec_w);
        const unsigned pgrid = static_cast<unsigned>(std::min<int64_t>((total_vecs + 255) / 256, 4096));
        if (act == Act::BF16) {
            hipLaunchKernelGGL(mxfp4_pregather_x_kernel<uint16_t>, dim3(pgrid), dim3(256), 0, stream,
                               static_cast<const uint16_t *>(x), static_cast<const int32_t *>(ws), E, A, K,
                               static_cast<uint16_t *>(x_grouped));
        } else {
            hipLaunchKernelGGL(mxfp4_pregather_x_kernel<float>, dim3(pgrid), dim3(256), 0, stream,
                               static_cast<const float *>(x), static_cast<const int32_t *>(ws), E, A, K,
                               static_cast<float *>(x_grouped));
        }
        x_in = x_grouped;
    }
    if (act == Act::BF16 && use_linear_x && (K % 64) == 0) {
        if (S / E >= 64) {
            const int64_t max_xtiles = (S < (S / kMoeWmmaWideRows + E + 2)) ? S : (S / kMoeWmmaWideRows + E + 2);
            const dim3 grid(static_cast<unsigned>((I + 127) / 128), static_cast<unsigned>(max_xtiles));
            hipLaunchKernelGGL((mxfp4_swz_128x128_bk64_kernel<true, float, true>), grid, dim3(256), 0, stream,
                               static_cast<const uint16_t *>(x_in), w1.q, w1.scale, E,
                               static_cast<const int32_t *>(ws), M, A, I, K, K, o_ld, h, clamp_scale);
        } else {
            const int64_t max_wtiles = (S < (S / kMoeWmmaTileRows + E + 2)) ? S : (S / kMoeWmmaTileRows + E + 2);
            const dim3 grid(static_cast<unsigned>((I + 63) / 64), static_cast<unsigned>(max_wtiles));
            hipLaunchKernelGGL((mxfp4_swz_64x64_2x2_kernel<true, float>), grid, dim3(128), 0, stream,
                               static_cast<const uint16_t *>(x_in), w1.q, w1.scale, E,
                               static_cast<const int32_t *>(ws), M, A, I, K, K, o_ld, h, clamp_scale);
        }
        FAF_HIP_CHECK(hipGetLastError(), "moe_mxfp4 grouped gather launch");
        return;
    }
    if (S / E >= 32) {
        const int64_t max_xtiles = (S < (S / kMoeWmmaWideRows + E + 2)) ? S : (S / kMoeWmmaWideRows + E + 2);
        const dim3 grid(static_cast<unsigned>((I + kWmBN - 1) / kWmBN), static_cast<unsigned>(max_xtiles));
        const dim3 block(256);
        if (act == Act::BF16) {
            if (use_linear_x) {
                hipLaunchKernelGGL((mxfp4_wmma_grouped_kernel<uint16_t, true, 128, true>), grid, block, 0, stream,
                                   static_cast<const uint16_t *>(x_in), w1.q, w1.scale, E,
                                   static_cast<const int32_t *>(ws), M, A, I, K, h, clamp_scale);
            } else {
                hipLaunchKernelGGL((mxfp4_wmma_grouped_kernel<uint16_t, true, 128, false>), grid, block, 0, stream,
                                   static_cast<const uint16_t *>(x_in), w1.q, w1.scale, E,
                                   static_cast<const int32_t *>(ws), M, A, I, K, h, clamp_scale);
            }
        } else {
            if (use_linear_x) {
                hipLaunchKernelGGL((mxfp4_wmma_grouped_kernel<float, true, 128, true>), grid, block, 0, stream,
                                   static_cast<const float *>(x_in), w1.q, w1.scale, E,
                                   static_cast<const int32_t *>(ws), M, A, I, K, h, clamp_scale);
            } else {
                hipLaunchKernelGGL((mxfp4_wmma_grouped_kernel<float, true, 128, false>), grid, block, 0, stream,
                                   static_cast<const float *>(x_in), w1.q, w1.scale, E,
                                   static_cast<const int32_t *>(ws), M, A, I, K, h, clamp_scale);
            }
        }
    } else {
        const int64_t max_wtiles = (S < (S / kMoeWmmaTileRows + E + 2)) ? S : (S / kMoeWmmaTileRows + E + 2);
        const dim3 grid(static_cast<unsigned>((I + kWmBN - 1) / kWmBN), static_cast<unsigned>(max_wtiles));
        const dim3 block(128);
        if (act == Act::BF16) {
            if (use_linear_x) {
                hipLaunchKernelGGL((mxfp4_wmma_grouped_kernel<uint16_t, true, 64, true>), grid, block, 0, stream,
                                   static_cast<const uint16_t *>(x_in), w1.q, w1.scale, E,
                                   static_cast<const int32_t *>(ws), M, A, I, K, h, clamp_scale);
            } else {
                hipLaunchKernelGGL((mxfp4_wmma_grouped_kernel<uint16_t, true, 64, false>), grid, block, 0, stream,
                                   static_cast<const uint16_t *>(x_in), w1.q, w1.scale, E,
                                   static_cast<const int32_t *>(ws), M, A, I, K, h, clamp_scale);
            }
        } else {
            if (use_linear_x) {
                hipLaunchKernelGGL((mxfp4_wmma_grouped_kernel<float, true, 64, true>), grid, block, 0, stream,
                                   static_cast<const float *>(x_in), w1.q, w1.scale, E,
                                   static_cast<const int32_t *>(ws), M, A, I, K, h, clamp_scale);
            } else {
                hipLaunchKernelGGL((mxfp4_wmma_grouped_kernel<float, true, 64, false>), grid, block, 0, stream,
                                   static_cast<const float *>(x_in), w1.q, w1.scale, E,
                                   static_cast<const int32_t *>(ws), M, A, I, K, h, clamp_scale);
            }
        }
    }
    FAF_HIP_CHECK(hipGetLastError(), "moe_mxfp4 grouped gather launch");
}

void linear_mxfp4_experts_combine_grouped(const void *h, const Mxfp4DeviceView &w2, int64_t E, const int32_t *ids,
                                          const float *coef, const void *ws, size_t ws_bytes, float *partial,
                                          int64_t M, int64_t A, void *y, Act act, hipStream_t stream,
                                          const float *norm_w, float norm_eps, int64_t h_ld, bool bf16_partial,
                                          uint16_t *y_packed_f16) {
    if (M <= 0 || A <= 0) return;
    FAF_CHECK(E >= 1 && w2.G == 32 && w2.K % 64 == 0 && w2.N % E == 0,
                "linear_mxfp4_experts_combine_grouped: invalid w2 shape");
    FAF_CHECK(ws != nullptr && ws_bytes >= moe_route_workspace_bytes(M, A, E) && partial != nullptr,
                "linear_mxfp4_experts_combine_grouped: invalid workspace/partial");
    const int64_t K_out = w2.N / E;
    const int64_t I = w2.K;
    const int64_t S = M * A;
    const int64_t x_ld = (h_ld > 0) ? h_ld : I;
    FAF_CHECK(x_ld >= I && (x_ld == I || (act == Act::BF16 && (I % 64) == 0 && (x_ld % 8) == 0)),
              "linear_mxfp4_experts_combine_grouped: invalid h_ld=", x_ld);
    if (w2.layout == WeightLayout::ColMajor) {
        FAF_CHECK(act == Act::BF16 && (I % 64) == 0 && (K_out & 1) == 0,
                  "linear_mxfp4_experts_combine_grouped: ColMajor requires BF16, I % 64 == 0, even K_out");
        const int64_t max_xtiles = (S < (S / kMoeWmmaWideRows + E + 2)) ? S : (S / kMoeWmmaWideRows + E + 2);
        const bool use_bf16_p = bf16_partial && (K_out % 8) == 0;
        static const bool pair_dot2_enabled = []() {
            const char *e = std::getenv("FAF_M5_W2_PAIR_DOT2");
            return e == nullptr || std::atoi(e) != 0;
        }();
        const bool use_pair_dot2 = pair_dot2_enabled && (M >= 2048) && (S / E >= 32) && (K_out % 384) == 0 &&
                                   (I % 32) == 0 && (x_ld % 2) == 0;
        const bool use_u4_128 = (S / E >= 128) && (K_out % 128) == 0 && (x_ld % 8) == 0;
        if (use_bf16_p) {
            uint16_t *p16 = reinterpret_cast<uint16_t *>(partial);
            if (use_pair_dot2) {
                const dim3 grid(static_cast<unsigned>(K_out / 384), static_cast<unsigned>(max_xtiles));
                hipLaunchKernelGGL(mxfp4_swz_col_128x384_pair_dot2_kernel, grid, dim3(512), 0, stream,
                                   static_cast<const uint16_t *>(h), w2.q, w2.scale, E, static_cast<const int32_t *>(ws),
                                   M, A, K_out, I, x_ld, p16);
            } else if (use_u4_128) {
                const dim3 grid(static_cast<unsigned>(K_out / 128), static_cast<unsigned>(max_xtiles));
                hipLaunchKernelGGL((mxfp4_swz_col_128x128_u4_kernel<uint16_t>), grid, dim3(256), 0, stream,
                                   static_cast<const uint16_t *>(h), w2.q, w2.scale, E, static_cast<const int32_t *>(ws),
                                   M, A, K_out, I, x_ld, p16);
            } else if (S / E >= 128) {
                const dim3 grid(static_cast<unsigned>((K_out + 127) / 128), static_cast<unsigned>(max_xtiles));
                hipLaunchKernelGGL((mxfp4_swz_col_128xBN_bk64_kernel<128, uint16_t>), grid, dim3(256), 0, stream,
                                   static_cast<const uint16_t *>(h), w2.q, w2.scale, E, static_cast<const int32_t *>(ws),
                                   M, A, K_out, I, x_ld, p16);
            } else {
                const dim3 grid(static_cast<unsigned>((K_out + 63) / 64), static_cast<unsigned>(max_xtiles));
                hipLaunchKernelGGL((mxfp4_swz_col_128xBN_bk64_kernel<64, uint16_t>), grid, dim3(256), 0, stream,
                                   static_cast<const uint16_t *>(h), w2.q, w2.scale, E, static_cast<const int32_t *>(ws),
                                   M, A, K_out, I, x_ld, p16);
            }
            launch_mxfp4_combine_reduce_t<uint16_t, uint16_t>(p16, ids, coef, E, M, A, K_out,
                                                              static_cast<uint16_t *>(y), norm_w, norm_eps, stream,
                                                              y_packed_f16);
        } else {
            if (use_u4_128) {
                const dim3 grid(static_cast<unsigned>(K_out / 128), static_cast<unsigned>(max_xtiles));
                hipLaunchKernelGGL((mxfp4_swz_col_128x128_u4_kernel<float>), grid, dim3(256), 0, stream,
                                   static_cast<const uint16_t *>(h), w2.q, w2.scale, E, static_cast<const int32_t *>(ws),
                                   M, A, K_out, I, x_ld, partial);
            } else if (S / E >= 128) {
                const dim3 grid(static_cast<unsigned>((K_out + 127) / 128), static_cast<unsigned>(max_xtiles));
                hipLaunchKernelGGL((mxfp4_swz_col_128xBN_bk64_kernel<128, float>), grid, dim3(256), 0, stream,
                                   static_cast<const uint16_t *>(h), w2.q, w2.scale, E, static_cast<const int32_t *>(ws),
                                   M, A, K_out, I, x_ld, partial);
            } else {
                const dim3 grid(static_cast<unsigned>((K_out + 63) / 64), static_cast<unsigned>(max_xtiles));
                hipLaunchKernelGGL((mxfp4_swz_col_128xBN_bk64_kernel<64, float>), grid, dim3(256), 0, stream,
                                   static_cast<const uint16_t *>(h), w2.q, w2.scale, E, static_cast<const int32_t *>(ws),
                                   M, A, K_out, I, x_ld, partial);
            }
            launch_mxfp4_combine_reduce_t<uint16_t>(partial, ids, coef, E, M, A, K_out, static_cast<uint16_t *>(y),
                                                    norm_w, norm_eps, stream, y_packed_f16);
        }
        FAF_HIP_CHECK(hipGetLastError(), "moe_mxfp4 grouped combine col launch");
        return;
    }
    if (act == Act::BF16 && (I % 64) == 0) {
        if (S / E >= 128) {
            const int64_t max_xtiles = (S < (S / kMoeWmmaWideRows + E + 2)) ? S : (S / kMoeWmmaWideRows + E + 2);
            const dim3 grid(static_cast<unsigned>((K_out + 127) / 128), static_cast<unsigned>(max_xtiles));
            hipLaunchKernelGGL((mxfp4_swz_128x128_bk64_kernel<false, float, false>), grid, dim3(256), 0, stream,
                               static_cast<const uint16_t *>(h), w2.q, w2.scale, E, static_cast<const int32_t *>(ws),
                               M, A, K_out, I, x_ld, K_out, partial, 0.0f);
        } else if (S / E >= 32 && S / E < 64) {
            const int64_t max_xtiles = (S < (S / kMoeWmmaWideRows + E + 2)) ? S : (S / kMoeWmmaWideRows + E + 2);
            const dim3 grid(static_cast<unsigned>((K_out + 63) / 64), static_cast<unsigned>(max_xtiles));
            hipLaunchKernelGGL((mxfp4_swz_128x64_bk64_4ts_kernel<false, float>), grid, dim3(256), 0, stream,
                               static_cast<const uint16_t *>(h), w2.q, w2.scale, E, static_cast<const int32_t *>(ws),
                               M, A, K_out, I, x_ld, K_out, partial, 0.0f);
        } else {
            const int64_t max_xtiles = (S < (S / kMoeWmmaWideRows + E + 2)) ? S : (S / kMoeWmmaWideRows + E + 2);
            const dim3 grid(static_cast<unsigned>((K_out + 63) / 64), static_cast<unsigned>(max_xtiles));
            hipLaunchKernelGGL((mxfp4_swz_128x64_bk64_1ts_kernel<false, float>), grid, dim3(256), 0, stream,
                               static_cast<const uint16_t *>(h), w2.q, w2.scale, E, static_cast<const int32_t *>(ws),
                               M, A, K_out, I, x_ld, K_out, partial, 0.0f);
        }
        launch_mxfp4_combine_reduce_t<uint16_t>(partial, ids, coef, E, M, A, K_out, static_cast<uint16_t *>(y),
                                                norm_w, norm_eps, stream, y_packed_f16);
        FAF_HIP_CHECK(hipGetLastError(), "moe_mxfp4 grouped combine launch");
        return;
    }
    if (S / E >= 32) {
        const int64_t max_xtiles = (S < (S / kMoeWmmaWideRows + E + 2)) ? S : (S / kMoeWmmaWideRows + E + 2);
        const dim3 grid(static_cast<unsigned>((K_out + kWmBN - 1) / kWmBN), static_cast<unsigned>(max_xtiles));
        if (act == Act::BF16) {
            hipLaunchKernelGGL((mxfp4_wmma_grouped_kernel<uint16_t, false, 128, true>), grid, dim3(256), 0, stream,
                               static_cast<const uint16_t *>(h), w2.q, w2.scale, E, static_cast<const int32_t *>(ws),
                               M, A, K_out, I, partial, 0.0f);
            launch_mxfp4_combine_reduce_t<uint16_t>(partial, ids, coef, E, M, A, K_out, static_cast<uint16_t *>(y),
                                                    norm_w, norm_eps, stream, y_packed_f16);
        } else {
            hipLaunchKernelGGL((mxfp4_wmma_grouped_kernel<float, false, 128, true>), grid, dim3(256), 0, stream,
                               static_cast<const float *>(h), w2.q, w2.scale, E, static_cast<const int32_t *>(ws), M,
                               A, K_out, I, partial, 0.0f);
            launch_mxfp4_combine_reduce_t<float>(partial, ids, coef, E, M, A, K_out, static_cast<float *>(y), norm_w,
                                                 norm_eps, stream);
        }
    } else {
        const int64_t max_wtiles = (S < (S / kMoeWmmaTileRows + E + 2)) ? S : (S / kMoeWmmaTileRows + E + 2);
        const dim3 grid(static_cast<unsigned>((K_out + kWmBN - 1) / kWmBN), static_cast<unsigned>(max_wtiles));
        if (act == Act::BF16) {
            hipLaunchKernelGGL((mxfp4_wmma_grouped_kernel<uint16_t, false, 64, true>), grid, dim3(128), 0, stream,
                               static_cast<const uint16_t *>(h), w2.q, w2.scale, E, static_cast<const int32_t *>(ws),
                               M, A, K_out, I, partial, 0.0f);
            launch_mxfp4_combine_reduce_t<uint16_t>(partial, ids, coef, E, M, A, K_out, static_cast<uint16_t *>(y),
                                                    norm_w, norm_eps, stream, y_packed_f16);
        } else {
            hipLaunchKernelGGL((mxfp4_wmma_grouped_kernel<float, false, 64, true>), grid, dim3(128), 0, stream,
                               static_cast<const float *>(h), w2.q, w2.scale, E, static_cast<const int32_t *>(ws), M,
                               A, K_out, I, partial, 0.0f);
            launch_mxfp4_combine_reduce_t<float>(partial, ids, coef, E, M, A, K_out, static_cast<float *>(y), norm_w,
                                                 norm_eps, stream);
        }
    }
    FAF_HIP_CHECK(hipGetLastError(), "moe_mxfp4 grouped combine launch");
}

}  // namespace faf::kernels
