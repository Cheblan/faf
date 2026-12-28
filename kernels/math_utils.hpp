#pragma once

// Common device-side mathematical and type conversion primitives for AMD GPU kernels.

#include "common/hip_runtime.hpp"
#include "kernels/types.hpp"

#include <cmath>
#include <cstdint>

namespace faf::kernels {

#if defined(__HIP_DEVICE_COMPILE__)
#define FAF_CUMODE __attribute__((target("cumode")))
#else
#define FAF_CUMODE
#endif

__device__ __forceinline__ int faf_uniform_i32(int v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_readfirstlane(v);
#else
    return v;
#endif
}

__device__ __forceinline__ float faf_load_f32_nt(const float *p) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_nontemporal_load(p);
#else
    return *p;
#endif
}

__device__ __forceinline__ float4 faf_load_f4_nt(const float *p) {
#if defined(__HIP_DEVICE_COMPILE__)
    typedef float faf_f32x4 __attribute__((ext_vector_type(4)));
    const faf_f32x4 vec = __builtin_nontemporal_load(reinterpret_cast<const faf_f32x4 *>(p));
    return make_float4(vec[0], vec[1], vec[2], vec[3]);
#else
    return *reinterpret_cast<const float4 *>(p);
#endif
}

__device__ __forceinline__ void faf_store_f32_nt(float *p, float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_nontemporal_store(v, p);
#else
    *p = v;
#endif
}

__device__ __forceinline__ void faf_store_f4_nt(float *p, float4 v) {
#if defined(__HIP_DEVICE_COMPILE__)
    typedef float faf_f32x4 __attribute__((ext_vector_type(4)));
    const faf_f32x4 vec = {v.x, v.y, v.z, v.w};
    __builtin_nontemporal_store(vec, reinterpret_cast<faf_f32x4 *>(p));
#else
    *reinterpret_cast<float4 *>(p) = v;
#endif
}

// Pack two exact BF16 values already in FP32 (integers 0..255 have low 16 bits == 0) into one bf16x2 u32.
__device__ __forceinline__ uint32_t pack_bf16_pair_exact(float lo, float hi) {
#if defined(__HIP_DEVICE_COMPILE__)
    uint32_t sel = 0x07060302u;
    asm("" : "+s"(sel));
    return __builtin_amdgcn_perm(__float_as_uint(hi), __float_as_uint(lo), sel);
#else
    return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u);
#endif
}

__device__ inline float bf16_bits_to_f32(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }

__device__ inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t)((u >> 16) | ((u & 0x007fffffu) ? 0x0040u : 0u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

// Round FP32 float to nearest-even BF16 representation in float domain.
__device__ inline float rb(float v) { return bf16_bits_to_f32(f32_to_bf16_bits(v)); }

__device__ inline float h2f(uint32_t bits16) { return (float)__builtin_bit_cast(_Float16, (uint16_t)bits16); }
__device__ inline uint16_t f2h(float f) { return __builtin_bit_cast(uint16_t, (_Float16)f); }  // RNE

__device__ inline float load(const float *p, int64_t i) { return p[i]; }
__device__ inline float load(const uint16_t *p, int64_t i) { return bf16_bits_to_f32(p[i]); }
__device__ inline void store(float *p, int64_t i, float v) { p[i] = v; }
__device__ inline void store(uint16_t *p, int64_t i, float v) { p[i] = f32_to_bf16_bits(v); }

template <typename T> __device__ inline float as_stored(float v);
template <> __device__ inline float as_stored<float>(float v) { return v; }
template <> __device__ inline float as_stored<uint16_t>(float v) { return rb(v); }

__device__ inline float silu(float v) { return v / (1.0f + expf(-v)); }

// Fast, 0-ULP exact BF16-rounded clamped squared-ReLU:
//   f32_to_bf16_bits( (cs * tanhf(x / cs))^2 ) for x > 0, else 0.
// Uses hardware exp2f + rcpf on [0.5, 9.0) and degree-11 Taylor on [0, 0.5) (max rel err < 1.2e-6),
// with a symmetric +-256 FP32-ULP (~3.1e-5) midpoint guard so uncertain values set bit `bit` in `bad_mask`
// for a cold exact tanhf() fixup outside the hot loop.
__device__ __forceinline__ uint16_t clamped_relu2_bf16_fast_ex(float x, float cs, float inv_cs, bool &need_exact) {
    if (x <= 0.0f) {
        need_exact = false;
        return 0u;
    }
    const float t = x * inv_cs;
    float th;
#if defined(__gfx1151__) || defined(__HIP_DEVICE_COMPILE__)
    if (t < 0.5f) {
        const float t2 = t * t;
        th = t * (1.0f + t2 * (-0.333333333f + t2 * (0.133333333f + t2 * (-0.053968254f + t2 * (0.021869489f - 0.008863236f * t2)))));
    } else if (t < 9.0f) {
        const float e = __builtin_amdgcn_exp2f(t * -2.8853900817779268f);
        th = 1.0f - 2.0f * e * __builtin_amdgcn_rcpf(1.0f + e);
    } else {
        th = 1.0f;
    }
#else
    th = tanhf(t);
#endif
    const float c = cs * th;
    const float y2 = c * c;
    const uint32_t u = __float_as_uint(y2);
    const bool finite_norm = (u >= 0x01000000u) && (u < 0x7F7F0000u);
    const bool far_from_mid = ((u + 0x8100u) & 0xFFFFu) >= 0x0200u;
    need_exact = !((t >= 9.0f) || (finite_norm && far_from_mid));
    if (t >= 9.0f) return f32_to_bf16_bits(cs * cs);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float clamped_relu2_exact_f32(float x, float cs) {
    if (x <= 0.0f) return 0.0f;
    const float c = cs * tanhf(x / cs);
    const float r = fmaxf(0.0f, c);
    return r * r;
}

typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));
constexpr uint32_t kOnePair = 0x3F803F80u;  // BF16 (1.0f, 1.0f)

__device__ __forceinline__ float dot2(uint32_t a, uint32_t b, float c) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(bf16x2, a), __builtin_bit_cast(bf16x2, b), c, false);
}

template <int N> __device__ inline void load_x(const float *x, int64_t off, float (&v)[N]) {
    static_assert(N % 4 == 0, "load_x: N must be a multiple of 4");
    const float4 *p = reinterpret_cast<const float4 *>(x + off);
#pragma unroll
    for (int i = 0; i < N / 4; ++i) {
        const float4 f = p[i];
        v[4 * i] = f.x, v[4 * i + 1] = f.y, v[4 * i + 2] = f.z, v[4 * i + 3] = f.w;
    }
}

template <int N> __device__ inline void load_x(const uint16_t *x, int64_t off, float (&v)[N]) {
    static_assert(N % 8 == 0, "load_x: N must be a multiple of 8");
    const uint4 *p = reinterpret_cast<const uint4 *>(x + off);
#pragma unroll
    for (int i = 0; i < N / 8; ++i) {
        const uint4 u = p[i];
        const uint32_t w4[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[8 * i + 2 * j] = __uint_as_float(w4[j] << 16);
            v[8 * i + 2 * j + 1] = __uint_as_float(w4[j] & 0xffff0000u);
        }
    }
}

template <typename T> __device__ inline void load_x16(const T *x, int64_t off, float (&v)[16]) { load_x<16>(x, off, v); }
template <typename T> __device__ inline void load_x32(const T *x, int64_t off, float (&v)[32]) { load_x<32>(x, off, v); }

__device__ inline bool expert_id_ok(int32_t id, int64_t E, uint32_t *err, int64_t slot) {
    if (id >= 0 && id < E) return true;
    if (atomicCAS(err, 0u, 1u) == 0u) {
        err[1] = (uint32_t)id;
        err[2] = (uint32_t)slot;
    }
    return false;
}

__device__ inline float reduce_row(float v, float *part, int wave, int ks, int KS) {
    for (int off = warpSize / 2; off > 0; off >>= 1) v += __shfl_xor(v, off);
    if (KS == 1) return v;
    if (threadIdx.x % warpSize == 0) part[wave] = v;
    __syncthreads();
    if (ks != 0) return 0.f;
    float t = 0.f;
    for (int i = 0; i < KS; ++i) t += part[wave + i];
    return t;
}

}  // namespace faf::kernels
