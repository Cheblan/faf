#pragma once

// The arithmetic of the rot6 K/V cache (kernels/rot6.hpp has the format): rotation, scale, code choice, packing and the
// one decode every reader uses. The first part is plain C++ for host and device and gives the same bits on both: fixed
// order of operations, no contraction (fused operations are written out), a correctly rounded division and square root
// (clang's default for HIP). Changing any result here means raising FAF_ROT6_VERSION (common/kv_format.hpp).

#include "kernels/rot6.hpp"

#include <cstdint>

namespace faf::kernels::rot6_math {

__host__ __device__ inline uint32_t f2u(float f) { return __builtin_bit_cast(uint32_t, f); }
__host__ __device__ inline float u2f(uint32_t u) { return __builtin_bit_cast(float, u); }
__host__ __device__ inline float bf16_to_f32(uint32_t bits16) { return u2f(bits16 << 16); }
// Rounded to nearest even BF16. math_utils.hpp's f32_to_bf16_bits is this for the device only.
__host__ __device__ inline uint16_t f32_to_bf16(float f) {
    uint32_t u = f2u(f);
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t)((u >> 16) | ((u & 0x007fffffu) ? 0x0040u : 0u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

// ---- rotation -------------------------------------------------------------------------------------------------------
// kRounds times: flip signs, then the Walsh-Hadamard transform in natural order, strides 1, 2, .. 128. The transforms
// run unnormalized; one exact factor 2^-12 = (1 / sqrt(256))^3 at the end makes the product orthonormal.
constexpr int kRounds = 3;
constexpr float kRotNorm = 0x1p-12f;
// The signs, 1 = negative: numpy.random.default_rng(0xFAF).choice([-1, 1], (8, 256)), rows 0 to 2. Laid out as a wave
// holds a head: lane l has dims 4 l + j and 128 + 4 l + j, j = 0..3, and word [round][j + 4 half] bit l is the sign of
// dim 128 half + 4 l + j.
constexpr uint32_t kSigns[kRounds][8] = {
    {0xc5f18057u, 0x354fdd1eu, 0x2e1d51ffu, 0x8b396285u, 0x408d087fu, 0xe8f89e08u, 0x8afa1965u, 0x496e0a47u},
    {0xac1e68e9u, 0x523a0298u, 0xfd196a4fu, 0xbb9a5ea4u, 0x43b049beu, 0x37022032u, 0xe9a312e8u, 0x047cf4c5u},
    {0x5debb912u, 0x92edefd5u, 0x11d338f3u, 0xb07284bfu, 0xe4932871u, 0x135a9d38u, 0xc18a53aeu, 0xd9e5ec81u},
};
// f with its sign flipped when bit `lane` of `word` is set.
__host__ __device__ inline float flip(float f, uint32_t word, int lane) {
    return u2f(f2u(f) ^ ((word >> lane) << 31));
}

// ---- scale ----------------------------------------------------------------------------------------------------------
// The BF16 scale of a head from the mean square of its rotated values. ok = false for a row that can't be stored (Inf,
// NaN, RMS above 2^60). Below an RMS of 2^-50 the squares would leave FP32's normal range: scale 0, the row reads as 0.
constexpr float kMaxMeanSquare = 0x1p120f, kMinMeanSquare = 0x1p-100f;
__host__ __device__ inline uint16_t scale_bits(float mean_square, bool &ok) {
    ok = mean_square <= kMaxMeanSquare;  // false for a NaN
    if (!ok || mean_square < kMinMeanSquare) return 0;
    return f32_to_bf16(__builtin_sqrtf(mean_square));
}

// ---- levels ---------------------------------------------------------------------------------------------------------
// The level of a centred code u = code - 31.5, in units of the scale: an odd polynomial, the one with the least mean
// square error on a normal distribution among those with four terms (6.510e-4; the Lloyd-Max levels have 6.442e-4).
static_assert(kRot6KBits == 6 && kRot6VBits == 6, "rot6_math: the levels are for 6-bit codes");
constexpr int kCodes = 64;
__host__ __device__ inline float level_at(float u) {
#pragma clang fp contract(off)
    const float t = u * u;
    float p = 0x1.9f2c50p-34f;
    p = __builtin_fmaf(p, t, -0x1.7b717ep-24f);
    p = __builtin_fmaf(p, t, 0x1.8e82b8p-15f);
    p = __builtin_fmaf(p, t, 0x1.095d86p-4f);
    return p * u;
}
__host__ __device__ inline float level(uint32_t code) { return level_at((float)(int)code - 31.5f); }

// The stored value as FP32 and as the BF16 every reader returns. The one decode: nothing else may turn a code into a
// value. Finite for every code and every scale scale_bits() makes.
__host__ __device__ inline float value_f32(uint32_t code, float scale) {
#pragma clang fp contract(off)
    return level(code) * scale;
}
__host__ __device__ inline uint16_t value(uint32_t code, float scale) { return f32_to_bf16(value_f32(code, scale)); }

// The code of the level nearest to x = y / scale (finite); half way between two levels, the one farther from 0. A cubic
// in x^2 finds the nearest border between two levels (off by 0.14 of a step at most), then x is compared with the exact
// border, so the choice is exact although the cubic is not. tools/test_rot6_codec.cpp compares it with a search.
constexpr float kMaxMagnitude = 3.7f;  // above the last border, 3.50: larger values get the last level
// The border between levels b - 1 and b of the positive half, b = 1..31.
__host__ __device__ inline float border(float b) {
#pragma clang fp contract(off)
    return 0.5f * (level_at(b - 0.5f) + level_at(b + 0.5f));
}
__host__ __device__ inline uint32_t nearest_code(float x) {
#pragma clang fp contract(off)
    const bool neg = (f2u(x) >> 31) != 0;
    const float m = __builtin_fminf(__builtin_fabsf(x), kMaxMagnitude), t = m * m;
    float p = 0.022641152f;
    p = __builtin_fmaf(p, t, -0.7636977f);
    p = __builtin_fmaf(p, t, 14.852638f);
    const float b = __builtin_fminf(__builtin_fmaxf(__builtin_rintf(p * m), 1.f), 31.f);
    const uint32_t i = (uint32_t)(int)b - (m < border(b) ? 1u : 0u);  // the level in the positive half
    return neg ? 31u - i : 32u + i;
}
// A rotated value's code. Scale 0 takes the first positive level, so the row reads back as +0.
__host__ __device__ inline uint32_t encode(float y, float scale) {
    return scale == 0.f ? 32u : nearest_code(y / scale);
}

// ---- one head on the host (the reference for the kernels) -----------------------------------------------------------
__host__ inline void fwht256(float (&x)[kRot6Dim]) {
#pragma clang fp contract(off)
    for (int h = 1; h < kRot6Dim; h *= 2)
        for (int i = 0; i < kRot6Dim; ++i)
            if (!(i & h)) {
                const float a = x[i], b = x[i + h];
                x[i] = a + b, x[i + h] = a - b;
            }
}
__host__ inline void flip_signs(float (&x)[kRot6Dim], int round) {
    for (int i = 0; i < kRot6Dim; ++i) x[i] = flip(x[i], kSigns[round][(i >> 7) * 4 + (i & 3)], (i >> 2) & 31);
}
__host__ inline void rotate(float (&x)[kRot6Dim]) {
    for (int r = 0; r < kRounds; ++r) flip_signs(x, r), fwht256(x);
    for (float &v : x) v *= kRotNorm;
}
__host__ inline void unrotate(float (&x)[kRot6Dim]) {
    for (int r = kRounds - 1; r >= 0; --r) fwht256(x), flip_signs(x, r);
    for (float &v : x) v *= kRotNorm;
}
// Summed as the kernels do: a head's halves (4 + 4 values a lane) first, then the lanes pairwise.
__host__ inline float mean_square(const float (&y)[kRot6Dim]) {
#pragma clang fp contract(off)
    float s[32];
    const auto four = [&](int i) {
        return (y[i] * y[i] + y[i + 1] * y[i + 1]) + (y[i + 2] * y[i + 2] + y[i + 3] * y[i + 3]);
    };
    for (int l = 0; l < 32; ++l) s[l] = four(4 * l) + four(128 + 4 * l);
    for (int d = 1; d < 32; d *= 2)
        for (int l = 0; l < 32; l += 2 * d) s[l] = s[l] + s[l + d];
    return s[0] * 0x1p-8f;
}
__host__ inline uint32_t get_code(const uint8_t *codes, int i) {
    const int bit = 6 * i;
    const uint32_t w = (uint32_t)codes[bit / 8] | (bit % 8 > 2 ? (uint32_t)codes[bit / 8 + 1] << 8 : 0u);
    return (w >> (bit % 8)) & 63u;
}
__host__ inline void put_codes(uint8_t *codes, const uint32_t (&c)[kRot6Dim]) {
    for (int i = 0, o = 0; i < kRot6Dim; i += 4, o += 3) {
        const uint32_t w = c[i] | c[i + 1] << 6 | c[i + 2] << 12 | c[i + 3] << 18;
        codes[o] = (uint8_t)w, codes[o + 1] = (uint8_t)(w >> 8), codes[o + 2] = (uint8_t)(w >> 16);
    }
}
// 256 BF16 values -> 192 bytes of codes and the scale. false: not storable, written as zeros.
__host__ inline bool encode_head(const uint16_t *x, uint8_t *codes, uint16_t &scale) {
    float y[kRot6Dim];
    for (int i = 0; i < kRot6Dim; ++i) y[i] = bf16_to_f32(x[i]);
    rotate(y);
    bool ok = true;
    scale = scale_bits(mean_square(y), ok);
    uint32_t c[kRot6Dim];
    for (int i = 0; i < kRot6Dim; ++i) c[i] = encode(y[i], bf16_to_f32(scale));
    put_codes(codes, c);
    return ok;
}
// Back to 256 BF16 values, still rotated.
__host__ inline void decode_head(const uint8_t *codes, uint16_t scale, uint16_t *out) {
    for (int i = 0; i < kRot6Dim; ++i) out[i] = value(get_code(codes, i), bf16_to_f32(scale));
}

}  // namespace faf::kernels::rot6_math

// ---- device ---------------------------------------------------------------------------------------------------------
#if defined(__HIPCC__)

#include "kernels/fwht_device.hpp"
#include "kernels/kv8_math.hpp"

namespace faf::kernels::rot6_math {

// A head in a wave, 8 registers a lane: v[j + 4 half] of lane l is dim 128 half + 4 l + j (kSigns).
__device__ __forceinline__ void fwht256_wave(float (&v)[8], int lane) {
    fwht128_wave(v[0], v[1], v[2], v[3], lane);
    fwht128_wave(v[4], v[5], v[6], v[7], lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = v[j], b = v[4 + j];
        v[j] = a + b, v[4 + j] = a - b;
    }
}
__device__ __forceinline__ void rotate_wave(float (&v)[8], int lane) {
#pragma unroll
    for (int r = 0; r < kRounds; ++r) {
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = flip(v[i], kSigns[r][i], lane);
        fwht256_wave(v, lane);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= kRotNorm;
}
// The inverse. For an attention kernel that ends with a head's 256 sums in one wave.
__device__ __forceinline__ void unrotate_wave(float (&v)[8], int lane) {
#pragma unroll
    for (int r = kRounds - 1; r >= 0; --r) {
        fwht256_wave(v, lane);
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = flip(v[i], kSigns[r][i], lane);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= kRotNorm;
}
// The wave's 8 registers from / to a head of BF16 or FP32 values at p (8-byte / 16-byte aligned).
__device__ __forceinline__ void load_wave(const uint16_t *p, int lane, float (&v)[8]) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint2 u = *reinterpret_cast<const uint2 *>(p + 128 * h + 4 * lane);
        v[4 * h] = u2f(u.x << 16), v[4 * h + 1] = u2f(u.x & 0xffff0000u);
        v[4 * h + 2] = u2f(u.y << 16), v[4 * h + 3] = u2f(u.y & 0xffff0000u);
    }
}
__device__ __forceinline__ void load_wave(const float *p, int lane, float (&v)[8]) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float4 f = *reinterpret_cast<const float4 *>(p + 128 * h + 4 * lane);
        v[4 * h] = f.x, v[4 * h + 1] = f.y, v[4 * h + 2] = f.z, v[4 * h + 3] = f.w;
    }
}
__device__ __forceinline__ void store_wave(uint16_t *p, int lane, const float (&v)[8]) {
#pragma unroll
    for (int h = 0; h < 2; ++h)
        *reinterpret_cast<uint2 *>(p + 128 * h + 4 * lane) =
            make_uint2((uint32_t)f32_to_bf16(v[4 * h]) | (uint32_t)f32_to_bf16(v[4 * h + 1]) << 16,
                       (uint32_t)f32_to_bf16(v[4 * h + 2]) | (uint32_t)f32_to_bf16(v[4 * h + 3]) << 16);
}

// 8 codes in the low bits of w -> 8 BF16 values, value() for each (kv8_math::pack rounds finite values as it does).
__device__ __forceinline__ uint4 bf16x8(uint64_t w, float scale) {
    float f[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) f[i] = value_f32((uint32_t)(w >> (6 * i)) & 63u, scale);
    return kv8_math::pack<uint16_t>(f);
}

// Reader over a Rot6View with the interface of kv8_math::Kv8Reader for BF16: 16 bytes = 8 values of row `row` from
// column col (a multiple of 8, 0 .. 256 H - 1; head h starts at 256 h), rotated. Every row comes from the store, the
// query's own too, so there is no exact_from: the g0 arguments are ignored, and a kernel that tests rows against g0
// itself must take INT32_MAX for this reader.
struct Rot6Reader {
    static constexpr int kVec = 8;
    static constexpr bool kStaged = false, kKF16 = false, kRows = true;
    const uint8_t *store;
    const int32_t *block_table;
    int64_t page_stride;
    uint32_t v_off, s_off, H;
    __host__ __device__ Rot6Reader(const Rot6View &x)
        : store(x.store), block_table(x.block_table), page_stride(x.page_stride),
          v_off((uint32_t)rot6_v_offset(x.capacity, x.H)), s_off((uint32_t)rot6_scale_offset(x.capacity, x.H)),
          H((uint32_t)x.H) {}
    // One row's codes and scale words (head 0), for K or V: resolve it once, then load its columns.
    struct Row {
        const uint8_t *c = nullptr;
        const uint32_t *s = nullptr;
    };
    // Of row r in the page (or flat store) that starts at ps.
    __device__ inline Row krow_in(const uint8_t *ps, uint32_t r) const {
        return {ps + r * (H * (uint32_t)kRot6KRow), reinterpret_cast<const uint32_t *>(ps + s_off) + r * H};
    }
    __device__ inline Row vrow_in(const uint8_t *ps, uint32_t r) const {
        return {ps + v_off + r * (H * (uint32_t)kRot6VRow), reinterpret_cast<const uint32_t *>(ps + s_off) + r * H};
    }
    __device__ inline const uint8_t *page_store(int64_t row) const {
        return block_table ? store + (int64_t)block_table[row >> 8] * page_stride : store;
    }
    __device__ inline uint32_t row_in(int64_t row) const { return block_table ? (uint32_t)(row & 255) : (uint32_t)row; }
    __device__ inline Row krow(int64_t row) const { return krow_in(page_store(row), row_in(row)); }
    __device__ inline Row vrow(int64_t row) const { return vrow_in(page_store(row), row_in(row)); }
    // The pieces of k_at / v_at, for a caller that loads ahead: 8 codes in the low 48 bits, and the scales.
    __device__ static inline uint64_t codes_at(const uint8_t *c, uint32_t col) {
        // 6 bytes at 6 (col / 8), which is 0 or 2 past a multiple of 4: two aligned words hold them, inside the row.
        const uint32_t at = col / 8 * 6;
        const uint2 w = *reinterpret_cast<const uint2 *>(c + (at & ~3u));
        return ((uint64_t)w.y << 32 | w.x) >> (8 * (at & 3u));
    }
    __device__ static inline float k_scale(uint32_t word) { return u2f(word << 16); }
    __device__ static inline float v_scale(uint32_t word) { return u2f(word & 0xffff0000u); }
    __device__ inline uint4 k_at(const Row &x, int64_t col) const {
        return bf16x8(codes_at(x.c, (uint32_t)col), k_scale(x.s[(uint32_t)col >> 8]));
    }
    __device__ inline uint4 v_at(const Row &x, int64_t col) const {
        return bf16x8(codes_at(x.c, (uint32_t)col), v_scale(x.s[(uint32_t)col >> 8]));
    }
    __device__ inline uint4 k(int64_t row, int64_t col, int64_t = 0) const { return k_at(krow(row), col); }
    __device__ inline uint4 v(int64_t row, int64_t col, int64_t = 0) const { return v_at(vrow(row), col); }
};

}  // namespace faf::kernels::rot6_math

#endif
