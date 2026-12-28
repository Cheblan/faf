#include "kernels/wide_residual.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/fwht.hpp"
#include "kernels/fwht_device.hpp"
#include "kernels/math_utils.hpp"

#include <type_traits>

namespace faf::kernels {

namespace {

__device__ __forceinline__ float sigmoid_f32(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float wave32_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float *smem) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = wave32_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float tot = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) tot = wave32_sum(tot);
    if (threadIdx.x == 0) smem[0] = tot;
    __syncthreads();
    const float res = smem[0];
    __syncthreads();
    return res;
}

template <typename T, bool kDual>
__launch_bounds__(256) FAF_CUMODE __global__
void wide_residual_read_rmsnorm_kernel(const T *__restrict__ streams, const float *__restrict__ read_logit,
                                       const float *__restrict__ norm_w, T *__restrict__ out, int64_t T_len, int64_t S,
                                       int64_t D, float eps, const float *__restrict__ read_logit2,
                                       const float *__restrict__ norm_w2, T *__restrict__ out2) {
    __shared__ float smem[8];
    __shared__ float smem2[8];
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= T_len) return;

    if constexpr (sizeof(T) == 2) {
        if (S <= 4 && D <= 4096 && (D % 8) == 0) {
            __shared__ float s_f[4];
            __shared__ float s_f2[4];
            if (threadIdx.x < S) {
                s_f[threadIdx.x] = as_stored<T>(sigmoid_f32(read_logit[threadIdx.x]));
                if constexpr (kDual) s_f2[threadIdx.x] = as_stored<T>(sigmoid_f32(read_logit2[threadIdx.x]));
            }
            __syncthreads();
            float mr_buf[16];
            float mr_buf2[kDual ? 16 : 1];
            float sq_sum = 0.0f;
            float sq_sum2 = 0.0f;
            int n_blk = 0;
            for (int64_t d8 = threadIdx.x; d8 < (D / 8); d8 += blockDim.x) {
                const int64_t d = d8 * 8;
                float mix[8] = {};
                float mix2[kDual ? 8 : 1] = {};
                for (int64_t s = 0; s < S; ++s) {
                    const float fs = s_f[s];
                    const float fs2 = kDual ? s_f2[s] : 0.0f;
                    const uint4 u = *reinterpret_cast<const uint4 *>(streams + (t * S + s) * D + d);
                    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float v0 = __uint_as_float(w[i] << 16);
                        const float v1 = __uint_as_float(w[i] & 0xFFFF0000u);
                        mix[i * 2 + 0] += fs * v0;
                        mix[i * 2 + 1] += fs * v1;
                        if constexpr (kDual) {
                            mix2[i * 2 + 0] += fs2 * v0;
                            mix2[i * 2 + 1] += fs2 * v1;
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float mr = as_stored<T>(mix[i]);
                    mr_buf[n_blk * 8 + i] = mr;
                    sq_sum += mr * mr;
                    if constexpr (kDual) {
                        const float mr2 = as_stored<T>(mix2[i]);
                        mr_buf2[n_blk * 8 + i] = mr2;
                        sq_sum2 += mr2 * mr2;
                    }
                }
                ++n_blk;
            }
            const float mean_sq = block_sum_256(sq_sum, smem) / static_cast<float>(D);
            const float inv = rsqrtf(mean_sq + eps);
            const float inv2 = kDual ? rsqrtf(block_sum_256(sq_sum2, smem2) / static_cast<float>(D) + eps) : 0.0f;

            int idx_b = 0;
            for (int64_t d8 = threadIdx.x; d8 < (D / 8); d8 += blockDim.x) {
                const int64_t d = d8 * 8;
                const float4 nw0 = *reinterpret_cast<const float4 *>(norm_w + d);
                const float4 nw1 = *reinterpret_cast<const float4 *>(norm_w + d + 4);
                const float nw[8] = {nw0.x, nw0.y, nw0.z, nw0.w, nw1.x, nw1.y, nw1.z, nw1.w};
                uint32_t out_w[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint16_t b0 = f32_to_bf16_bits(mr_buf[idx_b * 8 + i * 2 + 0] * inv * nw[i * 2 + 0]);
                    const uint16_t b1 = f32_to_bf16_bits(mr_buf[idx_b * 8 + i * 2 + 1] * inv * nw[i * 2 + 1]);
                    out_w[i] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
                }
                *reinterpret_cast<uint4 *>(out + t * D + d) = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
                if constexpr (kDual) {
                    const float4 nw2_0 = *reinterpret_cast<const float4 *>(norm_w2 + d);
                    const float4 nw2_1 = *reinterpret_cast<const float4 *>(norm_w2 + d + 4);
                    const float nw2[8] = {nw2_0.x, nw2_0.y, nw2_0.z, nw2_0.w, nw2_1.x, nw2_1.y, nw2_1.z, nw2_1.w};
                    uint32_t out_w2[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint16_t b0 = f32_to_bf16_bits(mr_buf2[idx_b * 8 + i * 2 + 0] * inv2 * nw2[i * 2 + 0]);
                        const uint16_t b1 = f32_to_bf16_bits(mr_buf2[idx_b * 8 + i * 2 + 1] * inv2 * nw2[i * 2 + 1]);
                        out_w2[i] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
                    }
                    *reinterpret_cast<uint4 *>(out2 + t * D + d) =
                        make_uint4(out_w2[0], out_w2[1], out_w2[2], out_w2[3]);
                }
                ++idx_b;
            }
            return;
        }
    }
    if (S <= 4 && D <= 4096) {
        float f[4];
        float f2[kDual ? 4 : 1];
        for (int64_t s = 0; s < S; ++s) {
            f[s] = as_stored<T>(sigmoid_f32(read_logit[s]));
            if constexpr (kDual) f2[s] = as_stored<T>(sigmoid_f32(read_logit2[s]));
        }
        float mr_buf[16];
        float mr_buf2[kDual ? 16 : 1];
        float sq_sum = 0.0f;
        float sq_sum2 = 0.0f;
        int n_elem = 0;
        for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
            float mix = 0.0f;
            float mix2 = 0.0f;
            for (int64_t s = 0; s < S; ++s) {
                const float sv = load(streams, (t * S + s) * D + d);
                mix += f[s] * sv;
                if constexpr (kDual) mix2 += f2[s] * sv;
            }
            const float mr = as_stored<T>(mix);
            mr_buf[n_elem] = mr;
            sq_sum += mr * mr;
            if constexpr (kDual) {
                const float mr2 = as_stored<T>(mix2);
                mr_buf2[n_elem] = mr2;
                sq_sum2 += mr2 * mr2;
            }
            ++n_elem;
        }
        const float mean_sq = block_sum_256(sq_sum, smem) / static_cast<float>(D);
        const float inv = rsqrtf(mean_sq + eps);
        const float inv2 = kDual ? rsqrtf(block_sum_256(sq_sum2, smem2) / static_cast<float>(D) + eps) : 0.0f;

        int idx = 0;
        for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
            store(out, t * D + d, mr_buf[idx] * inv * norm_w[d]);
            if constexpr (kDual) store(out2, t * D + d, mr_buf2[idx] * inv2 * norm_w2[d]);
            ++idx;
        }
        return;
    }

    float sq_sum = 0.0f;
    float sq_sum2 = 0.0f;
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
        float mix = 0.0f;
        float mix2 = 0.0f;
        for (int64_t s = 0; s < S; ++s) {
            const float sv = load(streams, (t * S + s) * D + d);
            const float f = as_stored<T>(sigmoid_f32(read_logit[s]));
            mix += f * sv;
            if constexpr (kDual) {
                const float f2 = as_stored<T>(sigmoid_f32(read_logit2[s]));
                mix2 += f2 * sv;
            }
        }
        const float mr = as_stored<T>(mix);
        sq_sum += mr * mr;
        if constexpr (kDual) {
            const float mr2 = as_stored<T>(mix2);
            sq_sum2 += mr2 * mr2;
        }
    }
    const float mean_sq = block_sum_256(sq_sum, smem) / static_cast<float>(D);
    const float inv = rsqrtf(mean_sq + eps);
    const float inv2 = kDual ? rsqrtf(block_sum_256(sq_sum2, smem2) / static_cast<float>(D) + eps) : 0.0f;

    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
        float mix = 0.0f;
        float mix2 = 0.0f;
        for (int64_t s = 0; s < S; ++s) {
            const float sv = load(streams, (t * S + s) * D + d);
            const float f = as_stored<T>(sigmoid_f32(read_logit[s]));
            mix += f * sv;
            if constexpr (kDual) {
                const float f2 = as_stored<T>(sigmoid_f32(read_logit2[s]));
                mix2 += f2 * sv;
            }
        }
        const float mr = as_stored<T>(mix);
        store(out, t * D + d, mr * inv * norm_w[d]);
        if constexpr (kDual) {
            const float mr2 = as_stored<T>(mix2);
            store(out2, t * D + d, mr2 * inv2 * norm_w2[d]);
        }
    }
}

template <typename T>
__launch_bounds__(256) __global__
void wide_residual_write_kernel(T *__restrict__ streams, const T *__restrict__ update,
                                const T *__restrict__ extra_update, const float *__restrict__ write_logit,
                                const float *__restrict__ retention_logit, float max_forget, int64_t T_len, int64_t S,
                                int64_t D) {
    __shared__ float s_w[8];
    __shared__ float s_r[8];
    if (threadIdx.x < S && threadIdx.x < 8) {
        s_w[threadIdx.x] = as_stored<T>(2.0f * sigmoid_f32(write_logit[threadIdx.x]));
        s_r[threadIdx.x] = as_stored<T>(1.0f - max_forget * sigmoid_f32(-retention_logit[threadIdx.x]));
    }
    __syncthreads();

    if constexpr (sizeof(T) == 2) {
        if ((D % 8) == 0 && S <= 8) {
            const int64_t idx8 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const int64_t total8 = T_len * (D / 8);
            if (idx8 >= total8) return;
            const int64_t d8 = idx8 % (D / 8);
            const int64_t t = idx8 / (D / 8);
            const int64_t d = d8 * 8;

            const uint4 u_in = *reinterpret_cast<const uint4 *>(update + idx8 * 8);
            uint32_t uw[4] = {u_in.x, u_in.y, u_in.z, u_in.w};
            float u[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                u[i * 2 + 0] = __uint_as_float(uw[i] << 16);
                u[i * 2 + 1] = __uint_as_float(uw[i] & 0xFFFF0000u);
            }
            if (extra_update) {
                const uint4 e_in = *reinterpret_cast<const uint4 *>(extra_update + idx8 * 8);
                const uint32_t ew[4] = {e_in.x, e_in.y, e_in.z, e_in.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    u[i * 2 + 0] = as_stored<T>(u[i * 2 + 0] + __uint_as_float(ew[i] << 16));
                    u[i * 2 + 1] = as_stored<T>(u[i * 2 + 1] + __uint_as_float(ew[i] & 0xFFFF0000u));
                }
            }
            for (int64_t s = 0; s < S; ++s) {
                const float w = s_w[s], r = s_r[s];
                const int64_t pos = (t * S + s) * D + d;
                const uint4 cur4 = *reinterpret_cast<const uint4 *>(streams + pos);
                const uint32_t cw[4] = {cur4.x, cur4.y, cur4.z, cur4.w};
                uint32_t ow[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float c0 = __uint_as_float(cw[i] << 16);
                    const float c1 = __uint_as_float(cw[i] & 0xFFFF0000u);
                    const uint16_t b0 = f32_to_bf16_bits(r * c0 + w * u[i * 2 + 0]);
                    const uint16_t b1 = f32_to_bf16_bits(r * c1 + w * u[i * 2 + 1]);
                    ow[i] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
                }
                *reinterpret_cast<uint4 *>(streams + pos) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
            }
            return;
        }
    }

    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = T_len * D;
    if (idx >= total) return;
    const int64_t t = idx / D;
    const int64_t d = idx - t * D;

    float u = load(update, idx);
    if (extra_update) u += load(extra_update, idx);
    u = as_stored<T>(u);

    for (int64_t s = 0; s < S; ++s) {
        const float w = (s < 8) ? s_w[s] : as_stored<T>(2.0f * sigmoid_f32(write_logit[s]));
        const float r = (s < 8) ? s_r[s] : as_stored<T>(1.0f - max_forget * sigmoid_f32(-retention_logit[s]));
        const int64_t pos = (t * S + s) * D + d;
        const float cur = load(streams, pos);
        store(streams, pos, r * cur + w * u);
    }
}

template <typename T, bool kDual>
__launch_bounds__(256) FAF_CUMODE __global__
void wide_residual_read_rmsnorm_fwht128_in_f16_kernel(const T *__restrict__ streams,
                                                      const float *__restrict__ read_logit,
                                                      const float *__restrict__ norm_w, const float *__restrict__ su,
                                                      T *__restrict__ out_act, uint16_t *__restrict__ out_rot_f16,
                                                      int64_t T_len, int64_t S, int64_t D, float eps,
                                                      const float *__restrict__ read_logit2,
                                                      const float *__restrict__ norm_w2, T *__restrict__ out_act2) {
    __shared__ float smem[8];
    __shared__ float smem2[8];
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= T_len) return;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t n_blk = D >> 7;

    float f[4];
    float f2[kDual ? 4 : 1];
    for (int64_t s = 0; s < S; ++s) {
        f[s] = as_stored<T>(sigmoid_f32(read_logit[s]));
        if constexpr (kDual) f2[s] = as_stored<T>(sigmoid_f32(read_logit2[s]));
    }

    float mr[4][4];
    float mr2[kDual ? 4 : 1][kDual ? 4 : 1];
    float sq_sum = 0.0f;
    float sq_sum2 = 0.0f;
    int k = 0;
    for (int64_t b = wid; b < n_blk; b += 8) {
        const int64_t d_base = (b << 7) + (lane << 2);
        if constexpr (sizeof(T) == 2) {
            float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
            float n0 = 0.0f, n1 = 0.0f, n2 = 0.0f, n3 = 0.0f;
            for (int64_t s = 0; s < S; ++s) {
                const uint2 sv = *reinterpret_cast<const uint2 *>(streams + (t * S + s) * D + d_base);
                const float s0 = bf16_bits_to_f32((uint16_t)sv.x);
                const float s1 = bf16_bits_to_f32((uint16_t)(sv.x >> 16));
                const float s2 = bf16_bits_to_f32((uint16_t)sv.y);
                const float s3 = bf16_bits_to_f32((uint16_t)(sv.y >> 16));
                m0 += f[s] * s0; m1 += f[s] * s1; m2 += f[s] * s2; m3 += f[s] * s3;
                if constexpr (kDual) {
                    n0 += f2[s] * s0; n1 += f2[s] * s1; n2 += f2[s] * s2; n3 += f2[s] * s3;
                }
            }
            m0 = as_stored<T>(m0); m1 = as_stored<T>(m1); m2 = as_stored<T>(m2); m3 = as_stored<T>(m3);
            mr[k][0] = m0; mr[k][1] = m1; mr[k][2] = m2; mr[k][3] = m3;
            sq_sum = (((sq_sum + m0 * m0) + m1 * m1) + m2 * m2) + m3 * m3;
            if constexpr (kDual) {
                n0 = as_stored<T>(n0); n1 = as_stored<T>(n1); n2 = as_stored<T>(n2); n3 = as_stored<T>(n3);
                mr2[k][0] = n0; mr2[k][1] = n1; mr2[k][2] = n2; mr2[k][3] = n3;
                sq_sum2 = (((sq_sum2 + n0 * n0) + n1 * n1) + n2 * n2) + n3 * n3;
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float mix = 0.0f;
                float mix2 = 0.0f;
                for (int64_t s = 0; s < S; ++s) {
                    const float sv = load(streams, (t * S + s) * D + d_base + j);
                    mix += f[s] * sv;
                    if constexpr (kDual) mix2 += f2[s] * sv;
                }
                const float mval = as_stored<T>(mix);
                mr[k][j] = mval;
                sq_sum += mval * mval;
                if constexpr (kDual) {
                    const float mval2 = as_stored<T>(mix2);
                    mr2[k][j] = mval2;
                    sq_sum2 += mval2 * mval2;
                }
            }
        }
        ++k;
    }

    const float mean_sq = block_sum_256(sq_sum, smem) / static_cast<float>(D);
    const float inv = rsqrtf(mean_sq + eps);
    const float inv2 = kDual ? rsqrtf(block_sum_256(sq_sum2, smem2) / static_cast<float>(D) + eps) : 0.0f;

    k = 0;
    for (int64_t b = wid; b < n_blk; b += 8) {
        const int64_t d_base = (b << 7) + (lane << 2);
        const float4 nw4 = *reinterpret_cast<const float4 *>(norm_w + d_base);
        float v0 = mr[k][0] * inv * nw4.x;
        float v1 = mr[k][1] * inv * nw4.y;
        float v2 = mr[k][2] * inv * nw4.z;
        float v3 = mr[k][3] * inv * nw4.w;
        if constexpr (sizeof(T) == 2) {
            const uint16_t b0 = f32_to_bf16_bits(v0), b1 = f32_to_bf16_bits(v1);
            const uint16_t b2 = f32_to_bf16_bits(v2), b3 = f32_to_bf16_bits(v3);
            if (out_act != nullptr) {
                *reinterpret_cast<uint2 *>(out_act + t * D + d_base) = {
                    (uint32_t)b0 | ((uint32_t)b1 << 16), (uint32_t)b2 | ((uint32_t)b3 << 16)};
            }
            v0 = bf16_bits_to_f32(b0);
            v1 = bf16_bits_to_f32(b1);
            v2 = bf16_bits_to_f32(b2);
            v3 = bf16_bits_to_f32(b3);
        } else {
            if (out_act != nullptr) {
                store(out_act, t * D + d_base + 0, v0);
                store(out_act, t * D + d_base + 1, v1);
                store(out_act, t * D + d_base + 2, v2);
                store(out_act, t * D + d_base + 3, v3);
            }
            v0 = as_stored<T>(v0);
            v1 = as_stored<T>(v1);
            v2 = as_stored<T>(v2);
            v3 = as_stored<T>(v3);
        }
        if constexpr (kDual) {
            const float4 nw2_4 = *reinterpret_cast<const float4 *>(norm_w2 + d_base);
            if constexpr (sizeof(T) == 2) {
                *reinterpret_cast<uint2 *>(out_act2 + t * D + d_base) = {
                    (uint32_t)f32_to_bf16_bits(mr2[k][0] * inv2 * nw2_4.x) |
                        ((uint32_t)f32_to_bf16_bits(mr2[k][1] * inv2 * nw2_4.y) << 16),
                    (uint32_t)f32_to_bf16_bits(mr2[k][2] * inv2 * nw2_4.z) |
                        ((uint32_t)f32_to_bf16_bits(mr2[k][3] * inv2 * nw2_4.w) << 16)};
            } else {
                store(out_act2, t * D + d_base + 0, mr2[k][0] * inv2 * nw2_4.x);
                store(out_act2, t * D + d_base + 1, mr2[k][1] * inv2 * nw2_4.y);
                store(out_act2, t * D + d_base + 2, mr2[k][2] * inv2 * nw2_4.z);
                store(out_act2, t * D + d_base + 3, mr2[k][3] * inv2 * nw2_4.w);
            }
        }
        if (su != nullptr) {
            const float4 suf = *reinterpret_cast<const float4 *>(su + d_base);
            v0 *= suf.x;
            v1 *= suf.y;
            v2 *= suf.z;
            v3 *= suf.w;
        }
        fwht128_wave(v0, v1, v2, v3, lane);
        const uint64_t packed =
            static_cast<uint64_t>(fwht_f32_to_f16(v0 * kInvSqrt128)) |
            (static_cast<uint64_t>(fwht_f32_to_f16(v1 * kInvSqrt128)) << 16) |
            (static_cast<uint64_t>(fwht_f32_to_f16(v2 * kInvSqrt128)) << 32) |
            (static_cast<uint64_t>(fwht_f32_to_f16(v3 * kInvSqrt128)) << 48);
        *reinterpret_cast<uint64_t *>(out_rot_f16 + t * D + d_base) = packed;
        ++k;
    }
}

template <typename T>
__device__ __forceinline__ float4 rotated_update(const float *y_rot, const float *sv, int64_t off, int64_t d_base,
                                                int lane) {
    const float4 y4 = *reinterpret_cast<const float4 *>(y_rot + off);
    float v0 = y4.x, v1 = y4.y, v2 = y4.z, v3 = y4.w;
    fwht128_wave(v0, v1, v2, v3, lane);
    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;
    if (sv != nullptr) {
        const float4 sv4 = *reinterpret_cast<const float4 *>(sv + d_base);
        v0 *= sv4.x;
        v1 *= sv4.y;
        v2 *= sv4.z;
        v3 *= sv4.w;
    }

    return {as_stored<T>(v0), as_stored<T>(v1), as_stored<T>(v2), as_stored<T>(v3)};
}

template <typename T>
__launch_bounds__(128) FAF_CUMODE __global__
void fwht128_out_wide_residual_write_kernel(T *__restrict__ streams, const float *__restrict__ y_rot,
                                            const float *__restrict__ sv, const T *__restrict__ extra_update,
                                            const float *__restrict__ write_logit,
                                            const float *__restrict__ retention_logit, float max_forget, int64_t T_len,
                                            int64_t S, int64_t D) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t b = static_cast<int64_t>(blockIdx.x) * 4 + wave;
    const int64_t t = static_cast<int64_t>(blockIdx.y);
    if (t >= T_len || (b << 7) >= D) return;

    const int64_t d_base = (b << 7) + (lane << 2);
    const int64_t off = t * D + d_base;
    const float4 u = rotated_update<T>(y_rot, sv, off, d_base, lane);
    float u0 = u.x, u1 = u.y, u2 = u.z, u3 = u.w;
    if (extra_update != nullptr) {
        if constexpr (sizeof(T) == 2) {
            const uint2 ex = *reinterpret_cast<const uint2 *>(extra_update + off);
            u0 = as_stored<T>(u0 + bf16_bits_to_f32((uint16_t)ex.x));
            u1 = as_stored<T>(u1 + bf16_bits_to_f32((uint16_t)(ex.x >> 16)));
            u2 = as_stored<T>(u2 + bf16_bits_to_f32((uint16_t)ex.y));
            u3 = as_stored<T>(u3 + bf16_bits_to_f32((uint16_t)(ex.y >> 16)));
        } else {
            u0 = as_stored<T>(u0 + load(extra_update, off + 0));
            u1 = as_stored<T>(u1 + load(extra_update, off + 1));
            u2 = as_stored<T>(u2 + load(extra_update, off + 2));
            u3 = as_stored<T>(u3 + load(extra_update, off + 3));
        }
    }

    for (int64_t s = 0; s < S; ++s) {
        const float w = as_stored<T>(2.0f * sigmoid_f32(write_logit[s]));
        const float r = as_stored<T>(1.0f - max_forget * sigmoid_f32(-retention_logit[s]));
        const int64_t pos = (t * S + s) * D + d_base;
        if constexpr (sizeof(T) == 2) {
            uint2 *sp = reinterpret_cast<uint2 *>(streams + pos);
            const uint2 old = *sp;
            const uint32_t lo =
                (uint32_t)f32_to_bf16_bits(r * bf16_bits_to_f32((uint16_t)old.x) + w * u0) |
                ((uint32_t)f32_to_bf16_bits(r * bf16_bits_to_f32((uint16_t)(old.x >> 16)) + w * u1) << 16);
            const uint32_t hi =
                (uint32_t)f32_to_bf16_bits(r * bf16_bits_to_f32((uint16_t)old.y) + w * u2) |
                ((uint32_t)f32_to_bf16_bits(r * bf16_bits_to_f32((uint16_t)(old.y >> 16)) + w * u3) << 16);
            *sp = {lo, hi};
        } else {
            store(streams, pos + 0, r * load(streams, pos + 0) + w * u0);
            store(streams, pos + 1, r * load(streams, pos + 1) + w * u1);
            store(streams, pos + 2, r * load(streams, pos + 2) + w * u2);
            store(streams, pos + 3, r * load(streams, pos + 3) + w * u3);
        }
    }
}

template <typename T, bool kFwhtOut>
__launch_bounds__(256) FAF_CUMODE __global__
void wide_residual_write_ablit_kernel(T *__restrict__ streams, const float *__restrict__ y_rot,
                                      const float *__restrict__ sv, const T *__restrict__ update,
                                      const T *__restrict__ extra_update, const float *__restrict__ write_logit,
                                      const float *__restrict__ retention_logit, float max_forget, int64_t T_len,
                                      int64_t S, int64_t D, const float *__restrict__ ablit_r, float ablit_w,
                                      bool ablit_pos_only) {
    __shared__ float smem[8];
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= T_len) return;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t n_blk = D >> 7;

    float u[4][4];
    float rvec[4][4];
    int k = 0;
    for (int64_t b = wid; b < n_blk; b += 8, ++k) {
        const int64_t d_base = (b << 7) + (lane << 2);
        const int64_t off = t * D + d_base;
        if constexpr (kFwhtOut) {
            const float4 y4 = *reinterpret_cast<const float4 *>(y_rot + off);
            float v0 = y4.x, v1 = y4.y, v2 = y4.z, v3 = y4.w;
            fwht128_wave(v0, v1, v2, v3, lane);
            v0 *= kInvSqrt128;
            v1 *= kInvSqrt128;
            v2 *= kInvSqrt128;
            v3 *= kInvSqrt128;
            if (sv != nullptr) {
                const float4 sv4 = *reinterpret_cast<const float4 *>(sv + d_base);
                v0 *= sv4.x;
                v1 *= sv4.y;
                v2 *= sv4.z;
                v3 *= sv4.w;
            }
            u[k][0] = as_stored<T>(v0);
            u[k][1] = as_stored<T>(v1);
            u[k][2] = as_stored<T>(v2);
            u[k][3] = as_stored<T>(v3);
        } else {
            u[k][0] = load(update, off + 0);
            u[k][1] = load(update, off + 1);
            u[k][2] = load(update, off + 2);
            u[k][3] = load(update, off + 3);
        }
        if (extra_update != nullptr) {
            u[k][0] = as_stored<T>(u[k][0] + load(extra_update, off + 0));
            u[k][1] = as_stored<T>(u[k][1] + load(extra_update, off + 1));
            u[k][2] = as_stored<T>(u[k][2] + load(extra_update, off + 2));
            u[k][3] = as_stored<T>(u[k][3] + load(extra_update, off + 3));
        }
        const float4 rf = *reinterpret_cast<const float4 *>(ablit_r + d_base);
        rvec[k][0] = rf.x;
        rvec[k][1] = rf.y;
        rvec[k][2] = rf.z;
        rvec[k][3] = rf.w;
    }

    for (int64_t s = 0; s < S; ++s) {
        const float w_s = as_stored<T>(2.0f * sigmoid_f32(write_logit[s]));
        const float r_s = as_stored<T>(1.0f - max_forget * sigmoid_f32(-retention_logit[s]));
        float val[4][4];
        float dot = 0.0f;
        k = 0;
        for (int64_t b = wid; b < n_blk; b += 8, ++k) {
            const int64_t d_base = (b << 7) + (lane << 2);
            const int64_t pos = (t * S + s) * D + d_base;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v = as_stored<T>(r_s * load(streams, pos + j) + w_s * u[k][j]);
                val[k][j] = v;
                dot = fmaf(v, rvec[k][j], dot);
            }
        }
        const float total = block_sum_256(dot, smem);
        const float scale = (ablit_pos_only && total <= 0.0f) ? 0.0f : (ablit_w * total);
        k = 0;
        for (int64_t b = wid; b < n_blk; b += 8, ++k) {
            const int64_t d_base = (b << 7) + (lane << 2);
            const int64_t pos = (t * S + s) * D + d_base;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float out_v = (scale != 0.0f) ? fmaf(-scale, rvec[k][j], val[k][j]) : val[k][j];
                store(streams, pos + j, out_v);
            }
        }
        if (s + 1 < S) __syncthreads();
    }
}

}  // namespace

void wide_residual_read_rmsnorm(const void *streams, const float *read_logit, const float *norm_w, void *out,
                                int64_t T, int64_t S, int64_t D, float eps, Act act, hipStream_t stream,
                                const float *read_logit2, const float *norm_w2, void *out2) {
    if (T <= 0) return;
    FAF_CHECK(S >= 1 && D >= 1, "wide_residual_read_rmsnorm: invalid S/D");
    const bool dual = (out2 != nullptr);
    if (dual) FAF_CHECK(read_logit2 != nullptr && norm_w2 != nullptr, "wide_residual_read_rmsnorm: dual null ptr");
    if (act == Act::BF16) {
        if (dual) {
            hipLaunchKernelGGL((wide_residual_read_rmsnorm_kernel<uint16_t, true>), dim3((unsigned)T), dim3(256), 0,
                               stream, static_cast<const uint16_t *>(streams), read_logit, norm_w,
                               static_cast<uint16_t *>(out), T, S, D, eps, read_logit2, norm_w2,
                               static_cast<uint16_t *>(out2));
        } else {
            hipLaunchKernelGGL((wide_residual_read_rmsnorm_kernel<uint16_t, false>), dim3((unsigned)T), dim3(256), 0,
                               stream, static_cast<const uint16_t *>(streams), read_logit, norm_w,
                               static_cast<uint16_t *>(out), T, S, D, eps, nullptr, nullptr, nullptr);
        }
    } else {
        if (dual) {
            hipLaunchKernelGGL((wide_residual_read_rmsnorm_kernel<float, true>), dim3((unsigned)T), dim3(256), 0,
                               stream, static_cast<const float *>(streams), read_logit, norm_w,
                               static_cast<float *>(out), T, S, D, eps, read_logit2, norm_w2,
                               static_cast<float *>(out2));
        } else {
            hipLaunchKernelGGL((wide_residual_read_rmsnorm_kernel<float, false>), dim3((unsigned)T), dim3(256), 0,
                               stream, static_cast<const float *>(streams), read_logit, norm_w,
                               static_cast<float *>(out), T, S, D, eps, nullptr, nullptr, nullptr);
        }
    }
    FAF_HIP_CHECK(hipGetLastError(), "wide_residual_read_rmsnorm launch");
}

void wide_residual_read_rmsnorm_fwht128_in_f16(const void *streams, const float *read_logit, const float *norm_w,
                                               const float *su, void *out_act, uint16_t *out_rot_f16, int64_t T,
                                               int64_t S, int64_t D, float eps, Act act, hipStream_t stream,
                                               const float *read_logit2, const float *norm_w2, void *out_act2) {
    if (T <= 0) return;
    FAF_CHECK(S >= 1 && D >= 1, "wide_residual_read_rmsnorm_fwht128_in_f16: invalid S/D");
    const bool dual = (out_act2 != nullptr);
    if (dual) {
        FAF_CHECK(read_logit2 != nullptr && norm_w2 != nullptr,
                    "wide_residual_read_rmsnorm_fwht128_in_f16: dual null ptr");
    }
    if (S <= 4 && (D % 128) == 0 && D <= 4096) {
        if (act == Act::BF16) {
            if (dual) {
                hipLaunchKernelGGL((wide_residual_read_rmsnorm_fwht128_in_f16_kernel<uint16_t, true>), dim3((unsigned)T),
                                   dim3(256), 0, stream, static_cast<const uint16_t *>(streams), read_logit, norm_w,
                                   su, static_cast<uint16_t *>(out_act), out_rot_f16, T, S, D, eps, read_logit2,
                                   norm_w2, static_cast<uint16_t *>(out_act2));
            } else {
                hipLaunchKernelGGL((wide_residual_read_rmsnorm_fwht128_in_f16_kernel<uint16_t, false>),
                                   dim3((unsigned)T), dim3(256), 0, stream, static_cast<const uint16_t *>(streams),
                                   read_logit, norm_w, su, static_cast<uint16_t *>(out_act), out_rot_f16, T, S, D, eps,
                                   nullptr, nullptr, nullptr);
            }
        } else {
            if (dual) {
                hipLaunchKernelGGL((wide_residual_read_rmsnorm_fwht128_in_f16_kernel<float, true>), dim3((unsigned)T),
                                   dim3(256), 0, stream, static_cast<const float *>(streams), read_logit, norm_w, su,
                                   static_cast<float *>(out_act), out_rot_f16, T, S, D, eps, read_logit2, norm_w2,
                                   static_cast<float *>(out_act2));
            } else {
                hipLaunchKernelGGL((wide_residual_read_rmsnorm_fwht128_in_f16_kernel<float, false>), dim3((unsigned)T),
                                   dim3(256), 0, stream, static_cast<const float *>(streams), read_logit, norm_w, su,
                                   static_cast<float *>(out_act), out_rot_f16, T, S, D, eps, nullptr, nullptr, nullptr);
            }
        }
        FAF_HIP_CHECK(hipGetLastError(), "wide_residual_read_rmsnorm_fwht128_in_f16 launch");
    } else {
        FAF_CHECK(out_act != nullptr, "wide_residual_read_rmsnorm_fwht128_in_f16: fallback needs out_act");
        wide_residual_read_rmsnorm(streams, read_logit, norm_w, out_act, T, S, D, eps, act, stream, read_logit2,
                                   norm_w2, out_act2);
        fwht128_in_f16(out_act, su, out_rot_f16, T, D, act, stream);
    }
}

template <typename T, bool kFwhtOut>
__launch_bounds__(256) FAF_CUMODE __global__
void wide_residual_write_ablit_r3_kernel(T *__restrict__ streams, const float *__restrict__ y_rot,
                                         const float *__restrict__ sv, const T *__restrict__ update,
                                         const T *__restrict__ extra_update, const float *__restrict__ write_logit,
                                         const float *__restrict__ retention_logit, float max_forget, int64_t T_len,
                                         int64_t S, int64_t D, const float *__restrict__ ablit_r, float ablit_w,
                                         bool ablit_pos_only) {
    __shared__ float smem0[8];
    __shared__ float smem1[8];
    __shared__ float smem2[8];
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= T_len) return;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t n_blk = D >> 7;
    const float *r0 = ablit_r;
    const float *r1 = ablit_r + D;
    const float *r2 = ablit_r + 2 * D;

    float u[4][4];
    int k = 0;
    for (int64_t b = wid; b < n_blk; b += 8, ++k) {
        const int64_t d_base = (b << 7) + (lane << 2);
        const int64_t off = t * D + d_base;
        if constexpr (kFwhtOut) {
            const float4 y4 = *reinterpret_cast<const float4 *>(y_rot + off);
            float v0 = y4.x, v1 = y4.y, v2 = y4.z, v3 = y4.w;
            fwht128_wave(v0, v1, v2, v3, lane);
            v0 *= kInvSqrt128;
            v1 *= kInvSqrt128;
            v2 *= kInvSqrt128;
            v3 *= kInvSqrt128;
            if (sv != nullptr) {
                const float4 sv4 = *reinterpret_cast<const float4 *>(sv + d_base);
                v0 *= sv4.x;
                v1 *= sv4.y;
                v2 *= sv4.z;
                v3 *= sv4.w;
            }
            u[k][0] = as_stored<T>(v0);
            u[k][1] = as_stored<T>(v1);
            u[k][2] = as_stored<T>(v2);
            u[k][3] = as_stored<T>(v3);
        } else {
            u[k][0] = load(update, off + 0);
            u[k][1] = load(update, off + 1);
            u[k][2] = load(update, off + 2);
            u[k][3] = load(update, off + 3);
        }
        if (extra_update != nullptr) {
            u[k][0] = as_stored<T>(u[k][0] + load(extra_update, off + 0));
            u[k][1] = as_stored<T>(u[k][1] + load(extra_update, off + 1));
            u[k][2] = as_stored<T>(u[k][2] + load(extra_update, off + 2));
            u[k][3] = as_stored<T>(u[k][3] + load(extra_update, off + 3));
        }
    }

    for (int64_t s = 0; s < S; ++s) {
        const float w_s = as_stored<T>(2.0f * sigmoid_f32(write_logit[s]));
        const float r_s = as_stored<T>(1.0f - max_forget * sigmoid_f32(-retention_logit[s]));
        float val[4][4];
        float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f;
        k = 0;
        for (int64_t b = wid; b < n_blk; b += 8, ++k) {
            const int64_t d_base = (b << 7) + (lane << 2);
            const int64_t pos = (t * S + s) * D + d_base;
            const float4 f0 = *reinterpret_cast<const float4 *>(r0 + d_base);
            const float4 f1 = *reinterpret_cast<const float4 *>(r1 + d_base);
            const float4 f2 = *reinterpret_cast<const float4 *>(r2 + d_base);
            const float c0[4] = {f0.x, f0.y, f0.z, f0.w};
            const float c1[4] = {f1.x, f1.y, f1.z, f1.w};
            const float c2[4] = {f2.x, f2.y, f2.z, f2.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v = as_stored<T>(r_s * load(streams, pos + j) + w_s * u[k][j]);
                val[k][j] = v;
                dot0 = fmaf(v, c0[j], dot0);
                dot1 = fmaf(v, c1[j], dot1);
                dot2 = fmaf(v, c2[j], dot2);
            }
        }
        dot0 = wave32_sum(dot0);
        dot1 = wave32_sum(dot1);
        dot2 = wave32_sum(dot2);
        if (lane == 0) {
            smem0[wid] = dot0;
            smem1[wid] = dot1;
            smem2[wid] = dot2;
        }
        __syncthreads();
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            t0 += smem0[w];
            t1 += smem1[w];
            t2 += smem2[w];
        }
        const float sc0 = (ablit_pos_only && t0 <= 0.0f) ? 0.0f : (ablit_w * t0);
        const float sc1 = (ablit_pos_only && t1 <= 0.0f) ? 0.0f : (ablit_w * t1);
        const float sc2 = (ablit_pos_only && t2 <= 0.0f) ? 0.0f : (ablit_w * t2);
        k = 0;
        for (int64_t b = wid; b < n_blk; b += 8, ++k) {
            const int64_t d_base = (b << 7) + (lane << 2);
            const int64_t pos = (t * S + s) * D + d_base;
            const float4 f0 = *reinterpret_cast<const float4 *>(r0 + d_base);
            const float4 f1 = *reinterpret_cast<const float4 *>(r1 + d_base);
            const float4 f2 = *reinterpret_cast<const float4 *>(r2 + d_base);
            const float c0[4] = {f0.x, f0.y, f0.z, f0.w};
            const float c1[4] = {f1.x, f1.y, f1.z, f1.w};
            const float c2[4] = {f2.x, f2.y, f2.z, f2.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float out_v = val[k][j];
                out_v = fmaf(-sc0, c0[j], out_v);
                out_v = fmaf(-sc1, c1[j], out_v);
                out_v = fmaf(-sc2, c2[j], out_v);
                store(streams, pos + j, out_v);
            }
        }
        if (s + 1 < S) __syncthreads();
    }
}

void wide_residual_write(void *streams, const void *update, const void *extra_update, const float *write_logit,
                         const float *retention_logit, float max_forget, int64_t T, int64_t S, int64_t D, Act act,
                         hipStream_t stream, const float *ablit_r, float ablit_w, bool ablit_pos_only,
                         int ablit_rank) {
    if (T <= 0) return;
    if (ablit_r != nullptr && ablit_w != 0.0f && S <= 4 && (D % 128) == 0 && D <= 4096) {
        if (ablit_rank == 3) {
            if (act == Act::BF16) {
                hipLaunchKernelGGL((wide_residual_write_ablit_r3_kernel<uint16_t, false>), dim3((unsigned)T), dim3(256),
                                   0, stream, static_cast<uint16_t *>(streams), nullptr, nullptr,
                                   static_cast<const uint16_t *>(update), static_cast<const uint16_t *>(extra_update),
                                   write_logit, retention_logit, max_forget, T, S, D, ablit_r, ablit_w, ablit_pos_only);
            } else {
                hipLaunchKernelGGL((wide_residual_write_ablit_r3_kernel<float, false>), dim3((unsigned)T), dim3(256), 0,
                                   stream, static_cast<float *>(streams), nullptr, nullptr,
                                   static_cast<const float *>(update), static_cast<const float *>(extra_update),
                                   write_logit, retention_logit, max_forget, T, S, D, ablit_r, ablit_w, ablit_pos_only);
            }
        } else if (act == Act::BF16) {
            hipLaunchKernelGGL((wide_residual_write_ablit_kernel<uint16_t, false>), dim3((unsigned)T), dim3(256), 0,
                               stream, static_cast<uint16_t *>(streams), nullptr, nullptr,
                               static_cast<const uint16_t *>(update), static_cast<const uint16_t *>(extra_update),
                               write_logit, retention_logit, max_forget, T, S, D, ablit_r, ablit_w, ablit_pos_only);
        } else {
            hipLaunchKernelGGL((wide_residual_write_ablit_kernel<float, false>), dim3((unsigned)T), dim3(256), 0,
                               stream, static_cast<float *>(streams), nullptr, nullptr,
                               static_cast<const float *>(update), static_cast<const float *>(extra_update),
                               write_logit, retention_logit, max_forget, T, S, D, ablit_r, ablit_w, ablit_pos_only);
        }
        FAF_HIP_CHECK(hipGetLastError(), "wide_residual_write_ablit launch");
        return;
    }
    if (act == Act::BF16) {
        const int64_t total = ((D % 8) == 0 && S <= 8) ? (T * (D / 8)) : (T * D);
        const dim3 grid(static_cast<unsigned>((total + 255) / 256));
        hipLaunchKernelGGL(wide_residual_write_kernel<uint16_t>, grid, dim3(256), 0, stream,
                           static_cast<uint16_t *>(streams), static_cast<const uint16_t *>(update),
                           static_cast<const uint16_t *>(extra_update), write_logit, retention_logit, max_forget, T, S,
                           D);
    } else {
        const int64_t total = T * D;
        const dim3 grid(static_cast<unsigned>((total + 255) / 256));
        hipLaunchKernelGGL(wide_residual_write_kernel<float>, grid, dim3(256), 0, stream,
                           static_cast<float *>(streams), static_cast<const float *>(update),
                           static_cast<const float *>(extra_update), write_logit, retention_logit, max_forget, T, S, D);
    }
    FAF_HIP_CHECK(hipGetLastError(), "wide_residual_write launch");
}

void fwht128_out_wide_residual_write(void *streams, const float *y_rot, const float *sv, const void *extra_update,
                                     const float *write_logit, const float *retention_logit, float max_forget,
                                     int64_t T, int64_t S, int64_t D, Act act, hipStream_t stream,
                                     const float *ablit_r, float ablit_w, bool ablit_pos_only, int ablit_rank) {
    if (T <= 0) return;
    FAF_CHECK((D % 128) == 0 && S >= 1, "fwht128_out_wide_residual_write: invalid S/D");
    if (ablit_r != nullptr && ablit_w != 0.0f && S <= 4 && D <= 4096) {
        if (ablit_rank == 3) {
            if (act == Act::BF16) {
                hipLaunchKernelGGL((wide_residual_write_ablit_r3_kernel<uint16_t, true>), dim3((unsigned)T), dim3(256),
                                   0, stream, static_cast<uint16_t *>(streams), y_rot, sv, nullptr,
                                   static_cast<const uint16_t *>(extra_update), write_logit, retention_logit,
                                   max_forget, T, S, D, ablit_r, ablit_w, ablit_pos_only);
            } else {
                hipLaunchKernelGGL((wide_residual_write_ablit_r3_kernel<float, true>), dim3((unsigned)T), dim3(256), 0,
                                   stream, static_cast<float *>(streams), y_rot, sv, nullptr,
                                   static_cast<const float *>(extra_update), write_logit, retention_logit, max_forget,
                                   T, S, D, ablit_r, ablit_w, ablit_pos_only);
            }
        } else if (act == Act::BF16) {
            hipLaunchKernelGGL((wide_residual_write_ablit_kernel<uint16_t, true>), dim3((unsigned)T), dim3(256), 0,
                               stream, static_cast<uint16_t *>(streams), y_rot, sv, nullptr,
                               static_cast<const uint16_t *>(extra_update), write_logit, retention_logit, max_forget,
                               T, S, D, ablit_r, ablit_w, ablit_pos_only);
        } else {
            hipLaunchKernelGGL((wide_residual_write_ablit_kernel<float, true>), dim3((unsigned)T), dim3(256), 0, stream,
                               static_cast<float *>(streams), y_rot, sv, nullptr,
                               static_cast<const float *>(extra_update), write_logit, retention_logit, max_forget, T,
                               S, D, ablit_r, ablit_w, ablit_pos_only);
        }
        FAF_HIP_CHECK(hipGetLastError(), "fwht128_out_wide_residual_write_ablit launch");
        return;
    }
    const dim3 grid(static_cast<unsigned>(((D / 128) + 3) / 4), static_cast<unsigned>(T));
    if (act == Act::BF16) {
        hipLaunchKernelGGL(fwht128_out_wide_residual_write_kernel<uint16_t>, grid, dim3(128), 0, stream,
                           static_cast<uint16_t *>(streams), y_rot, sv, static_cast<const uint16_t *>(extra_update),
                           write_logit, retention_logit, max_forget, T, S, D);
    } else {
        hipLaunchKernelGGL(fwht128_out_wide_residual_write_kernel<float>, grid, dim3(128), 0, stream,
                           static_cast<float *>(streams), y_rot, sv, static_cast<const float *>(extra_update),
                           write_logit, retention_logit, max_forget, T, S, D);
    }
    FAF_HIP_CHECK(hipGetLastError(), "fwht128_out_wide_residual_write launch");
}

template <bool kDual, int kMaxK, bool PackOut = false, int StreamMode = 0, typename Update = uint16_t>
__launch_bounds__(256) FAF_CUMODE __global__
void wide_residual_write_read_rmsnorm_fwht128_in_f16_bf16_kernel(
    uint16_t *__restrict__ streams, const Update *__restrict__ update, const Update *__restrict__ extra_or_sv,
    const float *__restrict__ write_logit, const float *__restrict__ retention_logit, float max_forget,
    const float *__restrict__ read_logit, const float *__restrict__ norm_w, const float *__restrict__ su,
    uint16_t *__restrict__ out_act, uint16_t *__restrict__ out_rot_f16, int64_t T_len, int64_t S, int64_t D,
    float eps, const float *__restrict__ read_logit2, const float *__restrict__ norm_w2,
    uint16_t *__restrict__ out_act2) {
    __shared__ float smem[8];
    __shared__ float smem2[8];
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int64_t R_pad = PackOut ? ((T_len + 15) & ~int64_t(15)) : T_len;
    if (t >= T_len) {
        if constexpr (PackOut) {
            if (t < R_pad) {
                const int wid = threadIdx.x >> 5;
                const int lane = threadIdx.x & 31;
                const int64_t n_blk = D >> 7;
                for (int64_t b = wid; b < n_blk; b += 8) {
                    const int64_t d_base = (b << 7) + (lane << 2);
                    const int64_t kb = d_base >> 4;
                    *reinterpret_cast<uint64_t *>(out_rot_f16 + (kb * R_pad + t) * 16 + (d_base & 15)) = 0ULL;
                }
            }
        }
        return;
    }

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t n_blk = D >> 7;

    float w_s[4], r_s[4], f_s[4];
    float f2_s[kDual ? 4 : 1];
    for (int64_t s = 0; s < S; ++s) {
        w_s[s] = as_stored<uint16_t>(2.0f * sigmoid_f32(write_logit[s]));
        r_s[s] = as_stored<uint16_t>(1.0f - max_forget * sigmoid_f32(-retention_logit[s]));
        f_s[s] = as_stored<uint16_t>(sigmoid_f32(read_logit[s]));
        if constexpr (kDual) f2_s[s] = as_stored<uint16_t>(sigmoid_f32(read_logit2[s]));
    }

    float mr[kMaxK][4];
    float mr2[kDual ? kMaxK : 1][kDual ? 4 : 1];
    float sq_sum = 0.0f;
    float sq_sum2 = 0.0f;
    int k = 0;
    for (int64_t b = wid; b < n_blk; b += 8) {
        const int64_t d_base = (b << 7) + (lane << 2);
        const int64_t u_off = t * D + d_base;
        float u0, u1, u2, u3;
        if constexpr (std::is_same_v<Update, float>) {
            const float4 u = rotated_update<uint16_t>(update, extra_or_sv, u_off, d_base, lane);
            u0 = u.x; u1 = u.y; u2 = u.z; u3 = u.w;
        } else {
            const uint2 u_in = *reinterpret_cast<const uint2 *>(update + u_off);
            u0 = bf16_bits_to_f32((uint16_t)u_in.x);
            u1 = bf16_bits_to_f32((uint16_t)(u_in.x >> 16));
            u2 = bf16_bits_to_f32((uint16_t)u_in.y);
            u3 = bf16_bits_to_f32((uint16_t)(u_in.y >> 16));
            if (extra_or_sv != nullptr) {
                const uint2 ex = *reinterpret_cast<const uint2 *>(extra_or_sv + u_off);
                u0 = as_stored<uint16_t>(u0 + bf16_bits_to_f32((uint16_t)ex.x));
                u1 = as_stored<uint16_t>(u1 + bf16_bits_to_f32((uint16_t)(ex.x >> 16)));
                u2 = as_stored<uint16_t>(u2 + bf16_bits_to_f32((uint16_t)ex.y));
                u3 = as_stored<uint16_t>(u3 + bf16_bits_to_f32((uint16_t)(ex.y >> 16)));
            }
        }

        float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
        float n0 = 0.0f, n1 = 0.0f, n2 = 0.0f, n3 = 0.0f;
        for (int64_t s = 0; s < S; ++s) {
            uint2 *sp = reinterpret_cast<uint2 *>(streams + (t * S + s) * D + d_base);
            uint2 sv;
            if constexpr (StreamMode == 1) {
                using u32x2 = uint32_t __attribute__((ext_vector_type(2)));
                const u32x2 tv = __builtin_nontemporal_load(reinterpret_cast<const u32x2 *>(sp));
                sv = make_uint2(tv[0], tv[1]);
            } else {
                sv = *sp;
            }
            const uint16_t b0 = f32_to_bf16_bits(r_s[s] * bf16_bits_to_f32((uint16_t)sv.x) + w_s[s] * u0);
            const uint16_t b1 = f32_to_bf16_bits(r_s[s] * bf16_bits_to_f32((uint16_t)(sv.x >> 16)) + w_s[s] * u1);
            const uint16_t b2 = f32_to_bf16_bits(r_s[s] * bf16_bits_to_f32((uint16_t)sv.y) + w_s[s] * u2);
            const uint16_t b3 = f32_to_bf16_bits(r_s[s] * bf16_bits_to_f32((uint16_t)(sv.y >> 16)) + w_s[s] * u3);
            const uint2 ov = {(uint32_t)b0 | ((uint32_t)b1 << 16), (uint32_t)b2 | ((uint32_t)b3 << 16)};
            if constexpr (StreamMode >= 1) {
                using u32x2 = uint32_t __attribute__((ext_vector_type(2)));
                __builtin_nontemporal_store(u32x2{ov.x, ov.y}, reinterpret_cast<u32x2 *>(sp));
            } else {
                *sp = ov;
            }
            const float s0 = bf16_bits_to_f32(b0);
            const float s1 = bf16_bits_to_f32(b1);
            const float s2 = bf16_bits_to_f32(b2);
            const float s3 = bf16_bits_to_f32(b3);
            m0 += f_s[s] * s0; m1 += f_s[s] * s1; m2 += f_s[s] * s2; m3 += f_s[s] * s3;
            if constexpr (kDual) {
                n0 += f2_s[s] * s0; n1 += f2_s[s] * s1; n2 += f2_s[s] * s2; n3 += f2_s[s] * s3;
            }
        }
        m0 = as_stored<uint16_t>(m0); m1 = as_stored<uint16_t>(m1);
        m2 = as_stored<uint16_t>(m2); m3 = as_stored<uint16_t>(m3);
        mr[k][0] = m0; mr[k][1] = m1; mr[k][2] = m2; mr[k][3] = m3;
        sq_sum = (((sq_sum + m0 * m0) + m1 * m1) + m2 * m2) + m3 * m3;
        if constexpr (kDual) {
            n0 = as_stored<uint16_t>(n0); n1 = as_stored<uint16_t>(n1);
            n2 = as_stored<uint16_t>(n2); n3 = as_stored<uint16_t>(n3);
            mr2[k][0] = n0; mr2[k][1] = n1; mr2[k][2] = n2; mr2[k][3] = n3;
            sq_sum2 = (((sq_sum2 + n0 * n0) + n1 * n1) + n2 * n2) + n3 * n3;
        }
        ++k;
    }

    const float mean_sq = block_sum_256(sq_sum, smem) / static_cast<float>(D);
    const float inv = rsqrtf(mean_sq + eps);
    const float inv2 = kDual ? rsqrtf(block_sum_256(sq_sum2, smem2) / static_cast<float>(D) + eps) : 0.0f;

    k = 0;
    for (int64_t b = wid; b < n_blk; b += 8) {
        const int64_t d_base = (b << 7) + (lane << 2);
        const float4 nw4 = *reinterpret_cast<const float4 *>(norm_w + d_base);
        const uint16_t b0 = f32_to_bf16_bits(mr[k][0] * inv * nw4.x);
        const uint16_t b1 = f32_to_bf16_bits(mr[k][1] * inv * nw4.y);
        const uint16_t b2 = f32_to_bf16_bits(mr[k][2] * inv * nw4.z);
        const uint16_t b3 = f32_to_bf16_bits(mr[k][3] * inv * nw4.w);
        if (out_act != nullptr) {
            *reinterpret_cast<uint2 *>(out_act + t * D + d_base) = {
                (uint32_t)b0 | ((uint32_t)b1 << 16), (uint32_t)b2 | ((uint32_t)b3 << 16)};
        }
        float v0 = bf16_bits_to_f32(b0);
        float v1 = bf16_bits_to_f32(b1);
        float v2 = bf16_bits_to_f32(b2);
        float v3 = bf16_bits_to_f32(b3);
        if constexpr (kDual) {
            const float4 nw2_4 = *reinterpret_cast<const float4 *>(norm_w2 + d_base);
            *reinterpret_cast<uint2 *>(out_act2 + t * D + d_base) = {
                (uint32_t)f32_to_bf16_bits(mr2[k][0] * inv2 * nw2_4.x) |
                    ((uint32_t)f32_to_bf16_bits(mr2[k][1] * inv2 * nw2_4.y) << 16),
                (uint32_t)f32_to_bf16_bits(mr2[k][2] * inv2 * nw2_4.z) |
                    ((uint32_t)f32_to_bf16_bits(mr2[k][3] * inv2 * nw2_4.w) << 16)};
        }
        if (su != nullptr) {
            const float4 suf = *reinterpret_cast<const float4 *>(su + d_base);
            v0 *= suf.x; v1 *= suf.y; v2 *= suf.z; v3 *= suf.w;
        }
        fwht128_wave(v0, v1, v2, v3, lane);
        const uint64_t packed =
            static_cast<uint64_t>(fwht_f32_to_f16(v0 * kInvSqrt128)) |
            (static_cast<uint64_t>(fwht_f32_to_f16(v1 * kInvSqrt128)) << 16) |
            (static_cast<uint64_t>(fwht_f32_to_f16(v2 * kInvSqrt128)) << 32) |
            (static_cast<uint64_t>(fwht_f32_to_f16(v3 * kInvSqrt128)) << 48);
        if constexpr (PackOut) {
            const int64_t kb = d_base >> 4;
            *reinterpret_cast<uint64_t *>(out_rot_f16 + (kb * R_pad + t) * 16 + (d_base & 15)) = packed;
        } else {
            *reinterpret_cast<uint64_t *>(out_rot_f16 + t * D + d_base) = packed;
        }
        ++k;
    }
}

bool try_ht4_residual_to_ffn(void *streams, const float *y_rot, const float *sv, const float *write_logit,
                             const float *retention_logit, float max_forget, const float *read_logit,
                             const float *norm_w, const float *su, uint16_t *out_rot_f16, int64_t T, int64_t S,
                             int64_t D, float eps, Act act, hipStream_t stream) {
    if (act != Act::BF16 || T < 1 || T > 16 || S != 3 || D <= 0 || D > 3072 || D % 128 != 0) return false;
    hipLaunchKernelGGL((wide_residual_write_read_rmsnorm_fwht128_in_f16_bf16_kernel<false, 3, false, 0, float>),
                       dim3((unsigned)T), dim3(256), 0, stream, static_cast<uint16_t *>(streams), y_rot, sv, write_logit,
                       retention_logit, max_forget, read_logit, norm_w, su, nullptr, out_rot_f16, T, S, D, eps,
                       nullptr, nullptr, nullptr);
    FAF_HIP_CHECK(hipGetLastError(), "try_ht4_residual_to_ffn launch");
    return true;
}

void wide_residual_write_read_rmsnorm_fwht128_in_f16(
    void *streams, const void *update, const void *extra_update, const float *write_logit,
    const float *retention_logit, float max_forget, const float *read_logit, const float *norm_w, const float *su,
    void *out_act, uint16_t *out_rot_f16, int64_t T, int64_t S, int64_t D, float eps, Act act, hipStream_t stream,
    const float *read_logit2, const float *norm_w2, void *out_act2, bool pack_out) {
    if (T <= 0) return;
    const bool dual = (read_logit2 != nullptr && norm_w2 != nullptr && out_act2 != nullptr);
    const bool fast_ok = (act == Act::BF16 && S >= 1 && S <= 4 && (D % 128) == 0 && D <= 4096);
    if (fast_ok) {
        const bool do_pack = pack_out;
        const dim3 grid(static_cast<unsigned>(do_pack ? ((T + 15) & ~int64_t(15)) : T));
        auto launch = [&](auto kmax_c, auto pack_c) {
            constexpr int kMaxK = decltype(kmax_c)::value;
            constexpr bool kPack = decltype(pack_c)::value;
            if (dual) {
                hipLaunchKernelGGL((wide_residual_write_read_rmsnorm_fwht128_in_f16_bf16_kernel<true, kMaxK, kPack>),
                                   grid, dim3(256), 0, stream, static_cast<uint16_t *>(streams),
                                   static_cast<const uint16_t *>(update), static_cast<const uint16_t *>(extra_update),
                                   write_logit, retention_logit, max_forget, read_logit, norm_w, su,
                                   static_cast<uint16_t *>(out_act), out_rot_f16, T, S, D, eps, read_logit2, norm_w2,
                                   static_cast<uint16_t *>(out_act2));
            } else {
                hipLaunchKernelGGL((wide_residual_write_read_rmsnorm_fwht128_in_f16_bf16_kernel<false, kMaxK, kPack>),
                                   grid, dim3(256), 0, stream, static_cast<uint16_t *>(streams),
                                   static_cast<const uint16_t *>(update), static_cast<const uint16_t *>(extra_update),
                                   write_logit, retention_logit, max_forget, read_logit, norm_w, su,
                                   static_cast<uint16_t *>(out_act), out_rot_f16, T, S, D, eps, nullptr, nullptr,
                                   nullptr);
            }
        };
        if (D <= 3072) {
            if (do_pack) {
                auto launch_sm = [&](auto sm_c) {
                    constexpr int kSM = decltype(sm_c)::value;
                    if (dual) {
                        hipLaunchKernelGGL((wide_residual_write_read_rmsnorm_fwht128_in_f16_bf16_kernel<true, 3, true, kSM>),
                                           grid, dim3(256), 0, stream, static_cast<uint16_t *>(streams),
                                           static_cast<const uint16_t *>(update), static_cast<const uint16_t *>(extra_update),
                                           write_logit, retention_logit, max_forget, read_logit, norm_w, su,
                                           static_cast<uint16_t *>(out_act), out_rot_f16, T, S, D, eps, read_logit2, norm_w2,
                                           static_cast<uint16_t *>(out_act2));
                    } else {
                        hipLaunchKernelGGL((wide_residual_write_read_rmsnorm_fwht128_in_f16_bf16_kernel<false, 3, true, kSM>),
                                           grid, dim3(256), 0, stream, static_cast<uint16_t *>(streams),
                                           static_cast<const uint16_t *>(update), static_cast<const uint16_t *>(extra_update),
                                           write_logit, retention_logit, max_forget, read_logit, norm_w, su,
                                           static_cast<uint16_t *>(out_act), out_rot_f16, T, S, D, eps, nullptr, nullptr,
                                           nullptr);
                    }
                };
                if (T >= 2048) launch_sm(std::integral_constant<int, 1>{});
                else launch_sm(std::integral_constant<int, 0>{});
            } else {
                launch(std::integral_constant<int, 3>{}, std::false_type{});
            }
        } else {
            if (do_pack) launch(std::integral_constant<int, 4>{}, std::true_type{});
            else launch(std::integral_constant<int, 4>{}, std::false_type{});
        }
        FAF_HIP_CHECK(hipGetLastError(), "wide_residual_write_read_rmsnorm_fwht128_in_f16 launch");
        return;
    }
    FAF_CHECK(!pack_out, "wide_residual_write_read_rmsnorm_fwht128_in_f16: pack_out requires fast BF16 kernel");
    wide_residual_write(streams, update, extra_update, write_logit, retention_logit, max_forget, T, S, D, act, stream);
    wide_residual_read_rmsnorm_fwht128_in_f16(streams, read_logit, norm_w, su, out_act, out_rot_f16, T, S, D, eps, act,
                                              stream, read_logit2, norm_w2, out_act2);
}

}  // namespace faf::kernels
