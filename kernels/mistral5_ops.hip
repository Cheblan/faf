#include "kernels/mistral5_ops.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/fwht.hpp"
#include "kernels/fwht_device.hpp"
#include "kernels/math_utils.hpp"
#include "kernels/wmma.hpp"

#include <cfloat>

namespace strix::kernels {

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
    return smem[0];
}

template <typename T>
__launch_bounds__(256) STRIX_CUMODE __global__
void wide_residual_read_rmsnorm_kernel(const T *__restrict__ streams, const float *__restrict__ read_logit,
                                       const float *__restrict__ norm_w, T *__restrict__ out, int64_t T_len, int64_t S,
                                       int64_t D, float eps) {
    __shared__ float smem[8];
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= T_len) return;

    if constexpr (sizeof(T) == 2) {
        if (S <= 4 && D <= 4096 && (D % 8) == 0) {
            __shared__ float s_f[4];
            if (threadIdx.x < S) s_f[threadIdx.x] = as_stored<T>(sigmoid_f32(read_logit[threadIdx.x]));
            __syncthreads();
            float mr_buf[16];
            float sq_sum = 0.0f;
            int n_blk = 0;
            for (int64_t d8 = threadIdx.x; d8 < (D / 8); d8 += blockDim.x) {
                const int64_t d = d8 * 8;
                float mix[8] = {};
                for (int64_t s = 0; s < S; ++s) {
                    const float fs = s_f[s];
                    const uint4 u = *reinterpret_cast<const uint4 *>(streams + (t * S + s) * D + d);
                    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        mix[i * 2 + 0] += fs * __uint_as_float(w[i] << 16);
                        mix[i * 2 + 1] += fs * __uint_as_float(w[i] & 0xFFFF0000u);
                    }
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float mr = as_stored<T>(mix[i]);
                    mr_buf[n_blk * 8 + i] = mr;
                    sq_sum += mr * mr;
                }
                ++n_blk;
            }
            const float mean_sq = block_sum_256(sq_sum, smem) / static_cast<float>(D);
            const float inv = rsqrtf(mean_sq + eps);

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
                ++idx_b;
            }
            return;
        }
    }
    if (S <= 4 && D <= 4096) {
        float f[4];
        for (int64_t s = 0; s < S; ++s) {
            f[s] = as_stored<T>(sigmoid_f32(read_logit[s]));
        }
        float mr_buf[16];
        float sq_sum = 0.0f;
        int n_elem = 0;
        for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
            float mix = 0.0f;
            for (int64_t s = 0; s < S; ++s) {
                mix += f[s] * load(streams, (t * S + s) * D + d);
            }
            const float mr = as_stored<T>(mix);
            mr_buf[n_elem++] = mr;
            sq_sum += mr * mr;
        }
        const float mean_sq = block_sum_256(sq_sum, smem) / static_cast<float>(D);
        const float inv = rsqrtf(mean_sq + eps);

        int idx = 0;
        for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
            store(out, t * D + d, mr_buf[idx++] * inv * norm_w[d]);
        }
        return;
    }

    float sq_sum = 0.0f;
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
        float mix = 0.0f;
        for (int64_t s = 0; s < S; ++s) {
            const float f = as_stored<T>(sigmoid_f32(read_logit[s]));
            mix += f * load(streams, (t * S + s) * D + d);
        }
        const float mr = as_stored<T>(mix);
        sq_sum += mr * mr;
    }
    const float mean_sq = block_sum_256(sq_sum, smem) / static_cast<float>(D);
    const float inv = rsqrtf(mean_sq + eps);

    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
        float mix = 0.0f;
        for (int64_t s = 0; s < S; ++s) {
            const float f = as_stored<T>(sigmoid_f32(read_logit[s]));
            mix += f * load(streams, (t * S + s) * D + d);
        }
        const float mr = as_stored<T>(mix);
        store(out, t * D + d, mr * inv * norm_w[d]);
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

template <typename T>
__launch_bounds__(256) __global__
void clamped_relu2_kernel(const T *__restrict__ x, T *__restrict__ out, int64_t N, float clamp_scale) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float v = load(x, i);
    const float c = clamp_scale * tanhf(v / clamp_scale);
    const float r = fmaxf(0.0f, c);
    store(out, i, r * r);
}

template <typename T>
__launch_bounds__(256) STRIX_CUMODE __global__
void wide_residual_read_rmsnorm_fwht128_in_f16_kernel(const T *__restrict__ streams,
                                                      const float *__restrict__ read_logit,
                                                      const float *__restrict__ norm_w, const float *__restrict__ su,
                                                      T *__restrict__ out_act, uint16_t *__restrict__ out_rot_f16,
                                                      int64_t T_len, int64_t S, int64_t D, float eps) {
    __shared__ float smem[8];
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= T_len) return;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t n_blk = D >> 7;

    float f[4];
    for (int64_t s = 0; s < S; ++s) {
        f[s] = as_stored<T>(sigmoid_f32(read_logit[s]));
    }

    float mr[4][4];
    float sq_sum = 0.0f;
    int k = 0;
    for (int64_t b = wid; b < n_blk; b += 8) {
        const int64_t d_base = (b << 7) + (lane << 2);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float mix = 0.0f;
            for (int64_t s = 0; s < S; ++s) {
                mix += f[s] * load(streams, (t * S + s) * D + d_base + j);
            }
            const float mval = as_stored<T>(mix);
            mr[k][j] = mval;
            sq_sum += mval * mval;
        }
        ++k;
    }

    const float mean_sq = block_sum_256(sq_sum, smem) / static_cast<float>(D);
    const float inv = rsqrtf(mean_sq + eps);

    k = 0;
    for (int64_t b = wid; b < n_blk; b += 8) {
        const int64_t d_base = (b << 7) + (lane << 2);
        float v0 = mr[k][0] * inv * norm_w[d_base + 0];
        float v1 = mr[k][1] * inv * norm_w[d_base + 1];
        float v2 = mr[k][2] * inv * norm_w[d_base + 2];
        float v3 = mr[k][3] * inv * norm_w[d_base + 3];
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
__launch_bounds__(32) STRIX_CUMODE __global__
void fwht128_out_clamped_relu2_fwht128_in_f16_kernel(const float *__restrict__ y_rot, const float *__restrict__ sv,
                                                     const float *__restrict__ next_su,
                                                     uint16_t *__restrict__ out_rot_f16, int64_t M, int64_t N,
                                                     float clamp_scale) {
    const int64_t b = static_cast<int64_t>(blockIdx.x);
    const int64_t m = static_cast<int64_t>(blockIdx.y);
    if (m >= M) return;

    const int lane = threadIdx.x & 31;
    const int64_t d_base = (b << 7) + (lane << 2);
    const int64_t off = m * N + d_base;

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

    auto act_fn = [&](float x) {
        x = as_stored<T>(x);
        const float c = clamp_scale * tanhf(x / clamp_scale);
        const float r = fmaxf(0.0f, c);
        return as_stored<T>(r * r);
    };
    v0 = act_fn(v0);
    v1 = act_fn(v1);
    v2 = act_fn(v2);
    v3 = act_fn(v3);

    if (next_su != nullptr) {
        const float4 su4 = *reinterpret_cast<const float4 *>(next_su + d_base);
        v0 *= su4.x;
        v1 *= su4.y;
        v2 *= su4.z;
        v3 *= su4.w;
    }
    fwht128_wave(v0, v1, v2, v3, lane);
    const uint64_t packed =
        static_cast<uint64_t>(fwht_f32_to_f16(v0 * kInvSqrt128)) |
        (static_cast<uint64_t>(fwht_f32_to_f16(v1 * kInvSqrt128)) << 16) |
        (static_cast<uint64_t>(fwht_f32_to_f16(v2 * kInvSqrt128)) << 32) |
        (static_cast<uint64_t>(fwht_f32_to_f16(v3 * kInvSqrt128)) << 48);
    *reinterpret_cast<uint64_t *>(out_rot_f16 + off) = packed;
}

template <typename T>
__launch_bounds__(32) STRIX_CUMODE __global__
void fwht128_out_wide_residual_write_kernel(T *__restrict__ streams, const float *__restrict__ y_rot,
                                            const float *__restrict__ sv, const T *__restrict__ extra_update,
                                            const float *__restrict__ write_logit,
                                            const float *__restrict__ retention_logit, float max_forget, int64_t T_len,
                                            int64_t S, int64_t D) {
    const int64_t b = static_cast<int64_t>(blockIdx.x);
    const int64_t t = static_cast<int64_t>(blockIdx.y);
    if (t >= T_len) return;

    const int lane = threadIdx.x & 31;
    const int64_t d_base = (b << 7) + (lane << 2);
    const int64_t off = t * D + d_base;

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

    float u0 = as_stored<T>(v0);
    float u1 = as_stored<T>(v1);
    float u2 = as_stored<T>(v2);
    float u3 = as_stored<T>(v3);
    if (extra_update != nullptr) {
        u0 = as_stored<T>(u0 + load(extra_update, off + 0));
        u1 = as_stored<T>(u1 + load(extra_update, off + 1));
        u2 = as_stored<T>(u2 + load(extra_update, off + 2));
        u3 = as_stored<T>(u3 + load(extra_update, off + 3));
    }

    for (int64_t s = 0; s < S; ++s) {
        const float w = as_stored<T>(2.0f * sigmoid_f32(write_logit[s]));
        const float r = as_stored<T>(1.0f - max_forget * sigmoid_f32(-retention_logit[s]));
        const int64_t pos = (t * S + s) * D + d_base;
        store(streams, pos + 0, r * load(streams, pos + 0) + w * u0);
        store(streams, pos + 1, r * load(streams, pos + 1) + w * u1);
        store(streams, pos + 2, r * load(streams, pos + 2) + w * u2);
        store(streams, pos + 3, r * load(streams, pos + 3) + w * u3);
    }
}

__launch_bounds__(32) __global__
void sigmoid_bias_router_topk_wave32_kernel(const float *__restrict__ logits, const float *__restrict__ bias,
                                            int32_t *__restrict__ topk_ids, float *__restrict__ topk_weights,
                                            int64_t T_len, int64_t K, float routed_scale) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= T_len) return;

    const int lane = threadIdx.x;
    const float *row = logits + t * 512;
    float sc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int e = lane + i * 32;
        sc[i] = sigmoid_f32(row[e]) + bias[e];
    }

    int32_t sel_id[16];
    float sel_w[16];
    float w_sum = 0.0f;
    for (int64_t k = 0; k < K; ++k) {
        float best_v = -FLT_MAX;
        int32_t best_i = 0x7fffffff;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float v = sc[i];
            const int32_t e = lane + i * 32;
            if (v > best_v || (v == best_v && e < best_i)) {
                best_v = v;
                best_i = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best_v, off, 32);
            const int32_t oi = __shfl_xor(best_i, off, 32);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if ((best_i & 31) == lane) {
            sc[best_i >> 5] = -FLT_MAX;
        }
        if (lane == 0) {
            const float w = sigmoid_f32(row[best_i]);
            sel_id[k] = best_i;
            sel_w[k] = w;
            w_sum += w;
        }
    }

    if (lane == 0) {
        const float inv = (w_sum > 0.0f) ? (routed_scale / w_sum) : 0.0f;
        for (int64_t k = 0; k < K; ++k) {
            topk_ids[t * K + k] = sel_id[k];
            topk_weights[t * K + k] = sel_w[k] * inv;
        }
    }
}

__launch_bounds__(256) __global__
void sigmoid_bias_router_topk_kernel(const float *__restrict__ logits, const float *__restrict__ bias,
                                     int32_t *__restrict__ topk_ids, float *__restrict__ topk_weights, int64_t T_len,
                                     int64_t E, int64_t K, float routed_scale) {
    __shared__ float s_scores[512];
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= T_len) return;

    const float *row = logits + t * E;
    for (int64_t e = threadIdx.x; e < E; e += blockDim.x) {
        s_scores[e] = sigmoid_f32(row[e]) + bias[e];
    }
    __syncthreads();

    float w_sum = 0.0f;
    for (int64_t k = 0; k < K; ++k) {
        float best_v = -FLT_MAX;
        int32_t best_i = 0x7fffffff;
        for (int64_t e = threadIdx.x; e < E; e += blockDim.x) {
            const float v = s_scores[e];
            if (v > best_v || (v == best_v && static_cast<int32_t>(e) < best_i)) {
                best_v = v;
                best_i = static_cast<int32_t>(e);
            }
        }
        // Wave reduce
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down(best_v, off, 32);
            const int32_t oi = __shfl_down(best_i, off, 32);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        const int lane = threadIdx.x & 31;
        const int wid = threadIdx.x >> 5;
        if (lane == 0) {
            s_val[wid] = best_v;
            s_idx[wid] = best_i;
        }
        __syncthreads();
        if (wid == 0) {
            float bv = (lane < 8) ? s_val[lane] : -FLT_MAX;
            int32_t bi = (lane < 8) ? s_idx[lane] : 0x7fffffff;
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down(bv, off, 32);
                const int32_t oi = __shfl_down(bi, off, 32);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                s_idx[0] = bi;
                s_scores[bi] = -FLT_MAX;
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            const int32_t chosen = s_idx[0];
            const float w = sigmoid_f32(row[chosen]);
            topk_ids[t * K + k] = chosen;
            topk_weights[t * K + k] = w;
            w_sum += w;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        const float inv = (w_sum > 0.0f) ? (routed_scale / w_sum) : 0.0f;
        for (int64_t k = 0; k < K; ++k) {
            topk_weights[t * K + k] *= inv;
        }
    }
}

template <typename Tin, typename Tout>
__launch_bounds__(256) __global__
void layernorm_kernel(const Tin *__restrict__ x, const float *__restrict__ w, const float *__restrict__ b,
                      Tout *__restrict__ out, int64_t T_len, int64_t D, float eps) {
    __shared__ float smem[8];
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= T_len) return;

    float sum = 0.0f;
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) sum += load(x, t * D + d);
    const float mean = block_sum_256(sum, smem) / static_cast<float>(D);

    float var_sum = 0.0f;
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
        const float df = load(x, t * D + d) - mean;
        var_sum += df * df;
    }
    const float inv = rsqrtf(block_sum_256(var_sum, smem) / static_cast<float>(D) + eps);

    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
        const float norm = (load(x, t * D + d) - mean) * inv;
        store(out, t * D + d, norm * w[d] + b[d]);
    }
}

template <typename T>
__launch_bounds__(256) __global__
void copy_kv_mqa_kernel(const T *__restrict__ k_in, const T *__restrict__ v_in, T *__restrict__ k_cache,
                        T *__restrict__ v_cache, int64_t T_len, int64_t pos0, int64_t D) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = T_len * D;
    if (idx >= total) return;
    const int64_t t = idx / D;
    const int64_t d = idx - t * D;
    k_cache[(pos0 + t) * D + d] = k_in[idx];
    v_cache[(pos0 + t) * D + d] = v_in[idx];
}

template <typename T>
__launch_bounds__(256) __global__
void dsa_indexer_scores_coalesced_kernel(const T *__restrict__ q_idx, const T *__restrict__ k_cache,
                                         const float *__restrict__ w_idx, float *__restrict__ scores, int64_t scores_ld,
                                         int64_t T_len, int64_t pos0, int64_t H_idx, int64_t D_idx, int64_t topk,
                                         float weights_scale) {
    constexpr int kQT = 8;
    __shared__ __align__(16) float s_q[kQT * 8 * 128];  // up to 8 queries x 8 heads x 128 = 32 KiB
    __shared__ float s_w[kQT * 8];
    const int64_t q0 = static_cast<int64_t>(blockIdx.y) * kQT;
    const int64_t n_qt = (T_len - q0 < kQT) ? (T_len - q0) : kQT;
    if (n_qt <= 0) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int k_in_w = lane >> 4;   // 0 or 1 (2 keys per wave)
    const int k_lane = lane & 15;   // 0..15 (8 dims per lane)
    const int64_t s = static_cast<int64_t>(blockIdx.x) * 16 + wid * 2 + k_in_w;
    const int64_t p_max = pos0 + q0 + n_qt - 1;

    for (int idx = tid; idx < n_qt * H_idx * D_idx; idx += blockDim.x) {
        s_q[idx] = load(q_idx, q0 * H_idx * D_idx + idx);
    }
    for (int idx = tid; idx < n_qt * H_idx; idx += blockDim.x) {
        s_w[idx] = w_idx[q0 * H_idx + idx] * weights_scale;
    }
    __syncthreads();

    if (s > p_max) return;

    float k_reg[8];
    const T *kp = k_cache + s * D_idx + k_lane * 8;
    if constexpr (sizeof(T) == 2) {
        const uint4 u = *reinterpret_cast<const uint4 *>(kp);
        const uint32_t w4[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            k_reg[j * 2 + 0] = __uint_as_float(w4[j] << 16);
            k_reg[j * 2 + 1] = __uint_as_float(w4[j] & 0xFFFF0000u);
        }
    } else {
        const float4 f0 = *reinterpret_cast<const float4 *>(kp);
        const float4 f1 = *reinterpret_cast<const float4 *>(kp + 4);
        k_reg[0] = f0.x; k_reg[1] = f0.y; k_reg[2] = f0.z; k_reg[3] = f0.w;
        k_reg[4] = f1.x; k_reg[5] = f1.y; k_reg[6] = f1.z; k_reg[7] = f1.w;
    }

    for (int64_t qt = 0; qt < n_qt; ++qt) {
        const int64_t p = pos0 + q0 + qt;
        if (p + 1 <= topk || s > p) continue;
        float sc = 0.0f;
        for (int64_t h = 0; h < H_idx; ++h) {
            const float *qp = s_q + (qt * H_idx + h) * D_idx + k_lane * 8;
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) dot += qp[i] * k_reg[i];
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
            sc += s_w[qt * H_idx + h] * fmaxf(0.0f, dot);
        }
        if (k_lane == 0) scores[(q0 + qt) * scores_ld + s] = sc;
    }
}

__launch_bounds__(128) __global__
void dsa_indexer_scores_wmma_kernel(const uint16_t *__restrict__ q_idx, const uint16_t *__restrict__ k_cache,
                                    const float *__restrict__ w_idx, float *__restrict__ scores, int64_t scores_ld,
                                    int64_t T_len, int64_t pos0, int64_t H_idx, int64_t topk, float weights_scale) {
    const int64_t k0 = static_cast<int64_t>(blockIdx.x) * 64;
    const int64_t t0 = static_cast<int64_t>(blockIdx.y) * 16;
    const int n_tok = static_cast<int>((T_len - t0 < 16) ? (T_len - t0) : 16);
    if (n_tok <= 0) return;
    const int64_t p_max = pos0 + t0 + n_tok - 1;
    if (p_max + 1 <= topk || k0 > p_max) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    alignas(16) __shared__ uint16_t s_K[64][136];
    alignas(16) __shared__ uint16_t s_Q[16][136];
    __shared__ float s_w[16][8];

    // Load K[64, 128] into s_K[64][136] (each wave loads 16 keys: 1 key per step, 16 lanes x 8 BF16s)
    for (int k_off = 0; k_off < 16; ++k_off) {
        const int kj = wid * 16 + k_off;
        const int64_t s = k0 + kj;
        uint4 val = {0, 0, 0, 0};
        if (s <= p_max && lane < 16) {
            val = *reinterpret_cast<const uint4 *>(k_cache + s * 128 + lane * 8);
        }
        if (lane < 16) *reinterpret_cast<uint4 *>(&s_K[kj][lane * 8]) = val;
    }
    for (int idx = tid; idx < n_tok * H_idx; idx += 128) {
        const int qt = idx / H_idx;
        const int h = idx - qt * H_idx;
        s_w[qt][h] = w_idx[(t0 + qt) * H_idx + h] * weights_scale;
    }

    wmma_f32x8 acc_total = {};
    for (int64_t h = 0; h < H_idx; ++h) {
        for (int idx = tid; idx < 16 * 16; idx += 128) {
            const int qt = idx >> 4;
            const int d8 = (idx & 15) * 8;
            uint4 val = {0, 0, 0, 0};
            if (qt < n_tok) {
                val = *reinterpret_cast<const uint4 *>(q_idx + ((t0 + qt) * H_idx + h) * 128 + d8);
            }
            *reinterpret_cast<uint4 *>(&s_Q[qt][d8]) = val;
        }
        lds_barrier();

        wmma_f32x8 dot = {};
#pragma unroll
        for (int k = 0; k < 128; k += 16) {
            dot = wmma_bf16(wmma_load_rows_a16(&s_Q[0][k], 136),
                            wmma_load_rows_a16(&s_K[wid * 16][k], 136), dot);
        }
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int qt = wmma_c_row(v);
            if (qt < n_tok) acc_total[v] += s_w[qt][h] * fmaxf(0.0f, dot[v]);
        }
        lds_barrier();
    }

    const int64_t s = k0 + wid * 16 + (lane & 15);
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const int qt = wmma_c_row(v);
        if (qt < n_tok) {
            const int64_t p = pos0 + t0 + qt;
            if (p + 1 > topk && s <= p) scores[(t0 + qt) * scores_ld + s] = acc_total[v];
        }
    }
}

__device__ __forceinline__ uint16_t float_to_ordered_u16(float f) {
    const uint32_t b = __float_as_uint(f);
    const uint32_t ord = (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
    return static_cast<uint16_t>(ord >> 16);
}

// Single-block 2-pass 8-bit radix select (256 bins, 4x fewer passes than 4-bit).
__launch_bounds__(256) __global__
void dsa_topk_select_kernel(const float *__restrict__ scores, int64_t scores_ld, int32_t *__restrict__ topk_out,
                            int64_t T_len, int64_t pos0, int64_t topk) {
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_hi_bucket;
    __shared__ int32_t s_rem;
    __shared__ uint32_t s_cutoff;
    __shared__ int32_t s_total_hi;
    __shared__ int32_t s_wsum_hi[8];
    __shared__ int32_t s_woff_hi[8];
    __shared__ int32_t s_wsum_tie[8];
    __shared__ int32_t s_woff_tie[8];

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= T_len) return;
    const int64_t p = pos0 + t;
    const int64_t P = p + 1;
    int32_t *out_row = topk_out + t * topk;

    if (P <= topk) {
        for (int64_t j = threadIdx.x; j < topk; j += blockDim.x) {
            out_row[j] = (j < P) ? static_cast<int32_t>(j) : -1;
        }
        return;
    }

    const float *sc_row = scores + t * scores_ld;
    // Pass 1: high byte (bits 8..15)
    s_hist[threadIdx.x] = 0u;
    __syncthreads();
    for (int64_t s = threadIdx.x; s < P; s += blockDim.x) {
        const uint16_t key = float_to_ordered_u16(sc_row[s]);
        atomicAdd(&s_hist[key >> 8], 1u);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int32_t rem = static_cast<int32_t>(topk);
        uint32_t hb = 0u;
        for (int b = 255; b >= 0; --b) {
            const int32_t c = static_cast<int32_t>(s_hist[b]);
            if (c >= rem) {
                hb = static_cast<uint32_t>(b);
                break;
            }
            rem -= c;
        }
        s_hi_bucket = hb;
        s_rem = rem;
    }
    __syncthreads();

    // Pass 2: low byte (bits 0..7) within s_hi_bucket
    const uint32_t hb = s_hi_bucket;
    s_hist[threadIdx.x] = 0u;
    __syncthreads();
    for (int64_t s = threadIdx.x; s < P; s += blockDim.x) {
        const uint16_t key = float_to_ordered_u16(sc_row[s]);
        if ((key >> 8) == hb) {
            atomicAdd(&s_hist[key & 0xFFu], 1u);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int32_t rem = s_rem;
        uint32_t lb = 0u;
        for (int b = 255; b >= 0; --b) {
            const int32_t c = static_cast<int32_t>(s_hist[b]);
            if (c >= rem) {
                lb = static_cast<uint32_t>(b);
                break;
            }
            rem -= c;
        }
        s_cutoff = (hb << 8) | lb;
        s_total_hi = 0;
    }
    __syncthreads();

    const uint32_t cutoff = s_cutoff;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t rb = (P * tid) / 256;
    const int64_t re = (P * (tid + 1)) / 256;

    int32_t c_hi = 0, c_tie = 0;
    for (int64_t s = rb; s < re; ++s) {
        const uint16_t key = float_to_ordered_u16(sc_row[s]);
        if (key > cutoff) ++c_hi;
        else if (key == cutoff) ++c_tie;
    }

    const int32_t off_hi = topk_block_excl_scan(c_hi, lane, warp, s_wsum_hi, s_woff_hi);
    const int32_t off_tie = topk_block_excl_scan(c_tie, lane, warp, s_wsum_tie, s_woff_tie);
    if (tid == 255) s_total_hi = off_hi + c_hi;
    __syncthreads();

    const int32_t total_hi = s_total_hi;
    const int32_t ties_needed = static_cast<int32_t>(topk) - total_hi;
    int32_t pos_hi = off_hi;
    int32_t pos_tie = off_tie;
    for (int64_t s = rb; s < re; ++s) {
        const uint16_t key = float_to_ordered_u16(sc_row[s]);
        if (key > cutoff) {
            if (pos_hi < static_cast<int32_t>(topk)) out_row[pos_hi] = static_cast<int32_t>(s);
            ++pos_hi;
        } else if (key == cutoff) {
            if (pos_tie < ties_needed && (total_hi + pos_tie) < static_cast<int32_t>(topk)) {
                out_row[total_hi + pos_tie] = static_cast<int32_t>(s);
            }
            ++pos_tie;
        }
    }
    for (int64_t j = total_hi + ((ties_needed > 0) ? ties_needed : 0) + tid; j < topk; j += blockDim.x) {
        out_row[j] = -1;
    }
}

// Multi-block parallel 2-pass 8-bit radix select for long contexts (inspired by kyojin dsa_topk_par).
constexpr int kTopkParNbMax = 64;
constexpr int kTopkOffHi = 0;
constexpr int kTopkOffLo = 256;
constexpr int kTopkOffState = 512;  // [0]=hi_bucket, [1]=count_above, [2]=cutoff, [3]=ties_needed
constexpr int kTopkOffCntHi = 516;
constexpr int kTopkOffCntTie = kTopkOffCntHi + kTopkParNbMax;
constexpr int kTopkOffSelOff = kTopkOffCntTie + kTopkParNbMax;
constexpr int kTopkOffTieOff = kTopkOffSelOff + kTopkParNbMax;
constexpr int kTopkOffTicket = kTopkOffTieOff + kTopkParNbMax;
constexpr int kTopkWsRow = kTopkOffTicket + 1;

__device__ __forceinline__ bool topk_take_ticket(int32_t *ticket, int nb) {
    __shared__ bool last_s;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last_s = (atomicAdd(ticket, 1) == nb - 1);
    __syncthreads();
    if (!last_s) return false;
    __threadfence();
    if (threadIdx.x == 0) *ticket = 0;
    return true;
}

__device__ __forceinline__ int32_t topk_block_excl_scan(int32_t v, int lane, int warp, int32_t *warp_sums,
                                                        int32_t *warp_offs) {
    int32_t incl = v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int32_t add = __shfl_up(incl, off, 32);
        if (lane >= off) incl += add;
    }
    if (lane == 31) warp_sums[warp] = incl;
    __syncthreads();
    if (warp == 0) {
        int32_t wv = (lane < 8) ? warp_sums[lane] : 0;
        const int32_t orig = wv;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int32_t add = __shfl_up(wv, off, 32);
            if (lane >= off) wv += add;
        }
        if (lane < 8) warp_offs[lane] = wv - orig;
    }
    __syncthreads();
    return warp_offs[warp] + incl - v;
}

__launch_bounds__(256) __global__
void dsa_topk_par_hi_kernel(const float *__restrict__ scores, int64_t scores_ld, int32_t *__restrict__ ws,
                            int64_t T_len, int64_t pos0, int64_t topk, int nb) {
    __shared__ int32_t s_hist[256];
    const int64_t t = static_cast<int64_t>(blockIdx.y);
    if (t >= T_len) return;
    const int64_t P = pos0 + t + 1;
    if (P <= topk) return;
    const int blk = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    int32_t *w = ws + t * kTopkWsRow;

    s_hist[tid] = 0;
    __syncthreads();

    const int64_t lo = (P * blk) / nb;
    const int64_t hi = (P * (blk + 1)) / nb;
    const float *sc_row = scores + t * scores_ld;
    for (int64_t s = lo + tid; s < hi; s += 256) {
        atomicAdd(&s_hist[float_to_ordered_u16(sc_row[s]) >> 8], 1);
    }
    __syncthreads();

    if (s_hist[tid] != 0) atomicAdd(&w[kTopkOffHi + tid], s_hist[tid]);

    if (topk_take_ticket(&w[kTopkOffTicket], nb) && tid == 0) {
        int32_t total = 0;
        int32_t hb = 0;
        for (int b = 255; b >= 0; --b) {
            const int32_t c = w[kTopkOffHi + b];
            if (total + c >= topk) {
                hb = b;
                break;
            }
            total += c;
        }
        w[kTopkOffState + 0] = hb;
        w[kTopkOffState + 1] = total;
    }
}

__launch_bounds__(256) __global__
void dsa_topk_par_lo_kernel(const float *__restrict__ scores, int64_t scores_ld, int32_t *__restrict__ ws,
                            int64_t T_len, int64_t pos0, int64_t topk, int nb) {
    __shared__ int32_t s_hist[256];
    const int64_t t = static_cast<int64_t>(blockIdx.y);
    if (t >= T_len) return;
    const int64_t P = pos0 + t + 1;
    if (P <= topk) return;
    const int blk = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    int32_t *w = ws + t * kTopkWsRow;
    const uint32_t hb = static_cast<uint32_t>(w[kTopkOffState + 0]);

    s_hist[tid] = 0;
    __syncthreads();

    const int64_t lo = (P * blk) / nb;
    const int64_t hi = (P * (blk + 1)) / nb;
    const float *sc_row = scores + t * scores_ld;
    for (int64_t s = lo + tid; s < hi; s += 256) {
        const uint16_t key = float_to_ordered_u16(sc_row[s]);
        if ((key >> 8) == hb) atomicAdd(&s_hist[key & 0xFFu], 1);
    }
    __syncthreads();

    if (s_hist[tid] != 0) atomicAdd(&w[kTopkOffLo + tid], s_hist[tid]);

    if (topk_take_ticket(&w[kTopkOffTicket], nb) && tid == 0) {
        const int32_t target = static_cast<int32_t>(topk) - w[kTopkOffState + 1];
        int32_t total = 0;
        int32_t lb = 0;
        for (int b = 255; b >= 0; --b) {
            const int32_t c = w[kTopkOffLo + b];
            if (total + c >= target) {
                lb = b;
                break;
            }
            total += c;
        }
        w[kTopkOffState + 2] = static_cast<int32_t>((hb << 8) | static_cast<uint32_t>(lb));
        w[kTopkOffState + 3] = target - total;
    }
}

__launch_bounds__(256) __global__
void dsa_topk_par_count_kernel(const float *__restrict__ scores, int64_t scores_ld, int32_t *__restrict__ ws,
                               int32_t *__restrict__ topk_out, int64_t T_len, int64_t pos0, int64_t topk, int nb) {
    __shared__ int32_t s_hi_cnt;
    __shared__ int32_t s_tie_cnt;
    const int64_t t = static_cast<int64_t>(blockIdx.y);
    if (t >= T_len) return;
    const int64_t P = pos0 + t + 1;
    if (P <= topk) return;
    const int blk = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    int32_t *w = ws + t * kTopkWsRow;
    const uint16_t cutoff = static_cast<uint16_t>(w[kTopkOffState + 2]);

    if (tid == 0) {
        s_hi_cnt = 0;
        s_tie_cnt = 0;
    }
    __syncthreads();

    const int64_t lo = (P * blk) / nb;
    const int64_t hi = (P * (blk + 1)) / nb;
    const float *sc_row = scores + t * scores_ld;
    int32_t c_hi = 0, c_tie = 0;
    for (int64_t s = lo + tid; s < hi; s += 256) {
        const uint16_t key = float_to_ordered_u16(sc_row[s]);
        if (key > cutoff) ++c_hi;
        else if (key == cutoff) ++c_tie;
    }
    if (c_hi) atomicAdd(&s_hi_cnt, c_hi);
    if (c_tie) atomicAdd(&s_tie_cnt, c_tie);
    __syncthreads();

    if (tid == 0) {
        w[kTopkOffCntHi + blk] = s_hi_cnt;
        w[kTopkOffCntTie + blk] = s_tie_cnt;
    }

    if (topk_take_ticket(&w[kTopkOffTicket], nb) && tid == 0) {
        int32_t ties_rem = w[kTopkOffState + 3];
        int32_t sel_off = 0;
        int32_t tie_off = 0;
        for (int b = 0; b < nb; ++b) {
            const int32_t bh = w[kTopkOffCntHi + b];
            const int32_t bt = w[kTopkOffCntTie + b];
            const int32_t admit_t = (bt < ties_rem) ? bt : ties_rem;
            w[kTopkOffSelOff + b] = sel_off;
            w[kTopkOffTieOff + b] = tie_off;
            sel_off += bh + admit_t;
            tie_off += admit_t;
            ties_rem -= admit_t;
        }
        int32_t *out_row = topk_out + t * topk;
        for (int64_t j = sel_off; j < topk; ++j) out_row[j] = -1;
    }
}

__launch_bounds__(256) __global__
void dsa_topk_par_write_kernel(const float *__restrict__ scores, int64_t scores_ld, const int32_t *__restrict__ ws,
                               int32_t *__restrict__ topk_out, int64_t T_len, int64_t pos0, int64_t topk, int nb) {
    __shared__ int32_t s_wsum_hi[8];
    __shared__ int32_t s_woff_hi[8];
    __shared__ int32_t s_wsum_tie[8];
    __shared__ int32_t s_woff_tie[8];
    const int64_t t = static_cast<int64_t>(blockIdx.y);
    if (t >= T_len) return;
    const int64_t P = pos0 + t + 1;
    if (P <= topk) {
        if (static_cast<int>(blockIdx.x) == 0) {
            int32_t *out_row = topk_out + t * topk;
            for (int64_t j = threadIdx.x; j < topk; j += 256) {
                out_row[j] = (j < P) ? static_cast<int32_t>(j) : -1;
            }
        }
        return;
    }
    const int blk = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int32_t *w = ws + t * kTopkWsRow;

    const uint16_t cutoff = static_cast<uint16_t>(w[kTopkOffState + 2]);
    const int32_t ties_needed = w[kTopkOffState + 3];
    const int32_t sel_base = w[kTopkOffSelOff + blk];
    const int32_t tie_base = w[kTopkOffTieOff + blk];

    const int64_t lo = (P * blk) / nb;
    const int64_t hi = (P * (blk + 1)) / nb;
    const int64_t span = hi - lo;
    const int64_t rb = lo + (span * tid) / 256;
    const int64_t re = lo + (span * (tid + 1)) / 256;

    const float *sc_row = scores + t * scores_ld;
    int32_t c_hi = 0, c_tie = 0;
    for (int64_t s = rb; s < re; ++s) {
        const uint16_t key = float_to_ordered_u16(sc_row[s]);
        if (key > cutoff) ++c_hi;
        else if (key == cutoff) ++c_tie;
    }

    const int32_t off_hi = topk_block_excl_scan(c_hi, lane, warp, s_wsum_hi, s_woff_hi);
    const int32_t off_tie = topk_block_excl_scan(c_tie, lane, warp, s_wsum_tie, s_woff_tie);

    int32_t *out_row = topk_out + t * topk;
    int32_t pos_hi = off_hi;
    int32_t pos_tie = off_tie;
    const int32_t total_hi_in_blk = w[kTopkOffCntHi + blk];
    for (int64_t s = rb; s < re; ++s) {
        const uint16_t key = float_to_ordered_u16(sc_row[s]);
        if (key > cutoff) {
            out_row[sel_base + pos_hi++] = static_cast<int32_t>(s);
        } else if (key == cutoff) {
            if (tie_base + pos_tie < ties_needed) {
                out_row[sel_base + total_hi_in_blk + pos_tie] = static_cast<int32_t>(s);
            }
            ++pos_tie;
        }
    }
}

constexpr int kDsaSplits = 8;

template <typename T>
__launch_bounds__(32) __global__
void dsa_mqa_attention_kernel(const T *__restrict__ q, const T *__restrict__ k_cache, const T *__restrict__ v_cache,
                              const int32_t *__restrict__ topk_idx, T *__restrict__ out, int64_t T_len, int64_t pos0,
                              int64_t Hq, int64_t D, int64_t topk, float scale) {
    // 1 Wave32 per (t, h), D = 256 -> lane owns 8 contiguous dims [lane*8 .. lane*8+7] for coalesced uint4 loads!
    const int lane = threadIdx.x & 31;
    const int64_t h = static_cast<int64_t>(blockIdx.x);
    const int64_t t = static_cast<int64_t>(blockIdx.y);
    if (h >= Hq || t >= T_len) return;

    const T *q_ptr = q + (t * Hq + h) * D + lane * 8;
    float q_reg[8];
    float acc[8];
    if constexpr (sizeof(T) == 2) {
        const uint4 q4 = *reinterpret_cast<const uint4 *>(q_ptr);
        const uint32_t w4[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            q_reg[j * 2 + 0] = __uint_as_float(w4[j] << 16);
            q_reg[j * 2 + 1] = __uint_as_float(w4[j] & 0xFFFF0000u);
        }
    } else {
        const float4 f0 = *reinterpret_cast<const float4 *>(q_ptr);
        const float4 f1 = *reinterpret_cast<const float4 *>(q_ptr + 4);
        q_reg[0] = f0.x; q_reg[1] = f0.y; q_reg[2] = f0.z; q_reg[3] = f0.w;
        q_reg[4] = f1.x; q_reg[5] = f1.y; q_reg[6] = f1.z; q_reg[7] = f1.w;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

    const int64_t p = pos0 + t;
    const bool sparse = (topk_idx != nullptr) && (p + 1 > topk);
    const int64_t n_keys = sparse ? topk : (p + 1);
    const int32_t *idx_row = sparse ? (topk_idx + t * topk) : nullptr;

    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    for (int64_t j = 0; j < n_keys; ++j) {
        const int64_t s = sparse ? static_cast<int64_t>(idx_row[j]) : j;
        if (s < 0 || s > p) continue;
        const T *k_ptr = k_cache + s * D + lane * 8;
        const T *v_ptr = v_cache + s * D + lane * 8;

        float dot = 0.0f;
        float v_reg[8];
        if constexpr (sizeof(T) == 2) {
            const uint4 k4 = *reinterpret_cast<const uint4 *>(k_ptr);
            const uint4 v4 = *reinterpret_cast<const uint4 *>(v_ptr);
            const uint32_t kw[4] = {k4.x, k4.y, k4.z, k4.w};
            const uint32_t vw[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                dot += q_reg[i * 2 + 0] * __uint_as_float(kw[i] << 16);
                dot += q_reg[i * 2 + 1] * __uint_as_float(kw[i] & 0xFFFF0000u);
                v_reg[i * 2 + 0] = __uint_as_float(vw[i] << 16);
                v_reg[i * 2 + 1] = __uint_as_float(vw[i] & 0xFFFF0000u);
            }
        } else {
            const float4 kf0 = *reinterpret_cast<const float4 *>(k_ptr);
            const float4 kf1 = *reinterpret_cast<const float4 *>(k_ptr + 4);
            const float4 vf0 = *reinterpret_cast<const float4 *>(v_ptr);
            const float4 vf1 = *reinterpret_cast<const float4 *>(v_ptr + 4);
            dot += q_reg[0] * kf0.x + q_reg[1] * kf0.y + q_reg[2] * kf0.z + q_reg[3] * kf0.w +
                   q_reg[4] * kf1.x + q_reg[5] * kf1.y + q_reg[6] * kf1.z + q_reg[7] * kf1.w;
            v_reg[0] = vf0.x; v_reg[1] = vf0.y; v_reg[2] = vf0.z; v_reg[3] = vf0.w;
            v_reg[4] = vf1.x; v_reg[5] = vf1.y; v_reg[6] = vf1.z; v_reg[7] = vf1.w;
        }
        dot = __shfl(wave32_sum(dot) * scale, 0, 32);

        const float m_new = fmaxf(m_i, dot);
        const float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
        const float pv = expf(dot - m_new);
        l_i = l_i * alpha + pv;
        m_i = m_new;

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = acc[i] * alpha + pv * v_reg[i];
        }
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    T *out_ptr = out + (t * Hq + h) * D + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        store(out_ptr, i, acc[i] * inv_l);
    }
}

__launch_bounds__(64) __global__
void dsa_mqa_prefill_wmma_kernel(const uint16_t *__restrict__ q, const uint16_t *__restrict__ k_cache,
                                 const uint16_t *__restrict__ v_cache, const int32_t *__restrict__ topk_idx,
                                 uint16_t *__restrict__ out, int64_t T_len, int64_t pos0, int64_t topk,
                                 float scale) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= T_len) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    constexpr int Bc = 32;
    constexpr int Hq = 16;
    constexpr int D = 256;

    alignas(16) __shared__ uint16_t s_Q[Hq][D];
    alignas(16) __shared__ union {
        alignas(16) uint16_t K[Bc][264];
        alignas(16) uint16_t Vt[D][32];
    } u_kv;
    alignas(16) __shared__ uint16_t s_P[Hq][32];
    __shared__ int32_t s_key_idx[Bc];
    __shared__ float s_m_wave[2][Hq];
    __shared__ float s_l_wave[2][Hq];
    __shared__ float s_m[Hq];
    __shared__ float s_l[Hq];
    __shared__ float s_rescale[Hq];

    // Load Q[t, 0..15, 0..255] coalesced (512 uint4s / 64 threads = 8 uint4s per thread)
    const uint4 *q_src = reinterpret_cast<const uint4 *>(q + t * (Hq * D));
    uint4 *q_dst = reinterpret_cast<uint4 *>(&s_Q[0][0]);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q_dst[tid + i * 64] = q_src[tid + i * 64];
    }
    if (tid < Hq) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
        s_rescale[tid] = 1.0f;
    }

    wmma_f32x8 O_acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int v = 0; v < 8; ++v) O_acc[i][v] = 0.0f;
    }

    const int64_t pos = pos0 + t;
    const bool dense = (topk_idx == nullptr) || (pos < topk);
    const int64_t total_keys = dense ? (pos + 1) : topk;
    const int32_t *t_topk = dense ? nullptr : (topk_idx + t * topk);
    lds_barrier();

    for (int64_t j0 = 0; j0 < total_keys; j0 += Bc) {
        if (tid < Bc) {
            const int64_t idx = j0 + tid;
            int32_t k_pos = -1;
            if (idx < total_keys) {
                const int32_t raw = dense ? static_cast<int32_t>(idx) : t_topk[idx];
                if (raw >= 0 && static_cast<int64_t>(raw) <= pos) k_pos = raw;
            }
            s_key_idx[tid] = k_pos;
        }
        lds_barrier();

        // 1. Load K[32, 256] into u_kv.K[32][264] (each wave loads 16 keys)
        for (int j_off = 0; j_off < 16; ++j_off) {
            const int j = wid * 16 + j_off;
            const int32_t k_pos = s_key_idx[j];
            uint4 val = {0, 0, 0, 0};
            if (k_pos >= 0) {
                val = *reinterpret_cast<const uint4 *>(k_cache + static_cast<int64_t>(k_pos) * D + lane * 8);
            }
            *reinterpret_cast<uint4 *>(&u_kv.K[j][lane * 8]) = val;
        }
        lds_barrier();

        // 2. S_tile = Q @ K^T via WMMA (wave `wid` handles key sub-tile `c = wid`, 16 keys)
        wmma_f32x8 S_acc = {};
#pragma unroll
        for (int k = 0; k < D; k += 16) {
            const wmma_bf16x16 a = wmma_load_rows_a16(&s_Q[0][k], D);
            const wmma_bf16x16 b = wmma_load_rows_a16(&u_kv.K[wid * 16][k], 264);
            S_acc = wmma_bf16(a, b, S_acc);
        }

        const int j_local = wid * 16 + (lane & 15);
        const bool key_valid = (s_key_idx[j_local] >= 0);
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            float sc = key_valid ? (S_acc[v] * scale) : -FLT_MAX;
            S_acc[v] = sc;
            float mx = sc;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                mx = fmaxf(mx, __shfl_xor(mx, off, 32));
            }
            if ((lane & 15) == 0) {
                s_m_wave[wid][2 * v + (lane >> 4)] = mx;
            }
        }
        lds_barrier();

        if (tid < Hq) {
            const float m_old = s_m[tid];
            const float m_new = fmaxf(m_old, fmaxf(s_m_wave[0][tid], s_m_wave[1][tid]));
            s_rescale[tid] = (m_old > -1e30f && m_new > -1e30f) ? expf(m_old - m_new) : 0.0f;
            s_m[tid] = m_new;
        }
        lds_barrier();

#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int row = 2 * v + (lane >> 4);
            const float m_new = s_m[row];
            const float p = (key_valid && m_new > -1e30f) ? expf(S_acc[v] - m_new) : 0.0f;
            s_P[row][j_local] = f32_to_bf16_bits(p);
            float sm = p;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                sm += __shfl_xor(sm, off, 32);
            }
            if ((lane & 15) == 0) {
                s_l_wave[wid][row] = sm;
            }
        }
        lds_barrier();

        if (tid < Hq) {
            s_l[tid] = s_l[tid] * s_rescale[tid] + (s_l_wave[0][tid] + s_l_wave[1][tid]);
        }

        // 4. Load V[32, 256] transposed into u_kv.Vt[256][32]: 4 groups of 8 lanes load 4 keys at once
        const int g = lane >> 3;   // 0..3
        const int l8 = lane & 7;   // 0..7
        for (int j4 = 0; j4 < 4; ++j4) {
            const int j = wid * 16 + j4 * 4 + g;
            const int32_t k_pos = s_key_idx[j];
            for (int d_blk = 0; d_blk < 4; ++d_blk) {
                const int d0 = d_blk * 64 + l8 * 8;
                uint4 val = {0, 0, 0, 0};
                if (k_pos >= 0) {
                    val = *reinterpret_cast<const uint4 *>(v_cache + static_cast<int64_t>(k_pos) * D + d0);
                }
                const uint32_t w[4] = {val.x, val.y, val.z, val.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    u_kv.Vt[d0 + i * 2 + 0][j] = static_cast<uint16_t>(w[i] & 0xFFFFu);
                    u_kv.Vt[d0 + i * 2 + 1][j] = static_cast<uint16_t>(w[i] >> 16);
                }
            }
        }
        lds_barrier();

        // 5. O_acc = rescale * O_acc + P @ V via WMMA (each wave handles 8 D-tiles, ds_read_b128)
#pragma unroll
        for (int dt_i = 0; dt_i < 8; ++dt_i) {
            const int d_tile = wid * 8 + dt_i;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                O_acc[dt_i][v] *= s_rescale[wmma_c_row(v)];
            }
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const wmma_bf16x16 a = wmma_load_rows_a16(&s_P[0][c * 16], 32);
                const wmma_bf16x16 b = wmma_load_rows_a16(&u_kv.Vt[d_tile * 16][c * 16], 32);
                O_acc[dt_i] = wmma_bf16(a, b, O_acc[dt_i]);
            }
        }
        lds_barrier();
    }

#pragma unroll
    for (int dt_i = 0; dt_i < 8; ++dt_i) {
        const int col = (wid * 8 + dt_i) * 16 + (lane & 15);
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int row = wmma_c_row(v);
            const float denom = s_l[row];
            const float val = (denom > 0.0f) ? (O_acc[dt_i][v] / denom) : 0.0f;
            out[(t * Hq + row) * D + col] = f32_to_bf16_bits(val);
        }
    }
}

template <typename T>
__launch_bounds__(32) __global__
void dsa_mqa_split_kernel(const T *__restrict__ q, const T *__restrict__ k_cache, const T *__restrict__ v_cache,
                          const int32_t *__restrict__ topk_idx, float *__restrict__ split_ws, int64_t T_len,
                          int64_t pos0, int64_t Hq, int64_t D, int64_t topk, float scale) {
    const int lane = threadIdx.x & 31;
    const int64_t h = static_cast<int64_t>(blockIdx.x);
    const int64_t t = static_cast<int64_t>(blockIdx.y);
    const int64_t sp = static_cast<int64_t>(blockIdx.z);
    if (h >= Hq || t >= T_len || sp >= kDsaSplits) return;

    const T *q_ptr = q + (t * Hq + h) * D + lane * 8;
    float q_reg[8];
    float acc[8];
    if constexpr (sizeof(T) == 2) {
        const uint4 q4 = *reinterpret_cast<const uint4 *>(q_ptr);
        const uint32_t w4[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            q_reg[j * 2 + 0] = __uint_as_float(w4[j] << 16);
            q_reg[j * 2 + 1] = __uint_as_float(w4[j] & 0xFFFF0000u);
        }
    } else {
        const float4 f0 = *reinterpret_cast<const float4 *>(q_ptr);
        const float4 f1 = *reinterpret_cast<const float4 *>(q_ptr + 4);
        q_reg[0] = f0.x; q_reg[1] = f0.y; q_reg[2] = f0.z; q_reg[3] = f0.w;
        q_reg[4] = f1.x; q_reg[5] = f1.y; q_reg[6] = f1.z; q_reg[7] = f1.w;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

    const int64_t p = pos0 + t;
    const bool sparse = (topk_idx != nullptr) && (p + 1 > topk);
    const int64_t n_keys = sparse ? topk : (p + 1);
    const int32_t *idx_row = sparse ? (topk_idx + t * topk) : nullptr;
    const int64_t j0 = (n_keys * sp) / kDsaSplits;
    const int64_t j1 = (n_keys * (sp + 1)) / kDsaSplits;

    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    for (int64_t j = j0; j < j1; ++j) {
        const int64_t s = sparse ? static_cast<int64_t>(idx_row[j]) : j;
        if (s < 0 || s > p) continue;
        const T *k_ptr = k_cache + s * D + lane * 8;
        const T *v_ptr = v_cache + s * D + lane * 8;

        float dot = 0.0f;
        float v_reg[8];
        if constexpr (sizeof(T) == 2) {
            const uint4 k4 = *reinterpret_cast<const uint4 *>(k_ptr);
            const uint4 v4 = *reinterpret_cast<const uint4 *>(v_ptr);
            const uint32_t kw[4] = {k4.x, k4.y, k4.z, k4.w};
            const uint32_t vw[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                dot += q_reg[i * 2 + 0] * __uint_as_float(kw[i] << 16);
                dot += q_reg[i * 2 + 1] * __uint_as_float(kw[i] & 0xFFFF0000u);
                v_reg[i * 2 + 0] = __uint_as_float(vw[i] << 16);
                v_reg[i * 2 + 1] = __uint_as_float(vw[i] & 0xFFFF0000u);
            }
        } else {
            const float4 kf0 = *reinterpret_cast<const float4 *>(k_ptr);
            const float4 kf1 = *reinterpret_cast<const float4 *>(k_ptr + 4);
            const float4 vf0 = *reinterpret_cast<const float4 *>(v_ptr);
            const float4 vf1 = *reinterpret_cast<const float4 *>(v_ptr + 4);
            dot += q_reg[0] * kf0.x + q_reg[1] * kf0.y + q_reg[2] * kf0.z + q_reg[3] * kf0.w +
                   q_reg[4] * kf1.x + q_reg[5] * kf1.y + q_reg[6] * kf1.z + q_reg[7] * kf1.w;
            v_reg[0] = vf0.x; v_reg[1] = vf0.y; v_reg[2] = vf0.z; v_reg[3] = vf0.w;
            v_reg[4] = vf1.x; v_reg[5] = vf1.y; v_reg[6] = vf1.z; v_reg[7] = vf1.w;
        }
        dot = __shfl(wave32_sum(dot) * scale, 0, 32);

        const float m_new = fmaxf(m_i, dot);
        const float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
        const float pv = expf(dot - m_new);
        l_i = l_i * alpha + pv;
        m_i = m_new;

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = acc[i] * alpha + pv * v_reg[i];
        }
    }

    const int64_t slot = ((t * Hq + h) * kDsaSplits + sp) * (2 + D);
    if (lane == 0) {
        split_ws[slot + 0] = m_i;
        split_ws[slot + 1] = l_i;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        split_ws[slot + 2 + lane * 8 + i] = acc[i];
    }
}

template <typename T>
__launch_bounds__(32) __global__
void dsa_mqa_merge_kernel(const float *__restrict__ split_ws, T *__restrict__ out, int64_t T_len, int64_t Hq,
                          int64_t D) {
    const int lane = threadIdx.x & 31;
    const int64_t h = static_cast<int64_t>(blockIdx.x);
    const int64_t t = static_cast<int64_t>(blockIdx.y);
    if (h >= Hq || t >= T_len) return;

    float m_max = -FLT_MAX;
    const int64_t base = (t * Hq + h) * kDsaSplits * (2 + D);
    for (int sp = 0; sp < kDsaSplits; ++sp) {
        const float l_sp = split_ws[base + sp * (2 + D) + 1];
        if (l_sp > 0.0f) {
            m_max = fmaxf(m_max, split_ws[base + sp * (2 + D) + 0]);
        }
    }

    float l_sum = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int sp = 0; sp < kDsaSplits; ++sp) {
        const int64_t slot = base + sp * (2 + D);
        const float m_sp = split_ws[slot + 0];
        const float l_sp = split_ws[slot + 1];
        if (l_sp <= 0.0f) continue;
        const float w = expf(m_sp - m_max);
        l_sum += w * l_sp;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] += w * split_ws[slot + 2 + lane * 8 + i];
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    T *out_ptr = out + (t * Hq + h) * D + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        store(out_ptr, i, acc[i] * inv_l);
    }
}

template <typename T>
__launch_bounds__(256) __global__
void rmsnorm_standard_kernel(const T *__restrict__ x, const float *__restrict__ w, T *__restrict__ out, int64_t rows,
                             int64_t D, float eps) {
    __shared__ float smem[8];
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;
    float sq_sum = 0.0f;
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = load(x, r * D + d);
        sq_sum += v * v;
    }
    const float inv = rsqrtf(block_sum_256(sq_sum, smem) / static_cast<float>(D) + eps);
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
        store(out, r * D + d, load(x, r * D + d) * inv * w[d]);
    }
}

template <typename T>
__launch_bounds__(256) __global__
void dsa_indexer_weights_proj_kernel(const T *__restrict__ x, const float *__restrict__ w_f32, float *__restrict__ out,
                                     int64_t T_len, int64_t H_idx, int64_t D, float scale) {
    __shared__ float smem[8];
    const int64_t h = static_cast<int64_t>(blockIdx.x);
    const int64_t t = static_cast<int64_t>(blockIdx.y);
    if (h >= H_idx || t >= T_len) return;
    float dot = 0.0f;
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
        dot += load(x, t * D + d) * w_f32[h * D + d];
    }
    const float tot = block_sum_256(dot, smem);
    if (threadIdx.x == 0) out[t * H_idx + h] = tot * scale;
}

template <typename T>
__launch_bounds__(256) __global__
void residual_add_kernel(const T *__restrict__ a, const T *__restrict__ b, T *__restrict__ out, int64_t N) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < N) store(out, i, load(a, i) + load(b, i));
}

template <typename T>
__launch_bounds__(256) __global__
void concat_last_dim_kernel(const T *__restrict__ a, const T *__restrict__ b, T *__restrict__ out, int64_t T_len,
                            int64_t D) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = T_len * 2 * D;
    if (idx >= total) return;
    const int64_t t = idx / (2 * D);
    const int64_t c = idx - t * (2 * D);
    out[idx] = (c < D) ? a[t * D + c] : b[t * D + (c - D)];
}

template <typename T>
__launch_bounds__(256) __global__
void copy_k_idx_kernel(const T *__restrict__ k_in, T *__restrict__ k_cache, int64_t T_len, int64_t pos0, int64_t D) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= T_len * D) return;
    const int64_t t = idx / D;
    const int64_t d = idx - t * D;
    k_cache[(pos0 + t) * D + d] = k_in[idx];
}

template <typename T>
__launch_bounds__(256) __global__
void split_dsa_qkv_and_cache_kernel(const T *__restrict__ qkv, T *__restrict__ q_out, T *__restrict__ k_cache,
                                    T *__restrict__ v_cache, int64_t T_len, int64_t pos0, int64_t q_dim,
                                    int64_t kv_dim) {
    const int64_t row_w = q_dim + 2 * kv_dim;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= T_len * row_w) return;
    const int64_t t = idx / row_w;
    const int64_t c = idx - t * row_w;
    if (c < q_dim) {
        q_out[t * q_dim + c] = qkv[idx];
    } else if (c < q_dim + kv_dim) {
        k_cache[(pos0 + t) * kv_dim + (c - q_dim)] = qkv[idx];
    } else {
        v_cache[(pos0 + t) * kv_dim + (c - q_dim - kv_dim)] = qkv[idx];
    }
}

}  // namespace

void wide_residual_read_rmsnorm(const void *streams, const float *read_logit, const float *norm_w, void *out,
                                int64_t T, int64_t S, int64_t D, float eps, Act act, hipStream_t stream) {
    if (T <= 0) return;
    STRIX_CHECK(S >= 1 && D >= 1, "wide_residual_read_rmsnorm: invalid S/D");
    if (act == Act::BF16) {
        hipLaunchKernelGGL(wide_residual_read_rmsnorm_kernel<uint16_t>, dim3((unsigned)T), dim3(256), 0, stream,
                           static_cast<const uint16_t *>(streams), read_logit, norm_w, static_cast<uint16_t *>(out),
                           T, S, D, eps);
    } else {
        hipLaunchKernelGGL(wide_residual_read_rmsnorm_kernel<float>, dim3((unsigned)T), dim3(256), 0, stream,
                           static_cast<const float *>(streams), read_logit, norm_w, static_cast<float *>(out),
                           T, S, D, eps);
    }
    STRIX_HIP_CHECK(hipGetLastError(), "mistral5_ops launch");
}

void wide_residual_read_rmsnorm_fwht128_in_f16(const void *streams, const float *read_logit, const float *norm_w,
                                               const float *su, void *out_act, uint16_t *out_rot_f16, int64_t T,
                                               int64_t S, int64_t D, float eps, Act act, hipStream_t stream) {
    if (T <= 0) return;
    STRIX_CHECK(S >= 1 && D >= 1, "wide_residual_read_rmsnorm_fwht128_in_f16: invalid S/D");
    if (S <= 4 && (D % 128) == 0 && D <= 4096) {
        if (act == Act::BF16) {
            hipLaunchKernelGGL(wide_residual_read_rmsnorm_fwht128_in_f16_kernel<uint16_t>, dim3((unsigned)T), dim3(256),
                               0, stream, static_cast<const uint16_t *>(streams), read_logit, norm_w, su,
                               static_cast<uint16_t *>(out_act), out_rot_f16, T, S, D, eps);
        } else {
            hipLaunchKernelGGL(wide_residual_read_rmsnorm_fwht128_in_f16_kernel<float>, dim3((unsigned)T), dim3(256), 0,
                               stream, static_cast<const float *>(streams), read_logit, norm_w, su,
                               static_cast<float *>(out_act), out_rot_f16, T, S, D, eps);
        }
        STRIX_HIP_CHECK(hipGetLastError(), "mistral5_ops fused read_rot launch");
    } else {
        STRIX_CHECK(out_act != nullptr, "wide_residual_read_rmsnorm_fwht128_in_f16: fallback needs out_act");
        wide_residual_read_rmsnorm(streams, read_logit, norm_w, out_act, T, S, D, eps, act, stream);
        fwht128_in_f16(out_act, su, out_rot_f16, T, D, act, stream);
    }
}

void wide_residual_write(void *streams, const void *update, const void *extra_update, const float *write_logit,
                         const float *retention_logit, float max_forget, int64_t T, int64_t S, int64_t D, Act act,
                         hipStream_t stream) {
    if (T <= 0) return;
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
    STRIX_HIP_CHECK(hipGetLastError(), "mistral5_ops launch");
}

void fwht128_out_wide_residual_write(void *streams, const float *y_rot, const float *sv, const void *extra_update,
                                     const float *write_logit, const float *retention_logit, float max_forget,
                                     int64_t T, int64_t S, int64_t D, Act act, hipStream_t stream) {
    if (T <= 0) return;
    STRIX_CHECK((D % 128) == 0 && S >= 1, "fwht128_out_wide_residual_write: invalid S/D");
    const dim3 grid(static_cast<unsigned>(D / 128), static_cast<unsigned>(T));
    if (act == Act::BF16) {
        hipLaunchKernelGGL(fwht128_out_wide_residual_write_kernel<uint16_t>, grid, dim3(32), 0, stream,
                           static_cast<uint16_t *>(streams), y_rot, sv, static_cast<const uint16_t *>(extra_update),
                           write_logit, retention_logit, max_forget, T, S, D);
    } else {
        hipLaunchKernelGGL(fwht128_out_wide_residual_write_kernel<float>, grid, dim3(32), 0, stream,
                           static_cast<float *>(streams), y_rot, sv, static_cast<const float *>(extra_update),
                           write_logit, retention_logit, max_forget, T, S, D);
    }
    STRIX_HIP_CHECK(hipGetLastError(), "mistral5_ops fused write launch");
}

void clamped_relu2(const void *x, void *out, int64_t N, float clamp_scale, Act act, hipStream_t stream) {
    if (N <= 0) return;
    const dim3 grid(static_cast<unsigned>((N + 255) / 256));
    if (act == Act::BF16) {
        hipLaunchKernelGGL(clamped_relu2_kernel<uint16_t>, grid, dim3(256), 0, stream, static_cast<const uint16_t *>(x),
                           static_cast<uint16_t *>(out), N, clamp_scale);
    } else {
        hipLaunchKernelGGL(clamped_relu2_kernel<float>, grid, dim3(256), 0, stream, static_cast<const float *>(x),
                           static_cast<float *>(out), N, clamp_scale);
    }
    STRIX_HIP_CHECK(hipGetLastError(), "mistral5_ops launch");
}

void fwht128_out_clamped_relu2_fwht128_in_f16(const float *y_rot, const float *sv, const float *next_su,
                                              uint16_t *out_rot_f16, int64_t M, int64_t N, float clamp_scale, Act act,
                                              hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    STRIX_CHECK((N % 128) == 0, "fwht128_out_clamped_relu2_fwht128_in_f16: N must be multiple of 128");
    const dim3 grid(static_cast<unsigned>(N / 128), static_cast<unsigned>(M));
    if (act == Act::BF16) {
        hipLaunchKernelGGL(fwht128_out_clamped_relu2_fwht128_in_f16_kernel<uint16_t>, grid, dim3(32), 0, stream, y_rot,
                           sv, next_su, out_rot_f16, M, N, clamp_scale);
    } else {
        hipLaunchKernelGGL(fwht128_out_clamped_relu2_fwht128_in_f16_kernel<float>, grid, dim3(32), 0, stream, y_rot, sv,
                           next_su, out_rot_f16, M, N, clamp_scale);
    }
    STRIX_HIP_CHECK(hipGetLastError(), "mistral5_ops fused relu2_rot launch");
}

void sigmoid_bias_router_topk(const float *logits, const float *bias, int32_t *topk_ids, float *topk_weights,
                              int64_t T, int64_t E, int64_t K, float routed_scale, hipStream_t stream) {
    if (T <= 0) return;
    STRIX_CHECK(E <= 512 && K >= 1 && K <= E, "sigmoid_bias_router_topk: unsupported E=", E, " K=", K);
    if (E == 512 && K <= 16) {
        hipLaunchKernelGGL(sigmoid_bias_router_topk_wave32_kernel, dim3((unsigned)T), dim3(32), 0, stream, logits, bias,
                           topk_ids, topk_weights, T, K, routed_scale);
    } else {
        hipLaunchKernelGGL(sigmoid_bias_router_topk_kernel, dim3((unsigned)T), dim3(256), 0, stream, logits, bias,
                           topk_ids, topk_weights, T, E, K, routed_scale);
    }
    STRIX_HIP_CHECK(hipGetLastError(), "mistral5_ops launch");
}

void layernorm_f32(const void *x, const float *w, const float *b, void *out, int64_t T, int64_t D, float eps,
                   Act act_in, Act act_out, hipStream_t stream) {
    if (T <= 0) return;
    if (act_in == Act::BF16 && act_out == Act::BF16) {
        hipLaunchKernelGGL((layernorm_kernel<uint16_t, uint16_t>), dim3((unsigned)T), dim3(256), 0, stream,
                           static_cast<const uint16_t *>(x), w, b, static_cast<uint16_t *>(out), T, D, eps);
    } else if (act_in == Act::BF16 && act_out == Act::F32) {
        hipLaunchKernelGGL((layernorm_kernel<uint16_t, float>), dim3((unsigned)T), dim3(256), 0, stream,
                           static_cast<const uint16_t *>(x), w, b, static_cast<float *>(out), T, D, eps);
    } else if (act_in == Act::F32 && act_out == Act::BF16) {
        hipLaunchKernelGGL((layernorm_kernel<float, uint16_t>), dim3((unsigned)T), dim3(256), 0, stream,
                           static_cast<const float *>(x), w, b, static_cast<uint16_t *>(out), T, D, eps);
    } else {
        hipLaunchKernelGGL((layernorm_kernel<float, float>), dim3((unsigned)T), dim3(256), 0, stream,
                           static_cast<const float *>(x), w, b, static_cast<float *>(out), T, D, eps);
    }
    STRIX_HIP_CHECK(hipGetLastError(), "mistral5_ops launch");
}

void copy_kv_mqa(const void *k_in, const void *v_in, void *k_cache, void *v_cache, int64_t T, int64_t pos0,
                 int64_t D, Act act, hipStream_t stream) {
    if (T <= 0) return;
    const int64_t total = T * D;
    const dim3 grid(static_cast<unsigned>((total + 255) / 256));
    if (act == Act::BF16) {
        hipLaunchKernelGGL(copy_kv_mqa_kernel<uint16_t>, grid, dim3(256), 0, stream,
                           static_cast<const uint16_t *>(k_in), static_cast<const uint16_t *>(v_in),
                           static_cast<uint16_t *>(k_cache), static_cast<uint16_t *>(v_cache), T, pos0, D);
    } else {
        hipLaunchKernelGGL(copy_kv_mqa_kernel<float>, grid, dim3(256), 0, stream,
                           static_cast<const float *>(k_in), static_cast<const float *>(v_in),
                           static_cast<float *>(k_cache), static_cast<float *>(v_cache), T, pos0, D);
    }
    STRIX_HIP_CHECK(hipGetLastError(), "mistral5_ops launch");
}

size_t dsa_topk_workspace_bytes(int64_t max_T) {
    return (max_T <= 0) ? 0 : static_cast<size_t>(max_T) * kTopkWsRow * sizeof(int32_t);
}

void dsa_indexer_scores_topk(const void *q_idx, const void *k_cache, const float *w_idx, int32_t *topk_out,
                             float *scores_ws, int64_t scores_ld, int64_t T, int64_t pos0, int64_t H_idx,
                             int64_t D_idx, int64_t topk, float weights_scale, Act act, hipStream_t stream,
                             void *topk_ws) {
    if (T <= 0) return;
    STRIX_CHECK(H_idx <= 8 && D_idx == 128, "dsa_indexer_scores_topk: expected H_idx<=8, D_idx=128");
    if (pos0 + T > topk) {
        STRIX_CHECK(scores_ws != nullptr && scores_ld >= pos0 + T,
                    "dsa_indexer_scores_topk: scores_ws required when pos0 + T > topk");
        if (act == Act::BF16 && T >= 16) {
            const dim3 grid_sc(static_cast<unsigned>((pos0 + T + 63) / 64), static_cast<unsigned>((T + 15) / 16));
            hipLaunchKernelGGL(dsa_indexer_scores_wmma_kernel, grid_sc, dim3(128), 0, stream,
                               static_cast<const uint16_t *>(q_idx), static_cast<const uint16_t *>(k_cache), w_idx,
                               scores_ws, scores_ld, T, pos0, H_idx, topk, weights_scale);
        } else {
            const dim3 grid_sc(static_cast<unsigned>((pos0 + T + 15) / 16), static_cast<unsigned>((T + 7) / 8));
            if (act == Act::BF16) {
                hipLaunchKernelGGL(dsa_indexer_scores_coalesced_kernel<uint16_t>, grid_sc, dim3(256), 0, stream,
                                   static_cast<const uint16_t *>(q_idx), static_cast<const uint16_t *>(k_cache), w_idx,
                                   scores_ws, scores_ld, T, pos0, H_idx, D_idx, topk, weights_scale);
            } else {
                hipLaunchKernelGGL(dsa_indexer_scores_coalesced_kernel<float>, grid_sc, dim3(256), 0, stream,
                                   static_cast<const float *>(q_idx), static_cast<const float *>(k_cache), w_idx,
                                   scores_ws, scores_ld, T, pos0, H_idx, D_idx, topk, weights_scale);
            }
        }
        STRIX_HIP_CHECK(hipGetLastError(), "mistral5_ops launch");
    }

    if (topk_ws != nullptr && (pos0 + T) > topk) {
        const int64_t P_max = pos0 + T;
        int nb = static_cast<int>((P_max + 4095) / 4096);
        if (nb > kTopkParNbMax) nb = kTopkParNbMax;
        if (nb < 1) nb = 1;
        STRIX_HIP_CHECK(hipMemsetAsync(topk_ws, 0, dsa_topk_workspace_bytes(T), stream), "topk_ws memset");
        int32_t *ws = static_cast<int32_t *>(topk_ws);
        const dim3 grid(static_cast<unsigned>(nb), static_cast<unsigned>(T));
        hipLaunchKernelGGL(dsa_topk_par_hi_kernel, grid, dim3(256), 0, stream, scores_ws, scores_ld, ws, T, pos0, topk,
                           nb);
        hipLaunchKernelGGL(dsa_topk_par_lo_kernel, grid, dim3(256), 0, stream, scores_ws, scores_ld, ws, T, pos0, topk,
                           nb);
        hipLaunchKernelGGL(dsa_topk_par_count_kernel, grid, dim3(256), 0, stream, scores_ws, scores_ld, ws, topk_out, T,
                           pos0, topk, nb);
        hipLaunchKernelGGL(dsa_topk_par_write_kernel, grid, dim3(256), 0, stream, scores_ws, scores_ld, ws, topk_out, T,
                           pos0, topk, nb);
    } else {
        hipLaunchKernelGGL(dsa_topk_select_kernel, dim3((unsigned)T), dim3(256), 0, stream, scores_ws, scores_ld,
                           topk_out, T, pos0, topk);
    }
    STRIX_HIP_CHECK(hipGetLastError(), "mistral5_ops launch");
}

size_t dsa_mqa_split_workspace_bytes(int64_t max_T, int64_t Hq, int64_t D) {
    return (max_T <= 0) ? 0 : static_cast<size_t>(max_T) * Hq * kDsaSplits * (2 + D) * sizeof(float);
}

void dsa_mqa_attention(const void *q, const void *k_cache, const void *v_cache, const int32_t *topk_idx, void *out,
                       int64_t T, int64_t pos0, int64_t Hq, int64_t D, int64_t topk, float scale, Act act,
                       hipStream_t stream, float *split_ws) {
    if (T <= 0) return;
    STRIX_CHECK(D == 256, "dsa_mqa_attention: expected D=256, got ", D);
    if (act == Act::BF16 && Hq == 16 && D == 256 && T >= 32) {
        hipLaunchKernelGGL(dsa_mqa_prefill_wmma_kernel, dim3(static_cast<unsigned>(T)), dim3(64), 0, stream,
                           static_cast<const uint16_t *>(q), static_cast<const uint16_t *>(k_cache),
                           static_cast<const uint16_t *>(v_cache), topk_idx, static_cast<uint16_t *>(out), T, pos0,
                           topk, scale);
    } else if (split_ws != nullptr && T <= 8 && (pos0 + 1) >= 32) {
        const dim3 sgrid(static_cast<unsigned>(Hq), static_cast<unsigned>(T), static_cast<unsigned>(kDsaSplits));
        const dim3 mgrid(static_cast<unsigned>(Hq), static_cast<unsigned>(T));
        if (act == Act::BF16) {
            hipLaunchKernelGGL(dsa_mqa_split_kernel<uint16_t>, sgrid, dim3(32), 0, stream,
                               static_cast<const uint16_t *>(q), static_cast<const uint16_t *>(k_cache),
                               static_cast<const uint16_t *>(v_cache), topk_idx, split_ws, T, pos0, Hq, D, topk, scale);
            hipLaunchKernelGGL(dsa_mqa_merge_kernel<uint16_t>, mgrid, dim3(32), 0, stream, split_ws,
                               static_cast<uint16_t *>(out), T, Hq, D);
        } else {
            hipLaunchKernelGGL(dsa_mqa_split_kernel<float>, sgrid, dim3(32), 0, stream, static_cast<const float *>(q),
                               static_cast<const float *>(k_cache), static_cast<const float *>(v_cache), topk_idx,
                               split_ws, T, pos0, Hq, D, topk, scale);
            hipLaunchKernelGGL(dsa_mqa_merge_kernel<float>, mgrid, dim3(32), 0, stream, split_ws,
                               static_cast<float *>(out), T, Hq, D);
        }
    } else {
        const dim3 grid(static_cast<unsigned>(Hq), static_cast<unsigned>(T));
        if (act == Act::BF16) {
            hipLaunchKernelGGL(dsa_mqa_attention_kernel<uint16_t>, grid, dim3(32), 0, stream,
                               static_cast<const uint16_t *>(q), static_cast<const uint16_t *>(k_cache),
                               static_cast<const uint16_t *>(v_cache), topk_idx, static_cast<uint16_t *>(out), T, pos0,
                               Hq, D, topk, scale);
        } else {
            hipLaunchKernelGGL(dsa_mqa_attention_kernel<float>, grid, dim3(32), 0, stream,
                               static_cast<const float *>(q), static_cast<const float *>(k_cache),
                               static_cast<const float *>(v_cache), topk_idx, static_cast<float *>(out), T, pos0, Hq, D,
                               topk, scale);
        }
    }
    STRIX_HIP_CHECK(hipGetLastError(), "mistral5_ops launch");
}

void rmsnorm_standard(const void *x, const float *w, void *out, int64_t rows, int64_t D, float eps, Act act,
                      hipStream_t stream) {
    if (rows <= 0) return;
    if (act == Act::BF16) {
        hipLaunchKernelGGL(rmsnorm_standard_kernel<uint16_t>, dim3((unsigned)rows), dim3(256), 0, stream,
                           static_cast<const uint16_t *>(x), w, static_cast<uint16_t *>(out), rows, D, eps);
    } else {
        hipLaunchKernelGGL(rmsnorm_standard_kernel<float>, dim3((unsigned)rows), dim3(256), 0, stream,
                           static_cast<const float *>(x), w, static_cast<float *>(out), rows, D, eps);
    }
    STRIX_HIP_CHECK(hipGetLastError(), "rmsnorm_standard launch");
}

void dsa_indexer_weights_proj(const void *x, const float *w_f32, float *out_f32, int64_t T, int64_t H_idx, int64_t D,
                              float scale, Act act, hipStream_t stream) {
    if (T <= 0) return;
    const dim3 grid(static_cast<unsigned>(H_idx), static_cast<unsigned>(T));
    if (act == Act::BF16) {
        hipLaunchKernelGGL(dsa_indexer_weights_proj_kernel<uint16_t>, grid, dim3(256), 0, stream,
                           static_cast<const uint16_t *>(x), w_f32, out_f32, T, H_idx, D, scale);
    } else {
        hipLaunchKernelGGL(dsa_indexer_weights_proj_kernel<float>, grid, dim3(256), 0, stream,
                           static_cast<const float *>(x), w_f32, out_f32, T, H_idx, D, scale);
    }
    STRIX_HIP_CHECK(hipGetLastError(), "dsa_indexer_weights_proj launch");
}

void residual_add(const void *a, const void *b, void *out, int64_t N, Act act, hipStream_t stream) {
    if (N <= 0) return;
    const dim3 grid(static_cast<unsigned>((N + 255) / 256));
    if (act == Act::BF16) {
        hipLaunchKernelGGL(residual_add_kernel<uint16_t>, grid, dim3(256), 0, stream, static_cast<const uint16_t *>(a),
                           static_cast<const uint16_t *>(b), static_cast<uint16_t *>(out), N);
    } else {
        hipLaunchKernelGGL(residual_add_kernel<float>, grid, dim3(256), 0, stream, static_cast<const float *>(a),
                           static_cast<const float *>(b), static_cast<float *>(out), N);
    }
    STRIX_HIP_CHECK(hipGetLastError(), "residual_add launch");
}

void concat_last_dim(const void *a, const void *b, void *out, int64_t T, int64_t D, Act act, hipStream_t stream) {
    if (T <= 0) return;
    const dim3 grid(static_cast<unsigned>((T * 2 * D + 255) / 256));
    if (act == Act::BF16) {
        hipLaunchKernelGGL(concat_last_dim_kernel<uint16_t>, grid, dim3(256), 0, stream,
                           static_cast<const uint16_t *>(a), static_cast<const uint16_t *>(b),
                           static_cast<uint16_t *>(out), T, D);
    } else {
        hipLaunchKernelGGL(concat_last_dim_kernel<float>, grid, dim3(256), 0, stream, static_cast<const float *>(a),
                           static_cast<const float *>(b), static_cast<float *>(out), T, D);
    }
    STRIX_HIP_CHECK(hipGetLastError(), "concat_last_dim launch");
}

void copy_k_idx(const void *k_in, void *k_cache, int64_t T, int64_t pos0, int64_t D, Act act, hipStream_t stream) {
    if (T <= 0) return;
    const dim3 grid(static_cast<unsigned>((T * D + 255) / 256));
    if (act == Act::BF16) {
        hipLaunchKernelGGL(copy_k_idx_kernel<uint16_t>, grid, dim3(256), 0, stream,
                           static_cast<const uint16_t *>(k_in), static_cast<uint16_t *>(k_cache), T, pos0, D);
    } else {
        hipLaunchKernelGGL(copy_k_idx_kernel<float>, grid, dim3(256), 0, stream, static_cast<const float *>(k_in),
                           static_cast<float *>(k_cache), T, pos0, D);
    }
    STRIX_HIP_CHECK(hipGetLastError(), "copy_k_idx launch");
}

void split_dsa_qkv_and_cache(const void *qkv, void *q_out, void *k_cache, void *v_cache, int64_t T, int64_t pos0,
                             int64_t q_dim, int64_t kv_dim, Act act, hipStream_t stream) {
    if (T <= 0) return;
    const int64_t total = T * (q_dim + 2 * kv_dim);
    const dim3 grid(static_cast<unsigned>((total + 255) / 256));
    if (act == Act::BF16) {
        hipLaunchKernelGGL(split_dsa_qkv_and_cache_kernel<uint16_t>, grid, dim3(256), 0, stream,
                           static_cast<const uint16_t *>(qkv), static_cast<uint16_t *>(q_out),
                           static_cast<uint16_t *>(k_cache), static_cast<uint16_t *>(v_cache), T, pos0, q_dim, kv_dim);
    } else {
        hipLaunchKernelGGL(split_dsa_qkv_and_cache_kernel<float>, grid, dim3(256), 0, stream,
                           static_cast<const float *>(qkv), static_cast<float *>(q_out),
                           static_cast<float *>(k_cache), static_cast<float *>(v_cache), T, pos0, q_dim, kv_dim);
    }
    STRIX_HIP_CHECK(hipGetLastError(), "split_dsa_qkv_and_cache launch");
}

}  // namespace strix::kernels
