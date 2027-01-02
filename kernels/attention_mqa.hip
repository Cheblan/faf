#include "kernels/attention_mqa.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/kv8_math.hpp"
#include "kernels/math_utils.hpp"
#include "kernels/wmma.hpp"

#include <cfloat>
#include <type_traits>

namespace faf::kernels {

namespace {

constexpr int kDsaSplits = 8;

__device__ __forceinline__ float wave32_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
    return v;
}

template <typename T>
__launch_bounds__(32) __global__
void dsa_mqa_attention_kernel(const T *__restrict__ q, const T *__restrict__ k_cache, const T *__restrict__ v_cache,
                              const int32_t *__restrict__ topk_idx, T *__restrict__ out, int64_t T_len, int64_t pos0,
                              int64_t Hq, int64_t D, int64_t topk, float scale,
                              const int32_t *__restrict__ block_table, int64_t page_stride_elems) {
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
        const int64_t row_off = block_table
            ? (static_cast<int64_t>(block_table[s >> 8]) * page_stride_elems + (s & 255) * D)
            : (s * D);
        const T *k_ptr = k_cache + row_off + lane * 8;
        const T *v_ptr = v_cache + row_off + lane * 8;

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

template <typename T>
__launch_bounds__(32) __global__
void dsa_mqa_split_kernel(const T *__restrict__ q, const T *__restrict__ k_cache, const T *__restrict__ v_cache,
                          const int32_t *__restrict__ topk_idx, float *__restrict__ split_ws, int64_t T_len,
                          int64_t pos0, int64_t Hq, int64_t D, int64_t topk, float scale,
                          const int32_t *__restrict__ block_table, int64_t page_stride_elems) {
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
        const int64_t row_off = block_table
            ? (static_cast<int64_t>(block_table[s >> 8]) * page_stride_elems + (s & 255) * D)
            : (s * D);
        const T *k_ptr = k_cache + row_off + lane * 8;
        const T *v_ptr = v_cache + row_off + lane * 8;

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
void split_dsa_qkv_and_cache_kernel(const T *__restrict__ qkv, T *__restrict__ q_out, T *__restrict__ k_cache,
                                    T *__restrict__ v_cache, int64_t T_len, int64_t pos0, int64_t q_dim,
                                    int64_t kv_dim, const int32_t *__restrict__ block_table,
                                    int64_t page_stride_elems) {
    const int64_t row_w = q_dim + 2 * kv_dim;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= T_len * row_w) return;
    const int64_t t = idx / row_w;
    const int64_t c = idx - t * row_w;
    if (c < q_dim) {
        q_out[t * q_dim + c] = qkv[idx];
    } else {
        const int64_t p = pos0 + t;
        const int64_t dst_row = block_table
            ? (static_cast<int64_t>(block_table[p >> 8]) * page_stride_elems + (p & 255) * kv_dim)
            : (p * kv_dim);
        if (c < q_dim + kv_dim) {
            k_cache[dst_row + (c - q_dim)] = qkv[idx];
        } else {
            v_cache[dst_row + (c - q_dim - kv_dim)] = qkv[idx];
        }
    }
}

template <bool kKv8, bool kStaged, bool kPlo>
__launch_bounds__(256) __global__
void dsa_mqa_prefill_wmma_v2_kernel(const uint16_t *__restrict__ q, Kv8View kv,
                                    const uint16_t *__restrict__ k_cache, const uint16_t *__restrict__ v_cache,
                                    const int32_t *__restrict__ topk_idx, uint16_t *__restrict__ out,
                                    int64_t T_len, int64_t pos0, int64_t topk, float scale, int64_t q_ts,
                                    const int32_t *__restrict__ block_table, int64_t page_stride_elems);

}  // namespace

size_t dsa_mqa_split_workspace_bytes(int64_t max_T, int64_t Hq, int64_t D) {
    return (max_T <= 0) ? 0 : static_cast<size_t>(max_T) * Hq * kDsaSplits * (2 + D) * sizeof(float);
}

void dsa_mqa_attention(const void *q, const void *k_cache, const void *v_cache, const int32_t *topk_idx, void *out,
                       int64_t T, int64_t pos0, int64_t Hq, int64_t D, int64_t topk, float scale, Act act,
                       hipStream_t stream, float *split_ws, const int32_t *block_table, int64_t page_stride_bytes,
                       AttnPrecision precision, int64_t q_ts) {
    if (T <= 0) return;
    if (q_ts == 0) q_ts = Hq * D;
    FAF_CHECK(D == 256, "dsa_mqa_attention: expected D=256, got ", D);
    const int64_t elem_bytes = (act == Act::BF16) ? 2 : 4;
    if (block_table != nullptr) {
        FAF_CHECK(page_stride_bytes > 0 && (page_stride_bytes % elem_bytes) == 0,
                    "dsa_mqa_attention: invalid page_stride_bytes=", page_stride_bytes);
    }
    const int64_t page_stride_elems = block_table ? (page_stride_bytes / elem_bytes) : 0;
    const bool wmma = (act == Act::BF16 && Hq == 16 && D == 256 && T >= 32);
    FAF_CHECK(q_ts == Hq * D || wmma,
                "dsa_mqa_attention: row stride of q needs the v2 BF16 prefill kernel");
    if (wmma) {
        Kv8View empty_kv{};
        // Single exact BF16x2 path (P as BF16 hi + lo); shortcut kPlo=false retired.
        (void)precision;
        hipLaunchKernelGGL((dsa_mqa_prefill_wmma_v2_kernel<false, false, true>), dim3(static_cast<unsigned>(T)),
                           dim3(256), 0, stream, static_cast<const uint16_t *>(q), empty_kv,
                           static_cast<const uint16_t *>(k_cache), static_cast<const uint16_t *>(v_cache), topk_idx,
                           static_cast<uint16_t *>(out), T, pos0, topk, scale, q_ts, block_table,
                           page_stride_elems);
    } else if (split_ws != nullptr && T <= 16 && (pos0 + 1) >= 32) {
        const dim3 sgrid(static_cast<unsigned>(Hq), static_cast<unsigned>(T), static_cast<unsigned>(kDsaSplits));
        const dim3 mgrid(static_cast<unsigned>(Hq), static_cast<unsigned>(T));
        if (act == Act::BF16) {
            hipLaunchKernelGGL(dsa_mqa_split_kernel<uint16_t>, sgrid, dim3(32), 0, stream,
                               static_cast<const uint16_t *>(q), static_cast<const uint16_t *>(k_cache),
                               static_cast<const uint16_t *>(v_cache), topk_idx, split_ws, T, pos0, Hq, D, topk, scale,
                               block_table, page_stride_elems);
            hipLaunchKernelGGL(dsa_mqa_merge_kernel<uint16_t>, mgrid, dim3(32), 0, stream, split_ws,
                               static_cast<uint16_t *>(out), T, Hq, D);
        } else {
            hipLaunchKernelGGL(dsa_mqa_split_kernel<float>, sgrid, dim3(32), 0, stream, static_cast<const float *>(q),
                               static_cast<const float *>(k_cache), static_cast<const float *>(v_cache), topk_idx,
                               split_ws, T, pos0, Hq, D, topk, scale, block_table, page_stride_elems);
            hipLaunchKernelGGL(dsa_mqa_merge_kernel<float>, mgrid, dim3(32), 0, stream, split_ws,
                               static_cast<float *>(out), T, Hq, D);
        }
    } else {
        const dim3 grid(static_cast<unsigned>(Hq), static_cast<unsigned>(T));
        if (act == Act::BF16) {
            hipLaunchKernelGGL(dsa_mqa_attention_kernel<uint16_t>, grid, dim3(32), 0, stream,
                               static_cast<const uint16_t *>(q), static_cast<const uint16_t *>(k_cache),
                               static_cast<const uint16_t *>(v_cache), topk_idx, static_cast<uint16_t *>(out), T, pos0,
                               Hq, D, topk, scale, block_table, page_stride_elems);
        } else {
            hipLaunchKernelGGL(dsa_mqa_attention_kernel<float>, grid, dim3(32), 0, stream,
                               static_cast<const float *>(q), static_cast<const float *>(k_cache),
                               static_cast<const float *>(v_cache), topk_idx, static_cast<float *>(out), T, pos0, Hq, D,
                               topk, scale, block_table, page_stride_elems);
        }
    }
    FAF_HIP_CHECK(hipGetLastError(), "dsa_mqa_attention launch");
}

void split_dsa_qkv_and_cache(const void *qkv, void *q_out, void *k_cache, void *v_cache, int64_t T, int64_t pos0,
                             int64_t q_dim, int64_t kv_dim, Act act, hipStream_t stream,
                             const int32_t *block_table, int64_t page_stride_bytes) {
    if (T <= 0) return;
    const int64_t elem_bytes = (act == Act::BF16) ? 2 : 4;
    if (block_table != nullptr) {
        FAF_CHECK(page_stride_bytes > 0 && (page_stride_bytes % elem_bytes) == 0,
                    "split_dsa_qkv_and_cache: invalid page_stride_bytes=", page_stride_bytes);
    }
    const int64_t page_stride_elems = block_table ? (page_stride_bytes / elem_bytes) : 0;
    const int64_t total = T * (q_dim + 2 * kv_dim);
    const dim3 grid(static_cast<unsigned>((total + 255) / 256));
    if (act == Act::BF16) {
        hipLaunchKernelGGL(split_dsa_qkv_and_cache_kernel<uint16_t>, grid, dim3(256), 0, stream,
                           static_cast<const uint16_t *>(qkv), static_cast<uint16_t *>(q_out),
                           static_cast<uint16_t *>(k_cache), static_cast<uint16_t *>(v_cache), T, pos0, q_dim, kv_dim,
                           block_table, page_stride_elems);
    } else {
        hipLaunchKernelGGL(split_dsa_qkv_and_cache_kernel<float>, grid, dim3(256), 0, stream,
                           static_cast<const float *>(qkv), static_cast<float *>(q_out),
                           static_cast<float *>(k_cache), static_cast<float *>(v_cache), T, pos0, q_dim, kv_dim,
                           block_table, page_stride_elems);
    }
    FAF_HIP_CHECK(hipGetLastError(), "split_dsa_qkv_and_cache launch");
}

namespace {

template <typename T>
__launch_bounds__(32) __global__
void dsa_mqa_attention_kv8_kernel(const T *__restrict__ q, Kv8View kv, const int32_t *__restrict__ topk_idx,
                                  T *__restrict__ out, int64_t T_len, int64_t pos0, int64_t Hq, int64_t D,
                                  int64_t topk, float scale) {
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
    const int64_t g0 = kv8_math::exact_from(p);
    const kv8_math::Kv8Reader<T> reader(kv);
    const bool sparse = (topk_idx != nullptr) && (p + 1 > topk);
    const int64_t n_keys = sparse ? topk : (p + 1);
    const int32_t *idx_row = sparse ? (topk_idx + t * topk) : nullptr;

    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    for (int64_t j = 0; j < n_keys; ++j) {
        const int64_t s = sparse ? static_cast<int64_t>(idx_row[j]) : j;
        if (s < 0 || s > p) continue;

        float dot = 0.0f;
        float v_reg[8];
        if constexpr (sizeof(T) == 2) {
            const uint4 k4 = reader.k(s, lane * 8, g0);
            const uint4 v4 = reader.v(s, lane * 8, g0);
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
            const uint4 k4_0 = reader.k(s, lane * 8, g0);
            const uint4 k4_1 = reader.k(s, lane * 8 + 4, g0);
            const uint4 v4_0 = reader.v(s, lane * 8, g0);
            const uint4 v4_1 = reader.v(s, lane * 8 + 4, g0);
            dot += q_reg[0] * __uint_as_float(k4_0.x) + q_reg[1] * __uint_as_float(k4_0.y) +
                   q_reg[2] * __uint_as_float(k4_0.z) + q_reg[3] * __uint_as_float(k4_0.w) +
                   q_reg[4] * __uint_as_float(k4_1.x) + q_reg[5] * __uint_as_float(k4_1.y) +
                   q_reg[6] * __uint_as_float(k4_1.z) + q_reg[7] * __uint_as_float(k4_1.w);
            v_reg[0] = __uint_as_float(v4_0.x); v_reg[1] = __uint_as_float(v4_0.y);
            v_reg[2] = __uint_as_float(v4_0.z); v_reg[3] = __uint_as_float(v4_0.w);
            v_reg[4] = __uint_as_float(v4_1.x); v_reg[5] = __uint_as_float(v4_1.y);
            v_reg[6] = __uint_as_float(v4_1.z); v_reg[7] = __uint_as_float(v4_1.w);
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

template <typename T>
__launch_bounds__(32) __global__
void dsa_mqa_split_kv8_kernel(const T *__restrict__ q, Kv8View kv, const int32_t *__restrict__ topk_idx,
                              float *__restrict__ split_ws, int64_t T_len, int64_t pos0, int64_t Hq, int64_t D,
                              int64_t topk, float scale) {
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
    const int64_t g0 = kv8_math::exact_from(p);
    const kv8_math::Kv8Reader<T> reader(kv);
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

        float dot = 0.0f;
        float v_reg[8];
        if constexpr (sizeof(T) == 2) {
            const uint4 k4 = reader.k(s, lane * 8, g0);
            const uint4 v4 = reader.v(s, lane * 8, g0);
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
            const uint4 k4_0 = reader.k(s, lane * 8, g0);
            const uint4 k4_1 = reader.k(s, lane * 8 + 4, g0);
            const uint4 v4_0 = reader.v(s, lane * 8, g0);
            const uint4 v4_1 = reader.v(s, lane * 8 + 4, g0);
            dot += q_reg[0] * __uint_as_float(k4_0.x) + q_reg[1] * __uint_as_float(k4_0.y) +
                   q_reg[2] * __uint_as_float(k4_0.z) + q_reg[3] * __uint_as_float(k4_0.w) +
                   q_reg[4] * __uint_as_float(k4_1.x) + q_reg[5] * __uint_as_float(k4_1.y) +
                   q_reg[6] * __uint_as_float(k4_1.z) + q_reg[7] * __uint_as_float(k4_1.w);
            v_reg[0] = __uint_as_float(v4_0.x); v_reg[1] = __uint_as_float(v4_0.y);
            v_reg[2] = __uint_as_float(v4_0.z); v_reg[3] = __uint_as_float(v4_0.w);
            v_reg[4] = __uint_as_float(v4_1.x); v_reg[5] = __uint_as_float(v4_1.y);
            v_reg[6] = __uint_as_float(v4_1.z); v_reg[7] = __uint_as_float(v4_1.w);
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

// Fast high-occupancy DSA MQA prefill WMMA kernel (gfx1151, 0 spills, 24.2 KiB LDS / 28.4 KiB with kPlo -> 2 WG/CU):
//  - 256 threads (8 waves), Bc = 128 keys/iter (4x fewer softmax/barrier iterations than Bc=32).
//  - ZERO s_K LDS across all modes (kKv8, kStaged, plain BF16): Q@K^T loads K straight into wmma_bf16x16 regs with
//    lane-half permlanex16 on gfx1151 (halves L1 loads) and software-prefetches k+16 over WMMA.
//  - Streaming SLC|DLC load on topk_idx so 131 MiB of indices never evicts the 32 MiB kv8_stage_ from MALL.
//  - P@V uses 256B-contiguous V reads (2 halves of D=256) into s_Vt[128][40], O_acc[2] = 16 VGPRs/thread.
//  - kPlo (AttnPrecision::Exact / bf16x2): keeps P as BF16 hi + lo in s_P / s_Plo for two-term P@V.
template <int DppCtrl>
__device__ __forceinline__ uint32_t dsa_shfl_xor_u32(uint32_t x) {
#if defined(__gfx1151__)
    return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(x), DppCtrl, 0xF, 0xF, true));
#else
    constexpr int mask = (DppCtrl == 0xB1) ? 1 : (DppCtrl == 0x4E) ? 2 : (DppCtrl == 0x164) ? 4 : 8;
    return __shfl_xor(x, mask, 32);
#endif
}

__device__ __forceinline__ uint32_t dsa_shfl_xor16_u32(uint32_t x) {
#if defined(__gfx1151__)
    const int i = static_cast<int>(x);
    return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(i, i, 0x76543210u, 0xfedcba98u, true, false));
#else
    return __shfl_xor(x, 16, 32);
#endif
}

__device__ __forceinline__ float dsa_halfwave_max16(float mx) {
    mx = fmaxf(mx, __uint_as_float(dsa_shfl_xor_u32<0x168>(__float_as_uint(mx))));
    mx = fmaxf(mx, __uint_as_float(dsa_shfl_xor_u32<0x164>(__float_as_uint(mx))));
    mx = fmaxf(mx, __uint_as_float(dsa_shfl_xor_u32<0x4E>(__float_as_uint(mx))));
    mx = fmaxf(mx, __uint_as_float(dsa_shfl_xor_u32<0xB1>(__float_as_uint(mx))));
    return mx;
}

__device__ __forceinline__ float dsa_halfwave_sum16(float sm) {
    sm += __uint_as_float(dsa_shfl_xor_u32<0x168>(__float_as_uint(sm)));
    sm += __uint_as_float(dsa_shfl_xor_u32<0x164>(__float_as_uint(sm)));
    sm += __uint_as_float(dsa_shfl_xor_u32<0x4E>(__float_as_uint(sm)));
    sm += __uint_as_float(dsa_shfl_xor_u32<0xB1>(__float_as_uint(sm)));
    return sm;
}

template <bool kKv8, bool kStaged, bool kPlo>
__launch_bounds__(256) __global__
void dsa_mqa_prefill_wmma_v2_kernel(const uint16_t *__restrict__ q, Kv8View kv,
                                    const uint16_t *__restrict__ k_cache, const uint16_t *__restrict__ v_cache,
                                    const int32_t *__restrict__ topk_idx, uint16_t *__restrict__ out,
                                    int64_t T_len, int64_t pos0, int64_t topk, float scale, int64_t q_ts,
                                    const int32_t *__restrict__ block_table, int64_t page_stride_elems) {
    static_assert(kKv8 || !kStaged, "kStaged applies only to KV8");
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= T_len) return;
    const int tid = threadIdx.x;   // 0..255
    const int wid = tid >> 5;      // 0..7
    const int lane = tid & 31;     // 0..31

    constexpr int Bc = 128;
    constexpr int Hq = 16;
    constexpr int D = 256;
    constexpr int kSubJ = 16;
    constexpr int kVtLd = kSubJ + 8;  // 24 BF16 = 48 B (16B-aligned, 0 bank conflicts on ds_load_b128)
    // +8 BF16 (+16 B, 4 LDS banks) eliminates the 16-way bank conflict on row-strided WMMA loads (0-ULP).
    constexpr int kQLd = D + 8;
    constexpr int kPLd = Bc + 8;

    alignas(16) __shared__ uint16_t s_Q[Hq][kQLd];                         // 8448 B
    alignas(16) __shared__ uint16_t s_P[Hq][kPLd];                         // 4352 B
    alignas(16) __shared__ uint16_t s_Plo[kPlo ? Hq : 1][kPlo ? kPLd : 8]; // 4352 B when kPlo
    alignas(16) __shared__ uint16_t s_Vt[D][kVtLd];                        // 12288 B ([256][24], 31,168 B total <= 32 KiB)
    __shared__ int32_t s_key_idx[Bc];                                      // 512 B
    __shared__ float s_m_wave[8][Hq];                                      // 512 B
    __shared__ float s_l_wave[8][Hq];                                      // 512 B
    __shared__ float s_m[Hq];
    __shared__ float s_l[Hq];
    __shared__ float s_rescale[Hq];

    // Load Q[16, 256] once (256 threads x 2 uint4 = 8192 B, stride kQLd in LDS)
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * 256;
        const int r = idx >> 5;
        const int c = (idx & 31) << 3;
        *reinterpret_cast<uint4 *>(&s_Q[r][c]) = *reinterpret_cast<const uint4 *>(q + t * q_ts + r * D + c);
    }
    if (tid < Hq) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
        s_rescale[tid] = 1.0f;
    }

    // Each wave owns 2 output d-tiles (32 cols of D=256) -> only 16 VGPRs for O_acc!
    wmma_f32x8 O_acc[2] = {};

    const int64_t pos = pos0 + t;
    struct EmptyReader { __host__ __device__ explicit EmptyReader(const Kv8View &) {} };
    struct EmptyRow {};
    const int64_t g0 = kKv8 ? kv8_math::exact_from(pos) : 0;
    [[maybe_unused]] const std::conditional_t<kKv8, kv8_math::Kv8Reader<uint16_t>, EmptyReader> reader(kv);
    const uint16_t *staged_k = (kKv8 && kStaged) ? static_cast<const uint16_t *>(kv.staged_k) : nullptr;
    const uint16_t *staged_v = (kKv8 && kStaged) ? static_cast<const uint16_t *>(kv.staged_v) : nullptr;
    const bool dense = (topk_idx == nullptr) || (pos < topk);
    const int64_t total_keys = dense ? (pos + 1) : topk;
    const int32_t *t_topk = dense ? nullptr : (topk_idx + t * topk);
    const auto idx_rsrc = __builtin_amdgcn_make_buffer_rsrc(
        const_cast<int32_t *>(t_topk), short(0), dense ? 0u : static_cast<unsigned>(topk * 4), 0x31004000);
    auto kv_row_off = [&](int32_t kp) -> int64_t {
        return block_table
                   ? (static_cast<int64_t>(kp >> 8) * page_stride_elems + static_cast<int64_t>(kp & 255) * D)
                   : (static_cast<int64_t>(kp) * D);
    };
    auto fill_key_idx = [&](int64_t j_base) {
        if (tid < Bc) {
            const int64_t idx = j_base + tid;
            int32_t k_pos = -1;
            if (idx < total_keys) {
                const int32_t raw = dense
                                        ? static_cast<int32_t>(idx)
                                        : static_cast<int32_t>(__builtin_amdgcn_raw_buffer_load_b32(
                                              idx_rsrc, static_cast<unsigned>(idx * 4), 0, 6 /* SLC|DLC */));
                if (raw >= 0 && static_cast<int64_t>(raw) <= pos) {
                    if constexpr (kKv8) {
                        k_pos = raw;
                    } else {
                        k_pos = block_table ? static_cast<int32_t>((static_cast<uint32_t>(block_table[raw >> 8]) << 8) | static_cast<uint32_t>(raw & 255)) : raw;
                    }
                }
            }
            s_key_idx[tid] = k_pos;
        }
    };
    if (total_keys > 0) fill_key_idx(0);  // pipelined into the initial s_Q barrier (saves 1 barrier per 128 keys)
    lds_barrier();

    const int r_lane = lane & 15;
    const int h_half = lane >> 4;  // 0 or 1
    const int d_off_q = h_half * 8;
    const int j_local = wid * 16 + r_lane;

    // Warp-butterfly coords for loading V[16][256]: 16 col-groups (d_grp = tid >> 4) x 4 key-groups x 4 lanes.
    const int k4 = lane & 3;
    const int k_grp = (lane >> 2) & 3;
    const int d_grp = tid >> 4;  // 0..15 -> 16 cols each (d_base = d_grp * 16)

    for (int64_t j0 = 0; j0 < total_keys; j0 += Bc) {

        // 1. Q @ K^T: zero s_K LDS! Direct-to-register K fetch with software prefetch + half-wave shfl_xor(16).
        const int32_t sk = s_key_idx[j_local];
        const bool key_valid = (sk >= 0);
        const uint16_t *k_row_ptr = nullptr;
        [[maybe_unused]] std::conditional_t<kKv8, kv8_math::Kv8Reader<uint16_t>::Row, EmptyRow> kr{};
        if (key_valid) {
            if constexpr (kKv8) {
                if (sk >= g0) k_row_ptr = nullptr;
                else if constexpr (kStaged) k_row_ptr = staged_k + static_cast<int64_t>(sk) * D;
                else kr = reader.krow(sk);
            } else {
                k_row_ptr = k_cache + kv_row_off(sk);
            }
        }
        auto load_k8 = [&](int k) -> uint4 {
            if (!key_valid) return make_uint4(0u, 0u, 0u, 0u);
            if constexpr (kKv8) {
                if (sk >= g0) return reader.kexact(sk, k + d_off_q);
                if constexpr (kStaged) return *reinterpret_cast<const uint4 *>(k_row_ptr + k + d_off_q);
                else return reader.k_at(kr, k + d_off_q);
            } else {
                return *reinterpret_cast<const uint4 *>(k_row_ptr + k + d_off_q);
            }
        };
        auto pack_k16 = [&](const uint4 &mine) -> wmma_bf16x16 {
            uint4 peer;
            peer.x = dsa_shfl_xor16_u32(mine.x);
            peer.y = dsa_shfl_xor16_u32(mine.y);
            peer.z = dsa_shfl_xor16_u32(mine.z);
            peer.w = dsa_shfl_xor16_u32(mine.w);
            const uint4 lo = h_half ? peer : mine;
            const uint4 hi = h_half ? mine : peer;
            uint32_t raw[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
            return __builtin_bit_cast(wmma_bf16x16, raw);
        };

        wmma_f32x8 S_acc = {};
        {
            uint4 k0 = load_k8(0);
            uint4 k1 = load_k8(16);
#pragma unroll
            for (int k = 0; k < D; k += 16) {
                uint4 k_next = make_uint4(0u, 0u, 0u, 0u);
                if (k + 32 < D) k_next = load_k8(k + 32);
                const wmma_bf16x16 a = wmma_load_rows_a16(&s_Q[0][k], kQLd);
                const wmma_bf16x16 b = pack_k16(k0);
                S_acc = wmma_bf16(a, b, S_acc);
                k0 = k1;
                k1 = k_next;
            }
        }

        // 2. Online softmax across 8 waves (16 keys/wave = 128 keys)
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            float sc = key_valid ? (S_acc[v] * scale) : -FLT_MAX;
            S_acc[v] = sc;
            const float mx = dsa_halfwave_max16(sc);
            if (r_lane == 0) s_m_wave[wid][2 * v + h_half] = mx;
        }
        lds_barrier();

        if (tid < Hq) {
            const float m_old = s_m[tid];
            float mx = m_old;
#pragma unroll
            for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_m_wave[w][tid]);
            s_rescale[tid] = (m_old > -1e30f && mx > -1e30f) ? ((mx == m_old) ? 1.0f : expf(m_old - mx)) : 0.0f;
            s_m[tid] = mx;
        }
        lds_barrier();

#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int row = 2 * v + h_half;
            const float m_new = s_m[row];
            const float p = (key_valid && m_new > -1e30f) ? expf(S_acc[v] - m_new) : 0.0f;
            const uint16_t p_hi = f32_to_bf16_bits(p);
            s_P[row][j_local] = p_hi;
            if constexpr (kPlo) {
                s_Plo[row][j_local] = f32_to_bf16_bits(p - bf16_bits_to_f32(p_hi));
            }
            const float sm = dsa_halfwave_sum16(p);
            if (r_lane == 0) s_l_wave[wid][row] = sm;
        }
        // Ballot-skip O_acc rescale when no row's max moved (x * 1.0f == x, 0-ULP).
        {
            float rs[8];
            bool moved = false;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                rs[v] = s_rescale[wmma_c_row(v)];
                moved |= (rs[v] != 1.0f);
            }
            if (__builtin_amdgcn_ballot_w32(moved) != 0u) {
#pragma unroll
                for (int dt = 0; dt < 2; ++dt)
#pragma unroll
                    for (int v = 0; v < 8; ++v) O_acc[dt][v] *= rs[v];
            }
        }
        lds_barrier();

        if (tid < Hq) {
            float ls = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) ls += s_l_wave[w][tid];
            s_l[tid] = s_l[tid] * s_rescale[tid] + ls;
        }

        // 3. P @ V: s_Vt[256][24], 8 j-subtiles of kSubJ=16 keys with V-load software prefetch across j_sub.
        {
            const int d_base = d_grp * 16;
            const int j_dst = k_grp * 4;
            auto fetch_v_pair = [&](int j_s, uint4 &o0, uint4 &o1) {
                const int j_key = j_s + k_grp * 4 + k4;
                const int32_t sv = s_key_idx[j_key];
                if (sv < 0) {
                    o0 = make_uint4(0u, 0u, 0u, 0u);
                    o1 = make_uint4(0u, 0u, 0u, 0u);
                    return;
                }
                if constexpr (kKv8) {
                    if (sv >= g0) {
                        o0 = reader.vexact(sv, d_base + 0);
                        o1 = reader.vexact(sv, d_base + 8);
                    } else if constexpr (kStaged) {
                        const uint16_t *vp = staged_v + static_cast<int64_t>(sv) * D + d_base;
                        o0 = *reinterpret_cast<const uint4 *>(vp + 0);
                        o1 = *reinterpret_cast<const uint4 *>(vp + 8);
                    } else {
                        auto vr = reader.vrow(sv);
                        o0 = reader.v_at(vr, d_base + 0);
                        o1 = reader.v_at(vr, d_base + 8);
                    }
                } else {
                    const uint16_t *vp = v_cache + kv_row_off(sv) + d_base;
                    o0 = *reinterpret_cast<const uint4 *>(vp + 0);
                    o1 = *reinterpret_cast<const uint4 *>(vp + 8);
                }
            };
            uint4 v0, v1;
            fetch_v_pair(0, v0, v1);
            for (int j_sub = 0; j_sub < Bc; j_sub += kSubJ) {
                auto store_vt = [&](int d_off, const uint4 &val) {
                    const uint32_t p0 = (k4 & 1) ? val.x : val.y;
                    const uint32_t p1 = (k4 & 1) ? val.z : val.w;
                    const uint32_t r0 = dsa_shfl_xor_u32<0xB1>(p0);
                    const uint32_t r1 = dsa_shfl_xor_u32<0xB1>(p1);
                    const uint32_t q_lo0 = (k4 & 1) ? r0 : val.x;
                    const uint32_t q_lo1 = (k4 & 1) ? val.y : r0;
                    const uint32_t q_hi0 = (k4 & 1) ? r1 : val.z;
                    const uint32_t q_hi1 = (k4 & 1) ? val.w : r1;
                    const uint32_t s0 = dsa_shfl_xor_u32<0x4E>((k4 & 2) ? q_lo0 : q_hi0);
                    const uint32_t s1 = dsa_shfl_xor_u32<0x4E>((k4 & 2) ? q_lo1 : q_hi1);
                    const uint32_t k0w = (k4 & 2) ? s0    : q_lo0;
                    const uint32_t k1w = (k4 & 2) ? s1    : q_lo1;
                    const uint32_t k2w = (k4 & 2) ? q_hi0 : s0;
                    const uint32_t k3w = (k4 & 2) ? q_hi1 : s1;
                    const uint2 row_even = make_uint2((k0w & 0xFFFFu) | (k1w << 16), (k2w & 0xFFFFu) | (k3w << 16));
                    const uint2 row_odd  = make_uint2((k0w >> 16) | (k1w & 0xFFFF0000u), (k2w >> 16) | (k3w & 0xFFFF0000u));
                    const int d_row = d_off + k4 * 2;
                    *reinterpret_cast<uint2 *>(&s_Vt[d_row + 0][j_dst]) = row_even;
                    *reinterpret_cast<uint2 *>(&s_Vt[d_row + 1][j_dst]) = row_odd;
                };
                store_vt(d_base + 0, v0);
                store_vt(d_base + 8, v1);
                // Overlap next subtile's DRAM V-loads with the LDS barrier and current subtile's WMMAs.
                uint4 v0_nxt, v1_nxt;
                const bool has_nxt = (j_sub + kSubJ < Bc);
                if (has_nxt) fetch_v_pair(j_sub + kSubJ, v0_nxt, v1_nxt);
                lds_barrier();
                // Preload next 128-key s_key_idx right after all threads finished reading this chunk's last subtile.
                if (!has_nxt && j0 + Bc < total_keys) fill_key_idx(j0 + Bc);
                const wmma_bf16x16 a_hi = wmma_load_rows_a16(&s_P[0][j_sub], kPLd);
                const wmma_bf16x16 a_lo = kPlo ? wmma_load_rows_a16(&s_Plo[0][j_sub], kPLd) : wmma_bf16x16{};
                const wmma_bf16x16 b0 = wmma_load_rows_a16(&s_Vt[wid * 16][0], kVtLd);
                const wmma_bf16x16 b1 = wmma_load_rows_a16(&s_Vt[128 + wid * 16][0], kVtLd);
                O_acc[0] = wmma_bf16(a_hi, b0, O_acc[0]);
                O_acc[1] = wmma_bf16(a_hi, b1, O_acc[1]);
                if constexpr (kPlo) {
                    O_acc[0] = wmma_bf16(a_lo, b0, O_acc[0]);
                    O_acc[1] = wmma_bf16(a_lo, b1, O_acc[1]);
                }
                if (has_nxt) { v0 = v0_nxt; v1 = v1_nxt; }
                lds_barrier();
            }
        }
    }

#pragma unroll
    for (int d_half = 0; d_half < 2; ++d_half) {
        const int col = (d_half * 8 + wid) * 16 + r_lane;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int row = wmma_c_row(v);
            const float denom = s_l[row];
            const float val = (denom > 0.0f) ? (O_acc[d_half][v] / denom) : 0.0f;
            out[(t * Hq + row) * D + col] = f32_to_bf16_bits(val);
        }
    }
}

template <typename T>
__launch_bounds__(256) __global__
void split_dsa_q_kv8_kernel(const T *__restrict__ qkv, T *__restrict__ q_out, T *__restrict__ verify_kv_out,
                            int64_t T_len, int64_t q_dim, int64_t kv_dim) {
    const int64_t row_w = q_dim + 2 * kv_dim;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= T_len * row_w) return;
    const int64_t t = idx / row_w;
    const int64_t c = idx - t * row_w;
    if (c < q_dim) {
        q_out[t * q_dim + c] = qkv[idx];
    } else if (verify_kv_out != nullptr) {
        verify_kv_out[t * (2 * kv_dim) + (c - q_dim)] = qkv[idx];
    }
}

}  // namespace

void dsa_mqa_attention_kv8(const void *q, const Kv8View &kv, const int32_t *topk_idx, void *out, int64_t T,
                           int64_t pos0, int64_t Hq, int64_t D, int64_t topk, float scale, Act act,
                           hipStream_t stream, float *split_ws, AttnPrecision precision, int64_t q_ts) {
    if (T <= 0) return;
    if (q_ts == 0) q_ts = Hq * D;
    FAF_CHECK(D == 256, "dsa_mqa_attention_kv8: expected D=256, got ", D);
    FAF_CHECK(kv.W == D, "dsa_mqa_attention_kv8: expected kv.W=", D, ", got ", kv.W);
    const bool wmma = (act == Act::BF16 && Hq == 16 && D == 256 && T >= 32);
    FAF_CHECK(q_ts == Hq * D || wmma,
                "dsa_mqa_attention_kv8: row stride of q needs the v2 BF16 prefill kernel");
    if (wmma) {
        const bool staged = (kv.staged_k != nullptr && kv.staged_v != nullptr &&
                             kv.staged_rows >= kv8_exact_from(pos0 + T - 1));
        // Single exact BF16x2 path (P as BF16 hi + lo); shortcut kPlo=false retired.
        (void)precision;
        if (staged) {
            hipLaunchKernelGGL((dsa_mqa_prefill_wmma_v2_kernel<true, true, true>), dim3(static_cast<unsigned>(T)),
                               dim3(256), 0, stream, static_cast<const uint16_t *>(q), kv, nullptr, nullptr, topk_idx,
                               static_cast<uint16_t *>(out), T, pos0, topk, scale, q_ts, nullptr, 0);
        } else {
            hipLaunchKernelGGL((dsa_mqa_prefill_wmma_v2_kernel<true, false, true>), dim3(static_cast<unsigned>(T)),
                               dim3(256), 0, stream, static_cast<const uint16_t *>(q), kv, nullptr, nullptr, topk_idx,
                               static_cast<uint16_t *>(out), T, pos0, topk, scale, q_ts, nullptr, 0);
        }
    } else if (split_ws != nullptr && T <= 16 && (pos0 + 1) >= 32) {
        const dim3 sgrid(static_cast<unsigned>(Hq), static_cast<unsigned>(T), static_cast<unsigned>(kDsaSplits));
        const dim3 mgrid(static_cast<unsigned>(Hq), static_cast<unsigned>(T));
        if (act == Act::BF16) {
            hipLaunchKernelGGL(dsa_mqa_split_kv8_kernel<uint16_t>, sgrid, dim3(32), 0, stream,
                               static_cast<const uint16_t *>(q), kv, topk_idx, split_ws, T, pos0, Hq, D, topk, scale);
            hipLaunchKernelGGL(dsa_mqa_merge_kernel<uint16_t>, mgrid, dim3(32), 0, stream, split_ws,
                               static_cast<uint16_t *>(out), T, Hq, D);
        } else {
            hipLaunchKernelGGL(dsa_mqa_split_kv8_kernel<float>, sgrid, dim3(32), 0, stream,
                               static_cast<const float *>(q), kv, topk_idx, split_ws, T, pos0, Hq, D, topk, scale);
            hipLaunchKernelGGL(dsa_mqa_merge_kernel<float>, mgrid, dim3(32), 0, stream, split_ws,
                               static_cast<float *>(out), T, Hq, D);
        }
    } else {
        const dim3 grid(static_cast<unsigned>(Hq), static_cast<unsigned>(T));
        if (act == Act::BF16) {
            hipLaunchKernelGGL(dsa_mqa_attention_kv8_kernel<uint16_t>, grid, dim3(32), 0, stream,
                               static_cast<const uint16_t *>(q), kv, topk_idx, static_cast<uint16_t *>(out), T, pos0,
                               Hq, D, topk, scale);
        } else {
            hipLaunchKernelGGL(dsa_mqa_attention_kv8_kernel<float>, grid, dim3(32), 0, stream,
                               static_cast<const float *>(q), kv, topk_idx, static_cast<float *>(out), T, pos0, Hq, D,
                               topk, scale);
        }
    }
    FAF_HIP_CHECK(hipGetLastError(), "dsa_mqa_attention_kv8 launch");
}

namespace {

__launch_bounds__(32) __global__
void dsa_mqa_attention_bf16z_kernel(const uint16_t *__restrict__ q, Bf16zView kv, const int32_t *__restrict__ topk_idx,
                                    uint16_t *__restrict__ out, int64_t T_len, int64_t pos0, int64_t Hq, int64_t D,
                                    int64_t topk, float scale) {
    const int lane = threadIdx.x & 31;
    const int64_t h = static_cast<int64_t>(blockIdx.x);
    const int64_t t = static_cast<int64_t>(blockIdx.y);
    if (h >= Hq || t >= T_len) return;

    const uint4 q4 = *reinterpret_cast<const uint4 *>(q + (t * Hq + h) * D + lane * 8);
    const uint32_t qw[4] = {q4.x, q4.y, q4.z, q4.w};
    float q_reg[8], acc[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        q_reg[j * 2 + 0] = __uint_as_float(qw[j] << 16);
        q_reg[j * 2 + 1] = __uint_as_float(qw[j] & 0xFFFF0000u);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

    const int64_t p = pos0 + t;
    const Bf16zReader reader(kv);
    const bool sparse = (topk_idx != nullptr) && (p + 1 > topk);
    const int64_t n_keys = sparse ? topk : (p + 1);
    const int32_t *idx_row = sparse ? (topk_idx + t * topk) : nullptr;
    float m_i = -FLT_MAX, l_i = 0.0f;

    for (int64_t j = 0; j < n_keys; ++j) {
        const int64_t s = sparse ? static_cast<int64_t>(idx_row[j]) : j;
        if (s < 0 || s > p) continue;
        const uint4 k4 = reader.k(s, lane * 8, 0);
        const uint4 v4 = reader.v(s, lane * 8, 0);
        const uint32_t kw[4] = {k4.x, k4.y, k4.z, k4.w};
        const uint32_t vw[4] = {v4.x, v4.y, v4.z, v4.w};
        float dot = 0.0f, v_reg[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dot += q_reg[i * 2 + 0] * __uint_as_float(kw[i] << 16);
            dot += q_reg[i * 2 + 1] * __uint_as_float(kw[i] & 0xFFFF0000u);
            v_reg[i * 2 + 0] = __uint_as_float(vw[i] << 16);
            v_reg[i * 2 + 1] = __uint_as_float(vw[i] & 0xFFFF0000u);
        }
        dot = __shfl(wave32_sum(dot) * scale, 0, 32);
        const float m_new = fmaxf(m_i, dot);
        const float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
        const float pv = expf(dot - m_new);
        l_i = fmaf(l_i, alpha, pv);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(acc[i], alpha, pv * v_reg[i]);
        m_i = m_new;
    }
    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    uint16_t *o = out + (t * Hq + h) * D + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) store(o, i, acc[i] * inv_l);
}

}  // namespace

void dsa_mqa_attention_bf16z(const void *q, const Bf16zView &kv, const int32_t *topk_idx, void *out, int64_t T,
                             int64_t pos0, int64_t Hq, int64_t D, int64_t topk, float scale, Act act,
                             hipStream_t stream) {
    if (T <= 0) return;
    FAF_CHECK(act == Act::BF16, "dsa_mqa_attention_bf16z: requires BF16 activations");
    FAF_CHECK(D == 256 && kv.W == D && kv.page_stride >= static_cast<int64_t>(bf16z_plane_bytes(D)),
              "dsa_mqa_attention_bf16z: bad bf16z geometry W=", kv.W, " page_stride=", kv.page_stride);
    const dim3 grid(static_cast<unsigned>(Hq), static_cast<unsigned>(T));
    hipLaunchKernelGGL(dsa_mqa_attention_bf16z_kernel, grid, dim3(32), 0, stream,
                       static_cast<const uint16_t *>(q), kv, topk_idx, static_cast<uint16_t *>(out),
                       T, pos0, Hq, D, topk, scale);
    FAF_HIP_CHECK(hipGetLastError(), "dsa_mqa_attention_bf16z launch");
}

void split_dsa_q_kv8(const void *qkv, void *q_out, void *verify_kv_out, int64_t T, int64_t q_dim, int64_t kv_dim,
                     Act act, hipStream_t stream) {
    if (T <= 0) return;
    const int64_t total = T * (q_dim + 2 * kv_dim);
    const dim3 grid(static_cast<unsigned>((total + 255) / 256));
    if (act == Act::BF16) {
        hipLaunchKernelGGL(split_dsa_q_kv8_kernel<uint16_t>, grid, dim3(256), 0, stream,
                           static_cast<const uint16_t *>(qkv), static_cast<uint16_t *>(q_out),
                           static_cast<uint16_t *>(verify_kv_out), T, q_dim, kv_dim);
    } else {
        hipLaunchKernelGGL(split_dsa_q_kv8_kernel<float>, grid, dim3(256), 0, stream, static_cast<const float *>(qkv),
                           static_cast<float *>(q_out), static_cast<float *>(verify_kv_out), T, q_dim, kv_dim);
    }
    FAF_HIP_CHECK(hipGetLastError(), "split_dsa_q_kv8 launch");
}

}  // namespace faf::kernels
