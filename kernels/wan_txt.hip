#include "kernels/wan_txt.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/math_utils.hpp"  // device bf16_bits_to_f32 / f32_to_bf16_bits

#include <cmath>
#include <cstdint>

namespace strix::kernels {

namespace {

template <typename T> __device__ inline float load_as_f32(const T *p);
template <> __device__ inline float load_as_f32<float>(const float *p) { return *p; }
template <> __device__ inline float load_as_f32<uint16_t>(const uint16_t *p) { return bf16_bits_to_f32(*p); }
template <typename T> __device__ inline void store_f32(T *p, float v);
template <> __device__ inline void store_f32<float>(float *p, float v) { *p = v; }
template <> __device__ inline void store_f32<uint16_t>(uint16_t *p, float v) { *p = f32_to_bf16_bits(v); }

constexpr int kTxtThreads = 256;

// ---------------------------------------------------------------- embedding gather
// One block per output row; the row's d values are copied in parallel. A pure copy (no arithmetic).
__global__ void __launch_bounds__(kTxtThreads) umt5_embed_kernel(const uint16_t *weight, const int32_t *token_ids,
                                                                  uint16_t *out, int64_t d) {
    const int64_t r = blockIdx.x;
    const int64_t token = (int64_t)token_ids[r];
    const uint16_t *src = weight + token * d;
    uint16_t *dst = out + r * d;
    for (int64_t i = threadIdx.x; i < d; i += blockDim.x) dst[i] = src[i];
}

// ---------------------------------------------------------------- gated GEGLU product
// out[i] = gelu_tanh(gate[i]) * up[i]. gelu_tanh(x) = 0.5 x (1 + tanh(sqrt(2/pi)(x + 0.044715 x^3))).
__global__ void __launch_bounds__(kTxtThreads) umt5_gelu_mul_kernel(const uint16_t *gate, const uint16_t *up,
                                                                     uint16_t *out, int64_t n) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    const float c = 0.7978845608028654f;  // sqrt(2/pi)
    for (int64_t i = idx; i < n; i += stride) {
        const float g = bf16_bits_to_f32(gate[i]);
        const float u = bf16_bits_to_f32(up[i]);
        const float gel = 0.5f * g * (1.0f + tanhf(c * (g + 0.044715f * g * g * g)));
        out[i] = f32_to_bf16_bits(gel * u);
    }
}

// ---------------------------------------------------------------- UMT5 self-attention + rel-position bias
// One block per (query row, head). scores live in dynamic shared memory (seq FP32) with a reduction
// scratch (blockDim FP32). No 1/sqrt(d) scaling; the binned relative-position bias and the mask are
// added to the FP32 scores before an FP32 softmax; the output is the softmax-weighted sum of v.
__global__ void __launch_bounds__(kTxtThreads) umt5_attn_kernel(const uint16_t *q, const uint16_t *k,
                                                                 const uint16_t *v, const int32_t *bucket,
                                                                 const uint16_t *bias_w, const float *mask_eff,
                                                                 uint16_t *out, int64_t seq, int64_t heads,
                                                                 int64_t hd) {
    extern __shared__ float sh[];
    float *scores = sh;          // [seq]
    float *red = sh + seq;       // [blockDim.x] reduction scratch
    const int64_t qi = blockIdx.x;
    const int64_t h = blockIdx.y;
    const int64_t tid = threadIdx.x;
    const int64_t nthr = blockDim.x;
    const int64_t row = qi * heads * hd + h * hd;  // this (query, head)'s offset into the [seq, heads*hd] rows

    // scores[k] = q_qi . k_k + bias_w[bucket[qi,k], h] + mask_eff[k]
    for (int64_t kk = tid; kk < seq; kk += nthr) {
        const uint16_t *qp = q + row;
        const uint16_t *kp = k + kk * heads * hd + h * hd;
        float acc = 0.0f;
        for (int64_t d = 0; d < hd; ++d) acc += bf16_bits_to_f32(qp[d]) * bf16_bits_to_f32(kp[d]);
        const int64_t b = (int64_t)bucket[qi * seq + kk];
        acc += bf16_bits_to_f32(bias_w[b * heads + h]);
        acc += mask_eff[kk];
        scores[kk] = acc;
    }
    __syncthreads();

    // max over the row (tree reduce over the reduction scratch).
    float lmax = -INFINITY;
    for (int64_t kk = tid; kk < seq; kk += nthr) lmax = fmaxf(lmax, scores[kk]);
    red[tid] = lmax;
    __syncthreads();
    for (int64_t s = nthr >> 1; s > 0; s >>= 1) {
        if (tid < s) red[tid] = fmaxf(red[tid], red[tid + s]);
        __syncthreads();
    }
    const float maxv = red[0];
    __syncthreads();

    // exp + sum (scores reused to hold the exp values).
    float lsum = 0.0f;
    for (int64_t kk = tid; kk < seq; kk += nthr) {
        const float e = expf(scores[kk] - maxv);
        scores[kk] = e;
        lsum += e;
    }
    red[tid] = lsum;
    __syncthreads();
    for (int64_t s = nthr >> 1; s > 0; s >>= 1) {
        if (tid < s) red[tid] = red[tid] + red[tid + s];
        __syncthreads();
    }
    const float inv = 1.0f / red[0];
    __syncthreads();

    // normalize to softmax, then out = sum_k softmax[k] * v_k.
    for (int64_t kk = tid; kk < seq; kk += nthr) scores[kk] *= inv;
    __syncthreads();
    for (int64_t d = tid; d < hd; d += nthr) {
        float acc = 0.0f;
        for (int64_t kk = 0; kk < seq; ++kk) acc += scores[kk] * bf16_bits_to_f32(v[kk * heads * hd + h * hd + d]);
        out[row + d] = f32_to_bf16_bits(acc);
    }
}

}  // namespace

// ---------------------------------------------------------------- launchers

void umt5_embed(const void *weight, const int32_t *token_ids, void *out, int64_t seq, int64_t d,
                hipStream_t stream) {
    const char *fn = "umt5_embed";
    STRIX_CHECK(weight && token_ids && out && seq >= 1 && d >= 1, fn, ": bad args");
    umt5_embed_kernel<<<(unsigned)seq, kTxtThreads, 0, stream>>>((const uint16_t *)weight, token_ids, (uint16_t *)out,
                                                                 d);
    STRIX_HIP_CHECK_LAUNCH(fn, " seq=", seq, " d=", d);
}

void umt5_gelu_mul(const void *gate, const void *up, void *out, int64_t n, hipStream_t stream) {
    const char *fn = "umt5_gelu_mul";
    STRIX_CHECK(gate && up && out && n >= 1, fn, ": bad args");
    const unsigned blocks = (unsigned)((n + kTxtThreads - 1) / kTxtThreads);
    umt5_gelu_mul_kernel<<<blocks, kTxtThreads, 0, stream>>>((const uint16_t *)gate, (const uint16_t *)up,
                                                             (uint16_t *)out, n);
    STRIX_HIP_CHECK_LAUNCH(fn, " n=", n);
}

void umt5_attn(const void *q, const void *k, const void *v, const int32_t *bucket, const void *bias_w,
               const float *mask_eff, void *out, int64_t seq, int64_t heads, int64_t hd, hipStream_t stream) {
    const char *fn = "umt5_attn";
    STRIX_CHECK(q && k && v && bucket && bias_w && mask_eff && out && seq >= 1 && heads >= 1 && hd >= 1, fn,
                ": bad args");
    const dim3 grid((unsigned)seq, (unsigned)heads);
    const size_t shmem = ((size_t)seq + kTxtThreads) * sizeof(float);
    umt5_attn_kernel<<<grid, kTxtThreads, shmem, stream>>>((const uint16_t *)q, (const uint16_t *)k,
                                                           (const uint16_t *)v, bucket, (const uint16_t *)bias_w,
                                                           mask_eff, (uint16_t *)out, seq, heads, hd);
    STRIX_HIP_CHECK_LAUNCH(fn, " seq=", seq, " heads=", heads, " hd=", hd);
}

}  // namespace strix::kernels
