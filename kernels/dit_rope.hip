#include "kernels/dit_rope.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/math_utils.hpp"
#include "kernels/rope_math.hpp"

#include <cstdint>

namespace strix::kernels {

namespace {

constexpr int kDitRopeThreads = 128;  // one dim per thread at d = 128

template <typename T> __device__ inline float load_as_f32(const T *p);
template <> __device__ inline float load_as_f32<float>(const float *p) { return *p; }
template <> __device__ inline float load_as_f32<uint16_t>(const uint16_t *p) { return bf16_bits_to_f32(*p); }
template <typename T> __device__ inline void store_f32(T *p, float v);
template <> __device__ inline void store_f32<float>(float *p, float v) { *p = v; }
template <> __device__ inline void store_f32<uint16_t>(uint16_t *p, float v) { *p = f32_to_bf16_bits(v); }

template <typename T>
__global__ void __launch_bounds__(kDitRopeThreads)
    dit_norm_rope_kernel(const T *x, const float *w, T *out, int64_t rows, int64_t heads, int64_t d, float eps,
                         const int64_t *pos3, const float *inv_freq, int64_t a0, int64_t a1, int64_t x_ts,
                         int64_t out_ts) {
    constexpr bool kBF16 = sizeof(T) == 2;
    const int64_t row = blockIdx.x;
    const int64_t head = blockIdx.y;
    const int64_t base_x = row * x_ts + head * d;
    const int64_t base_o = row * out_ts + head * d;
    __shared__ float stage[128];
    __shared__ float red[kDitRopeThreads / 32];

    // RMSNorm with the plain weight; the head's values are staged before any write, so
    // out == x is safe (every read of the slice finishes first).
    float ss = 0.0f;
    for (int64_t j = threadIdx.x; j < d; j += kDitRopeThreads) {
        const float v = load_as_f32(x + base_x + j);
        ss += v * v;
    }
    for (int o = 16; o; o >>= 1) ss += __shfl_down_sync(~0ull, ss, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int i = 0; i < kDitRopeThreads / 32; ++i) t += red[i];
        red[0] = t;
    }
    __syncthreads();
    const float rrms = rsqrtf(red[0] / (float)d + eps);
    for (int64_t j = threadIdx.x; j < d; j += kDitRopeThreads)
        stage[j] = load_as_f32(x + base_x + j) * rrms * w[j];
    __syncthreads();

    // Interleaved-pair rope - the Qwen-Image apply_rotary_emb_qwen convention, pairs (2i, 2i+1);
    // the axis comes from the contiguous segments over the pair index. (The LLM path rotates
    // half-split pairs - a different convention, kept in its own kernel.)
    const int64_t half = d / 2;
    const int64_t p0 = pos3[row * 3], p1 = pos3[row * 3 + 1], p2 = pos3[row * 3 + 2];
    for (int64_t i = threadIdx.x; i < half; i += kDitRopeThreads) {
        const int64_t pos = i < a0 ? p0 : (i < a0 + a1 ? p1 : p2);
        float c, s;
        rope_math::cos_sin<kBF16>(pos, inv_freq[i], 1.0f, c, s);
        float y0, y1;
        rope_math::rotate<kBF16>(stage[2 * i], stage[2 * i + 1], c, s, y0, y1);
        store_f32(out + base_o + 2 * i, y0);
        store_f32(out + base_o + 2 * i + 1, y1);
    }
}

}  // namespace

void dit_norm_rope(const void *x, const float *w, void *out, int64_t rows, int64_t heads, int64_t d, float eps,
                   const int64_t *pos3, const float *inv_freq, int64_t a0, int64_t a1, int64_t x_ts, int64_t out_ts,
                   Act act, hipStream_t stream) {
    const char *fn = "dit_norm_rope";
    STRIX_CHECK(x != nullptr && w != nullptr && out != nullptr && pos3 != nullptr && inv_freq != nullptr, fn,
                ": null pointer");
    STRIX_CHECK(d == 128, fn, ": head dim ", d, ", this kernel is built for 128");
    STRIX_CHECK(rows >= 1 && heads >= 1, fn, ": rows=", rows, " heads=", heads);
    STRIX_CHECK(x_ts >= heads * d && out_ts >= heads * d, fn, ": row strides ", x_ts, "/", out_ts,
                " smaller than one row (", heads * d, ")");
    STRIX_CHECK(a0 >= 0 && a1 >= 0 && a0 + a1 <= d / 2, fn, ": axis pairs a0=", a0, " a1=", a1, ", expected sum <= ",
                d / 2);
    STRIX_CHECK(std::isfinite(eps) && eps > 0, fn, ": eps=", eps);
    STRIX_CHECK(reinterpret_cast<uintptr_t>(pos3) % 8 == 0, fn, ": pos3 ", (const void *)pos3, " not 8-byte aligned");
    STRIX_CHECK(act == Act::F32 || act == Act::BF16, fn, ": unsupported activation dtype ", (int)act);
    if (act == Act::F32)
        dit_norm_rope_kernel<float><<<dim3((unsigned)rows, (unsigned)heads), dim3(kDitRopeThreads), 0, stream>>>(
            (const float *)x, w, (float *)out, rows, heads, d, eps, pos3, inv_freq, a0, a1, x_ts, out_ts);
    else
        dit_norm_rope_kernel<uint16_t><<<dim3((unsigned)rows, (unsigned)heads), dim3(kDitRopeThreads), 0, stream>>>(
            (const uint16_t *)x, w, (uint16_t *)out, rows, heads, d, eps, pos3, inv_freq, a0, a1, x_ts, out_ts);
    STRIX_HIP_CHECK_LAUNCH(fn, " rows=", rows, " heads=", heads, " ", act_name(act));
}

}  // namespace strix::kernels
