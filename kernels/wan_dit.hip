#include "kernels/wan_dit.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/math_utils.hpp"
#include "kernels/rope_math.hpp"

#include <cstdint>

namespace strix::kernels {
namespace {

constexpr int kDitRopeThreads = 128;  // one pair per thread at d = 128 (64 pairs)

template <typename T> __device__ inline float load_as_f32(const T *p);
template <> __device__ inline float load_as_f32<float>(const float *p) { return *p; }
template <> __device__ inline float load_as_f32<uint16_t>(const uint16_t *p) { return bf16_bits_to_f32(*p); }
template <typename T> __device__ inline void store_f32(T *p, float v);
template <> __device__ inline void store_f32<float>(float *p, float v) { *p = v; }
template <> __device__ inline void store_f32<uint16_t>(uint16_t *p, float v) { *p = f32_to_bf16_bits(v); }

// Standalone 3-axis rotate-half rope (no norm): pair (2i, 2i+1) rotates by pos3[row, axis] *
// inv_freq[i]. out == x is safe (each pair is read and written by one thread).
template <typename T>
__global__ void __launch_bounds__(kDitRopeThreads)
    dit_rope_apply_kernel(const T *x, T *out, int64_t rows, int64_t heads, int64_t d, const int64_t *pos3,
                          const float *inv_freq, int64_t a0, int64_t a1, int64_t x_ts, int64_t out_ts) {
    constexpr bool kBF16 = sizeof(T) == 2;
    const int64_t row = blockIdx.x;
    const int64_t head = blockIdx.y;
    const int64_t base_x = row * x_ts + head * d;
    const int64_t base_o = row * out_ts + head * d;
    const int64_t half = d / 2;
    const int64_t p0 = pos3[row * 3], p1 = pos3[row * 3 + 1], p2 = pos3[row * 3 + 2];
    for (int64_t i = threadIdx.x; i < half; i += kDitRopeThreads) {
        const int64_t pos = i < a0 ? p0 : (i < a0 + a1 ? p1 : p2);
        float c, s;
        rope_math::cos_sin<kBF16>(pos, inv_freq[i], 1.0f, c, s);
        const float x0 = load_as_f32(x + base_x + 2 * i);
        const float x1 = load_as_f32(x + base_x + 2 * i + 1);
        float y0, y1;
        rope_math::rotate<kBF16>(x0, x1, c, s, y0, y1);
        store_f32(out + base_o + 2 * i, y0);
        store_f32(out + base_o + 2 * i + 1, y1);
    }
}

// out[r, j] = cast(f32(x[r, j]) * (1 + f32(scale[j])) + f32(shift[j])); scale/shift are [d].
template <typename T>
__global__ void wan_modulate_kernel(const T *x, const T *scale, const T *shift, T *out, int64_t rows, int64_t d) {
    const int64_t total = rows * d;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t j = idx % d;
        const float v = load_as_f32(x + idx);
        const float sc = load_as_f32(scale + j);
        const float sh = load_as_f32(shift + j);
        store_f32(out + idx, v * (1.0f + sc) + sh);
    }
}

// out[r, j] = cast(f32(x[r, j]) + f32(delta[r, j]) * f32(gate[j])); gate is [d].
template <typename T>
__global__ void wan_gated_add_kernel(const T *x, const T *delta, const T *gate, T *out, int64_t rows, int64_t d) {
    const int64_t total = rows * d;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t j = idx % d;
        const float v = load_as_f32(x + idx);
        const float dl = load_as_f32(delta + idx);
        const float g = load_as_f32(gate + j);
        store_f32(out + idx, v + dl * g);
    }
}

// out[i] = cast(f32(a[i]) + f32(b[i])).
template <typename T>
__global__ void wan_add_kernel(const T *a, const T *b, T *out, int64_t n) {
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n;
         idx += (int64_t)gridDim.x * blockDim.x)
        store_f32(out + idx, load_as_f32(a + idx) + load_as_f32(b + idx));
}

unsigned wan_grid(int64_t total) {
    const int64_t need = (total + kDitRopeThreads - 1) / kDitRopeThreads;
    return (unsigned)(need < 1 ? 1 : (need > 2147483647LL ? 2147483647LL : need));
}

}  // namespace

void dit_rope_apply(const void *x, void *out, int64_t rows, int64_t heads, int64_t d, const int64_t *pos3,
                    const float *inv_freq, int64_t a0, int64_t a1, int64_t x_ts, int64_t out_ts, Act act,
                    hipStream_t stream) {
    const char *fn = "dit_rope_apply";
    STRIX_CHECK(x != nullptr && out != nullptr && pos3 != nullptr && inv_freq != nullptr, fn, ": null pointer");
    STRIX_CHECK(d == 128, fn, ": head dim ", d, ", this kernel is built for 128");
    STRIX_CHECK(rows >= 1 && heads >= 1, fn, ": rows=", rows, " heads=", heads);
    STRIX_CHECK(x_ts >= heads * d && out_ts >= heads * d, fn, ": row strides ", x_ts, "/", out_ts,
                " smaller than one row (", heads * d, ")");
    STRIX_CHECK(a0 >= 0 && a1 >= 0 && a0 + a1 <= d / 2, fn, ": axis pairs a0=", a0, " a1=", a1);
    STRIX_CHECK(reinterpret_cast<uintptr_t>(pos3) % 8 == 0, fn, ": pos3 ", (const void *)pos3, " not 8-byte aligned");
    STRIX_CHECK(act == Act::F32 || act == Act::BF16, fn, ": unsupported activation dtype ", (int)act);
    if (act == Act::F32)
        dit_rope_apply_kernel<float><<<dim3((unsigned)rows, (unsigned)heads), dim3(kDitRopeThreads), 0, stream>>>(
            (const float *)x, (float *)out, rows, heads, d, pos3, inv_freq, a0, a1, x_ts, out_ts);
    else
        dit_rope_apply_kernel<uint16_t><<<dim3((unsigned)rows, (unsigned)heads), dim3(kDitRopeThreads), 0, stream>>>(
            (const uint16_t *)x, (uint16_t *)out, rows, heads, d, pos3, inv_freq, a0, a1, x_ts, out_ts);
    STRIX_HIP_CHECK_LAUNCH(fn, " rows=", rows, " heads=", heads, " ", act_name(act));
}

void wan_modulate(const void *x, const void *scale, const void *shift, void *out, int64_t rows, int64_t d, Act act,
                  hipStream_t stream) {
    const char *fn = "wan_modulate";
    STRIX_CHECK(x != nullptr && scale != nullptr && shift != nullptr && out != nullptr, fn, ": null pointer");
    STRIX_CHECK(act == Act::F32 || act == Act::BF16, fn, ": unsupported activation dtype ", (int)act);
    if (act == Act::F32)
        wan_modulate_kernel<float><<<wan_grid(rows * d), kDitRopeThreads, 0, stream>>>(
            (const float *)x, (const float *)scale, (const float *)shift, (float *)out, rows, d);
    else
        wan_modulate_kernel<uint16_t><<<wan_grid(rows * d), kDitRopeThreads, 0, stream>>>(
            (const uint16_t *)x, (const uint16_t *)scale, (const uint16_t *)shift, (uint16_t *)out, rows, d);
    STRIX_HIP_CHECK_LAUNCH(fn, " rows=", rows, " d=", d, " ", act_name(act));
}

void wan_gated_add(const void *x, const void *delta, const void *gate, void *out, int64_t rows, int64_t d, Act act,
                   hipStream_t stream) {
    const char *fn = "wan_gated_add";
    STRIX_CHECK(x != nullptr && delta != nullptr && gate != nullptr && out != nullptr, fn, ": null pointer");
    STRIX_CHECK(act == Act::F32 || act == Act::BF16, fn, ": unsupported activation dtype ", (int)act);
    if (act == Act::F32)
        wan_gated_add_kernel<float><<<wan_grid(rows * d), kDitRopeThreads, 0, stream>>>(
            (const float *)x, (const float *)delta, (const float *)gate, (float *)out, rows, d);
    else
        wan_gated_add_kernel<uint16_t><<<wan_grid(rows * d), kDitRopeThreads, 0, stream>>>(
            (const uint16_t *)x, (const uint16_t *)delta, (const uint16_t *)gate, (uint16_t *)out, rows, d);
    STRIX_HIP_CHECK_LAUNCH(fn, " rows=", rows, " d=", d, " ", act_name(act));
}

void wan_add(const void *a, const void *b, void *out, int64_t n, Act act, hipStream_t stream) {
    const char *fn = "wan_add";
    STRIX_CHECK(a != nullptr && b != nullptr && out != nullptr, fn, ": null pointer");
    STRIX_CHECK(act == Act::F32 || act == Act::BF16, fn, ": unsupported activation dtype ", (int)act);
    if (act == Act::F32)
        wan_add_kernel<float><<<wan_grid(n), kDitRopeThreads, 0, stream>>>((const float *)a, (const float *)b,
                                                                           (float *)out, n);
    else
        wan_add_kernel<uint16_t><<<wan_grid(n), kDitRopeThreads, 0, stream>>>((const uint16_t *)a, (const uint16_t *)b,
                                                                              (uint16_t *)out, n);
    STRIX_HIP_CHECK_LAUNCH(fn, " n=", n, " ", act_name(act));
}

}  // namespace strix::kernels
