#include "kernels/dit_adaln.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/math_utils.hpp"

#include <cstdint>

namespace strix::kernels {

namespace {

constexpr int kThreads = 256;

template <typename T> __device__ inline float load_as_f32(const T *p);
template <> __device__ inline float load_as_f32<float>(const float *p) { return *p; }
template <> __device__ inline float load_as_f32<uint16_t>(const uint16_t *p) { return bf16_bits_to_f32(*p); }
template <typename T> __device__ inline void store_f32(T *p, float v);
template <> __device__ inline void store_f32<float>(float *p, float v) { *p = v; }
template <> __device__ inline void store_f32<uint16_t>(uint16_t *p, float v) { *p = f32_to_bf16_bits(v); }

// One block per row; the stream's scale/gate vector is selected by r < rows_p.
template <typename T>
__global__ void __launch_bounds__(kThreads)
    dit_modulate_kernel(const T *x, const uint16_t *scale_t, const uint16_t *scale_i, T *out, int64_t rows_p,
                        int64_t rows, int64_t d) {
    const int64_t r = blockIdx.x;
    if (r >= rows) return;
    const uint16_t *sc = r < rows_p ? scale_t : scale_i;
    const T *xr = x + r * d;
    T *orow = out + r * d;
    for (int64_t j = threadIdx.x; j < d; j += kThreads)
        store_f32(orow + j, load_as_f32(xr + j) * (1.0f + bf16_bits_to_f32(sc[j])));
}

template <typename T>
__global__ void __launch_bounds__(kThreads)
    dit_gate_residual_kernel(const T *x, const T *delta, const uint16_t *gate_t, const uint16_t *gate_i, T *out,
                             int64_t rows_p, int64_t rows, int64_t d) {
    const int64_t r = blockIdx.x;
    if (r >= rows) return;
    const uint16_t *g = r < rows_p ? gate_t : gate_i;
    const T *xr = x + r * d, *dr = delta + r * d;
    T *orow = out + r * d;
    for (int64_t j = threadIdx.x; j < d; j += kThreads) {
        const float gt = bf16_bits_to_f32(g[j]);
        store_f32(orow + j, load_as_f32(xr + j) + tanhf(gt) * load_as_f32(dr + j));
    }
}

template <typename T>
__global__ void __launch_bounds__(kThreads)
    dit_add_kernel(const T *x, const T *delta, T *out, int64_t rows, int64_t d) {
    const int64_t r = blockIdx.x;
    if (r >= rows) return;
    const T *xr = x + r * d, *dr = delta + r * d;
    T *orow = out + r * d;
    for (int64_t j = threadIdx.x; j < d; j += kThreads)
        store_f32(orow + j, load_as_f32(xr + j) + load_as_f32(dr + j));
}

template <typename T>
__global__ void __launch_bounds__(kThreads)
    flux2_modulate_kernel(const T *x, const uint16_t *shift_t, const uint16_t *scale_t, const uint16_t *shift_i,
                          const uint16_t *scale_i, T *out, int64_t rows_p, int64_t rows, int64_t d) {
    const int64_t r = blockIdx.x;
    if (r >= rows) return;
    const uint16_t *sh = r < rows_p ? shift_t : shift_i;
    const uint16_t *sc = r < rows_p ? scale_t : scale_i;
    const T *xr = x + r * d;
    T *orow = out + r * d;
    for (int64_t j = threadIdx.x; j < d; j += kThreads)
        store_f32(orow + j, load_as_f32(xr + j) * (1.0f + bf16_bits_to_f32(sc[j])) + bf16_bits_to_f32(sh[j]));
}

template <typename T>
__global__ void __launch_bounds__(kThreads)
    flux2_gate_residual_kernel(const T *x, const T *delta, const uint16_t *gate_t, const uint16_t *gate_i, T *out,
                               int64_t rows_p, int64_t rows, int64_t d) {
    const int64_t r = blockIdx.x;
    if (r >= rows) return;
    const uint16_t *g = r < rows_p ? gate_t : gate_i;
    const T *xr = x + r * d, *dr = delta + r * d;
    T *orow = out + r * d;
    for (int64_t j = threadIdx.x; j < d; j += kThreads)
        store_f32(orow + j, load_as_f32(xr + j) + bf16_bits_to_f32(g[j]) * load_as_f32(dr + j));
}

template <typename T> __global__ void act_silu_kernel(T *x, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n; i += gridDim.x * (int64_t)blockDim.x) {
        const float v = load_as_f32(x + i);
        store_f32(x + i, v / (1.0f + expf(-v)));
    }
}

template <typename T> __global__ void __launch_bounds__(kThreads)
    dit_copy_rows_kernel(const T *src, T *dst, int64_t rows, int64_t row_w, int64_t src_ts, int64_t dst_ts) {
    const int64_t r = blockIdx.x;
    if (r >= rows) return;
    const T *srow = src + r * src_ts;
    T *drow = dst + r * dst_ts;
    for (int64_t j = threadIdx.x; j < row_w; j += kThreads) drow[j] = srow[j];
}

}  // namespace

void dit_modulate(const void *x, const uint16_t *scale_t, const uint16_t *scale_i, void *out, int64_t rows_p,
                  int64_t rows, int64_t d, Act act, hipStream_t stream) {
    const char *fn = "dit_modulate";
    STRIX_CHECK(x != nullptr && scale_t != nullptr && scale_i != nullptr && out != nullptr, fn, ": null pointer");
    STRIX_CHECK(rows_p >= 0 && rows_p <= rows && rows >= 1 && d >= 1, fn, ": rows_p=", rows_p, " rows=", rows,
                " d=", d);
    if (act == Act::F32)
        dit_modulate_kernel<float><<<dim3((unsigned)rows), dim3(kThreads), 0, stream>>>(
            (const float *)x, scale_t, scale_i, (float *)out, rows_p, rows, d);
    else
        dit_modulate_kernel<uint16_t><<<dim3((unsigned)rows), dim3(kThreads), 0, stream>>>(
            (const uint16_t *)x, scale_t, scale_i, (uint16_t *)out, rows_p, rows, d);
    STRIX_HIP_CHECK_LAUNCH(fn, " rows=", rows, " d=", d, " ", act_name(act));
}

void dit_gate_residual(const void *x, const void *delta, const uint16_t *gate_t, const uint16_t *gate_i, void *out,
                       int64_t rows_p, int64_t rows, int64_t d, Act act, hipStream_t stream) {
    const char *fn = "dit_gate_residual";
    STRIX_CHECK(x != nullptr && delta != nullptr && gate_t != nullptr && gate_i != nullptr && out != nullptr, fn,
                ": null pointer");
    STRIX_CHECK(rows_p >= 0 && rows_p <= rows && rows >= 1 && d >= 1, fn, ": rows_p=", rows_p, " rows=", rows,
                " d=", d);
    if (act == Act::F32)
        dit_gate_residual_kernel<float><<<dim3((unsigned)rows), dim3(kThreads), 0, stream>>>(
            (const float *)x, (const float *)delta, gate_t, gate_i, (float *)out, rows_p, rows, d);
    else
        dit_gate_residual_kernel<uint16_t><<<dim3((unsigned)rows), dim3(kThreads), 0, stream>>>(
            (const uint16_t *)x, (const uint16_t *)delta, gate_t, gate_i, (uint16_t *)out, rows_p, rows, d);
    STRIX_HIP_CHECK_LAUNCH(fn, " rows=", rows, " d=", d, " ", act_name(act));
}

void dit_add(const void *x, const void *delta, void *out, int64_t rows, int64_t d, Act act, hipStream_t stream) {
    const char *fn = "dit_add";
    STRIX_CHECK(x != nullptr && delta != nullptr && out != nullptr, fn, ": null pointer");
    STRIX_CHECK(rows >= 1 && d >= 1, fn, ": rows=", rows, " d=", d);
    if (act == Act::F32)
        dit_add_kernel<float><<<dim3((unsigned)rows), dim3(kThreads), 0, stream>>>((const float *)x, (const float *)delta,
                                                                                   (float *)out, rows, d);
    else
        dit_add_kernel<uint16_t><<<dim3((unsigned)rows), dim3(kThreads), 0, stream>>>(
            (const uint16_t *)x, (const uint16_t *)delta, (uint16_t *)out, rows, d);
    STRIX_HIP_CHECK_LAUNCH(fn, " rows=", rows, " d=", d, " ", act_name(act));
}

void flux2_modulate(const void *x, const uint16_t *shift_t, const uint16_t *scale_t, const uint16_t *shift_i,
                    const uint16_t *scale_i, void *out, int64_t rows_p, int64_t rows, int64_t d, Act act,
                    hipStream_t stream) {
    const char *fn = "flux2_modulate";
    STRIX_CHECK(x != nullptr && shift_t != nullptr && scale_t != nullptr && shift_i != nullptr && scale_i != nullptr &&
                    out != nullptr,
                fn, ": null pointer");
    STRIX_CHECK(rows_p >= 0 && rows_p <= rows && rows >= 1 && d >= 1, fn, ": rows_p=", rows_p, " rows=", rows, " d=", d);
    if (act == Act::F32)
        flux2_modulate_kernel<float><<<dim3((unsigned)rows), dim3(kThreads), 0, stream>>>(
            (const float *)x, shift_t, scale_t, shift_i, scale_i, (float *)out, rows_p, rows, d);
    else
        flux2_modulate_kernel<uint16_t><<<dim3((unsigned)rows), dim3(kThreads), 0, stream>>>(
            (const uint16_t *)x, shift_t, scale_t, shift_i, scale_i, (uint16_t *)out, rows_p, rows, d);
    STRIX_HIP_CHECK_LAUNCH(fn, " rows=", rows, " d=", d, " ", act_name(act));
}

void flux2_gate_residual(const void *x, const void *delta, const uint16_t *gate_t, const uint16_t *gate_i, void *out,
                         int64_t rows_p, int64_t rows, int64_t d, Act act, hipStream_t stream) {
    const char *fn = "flux2_gate_residual";
    STRIX_CHECK(x != nullptr && delta != nullptr && gate_t != nullptr && gate_i != nullptr && out != nullptr, fn,
                ": null pointer");
    STRIX_CHECK(rows_p >= 0 && rows_p <= rows && rows >= 1 && d >= 1, fn, ": rows_p=", rows_p, " rows=", rows, " d=", d);
    if (act == Act::F32)
        flux2_gate_residual_kernel<float><<<dim3((unsigned)rows), dim3(kThreads), 0, stream>>>(
            (const float *)x, (const float *)delta, gate_t, gate_i, (float *)out, rows_p, rows, d);
    else
        flux2_gate_residual_kernel<uint16_t><<<dim3((unsigned)rows), dim3(kThreads), 0, stream>>>(
            (const uint16_t *)x, (const uint16_t *)delta, gate_t, gate_i, (uint16_t *)out, rows_p, rows, d);
    STRIX_HIP_CHECK_LAUNCH(fn, " rows=", rows, " d=", d, " ", act_name(act));
}

void act_silu(void *x, int64_t n, Act act, hipStream_t stream) {
    const char *fn = "act_silu";
    STRIX_CHECK(x != nullptr && n >= 1, fn, ": null pointer or n=", n);
    const int64_t blocks = std::min<int64_t>((n + kThreads - 1) / kThreads, 1024);
    if (act == Act::F32)
        act_silu_kernel<float><<<dim3((unsigned)blocks), dim3(kThreads), 0, stream>>>((float *)x, n);
    else
        act_silu_kernel<uint16_t><<<dim3((unsigned)blocks), dim3(kThreads), 0, stream>>>((uint16_t *)x, n);
    STRIX_HIP_CHECK_LAUNCH(fn, " n=", n, " ", act_name(act));
}

void dit_copy_rows(const void *src, void *dst, int64_t rows, int64_t row_w, int64_t src_ts, int64_t dst_ts, Act act,
                   hipStream_t stream) {
    const char *fn = "dit_copy_rows";
    STRIX_CHECK(src != nullptr && dst != nullptr, fn, ": null pointer");
    STRIX_CHECK(rows >= 1 && row_w >= 1 && src_ts >= row_w && dst_ts >= row_w, fn, ": rows=", rows, " row_w=", row_w,
                " src_ts=", src_ts, " dst_ts=", dst_ts);
    if (act == Act::F32)
        dit_copy_rows_kernel<float><<<dim3((unsigned)rows), dim3(kThreads), 0, stream>>>((const float *)src,
                                                                                         (float *)dst, rows, row_w,
                                                                                         src_ts, dst_ts);
    else
        dit_copy_rows_kernel<uint16_t><<<dim3((unsigned)rows), dim3(kThreads), 0, stream>>>(
            (const uint16_t *)src, (uint16_t *)dst, rows, row_w, src_ts, dst_ts);
    STRIX_HIP_CHECK_LAUNCH(fn, " rows=", rows, " row_w=", row_w, " ", act_name(act));
}

}  // namespace strix::kernels
