// Why is im2col_causal ~25 GB/s effective? Isolates write vs gather-read cost at the 352x640
// conv shape (T=4 H=352 W=640 C=512 kt=3 kh=3 kw=3, the top VAE conv). Variants:
//   full     - the production kernel
//   writezero- same launch, no gather (v=0): isolates the write side
// The gather-read side is then full - writezero.
#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "kernels/wan_vae.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace strix;

namespace {
template <typename T>
struct GpuBuf {
    T *ptr = nullptr;
    size_t count = 0;
    explicit GpuBuf(size_t n) : count(n) {
        if (n > 0) STRIX_HIP_CHECK(hipMalloc(&ptr, n * sizeof(T)));
    }
    ~GpuBuf() {
        if (ptr) (void)hipFree(ptr);
    }
};
}  // namespace

// Standalone copies of the two kernel forms so the bench does not depend on header internals.
__global__ void im2col_full(const uint16_t *x, uint16_t *out, int64_t T, int64_t H, int64_t W, int64_t C,
                            int64_t pad_h, int64_t pad_w, int64_t front_pad, int64_t cache_T) {
    const int64_t K = C * 27;
    const int64_t nrows = T * H * W;
    for (int64_t row = blockIdx.x; row < nrows; row += gridDim.x) {
        const int64_t t = row / (H * W), h = (row / W) % H, w = row % W;
        uint16_t *orow = out + row * K;
        for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
            const int64_t dw = k % 3, dh = (k / 3) % 3, dt = (k / 9) % 3, c = k / 27;
            const int64_t jt = t + dt;
            uint16_t v = 0;
            if (jt >= front_pad) {
                const int64_t jh = h + dh - pad_h, jw = w + dw - pad_w;
                if (jh >= 0 && jh < H && jw >= 0 && jw < W) {
                    if (jt < front_pad + cache_T)
                        v = (uint16_t)0x3800;  // cache frame stand-in (never set here: cache_T=0)
                    else {
                        const int64_t xt = jt - front_pad - cache_T;
                        v = x[((xt * H + jh) * W + jw) * C + c];
                    }
                }
            }
            orow[k] = v;
        }
    }
}

__global__ void im2col_writezero(const uint16_t *x, uint16_t *out, int64_t T, int64_t H, int64_t W, int64_t C,
                                 int64_t pad_h, int64_t pad_w, int64_t front_pad, int64_t cache_T) {
    const int64_t K = C * 27;
    const int64_t nrows = T * H * W;
    for (int64_t row = blockIdx.x; row < nrows; row += gridDim.x) {
        uint16_t *orow = out + row * K;
        for (int64_t k = threadIdx.x; k < K; k += blockDim.x) orow[k] = 0;
    }
}

int main() {
    const int64_t T = 4, H = 352, W = 640, C = 512;
    const int64_t K = C * 27, nrows = T * H * W;
    GpuBuf<uint16_t> x((size_t)T * H * W * C), out((size_t)nrows * K);
    STRIX_HIP_CHECK(hipMemset(x.ptr, 0x38, (size_t)x.count * 2));
    hipStream_t stream = nullptr;
    STRIX_HIP_CHECK(hipStreamCreate(&stream));
    const double gb = (double)nrows * K * 2 / 1e9;
    for (int variant = 0; variant < 2; ++variant) {
        for (int i = 0; i < 3; ++i) {
            if (variant == 0)
                im2col_full<<<(unsigned)nrows, 256, 0, stream>>>(x.ptr, out.ptr, T, H, W, C, 1, 1, 2, 0);
            else
                im2col_writezero<<<(unsigned)nrows, 256, 0, stream>>>(x.ptr, out.ptr, T, H, W, C, 1, 1, 2, 0);
        }
        STRIX_HIP_CHECK(hipStreamSynchronize(stream));
        hipEvent_t e0, e1;
        STRIX_HIP_CHECK(hipEventCreate(&e0));
        STRIX_HIP_CHECK(hipEventCreate(&e1));
        STRIX_HIP_CHECK(hipEventRecord(e0, stream));
        if (variant == 0)
            im2col_full<<<(unsigned)nrows, 256, 0, stream>>>(x.ptr, out.ptr, T, H, W, C, 1, 1, 2, 0);
        else
            im2col_writezero<<<(unsigned)nrows, 256, 0, stream>>>(x.ptr, out.ptr, T, H, W, C, 1, 1, 2, 0);
        STRIX_HIP_CHECK(hipEventRecord(e1, stream));
        STRIX_HIP_CHECK(hipEventSynchronize(e1));
        float ms = 0;
        STRIX_HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
        std::printf("%s: %.1f ms  (%.1f GB/s col-write)\n", variant == 0 ? "full    " : "writezero", ms, gb / (ms * 1e-3));
    }
    return 0;
}
