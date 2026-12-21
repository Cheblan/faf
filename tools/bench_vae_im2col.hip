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

// Multi-row blocks without LDS: one block walks tw consecutive rows so the overlapping tap
// chunks of neighbouring rows can hit L1/L2 instead of re-missing DRAM per block.
__global__ void im2col_mulrow(const uint16_t *x, uint16_t *out, int64_t T, int64_t H, int64_t W, int64_t C,
                              int64_t pad_h, int64_t pad_w, int64_t front_pad, int64_t cache_T, int64_t tw) {
    const int64_t K = C * 27;
    const int64_t nrows = T * H * W;
    const int64_t ntiles = (nrows + tw - 1) / tw;
    for (int64_t tile = blockIdx.x; tile < ntiles; tile += gridDim.x) {
        const int64_t r0 = tile * tw, r1 = min(r0 + tw, nrows);
        for (int64_t row = r0; row < r1; ++row) {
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
                            v = (uint16_t)0x3800;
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
}

// LDS-tiled: a block owns tw consecutive rows x cc channels and stages the 3x3x(tw+2) tap window
// (with 1-channel halo) into LDS once, so every x element is read from DRAM ~once per tile that
// touches it instead of once per output element. Layout [dt][dh][jw][cl+pad] pads each jw row by
// one element to spread LDS banks.
__global__ void im2col_tiled(const uint16_t *x, uint16_t *out, int64_t T, int64_t H, int64_t W, int64_t C,
                             int64_t pad_h, int64_t pad_w, int64_t front_pad, int64_t cache_T, int64_t tw,
                             int64_t cc) {
    extern __shared__ uint16_t sm[];
    const int64_t K = C * 27;
    const int64_t ccp = cc + 1;
    const int64_t tpr = (W + tw - 1) / tw;
    const int64_t nth = T * H;
    const int64_t nct = (C + cc - 1) / cc;
    for (int64_t tid = blockIdx.x; tid < nth * tpr; tid += gridDim.x) {
        const int64_t c0 = (int64_t)blockIdx.y * cc;
        const int64_t ncc = min(cc, C - c0);
        const int64_t wtile = tid % tpr, th = tid / tpr;
        const int64_t t = th / H, h = th % H, w0 = wtile * tw;
        const int64_t nr = min(tw, W - w0);
        // Stage the window: [dt][dh][jw in 0..tw+1][cl], jw=0 means w0-1.
        for (int64_t i = threadIdx.x; i < 9 * (tw + 2) * ncc; i += blockDim.x) {
            int64_t d1 = i;
            const int64_t dt = d1 / (3 * (tw + 2) * ncc);
            d1 %= 3 * (tw + 2) * ncc;
            const int64_t dh = d1 / ((tw + 2) * ncc);
            d1 %= (tw + 2) * ncc;
            const int64_t jw = d1 / ncc;
            const int64_t cl = d1 % ncc;
            uint16_t v = 0;
            const int64_t jt = t + dt;
            if (jt >= front_pad) {
                const int64_t jh = h + dh - pad_h, jwg = w0 - 1 + jw;
                if (jh >= 0 && jh < H && jwg >= 0 && jwg < W) {
                    if (jt < front_pad + cache_T)
                        v = (uint16_t)0x3800;
                    else {
                        const int64_t xt = jt - front_pad - cache_T;
                        v = x[((xt * H + jh) * W + jwg) * C + c0 + cl];
                    }
                }
            }
            sm[((dt * 3 + dh) * (tw + 2) + jw) * ccp + cl] = v;
        }
        __syncthreads();
        const int64_t row0 = (t * H + h) * W + w0;
        for (int64_t r = 0; r < nr; ++r) {
            uint16_t *orow = out + (row0 + r) * K;
            for (int64_t k = threadIdx.x; k < 27 * ncc; k += blockDim.x) {
                const int64_t cl = k / 27, tap = k % 27;
                const int64_t dt = tap / 9, dh = (tap / 3) % 3, dw = tap % 3;
                const uint16_t v = sm[((dt * 3 + dh) * (tw + 2) + (r + dw)) * ccp + cl];
                orow[(c0 + cl) * 27 + tap] = v;
            }
        }
        __syncthreads();
    }
}

int main(int argc, char **argv) {
    const int64_t tw = (argc > 1) ? std::atoll(argv[1]) : 32;
    const int64_t cc = (argc > 2) ? std::atoll(argv[2]) : 64;
    const int thr = (argc > 3) ? std::atoi(argv[3]) : 256;
    const int64_t T = 4, H = 352, W = 640, C = 512;
    const int64_t K = C * 27, nrows = T * H * W;
    GpuBuf<uint16_t> x((size_t)T * H * W * C), out((size_t)nrows * K);
    STRIX_HIP_CHECK(hipMemset(x.ptr, 0x38, (size_t)x.count * 2));
    hipStream_t stream = nullptr;
    STRIX_HIP_CHECK(hipStreamCreate(&stream));
    const double gb = (double)nrows * K * 2 / 1e9;
    const int64_t tpr = (W + tw - 1) / tw;
    const size_t smem = (size_t)9 * (tw + 2) * (cc + 1) * 2;
    std::printf("tw=%lld cc=%lld thr=%d smem=%zuB\n", (long long)tw, (long long)cc, thr, smem);
    auto launch = [&](int variant) {
        switch (variant) {
            case 0: im2col_full<<<(unsigned)nrows, 256, 0, stream>>>(x.ptr, out.ptr, T, H, W, C, 1, 1, 2, 0); break;
            case 1:
                im2col_writezero<<<(unsigned)nrows, 256, 0, stream>>>(x.ptr, out.ptr, T, H, W, C, 1, 1, 2, 0);
                break;
            case 2:
                im2col_mulrow<<<(unsigned)((nrows + tw - 1) / tw), 256, 0, stream>>>(x.ptr, out.ptr, T, H, W, C, 1, 1,
                                                                                     2, 0, tw);
                break;
            case 3:
                im2col_tiled<<<dim3((unsigned)(T * H * tpr), (unsigned)((C + cc - 1) / cc)), thr, smem, stream>>>(
                    x.ptr, out.ptr, T, H, W, C, 1, 1, 2, 0, tw, cc);
                break;
        }
    };
    const char *names[4] = {"full    ", "writezero", "mulrow  ", "tiled   "};
    for (int variant = (argc > 4) ? std::atoi(argv[4]) : 0; variant < 4; ++variant) {
        for (int i = 0; i < 3; ++i) launch(variant);
        STRIX_HIP_CHECK(hipStreamSynchronize(stream));
        hipEvent_t e0, e1;
        STRIX_HIP_CHECK(hipEventCreate(&e0));
        STRIX_HIP_CHECK(hipEventCreate(&e1));
        STRIX_HIP_CHECK(hipEventRecord(e0, stream));
        launch(variant);
        STRIX_HIP_CHECK(hipEventRecord(e1, stream));
        STRIX_HIP_CHECK(hipEventSynchronize(e1));
        float ms = 0;
        STRIX_HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
        std::printf("%s: %.1f ms  (%.1f GB/s col-write)\n", names[variant], ms, gb / (ms * 1e-3));
        STRIX_HIP_CHECK(hipEventDestroy(e0));
        STRIX_HIP_CHECK(hipEventDestroy(e1));
    }
    return 0;
}
