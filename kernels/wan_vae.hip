#include "kernels/wan_vae.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/math_utils.hpp"

#include <hip/hip_runtime.h>

#include <cmath>

namespace strix::kernels {
namespace {

constexpr int64_t kWanBlock = 256;

unsigned wan_grid(int64_t total) {
    const int64_t need = (total + kWanBlock - 1) / kWanBlock;
    // Cap at 2^22 blocks: grid.x * blockDim.x must stay under 2^32 or the runtime rejects the
    // launch (hipErrorInvalidConfiguration - hit at 704x1280 VAE scale, 24.3M blocks x 256).
    // The grid-stride loops below cover any remainder.
    return (unsigned)(need < 1 ? 1 : (need > (1LL << 22) ? (1LL << 22) : need));
}

// Causal unfold. E = [front_pad zeros][cache cache_T][x T]; out[t,h,w , c*kt*kh*kw + dt*kh*kw + dh*kw
// + dw] = E[t+dt, h+dh-pad_h, w+dw-pad_w, c] (0 when the spatial tap is out of bounds).
// Block per output row, constexpr tap counts: the per-element (c, dt, dh, dw) decode uses constant
// divisions (shifts/multiplies), and (t, h, w) is divided once per row instead of once per element.
// The old grid-stride-over-elements form paid five int64 divisions per element - measured 25 GB/s
// effective on the 352x640 conv (ALU-bound, not bandwidth-bound).
template <int KT, int KH, int KW>
__global__ void im2col_causal_tk(const uint16_t *x, const uint16_t *cache, uint16_t *out, int64_t T, int64_t H,
                                 int64_t W, int64_t C, int64_t pad_h, int64_t pad_w, int64_t front_pad,
                                 int64_t cache_T, int64_t row0, int64_t row_n) {
    const int64_t K = C * KT * KH * KW;
    const int64_t nrows = row_n < 0 ? T * H * W : row_n;
    for (int64_t row = row0 + blockIdx.x; row < row0 + nrows; row += gridDim.x) {
        const int64_t t = row / (H * W), h = (row / W) % H, w = row % W;
        uint16_t *orow = out + row * K;
        for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
            const int64_t dw = k % KW, dh = (k / KW) % KH, dt = (k / (KW * KH)) % KT, c = k / (KW * KH * KT);
            const int64_t jt = t + dt;  // index into the effective temporal buffer E
            uint16_t v = 0;
            if (jt >= front_pad) {
                const int64_t jh = h + dh - pad_h, jw = w + dw - pad_w;
                if (jh >= 0 && jh < H && jw >= 0 && jw < W) {
                    if (jt < front_pad + cache_T) {
                        const int64_t ct = jt - front_pad;  // cache frame
                        v = cache[((ct * H + jh) * W + jw) * C + c];
                    } else {
                        const int64_t xt = jt - front_pad - cache_T;  // x frame
                        v = x[((xt * H + jh) * W + jw) * C + c];
                    }
                }
            }
            orow[k] = v;
        }
    }
}

// Fallback for tap shapes outside the dispatch table: the original grid-stride form.
__global__ void im2col_causal_generic(const uint16_t *x, const uint16_t *cache, uint16_t *out, int64_t T, int64_t H,
                                      int64_t W, int64_t C, int64_t kt, int64_t kh, int64_t kw, int64_t pad_h,
                                      int64_t pad_w, int64_t front_pad, int64_t cache_T, int64_t row0, int64_t row_n) {
    const int64_t K = C * kt * kh * kw;
    const int64_t nrows = row_n < 0 ? T * H * W : row_n;
    const int64_t total = nrows * K;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t k = idx % K;
        const int64_t pos = row0 + idx / K;
        const int64_t w = pos % W, h = (pos / W) % H, t = pos / (H * W);
        const int64_t dw = k % kw, dh = (k / kw) % kh, dt = (k / (kw * kh)) % kt, c = k / (kw * kh * kt);
        const int64_t jt = t + dt;  // index into the effective temporal buffer E
        uint16_t v = 0;
        if (jt >= front_pad) {
            const int64_t jh = h + dh - pad_h, jw = w + dw - pad_w;
            if (jh >= 0 && jh < H && jw >= 0 && jw < W) {
                if (jt < front_pad + cache_T) {
                    const int64_t ct = jt - front_pad;  // cache frame
                    v = cache[((ct * H + jh) * W + jw) * C + c];
                } else {
                    const int64_t xt = jt - front_pad - cache_T;  // x frame
                    v = x[((xt * H + jh) * W + jw) * C + c];
                }
            }
        }
        out[(int64_t)(pos - row0) * K + k] = v;
    }
}

// Per-frame 3x3 unfold: out[(t*H+h)*W+w, c*9 + kh*3 + kw] = x[t, h+kh-1, w+kw-1, c] (0 OOB).
__global__ void im2col_2d_3x3_kernel(const uint16_t *x, uint16_t *out, int64_t T, int64_t H, int64_t W, int64_t C,
                                     int64_t row0, int64_t row_n) {
    const int64_t K = C * 9;
    const int64_t nrows = row_n < 0 ? T * H * W : row_n;
    for (int64_t row = row0 + blockIdx.x; row < row0 + nrows; row += gridDim.x) {
        const int64_t t = row / (H * W), h = (row / W) % H, w = row % W;
        uint16_t *orow = out + row * K;
        for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
            const int64_t kw_ = k % 3, kh_ = (k / 3) % 3, c = k / 9;
            const int64_t jh = h + kh_ - 1, jw = w + kw_ - 1;
            uint16_t v = 0;
            if (jh >= 0 && jh < H && jw >= 0 && jw < W) v = x[((t * H + jh) * W + jw) * C + c];
            orow[k] = v;
        }
    }
}

// Per-frame nearest 2x: out[t, 2h+a, 2w+b, c] = x[t, h, w, c].
__global__ void nearest2x_kernel(const uint16_t *x, uint16_t *out, int64_t T, int64_t H, int64_t W, int64_t C) {
    const int64_t Wo = 2 * W, Ho = 2 * H;
    const int64_t total = T * Ho * Wo * C;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t c = idx % C;
        const int64_t pos = idx / C;
        const int64_t wo = pos % Wo, ho = (pos / Wo) % Ho, t = pos / (Wo * Ho);
        out[idx] = x[((t * H + ho / 2) * W + wo / 2) * C + c];
    }
}

// Frame doubling: out[2t+g, h, w, c] = x[t, h, w, g*C + c].
__global__ void temporal_interleave_kernel(const uint16_t *x, uint16_t *out, int64_t T, int64_t H, int64_t W,
                                           int64_t C) {
    const int64_t total = 2 * T * H * W * C;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t c = idx % C;
        const int64_t pos = idx / C;
        const int64_t w = pos % W, h = (pos / W) % H, to = pos / (H * W);
        const int64_t t = to / 2, g = to % 2;
        out[idx] = x[((t * H + h) * W + w) * 2 * C + g * C + c];
    }
}

// DupUp3D avg-shortcut (see the header for the index mapping).
__global__ void dup_up3d_temporal_kernel(const uint16_t *x, uint16_t *out, int64_t T, int64_t H, int64_t W,
                                         int64_t in_c, int64_t out_c, int64_t ft, int64_t fs, int64_t repeats,
                                         int64_t out_T, int64_t trim) {
    const int64_t Ho = H * fs, Wo = W * fs;
    const int64_t total = out_T * Ho * Wo * out_c;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t oc = idx % out_c;
        const int64_t pos = idx / out_c;
        const int64_t wo = pos % Wo, ho = (pos / Wo) % Ho, to = pos / (Ho * Wo);
        const int64_t h = ho / fs, fs1 = ho % fs, w = wo / fs, fs2 = wo % fs;
        const int64_t f = to + trim;          // full (untrimmed) temporal expansion index
        const int64_t t = f / ft, ft_i = f % ft;
        const int64_t s = ft_i * fs * fs + fs1 * fs + fs2;
        const int64_t ic = (oc * ft * fs * fs + s) / repeats;
        out[idx] = x[((t * H + h) * W + w) * in_c + ic];
    }
}

// Unpatchify: out[t, h*p+p2, w*p+p1, c] = x[t, h, w, c*p*p + p1*p + p2].
__global__ void unpatchify_kernel(const uint16_t *x, uint16_t *out, int64_t T, int64_t H, int64_t W, int64_t c,
                                  int64_t p) {
    const int64_t Ho = H * p, Wo = W * p;
    const int64_t total = T * Ho * Wo * c;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t ci = idx % c;
        const int64_t pos = idx / c;
        const int64_t wo = pos % Wo, ho = (pos / Wo) % Ho, t = pos / (Ho * Wo);
        const int64_t h = ho / p, p2 = ho % p, w = wo / p, p1 = wo % p;
        const int64_t ch = ci * p * p + p1 * p + p2;
        out[idx] = x[((t * H + h) * W + w) * c * p * p + ch];
    }
}

}  // namespace

void im2col_causal(const void *x, const void *cache, void *out, int64_t T, int64_t H, int64_t W, int64_t C,
                   int64_t kt, int64_t kh, int64_t kw, int64_t pad_h, int64_t pad_w, int64_t front_pad,
                   int64_t cache_T, hipStream_t stream, int64_t row0, int64_t row_n) {
    const char *fn = "im2col_causal";
    STRIX_CHECK(x != nullptr && out != nullptr, fn, ": null pointer");
    STRIX_CHECK(cache == nullptr || cache_T > 0, fn, ": cache_T must be > 0 when cache is set");
    STRIX_CHECK(T >= 1 && H >= 1 && W >= 1 && C >= 1, fn, ": T=", T, " H=", H, " W=", W, " C=", C);
    STRIX_CHECK(front_pad + cache_T == kt - 1, fn, ": front_pad+cache_T must equal kt-1 (", front_pad, "+", cache_T,
                " vs kt-1=", kt - 1, ")");
    const int64_t nrows = row_n < 0 ? T * H * W : row_n;
    const uint16_t *xp = (const uint16_t *)x;
    const uint16_t *cp = cache ? (const uint16_t *)cache : nullptr;
    uint16_t *op = (uint16_t *)out;
    const int64_t taps = kt * 10000 + kh * 100 + kw;
    if (taps == 30303)
        im2col_causal_tk<3, 3, 3><<<wan_grid(nrows), kWanBlock, 0, stream>>>(xp, cp, op, T, H, W, C, pad_h, pad_w,
                                                                             front_pad, cache_T, row0, row_n);
    else if (taps == 30101)
        im2col_causal_tk<3, 1, 1><<<wan_grid(nrows), kWanBlock, 0, stream>>>(xp, cp, op, T, H, W, C, pad_h, pad_w,
                                                                             front_pad, cache_T, row0, row_n);
    else if (taps == 10101)
        im2col_causal_tk<1, 1, 1><<<wan_grid(nrows), kWanBlock, 0, stream>>>(xp, cp, op, T, H, W, C, pad_h, pad_w,
                                                                             front_pad, cache_T, row0, row_n);
    else
        im2col_causal_generic<<<wan_grid(nrows * C * kt * kh * kw), kWanBlock, 0, stream>>>(
            xp, cp, op, T, H, W, C, kt, kh, kw, pad_h, pad_w, front_pad, cache_T, row0, row_n);
    STRIX_HIP_CHECK(hipGetLastError(), fn, ": launch");
}

void im2col_2d_3x3(const void *x, void *out, int64_t T, int64_t H, int64_t W, int64_t C, hipStream_t stream,
                   int64_t row0, int64_t row_n) {
    const char *fn = "im2col_2d_3x3";
    STRIX_CHECK(x != nullptr && out != nullptr, fn, ": null pointer");
    im2col_2d_3x3_kernel<<<wan_grid(row_n < 0 ? T * H * W : row_n), kWanBlock, 0, stream>>>(
        (const uint16_t *)x, (uint16_t *)out, T, H, W, C, row0, row_n);
    STRIX_HIP_CHECK(hipGetLastError(), fn, ": launch");
}

void nearest2x(const void *x, void *out, int64_t T, int64_t H, int64_t W, int64_t C, hipStream_t stream) {
    const char *fn = "nearest2x";
    STRIX_CHECK(x != nullptr && out != nullptr, fn, ": null pointer");
    nearest2x_kernel<<<wan_grid(T * 2 * H * 2 * W * C), kWanBlock, 0, stream>>>((const uint16_t *)x, (uint16_t *)out,
                                                                                 T, H, W, C);
    STRIX_HIP_CHECK(hipGetLastError(), fn, ": launch");
}

void temporal_interleave(const void *x, void *out, int64_t T, int64_t H, int64_t W, int64_t C, hipStream_t stream) {
    const char *fn = "temporal_interleave";
    STRIX_CHECK(x != nullptr && out != nullptr, fn, ": null pointer");
    temporal_interleave_kernel<<<wan_grid(2 * T * H * W * C), kWanBlock, 0, stream>>>((const uint16_t *)x,
                                                                                       (uint16_t *)out, T, H, W, C);
    STRIX_HIP_CHECK(hipGetLastError(), fn, ": launch");
}

void dup_up3d_temporal(const void *x, void *out, int64_t T, int64_t H, int64_t W, int64_t in_c, int64_t out_c,
                       int64_t ft, int64_t fs, bool first_chunk, hipStream_t stream) {
    const char *fn = "dup_up3d_temporal";
    STRIX_CHECK(x != nullptr && out != nullptr, fn, ": null pointer");
    const int64_t repeats = out_c * ft * fs * fs / in_c;
    STRIX_CHECK(in_c * repeats == out_c * ft * fs * fs, fn, ": in_c*out_c*ft*fs*fs not divisible");
    const int64_t trim = first_chunk ? ft - 1 : 0;
    const int64_t out_T = T * ft - trim;
    dup_up3d_temporal_kernel<<<wan_grid(out_T * H * fs * W * fs * out_c), kWanBlock, 0, stream>>>(
        (const uint16_t *)x, (uint16_t *)out, T, H, W, in_c, out_c, ft, fs, repeats, out_T, trim);
    STRIX_HIP_CHECK(hipGetLastError(), fn, ": launch");
}

void unpatchify(const void *x, void *out, int64_t T, int64_t H, int64_t W, int64_t c, int64_t p,
                hipStream_t stream) {
    const char *fn = "unpatchify";
    STRIX_CHECK(x != nullptr && out != nullptr, fn, ": null pointer");
    STRIX_CHECK(T >= 1 && H >= 1 && W >= 1 && c >= 1 && p >= 1, fn, ": T=", T, " H=", H, " W=", W, " c=", c,
                " p=", p);
    unpatchify_kernel<<<wan_grid(T * H * p * W * p * c), kWanBlock, 0, stream>>>((const uint16_t *)x,
                                                                                 (uint16_t *)out, T, H, W, c, p);
    STRIX_HIP_CHECK(hipGetLastError(), fn, ": launch");
}

}  // namespace strix::kernels
