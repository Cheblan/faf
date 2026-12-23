#include "kernels/vae.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/math_utils.hpp"

#include <hip/hip_runtime.h>

#include <cmath>

namespace strix::kernels {
namespace {

constexpr int64_t kVaeBlock = 256;

unsigned vae_grid(int64_t total) {
    const int64_t need = (total + kVaeBlock - 1) / kVaeBlock;
    // The kernel is grid-stride; cap below the device's max gridDim.x (observed working 10.7M blocks,
    // failing 17.9M) so huge im2col launches at 1328px stay launchable.
    const int64_t cap = 8388607LL;  // 2^23-1
    return (unsigned)(need < 1 ? 1 : (need > cap ? cap : need));
}

// 3x3 zero-padded unfold: out[(h*W+w), c*9 + kh*3 + kw] = x[h+kh-1, w+kw-1, c] (0 out of bounds).
// K order (C, kh, kw) matches a [Cout, Cin, 3, 3] weight reshaped to [Cout, Cin*9].
__global__ void im2col_3x3_kernel(const uint16_t *x, uint16_t *out, int64_t H, int64_t W, int64_t C) {
    const int64_t K = C * 9;
    const int64_t total = H * W * K;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t k = idx % K;
        const int64_t pos = idx / K;
        const int64_t h = pos / W, w = pos % W;
        const int64_t c = k / 9;
        const int64_t rem = k % 9;
        const int64_t kh = rem / 3, kw = rem % 3;
        const int64_t hh = h + kh - 1, ww = w + kw - 1;
        uint16_t v = 0;
        if (hh >= 0 && hh < H && ww >= 0 && ww < W) v = x[(hh * W + ww) * C + c];
        out[idx] = v;
    }
}

// DupUp3D skip / nearest 2x upsample, channels-last: in [H, W, in_c] -> out [2H, 2W, out_c].
//   mode 0 (in_c == out_c): out[c] = in[c]            (nearest 2x; also the upsampler's up step)
//   mode 1 (in_c == 2*out_c): out[c] = in[2c + 1]
//   mode 2 (in_c == 2*out_c): out[c] = in[2c + (row & 1)]
__global__ void dup_up3d_kernel(const uint16_t *in, uint16_t *out, int64_t H, int64_t W, int64_t in_c, int64_t out_c,
                                int64_t mode) {
    const int64_t Wo = 2 * W;
    const int64_t total = 2 * H * Wo * out_c;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t c = idx % out_c;
        const int64_t pos = idx / out_c;
        const int64_t ho = pos / Wo, wo = pos % Wo;
        const int64_t h = ho / 2, w = wo / 2;
        int64_t ic;
        if (mode == 0)
            ic = c;
        else if (mode == 1)
            ic = 2 * c + 1;
        else
            ic = 2 * c + (ho & 1);
        out[idx] = in[(h * W + w) * in_c + ic];
    }
}

// Single-head non-causal full spatial attention over n positions, head_dim = hd. qkv fused [n, 3*hd]
// (q | k | v), out [n, hd]. One block per query row; q staged in shared, scores in shared [n]; FP32
// online softmax; scale = 1/sqrt(hd). Mirrors the reference's F.scaled_dot_product_attention.
__global__ void __launch_bounds__(kVaeBlock) vae_attn_kernel(const uint16_t *qkv, uint16_t *out, int64_t n, int64_t hd,
                                                             float scale) {
    const int64_t row = blockIdx.x;
    extern __shared__ float smem[];  // [n] scores, then [hd] q
    float *scores = smem;
    float *qs = smem + n;
    const int64_t stride = 3 * hd;
    const uint16_t *qrow = qkv + row * stride;
    const uint16_t *kbase = qkv + hd;
    const uint16_t *vbase = qkv + 2 * hd;
    for (int64_t d = threadIdx.x; d < hd; d += kVaeBlock) qs[d] = bf16_bits_to_f32(qrow[d]);
    __syncthreads();
    float local_max = -INFINITY;
    for (int64_t j = threadIdx.x; j < n; j += kVaeBlock) {
        const uint16_t *kj = kbase + j * stride;
        float dot = 0.f;
        for (int64_t d = 0; d < hd; ++d) dot += qs[d] * bf16_bits_to_f32(kj[d]);
        const float s = dot * scale;
        scores[j] = s;
        local_max = fmaxf(local_max, s);
    }
    __shared__ float sred[kVaeBlock / 32];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nwarp = kVaeBlock / 32;
    for (int o = 16; o; o >>= 1) local_max = fmaxf(local_max, __shfl_down_sync(~0ull, local_max, o));
    if (lane == 0) sred[wid] = local_max;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = -INFINITY;
        for (int i = 0; i < nwarp; ++i) m = fmaxf(m, sred[i]);
        sred[0] = m;
    }
    __syncthreads();
    const float mx = sred[0];
    float lsum = 0.f;
    for (int64_t j = threadIdx.x; j < n; j += kVaeBlock) {
        scores[j] = expf(scores[j] - mx);
        lsum += scores[j];
    }
    float sm = lsum;
    for (int o = 16; o; o >>= 1) sm += __shfl_down_sync(~0ull, sm, o);
    __shared__ float sred2[kVaeBlock / 32];
    if (lane == 0) sred2[wid] = sm;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < nwarp; ++i) s += sred2[i];
        sred2[0] = s;
    }
    __syncthreads();
    const float inv = 1.0f / sred2[0];
    for (int64_t d = threadIdx.x; d < hd; d += kVaeBlock) {
        float acc = 0.f;
        for (int64_t j = 0; j < n; ++j) acc += scores[j] * inv * bf16_bits_to_f32(vbase[j * stride + d]);
        out[row * hd + d] = f32_to_bf16_bits(acc);
    }
}

__global__ void clamp_range_kernel(uint16_t *x, int64_t n, float lo, float hi) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t)gridDim.x * blockDim.x) {
        const float v = bf16_bits_to_f32(x[i]);
        x[i] = f32_to_bf16_bits(fminf(fmaxf(v, lo), hi));
    }
}

}  // namespace

void im2col_3x3(const void *x, void *out, int64_t H, int64_t W, int64_t C, hipStream_t stream) {
    const char *fn = "im2col_3x3";
    STRIX_CHECK(x != nullptr && out != nullptr, fn, ": null pointer");
    STRIX_CHECK(H >= 1 && W >= 1 && C >= 1, fn, ": H=", H, " W=", W, " C=", C);
    im2col_3x3_kernel<<<vae_grid(H * W * C * 9), kVaeBlock, 0, stream>>>((const uint16_t *)x, (uint16_t *)out, H, W, C);
    STRIX_HIP_CHECK(hipGetLastError(), fn, ": launch");
}

void dup_up3d(const void *in, void *out, int64_t H, int64_t W, int64_t in_c, int64_t out_c, int64_t mode,
              hipStream_t stream) {
    const char *fn = "dup_up3d";
    STRIX_CHECK(in != nullptr && out != nullptr, fn, ": null pointer");
    STRIX_CHECK(H >= 1 && W >= 1 && in_c >= 1 && out_c >= 1, fn, ": H=", H, " W=", W, " in_c=", in_c, " out_c=", out_c);
    STRIX_CHECK(mode >= 0 && mode <= 2, fn, ": mode=", mode);
    if (mode == 0)
        STRIX_CHECK(in_c == out_c, fn, ": mode 0 needs in_c == out_c (got ", in_c, ", ", out_c, ")");
    else
        STRIX_CHECK(in_c == 2 * out_c, fn, ": mode ", mode, " needs in_c == 2*out_c (got ", in_c, ", ", out_c, ")");
    dup_up3d_kernel<<<vae_grid(2 * H * 2 * W * out_c), kVaeBlock, 0, stream>>>((const uint16_t *)in, (uint16_t *)out,
                                                                               H, W, in_c, out_c, mode);
    STRIX_HIP_CHECK(hipGetLastError(), fn, ": launch");
}

void vae_attn(const void *qkv, void *out, int64_t n, int64_t hd, hipStream_t stream) {
    const char *fn = "vae_attn";
    STRIX_CHECK(qkv != nullptr && out != nullptr, fn, ": null pointer");
    STRIX_CHECK(n >= 1 && hd >= 1, fn, ": n=", n, " hd=", hd);
    const size_t smem = ((size_t)n + (size_t)hd) * sizeof(float);
    STRIX_CHECK(smem <= 65536, fn, ": shared ", smem, " B > 64 KiB (n=", n, " hd=", hd, "; tile the decode)");
    const float scale = 1.0f / std::sqrt((float)hd);
    vae_attn_kernel<<<(unsigned)n, kVaeBlock, smem, stream>>>((const uint16_t *)qkv, (uint16_t *)out, n, hd, scale);
    STRIX_HIP_CHECK(hipGetLastError(), fn, ": launch");
}

void clamp_range(void *x, int64_t n, float lo, float hi, hipStream_t stream) {
    const char *fn = "clamp_range";
    STRIX_CHECK(x != nullptr, fn, ": null pointer");
    STRIX_CHECK(n >= 1, fn, ": n=", n);
    clamp_range_kernel<<<vae_grid(n), kVaeBlock, 0, stream>>>((uint16_t *)x, n, lo, hi);
    STRIX_HIP_CHECK(hipGetLastError(), fn, ": launch");
}

}  // namespace strix::kernels
