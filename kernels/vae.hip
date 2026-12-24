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
// When scores[n] does not fit the 64 KiB LDS budget (n > ~15872 at hd = 512 - the 1024x1024 decode's
// mid-block attention at 128x128 = 16384), vae_attn() dispatches the tiled flash-style kernel below
// instead: same math, running max/sum rescale over key tiles, [tile] scores + q + acc in shared.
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

// The tiled fallback for n whose scores[n] staging exceeds the 64 KiB LDS: one block per query row,
// key tiles of `tile` positions with the flash-attention recurrence (running max m and sum l; every
// new tile rescales acc and l by exp(m_old - m_new)). Shared holds [tile] scores + q [hd] + the
// output accumulator [hd]. Same FP32 math as vae_attn_kernel; the summation order differs
// (tile-wise rescale), which sits below the BF16 floor against the SDPA golden.
__global__ void __launch_bounds__(kVaeBlock)
    vae_attn_kernel_tiled(const uint16_t *qkv, uint16_t *out, int64_t n, int64_t hd, float scale, int64_t tile) {
    const int64_t row = blockIdx.x;
    extern __shared__ float smem[];  // [tile] scores, then [hd] q, then [hd] acc
    float *scores = smem;
    float *qs = smem + tile;
    float *acc = smem + tile + hd;
    __shared__ float sm_m, sm_l, sm_f;
    __shared__ float sred[kVaeBlock / 32];
    const int64_t stride = 3 * hd;
    const uint16_t *qrow = qkv + row * stride;
    const uint16_t *kbase = qkv + hd;
    const uint16_t *vbase = qkv + 2 * hd;
    for (int64_t d = threadIdx.x; d < hd; d += kVaeBlock) {
        qs[d] = bf16_bits_to_f32(qrow[d]);
        acc[d] = 0.f;
    }
    if (threadIdx.x == 0) {
        sm_m = -INFINITY;
        sm_l = 0.f;
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nwarp = kVaeBlock / 32;
    for (int64_t j0 = 0; j0 < n; j0 += tile) {
        const int64_t jend = j0 + tile < n ? j0 + tile : n;
        // raw scores for this thread's j subset + the tile max
        float tmax = -INFINITY;
        for (int64_t j = j0 + threadIdx.x; j < jend; j += kVaeBlock) {
            const uint16_t *kj = kbase + j * stride;
            float dot = 0.f;
            for (int64_t d = 0; d < hd; ++d) dot += qs[d] * bf16_bits_to_f32(kj[d]);
            const float s = dot * scale;
            scores[j - j0] = s;
            tmax = fmaxf(tmax, s);
        }
        for (int o = 16; o; o >>= 1) tmax = fmaxf(tmax, __shfl_down_sync(~0ull, tmax, o));
        if (lane == 0) sred[wid] = tmax;
        __syncthreads();
        if (threadIdx.x == 0) {
            float m = -INFINITY;
            for (int i = 0; i < nwarp; ++i) m = fmaxf(m, sred[i]);
            const float m_old = sm_m;
            const float m_new = fmaxf(m_old, m);
            sm_m = m_new;
            sm_f = expf(m_old - m_new);  // first tile: m_old = -inf -> exp 0, sm_l stays 0
        }
        __syncthreads();
        const float f = sm_f, m_new = sm_m;
        for (int64_t d = threadIdx.x; d < hd; d += kVaeBlock) acc[d] *= f;
        // exp of this thread's scores + the tile's p sum
        float psum = 0.f;
        for (int64_t j = j0 + threadIdx.x; j < jend; j += kVaeBlock) {
            const float p = expf(scores[j - j0] - m_new);
            scores[j - j0] = p;
            psum += p;
        }
        for (int o = 16; o; o >>= 1) psum += __shfl_down_sync(~0ull, psum, o);
        if (lane == 0) sred[wid] = psum;
        __syncthreads();
        if (threadIdx.x == 0) {
            float s = 0.f;
            for (int i = 0; i < nwarp; ++i) s += sred[i];
            sm_l += s;
        }
        __syncthreads();
        // output accumulation: each thread owns its d subset, loops over the tile's j
        for (int64_t d = threadIdx.x; d < hd; d += kVaeBlock) {
            float a = acc[d];
            for (int64_t j = j0; j < jend; ++j) a += scores[j - j0] * bf16_bits_to_f32(vbase[j * stride + d]);
            acc[d] = a;
        }
        __syncthreads();
    }
    const float inv = 1.0f / sm_l;
    for (int64_t d = threadIdx.x; d < hd; d += kVaeBlock) out[row * hd + d] = f32_to_bf16_bits(acc[d] * inv);
}

__global__ void clamp_range_kernel(uint16_t *x, int64_t n, float lo, float hi) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t)gridDim.x * blockDim.x) {
        const float v = bf16_bits_to_f32(x[i]);
        x[i] = f32_to_bf16_bits(fminf(fmaxf(v, lo), hi));
    }
}

// ---------------------------------------------------------------- FLUX.2 additions

// True GroupNorm (nn.GroupNorm semantics): per group, the stats span the group's cg = C/G channels AND all
// `rows` spatial positions - NOT per-position (a per-row norm is a different function and diverges from
// the golden by O(1)). Block = one group (grid.x == G); threads stride the rows accumulating their rows'
// cg values in registers; the block reduction is a warp shuffle + a fixed-order cross-warp sum, so the
// result is deterministic (no atomics). Two-pass (mean, then centered var) like the CPU mirror: stable
// against large means, no E[x^2] - E[x]^2 cancellation. stats = caller-owned FP32 [2*G]: mean | rstd.
// NOTE: the stats passes read only strided cg-wide slices (cg*2 B per row per thread), so sector
// efficiency is partial for small cg; the apply pass is fully coalesced. GN is a small fraction of the
// VAE's cost (the convs dominate) - not worth the extra machinery to vectorize the stats reads.
__global__ void vae_gn_mean_kernel(const uint16_t *x, float *mean, int64_t rows, int64_t C, int64_t cg) {
    const int64_t g = blockIdx.x;
    const uint16_t *xb = x + g * cg;
    float acc = 0.f;
    for (int64_t r = threadIdx.x; r < rows; r += blockDim.x) {
        const uint16_t *xr = xb + r * C;
        for (int64_t j = 0; j < cg; ++j) acc += bf16_bits_to_f32(xr[j]);
    }
    for (int o = 16; o; o >>= 1) acc += __shfl_down_sync(~0ull, acc, o);
    __shared__ float sred[kVaeBlock / 32];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nwarp = kVaeBlock / 32;
    if (lane == 0) sred[wid] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < nwarp; ++i) s += sred[i];  // fixed order -> deterministic
        mean[g] = (float)((double)s / (double)(rows * cg));
    }
}

__global__ void vae_gn_var_kernel(const uint16_t *x, const float *mean, float *rstd, int64_t rows, int64_t C,
                                  int64_t cg, float eps) {
    const int64_t g = blockIdx.x;
    const float m = mean[g];
    const uint16_t *xb = x + g * cg;
    float acc = 0.f;
    for (int64_t r = threadIdx.x; r < rows; r += blockDim.x) {
        const uint16_t *xr = xb + r * C;
        for (int64_t j = 0; j < cg; ++j) {
            const float d = bf16_bits_to_f32(xr[j]) - m;
            acc += d * d;
        }
    }
    for (int o = 16; o; o >>= 1) acc += __shfl_down_sync(~0ull, acc, o);
    __shared__ float sred[kVaeBlock / 32];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nwarp = kVaeBlock / 32;
    if (lane == 0) sred[wid] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < nwarp; ++i) s += sred[i];
        rstd[g] = rsqrtf((float)((double)s / (double)(rows * cg)) + eps);
    }
}

__global__ void vae_gn_apply_kernel(const uint16_t *x, const float *mean, const float *rstd, const float *w,
                                    const float *b, uint16_t *out, int64_t rows, int64_t C, int64_t cg) {
    const int64_t total = rows * C;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t c = idx % C;
        const int64_t g = c / cg;
        const float v = bf16_bits_to_f32(x[idx]);
        out[idx] = f32_to_bf16_bits((v - mean[g]) * rstd[g] * w[c] + b[c]);
    }
}

// im2col_3x3 with a K stride: columns [C*9, k_stride) are zero-filled (the WMMA GEMM reads whole 16-wide K
// runs; the encoder's conv_in has K = 3*9 = 27 -> k_stride 32 with 5 zero columns).
__global__ void im2col_3x3_ks_kernel(const uint16_t *x, uint16_t *out, int64_t H, int64_t W, int64_t C,
                                     int64_t k_stride) {
    const int64_t K = C * 9;
    const int64_t total = H * W * k_stride;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t k = idx % k_stride;
        const int64_t pos = idx / k_stride;
        uint16_t v = 0;
        if (k < K) {
            const int64_t h = pos / W, w = pos % W;
            const int64_t c = k / 9;
            const int64_t rem = k % 9;
            const int64_t kh = rem / 3, kw = rem % 3;
            const int64_t hh = h + kh - 1, ww = w + kw - 1;
            if (hh >= 0 && hh < H && ww >= 0 && ww < W) v = x[(hh * W + ww) * C + c];
        }
        out[idx] = v;
    }
}

// The encoder Downsample2D's unfold: stride 2, pad (0, 1, 0, 1) - no top/left pad, so the tap is
// (oh*2+kh, ow*2+kw) and only the bottom/right bounds can be hit (zero there). Ho = (H-2)/2+1, Wo = (W-2)/2+1.
__global__ void im2col_3x3_s2_kernel(const uint16_t *x, uint16_t *out, int64_t H, int64_t W, int64_t C) {
    const int64_t K = C * 9;
    const int64_t Ho = (H - 2) / 2 + 1, Wo = (W - 2) / 2 + 1;
    const int64_t total = Ho * Wo * K;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t k = idx % K;
        const int64_t pos = idx / K;
        const int64_t oh = pos / Wo, ow = pos % Wo;
        const int64_t c = k / 9;
        const int64_t rem = k % 9;
        const int64_t kh = rem / 3, kw = rem % 3;
        const int64_t hh = oh * 2 + kh, ww = ow * 2 + kw;
        uint16_t v = 0;
        if (hh < H && ww < W) v = x[(hh * W + ww) * C + c];
        out[idx] = v;
    }
}

// DiT patchify (encode) fused with the BatchNorm running-stats normalize: token channel ci = c*4 + ph*2 + pw.
__global__ void vae_patchify_bn_kernel(const uint16_t *x, uint16_t *out, int64_t H, int64_t W, int64_t C,
                                       const float *mean, const float *sd) {
    const int64_t H2 = H / 2, W2 = W / 2, CO = 4 * C;
    const int64_t total = H2 * W2 * CO;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t ci = idx % CO;
        const int64_t pos = idx / CO;
        const int64_t h2 = pos / W2, w2 = pos % W2;
        const int64_t c = ci / 4, ph = (ci / 2) & 1, pw = ci & 1;
        const float v = bf16_bits_to_f32(x[(2 * h2 + ph) * W * C + (2 * w2 + pw) * C + c]);
        out[idx] = f32_to_bf16_bits((v - mean[ci]) / sd[ci]);
    }
}

// DiT un-patchify (decode) fused with the denormalize (x * sd + mean).
__global__ void vae_unpatchify_denorm_kernel(const uint16_t *x, uint16_t *out, int64_t H2, int64_t W2, int64_t C,
                                             const float *mean, const float *sd) {
    const int64_t W = 2 * W2, CO = 4 * C;
    const int64_t total = 2 * H2 * W * C;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t c = idx % C;
        const int64_t pos = idx / C;
        const int64_t h = pos / W, w = pos % W;
        const int64_t h2 = h / 2, ph = h & 1, w2 = w / 2, pw = w & 1;
        const int64_t ci = c * 4 + ph * 2 + pw;
        const float v = bf16_bits_to_f32(x[(h2 * W2 + w2) * CO + ci]);
        out[idx] = f32_to_bf16_bits(v * sd[ci] + mean[ci]);
    }
}

__global__ void vae_slice_cols_kernel(const uint16_t *x, uint16_t *out, int64_t rows, int64_t C_in, int64_t C_out) {
    const int64_t total = rows * C_out;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t c = idx % C_out;
        const int64_t r = idx / C_out;
        out[idx] = x[r * C_in + c];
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
    const float scale = 1.0f / std::sqrt((float)hd);
    const size_t smem = ((size_t)n + (size_t)hd) * sizeof(float);
    if (smem <= 65536) {
        vae_attn_kernel<<<(unsigned)n, kVaeBlock, smem, stream>>>((const uint16_t *)qkv, (uint16_t *)out, n, hd, scale);
        STRIX_HIP_CHECK(hipGetLastError(), fn, ": launch");
        return;
    }
    // The tiled fallback (n > ~15872 at hd = 512): [tile] scores + q [hd] + acc [hd] must fit 64 KiB.
    int64_t tile = (int64_t)(65536 / sizeof(float)) - 2 * hd;
    tile = tile < 8192 ? tile : 8192;
    tile &= ~(int64_t)(kVaeBlock - 1);
    STRIX_CHECK(tile >= kVaeBlock, fn, ": hd=", hd, " leaves no tile room for n=", n);
    const size_t tsmem = ((size_t)tile + 2 * (size_t)hd) * sizeof(float);
    vae_attn_kernel_tiled<<<(unsigned)n, kVaeBlock, tsmem, stream>>>((const uint16_t *)qkv, (uint16_t *)out, n, hd,
                                                                     scale, tile);
    STRIX_HIP_CHECK(hipGetLastError(), fn, ": launch (tiled)");
}

void clamp_range(void *x, int64_t n, float lo, float hi, hipStream_t stream) {
    const char *fn = "clamp_range";
    STRIX_CHECK(x != nullptr, fn, ": null pointer");
    STRIX_CHECK(n >= 1, fn, ": n=", n);
    clamp_range_kernel<<<vae_grid(n), kVaeBlock, 0, stream>>>((uint16_t *)x, n, lo, hi);
    STRIX_HIP_CHECK(hipGetLastError(), fn, ": launch");
}

// ---------------------------------------------------------------- FLUX.2 additions

void vae_groupnorm(const void *x, const float *w, const float *b, void *out, float *stats, int64_t rows, int64_t C,
                   int64_t G, float eps, hipStream_t stream) {
    const char *fn = "vae_groupnorm";
    STRIX_CHECK(x != nullptr && w != nullptr && b != nullptr && out != nullptr && stats != nullptr, fn,
                ": null pointer");
    STRIX_CHECK(rows >= 1 && C >= 1 && G >= 1, fn, ": rows=", rows, " C=", C, " G=", G);
    STRIX_CHECK(C % G == 0, fn, ": C=", C, " must be divisible by G=", G);
    STRIX_CHECK(G <= 65535, fn, ": G=", G, " too many group blocks");
    const int64_t cg = C / G;
    // mean pass, then centered-var pass (reads the mean), then the affine apply. Same stream -> ordered;
    // stats is caller-owned scratch [2*G], fully overwritten before it is read (no zeroing needed, no
    // cross-call state, no allocation here - the runtime owns the buffer, one per encode/decode call).
    vae_gn_mean_kernel<<<(unsigned)G, kVaeBlock, 0, stream>>>((const uint16_t *)x, stats, rows, C, cg);
    STRIX_HIP_CHECK(hipGetLastError(), fn, ": mean launch");
    vae_gn_var_kernel<<<(unsigned)G, kVaeBlock, 0, stream>>>((const uint16_t *)x, stats, stats + G, rows, C, cg, eps);
    STRIX_HIP_CHECK(hipGetLastError(), fn, ": var launch");
    vae_gn_apply_kernel<<<vae_grid(rows * C), kVaeBlock, 0, stream>>>((const uint16_t *)x, stats, stats + G,
                                                                     (const float *)w, (const float *)b,
                                                                     (uint16_t *)out, rows, C, cg);
    STRIX_HIP_CHECK(hipGetLastError(), fn, ": apply launch");
}

void im2col_3x3_ks(const void *x, void *out, int64_t H, int64_t W, int64_t C, int64_t k_stride, hipStream_t stream) {
    const char *fn = "im2col_3x3_ks";
    STRIX_CHECK(x != nullptr && out != nullptr, fn, ": null pointer");
    STRIX_CHECK(H >= 1 && W >= 1 && C >= 1, fn, ": H=", H, " W=", W, " C=", C);
    STRIX_CHECK(k_stride >= C * 9 && k_stride % 16 == 0, fn, ": k_stride=", k_stride, " must be >= C*9=", C * 9,
                " and a multiple of 16");
    im2col_3x3_ks_kernel<<<vae_grid(H * W * k_stride), kVaeBlock, 0, stream>>>((const uint16_t *)x, (uint16_t *)out,
                                                                              H, W, C, k_stride);
    STRIX_HIP_CHECK(hipGetLastError(), fn, ": launch");
}

void im2col_3x3_s2(const void *x, void *out, int64_t H, int64_t W, int64_t C, hipStream_t stream) {
    const char *fn = "im2col_3x3_s2";
    STRIX_CHECK(x != nullptr && out != nullptr, fn, ": null pointer");
    STRIX_CHECK(H >= 2 && W >= 2 && C >= 1, fn, ": H=", H, " W=", W, " C=", C, " (need >= 2 for the s2 unfold)");
    const int64_t Ho = (H - 2) / 2 + 1, Wo = (W - 2) / 2 + 1;
    im2col_3x3_s2_kernel<<<vae_grid(Ho * Wo * C * 9), kVaeBlock, 0, stream>>>((const uint16_t *)x, (uint16_t *)out,
                                                                             H, W, C);
    STRIX_HIP_CHECK(hipGetLastError(), fn, ": launch");
}

void vae_patchify_bn(const void *x, void *out, int64_t H, int64_t W, int64_t C, const float *mean, const float *sd,
                     hipStream_t stream) {
    const char *fn = "vae_patchify_bn";
    STRIX_CHECK(x != nullptr && out != nullptr && mean != nullptr && sd != nullptr, fn, ": null pointer");
    STRIX_CHECK(H >= 2 && W >= 2 && H % 2 == 0 && W % 2 == 0 && C >= 1, fn, ": H=", H, " W=", W, " C=", C);
    vae_patchify_bn_kernel<<<vae_grid((H / 2) * (W / 2) * 4 * C), kVaeBlock, 0, stream>>>(
        (const uint16_t *)x, (uint16_t *)out, H, W, C, (const float *)mean, (const float *)sd);
    STRIX_HIP_CHECK(hipGetLastError(), fn, ": launch");
}

void vae_unpatchify_denorm(const void *x, void *out, int64_t H2, int64_t W2, int64_t C, const float *mean,
                           const float *sd, hipStream_t stream) {
    const char *fn = "vae_unpatchify_denorm";
    STRIX_CHECK(x != nullptr && out != nullptr && mean != nullptr && sd != nullptr, fn, ": null pointer");
    STRIX_CHECK(H2 >= 1 && W2 >= 1 && C >= 1, fn, ": H2=", H2, " W2=", W2, " C=", C);
    vae_unpatchify_denorm_kernel<<<vae_grid(2 * H2 * 2 * W2 * C), kVaeBlock, 0, stream>>>(
        (const uint16_t *)x, (uint16_t *)out, H2, W2, C, (const float *)mean, (const float *)sd);
    STRIX_HIP_CHECK(hipGetLastError(), fn, ": launch");
}

void vae_slice_cols(const void *x, void *out, int64_t rows, int64_t C_in, int64_t C_out, hipStream_t stream) {
    const char *fn = "vae_slice_cols";
    STRIX_CHECK(x != nullptr && out != nullptr, fn, ": null pointer");
    STRIX_CHECK(rows >= 1 && C_in >= 1 && C_out >= 1 && C_out <= C_in, fn, ": rows=", rows, " C_in=", C_in,
                " C_out=", C_out);
    vae_slice_cols_kernel<<<vae_grid(rows * C_out), kVaeBlock, 0, stream>>>((const uint16_t *)x, (uint16_t *)out,
                                                                           rows, C_in, C_out);
    STRIX_HIP_CHECK(hipGetLastError(), fn, ": launch");
}

}  // namespace strix::kernels
