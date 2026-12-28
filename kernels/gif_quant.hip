#include "kernels/gif_quant.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/math_utils.hpp"

#include <cstdint>

namespace strix::kernels {
namespace {

constexpr int kGifPalEntries = 256;
constexpr int kGifThreads = 256;

// bf16 [-1,1] -> 0..255 sRGB byte, matching serve/video_backend_ltx.cpp frame_to_u8:
// clamp to [-1,1], (v+1)*0.5*255 rounded (half away from zero, same as std::lround for v>=-1),
// clamp to [0,255].
__device__ __forceinline__ uint8_t gif_bf16_to_u8(uint16_t bits) {
    float v = bf16_bits_to_f32(bits);
    v = fminf(fmaxf(v, -1.0f), 1.0f);
    int u = (int)roundf((v + 1.0f) * 0.5f * 255.0f);
    u = max(0, min(255, u));
    return (uint8_t)u;
}

__global__ void __launch_bounds__(kGifThreads)
    gif_quantize_kernel(const uint16_t *frames, const uint8_t *palette, uint8_t *out, int64_t n) {
    // The 256-entry palette (768B) is read by every thread; stage it in shared memory so the
    // nearest-color scan hits LDS instead of global. All lanes read the same entry per iteration,
    // so the accesses broadcast (no bank conflicts).
    __shared__ uint8_t s_pal[kGifPalEntries * 3];
    for (int i = threadIdx.x; i < kGifPalEntries * 3; i += blockDim.x) s_pal[i] = palette[i];
    __syncthreads();

    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const uint16_t *px = frames + idx * 3;
    const int r = gif_bf16_to_u8(px[0]);
    const int g = gif_bf16_to_u8(px[1]);
    const int b = gif_bf16_to_u8(px[2]);

    int best = 0;
    int best_d = 0x7fffffff;
    for (int k = 0; k < kGifPalEntries; ++k) {
        const int dr = r - (int)s_pal[k * 3 + 0];
        const int dg = g - (int)s_pal[k * 3 + 1];
        const int db = b - (int)s_pal[k * 3 + 2];
        const int d = dr * dr + dg * dg + db * db;
        if (d < best_d) {  // strict <: first palette entry wins ties (matches the CPU path)
            best_d = d;
            best = k;
        }
    }
    out[idx] = (uint8_t)best;
}

}  // namespace

void gif_quantize_bf16(const void *frames_bf16, const void *palette, void *out, int64_t n_pixels,
                       hipStream_t stream) {
    STRIX_CHECK(n_pixels >= 0, "gif_quantize_bf16: n_pixels ", n_pixels);
    if (n_pixels == 0) return;
    const int64_t blocks = (n_pixels + kGifThreads - 1) / kGifThreads;
    gif_quantize_kernel<<<dim3((unsigned)blocks), dim3(kGifThreads), 0, stream>>>(
        (const uint16_t *)frames_bf16, (const uint8_t *)palette, (uint8_t *)out, n_pixels);
    STRIX_HIP_CHECK(hipGetLastError(), "gif_quantize_bf16 launch");
}

}  // namespace strix::kernels
