// Parity test for the GPU GIF quantizer (kernels::gif_quantize_bf16) against the CPU reference
// (strix::gif_quantize_cpu). Generates random bf16 [-1,1] frames + a random 256-color palette, runs
// both quantizers, and requires the palette indices to match exactly. The CPU path converts bf16->u8
// with the backend's frame_to_u8 (clamp / lround / clamp) before the nearest-color search; the GPU
// path does the same conversion internally, so a correct kernel must agree pixel-for-pixel.
//
// Usage: test_gif_quant   (needs a ROCm GPU)

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "kernels/gif_quant.hpp"
#include "serve/gif_encoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {
// Mirror of serve/video_backend_ltx.cpp frame_to_u8.
uint8_t frame_to_u8(uint16_t bits) {
    float v = strix::bf16_bits_to_f32(bits);
    v = std::clamp(v, -1.0f, 1.0f);
    int u = (int)std::lround((v + 1.0f) * 0.5f * 255.0f);
    return (uint8_t)std::clamp(u, 0, 255);
}
}  // namespace

int main() {
    try {
        const int64_t n = 1 << 20;  // 1M pixels
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
        std::uniform_int_distribution<int> up(0, 255);

        std::vector<uint16_t> frames_bf16((size_t)n * 3);
        for (auto &v : frames_bf16) v = strix::f32_to_bf16_bits(ud(rng));
        std::vector<uint8_t> pal((size_t)256 * 3);
        for (auto &v : pal) v = (uint8_t)up(rng);

        // CPU reference: bf16 -> u8 (frame_to_u8) -> nearest-color search.
        std::vector<strix::GifFrame> frames(1);
        frames[0].width = (int)n;
        frames[0].height = 1;
        frames[0].rgb.resize((size_t)n * 3);
        for (int64_t i = 0; i < n; ++i) {
            frames[0].rgb[i * 3 + 0] = frame_to_u8(frames_bf16[i * 3 + 0]);
            frames[0].rgb[i * 3 + 1] = frame_to_u8(frames_bf16[i * 3 + 1]);
            frames[0].rgb[i * 3 + 2] = frame_to_u8(frames_bf16[i * 3 + 2]);
        }
        strix::GifPalette palette(256);
        for (int k = 0; k < 256; ++k)
            palette[k] = strix::GifColor{pal[k * 3 + 0], pal[k * 3 + 1], pal[k * 3 + 2]};
        strix::GifIndexed cpu = strix::gif_quantize_cpu(frames, palette);

        // GPU.
        void *d_f = nullptr, *d_p = nullptr, *d_o = nullptr;
        hipStream_t stream = nullptr;
        STRIX_HIP_CHECK(hipMalloc(&d_f, frames_bf16.size() * 2), "alloc f");
        STRIX_HIP_CHECK(hipMalloc(&d_p, pal.size()), "alloc p");
        STRIX_HIP_CHECK(hipMalloc(&d_o, (size_t)n), "alloc o");
        STRIX_HIP_CHECK(hipMemcpy(d_f, frames_bf16.data(), frames_bf16.size() * 2, hipMemcpyHostToDevice), "up f");
        STRIX_HIP_CHECK(hipMemcpy(d_p, pal.data(), pal.size(), hipMemcpyHostToDevice), "up p");
        strix::kernels::gif_quantize_bf16(d_f, d_p, d_o, n, stream);
        std::vector<uint8_t> gpu((size_t)n);
        STRIX_HIP_CHECK(hipMemcpy(gpu.data(), d_o, (size_t)n, hipMemcpyDeviceToHost), "down o");
        STRIX_HIP_CHECK(hipStreamSynchronize(stream), "sync");
        (void)hipFree(d_f);
        (void)hipFree(d_p);
        (void)hipFree(d_o);

        int64_t mism = 0;
        int64_t first = -1;
        for (int64_t i = 0; i < n; ++i)
            if (cpu[0][i] != gpu[i]) {
                if (first < 0) first = i;
                ++mism;
            }
        std::printf("test_gif_quant: %lld pixels, %lld mismatches\n", (long long)n, (long long)mism);
        if (mism != 0) {
            std::fprintf(stderr, "FAIL: first mismatch at pixel %lld (cpu=%u gpu=%u)\n", (long long)first,
                         (unsigned)cpu[0][first], (unsigned)gpu[first]);
            return 1;
        }
        std::printf("OK: GPU quantize matches CPU exactly\n");
        return 0;
    } catch (const strix::Error &e) {
        std::fprintf(stderr, "test_gif_quant FAILED: %s\n", e.what());
        return 1;
    }
}
