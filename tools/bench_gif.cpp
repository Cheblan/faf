// GIF-encode benchmark: synthesizes N frames of WxH RGB (a warm gradient + per-frame noise so the
// median cut sees a realistic multi-color distribution), runs encode_animated_gif, and reports wall
// time. With STRIX_GIF_TIME=1 the encoder also prints its median_cut/quantize/lzw stage breakdown.
//
// Usage: bench_gif [frames] [width] [height]   (defaults 361 512 512)

#include "common/check.hpp"
#include "serve/gif_encoder.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char **argv) {
    try {
        const int F = argc > 1 ? std::atoi(argv[1]) : 361;
        const int W = argc > 2 ? std::atoi(argv[2]) : 512;
        const int H = argc > 3 ? std::atoi(argv[3]) : 512;
        STRIX_CHECK(F > 0 && W > 0 && H > 0, "bad dims ", F, " ", W, " ", H);

        std::vector<strix::GifFrame> frames((size_t)F);
        const size_t px = (size_t)W * (size_t)H;
        uint32_t rng = 12345;
        for (int f = 0; f < F; ++f) {
            strix::GifFrame &fr = frames[(size_t)f];
            fr.width = W;
            fr.height = H;
            fr.rgb.resize(px * 3);
            // Warm indoor-ish base (skin/wood tones) shifted per frame + noise, so the palette is
            // neither a single color (trivial LZW) nor pure noise (worst-case incompressible).
            const double shift = 0.01 * f;
            for (size_t i = 0; i < px; ++i) {
                rng = rng * 1664525u + 1013904223u;
                const double n = (double)(rng >> 8) / 16777216.0;  // [0,1)
                const double u = (double)(i % W) / W, v = (double)(i / W) / H;
                fr.rgb[i * 3 + 0] = (uint8_t)(200.0 * (0.6 + 0.3 * u) + 40.0 * n);
                fr.rgb[i * 3 + 1] = (uint8_t)(150.0 * (0.5 + 0.4 * v + shift) + 40.0 * n);
                fr.rgb[i * 3 + 2] = (uint8_t)(110.0 * (0.5 + 0.3 * u) + 40.0 * n);
            }
        }

        const auto t0 = std::chrono::steady_clock::now();
        const std::vector<uint8_t> gif = strix::encode_animated_gif(frames, 4);
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        std::printf("bench_gif: %d frames %dx%d -> %zu bytes in %.2fs (%.3f s/frame)\n", F, W, H, gif.size(), sec,
                    sec / F);
        return 0;
    } catch (const strix::Error &e) {
        std::fprintf(stderr, "bench_gif FAILED: %s\n", e.what());
        return 1;
    }
}
