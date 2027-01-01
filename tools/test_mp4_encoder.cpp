// Standalone check for serve/mp4_encoder: synthesizes a moving test pattern + a 440 Hz tone, encodes
// them to an MP4, writes it, and sanity-checks the ISO-BMFF 'ftyp' magic. Build with FFmpeg present
// (FAF_HAVE_MP4). Usage: ./test_mp4_encoder [out.mp4]
#include "serve/mp4_encoder.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

int main(int argc, char **argv) {
    const int W = 320, H = 240, FPS = 24, N = 48;  // 2 s @ 24 fps
    faf::Mp4Input in;
    in.width = W;
    in.height = H;
    in.fps = FPS;
    in.n_frames = N;
    in.rgb.resize((size_t)N * W * H * 3);
    for (int t = 0; t < N; t++) {
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                const size_t i = ((size_t)t * W * H + (size_t)y * W + (size_t)x) * 3;
                in.rgb[i + 0] = (uint8_t)((x + t * 5) % 256);
                in.rgb[i + 1] = (uint8_t)((y + t * 3) % 256);
                in.rgb[i + 2] = (uint8_t)(128 + 127 * std::sin(t * 0.25));
            }
        }
    }
    const int SR = 48000;
    in.sample_rate = SR;
    in.channels = 2;
    const size_t nsamples = (size_t)((int64_t)N * SR / FPS);
    in.pcm.resize(nsamples * 2);
    for (size_t s = 0; s < nsamples; s++) {
        const int16_t v = (int16_t)(12000 * std::sin(2 * M_PI * 440.0 * (double)s / (double)SR));
        in.pcm[s * 2 + 0] = v;
        in.pcm[s * 2 + 1] = v;
    }

    std::vector<uint8_t> mp4;
    try {
        mp4 = faf::encode_mp4(in);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "test_mp4_encoder: FAIL: %s\n", e.what());
        return 1;
    }
    const char *out = (argc > 1) ? argv[1] : "/tmp/test_mp4.mp4";
    if (std::FILE *f = std::fopen(out, "wb")) {
        std::fwrite(mp4.data(), 1, mp4.size(), f);
        std::fclose(f);
    }
    std::printf("test_mp4_encoder: wrote %s (%zu bytes)\n", out, mp4.size());
    const bool ftyp = mp4.size() > 12 && std::memcmp(mp4.data() + 4, "ftyp", 4) == 0;
    std::printf("test_mp4_encoder: %s\n", ftyp ? "PASS (ftyp magic present)" : "FAIL (no ftyp magic)");
    return ftyp ? 0 : 1;
}
