// Debug helper: render a Wan frame dump (out.f32, channels-last [T*H*W, 3] fp32 in [-1,1]) to an
// animated GIF using the serving layer's encoder, so numpy-oracle / engine outputs can be eyeballed.
//
// Usage: frames_to_gif <out.f32> <T_out> <H_out> <W_out> <out.gif> [delay_cs]

#include "serve/gif_encoder.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc < 6) {
        std::fprintf(stderr, "usage: frames_to_gif <out.f32> <T_out> <H_out> <W_out> <out.gif> [delay_cs]\n");
        return 2;
    }
    const std::string in = argv[1];
    const int64_t T = std::atoll(argv[2]), H = std::atoll(argv[3]), W = std::atoll(argv[4]);
    const std::string out = argv[5];
    const int delay_cs = argc > 6 ? std::atoi(argv[6]) : 12;  // ~8 fps

    FILE *f = std::fopen(in.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "frames_to_gif: cannot open %s\n", in.c_str());
        return 1;
    }
    const size_t n = (size_t)T * (size_t)H * (size_t)W * 3;
    std::vector<float> fr(n);
    const size_t rd = std::fread(fr.data(), 4, n, f);
    std::fclose(f);
    if (rd != n) {
        std::fprintf(stderr, "frames_to_gif: short read (%zu of %zu)\n", rd, n);
        return 1;
    }

    const size_t px = (size_t)H * (size_t)W;
    std::vector<strix::GifFrame> frames((size_t)T);
    for (int64_t t = 0; t < T; ++t) {
        frames[(size_t)t].width = (int)W;
        frames[(size_t)t].height = (int)H;
        frames[(size_t)t].rgb.resize(px * 3);
        for (size_t i = 0; i < px * 3; ++i) {
            const float v = fr[(size_t)t * px * 3 + i];
            const float c = v < -1.f ? -1.f : (v > 1.f ? 1.f : v);
            int u = (int)lround((c + 1.f) * 0.5f * 255.f);
            u = u < 0 ? 0 : (u > 255 ? 255 : u);
            frames[(size_t)t].rgb[i] = (uint8_t)u;
        }
    }
    const std::vector<uint8_t> gif = strix::encode_animated_gif(frames, delay_cs);
    FILE *o = std::fopen(out.c_str(), "wb");
    if (!o) {
        std::fprintf(stderr, "frames_to_gif: cannot write %s\n", out.c_str());
        return 1;
    }
    std::fwrite(gif.data(), 1, gif.size(), o);
    std::fclose(o);
    std::printf("frames_to_gif: %lld frames %lldx%lld -> %s (%zu bytes)\n", (long long)T, (long long)H, (long long)W,
                out.c_str(), gif.size());
    return 0;
}
