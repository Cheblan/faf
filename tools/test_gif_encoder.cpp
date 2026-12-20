// Smoke test for serve/gif_encoder.hpp (host-only; no GPU). Synthesizes 12 frames of a rotating
// color wheel with a per-frame hue rotation (160x120), encodes them as a 10fps looping GIF89a,
// writes the file, and self-checks the container invariants (magic, trailer).
//
// Usage: test_gif_encoder [out.gif]   (default /tmp/test.gif)

#include "common/check.hpp"
#include "serve/gif_encoder.hpp"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

// Standard HSV -> RGB (h in [0, 360), s/v in [0, 1]).
void hsv_to_rgb(double h, double s, double v, uint8_t &r, uint8_t &g, uint8_t &b) {
    const double c = v * s;
    const double hp = h / 60.0;
    const double x = c * (1.0 - std::fabs(std::fmod(hp, 2.0) - 1.0));
    double r1 = 0, g1 = 0, b1 = 0;
    if (hp < 1) { r1 = c; g1 = x; } else if (hp < 2) { r1 = x; g1 = c; } else if (hp < 3) { g1 = c; b1 = x; }
    else if (hp < 4) { g1 = x; b1 = c; } else if (hp < 5) { r1 = x; b1 = c; } else { r1 = c; b1 = x; }
    const double m = v - c;
    r = (uint8_t)lround(255.0 * (r1 + m));
    g = (uint8_t)lround(255.0 * (g1 + m));
    b = (uint8_t)lround(255.0 * (b1 + m));
}

}  // namespace

int main(int argc, char **argv) {
    try {
        const char *path = argc > 1 ? argv[1] : "/tmp/test.gif";
        constexpr int W = 160, H = 120, F = 12;

        // Rotating color wheel: hue from the pixel angle around the center, rotated by 30 degrees
        // per frame; brightness falls off toward the center so median cut has real color work.
        std::vector<strix::GifFrame> frames(F);
        for (int f = 0; f < F; ++f) {
            strix::GifFrame &fr = frames[f];
            fr.width = W;
            fr.height = H;
            fr.rgb.resize((size_t)W * (size_t)H * 3);
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    const double dx = x - W / 2.0, dy = y - H / 2.0;
                    double angle = std::atan2(dy, dx) * 180.0 / kPi;  // (-180, 180]
                    if (angle < 0) angle += 360.0;
                    const double radius = std::sqrt(dx * dx + dy * dy) / std::sqrt((double)(W * W + H * H) / 4.0);
                    const double hue = std::fmod(angle + f * 30.0, 360.0);
                    const double v = 0.25 + 0.75 * radius;
                    uint8_t r, g, b;
                    hsv_to_rgb(hue, 1.0, v, r, g, b);
                    size_t i = ((size_t)y * W + x) * 3;
                    fr.rgb[i] = r;
                    fr.rgb[i + 1] = g;
                    fr.rgb[i + 2] = b;
                }
            }
        }
        STRIX_CHECK(!frames.empty(), "no frames synthesized");

        const std::vector<uint8_t> gif = strix::encode_animated_gif(frames, 10);  // 10cs = 10fps
        STRIX_CHECK(gif.size() >= 6 + 1, "encoded gif too small: ", gif.size(), " bytes");
        STRIX_CHECK(gif[0] == 'G' && gif[1] == 'I' && gif[2] == 'F' && gif[3] == '8' && gif[4] == '9' && gif[5] == 'a',
                    "output does not start with 'GIF89a'");
        STRIX_CHECK(gif.back() == 0x3B, "output does not end with the 0x3B trailer");

        FILE *fp = std::fopen(path, "wb");
        STRIX_CHECK(fp != nullptr, "cannot open '", path, "' for writing");
        const size_t wrote = std::fwrite(gif.data(), 1, gif.size(), fp);
        std::fclose(fp);
        STRIX_CHECK(wrote == gif.size(), "short write on '", path, "': ", wrote, " of ", gif.size());

        std::printf("wrote %s: %zu bytes\n", path, gif.size());
        std::printf("first 6 bytes: %.6s\n", (const char *)gif.data());
        std::printf("last byte: 0x%02X\n", gif.back());
        std::printf("OK: %d frames, %dx%d, delay 10cs, %zu-byte GIF89a\n", F, W, H, gif.size());
        return 0;
    } catch (const strix::Error &e) {
        std::fprintf(stderr, "test_gif_encoder FAILED: %s\n", e.what());
        return 1;
    }
}
