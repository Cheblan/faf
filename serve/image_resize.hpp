// Lanczos-3 resize matching Pillow's resample (the reference the LTX-2.5 I2V frame-0 latent is
// validated against). Shared by tools/parity_ltx2_enc and the /v1/videos image input so the engine
// and the parity tool resize identically. Header-only; no model or stb dependency.
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

namespace strix {
namespace image {

constexpr int kPrec = 22;  // PRECISION_BITS = 32 - 8 - 2

inline double sinc_(double x) { return x == 0.0 ? 1.0 : std::sin(M_PI * x) / (M_PI * x); }
inline double lanczos_(double x) { return (x >= -3.0 && x < 3.0) ? sinc_(x) * sinc_(x / 3.0) : 0.0; }

struct Coeffs {
    std::vector<int> bounds;  // [out*2]: (xmin, count) per output index
    std::vector<int64_t> kk;  // [out*ksize] fixed-point (2^22) weights
    int ksize = 0;
};

// precompute_coeffs + normalize_coeffs_8bpc: double weights over the scaled support, normalized,
// then quantized to 22-bit fixed point.
inline Coeffs precompute(int in_size, int out_size) {
    const double scale = (double)in_size / out_size;
    const double filterscale = scale < 1.0 ? 1.0 : scale;
    const double support = 3.0 * filterscale;
    Coeffs c;
    c.ksize = (int)std::ceil(support) * 2 + 1;
    c.bounds.resize((size_t)out_size * 2);
    c.kk.assign((size_t)out_size * c.ksize, 0);
    const double inv_fs = 1.0 / filterscale;
    for (int xx = 0; xx < out_size; ++xx) {
        const double center = (xx + 0.5) * scale;
        int xmin = (int)(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = (int)(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;
        double ww = 0.0;
        std::vector<double> w((size_t)xmax);
        for (int x = 0; x < xmax; ++x) {
            w[(size_t)x] = lanczos_(((double)(x + xmin) - center + 0.5) * inv_fs);
            ww += w[(size_t)x];
        }
        for (int x = 0; x < xmax; ++x) {
            const double v = ww != 0.0 ? w[(size_t)x] / ww : w[(size_t)x];
            c.kk[(size_t)xx * c.ksize + x] =
                v < 0 ? (int64_t)(-0.5 + v * (1 << kPrec)) : (int64_t)(0.5 + v * (1 << kPrec));
        }
        c.bounds[(size_t)xx * 2] = xmin;
        c.bounds[(size_t)xx * 2 + 1] = xmax;
    }
    return c;
}

// One resample pass over a single (strided) line: ss = 2^21 + sum(in * k), out = clip8(ss >> 22).
// in/out may carry a stride (channels-last pixels: stride 3 for a horizontal pass, dw*3 for a
// vertical pass over one channel).
inline void resample_line(const uint8_t *in, int in_stride, int n, const Coeffs &c, int out_n, uint8_t *out,
                          int out_stride) {
    (void)n;
    for (int xx = 0; xx < out_n; ++xx) {
        const int xmin = c.bounds[(size_t)xx * 2], xmax = c.bounds[(size_t)xx * 2 + 1];
        const int64_t *k = &c.kk[(size_t)xx * c.ksize];
        int64_t ss = 1 << (kPrec - 1);
        for (int x = 0; x < xmax; ++x) ss += (int64_t)in[(size_t)(xmin + x) * in_stride] * k[x];
        const int v = (int)(ss >> kPrec);
        out[(size_t)xx * out_stride] = (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
    }
}

// Full RGB resize: Pillow's horizontal-first order (vertical first only when the height shrinks
// more than twice the width), u8 intermediate rounding between the passes.
inline std::vector<uint8_t> resize_lanczos(const uint8_t *src, int sw, int sh, int dw, int dh) {
    const bool horizontal_first = !((sh - dh) > 0 && (sh - dh) > (sw - dw) * 2);
    std::vector<uint8_t> out((size_t)dw * dh * 3);
    if (horizontal_first) {
        const Coeffs hc = precompute(sw, dw), vc = precompute(sh, dh);
        std::vector<uint8_t> tmp((size_t)sh * dw * 3);
        for (int y = 0; y < sh; ++y)
            for (int c = 0; c < 3; ++c)
                resample_line(src + (size_t)y * sw * 3 + c, 3, sw, hc, dw, tmp.data() + (size_t)y * dw * 3 + c, 3);
        for (int x = 0; x < dw; ++x)
            for (int c = 0; c < 3; ++c)
                resample_line(tmp.data() + ((size_t)x * 3 + c), dw * 3, sh, vc, dh, out.data() + (x * 3 + c), dw * 3);
    } else {
        const Coeffs vc = precompute(sh, dh), hc = precompute(sw, dw);
        std::vector<uint8_t> tmp((size_t)dh * sw * 3);
        for (int x = 0; x < sw; ++x)
            for (int c = 0; c < 3; ++c)
                resample_line(src + ((size_t)x * 3 + c), sw * 3, sh, vc, dh, tmp.data() + (x * 3 + c), sw * 3);
        for (int y = 0; y < dh; ++y)
            for (int c = 0; c < 3; ++c)
                resample_line(tmp.data() + (size_t)y * sw * 3 + c, 3, sw, hc, dw, out.data() + (size_t)y * dw * 3 + c, 3);
    }
    return out;
}

}  // namespace image
}  // namespace strix
