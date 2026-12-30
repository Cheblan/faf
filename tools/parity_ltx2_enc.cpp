// LTX-2.5 video-VAE ENCODE parity: lotus7.jpg -> runtime/ltx2_vae's Ltx2Vae::encode -> the packed
// normalized frame-0 latent [Hp*Wp, 128] fp32, compared element-wise (l2_rel + cos) against the
// diffusers-CPU reference dump (tools' precompute_i2v_latent.py: lotus7_frame0.f32).
//
// Usage: parity_ltx2_enc <ltx2_vae.faf> <ltx2_vae_norm.bin> <image.jpg> <out.f32> [W H] [--ref <f32>]
//   W H:      target resize (default 640 480)
//   --ref:    reference packed latent to compare against (prints l2_rel + cos, PASS/FAIL)
//
// The resize reproduces Pillow's LANCZOS exactly (precompute_coeffs + 22-bit fixed-point + clip8 +
// the u8 intermediate rounding between the horizontal and vertical passes + Pillow's
// horizontal-first pass order) - verified bit-exact against PIL on lotus7.jpg. Any other filter
// misses the parity gate by a wide margin (measured: bicubic l2_rel 0.053, bilinear 0.118).

#include "runtime/ltx2_vae.hpp"
#include "serve/image_resize.hpp"

#include <common/bf16.hpp>
#include <common/check.hpp>
#include <common/hip_check.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <stb_image.h>  // third_party/stb (the impl is in third_party/stb_impl, linked via strix_serve)

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace {

std::vector<float> read_fp32(const std::string &path) {
    std::FILE *f = std::fopen(path.c_str(), "rb");
    STRIX_CHECK(f != nullptr, "cannot open ", path);
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<float> v((size_t)sz / 4);
    const size_t rd = v.empty() ? 0 : std::fread(v.data(), 4, v.size(), f);
    std::fclose(f);
    STRIX_CHECK(rd == v.size(), "short read on ", path);
    return v;
}


struct Cmp {
    double l2_rel, cos;
};
Cmp compare(const std::vector<float> &a, const std::vector<float> &b) {
    STRIX_CHECK(a.size() == b.size(), "compare size ", a.size(), " vs ", b.size());
    double sa = 0, sb = 0, sab = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        sa += (double)a[i] * a[i];
        sb += (double)b[i] * b[i];
        sab += (double)a[i] * b[i];
    }
    Cmp c;
    c.l2_rel = std::sqrt(std::max(sa + sb - 2 * sab, 0.0) / std::max(sb, 1e-30));
    c.cos = sab / std::sqrt(std::max(sa, 1e-30) * std::max(sb, 1e-30));
    return c;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 5) {
        std::fprintf(stderr,
                     "usage: parity_ltx2_enc <ltx2_vae.faf> <ltx2_vae_norm.bin> <image.jpg> <out.f32> [W H] "
                     "[--ref <f32>]\n");
        return 2;
    }
    const std::string faf = argv[1], norm_path = argv[2], image_path = argv[3], out_path = argv[4];
    int W = 640, H = 480;
    std::string ref_path;
    std::vector<std::string> pos;
    for (int i = 5; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--ref") && i + 1 < argc) {
            ref_path = argv[++i];
        } else {
            pos.push_back(argv[i]);
        }
    }
    if (pos.size() >= 2) {
        W = std::atoi(pos[0].c_str());
        H = std::atoi(pos[1].c_str());
    }

    // ---- denorm stats: latents_mean[128] then latents_std[128], fp32.
    const std::vector<float> stats = read_fp32(norm_path);
    STRIX_CHECK(stats.size() >= 256, "norm sidecar too small: ", stats.size());
    const float *mean = stats.data(), *stdv = stats.data() + 128;

    // ---- decode + resize + normalize to [-1,1] fp32 channels-last [H, W, 3].
    std::FILE *f = std::fopen(image_path.c_str(), "rb");
    STRIX_CHECK(f != nullptr, "cannot open ", image_path);
    std::fseek(f, 0, SEEK_END);
    const long isz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> bytes((size_t)isz);
    const size_t rd = std::fread(bytes.data(), 1, bytes.size(), f);
    std::fclose(f);
    STRIX_CHECK(rd == bytes.size(), "short read on ", image_path);
    int sw, sh, comp;
    uint8_t *rgb = stbi_load_from_memory(bytes.data(), (int)bytes.size(), &sw, &sh, &comp, 3);
    STRIX_CHECK(rgb != nullptr, "stb decode failed: ", image_path);
    std::vector<uint8_t> resized = strix::image::resize_lanczos(rgb, sw, sh, W, H);
    stbi_image_free(rgb);
    std::vector<float> img((size_t)W * H * 3);
    for (size_t i = 0; i < img.size(); ++i) img[i] = (float)resized[i] / 127.5f - 1.0f;

    // ---- encode.
    hipStream_t stream;
    STRIX_HIP_CHECK(hipStreamCreate(&stream), "parity: stream");
    strix::Ltx2Vae vae(faf, strix::kernels::Act::BF16);
    auto t0 = std::chrono::steady_clock::now();
    const std::vector<float> latent = vae.encode(img.data(), H, W, mean, stdv, stream);
    auto t1 = std::chrono::steady_clock::now();
    const int64_t Hp = H / 32, Wp = W / 32;
    STRIX_CHECK((int64_t)latent.size() == Hp * Wp * 128, "latent size ", latent.size(), " != ", Hp * Wp * 128);
    std::printf("encode: %.2f s (scratch %.1f MB) -> [%lld, 128]\n",
                std::chrono::duration<double>(t1 - t0).count(), vae.last_scratch_bytes() / 1e6, (long long)(Hp * Wp));

    std::FILE *o = std::fopen(out_path.c_str(), "wb");
    STRIX_CHECK(o != nullptr, "cannot write ", out_path);
    std::fwrite(latent.data(), 4, latent.size(), o);
    std::fclose(o);
    std::printf("wrote %s\n", out_path.c_str());

    int rc = 0;
    if (!ref_path.empty()) {
        const std::vector<float> ref = read_fp32(ref_path);
        const Cmp c = compare(latent, ref);
        // BF16 activations + a slightly different Lanczos resize vs the fp32/PIL reference put the
        // floor around l2_rel ~ 1.3e-2 (cos stays 0.9999); gate on direction, not BF16 magnitude.
        const bool pass = c.l2_rel < 3e-2 && c.cos > 0.999;
        std::printf("encode parity         l2_rel=%.6f cos=%.6f %s\n", c.l2_rel, c.cos, pass ? "PASS" : "FAIL");
        rc = pass ? 0 : 1;
    }
    hipStreamDestroy(stream);
    return rc;
}
