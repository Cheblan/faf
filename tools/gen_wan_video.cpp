// End-to-end Wan2.2-TI2V-5B video generator driver (runtime/wan_gen.hpp): loads a wan_dit.faf +
// wan_vae.faf, consumes the numpy golden's seeded inputs (ref_wan_e2e.py golden writes z.f32 / text.f32),
// runs the full UniPC + DiT + denorm + VAE pipeline, and dumps the frames (out.f32) and final normalized
// latent (z_final.f32) for ref_wan_e2e.py compare. Checks the Phase 1 properties: finite + in-range.
//
// Usage: gen_wan_video <dit.faf> <vae.faf> <golden_dir> <T> <H> <W> <L> <num_steps> [out_dir] [gs] [neg_text.f32]
//   golden_dir must contain z.f32 ([1,48,T,H,W] fp32) and text.f32 ([1,L,4096] fp32).
//   gs (>1) enables classifier-free guidance against neg_text.f32 ([1,Lneg,4096] fp32, e.g. the
//   UMT5 embedding of the negative prompt zero-padded to 512), matching the oracle CFG script.

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "runtime/wan_gen.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

std::vector<float> read_f32(const std::string &path, size_t n) {
    FILE *f = std::fopen(path.c_str(), "rb");
    STRIX_CHECK(f != nullptr, "gen_wan_video: cannot open", path.c_str());
    std::vector<float> v(n);
    size_t rd = std::fread(v.data(), 4, n, f);
    std::fclose(f);
    STRIX_CHECK(rd == n, "gen_wan_video: short read on ", path.c_str(), " (", rd, " of ", n, ")");
    return v;
}

void dump_bin(const std::string &path, const void *data, size_t bytes) {
    FILE *f = std::fopen(path.c_str(), "wb");
    STRIX_CHECK(f != nullptr, "gen_wan_video: cannot open", path.c_str());
    std::fwrite(data, 1, bytes, f);
    std::fclose(f);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
bool bf16_finite(uint16_t b) { return (b & 0x7F80u) != 0x7F80u; }

}  // namespace

int main(int argc, char **argv) {
    if (argc < 10) {
        std::fprintf(stderr,
                     "usage: gen_wan_video <dit.faf> <vae.faf> <golden_dir> <T> <H> <W> <L> <num_steps> "
                     "[out_dir] [gs] [neg_text.f32]\n");
        return 2;
    }
    const std::string dit_path = argv[1], vae_path = argv[2], gdir = argv[3];
    const int64_t T = std::atoll(argv[4]), H = std::atoll(argv[5]), W = std::atoll(argv[6]);
    const int64_t L = std::atoll(argv[7]), num_steps = std::atoll(argv[8]);
    const char *out_dir = argc > 9 ? argv[9] : nullptr;
    const double gs = argc > 10 ? std::atof(argv[10]) : 1.0;
    const char *neg_path = argc > 11 ? argv[11] : nullptr;
    STRIX_CHECK(T >= 1 && H >= 2 && W >= 2 && H % 2 == 0 && W % 2 == 0 && L >= 1 && num_steps >= 1,
                "gen_wan_video: bad dims");
    STRIX_CHECK(gs >= 1.0, "gen_wan_video: guidance_scale must be >= 1, got ", gs);
    STRIX_CHECK(gs <= 1.0 || neg_path != nullptr, "gen_wan_video: gs > 1 requires a neg_text.f32 path");

    hipDeviceProp_t prop {};
    STRIX_HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("device: %s  latent=(T=%lld,H=%lld,W=%lld) text_len=%lld steps=%lld\n", prop.name, (long long)T,
                (long long)H, (long long)W, (long long)L, (long long)num_steps);

    // Golden inputs.
    const std::vector<float> z = read_f32(gdir + "/z.f32", (size_t)48 * T * H * W);      // [1,48,T,H,W]
    const std::vector<float> text = read_f32(gdir + "/text.f32", (size_t)L * 4096);      // [1,L,4096]
    // Negative text: whole file, length inferred (the oracle dumps it [1,512,4096] padded).
    std::vector<float> neg;
    int64_t neg_len = 0;
    if (neg_path) {
        FILE *f = std::fopen(neg_path, "rb");
        STRIX_CHECK(f != nullptr, "gen_wan_video: cannot open", neg_path);
        std::fseek(f, 0, SEEK_END);
        const long bytes = std::ftell(f);
        std::fclose(f);
        STRIX_CHECK(bytes > 0 && bytes % 4 == 0 && (bytes / 4) % 4096 == 0, "gen_wan_video: bad neg_text size", bytes);
        neg = read_f32(neg_path, (size_t)bytes / 4);
        neg_len = (int64_t)neg.size() / 4096;
    }
    std::printf("loaded golden: z=%zu text=%zu neg=%lld\n", z.size(), text.size(), (long long)neg_len);

    strix::WanVideoGenerator gen(dit_path, vae_path);
    std::printf("dit: hidden=%lld layers=%lld in_ch=%lld patch_in=%lld text_dim=%lld\n",
                (long long)gen.dit().dims().hidden, (long long)gen.dit().dims().layers,
                (long long)gen.dit().dims().in_ch, (long long)gen.dit().dims().patch_in,
                (long long)gen.dit().dims().text_dim);

    hipStream_t stream;
    STRIX_HIP_CHECK(hipStreamCreate(&stream));

    strix::WanGenOptions opts;
    opts.guidance_scale = gs;
    opts.neg_text = neg.data();
    opts.neg_text_len = neg_len;

    std::vector<uint16_t> frames;
    const auto t0 = std::chrono::steady_clock::now();
    gen.generate(text.data(), L, z, T, H, W, num_steps, frames, stream, opts);
    const auto t1 = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t1 - t0).count();

    // Final normalized latent (for loop-level golden comparison).
    const auto &zl = gen.final_latent();
    if (std::getenv("WAN_DUMP_LATENT")) {
        std::FILE *lf = std::fopen((std::string(out_dir) + "/latent.f32").c_str(), "wb");
        if (lf) {
            for (float v : zl) std::fwrite(&v, 4, 1, lf);
            std::fclose(lf);
            std::printf("dumped latent %zu elems\n", zl.size());
        }
    }
    long bad_lat = 0;
    for (double v : zl)
        if (!std::isfinite(v)) ++bad_lat;
    std::printf("final latent: %zu elems  nonfinite=%ld  min=%.4f max=%.4f\n", zl.size(), bad_lat,
                *std::min_element(zl.begin(), zl.end()), *std::max_element(zl.begin(), zl.end()));

    // Frames: finite + in [-1,1].
    long bad = 0;
    float mn = 1e30f, mx = -1e30f;
    for (uint16_t b : frames) {
        if (!bf16_finite(b)) {
            ++bad;
            continue;
        }
        float v = bf16_to_f32(b);
        mn = std::fmin(mn, v);
        mx = std::fmax(mx, v);
    }
    const int64_t T_out = 1 + gen.vae().dims().temporal_scale * (T - 1);
    const int64_t H_out = H * gen.vae().dims().spatial_scale, W_out = W * gen.vae().dims().spatial_scale;
    std::printf("frames: %lld (T_out=%lld H_out=%lld W_out=%lld)  %.3f s  nonfinite=%ld/%zu  range [%.4f, %.4f]\n",
                (long long)frames.size() / 3, (long long)T_out, (long long)H_out, (long long)W_out, secs, bad,
                frames.size(), mn, mx);

    if (out_dir) {
        std::string od = out_dir;
        if (!od.empty() && od.back() != '/') od += '/';
        std::vector<float> fr_f(frames.size());
        for (size_t i = 0; i < frames.size(); ++i) fr_f[i] = bf16_to_f32(frames[i]);
        dump_bin(od + "out.f32", fr_f.data(), fr_f.size() * sizeof(float));
        std::vector<float> zl_f(zl.size());
        for (size_t i = 0; i < zl.size(); ++i) zl_f[i] = (float)zl[i];
        dump_bin(od + "z_final.f32", zl_f.data(), zl_f.size() * sizeof(float));
        std::printf("dumped %sout.f32 (%zu) and %sz_final.f32 (%zu)\n", od.c_str(), fr_f.size(), od.c_str(), zl_f.size());
    }

    const bool ok = bad == 0 && bad_lat == 0 && mn >= -1.0f && mx <= 1.0f;
    std::printf("gen_wan_video: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
