// Smoke test for the Wan2.2-TI2V-5B VAE decoder (runtime/wan_vae.cpp): load a wan_vae.faf, run one
// decode on deterministic latents, and check the Phase 1 properties at kernel level - finite outputs,
// outputs clamped to [-1, 1], and bit-identical determinism across two runs. Also dumps the decoded
// frames as fp32 channels-first [1, 3, T_out, H_out, W_out] so ref_wan_vae.py compare can score the
// engine against the numpy golden (the input latents can be the golden's z.f32 for an exact-input check).
//
// Latents: the reference's z.f32 is fp32 channels-first [1, 48, T_lat, H_lat, W_lat] (already bf16-
// rounded). This tool reads it, converts to the engine's channels-last [T*H*W, 48] bf16 for decode(),
// and converts the channels-last [T_out*H_out*W_out, 3] bf16 output back to channels-first fp32.
// Usage: smoke_wan_vae <vae.faf> <T_lat> <H_lat> <W_lat> [z.f32] [out.f32]

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/wan_vae.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

void dump_bin(const std::string &path, const void *data, size_t bytes) {
    FILE *f = std::fopen(path.c_str(), "wb");
    STRIX_CHECK(f != nullptr, "smoke_wan_vae: cannot open", path.c_str());
    std::fwrite(data, 1, bytes, f);
    std::fclose(f);
}

uint16_t f32_to_bf16_host(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(r >> 16);
}
float bf16_to_f32_host(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
bool bf16_finite(uint16_t b) { return (b & 0x7F80u) != 0x7F80u; }

// Read an fp32 channels-first [1, C, T, H, W] dump -> channels-last [T*H*W, C] bf16 bits.
std::vector<uint16_t> load_z_channels_last(const std::string &path, int64_t C, int64_t T, int64_t H, int64_t W) {
    FILE *f = std::fopen(path.c_str(), "rb");
    STRIX_CHECK(f != nullptr, "smoke_wan_vae: cannot open z file", path.c_str());
    std::vector<float> raw((size_t)C * T * H * W);
    size_t rd = std::fread(raw.data(), 4, raw.size(), f);
    std::fclose(f);
    STRIX_CHECK(rd == raw.size(), "smoke_wan_vae: z file short read (", rd, " of ", raw.size(), ")");
    std::vector<uint16_t> out((size_t)T * H * W * C);
    for (int64_t t = 0; t < T; ++t)
        for (int64_t h = 0; h < H; ++h)
            for (int64_t w = 0; w < W; ++w)
                for (int64_t c = 0; c < C; ++c)
                    out[((size_t)(t * H + h) * W + w) * C + c] = f32_to_bf16_host(raw[((size_t)c * T + t) * H * W + h * W + w]);
    return out;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: smoke_wan_vae <vae.faf> <T_lat> <H_lat> <W_lat> [z.f32] [out.f32]\n");
        return 2;
    }
    const std::string path = argv[1];
    const int T_lat = std::atoi(argv[2]), H_lat = std::atoi(argv[3]), W_lat = std::atoi(argv[4]);
    const char *z_file = argc > 5 ? argv[5] : nullptr;
    const char *out_file = argc > 6 ? argv[6] : nullptr;
    STRIX_CHECK(T_lat >= 1 && H_lat >= 1 && W_lat >= 1, "smoke_wan_vae: bad dims");

    hipDeviceProp_t prop {};
    STRIX_HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("device: %s  latent=(T=%d,H=%d,W=%d)\n", prop.name, T_lat, H_lat, W_lat);

    strix::WanVae vae(path, strix::kernels::Act::BF16);
    const auto &D = vae.dims();
    const int64_t C = D.z_dim;
    const int64_t T_out = 1 + D.temporal_scale * (T_lat - 1);
    const int64_t H_img = (int64_t)H_lat * D.spatial_scale, W_img = (int64_t)W_lat * D.spatial_scale;
    std::printf("vae: z_dim=%lld conv_in_c=%lld base=%lld out_ch=%lld up_in=[%lld %lld %lld %lld] up_out=[%lld %lld "
                "%lld %lld] spatial=%lld temporal=%lld\n",
                (long long)D.z_dim, (long long)D.conv_in_c, (long long)D.base, (long long)D.out_ch,
                (long long)D.up_in[0], (long long)D.up_in[1], (long long)D.up_in[2], (long long)D.up_in[3],
                (long long)D.up_out[0], (long long)D.up_out[1], (long long)D.up_out[2], (long long)D.up_out[3],
                (long long)D.spatial_scale, (long long)D.temporal_scale);
    std::printf("decode: latent (T=%lld,H=%lld,W=%lld,%lld) -> frames (T=%lld,H=%lld,W=%lld,3)\n", (long long)T_lat,
                (long long)H_lat, (long long)W_lat, (long long)C, (long long)T_out, (long long)H_img, (long long)W_img);

    // Latents: the golden's z.f32 if given, else a deterministic synthetic pattern (channels-first).
    std::vector<uint16_t> z_cl;
    if (z_file) {
        z_cl = load_z_channels_last(z_file, C, T_lat, H_lat, W_lat);
        std::printf("loaded latents from %s\n", z_file);
    } else {
        z_cl.resize((size_t)T_lat * H_lat * W_lat * C);
        for (int64_t t = 0; t < T_lat; ++t)
            for (int64_t h = 0; h < H_lat; ++h)
                for (int64_t w = 0; w < W_lat; ++w)
                    for (int64_t c = 0; c < C; ++c) {
                        float v = 2.5f * std::sin(0.37f * (float)c + 0.71f * (float)h + 1.13f * (float)w +
                                                  0.5f + 0.31f * (float)t);
                        z_cl[((size_t)(t * H_lat + h) * W_lat + w) * C + c] = f32_to_bf16_host(v);
                    }
        std::printf("using synthetic latents\n");
    }

    hipStream_t stream;
    STRIX_HIP_CHECK(hipStreamCreate(&stream));

    auto run = [&](std::vector<uint16_t> &out_cl) {
        strix::DeviceBuffer<uint16_t> z_dev(z_cl.size(), "smoke_wan z");
        z_dev.upload(z_cl);
        strix::DeviceBuffer<uint16_t> out_dev((size_t)T_out * H_img * W_img * 3, "smoke_wan out");
        vae.decode(z_dev.get(), T_lat, H_lat, W_lat, out_dev.get(), stream);
        STRIX_HIP_CHECK(hipStreamSynchronize(stream));
        out_cl = out_dev.to_host();  // channels-last [T_out*H_img*W_img, 3]
    };

    std::vector<uint16_t> out_a, out_b;
    const auto t0 = std::chrono::steady_clock::now();
    run(out_a);
    const auto t1 = std::chrono::steady_clock::now();
    run(out_b);
    STRIX_HIP_CHECK(hipStreamSynchronize(stream));
    const double secs = std::chrono::duration<double>(t1 - t0).count();

    // channels-last [T_out*H_img*W_img, 3] -> channels-first [1, 3, T_out, H_img, W_img], widened to fp32.
    if (out_file) {
        std::vector<float> cf((size_t)3 * T_out * H_img * W_img);
        for (int64_t t = 0; t < T_out; ++t)
            for (int64_t h = 0; h < H_img; ++h)
                for (int64_t w = 0; w < W_img; ++w)
                    for (int64_t c = 0; c < 3; ++c)
                        cf[((size_t)c * T_out + t) * H_img * W_img + h * W_img + w] =
                            bf16_to_f32_host(out_a[((size_t)(t * H_img + h) * W_img + w) * 3 + c]);
        dump_bin(out_file, cf.data(), cf.size() * sizeof(float));
        std::printf("dumped fp32 channels-first out (%zu floats) to %s\n", cf.size(), out_file);
    }

    long bad = 0, out_of_range = 0;
    float mn = 1e30f, mx = -1e30f;
    for (uint16_t b : out_a) {
        if (!bf16_finite(b)) {
            ++bad;
            continue;
        }
        float v = bf16_to_f32_host(b);
        mn = std::fmin(mn, v);
        mx = std::fmax(mx, v);
        if (v < -1.0f || v > 1.0f) ++out_of_range;
    }
    const bool identical = out_a == out_b;
    std::printf("decode: %.3f s\n", secs);
    std::printf("nonfinite outputs: %ld / %zu\n", bad, out_a.size());
    std::printf("out of [-1,1]: %ld   range [%.4f, %.4f]\n", out_of_range, mn, mx);
    std::printf("determinism (two runs): %s\n", identical ? "BIT-IDENTICAL" : "MISMATCH");
    for (const auto &kv : strix::GpuMemoryTally::snapshot())
        std::printf("  mem: %-24s %6.2f GB\n", kv.first.c_str(), kv.second / 1e9);

    bool ok = bad == 0 && out_of_range == 0 && identical;
    std::printf("smoke_wan_vae: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
