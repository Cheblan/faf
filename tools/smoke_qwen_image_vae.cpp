// Smoke test for the Qwen-Image VAE decoder: load a qwen_image_vae.faf, run one decode on
// deterministic synthetic latents, and check the Phase 1 properties at kernel level - finite outputs,
// outputs clamped to [-1, 1], and bit-identical determinism across two runs. Also dumps the latents +
// the decoded image (raw bf16, channels-first) for the numpy reference comparison.
//
// Latents are generated channels-first [C, H_lat, W_lat] (the layout ref_qwen_image_vae.py loads),
// converted to the engine's channels-last [H_lat*W_lat, C] for decode(), and the channels-last output
// [H*W, 4] is converted back to channels-first [4, H, W] for the dump.
// Usage: smoke_qwen_image_vae <vae.faf> [H_lat] [dump_prefix]

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/qwen_image_vae.hpp"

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
    STRIX_CHECK(f != nullptr, "smoke_vae: cannot open", path.c_str());
    std::fwrite(data, 1, bytes, f);
    std::fclose(f);
}

// Host RTNE fp32 -> bf16 bits (mirrors the converter + the numpy reference's to_bf16).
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

// channels-first [C, H, W] -> channels-last [H*W, C]
std::vector<uint16_t> cf_to_cl(const std::vector<uint16_t> &x, int64_t C, int64_t H, int64_t W) {
    std::vector<uint16_t> y((size_t)(H * W) * C);
    for (int64_t c = 0; c < C; ++c)
        for (int64_t h = 0; h < H; ++h)
            for (int64_t w = 0; w < W; ++w) y[(size_t)((h * W + w)) * C + c] = x[(size_t)(c * H * W + h * W + w)];
    return y;
}
// channels-last [H*W, C] -> channels-first [C, H, W]
std::vector<uint16_t> cl_to_cf(const std::vector<uint16_t> &x, int64_t C, int64_t H, int64_t W) {
    std::vector<uint16_t> y((size_t)(H * W) * C);
    for (int64_t c = 0; c < C; ++c)
        for (int64_t h = 0; h < H; ++h)
            for (int64_t w = 0; w < W; ++w) y[(size_t)(c * H * W + h * W + w)] = x[(size_t)((h * W + w)) * C + c];
    return y;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: smoke_qwen_image_vae <vae.faf> [H_lat] [dump_prefix]\n");
        return 2;
    }
    const std::string path = argv[1];
    const int H_lat = argc > 2 ? std::atoi(argv[2]) : 8;
    const char *dump = argc > 3 ? argv[3] : nullptr;
    STRIX_CHECK(H_lat >= 1, "smoke_vae: bad H_lat", H_lat);
    const int W_lat = H_lat;  // square latents

    hipDeviceProp_t prop {};
    STRIX_HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("device: %s  latent=%dx%d\n", prop.name, H_lat, W_lat);

    strix::QwenImageVae vae(path, strix::kernels::Act::BF16);
    const auto &D = vae.dims();
    const int64_t C = D.z_dim;
    const int64_t H_img = (int64_t)H_lat * D.spatial_scale, W_img = (int64_t)W_lat * D.spatial_scale;
    std::printf("vae: z_dim=%lld conv_in_c=%lld base=%lld up_in=[%lld %lld %lld %lld %lld] up_out=[%lld %lld %lld "
                "%lld %lld] spatial=%lld\n",
                (long long)D.z_dim, (long long)D.conv_in_c, (long long)D.base, (long long)D.up_in[0],
                (long long)D.up_in[1], (long long)D.up_in[2], (long long)D.up_in[3], (long long)D.up_in[4],
                (long long)D.up_out[0], (long long)D.up_out[1], (long long)D.up_out[2], (long long)D.up_out[3],
                (long long)D.up_out[4], (long long)D.spatial_scale);
    std::printf("decode: latent (%lld,%lld,%lld) -> image (%lld,%lld,%lld)\n", (long long)C, (long long)H_lat,
                (long long)W_lat, (long long)4, (long long)H_img, (long long)W_img);

    // Deterministic synthetic latents, channels-first [C, H_lat, W_lat], a smooth non-degenerate pattern.
    std::vector<uint16_t> z_cf((size_t)C * H_lat * W_lat);
    for (int64_t c = 0; c < C; ++c)
        for (int64_t h = 0; h < H_lat; ++h)
            for (int64_t w = 0; w < W_lat; ++w) {
                float v = 2.5f * std::sin(0.37f * (float)c + 0.71f * (float)h + 1.13f * (float)w + 0.5f);
                z_cf[(size_t)(c * H_lat * W_lat + h * W_lat + w)] = f32_to_bf16_host(v);
            }

    hipStream_t stream;
    STRIX_HIP_CHECK(hipStreamCreate(&stream));

    auto run = [&](std::vector<uint16_t> &out_cf) {
        std::vector<uint16_t> z_cl = cf_to_cl(z_cf, C, H_lat, W_lat);
        strix::DeviceBuffer<uint16_t> z_dev(z_cl.size(), "smoke_vae z");
        z_dev.upload(z_cl);
        strix::DeviceBuffer<uint16_t> out_dev((size_t)H_img * W_img * 4, "smoke_vae out");
        vae.decode(z_dev.get(), H_lat, W_lat, out_dev.get(), stream);
        STRIX_HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<uint16_t> out_cl = out_dev.to_host();  // channels-last [H*W, 4]
        out_cf = cl_to_cf(out_cl, 4, H_img, W_img);        // channels-first [4, H, W]
    };

    std::vector<uint16_t> out_a, out_b;
    const auto t0 = std::chrono::steady_clock::now();
    run(out_a);
    const auto t1 = std::chrono::steady_clock::now();
    run(out_b);
    STRIX_HIP_CHECK(hipStreamSynchronize(stream));
    const double secs = std::chrono::duration<double>(t1 - t0).count();

    if (dump) {
        dump_bin(std::string(dump) + "_latents.bin", z_cf.data(), z_cf.size() * sizeof(uint16_t));
        dump_bin(std::string(dump) + "_out.bin", out_a.data(), out_a.size() * sizeof(uint16_t));
        std::printf("dumped latents (%zu bf16, cf) + out (%zu bf16, cf) with prefix %s\n", z_cf.size(), out_a.size(),
                    dump);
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
    std::printf("smoke_vae: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
