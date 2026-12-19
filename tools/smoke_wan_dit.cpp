// Smoke test for the Wan2.2-TI2V-5B DiT (runtime/wan_dit.cpp): load a wan_dit.faf, run one denoise
// step on the numpy golden's inputs (ref_wan_dit.py golden writes z.f32 / text.f32 / timestep.txt /
// out.f32), and check the Phase 1 properties - finite outputs and bit-identical determinism - plus the
// golden comparison. The latents are patchified [1,48,T,H,W] -> [tokens,192] on the host (the
// reference's exact index order), the engine runs the step, and the [tokens,192] output is unpatchified
// back to [1,48,T,H,W] and dumped as fp32 for ref_wan_dit.py compare.
//
// Usage: smoke_wan_dit <dit.faf> <golden_dir> <T> <H> <W> <L> [out.f32]
//   golden_dir must contain z.f32 ([1,48,T,H,W] fp32), text.f32 ([1,L,4096] fp32), timestep.txt.

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/wan_dit.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

void dump_bin(const std::string &path, const void *data, size_t bytes) {
    FILE *f = std::fopen(path.c_str(), "wb");
    STRIX_CHECK(f != nullptr, "smoke_wan_dit: cannot open", path.c_str());
    std::fwrite(data, 1, bytes, f);
    std::fclose(f);
}

std::vector<float> read_f32(const std::string &path, size_t n) {
    FILE *f = std::fopen(path.c_str(), "rb");
    STRIX_CHECK(f != nullptr, "smoke_wan_dit: cannot open", path.c_str());
    std::vector<float> v(n);
    size_t rd = std::fread(v.data(), 4, n, f);
    std::fclose(f);
    STRIX_CHECK(rd == n, "smoke_wan_dit: short read on ", path.c_str(), " (", rd, " of ", n, ")");
    return v;
}

float read_timestep(const std::string &path) {
    FILE *f = std::fopen(path.c_str(), "r");
    STRIX_CHECK(f != nullptr, "smoke_wan_dit: cannot open", path.c_str());
    float t = 0;
    int rc = std::fscanf(f, "%f", &t);
    std::fclose(f);
    STRIX_CHECK(rc == 1, "smoke_wan_dit: bad timestep.txt");
    return t;
}

uint16_t f32_to_bf16_host(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
float bf16_to_f32_host(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
bool bf16_finite(uint16_t b) { return (b & 0x7F80u) != 0x7F80u; }

}  // namespace

int main(int argc, char **argv) {
    if (argc < 7) {
        std::fprintf(stderr, "usage: smoke_wan_dit <dit.faf> <golden_dir> <T> <H> <W> <L> [out.f32]\n");
        return 2;
    }
    const std::string path = argv[1], gdir = argv[2];
    const int T = std::atoi(argv[3]), H = std::atoi(argv[4]), W = std::atoi(argv[5]), L = std::atoi(argv[6]);
    const char *out_file = argc > 7 ? argv[7] : nullptr;
    STRIX_CHECK(T >= 1 && H >= 2 && W >= 2 && L >= 1 && H % 2 == 0 && W % 2 == 0, "smoke_wan_dit: bad dims");

    hipDeviceProp_t prop {};
    STRIX_HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("device: %s  latent=(T=%d,H=%d,W=%d) text_len=%d\n", prop.name, T, H, W, L);

    strix::WanDiT dit(path, strix::kernels::Act::BF16);
    const auto &D = dit.dims();
    const int64_t pt = 1, ph = 2, pw = 2;
    const int64_t ppf = T / pt, pph = H / ph, ppw = W / pw;
    const int64_t tokens = ppf * pph * ppw;
    std::printf("dit: hidden=%lld heads=%lld head_dim=%lld layers=%lld ffn=%lld patch_in=%lld text_dim=%lld a0=%lld a1=%lld\n",
                (long long)D.hidden, (long long)D.heads, (long long)D.head_dim, (long long)D.layers,
                (long long)D.ffn_dim, (long long)D.patch_in, (long long)D.text_dim, (long long)D.a0, (long long)D.a1);
    std::printf("patchify: [1,%lld,%d,%d,%d] -> [%lld,%lld]\n", (long long)D.in_ch, T, H, W, (long long)tokens,
                (long long)D.patch_in);

    // Load the golden inputs.
    const std::vector<float> z = read_f32(gdir + "/z.f32", (size_t)D.in_ch * T * H * W);      // [1,C,T,H,W]
    const std::vector<float> text = read_f32(gdir + "/text.f32", (size_t)L * D.text_dim);     // [1,L,4096]
    const float timestep = read_timestep(gdir + "/timestep.txt");
    std::printf("loaded golden: z=%zu text=%zu timestep=%g\n", z.size(), text.size(), timestep);

    // Patchify z [1,C,T,H,W] -> [tokens, patch_in] bf16. Token = (t, hb, wb) row-major; the patch's
    // 192 values are (c, ph_i, pw_i) row-major: d = c*4 + ph_i*2 + pw_i.
    std::vector<uint16_t> z_patch((size_t)tokens * D.patch_in);
    for (int64_t t = 0; t < ppf; ++t)
        for (int64_t hb = 0; hb < pph; ++hb)
            for (int64_t wb = 0; wb < ppw; ++wb) {
                const int64_t token = t * (pph * ppw) + hb * ppw + wb;
                for (int64_t c = 0; c < D.in_ch; ++c)
                    for (int64_t p1 = 0; p1 < ph; ++p1)
                        for (int64_t p2 = 0; p2 < pw; ++p2) {
                            const float v = z[((int64_t)c * T + t) * H * W + (hb * ph + p1) * W + (wb * pw + p2)];
                            z_patch[(size_t)(token * D.patch_in + c * ph * pw + p1 * pw + p2)] = f32_to_bf16_host(v);
                        }
            }
    // text [1,L,4096] -> [L, 4096] bf16.
    std::vector<uint16_t> text_bf((size_t)L * D.text_dim);
    for (size_t i = 0; i < text.size(); ++i) text_bf[i] = f32_to_bf16_host(text[i]);

    hipStream_t stream;
    STRIX_HIP_CHECK(hipStreamCreate(&stream));

    auto run = [&](std::vector<uint16_t> &out_patch) {
        strix::DeviceBuffer<uint16_t> z_dev = strix::DeviceBuffer<uint16_t>::from_host(z_patch, "smoke_dit z");
        strix::DeviceBuffer<uint16_t> t_dev = strix::DeviceBuffer<uint16_t>::from_host(text_bf, "smoke_dit text");
        strix::DeviceBuffer<uint16_t> o_dev((size_t)tokens * D.patch_in, "smoke_dit out");
        strix::WanDiTStep s{z_dev.get(), t_dev.get(), L, timestep, ppf, pph, ppw, o_dev.get()};
        dit.forward(s, stream);
        STRIX_HIP_CHECK(hipStreamSynchronize(stream));
        out_patch = o_dev.to_host();
    };

    std::vector<uint16_t> out_a, out_b;
    const auto t0 = std::chrono::steady_clock::now();
    run(out_a);
    const auto t1 = std::chrono::steady_clock::now();
    run(out_b);
    STRIX_HIP_CHECK(hipStreamSynchronize(stream));
    const double secs = std::chrono::duration<double>(t1 - t0).count();

    // Unpatchify out_patch [tokens, patch_in] -> [1, C, T, H, W] fp32 (the reference's order):
    // out[oc, t, hb*ph+p1, wb*pw+p2] = out_patch[token, p1*pw*oc + p2*oc + oc] ... i.e. the 192-dim
    // splits as (pt=1, ph, pw, oc) row-major: d = p1*(pw*oc) + p2*oc + oc.
    const int64_t oc = D.patch_in / (pt * ph * pw);
    std::vector<float> out_cf((size_t)oc * T * H * W);
    for (int64_t t = 0; t < ppf; ++t)
        for (int64_t hb = 0; hb < pph; ++hb)
            for (int64_t wb = 0; wb < ppw; ++wb) {
                const int64_t token = t * (pph * ppw) + hb * ppw + wb;
                for (int64_t o = 0; o < oc; ++o)
                    for (int64_t p1 = 0; p1 < ph; ++p1)
                        for (int64_t p2 = 0; p2 < pw; ++p2) {
                            const uint16_t bv = out_a[(size_t)(token * D.patch_in + p1 * (pw * oc) + p2 * oc + o)];
                            out_cf[((int64_t)o * T + t) * H * W + (hb * ph + p1) * W + (wb * pw + p2)] =
                                bf16_to_f32_host(bv);
                        }
            }
    if (out_file) {
        dump_bin(out_file, out_cf.data(), out_cf.size() * sizeof(float));
        std::printf("dumped fp32 channels-first out (%zu floats) to %s\n", out_cf.size(), out_file);
    }

    long bad = 0;
    float mn = 1e30f, mx = -1e30f;
    for (uint16_t b : out_a) {
        if (!bf16_finite(b)) {
            ++bad;
            continue;
        }
        float v = bf16_to_f32_host(b);
        mn = std::fmin(mn, v);
        mx = std::fmax(mx, v);
    }
    const bool identical = out_a == out_b;
    std::printf("forward: %.3f s\n", secs);
    std::printf("nonfinite outputs: %ld / %zu   range [%.4f, %.4f]\n", bad, out_a.size(), mn, mx);
    std::printf("determinism (two runs): %s\n", identical ? "BIT-IDENTICAL" : "MISMATCH");
    for (const auto &kv : strix::GpuMemoryTally::snapshot())
        std::printf("  mem: %-24s %6.2f GB\n", kv.first.c_str(), kv.second / 1e9);

    bool ok = bad == 0 && identical;
    std::printf("smoke_wan_dit: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
