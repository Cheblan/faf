// Smoke test for the Qwen-Image DiT forward: load a qwen_image_dit.faf, run one extract step +
// N cached steps on deterministic synthetic input, and check the two unconditional Phase 1
// properties at kernel level - finite outputs and bit-identical determinism across a fresh
// cache/scratch pair. Usage: smoke_qwen_image <dit.faf> [grid_h grid_w prefix steps]

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/qwen_image.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

uint16_t rtne_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

bool bf16_finite(uint16_t b) { return (b & 0x7F80u) != 0x7F80u; }

void dump_bin(const std::string &path, const void *data, size_t bytes) {
    FILE *f = std::fopen(path.c_str(), "wb");
    STRIX_CHECK(f != nullptr, "smoke: cannot open", path.c_str());
    std::fwrite(data, 1, bytes, f);
    std::fclose(f);
}

// Read back one scratch/cache buffer (bf16) after an extract-step forward and dump it for the
// numpy reference comparison.
void dump_buf(const std::string &prefix, const char *name, const void *dev, size_t elems, hipStream_t stream) {
    std::vector<uint16_t> host(elems);
    STRIX_HIP_CHECK(hipMemcpy(host.data(), dev, elems * sizeof(uint16_t), hipMemcpyDeviceToHost),
                    "smoke: dump readback", name);
    dump_bin(prefix + "_" + name + ".bin", host.data(), elems * sizeof(uint16_t));
}

// Deterministic synthetic input: an LCG in [-2, 2], rounded to BF16 like an activation would be.
void fill_bf16(std::vector<uint16_t> &out, uint64_t seed) {
    uint64_t s = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    for (auto &v : out) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        const float f = -2.0f + 4.0f * (float)((s >> 33) & 0xFFFFFF) / (float)0x1000000;
        v = rtne_to_bf16(f);
    }
}

long count_nonfinite(const std::vector<uint16_t> &v) {
    long n = 0;
    for (uint16_t b : v)
        if (!bf16_finite(b)) ++n;
    return n;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: smoke_qwen_image <dit.faf> [grid_h grid_w prefix steps]\n");
        return 2;
    }
    const std::string path = argv[1];
    const int grid_h = argc > 2 ? std::atoi(argv[2]) : 32;
    const int grid_w = argc > 3 ? std::atoi(argv[3]) : 32;
    const int prefix = argc > 4 ? std::atoi(argv[4]) : 512;
    const int steps = argc > 5 ? std::atoi(argv[5]) : 3;  // 1 extract + steps-1 cached
    const char *dump = argc > 6 ? argv[6] : nullptr;      // optional: write the final noise_pred (raw bf16) here
    STRIX_CHECK(grid_h >= 1 && grid_w >= 1 && prefix >= 1 && steps >= 1, "smoke: bad grid/prefix/steps");

    hipDeviceProp_t prop {};
    STRIX_HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("device: %s  grid=%dx%d prefix=%d steps=%d\n", prop.name, grid_h, grid_w, prefix, steps);

    strix::QwenImageDiT dit(path, strix::kernels::Act::BF16);
    const auto &D = dit.dims();
    std::printf("dit: hidden=%lld heads=%lld head_dim=%lld inter=%lld layers=%lld in_ch=%lld eps=%g\n",
                (long long)D.hidden, (long long)D.heads, (long long)D.head_dim, (long long)D.inter,
                (long long)D.layers, (long long)D.in_ch, D.eps);

    const int64_t l_img = (int64_t)grid_h * grid_w;
    std::vector<uint16_t> latents(l_img * D.in_ch), txt_emb((int64_t)prefix * D.hidden);
    fill_bf16(latents, 1);
    fill_bf16(txt_emb, 2);
    std::vector<uint16_t> out_a, out_b;

    // The forward reads device pointers (the tower pattern): upload the inputs once, and read
    // each run's noise prediction back for the checks.
    strix::DeviceBuffer<uint16_t> lat_dev(latents.size(), "smoke latents");
    lat_dev.upload(latents);
    strix::DeviceBuffer<uint16_t> txt_dev(txt_emb.size(), "smoke txt_emb");
    txt_dev.upload(txt_emb);

    hipStream_t stream;
    STRIX_HIP_CHECK(hipStreamCreate(&stream));

    auto run_all = [&](std::vector<uint16_t> &out, float t0) {
        strix::QwenImageScratchBuffers sb;
        strix::QwenImageKVCache cache;
        sb.ensure(dit, grid_h, grid_w, prefix);
        cache.ensure(dit, grid_h, grid_w, prefix);
        strix::DeviceBuffer<uint16_t> out_dev((size_t)l_img * D.in_ch, "smoke out");
        for (int i = 0; i < steps; ++i) {
            strix::QwenImageStep st;
            st.latents = lat_dev.get();
            st.txt_emb = i == 0 ? txt_dev.get() : nullptr;
            st.txt_len = i == 0 ? prefix : 0;
            st.timestep = t0 - 0.1f * i;
            st.noise_pred = out_dev.get();  // every step overwrites (the last wins)
            dit.forward(st, grid_h, grid_w, i == 0, cache, sb.scratch(), stream);
        }
        STRIX_HIP_CHECK(hipStreamSynchronize(stream));
        out = out_dev.to_host();
    };

    const auto t_start = std::chrono::steady_clock::now();
    run_all(out_a, 0.5f);
    const auto t_after = std::chrono::steady_clock::now();
    run_all(out_b, 0.5f);
    STRIX_HIP_CHECK(hipStreamSynchronize(stream));
    const double secs = std::chrono::duration<double>(t_after - t_start).count();

    // Intermediate dumps for the reference comparison (extract step only: the scratch then holds
    // the last block's values and the final residual stream).
    if (dump && steps == 1) {
        strix::QwenImageScratchBuffers sb;
        strix::QwenImageKVCache cache;
        sb.ensure(dit, grid_h, grid_w, prefix);
        cache.ensure(dit, grid_h, grid_w, prefix);
        strix::QwenImageStep st;
        st.latents = lat_dev.get();
        st.txt_emb = txt_dev.get();
        st.txt_len = prefix;
        st.timestep = 0.5f;
        strix::DeviceBuffer<uint16_t> out_dev((size_t)l_img * D.in_ch, "smoke dump out");
        st.noise_pred = out_dev.get();
        dit.forward(st, grid_h, grid_w, true, cache, sb.scratch(), stream);
        STRIX_HIP_CHECK(hipStreamSynchronize(stream));
        const int64_t rows = prefix + l_img;
        dump_buf(dump, "x", sb.x.get(), (size_t)rows * D.hidden, stream);
        dump_buf(dump, "qkv", sb.qkv.get(), (size_t)rows * 3 * D.hidden, stream);
        dump_buf(dump, "attn", sb.attn.get(), (size_t)rows * D.hidden, stream);
        dump_buf(dump, "gu", sb.gu.get(), (size_t)rows * 2 * D.inter, stream);
        dump_buf(dump, "h", sb.h.get(), (size_t)rows * D.inter, stream);
        dump_buf(dump, "proj", sb.proj.get(), (size_t)rows * D.hidden, stream);
        dump_buf(dump, "ln", sb.ln.get(), (size_t)l_img * D.hidden, stream);  // first l_img rows valid
        dump_buf(dump, "mod", sb.mod.get(), 2 * 4 * (size_t)D.hidden, stream);
        dump_buf(dump, "no_scale", sb.no_scale.get(), 2 * (size_t)D.hidden, stream);
        dump_buf(dump, "temb2", sb.temb2.get(), 2 * (size_t)D.hidden, stream);
        dump_buf(dump, "k0", cache.k[0].get(), (size_t)prefix * D.hidden, stream);
        dump_buf(dump, "v0", cache.v[0].get(), (size_t)prefix * D.hidden, stream);
        dump_buf(dump, "out", out_dev.get(), out_dev.size(), stream);
        std::printf("dumped intermediates with prefix %s (H=%lld rows=%lld)\n", dump, (long long)D.hidden,
                    (long long)rows);
    }

    const long bad = count_nonfinite(out_a);
    const bool identical = out_a == out_b;
    if (dump) {
        FILE *df = std::fopen(dump, "wb");
        STRIX_CHECK(df != nullptr, "smoke: cannot open dump path", dump);
        std::fwrite(out_a.data(), sizeof(uint16_t), out_a.size(), df);
        std::fclose(df);
        std::printf("dumped %zu bf16 values to %s\n", out_a.size(), dump);
    }
    std::printf("extract+cached steps: %.2f s total (%.2f s/step)\n", secs, secs / steps);
    std::printf("nonfinite outputs: %ld / %zu\n", bad, out_a.size());
    std::printf("determinism (fresh cache+scratch, same input): %s\n", identical ? "BIT-IDENTICAL" : "MISMATCH");
    for (const auto &kv : strix::GpuMemoryTally::snapshot())
        std::printf("  mem: %-24s %6.2f GB\n", kv.first.c_str(), kv.second / 1e9);

    bool ok = bad == 0 && identical;
    std::printf("smoke: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
