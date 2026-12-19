// Smoke test for the Qwen-Image text-encoder forward: load a qwen_image_txt.faf, run one forward on
// deterministic synthetic token ids, and check the two unconditional Phase 1 properties at kernel
// level - finite outputs and bit-identical determinism across a fresh scratch pair. Also dumps the
// ids + the output embeddings (raw bf16) for the numpy/HF reference comparison.
// Usage: smoke_qwen_image_txt <txt.faf> [seq] [dump_prefix]

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/qwen_image_txt.hpp"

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
    STRIX_CHECK(f != nullptr, "smoke_txt: cannot open", path.c_str());
    std::fwrite(data, 1, bytes, f);
    std::fclose(f);
}

bool bf16_finite(uint16_t b) { return (b & 0x7F80u) != 0x7F80u; }

long count_nonfinite(const std::vector<uint16_t> &v) {
    long n = 0;
    for (uint16_t b : v)
        if (!bf16_finite(b)) ++n;
    return n;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: smoke_qwen_image_txt <txt.faf> [seq] [dump_prefix]\n");
        return 2;
    }
    const std::string path = argv[1];
    const int seq = argc > 2 ? std::atoi(argv[2]) : 64;
    const char *dump = argc > 3 ? argv[3] : nullptr;
    STRIX_CHECK(seq >= 1, "smoke_txt: bad seq", seq);

    hipDeviceProp_t prop {};
    STRIX_HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("device: %s  seq=%d\n", prop.name, seq);

    strix::QwenImageTxt txt(path, strix::kernels::Act::BF16);
    const auto &D = txt.dims();
    std::printf("txt: hidden=%lld heads=%lld kv_heads=%lld head_dim=%lld inter=%lld layers=%lld vocab=%lld "
                "eps=%g theta=%g\n",
                (long long)D.hidden, (long long)D.heads, (long long)D.kv_heads, (long long)D.head_dim,
                (long long)D.inter, (long long)D.layers, (long long)D.vocab, D.eps, D.rope_theta);

    // Deterministic synthetic token ids in [0, vocab): a fixed stride so the reference uses the same.
    std::vector<int32_t> ids(seq);
    for (int i = 0; i < seq; ++i) ids[i] = (int32_t)((137LL * i + 41) % D.vocab);
    std::vector<int32_t> ids_host = ids;

    strix::DeviceBuffer<int32_t> ids_dev(ids.size(), "smoke_txt ids");
    ids_dev.upload(ids);

    hipStream_t stream;
    STRIX_HIP_CHECK(hipStreamCreate(&stream));

    auto run = [&](std::vector<uint16_t> &out) {
        strix::QwenImageTxtScratchBuffers sb;
        sb.ensure(txt, seq);
        strix::DeviceBuffer<uint16_t> out_dev((size_t)seq * D.hidden, "smoke_txt out");
        txt.forward(ids_dev.get(), seq, out_dev.get(), sb.scratch(), stream);
        STRIX_HIP_CHECK(hipStreamSynchronize(stream));
        out = out_dev.to_host();
    };

    std::vector<uint16_t> out_a, out_b;
    const auto t0 = std::chrono::steady_clock::now();
    run(out_a);
    const auto t1 = std::chrono::steady_clock::now();
    run(out_b);
    STRIX_HIP_CHECK(hipStreamSynchronize(stream));
    const double secs = std::chrono::duration<double>(t1 - t0).count();

    if (dump) {
        dump_bin(std::string(dump) + "_ids.bin", ids_host.data(), ids_host.size() * sizeof(int32_t));
        dump_bin(std::string(dump) + "_out.bin", out_a.data(), out_a.size() * sizeof(uint16_t));
        std::printf("dumped ids (%zu) + out (%zu bf16) with prefix %s\n", ids_host.size(), out_a.size(), dump);
    }

    const long bad = count_nonfinite(out_a);
    const bool identical = out_a == out_b;
    std::printf("forward: %.3f s\n", secs);
    std::printf("nonfinite outputs: %ld / %zu\n", bad, out_a.size());
    std::printf("determinism (fresh scratch, same ids): %s\n", identical ? "BIT-IDENTICAL" : "MISMATCH");
    for (const auto &kv : strix::GpuMemoryTally::snapshot())
        std::printf("  mem: %-24s %6.2f GB\n", kv.first.c_str(), kv.second / 1e9);

    bool ok = bad == 0 && identical;
    std::printf("smoke_txt: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
