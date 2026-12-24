// Smoke / parity-dump tool for the FLUX.2 text encoder: prompt string -> the pipeline's chat
// template -> tokenizer ids -> Flux2Txt forward -> [n, 3*4096] conditioning embedding. Runs the
// forward twice over a fresh scratch pair (bit-identity check) and dumps the ids (int32 LE) + the
// embedding (bf16 LE) for the transformers golden comparison (tools/ref_flux2_txt.py on the parity
// host). Also prints the templated prompt + token count so the HF AutoTokenizer ids can be checked
// token-for-token.
// Usage: smoke_flux2_txt <flux2_txt.faf> <tokenizer.json> "<prompt>" [dump_prefix]

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/flux2_txt.hpp"
#include "serve/tokenizer.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

void dump_bin(const std::string &path, const void *data, size_t bytes) {
    FILE *f = std::fopen(path.c_str(), "wb");
    STRIX_CHECK(f != nullptr, "smoke_flux2_txt: cannot open", path.c_str());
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
    if (argc < 4) {
        std::fprintf(stderr, "usage: smoke_flux2_txt <flux2_txt.faf> <tokenizer.json> \"<prompt>\" [dump_prefix]\n");
        return 2;
    }
    const std::string faf_path = argv[1], tok_path = argv[2], prompt = argv[3];
    const char *dump = argc > 4 ? argv[4] : nullptr;

    hipDeviceProp_t prop {};
    STRIX_HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("device: %s\n", prop.name);

    strix::Flux2Txt txt(faf_path, strix::kernels::Act::BF16);
    const auto &D = txt.dims();
    std::printf("flux2_txt: hidden=%lld heads=%lld kv_heads=%lld head_dim=%lld inter=%lld layers=%lld vocab=%lld "
                "eps=%g theta=%g | taps: hs[%lld,%lld,%lld] <- layers[%lld,%lld,%lld] | out [n,%lld]\n",
                (long long)D.hidden, (long long)D.heads, (long long)D.kv_heads, (long long)D.head_dim,
                (long long)D.inter, (long long)D.layers, (long long)D.vocab, D.eps, D.rope_theta,
                (long long)strix::kFlux2TxtTapIndices[0], (long long)strix::kFlux2TxtTapIndices[1],
                (long long)strix::kFlux2TxtTapIndices[2], (long long)strix::kFlux2TxtTapLayers[0],
                (long long)strix::kFlux2TxtTapLayers[1], (long long)strix::kFlux2TxtTapLayers[2],
                (long long)(3 * D.hidden));

    // The pipeline's formatting: chat template (user role, thinking disabled) -> ids -> 512 cap.
    const std::string templated = strix::flux2_txt_chat_template(prompt);
    std::printf("template: \"%s\"\n", templated.c_str());
    strix::Tokenizer tok(tok_path);
    std::vector<int32_t> ids = tok.encode(templated);
    const int64_t n_full = (int64_t)ids.size();
    if (n_full > strix::kFlux2TxtMaxSeq) {  // the pipeline truncates (keeps the first 512 tokens)
        ids.resize((size_t)strix::kFlux2TxtMaxSeq);
        std::printf("truncated: %lld -> %lld tokens (pipeline max_sequence_length)\n", (long long)n_full,
                    (long long)strix::kFlux2TxtMaxSeq);
    }
    const int64_t n = (int64_t)ids.size();
    std::printf("tokens: %lld (full template %lld)%s\n", (long long)n, (long long)n_full,
                n_full > strix::kFlux2TxtMaxSeq ? " [TRUNCATED]" : "");

    strix::DeviceBuffer<int32_t> ids_dev(ids.size(), "smoke_flux2_txt ids");
    ids_dev.upload(ids);

    hipStream_t stream;
    STRIX_HIP_CHECK(hipStreamCreate(&stream));

    auto run = [&](std::vector<uint16_t> &out) {
        strix::Flux2TxtScratchBuffers sb;
        sb.ensure(txt, n);
        strix::DeviceBuffer<uint16_t> out_dev((size_t)n * 3 * D.hidden, "smoke_flux2_txt out");
        txt.forward(ids_dev.get(), n, out_dev.get(), sb.scratch(), stream);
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
        dump_bin(std::string(dump) + "_ids.bin", ids.data(), ids.size() * sizeof(int32_t));
        dump_bin(std::string(dump) + "_out.bin", out_a.data(), out_a.size() * sizeof(uint16_t));
        std::printf("dumped ids (%zu int32) + out (%zu bf16, [%lld, %lld]) with prefix %s\n", ids.size(),
                    out_a.size(), (long long)n, (long long)(3 * D.hidden), dump);
    }

    const long bad = count_nonfinite(out_a);
    const bool identical = out_a == out_b;
    std::printf("forward: %.3f s\n", secs);
    std::printf("nonfinite outputs: %ld / %zu\n", bad, out_a.size());
    std::printf("determinism (fresh scratch, same ids): %s\n", identical ? "BIT-IDENTICAL" : "MISMATCH");
    for (const auto &kv : strix::GpuMemoryTally::snapshot())
        std::printf("  mem: %-28s %6.2f GB\n", kv.first.c_str(), kv.second / 1e9);

    bool ok = bad == 0 && identical && out_a.size() == (size_t)n * 3 * D.hidden;
    std::printf("smoke_flux2_txt: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
