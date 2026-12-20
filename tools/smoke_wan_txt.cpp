// Smoke test for the Wan2.2-TI2V-5B UMT5 text encoder (runtime/wan_txt.cpp): load a wan_txt.faf, run
// one encode on the numpy golden's tokenized prompt (ref_wan_umt5.py golden writes token_ids.i64 /
// attention_mask.i64 / text_umt5.f32), and check the Phase 1 properties at kernel level - finite
// outputs, a sane range, and bit-identical determinism across two runs. Optionally dumps the embedding
// (channels-last [seq, 4096] fp32) for a golden comparison.
//
// Usage: smoke_wan_txt <txt.faf> <golden_dir> [out.f32]
//   golden_dir must contain token_ids.i64 ([seq] int64) and attention_mask.i64 ([seq] int64, 1/0).

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "runtime/wan_txt.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static std::vector<int32_t> read_i64_as_i32(const std::string &path) {
    std::FILE *f = std::fopen(path.c_str(), "rb");
    STRIX_CHECK(f != nullptr, "smoke_wan_txt: cannot open ", path.c_str());
    std::vector<int64_t> v;
    int64_t x;
    while (std::fread(&x, 8, 1, f) == 1) v.push_back(x);
    std::fclose(f);
    STRIX_CHECK(!v.empty(), "smoke_wan_txt: empty ", path.c_str());
    std::vector<int32_t> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = (int32_t)v[i];
    return out;
}

static std::vector<float> read_f32(const std::string &path) {
    std::FILE *f = std::fopen(path.c_str(), "rb");
    STRIX_CHECK(f != nullptr, "smoke_wan_txt: cannot open ", path.c_str());
    std::vector<float> v;
    float x;
    while (std::fread(&x, 4, 1, f) == 1) v.push_back(x);
    std::fclose(f);
    return v;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: smoke_wan_txt <txt.faf> <golden_dir> [out.f32]\n");
        return 2;
    }
    const std::string path = argv[1], gdir = argv[2];
    const char *out_file = argc > 3 ? argv[3] : nullptr;

    const std::vector<int32_t> token_ids = read_i64_as_i32(gdir + "/token_ids.i64");
    const std::vector<int32_t> attention_mask = read_i64_as_i32(gdir + "/attention_mask.i64");
    const int64_t seq = (int64_t)token_ids.size();
    STRIX_CHECK((int64_t)attention_mask.size() == seq, "smoke_wan_txt: mask/ids length mismatch");

    hipDeviceProp_t prop;
    STRIX_HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("device: %s  seq=%lld\n", prop.name, (long long)seq);

    strix::WanTxt txt(path, strix::kernels::Act::BF16);
    const auto &D = txt.dims();
    std::printf("txt: d_model=%lld d_ff=%lld heads=%lld d_kv=%lld layers=%lld vocab=%lld buckets=%lld\n",
                (long long)D.d_model, (long long)D.d_ff, (long long)D.heads, (long long)D.d_kv, (long long)D.layers,
                (long long)D.vocab, (long long)D.num_buckets);

    hipStream_t stream;
    STRIX_HIP_CHECK(hipStreamCreate(&stream));

    std::vector<float> out_a, out_b;
    for (int run = 0; run < 2; ++run) {
        strix::DeviceBuffer<uint16_t> o_dev((size_t)seq * D.d_model, "smoke_txt out");
        txt.encode(token_ids.data(), attention_mask.data(), seq, o_dev.get(), stream);
        STRIX_HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<uint16_t> bits = o_dev.to_host();
        std::vector<float> f((size_t)bits.size());
        for (size_t i = 0; i < bits.size(); ++i) {
            uint32_t u = (uint32_t)bits[i] << 16;
            std::memcpy(&f[i], &u, 4);
        }
        if (run == 0)
            out_a = std::move(f);
        else
            out_b = std::move(f);
    }
    STRIX_HIP_CHECK(hipStreamDestroy(stream));

    // Properties.
    size_t nonfinite = 0;
    float mn = 1e30f, mx = -1e30f;
    for (float x : out_a) {
        if (!std::isfinite(x)) ++nonfinite;
        if (x < mn) mn = x;
        if (x > mx) mx = x;
    }
    std::printf("encode: %zu elems  nonfinite=%zu  range [%.4f, %.4f]\n", out_a.size(), nonfinite, mn, mx);
    STRIX_CHECK(nonfinite == 0, "smoke_wan_txt: nonfinite outputs");

    // Determinism: two runs must be bit-identical.
    bool identical = out_a.size() == out_b.size();
    if (identical)
        for (size_t i = 0; i < out_a.size(); ++i)
            if (out_a[i] != out_b[i]) {
                identical = false;
                break;
            }
    std::printf("determinism: %s\n", identical ? "bit-identical" : "MISMATCH");
    STRIX_CHECK(identical, "smoke_wan_txt: non-deterministic");

    // Optional golden comparison.
    const std::string golden = gdir + "/text_umt5.f32";
    if (std::FILE *g = std::fopen(golden.c_str(), "rb")) {
        std::fclose(g);
        const std::vector<float> ref = read_f32(golden);
        if (ref.size() == out_a.size()) {
            double num = 0, den = 0, dot = 0, na = 0, nb = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                double d = (double)ref[i] - out_a[i];
                num += d * d;
                den += (double)ref[i] * ref[i];
                dot += (double)ref[i] * out_a[i];
                na += (double)ref[i] * ref[i];
                nb += (double)out_a[i] * out_a[i];
            }
            double rel = std::sqrt(num) / std::sqrt(std::max(den, 1e-24));
            double cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-24);
            std::printf("vs golden: rel_L2=%.6f  cosine=%.8f\n", rel, cos);
        } else {
            std::printf("vs golden: size mismatch (ref=%zu engine=%zu)\n", ref.size(), out_a.size());
        }
    }

    if (out_file) {
        std::FILE *f = std::fopen(out_file, "wb");
        STRIX_CHECK(f != nullptr, "smoke_wan_txt: cannot open ", out_file);
        std::fwrite(out_a.data(), 4, out_a.size(), f);
        std::fclose(f);
        std::printf("dumped %s (%zu)\n", out_file, out_a.size());
    }

    std::printf("smoke_wan_txt: PASS\n");
    return 0;
}
