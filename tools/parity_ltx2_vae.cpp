// LTX-2.5 video-VAE decode parity: run tools/gold_ltx2_vae.py's dumped latents through
// runtime/ltx2_vae's decoder and compare the decoded video against the golden's fp32 dump.
//
// Usage: parity_ltx2_vae <ltx2_vae.faf> <vae_gold_dir> [out_dir]
//   vae_gold_dir: ltx2_vae_gold/ (vae_in.bin [1,128,Tp,Hp,Wp], vae_out.bin [1,3,T,4H,4W], meta.json)
//   out_dir:      where the engine writes its decoded video (vae_eng.bin, channels-last fp32)
//
// The golden dumps fp32 channels-first; the engine is BF16 channels-last. The engine's bf16 output
// is cast back to fp32 and compared (l2_rel + cos; house gate l2_rel < 1e-2, cos > 0.999).

#include "runtime/ltx2_vae.hpp"

#include <common/bf16.hpp>
#include <common/check.hpp>
#include <common/hip_check.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

std::vector<float> read_fp32(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    STRIX_CHECK(f.good(), "cannot open ", path);
    std::vector<char> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    STRIX_CHECK(buf.size() % 4 == 0, path, ": size ", buf.size(), " not a multiple of 4");
    std::vector<float> v(buf.size() / 4);
    std::memcpy(v.data(), buf.data(), v.size() * 4);
    return v;
}

// channels-first [C, T, H, W] (single batch) -> channels-last [T, H, W, C]
std::vector<float> cf_to_cl(const std::vector<float> &x, int64_t C, int64_t T, int64_t H, int64_t W) {
    STRIX_CHECK((int64_t)x.size() == C * T * H * W, "cf_to_cl size mismatch");
    std::vector<float> out((int64_t)x.size());
    for (int64_t t = 0; t < T; ++t)
        for (int64_t h = 0; h < H; ++h)
            for (int64_t w = 0; w < W; ++w)
                for (int64_t c = 0; c < C; ++c)
                    out[((t * H + h) * W + w) * C + c] = x[((c * T + t) * H + h) * W + w];
    return out;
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
    if (argc < 3) {
        std::fprintf(stderr, "usage: parity_ltx2_vae <ltx2_vae.faf> <vae_gold_dir> [out_dir]\n");
        return 2;
    }
    const std::string faf = argv[1], gold = argv[2];
    const std::string out_dir = argc > 3 ? argv[3] : gold + "_eng";
    std::filesystem::create_directories(out_dir);

    // ---- golden inputs / outputs
    const std::vector<float> gin = read_fp32(gold + "/vae_in.bin");    // [1,128,Tp,Hp,Wp]
    const std::vector<float> gout = read_fp32(gold + "/vae_out.bin");  // [1,3,T,Ho,Wo]
    // recover shapes from meta.json
    std::ifstream mf(gold + "/meta.json");
    STRIX_CHECK(mf.good(), "cannot open ", gold, "/meta.json");
    std::string mj((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
    auto jnum = [&](const std::string &key) -> int64_t {
        auto p = mj.find("\"" + key + "\"");
        STRIX_CHECK(p != std::string::npos, "meta.json missing ", key);
        p = mj.find(':', p);
        return std::atoll(mj.c_str() + p + 1);
    };
    const int64_t Hp = jnum("height") / 32, Wp = jnum("width") / 32;
    const int64_t Tp = (jnum("num_frames") - 1) / 8 + 1;
    const int64_t T = (Tp - 1) * 8 + 1, Ho = Hp * 32, Wo = Wp * 32;
    STRIX_CHECK((int64_t)gin.size() == 128 * Tp * Hp * Wp, "vae_in size ", gin.size());
    STRIX_CHECK((int64_t)gout.size() == 3 * T * Ho * Wo, "vae_out size ", gout.size());
    std::printf("meta: Tp=%lld Hp=%lld Wp=%lld -> T=%lld Ho=%lld Wo=%lld\n", (long long)Tp, (long long)Hp,
                (long long)Wp, (long long)T, (long long)Ho, (long long)Wo);

    // ---- engine input: channels-last packed [Tp*Hp*Wp, 128], bf16
    const std::vector<float> gin_cl = cf_to_cl(gin, 128, Tp, Hp, Wp);
    std::vector<uint16_t> dev_in(gin_cl.size());
    for (size_t i = 0; i < gin_cl.size(); ++i) dev_in[i] = strix::f32_to_bf16_bits(gin_cl[i]);

    hipStream_t stream;
    STRIX_HIP_CHECK(hipStreamCreate(&stream), "parity: stream");
    void *d_in, *d_out;
    STRIX_HIP_CHECK(hipMalloc(&d_in, dev_in.size() * 2), "alloc in");
    STRIX_HIP_CHECK(hipMalloc(&d_out, (size_t)T * Ho * Wo * 3 * 2), "alloc out");
    STRIX_HIP_CHECK(hipMemcpy(d_in, dev_in.data(), dev_in.size() * 2, hipMemcpyHostToDevice), "up in");

    // ---- run
    strix::Ltx2Vae vae(faf, strix::kernels::Act::BF16);
    auto t0 = std::chrono::steady_clock::now();
    vae.decode(d_in, Tp, Hp, Wp, d_out, stream);
    STRIX_HIP_CHECK(hipStreamSynchronize(stream), "parity: sync");
    auto t1 = std::chrono::steady_clock::now();
    std::printf("decode: %.2f s (scratch %.1f MB)\n",
                std::chrono::duration<double>(t1 - t0).count(), vae.last_scratch_bytes() / 1e6);

    // ---- download + compare
    std::vector<uint16_t> host_out((size_t)T * Ho * Wo * 3);
    STRIX_HIP_CHECK(hipMemcpy(host_out.data(), d_out, host_out.size() * 2, hipMemcpyDeviceToHost), "down out");
    std::vector<float> eng_cl(host_out.size());
    for (size_t i = 0; i < host_out.size(); ++i) {
        uint32_t u = (uint32_t)host_out[i] << 16;
        std::memcpy(&eng_cl[i], &u, 4);
    }
    // golden channels-first -> channels-last for the comparison
    const std::vector<float> gout_cl = cf_to_cl(gout, 3, T, Ho, Wo);
    const Cmp c = compare(eng_cl, gout_cl);
    std::printf("video decode          l2_rel=%.6f cos=%.6f %s\n", c.l2_rel, c.cos,
                (c.l2_rel < 1e-2 && c.cos > 0.999) ? "PASS" : "FAIL");

    // dump the engine output (channels-last fp32) for image tooling
    {
        std::ofstream o(out_dir + "/vae_eng.bin", std::ios::binary);
        o.write((const char *)eng_cl.data(), (std::streamsize)(eng_cl.size() * 4));
    }
    std::printf("wrote %s/vae_eng.bin (channels-last [T,Ho,Wo,3])\n", out_dir.c_str());

    hipFree(d_in);
    hipFree(d_out);
    hipStreamDestroy(stream);
    return (c.l2_rel < 1e-2 && c.cos > 0.999) ? 0 : 1;
}
