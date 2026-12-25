// LTX-2.5 vocoder parity: run tools/gold_ltx2_audio.py's dumped mel spectrogram through
// runtime/ltx2_voc's LTX2VocoderWithBWE forward and compare the 48 kHz waveform against the golden's
// fp32 dump.
//
// Usage: parity_ltx2_voc <ltx2_voc.faf> <audio_gold_dir> [out_dir]
//   audio_gold_dir: ltx2_audio_gold/ (mel_out.bin [1,2,Tm,64], wav_out.bin [1,2,3*Tm*160], meta.json)
//   out_dir:        where the engine writes its wav (wav_eng.bin, channels-last fp32)
//
// The golden dumps fp32 channels-first; the engine is BF16 channels-last. The engine's bf16 output is
// cast back to fp32, transposed to channels-first, and compared (l2_rel + cos; house gate
// l2_rel < 1e-2, cos > 0.999).

#include "runtime/ltx2_voc.hpp"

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

// channels-first [1, C, H, W] (single batch) -> channels-last [H, W, C]
std::vector<float> cf_to_cl(const std::vector<float> &x, int64_t C, int64_t H, int64_t W) {
    STRIX_CHECK((int64_t)x.size() == C * H * W, "cf_to_cl size mismatch");
    std::vector<float> out((int64_t)x.size());
    for (int64_t h = 0; h < H; ++h)
        for (int64_t w = 0; w < W; ++w)
            for (int64_t c = 0; c < C; ++c)
                out[(h * W + w) * C + c] = x[(c * H + h) * W + w];
    return out;
}

// channels-last [L, C] -> channels-first [C, L]
std::vector<float> cl_to_cf(const std::vector<float> &x, int64_t C, int64_t L) {
    STRIX_CHECK((int64_t)x.size() == C * L, "cl_to_cf size mismatch");
    std::vector<float> out((int64_t)x.size());
    for (int64_t n = 0; n < L; ++n)
        for (int64_t c = 0; c < C; ++c)
            out[c * L + n] = x[n * C + c];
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
        std::fprintf(stderr, "usage: parity_ltx2_voc <ltx2_voc.faf> <audio_gold_dir> [out_dir]\n");
        return 2;
    }
    const std::string faf = argv[1], gold = argv[2];
    const std::string out_dir = argc > 3 ? argv[3] : gold + "_eng";
    std::filesystem::create_directories(out_dir);

    // ---- golden inputs / outputs
    const std::vector<float> gmel = read_fp32(gold + "/mel_out.bin");   // [1,2,Tm,64]
    const std::vector<float> gwav = read_fp32(gold + "/wav_out.bin");   // [1,2,3*Tm*160]
    std::ifstream mf(gold + "/meta.json");
    STRIX_CHECK(mf.good(), "cannot open ", gold, "/meta.json");
    std::string mj((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
    auto jnum = [&](const std::string &key) -> int64_t {
        auto p = mj.find("\"" + key + "\"");
        STRIX_CHECK(p != std::string::npos, "meta.json missing ", key);
        p = mj.find(':', p);
        return std::atoll(mj.c_str() + p + 1);
    };
    const int64_t Ta = jnum("audio_num_frames");
    const int64_t mel_bins = 64;
    const int64_t Tm = 4 * Ta - 3;
    const int64_t N = Tm * 160;
    const int64_t N48 = N * 3;
    STRIX_CHECK((int64_t)gmel.size() == 2 * Tm * mel_bins, "mel_out size ", gmel.size());
    STRIX_CHECK((int64_t)gwav.size() == 2 * N48, "wav_out size ", gwav.size());
    std::printf("meta: Ta=%lld -> Tm=%lld N=%lld N48=%lld\n", (long long)Ta, (long long)Tm, (long long)N,
                (long long)N48);

    // ---- engine input: channels-last [Tm, 64, 2], bf16
    const std::vector<float> gmel_cl = cf_to_cl(gmel, 2, Tm, mel_bins);
    std::vector<uint16_t> dev_in(gmel_cl.size());
    for (size_t i = 0; i < gmel_cl.size(); ++i) dev_in[i] = strix::f32_to_bf16_bits(gmel_cl[i]);

    hipStream_t stream;
    STRIX_HIP_CHECK(hipStreamCreate(&stream), "parity: stream");
    void *d_in, *d_out;
    STRIX_HIP_CHECK(hipMalloc(&d_in, dev_in.size() * 2), "alloc in");
    STRIX_HIP_CHECK(hipMalloc(&d_out, (size_t)N48 * 2 * 2), "alloc out");
    STRIX_HIP_CHECK(hipMemcpy(d_in, dev_in.data(), dev_in.size() * 2, hipMemcpyHostToDevice), "up in");

    // ---- run
    strix::Ltx2Voc voc(faf, strix::kernels::Act::BF16);
    auto t0 = std::chrono::steady_clock::now();
    voc.forward(d_in, Tm, d_out, stream);
    STRIX_HIP_CHECK(hipStreamSynchronize(stream), "parity: sync");
    auto t1 = std::chrono::steady_clock::now();
    std::printf("vocoder: %.3f s (scratch %.1f MB)\n", std::chrono::duration<double>(t1 - t0).count(),
                voc.last_scratch_bytes() / 1e6);

    // ---- download + compare (engine [N48, 2] channels-last -> golden [1, 2, N48] channels-first)
    std::vector<uint16_t> host_out((size_t)N48 * 2);
    STRIX_HIP_CHECK(hipMemcpy(host_out.data(), d_out, host_out.size() * 2, hipMemcpyDeviceToHost), "down out");
    std::vector<float> eng_cl(host_out.size());
    for (size_t i = 0; i < host_out.size(); ++i) {
        uint32_t u = (uint32_t)host_out[i] << 16;
        std::memcpy(&eng_cl[i], &u, 4);
    }
    const std::vector<float> eng_cf = cl_to_cf(eng_cl, 2, N48);
    // ---- diagnostics: NaN count + amplitude stats of the engine output ----
    {
        int64_t nan_ct = 0, inf_ct = 0;
        float mn = 1e30f, mx = -1e30f, absum = 0;
        for (float v : eng_cl) {
            if (std::isnan(v))
                ++nan_ct;
            else if (std::isinf(v))
                ++inf_ct;
            else {
                mn = std::min(mn, v);
                mx = std::max(mx, v);
                absum += std::fabs(v);
            }
        }
        std::printf("eng stats: nan=%lld inf=%lld min=%.4f max=%.4f mean|.|=%.6f\n", (long long)nan_ct,
                    (long long)inf_ct, mn, mx, absum / (float)eng_cl.size());
    }
    const Cmp c = compare(eng_cf, gwav);
    std::printf("vocoder wav           l2_rel=%.6f cos=%.6f %s\n", c.l2_rel, c.cos,
                (c.l2_rel < 1e-2 && c.cos > 0.999) ? "PASS" : "FAIL");

    {
        std::ofstream o(out_dir + "/wav_eng.bin", std::ios::binary);
        o.write((const char *)eng_cl.data(), (std::streamsize)(eng_cl.size() * 4));
    }
    std::printf("wrote %s/wav_eng.bin (channels-last [N48,2])\n", out_dir.c_str());

    hipFree(d_in);
    hipFree(d_out);
    hipStreamDestroy(stream);
    return (c.l2_rel < 1e-2 && c.cos > 0.999) ? 0 : 1;
}
