// LTX-2.5 connector parity: replay tools/gold_ltx2_txt.py's golden TE dump (prompt_embeds +
// prompt_mask) through runtime/ltx2_conn and compare the video_tokens / audio_tokens against the
// golden. This is the Phase-1 gate for the TE/connector port (see .notes/ltx2_txt_conn_plan.md).
//
// Usage: parity_ltx2_conn <ltx2_conn.faf> <gold_dir>
//   gold_dir: ltx2_txt_gold/ (prompt_embeds.bin, prompt_mask.bin, video_tokens.bin, audio_tokens.bin,
//             audio_mask.bin, meta.json)
//
// The golden dumps fp32 (the bf16 values are exactly representable); the engine is BF16. The
// comparison casts the engine's bf16 back to fp32 and reports l2_rel + cos per tensor (house gate:
// l2_rel < 1e-2, cos > 0.999). The connector's returned binary mask is all-ones on the register
// path, so audio_mask is not compared (it is trivially matched).

#include "runtime/ltx2_conn.hpp"
#include "serve/json.hpp"

#include <common/bf16.hpp>
#include <common/check.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace json = strix::json;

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

std::vector<int32_t> read_i32(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    STRIX_CHECK(f.good(), "cannot open ", path);
    std::vector<char> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    STRIX_CHECK(buf.size() % 4 == 0, path, ": size ", buf.size(), " not a multiple of 4");
    std::vector<int32_t> v(buf.size() / 4);
    std::memcpy(v.data(), buf.data(), v.size() * 4);
    return v;
}

std::vector<float> bf16_round_f32(const std::vector<float> &in) {
    std::vector<float> out(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        uint32_t u = (uint32_t)strix::f32_to_bf16_bits(in[i]) << 16;
        std::memcpy(&out[i], &u, 4);
    }
    return out;
}

std::vector<float> bf16_bits_to_f32(const std::vector<uint16_t> &in) {
    std::vector<float> out(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        uint32_t u = (uint32_t)in[i] << 16;
        std::memcpy(&out[i], &u, 4);
    }
    return out;
}

bool cmp(const std::string &tag, const std::vector<float> &eng, const std::vector<float> &gold) {
    STRIX_CHECK(eng.size() == gold.size(), tag, ": size mismatch eng=", eng.size(), " gold=", gold.size());
    double se = 0, sg2 = 0, dot = 0, ne = 0;
    for (size_t i = 0; i < eng.size(); ++i) {
        const double d = (double)eng[i] - (double)gold[i];
        se += d * d;
        sg2 += (double)gold[i] * (double)gold[i];
        dot += (double)eng[i] * (double)gold[i];
        ne += (double)eng[i] * (double)eng[i];
    }
    const double l2_rel = std::sqrt(se / std::max(sg2, 1e-30));
    const double cos = dot / std::sqrt(std::max(ne * sg2, 1e-30));
    const bool pass = l2_rel < 1e-2 && cos > 0.999;
    std::printf("%-28s l2_rel=%.6f cos=%.6f %s\n", tag.c_str(), l2_rel, cos, pass ? "PASS" : "FAIL");
    return pass;
}

const json::Value &jget(const json::Value &s, const std::string &key) {
    for (const auto &kv : s.as_object(""))
        if (kv.first == key) return kv.second;
    STRIX_FAIL("meta has no key '", key, "'");
}

}  // namespace

int main(int argc, char **argv) {
    STRIX_CHECK(argc >= 3, "usage: parity_ltx2_conn <ltx2_conn.faf> <gold_dir>");
    const std::string faf = argv[1], gold_dir = argv[2];

    // ---- golden meta (seq + shapes)
    std::ifstream mf(gold_dir + "/meta.json");
    STRIX_CHECK(mf.good(), "cannot open ", gold_dir, "/meta.json");
    std::stringstream ms;
    ms << mf.rdbuf();
    const json::Value meta = json::Value::parse(ms.str());
    const auto &pe_shape = jget(meta, "prompt_embeds").as_array("");
    STRIX_CHECK(pe_shape.size() == 3 && pe_shape[0].as_int("") == 1, "prompt_embeds shape ", pe_shape.size());
    const int64_t seq = pe_shape[1].as_int("");
    const int64_t packed = pe_shape[2].as_int("");
    std::printf("golden: seq=%lld packed=%lld\n", (long long)seq, (long long)packed);

    // ---- golden tensors
    const std::vector<float> pe = read_fp32(gold_dir + "/prompt_embeds.bin");  // [1, seq, packed]
    STRIX_CHECK((int64_t)pe.size() == seq * packed, "prompt_embeds size ", pe.size(), " != ", seq * packed);
    const std::vector<int32_t> pm = read_i32(gold_dir + "/prompt_mask.bin");  // [1, seq]
    STRIX_CHECK((int64_t)pm.size() == seq, "prompt_mask size ", pm.size(), " != ", seq);
    const std::vector<float> gt_vt = read_fp32(gold_dir + "/video_tokens.bin");  // [1, seq, 4096]
    const std::vector<float> gt_at = read_fp32(gold_dir + "/audio_tokens.bin");  // [1, seq, 2048]
    const int64_t n_valid = std::count_if(pm.begin(), pm.end(), [](int32_t x) { return x != 0; });
    std::printf("prompt_mask: %lld/%lld valid\n", (long long)n_valid, (long long)seq);

    // host mask (float) for the engine
    std::vector<float> mask((size_t)seq);
    for (int64_t s = 0; s < seq; ++s) mask[(size_t)s] = (float)pm[(size_t)s];

    // ---- engine forward (pe bf16-rounded; the golden's bf16 values round-trip exactly)
    const std::vector<float> eng_pe = bf16_round_f32(pe);
    std::vector<uint16_t> dev_pe(eng_pe.size());
    for (size_t i = 0; i < eng_pe.size(); ++i) dev_pe[i] = strix::f32_to_bf16_bits(eng_pe[i]);

    hipStream_t stream;
    STRIX_HIP_CHECK(hipStreamCreate(&stream), "parity: stream");
    void *d_pe, *d_vt, *d_at;
    STRIX_HIP_CHECK(hipMalloc(&d_pe, dev_pe.size() * 2), "alloc pe");
    STRIX_HIP_CHECK(hipMalloc(&d_vt, (size_t)seq * 4096 * 2), "alloc vt");
    STRIX_HIP_CHECK(hipMalloc(&d_at, (size_t)seq * 2048 * 2), "alloc at");
    STRIX_HIP_CHECK(hipMemcpy(d_pe, dev_pe.data(), dev_pe.size() * 2, hipMemcpyHostToDevice), "up pe");

    strix::Ltx2Conn conn(faf);
    std::printf("loaded %s: vdim=%lld adim=%lld layers=%lld registers=%lld\n", faf.c_str(),
                (long long)conn.dims().vdim, (long long)conn.dims().adim, (long long)conn.dims().layers,
                (long long)conn.dims().registers);
    strix::Ltx2ConnInput in;
    in.pe = d_pe;
    in.mask = mask.data();
    in.seq = seq;
    in.vt_out = d_vt;
    in.at_out = d_at;
    in.stream = stream;
    const auto t0 = std::chrono::steady_clock::now();
    conn.forward(in);
    STRIX_HIP_CHECK(hipStreamSynchronize(stream), "parity: sync");
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("forward: %.3f s\n", secs);

    // ---- read back + compare
    std::vector<uint16_t> out_vt((size_t)seq * 4096), out_at((size_t)seq * 2048);
    STRIX_HIP_CHECK(hipMemcpy(out_vt.data(), d_vt, out_vt.size() * 2, hipMemcpyDeviceToHost), "down vt");
    STRIX_HIP_CHECK(hipMemcpy(out_at.data(), d_at, out_at.size() * 2, hipMemcpyDeviceToHost), "down at");
    const std::vector<float> eng_vt = bf16_bits_to_f32(out_vt), eng_at = bf16_bits_to_f32(out_at);

    int fails = 0;
    if (!cmp("video_tokens", eng_vt, gt_vt)) ++fails;
    if (!cmp("audio_tokens", eng_at, gt_at)) ++fails;
    std::printf("done (%d errors)\n", fails);
    return fails ? 1 : 0;
}
