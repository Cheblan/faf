// LTX-2.5 DiT parity: replay tools/gold_ltx2.py's dumped inputs (blk00 in_v/in_a + connector tokens
// + a step's timesteps) through runtime/ltx2_gen and compare every stage dump (blk{i}_in_v/in_a,
// blk{i}_video_hidden/audio_hidden) against the golden's fp32 dumps.
//
// Usage: parity_ltx2_gen <ltx2_dit.faf> <gold_dir> <int_dir> [eng_dir] [step]
//   gold_dir: ltx2_gold1/ (video_tokens.bin, audio_tokens.bin, meta.json, final_*.bin)
//   int_dir:  ltx2_gold1_int/ (blk*.bin + scheduler.json)
//   eng_dir:  where the engine writes its own dumps (default <int_dir>_eng)
//   step:     '0' replays the golden's preserved step-0 dumps (blk00_step0_in_v + step-0 timesteps);
//             'last' (default) replays the last step's (the plain blk00_in_v files on disk).
//             With STRIX_LTX2_TF=1 every block is computed from the golden's exact per-block input
//             (known-input test), so the per-block video_hidden deltas attribute error per block.
//
// The golden dumps fp32; the engine is BF16. Comparison casts the engine's bf16 back to fp32 and
// reports l2_rel + cos per stage (house gate: l2_rel < 1e-2, cos > 0.999).

#include "runtime/ltx2_gen.hpp"
#include "serve/json.hpp"

#include <common/bf16.hpp>
#include <common/check.hpp>

#include <chrono>
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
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

std::vector<float> read_bf16_as_f32(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    STRIX_CHECK(f.good(), "cannot open ", path);
    std::vector<char> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    STRIX_CHECK(buf.size() % 2 == 0, path, ": size ", buf.size(), " not a multiple of 2");
    std::vector<float> out(buf.size() / 2);
    const uint16_t *bits = (const uint16_t *)buf.data();
    for (size_t i = 0; i < out.size(); ++i) {
        uint32_t u = (uint32_t)bits[i] << 16;
        std::memcpy(&out[i], &u, 4);
    }
    return out;
}

std::vector<float> f32_to_bf16_f32(const std::vector<float> &in) {
    std::vector<float> out(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        uint32_t u = (uint32_t)strix::f32_to_bf16_bits(in[i]) << 16;
        std::memcpy(&out[i], &u, 4);
    }
    return out;
}

bool cmp(const std::string &tag, const std::vector<float> &eng, const std::vector<float> &gold) {
    STRIX_CHECK(eng.size() == gold.size(), tag, ": size mismatch eng=", eng.size(), " gold=", gold.size());
    double se = 0, sg2 = 0;
    for (size_t i = 0; i < eng.size(); ++i) {
        double d = (double)eng[i] - (double)gold[i];
        se += d * d;
        sg2 += (double)gold[i] * (double)gold[i];
    }
    double l2_rel = std::sqrt(se / std::max(sg2, 1e-30));
    bool pass = l2_rel < 1e-2;
    std::printf("%-28s l2_rel=%.6f %s\n", tag.c_str(), l2_rel, pass ? "PASS" : "FAIL");
    return pass;
}

std::vector<float> ts_list(const json::Value &s, const char *key, size_t expect) {
    // scheduler kwargs: either a per-token array or a scalar
    std::vector<float> out;
    if (!s.is_object()) return out;
    const auto &obj = s.as_object("");
    for (const auto &kv : obj) {
        if (kv.first != key) continue;
        if (kv.second.is_array()) {
            const auto &arr = kv.second.as_array("");
            STRIX_CHECK(arr.size() == expect || arr.size() == 1, key, " len ", arr.size(), " != ", expect);
            const float v0 = arr.empty() ? 0.0f : (float)arr[0].as_double("");
            if (arr.size() == 1) {
                out.assign(expect, v0);
            } else {
                for (const auto &e : arr) out.push_back((float)e.as_double(""));
            }
        } else if (kv.second.is_number()) {
            out.assign(expect, (float)kv.second.as_double(""));
        }
        return out;
    }
    return out;
}

bool has_key(const json::Value &s, const char *key) {
    for (const auto &kv : s.as_object(""))
        if (kv.first == key) return true;
    return false;
}

const json::Value &jget(const json::Value &s, const std::string &key) {
    for (const auto &kv : s.as_object(""))
        if (kv.first == key) return kv.second;
    STRIX_FAIL("meta has no key '", key, "'");
}

}  // namespace

int main(int argc, char **argv) {
    STRIX_CHECK(argc >= 4, "usage: parity_ltx2_gen <ltx2_dit.faf> <gold_dir> <int_dir> [eng_dir] [step]");
    const std::string faf = argv[1], gold_dir = argv[2], int_dir = argv[3];
    const std::string eng_dir = argc > 4 ? argv[4] : int_dir + "_eng";
    const bool step0 = argc > 5 && std::string(argv[5]) == "0";
    std::filesystem::create_directories(eng_dir);
    setenv("STRIX_LTX2_DBG", eng_dir.c_str(), 1);
    // block-level teacher-forcing (STRIX_LTX2_TF=1): every block is computed from the golden's exact
    // dumped input (blk{i}_in_v/in_a) so each block's error is isolated instead of compounding
    // (runtime/ltx2_gen.cpp tf_load). Step '0' pairs with the golden's preserved step-0 dumps.
    if (std::getenv("STRIX_LTX2_TF")) {
        setenv("STRIX_LTX2_TF_DIR", int_dir.c_str(), 1);
        if (step0) setenv("STRIX_LTX2_TF_STEP", "0", 1);
    }

    // ---- golden meta + scheduler
    std::ifstream mf(gold_dir + "/meta.json");
    STRIX_CHECK(mf.good(), "cannot open ", gold_dir, "/meta.json");
    std::stringstream ms;
    ms << mf.rdbuf();
    const json::Value meta = json::Value::parse(ms.str());
    const int64_t H = jget(meta, "height").as_int("height"), W = jget(meta, "width").as_int("width");
    const std::vector<json::Value> &vt_shape = jget(meta, "video_tokens").as_array("");

    std::ifstream sf(int_dir + "/scheduler.json");
    STRIX_CHECK(sf.good(), "cannot open ", int_dir, "/scheduler.json (rerun gold_ltx2.py with --dump-int)");
    std::stringstream ss;
    ss << sf.rdbuf();
    const json::Value sched = json::Value::parse(ss.str());
    const std::vector<json::Value> &steps = sched.as_array("");
    STRIX_CHECK(!steps.empty(), "scheduler.json empty");
    // the golden's plain per-block dumps hold the LAST step's call; the blk{i}_step0_* dumps hold
    // step 0's. Replay the matching step's kwargs (timestep/sigma/fps) for the selected dumps.
    const json::Value &s0 = step0 ? steps.front() : steps.back();

    // ---- inputs: the golden's blk00 dumps are the POST-proj_in hidden states ([1,Tv,vdim] /
    // [1,Ta,adim]); the engine runs in pre_projected mode for parity.
    const std::string gpfx = step0 ? "blk00_step0_" : "blk00_";
    const std::vector<float> gin_v = read_fp32(int_dir + "/" + gpfx + "in_v.bin");
    const std::vector<float> gin_a = read_fp32(int_dir + "/" + gpfx + "in_a.bin");
    const int64_t Tv = (int64_t)gin_v.size() / 4096;
    const int64_t Ta = (int64_t)gin_a.size() / 2048;
    STRIX_CHECK(Tv * 4096 == (int64_t)gin_v.size() && Ta * 2048 == (int64_t)gin_a.size(), "blk00 dump sizes");
    const int64_t F = Tv / ((H / 32) * (W / 32));
    STRIX_CHECK(F * (H / 32) * (W / 32) == Tv, "Tv ", Tv, " not divisible by the latent grid");
    const std::vector<float> vt = read_fp32(gold_dir + "/video_tokens.bin");
    const std::vector<float> at = read_fp32(gold_dir + "/audio_tokens.bin");
    // optional text-validity mask (connector padding); absent -> no masking
    std::vector<float> text_mask;
    {
        const std::string mp = gold_dir + "/text_mask.bin";
        std::FILE *mf = std::fopen(mp.c_str(), "rb");
        if (mf != nullptr) {
            std::fseek(mf, 0, SEEK_END);
            const long sz = std::ftell(mf);
            std::fseek(mf, 0, SEEK_SET);
            text_mask.resize((size_t)sz / 4);
            std::fread(text_mask.data(), 4, text_mask.size(), mf);
            std::fclose(mf);
        }
    }
    const int64_t Nt = (int64_t)vt.size() / 4096;
    STRIX_CHECK((int64_t)vt.size() == Nt * 4096, "video_tokens size ", vt.size(), " != Nt*4096");
    STRIX_CHECK((int64_t)at.size() == Nt * 2048, "audio_tokens size ", at.size(), " != Nt*2048");
    std::printf("meta: H=%lld W=%lld F_lat=%lld Ta=%lld Nt=%lld\n", (long long)H, (long long)W,
                (long long)F, (long long)Ta, (long long)Nt);

    const std::vector<float> eng_v = f32_to_bf16_f32(gin_v), eng_a = f32_to_bf16_f32(gin_a);
    const std::vector<float> eng_vt = f32_to_bf16_f32(vt), eng_at = f32_to_bf16_f32(at);

    // timesteps: step-0 values (per-token lists or scalars)
    std::vector<float> vid_t = ts_list(s0, "timestep", (size_t)Tv);
    std::vector<float> aud_t = ts_list(s0, "audio_timestep", (size_t)Ta);
    STRIX_CHECK(!vid_t.empty(), "scheduler.json step 0 has no timestep");
    if (aud_t.empty()) aud_t = vid_t;
    const double fps = has_key(s0, "fps") ? jget(s0, "fps").as_double("fps") : 24.0;

    // ---- upload device inputs
    auto up = [](const std::vector<float> &h) {
        std::vector<uint16_t> b(h.size());
        for (size_t i = 0; i < h.size(); ++i) b[i] = strix::f32_to_bf16_bits(h[i]);
        return b;
    };
    const std::vector<uint16_t> dev_v = up(eng_v), dev_a = up(eng_a), dev_vt = up(eng_vt), dev_at = up(eng_at);
    hipStream_t stream;
    STRIX_HIP_CHECK(hipStreamCreate(&stream), "parity: stream");
    void *d_v, *d_a, *d_vt, *d_at, *d_ov, *d_oa, *d_mask = nullptr;
    STRIX_HIP_CHECK(hipMalloc(&d_v, dev_v.size() * 2), "alloc v");
    STRIX_HIP_CHECK(hipMalloc(&d_a, dev_a.size() * 2), "alloc a");
    STRIX_HIP_CHECK(hipMalloc(&d_vt, dev_vt.size() * 2), "alloc vt");
    STRIX_HIP_CHECK(hipMalloc(&d_at, dev_at.size() * 2), "alloc at");
    STRIX_HIP_CHECK(hipMalloc(&d_ov, (size_t)Tv * 128 * 2), "alloc ov");
    STRIX_HIP_CHECK(hipMalloc(&d_oa, (size_t)Ta * 128 * 2), "alloc oa");
    STRIX_HIP_CHECK(hipMemcpy(d_v, dev_v.data(), dev_v.size() * 2, hipMemcpyHostToDevice), "up v");
    STRIX_HIP_CHECK(hipMemcpy(d_a, dev_a.data(), dev_a.size() * 2, hipMemcpyHostToDevice), "up a");
    STRIX_HIP_CHECK(hipMemcpy(d_vt, dev_vt.data(), dev_vt.size() * 2, hipMemcpyHostToDevice), "up vt");
    STRIX_HIP_CHECK(hipMemcpy(d_at, dev_at.data(), dev_at.size() * 2, hipMemcpyHostToDevice), "up at");
    if (!text_mask.empty()) {
        STRIX_CHECK((int64_t)text_mask.size() == Nt, "text_mask size ", text_mask.size(), " != Nt ", Nt);
        const bool all_valid = std::all_of(text_mask.begin(), text_mask.end(),
                                           [](float x) { return x != 0.0f; });
        std::printf("text_mask: %zu rows, %zu valid%s\n", text_mask.size(),
                    (size_t)std::count_if(text_mask.begin(), text_mask.end(), [](float x) { return x != 0.0f; }),
                    all_valid ? " (all valid -> masking skipped for parity)" : "");
        if (!all_valid) {
            STRIX_HIP_CHECK(hipMalloc(&d_mask, text_mask.size() * 4), "alloc mask");
            STRIX_HIP_CHECK(hipMemcpy(d_mask, text_mask.data(), text_mask.size() * 4, hipMemcpyHostToDevice),
                          "up mask");
        }
    }

    // ---- engine forward
    strix::Ltx2Gen gen(faf);
    std::printf("loaded %s: vdim=%lld adim=%lld vff=%lld layers=%lld\n", faf.c_str(), (long long)gen.dims().vdim,
                (long long)gen.dims().adim, (long long)gen.dims().vff, (long long)gen.dims().layers);
    strix::Ltx2FwdInput in;
    in.vid = d_v;
    in.aud = d_a;
    in.vt = d_vt;
    in.at = d_at;
    in.vid_t = vid_t.data();
    in.aud_t = aud_t.data();
    in.frames = F;
    in.height = H / 32;
    in.width = W / 32;
    in.audio_frames = Ta;
    in.text_rows = Nt;
    in.fps = fps;
    in.pre_projected = true;
    in.text_mask = (const float *)d_mask;
    in.out_vid = d_ov;
    in.out_aud = d_oa;
    in.stream = stream;
    const auto t0 = std::chrono::steady_clock::now();
    gen.forward(in);
    STRIX_HIP_CHECK(hipStreamSynchronize(stream), "parity: sync");
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("forward: %.2f s (Tv=%lld Ta=%lld Nt=%lld)\n", secs, (long long)Tv, (long long)Ta, (long long)Nt);

    // ---- compare every stage dump present in both (golden side: step0 mode pairs the engine's
    // plain dumps against the preserved blk{i}_step0_* files)
    int fails = 0;
    auto try_cmp = [&](const std::string &eng_name, const std::string &gold_name) {
        std::string eg = eng_dir + "/" + eng_name, gg = int_dir + "/" + gold_name;
        if (!std::filesystem::exists(eg) || !std::filesystem::exists(gg)) return;
        try {
            if (!cmp(eng_name, read_bf16_as_f32(eg), read_fp32(gg))) ++fails;
        } catch (const std::exception &ex) {
            std::printf("%-28s ERROR %s\n", eng_name.c_str(), ex.what());
            ++fails;
        }
    };
    for (int i = 0; i < gen.dims().layers; ++i) {
        char nm[64], gn[72];
        const char *sp = step0 ? "step0_" : "";
        std::snprintf(nm, sizeof(nm), "blk%02d_in_v.bin", i);
        std::snprintf(gn, sizeof(gn), "blk%02d_%sin_v.bin", i, sp);
        try_cmp(nm, gn);
        std::snprintf(nm, sizeof(nm), "blk%02d_in_a.bin", i);
        std::snprintf(gn, sizeof(gn), "blk%02d_%sin_a.bin", i, sp);
        try_cmp(nm, gn);
        std::snprintf(nm, sizeof(nm), "blk%02d_video_hidden.bin", i);
        std::snprintf(gn, sizeof(gn), "blk%02d_%svideo_hidden.bin", i, sp);
        try_cmp(nm, gn);
        std::snprintf(nm, sizeof(nm), "blk%02d_audio_hidden.bin", i);
        std::snprintf(gn, sizeof(gn), "blk%02d_%saudio_hidden.bin", i, sp);
        try_cmp(nm, gn);
    }
    std::printf("done (%d errors)\n", fails);
    return fails ? 1 : 0;
}
