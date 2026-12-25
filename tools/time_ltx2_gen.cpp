// LTX-2.5 wall-time tool: time the distilled 8-step DiT denoise + the video conv-VAE decode at a
// given resolution. Uses the golden's connector text tokens + scheduler timesteps (the TE/connector
// port is not in the engine yet); the video/audio latents are synthetic random -- denoise timing is
// shape-only, so values do not matter. This measures the two engine-side stages that dominate an
// LTX-2.5 generation (DiT x8 steps + one VAE decode) at the requested resolution.
//
// Usage: time_ltx2_gen <ltx2_dit.faf> <ltx2_vae.faf> <gold_dir> <int_dir> [F H W Ta]
//   gold_dir: ltx2_gold1/       (video_tokens.bin, audio_tokens.bin, [text_mask.bin])
//   int_dir:  ltx2_gold1_int/   (scheduler.json -- the 8-step distilled schedule)
//   F H W Ta: latent grid; default 16 22 40 126 = 704x1280 x121f (720p). Ta = audio latent frames.
//
// Reports per-step DiT time, the DiT total, the VAE decode time (+ scratch), and the combined total.

#include "runtime/ltx2_gen.hpp"
#include "runtime/ltx2_vae.hpp"
#include "serve/json.hpp"

#include <common/bf16.hpp>
#include <common/check.hpp>

#include <chrono>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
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

std::vector<float> f32_to_bf16_f32(const std::vector<float> &in) {
    std::vector<float> out(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        uint32_t u = (uint32_t)strix::f32_to_bf16_bits(in[i]) << 16;
        std::memcpy(&out[i], &u, 4);
    }
    return out;
}

// scheduler.json step -> scalar timestep (the distilled schedule stores [sigma*1000] as a 1-list)
float step_timestep(const json::Value &s) {
    for (const auto &kv : s.as_object("")) {
        if (kv.first != "timestep") continue;
        if (kv.second.is_array()) {
            const auto &arr = kv.second.as_array("");
            STRIX_CHECK(arr.size() == 1, "timestep list len ", arr.size(), " != 1");
            return (float)arr[0].as_double("");
        }
        if (kv.second.is_number()) return (float)kv.second.as_double("");
    }
    STRIX_FAIL("scheduler step has no timestep");
}

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);  // line-buffer: see progress before a crash
    STRIX_CHECK(argc >= 5, "usage: time_ltx2_gen <ltx2_dit.faf> <ltx2_vae.faf> <gold_dir> <int_dir> [F H W Ta]");
    const std::string dit_faf = argv[1], vae_faf = argv[2], gold_dir = argv[3], int_dir = argv[4];
    int64_t F = 16, Hp = 22, Wp = 40, Ta = 126;  // 720p 704x1280 x121f
    if (argc > 8) {
        F = std::atoll(argv[5]);
        Hp = std::atoll(argv[6]);
        Wp = std::atoll(argv[7]);
        Ta = std::atoll(argv[8]);
    }
    const int64_t Tv = F * Hp * Wp;
    const int64_t T = (F - 1) * 8 + 1, Ho = Hp * 32, Wo = Wp * 32;

    // ---- golden connector text tokens + optional mask
    const std::vector<float> vt = read_fp32(gold_dir + "/video_tokens.bin");
    const std::vector<float> at = read_fp32(gold_dir + "/audio_tokens.bin");
    const int64_t Nt = (int64_t)vt.size() / 4096;
    STRIX_CHECK((int64_t)vt.size() == Nt * 4096 && (int64_t)at.size() == Nt * 2048, "token sizes");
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
    const bool mask_all_valid = text_mask.empty() ||
                                std::all_of(text_mask.begin(), text_mask.end(),
                                            [](float x) { return x != 0.0f; });

    // ---- scheduler: the 8-step distilled schedule (timesteps only; shapes come from the args)
    std::ifstream sf(int_dir + "/scheduler.json");
    STRIX_CHECK(sf.good(), "cannot open ", int_dir, "/scheduler.json");
    std::stringstream ss;
    ss << sf.rdbuf();
    const json::Value sched = json::Value::parse(ss.str());
    const std::vector<json::Value> &steps = sched.as_array("");
    STRIX_CHECK(!steps.empty(), "scheduler.json empty");
    const int n_steps = (int)steps.size();
    std::vector<float> timesteps(n_steps);
    double fps = 24.0;
    for (int i = 0; i < n_steps; ++i) {
        timesteps[i] = step_timestep(steps[i]);
        for (const auto &kv : steps[i].as_object(""))
            if (kv.first == "fps") fps = kv.second.as_double("fps");
    }

    std::printf("resolution: %lldx%lld x%lf s (%lld frames, latent %lldx%lldx%lld, Ta=%lld, Nt=%lld, %d steps)\n",
                (long long)Wo, (long long)Ho, T / fps, (long long)T, (long long)F, (long long)Hp, (long long)Wp,
                (long long)Ta, (long long)Nt, n_steps);

    // ---- synthetic random latents (bf16 in [-1, 1]) + device uploads
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    auto rand_bf16 = [&](size_t n) {
        std::vector<uint16_t> b(n);
        for (size_t i = 0; i < n; ++i) b[i] = strix::f32_to_bf16_bits(dist(rng));
        return b;
    };
    const std::vector<uint16_t> dev_v = rand_bf16((size_t)Tv * 128), dev_a = rand_bf16((size_t)Ta * 128);
    const std::vector<uint16_t> dev_vt = [&] {
        std::vector<float> h = f32_to_bf16_f32(vt);
        std::vector<uint16_t> b(h.size());
        for (size_t i = 0; i < h.size(); ++i) b[i] = strix::f32_to_bf16_bits(h[i]);
        return b;
    }();
    const std::vector<uint16_t> dev_at = [&] {
        std::vector<float> h = f32_to_bf16_f32(at);
        std::vector<uint16_t> b(h.size());
        for (size_t i = 0; i < h.size(); ++i) b[i] = strix::f32_to_bf16_bits(h[i]);
        return b;
    }();

    hipStream_t stream;
    STRIX_HIP_CHECK(hipStreamCreate(&stream), "stream");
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
    if (!mask_all_valid) {
        STRIX_CHECK((int64_t)text_mask.size() == Nt, "mask size");
        std::vector<float> mf32 = text_mask;  // fp32 already
        STRIX_HIP_CHECK(hipMalloc(&d_mask, mf32.size() * 4), "alloc mask");
        STRIX_HIP_CHECK(hipMemcpy(d_mask, mf32.data(), mf32.size() * 4, hipMemcpyHostToDevice), "up mask");
    }

    // ---- DiT: 8 denoise steps
    strix::Ltx2Gen gen(dit_faf);
    std::printf("loaded %s (vdim=%lld layers=%lld)\n", dit_faf.c_str(), (long long)gen.dims().vdim,
                (long long)gen.dims().layers);
    std::vector<float> vid_t((size_t)Tv), aud_t((size_t)Ta);
    strix::Ltx2FwdInput in;
    in.vid = d_v;
    in.aud = d_a;
    in.vt = d_vt;
    in.at = d_at;
    in.frames = F;
    in.height = Hp;
    in.width = Wp;
    in.audio_frames = Ta;
    in.text_rows = Nt;
    in.fps = fps;
    in.pre_projected = false;  // raw latents -> proj_in (the real path)
    in.text_mask = (const float *)d_mask;
    in.out_vid = d_ov;
    in.out_aud = d_oa;
    in.stream = stream;

    double dit_total = 0.0;
    for (int step = 0; step < n_steps; ++step) {
        std::fill(vid_t.begin(), vid_t.end(), timesteps[step]);
        std::fill(aud_t.begin(), aud_t.end(), timesteps[step]);
        in.vid_t = vid_t.data();
        in.aud_t = aud_t.data();
        const double t0 = now_s();
        gen.forward(in);
        STRIX_HIP_CHECK(hipStreamSynchronize(stream), "sync");
        const double s = now_s() - t0;
        dit_total += s;
        std::printf("  dit step %d (t=%.1f): %.2f s\n", step, timesteps[step], s);
    }
    std::printf("DiT total: %.2f s (%d steps, %.2f s/step avg)\n", dit_total, n_steps, dit_total / n_steps);

    // ---- video conv-VAE decode (one-shot; decodes the last DiT output buffer)
    strix::Ltx2Vae vae(vae_faf, strix::kernels::Act::BF16);
    void *d_video;
    STRIX_HIP_CHECK(hipMalloc(&d_video, (size_t)T * Ho * Wo * 3 * 2), "alloc video");
    const double t0 = now_s();
    vae.decode(d_ov, F, Hp, Wp, d_video, stream);
    STRIX_HIP_CHECK(hipStreamSynchronize(stream), "sync vae");
    const double vae_secs = now_s() - t0;
    std::printf("VAE decode: %.2f s (%lldx%lldx%lld -> scratch %.1f MB)\n", vae_secs, (long long)T, (long long)Ho,
                (long long)Wo, vae.last_scratch_bytes() / 1e6);

    std::printf("TOTAL (DiT + VAE): %.2f s\n", dit_total + vae_secs);
    return 0;
}
