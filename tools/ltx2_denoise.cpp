// LTX-2.5 engine denoise-loop driver: chain runtime/ltx2_gen's DiT across the golden's scheduler
// steps (same initial packed latents + timesteps the golden's transformer saw) to produce the
// engine's OWN final packed latents, for VAE decode + golden-vs-engine video side-by-side.
//
// Usage: ltx2_denoise <ltx2_dit.faf> <gold_dir> <int_dir> <out_dir>
//   gold_dir: ltx2_gold1/ (meta.json, video_tokens.bin, text_mask.bin)
//   int_dir:  ltx2_gold1_int/ (scheduler.json)
//   out_dir:  where final_video_latents_packed.bin / final_audio_latents_packed.bin are written.
//
// The loop mirrors diffusers FlowMatchEulerDiscreteScheduler.step (euler branch):
//   prev_sample = sample + (sigma_next - sigma) * model_output
// with model_output = the flow-matching velocity the DiT emits (out_vid). sigma = scheduler.json
// "sigma"/1000 (the recorded value is sigma*1000, == the timestep fed to the DiT). The final
// sigma after the last step is 0. latents_mean/std are None + scaling 1.0, so no denormalization.

#include "common/ltx2_profile.hpp"
#include "runtime/ltx2_gen.hpp"
#include "runtime/ltx2_vae.hpp"
#include "serve/json.hpp"

#include <common/bf16.hpp>
#include <common/check.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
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

std::vector<float> arr_f32(const json::Value &v) {
    const auto &a = v.as_array("");
    std::vector<float> out(a.size());
    for (size_t i = 0; i < a.size(); ++i) out[i] = (float)a[i].as_double("");
    return out;
}

double first_num(const json::Value &v) {
    if (v.is_array()) {
        const auto &a = v.as_array("");
        return a.empty() ? 0.0 : a[0].as_double("");
    }
    return v.as_double("");
}

const json::Value &jget(const json::Value &s, const std::string &key) {
    for (const auto &kv : s.as_object(""))
        if (kv.first == key) return kv.second;
    STRIX_FAIL("scheduler step has no key '", key, "'");
}

std::vector<uint16_t> to_bf16(const std::vector<float> &in) {
    std::vector<uint16_t> out(in.size());
    for (size_t i = 0; i < in.size(); ++i) out[i] = strix::f32_to_bf16_bits(in[i]);
    return out;
}

std::vector<float> from_bf16(const std::vector<uint16_t> &in) {
    std::vector<float> out(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        uint32_t u = (uint32_t)in[i] << 16;
        std::memcpy(&out[i], &u, 4);
    }
    return out;
}

void write_f32(const std::string &path, const std::vector<float> &v) {
    std::ofstream f(path, std::ios::binary);
    f.write((const char *)v.data(), (std::streamsize)(v.size() * sizeof(float)));
    f.close();
}

}  // namespace

int main(int argc, char **argv) {
    STRIX_CHECK(argc >= 5, "usage: ltx2_denoise <ltx2_dit.faf> <gold_dir> <int_dir> <out_dir> [sign]");
    const std::string faf = argv[1], gold_dir = argv[2], int_dir = argv[3], out_dir = argv[4];
    // sign of the euler update x += sign*dt*v; +1 = velocity as emitted, -1 = flipped (debug).
    const double sgn = argc > 5 ? std::atof(argv[5]) : 1.0;
    // teacher-forced mode: feed the golden's per-step latents (not the engine's own trajectory) so
    // the DiT's per-step velocity can be compared against the golden's with IDENTICAL inputs.
    const bool teacher = argc > 6 && std::string(argv[6]) == "teacher";
    std::filesystem::create_directories(out_dir);
    // Per-block parity dumps are opt-in (set STRIX_LTX2_DUMP=1); profiling runs leave them off so the
    // readback + disk I/O doesn't dominate the kernel timings.
    if (std::getenv("STRIX_LTX2_DUMP") != nullptr) setenv("STRIX_LTX2_DBG", out_dir.c_str(), 1);

    // ---- meta (H, W)
    std::ifstream mf(gold_dir + "/meta.json");
    STRIX_CHECK(mf.good(), "cannot open ", gold_dir, "/meta.json");
    std::stringstream ms;
    ms << mf.rdbuf();
    const json::Value meta = json::Value::parse(ms.str());
    const int64_t H = jget(meta, "height").as_int("height"), W = jget(meta, "width").as_int("width");

    // ---- scheduler steps
    std::ifstream sf(int_dir + "/scheduler.json");
    STRIX_CHECK(sf.good(), "cannot open ", int_dir, "/scheduler.json");
    std::stringstream ss;
    ss << sf.rdbuf();
    const json::Value sched = json::Value::parse(ss.str());
    const auto &steps = sched.as_array("");
    const size_t S = steps.size();
    STRIX_CHECK(S > 0, "scheduler.json empty");

    // ---- initial packed latents (the golden's step-0 transformer inputs)
    const int64_t CH = 128;
    std::vector<float> xv = arr_f32(jget(steps[0], "hidden_states"));
    std::vector<float> xa = arr_f32(jget(steps[0], "audio_hidden_states"));
    const int64_t Tv = (int64_t)xv.size() / CH, Ta = (int64_t)xa.size() / CH;
    STRIX_CHECK(Tv * CH == (int64_t)xv.size() && Ta * CH == (int64_t)xa.size(), "latent sizes");
    const int64_t F = Tv / ((H / 32) * (W / 32));
    STRIX_CHECK(F * (H / 32) * (W / 32) == Tv, "Tv ", Tv, " not on the latent grid");

    // ---- text tokens + mask
    const std::vector<float> vt = [&]() {
        std::ifstream f(gold_dir + "/video_tokens.bin", std::ios::binary);
        STRIX_CHECK(f.good(), "cannot open video_tokens.bin");
        std::vector<char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        std::vector<float> v(b.size() / 4);
        std::memcpy(v.data(), b.data(), v.size() * 4);
        return v;
    }();
    const int64_t Nt = (int64_t)vt.size() / 4096;
    const std::vector<float> atk = [&]() {
        std::ifstream f(gold_dir + "/audio_tokens.bin", std::ios::binary);
        STRIX_CHECK(f.good(), "cannot open audio_tokens.bin");
        std::vector<char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        std::vector<float> v(b.size() / 4);
        std::memcpy(v.data(), b.data(), v.size() * 4);
        return v;
    }();
    std::vector<float> text_mask;
    {
        const std::string mp = gold_dir + "/text_mask.bin";
        std::FILE *tf = std::fopen(mp.c_str(), "rb");
        if (tf != nullptr) {
            std::fseek(tf, 0, SEEK_END);
            const long sz = std::ftell(tf);
            std::fseek(tf, 0, SEEK_SET);
            text_mask.resize((size_t)sz / 4);
            std::fread(text_mask.data(), 4, text_mask.size(), tf);
            std::fclose(tf);
        }
    }
    const double fps = jget(steps[0], "fps").as_double("fps");

    // ---- sigma schedule: sigma_i = recorded/1000, final sigma = 0
    std::vector<double> sig(S + 1, 0.0);
    for (size_t i = 0; i < S; ++i) sig[i] = first_num(jget(steps[i], "sigma")) / 1000.0;
    sig[S] = 0.0;

    std::printf("denoise: Tv=%lld Ta=%lld F=%lld Nt=%lld S=%zu sigmas[0]=%f sigmas[%zu]=%f\n", (long long)Tv,
                (long long)Ta, (long long)F, (long long)Nt, S, sig[0], S, sig[S]);

    // ---- device buffers
    const std::vector<uint16_t> dev_vt = to_bf16(vt);
    const std::vector<uint16_t> dev_at = to_bf16(atk);  // audio tokens are their own [Nt, 2048] buffer
    hipStream_t stream;
    STRIX_HIP_CHECK(hipStreamCreate(&stream), "denoise: stream");
    strix::Ltx2Profiler::get().enable(stream);
    void *d_v, *d_a, *d_vt, *d_at, *d_ov, *d_oa, *d_mask = nullptr;
    STRIX_HIP_CHECK(hipMalloc(&d_v, (size_t)Tv * CH * 2), "alloc v");
    STRIX_HIP_CHECK(hipMalloc(&d_a, (size_t)Ta * CH * 2), "alloc a");
    STRIX_HIP_CHECK(hipMalloc(&d_vt, dev_vt.size() * 2), "alloc vt");
    STRIX_HIP_CHECK(hipMalloc(&d_at, dev_at.size() * 2), "alloc at");
    STRIX_HIP_CHECK(hipMalloc(&d_ov, (size_t)Tv * CH * 2), "alloc ov");
    STRIX_HIP_CHECK(hipMalloc(&d_oa, (size_t)Ta * CH * 2), "alloc oa");
    STRIX_HIP_CHECK(hipMemcpy(d_vt, dev_vt.data(), dev_vt.size() * 2, hipMemcpyHostToDevice), "up vt");
    STRIX_HIP_CHECK(hipMemcpy(d_at, dev_at.data(), dev_at.size() * 2, hipMemcpyHostToDevice), "up at");
    if (!text_mask.empty()) {
        const bool all_valid = std::all_of(text_mask.begin(), text_mask.end(),
                                           [](float x) { return x != 0.0f; });
        if (!all_valid) {
            STRIX_HIP_CHECK(hipMalloc(&d_mask, text_mask.size() * 4), "alloc mask");
            STRIX_HIP_CHECK(hipMemcpy(d_mask, text_mask.data(), text_mask.size() * 4, hipMemcpyHostToDevice),
                            "up mask");
        } else {
            std::printf("text_mask all valid -> masking skipped\n");
        }
    }

    strix::Ltx2Gen gen(faf);
    std::vector<uint16_t> host_v((size_t)Tv * CH), host_a((size_t)Ta * CH);
    std::vector<uint16_t> ov_h((size_t)Tv * CH), oa_h((size_t)Ta * CH);

    for (size_t i = 0; i < S; ++i) {
        // timesteps: scheduler.json gives a scalar; broadcast to [Tv]/[Ta] (== sigma*1000)
        const double t = first_num(jget(steps[i], "timestep"));
        std::vector<float> vid_t((size_t)Tv, (float)t), aud_t((size_t)Ta, (float)t);

        if (teacher) {  // feed the golden's latents for this step (isolate DiT drift from trajectory)
            xv = arr_f32(jget(steps[i], "hidden_states"));
            xa = arr_f32(jget(steps[i], "audio_hidden_states"));
        }
        host_v = to_bf16(xv);
        host_a = to_bf16(xa);
        STRIX_HIP_CHECK(hipMemcpy(d_v, host_v.data(), host_v.size() * 2, hipMemcpyHostToDevice), "up v");
        STRIX_HIP_CHECK(hipMemcpy(d_a, host_a.data(), host_a.size() * 2, hipMemcpyHostToDevice), "up a");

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
        in.pre_projected = false;
        in.text_mask = (const float *)d_mask;
        in.out_vid = d_ov;
        in.out_aud = d_oa;
        in.stream = stream;
        strix::Ltx2Profiler::get().tick_total("dit_forward", [&] { gen.forward(in); });
        STRIX_HIP_CHECK(hipStreamSynchronize(stream), "denoise: sync step ", i);

        STRIX_HIP_CHECK(hipMemcpy(ov_h.data(), d_ov, ov_h.size() * 2, hipMemcpyDeviceToHost), "down ov");
        STRIX_HIP_CHECK(hipMemcpy(oa_h.data(), d_oa, oa_h.size() * 2, hipMemcpyDeviceToHost), "down oa");
        const std::vector<float> vv = from_bf16(ov_h), va = from_bf16(oa_h);
        write_f32(out_dir + "/step" + std::to_string(i) + "_out.bin", vv);
        write_f32(out_dir + "/step" + std::to_string(i) + "a_out.bin", va);

        // step 0: preserve ALL per-block dumps (stage dumps + video_hidden) before subsequent steps
        // overwrite them. blk{NN}_{suffix}.bin -> blk{NN}_step0_{suffix}.bin
        if (i == 0) {
            std::vector<std::string> names;
            for (const auto& entry : std::filesystem::directory_iterator(out_dir)) {
                std::string name = entry.path().filename().string();
                if (name.size() < 8 || name.compare(0, 3, "blk") != 0) continue;
                if (name.find("_step0_") != std::string::npos) continue;
                if (name.compare(name.size() - 4, 4, ".bin") != 0) continue;
                names.push_back(name);
            }
            for (const auto& name : names) {
                size_t pos = name.find('_');
                if (pos == std::string::npos) continue;
                std::string step0_name = name.substr(0, pos + 1) + "step0_" + name.substr(pos + 1);
                std::filesystem::copy_file(std::filesystem::path(out_dir) / name, std::filesystem::path(out_dir) / step0_name, std::filesystem::copy_options::overwrite_existing);
            }
            std::fprintf(stderr, "[dbg] step0 preserve: found %zu blk files in %s\n", names.size(), out_dir.c_str());
        }

        const double dt = sig[i + 1] - sig[i];
        double nv = 0, na = 0;
        if (!teacher) {
            for (size_t k = 0; k < xv.size(); ++k) { xv[k] += (float)(sgn * dt * vv[k]); nv += (double)vv[k] * vv[k]; }
            for (size_t k = 0; k < xa.size(); ++k) { xa[k] += (float)(sgn * dt * va[k]); na += (double)va[k] * va[k]; }
        } else {
            for (size_t k = 0; k < xv.size(); ++k) nv += (double)vv[k] * vv[k];
            for (size_t k = 0; k < xa.size(); ++k) na += (double)va[k] * va[k];
        }
        std::printf("step %zu: t=%.1f dt=%+.4f rms_v=%.4f rms_a=%.4f\n", i, t, dt, std::sqrt(nv / xv.size()),
                    std::sqrt(na / xa.size()));
    }

    write_f32(out_dir + "/final_video_latents_packed.bin", xv);
    write_f32(out_dir + "/final_audio_latents_packed.bin", xa);
    std::printf("saved packed latents: video %zu audio %zu -> %s\n", xv.size(), xa.size(), out_dir.c_str());

    // Optional: profile the VAE decode stage (STRIX_LTX2_VAE=1). The DiT emits normalized latents;
    // the VAE decoder expects denormalized ones (x * latents_std + latents_mean), matching the
    // backend. vae.faf + denorm stats sit next to the dit.faf.
    if (std::getenv("STRIX_LTX2_VAE") != nullptr) {
        const std::string dir = faf.substr(0, faf.rfind('/') + 1);
        const std::string vae_faf = dir + "ltx2_vae.faf";
        const std::string norm_faf = dir + "ltx2_vae_norm.bin";
        STRIX_CHECK(std::filesystem::exists(vae_faf), "VAE decode: missing ", vae_faf);
        std::vector<float> stats;
        {
            std::ifstream f(norm_faf, std::ios::binary);
            STRIX_CHECK(f.good(), "VAE decode: cannot open ", norm_faf);
            f.seekg(0, std::ios::end);
            const size_t n = (size_t)f.tellg() / sizeof(float);
            f.seekg(0, std::ios::beg);
            stats.resize(n);
            f.read(reinterpret_cast<char *>(stats.data()), (std::streamsize)(n * sizeof(float)));
        }
        STRIX_CHECK(stats.size() >= 2 * (size_t)CH, "VAE decode: bad denorm stats size ", stats.size());
        for (size_t r = 0; r < (size_t)Tv; ++r)
            for (int64_t c = 0; c < CH; ++c) {
                const size_t idx = r * (size_t)CH + (size_t)c;
                xv[idx] = xv[idx] * stats[(size_t)CH + (size_t)c] + stats[(size_t)c];
            }
        const int64_t Hp = H / 32, Wp = W / 32;
        const int64_t T_out = (F - 1) * 8 + 1;
        const int64_t Ho = Hp * 32, Wo = Wp * 32;
        strix::Ltx2Vae vae(vae_faf, strix::kernels::Act::BF16);
        const std::vector<uint16_t> dev_x = to_bf16(xv);
        void *d_lat = nullptr, *d_vid = nullptr;
        STRIX_HIP_CHECK(hipMalloc(&d_lat, dev_x.size() * 2), "VAE decode: alloc lat");
        STRIX_HIP_CHECK(hipMalloc(&d_vid, (size_t)T_out * Ho * Wo * 3 * 2), "VAE decode: alloc video");
        STRIX_HIP_CHECK(hipMemcpy(d_lat, dev_x.data(), dev_x.size() * 2, hipMemcpyHostToDevice), "VAE decode: up lat");
        strix::Ltx2Profiler::get().tick_total("vae_decode", [&] { vae.decode(d_lat, F, Hp, Wp, d_vid, stream); });
        STRIX_HIP_CHECK(hipStreamSynchronize(stream), "VAE decode: sync");
        std::printf("vae decode: T_out=%lld Ho=%lld Wo=%lld (profiled)\n", (long long)T_out, (long long)Ho,
                    (long long)Wo);
    }

    strix::Ltx2Profiler::get().report("ltx2_denoise");
    return 0;
}