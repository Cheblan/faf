// Parity / dump tool for the FLUX.2 DiT generator (runtime/flux2_gen): prompt -> Flux2Txt
// conditioning -> the distilled 4-step rectified-flow denoise -> the final packed latents, dumped
// for the diffusers golden comparison (tools/gold_flux2_gen.py on the parity host).
//
// Usage: parity_flux2_gen <dit.faf> <txt.faf> <tokenizer.json> "<prompt>" <dump_prefix>
//                         [height] [width] [steps] [seed] [--emb-bin path] [--latents-bin path]
//                         [--dump-steps]
//   height/width/steps/seed default to 256 / 256 / 4 / 1234. The grid is height/16 x width/16
//   tokens (the VAE's 8x downscale x the 2x2 patchify); latents are packed [l_img, 128] row-major
//   (row = h2*W2 + w2), bn-normalized - the DiT's layout.
//   --emb-bin PATH     use this [n, 12288] bf16 conditioning instead of running Flux2Txt (the
//                      DiT-only parity mode: the same bytes the golden feeds diffusers).
//   --latents-bin PATH start from these packed bf16 latents instead of the seeded noise (the
//                      golden's torch randn dump - exact-noise parity).
//   --dump-steps       also dump per-step <prefix>_np<i>.bin (bf16 velocity) + <prefix>_lat<i>.bin
//                      (bf16 latents after the Euler step) for divergence localization.
// Dumps: <prefix>_emb.bin (bf16 [n,12288], only when running Flux2Txt), <prefix>_lat0.bin (the
// initial latents), <prefix>_lat_final.bin (bf16) + <prefix>_lat_final.f32 (fp32).

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/flux2_gen.hpp"
#include "runtime/flux2_txt.hpp"
#include "serve/tokenizer.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

void dump_bin(const std::string &path, const void *data, size_t bytes) {
    FILE *f = std::fopen(path.c_str(), "wb");
    STRIX_CHECK(f != nullptr, "parity_flux2_gen: cannot open", path.c_str());
    std::fwrite(data, 1, bytes, f);
    std::fclose(f);
}

std::vector<uint16_t> read_bin_u16(const std::string &path, size_t expect = 0) {
    FILE *f = std::fopen(path.c_str(), "rb");
    STRIX_CHECK(f != nullptr, "parity_flux2_gen: cannot open", path.c_str());
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    STRIX_CHECK(n % 2 == 0 && (expect == 0 || (size_t)n == expect * 2), "parity_flux2_gen:", path,
                " holds ", n / 2, " bf16, expected ", expect);
    std::vector<uint16_t> v((size_t)n / 2);
    STRIX_CHECK(std::fread(v.data(), 2, v.size(), f) == v.size(), "parity_flux2_gen: short read", path.c_str());
    std::fclose(f);
    return v;
}

void dump_f32(const std::string &path, const std::vector<uint16_t> &bf16) {
    std::vector<float> f32(bf16.size());
    for (size_t i = 0; i < bf16.size(); ++i) f32[i] = strix::bf16_bits_to_f32(bf16[i]);
    dump_bin(path, f32.data(), f32.size() * sizeof(float));
}

long count_nonfinite(const std::vector<uint16_t> &v) {
    long n = 0;
    for (uint16_t b : v)
        if ((b & 0x7F80u) == 0x7F80u) ++n;
    return n;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 6) {
        std::fprintf(stderr,
                     "usage: parity_flux2_gen <dit.faf> <txt.faf> <tokenizer.json> \"<prompt>\" <dump_prefix>\n"
                     "                        [height] [width] [steps] [seed] [--emb-bin p] [--latents-bin p]\n"
                     "                        [--dump-steps]\n");
        return 2;
    }
    const std::string dit_path = argv[1], txt_path = argv[2], tok_path = argv[3], prompt = argv[4],
                      prefix = argv[5];
    const int height = argc > 6 ? std::atoi(argv[6]) : 256;
    const int width = argc > 7 ? std::atoi(argv[7]) : 256;
    const int steps = argc > 8 ? std::atoi(argv[8]) : 4;
    const uint64_t seed = argc > 9 ? std::strtoull(argv[9], nullptr, 10) : 1234;
    std::string emb_bin, latents_bin;
    bool dump_steps = false;
    for (int i = 10; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--emb-bin" && i + 1 < argc)
            emb_bin = argv[++i];
        else if (a == "--latents-bin" && i + 1 < argc)
            latents_bin = argv[++i];
        else if (a == "--dump-steps")
            dump_steps = true;
        else {
            std::fprintf(stderr, "parity_flux2_gen: unknown arg \"%s\"\n", a.c_str());
            return 2;
        }
    }

    hipDeviceProp_t prop {};
    STRIX_HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("device: %s\n", prop.name);

    // Geometry: the VAE's 8x downscale x the 2x2 patchify -> height/16 x width/16 tokens.
    STRIX_CHECK(height % 16 == 0 && width % 16 == 0, "parity_flux2_gen: height/width must be multiples of 16");
    const int64_t grid_h = height / 16, grid_w = width / 16;
    const int64_t l_img = grid_h * grid_w;

    strix::Flux2Gen gen(dit_path, strix::kernels::Act::BF16);
    const auto &D = gen.dims();
    std::printf("flux2_dit: hidden=%lld heads=%lld head_dim=%lld inter=%lld double=%lld single=%lld in_ch=%lld "
                "joint=%lld eps=%g theta=%g | grid=%lldx%lld (%lld tokens)\n",
                (long long)D.hidden, (long long)D.heads, (long long)D.head_dim, (long long)D.inter,
                (long long)D.double_layers, (long long)D.single_layers, (long long)D.in_ch, (long long)D.joint_dim,
                D.eps, D.rope_theta, (long long)grid_h, (long long)grid_w, (long long)l_img);
    STRIX_CHECK(D.in_ch == 128 && D.joint_dim == 3 * 4096, "parity_flux2_gen: unexpected DiT geometry");

    hipStream_t stream;
    STRIX_HIP_CHECK(hipStreamCreate(&stream));

    // ---- conditioning: Flux2Txt over the templated prompt, or the injected golden bin.
    strix::DeviceBuffer<uint16_t> emb_dev;
    int64_t txt_len = 0;
    if (!emb_bin.empty()) {
        const std::vector<uint16_t> emb = read_bin_u16(emb_bin);
        STRIX_CHECK(emb.size() % (size_t)D.joint_dim == 0, "parity_flux2_gen: emb bin ", emb.size(),
                    " is not a multiple of joint_dim ", D.joint_dim);
        txt_len = (int64_t)(emb.size() / (size_t)D.joint_dim);
        emb_dev = strix::DeviceBuffer<uint16_t>(emb.size(), "parity emb (injected)");
        emb_dev.upload(emb);
        std::printf("conditioning: injected %s ([%lld, %lld])\n", emb_bin.c_str(), (long long)txt_len,
                    (long long)D.joint_dim);
    } else {
        strix::Flux2Txt txt(txt_path, strix::kernels::Act::BF16);
        const auto &TD = txt.dims();
        const std::string templated = strix::flux2_txt_chat_template(prompt);
        strix::Tokenizer tok(tok_path);
        std::vector<int32_t> ids = tok.encode(templated);
        const int64_t n_full = (int64_t)ids.size();
        if (n_full > strix::kFlux2TxtMaxSeq) ids.resize((size_t)strix::kFlux2TxtMaxSeq);
        txt_len = (int64_t)ids.size();
        std::printf("conditioning: Flux2Txt, %lld tokens (full template %lld)%s\n", (long long)txt_len,
                    (long long)n_full, n_full > strix::kFlux2TxtMaxSeq ? " [TRUNCATED]" : "");
        strix::DeviceBuffer<int32_t> ids_dev(ids.size(), "parity ids");
        ids_dev.upload(ids);
        strix::Flux2TxtScratchBuffers tsb;
        tsb.ensure(txt, txt_len);
        emb_dev = strix::DeviceBuffer<uint16_t>((size_t)txt_len * TD.hidden * 3, "parity emb");
        const auto t_txt0 = std::chrono::steady_clock::now();
        txt.forward(ids_dev.get(), txt_len, emb_dev.get(), tsb.scratch(), stream);
        STRIX_HIP_CHECK(hipStreamSynchronize(stream), "parity_flux2_gen: txt sync");
        const auto t_txt1 = std::chrono::steady_clock::now();
        std::printf("  txt forward: %.2f s\n", std::chrono::duration<double>(t_txt1 - t_txt0).count());
        std::vector<uint16_t> emb_host = emb_dev.to_host();
        dump_bin(prefix + "_emb.bin", emb_host.data(), emb_host.size() * sizeof(uint16_t));
        std::printf("  dumped %s_emb.bin ([%lld, %lld] bf16)\n", prefix.c_str(), (long long)txt_len,
                    (long long)(3 * TD.hidden));
    }

    // ---- the distilled schedule + initial latents.
    const std::vector<float> sigmas = strix::flux2_flow_schedule(steps, l_img);
    std::printf("schedule: mu=%g sigmas=", strix::flux2_compute_empirical_mu(l_img, steps));
    for (float s : sigmas) std::printf("%g ", s);
    std::printf("\n");

    std::vector<uint16_t> latents_host((size_t)l_img * D.in_ch);
    if (!latents_bin.empty()) {
        latents_host = read_bin_u16(latents_bin, (size_t)latents_host.size());
        std::printf("initial latents: injected %s\n", latents_bin.c_str());
    } else {
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (auto &v : latents_host) v = strix::f32_to_bf16_bits(dist(rng));
        std::printf("initial latents: house N(0,1) seed=%llu (NOT the reference's noise)\n",
                    (unsigned long long)seed);
    }
    dump_bin(prefix + "_lat0.bin", latents_host.data(), latents_host.size() * sizeof(uint16_t));

    strix::DeviceBuffer<uint16_t> lat_dev(latents_host.size(), "parity latents");
    lat_dev.upload(latents_host);
    strix::DeviceBuffer<uint16_t> np_dev((size_t)l_img * D.in_ch, "parity noise_pred");
    std::vector<uint16_t> np_host(np_dev.size());

    strix::Flux2ScratchBuffers sb;
    sb.ensure(gen, txt_len + l_img);

    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < steps; ++i) {
        strix::Flux2GenStep st;
        st.latents = lat_dev.get();
        st.txt_emb = emb_dev.get();
        st.txt_len = txt_len;
        st.timestep = sigmas[(size_t)i];
        st.noise_pred = np_dev.get();
        const auto ts = std::chrono::steady_clock::now();
        gen.forward(st, grid_h, grid_w, sb.scratch(), stream);
        STRIX_HIP_CHECK(hipStreamSynchronize(stream), "parity_flux2_gen: forward sync at step ", i);
        const auto te = std::chrono::steady_clock::now();
        STRIX_HIP_CHECK(hipMemcpy(np_host.data(), np_dev.get(), np_host.size() * sizeof(uint16_t),
                                  hipMemcpyDeviceToHost),
                        "parity_flux2_gen: readback at step ", i);
        if (dump_steps)
            dump_bin(prefix + "_np" + std::to_string(i) + ".bin", np_host.data(),
                     np_host.size() * sizeof(uint16_t));
        const float dt = sigmas[(size_t)i + 1] - sigmas[(size_t)i];
        strix::flux2_euler_update(latents_host, np_host, dt);
        lat_dev.upload(latents_host);
        if (dump_steps)
            dump_bin(prefix + "_lat" + std::to_string(i + 1) + ".bin", latents_host.data(),
                     latents_host.size() * sizeof(uint16_t));
        std::printf("step %d: sigma=%g dt=%g forward=%.2f s np_absmax=%g\n", i, sigmas[(size_t)i], dt,
                    std::chrono::duration<double>(te - ts).count(),
                    [](const std::vector<uint16_t> &v) {
                        float m = 0;
                        for (uint16_t b : v) m = std::fmax(m, std::fabs(strix::bf16_bits_to_f32(b)));
                        return m;
                    }(np_host));
    }
    const auto t1 = std::chrono::steady_clock::now();
    std::printf("denoise: %.2f s total (%d steps)\n", std::chrono::duration<double>(t1 - t0).count(), steps);

    dump_bin(prefix + "_lat_final.bin", latents_host.data(), latents_host.size() * sizeof(uint16_t));
    dump_f32(prefix + "_lat_final.f32", latents_host);
    std::printf("dumped %s_lat_final.bin/.f32 ([%lld, %lld] packed latents)\n", prefix.c_str(), (long long)l_img,
                (long long)D.in_ch);

    const long bad = count_nonfinite(latents_host);
    std::printf("final latents nonfinite: %ld / %zu\n", bad, latents_host.size());
    std::printf("parity_flux2_gen: %s\n", bad == 0 ? "OK" : "FAIL (nonfinite)");
    return bad == 0 ? 0 : 1;
}
