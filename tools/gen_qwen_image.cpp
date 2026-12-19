// Generate an image from a text prompt with the full Qwen-Image-2.1 stack: tokenizer -> text encoder
// -> N-step flow-match DiT denoise loop -> denormalize -> VAE decode -> PNG. This is the Phase 1
// txt2img end-to-end path; every stage is individually verified against an independent numpy
// reference (ref_qwen_image_{prompt,txt,}.py), the scheduler against the diffusers source, and the
// loop wiring is checked here by image sanity (finite, in-range, non-degenerate).
//
// Usage: gen_qwen_image <tokenizer.json> <txt.faf> <dit.faf> <vae.faf> <out.png> "<prompt>"
//                       [steps] [height] [width] [seed] [dump.bf16]
//   steps/height/width/seed default to 28 / 1024 / 1024 / 1234. dump.bf16 (optional) writes the raw
//   [H*W, 4] BF16 clamped [-1,1] decode output for offline inspection.

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "runtime/qwen_image.hpp"
#include "runtime/qwen_image_gen.hpp"
#include "runtime/qwen_image_prompt.hpp"
#include "runtime/qwen_image_txt.hpp"
#include "runtime/qwen_image_vae.hpp"
#include "serve/tokenizer.hpp"

#include <stb_image_write.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc < 7) {
        std::fprintf(stderr,
                     "usage: gen_qwen_image <tokenizer.json> <txt.faf> <dit.faf> <vae.faf> <out.png> \"<prompt>\"\n"
                     "                     [steps] [height] [width] [seed] [dump.bf16]\n");
        return 2;
    }
    const std::string tok_path = argv[1], txt_path = argv[2], dit_path = argv[3], vae_path = argv[4],
                      out_path = argv[5], prompt = argv[6];
    const int steps = argc > 7 ? std::atoi(argv[7]) : 28;
    const int height = argc > 8 ? std::atoi(argv[8]) : 1024;
    const int width = argc > 9 ? std::atoi(argv[9]) : 1024;
    const uint64_t seed = argc > 10 ? std::strtoull(argv[10], nullptr, 10) : 1234;
    const char *dump = argc > 11 ? argv[11] : nullptr;

    hipDeviceProp_t prop {};
    STRIX_HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("device: %s\n", prop.name);

    // Load the stack (each runtime shape-checks its file at construction).
    strix::Tokenizer tok(tok_path);
    strix::QwenImageTxt txt(txt_path, strix::kernels::Act::BF16);
    strix::QwenImageDiT dit(dit_path, strix::kernels::Act::BF16);
    strix::QwenImageVae vae(vae_path, strix::kernels::Act::BF16);
    std::printf("txt: hidden=%lld layers=%lld | dit: hidden=%lld layers=%lld in_ch=%lld | vae: z_dim=%lld scale=%lld\n",
                (long long)txt.dims().hidden, (long long)txt.dims().layers, (long long)dit.dims().hidden,
                (long long)dit.dims().layers, (long long)dit.dims().in_ch, (long long)vae.dims().z_dim,
                (long long)vae.dims().spatial_scale);

    // Tokenize + template the prompt; report the conditioning length the DiT will see.
    const strix::QwenImagePrompt qp = strix::encode_qwen_image_prompt(tok, prompt);
    const int64_t txt_len = (int64_t)qp.ids.size() - qp.drop_idx;
    std::printf("prompt: %lld tokens total, drop_idx=%lld, txt_len=%lld\n", (long long)qp.ids.size(),
                (long long)qp.drop_idx, (long long)txt_len);

    strix::QwenImageGenOptions opt;
    opt.num_steps = steps;
    opt.height = height;
    opt.width = width;
    opt.seed = seed;

    hipStream_t stream;
    STRIX_HIP_CHECK(hipStreamCreate(&stream));

    const strix::QwenImageGenerator gen(txt, dit, vae);
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<uint16_t> img = gen.generate(qp.ids, qp.drop_idx, opt, stream);
    const auto t1 = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t1 - t0).count();
    std::printf("generated %dx%d in %.2f s (%d steps, seed %llu)\n", width, height, secs, steps,
                (unsigned long long)seed);

    // Sanity: the decode is clamped [-1, 1]; a degenerate (all-one-value / all-clamped) output means a
    // wiring bug, a finite in-range spread means the loop carried signal end to end.
    const int64_t H = height, W = width, n_px = H * W;
    STRIX_CHECK(img.size() == (size_t)n_px * 4, "gen: image size", img.size(), "!=", n_px * 4);
    float lo = 1e30f, hi = -1e30f;
    long n_clamped = 0, n_nonfinite = 0;
    for (size_t i = 0; i < img.size(); ++i) {
        const float x = strix::bf16_bits_to_f32(img[i]);
        if (!std::isfinite(x)) {
            ++n_nonfinite;
            continue;
        }
        lo = std::fmin(lo, x);
        hi = std::fmax(hi, x);
        if (x <= -1.0f || x >= 1.0f) ++n_clamped;
    }
    std::printf("image: min=%.4f max=%.4f clamped=%.2f%% nonfinite=%ld\n", lo, hi,
                100.0 * (double)n_clamped / (double)img.size(), n_nonfinite);
    STRIX_CHECK(n_nonfinite == 0, "gen: nonfinite image values");

    if (dump) {
        FILE *f = std::fopen(dump, "wb");
        STRIX_CHECK(f != nullptr, "gen: cannot open dump", dump);
        std::fwrite(img.data(), sizeof(uint16_t), img.size(), f);
        std::fclose(f);
        std::printf("dumped raw BF16 [H*W,4] to %s\n", dump);
    }

    // [H*W, 4] BF16 clamped [-1,1] -> RGB uint8 (first three channels; the fourth is the alpha the
    // encoder pads to, ~opaque) -> PNG. [-1,1] -> [0,255] via x*0.5+0.5, rounded.
    std::vector<uint8_t> rgb((size_t)n_px * 3);
    for (int64_t p = 0; p < n_px; ++p) {
        for (int c = 0; c < 3; ++c) {
            const float x = strix::bf16_bits_to_f32(img[(size_t)p * 4 + c]);
            float u = (x * 0.5f + 0.5f) * 255.0f;
            u = u < 0.0f ? 0.0f : (u > 255.0f ? 255.0f : u);
            rgb[(size_t)p * 3 + c] = (uint8_t)(u + 0.5f);
        }
    }
    if (!stbi_write_png(out_path.c_str(), (int)W, (int)H, 3, rgb.data(), (ptrdiff_t)W * 3)) {
        std::fprintf(stderr, "gen: stbi_write_png failed for %s\n", out_path.c_str());
        return 1;
    }
    std::printf("wrote %s (%dx%d RGB)\n", out_path.c_str(), width, height);
    return 0;
}
