// In-process test of the video-generation backend (serve/video_backend.hpp's make_wan_video_gen_backend):
// builds the Wan2.2-TI2V-5B stack (sentencepiece tokenizer + UMT5 + DiT + VAE), renders a tiny GIF
// through the HTTP layer's entry point (VideoGen::generate_gif), and checks the GIF89a magic + that a bad
// request is rejected. This validates the backend wrapper (tokenizer -> UMT5 -> UniPC/DiT -> VAE -> GIF)
// without needing the LLM server running.
//
// Usage: test_wan_video_backend <tokenizer.json> <wan_txt.faf> <wan_dit.faf> <wan_vae.faf> [out.gif]

#include "serve/video_backend.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc < 5) {
        std::fprintf(stderr,
                     "usage: test_wan_video_backend <tokenizer.json> <wan_txt.faf> <wan_dit.faf> <wan_vae.faf> "
                     "[out.gif]\n");
        return 2;
    }
    const std::string tok = argv[1], txt = argv[2], dit = argv[3], vae = argv[4];
    auto backend = strix::make_wan_video_gen_backend(tok, txt, dit, vae);
    std::printf("backend: %s\n", backend->describe().c_str());

    // Bad requests must throw: empty prompt, and a width that isn't a multiple of the VAE spatial scale.
    int rejected = 0;
    try {
        strix::VideoGenRequest bad;
        bad.prompt = "";
        backend->generate_gif(bad);
    } catch (const std::exception &) { ++rejected; }
    try {
        strix::VideoGenRequest bad;
        bad.prompt = "x";
        bad.width = 100;  // not a multiple of 16
        backend->generate_gif(bad);
    } catch (const std::exception &) { ++rejected; }
    try {
        strix::VideoGenRequest bad;
        bad.prompt = "x";
        bad.guidance_scale = 0.5;  // CFG scale must be >= 1
        backend->generate_gif(bad);
    } catch (const std::exception &) { ++rejected; }
    std::printf("rejections (expect 3): %d\n", rejected);
    if (rejected != 3) return 1;

    strix::VideoGenRequest req;
    req.prompt = "A red fox running through a snowy forest at dawn";
    req.width = (argc > 7) ? std::atoi(argv[7]) : 256;
    req.height = (argc > 8) ? std::atoi(argv[8]) : 256;
    req.num_frames = 5;
    req.steps = (argc > 6) ? std::atoi(argv[6]) : 4;
    req.seed = 1234;
    req.fps = 8;
    const std::vector<uint8_t> gif = backend->generate_gif(req);

    // GIF89a magic: "GIF89a" (47 49 46 38 39 61).
    static const char magic[6] = {'G', 'I', 'F', '8', '9', 'a'};
    if (gif.size() < 6 || std::memcmp(gif.data(), magic, 6) != 0) {
        std::fprintf(stderr, "test_wan_video_backend: bad GIF (size %zu)\n", gif.size());
        return 1;
    }
    std::printf("generated GIF %zu bytes, magic ok\n", gif.size());

    // CFG path: guidance_scale > 1 encodes the negative prompt through UMT5 and runs a second DiT
    // forward per step; the serve stack must produce a valid GIF through that path too.
    strix::VideoGenRequest cfgreq = req;
    cfgreq.guidance_scale = 5.0;
    cfgreq.negative_prompt = "";  // the pipeline's default negative prompt
    const std::vector<uint8_t> gif_cfg = backend->generate_gif(cfgreq);
    if (gif_cfg.size() < 6 || std::memcmp(gif_cfg.data(), magic, 6) != 0) {
        std::fprintf(stderr, "test_wan_video_backend: bad CFG GIF (size %zu)\n", gif_cfg.size());
        return 1;
    }
    std::printf("generated CFG GIF %zu bytes, magic ok\n", gif_cfg.size());

    if (argc > 5) {
        std::FILE *f = std::fopen(argv[5], "wb");
        if (f) {
            std::fwrite(gif.data(), 1, gif.size(), f);
            std::fclose(f);
            std::printf("wrote %s\n", argv[5]);
        }
    }
    std::printf("test_wan_video_backend: PASS\n");
    return 0;
}
