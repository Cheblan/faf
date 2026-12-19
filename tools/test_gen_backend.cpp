// In-process test of the image-generation backend (serve/gen_backend.hpp's make_qwen_image_gen_backend):
// builds the Qwen-Image-2.1 stack, renders a small image through the HTTP layer's entry point
// (ImageGen::generate_png), and checks the PNG magic + that a bad request is rejected. This validates the
// backend wrapper + the PNG-to-memory encode without needing the LLM server running.
//
// Usage: test_gen_backend <tokenizer.json> <txt.faf> <dit.faf> <vae.faf> [out.png]

#include "serve/gen_backend.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: test_gen_backend <tokenizer.json> <txt.faf> <dit.faf> <vae.faf> [out.png]\n");
        return 2;
    }
    const std::string tok = argv[1], txt = argv[2], dit = argv[3], vae = argv[4];
    auto backend = strix::make_qwen_image_gen_backend(tok, txt, dit, vae);
    std::printf("backend: %s\n", backend->describe().c_str());

    // A bad request must throw (empty prompt), and an out-of-range size must throw.
    int rejected = 0;
    try {
        strix::ImageGenRequest bad;
        bad.prompt = "";
        backend->generate_png(bad);
    } catch (const std::exception &) { ++rejected; }
    try {
        strix::ImageGenRequest bad;
        bad.prompt = "x";
        bad.height = 100;  // not a multiple of 16
        backend->generate_png(bad);
    } catch (const std::exception &) { ++rejected; }
    std::printf("rejections (expect 2): %d\n", rejected);
    if (rejected != 2) return 1;

    strix::ImageGenRequest req;
    req.prompt = "A red fox in a snowy forest";
    req.steps = 8;
    req.height = 256;
    req.width = 256;
    req.seed = 1234;
    const std::vector<uint8_t> png = backend->generate_png(req);

    // PNG magic: 89 50 4E 47 0D 0A 1A 0A.
    static const uint8_t magic[8] = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};
    if (png.size() < 8 || std::memcmp(png.data(), magic, 8) != 0) {
        std::fprintf(stderr, "test_gen_backend: bad PNG (size %zu)\n", png.size());
        return 1;
    }
    std::printf("generated PNG %zu bytes, magic ok\n", png.size());
    if (argc > 5) {
        std::FILE *f = std::fopen(argv[5], "wb");
        if (f) {
            std::fwrite(png.data(), 1, png.size(), f);
            std::fclose(f);
            std::printf("wrote %s\n", argv[5]);
        }
    }
    std::printf("test_gen_backend: PASS\n");
    return 0;
}
