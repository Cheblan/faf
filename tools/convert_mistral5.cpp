#include "formats/convert_mistral5.hpp"

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>

int main(int argc, char **argv) {
    faf::Mistral5ConvertOptions opt;
    std::string pos[2];
    int n_pos = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) {
            opt.threads = std::atoi(argv[++i]);
        } else if (a == "--max-blocks" && i + 1 < argc) {
            opt.max_blocks = std::atoi(argv[++i]);
        } else if (a == "--base-faf" && i + 1 < argc) {
            opt.base_faf_path = argv[++i];
        } else if (a == "--prebuilt-ht4" && i + 1 < argc) {
            opt.prebuilt_ht4_dir = argv[++i];
        } else if (a == "--prebuilt-ht3-experts" && i + 1 < argc) {
            opt.prebuilt_ht3_experts_dir = argv[++i];
        } else if (a == "--q8-embeddings") {
            opt.q8_embeddings = true;
        } else if (a == "--vision") {
            opt.vision = true;
        } else if (!a.empty() && a[0] != '-' && n_pos < 2) {
            pos[n_pos++] = a;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            return 2;
        }
    }
    if (!opt.base_faf_path.empty()) {
        if (n_pos == 1) opt.out_path = pos[0];
        else if (n_pos == 2) {
            opt.checkpoint_dir = pos[0];
            opt.out_path = pos[1];
        }
    } else if (n_pos == 2) {
        opt.checkpoint_dir = pos[0];
        opt.out_path = pos[1];
    }
    if (opt.out_path.empty() || (opt.base_faf_path.empty() && opt.checkpoint_dir.empty())) {
        std::fprintf(stderr,
                     "Usage: %s <checkpoint_dir> <out.faf> [--threads N] [--max-blocks N] [--prebuilt-ht4 <dir>] "
                     "[--prebuilt-ht3-experts <dir>] [--q8-embeddings] [--vision]\n"
                     "   or: %s --base-faf <base.faf> <out.faf> --prebuilt-ht3-experts <dir> [--max-blocks N]\n",
                     argv[0], argv[0]);
        return 2;
    }
    try {
        auto res = faf::convert_mistral5(opt);
        std::printf("Done: %zu tensors, %.2f GiB (%llu bytes)\n", res.tensors,
                    static_cast<double>(res.file_bytes) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<unsigned long long>(res.file_bytes));
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
