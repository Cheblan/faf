// Parity debugging: dump one tensor from a .faf to a raw .bin (BF16 -> uint16 bits, F32 -> float32),
// printing its recorded shape/encoding, so tools/cmp can compare .faf contents against the source
// checkpoint element-for-element. usage: dump_flux2_tensor <file.faf> <tensor name> <out.bin>

#include "formats/faf.hpp"

#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: dump_flux2_tensor <file.faf> <tensor> <out.bin>\n");
        return 2;
    }
    try {
        strix::FafFile f(argv[1]);
        const strix::FafTensor *t = f.find(argv[2]);
        if (t == nullptr) {
            std::fprintf(stderr, "dump_flux2_tensor: no tensor '%s' in %s\n", argv[2], argv[1]);
            return 1;
        }
        std::printf("%s: enc=%d shape=", argv[2], (int)t->encoding);
        for (int64_t d : t->shape) std::printf("%lld ", (long long)d);
        std::printf(" parts=%zu\n", t->parts.size());
        for (const auto &p : t->parts)
            std::printf("  part src='%s' row_offset=%lld rows=%lld\n", p.source.c_str(), (long long)p.row_offset,
                        (long long)p.rows);
        const int es = t->encoding == strix::FafEncoding::BF16 ? 2
                       : t->encoding == strix::FafEncoding::F32 ? 4
                                                               : 0;
        if (es == 0) {
            std::fprintf(stderr, "dump_flux2_tensor: encoding %d not raw (BF16/F32)\n", (int)t->encoding);
            return 1;
        }
        const void *p = f.data(*t, strix::FafRole::Data);
        FILE *out = std::fopen(argv[3], "wb");
        if (out == nullptr) {
            std::fprintf(stderr, "dump_flux2_tensor: cannot open %s\n", argv[3]);
            return 1;
        }
        const size_t bytes = (size_t)t->numel() * (size_t)es;
        if (std::fwrite(p, 1, bytes, out) != bytes) {
            std::fprintf(stderr, "dump_flux2_tensor: short write\n");
            return 1;
        }
        std::fclose(out);
        std::printf("wrote %s (%zu bytes)\n", argv[3], bytes);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "dump_flux2_tensor: %s\n", e.what());
        return 1;
    }
}
