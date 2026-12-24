#include "formats/convert_ltx2.hpp"

#include "tools/convert_common.hpp"

// convert_ltx2: LTX-2.5 Diffusers checkpoint -> ltx2_{dit,txt,conn,vae,avae,voc,dur}.faf.
// See formats/convert_ltx2.hpp for the layout contract and the index-driven shard selection.

int main(int argc, char **argv) {
    strix::ConvertOptions o;
    bool plan = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&](const char *f) {
            STRIX_CHECK(i + 1 < argc, f, " needs a value");
            return std::string(argv[++i]);
        };
        if (a == "--src") o.src_dir = value("--src");
        else if (a == "--out") o.out_dir = value("--out");
        else if (a == "--plan") plan = true;
        else {
            std::fprintf(stderr, "usage: convert_ltx2 --src DIR [--out DIR] [--plan]\n");
            return 2;
        }
    }
    STRIX_CHECK(!o.src_dir.empty() && (plan || !o.out_dir.empty()), "convert_ltx2: --src and (unless --plan) --out");
    o.plan_only = plan;
    try {
        const strix::Ltx2Result r = strix::convert_ltx2(o);
        std::printf("convert_ltx2: %zu tensors, %.2f GB src -> %.2f GB out in %.1fs\n", r.tensors,
                    r.source_bytes / 1e9, r.output_bytes / 1e9, r.seconds);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "convert_ltx2: %s\n", e.what());
        return 1;
    }
}
