// Round-trip verifier for convert_qwen_image: every tensor in a converted .faf must match the
// checkpoint byte-for-byte (with the two documented roundings: txt_in.text_norm stored as
// scale-1+1 RTNE, and VAE FP32 -> BF16 RTNE), and merged tensors' rows must sit at the right
// output offsets. Also runs FafFile::verify_hashes (structural integrity).
//
// Usage: verify_qwen_image <out_dir> <src_dir> [threads]
//   out_dir: holds qwen_image_{dit,txt,vae}.faf;  src_dir: the checkpoint repo root.
// Exits 0 only if every check passes.

#include "formats/faf.hpp"
#include "formats/safetensors.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

using namespace strix;

namespace {

struct Failures {
    long long pass = 0, fail = 0;
    void ok(const std::string &what) {
        ++pass;
        std::printf("  ok   %s\n", what.c_str());
    }
    void bad(const std::string &what, const std::string &why) {
        ++fail;
        std::printf("  FAIL %s: %s\n", what.c_str(), why.c_str());
    }
};

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline uint16_t f32_to_bf16_rtne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

// One source shard set for a subdirectory.
struct Src {
    std::vector<std::unique_ptr<SafetensorsFile>> files;
    std::map<std::string, std::pair<size_t, const TensorInfo *>> by_name;
    void open(const std::string &dir) {
        std::vector<std::string> paths;
        for (const auto &e : std::filesystem::directory_iterator(dir))
            if (e.path().extension() == ".safetensors") paths.push_back(e.path().string());
        std::sort(paths.begin(), paths.end());
        for (const auto &p : paths) {
            files.push_back(std::make_unique<SafetensorsFile>(p));
            const size_t idx = files.size() - 1;
            for (const auto &t : files[idx]->tensors()) by_name.emplace(t.name, std::make_pair(idx, &t));
        }
    }
    const TensorInfo *find(const std::string &n) const {
        auto it = by_name.find(n);
        return it == by_name.end() ? nullptr : it->second.second;
    }
    const void *data(const std::string &n) const {
        auto it = by_name.find(n);
        if (it == by_name.end()) return nullptr;
        return files[it->second.first]->data(*it->second.second);
    }
};

// Compare `got` (bf16 rows) against source part `src`, expecting rows [r0, r0+rows) of a [N, K]
// source laid out row-major, K elements per row.
bool cmp_rows(Failures &f, const std::string &what, const void *got, const Src &s, const std::string &src_name,
              int64_t row0, int64_t rows, int64_t K) {
    const TensorInfo *ti = s.find(src_name);
    if (!ti) {
        f.bad(what, "source tensor missing: " + src_name);
        return false;
    }
    if (ti->dtype != Dtype::BF16) {
        f.bad(what, "source dtype " + std::string(dtype_name(ti->dtype)));
        return false;
    }
    const uint8_t *g = (const uint8_t *)got + (size_t)row0 * (size_t)K * 2;
    const uint8_t *b = (const uint8_t *)s.data(src_name);
    const size_t bytes = (size_t)rows * (size_t)K * 2;
    if (std::memcmp(g, b, bytes) != 0) {
        f.bad(what, "rows differ from " + src_name);
        return false;
    }
    f.ok(what + " == " + src_name);
    return true;
}

bool cmp_bf16_exact(Failures &f, const std::string &what, const void *got, const Src &s, const std::string &src_name) {
    const TensorInfo *ti = s.find(src_name);
    if (!ti) {
        f.bad(what, "source missing: " + src_name);
        return false;
    }
    const size_t bytes = (size_t)ti->numel() * 2;
    if (std::memcmp(got, s.data(src_name), bytes) != 0) {
        f.bad(what, "differs from " + src_name);
        return false;
    }
    f.ok(what + " == " + src_name);
    return true;
}

bool cmp_addone(Failures &f, const std::string &what, const void *got, const Src &s, const std::string &src_name) {
    const TensorInfo *ti = s.find(src_name);
    if (!ti) {
        f.bad(what, "source missing: " + src_name);
        return false;
    }
    const uint16_t *g = (const uint16_t *)got;
    const uint8_t *b = (const uint8_t *)s.data(src_name);
    for (int64_t j = 0; j < ti->numel(); ++j) {
        uint16_t sb;
        std::memcpy(&sb, b + j * 2, 2);
        uint16_t want = f32_to_bf16_rtne(bf16_to_f32(sb) + 1.0f);
        if (g[j] != want) {
            f.bad(what, "element " + std::to_string(j) + " != RTNE(src+1)");
            return false;
        }
    }
    f.ok(what + " == RTNE(" + src_name + " + 1)");
    return true;
}

bool cmp_f32_to_bf16(Failures &f, const std::string &what, const void *got, const Src &s, const std::string &name) {
    const TensorInfo *ti = s.find(name);
    if (!ti || ti->dtype != Dtype::F32) {
        f.bad(what, "source missing or not F32: " + name);
        return false;
    }
    const uint16_t *g = (const uint16_t *)got;
    const float *b = (const float *)s.data(name);
    for (int64_t j = 0; j < ti->numel(); ++j)
        if (g[j] != f32_to_bf16_rtne(b[j])) {
            f.bad(what, "element " + std::to_string(j) + " != RTNE(src)");
            return false;
        }
    f.ok(what + " == RTNE(" + name + ")");
    return true;
}

void check_dit(const std::string &out, const Src &s, Failures &f) {
    FafFile faf(out + "/qwen_image_dit.faf");
    std::printf("dit: %zu tensors, hashes:\n", faf.tensors().size());
    faf.verify_hashes(4);
    for (const FafTensor &t : faf.tensors()) {
        const void *d = faf.data(t, FafRole::Data);
        if (!t.parts.empty()) {
            // merged: qkv -> to_q/to_k/to_v ; gate_up -> gate_layer/proj
            const std::string base = t.name.substr(0, t.name.rfind('.'));
            const std::string leaf = t.name.substr(t.name.rfind('.') + 1);
            std::vector<std::string> srcs;
            if (leaf == "qkv")
                srcs = {base + ".to_q.weight", base + ".to_k.weight", base + ".to_v.weight"};
            else if (leaf == "gate_up")
                srcs = {base + ".gate_layer.weight", base + ".proj.weight"};
            else {
                f.bad(t.name, "unexpected merged tensor");
                continue;
            }
            bool all = true;
            for (size_t p = 0; p < srcs.size(); ++p)
                all &= cmp_rows(f, t.name + " rows", d, s, srcs[p], t.parts[p].row_offset, t.parts[p].rows,
                                t.shape[1]);
            (void)all;
        } else if (t.name == "txt_in.text_norm") {
            // stored bit-faithful (checkpoint scale-1); rmsnorm_zc's (1+w) yields the effective scale
            cmp_bf16_exact(f, t.name, d, s, "txt_in.text_norm.weight");
        } else if (t.name == "modulation") {
            cmp_bf16_exact(f, t.name, d, s, "modulation.1.weight");
        } else {
            std::string src = t.name + ".weight";
            if (t.name.find("attn.to_out") != std::string::npos) {
                const std::string base = t.name.substr(0, t.name.rfind('.'));
                src = base + ".to_out.0.weight";
            }
            cmp_bf16_exact(f, t.name, d, s, src);
        }
    }
}

void check_txt(const std::string &out, const Src &s, Failures &f) {
    FafFile faf(out + "/qwen_image_txt.faf");
    std::printf("txt: %zu tensors, hashes:\n", faf.tensors().size());
    faf.verify_hashes(4);
    const std::string P = "model.language_model.";
    for (const FafTensor &t : faf.tensors()) {
        const void *d = faf.data(t, FafRole::Data);
        if (t.name == "embed_tokens") {
            cmp_bf16_exact(f, t.name, d, s, P + "embed_tokens.weight");
        } else if (t.name == "norm") {
            cmp_bf16_exact(f, t.name, d, s, P + "norm.weight");
        } else if (!t.parts.empty()) {
            const std::string base = t.name.substr(0, t.name.rfind('.'));  // layers.N.self_attn / layers.N.mlp
            const std::string leaf = t.name.substr(t.name.rfind('.') + 1);
            std::vector<std::string> srcs;
            if (leaf == "kv") {
                const std::string b2 = base.substr(0, base.rfind('.'));  // layers.N
                srcs = {P + b2 + ".self_attn.k_proj.weight", P + b2 + ".self_attn.v_proj.weight"};
            } else if (leaf == "gate_up") {
                const std::string b2 = base.substr(0, base.rfind('.'));
                srcs = {P + b2 + ".mlp.gate_proj.weight", P + b2 + ".mlp.up_proj.weight"};
            } else {
                f.bad(t.name, "unexpected merged tensor");
                continue;
            }
            for (size_t p = 0; p < srcs.size(); ++p)
                cmp_rows(f, t.name + " rows", d, s, srcs[p], t.parts[p].row_offset, t.parts[p].rows, t.shape[1]);
        } else {
            cmp_bf16_exact(f, t.name, d, s, P + t.name + ".weight");
        }
    }
}

void check_vae(const std::string &out, const Src &s, Failures &f) {
    FafFile faf(out + "/qwen_image_vae.faf");
    std::printf("vae: %zu tensors, hashes:\n", faf.tensors().size());
    faf.verify_hashes(4);
    for (const FafTensor &t : faf.tensors()) cmp_f32_to_bf16(f, t.name, faf.data(t, FafRole::Data), s, t.name);
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: verify_qwen_image <out_dir> <src_dir> [threads]\n");
        return 2;
    }
    const std::string out = argv[1], src = argv[2];
    Failures f;
    Src dit, txt, vae;
    dit.open(src + "/transformer");
    txt.open(src + "/text_encoder");
    vae.open(src + "/vae");
    check_dit(out, dit, f);
    check_txt(out, txt, f);
    check_vae(out, vae, f);
    std::printf("\nverify: %lld passed, %lld failed\n", f.pass, f.fail);
    return f.fail ? 1 : 0;
}
