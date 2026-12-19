#include "formats/convert_wan.hpp"

#include "common/check.hpp"
#include "formats/faf.hpp"
#include "formats/safetensors.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace strix {
namespace {

using Clock = std::chrono::steady_clock;

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline uint16_t f32_to_bf16_rtne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

// All *.safetensors of one subdirectory, mmap'd; name -> (file, info). Same convention as the image
// converter (duplicated here so the two converters stay independent).
struct ShardSet {
    std::vector<std::unique_ptr<SafetensorsFile>> files;
    std::map<std::string, std::pair<size_t, const TensorInfo *>> by_name;
    uint64_t bytes = 0;

    static ShardSet open(const std::string &dir, FILE *log) {
        ShardSet s;
        std::vector<std::string> paths;
        for (const auto &e : std::filesystem::directory_iterator(dir))
            if (e.path().extension() == ".safetensors") paths.push_back(e.path().string());
        std::sort(paths.begin(), paths.end());
        STRIX_CHECK(!paths.empty(), "convert_wan: no *.safetensors in '", dir, "'");
        for (const auto &p : paths) {
            s.files.push_back(std::make_unique<SafetensorsFile>(p));
            s.bytes += s.files.back()->file_size();
            const size_t idx = s.files.size() - 1;
            for (const auto &t : s.files[idx]->tensors()) {
                bool ok = s.by_name.emplace(t.name, std::make_pair(idx, &t)).second;
                STRIX_CHECK(ok, "convert_wan: duplicate tensor '", t.name, "' across shards in '", dir, "'");
            }
            if (log)
                std::fprintf(log, "  opened %s (%zu tensors)\n",
                             std::filesystem::path(p).filename().string().c_str(), s.files[idx]->tensors().size());
        }
        if (log)
            std::fprintf(log, "  %zu tensors, %.2f GB in %s\n", s.by_name.size(), s.bytes / 1e9, dir.c_str());
        return s;
    }
    const TensorInfo &need(const std::string &name) const {
        auto it = by_name.find(name);
        STRIX_CHECK(it != by_name.end(), "convert_wan: '", name, "' not found");
        return *it->second.second;
    }
    const void *data(const TensorInfo &ti, size_t file_idx) const {
        return files[file_idx]->data(ti);
    }
};

// Checkpoint tensor -> BF16 rows, name as-is, any rank. FP32 is converted (RTNE); BF16 is copied as-is.
struct Entry {
    FafTensor t;
    std::string src;
    size_t file_idx = 0;
    const TensorInfo *ti = nullptr;
    bool convert = true;  // true: F32->BF16; false: already BF16, copy
    std::vector<uint8_t> staged;
};

Entry f32_entry(const ShardSet &s, const std::string &name) {
    auto it = s.by_name.find(name);
    STRIX_CHECK(it != s.by_name.end(), "convert_wan: '", name, "' not found");
    const TensorInfo &ti = *it->second.second;
    STRIX_CHECK(ti.dtype == Dtype::F32 || ti.dtype == Dtype::BF16,
                "convert_wan: '", name, "' is ", dtype_name(ti.dtype), ", expected F32 or BF16");
    Entry e;
    e.t.name = name;
    e.t.encoding = FafEncoding::BF16;
    e.t.shape = ti.shape;
    e.src = name;
    e.file_idx = it->second.first;
    e.ti = &ti;
    e.convert = (ti.dtype == Dtype::F32);
    return e;
}

void fill_and_write(const ShardSet &s, FafWriter &w, size_t i, Entry &e) {
    const TensorInfo &ti = *e.ti;
    if (!e.convert) {  // already BF16: copy the rows verbatim
        w.write(i, FafRole::Data, s.data(ti, e.file_idx), e.t.numel() * 2);
        return;
    }
    e.staged.resize((size_t)e.t.numel() * 2);
    const float *src = (const float *)s.data(ti, e.file_idx);
    uint16_t *out = (uint16_t *)e.staged.data();
    for (size_t j = 0; j < e.t.numel(); ++j) out[j] = f32_to_bf16_rtne(src[j]);
    w.write(i, FafRole::Data, e.staged.data(), e.t.numel() * 2);
    e.staged.clear();
    e.staged.shrink_to_fit();
}

std::string join_i64(const std::vector<int64_t> &v) {
    std::string out;
    for (size_t i = 0; i < v.size(); ++i) {
        out += std::to_string(v[i]);
        if (i + 1 < v.size()) out += ',';
    }
    return out;
}
std::string join_doubles(const std::vector<double> &v) {
    std::string out;
    char buf[32];
    for (size_t i = 0; i < v.size(); ++i) {
        std::snprintf(buf, sizeof(buf), "%.6g", v[i]);
        if (i) out += ',';
        out += buf;
    }
    return out;
}

void write_faf(const std::string &path, const std::map<std::string, std::string> &meta, ShardSet &shards,
               std::vector<Entry> &entries, FILE *log, uint64_t *out_bytes, size_t *n_tensors) {
    std::vector<FafTensor> tensors;
    for (const auto &e : entries) tensors.push_back(e.t);
    FafWriter w(path, meta, tensors);
    for (size_t i = 0; i < entries.size(); ++i) fill_and_write(shards, w, i, entries[i]);
    w.finish();
    if (out_bytes) *out_bytes += w.file_bytes();
    if (n_tensors) *n_tensors += entries.size();
    if (log) std::fprintf(log, "  wrote %s: %zu tensors, %.2f GB\n", path.c_str(), entries.size(),
                          w.file_bytes() / 1e9);
}

}  // namespace

WanResult convert_wan(const ConvertOptions &opt, const WanConfig &cfg) {
    const auto t0 = Clock::now();
    FILE *log = nullptr;
    if (const char *lp = getenv("CONVERT_LOG")) log = std::fopen(lp, "w");
    WanResult res;
    if (!opt.plan_only && !opt.out_dir.empty()) std::filesystem::create_directories(opt.out_dir);

    // ---- DiT ----
    {
        ShardSet s = ShardSet::open(opt.src_dir + "/transformer", log);
        std::vector<Entry> entries;
        for (const auto &[name, _] : s.by_name) entries.push_back(f32_entry(s, name));
        std::sort(entries.begin(), entries.end(), [](const Entry &a, const Entry &b) { return a.t.name < b.t.name; });
        if (opt.plan_only) {
            if (log) std::fprintf(log, "plan wan_dit: %zu tensors\n", entries.size());
        } else {
            std::map<std::string, std::string> meta = {
                {"model", "Wan2.2-TI2V-5B WanTransformer3DModel"},
                {"layers", std::to_string(cfg.dit_layers)},
                {"hidden", std::to_string(cfg.dit_hidden)},
                {"heads", std::to_string(cfg.dit_heads)},
                {"head_dim", std::to_string(cfg.dit_head_dim)},
                {"ffn", std::to_string(cfg.dit_ffn)},
                {"in_ch", std::to_string(cfg.dit_in_ch)},
                {"text_dim", std::to_string(cfg.dit_text_dim)},
                {"freq_dim", std::to_string(cfg.dit_freq_dim)},
                {"rope_max_seq_len", std::to_string(cfg.dit_rope_max)},
                {"patch", join_i64({cfg.dit_patch_t, cfg.dit_patch_h, cfg.dit_patch_w})},
                {"eps", std::to_string(cfg.dit_eps)},
                {"dtype_note", "checkpoint FP32 stored as BF16 rows (RTNE); names as-is, no fusions"},
            };
            res.dit_path = opt.out_dir + "/wan_dit.faf";
            uint64_t ob = 0;
            size_t nt = 0;
            write_faf(res.dit_path, meta, s, entries, log, &ob, &nt);
            res.tensors += nt;
            res.source_bytes += s.bytes;
            res.output_bytes += ob;
        }
    }

    // ---- VAE ----
    {
        ShardSet s = ShardSet::open(opt.src_dir + "/vae", log);
        std::vector<Entry> entries;
        for (const auto &[name, _] : s.by_name) entries.push_back(f32_entry(s, name));
        std::sort(entries.begin(), entries.end(), [](const Entry &a, const Entry &b) { return a.t.name < b.t.name; });
        if (!opt.plan_only) {
            std::map<std::string, std::string> meta = {
                {"model", "Wan2.2-TI2V-5B AutoencoderKLWan"},
                {"z_dim", std::to_string(cfg.vae_z_dim)},
                {"spatial_scale", std::to_string(cfg.vae_spatial)},
                {"temporal_scale", std::to_string(cfg.vae_temporal)},
                {"base_dim", std::to_string(cfg.vae_base)},
                {"decoder_base_dim", std::to_string(cfg.vae_dec_base)},
                {"dim_mult", join_i64(cfg.vae_dim_mult)},
                {"num_res_blocks", std::to_string(cfg.vae_num_res)},
                {"in_ch", std::to_string(cfg.vae_in_ch)},
                {"latents_mean", join_doubles(cfg.latents_mean)},
                {"latents_std", join_doubles(cfg.latents_std)},
                {"dtype_note", "checkpoint FP32 stored as BF16 rows (RTNE); names as-is"},
            };
            res.vae_path = opt.out_dir + "/wan_vae.faf";
            uint64_t ob = 0;
            size_t nt = 0;
            write_faf(res.vae_path, meta, s, entries, log, &ob, &nt);
            res.tensors += nt;
            res.source_bytes += s.bytes;
            res.output_bytes += ob;
        }
    }

    // ---- Text encoder (UMT5) ----
    {
        ShardSet s = ShardSet::open(opt.src_dir + "/text_encoder", log);
        std::vector<Entry> entries;
        for (const auto &[name, _] : s.by_name) entries.push_back(f32_entry(s, name));
        std::sort(entries.begin(), entries.end(), [](const Entry &a, const Entry &b) { return a.t.name < b.t.name; });
        if (!opt.plan_only) {
            std::map<std::string, std::string> meta = {
                {"model", "Wan2.2-TI2V-5B UMT5-XXL text encoder"},
                {"dtype_note", "checkpoint FP32 stored as BF16 rows (RTNE); names as-is"},
            };
            res.txt_path = opt.out_dir + "/wan_txt.faf";
            uint64_t ob = 0;
            size_t nt = 0;
            write_faf(res.txt_path, meta, s, entries, log, &ob, &nt);
            res.tensors += nt;
            res.source_bytes += s.bytes;
            res.output_bytes += ob;
        }
    }

    res.seconds = std::chrono::duration<double>(Clock::now() - t0).count();
    if (log) {
        std::fprintf(log, "convert_wan done: %zu tensors, %.2f GB src -> %.2f GB out in %.1fs\n", res.tensors,
                     res.source_bytes / 1e9, res.output_bytes / 1e9, res.seconds);
        std::fclose(log);
    }
    return res;
}

}  // namespace strix
