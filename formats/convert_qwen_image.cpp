#include "formats/convert_qwen_image.hpp"

#include "common/check.hpp"
#include "formats/faf.hpp"
#include "formats/merge_plan.hpp"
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

// ---- BF16 helpers -----------------------------------------------------------

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Round-to-nearest-even f32 -> bf16 (the checkpoint's own rounding on save).
inline uint16_t f32_to_bf16_rtne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

// ---- shard set --------------------------------------------------------------

// All *.safetensors of one subdirectory, opened mmap'd; name -> (file, info).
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
        STRIX_CHECK(!paths.empty(), "convert: no *.safetensors in '", dir, "'");
        for (const auto &p : paths) {
            s.files.push_back(std::make_unique<SafetensorsFile>(p));
            s.bytes += s.files.back()->file_size();
            const size_t idx = s.files.size() - 1;
            for (const auto &t : s.files[idx]->tensors()) {
                bool ok = s.by_name.emplace(t.name, std::make_pair(idx, &t)).second;
                STRIX_CHECK(ok, "convert: duplicate tensor '", t.name, "' across shards in '", dir, "'");
            }
            if (log) std::fprintf(log, "  opened %s (%zu tensors)\n", std::filesystem::path(p).filename().string().c_str(),
                                  s.files[idx]->tensors().size());
        }
        if (log) std::fprintf(log, "  %zu tensors, %.2f GB in %s\n", s.by_name.size(), s.bytes / 1e9, dir.c_str());
        return s;
    }

    const TensorInfo *find(const std::string &name) const {
        auto it = by_name.find(name);
        return it == by_name.end() ? nullptr : it->second.second;
    }
    const TensorInfo &need(const std::string &name, Dtype want) const {
        auto it = by_name.find(name);
        STRIX_CHECK(it != by_name.end(), "convert: '", name, "' not found");
        const TensorInfo &ti = *it->second.second;
        STRIX_CHECK(ti.dtype == want, "convert: '", name, "' is ", dtype_name(ti.dtype), ", expected ",
                    dtype_name(want));
        return ti;
    }
    const void *data(const std::string &name) const {
        auto it = by_name.find(name);
        STRIX_CHECK(it != by_name.end(), "convert: '", name, "' not found");
        const void *p = files[it->second.first]->data(*it->second.second);
        if (getenv("QIT_DEBUG")) {
            const TensorInfo &ti = *it->second.second;
            std::fprintf(stderr,
                         "[dbg] data %s: file=%s off=%zu len=%zu -> %p\n", name.c_str(),
                         files[it->second.first]->path().c_str(), (size_t)ti.byte_offset, (size_t)ti.byte_length, p);
        }
        return p;
    }
};

// ---- output entries ---------------------------------------------------------

struct Entry {
    FafTensor t;
    std::vector<std::string> sources;  // checkpoint tensor names (parts order)
    enum Kind { Direct, Merge, AddOneBF16, F32ToBF16 } kind = Direct;
    std::vector<uint8_t> staged;  // Merge / AddOneBF16 / F32ToBF16: allocated lazily in
                                  // fill_and_write, freed right after the pwrite (peak = one tensor)
    int64_t K = 0;                // Merge: shared K (for row copies)
};

// Exact BF16 copy, optional rename. Shape validated 2D [N, K] or 1D.
// Whole-tensor copies carry NO parts (the vision.faf convention: parts are for row-merged
// tensors only; validate_record accepts empty parts, and rejects partial row coverage).
Entry direct_entry(const ShardSet &s, const std::string &src, const std::string &out) {
    const TensorInfo &ti = s.need(src, Dtype::BF16);
    Entry e;
    e.t.name = out;
    e.t.encoding = FafEncoding::BF16;
    e.t.shape = ti.shape;
    STRIX_CHECK(ti.shape.size() == 1 || ti.shape.size() == 2, "convert: '", src, "' rank ", ti.shape.size(),
                " (want 1D or 2D)");
    e.sources.push_back(src);
    e.kind = Entry::Direct;
    return e;
}

// Row-concatenated merge (merge_plan convention: parts in output-row order).
Entry merge_entry(const ShardSet &s, const std::string &out, const std::vector<std::string> &parts) {
    MergeGroup g;
    g.name = out;
    g.parts = parts;
    auto lookup = [&s](const std::string &n) { return s.find(n); };
    MergedLayout m = resolve_merge(g, lookup);
    Entry e;
    e.t.name = out;
    e.t.encoding = FafEncoding::BF16;
    e.t.shape = {m.rows, m.K};
    for (size_t p = 0; p < parts.size(); ++p) {
        FafPart fp;
        fp.source = parts[p];
        fp.row_offset = m.offset[p];
        fp.rows = m.part_rows[p];
        e.t.parts.push_back(fp);
        e.sources.push_back(parts[p]);
    }
    e.kind = Entry::Merge;
    e.K = m.K;
    return e;
}

// Zero-centered RMSNorm: store the EFFECTIVE scale (checkpoint holds scale - 1).
Entry addone_entry(const ShardSet &s, const std::string &src, const std::string &out) {
    const TensorInfo &ti = s.need(src, Dtype::BF16);
    STRIX_CHECK(ti.shape.size() == 1, "convert: '", src, "' must be 1D");
    Entry e;
    e.t.name = out;
    e.t.encoding = FafEncoding::BF16;
    e.t.shape = ti.shape;
    e.sources.push_back(src);
    e.kind = Entry::AddOneBF16;
    return e;
}

// FP32 checkpoint tensor -> BF16 rows (RTNE).
Entry f32_entry(const ShardSet &s, const std::string &name) {
    const TensorInfo &ti = s.need(name, Dtype::F32);
    Entry e;
    e.t.name = name;
    e.t.encoding = FafEncoding::BF16;
    e.t.shape = ti.shape;
    e.sources.push_back(name);
    e.kind = Entry::F32ToBF16;
    return e;
}

void fill_and_write(const ShardSet &s, FafWriter &w, size_t i, Entry &e) {
    const void *src = nullptr;
    switch (e.kind) {
    case Entry::Direct:
        src = s.data(e.sources[0]);
        break;
    case Entry::Merge: {
        e.staged.resize((size_t)e.t.numel() * 2);  // lazy: freed after the write
        size_t off = 0;
        for (size_t p = 0; p < e.sources.size(); ++p) {
            const size_t rows = (size_t)e.t.parts[p].rows;
            const size_t bytes = rows * (size_t)e.K * 2;
            const uint8_t *base = (const uint8_t *)s.data(e.sources[p]);
            if (getenv("QIT_DEBUG"))
                std::fprintf(stderr,
                             "[dbg] merge %s part[%zu] %s: base=%p rows=%zu K=%lld bytes=%zu\n", e.t.name.c_str(),
                             p, e.sources[p].c_str(), (const void *)base, rows, (long long)e.K, bytes);
            // Each part is a WHOLE [rows, K] tensor: its data starts at base. The part's
            // row_offset is output-side provenance (where the rows land in the merged tensor),
            // NOT a source offset - adding it here reads the neighbour tensor / past the mapping.
            std::memcpy(e.staged.data() + off, base, bytes);
            off += bytes;
        }
        src = e.staged.data();
        break;
    }
    case Entry::AddOneBF16: {
        e.staged.resize(e.t.numel() * 2);
        const uint8_t *base = (const uint8_t *)s.data(e.sources[0]);
        const size_t n = e.t.numel();
        uint16_t *out = (uint16_t *)e.staged.data();
        for (size_t j = 0; j < n; ++j) {
            uint16_t b;  // memcpy: the mmap offset may not be 2-byte aligned (UBSAN)
            std::memcpy(&b, base + j * 2, 2);
            out[j] = f32_to_bf16_rtne(bf16_to_f32(b) + 1.0f);
        }
        src = e.staged.data();
        break;
    }
    case Entry::F32ToBF16: {
        e.staged.resize(e.t.numel() * 2);
        const uint8_t *base = (const uint8_t *)s.data(e.sources[0]);
        const size_t n = e.t.numel();
        uint16_t *out = (uint16_t *)e.staged.data();
        for (size_t j = 0; j < n; ++j) {
            float f;  // memcpy: same alignment rationale
            std::memcpy(&f, base + j * 4, 4);
            out[j] = f32_to_bf16_rtne(f);
        }
        src = e.staged.data();
        break;
    }
    }
    w.write(i, FafRole::Data, src, e.t.numel() * 2);
    if (!e.staged.empty()) {
        e.staged.clear();
        e.staged.shrink_to_fit();  // peak anon stays at one tensor (~201 MB), not the whole file
    }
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

std::string shape_str(const std::vector<int64_t> &s) {
    std::string out = "[";
    for (size_t i = 0; i < s.size(); ++i) {
        if (i) out += ",";
        out += std::to_string(s[i]);
    }
    return out + "]";
}

// ---- the three files --------------------------------------------------------

std::vector<Entry> build_dit(const ShardSet &s, const QwenImageConfig &cfg, FILE *log) {
    std::vector<Entry> out;
    out.push_back(direct_entry(s, "img_in.weight", "img_in"));
    out.push_back(direct_entry(s, "txt_in.in_layer.weight", "txt_in.in_layer"));
    out.push_back(direct_entry(s, "txt_in.out_layer.weight", "txt_in.out_layer"));
    // text_norm is stored bit-faithful (checkpoint scale-1): the engine's rmsnorm_zc computes
    // (1 + w), so the as-stored value IS the effective scale. (An earlier pass pre-added 1 for a
    // "plain RMSNorm" kernel that does not exist in this engine - the trunk's norms are all
    // zero-centred.)
    out.push_back(direct_entry(s, "txt_in.text_norm.weight", "txt_in.text_norm"));
    out.push_back(direct_entry(s, "time_text_embed.timestep_embedder.linear_1.weight",
                               "time_text_embed.timestep_embedder.linear_1"));
    out.push_back(direct_entry(s, "time_text_embed.timestep_embedder.linear_2.weight",
                               "time_text_embed.timestep_embedder.linear_2"));
    out.push_back(direct_entry(s, "modulation.1.weight", "modulation"));
    out.push_back(direct_entry(s, "norm_out.linear.weight", "norm_out.linear"));
    out.push_back(direct_entry(s, "proj_out.weight", "proj_out"));

    // hidden size from img_in (rows), cross-checked against block 0.
    const TensorInfo &ii = s.need("img_in.weight", Dtype::BF16);
    STRIX_CHECK(ii.shape.size() == 2 && ii.shape[0] == cfg.dit_hidden, "convert: img_in is [", ii.shape[0], ",",
                ii.shape[1], "], expected [", cfg.dit_hidden, ",", cfg.dit_in_ch * cfg.dit_patch * cfg.dit_patch, "]");
    const TensorInfo &q0 = s.need("transformer_blocks.0.attn.to_q.weight", Dtype::BF16);
    STRIX_CHECK(q0.shape[0] == cfg.dit_hidden && q0.shape[1] == cfg.dit_hidden, "convert: block 0 to_q is [",
                q0.shape[0], ",", q0.shape[1], "]");

    int64_t n = 0;
    for (;; ++n) {
        const std::string p = "transformer_blocks." + std::to_string(n) + ".";
        if (!s.find(p + "attn.to_q.weight")) break;
        STRIX_CHECK(n < 256, "convert: implausibly many blocks");
        out.push_back(merge_entry(s, p + "attn.qkv",
                                  {p + "attn.to_q.weight", p + "attn.to_k.weight", p + "attn.to_v.weight"}));
        out.push_back(direct_entry(s, p + "attn.to_out.0.weight", p + "attn.to_out"));
        out.push_back(direct_entry(s, p + "attn.norm_q.weight", p + "attn.norm_q"));
        out.push_back(direct_entry(s, p + "attn.norm_k.weight", p + "attn.norm_k"));
        out.push_back(merge_entry(s, p + "img_mlp.gate_up",
                                  {p + "img_mlp.gate_layer.weight", p + "img_mlp.proj.weight"}));
        out.push_back(direct_entry(s, p + "img_mlp.out.weight", p + "img_mlp.out"));
        const TensorInfo &nq = s.need(p + "attn.norm_q.weight", Dtype::BF16);
        STRIX_CHECK(nq.shape[0] == cfg.dit_head_dim, "convert: block ", n, " norm_q is [", nq.shape[0], "]");
    }
    STRIX_CHECK(n == cfg.dit_layers, "convert: found ", n, " blocks, config says ", cfg.dit_layers);
    if (log) std::fprintf(log, "  dit: %d blocks, %zu tensors\n", (int)n, out.size());
    return out;
}

std::vector<Entry> build_txt(const ShardSet &s, const QwenImageConfig &cfg, FILE *log) {
    std::vector<Entry> out;
    out.push_back(direct_entry(s, "model.language_model.embed_tokens.weight", "embed_tokens"));
    const TensorInfo &em = s.need("model.language_model.embed_tokens.weight", Dtype::BF16);
    STRIX_CHECK(em.shape[0] == cfg.txt_vocab && em.shape[1] == cfg.txt_hidden, "convert: embed_tokens is [",
                em.shape[0], ",", em.shape[1], "]");

    int64_t n = 0;
    for (;; ++n) {
        const std::string p = "model.language_model.layers." + std::to_string(n) + ".";
        if (!s.find(p + "self_attn.q_proj.weight")) break;
        STRIX_CHECK(n < 256, "convert: implausibly many layers");
        const std::string o = "layers." + std::to_string(n) + ".";
        out.push_back(direct_entry(s, p + "input_layernorm.weight", o + "input_layernorm"));
        out.push_back(direct_entry(s, p + "post_attention_layernorm.weight", o + "post_attention_layernorm"));
        out.push_back(direct_entry(s, p + "self_attn.q_norm.weight", o + "self_attn.q_norm"));
        out.push_back(direct_entry(s, p + "self_attn.k_norm.weight", o + "self_attn.k_norm"));
        out.push_back(direct_entry(s, p + "self_attn.q_proj.weight", o + "self_attn.q_proj"));
        out.push_back(merge_entry(s, o + "self_attn.kv", {p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"}));
        out.push_back(direct_entry(s, p + "self_attn.o_proj.weight", o + "self_attn.o_proj"));
        out.push_back(merge_entry(s, o + "mlp.gate_up", {p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"}));
        out.push_back(direct_entry(s, p + "mlp.down_proj.weight", o + "mlp.down_proj"));
    }
    STRIX_CHECK(n == cfg.txt_layers, "convert: found ", n, " text layers, config says ", cfg.txt_layers);
    out.push_back(direct_entry(s, "model.language_model.norm.weight", "norm"));
    if (log) std::fprintf(log, "  txt: %d layers, %zu tensors\n", (int)n, out.size());
    return out;
}

std::vector<Entry> build_vae(const ShardSet &s, FILE *log) {
    std::vector<Entry> out;
    out.reserve(s.by_name.size());
    for (const auto &kv : s.by_name) out.push_back(f32_entry(s, kv.first));  // sorted by name
    if (log) std::fprintf(log, "  vae: %zu tensors (fp32 -> bf16)\n", out.size());
    return out;
}

// ---- write one .faf ---------------------------------------------------------

void write_faf(const std::string &path, const std::map<std::string, std::string> &meta, ShardSet &shards,
               std::vector<Entry> &entries, FILE *log, uint64_t *out_bytes, size_t *out_tensors) {
    std::vector<FafTensor> tensors;
    tensors.reserve(entries.size());
    for (const auto &e : entries) tensors.push_back(e.t);  // copy: fill_and_write still reads e.t.parts
    FafWriter w(path, meta, tensors);
    uint64_t file_bytes = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        fill_and_write(shards, w, i, entries[i]);
        file_bytes += entries[i].t.numel() * 2;
        if (log && (i + 1) % 32 == 0)
            std::fprintf(log, "  [w] %s: %zu/%zu tensors (%.2f GB)\n", path.c_str(), i + 1, entries.size(),
                         file_bytes / 1e9);
    }
    if (log) std::fflush(log);
    w.finish();
    *out_bytes += file_bytes;
    *out_tensors += entries.size();
    if (log) std::fprintf(log, "  wrote %s (%.2f GB, %zu tensors)\n", path.c_str(), file_bytes / 1e9, entries.size());
}

void log_plan(const std::vector<Entry> &entries, FILE *log) {
    if (!log) return;
    for (const auto &e : entries)
        std::fprintf(log, "  [plan] %-52s %s\n", e.t.name.c_str(), shape_str(e.t.shape).c_str());
}

}  // namespace

QwenImageResult convert_qwen_image(const ConvertOptions &opt, const QwenImageConfig &cfg) {
    const auto t0 = Clock::now();
    FILE *log = opt.console;
    if (log) std::setvbuf(log, nullptr, _IOLBF, 0);  // line-buffered: a crash must not eat the trail
    std::filesystem::create_directories(opt.out_dir);
    if (log)
        std::fprintf(log, "convert_qwen_image: %s -> %s%s\n", opt.src_dir.c_str(), opt.out_dir.c_str(),
                     opt.plan_only ? " (plan only)" : "");

    QwenImageResult res;
    uint64_t out_bytes = 0;
    size_t n_tensors = 0;

    // ---- DiT ----
    ShardSet dit = ShardSet::open(opt.src_dir + "/transformer", log);
    std::vector<Entry> dit_entries = build_dit(dit, cfg, log);
    std::map<std::string, std::string> dit_meta = {
        {"arch", "qwen_image_dit"},
        {"num_layers", std::to_string(cfg.dit_layers)},
        {"hidden", std::to_string(cfg.dit_hidden)},
        {"heads", std::to_string(cfg.dit_heads)},
        {"head_dim", std::to_string(cfg.dit_head_dim)},
        {"mlp", std::to_string(cfg.dit_mlp)},
        {"in_channels", std::to_string(cfg.dit_in_ch)},
        {"patch_size", std::to_string(cfg.dit_patch)},
        {"eps", std::to_string(cfg.dit_eps)},
        {"rope_theta", "10000"},
        {"rope_axes", "16,56,56"},
        {"time_factor", "1000"},
        {"max_period", "10000"},
        {"causal_condition", "1"},
        {"text_norm", "stored bit-faithful (checkpoint scale-1); rmsnorm_zc's (1+w) yields the effective scale"},
        {"source_fingerprint", checkpoint_fingerprint(opt.src_dir + "/transformer")},
        {"converter_git", opt.git},
    };

    // ---- text side ----
    ShardSet txt = ShardSet::open(opt.src_dir + "/text_encoder", log);
    std::vector<Entry> txt_entries = build_txt(txt, cfg, log);
    char theta_buf[32], eps_buf[32];
    std::snprintf(theta_buf, sizeof(theta_buf), "%g", cfg.txt_rope_theta);
    std::snprintf(eps_buf, sizeof(eps_buf), "%g", cfg.txt_rms_eps);
    std::map<std::string, std::string> txt_meta = {
        {"arch", "qwen_image_txt"},
        {"num_layers", std::to_string(cfg.txt_layers)},
        {"hidden", std::to_string(cfg.txt_hidden)},
        {"heads", std::to_string(cfg.txt_heads)},
        {"kv_heads", std::to_string(cfg.txt_kv_heads)},
        {"head_dim", std::to_string(cfg.txt_head_dim)},
        {"vocab", std::to_string(cfg.txt_vocab)},
        {"rope_theta", theta_buf},
        {"rms_norm_eps", eps_buf},
        {"source_fingerprint", checkpoint_fingerprint(opt.src_dir + "/text_encoder")},
        {"converter_git", opt.git},
    };

    // ---- VAE ----
    ShardSet vae = ShardSet::open(opt.src_dir + "/vae", log);
    std::vector<Entry> vae_entries = build_vae(vae, log);
    std::map<std::string, std::string> vae_meta = {
        {"arch", "qwen_image_vae"},
        {"z_dim", std::to_string(cfg.vae_z_dim)},
        {"scale_factor_spatial", std::to_string(cfg.vae_spatial)},
        {"scale_factor_temporal", std::to_string(cfg.vae_temporal)},
        {"latents_mean", join_doubles(cfg.latents_mean)},
        {"latents_std", join_doubles(cfg.latents_std)},
        {"dtype_note", "checkpoint FP32 stored as BF16 rows (RTNE); latents_* from vae/config.json"},
        {"source_fingerprint", checkpoint_fingerprint(opt.src_dir + "/vae")},
        {"converter_git", opt.git},
    };

    res.source_bytes = dit.bytes + txt.bytes + vae.bytes;

    if (opt.plan_only) {
        log_plan(dit_entries, log);
        log_plan(txt_entries, log);
        log_plan(vae_entries, log);
        res.tensors = dit_entries.size() + txt_entries.size() + vae_entries.size();
        res.seconds = std::chrono::duration<double>(Clock::now() - t0).count();
        // Planned output: dit/txt are BF16->BF16 (same size); vae is FP32->BF16 (half).
        const uint64_t planned_out = dit.bytes + txt.bytes + vae.bytes / 2;
        if (log)
            std::fprintf(log, "plan: %zu tensors, %.2f GB in, %.2f GB out (planned)\n", res.tensors,
                         res.source_bytes / 1e9, planned_out / 1e9);
        return res;
    }

    res.dit_path = opt.out_dir + "/qwen_image_dit.faf";
    STRIX_CHECK(!std::filesystem::exists(res.dit_path), "convert: ", res.dit_path, " already exists");
    write_faf(res.dit_path, dit_meta, dit, dit_entries, log, &out_bytes, &n_tensors);

    res.txt_path = opt.out_dir + "/qwen_image_txt.faf";
    STRIX_CHECK(!std::filesystem::exists(res.txt_path), "convert: ", res.txt_path, " already exists");
    write_faf(res.txt_path, txt_meta, txt, txt_entries, log, &out_bytes, &n_tensors);

    res.vae_path = opt.out_dir + "/qwen_image_vae.faf";
    STRIX_CHECK(!std::filesystem::exists(res.vae_path), "convert: ", res.vae_path, " already exists");
    write_faf(res.vae_path, vae_meta, vae, vae_entries, log, &out_bytes, &n_tensors);

    res.tensors = n_tensors;
    res.output_bytes = out_bytes;
    res.seconds = std::chrono::duration<double>(Clock::now() - t0).count();
    if (log)
        std::fprintf(log, "convert_qwen_image: done in %.1f s — %zu tensors, %.2f GB in, %.2f GB out\n",
                     res.seconds, res.tensors, res.source_bytes / 1e9, res.output_bytes / 1e9);
    return res;
}

}  // namespace strix
