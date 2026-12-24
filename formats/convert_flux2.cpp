#include "formats/convert_flux2.hpp"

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

// ---- BF16 helper -----------------------------------------------------------

// Round-to-nearest-even f32 -> bf16. The FLUX.2-klein-9B checkpoint is already BF16 (DiT/TE/VAE),
// so this is a defensive path only: an FP32 tensor would take it (the qwen-image VAE did).
inline uint16_t f32_to_bf16_rtne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

// ---- shard set --------------------------------------------------------------

// All *.safetensors of one subdirectory, opened mmap'd; name -> (file, info). Same convention as the
// image/video converters (duplicated here so the three converters stay independent).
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
        STRIX_CHECK(!paths.empty(), "convert_flux2: no *.safetensors in '", dir, "'");
        for (const auto &p : paths) {
            s.files.push_back(std::make_unique<SafetensorsFile>(p));
            s.bytes += s.files.back()->file_size();
            const size_t idx = s.files.size() - 1;
            for (const auto &t : s.files[idx]->tensors()) {
                bool ok = s.by_name.emplace(t.name, std::make_pair(idx, &t)).second;
                STRIX_CHECK(ok, "convert_flux2: duplicate tensor '", t.name, "' across shards in '", dir, "'");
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
        STRIX_CHECK(it != by_name.end(), "convert_flux2: '", name, "' not found");
        const TensorInfo &ti = *it->second.second;
        STRIX_CHECK(ti.dtype == want, "convert_flux2: '", name, "' is ", dtype_name(ti.dtype), ", expected ",
                    dtype_name(want));
        return ti;
    }
    const void *data(const std::string &name) const {
        auto it = by_name.find(name);
        STRIX_CHECK(it != by_name.end(), "convert_flux2: '", name, "' not found");
        return files[it->second.first]->data(*it->second.second);
    }
};

// ---- output entries ---------------------------------------------------------

struct Entry {
    FafTensor t;
    std::vector<std::string> sources;  // checkpoint tensor names (parts order)
    enum Kind { Direct, Merge, F32ToBF16, I64 } kind = Direct;
    std::vector<uint8_t> staged;  // Merge / F32ToBF16: allocated lazily in fill_and_write, freed
                                  // right after the pwrite (peak = one tensor)
    int64_t K = 0;                // Merge: shared K (for row copies)
};

// Element size the entry will occupy in the .faf (for plan-time byte accounting).
int64_t entry_bytes(const Entry &e) { return e.kind == Entry::I64 ? e.t.numel() * 8 : e.t.numel() * 2; }

// Exact copy, optional rename. Shape validated 1D/2D/3D/4D (the VAE has convs and rank-0 scalars;
// DiT/TE tensors are 1D norms and 2D linears). Whole-tensor copies carry NO parts (the vision.faf
// convention: parts are for row-merged tensors only).
Entry direct_entry(const ShardSet &s, const std::string &src, const std::string &out, Dtype want) {
    const TensorInfo &ti = s.need(src, want);
    Entry e;
    e.t.name = out;
    e.t.encoding = want == Dtype::I64 ? FafEncoding::I64 : FafEncoding::BF16;
    e.t.shape = ti.shape;
    STRIX_CHECK(ti.shape.size() <= 4, "convert_flux2: '", src, "' rank ", ti.shape.size(), " (want <= 4)");
    e.sources.push_back(src);
    e.kind = want == Dtype::I64 ? Entry::I64 : Entry::Direct;
    return e;
}

// Row-concatenated merge (merge_plan convention: parts in output-row order). BF16 only.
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

// FP32 checkpoint tensor -> BF16 rows (RTNE). Defensive: FLUX.2-klein-9B is already BF16.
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
    case Entry::I64:
        src = s.data(e.sources[0]);
        break;
    case Entry::Merge: {
        e.staged.resize((size_t)e.t.numel() * 2);  // lazy: freed after the write
        size_t off = 0;
        for (size_t p = 0; p < e.sources.size(); ++p) {
            const size_t rows = (size_t)e.t.parts[p].rows;
            const size_t bytes = rows * (size_t)e.K * 2;
            const uint8_t *base = (const uint8_t *)s.data(e.sources[p]);
            // Each part is a WHOLE [rows, K] tensor: its data starts at base. The part's row_offset
            // is output-side provenance (where the rows land), NOT a source offset.
            std::memcpy(e.staged.data() + off, base, bytes);
            off += bytes;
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
            float f;  // memcpy: the mmap offset may not be 4-byte aligned (UBSAN)
            std::memcpy(&f, base + j * 4, 4);
            out[j] = f32_to_bf16_rtne(f);
        }
        src = e.staged.data();
        break;
    }
    }
    w.write(i, FafRole::Data, src, e.kind == Entry::I64 ? e.t.numel() * 8 : e.t.numel() * 2);
    if (!e.staged.empty()) {
        e.staged.clear();
        e.staged.shrink_to_fit();  // peak anon stays at one tensor, not the whole file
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

std::string join_i64(const std::vector<int64_t> &v) {
    std::string out;
    for (size_t i = 0; i < v.size(); ++i) {
        out += std::to_string(v[i]);
        if (i + 1 < v.size()) out += ',';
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

std::vector<Entry> build_dit(const ShardSet &s, const Flux2Config &cfg, FILE *log) {
    std::vector<Entry> out;
    // Globals. proj_out is [patch^2 * out_ch, hidden] = [128, 4096] per the shard headers (the meta
    // dump's [512, 4096] was wrong; config.json's patch_size=1 + out_channels=null->in_channels=128
    // agree with the index - see the .hpp).
    out.push_back(direct_entry(s, "x_embedder.weight", "x_embedder", Dtype::BF16));
    out.push_back(direct_entry(s, "context_embedder.weight", "context_embedder", Dtype::BF16));
    out.push_back(direct_entry(s, "proj_out.weight", "proj_out", Dtype::BF16));
    out.push_back(direct_entry(s, "norm_out.linear.weight", "norm_out.linear", Dtype::BF16));
    out.push_back(direct_entry(s, "double_stream_modulation_img.linear.weight", "double_stream_modulation_img.linear",
                               Dtype::BF16));
    out.push_back(direct_entry(s, "double_stream_modulation_txt.linear.weight", "double_stream_modulation_txt.linear",
                               Dtype::BF16));
    out.push_back(direct_entry(s, "single_stream_modulation.linear.weight", "single_stream_modulation.linear",
                               Dtype::BF16));
    out.push_back(direct_entry(s, "time_guidance_embed.timestep_embedder.linear_1.weight",
                               "time_guidance_embed.timestep_embedder.linear_1", Dtype::BF16));
    out.push_back(direct_entry(s, "time_guidance_embed.timestep_embedder.linear_2.weight",
                               "time_guidance_embed.timestep_embedder.linear_2", Dtype::BF16));

    // Cross-checks against the config: hidden from x_embedder, in/out channels from proj_out/x_embedder,
    // joint dim from context_embedder, timestep channels from linear_1.
    const TensorInfo &xe = s.need("x_embedder.weight", Dtype::BF16);
    STRIX_CHECK(xe.shape.size() == 2 && xe.shape[0] == cfg.dit_hidden && xe.shape[1] == cfg.dit_in_ch,
                "convert_flux2: x_embedder is [", xe.shape[0], ",", xe.shape[1], "], expected [", cfg.dit_hidden,
                ",", cfg.dit_in_ch, "]");
    const TensorInfo &po = s.need("proj_out.weight", Dtype::BF16);
    STRIX_CHECK(po.shape.size() == 2 && po.shape[0] == cfg.dit_patch * cfg.dit_patch * cfg.dit_out_ch &&
                    po.shape[1] == cfg.dit_hidden,
                "convert_flux2: proj_out is [", po.shape[0], ",", po.shape[1], "], expected [",
                cfg.dit_patch * cfg.dit_patch * cfg.dit_out_ch, ",", cfg.dit_hidden, "]");
    const TensorInfo &ce = s.need("context_embedder.weight", Dtype::BF16);
    STRIX_CHECK(ce.shape[0] == cfg.dit_hidden && ce.shape[1] == cfg.dit_joint_dim, "convert_flux2: context_embedder is [",
                ce.shape[0], ",", ce.shape[1], "], expected [", cfg.dit_hidden, ",", cfg.dit_joint_dim, "]");
    const TensorInfo &t1 = s.need("time_guidance_embed.timestep_embedder.linear_1.weight", Dtype::BF16);
    STRIX_CHECK(t1.shape[1] == cfg.dit_timestep_guidance_ch, "convert_flux2: timestep linear_1 K is ", t1.shape[1],
                ", expected ", cfg.dit_timestep_guidance_ch);
    const TensorInfo &q0 = s.need("transformer_blocks.0.attn.to_q.weight", Dtype::BF16);
    STRIX_CHECK(q0.shape[0] == cfg.dit_hidden && q0.shape[1] == cfg.dit_hidden, "convert_flux2: block 0 to_q is [",
                q0.shape[0], ",", q0.shape[1], "]");

    // Double-stream blocks: fuse img q/k/v -> attn.qkv and context add_q/add_k/add_v -> attn.add_qkv
    // (row-concat, qwen-image convention). NOTE the checkpoint names are add_q_proj/add_k_proj/
    // add_v_proj (the pre-check meta dump's add_q/add_k/add_v was wrong; the index wins).
    int64_t n = 0;
    for (;; ++n) {
        const std::string p = "transformer_blocks." + std::to_string(n) + ".";
        if (!s.find(p + "attn.to_q.weight")) break;
        STRIX_CHECK(n < 256, "convert_flux2: implausibly many blocks");
        out.push_back(merge_entry(s, p + "attn.qkv",
                                  {p + "attn.to_q.weight", p + "attn.to_k.weight", p + "attn.to_v.weight"}));
        out.push_back(merge_entry(s, p + "attn.add_qkv", {p + "attn.add_q_proj.weight", p + "attn.add_k_proj.weight",
                                                          p + "attn.add_v_proj.weight"}));
        out.push_back(direct_entry(s, p + "attn.to_out.0.weight", p + "attn.to_out", Dtype::BF16));
        out.push_back(direct_entry(s, p + "attn.to_add_out.weight", p + "attn.to_add_out", Dtype::BF16));
        out.push_back(direct_entry(s, p + "attn.norm_q.weight", p + "attn.norm_q", Dtype::BF16));
        out.push_back(direct_entry(s, p + "attn.norm_k.weight", p + "attn.norm_k", Dtype::BF16));
        out.push_back(direct_entry(s, p + "attn.norm_added_q.weight", p + "attn.norm_added_q", Dtype::BF16));
        out.push_back(direct_entry(s, p + "attn.norm_added_k.weight", p + "attn.norm_added_k", Dtype::BF16));
        // SwiGLU FFN: linear_in is the checkpoint's own [gate | up] fusion (Flux2SwiGLU: SiLU(g)*u),
        // stored as-is; linear_out [hidden, mlp] as-is. Same for the context branch.
        out.push_back(direct_entry(s, p + "ff.linear_in.weight", p + "ff.linear_in", Dtype::BF16));
        out.push_back(direct_entry(s, p + "ff.linear_out.weight", p + "ff.linear_out", Dtype::BF16));
        out.push_back(direct_entry(s, p + "ff_context.linear_in.weight", p + "ff_context.linear_in", Dtype::BF16));
        out.push_back(direct_entry(s, p + "ff_context.linear_out.weight", p + "ff_context.linear_out", Dtype::BF16));
        const TensorInfo &nq = s.need(p + "attn.norm_q.weight", Dtype::BF16);
        STRIX_CHECK(nq.shape[0] == cfg.dit_head_dim, "convert_flux2: block ", n, " norm_q is [", nq.shape[0], "]");
        const TensorInfo &li = s.need(p + "ff.linear_in.weight", Dtype::BF16);
        STRIX_CHECK(li.shape[0] == 2 * cfg.dit_mlp && li.shape[1] == cfg.dit_hidden,
                    "convert_flux2: block ", n, " ff.linear_in is [", li.shape[0], ",", li.shape[1], "]");
    }
    STRIX_CHECK(n == cfg.dit_layers, "convert_flux2: found ", n, " double blocks, config says ", cfg.dit_layers);

    // Single-stream (parallel, ViT-22B-style) blocks: the checkpoint's fusions ride as-is.
    // to_qkv_mlp_proj [3*hidden + 2*mlp, hidden] = [q|k|v|gate|up] (row blocks 4096x3 + 12288x2);
    // to_out [hidden, hidden + mlp] = [attn_out|mlp_out].
    int64_t m = 0;
    for (;; ++m) {
        const std::string p = "single_transformer_blocks." + std::to_string(m) + ".";
        if (!s.find(p + "attn.to_qkv_mlp_proj.weight")) break;
        STRIX_CHECK(m < 256, "convert_flux2: implausibly many single blocks");
        out.push_back(direct_entry(s, p + "attn.to_qkv_mlp_proj.weight", p + "attn.to_qkv_mlp_proj", Dtype::BF16));
        out.push_back(direct_entry(s, p + "attn.to_out.weight", p + "attn.to_out", Dtype::BF16));
        out.push_back(direct_entry(s, p + "attn.norm_q.weight", p + "attn.norm_q", Dtype::BF16));
        out.push_back(direct_entry(s, p + "attn.norm_k.weight", p + "attn.norm_k", Dtype::BF16));
        const TensorInfo &qp = s.need(p + "attn.to_qkv_mlp_proj.weight", Dtype::BF16);
        STRIX_CHECK(qp.shape[0] == 3 * cfg.dit_hidden + 2 * cfg.dit_mlp && qp.shape[1] == cfg.dit_hidden,
                    "convert_flux2: single block ", m, " to_qkv_mlp_proj is [", qp.shape[0], ",", qp.shape[1], "]");
        const TensorInfo &to = s.need(p + "attn.to_out.weight", Dtype::BF16);
        STRIX_CHECK(to.shape[0] == cfg.dit_hidden && to.shape[1] == cfg.dit_hidden + cfg.dit_mlp,
                    "convert_flux2: single block ", m, " to_out is [", to.shape[0], ",", to.shape[1], "]");
    }
    STRIX_CHECK(m == cfg.dit_single_layers, "convert_flux2: found ", m, " single blocks, config says ",
                cfg.dit_single_layers);
    if (log) std::fprintf(log, "  dit: %d double + %d single blocks, %zu tensors\n", (int)n, (int)m, out.size());
    return out;
}

std::vector<Entry> build_txt(const ShardSet &s, const Flux2Config &cfg, FILE *log) {
    std::vector<Entry> out;
    // Plain Qwen3ForCausalLM checkpoint: names carry a "model." prefix, dropped here (no
    // "model.language_model." wrapper like Qwen-Image's Qwen3-VL). lm_head is NOT written.
    out.push_back(direct_entry(s, "model.embed_tokens.weight", "embed_tokens", Dtype::BF16));
    const TensorInfo &em = s.need("model.embed_tokens.weight", Dtype::BF16);
    STRIX_CHECK(em.shape[0] == cfg.txt_vocab && em.shape[1] == cfg.txt_hidden, "convert_flux2: embed_tokens is [",
                em.shape[0], ",", em.shape[1], "]");

    int64_t n = 0;
    for (;; ++n) {
        const std::string p = "model.layers." + std::to_string(n) + ".";
        if (!s.find(p + "self_attn.q_proj.weight")) break;
        STRIX_CHECK(n < 256, "convert_flux2: implausibly many layers");
        const std::string o = "layers." + std::to_string(n) + ".";
        out.push_back(direct_entry(s, p + "input_layernorm.weight", o + "input_layernorm", Dtype::BF16));
        out.push_back(direct_entry(s, p + "post_attention_layernorm.weight", o + "post_attention_layernorm",
                                   Dtype::BF16));
        out.push_back(direct_entry(s, p + "self_attn.q_norm.weight", o + "self_attn.q_norm", Dtype::BF16));
        out.push_back(direct_entry(s, p + "self_attn.k_norm.weight", o + "self_attn.k_norm", Dtype::BF16));
        out.push_back(direct_entry(s, p + "self_attn.q_proj.weight", o + "self_attn.q_proj", Dtype::BF16));
        out.push_back(merge_entry(s, o + "self_attn.kv", {p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"}));
        out.push_back(direct_entry(s, p + "self_attn.o_proj.weight", o + "self_attn.o_proj", Dtype::BF16));
        out.push_back(merge_entry(s, o + "mlp.gate_up", {p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"}));
        out.push_back(direct_entry(s, p + "mlp.down_proj.weight", o + "mlp.down_proj", Dtype::BF16));
    }
    STRIX_CHECK(n == cfg.txt_layers, "convert_flux2: found ", n, " text layers, config says ", cfg.txt_layers);
    out.push_back(direct_entry(s, "model.norm.weight", "norm", Dtype::BF16));
    if (log) std::fprintf(log, "  txt: %d layers, %zu tensors (lm_head dropped)\n", (int)n, out.size());
    return out;
}

std::vector<Entry> build_vae(const ShardSet &s, FILE *log) {
    // ALL tensors as-is: BF16 copied verbatim (the checkpoint is already BF16), an FP32 tensor would
    // be written BF16 RTNE (defensive), I64 (bn.num_batches_tracked) stored I64. Sorted by name.
    std::vector<Entry> out;
    out.reserve(s.by_name.size());
    int64_t n_f32 = 0, n_i64 = 0;
    for (const auto &kv : s.by_name) {
        const TensorInfo &ti = *kv.second.second;
        switch (ti.dtype) {
        case Dtype::BF16: out.push_back(direct_entry(s, kv.first, kv.first, Dtype::BF16)); break;
        case Dtype::F32: out.push_back(f32_entry(s, kv.first)); ++n_f32; break;
        case Dtype::I64: {
            Entry e = direct_entry(s, kv.first, kv.first, Dtype::I64);
            // faf requires rank >= 1 (faf.cpp validate_record): a rank-0 scalar (the BatchNorm
            // counter) is stored as [1] - same bytes, value as-is.
            if (e.t.shape.empty()) e.t.shape = {1};
            out.push_back(e);
            ++n_i64;
            break;
        }
        default: STRIX_CHECK(false, "convert_flux2: vae tensor '", kv.first, "' is ", dtype_name(ti.dtype),
                             ", expected BF16/F32/I64");
        }
    }
    if (log)
        std::fprintf(log, "  vae: %zu tensors (%lld BF16 as-is, %lld fp32->bf16, %lld i64)\n", out.size(),
                     (long long)(out.size() - n_f32 - n_i64), (long long)n_f32, (long long)n_i64);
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
        file_bytes += entry_bytes(entries[i]);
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
        std::fprintf(log, "  [plan] %-56s %s\n", e.t.name.c_str(), shape_str(e.t.shape).c_str());
}

}  // namespace

Flux2Result convert_flux2(const ConvertOptions &opt, const Flux2Config &cfg) {
    const auto t0 = Clock::now();
    FILE *log = opt.console;
    if (log) std::setvbuf(log, nullptr, _IOLBF, 0);  // line-buffered: a crash must not eat the trail
    if (!opt.plan_only && !opt.out_dir.empty()) std::filesystem::create_directories(opt.out_dir);
    if (log)
        std::fprintf(log, "convert_flux2: %s -> %s%s\n", opt.src_dir.c_str(), opt.out_dir.c_str(),
                     opt.plan_only ? " (plan only)" : "");

    Flux2Result res;
    uint64_t out_bytes = 0;
    size_t n_tensors = 0;

    // ---- DiT ----
    ShardSet dit = ShardSet::open(opt.src_dir + "/transformer", log);
    std::vector<Entry> dit_entries = build_dit(dit, cfg, log);
    std::map<std::string, std::string> dit_meta = {
        {"arch", "flux2_dit"},
        {"num_layers", std::to_string(cfg.dit_layers)},
        {"num_single_layers", std::to_string(cfg.dit_single_layers)},
        {"hidden", std::to_string(cfg.dit_hidden)},
        {"heads", std::to_string(cfg.dit_heads)},
        {"head_dim", std::to_string(cfg.dit_head_dim)},
        {"mlp", std::to_string(cfg.dit_mlp)},
        {"in_channels", std::to_string(cfg.dit_in_ch)},
        {"patch_size", std::to_string(cfg.dit_patch)},
        {"out_channels", std::to_string(cfg.dit_out_ch)},
        {"joint_attention_dim", std::to_string(cfg.dit_joint_dim)},
        {"timestep_guidance_channels", std::to_string(cfg.dit_timestep_guidance_ch)},
        {"guidance_embeds", cfg.dit_guidance_embeds ? "true" : "false"},
        {"eps", std::to_string(cfg.dit_eps)},
        {"rope_theta", std::to_string(cfg.dit_rope_theta)},
        {"axes_dims_rope", join_i64(cfg.dit_axes_dims_rope)},
        {"fusions", "double-stream attn.to_q/to_k/to_v -> attn.qkv and add_q_proj/add_k_proj/add_v_proj -> "
                    "attn.add_qkv (row-concat); single to_qkv_mlp_proj [q|k|v|gate|up], to_out [attn|mlp], "
                    "ff linear_in [gate|up] SwiGLU SiLU(g)*u all stored as-is (checkpoint fusions)"},
        {"naming", "index names add_*_proj win over the meta dump's add_*; proj_out [128,4096] per index "
                   "(patch_size=1, out_channels=null->in_channels=128); attn.to_out.0 -> attn.to_out"},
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
        {"arch", "flux2_txt"},
        {"num_layers", std::to_string(cfg.txt_layers)},
        {"hidden", std::to_string(cfg.txt_hidden)},
        {"heads", std::to_string(cfg.txt_heads)},
        {"kv_heads", std::to_string(cfg.txt_kv_heads)},
        {"head_dim", std::to_string(cfg.txt_head_dim)},
        {"vocab", std::to_string(cfg.txt_vocab)},
        {"mlp", std::to_string(cfg.txt_mlp)},
        {"rope_theta", theta_buf},
        {"rms_norm_eps", eps_buf},
        {"naming", "plain Qwen3ForCausalLM: 'model.' prefix stripped (embed_tokens/layers.N.*/norm); "
                   "k_proj+v_proj -> self_attn.kv, gate_proj+up_proj -> mlp.gate_up; lm_head dropped"},
        {"runtime_note", "the DiT consumes the hidden states of layers [9,18,27] concatenated "
                         "(3x4096=12288=joint_attention_dim -> context_embedder); all 36 layers are "
                         "written here, the concat/slice is runtime work"},
        {"source_fingerprint", checkpoint_fingerprint(opt.src_dir + "/text_encoder")},
        {"converter_git", opt.git},
    };

    // ---- VAE ----
    ShardSet vae = ShardSet::open(opt.src_dir + "/vae", log);
    std::vector<Entry> vae_entries = build_vae(vae, log);
    std::map<std::string, std::string> vae_meta = {
        {"arch", "flux2_vae"},
        {"z_dim", std::to_string(cfg.vae_z_dim)},
        {"in_channels", std::to_string(cfg.vae_in_ch)},
        {"out_channels", std::to_string(cfg.vae_out_ch)},
        {"patch_size", join_i64(cfg.vae_patch_size)},
        {"sample_size", std::to_string(cfg.vae_sample_size)},
        {"force_upcast", cfg.vae_force_upcast ? "true" : "false"},
        {"latents_mean", cfg.have_latents_stats ? join_doubles(cfg.latents_mean) : "absent in vae/config.json"},
        {"latents_std", cfg.have_latents_stats ? join_doubles(cfg.latents_std) : "absent in vae/config.json"},
        {"dtype_note", "checkpoint already BF16 (copied verbatim; an FP32 tensor would be RTNE); "
                       "bn.num_batches_tracked (rank-0 I64) stored as [1] - faf requires rank >= 1; "
                       "all 251 tensors, names as-is"},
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
        // Planned output: every tensor keeps its size (BF16 as-is; the I64 counter grows 2->8 bytes).
        uint64_t planned_out = 0;
        for (const auto &e : dit_entries) planned_out += entry_bytes(e);
        for (const auto &e : txt_entries) planned_out += entry_bytes(e);
        for (const auto &e : vae_entries) planned_out += entry_bytes(e);
        if (log)
            std::fprintf(log, "plan: %zu tensors, %.2f GB in, %.2f GB out (planned)\n", res.tensors,
                         res.source_bytes / 1e9, planned_out / 1e9);
        return res;
    }

    res.dit_path = opt.out_dir + "/flux2_dit.faf";
    STRIX_CHECK(!std::filesystem::exists(res.dit_path), "convert_flux2: ", res.dit_path, " already exists");
    write_faf(res.dit_path, dit_meta, dit, dit_entries, log, &out_bytes, &n_tensors);

    res.txt_path = opt.out_dir + "/flux2_txt.faf";
    STRIX_CHECK(!std::filesystem::exists(res.txt_path), "convert_flux2: ", res.txt_path, " already exists");
    write_faf(res.txt_path, txt_meta, txt, txt_entries, log, &out_bytes, &n_tensors);

    res.vae_path = opt.out_dir + "/flux2_vae.faf";
    STRIX_CHECK(!std::filesystem::exists(res.vae_path), "convert_flux2: ", res.vae_path, " already exists");
    write_faf(res.vae_path, vae_meta, vae, vae_entries, log, &out_bytes, &n_tensors);

    res.tensors = n_tensors;
    res.output_bytes = out_bytes;
    res.seconds = std::chrono::duration<double>(Clock::now() - t0).count();
    if (log)
        std::fprintf(log, "convert_flux2: done in %.1f s - %zu tensors, %.2f GB in, %.2f GB out\n", res.seconds,
                     res.tensors, res.source_bytes / 1e9, res.output_bytes / 1e9);
    return res;
}

}  // namespace strix
