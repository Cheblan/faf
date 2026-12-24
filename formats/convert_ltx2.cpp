#include "formats/convert_ltx2.hpp"

#include "common/check.hpp"
#include "formats/faf.hpp"
#include "formats/safetensors.hpp"
#include "tools/convert_common.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace strix {

namespace {

uint16_t f32_to_bf16_rtne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

// Index-driven shard set. A directory with an index json reads ONLY the shards it names
// (transformer/ ships a stale unreferenced shard copy; connectors/ a monolithic duplicate).
// A directory without an index must hold exactly one *.safetensors.
struct ShardSet {
    std::vector<std::unique_ptr<SafetensorsFile>> files;
    std::map<std::string, std::pair<size_t, const TensorInfo *>> by_name;
    uint64_t bytes = 0;
    size_t indexed = 0;  // tensors named by the index (0 = single-file dir)

    static ShardSet open(const std::string &dir, FILE *log) {
        ShardSet s;
        std::vector<std::string> paths;
        std::string index;
        for (const auto &e : std::filesystem::directory_iterator(dir)) {
            if (e.path().extension() == ".safetensors")
                paths.push_back(e.path().string());
            else if (e.path().extension() == ".json" &&
                     e.path().filename().string().find("index") != std::string::npos) {
                STRIX_CHECK(index.empty(), "convert_ltx2: two index jsons in '", dir, "'");
                index = e.path().string();
            }
        }
        std::sort(paths.begin(), paths.end());
        if (!index.empty()) {
            const json::Value m = tools::read_config_json(index);
            const json::Value *wmv = m.find("weight_map");
            STRIX_CHECK(wmv != nullptr && wmv->is_object(), "convert_ltx2: '", index, "' has no weight_map");
            std::map<std::string, std::vector<std::string>> by_file;
            for (const auto &kv : wmv->as_object(index))
                by_file[kv.second.as_string(index)].push_back(kv.first);
            for (const auto &pf : by_file) {
                const std::string p = dir + "/" + pf.first;
                STRIX_CHECK(std::filesystem::is_regular_file(p), "convert_ltx2: index names missing '", p, "'");
                s.files.push_back(std::make_unique<SafetensorsFile>(p));
                const size_t fi = s.files.size() - 1;
                for (const auto &t : s.files[fi]->tensors()) {
                    bool ok = s.by_name.emplace(t.name, std::make_pair(fi, &t)).second;
                    STRIX_CHECK(ok, "convert_ltx2: duplicate '", t.name, "' across shards in '", dir, "'");
                }
                if (log)
                    std::fprintf(log, "  opened %s (%zu tensors)\n", pf.first.c_str(),
                                 s.files[fi]->tensors().size());
            }
            s.indexed = s.by_name.size();
            // Every indexed name must resolve, and no shard may hold unindexed tensors.
            for (auto &kv : wmv->as_object(index))
                STRIX_CHECK(s.by_name.count(kv.first) > 0, "convert_ltx2: index names '", kv.first,
                            "' not on disk in '", dir, "'");
            for (size_t fi = 0; fi < s.files.size(); ++fi)
                for (const auto &t : s.files[fi]->tensors())
                    STRIX_CHECK(s.by_name.count(t.name) > 0, "convert_ltx2: '", t.name, "' on disk but not in '",
                                index, "'");
        } else {
            STRIX_CHECK(paths.size() == 1, "convert_ltx2: '", dir, "' has no index and ", paths.size(),
                        " safetensors (expected 1)");
            s.files.push_back(std::make_unique<SafetensorsFile>(paths[0]));
            for (const auto &t : s.files[0]->tensors())
                s.by_name.emplace(t.name, std::make_pair(size_t(0), &t));
        }
        for (auto &f : s.files) s.bytes += f->file_size();
        if (log) std::fprintf(log, "  %zu tensors, %.2f GB in %s\n", s.by_name.size(), s.bytes / 1e9, dir.c_str());
        return s;
    }

    const TensorInfo &need(const std::string &name) const {
        auto it = by_name.find(name);
        STRIX_CHECK(it != by_name.end(), "convert_ltx2: '", name, "' not found");
        return *it->second.second;
    }
    const void *data(const TensorInfo &ti, size_t file_idx) const { return files[file_idx]->data(ti); }
    size_t file_idx_of(const TensorInfo &ti) const {
        auto it = by_name.find(ti.name);
        STRIX_CHECK(it != by_name.end(), "convert_ltx2: '", ti.name, "' not found");
        return it->second.first;
    }
};

// One checkpoint tensor destined for a faf: BF16 copies verbatim, F32 stages an RTNE conversion.
struct Entry {
    FafTensor t;
    size_t file_idx = 0;
    const TensorInfo *ti = nullptr;
    bool convert = false;
    std::vector<uint8_t> staged;
};

Entry entry_of(const ShardSet &s, const std::string &name) {
    const TensorInfo &ti = s.need(name);
    STRIX_CHECK(ti.dtype == Dtype::F32 || ti.dtype == Dtype::BF16, "convert_ltx2: '", name, "' is ",
                dtype_name(ti.dtype), ", expected F32 or BF16");
    Entry e;
    e.t.name = name;
    e.t.encoding = FafEncoding::BF16;
    e.t.shape = ti.shape;
    e.file_idx = s.file_idx_of(ti);
    e.ti = &ti;
    e.convert = (ti.dtype == Dtype::F32);
    return e;
}

void fill_and_write(FafWriter &w, size_t i, const ShardSet &s, Entry &e) {
    if (!e.convert) {
        w.write(i, FafRole::Data, s.data(*e.ti, e.file_idx), (size_t)e.t.numel() * 2);
        return;
    }
    e.staged.resize((size_t)e.t.numel() * 2);
    const float *src = (const float *)s.data(*e.ti, e.file_idx);
    uint16_t *out = (uint16_t *)e.staged.data();
    for (size_t j = 0; j < (size_t)e.t.numel(); ++j) out[j] = f32_to_bf16_rtne(src[j]);
    w.write(i, FafRole::Data, e.staged.data(), (size_t)e.t.numel() * 2);
    e.staged.clear();
    e.staged.shrink_to_fit();
}

// config.json -> flat meta (dotted keys). Scalars stringify; arrays of scalars join with commas;
// nested arrays/objects recurse with an indexed prefix.
void flat_json(const json::Value &v, const std::string &p, std::map<std::string, std::string> &out) {
    if (v.is_object()) {
        for (const auto &kv : v.as_object(p))
            flat_json(kv.second, p.empty() ? kv.first : p + "." + kv.first, out);
        return;
    }
    if (v.is_array()) {
        bool scalar = true;
        for (const auto &e : v.as_array(p))
            if (e.is_object() || e.is_array()) scalar = false;
        if (scalar) {
            std::string s;
            for (size_t i = 0; i < v.as_array(p).size(); ++i) {
                const json::Value &e = v.as_array(p)[i];
                if (i) s += ',';
                if (e.is_bool()) s += e.as_bool(p) ? "true" : "false";
                else if (e.is_int()) s += std::to_string(e.as_int(p));
                else if (e.is_number()) {
                    char b[32];
                    std::snprintf(b, sizeof(b), "%.6g", e.as_double(p));
                    s += b;
                } else if (e.is_null())
                    s += "null";
                else
                    s += e.as_string(p);
            }
            out[p] = s;
            return;
        }
        for (size_t i = 0; i < v.as_array(p).size(); ++i)
            flat_json(v.as_array(p)[i], p + "." + std::to_string(i), out);
        return;
    }
    if (v.is_bool()) out[p] = v.as_bool(p) ? "true" : "false";
    else if (v.is_int()) out[p] = std::to_string(v.as_int(p));
    else if (v.is_number()) {
        char b[32];
        std::snprintf(b, sizeof(b), "%.6g", v.as_double(p));
        out[p] = b;
    } else if (v.is_null())
        out[p] = "null";
    else
        out[p] = v.as_string(p);
}

std::map<std::string, std::string> config_meta(const std::string &src, const std::string &sub,
                                               const std::string &prefix) {
    std::map<std::string, std::string> meta;
    flat_json(tools::read_config_json(src + "/" + sub + "/config.json"), prefix, meta);
    return meta;
}

// Copy every tensor of a shard set into one faf (as-is names), then verify + write unless planning.
uint64_t copy_faf(const std::string &out, const std::map<std::string, std::string> &meta, ShardSet &s,
                  FILE *log, bool plan) {
    std::vector<Entry> entries;
    entries.reserve(s.by_name.size());
    for (const auto &kv : s.by_name) entries.push_back(entry_of(s, kv.first));
    std::vector<FafTensor> tensors;
    tensors.reserve(entries.size());
    for (auto &e : entries) tensors.push_back(e.t);
    if (plan) {
        uint64_t b = 0;
        for (auto &t : tensors) b += (uint64_t)t.numel() * 2;  // components are filled by the writer
        std::fprintf(log, "  PLAN %s: %zu tensors, %.2f GB\n", out.c_str(), tensors.size(), b / 1e9);
        return b;
    }
    FafWriter w(out, meta, tensors);
    for (size_t i = 0; i < entries.size(); ++i) fill_and_write(w, i, s, entries[i]);
    w.finish();
    std::fprintf(log, "  wrote %s: %zu tensors, %.2f GB\n", out.c_str(), tensors.size(), w.file_bytes() / 1e9);
    return w.file_bytes();
}

int64_t jint(const json::Value &o, const char *key, const std::string &path) {
    const json::Value *v = o.find(key);
    STRIX_CHECK(v != nullptr && v->is_int(), "convert_ltx2: ", path, ".", key, " missing/not int");
    return v->as_int(path + "." + key);
}

int64_t count_blocks(const ShardSet &s, const std::string &prefix) {
    std::set<int64_t> ids;
    const std::string p = prefix;
    for (const auto &kv : s.by_name) {
        if (kv.first.rfind(p, 0) == 0) {
            const size_t dot = kv.first.find('.', p.size());
            STRIX_CHECK(dot != std::string::npos, "convert_ltx2: '", kv.first, "' is not ", p, "<idx>.<rest>");
            ids.insert(std::stoll(kv.first.substr(p.size(), dot - p.size())));
        }
    }
    return (int64_t)ids.size();
}

}  // namespace

Ltx2Result convert_ltx2(const ConvertOptions &o) {
    const auto t0 = std::chrono::steady_clock::now();
    FILE *log = nullptr;
    if (!o.plan_only) {
        std::filesystem::create_directories(o.out_dir);
        log = std::fopen((std::filesystem::path(o.out_dir) / "convert_ltx2.log").c_str(), "w");
    } else
        log = stderr;

    const std::string src = o.src_dir;
    const json::Value dtc = tools::read_config_json(src + "/transformer/config.json");
    std::map<std::string, std::string> dit_meta = config_meta(src, "transformer", "dit");
    dit_meta["derived.video_hidden"] =
        std::to_string(jint(dtc, "num_attention_heads", "transformer") * jint(dtc, "attention_head_dim", "transformer"));
    std::map<std::string, std::string> txt_meta = config_meta(src, "text_encoder", "txt");
    std::map<std::string, std::string> conn_meta = config_meta(src, "connectors", "conn");
    std::map<std::string, std::string> vae_meta = config_meta(src, "vae", "vae");
    std::map<std::string, std::string> avae_meta = config_meta(src, "audio_vae", "avae");
    std::map<std::string, std::string> voc_meta = config_meta(src, "vocoder", "voc");
    std::map<std::string, std::string> dur_meta = config_meta(src, "duration_head", "dur");

    struct Job {
        const char *sub, *out;
        std::map<std::string, std::string> meta;
    };
    const std::vector<Job> jobs = {
        {"transformer", "ltx2_dit.faf", dit_meta},   {"text_encoder", "ltx2_txt.faf", txt_meta},
        {"connectors", "ltx2_conn.faf", conn_meta},  {"vae", "ltx2_vae.faf", vae_meta},
        {"audio_vae", "ltx2_avae.faf", avae_meta},   {"vocoder", "ltx2_voc.faf", voc_meta},
        {"duration_head", "ltx2_dur.faf", dur_meta},
    };

    Ltx2Result r;
    uint64_t out_bytes = 0;
    for (const auto &j : jobs) {
        ShardSet s = ShardSet::open(src + "/" + j.sub, log);
        if (strcmp(j.sub, "transformer") == 0) {
            const int64_t layers = jint(dtc, "num_layers", "transformer");
            const int64_t got = count_blocks(s, "transformer_blocks.");
            STRIX_CHECK(got == layers, "convert_ltx2: transformer_blocks count ", got, " != num_layers ", layers);
            STRIX_CHECK(s.need("proj_in.weight").shape[1] == jint(dtc, "in_channels", "transformer"),
                        "convert_ltx2: proj_in in-ch != config in_channels");
            STRIX_CHECK(s.need("audio_proj_in.weight").shape[1] == jint(dtc, "audio_in_channels", "transformer"),
                        "convert_ltx2: audio_proj_in in-ch != config");
        }
        if (strcmp(j.sub, "connectors") == 0) {
            const json::Value c = tools::read_config_json(src + "/connectors/config.json");
            STRIX_CHECK(count_blocks(s, "video_connector.transformer_blocks.") ==
                            jint(c, "video_connector_num_layers", "connectors"),
                        "convert_ltx2: video connector layers mismatch");
            STRIX_CHECK(count_blocks(s, "audio_connector.transformer_blocks.") ==
                            jint(c, "audio_connector_num_layers", "connectors"),
                        "convert_ltx2: audio connector layers mismatch");
        }
        out_bytes += copy_faf(o.out_dir + "/" + j.out, j.meta, s, log, o.plan_only);
        r.tensors += s.by_name.size();
        r.source_bytes += s.bytes;
    }
    r.output_bytes = out_bytes;
    if (log) {
        std::fprintf(log, "convert_ltx2: %zu tensors, %.2f GB src -> %.2f GB out in %.1fs\n", r.tensors,
                     r.source_bytes / 1e9, r.output_bytes / 1e9,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        if (log != stderr) std::fclose(log);
    }
    r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return r;
}

}  // namespace strix
