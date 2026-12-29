#include "serve/lm_head_lora.hpp"

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "formats/faf.hpp"  // faf_hash64
#include "formats/safetensors.hpp"
#include "serve/json.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <unordered_set>

namespace faf {

namespace {

namespace fs = std::filesystem;

constexpr uint64_t kMaxAdapterConfigBytes = 4ull * 1024 * 1024;
constexpr int kMaxAdapterConfigJsonDepth = 64;

bool ends_with(const std::string &s, const std::string &tail) {
    return s.size() >= tail.size() && s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
}

bool is_lm_head_tensor(const std::string &name, const char *leaf) {
    const std::string want = std::string("lm_head.") + leaf;
    return name == want || ends_with(name, "." + want);
}

// Strict path-component prefix check so /tmp/foo2/... never matches /tmp/foo.
bool is_within_dir(const fs::path &canon_dir, const fs::path &canon_file) {
    auto di = canon_dir.begin();
    auto fi = canon_file.begin();
    for (; di != canon_dir.end(); ++di, ++fi) {
        if (fi == canon_file.end() || *di != *fi) return false;
    }
    return fi != canon_file.end();
}

// Minimal RFC-8259 duplicate-key checker: serve/json.cpp intentionally keeps last duplicate (Python json.loads),
// so scan adapter_config.json explicitly after Value::parse to reject ambiguous duplicate keys fail-closed.
class DupKeyChecker {
public:
    DupKeyChecker(std::string_view text, const std::string &path, const char *label)
        : t_(text), path_(path), label_(label) {}

    void run() {
        ws();
        value(0);
        ws();
        FAF_CHECK(i_ == t_.size(), label_, ": ", path_, " isn't valid JSON: trailing content at byte ", i_);
    }

private:
    std::string_view t_;
    std::string path_;
    const char *label_;
    size_t i_ = 0;

    void ws() {
        while (i_ < t_.size() && (t_[i_] == ' ' || t_[i_] == '\t' || t_[i_] == '\r' || t_[i_] == '\n')) ++i_;
    }

    uint32_t hex4() {
        FAF_CHECK(i_ + 4 <= t_.size(), label_, ": ", path_, " isn't valid JSON: short \\u escape at byte ", i_);
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = t_[i_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
            else FAF_FAIL(label_, ": ", path_, " isn't valid JSON: bad hex digit in \\u escape at byte ", i_);
        }
        return v;
    }

    static void append_utf8(std::string &out, uint32_t cp) {
        if (cp < 0x80) out += (char)cp;
        else if (cp < 0x800) {
            out += (char)(0xC0 | (cp >> 6));
            out += (char)(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += (char)(0xE0 | (cp >> 12));
            out += (char)(0x80 | ((cp >> 6) & 0x3F));
            out += (char)(0x80 | (cp & 0x3F));
        } else {
            out += (char)(0xF0 | (cp >> 18));
            out += (char)(0x80 | ((cp >> 12) & 0x3F));
            out += (char)(0x80 | ((cp >> 6) & 0x3F));
            out += (char)(0x80 | (cp & 0x3F));
        }
    }

    std::string parse_string() {
        FAF_CHECK(i_ < t_.size() && t_[i_] == '"', label_, ": ", path_, " isn't valid JSON: expected '\"' at byte ", i_);
        ++i_;
        std::string out;
        while (i_ < t_.size()) {
            const unsigned char c = (unsigned char)t_[i_++];
            if (c == '"') return out;
            FAF_CHECK(c >= 0x20, label_, ": ", path_, " isn't valid JSON: control char in string at byte ", i_ - 1);
            if (c == '\\') {
                FAF_CHECK(i_ < t_.size(), label_, ": ", path_, " isn't valid JSON: truncated escape at byte ", i_);
                const char e = t_[i_++];
                switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    uint32_t cp = hex4();
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        FAF_CHECK(i_ + 2 <= t_.size() && t_[i_] == '\\' && t_[i_ + 1] == 'u',
                                    label_, ": ", path_, " isn't valid JSON: missing low surrogate");
                        i_ += 2;
                        const uint32_t lo = hex4();
                        FAF_CHECK(lo >= 0xDC00 && lo <= 0xDFFF, label_, ": ", path_,
                                  " isn't valid JSON: bad low surrogate");
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: FAF_FAIL(label_, ": ", path_, " isn't valid JSON: bad escape at byte ", i_ - 1);
                }
            } else {
                out += (char)c;
            }
        }
        FAF_FAIL(label_, ": ", path_, " isn't valid JSON: unterminated string");
    }

    void value(int depth) {
        FAF_CHECK(depth <= kMaxAdapterConfigJsonDepth, label_, ": ", path_,
                    " exceeds max JSON nesting depth ", kMaxAdapterConfigJsonDepth);
        ws();
        FAF_CHECK(i_ < t_.size(), label_, ": ", path_, " isn't valid JSON: unexpected end of file");
        const char c = t_[i_];
        if (c == '{') {
            ++i_;
            ws();
            if (i_ < t_.size() && t_[i_] == '}') { ++i_; return; }
            std::unordered_set<std::string> seen;
            for (;;) {
                ws();
                const std::string key = parse_string();
                FAF_CHECK(seen.insert(key).second, label_, ": ", path_, " has duplicate JSON key '", key, "'");
                ws();
                FAF_CHECK(i_ < t_.size() && t_[i_] == ':', label_, ": ", path_, " isn't valid JSON: expected ':'");
                ++i_;
                value(depth + 1);
                ws();
                FAF_CHECK(i_ < t_.size(), label_, ": ", path_, " isn't valid JSON: expected ',' or '}'");
                if (t_[i_] == ',') { ++i_; continue; }
                if (t_[i_] == '}') { ++i_; return; }
                FAF_FAIL(label_, ": ", path_, " isn't valid JSON: expected ',' or '}'");
            }
        } else if (c == '[') {
            ++i_;
            ws();
            if (i_ < t_.size() && t_[i_] == ']') { ++i_; return; }
            for (;;) {
                value(depth + 1);
                ws();
                FAF_CHECK(i_ < t_.size(), label_, ": ", path_, " isn't valid JSON: expected ',' or ']'");
                if (t_[i_] == ',') { ++i_; continue; }
                if (t_[i_] == ']') { ++i_; return; }
                FAF_FAIL(label_, ": ", path_, " isn't valid JSON: expected ',' or ']'");
            }
        } else if (c == '"') {
            (void)parse_string();
        } else if (c == '-' || (c >= '0' && c <= '9')) {
            while (i_ < t_.size() && (std::isdigit((unsigned char)t_[i_]) || t_[i_] == '.' || t_[i_] == 'e' ||
                                      t_[i_] == 'E' || t_[i_] == '+' || t_[i_] == '-'))
                ++i_;
        } else if (t_.substr(i_, 4) == "true" || t_.substr(i_, 4) == "null") {
            i_ += 4;
        } else if (t_.substr(i_, 5) == "false") {
            i_ += 5;
        } else {
            FAF_FAIL(label_, ": ", path_, " isn't valid JSON: unexpected character at byte ", i_);
        }
    }
};

float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16, exp = (h >> 10) & 0x1fu, mant = h & 0x03ffu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            uint32_t m = mant, e = 127 - 14;
            while ((m & 0x0400u) == 0) m <<= 1, --e;
            u = sign | (e << 23) | ((m & 0x03ffu) << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

std::vector<uint16_t> to_bf16(const SafetensorsFile &sf, const TensorInfo &t, const char *label,
                              int64_t &rounded, float &max_rounding) {
    const int64_t n = t.numel();
    std::vector<uint16_t> bits((size_t)n);
    const uint8_t *raw = static_cast<const uint8_t *>(sf.data(t));
    for (int64_t i = 0; i < n; ++i) {
        float v;
        uint16_t h;
        switch (t.dtype) {
        case Dtype::BF16:
            std::memcpy(&h, raw + (size_t)i * 2, 2);
            bits[(size_t)i] = h;
            v = bf16_bits_to_f32(h);
            break;
        case Dtype::F16:
            std::memcpy(&h, raw + (size_t)i * 2, 2);
            v = f16_bits_to_f32(h);
            break;
        case Dtype::F32: std::memcpy(&v, raw + (size_t)i * 4, 4); break;
        default:
            FAF_FAIL(label, " '", sf.path(), "': tensor '", t.name, "' is ", dtype_name(t.dtype),
                     ", expected BF16, F16 or F32");
        }
        FAF_CHECK(std::isfinite(v), label, " '", sf.path(), "': tensor '", t.name, "' value ", i, " is ", v,
                  ", expected every value finite");
        if (t.dtype == Dtype::BF16) continue;
        bits[(size_t)i] = f32_to_bf16_bits(v);
        const float back = bf16_bits_to_f32(bits[(size_t)i]);
        FAF_CHECK(std::isfinite(back), label, " '", sf.path(), "': tensor '", t.name, "' value ", i, " = ", v,
                  " overflows BF16");
        if (back != v) {
            ++rounded;
            max_rounding = std::max(max_rounding, std::fabs(back - v));
        }
    }
    return bits;
}

struct AdapterFiles {
    fs::path dir;
    fs::path cfg_path;
    fs::path st_path;
    std::string cfg_text;
};

AdapterFiles resolve_and_read_adapter_files(const std::string &path, const char *label) {
    FAF_CHECK(!path.empty(), label, ": empty path");
    std::error_code ec;
    fs::path dir(path);
    if (fs::is_regular_file(dir, ec)) {
        const std::string name = dir.filename().string();
        FAF_CHECK(name == "adapter_config.json" || name == "adapter_model.safetensors", label, " '", path,
                  "' is a file that isn't adapter_config.json or adapter_model.safetensors - expected a PEFT "
                  "adapter directory holding both (a .gguf adapter is llama.cpp's format: use the same adapter's "
                  "peft/ directory)");
        dir = dir.has_parent_path() ? dir.parent_path() : fs::path(".");
    }
    FAF_CHECK(fs::is_directory(dir, ec), label, " '", path,
              "': no such file or directory - expected a PEFT adapter directory holding adapter_config.json "
              "and adapter_model.safetensors");
    const fs::path canon_dir = fs::canonical(dir, ec);
    FAF_CHECK(!ec, label, " '", path, "': cannot resolve adapter directory: ", ec.message());

    const fs::path cfg_raw = dir / "adapter_config.json";
    const fs::path st_raw = dir / "adapter_model.safetensors";
    FAF_CHECK(fs::exists(cfg_raw, ec) || fs::is_symlink(cfg_raw, ec), label, " '", path, "': ", cfg_raw.string(),
              " is missing");
    FAF_CHECK(fs::exists(st_raw, ec) || fs::is_symlink(st_raw, ec), label, " '", path, "': ", st_raw.string(),
              " is missing (an adapter_model.bin pickle isn't read - save the adapter with safe_serialization)");

    const fs::path cfg_canon = fs::canonical(cfg_raw, ec);
    FAF_CHECK(!ec, label, " '", path, "': cannot resolve ", cfg_raw.string(), ": ", ec.message());
    FAF_CHECK(is_within_dir(canon_dir, cfg_canon), label, " '", path, "': ", cfg_raw.string(),
              " resolves outside adapter directory '", canon_dir.string(), "' (symlink/path traversal refused)");
    FAF_CHECK(fs::is_regular_file(cfg_canon, ec), label, " '", path, "': ", cfg_raw.string(),
              " is not a regular file");

    const fs::path st_canon = fs::canonical(st_raw, ec);
    FAF_CHECK(!ec, label, " '", path, "': cannot resolve ", st_raw.string(), ": ", ec.message());
    FAF_CHECK(is_within_dir(canon_dir, st_canon), label, " '", path, "': ", st_raw.string(),
              " resolves outside adapter directory '", canon_dir.string(), "' (symlink/path traversal refused)");
    FAF_CHECK(fs::is_regular_file(st_canon, ec), label, " '", path, "': ", st_raw.string(),
              " is not a regular file");

    const uint64_t cfg_size = fs::file_size(cfg_canon, ec);
    FAF_CHECK(!ec && cfg_size <= kMaxAdapterConfigBytes, label, ": ", cfg_raw.string(), " is ", cfg_size,
              " bytes, exceeds max ", kMaxAdapterConfigBytes, " bytes");

    std::ifstream cf(cfg_canon, std::ios::binary);
    FAF_CHECK(cf.good(), label, ": can't open ", cfg_raw.string());
    std::ostringstream cs;
    cs << cf.rdbuf();
    std::string text = cs.str();
    FAF_CHECK((uint64_t)text.size() <= kMaxAdapterConfigBytes, label, ": ", cfg_raw.string(),
              " exceeds max ", kMaxAdapterConfigBytes, " bytes");
    return AdapterFiles{dir, cfg_raw, st_canon, std::move(text)};
}

struct TargetNameMap {
    const char *name;
    LoraTargetKind kind;
};

constexpr std::array<TargetNameMap, 53> kAllowedTargetNames = {{
    {"lm_head", LoraTargetKind::LmHead},
    {"output", LoraTargetKind::LmHead},
    {"q_proj", LoraTargetKind::QProj},
    {"k_proj", LoraTargetKind::KProj},
    {"v_proj", LoraTargetKind::VProj},
    {"o_proj", LoraTargetKind::OProj},
    {"index_qk_proj", LoraTargetKind::IndexQkProj},
    {"in_proj_qkv", LoraTargetKind::InProjQkv},
    {"in_proj_z", LoraTargetKind::InProjZ},
    {"in_proj_b", LoraTargetKind::InProjB},
    {"in_proj_a", LoraTargetKind::InProjA},
    {"out_proj", LoraTargetKind::OutProj},
    {"gate_proj", LoraTargetKind::SharedGateProj},
    {"up_proj", LoraTargetKind::SharedUpProj},
    {"down_proj", LoraTargetKind::SharedDownProj},
    {"self_attn.q_proj", LoraTargetKind::QProj},
    {"self_attn.k_proj", LoraTargetKind::KProj},
    {"self_attn.v_proj", LoraTargetKind::VProj},
    {"self_attn.o_proj", LoraTargetKind::OProj},
    {"self_attn.in_proj_qkv", LoraTargetKind::MistralGdpInProjQkv},
    {"self_attn.in_proj_z", LoraTargetKind::MistralWoGate},
    {"self_attn.out_proj", LoraTargetKind::MistralWo},
    {"linear_attn.in_proj_qkv", LoraTargetKind::InProjQkv},
    {"linear_attn.in_proj_z", LoraTargetKind::InProjZ},
    {"linear_attn.in_proj_b", LoraTargetKind::InProjB},
    {"linear_attn.in_proj_a", LoraTargetKind::InProjA},
    {"linear_attn.out_proj", LoraTargetKind::OutProj},
    {"mlp.shared_expert.gate_proj", LoraTargetKind::SharedGateProj},
    {"mlp.shared_expert.up_proj", LoraTargetKind::SharedUpProj},
    {"mlp.shared_expert.down_proj", LoraTargetKind::SharedDownProj},
    {"wq", LoraTargetKind::MistralWq},
    {"wk", LoraTargetKind::MistralWk},
    {"wv", LoraTargetKind::MistralWv},
    {"wo_gate", LoraTargetKind::MistralWoGate},
    {"wo", LoraTargetKind::MistralWo},
    {"wq_b", LoraTargetKind::MistralIdxWqB},
    {"w1", LoraTargetKind::MistralFfnW1},
    {"w2", LoraTargetKind::MistralFfnW2},
    {"shared_experts.w1", LoraTargetKind::MistralSharedW1},
    {"shared_experts.w2", LoraTargetKind::MistralSharedW2},
    {"shared_experts.up_proj", LoraTargetKind::MistralSharedW1},
    {"shared_experts.down_proj", LoraTargetKind::MistralSharedW2},
    {"mlp.shared_experts.w1", LoraTargetKind::MistralSharedW1},
    {"mlp.shared_experts.w2", LoraTargetKind::MistralSharedW2},
    {"mlp.shared_experts.up_proj", LoraTargetKind::MistralSharedW1},
    {"mlp.shared_experts.down_proj", LoraTargetKind::MistralSharedW2},
    {"routed_expert_down_proj", LoraTargetKind::MistralMoeDownProj},
    {"routed_expert_up_proj", LoraTargetKind::MistralMoeUpProj},
    {"mlp.routed_expert_down_proj", LoraTargetKind::MistralMoeDownProj},
    {"mlp.routed_expert_up_proj", LoraTargetKind::MistralMoeUpProj},
    {"mlp.w1", LoraTargetKind::MistralFfnW1},
    {"mlp.w2", LoraTargetKind::MistralFfnW2},
    {"mlp.up_proj", LoraTargetKind::MistralFfnW1},
}};

// Extra aliases for bare names shared between Qwen4 and HF Mistral 5 (checked strictly against model spec).
bool lookup_target_kinds(const std::string &s, std::set<LoraTargetKind> &out) {
    bool found = false;
    if (s == "mlp.down_proj") { out.insert(LoraTargetKind::MistralFfnW2); return true; }
    for (const auto &entry : kAllowedTargetNames) {
        if (s == entry.name) {
            out.insert(entry.kind);
            found = true;
        }
    }
    if (!found) return false;
    if (s == "in_proj_qkv") out.insert(LoraTargetKind::MistralGdpInProjQkv);
    else if (s == "in_proj_z") out.insert(LoraTargetKind::MistralWoGate);
    else if (s == "out_proj") out.insert(LoraTargetKind::MistralWo);
    else if (s == "up_proj") out.insert(LoraTargetKind::MistralFfnW1);
    else if (s == "down_proj") out.insert(LoraTargetKind::MistralFfnW2);
    else if (s == "o_proj") out.insert(LoraTargetKind::MistralWo);
    return true;
}

bool is_regex_target_pattern(const std::string &s) {
    return s == "all-linear" || s.find_first_of("*?()[]|^$\\+") != std::string::npos;
}

struct SubpathMap {
    const char *subpath;
    LoraTargetKind kind;
};

constexpr std::array<SubpathMap, 38> kLayerSubpaths = {{
    {"self_attn.q_proj", LoraTargetKind::QProj},
    {"self_attn.k_proj", LoraTargetKind::KProj},
    {"self_attn.v_proj", LoraTargetKind::VProj},
    {"self_attn.o_proj", LoraTargetKind::OProj},
    {"self_attn.in_proj_qkv", LoraTargetKind::MistralGdpInProjQkv},
    {"self_attn.in_proj_z", LoraTargetKind::MistralWoGate},
    {"self_attn.out_proj", LoraTargetKind::MistralWo},
    {"self_attn.indexer.index_qk_proj", LoraTargetKind::IndexQkProj},
    {"linear_attn.in_proj_qkv", LoraTargetKind::InProjQkv},
    {"linear_attn.in_proj_z", LoraTargetKind::InProjZ},
    {"linear_attn.in_proj_b", LoraTargetKind::InProjB},
    {"linear_attn.in_proj_a", LoraTargetKind::InProjA},
    {"linear_attn.out_proj", LoraTargetKind::OutProj},
    {"mlp.shared_expert.gate_proj", LoraTargetKind::SharedGateProj},
    {"mlp.shared_expert.up_proj", LoraTargetKind::SharedUpProj},
    {"mlp.shared_expert.down_proj", LoraTargetKind::SharedDownProj},
    {"mlp.shared_experts.w1", LoraTargetKind::MistralSharedW1},
    {"mlp.shared_experts.w2", LoraTargetKind::MistralSharedW2},
    {"mlp.shared_experts.up_proj", LoraTargetKind::MistralSharedW1},
    {"mlp.shared_experts.down_proj", LoraTargetKind::MistralSharedW2},
    {"mlp.routed_expert_down_proj", LoraTargetKind::MistralMoeDownProj},
    {"mlp.routed_expert_up_proj", LoraTargetKind::MistralMoeUpProj},
    {"mlp.w1", LoraTargetKind::MistralFfnW1},
    {"mlp.w2", LoraTargetKind::MistralFfnW2},
    {"mlp.up_proj", LoraTargetKind::MistralFfnW1},
    {"mlp.down_proj", LoraTargetKind::MistralFfnW2},
    {"attention.wq", LoraTargetKind::MistralWq},
    {"attention.wk", LoraTargetKind::MistralWk},
    {"attention.wv", LoraTargetKind::MistralWv},
    {"attention.wo_gate", LoraTargetKind::MistralWoGate},
    {"attention.wo", LoraTargetKind::MistralWo},
    {"attention.indexer.wq_b", LoraTargetKind::MistralIdxWqB},
    {"ffn.ffn.w1", LoraTargetKind::MistralFfnW1},
    {"ffn.ffn.w2", LoraTargetKind::MistralFfnW2},
    {"shared_experts.w1", LoraTargetKind::MistralSharedW1},
    {"shared_experts.w2", LoraTargetKind::MistralSharedW2},
    {"routed_expert_down_proj", LoraTargetKind::MistralMoeDownProj},
    {"routed_expert_up_proj", LoraTargetKind::MistralMoeUpProj},
}};

struct ParsedTensorKey {
    LoraTargetKind kind = LoraTargetKind::LmHead;
    int64_t layer = -1;
    bool is_a = false;
    bool hf_layout = false;
    bool native_m5_layout = false;
    std::string base_name;
};

bool parse_base_module_path(const std::string &base, LoraTargetKind &kind, int64_t &layer,
                            bool &hf_layout, bool &native_m5_layout, std::string &err) {
    hf_layout = false;
    native_m5_layout = false;
    if (base == "lm_head" || ends_with(base, ".lm_head") || base == "output" || ends_with(base, ".output")) {
        kind = LoraTargetKind::LmHead;
        layer = -1;
        return true;
    }

    const std::string tag = "layers.";
    size_t pos = 0;
    size_t found = std::string::npos;
    while ((pos = base.find(tag, pos)) != std::string::npos) {
        if (pos == 0 || base[pos - 1] == '.') found = pos;
        pos += 1;
    }
    if (found == std::string::npos) {
        err = "unrecognized module path (expected lm_head, output, or ...layers.<idx>.<module>)";
        return false;
    }
    const size_t num_start = found + tag.size();
    const size_t dot = base.find('.', num_start);
    if (dot == std::string::npos || dot == num_start) {
        err = "missing layer index or module subpath after 'layers.'";
        return false;
    }
    int64_t li = 0;
    for (size_t k = num_start; k < dot; ++k) {
        const char ch = base[k];
        if (ch < '0' || ch > '9') {
            err = "non-numeric layer index in '" + base.substr(num_start, dot - num_start) + "'";
            return false;
        }
        const int d = ch - '0';
        if (li > (std::numeric_limits<int64_t>::max() - d) / 10) {
            err = "layer index overflows int64";
            return false;
        }
        li = li * 10 + d;
    }
    const std::string subpath = base.substr(dot + 1);
    for (const auto &entry : kLayerSubpaths) {
        if (subpath == entry.subpath) {
            kind = entry.kind;
            layer = li;
            if (subpath.rfind("self_attn.", 0) == 0 || subpath.rfind("mlp.", 0) == 0) hf_layout = true;
            if (subpath.rfind("attention.", 0) == 0 || subpath.rfind("ffn.ffn.", 0) == 0 ||
                subpath.rfind("shared_experts.", 0) == 0 || subpath.rfind("routed_expert_", 0) == 0)
                native_m5_layout = true;
            return true;
        }
    }
    err = "unsupported layer projection subpath '" + subpath + "'";
    return false;
}

bool parse_peft_tensor_key(const std::string &name, ParsedTensorKey &out, std::string &err) {
    constexpr const char *kA = ".lora_A.weight";
    constexpr const char *kB = ".lora_B.weight";
    std::string base;
    if (ends_with(name, kA)) {
        out.is_a = true;
        base = name.substr(0, name.size() - std::strlen(kA));
    } else if (ends_with(name, kB)) {
        out.is_a = false;
        base = name.substr(0, name.size() - std::strlen(kB));
    } else {
        err = "expected suffix .lora_A.weight or .lora_B.weight";
        return false;
    }
    out.base_name = base;
    return parse_base_module_path(base, out.kind, out.layer, out.hf_layout, out.native_m5_layout, err);
}

void check_no_numel_overflow(int64_t rows, int64_t cols, const std::string &st_path, const std::string &tname,
                             const char *label) {
    FAF_CHECK(rows >= 1 && cols >= 1, label, ": ", st_path, " '", tname, "' has non-positive shape [",
              rows, ", ", cols, "]");
    FAF_CHECK((uint64_t)rows <= std::numeric_limits<uint64_t>::max() / (uint64_t)cols,
              label, ": ", st_path, " '", tname, "' element count overflows for shape [", rows, ", ", cols, "]");
    FAF_CHECK((uint64_t)rows <= (uint64_t)std::numeric_limits<int64_t>::max() / (uint64_t)cols,
              label, ": ", st_path, " '", tname, "' element count overflows int64 for shape [", rows, ", ", cols, "]");
}

json::Value parse_and_check_config_json(const std::string &text, const std::string &cfg_path, const char *label) {
    const json::Value cfg = [&] {
        try {
            return json::Value::parse(text, kMaxAdapterConfigJsonDepth);
        } catch (const Error &e) {
            FAF_FAIL(label, ": ", cfg_path, " isn't valid JSON: ", e.what());
        }
    }();
    DupKeyChecker(text, cfg_path, label).run();
    FAF_CHECK(cfg.is_object(), label, ": ", cfg_path, " isn't a JSON object");
    return cfg;
}

}  // namespace

LmHeadLora load_lm_head_lora(const std::string &path, double strength) {
    constexpr const char *kLabel = "LM-head LoRA";
    FAF_CHECK(!path.empty(), kLabel, ": empty path");
    FAF_CHECK(std::isfinite(strength) && strength > 0.0, kLabel, " '", path, "': strength ", strength,
              ", expected a finite value > 0");
    const AdapterFiles af = resolve_and_read_adapter_files(path, kLabel);
    const std::string cfg_path = af.cfg_path.string();
    const std::string st_path = af.st_path.string();

    const json::Value cfg = parse_and_check_config_json(af.cfg_text, cfg_path, kLabel);
    const auto field = [&](const char *k) -> const json::Value * {
        const json::Value *v = cfg.find(k);
        return v != nullptr && !v->is_null() ? v : nullptr;
    };
    const auto at = [&](const char *k) { return cfg_path + "." + k; };

    const json::Value *peft_type = field("peft_type");
    FAF_CHECK(peft_type != nullptr && peft_type->is_string() && peft_type->as_string(at("peft_type")) == "LORA",
              kLabel, ": ", at("peft_type"), " is ", peft_type ? peft_type->dump() : "missing",
              ", expected \"LORA\"");
    const json::Value *targets = field("target_modules");
    const bool one_target =
        targets != nullptr && ((targets->is_string() && targets->as_string(at("target_modules")) == "lm_head") ||
                               (targets->is_array() && targets->as_array(at("target_modules")).size() == 1 &&
                                targets->as_array(at("target_modules"))[0].is_string() &&
                                targets->as_array(at("target_modules"))[0].as_string(at("target_modules")) ==
                                    "lm_head"));
    FAF_CHECK(one_target, kLabel, ": ", at("target_modules"), " is ", targets ? targets->dump() : "missing",
              ", expected [\"lm_head\"] - only an adapter on the LM head alone is applied");
    const json::Value *r_v = field("r");
    FAF_CHECK(r_v != nullptr && r_v->is_int(), kLabel, ": ", at("r"), " is ", r_v ? r_v->dump() : "missing",
              ", expected an integer");
    const int64_t r = r_v->as_int(at("r"));
    FAF_CHECK(r >= 1 && r <= kLmHeadLoraMaxRank, kLabel, ": ", at("r"), " = ", r, ", expected 1..",
              kLmHeadLoraMaxRank);
    const json::Value *alpha_v = field("lora_alpha");
    FAF_CHECK(alpha_v != nullptr && alpha_v->is_number(), kLabel, ": ", at("lora_alpha"), " is ",
              alpha_v ? alpha_v->dump() : "missing", ", expected a number");
    const double alpha = alpha_v->as_double(at("lora_alpha"));
    FAF_CHECK(std::isfinite(alpha) && alpha > 0.0, kLabel, ": ", at("lora_alpha"), " = ", alpha,
              ", expected a finite value > 0");
    const auto flag = [&](const char *k) {
        const json::Value *v = field(k);
        if (v == nullptr) return false;
        FAF_CHECK(v->is_bool(), kLabel, ": ", at(k), " is ", v->dump(), ", expected true or false");
        return v->as_bool(at(k));
    };
    FAF_CHECK(!flag("fan_in_fan_out"), kLabel, ": ", at("fan_in_fan_out"), " is true - a transposed lora "
              "layout isn't read; expected false");
    FAF_CHECK(!flag("use_dora"), kLabel, ": ", at("use_dora"), " is true - DoRA rescales the head's rows, "
              "which a logits delta can't express");
    if (const json::Value *bias = field("bias"))
        FAF_CHECK(bias->is_string() && bias->as_string(at("bias")) == "none", kLabel, ": ", at("bias"), " is ",
                  bias->dump(), ", expected \"none\" (no bias tensor is applied)");
    if (const json::Value *m = field("modules_to_save"))
        FAF_CHECK(m->is_array() && m->as_array(at("modules_to_save")).empty(), kLabel, ": ",
                  at("modules_to_save"), " is ", m->dump(), ", expected none (whole saved modules aren't applied)");
    for (const char *k : {"rank_pattern", "alpha_pattern"})
        if (const json::Value *v = field(k))
            FAF_CHECK(v->is_object() && v->as_object(at(k)).empty(), kLabel, ": ", at(k), " is ", v->dump(),
                      ", expected none (one rank and one alpha, the config's r and lora_alpha)");
    const bool rslora = flag("use_rslora");

    LmHeadLora out;
    out.source = af.dir.string();
    if (const json::Value *b = field("base_model_name_or_path"))
        if (b->is_string()) out.base_model = b->as_string(at("base_model_name_or_path"));
    out.rank = r;
    const double factor = (rslora ? alpha / std::sqrt((double)r) : alpha / (double)r) * strength;
    out.scale = (float)factor;
    FAF_CHECK(std::isfinite(out.scale) && out.scale > 0.0f, kLabel, " '", out.source, "': scale ", factor,
              " (lora_alpha ", alpha, ", r ", r, ", strength ", strength, ") isn't a finite FP32 value > 0");

    const SafetensorsFile sf(st_path);
    const TensorInfo *a = nullptr, *b = nullptr;
    for (const TensorInfo &t : sf.tensors()) {
        if (is_lm_head_tensor(t.name, "lora_A.weight")) {
            FAF_CHECK(a == nullptr, kLabel, ": ", st_path, " has two lm_head lora_A tensors ('", a->name,
                      "' and '", t.name, "')");
            a = &t;
        } else if (is_lm_head_tensor(t.name, "lora_B.weight")) {
            FAF_CHECK(b == nullptr, kLabel, ": ", st_path, " has two lm_head lora_B tensors ('", b->name,
                      "' and '", t.name, "')");
            b = &t;
        } else {
            FAF_FAIL(kLabel, ": ", st_path, " holds tensor '", t.name, "' - only lm_head.lora_A.weight and "
                     "lm_head.lora_B.weight are applied (an adapter on other modules isn't supported)");
        }
    }
    FAF_CHECK(a != nullptr && b != nullptr, kLabel, ": ", st_path, " has no ",
              a == nullptr ? "lm_head.lora_A.weight" : "lm_head.lora_B.weight", " (", sf.tensors().size(),
              " tensors)");
    FAF_CHECK(a->shape.size() == 2 && a->shape[0] == r && a->shape[1] >= 1, kLabel, ": ", st_path, " '",
              a->name, "' has shape ", list_str(a->shape), ", expected [r = ", r, ", hidden size] (r from ",
              cfg_path, ")");
    FAF_CHECK(b->shape.size() == 2 && b->shape[1] == r && b->shape[0] >= 1, kLabel, ": ", st_path, " '",
              b->name, "' has shape ", list_str(b->shape), ", expected [vocabulary, r = ", r, "] (r from ",
              cfg_path, ")");
    check_no_numel_overflow(a->shape[0], a->shape[1], st_path, a->name, kLabel);
    check_no_numel_overflow(b->shape[0], b->shape[1], st_path, b->name, kLabel);
    out.d = a->shape[1];
    out.vocab = b->shape[0];
    out.a_bf16 = to_bf16(sf, *a, kLabel, out.rounded, out.max_rounding);
    out.b_bf16 = to_bf16(sf, *b, kLabel, out.rounded, out.max_rounding);

    uint32_t scale_bits = 0;
    std::memcpy(&scale_bits, &out.scale, 4);
    const uint64_t parts[6] = {faf_hash64(out.a_bf16.data(), out.a_bf16.size() * 2),
                               faf_hash64(out.b_bf16.data(), out.b_bf16.size() * 2),
                               (uint64_t)out.rank,
                               (uint64_t)out.d,
                               (uint64_t)out.vocab,
                               (uint64_t)scale_bits};
    out.fingerprint = faf_hash64(parts, sizeof parts);
    return out;
}

LoraAdapter load_lora(const std::string &path, double strength) {
    constexpr const char *kLabel = "LoRA";
    FAF_CHECK(!path.empty(), kLabel, ": empty path");
    FAF_CHECK(std::isfinite(strength) && strength >= 0.0, kLabel, " '", path, "': strength ", strength,
              ", expected a finite value >= 0");
    const AdapterFiles af = resolve_and_read_adapter_files(path, kLabel);
    const std::string cfg_path = af.cfg_path.string();
    const std::string st_path = af.st_path.string();

    const json::Value cfg = parse_and_check_config_json(af.cfg_text, cfg_path, kLabel);
    const auto field = [&](const char *k) -> const json::Value * {
        const json::Value *v = cfg.find(k);
        return v != nullptr && !v->is_null() ? v : nullptr;
    };
    const auto at = [&](const char *k) { return cfg_path + "." + k; };

    const json::Value *peft_type = field("peft_type");
    FAF_CHECK(peft_type != nullptr && peft_type->is_string() && peft_type->as_string(at("peft_type")) == "LORA",
              kLabel, ": ", at("peft_type"), " is ", peft_type ? peft_type->dump() : "missing",
              ", expected \"LORA\" (LoHa/LoKr and other adapter types aren't supported)");

    const json::Value *targets_v = field("target_modules");
    FAF_CHECK(targets_v != nullptr && (targets_v->is_string() || targets_v->is_array()),
              kLabel, ": ", at("target_modules"), " is ", targets_v ? targets_v->dump() : "missing",
              ", expected a module name string or non-empty array of strings");
    std::vector<std::string> raw_targets;
    bool unrestricted_targets = false;
    std::set<LoraTargetKind> allowed_kinds;
    std::vector<std::string> unsupported;
    if (targets_v->is_string()) {
        const std::string ts = targets_v->as_string(at("target_modules"));
        raw_targets.push_back(ts);
        if (is_regex_target_pattern(ts)) {
            unrestricted_targets = true;
        } else {
            LoraTargetKind pk_kind;
            int64_t pk_layer = -1;
            bool hf = false, nat = false;
            std::string perr;
            if (!lookup_target_kinds(ts, allowed_kinds)) {
                if (parse_base_module_path(ts, pk_kind, pk_layer, hf, nat, perr))
                    allowed_kinds.insert(pk_kind);
                else
                    unsupported.push_back(ts);
            }
        }
    } else {
        const auto &arr = targets_v->as_array(at("target_modules"));
        FAF_CHECK(!arr.empty(), kLabel, ": ", at("target_modules"), " is empty, expected at least one target module");
        for (size_t i = 0; i < arr.size(); ++i) {
            FAF_CHECK(arr[i].is_string(), kLabel, ": ", at("target_modules"), "[", i, "] is ", arr[i].dump(),
                      ", expected a string");
            const std::string name = arr[i].as_string(at("target_modules"));
            raw_targets.push_back(name);
            LoraTargetKind pk_kind;
            int64_t pk_layer = -1;
            bool hf = false, nat = false;
            std::string perr;
            if (!lookup_target_kinds(name, allowed_kinds)) {
                if (parse_base_module_path(name, pk_kind, pk_layer, hf, nat, perr))
                    allowed_kinds.insert(pk_kind);
                else
                    unsupported.push_back(name);
            }
        }
    }
    if (!unsupported.empty()) {
        std::string list;
        for (size_t i = 0; i < unsupported.size(); ++i) list += (i ? ", " : "") + unsupported[i];
        FAF_FAIL(kLabel, ": ", at("target_modules"), " contains unsupported module(s): [", list, "]");
    }

    const json::Value *r_v = field("r");
    FAF_CHECK(r_v != nullptr && r_v->is_int(), kLabel, ": ", at("r"), " is ", r_v ? r_v->dump() : "missing",
              ", expected an integer");
    const int64_t r = r_v->as_int(at("r"));
    FAF_CHECK(r >= 1 && r <= kMaxLoraRank, kLabel, ": ", at("r"), " = ", r, ", expected 1..", kMaxLoraRank);

    const json::Value *alpha_v = field("lora_alpha");
    FAF_CHECK(alpha_v != nullptr && alpha_v->is_number(), kLabel, ": ", at("lora_alpha"), " is ",
              alpha_v ? alpha_v->dump() : "missing", ", expected a number");
    const double alpha = alpha_v->as_double(at("lora_alpha"));
    FAF_CHECK(std::isfinite(alpha) && alpha > 0.0, kLabel, ": ", at("lora_alpha"), " = ", alpha,
              ", expected a finite value > 0");

    const auto flag = [&](const char *k) {
        const json::Value *v = field(k);
        if (v == nullptr) return false;
        FAF_CHECK(v->is_bool(), kLabel, ": ", at(k), " is ", v->dump(), ", expected true or false");
        return v->as_bool(at(k));
    };
    FAF_CHECK(!flag("fan_in_fan_out"), kLabel, ": ", at("fan_in_fan_out"), " is true - expected false");
    FAF_CHECK(!flag("use_dora"), kLabel, ": ", at("use_dora"), " is true - DoRA isn't supported");
    if (const json::Value *bias = field("bias"))
        FAF_CHECK(bias->is_string() && bias->as_string(at("bias")) == "none", kLabel, ": ", at("bias"), " is ",
                  bias->dump(), ", expected \"none\"");
    if (const json::Value *m = field("modules_to_save"))
        FAF_CHECK(m->is_array() && m->as_array(at("modules_to_save")).empty(), kLabel, ": ",
                  at("modules_to_save"), " is ", m->dump(), ", expected none");
    for (const char *k : {"rank_pattern", "alpha_pattern"})
        if (const json::Value *v = field(k))
            FAF_CHECK(v->is_object() && v->as_object(at(k)).empty(), kLabel, ": ", at(k), " is ", v->dump(),
                      ", expected none (single rank and lora_alpha only)");
    const bool rslora = flag("use_rslora");

    LoraAdapter out;
    out.source = af.dir.string();
    out.strength = strength;
    out.target_modules = std::move(raw_targets);
    std::sort(out.target_modules.begin(), out.target_modules.end());
    out.target_modules.erase(std::unique(out.target_modules.begin(), out.target_modules.end()),
                             out.target_modules.end());
    if (const json::Value *b = field("base_model_name_or_path"))
        if (b->is_string()) out.base_model = b->as_string(at("base_model_name_or_path"));
    out.rank = r;

    if (strength == 0.0) {
        out.scale = 0.0f;
    } else {
        const double factor = (rslora ? alpha / std::sqrt((double)r) : alpha / (double)r) * strength;
        out.scale = (float)factor;
        FAF_CHECK(std::isfinite(out.scale) && out.scale > 0.0f, kLabel, " '", out.source, "': scale ", factor,
                  " (lora_alpha ", alpha, ", r ", r, ", strength ", strength, ") isn't a finite FP32 value > 0");
    }

    const SafetensorsFile sf(st_path);
    struct Pair {
        LoraTargetKind kind = LoraTargetKind::LmHead;
        int64_t layer = -1;
        bool hf_layout = false;
        std::string base_name;
        const TensorInfo *a = nullptr;
        const TensorInfo *b = nullptr;
    };
    bool any_hf_m5 = false, any_native_m5 = false;
    std::map<std::pair<int64_t, int>, Pair> pairs;
    for (const TensorInfo &t : sf.tensors()) {
        ParsedTensorKey pk;
        std::string err;
        FAF_CHECK(parse_peft_tensor_key(t.name, pk, err), kLabel, ": ", st_path, " tensor '", t.name,
                  "' rejected: ", err);
        FAF_CHECK(unrestricted_targets || allowed_kinds.count(pk.kind) > 0, kLabel, ": ", st_path, " tensor '", t.name,
                  "' targets '", lora_target_name(pk.kind), "', which is not listed in ", at("target_modules"));
        if (pk.hf_layout) any_hf_m5 = true;
        if (pk.native_m5_layout) any_native_m5 = true;
        const auto key = std::make_pair(pk.layer, (int)pk.kind);
        Pair &p = pairs[key];
        if (p.a == nullptr && p.b == nullptr) {
            p.kind = pk.kind;
            p.layer = pk.layer;
            p.hf_layout = pk.hf_layout;
            p.base_name = pk.base_name;
        }
        if (pk.is_a) {
            FAF_CHECK(p.a == nullptr, kLabel, ": ", st_path, " has duplicate lora_A tensor ('", p.a->name,
                      "' and '", t.name, "')");
            p.a = &t;
        } else {
            FAF_CHECK(p.b == nullptr, kLabel, ": ", st_path, " has duplicate lora_B tensor ('", p.b->name,
                      "' and '", t.name, "')");
            p.b = &t;
        }
    }
    FAF_CHECK(!pairs.empty(), kLabel, ": ", st_path, " contains no LoRA tensor pairs");
    FAF_CHECK(!(any_hf_m5 && any_native_m5), kLabel, ": ", st_path,
              " mixes HF block-indexed (self_attn.*/mlp.*) and mistral-common sub-layer keys in one adapter");

    out.modules.reserve(pairs.size());
    std::vector<uint64_t> fp_words;
    uint32_t scale_bits = 0;
    std::memcpy(&scale_bits, &out.scale, 4);
    fp_words.push_back((uint64_t)out.rank);
    fp_words.push_back((uint64_t)scale_bits);
    fp_words.push_back((uint64_t)pairs.size());

    for (const auto &[_, p] : pairs) {
        FAF_CHECK(p.a != nullptr && p.b != nullptr, kLabel, ": ", st_path, " orphan tensor for '", p.base_name,
                  "': missing ", p.a == nullptr ? "lora_A.weight" : "lora_B.weight");
        FAF_CHECK(p.a->shape.size() == 2 && p.a->shape[0] == r && p.a->shape[1] >= 1,
                  kLabel, ": ", st_path, " '", p.a->name, "' has shape ", list_str(p.a->shape),
                  ", expected [r = ", r, ", in_dim] (r from ", cfg_path, ")");
        FAF_CHECK(p.b->shape.size() == 2 && p.b->shape[1] == r && p.b->shape[0] >= 1,
                  kLabel, ": ", st_path, " '", p.b->name, "' has shape ", list_str(p.b->shape),
                  ", expected [out_dim, r = ", r, "] (r from ", cfg_path, ")");
        check_no_numel_overflow(p.a->shape[0], p.a->shape[1], st_path, p.a->name, kLabel);
        check_no_numel_overflow(p.b->shape[0], p.b->shape[1], st_path, p.b->name, kLabel);

        LoraModule m;
        m.target = p.kind;
        m.layer = p.layer;
        m.peft_name = p.base_name;
        m.rank = r;
        m.in_dim = p.a->shape[1];
        m.out_dim = p.b->shape[0];
        m.hf_layout = p.hf_layout;
        m.a_bf16 = to_bf16(sf, *p.a, kLabel, out.rounded, out.max_rounding);
        m.b_bf16 = to_bf16(sf, *p.b, kLabel, out.rounded, out.max_rounding);

        fp_words.push_back((uint64_t)m.layer);
        fp_words.push_back((uint64_t)m.target);
        fp_words.push_back((uint64_t)m.rank);
        fp_words.push_back((uint64_t)m.in_dim);
        fp_words.push_back((uint64_t)m.out_dim);
        fp_words.push_back(faf_hash64(m.a_bf16.data(), m.a_bf16.size() * 2));
        fp_words.push_back(faf_hash64(m.b_bf16.data(), m.b_bf16.size() * 2));
        out.modules.push_back(std::move(m));
    }
    out.fingerprint = (out.scale == 0.0f) ? 0ull : faf_hash64(fp_words.data(), fp_words.size() * sizeof(uint64_t));
    return out;
}

}  // namespace faf
