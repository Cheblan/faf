#include "serve/server_config.hpp"

#include "common/args.hpp"
#include "common/check.hpp"
#include "serve/http_server.hpp"
#include "serve/log.hpp"
#include "serve/prompt_cache.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace faf {

namespace {

std::string trim(const std::string &s) {
    const char *ws = " \t\r\n\v\f";
    const size_t b = s.find_first_not_of(ws);
    if (b == std::string::npos) return "";
    return s.substr(b, s.find_last_not_of(ws) - b + 1);
}

std::string fmt_number(double v) {
    // Whole numbers as integers (600, not 6e+02); otherwise the shortest form that reads back the same.
    char s[64];
    if (v == (double)(long long)v && v > -1e15 && v < 1e15) {
        std::snprintf(s, sizeof s, "%lld", (long long)v);
        return s;
    }
    for (int p = 1; p <= 17; ++p) {
        std::snprintf(s, sizeof s, "%.*g", p, v);
        if (std::strtod(s, nullptr) == v) break;
    }
    return s;
}

const char *placeholder(ConfigOption::Kind k) {
    switch (k) {
    case ConfigOption::Kind::Int: return "N";
    case ConfigOption::Kind::Number: return "X";
    case ConfigOption::Kind::OnOff: return "on|off";
    case ConfigOption::Kind::Path: return "PATH";
    case ConfigOption::Kind::PathOrOff: return "PATH|off";
    case ConfigOption::Kind::Text: return "TEXT";
    case ConfigOption::Kind::TextOrOff: return "TEXT|off";
    case ConfigOption::Kind::AutoOnOff: return "auto|on|off";
    }
    return "?";
}

std::string expand_tilde(const std::string &path, const std::string &where) {
    if (path != "~" && !(path.size() >= 2 && path[0] == '~' && path[1] == '/')) return path;
    const char *home = std::getenv("HOME");
    FAF_CHECK(home != nullptr && home[0] == '/', where, ": cannot expand '~' in '", path,
                "' (HOME is unset or not an absolute path)");
    std::string h(home);
    while (h.size() > 1 && h.back() == '/') h.pop_back();
    if (path.size() == 1) return h;
    if (h == "/") return path.substr(1);
    return h + path.substr(1);
}

}  // namespace

ServerSettings::ServerSettings(std::vector<ConfigOption> options) : options_(std::move(options)) {
    FAF_CHECK(!options_.empty(), "ServerSettings: empty option table");
    settings_.reserve(options_.size());
    for (size_t i = 0; i < options_.size(); ++i) {
        const ConfigOption &o = options_[i];
        FAF_CHECK(!o.name.empty() && o.name.find_first_of(" \t=#") == std::string::npos && o.name.rfind("--", 0) != 0,
                    "ServerSettings: option ", i, " has a bad name '", o.name, "' (expected a flag name without --)");
        FAF_CHECK(o.name != "config" && o.name != "print-config" && o.name != "help",
                    "ServerSettings: option name '", o.name, "' is reserved for the command line");
        for (size_t j = 0; j < i; ++j)
            FAF_CHECK(options_[j].name != o.name, "ServerSettings: option '", o.name, "' is in the table twice");
        if (o.kind == ConfigOption::Kind::Int || o.kind == ConfigOption::Kind::Number)
            FAF_CHECK(o.lo <= o.hi, "ServerSettings: option '", o.name, "' has range [", o.lo, ", ", o.hi, "]");
        FAF_CHECK(!o.help.empty(), "ServerSettings: option '", o.name, "' has no help text");
        if (!o.alias_for.empty())
            FAF_CHECK(o.alias_for != o.name, "ServerSettings: option '", o.name, "' aliases itself");
        validate(i, o.default_value, "the default of '" + o.name + "'");
        settings_.push_back({o.default_value, "default"});
    }
}

size_t ServerSettings::index(const std::string &name, const char *caller) const {
    for (size_t i = 0; i < options_.size(); ++i) {
        if (options_[i].name == name) {
            if (!options_[i].alias_for.empty()) return index(options_[i].alias_for, caller);
            return i;
        }
    }
    FAF_FAIL("ServerSettings::", caller, ": no option '", name, "' in the table");
}

void ServerSettings::validate(size_t i, const std::string &value, const std::string &where) const {
    const ConfigOption &o = options_[i];
    const std::string what = where + ": " + o.name;
    auto check_enum = [&](std::initializer_list<const char *> choices, const char *desc) {
        for (const char *c : choices)
            if (value == c) return;
        FAF_FAIL(what, " = '", value, "'; expected ", desc);
    };
    switch (o.kind) {
    case ConfigOption::Kind::Int: parse_int(value, what, (long long)o.lo, (long long)o.hi); break;
    case ConfigOption::Kind::Number: parse_double(value, what, o.lo, o.hi); break;
    case ConfigOption::Kind::OnOff:
        FAF_CHECK(value == "on" || value == "off", what, " = '", value, "'; expected on or off");
        break;
    case ConfigOption::Kind::AutoOnOff:
        FAF_CHECK(value == "auto" || value == "on" || value == "off", what, " = '", value, "'; expected auto, on or off");
        break;
    case ConfigOption::Kind::Path:
    case ConfigOption::Kind::PathOrOff:
    case ConfigOption::Kind::Text:
    case ConfigOption::Kind::TextOrOff:
        FAF_CHECK(!value.empty(), what, " is empty; expected ",
                    (o.kind == ConfigOption::Kind::Text || o.kind == ConfigOption::Kind::TextOrOff) ? "text" : o.kind == ConfigOption::Kind::Path ? "a path" : "a path or off");
        if (o.kind == ConfigOption::Kind::Path || o.kind == ConfigOption::Kind::PathOrOff) {
            FAF_CHECK(!trim(value).empty(), what, " is blank; expected ",
                        o.kind == ConfigOption::Kind::Path ? "a path" : "a path or off");
        }
        if (o.kind == ConfigOption::Kind::Text) {
            // Note: log-format is intentionally left to parse_log_format() because test_server_config.cpp:189
            // checks that ServerSettings::load({"--log-format", "xml"}) succeeds before parse_log_format() throws.
            if (o.name == "prompt-cache") check_enum({"on", "ram", "off"}, "on, ram or off");
            else if (o.name == "low-memory") check_enum({"adapt", "fail"}, "adapt or fail");
            else if (o.name == "kv-cache") check_enum({"bf16", "q8"}, "bf16 or q8");
            else if (o.name == "mtp-gate-rule" || o.name == "sampled-gate") check_enum({"cost", "margin"}, "cost or margin");
            else if (o.name == "mtp-lut-mode") check_enum({"auto", "static"}, "auto or static");
            else if (o.name == "mtp-speculative") check_enum({"auto", "on", "off"}, "auto, on or off");
            else if (o.name == "log-level") check_enum({"error", "warn", "info", "debug"}, "error, warn, info or debug");
            else if (o.name == "think-nudge-wording") check_enum({"commit", "decide"}, "commit or decide");
        }
        break;
    }
}

void ServerSettings::load_file(const std::string &raw_path) {
    FAF_CHECK(!raw_path.empty(), "ServerSettings::load_file: empty path");
    const std::string path = expand_tilde(raw_path, "config file");
    std::ifstream f(path);
    FAF_CHECK(f.good(), "config file '", path, "': can't open it for reading");
    std::vector<std::string> seen_at(options_.size());  // "LINE" where each key was set
    std::string raw;
    for (int line = 1; std::getline(f, raw); ++line) {
        const std::string where = "config file " + path + ":" + std::to_string(line);
        const size_t hash = raw.find('#');
        const std::string s = trim(hash == std::string::npos ? raw : raw.substr(0, hash));
        if (s.empty()) continue;
        const size_t eq = s.find('=');
        FAF_CHECK(eq != std::string::npos, where, ": '", s, "' has no '='; expected key = value");
        const std::string key = trim(s.substr(0, eq)), value = trim(s.substr(eq + 1));
        FAF_CHECK(!key.empty(), where, ": no key before '='; expected key = value");
        FAF_CHECK(key != "mtp-vocab", where,
                    ": option 'mtp-vocab' has been removed; use 'mtp-vocab-filter' instead "
                    "(e.g. 'en', 'en+ru', 'en+eu', 'en+ja', or 'all'). See docs/CONFIGURATION.md");
        if (key == "chat-template") {
            slog(LogLevel::Warning,
                 "startup: %s: option 'chat-template' has been removed and is ignored; each model architecture always "
                 "uses its native chat template automatically (remove this line from your config)",
                 where.c_str());
            continue;
        }
        if (key == "gdp-precision") {
            slog(LogLevel::Warning,
                 "startup: %s: option 'gdp-precision' has been removed and is ignored; Mistral 5 always uses exact FP32 "
                 "GDP scan (remove this line from your config)",
                 where.c_str());
            continue;
        }
        if (key == "gdn-precision" || key == "attention-precision") {
            slog(LogLevel::Warning,
                 "startup: %s: option '%s' has been removed and is ignored; exact precision paths are always used "
                 "(remove this line from your config)",
                 where.c_str(), key.c_str());
            continue;
        }
        if (key == "uncensor" || key == "uncensor-model-id") {
            slog(LogLevel::Warning,
                 "startup: %s: option '%s' has been removed and is ignored; both <model-id> and <model-id>-ablit are "
                 "always served from the same weights (remove this line from your config)",
                 where.c_str(), key.c_str());
            continue;
        }
        size_t i = 0;
        while (i < options_.size() && options_[i].name != key) ++i;
        FAF_CHECK(i < options_.size(), where, ": unknown key '", key, "'",
                    key.rfind("--", 0) == 0 ? " (keys are flag names without --)" : "", "; see faf-server --help");
        const size_t target_i = options_[i].alias_for.empty() ? i : index(options_[i].alias_for, "load_file");
        FAF_CHECK(seen_at[target_i].empty(), where, ": duplicate key '", key, "', already set on line ", seen_at[target_i]);
        FAF_CHECK(!value.empty(), where, ": ", key, " has an empty value; expected ", placeholder(options_[target_i].kind));
        validate(target_i, value, where);
        const ConfigOption::Kind k = options_[target_i].kind;
        std::string resolved = value;
        if (k == ConfigOption::Kind::Path ||
            (k == ConfigOption::Kind::PathOrOff && value != "off" && !(options_[target_i].name == "vision" && value == "on"))) {
            resolved = expand_tilde(value, where + ": " + key);
            FAF_CHECK(resolved[0] == '/', where, ": ", key, " = '", value,
                        "' is relative; expected an absolute path or ~/... (a file's paths can't depend on the working directory)");
        }
        seen_at[target_i] = std::to_string(line);
        seen_at[i] = std::to_string(line);
        const std::string base = std::filesystem::path(path).filename().string();
        settings_[target_i] = {resolved, (base.empty() ? path : base) + ":" + std::to_string(line)};
    }
    FAF_CHECK(f.eof(), "config file '", path, "': read error");
}

void ServerSettings::load(const std::vector<std::string> &args) {
    std::vector<std::pair<size_t, std::string>> flags;
    std::vector<bool> flagged(options_.size(), false);
    config_paths_.clear();
    for (size_t a = 0; a < args.size(); ++a) {
        const std::string &k = args[a];
        if (k == "--print-config") {
            FAF_CHECK(!print_config_, "command line: --print-config given twice");
            print_config_ = true;
            continue;
        }
        if (k == "--help") {
            help_ = true;
            continue;
        }
        FAF_CHECK(k.rfind("--", 0) == 0 && k.size() > 2, "command line: '", k,
                    "' where an option was expected (--name value); see faf-server --help");
        FAF_CHECK(a + 1 < args.size(), "command line: ", k, " has no value");
        const std::string &v = args[++a];
        const std::string name = k.substr(2);
        if (name == "config") {
            FAF_CHECK(!v.empty(), "command line: --config is empty; expected a path");
            config_paths_.push_back(expand_tilde(v, "command line: --config"));
            continue;
        }
        FAF_CHECK(name != "mtp-vocab",
                    "command line: option '--mtp-vocab' has been removed; use '--mtp-vocab-filter' instead "
                    "(e.g. 'en', 'en+ru', 'en+eu', 'en+ja', or 'all'). See docs/CONFIGURATION.md");
        if (name == "chat-template") {
            slog(LogLevel::Warning,
                 "startup: command line: option '--chat-template' has been removed and is ignored; each model "
                 "architecture always uses its native chat template automatically");
            continue;
        }
        if (name == "gdp-precision") {
            slog(LogLevel::Warning,
                 "startup: command line: option '--gdp-precision' has been removed and is ignored; Mistral 5 always uses "
                 "exact FP32 GDP scan");
            continue;
        }
        if (name == "gdn-precision" || name == "attention-precision") {
            slog(LogLevel::Warning,
                 "startup: command line: option '--%s' has been removed and is ignored; exact precision paths are "
                 "always used",
                 name.c_str());
            continue;
        }
        if (name == "uncensor" || name == "uncensor-model-id") {
            slog(LogLevel::Warning,
                 "startup: command line: option '--%s' has been removed and is ignored; both <model-id> and "
                 "<model-id>-ablit are always served from the same weights",
                 name.c_str());
            continue;
        }
        size_t i = 0;
        while (i < options_.size() && options_[i].name != name) ++i;
        FAF_CHECK(i < options_.size(), "command line: unknown option '", k, "'; see faf-server --help");
        const size_t target_i = options_[i].alias_for.empty() ? i : index(options_[i].alias_for, "load");
        FAF_CHECK(!flagged[target_i], "command line: ", k, " given twice (or '", options_[target_i].name, "' already set)");
        validate(target_i, v, "command line");
        std::string resolved = v;
        const ConfigOption::Kind opt_kind = options_[target_i].kind;
        if (opt_kind == ConfigOption::Kind::Path ||
            (opt_kind == ConfigOption::Kind::PathOrOff && v != "off" && !(options_[target_i].name == "vision" && v == "on")))
            resolved = expand_tilde(v, "command line: " + k);
        flagged[target_i] = true;
        flagged[i] = true;
        flags.emplace_back(target_i, std::move(resolved));
    }
    for (const auto &p : config_paths_) load_file(p);
    for (const auto &[i, v] : flags) settings_[i] = {v, "flag"};
}

const ConfigSetting &ServerSettings::setting(const std::string &name) const { return settings_[index(name, "setting")]; }

int64_t ServerSettings::integer(const std::string &name) const {
    const size_t i = index(name, "integer");
    FAF_CHECK(options_[i].kind == ConfigOption::Kind::Int, "ServerSettings::integer: '", name, "' isn't an integer option");
    return parse_int(settings_[i].value, name, (long long)options_[i].lo, (long long)options_[i].hi);
}

double ServerSettings::number(const std::string &name) const {
    const size_t i = index(name, "number");
    FAF_CHECK(options_[i].kind == ConfigOption::Kind::Number, "ServerSettings::number: '", name, "' isn't a number option");
    return parse_double(settings_[i].value, name, options_[i].lo, options_[i].hi);
}

bool ServerSettings::on(const std::string &name) const {
    const size_t i = index(name, "on");
    FAF_CHECK(options_[i].kind == ConfigOption::Kind::OnOff, "ServerSettings::on: '", name, "' isn't an on|off option");
    return settings_[i].value == "on";
}

bool ServerSettings::auto_on(const std::string &name, bool fallback) const {
    const size_t i = index(name, "auto_on");
    FAF_CHECK(options_[i].kind == ConfigOption::Kind::AutoOnOff, "ServerSettings::auto_on: '", name,
                "' isn't an auto|on|off option");
    const std::string &v = settings_[i].value;
    return v == "auto" ? fallback : v == "on";
}

const std::string &ServerSettings::text(const std::string &name) const {
    static const std::string none;
    const size_t i = index(name, "text");
    const ConfigOption::Kind k = options_[i].kind;
    FAF_CHECK(k == ConfigOption::Kind::Path || k == ConfigOption::Kind::PathOrOff || k == ConfigOption::Kind::Text || k == ConfigOption::Kind::TextOrOff,
                "ServerSettings::text: '", name, "' isn't a path or text option");
    if ((k == ConfigOption::Kind::PathOrOff || k == ConfigOption::Kind::TextOrOff) && settings_[i].value == "off") return none;
    return settings_[i].value;
}

std::string ServerSettings::usage(const std::string &program) const {
    std::ostringstream u;
    u << "usage: " << program << " [--config PATH]... [--print-config] [--help] [--name VALUE]...\n"
      << "  --config PATH     settings file: key = value lines (keys: the names below), # comments\n"
      << "                    (repeatable: loaded left-to-right, later files override earlier ones)\n"
      << "  --print-config    print the effective settings in the file's syntax and exit\n"
      << "  precedence: default < config file(s) < flag\n";
    for (const ConfigOption &o : options_) {
        u << "  --" << o.name << ' ' << placeholder(o.kind);
        if (o.kind == ConfigOption::Kind::Int || o.kind == ConfigOption::Kind::Number)
            u << " [" << fmt_number(o.lo) << ", " << fmt_number(o.hi) << "]";
        if (!o.alias_for.empty()) {
            u << "  (alias for --" << o.alias_for << ")\n      " << o.help << '\n';
            continue;
        }
        u << "  (default " << o.default_value << ")\n      " << o.help << '\n';
    }
    return u.str();
}

std::string ServerSettings::render() const {
    std::ostringstream r;
    r << "# faf-server effective settings; each line's source after the value\n";
    for (size_t i = 0; i < options_.size(); ++i) {
        if (!options_[i].alias_for.empty()) continue;
        r << options_[i].name << " = " << settings_[i].value << "  # " << settings_[i].source << '\n';
    }
    return r.str();
}

std::vector<ConfigOption> faf_server_options(const std::string &models_dir) {
    FAF_CHECK(!models_dir.empty(), "faf_server_options: empty models_dir");
    using K = ConfigOption::Kind;
    const ServerConfig server;
    const PromptCache::Options cache;
    const std::string ckpt = models_dir + "/Qwen3.8-Flash-Next";
    return {
        {"weights", K::Path, 0, 0, models_dir + "/converted/Qwen3.8-Flash-Next.U-gdn_in-g128/weights.faf",
         "converted weights (.faf); the shipping layout U - gdn_in - g128 by default"},
        {"ngram", K::Path, 0, 0, models_dir + "/converted/Qwen3.8-Flash-Next.ngram-q8/ngram.table",
         "the n-gram table (int8 rows)"},
        {"vision", K::PathOrOff, 0, 0, "off",
         "image input: path to vision.faf / vision.strixw (off = disabled; legacy 'on' loads sibling vision.faf beside --weights, "
         "or vision.strixw fallback on Qwen models); allows image parts (data: URLs only)"},
        {"vision-preprocess-limit", K::Int, 1, 16, "2",
         "how many images may decode / resize / pack at once (on the request threads; each one's worst case "
         "is a few hundred MB of transient host RAM): an image request past the limit is refused with a "
         "retryable 503, never queued into a memory spike"},
        {"image-gen", K::OnOff, 0, 0, "off",
         "image generation (txt2img): load the Qwen-Image-2.1 text-encoder / DiT / VAE and serve "
         "POST /v1/images/generations; off (the default) loads nothing and the route answers 400"},
        {"image-gen-dir", K::Path, 0, 0, models_dir + "/Qwen-Image-2.1-faf",
         "directory holding qwen_image_txt.faf / qwen_image_dit.faf / qwen_image_vae.faf"},
        {"image-tokenizer", K::Path, 0, 0, models_dir + "/Qwen-Image-2.1/processor/tokenizer.json",
         "the Qwen BPE tokenizer.json for image prompts"},
        {"video-gen", K::OnOff, 0, 0, "off",
         "video generation (txt2vid): load a txt2vid backend and serve POST /v1/videos (async job + GIF "
         "output); off (the default) loads nothing and the route answers 400"},
        {"video-gen-model", K::Text, 0, 0, "wan",
         "which txt2vid backend video-gen loads: 'wan' (Wan2.2-TI2V-5B) or 'ltx' (LTX-2.5); video-gen-dir "
         "must point at the matching model directory"},
        {"video-gen-dir", K::Path, 0, 0, models_dir + "/Wan2.2-TI2V-5B-faf",
         "directory holding the selected backend's .faf files: wan -> wan_txt/wan_dit/wan_vae.faf; "
         "ltx -> ltx2_conn/ltx2_dit/ltx2_vae.faf + ltx2_vae_norm.bin"},
        {"video-tokenizer", K::Path, 0, 0, models_dir + "/Wan2.2-TI2V-5B-Diffusers/tokenizer/tokenizer.json",
         "the Wan UMT5 sentencepiece tokenizer.json for video prompts"},
        {"tokenizer", K::Path, 0, 0, ckpt + "/tokenizer.json", "tokenizer.json"},
        // Sampling defaults: when the option is left unset, each model gets its own values instead (tools/
        // faf-server.cpp sampling_defaults): Qwen T 0.6 / top_p 0.95 / top_k 20 / min_p 0, Mistral 5 Nano
        // T 0.6 / top_p 1.0 / top_k 0 / min_p 0.005. The table's defaults are Qwen's.
        {"temperature", K::Number, 0.0, 2.0, "0.6",
         "default sampling temperature when a request omits temperature (0 = greedy)"},
        {"top-p", K::Number, 0.0001, 1.0, "0.95",
         "default nucleus sampling top_p when a request omits top_p (unset: the model's own - 0.95 Qwen, 1.0 "
         "Mistral 5)"},
        {"top-k", K::Int, 0, 1000000, "20",
         "default top_k when a request omits top_k (0 = off; unset: the model's own - 20 Qwen, 0 Mistral 5; 1..20 "
         "lets the GPU hand back only each row's top candidates)"},
        {"min-p", K::Number, 0.0, 1.0, "0",
         "default min_p when a request omits min_p (0 = off; tokens below min_p x the top token's probability are "
         "cut; unset: the model's own - 0 Qwen, 0.005 Mistral 5)"},
        {"presence-penalty", K::Number, -2.0, 2.0, "0",
         "default presence_penalty when a request omits presence_penalty (0 = off; applied to generated tokens only; "
         "non-negative values keep lm-head-2stage shortlist active at T > 0)"},
        {"frequency-penalty", K::Number, -2.0, 2.0, "0",
         "default frequency_penalty when a request omits frequency_penalty (0 = off; applied to generated tokens "
         "only; non-negative values keep lm-head-2stage shortlist active at T > 0)"},
        {"repetition-penalty", K::Number, 0.01, 2.0, "1",
         "default repetition_penalty when a request omits repetition_penalty (1 = off; applied to generated tokens "
         "only; values >= 1 keep lm-head-2stage shortlist active at T > 0)"},
        {"penalty-last-n", K::Int, 0, 1 << 20, "0",
         "sliding window of recent generated tokens tracked for penalties (0 = entire generated response)"},
        {"host", K::Text, 0, 0, server.host, "address to listen on"},
        {"port", K::Int, 1, 65535, std::to_string(server.port), "port to listen on"},
        {"request-read-timeout-s", K::Int, 1, 3600, "30",
         "seconds a connection may go silent while its request body is still arriving before the read is abandoned "
         "and a retryable 408 goes out; per-read inactivity, not total upload time"},
        {"slot-capacity", K::Int, 4096, 1 << 20, "262144",
         "positions per slot/session (at most 262144 x rope-yarn-factor)"},
        {"capacity", K::Int, 4096, 1 << 20, "262144",
         "alias for slot-capacity (backward compatibility)", "slot-capacity"},
        {"total-capacity", K::Int, 0, 1 << 24, "1048576",
         "global physical capacity ceiling across all slots in tokens; 0 = unconstrained by a global ceiling"},
        {"total-slots", K::Int, 1, 16, "4",
         "conversations served at once, each its own state at the full capacity (one slot's state is ~8 GiB at 512k "
         "with 8-bit K/V); requests past them wait in arrival order. Startup refuses a count the memory doesn't hold, "
         "naming the one that fits"},
        {"rope-yarn-factor", K::Number, 1, 8, "1",
         "YaRN context extension: positions as trained (262144) x this; 1 = off (RoPE as trained). A change makes "
         "the prompt cache's entries from the other setting unusable (dropped at startup)"},
        {"chunk", K::Int, 1, 16384, "8192", "prefill chunk in tokens; progress and cancellation are checked per chunk"},
        {"chunk-shared", K::Int, 0, 16384, "256",
         "prefill chunk in tokens while another slot is decoding (several slots): a slot's chunk holds the GPU, so the "
         "other slots' decode steps run only between chunks; text prefills run up to 2048 tokens as one chunk and let "
         "them in once per chunk-shared tokens of it; 0 = always the full chunk"},
        {"prefill-yield", K::Int, 1, 16, "2",
         "number of decode verify batches between exclusive prefill chunks while other slots are decoding"},
        {"share-running-prefill", K::OnOff, 0, 0, "off",
         "a text prompt whose first 1,024 tokens or more another slot is prefilling right now waits for that state "
         "instead of computing them again; it gives up when that is late by more than they would take (several slots)"},
        {"model-id", K::Text, 0, 0, server.model_id, "the model name the API reports"},
        {"model-aliases", K::TextOrOff, 0, 0, "off", "comma-separated model aliases for /v1/models (off = none)"},
        {"api-key", K::TextOrOff, 0, 0, "off", "optional bearer API key for authorization (off = open without auth)"},
        {"prompt-cache", K::Text, 0, 0, "on",
         "prompt cache mode: on (RAM + disk), ram (RAM only, zero disk I/O), or off (disabled without purging disk files)"},
        {"prefix-index", K::OnOff, 0, 0, "on",
         "GPU paged KV prefix index: share page-aligned prefixes across requests (off = disable probe and publish so --prompt-cache off stays strictly cached=0 at aligned chunk sizes)"},
        {"prompt-cache-dir", K::Path, 0, 0, models_dir + "/prompt-cache", "the disk prompt cache's directory"},
        {"prompt-cache-gib", K::Int, 0, 1 << 16, "128",
         "the disk prompt cache's cap in GiB; when prompt-cache = on, 0 disables both RAM and disk tiers (use prompt-cache = ram for RAM only)"},
        {"prompt-cache-ram-margin-gib", K::Int, 0, 1 << 12, "8",
         "RAM tier: keep MemAvailable above this many GiB"},
        {"low-memory", K::Text, 0, 0, "adapt",
         "startup memory check: adapt (start with RAM caches turned down, each step logged) or fail (refuse to start "
         "when MemAvailable after loading is short of the prompt cache margin plus one full-capacity state, naming "
         "settings that fit)"},
        {"prompt-cache-idle-s", K::Number, 0, 1e7, "0",
         "RAM tier: an entry idle this many seconds is written to disk; 0 = evict-only (write to disk only on RAM pressure or shutdown)"},
        {"prompt-cache-write-gib-per-hour", K::Number, 0, 1e6, "48",
         "RAM tier: disk write budget in GiB per hour; 0 = no limit"},
        {"prompt-cache-disk-free-gib", K::Int, 0, 1 << 16, std::to_string(cache.disk_free_margin >> 30),
         "a cache write never leaves less than this many GiB free on the cache's filesystem"},
        {"prompt-cache-checkpoints", K::Int, 1, 1000, std::to_string(cache.checkpoints_per_chain),
         "prompt cache checkpoints kept per conversation"},
        {"prompt-cache-delta-max-tokens", K::Int, 0, 1 << 24, std::to_string(cache.delta_max_tokens),
         "a turn is saved as a delta on the whole entry it extends while it adds at most this many tokens (and a "
         "quarter of the base); 0 = every entry whole"},
        {"kv-cache", K::Text, 0, 0, "bf16",
         "attention K/V cache: bf16 (default, lossless) or q8 (8 bits, layout c: ~56% of bf16's memory and prompt-cache bytes)"},
        {"mtp", K::OnOff, 0, 0, "on", "MTP drafting"},
        // MTP defaults: chained drafts at margin 1.5 with mtp-vocab-filter, 7 drafts (reasons in
        // deploy/faf-server.conf).
        {"mtp-draft", K::Int, 1, 15, "7", "MTP: most drafts per verify (the head chained)"},
        {"suffix-draft", K::OnOff, 0, 0, "on",
         "suffix drafting: verify the continuation of the context's longest earlier repeat when the MTP head's first "
         "draft agrees with it (lossless: the verify decides every token)"},
        {"suffix-draft-max", K::Int, 1, 15, "10",
         "suffix drafting: most suffix tokens per verify (1..15 so 1+N <= 16 stays on the 0-ULP decode path)"},
        {"suffix-min-match", K::Int, 3, 16, "4",
         "suffix drafting: minimum backward match length (tokens) to trigger a suffix draft"},
        {"mtp-escalating-margin", K::OnOff, 0, 0, "on", "escalate MTP margin with draft depth (slope 0.08 per step)"},
        {"mtp-margin-slope", K::Number, 0, 10, "0.08", "margin increase per draft step in escalating mode"},
        {"mtp-margin", K::Number, 0, 100, "1.5", "MTP: draft only while the top-1 logit margin is at least this"},
        {"mtp-gate-rule", K::Text, 0, 0, "cost",
         "MTP gate rule for greedy (T = 0): cost or margin (both produce identical lossless greedy output)"},
        {"sampled-gate", K::Text, 0, 0, "cost", "MTP gate rule for sampling (T > 0): cost or margin"},
        {"mtp-lut-mode", K::Text, 0, 0, "auto", "MTP cost-gating acceptance model: auto (online LUT) or static (mtp-alpha/mtp-beta/mtp-bias)"},
        {"mtp-speculative", K::Text, 0, 0, "auto",
         "Leviathan lossless speculative sampling at T > 0 (exact target distribution; never runs at T = 0, "
         "bit-identity untouched): auto (on when T > 0 and backend exposes draft candidates; works with any "
         "top_k/top_p/min_p), on (same as auto), off (argmax drafts only; slower at T > 0, keep auto/on)"},
        {"mtp-calib", K::OnOff, 0, 0, "on", "MTP auto-calibration at server startup"},
        {"mtp-calib-cache", K::OnOff, 0, 0, "on", "enable disk caching of calibrated MTP profiles"},
        {"mtp-calib-cache-file", K::PathOrOff, 0, 0, "off", "path to MTP calibration cache JSON file (off = automatic)"},
        {"mtp-verify-latencies", K::Text, 0, 0, "auto", "comma-separated list of verify latencies for T=1..8 in ms"},
        {"mtp-alpha", K::Number, 0.01, 10.0, "0.85", "MTP cost-gating sigmoid temperature scaling factor alpha"},
        {"mtp-beta", K::Number, -100.0, 100.0, "-0.04", "MTP cost-gating sigmoid step penalty factor beta"},
        {"mtp-bias", K::Number, -100.0, 100.0, "0.0", "MTP cost-gating sigmoid bias shift"},
        {"mtp-lut-step-penalty", K::Number, 0.0, 1.0, "0.015", "MTP cost-gating LUT step penalty deduction"},
        {"mtp-ema-decay", K::Number, 0.01, 1.0, "0.15", "MTP cost-gating Renewal-Reward EMA smoothing factor"},
        {"mtp-vocab-filter", K::Text, 0, 0, "auto",
         "MTP draft vocabulary filter (lossless): 'auto' (default: core + English/code, and the full vocabulary for a "
         "conversation while its recent tokens are in another language), 'en' (always core + English/code), "
         "'+'-separated blocks with 'en' (eu, ru/cyrillic, zh/cn, ja/jp, ko/kr, ar/fa, other; e.g. en+ru, en+eu, en+ja), "
         "or 'all' (full vocab, slower drafting)"},
        {"draft-head-2stage", K::OnOff, 0, 0, "on",
         "Two-stage Act-PCA MTP draft head (R=512, M=512): Q4 preview only shortlists candidates, Stage 2 scores them "
         "with original Q8 weights (drafting never alters final verified output; saves ~126 MB VRAM vs Q4). Keep on — "
         "off falls back to dense Q4/Q8 and slows drafting ~2x (~10-15% lower decode tok/s)"},
        {"lm-head-2stage", K::OnOff, 0, 0, "on",
         "Screened verify LM head (Subspace-Deflated Split-RaBitQ, z=8.5, ~2^-52 fail bound, exact Q8 rescore on "
         "survivors). Uses orthonormal Act-PCA subspace deflation + exact KS split-K Q8 seed lower bound + XB=6 + "
         "MR=8 Stage 0, with lazy compact-gather full-Q8 fallback on any uncovered row "
         "(guarantees exact Q8 logits on all candidate/shortlist paths; always uses full Q8 when full-row "
         "normalization is needed: top_k=0 with min_p=0, encouraging penalties, T=0 with penalties, grammars, "
         "logit_bias, FP32, or LM-head LoRA). Keep on for +5-18% faster decode vs full Q8; off forces dense full Q8"},
        {"lora", K::PathOrOff, 0, 0, "off",
         "PEFT LoRA adapter directory (adapter_config.json + adapter_model.safetensors); applies low-rank deltas "
         "y = W*x + scale*B*(A*x) in FP32 FMA at run time without modifying quantized weights. Hidden-layer LoRAs "
         "keep Split-RaBitQ enabled; lm_head LoRA disables Split-RaBitQ fail-closed. MTP drafts remain frozen "
         "(verify always decides every token). off = none (exact Bit-ID)"},
        {"lora-scale", K::Number, 0, 8, "1",
         "PEFT LoRA strength: multiplies the adapter's lora_alpha / r (rsLoRA: / sqrt(r)). 0 = exact Bit-ID no-op "
         "(adapter is still validated at startup); ignored while lora = off"},
        {"lm-head-lora", K::PathOrOff, 0, 0, "off",
         "deprecated alias for lora (backward compatibility)", "lora"},
        {"lm-head-lora-scale", K::Number, 0, 8, "1",
         "deprecated alias for lora-scale (backward compatibility)", "lora-scale"},
        {"ngram-cache-rows", K::Int, 0, 1 << 26, std::to_string(kServedNgramCacheRows),
         "the n-gram table's LRU row cache in rows (Q8 raw row + ~29 B index: ~191 B on 125B / ~159 B on 35B; BF16 tables are larger); 0 = none"},
        {"ngram-in-ram", K::OnOff, 0, 0, "off",
         "load the full PLE n-gram table into anonymous THP host RAM (MAP_ANONYMOUS + MADV_HUGEPAGE + best-effort mlock); "
         "forces ngram-cache-rows = 0 and fails startup if the table does not fit in available RAM"},
        {"log-level", K::Text, 0, 0, "info",
         "the least severe log lines printed: error, warn, info (the startup summary, a start and a done line per "
         "request) or debug (+ every setting, the memory breakdown, each request's routing / resume / sampling / MTP / "
         "PLE / cache detail and the prompt cache writer's lines)"},
        {"log-format", K::Text, 0, 0, "text",
         "log line format: text (under systemd the journal's <N> priority prefix; else a timestamp and level tag, "
         "coloured on a terminal unless NO_COLOR) or json (one object per line: ts, level, req, slot, event, fields "
         "or msg)"},
        {"capture-dir", K::PathOrOff, 0, 0, "off",
         "write each request's token ids and MTP steps here; off = no capture"},
        {"think-nudge", K::OnOff, 0, 0, "on",
         "nudge a thinking block that starts going in circles; off for like-for-like comparisons"},
        {"tool-loop-guard", K::OnOff, 0, 0, "on",
         "abort an open tool call stuck in an exact periodic token loop (period <=512, >=8192 exact tokens) and drop "
         "the incomplete call; off for like-for-like comparisons"},
        {"think-loop-abort", K::OnOff, 0, 0, "on",
         "after think-nudge exhausts its nudges, abort a think block stuck in an exact periodic loop (>=1024 "
         "post-nudge tokens, period <=512, >=max(4*period, 1024) exact tokens) or a full fresh window at >=95% "
         "self-copy 8-grams with finish_reason=length; off for like-for-like comparisons"},
        {"think-end-guard", K::OnOff, 0, 0, "on",
         "prevent end of turn while a think block or tool call is still open; off for like-for-like comparisons"},
        {"text-end-guard", K::OnOff, 0, 0, "on",
         "prevent premature end of turn when the answer is clearly incomplete (unfinished heading, unclosed code "
         "span/fence, sentence cut at a comma/bracket, or a written-out tool call); at most 4 vetoes per turn, "
         "disabled under response_format grammar; off for like-for-like comparisons"},
        {"literal-tags", K::AutoOnOff, 0, 0, "auto",
         "treat </think> / <tool_call> / </tool_call> not immediately after a newline (or inside an unclosed code "
         "fence) as literal text: auto (model default: off on Qwen4-35B-A3B, on on Qwen 3.8 Flash Next), on, off"},
        {"think-close-on-call", K::OnOff, 0, 0, "on",
         "inject </think> before a tool call started inside a think block so the call executes; off for like-for-like comparisons"},
        {"think-nudge-rate", K::Number, 0.01, 1, "0.25",
         "thinking nudge: due when this share of the last 1024 thinking tokens repeat earlier 8-grams"},
        {"think-nudge-min-tokens", K::Int, 1024, 1 << 24, "3072", "thinking nudge: no rate trigger before this many thinking tokens"},
        {"think-nudge-wording", K::Text, 0, 0, "commit",
         "thinking nudge 1's text: commit (\"... commit to the most promising approach now\") or decide (\"... state my "
         "decision and the exact next command\")"},
        {"thinking-cap", K::Int, 0, 1 << 20, "0",
         "a cap on thinking tokens for requests that set no budget of their own (0 = off); the thinking budget's stop "
         "closes the block and the model answers"},
        {"thinking-cap-grace", K::Int, 0, 1 << 16, "256",
         "past the thinking cap, wait at most this many more thinking tokens for a sentence end before the stop (0 = stop "
         "at the cap)"},
        {"thinking", K::OnOff, 0, 0, "on",
         "thinking for requests that don't say (enable_thinking / thinking.type / reasoning_effort / a budget); off = "
         "rendered without the think block unless the request asks"},
        {"uncensor-spec", K::Text, 0, 0, "builtin",
         "path to uncensor_spec.json, or 'builtin' to use the embedded preset for <model-id>-ablit (no filesystem lookup)"},
    };
}

}  // namespace faf
