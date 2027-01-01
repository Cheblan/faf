// LM-head LoRA, host only (no model, no GPU): the PEFT reader's checks and the delta's reference arithmetic.
//
//   test_lm_head_lora                                  the synthetic cases (adapters written to a temp directory)
//   test_lm_head_lora --adapter DIR --d N [--ref FILE] ... + a real adapter: DIR is its peft/ directory, N the
//                                                      hidden size of the model it is for; FILE is what
//                                                      tools/lm_head_lora_ref.py wrote for DIR (an independent
//                                                      NumPy computation of the same delta), compared here.
// --adapter / --d / --ref repeat as groups, one per adapter.

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "serve/lm_head_lora.hpp"
#include "serve/memory_plan.hpp"
#include "tools/test_support.hpp"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace faf;
namespace fs = std::filesystem;

struct TempDir : test_support::TempDir {
    explicit TempDir(const std::string &tag) : test_support::TempDir("faf_test_lmlora", tag) {}
};

struct Tensor {
    std::string name, dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

template <typename T>
std::vector<uint8_t> bytes_of(const std::vector<T> &v) {
    std::vector<uint8_t> b(v.size() * sizeof(T));
    if (!b.empty()) std::memcpy(b.data(), v.data(), b.size());
    return b;
}

std::vector<uint16_t> bf16_of(const std::vector<float> &v) {
    std::vector<uint16_t> b(v.size());
    for (size_t i = 0; i < v.size(); ++i) b[i] = f32_to_bf16_bits(v[i]);
    return b;
}

// odd_header: one more space after the usual padding to 8, so the data starts at an odd file offset (the format
// doesn't align it; writers only usually do).
void write_safetensors(const std::string &path, const std::vector<Tensor> &tensors, bool odd_header = false) {
    std::string header = "{";
    size_t off = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const Tensor &t = tensors[i];
        header += (i ? "," : "") + std::string("\"") + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (size_t k = 0; k < t.shape.size(); ++k) header += (k ? "," : "") + std::to_string(t.shape[k]);
        header += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + t.bytes.size()) + "]}";
        off += t.bytes.size();
    }
    header += "}";
    while (header.size() % 8) header += ' ';
    if (odd_header) header += ' ';
    std::ofstream f(path, std::ios::binary);
    FAF_CHECK(f.good(), "can't write ", path);
    const uint64_t n = header.size();
    f.write(reinterpret_cast<const char *>(&n), 8);
    f.write(header.data(), (std::streamsize)header.size());
    for (const Tensor &t : tensors) f.write(reinterpret_cast<const char *>(t.bytes.data()), (std::streamsize)t.bytes.size());
    FAF_CHECK(f.good(), "write of ", path, " failed");
}

void write_text(const std::string &path, const std::string &body) {
    std::ofstream f(path, std::ios::binary);
    FAF_CHECK(f.good(), "can't write ", path);
    f << body;
}

// The config PEFT writes for the published adapters; `over` replaces or adds fields (key, the value as JSON text).
using Fields = std::vector<std::pair<std::string, std::string>>;
std::string config_json(int64_t r, double alpha, const Fields &over = {}) {
    Fields f = {{"auto_mapping", "null"},  {"base_model_name_or_path", "\"Test/Model\""},
                {"bias", "\"none\""},      {"fan_in_fan_out", "false"},
                {"inference_mode", "true"}, {"init_lora_weights", "true"},
                {"lora_alpha", std::to_string(alpha)}, {"lora_dropout", "0.0"},
                {"modules_to_save", "null"}, {"peft_type", "\"LORA\""},
                {"r", std::to_string(r)},   {"revision", "null"},
                {"target_modules", "[\"lm_head\"]"}, {"task_type", "null"}};
    for (const auto &o : over) {
        bool found = false;
        for (auto &e : f)
            if (e.first == o.first) e.second = o.second, found = true;
        if (!found) f.push_back(o);
    }
    std::string s = "{";
    for (size_t i = 0; i < f.size(); ++i) s += (i ? ",\"" : "\"") + f[i].first + "\":" + f[i].second;
    return s + "}";
}

constexpr int64_t kR = 3, kD = 8, kV = 16;
const char *kNameA = "base_model.model.lm_head.lora_A.weight";
const char *kNameB = "base_model.model.lm_head.lora_B.weight";

// Small values BF16 holds exactly (multiples of 1/8 below 16), so every dtype stores the same numbers.
std::vector<float> synth_a() {
    std::vector<float> a((size_t)(kR * kD));
    for (size_t i = 0; i < a.size(); ++i) a[i] = (float)((int)(i * 7 % 23) - 11) * 0.125f;
    return a;
}
std::vector<float> synth_b() {
    std::vector<float> b((size_t)(kV * kR));
    for (size_t i = 0; i < b.size(); ++i) b[i] = (i % 5 == 0) ? 0.0f : -(float)((int)(i * 3 % 17)) * 0.25f;
    return b;
}

std::string make_adapter(const TempDir &tmp, const std::string &name, const std::string &cfg,
                         const std::vector<Tensor> &tensors, bool odd_header = false) {
    const std::string dir = tmp.path + "/" + name;
    fs::create_directories(dir);
    if (!cfg.empty()) write_text(dir + "/adapter_config.json", cfg);
    if (!tensors.empty()) write_safetensors(dir + "/adapter_model.safetensors", tensors, odd_header);
    return dir;
}

std::vector<Tensor> synth_tensors() {
    return {{kNameA, "BF16", {kR, kD}, bytes_of(bf16_of(synth_a()))},
            {kNameB, "BF16", {kV, kR}, bytes_of(bf16_of(synth_b()))}};
}

// The call must throw a faf::Error whose message has every one of `needles`.
template <typename F>
void expect_error(const char *what, F &&call, std::initializer_list<const char *> needles) {
    std::string msg;
    bool threw = false;
    try {
        call();
    } catch (const Error &e) {
        threw = true;
        msg = e.what();
    }
    FAF_CHECK(threw, what, ": expected an error, the call went through");
    for (const char *n : needles)
        FAF_CHECK(msg.find(n) != std::string::npos, what, ": the error doesn't mention '", n, "': ", msg);
}

LmHeadLora as_lm_head_ref(const LoraAdapter &a) {
    const LoraModule *m = a.find_lm_head();
    FAF_CHECK(m != nullptr, "expected lm_head module in ", a.source);
    LmHeadLora out;
    out.rank = m->rank;
    out.d = m->in_dim;
    out.vocab = m->out_dim;
    out.scale = a.scale;
    out.a_bf16 = m->a_bf16;
    out.b_bf16 = m->b_bf16;
    out.source = a.source;
    out.base_model = a.base_model;
    out.fingerprint = a.fingerprint;
    out.rounded = a.rounded;
    out.max_rounding = a.max_rounding;
    return out;
}

void test_load() {
    TempDir tmp("load");
    const std::string dir = make_adapter(tmp, "ok", config_json(kR, 6), synth_tensors());
    const LmHeadLora l = as_lm_head_ref(load_lora(dir));
    FAF_CHECK(l.rank == kR && l.d == kD && l.vocab == kV, "shape ", l.rank, " / ", l.d, " / ", l.vocab);
    FAF_CHECK(l.scale == 2.0f, "scale ", l.scale, ", expected lora_alpha / r = 2");
    FAF_CHECK(l.a_bf16 == bf16_of(synth_a()) && l.b_bf16 == bf16_of(synth_b()), "tensor bits differ from the file's");
    FAF_CHECK(l.base_model == "Test/Model" && l.source == dir, "base_model '", l.base_model, "', source '", l.source, "'");
    FAF_CHECK(l.rounded == 0 && l.max_rounding == 0.0f, "a BF16 adapter counted ", l.rounded, " rounded values");
    l.check_model(kD, kV, "the test model");

    // Either file of the directory names the adapter too; the strength multiplies the adapter's own factor.
    const LmHeadLora by_cfg = as_lm_head_ref(load_lora(dir + "/adapter_config.json", 0.5));
    const LmHeadLora by_st = as_lm_head_ref(load_lora(dir + "/adapter_model.safetensors", 0.5));
    FAF_CHECK(by_cfg.scale == 1.0f && by_st.scale == 1.0f, "scale at strength 0.5: ", by_cfg.scale, " / ", by_st.scale);
    FAF_CHECK(by_cfg.a_bf16 == l.a_bf16 && by_st.b_bf16 == l.b_bf16, "the file paths loaded other tensors");
    FAF_CHECK(by_cfg.fingerprint == by_st.fingerprint, "the same adapter and strength gave two fingerprints");
    FAF_CHECK(by_cfg.fingerprint != l.fingerprint, "another strength kept the fingerprint");
    FAF_CHECK(load_lora(dir).fingerprint == l.fingerprint, "a reload changed the fingerprint");

    // rsLoRA: lora_alpha / sqrt(r). target_modules as a bare string is PEFT's other spelling.
    const LmHeadLora rs = as_lm_head_ref(load_lora(
        make_adapter(tmp, "rs", config_json(4, 6, {{"use_rslora", "true"}, {"target_modules", "\"lm_head\""}}),
                     {{kNameA, "BF16", {4, kD}, bytes_of(std::vector<uint16_t>((size_t)(4 * kD), 0x3f80))},
                      {kNameB, "BF16", {kV, 4}, bytes_of(std::vector<uint16_t>((size_t)(kV * 4), 0xbf80))}})));
    FAF_CHECK(rs.scale == 3.0f && rs.rank == 4, "rsLoRA scale ", rs.scale, ", expected 6 / sqrt(4) = 3");

    // FP32 and FP16 files of the same (BF16-exact) numbers load to the same bits; a value BF16 doesn't hold is
    // rounded to nearest and counted.
    std::vector<uint16_t> a16, b16;
    const auto f16 = [](float v) {  // exact for these values: multiples of 1/8 below 16
        const float m = std::fabs(v);
        if (m == 0.0f) return (uint16_t)(std::signbit(v) ? 0x8000u : 0u);  // synth_b has -0.0
        int e = 0;
        const float fr = std::frexp(m, &e);  // m = fr * 2^e, fr in [0.5, 1)
        const uint16_t bits = (uint16_t)(((e - 1 + 15) << 10) | ((int)(fr * 2048.0f) & 0x3ff));
        return (uint16_t)(bits | (v < 0 ? 0x8000u : 0u));
    };
    for (float v : synth_a()) a16.push_back(f16(v));
    for (float v : synth_b()) b16.push_back(f16(v));
    const LmHeadLora l32 = as_lm_head_ref(load_lora(make_adapter(tmp, "f32", config_json(kR, 6),
                                                          {{kNameA, "F32", {kR, kD}, bytes_of(synth_a())},
                                                           {kNameB, "F32", {kV, kR}, bytes_of(synth_b())}})));
    const LmHeadLora l16 = as_lm_head_ref(load_lora(make_adapter(tmp, "f16", config_json(kR, 6),
                                                          {{kNameA, "F16", {kR, kD}, bytes_of(a16)},
                                                           {kNameB, "F16", {kV, kR}, bytes_of(b16)}})));
    FAF_CHECK(l32.a_bf16 == l.a_bf16 && l32.b_bf16 == l.b_bf16 && l32.rounded == 0, "the FP32 file loaded other values");
    FAF_CHECK(l16.a_bf16 == l.a_bf16 && l16.b_bf16 == l.b_bf16 && l16.rounded == 0, "the FP16 file loaded other values");
    FAF_CHECK(l32.fingerprint == l.fingerprint && l16.fingerprint == l.fingerprint, "the dtypes' fingerprints differ");

    // A header of odd length puts every tensor at an odd file offset: the 16- and 32-bit values are then unaligned
    // in the mapping and must still load to the same bits (under UBSan: without a misaligned load).
    const std::vector<std::vector<Tensor>> files = {synth_tensors(),
                                                    {{kNameA, "F16", {kR, kD}, bytes_of(a16)}, {kNameB, "F16", {kV, kR}, bytes_of(b16)}},
                                                    {{kNameA, "F32", {kR, kD}, bytes_of(synth_a())},
                                                     {kNameB, "F32", {kV, kR}, bytes_of(synth_b())}}};
    for (size_t i = 0; i < files.size(); ++i) {
        const std::string odd = make_adapter(tmp, "odd" + std::to_string(i), config_json(kR, 6), files[i], true);
        std::ifstream f(odd + "/adapter_model.safetensors", std::ios::binary);
        uint64_t header_len = 0;
        f.read(reinterpret_cast<char *>(&header_len), 8);
        FAF_CHECK(f.good() && header_len % 2 == 1, "the odd-header file has header length ", header_len);
        const LmHeadLora lo = as_lm_head_ref(load_lora(odd));
        FAF_CHECK(lo.a_bf16 == l.a_bf16 && lo.b_bf16 == l.b_bf16 && lo.rounded == 0 && lo.fingerprint == l.fingerprint,
                    "the ", files[i][0].dtype, " file with an odd header loaded other values");
    }

    // A bare file name (no directory part) names the adapter in the working directory.
    const fs::path cwd = fs::current_path();
    fs::current_path(dir);
    const LmHeadLora bare_cfg = as_lm_head_ref(load_lora("adapter_config.json"));
    const LmHeadLora bare_st = as_lm_head_ref(load_lora("adapter_model.safetensors"));
    fs::current_path(cwd);
    FAF_CHECK(bare_cfg.fingerprint == l.fingerprint && bare_st.fingerprint == l.fingerprint,
                "a bare adapter_config.json / adapter_model.safetensors loaded another adapter");
    std::vector<float> a_inexact = synth_a();
    a_inexact[5] = 1.0f + 1.0f / 1024.0f;  // 11 significant bits: BF16 keeps 8
    const LmHeadLora lr = as_lm_head_ref(load_lora(make_adapter(tmp, "f32r", config_json(kR, 6),
                                                         {{kNameA, "F32", {kR, kD}, bytes_of(a_inexact)},
                                                          {kNameB, "F32", {kV, kR}, bytes_of(synth_b())}})));
    FAF_CHECK(lr.rounded == 1 && lr.max_rounding == 1.0f / 1024.0f && bf16_bits_to_f32(lr.a_bf16[5]) == 1.0f,
                "rounding: ", lr.rounded, " values, largest ", lr.max_rounding, ", stored ", bf16_bits_to_f32(lr.a_bf16[5]));
    std::printf("  [PASS] test_load\n");
}

void test_refusals() {
    TempDir tmp("refuse");
    const std::vector<Tensor> ok = synth_tensors();
    const auto load = [&](const std::string &name, const std::string &cfg, const std::vector<Tensor> &t) {
        const std::string dir = make_adapter(tmp, name, cfg, t);
        return [dir] { load_lora(dir); };
    };
    expect_error("missing directory", [&] { load_lora(tmp.path + "/nowhere"); }, {"no such file or directory"});
    write_text(tmp.path + "/adapter.gguf", "GGUF");
    expect_error("a .gguf file", [&] { load_lora(tmp.path + "/adapter.gguf"); }, {"gguf", "peft/"});
    expect_error("no config", load("nocfg", "", ok), {"adapter_config.json", "missing"});
    expect_error("no safetensors", load("nost", config_json(kR, 6), {}), {"adapter_model.safetensors", "missing"});
    // A config that isn't JSON: the parser's position, under the file's name.
    expect_error("malformed JSON", load("badjson", "{\"peft_type\": \"LORA\", \"r\": }", ok),
                 {"badjson/adapter_config.json", "isn't valid JSON", "JSON parse error"});
    expect_error("truncated JSON", load("cutjson", config_json(kR, 6).substr(0, 40), ok),
                 {"cutjson/adapter_config.json", "isn't valid JSON"});
    expect_error("peft_type", load("loha", config_json(kR, 6, {{"peft_type", "\"LOHA\""}}), ok), {"peft_type", "LORA"});
    expect_error("unsupported target", load("emb", config_json(kR, 6, {{"target_modules", "[\"embed_tokens\"]"}}), ok),
                 {"embed_tokens"});
    expect_error("unlisted target tensor", load("qproj_mismatch", config_json(kR, 6, {{"target_modules", "[\"q_proj\"]"}}), ok),
                 {"target_modules"});
    expect_error("r = 0", load("r0", config_json(0, 6), ok), {".r = 0", "expected 1.."});
    expect_error("r past the limit", load("r300", config_json(300, 6), ok), {".r = 300", "expected 1.."});
    expect_error("r against the tensors", load("r4", config_json(4, 6), ok), {"shape [3,8]", "r = 4"});
    expect_error("lora_alpha <= 0", load("a0", config_json(kR, 0), ok), {"lora_alpha", "> 0"});
    expect_error("fan_in_fan_out", load("fifo", config_json(kR, 6, {{"fan_in_fan_out", "true"}}), ok), {"fan_in_fan_out"});
    expect_error("DoRA", load("dora", config_json(kR, 6, {{"use_dora", "true"}}), ok), {"use_dora"});
    expect_error("bias", load("bias", config_json(kR, 6, {{"bias", "\"all\""}}), ok), {".bias", "none"});
    expect_error("modules_to_save", load("mts", config_json(kR, 6, {{"modules_to_save", "[\"lm_head\"]"}}), ok),
                 {"modules_to_save"});
    expect_error("rank_pattern", load("rp", config_json(kR, 6, {{"rank_pattern", "{\"lm_head\":8}"}}), ok), {"rank_pattern"});

    std::vector<Tensor> extra = ok;
    extra.push_back({"base_model.model.layers.0.self_attn.q_proj.lora_A.weight", "BF16", {kR, kD}, ok[0].bytes});
    expect_error("a tensor of an unlisted module", load("extra", config_json(kR, 6), extra), {"q_proj", "target_modules"});
    std::vector<Tensor> other_head = ok;
    other_head[0].name = "base_model.model.my_lm_head.lora_A.weight";
    expect_error("a module that only ends in lm_head", load("myhead", config_json(kR, 6), other_head), {"my_lm_head"});
    expect_error("no lora_B", load("nob", config_json(kR, 6), {ok[0]}), {"lora_B.weight"});
    expect_error("an integer tensor",
                 load("i64", config_json(kR, 6), {ok[0], {kNameB, "I64", {kV, kR}, std::vector<uint8_t>((size_t)(kV * kR * 8))}}),
                 {"I64", "BF16, F16 or F32"});
    expect_error("a 1-D lora_A", load("a1d", config_json(kR, 6), {{kNameA, "BF16", {kR * kD}, ok[0].bytes}, ok[1]}),
                 {"shape [24]"});
    std::vector<uint16_t> nan_b = bf16_of(synth_b());
    nan_b[7] = 0x7fc0;
    expect_error("a NaN", load("nan", config_json(kR, 6), {ok[0], {kNameB, "BF16", {kV, kR}, bytes_of(nan_b)}}),
                 {"value 7", "finite"});
    const std::string good = make_adapter(tmp, "good", config_json(kR, 6), ok);
    {
        const LoraAdapter z = load_lora(good, 0.0);
        FAF_CHECK(z.is_noop() && z.scale == 0.0f && z.fingerprint == 0, "strength=0 must yield validated no-op");
    }
    for (double s : {-1.0, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()})
        expect_error("strength", [&] { load_lora(good, s); }, {"strength"});

    // The wrong model's adapter: both sides named.
    const LmHeadLora l = as_lm_head_ref(load_lora(good));
    expect_error("another hidden size", [&] { l.check_model(2560, kV, "the test model"); },
                 {"[3, 8]", "hidden size 2560", "another model", "Test/Model"});
    expect_error("another vocabulary", [&] { l.check_model(kD, 248320, "the test model"); },
                 {"[16, 3]", "248320 rows", "another model"});
    expect_error("an empty adapter", [] { LmHeadLora().check_model(8, 16, "the test model"); }, {"not a loaded adapter"});
    std::printf("  [PASS] test_refusals\n");
}

// The reference pair against a plain FP64 evaluation of scale * B * (A * h).
void test_reference_math() {
    TempDir tmp("math");
    for (double strength : {1.0, 0.8}) {
        const LmHeadLora l = as_lm_head_ref(load_lora(make_adapter(tmp, "m", config_json(kR, 6), synth_tensors()), strength));
        const int64_t rows = 3, ld = kV + 4;  // a row longer than the adapter's ids: the tail must stay untouched
        std::vector<float> h((size_t)(rows * kD)), z((size_t)(rows * kR)), logits((size_t)(rows * ld)), before;
        for (size_t i = 0; i < h.size(); ++i) h[i] = std::sin(0.37f * (float)i) * 3.0f;
        for (size_t i = 0; i < logits.size(); ++i) logits[i] = std::cos(0.11f * (float)i) * 9.0f;
        before = logits;
        lm_head_lora_z_reference(l, h.data(), rows, z.data());
        lm_head_lora_add_reference(l, z.data(), rows, logits.data(), ld, kV);
        const std::vector<float> a = synth_a(), b = synth_b();
        double max_err = 0.0, max_delta = 0.0;
        for (int64_t t = 0; t < rows; ++t) {
            double z64[kR];
            for (int64_t j = 0; j < kR; ++j) {
                z64[j] = 0.0;
                for (int64_t k = 0; k < kD; ++k) z64[j] += (double)a[(size_t)(j * kD + k)] * (double)h[(size_t)(t * kD + k)];
                FAF_CHECK(std::fabs(z64[j] - (double)z[(size_t)(t * kR + j)]) <= 1e-6 * (1.0 + std::fabs(z64[j])),
                            "z[", t, ", ", j, "] = ", z[(size_t)(t * kR + j)], ", expected ", z64[j]);
            }
            for (int64_t id = 0; id < ld; ++id) {
                double delta = 0.0;
                if (id < kV)
                    for (int64_t j = 0; j < kR; ++j) delta += (double)b[(size_t)(id * kR + j)] * z64[j];
                delta *= 2.0 * strength;
                const double got = (double)logits[(size_t)(t * ld + id)] - (double)before[(size_t)(t * ld + id)];
                if (id >= kV) FAF_CHECK(got == 0.0, "logit [", t, ", ", id, "] past the adapter's ids moved by ", got);
                max_err = std::max(max_err, std::fabs(got - delta));
                max_delta = std::max(max_delta, std::fabs(delta));
            }
        }
        FAF_CHECK(max_delta > 1.0, "the test's deltas are all tiny (", max_delta, ") - it checks nothing");
        FAF_CHECK(max_err <= 2e-5 * max_delta, "strength ", strength, ": delta off by ", max_err, " (largest delta ",
                    max_delta, ")");
    }
    std::printf("  [PASS] test_reference_math\n");
}

// A published adapter: what the issue's two adapters must load as, the refusal on the other model's size, and
// (with ref) tools/lm_head_lora_ref.py's independent NumPy numbers for the same inputs.
void test_real_adapter(const std::string &dir, int64_t d, const std::string &ref) {
    const LmHeadLora l = as_lm_head_ref(load_lora(dir));
    constexpr int64_t kVocab = 248320;
    FAF_CHECK((l.rank == 29 || l.rank == 37) && l.d == d && l.vocab == kVocab, dir, ": rank ", l.rank, ", d ", l.d, ", vocab ", l.vocab,
                ", expected 29 or 37 / ", d, " / ", kVocab);
    FAF_CHECK(l.scale == 1.0f && l.rounded == 0, dir, ": scale ", l.scale, ", rounded ", l.rounded,
                ", expected 1 (lora_alpha = r) and a BF16 file");
    FAF_CHECK(!l.base_model.empty(), dir, ": no base_model_name_or_path");
    l.check_model(d, kVocab, "the model it is for");
    const int64_t other_d = d == 2048 ? 2560 : 2048;
    expect_error("the other model's hidden size", [&] { l.check_model(other_d, kVocab, "the other model"); },
                 {"another model", l.base_model.c_str()});
    FAF_CHECK(load_lora(dir, 0.8).scale == 0.8f, dir, ": scale at strength 0.8");
    std::printf("  [PASS] %s: %s, rank %lld, A [%lld, %lld], B [%lld, %lld], scale %g, fingerprint %016llx\n", dir.c_str(),
                l.base_model.c_str(), (long long)l.rank, (long long)l.rank, (long long)l.d, (long long)l.vocab,
                (long long)l.rank, (double)l.scale, (unsigned long long)l.fingerprint);
    if (ref.empty()) return;

    // The reference file: "LMLORAR1", int64 rows / d / vocab / rank, float64 strength, then FP32 h [rows, d],
    // z [rows, rank] and delta [rows, vocab] (z and delta evaluated in FP64 by NumPy, rounded once; the script
    // takes lora_alpha / r from adapter_config.json itself, so the scale is compared through the deltas).
    std::ifstream f(ref, std::ios::binary);
    FAF_CHECK(f.good(), "can't open the reference file ", ref);
    char magic[8];
    int64_t dims[4];
    double scale = 0.0;
    f.read(magic, 8), f.read(reinterpret_cast<char *>(dims), sizeof dims), f.read(reinterpret_cast<char *>(&scale), 8);
    FAF_CHECK(f.good() && std::memcmp(magic, "LMLORAR1", 8) == 0, ref, ": not a reference file");
    const int64_t rows = dims[0];
    FAF_CHECK(rows >= 1 && rows <= 64 && dims[1] == l.d && dims[2] == l.vocab && dims[3] == l.rank, ref, ": made for [",
                dims[0], " rows, d ", dims[1], ", vocab ", dims[2], ", rank ", dims[3], "], the adapter is d ", l.d,
                ", vocab ", l.vocab, ", rank ", l.rank);
    const LmHeadLora ls = as_lm_head_ref(load_lora(dir, scale));  // at the file's strength
    std::vector<float> h((size_t)(rows * l.d)), z_ref((size_t)(rows * l.rank)), d_ref((size_t)(rows * l.vocab));
    f.read(reinterpret_cast<char *>(h.data()), (std::streamsize)(h.size() * 4));
    f.read(reinterpret_cast<char *>(z_ref.data()), (std::streamsize)(z_ref.size() * 4));
    f.read(reinterpret_cast<char *>(d_ref.data()), (std::streamsize)(d_ref.size() * 4));
    FAF_CHECK(f.good(), ref, ": truncated");

    std::vector<float> z((size_t)(rows * l.rank)), logits((size_t)(rows * l.vocab), 0.0f);
    lm_head_lora_z_reference(ls, h.data(), rows, z.data());
    double z_err = 0.0, z_max = 0.0;
    for (size_t i = 0; i < z.size(); ++i) {
        z_err = std::max(z_err, std::fabs((double)z[i] - (double)z_ref[i]));
        z_max = std::max(z_max, std::fabs((double)z_ref[i]));
    }
    FAF_CHECK(z_max > 1e-3 && z_err <= 1e-6 * (1.0 + z_max), ref, ": z = A * h off by ", z_err, " (largest |z| ", z_max, ")");
    lm_head_lora_add_reference(ls, z.data(), rows, logits.data(), l.vocab, l.vocab);  // onto zeros: the delta itself
    double d_err = 0.0, d_max = 0.0;
    int64_t nonzero = 0;
    for (size_t i = 0; i < logits.size(); ++i) {
        d_err = std::max(d_err, std::fabs((double)logits[i] - (double)d_ref[i]));
        d_max = std::max(d_max, std::fabs((double)d_ref[i]));
        nonzero += d_ref[i] != 0.0f;
    }
    FAF_CHECK(d_max > 1e-2 && nonzero > rows * 1000, ref, ": the reference deltas are (nearly) all zero - largest ", d_max,
                ", ", nonzero, " non-zero");
    // FP32 fma chain over the rank against FP64: a few ulp of the largest partial sum.
    FAF_CHECK(d_err <= 2e-5 * (1.0 + d_max), ref, ": delta off by ", d_err, " (largest |delta| ", d_max, ")");
    std::printf("  [PASS] %s vs %s: %lld rows at strength %g, z max err %.3g (max |z| %.3g), delta max err %.3g (max |delta| "
                "%.3g, %lld non-zero)\n",
                dir.c_str(), ref.c_str(), (long long)rows, scale, z_err, z_max, d_err, d_max, (long long)nonzero);
}


void test_general_lora_load() {
    TempDir tmp("genload");
    const std::string qk_a = "base_model.model.layers.0.self_attn.q_proj.lora_A.weight";
    const std::string qk_b = "base_model.model.layers.0.self_attn.q_proj.lora_B.weight";
    const std::string op_a = "base_model.model.layers.1.linear_attn.out_proj.lora_A.weight";
    const std::string op_b = "base_model.model.layers.1.linear_attn.out_proj.lora_B.weight";
    const std::string lh_a = "base_model.model.lm_head.lora_A.weight";
    const std::string lh_b = "base_model.model.lm_head.lora_B.weight";

    for (int64_t r : {1, 8, 16, 64, 256}) {
        std::vector<float> a_q((size_t)(r * 8)), b_q((size_t)(16 * r));
        std::vector<float> a_o((size_t)(r * 12)), b_o((size_t)(8 * r));
        for (size_t i = 0; i < a_q.size(); ++i) a_q[i] = 0.0625f * (float)((int)(i % 7) - 3);
        for (size_t i = 0; i < b_q.size(); ++i) b_q[i] = 0.125f * (float)((int)(i % 5) - 2);
        for (size_t i = 0; i < a_o.size(); ++i) a_o[i] = 0.0625f * (float)((int)(i % 3) - 1);
        for (size_t i = 0; i < b_o.size(); ++i) b_o[i] = 0.125f * (float)((int)(i % 9) - 4);
        const std::string cfg =
            config_json(r, 8, {{"target_modules", "[\"q_proj\",\"out_proj\"]"}, {"use_rslora", "true"}});
        const std::vector<Tensor> t_fwd = {
            {qk_a, "BF16", {r, 8}, bytes_of(bf16_of(a_q))},
            {qk_b, "BF16", {16, r}, bytes_of(bf16_of(b_q))},
            {op_a, "F32", {r, 12}, bytes_of(a_o)},
            {op_b, "F32", {8, r}, bytes_of(b_o)},
        };
        const std::vector<Tensor> t_rev(t_fwd.rbegin(), t_fwd.rend());
        const LoraAdapter l1 = load_lora(make_adapter(tmp, "r" + std::to_string(r), cfg, t_fwd), 0.5);
        const LoraAdapter l2 = load_lora(make_adapter(tmp, "rr" + std::to_string(r), cfg, t_rev), 0.5);
        FAF_CHECK(l1.rank == r && l1.modules.size() == 2, "rank ", r, " load mismatch");
        FAF_CHECK(!l1.has_lm_head() && l1.has_hidden_layers(), "target flags wrong");
        FAF_CHECK(l1.fingerprint != 0 && l1.fingerprint == l2.fingerprint,
                  "tensor order changed fingerprint at rank ", r);
        const float want_scale = (float)((8.0 / std::sqrt((double)r)) * 0.5);
        FAF_CHECK(std::fabs(l1.scale - want_scale) <= 1e-6f, "rsLoRA scale wrong at rank ", r);
        const LoraAdapter z = load_lora(make_adapter(tmp, "rz" + std::to_string(r), cfg, t_fwd), 0.0);
        FAF_CHECK(z.is_noop() && z.scale == 0.0f && z.fingerprint == 0, "strength=0 must be exact no-op");
        FAF_CHECK(z.estimated_device_bytes() == 0 && z.estimated_scratch_bytes(4096, 8) == 0,
                  "no-op adapter must estimate 0 device/scratch bytes");
    }

    {
        constexpr int64_t r = 4, d = 8, vocab = 16;
        std::vector<float> a_q((size_t)(r * d), 0.25f), b_q((size_t)(16 * r), 0.5f);
        std::vector<float> a_l((size_t)(r * d), 0.5f), b_l((size_t)(vocab * r), -0.25f);
        std::vector<uint16_t> a_f16;
        for (float v : a_q) {
            uint32_t u;
            std::memcpy(&u, &v, 4);
            const uint32_t e = ((u >> 23) & 0xffu) - 127 + 15;
            a_f16.push_back((uint16_t)(((u >> 16) & 0x8000u) | (e << 10) | ((u >> 13) & 0x3ffu)));
        }
        const std::string cfg = config_json(r, 8, {{"target_modules", "[\"q_proj\",\"lm_head\"]"}});
        const std::string dir = make_adapter(tmp, "q4combo", cfg, {
            {qk_a, "F16", {r, d}, bytes_of(a_f16)},
            {qk_b, "BF16", {16, r}, bytes_of(bf16_of(b_q))},
            {lh_a, "F32", {r, d}, bytes_of(a_l)},
            {lh_b, "BF16", {vocab, r}, bytes_of(bf16_of(b_l))},
        });
        const LoraAdapter a = load_lora(dir, 1.0);
        FAF_CHECK(a.has_lm_head() && a.has_hidden_layers(), "combo flags wrong");
        const LoraModule *lm = a.find_lm_head();
        FAF_CHECK(lm != nullptr && lm->in_dim == d && lm->out_dim == vocab && lm->rank == r && a.scale == 2.0f,
                  "find_lm_head wrong");
        const LoraModelSpec qspec = make_qwen4_lora_spec(
            "test-q4", "qwen4moe", d, vocab, 2, {true, false}, /*shared_separate=*/true,
            1, 2, 8, 8, /*hq=*/2, /*hkv=1*/1, /*hd=*/4, /*idx_h=*/1, /*idx_d=*/4, /*inter=*/16);
        a.check_model(qspec);
        // PEFT may use a suffix in target_modules while retaining mlp. in the tensor keys.
        for (const std::string proj : {"gate_proj", "up_proj", "down_proj"}) {
            const auto target = "shared_expert." + proj;
            const bool down = proj == "down_proj";
            const auto load = [&](const std::string &name, const std::string &config, const std::string &key) {
                const auto base = "base_model.model.layers.0." + key;
                const auto json = config_json(r, 8, {{"target_modules", "[\"" + config + "\"]"}});
                auto adapter = load_lora(make_adapter(tmp, name + proj, json, {
                    {base + ".lora_A.weight", "BF16", {r, down ? 16 : d}, bytes_of(bf16_of(down ? b_q : a_q))},
                    {base + ".lora_B.weight", "BF16", {down ? d : 16, r}, bytes_of(bf16_of(down ? a_q : b_q))},
                }));
                adapter.check_model(qspec);
                return adapter.fingerprint;
            };
            const auto full = "mlp." + target;
            const auto expected = load("full", full, full);
            FAF_CHECK(load("suffix", target, full) == expected && load("short", "0." + target, target) == expected,
                      "shared expert alias changed the adapter: ", target);
        }
        const LoraModelSpec bad_spec = make_qwen4_lora_spec(
            "wrong-q4", "qwen4moe", 16, vocab, 2, {true, false}, true,
            1, 2, 8, 8, 2, 1, 4, 1, 4, 16);
        expect_error("wrong model spec", [&] { a.check_model(bad_spec); },
                     {"Test/Model", "[4, 8]", "expects input dim 16"});
    }
    {
        constexpr int64_t r = 2, d = 8, vocab = 16;
        const std::vector<Mistral5LoraBlockDesc> blocks = {{'M', '-'}, {'*', 'E'}};
        const LoraModelSpec mspec = make_mistral5_lora_spec(
            "test-m5", d, vocab, blocks, /*q_dim=*/8, /*kv_dim=*/4, /*idx_h=*/1, /*idx_d=*/4,
            /*hidden=*/16, /*exp_hidden=*/12, /*exp_latent=*/6,
            /*gdp_hk=*/1, /*gdp_hv=*/1, /*gdp_dk=*/4, /*gdp_dv=*/4, /*gdp_nh=*/2);
        const std::string cfg = config_json(r, 4, {{"target_modules", "[\"w1\",\"shared_experts.w2\",\"output\"]"}});
        const std::string dir = make_adapter(tmp, "m5ok", cfg, {
            {"layers.1.ffn.ffn.w1.lora_A.weight", "BF16", {r, d}, bytes_of(bf16_of(std::vector<float>(r * d, 0.25f)))},
            {"layers.1.ffn.ffn.w1.lora_B.weight", "BF16", {16, r}, bytes_of(bf16_of(std::vector<float>(16 * r, 0.25f)))},
            {"layers.2.shared_experts.w2.lora_A.weight", "BF16", {r, 12}, bytes_of(bf16_of(std::vector<float>(r * 12, 0.25f)))},
            {"layers.2.shared_experts.w2.lora_B.weight", "BF16", {d, r}, bytes_of(bf16_of(std::vector<float>(d * r, 0.25f)))},
            {"output.lora_A.weight", "BF16", {r, d}, bytes_of(bf16_of(std::vector<float>(r * d, 0.25f)))},
            {"output.lora_B.weight", "BF16", {vocab, r}, bytes_of(bf16_of(std::vector<float>(vocab * r, 0.25f)))},
        });
        load_lora(dir).check_model(mspec);
    }
    std::printf("  [PASS] test_general_lora_load\n");
}

void test_general_lora_refusals() {
    TempDir tmp("genrefuse");
    const std::string qk_a = "base_model.model.layers.0.self_attn.q_proj.lora_A.weight";
    const std::string qk_b = "base_model.model.layers.0.self_attn.q_proj.lora_B.weight";
    const std::vector<Tensor> ok = {
        {qk_a, "BF16", {kR, kD}, bytes_of(bf16_of(synth_a()))},
        {qk_b, "BF16", {kV, kR}, bytes_of(bf16_of(synth_b()))},
    };
    const auto load_g = [&](const std::string &name, const std::string &cfg, const std::vector<Tensor> &t) {
        const std::string dir = make_adapter(tmp, name, cfg, t);
        return [dir] { load_lora(dir); };
    };
    const std::string qcfg = config_json(kR, 6, {{"target_modules", "[\"q_proj\"]"}});

    expect_error("LOHA", load_g("loha", config_json(kR, 6, {{"peft_type", "\"LOHA\""}, {"target_modules", "[\"q_proj\"]"}}), ok), {"peft_type", "LORA"});
    expect_error("LOKR", load_g("lokr", config_json(kR, 6, {{"peft_type", "\"LOKR\""}, {"target_modules", "[\"q_proj\"]"}}), ok), {"peft_type", "LORA"});
    expect_error("DoRA", load_g("dora", config_json(kR, 6, {{"target_modules", "[\"q_proj\"]"}, {"use_dora", "true"}}), ok), {"use_dora"});
    expect_error("modules_to_save", load_g("mts", config_json(kR, 6, {{"target_modules", "[\"q_proj\"]"}, {"modules_to_save", "[\"lm_head\"]"}}), ok), {"modules_to_save"});
    expect_error("rank_pattern", load_g("rp", config_json(kR, 6, {{"target_modules", "[\"q_proj\"]"}, {"rank_pattern", "{\"q_proj\":4}"}}), ok), {"rank_pattern"});
    expect_error("alpha_pattern", load_g("ap", config_json(kR, 6, {{"target_modules", "[\"q_proj\"]"}, {"alpha_pattern", "{\"q_proj\":4}"}}), ok), {"alpha_pattern"});
    expect_error("bias", load_g("bias", config_json(kR, 6, {{"target_modules", "[\"q_proj\"]"}, {"bias", "\"lora_only\""}}), ok), {"bias", "none"});
    expect_error("fan_in_fan_out", load_g("fifo", config_json(kR, 6, {{"target_modules", "[\"q_proj\"]"}, {"fan_in_fan_out", "true"}}), ok), {"fan_in_fan_out"});
    expect_error("unknown target", load_g("unk", config_json(kR, 6, {{"target_modules", "[\"q_proj\",\"bogus_proj\"]"}}), ok), {"unsupported", "bogus_proj"});
    {
        const auto al = load_lora(make_adapter(tmp, "alllin", config_json(kR, 6, {{"target_modules", "\"all-linear\""}}), ok));
        FAF_CHECK(al.modules.size() == 1, "all-linear should load valid q_proj pair");
        const auto rx = load_lora(make_adapter(tmp, "regex_tm", config_json(kR, 6, {{"target_modules", "\".*layers\\\\.0\\\\.self_attn\\\\.(q_proj)$\""}}), ok));
        FAF_CHECK(rx.modules.size() == 1, "regex target_modules should load valid q_proj pair");
        const std::string fp_cfg = config_json(kR, 6, {{"target_modules", "[\"model.layers.0.self_attn.q_proj\"]"}});
        const auto fp = load_lora(make_adapter(tmp, "fullpath_tm", fp_cfg, ok));
        FAF_CHECK(fp.modules.size() == 1, "full-path target_modules should load valid q_proj pair");
        const int64_t hr = 2, hd = 8, hv = 20;
        const LoraModelSpec hfm = make_mistral5_lora_spec(
            "tiny-m5-hf", hd, hv, {{'M', 'E'}, {'*', 'E'}}, 12, 4, 2, 4, 16, 10, 6, 2, 2, 4, 4, 2, true);
        const std::vector<Tensor> hft = {
            {"language_model.model.layers.0.self_attn.in_proj_qkv.lora_A.weight", "BF16", {hr, hd}, bytes_of(bf16_of(std::vector<float>(hr * hd, 0.1f)))},
            {"language_model.model.layers.0.self_attn.in_proj_qkv.lora_B.weight", "BF16", {8 + 16 + 16, hr}, bytes_of(bf16_of(std::vector<float>(40 * hr, 0.1f)))},
            {"language_model.model.layers.0.self_attn.o_proj.lora_A.weight", "BF16", {hr, 8}, bytes_of(bf16_of(std::vector<float>(hr * 8, 0.1f)))},
            {"language_model.model.layers.0.self_attn.o_proj.lora_B.weight", "BF16", {hd, hr}, bytes_of(bf16_of(std::vector<float>(hd * hr, 0.1f)))},
            {"language_model.model.layers.0.mlp.shared_experts.down_proj.lora_A.weight", "BF16", {hr, 10}, bytes_of(bf16_of(std::vector<float>(hr * 10, 0.1f)))},
            {"language_model.model.layers.0.mlp.shared_experts.down_proj.lora_B.weight", "BF16", {hd, hr}, bytes_of(bf16_of(std::vector<float>(hd * hr, 0.1f)))},
            {"language_model.model.layers.0.mlp.routed_expert_up_proj.lora_A.weight", "BF16", {hr, 6}, bytes_of(bf16_of(std::vector<float>(hr * 6, 0.1f)))},
            {"language_model.model.layers.0.mlp.routed_expert_up_proj.lora_B.weight", "BF16", {hd, hr}, bytes_of(bf16_of(std::vector<float>(hd * hr, 0.1f)))},
            {"language_model.model.layers.1.self_attn.o_proj.lora_A.weight", "BF16", {hr, 12}, bytes_of(bf16_of(std::vector<float>(hr * 12, 0.1f)))},
            {"language_model.model.layers.1.self_attn.o_proj.lora_B.weight", "BF16", {hd, hr}, bytes_of(bf16_of(std::vector<float>(hd * hr, 0.1f)))},
        };
        const std::string hfc = config_json(hr, 6, {{"target_modules", "[\"in_proj_qkv\",\"o_proj\",\"mlp.shared_experts.down_proj\",\"mlp.routed_expert_up_proj\"]"}});
        const auto hf_ad = load_lora(make_adapter(tmp, "m5hf", hfc, hft));
        FAF_CHECK(hf_ad.is_hf_block_indexed(), "expected HF block-indexed flag");
        hf_ad.check_model(hfm);
        std::vector<Tensor> mixt = hft;
        mixt.push_back({"layers.1.attention.wq.lora_A.weight", "BF16", {hr, hd}, bytes_of(bf16_of(std::vector<float>(hr * hd, 0.1f)))});
        mixt.push_back({"layers.1.attention.wq.lora_B.weight", "BF16", {12, hr}, bytes_of(bf16_of(std::vector<float>(12 * hr, 0.1f)))});
        expect_error("mixed HF and native M5", load_g("m5mix", config_json(hr, 6, {{"target_modules", "\"all-linear\""}}), mixt), {"mixes HF block-indexed"});
        std::vector<Tensor> expt = ok;
        expt.push_back({"base_model.model.layers.0.mlp.experts.lora_A.weight", "BF16", {kR, 4}, bytes_of(bf16_of(std::vector<float>(kR * 4, 0.1f)))});
        expt.push_back({"base_model.model.layers.0.mlp.experts.lora_B.weight", "BF16", {kD, kR}, bytes_of(bf16_of(std::vector<float>(kD * kR, 0.1f)))});
        expect_error("unsupported mlp.experts", load_g("mlpexp", config_json(kR, 6, {{"target_modules", "[\"q_proj\"]"}}), expt), {"mlp.experts"});
    }
    expect_error("r=0", load_g("r0", config_json(0, 6, {{"target_modules", "[\"q_proj\"]"}}), ok), {".r = 0"});
    expect_error("r=257", load_g("r257", config_json(257, 6, {{"target_modules", "[\"q_proj\"]"}}), ok), {".r = 257"});
    expect_error("orphan A", load_g("orph", qcfg, {ok[0]}), {"orphan", "lora_B.weight"});
    std::vector<Tensor> extra = ok;
    extra.push_back({"layers.0.self_attn.k_proj.lora_A.weight", "BF16", {kR, kD}, ok[0].bytes});
    expect_error("target absent from config", load_g("unlisted", qcfg, extra), {"k_proj", "target_modules"});
    std::vector<uint16_t> inf_a = bf16_of(synth_a());
    inf_a[2] = 0x7f80;
    expect_error("Inf in tensor", load_g("infa", qcfg, {{qk_a, "BF16", {kR, kD}, bytes_of(inf_a)}, ok[1]}), {"finite"});

    const std::string dup_dir = tmp.path + "/dupjson";
    fs::create_directories(dup_dir);
    write_text(dup_dir + "/adapter_config.json",
               "{\"peft_type\":\"LORA\",\"target_modules\":[\"q_proj\"],\"r\":3,\"lora_alpha\":6,\"r\":4}");
    write_safetensors(dup_dir + "/adapter_model.safetensors", ok);
    expect_error("duplicate JSON key", [&] { load_lora(dup_dir); }, {"duplicate JSON key", "'r'"});

    const std::string esc_src = tmp.path + "/outside.safetensors";
    write_safetensors(esc_src, ok);
    const std::string sym_dir = tmp.path + "/symesc";
    fs::create_directories(sym_dir);
    write_text(sym_dir + "/adapter_config.json", qcfg);
    fs::create_symlink(esc_src, sym_dir + "/adapter_model.safetensors");
    expect_error("escaping symlink", [&] { load_lora(sym_dir); }, {"outside adapter directory"});

    const std::string trunc_dir = make_adapter(tmp, "trunc", qcfg, ok);
    const std::string st_p = trunc_dir + "/adapter_model.safetensors";
    fs::resize_file(st_p, fs::file_size(st_p) - 4);
    expect_error("truncated safetensors", [&] { load_lora(trunc_dir); }, {"truncated"});

    const std::string ovf_dir = tmp.path + "/ovf";
    fs::create_directories(ovf_dir);
    write_text(ovf_dir + "/adapter_config.json", qcfg);
    {
        const std::string hdr = "{\"" + qk_a + "\":{\"dtype\":\"BF16\",\"shape\":[3,9000000000000000,1000],\"data_offsets\":[0,16]}}";
        std::ofstream f(ovf_dir + "/adapter_model.safetensors", std::ios::binary);
        const uint64_t hl = hdr.size();
        f.write(reinterpret_cast<const char *>(&hl), 8);
        f.write(hdr.data(), (std::streamsize)hdr.size());
        std::string pad(16, 0);
        f.write(pad.data(), 16);
    }
    expect_error("int64 shape overflow", [&] { load_lora(ovf_dir); }, {"overflows"});

    const std::string good = make_adapter(tmp, "ggood", qcfg, ok);
    for (double s : {-1.0, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()})
        expect_error("bad strength", [&] { load_lora(good, s); }, {"strength"});

    const std::string big_dir = tmp.path + "/bigcfg";
    fs::create_directories(big_dir);
    write_safetensors(big_dir + "/adapter_model.safetensors", ok);
    {
        std::ofstream f(big_dir + "/adapter_config.json", std::ios::binary);
        std::string pad(4ull * 1024 * 1024 + 16, ' ');
        f << pad;
    }
    expect_error("oversized config", [&] { load_lora(big_dir); }, {"exceeds max"});
    std::printf("  [PASS] test_general_lora_refusals\n");
}

void test_general_lora_reference_fp64() {
    LoraModule m;
    m.target = LoraTargetKind::QProj;
    m.layer = 0;
    m.peft_name = "layers.0.self_attn.q_proj";
    m.rank = 4;
    m.in_dim = 8;
    m.out_dim = 6;
    m.a_bf16.resize((size_t)(m.rank * m.in_dim));
    m.b_bf16.resize((size_t)(m.out_dim * m.rank));
    for (size_t i = 0; i < m.a_bf16.size(); ++i) m.a_bf16[i] = f32_to_bf16_bits(0.125f * (float)((int)(i % 7) - 3));
    for (size_t i = 0; i < m.b_bf16.size(); ++i) m.b_bf16[i] = f32_to_bf16_bits(0.25f * (float)((int)(i % 5) - 2));

    constexpr int64_t rows = 5, ld = 12, col_off = 3;
    std::vector<float> x((size_t)(rows * m.in_dim)), y64((size_t)(rows * ld)), y32, z((size_t)(rows * m.rank));
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.29f * (float)i) * 2.0f;
    for (size_t i = 0; i < y64.size(); ++i) y64[i] = std::cos(0.13f * (float)i) * 5.0f;
    y32 = y64;
    const std::vector<float> orig = y64;
    for (int64_t t = 0; t < rows; ++t) {
        for (int64_t j = 0; j < m.rank; ++j) {
            double acc = 0.0;
            for (int64_t k = 0; k < m.in_dim; ++k)
                acc += (double)bf16_bits_to_f32(m.a_bf16[(size_t)(j * m.in_dim + k)]) * (double)x[(size_t)(t * m.in_dim + k)];
            z[(size_t)(t * m.rank + j)] = (float)acc;
        }
    }
    lora_linear_delta_reference_f64(m, 0.75, x.data(), rows, y64.data(), ld, col_off);
    lora_linear_delta_reference_f32_fma(m, 0.75f, z.data(), rows, y32.data(), ld, col_off);
    for (int64_t t = 0; t < rows; ++t) {
        for (int64_t o = 0; o < ld; ++o) {
            const size_t idx = (size_t)(t * ld + o);
            if (o < col_off || o >= col_off + m.out_dim) {
                FAF_CHECK(y64[idx] == orig[idx] && y32[idx] == orig[idx], "out-of-slice column modified");
            } else {
                FAF_CHECK(std::fabs(y64[idx] - y32[idx]) <= 1e-5f * (1.0f + std::fabs(y64[idx])),
                          "f64 vs f32_fma mismatch: ", y64[idx], " vs ", y32[idx]);
            }
        }
    }
    std::printf("  [PASS] test_general_lora_reference_fp64\n");
}

void test_memory_plan_lora() {
    MemoryPlanInput mi;
    mi.adapt = false;
    mi.mem_available = 10ull << 30;
    mi.prompt_cache = false;
    mi.capacity = 4096;
    mi.state_bytes = [](int64_t) { return uint64_t(1ull << 30); };
    mi.slots = 8;
    mi.slot_bytes = 1ull << 30;
    mi.lora_device_bytes = 2ull << 30;
    mi.lora_scratch_bytes = 5ull << 30;
    mi.lora_host_bytes = 1ull << 30;
    mi.lora_preallocated = false;
    const MemoryPlan ref = plan_memory(mi);
    FAF_CHECK(ref.refuse, "memory_plan must refuse when pending LoRA bytes push need above MemAvailable");

    mi.lora_preallocated = true;
    const MemoryPlan ok = plan_memory(mi);
    FAF_CHECK(!ok.refuse, "memory_plan must pass when LoRA bytes are already preallocated");
    bool saw_lora_info = false;
    for (const std::string &line : ok.info)
        if (line.find("LoRA device") != std::string::npos) saw_lora_info = true;
    FAF_CHECK(saw_lora_info, "memory_plan must emit LoRA bytes info line");
    std::printf("  [PASS] test_memory_plan_lora\n");
}

void test_hf_m5_and_uniform_patterns() {
    TempDir tmp("hfm5compat");
    constexpr int64_t r = 4, d = 8, vocab = 16;
    const std::vector<Mistral5LoraBlockDesc> blocks = {{'M', '-'}, {'*', 'E'}};
    const LoraModelSpec mspec_hf = make_mistral5_lora_spec(
        "test-m5-hf", d, vocab, blocks, /*q_dim=*/8, /*kv_dim=*/4, /*idx_h=*/1, /*idx_d=*/4,
        /*hidden=*/16, /*exp_hidden=*/12, /*exp_latent=*/6,
        /*gdp_hk=*/1, /*gdp_hv=*/1, /*gdp_dk=*/4, /*gdp_dv=*/4, /*gdp_nh=*/2, /*hf_block_indexed=*/true);
    const LoraModelSpec mspec_nat = make_mistral5_lora_spec(
        "test-m5-nat", d, vocab, blocks, /*q_dim=*/8, /*kv_dim=*/4, /*idx_h=*/1, /*idx_d=*/4,
        /*hidden=*/16, /*exp_hidden=*/12, /*exp_latent=*/6,
        /*gdp_hk=*/1, /*gdp_hv=*/1, /*gdp_dk=*/4, /*gdp_dv=*/4, /*gdp_nh=*/2, /*hf_block_indexed=*/false);
    const auto bf = [&](int64_t n) { return bytes_of(bf16_of(std::vector<float>((size_t)n, 0.25f))); };

    // 1. Uniform rank_pattern + alpha_pattern + short layer-prefixed target_modules ("2.attention.wo")
    {
        const std::string cfg = config_json(r, 8, {
            {"target_modules", R"(["0.attention.wo","shared_experts.w1"])"},
            {"rank_pattern", R"({"layers.0.attention.wo":4,"layers.2.shared_experts.w1":4})"},
            {"alpha_pattern", R"({"layers.0.attention.wo":8.0,"layers.2.shared_experts.w1":8})"},
        });
        const std::string dir = make_adapter(tmp, "unif_ok", cfg, {
            {"base_model.model.layers.0.attention.wo.lora_A.weight", "BF16", {r, 4}, bf(r * 4)},
            {"base_model.model.layers.0.attention.wo.lora_B.weight", "BF16", {d, r}, bf(d * r)},
            {"base_model.model.layers.2.shared_experts.w1.lora_A.weight", "BF16", {r, d}, bf(r * d)},
            {"base_model.model.layers.2.shared_experts.w1.lora_B.weight", "BF16", {12, r}, bf(12 * r)},
        });
        load_lora(dir).check_model(mspec_nat);
    }
    // Reject non-uniform rank_pattern
    {
        const std::string cfg = config_json(r, 8, {
            {"target_modules", R"(["0.attention.wo"])"},
            {"rank_pattern", R"({"layers.0.attention.wo":8})"},
        });
        const std::string dir = make_adapter(tmp, "bad_rp", cfg, {
            {"base_model.model.layers.0.attention.wo.lora_A.weight", "BF16", {r, 4}, bf(r * 4)},
            {"base_model.model.layers.0.attention.wo.lora_B.weight", "BF16", {d, r}, bf(d * r)},
        });
        expect_error("non-uniform rank_pattern", [&] { load_lora(dir); }, {"uniform rank 4"});
    }
    // Reject non-uniform alpha_pattern
    {
        const std::string cfg = config_json(r, 8, {
            {"target_modules", R"(["0.attention.wo"])"},
            {"alpha_pattern", R"({"layers.0.attention.wo":16.0})"},
        });
        const std::string dir = make_adapter(tmp, "bad_ap", cfg, {
            {"base_model.model.layers.0.attention.wo.lora_A.weight", "BF16", {r, 4}, bf(r * 4)},
            {"base_model.model.layers.0.attention.wo.lora_B.weight", "BF16", {d, r}, bf(d * r)},
        });
        expect_error("non-uniform alpha_pattern", [&] { load_lora(dir); }, {"uniform lora_alpha 8"});
    }
    // Reject unsupported short layer-prefixed target_modules ("21.mlp.experts")
    {
        const std::string cfg = config_json(r, 8, {{"target_modules", R"(["21.mlp.experts"])"}});
        const std::string dir = make_adapter(tmp, "bad_short", cfg, {
            {"base_model.model.layers.0.attention.wo.lora_A.weight", "BF16", {r, 4}, bf(r * 4)},
            {"base_model.model.layers.0.attention.wo.lora_B.weight", "BF16", {d, r}, bf(d * r)},
        });
        expect_error("unsupported short layer target", [&] { load_lora(dir); }, {"21.mlp.experts"});
    }
    // 2. HF Mistral 5 fc1_latent_proj / fc2_latent_proj + mixer.{q,k,v,o}_proj on GDP (0) and DSA (1)
    {
        const std::string cfg = config_json(r, 8, {
            {"target_modules", R"json("model.language_model.layers.[\\d]+.(mixer.(q_proj|k_proj|v_proj|o_proj)|mlp.(fc1_latent_proj|fc2_latent_proj))")json"},
        });
        const std::string dir = make_adapter(tmp, "m5_hf_mix_lat", cfg, {
            {"base_model.model.model.language_model.layers.0.mixer.q_proj.lora_A.weight", "BF16", {r, d}, bf(r * d)},
            {"base_model.model.model.language_model.layers.0.mixer.q_proj.lora_B.weight", "BF16", {4, r}, bf(4 * r)},
            {"base_model.model.model.language_model.layers.0.mixer.k_proj.lora_A.weight", "BF16", {r, d}, bf(r * d)},
            {"base_model.model.model.language_model.layers.0.mixer.k_proj.lora_B.weight", "BF16", {8, r}, bf(8 * r)},
            {"base_model.model.model.language_model.layers.0.mixer.v_proj.lora_A.weight", "BF16", {r, d}, bf(r * d)},
            {"base_model.model.model.language_model.layers.0.mixer.v_proj.lora_B.weight", "BF16", {8, r}, bf(8 * r)},
            {"base_model.model.model.language_model.layers.0.mixer.o_proj.lora_A.weight", "BF16", {r, 4}, bf(r * 4)},
            {"base_model.model.model.language_model.layers.0.mixer.o_proj.lora_B.weight", "BF16", {d, r}, bf(d * r)},
            {"base_model.model.model.language_model.layers.1.mixer.q_proj.lora_A.weight", "BF16", {r, d}, bf(r * d)},
            {"base_model.model.model.language_model.layers.1.mixer.q_proj.lora_B.weight", "BF16", {8, r}, bf(8 * r)},
            {"base_model.model.model.language_model.layers.1.mixer.k_proj.lora_A.weight", "BF16", {r, d}, bf(r * d)},
            {"base_model.model.model.language_model.layers.1.mixer.k_proj.lora_B.weight", "BF16", {4, r}, bf(4 * r)},
            {"base_model.model.model.language_model.layers.1.mixer.v_proj.lora_A.weight", "BF16", {r, d}, bf(r * d)},
            {"base_model.model.model.language_model.layers.1.mixer.v_proj.lora_B.weight", "BF16", {4, r}, bf(4 * r)},
            {"base_model.model.model.language_model.layers.1.mixer.o_proj.lora_A.weight", "BF16", {r, 8}, bf(r * 8)},
            {"base_model.model.model.language_model.layers.1.mixer.o_proj.lora_B.weight", "BF16", {d, r}, bf(d * r)},
            {"base_model.model.model.language_model.layers.1.mlp.fc1_latent_proj.lora_A.weight", "BF16", {r, d}, bf(r * d)},
            {"base_model.model.model.language_model.layers.1.mlp.fc1_latent_proj.lora_B.weight", "BF16", {6, r}, bf(6 * r)},
            {"base_model.model.model.language_model.layers.1.mlp.fc2_latent_proj.lora_A.weight", "BF16", {r, 6}, bf(r * 6)},
            {"base_model.model.model.language_model.layers.1.mlp.fc2_latent_proj.lora_B.weight", "BF16", {d, r}, bf(d * r)},
        });
        const LoraAdapter a = load_lora(dir);
        FAF_CHECK(a.is_hf_block_indexed() && a.modules.size() == 10, "HF mixer/latent flags wrong");
        a.check_model(mspec_hf);
    }
    std::printf("  [PASS] test_hf_m5_and_uniform_patterns\n");
}

}  // namespace

int main(int argc, char **argv) {
    std::printf("Running LM-head LoRA tests...\n");
    test_load();
    test_refusals();
    test_reference_math();
    test_general_lora_load();
    test_general_lora_refusals();
    test_general_lora_reference_fp64();
    test_memory_plan_lora();
    test_hf_m5_and_uniform_patterns();
    struct Real {
        std::string dir, ref;
        int64_t d = 0;
    };
    std::vector<Real> real;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        FAF_CHECK(i + 1 < argc && (a == "--adapter" || a == "--d" || a == "--ref"), "usage: test_lm_head_lora "
                    "[--adapter DIR --d HIDDEN [--ref FILE]]...; got '", a, "'");
        const std::string v = argv[++i];
        if (a == "--adapter") real.push_back({v, "", 0});
        else {
            FAF_CHECK(!real.empty(), a, " before any --adapter");
            if (a == "--d") real.back().d = std::stoll(v);
            else real.back().ref = v;
        }
    }
    for (const Real &r : real) {
        FAF_CHECK(r.d > 0, "--adapter ", r.dir, " without its --d");
        test_real_adapter(r.dir, r.d, r.ref);
    }
    std::printf("All LM-head LoRA tests passed!\n");
    return 0;
}
