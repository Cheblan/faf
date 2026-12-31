// Export raw little-endian FP32 causal logits rows from the real production prefill path.
//
// Formats:
//   --jsonl PATH    Reads JSONL windows with {"w": <int>, "ids": [<int>...], "positions": [<int>...]}
//                   and writes <out>/window-<w>.ids.json + <out>/window-<w>.bin, where row r in
//                   .bin is the FP32 logit vector at sequence index (first + r) predicting
//                   ids[first + r + 1]. By default first = 0 (all len(ids) - 1 causal rows).
//                   With --from-first-pos, first = positions[0] - 1 (trailing rows only).
//   --ids-bin PATH  Reads raw little-endian int32 token IDs and writes <out>/logits.bin
//                   with (len(ids) - 1 - first) rows starting at --first (default 0).
//
// Supports arch qwen4moe and qwen4exp. Uses the same forward() path, KV cache format, precision
// options, n-gram table, and linear_qw(lm_head) projection as faf-server.

#include "common/check.hpp"
#include "runtime/device_buffer.hpp"
#include "common/hip_runtime.hpp"
#include "formats/faf.hpp"
#include "runtime/mistral5.hpp"
#include "runtime/qwen4exp.hpp"
#include "runtime/qwen4moe.hpp"
#include "runtime/qweight.hpp"
#include "serve/json.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace faf;
namespace fs = std::filesystem;

namespace {

struct Window {
    int64_t w = 0;
    std::vector<int32_t> ids;
    int64_t first = 0;
    std::string out_prefix;  // <out>/window-<w> or <out>/logits
    bool write_ids_json = false;
};

struct DumpConfig {
    std::string weights;
    std::string ngram;
    std::string jsonl;
    std::string ids_bin;
    std::string out_dir;
    int64_t chunk = 8192;
    int64_t batch_rows = 64;
    int64_t first = 0;
    int64_t limit_windows = 0;
    bool from_first_pos = false;
    bool ngram_in_ram = false;
    KvFormat kv = KvFormat::Q8;
    PrecisionOptions prec = {kernels::DrPrecision::HalfU, kernels::AttnPrecision::Fast};
    kernels::Act act = kernels::Act::BF16;
    float yarn_factor = 1.0f;
};

void usage(const char *prog) {
    std::cerr << "Usage: " << prog << " --weights W --ngram N --out DIR (--jsonl FILE | --ids-bin FILE) [options]\n"
              << "Options:\n"
              << "  --chunk N                   Prefill chunk size (default: 8192)\n"
              << "  --batch-rows N              LM-head rows per kernel launch (default: 64)\n"
              << "  --kv q8|bf16                KV cache format (default: q8)\n"
              << "  --gdn-precision half-u|half|fast|exact   [retired/ignored; always uses exact Option 1B]\n"
              << "  --attention-precision fast|exact         [retired/ignored; always uses bf16x2]\n"
              << "  --act bf16|f32              Activation dtype (default: bf16)\n"
              << "  --yarn-factor F             YaRN RoPE factor (default: 1.0)\n"
              << "  --ngram-in-ram              Keep full ngram.table resident in RAM\n"
              << "  --first N                   For --ids-bin: start at logit index N (default: 0)\n"
              << "  --from-first-pos            For --jsonl: start at positions[0] - 1\n"
              << "  --limit N                   For --jsonl: process only the first N windows\n";
}

KvFormat parse_kv(const std::string &s) {
    if (s == "q8") return KvFormat::Q8;
    if (s == "bf16" || s == "act") return KvFormat::Act;
    FAF_FAIL("dump_logits: unsupported --kv '", s, "' (expected q8|bf16)");
}

kernels::DrPrecision parse_gdn_prec(const std::string &s) {
    if (s == "half-u") return kernels::DrPrecision::HalfU;
    if (s == "half") return kernels::DrPrecision::Half;
    if (s == "fast") return kernels::DrPrecision::Fast;
    if (s == "exact") return kernels::DrPrecision::Exact;
    FAF_FAIL("dump_logits: unsupported --gdn-precision '", s, "' (expected half-u|half|fast|exact)");
}

kernels::AttnPrecision parse_attn_prec(const std::string &s) {
    if (s == "fast" || s == "bf16") return kernels::AttnPrecision::Fast;
    if (s == "exact" || s == "bf16x2") return kernels::AttnPrecision::Exact;
    FAF_FAIL("dump_logits: unsupported --attention-precision '", s, "' (expected bf16|fast|bf16x2|exact)");
}

DumpConfig parse_args(int argc, char **argv) {
    DumpConfig c;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char *flag) -> std::string {
            FAF_CHECK(i + 1 < argc, "dump_logits: missing value for ", flag);
            return argv[++i];
        };
        if (a == "--weights") c.weights = need("--weights");
        else if (a == "--ngram") c.ngram = need("--ngram");
        else if (a == "--jsonl") c.jsonl = need("--jsonl");
        else if (a == "--ids-bin") c.ids_bin = need("--ids-bin");
        else if (a == "--out") c.out_dir = need("--out");
        else if (a == "--chunk") c.chunk = std::stoll(need("--chunk"));
        else if (a == "--batch-rows") c.batch_rows = std::stoll(need("--batch-rows"));
        else if (a == "--first") c.first = std::stoll(need("--first"));
        else if (a == "--limit") c.limit_windows = std::stoll(need("--limit"));
        else if (a == "--kv") c.kv = parse_kv(need("--kv"));
        else if (a == "--gdn-precision") c.prec.gdn = parse_gdn_prec(need("--gdn-precision"));
        else if (a == "--attention-precision") c.prec.attention = parse_attn_prec(need("--attention-precision"));
        else if (a == "--act") {
            std::string v = need("--act");
            if (v == "bf16") c.act = kernels::Act::BF16;
            else if (v == "f32") c.act = kernels::Act::F32;
            else FAF_FAIL("dump_logits: unsupported --act '", v, "' (expected bf16|f32)");
        } else if (a == "--yarn-factor") c.yarn_factor = std::stof(need("--yarn-factor"));
        else if (a == "--from-first-pos") c.from_first_pos = true;
        else if (a == "--ngram-in-ram") c.ngram_in_ram = true;
        else if (a == "-h" || a == "--help") {
            usage(argv[0]);
            std::exit(0);
        } else {
            FAF_FAIL("dump_logits: unknown argument '", a, "'");
        }
    }
    if (c.weights.empty() || c.out_dir.empty() || (c.jsonl.empty() == c.ids_bin.empty())) {
        usage(argv[0]);
        std::exit(2);
    }
    FAF_CHECK(c.chunk >= 1, "dump_logits: --chunk must be >= 1");
    FAF_CHECK(c.batch_rows >= 1, "dump_logits: --batch-rows must be >= 1");
    FAF_CHECK(c.first >= 0, "dump_logits: --first must be >= 0");
    return c;
}

std::vector<Window> load_windows(const DumpConfig &cfg) {
    std::vector<Window> wins;
    if (!cfg.jsonl.empty()) {
        std::ifstream f(cfg.jsonl);
        FAF_CHECK(f.is_open(), "dump_logits: cannot open --jsonl '", cfg.jsonl, "'");
        std::string line;
        int64_t ln = 0;
        while (std::getline(f, line)) {
            ++ln;
            if (line.empty()) continue;
            const std::string ctx = cfg.jsonl + ":" + std::to_string(ln);
            json::Value v = json::Value::parse(line);
            const json::Value *wv = v.find("w");
            const json::Value *idv = v.find("ids");
            FAF_CHECK(wv != nullptr && idv != nullptr, ctx, ": expected 'w' and 'ids' keys");
            const auto &ids_arr = idv->as_array(ctx + ".ids");
            Window win;
            win.w = wv->as_int(ctx + ".w");
            win.ids.reserve(ids_arr.size());
            for (const auto &el : ids_arr) {
                int64_t id = el.as_int(ctx + ".ids[]");
                FAF_CHECK(id >= 0 && id <= INT32_MAX, ctx, ": token id out of range: ", id);
                win.ids.push_back((int32_t)id);
            }
            FAF_CHECK(win.ids.size() >= 2, ctx, ": window must have at least 2 tokens");
            if (cfg.from_first_pos) {
                const json::Value *pv = v.find("positions");
                FAF_CHECK(pv != nullptr, ctx, ": expected 'positions' key");
                const auto &pos_arr = pv->as_array(ctx + ".positions");
                FAF_CHECK(!pos_arr.empty(), ctx, ": 'positions' must be non-empty");
                int64_t p0 = pos_arr.front().as_int(ctx + ".positions[0]");
                FAF_CHECK(p0 >= 1 && p0 < (int64_t)win.ids.size(), ctx, ": invalid positions[0]=", p0);
                win.first = p0 - 1;
            } else {
                win.first = 0;
            }
            win.out_prefix = (fs::path(cfg.out_dir) / ("window-" + std::to_string(win.w))).string();
            win.write_ids_json = true;
            wins.push_back(std::move(win));
            if (cfg.limit_windows > 0 && (int64_t)wins.size() >= cfg.limit_windows) break;
        }
        FAF_CHECK(!wins.empty(), "dump_logits: no windows found in '", cfg.jsonl, "'");
    } else {
        FILE *fp = std::fopen(cfg.ids_bin.c_str(), "rb");
        FAF_CHECK(fp != nullptr, "dump_logits: cannot open --ids-bin '", cfg.ids_bin, "'");
        std::fseek(fp, 0, SEEK_END);
        const long bytes = std::ftell(fp);
        std::fseek(fp, 0, SEEK_SET);
        FAF_CHECK(bytes >= 8 && (bytes % 4) == 0, "dump_logits: invalid --ids-bin byte size ", bytes);
        Window win;
        win.ids.resize((size_t)(bytes / 4));
        FAF_CHECK(std::fread(win.ids.data(), 4, win.ids.size(), fp) == win.ids.size(), "dump_logits: short read on --ids-bin");
        std::fclose(fp);
        FAF_CHECK(cfg.first < (int64_t)win.ids.size() - 1, "dump_logits: --first ", cfg.first,
                  " >= len(ids)-1 (", (int64_t)win.ids.size() - 1, ")");
        win.first = cfg.first;
        win.out_prefix = (fs::path(cfg.out_dir) / "logits").string();
        win.write_ids_json = false;
        wins.push_back(std::move(win));
    }
    return wins;
}

void write_ids_json(const std::string &path, const std::vector<int32_t> &ids) {
    FILE *fp = std::fopen(path.c_str(), "wb");
    FAF_CHECK(fp != nullptr, "dump_logits: cannot write '", path, "'");
    std::fputc('[', fp);
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) std::fputc(',', fp);
        std::fprintf(fp, "%d", ids[i]);
    }
    std::fputc(']', fp);
    FAF_CHECK(std::fclose(fp) == 0, "dump_logits: close failed for '", path, "'");
}

template <typename Model, typename Session, typename Probe>
void run_dump(const DumpConfig &cfg, const std::vector<Window> &wins) {
    const auto t0 = std::chrono::steady_clock::now();
    int64_t max_len = 0;
    for (const auto &win : wins) max_len = std::max<int64_t>(max_len, (int64_t)win.ids.size());
    const int64_t max_tok = std::min<int64_t>(cfg.chunk, max_len);
    const int64_t cap = max_len + 64;

    Model model(cfg.weights, cfg.ngram, cfg.act, false, NgramTableRows::kDefaultCacheRows, cfg.yarn_factor, "",
                cfg.ngram_in_ram);
    const int64_t d = model.dims().d;
    const int64_t V = model.dims().vocab;
    const size_t elem_bytes = (cfg.act == kernels::Act::F32) ? sizeof(float) : sizeof(uint16_t);
    const ProbeType expect_pt = (cfg.act == kernels::Act::F32) ? ProbeType::F32 : ProbeType::BF16;

    Session session(model, cap, max_tok, PrefillMath::WmmaBf16, false, cfg.kv, 1);
    session.set_precision(cfg.prec);

    // Scratch for chunked LM-head projection (batch_rows x vocab FP32).
    const int64_t batch_rows = std::min<int64_t>(cfg.batch_rows, max_tok);
    DeviceBuffer<float> logits_dev((size_t)(batch_rows * V), "dump_logits projection buffer");
    std::vector<float> logits_host((size_t)(batch_rows * V));
    hipStream_t stream = nullptr;

    std::cout << "dump_logits: weights=" << cfg.weights << " windows=" << wins.size()
              << " max_len=" << max_len << " chunk=" << cfg.chunk << " vocab=" << V
              << " batch_rows=" << batch_rows << " kv=" << (cfg.kv == KvFormat::Q8 ? "q8" : "bf16")
              << " act=" << (cfg.act == kernels::Act::BF16 ? "bf16" : "f32")
              << " gdn=" << (cfg.prec.gdn == kernels::DrPrecision::Fast ? "fast"
                             : cfg.prec.gdn == kernels::DrPrecision::Half ? "half"
                             : cfg.prec.gdn == kernels::DrPrecision::HalfU ? "half-u"
                                                                            : "exact")
              << " attention=" << (cfg.prec.attention == kernels::AttnPrecision::Fast ? "bf16" : "bf16x2")
              << std::endl;

    int64_t total_rows_written = 0;
    uint64_t total_bytes_written = 0;

    for (size_t wi = 0; wi < wins.size(); ++wi) {
        const Window &win = wins[wi];
        const auto tw = std::chrono::steady_clock::now();
        const int64_t T = (int64_t)win.ids.size();
        const int64_t last_excl = T - 1;  // row T-1 has no target token inside the window
        const int64_t expect_rows = last_excl - win.first;

        if (win.write_ids_json) write_ids_json(win.out_prefix + ".ids.json", win.ids);
        const std::string bin_path = win.out_prefix + ".bin";
        const std::string tmp_path = bin_path + ".tmp";
        FILE *out = std::fopen(tmp_path.c_str(), "wb");
        FAF_CHECK(out != nullptr, "dump_logits: cannot open '", tmp_path, "' for writing");

        session.reset();
        int64_t chunk_off = 0;
        int64_t rows_written = 0;
        bool saw_final = false;

        Probe probe = [&](const std::string &name, const void *dev, int64_t rows, int64_t cols, ProbeType type) {
            if (name != "final_mixed") return;
            FAF_CHECK(type == expect_pt && cols == d, "dump_logits: unexpected final_mixed shape/type");
            saw_final = true;

            const int64_t r0 = std::max<int64_t>(0, win.first - chunk_off);
            const int64_t r1 = std::min<int64_t>(rows, last_excl - chunk_off);
            if (r0 >= r1) return;

            const uint8_t *base = reinterpret_cast<const uint8_t *>(dev);
            for (int64_t r = r0; r < r1; r += batch_rows) {
                const int64_t n = std::min<int64_t>(batch_rows, r1 - r);
                const void *src_ptr = base + (size_t)(r * d) * elem_bytes;
                kernels::linear_qw(src_ptr, model.lm_head(), logits_dev.get(), n, cfg.act, kernels::Act::F32, stream);
                const size_t n_floats = (size_t)(n * V);
                FAF_HIP_CHECK(hipMemcpyAsync(logits_host.data(), logits_dev.get(), n_floats * sizeof(float),
                                             hipMemcpyDeviceToHost, stream),
                              "dump_logits: D2H copy");
                FAF_HIP_CHECK(hipStreamSynchronize(stream), "dump_logits: sync");
                FAF_CHECK(std::fwrite(logits_host.data(), sizeof(float), n_floats, out) == n_floats,
                          "dump_logits: short write to '", tmp_path, "'");
                rows_written += n;
            }
        };

        for (int64_t off = 0; off < T; off += cfg.chunk) {
            const int64_t n = std::min<int64_t>(cfg.chunk, T - off);
            std::vector<int32_t> chunk_ids(win.ids.begin() + (ptrdiff_t)off, win.ids.begin() + (ptrdiff_t)(off + n));
            chunk_off = off;
            saw_final = false;
            (void)session.forward(chunk_ids, 0, probe);
            FAF_CHECK(saw_final, "dump_logits: runtime did not emit 'final_mixed' probe");
        }

        FAF_CHECK(std::fclose(out) == 0, "dump_logits: close failed for '", tmp_path, "'");
        FAF_CHECK(rows_written == expect_rows, "dump_logits: row count mismatch (", rows_written, " vs ", expect_rows, ")");
        fs::rename(tmp_path, bin_path);

        const uint64_t bytes = (uint64_t)rows_written * (uint64_t)V * sizeof(float);
        total_rows_written += rows_written;
        total_bytes_written += bytes;
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tw).count();
        std::cout << "  [" << (wi + 1) << "/" << wins.size() << "] w=" << win.w << " len=" << T
                  << " rows=" << rows_written << " (" << std::fixed << std::setprecision(1)
                  << (double)bytes / (1024.0 * 1024.0) << " MiB) in " << std::setprecision(2) << dt << "s" << std::endl;
    }

    const double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "done: " << total_rows_written << " rows (" << std::fixed << std::setprecision(2)
              << (double)total_bytes_written / (1024.0 * 1024.0 * 1024.0) << " GiB) in " << total_s << "s -> "
              << cfg.out_dir << std::endl;
}

void run_dump_mistral5(const DumpConfig &cfg, const std::vector<Window> &wins) {
    const auto t0 = std::chrono::steady_clock::now();
    int64_t max_len = 0;
    for (const auto &win : wins) max_len = std::max<int64_t>(max_len, (int64_t)win.ids.size());
    const int64_t chunk = std::min<int64_t>(cfg.chunk, max_len);
    const int64_t cap = max_len + 64;

    Mistral5Model model(cfg.weights, cfg.act);
    const int64_t V = model.dims().vocab;
    const bool kv_q8 = (cfg.kv == KvFormat::Q8);
    Mistral5Session session(model, cap, chunk, /*n_seqs=*/1, /*use_mtp=*/false, /*pool_capacity=*/0, kv_q8);
    session.set_precision(cfg.prec.attention);

    std::cout << "dump_logits [mistral5]: weights=" << cfg.weights << " windows=" << wins.size()
              << " max_len=" << max_len << " chunk=" << chunk << " vocab=" << V
              << " kv=" << (kv_q8 ? "q8" : "bf16") << " act=" << (cfg.act == kernels::Act::BF16 ? "bf16" : "f32")
              << " attention=" << (cfg.prec.attention == kernels::AttnPrecision::Fast ? "bf16" : "bf16x2")
              << std::endl;

    int64_t total_rows_written = 0;
    uint64_t total_bytes_written = 0;

    for (size_t wi = 0; wi < wins.size(); ++wi) {
        const Window &win = wins[wi];
        const auto tw = std::chrono::steady_clock::now();
        const int64_t T = (int64_t)win.ids.size();
        const int64_t last_excl = T - 1;
        const int64_t expect_rows = last_excl - win.first;

        if (win.write_ids_json) write_ids_json(win.out_prefix + ".ids.json", win.ids);
        const std::string bin_path = win.out_prefix + ".bin";
        const std::string tmp_path = bin_path + ".tmp";
        FILE *out = std::fopen(tmp_path.c_str(), "wb");
        FAF_CHECK(out != nullptr, "dump_logits: cannot open '", tmp_path, "' for writing");

        session.reset(0);
        int64_t rows_written = 0;
        for (int64_t off = 0; off < T; off += chunk) {
            const int64_t n = std::min<int64_t>(chunk, T - off);
            std::vector<int32_t> chunk_ids(win.ids.begin() + (ptrdiff_t)off, win.ids.begin() + (ptrdiff_t)(off + n));
            const int64_t r0 = std::max<int64_t>(0, win.first - off);
            const int64_t r1 = std::min<int64_t>(n, last_excl - off);
            if (r0 >= r1) {
                (void)session.forward(chunk_ids, /*n_logits=*/0, /*seq=*/0);
                continue;
            }
            const int64_t need_tail = n - r0;
            auto logits = session.forward(chunk_ids, need_tail, /*seq=*/0);
            const int64_t keep_rows = r1 - r0;
            const size_t n_floats = static_cast<size_t>(keep_rows * V);
            FAF_CHECK(std::fwrite(logits.data(), sizeof(float), n_floats, out) == n_floats,
                      "dump_logits: short write to '", tmp_path, "'");
            rows_written += keep_rows;
        }

        FAF_CHECK(std::fclose(out) == 0, "dump_logits: close failed for '", tmp_path, "'");
        FAF_CHECK(rows_written == expect_rows, "dump_logits: row count mismatch (", rows_written, " vs ", expect_rows, ")");
        fs::rename(tmp_path, bin_path);

        const uint64_t bytes = (uint64_t)rows_written * (uint64_t)V * sizeof(float);
        total_rows_written += rows_written;
        total_bytes_written += bytes;
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tw).count();
        std::cout << "  [" << (wi + 1) << "/" << wins.size() << "] w=" << win.w << " len=" << T
                  << " rows=" << rows_written << " (" << std::fixed << std::setprecision(1)
                  << (double)bytes / (1024.0 * 1024.0) << " MiB) in " << std::setprecision(2) << dt << "s" << std::endl;
    }

    const double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "done: " << total_rows_written << " rows (" << std::fixed << std::setprecision(2)
              << (double)total_bytes_written / (1024.0 * 1024.0 * 1024.0) << " GiB) in " << total_s << "s -> "
              << cfg.out_dir << std::endl;
}

}  // namespace

int main(int argc, char **argv) {
    DumpConfig cfg = parse_args(argc, argv);
    fs::create_directories(cfg.out_dir);
    const std::vector<Window> wins = load_windows(cfg);

    const std::string arch = [&]() {
        const FafFile f(cfg.weights);
        return f.meta("arch");
    }();
    if (arch == "qwen4moe") {
        FAF_CHECK(!cfg.ngram.empty(), "dump_logits: --ngram is required for qwen4moe");
        run_dump<Qwen4MoeModel, Qwen4MoeSession, Qwen4MoeProbe>(cfg, wins);
    } else if (arch == "qwen4exp") {
        FAF_CHECK(!cfg.ngram.empty(), "dump_logits: --ngram is required for qwen4exp");
        run_dump<Qwen4ExpModel, Qwen4ExpSession, Qwen4ExpProbe>(cfg, wins);
    } else if (arch == "mistral5") {
        run_dump_mistral5(cfg, wins);
    } else {
        FAF_FAIL("dump_logits: unsupported model arch '", arch, "' (expected qwen4moe|qwen4exp|mistral5)");
    }
    return 0;
}
