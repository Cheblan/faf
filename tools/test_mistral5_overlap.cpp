// FAF_M5_OVERLAP=1 must not change a byte: a small random Mistral 5 (no real weights needed) runs the same decode and
// verify forwards with the overlap off and on, and every logit and the whole exported state are compared.
//   test_mistral5_overlap [--production] [--hash] [--replay] [--mtp-rows]
// --replay: hold overlap fixed and compare serial and batched GDP replay after partial verifies.
// --mtp-rows: compare copied and indirect MTP hidden rows. Combine with --replay to test both paths.
// --production: production widths with 16 experts. --hash: run the reference path only, print a digest per step.

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "formats/faf.hpp"
#include "kernels/kv8.hpp"
#include "runtime/mistral5.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <random>
#include <string>
#include <vector>

#include <unistd.h>

using namespace faf;

namespace {

struct Shape {
    int64_t d = 512, hidden = 1024, exp_hidden = 1024, exp_latent = 256, experts = 32, heads_gdp = 4, vocab = 512;
    int64_t topk = 64;  // DSA rows kept: small, so the sparse path runs after a short prompt
};

// Random weights in the encodings of the two packs: HT4 or Q8 body, Q8 latent projections and head, MXFP4 experts.
void write_random_model(const std::string &path, const Shape &s, bool q8_body, bool mtp) {
    const std::string pattern = "M-M*EMEM*E";  // dense, bare, DSA + MoE, GDP + MoE, ...
    const std::vector<std::string> mixers = {"M-", "M", "*E", "ME", "M", "*E"};
    const int64_t hk = s.heads_gdp, conv_c = hk * 128 * 4 + hk * 3 * 64, o = hk * 64, q_dim = 16 * 256, kv = 256;
    std::map<std::string, std::string> meta = {{"arch", "mistral5"}, {"truncated", "1"}, {"norm_eps", "1e-5"},
        {"squared_relu_tanh_clamp_scale", "16.0"}, {"dsa_norm_eps", "1e-6"}, {"moe_routed_scale", "3.16"},
        {"wide_residual_max_forget", "0.1"}, {"hybrid_layer_pattern", pattern}};
    const std::map<std::string, int64_t> ints = {{"dim", s.d}, {"n_blocks", (int64_t)mixers.size()},
        {"head_dim", 256}, {"n_heads", 16}, {"n_kv_heads", 1}, {"hidden_dim", s.hidden}, {"vocab_size", s.vocab},
        {"max_position_embeddings", 65536}, {"dsa_topk", s.topk}, {"dsa_n_heads", 4}, {"dsa_head_dim", 128},
        {"moe_num_experts", s.experts}, {"moe_top_k", 10}, {"moe_expert_hidden_dim", s.exp_hidden},
        {"moe_expert_latent_dim", s.exp_latent}, {"gdp_n_qk_heads", hk}, {"gdp_n_v_heads", hk},
        {"gdp_qk_head_dim", 128}, {"gdp_v_head_dim", 64}, {"gdp_conv_kernel_size", 4}, {"gdp_num_householder", 3},
        {"wide_residual_num_residuals", 3}};
    for (const auto &[k, v] : ints) meta[k] = std::to_string(v);

    std::vector<FafTensor> ts;
    auto add = [&](const std::string &name, FafEncoding e, std::vector<int64_t> shape, int64_t group = 0) {
        FafTensor t;
        t.name = name, t.encoding = e, t.shape = std::move(shape), t.group_size = group;
        ts.push_back(std::move(t));
    };
    auto f32 = [&](const std::string &n, std::vector<int64_t> sh) { add(n, FafEncoding::F32, std::move(sh)); };
    auto bf16 = [&](const std::string &n, int64_t N, int64_t K) { add(n, FafEncoding::BF16, {N, K}); };
    auto q8 = [&](const std::string &n, int64_t N, int64_t K) { add(n, FafEncoding::Q8RowMajor, {N, K}, 64); };
    auto body = [&](const std::string &n, int64_t N, int64_t K) {  // HT4 in one pack, Q8 in the other
        if (q8_body) q8(n, N, K);
        else add(n, FafEncoding::HT4, {N, K});
    };
    auto dsa = [&](const std::string &p) {
        body(p + "attn_qkv", q_dim + 2 * kv, s.d), body(p + "attn_wo", s.d, q_dim);
        f32(p + "idx_q_norm_w", {s.d}), f32(p + "idx_q_norm_b", {s.d}), q8(p + "idx_wq_b", 4 * 128, s.d);
        bf16(p + "idx_wk", 128, s.d), f32(p + "idx_k_norm_w", {128}), f32(p + "idx_k_norm_b", {128});
        f32(p + "idx_weights_proj", {4, s.d});
    };
    auto moe = [&](const std::string &p, bool shortcut) {
        if (shortcut) f32(p + "moe_shortcut_read_logit", {3});
        f32(p + "moe_shortcut_pre_norm", {s.d}), bf16(p + "moe_gate", s.experts, s.d);
        f32(p + "moe_router_bias", {s.experts}), q8(p + "moe_down_proj", s.exp_latent, s.d);
        f32(p + "moe_expert_norm", {s.exp_latent}), q8(p + "moe_up_proj", s.d, s.exp_latent);
        body(p + "shared_w1", s.exp_hidden, s.d), body(p + "shared_w2", s.d, s.exp_hidden);
        add(p + "experts.w1", FafEncoding::MXFP4, {s.experts * s.exp_hidden, s.exp_latent}, 32);
        add(p + "experts.w2", FafEncoding::MXFP4, {s.experts * s.exp_latent, s.exp_hidden}, 32);
    };
    bf16("tok_embeddings.weight", s.vocab, s.d);
    f32("wide_residual_readout.read_logit", {3}), f32("norm.weight", {s.d}), q8("lm_head.weight", s.vocab, s.d);
    for (size_t i = 0; i < mixers.size(); ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        f32(p + "attn_read_logit", {3}), f32(p + "attn_write_logit", {3}), f32(p + "attn_ret_logit", {3});
        f32(p + "attn_norm", {s.d});
        if (mixers[i][0] == 'M') {
            body(p + "gdp_in_proj", conv_c + o, s.d), bf16(p + "gdp_decay_beta", hk * 4, s.d);
            f32(p + "gdp_conv1d", {conv_c, 4}), f32(p + "gdp_A_log", {hk}), f32(p + "gdp_dt_bias", {hk});
            f32(p + "gdp_o_norm", {o}), body(p + "gdp_wo", s.d, o);
        } else {
            dsa(p);
        }
        if (mixers[i].size() == 1) continue;
        f32(p + "ffn_read_logit", {3}), f32(p + "ffn_write_logit", {3}), f32(p + "ffn_ret_logit", {3});
        f32(p + "ffn_norm", {s.d});
        if (mixers[i][1] == 'E') moe(p, true);
        else body(p + "ffn_w1", s.hidden, s.d), body(p + "ffn_w2", s.d, s.hidden);
    }

    if (mtp) {
        q8("mtp.linear", s.d, 2 * s.d);
        for (const char *n : {"mtp.norm", "mtp.norm_e", "mtp.norm_h", "mtp.0.attn_norm", "mtp.0.ffn_norm"})
            f32(n, {s.d});
        dsa("mtp.0.");
        moe("mtp.0.", false);
    }
    FafWriter w(path, meta, ts);
    std::mt19937_64 rng(20261224);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (size_t t = 0; t < w.tensors().size(); ++t) {
        const FafTensor &ft = w.tensors()[t];
        const float k = ft.shape.size() == 2 ? (float)ft.shape[1] : 1.0f, amp = 2.0f / std::sqrt(k);
        const bool norm = ft.name.find("norm") != std::string::npos && ft.name.back() != 'b';
        for (const FafComponent &c : ft.components) {
            std::vector<uint8_t> raw(c.bytes);
            auto fill_f32 = [&](auto gen) {
                for (size_t i = 0; i < c.bytes / 4; ++i) { const float x = gen(); std::memcpy(&raw[i * 4], &x, 4); }
            };
            auto fill_bf16 = [&](auto gen) {
                for (size_t i = 0; i < c.bytes / 2; ++i) { const uint16_t x = f32_to_bf16_bits(gen()); std::memcpy(&raw[i * 2], &x, 2); }
            };
            if (c.role == FafRole::Q) for (auto &b : raw) b = (uint8_t)rng();
            else if (c.role == FafRole::Su) fill_f32([&] { return rng() & 1 ? 1.0f : -1.0f; });
            else if (c.role == FafRole::Sv) fill_f32([&] { return (rng() & 1 ? 0.5f : -0.5f) * amp; });
            else if (ft.encoding == FafEncoding::MXFP4) for (auto &b : raw) b = (uint8_t)(120 + rng() % 4);
            else if (c.role == FafRole::Scale) fill_bf16([&] { return 2.0f * amp / 255.0f * (1.0f + 0.2f * u(rng)); });
            else if (c.role == FafRole::Min) fill_bf16([&] { return -amp; });
            else if (ft.encoding == FafEncoding::BF16) fill_bf16([&] { return amp * u(rng); });
            else if (norm) fill_f32([&] { return 1.0f + 0.2f * u(rng); });
            else fill_f32([&] { return 0.5f * u(rng); });
            w.write(t, c.role, raw.data(), raw.size());
        }
    }
    w.finish();
}

struct Record {
    std::string what;
    std::vector<uint8_t> bytes;
};

bool print_digests = false;

template <typename T>
void keep(std::vector<Record> &out, std::string what, const std::vector<T> &v) {
    Record r{std::move(what), std::vector<uint8_t>(v.size() * sizeof(T))};
    std::memcpy(r.bytes.data(), v.data(), r.bytes.size());
    if (print_digests)
        std::printf("%016llx %s\n", (unsigned long long)faf_hash64(r.bytes.data(), r.bytes.size()), r.what.c_str());
    out.push_back(std::move(r));
}

void draft(Mistral5Session &sess, std::vector<Record> &out, const std::string &step,
           const std::vector<std::vector<int32_t>> &tok, int64_t vocab) {
    std::vector<Mistral5Session::MtpDraftRun> runs;
    // Reverse slot order. Even slots can reuse step zero, odd slots must catch up from last_h.
    for (int s = static_cast<int>(tok.size()) - 1; s >= 0; --s)
        runs.push_back({s, static_cast<int32_t>((tok[s][0] + s % 2) % vocab), 0, 0.5f + 0.1f * s, vocab - s});
    auto save = [&](const auto &picks) {
        std::vector<int32_t> ids;
        std::vector<float> values;
        for (const auto &p : picks) {
            FAF_CHECK(!p.nan, "invalid MTP scores");
            ids.push_back(p.best);
            values.insert(values.end(), {p.best_v, p.second_v, p.p_top1});
            if constexpr (requires { p.id; }) {
                ids.insert(ids.end(), p.id, p.id + kernels::kLogitCands);
                values.insert(values.end(), p.v, p.v + kernels::kLogitCands);
            }
        }
        const std::string label = step + "draft " + std::to_string(runs.front().step);
        keep(out, label + " ids", ids);
        keep(out, label + " logits and probabilities", values);
    };
    const auto picks = sess.forward_mtp_top2_batch(runs);
    save(picks);
    for (size_t i = 0; i < runs.size(); ++i) {
        runs[i].token_id = picks[i].best;
        runs[i].step = 1;
    }
    std::reverse(runs.begin(), runs.end());
    save(sess.forward_mtp_cands_batch(runs));
}

std::vector<Record> run(const Mistral5Model &model, const std::string &tag, int slots, bool kv_q8, bool replay,
                        bool mtp, bool on, const std::vector<int> &row_counts) {
    if (replay) setenv("FAF_M5_BATCH_REPLAY", on ? "1" : "0", 1);
    if (mtp) setenv("FAF_M5_MTP_ROWS", on ? "1" : "0", 1);
    if (!replay && !mtp) setenv("FAF_M5_OVERLAP", on ? "1" : "0", 1);
    Mistral5Session sess(model, /*capacity=*/512, /*max_chunk=*/256, slots, mtp, /*pool_capacity=*/0, kv_q8);
    const int64_t vocab = model.dims().vocab;
    std::mt19937 rng(7);
    auto ids = [&](int n) {
        std::vector<int32_t> v((size_t)n);
        for (auto &x : v) x = (int32_t)(rng() % (uint64_t)vocab);
        return v;
    };
    std::vector<Record> out;
    if (mtp) {
        for (int s = 0; s < slots; ++s) keep(out, tag + "prime logits", sess.forward(ids(2 + s % 3), 1, s));
    } else if (!replay) {
        for (int s = 0; s < slots; ++s) keep(out, tag + "prefill", sess.forward(ids(40 + 25 * s), 1, s));
        keep(out, tag + "prefill of 9 rows", sess.forward(ids(9), 1, 0));  // a short chunk, not overlapped
    }
    for (int rows : row_counts) {
        const int n = std::min(rows, slots);  // slots that take part
        const std::string step = tag + "pos=" + std::to_string(sess.pos(0)) + " rows=" + std::to_string(rows) + " ";
        if (rows == 1) {
            keep(out, step + "logits", sess.forward(ids(1), 1, 0));
        } else {
            std::vector<std::vector<int32_t>> tok;
            for (int s = 0; s < n; ++s) tok.push_back(ids(rows / n + (s < rows % n)));
            if (mtp) draft(sess, out, step, tok, vocab);
            std::vector<Mistral5Session::BatchRun> runs;
            std::vector<Mistral5Session::KeepRun> kept;
            for (int s = 0; s < n; ++s) {
                runs.push_back({s, tok[(size_t)s]});
                const int rejected = mtp ? (s % 4 == 1) : (replay && slots == 1 ? 1 : s);
                const bool drop = mtp && s == 2 && rows > n;
                kept.push_back({s, std::max<int64_t>(1, (int64_t)tok[(size_t)s].size() - rejected), drop});
            }
            keep(out, step + "logits", sess.forward_batch_verify(runs));
            if (mtp) std::reverse(kept.begin(), kept.end());
            sess.keep_verify_batch(kept);
        }
        for (int s = 0; s < slots; ++s) {
            Mistral5Snapshot snap = sess.make_snapshot(s);
            // A KV8 tail holds the rows of the unfinished group. The rows behind them are never written, so they show
            // whatever the memory held before.
            const size_t half = (size_t)(kernels::kKv8Group * model.dims().kv_dim()) * 2;
            const size_t used = (size_t)(sess.pos(s) % kernels::kKv8Group * model.dims().kv_dim()) * 2;
            for (auto &tail : snap.kv8_tails)
                for (size_t h = 0; h < 2; ++h) std::fill(tail.begin() + h * half + used, tail.begin() + (h + 1) * half, 0);
            std::vector<uint8_t> st(sess.state_bytes(sess.pos(s)));
            sess.export_state(s, snap, st.data(), st.size());
            keep(out, step + "state of slot " + std::to_string(s), st);
        }
    }
    return out;
}

}  // namespace

int main(int argc, char **argv) {
    std::string path;
    try {
        bool production = false, replay = false, mtp = false;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--production") production = true;
            else if (a == "--hash") print_digests = true;
            else if (a == "--replay") replay = true;
            else if (a == "--mtp-rows") mtp = true;
            else FAF_FAIL("usage: test_mistral5_overlap [--production] [--hash] [--replay] [--mtp-rows]");
        }
        Shape shape;
        if (production) shape = {3072, 12288, 4096, 768, 16, 24, 1024, 2048};
        std::vector<int> rows = production ? std::vector<int>{1, 2} : std::vector<int>{1, 2, 8, 16, 1};
        if (replay) rows = production ? std::vector<int>{2, 1} : std::vector<int>{8, 2, 16, 17, 18, 32, 1};
        struct Config {
            bool q8_body, kv_q8;
            int slots;
        };
        std::vector<Config> configs{{false, true, 1}};
        if (!production) configs = {{false, true, 1}, {false, false, 1}, {false, true, 3}, {false, false, 3}, {true, true, 1}};
        if (mtp) {
            configs = {{false, true, 3}};
            if (!production) configs = {{false, true, 3}, {true, false, 2}, {false, false, 3}, {false, true, 16}};
            rows = {11, 3, 1};
        }

        size_t compared = 0, bytes = 0, bad = 0;
        for (const Config &c : configs) {
            // Sixteen drafts, then a packed verify whose catch-up needs more than one 16-id lookup.
            const auto &counts = c.slots == 16 ? std::vector<int>{32, 16, 1} : rows;
            path = (std::filesystem::temp_directory_path() / ("m5_overlap_" + std::to_string(getpid()) + ".faf")).string();
            write_random_model(path, shape, c.q8_body, mtp);
            const Mistral5Model model(path, kernels::Act::BF16, /*allow_truncated=*/true);
            const std::string tag = std::string(c.q8_body ? "Q8" : "HT4") + (c.kv_q8 ? " kv8" : " bf16") +
                                    " slots=" + std::to_string(c.slots) + " ";
            const auto off = run(model, tag, c.slots, c.kv_q8, replay, mtp, false, counts);
            for (const Record &r : off)
                if (r.what.find("logits") != std::string::npos)
                    for (size_t i = 0; i + 4 <= r.bytes.size(); i += 4) {
                        float x;
                        std::memcpy(&x, &r.bytes[i], 4);
                        FAF_CHECK(std::isfinite(x), r.what, ": logit ", i / 4, " is not finite");
                    }
            if (!print_digests) {
                const auto on = run(model, tag, c.slots, c.kv_q8, replay, mtp, true, counts);
                FAF_CHECK(on.size() == off.size(), "different number of steps");
                for (size_t i = 0; i < off.size(); ++i, ++compared) {
                    bytes += off[i].bytes.size();
                    if (off[i].bytes == on[i].bytes) continue;
                    ++bad;
                    std::printf("DIFFERS: %s\n", off[i].what.c_str());
                }
            }
            std::filesystem::remove(path);
        }
        if (print_digests) return 0;
        std::printf("[%s] %s off vs on: %zu outputs, %zu bytes, %zu differ\n", bad ? "FAIL" : "PASS",
                    mtp ? (replay ? "MTP rows + batch replay" : "MTP rows") : replay ? "batch replay" : "overlap",
                    compared, bytes, bad);
        return bad != 0;
    } catch (const std::exception &e) {
        if (!path.empty()) std::filesystem::remove(path);
        std::fprintf(stderr, "FAILED: %s\n", e.what());
        return 1;
    }
}
