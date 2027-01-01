// FAF_M5_PREFILL_OVERLAP=1 (routed experts of a block beside its GDP mixer) must not change a byte. A small random
// Mistral 5 (no real weights needed) runs the same prefill chunks with the overlap off and on. Every logit and the whole
// exported state are compared.
// Off runs the mixer, then the experts. With HIP_LAUNCH_BLOCKING=1, on runs the experts, then the mixer. So one more run
// with that variable compares the two orders, without any launches running at the same time.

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
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

using namespace faf;

namespace {

struct Shape {
    int64_t d = 512, hidden = 1024, exp_hidden = 1024, exp_latent = 256, experts = 32, heads_gdp = 4, vocab = 512;
    int64_t topk = 64;  // DSA rows kept: small, so the sparse path runs after a short prompt
};

// Random weights in the encodings of the two packs: HT4 or Q8 body, Q8 latent projections and head, MXFP4 experts.
void write_random_model(const std::string &path, const Shape &s, bool q8_body) {
    // Every neighbour of a GDP + MoE block (ME): bare, fused with the block before or after, last.
    const std::vector<std::string> mixers = {"M-", "M", "ME", "ME", "*E", "ME", "M", "ME"};
    std::string pattern;
    for (const auto &m : mixers) pattern += m;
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

std::vector<Record> run(const Mistral5Model &model, KvFormat kv, bool overlap) {
    setenv("FAF_M5_PREFILL_OVERLAP", overlap ? "1" : "0", 1);  // read when the session is made
    Mistral5Session sess(model, /*capacity=*/1024, /*max_chunk=*/640, /*n_seqs=*/1, /*use_mtp=*/false,
                         /*pool_capacity=*/0, kv);
    std::mt19937 rng(7);
    std::vector<Record> out;
    auto keep = [&](const std::string &what, const void *p, size_t n) {
        const auto *c = static_cast<const uint8_t *>(p);
        out.push_back({what, std::vector<uint8_t>(c, c + n)});
        std::printf("%016llx overlap=%d %s\n", (unsigned long long)faf_hash64(c, n), overlap, what.c_str());
    };
    // 33: shortest prefill. 640: two GDP strips, and rows enough for the packed HT4 input. 1: decode in between. State
    // carries over.
    for (const int T : {33, 640, 1, 47}) {
        std::vector<int32_t> ids((size_t)T);
        for (auto &x : ids) x = (int32_t)(rng() % (uint64_t)model.dims().vocab);
        const std::string step = "pos=" + std::to_string(sess.pos()) + " T=" + std::to_string(T);
        const std::vector<float> logits = sess.forward(ids, std::min(T, 16));
        for (const float x : logits) FAF_CHECK(std::isfinite(x), step, ": a logit is not finite");
        keep(step + " logits", logits.data(), logits.size() * sizeof(float));
        Mistral5Snapshot snap = sess.make_snapshot();
        // The rows of a KV8 tail behind the unfinished group are never written: they show what the memory held before.
        const size_t row = (size_t)model.dims().kv_dim() * 2, half = kernels::kKv8Group * row;
        for (auto &t : snap.kv8_tails)
            for (size_t h = 0; h < 2; ++h)
                std::fill(t.begin() + h * half + sess.pos() % kernels::kKv8Group * row, t.begin() + (h + 1) * half, 0);
        std::vector<uint8_t> st(sess.state_bytes(sess.pos()));
        sess.export_state(0, snap, st.data(), st.size());
        keep(step + " state", st.data(), st.size());
    }
    return out;
}

}  // namespace

int main(int argc, char **argv) {
    const std::string path =
        (std::filesystem::temp_directory_path() / ("m5_prefill_overlap_" + std::to_string(getpid()) + ".faf")).string();
    int rc = 1;
    try {
        std::optional<KvFormat> only;  // --kv F: the case with this K/V cache alone
        if (argc == 3 && std::string(argv[1]) == "--kv") only = parse_kv_format(argv[2]);
        else FAF_CHECK(argc == 1, "usage: test_mistral5_prefill_overlap [--kv bf16|q8|rot6]");
        size_t compared = 0, bad = 0;
        // The Q8 body shares x_packed_, so there nothing may overlap.
        for (const auto &[q8_body, kv] : {std::pair{false, KvFormat::Q8}, {true, KvFormat::Act}, {false, KvFormat::Rot6}}) {
            if (only && *only != kv) continue;
            write_random_model(path, Shape{}, q8_body);
            const Mistral5Model model(path, kernels::Act::BF16, /*allow_truncated=*/true);
            std::printf("%s body, K/V in %s\n", q8_body ? "Q8" : "HT4", kv_format_name(kv));
            const auto off = run(model, kv, false), on = run(model, kv, true);
            for (size_t i = 0; i < off.size(); ++i, ++compared) {
                if (off[i].bytes == on[i].bytes) continue;
                ++bad;
                std::printf("DIFFERS: %s\n", off[i].what.c_str());
            }
        }
        std::printf("[%s] prefill overlap off vs on: %zu outputs, %zu differ\n", bad ? "FAIL" : "PASS", compared, bad);
        rc = bad != 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAILED: %s\n", e.what());
    }
    std::filesystem::remove(path);
    return rc;
}
