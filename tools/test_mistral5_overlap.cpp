// FAF_M5_OVERLAP=1 must not change a byte: a small random Mistral 5 (no real weights needed) runs the same decode and
// verify forwards with the overlap off and on, and every logit and the whole exported state are compared.
//   test_mistral5_overlap [--production] [--hash] [--replay | --pause]
// --replay: hold overlap fixed and compare serial and batched GDP replay after partial verifies.
// --pause: a prefill that pauses between its blocks while other slots work in the pauses, against the same calls one
// after another.
// --production: production widths with 16 experts (~0.4 GB file). --hash: overlap off only, print one digest per step
// (to compare with another build).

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
void write_random_model(const std::string &path, const Shape &s, bool q8_body, bool mtp = false) {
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
        dsa("mtp.0."), moe("mtp.0.", false);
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

void keep_state(std::vector<Record> &out, const std::string &what, const Mistral5Session &sess,
                const Mistral5Model &model, int s) {
    Mistral5Snapshot snap = sess.make_snapshot(s);
    // A KV8 tail holds the rows of the unfinished group. The rows behind them are never written, so they show
    // whatever the memory held before.
    const size_t half = (size_t)(kernels::kKv8Group * model.dims().kv_dim()) * 2;
    const size_t used = (size_t)(sess.pos(s) % kernels::kKv8Group * model.dims().kv_dim()) * 2;
    for (auto &tail : snap.kv8_tails)
        for (size_t h = 0; h < 2; ++h) std::fill(tail.begin() + h * half + used, tail.begin() + (h + 1) * half, 0);
    std::vector<uint8_t> st(sess.state_bytes(sess.pos(s)));
    sess.export_state(s, snap, st.data(), st.size());
    keep(out, what + "state of slot " + std::to_string(s), st);
}

std::vector<Record> run(const Mistral5Model &model, const std::string &tag, int slots, bool kv_q8, bool replay, bool on,
                        const std::vector<int> &row_counts) {
    setenv(replay ? "FAF_M5_BATCH_REPLAY" : "FAF_M5_OVERLAP", on ? "1" : "0", 1);
    Mistral5Session sess(model, /*capacity=*/512, /*max_chunk=*/256, slots, /*use_mtp=*/false,
                         /*pool_capacity=*/0, kv_q8 ? KvFormat::Q8 : KvFormat::Act);
    const int64_t vocab = model.dims().vocab;
    std::mt19937 rng(7);
    auto ids = [&](int n) {
        std::vector<int32_t> v((size_t)n);
        for (auto &x : v) x = (int32_t)(rng() % (uint64_t)vocab);
        return v;
    };
    std::vector<Record> out;
    if (!replay) {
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
            std::vector<Mistral5Session::BatchRun> runs;
            std::vector<Mistral5Session::KeepRun> kept;
            for (int s = 0; s < n; ++s) {
                runs.push_back({s, tok[(size_t)s]});
                const int rejected = replay && slots == 1 ? 1 : s;
                kept.push_back({s, std::max<int64_t>(1, (int64_t)tok[(size_t)s].size() - rejected), false});
            }
            keep(out, step + "logits", sess.forward_batch_verify(runs));
            sess.keep_verify_batch(kept);
        }
        for (int s = 0; s < slots; ++s) keep_state(out, step, sess, model, s);
    }
    return out;
}

enum class Extra { None, Ablit, Lora };

// Slot 0 prefills in chunks. The other slots take five steps per chunk: slots 1 and 2 draft, verify and keep a part,
// slot 3 starts over with a short prompt. With `pause`, slot 0 stops after each of its first five blocks, all scratch
// memory is overwritten and one step runs there. Without it the steps follow the chunk. The slots share no state, so
// every output has to be the same.
std::vector<Record> run_pause(const Mistral5Model &model, const std::string &tag, bool kv_q8, bool ablit,
                              const std::vector<int> &chunks, bool pause) {
    Mistral5Session sess(model, /*capacity=*/4096, /*max_chunk=*/2048, /*n_seqs=*/4, /*use_mtp=*/true,
                         /*pool_capacity=*/0, kv_q8 ? KvFormat::Q8 : KvFormat::Act);
    const auto &dm = model.dims();
    if (ablit) {  // for slot 0 only, switched before every call as the arbiter does
        AblitSpec a;
        a.hidden = dm.d, a.attn_w.assign((size_t)dm.n_blocks, 0.0f), a.mlp_w = a.attn_w;
        a.attn_w[2] = 0.7f, a.mlp_w[3] = 0.4f;
        a.r.assign((size_t)dm.d, 1.0f / std::sqrt((float)dm.d));
        sess.set_ablit(a);
    }
    std::mt19937 rng0(7), rng(8);  // slot 0's tokens and the others'
    const auto ids = [&](std::mt19937 &g, int64_t n) {
        std::vector<int32_t> v((size_t)n);
        for (auto &x : v) x = (int32_t)(g() % (uint64_t)dm.vocab);
        return v;
    };
    std::vector<Record> out, others;
    const auto keep_cands = [&](std::vector<Record> &to, const std::string &what) {
        const auto &c = sess.candidates();
        keep(to, what + "candidates", std::vector<kernels::LogitCand>(c.cand.begin(), c.cand.begin() + c.rows * kernels::kLogitCands));
    };
    sess.set_ablit_enabled(false);
    for (int s = 1; s < 4; ++s) keep(others, tag + "first prompt", sess.forward(ids(rng, 30 + 11 * s), 1, s));
    int step = 0;
    const auto other_slots = [&] {
        sess.set_ablit_enabled(false);
        const std::string at = tag + "step " + std::to_string(step) + " ";
        const int kind = step++ % 5;
        if (kind == 0) {
            sess.reset(3);
            keep(others, at + "prompt of 100 tokens", sess.forward(ids(rng, 100), 1, 3));
            keep(others, at + "its short tail", sess.forward(ids(rng, 9), 1, 3));
            return keep_state(others, at, sess, model, 3);
        }
        const std::vector<int> rows = kind == 1 ? std::vector<int>{3, 5} : kind == 2 ? std::vector<int>{12, 13}
                                    : kind == 3 ? std::vector<int>{1} : std::vector<int>{1, 1};
        std::vector<std::vector<int32_t>> tok;
        std::vector<Mistral5Session::BatchRun> runs;
        std::vector<Mistral5Session::MtpDraftRun> drafts;
        for (size_t i = 0; i < rows.size(); ++i) tok.push_back(ids(rng, rows[i]));
        for (size_t i = 0; i < rows.size(); ++i) {
            runs.push_back({(int)i + 1, tok[i]});
            drafts.push_back({(int)i + 1, tok[i][0], 0, 1.0f, 0});
        }
        for (int64_t s = 0; s < 2; ++s) {  // the second draft step reads the first one's hidden state
            for (auto &d : drafts) d.step = s;
            for (const auto &p : sess.forward_mtp_top2_batch(drafts))
                keep(others, at + "draft", std::vector<float>{(float)p.best, p.best_v, p.second_v, p.p_top1});
        }
        if (kind == 2) sess.want_candidates(dm.vocab);
        const auto logits = sess.forward_batch_verify(runs);
        if (kind == 2) keep_cands(others, at);
        else keep(others, at + "logits", logits);
        std::vector<Mistral5Session::KeepRun> kept;
        for (size_t i = 0; i < rows.size(); ++i)
            kept.push_back({(int)i + 1, std::max<int64_t>(1, rows[i] - 2 * (int64_t)i), kind == 4 && i == 1});
        sess.keep_verify_batch(kept);
    };
    const auto steps_per_chunk = dm.n_blocks - 1;
    for (const int T : chunks) {
        const std::string at = tag + "pos=" + std::to_string(sess.pos(0)) + " T=" + std::to_string(T) + " ";
        const std::vector<uint32_t> mask((size_t)(dm.vocab + 31) / 32, 0x7FFFFFFFu);
        const kernels::LogitBiasEntry bias{0, 1, 5, 40.0f};
        const bool cands = out.size() % 4 == 0;  // the request for them is kept on the host until the last block
        const auto tokens = ids(rng0, T);
        int paused = 0;
        if (pause) {
            sess.pause_next_prefill(steps_per_chunk, [&] {
                ++paused;
                sess.poison_scratch();
                other_slots();
                sess.poison_scratch();
            });
        }
        if (cands) sess.want_candidates(dm.vocab, mask.data(), 1, (int64_t)mask.size(), &bias, 1);
        sess.set_ablit_enabled(ablit);
        keep(out, at + "logits", sess.forward(tokens, 1, 0));
        if (cands) keep_cands(out, at);
        FAF_CHECK(paused == (pause ? steps_per_chunk : 0), at, ": ", paused, " pauses");
        for (int64_t k = 0; !pause && k < steps_per_chunk; ++k) other_slots();
        keep_state(out, at, sess, model, 0);
    }
    const auto p = sess.forward_mtp_top2(0, 3, 0);
    keep(out, tag + "slot 0 draft", std::vector<float>{(float)p.best, p.best_v, p.second_v, p.p_top1});
    for (int s = 1; s < 4; ++s) keep_state(others, tag + "end ", sess, model, s);
    out.insert(out.end(), others.begin(), others.end());
    return out;
}

// Errors in a pause stay with the call that made them. Returns the number of wrong outcomes.
int pause_errors(const Mistral5Model &model, bool kv_q8) {
    const std::vector<int32_t> prompt(200, 7), bad_id(40, (int32_t)model.dims().vocab);
    int bad = 0;
    const auto expect = [&](bool ok, const char *what) {
        if (!ok) ++bad, std::printf("WRONG: %s\n", what);
    };
    const auto throws = [](const auto &f) {
        try {
            f();
        } catch (const std::exception &) {
            return true;
        }
        return false;
    };
    // The pool holds slot 0's prompt, slot 1 and little else.
    Mistral5Session sess(model, /*capacity=*/4096, /*max_chunk=*/2048, /*n_seqs=*/3, /*use_mtp=*/true,
                         /*pool_capacity=*/1024, kv_q8 ? KvFormat::Q8 : KvFormat::Act);
    std::vector<Record> want, got;
    keep(want, "logits", sess.forward(prompt, 1, 0));
    keep_state(want, "", sess, model, 0);
    sess.reset(0);
    sess.forward(std::vector<int32_t>(40, 3), 1, 1);
    int calls = 0;
    sess.pause_next_prefill(3, [&] {
        ++calls;
        sess.reset(2);
        expect(throws([&] { sess.forward(std::vector<int32_t>(900, 5), 1, 2); }), "the pool did not run out");
        sess.reset(2);
        expect(throws([&] { sess.forward(std::vector<int32_t>(1025, 5), 1, 2); }), "a long forward ran in a pause");
        sess.forward(std::vector<int32_t>(1, 3), 1, 1);
        // Last and without a reset: slot 0 must not find this error when it goes on.
        expect(throws([&] { sess.forward(bad_id, 1, 2); }), "a token outside the vocabulary was accepted");
    });
    keep(got, "logits", sess.forward(prompt, 1, 0));
    keep_state(got, "", sess, model, 0);
    expect(calls == 3, "not every pause was taken");
    for (size_t i = 0; i < want.size(); ++i) expect(want[i].bytes == got[i].bytes, "slot 0 changed by another slot's errors");
    // The prefill's own error ends it at the first pause, before another slot can see it.
    sess.reset(0);
    std::vector<int32_t> wrong = prompt;
    wrong[150] = (int32_t)model.dims().vocab;
    calls = 0;
    sess.pause_next_prefill(3, [&] { ++calls; });
    expect(throws([&] { sess.forward(wrong, 1, 0); }) && calls == 0, "a wrong token was not found before the pause");
    expect(!throws([&] { sess.forward(std::vector<int32_t>(1, 3), 1, 1); }), "slot 1 reports slot 0's error");
    // A hook that throws ends the prefill. After a reset the slot works as before.
    sess.reset(0);
    sess.pause_next_prefill(3, [&] { FAF_FAIL("stop"); });
    expect(throws([&] { sess.forward(prompt, 1, 0); }), "the hook's error was lost");
    sess.reset(0);
    got.clear();
    keep(got, "logits", sess.forward(prompt, 1, 0));
    keep_state(got, "", sess, model, 0);
    for (size_t i = 0; i < want.size(); ++i) expect(want[i].bytes == got[i].bytes, "slot 0 differs after an aborted prefill");
    return bad;
}

// One adapter module of each kind that breaks a fused path or writes the shared LoRA scratch.
LoraAdapter random_lora(const Mistral5Dims &dm) {
    LoraAdapter a;
    a.rank = 4, a.scale = 0.5f, a.fingerprint = 1, a.source = "random";
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> u(-0.05f, 0.05f);
    const auto add = [&](LoraTargetKind t, int64_t block, int64_t in, int64_t out) {
        LoraModule m;
        m.target = t, m.layer = block, m.peft_name = "m" + std::to_string(a.modules.size()), m.hf_layout = true;
        m.rank = a.rank, m.in_dim = in, m.out_dim = out;
        m.a_bf16.resize((size_t)(a.rank * in)), m.b_bf16.resize((size_t)(a.rank * out));
        for (auto &x : m.a_bf16) x = f32_to_bf16_bits(u(rng));
        for (auto &x : m.b_bf16) x = f32_to_bf16_bits(u(rng));
        a.modules.push_back(std::move(m));
    };
    add(LoraTargetKind::MistralGdpInProjQkv, 0, dm.d, dm.gdp_conv_c());
    add(LoraTargetKind::MistralFfnW1, 0, dm.d, dm.hidden_dim);
    add(LoraTargetKind::MistralWo, 1, dm.gdp_o_dim(), dm.d);
    add(LoraTargetKind::MistralIdxWqB, 2, dm.d, dm.idx_heads * dm.idx_dim);
    add(LoraTargetKind::MistralSharedW2, 2, dm.exp_hidden, dm.d);
    add(LoraTargetKind::MistralMoeDownProj, 3, dm.d, dm.exp_latent);
    add(LoraTargetKind::MistralMoeUpProj, 3, dm.exp_latent, dm.d);
    return a;
}

int test_pause() {
    struct Config {
        bool q8_body, kv_q8;
        Extra extra;
        std::vector<int> chunks;
    };
    // 640 rows and more take the packed HT4 input, 300 and 47 do not. 256: the next chunk starts on a new KV page.
    const std::vector<Config> configs = {{false, false, Extra::None, {256, 640, 47}}, {false, true, Extra::None, {47, 640, 300}},
                                         {true, false, Extra::None, {256, 300}},      {true, true, Extra::None, {47, 300}},
                                         {false, false, Extra::Ablit, {300}},         {false, false, Extra::Lora, {300}}};
    size_t compared = 0, bad = 0;
    for (const Config &c : configs) {
        const std::string path =
            (std::filesystem::temp_directory_path() / ("m5_pause_" + std::to_string(getpid()) + ".faf")).string();
        write_random_model(path, Shape{}, c.q8_body, /*mtp=*/true);
        Mistral5Model model(path, kernels::Act::BF16, /*allow_truncated=*/true);
        std::filesystem::remove(path);
        if (c.extra == Extra::Lora) model.set_lora(random_lora(model.dims()));
        const std::string tag = std::string(c.q8_body ? "Q8" : "HT4") + (c.kv_q8 ? " kv8 " : " bf16 ") +
                                (c.extra == Extra::Ablit ? "ablit " : c.extra == Extra::Lora ? "lora " : "");
        if (c.extra == Extra::None && !c.q8_body) bad += (size_t)pause_errors(model, c.kv_q8);
        const auto off = run_pause(model, tag, c.kv_q8, c.extra == Extra::Ablit, c.chunks, false);
        const auto on = run_pause(model, tag, c.kv_q8, c.extra == Extra::Ablit, c.chunks, true);
        FAF_CHECK(on.size() == off.size(), "different number of outputs");
        for (size_t i = 0; i < off.size(); ++i, ++compared) {
            if (off[i].bytes == on[i].bytes) continue;
            ++bad;
            std::printf("DIFFERS: %s\n", off[i].what.c_str());
        }
    }
    std::printf("[%s] prefill with and without pauses: %zu outputs, %zu differ\n", bad ? "FAIL" : "PASS", compared, bad);
    return bad != 0;
}

}  // namespace

int main(int argc, char **argv) {
    std::string path;
    try {
        bool production = false, replay = false;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--production") production = true;
            else if (a == "--hash") print_digests = true;
            else if (a == "--replay") replay = true;
            else if (a == "--pause") return test_pause();
            else FAF_FAIL("usage: test_mistral5_overlap [--production] [--hash] [--replay | --pause]");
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

        size_t compared = 0, bytes = 0, bad = 0;
        for (const Config &c : configs) {
            path = (std::filesystem::temp_directory_path() / ("m5_overlap_" + std::to_string(getpid()) + ".faf")).string();
            write_random_model(path, shape, c.q8_body);
            const Mistral5Model model(path, kernels::Act::BF16, /*allow_truncated=*/true);
            const std::string tag = std::string(c.q8_body ? "Q8" : "HT4") + (c.kv_q8 ? " kv8" : " bf16") +
                                    " slots=" + std::to_string(c.slots) + " ";
            const auto off = run(model, tag, c.slots, c.kv_q8, replay, false, rows);
            for (const Record &r : off)
                if (r.what.find("logits") != std::string::npos)
                    for (size_t i = 0; i + 4 <= r.bytes.size(); i += 4) {
                        float x;
                        std::memcpy(&x, &r.bytes[i], 4);
                        FAF_CHECK(std::isfinite(x), r.what, ": logit ", i / 4, " is not finite");
                    }
            if (!print_digests) {
                const auto on = run(model, tag, c.slots, c.kv_q8, replay, true, rows);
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
                    replay ? "batch replay" : "overlap", compared, bytes, bad);
        return bad != 0;
    } catch (const std::exception &e) {
        if (!path.empty()) std::filesystem::remove(path);
        std::fprintf(stderr, "FAILED: %s\n", e.what());
        return 1;
    }
}
