// Weight-free checks of tentative Qwen PLE and MTP state with the BF16 runtime kernels, and of whole sessions on a
// small random model: a session with a small chunk must give the bytes of one with a large chunk for the same forwards.
//   test_qwen_ple_state [--qwen4exp] [--kv FORMAT] [--paths | --adapter | --near] [chunk...]
// --qwen4exp: the sessions run qwen4exp instead of qwen4moe. Its widths are fixed in the code, so the file is about 1.8 GB.
// --kv: one K/V format instead of all three.
// --paths: instead of the chunks, compare the ways to one state: single steps, drafts with kept and dropped verifies, a
//   paused prefill, saved and loaded states, a shared prefix.
// --adapter: --paths with an adapter on every attention projection.
// --near: instead, how far q8's and rot6's logits are from BF16's, and that rot6 reports and refuses what it can't store.
// chunk: the small chunks to compare, default 32 64 256 511.
#include "common/bf16.hpp"
#include "common/check.hpp"
#include "formats/faf.hpp"
#include "formats/ngram_table.hpp"
#include "kernels/norm.hpp"
#include "kernels/ple.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/qwen_verify.hpp"
#include "serve/qwen4exp_backend.hpp"
#include "serve/qwen4moe_backend.hpp"
#include "tools/test_support.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace faf;
using namespace faf::kernels;

namespace {

DeviceBuffer<uint16_t> words(size_t count, size_t seed) {
    std::vector<uint16_t> data(count);
    for (size_t i = 0; i < count; ++i) data[i] = (uint16_t)(0x3d80 + (i * 13 + i / 17 + seed) % 512);
    return DeviceBuffer<uint16_t>::from_host(data, "BF16 rows");
}

// Compare a chain of speculative decisions with a straight forward over exactly the accepted rows.
// The MTP input of each step reads the previous step's committed streams.
void ple_mtp() {
    constexpr int H = 2, d = 32, width = H * d, ld = width + d, taps = 3, dilation = 2, S = (taps - 1) * dilation;
    constexpr size_t row = width * sizeof(uint16_t);
    constexpr Act act = Act::BF16;
    struct Slot {
        DeviceBuffer<uint8_t> ple_state, mtp_prev, ple_state_spare, mtp_prev_spare;
        bool gdn_to_spare = false;
    };
    auto init = [](size_t n) { return DeviceBuffer<uint8_t>::from_host(std::vector<uint8_t>(n), "state"); };
    Slot ref{init(S * row), init(row), {}, {}};
    Slot sq{init(S * row), init(row), init(S * row), init(row)};
    auto w = DeviceBuffer<float>::from_host(std::vector<float>(width, 0.05f), "norm");
    auto conv = DeviceBuffer<float>::from_host(std::vector<float>(width * taps, 0.125f), "convolution");
    auto copy = [](void *dst, const void *src, size_t n) {
        FAF_HIP_CHECK(hipMemcpyAsync(dst, src, n, hipMemcpyDeviceToDevice, nullptr), "state copy");
    };
    constexpr struct { int rows, keep; } steps[] = {
        {6, 6}, {3, 0}, {4, 2}, {2, 1}, {1, 1}, {5, 0}, {6, 5}, {2, 2},
    };
    int seed = 0;
    for (const auto [rows, keep] : steps) {
        seed += 37;
        auto kv = words(rows * ld, seed);
        auto forward = [&](Slot &slot, int T, bool verify) {
            const PleShape sh{T, H, d, taps, dilation, ld};
            auto x = words(T * width, seed + 7);
            DeviceBuffer<uint16_t> hist((S + T) * width, "history"), prev(width, "MTP input");
            DeviceBuffer<float> sigma(H * T, "sigma");
            slot.gdn_to_spare = verify;
            ple_gate(kv.get(), x.get(), w.get(), w.get(), w.get(), slot.ple_state.get(), sh, 1e-5f, hist.get(),
                     sigma.get(), act, nullptr);
            ple_conv(hist.get(), sigma.get(), kv.get(), conv.get(), sh, x.get(), runtime::qwen_ple_state_out(slot),
                     act, nullptr);
            group_rmsnorm_zc(slot.mtp_prev.get(), w.get(), prev.get(), 1, H, d, 1e-5f, act, nullptr);
            copy(runtime::qwen_mtp_prev_out(slot), x.get() + (T - 1) * width, row);
            slot.gdn_to_spare = false;
            if (verify) {
                FAF_CHECK(slot.ple_state.to_host() == ref.ple_state.to_host(), "verify changed committed PLE");
                FAF_CHECK(slot.mtp_prev.to_host() == ref.mtp_prev.to_host(), "verify changed committed MTP");
                if (keep == rows) runtime::qwen_keep_ple_mtp(slot);
                else if (keep) {
                    copy(slot.ple_state.get(), hist.get() + keep * width, S * row);
                    copy(slot.mtp_prev.get(), x.get() + (keep - 1) * width, row);
                }
            }
            auto out = x.to_host();
            out.resize(keep * width);
            return std::make_pair(prev.to_host(), out);
        };
        auto speculative = forward(sq, rows, true);
        if (keep) FAF_CHECK(speculative == forward(ref, keep, false), "activation mismatch at ", rows, "/", keep);
        FAF_CHECK(sq.ple_state.to_host() == ref.ple_state.to_host(), "PLE mismatch at ", rows, "/", keep);
        FAF_CHECK(sq.mtp_prev.to_host() == ref.mtp_prev.to_host(), "MTP mismatch at ", rows, "/", keep);
    }
}

// What to break in the random weights: attention V projections so large, or an MTP K norm so large, that a row's RMS is
// past rot6's range.
enum class Fault { None, TrunkV, MtpKNorm };

// Random Q8 weights: an attention layer with the PLE, a GDN layer and the MTP head.
template <typename Dims>
void write_random_model(const std::string &path, const std::string &arch, const Dims &D, Fault fault = Fault::None) {
    const std::string lm = "model.language_model.", fingerprint = "random";
    const int64_t n4 = D.H * D.d, slots = D.experts + 1;
    std::map<std::string, std::string> meta = {{"arch", arch}, {"globals", "yes"}, {"layers", "all"},
        {"layout", "random"}, {"shared_expert", "stacked"}, {"source_fingerprint", fingerprint}, {"top_k", std::to_string(D.top_k)},
        {"qsa_budget", std::to_string(D.qsa_budget)}, {"ple_taps", std::to_string(D.ple_taps)},
        {"ple_dil", std::to_string(D.ple_dil)}, {"trained_positions", std::to_string(D.trained_positions)},
        {"rope_theta", "10000000"}, {"rms_norm_eps", "0.000001"}};
    std::vector<FafTensor> ts;
    auto add = [&](const std::string &name, FafEncoding e, std::vector<int64_t> shape, int64_t group = 0) {
        FafTensor t;
        t.name = name, t.encoding = e, t.shape = std::move(shape), t.group_size = group;
        ts.push_back(std::move(t));
    };
    auto f32 = [&](const std::string &n, std::vector<int64_t> sh) { add(n, FafEncoding::F32, std::move(sh)); };
    auto q8 = [&](const std::string &n, int64_t N, int64_t K) { add(n, FafEncoding::Q8RowMajor, {N, K}, 64); };
    auto hc = [&](const std::string &p, bool inject) {
        q8(p + "mix_down", D.r + (inject ? D.H : 0), n4);
        add(p + "mix_up", FafEncoding::Q8ChunkMajor, {n4, D.r}, 64);
        f32(p + "hc_norm.weight", {n4});
    };
    auto layer = [&](const std::string &p, bool attention) {
        hc(p + "attn_hyper_connection.", true), hc(p + "mlp_hyper_connection.", true);
        if (attention) {
            const std::string a = p + "self_attn.";
            q8(a + "qkv", D.astride, D.d), q8(a + "o_proj.weight", D.d, D.hq * D.hd);
            f32(a + "q_norm.weight", {D.hd}), f32(a + "k_norm.weight", {D.hd});
            f32(a + "indexer.q_layernorm.weight", {D.idx_d}), f32(a + "indexer.k_layernorm.weight", {D.idx_d});
        } else {
            const std::string g = p + "linear_attn.";
            q8(g + "in_proj", D.gstride, D.d), q8(g + "out_proj.weight", D.d, D.gz);
            f32(g + "conv1d.weight", {D.conv_c, 1, 4}), f32(g + "A_log", {D.gv}), f32(g + "dt_bias", {D.gv});
            f32(g + "norm.weight", {128});
        }
        q8(p + "mlp.experts_gate_up", slots * 2 * D.inter, D.d), q8(p + "mlp.experts_down", slots * D.d, D.inter);
        add(p + "mlp.router", FafEncoding::BF16, {slots, D.d});
    };
    q8(lm + "embed_tokens.weight", D.vocab, D.d), q8("lm_head.weight", D.vocab, D.d);
    hc(lm + "hyper_connection_mixer.", false);
    layer(lm + "layers.0.", true), layer(lm + "layers.1.", false);
    const std::string ple = lm + "layers.0.ple.";
    q8(ple + "kv_proj", D.ple_ld, D.ple_e), f32(ple + "conv1d.weight", {n4, 1, D.ple_taps});
    for (const char *w : {"norm_key.weight", "norm_query.weight", "norm_conv.weight"}) f32(ple + w, {n4});
    q8("mtp.fc_embedding.weight", D.d, D.d), q8("mtp.fc_hidden.weight", D.d, D.d);
    f32("mtp.pre_fc_norm_embedding.weight", {D.d}), f32("mtp.pre_fc_norm_hidden.weight", {n4});
    hc("mtp.hyper_connection_mixer.", false);
    layer("mtp.layers.0.", true);

    FafWriter writer(path, meta, ts);
    std::mt19937_64 rng(20261231);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (size_t i = 0; i < writer.tensors().size(); ++i) {
        const FafTensor &t = writer.tensors()[i];
        const float amp = 0.9f / std::sqrt((float)t.shape.back());
        for (const FafComponent &c : t.components) {
            std::vector<uint8_t> raw(c.bytes);
            if (c.role == FafRole::Q) {
                for (size_t j = 0; j < raw.size(); j += 8) {
                    const uint64_t x = rng();
                    std::memcpy(raw.data() + j, &x, std::min<size_t>(8, raw.size() - j));
                }
            } else if (t.encoding == FafEncoding::F32) {
                for (size_t j = 0; j < raw.size(); j += 4) {
                    const float x = fault == Fault::MtpKNorm && t.name == "mtp.layers.0.self_attn.k_norm.weight"
                                        ? 0x1p70f : 0.1f * u(rng);
                    std::memcpy(raw.data() + j, &x, 4);
                }
            } else {
                // Groups of the trunk's V rows, one pair of scale and minimum a group of 64 weights.
                const size_t groups = (size_t)((t.shape.back() + 63) / 64), v0 = (size_t)(2 * D.hq + D.hkv) * (size_t)D.hd;
                const bool qkv = fault == Fault::TrunkV && t.name == lm + "layers.0.self_attn.qkv";
                for (size_t j = 0; j < raw.size(); j += 2) {
                    const size_t row = j / 2 / groups;
                    if (qkv && row >= v0 && row < v0 + (size_t)(D.hkv * D.hd)) {
                        const uint16_t big = f32_to_bf16_bits(c.role == FafRole::Scale ? 0x1p65f : -0x1p72f);
                        std::memcpy(raw.data() + j, &big, 2);
                        continue;
                    }
                    const uint16_t x = f32_to_bf16_bits(c.role == FafRole::Scale ? 2 * amp / 255
                                                        : c.role == FafRole::Min ? -amp : amp * u(rng));
                    std::memcpy(raw.data() + j, &x, 2);
                }
            }
            writer.write(i, c.role, raw.data(), raw.size());
        }
    }
    writer.finish();

    NgramTableInfo info;
    info.source_fingerprint = fingerprint;
    info.rows = info.params.table_rows = 16 * 17;
    info.row_dim = D.ple_e / 16;
    info.params.multipliers = {3, 7, 11};
    for (int i = 0; i < 16; ++i) info.params.vocab[i] = 17, info.params.offset[i] = i * 17;
    std::vector<uint16_t> rows(info.rows * info.row_dim);
    for (uint16_t &x : rows) x = f32_to_bf16_bits(0.05f * u(rng));
    NgramTableWriter table(path + ".ngram", info);
    table.write_rows(rows.data(), info.rows);
    table.finish();
}

// Four slots: prefill in forwards of at most `chunk` rows, then two rounds of draft, a verify of up to 64 rows over all
// slots, a full, partial or no accept, and one plain batched step. Returns every logit and every slot's exported state.
template <typename Backend>
std::vector<uint8_t> run_session(const typename Backend::Model &model, int64_t max_tokens, int64_t chunk, KvFormat kv) {
    using Session = typename Backend::Session;
    constexpr int kSlots = 4;
    Backend backend(model, 1024, max_tokens, true, 0, {}, kv, kSlots);
    FAF_CHECK(backend.max_verify_rows() == std::min<int64_t>(max_tokens, 64), "a verify budget of ",
              backend.max_verify_rows(), " rows for chunk ", max_tokens);
    Session &s = backend.session();
    std::vector<uint8_t> out;
    auto keep = [&](const std::vector<float> &v) {
        const auto *p = reinterpret_cast<const uint8_t *>(v.data());
        out.insert(out.end(), p, p + v.size() * 4);
    };
    auto ids = [](int64_t n, int64_t seed) {
        std::vector<int32_t> v((size_t)n);
        for (int64_t i = 0; i < n; ++i) v[(size_t)i] = (int32_t)((seed * 31 + i * 17) % 500);
        return v;
    };
    // The first slot fills whole chunks, the others end in 17, 18 and 19 rows.
    for (int q = 0; q < kSlots; ++q)
        for (int64_t n : {chunk, (int64_t)(16 + q)}) {
            std::vector<typename Session::BatchRun> run = {{q, ids(n, q + n), 1}};
            keep(s.forward_batch(run));
        }
    const int64_t rows = std::min<int64_t>(chunk, 64) / kSlots;
    for (int round = 0; round < 2; ++round) {
        std::vector<typename Session::MtpDraftRun> drafts;
        std::vector<typename Session::BatchRun> verify, step;
        for (int q = 0; q < kSlots; ++q) {
            drafts.push_back({q, 7 * q + round, 0, 1.0f});
            verify.push_back({q, ids(rows, 5 * q + round), rows});
            step.push_back({q, {90 + q}, 1});
        }
        for (const auto &d : s.forward_mtp_top2_batch(drafts)) keep({(float)d.best, d.best_v, d.second_v});
        keep(s.forward_batch_verify(verify));
        s.keep_verify(0, rows), s.keep_verify(1, 1), s.keep_verify(2, rows - 1), s.drop_verify(3);
        keep(s.forward_batch(step));
    }
    for (int q = 0; q < kSlots; ++q) {
        auto snapshot = s.make_snapshot(q);
        s.save(q, snapshot);
        const size_t at = out.size(), n = s.state_bytes(s.pos(q));
        out.resize(at + n);
        s.export_state(q, snapshot, out.data() + at, n);
    }
    return out;
}

// How much paths() does: steps, drafts a round, and the verifies' (rows, rows kept); the kept ones add up to the steps.
struct Plan {
    int64_t steps = 13;
    int drafts = 3;
    std::vector<std::pair<int64_t, int64_t>> verifies = {{8, 5}, {7, 7}, {16, 0}, {4, 1}};
};

// Every way to the same state must give the same logits and the same exported bytes, the K/V pages' among them: slot 0
// prefills and steps token by token, the other slots get there by drafts and verifies, a paused prefill, a saved state or
// a shared prefix.
template <typename Backend>
void paths(const typename Backend::Model &model, KvFormat kv, const std::string &tag, const Plan &plan) {
    using Session = typename Backend::Session;
    using Logits = std::vector<float>;
    constexpr int64_t kPrefill = 262;  // past a page of 256 rows, its tail of kv8 and block keys open
    Backend backend(model, 1024, 512, true, 0, {}, kv, 4);
    Session &s = backend.session();
    std::vector<int32_t> ids;
    for (int64_t i = 0; i < kPrefill + plan.steps + 16; ++i) ids.push_back((int32_t)((i * i + 7 * i) % 499));
    const auto part = [&](int64_t a, int64_t n) { return std::vector<int32_t>(ids.begin() + a, ids.begin() + a + n); };
    const auto run = [&](int q, int64_t a, int64_t n, int64_t logits) {
        FAF_CHECK(s.pos(q) == a, "slot ", q, " at ", s.pos(q), ", expected ", a);
        std::vector<typename Session::BatchRun> r = {{q, part(a, n), logits}};
        return s.forward_batch(r);
    };
    const auto state = [&](int q, int64_t from = 0) {
        auto snapshot = s.make_snapshot(q);
        s.save(q, snapshot);
        std::vector<uint8_t> b(s.state_bytes(s.pos(q), from));
        s.export_state(q, snapshot, b.data(), b.size(), from);
        return b;
    };
    const auto drafts = [&](int q, int n) {
        for (int i = 0; i < n; ++i) {
            std::vector<typename Session::MtpDraftRun> d = {{q, ids[(size_t)(s.pos(q) + i)], i, 1.0f}};
            s.forward_mtp_top2_batch(d);
        }
    };
    const auto check = [&](bool ok, const char *what) { FAF_CHECK(ok, tag, ": ", what, " differs from single steps"); };
    const auto passed = [&](const char *what) { std::printf("  [PASS] %s: %s\n", tag.c_str(), what); };

    std::map<int64_t, Logits> at;  // the logits after each position, one step at a time
    at[kPrefill] = run(0, 0, kPrefill, 1);
    const auto after_prefill = state(0);
    for (int64_t p = kPrefill; p < kPrefill + plan.steps; ++p) at[p + 1] = run(0, p, 1, 1);
    const auto want = state(0);
    const int64_t end = kPrefill + plan.steps;

    // Drafts write MTP rows past the position, verifies trunk rows past what is kept.
    check(run(1, 0, kPrefill, 1) == at[kPrefill], "a second prefill");
    for (const auto &[rows, kept] : plan.verifies) {
        const int64_t p = s.pos(1);
        drafts(1, plan.drafts);
        std::vector<typename Session::BatchRun> v = {{1, part(p, rows), rows}};
        const Logits l = s.forward_batch_verify(v);
        const size_t vocab = l.size() / (size_t)rows;
        for (int64_t i = 0; i < kept; ++i)
            check(std::equal(at[p + i + 1].begin(), at[p + i + 1].end(), l.begin() + (ptrdiff_t)(vocab * (size_t)i)), "a verify's row");
        if (kept) s.keep_verify(1, kept);
        else s.drop_verify(1);
    }
    FAF_CHECK(s.pos(1) == end, "the verifies end at ", s.pos(1));
    // Without the MTP layer, whose input projections may round differently for another number of rows, in BF16 too.
    const auto trunk = [&](std::vector<uint8_t> b, int q) {
        const auto &D = model.dims();
        const int64_t n = s.pos(q), W = D.hkv * D.hd;
        const size_t kv_bytes = kv == KvFormat::Rot6 ? runtime::KvPagePool::rot6_state_bytes(n, 0, W) : (size_t)(4 * n * W);
        b.resize(b.size() - kv_bytes - (size_t)((n / 4 + 3) * D.idx_d + D.H * D.d) * 2);
        return b;
    };
    check(trunk(state(1), 1) == trunk(want, 1), "the trunk's state after drafts and verifies");
    passed("drafts, and verifies with rows kept and dropped");

    // A prefill paused between its layers, while another slot drafts, verifies and steps.
    int pauses = 0;
    s.pause_next_prefill(1, [&] {
        ++pauses;
        drafts(1, 1);
        std::vector<typename Session::BatchRun> v = {{1, part(end, 4), 1}};
        s.forward_batch_verify(v);
        s.keep_verify(1, 2);
        run(1, end + 2, 1, 1);
    });
    check(run(2, 0, kPrefill, 1) == at[kPrefill] && pauses == 1, "a paused prefill");
    check(state(2) == after_prefill, "the state after a paused prefill");
    passed("a paused prefill");

    // Save and load: whole, and a base with a delta on it, then on from there.
    const auto delta = state(0, kPrefill);
    s.reset(3);
    s.import_state(3, want.data(), want.size(), end);
    check(state(3) == want, "a loaded state");
    s.reset(3);
    s.import_state(3, after_prefill.data(), after_prefill.size(), kPrefill);
    s.import_state(3, delta.data(), delta.size(), end, kPrefill);
    check(state(3) == want, "a loaded base and delta");
    const Logits next = run(0, end, 1, 1);
    check(run(3, end, 1, 1) == next && state(3) == state(0), "a step from a loaded state");
    passed("loaded states");

    const auto best = [](const auto &tops, Logits &to) {
        for (const auto &t : tops) to.push_back(t.best_v), to.push_back(t.second_v);
    };
    const auto some_drafts = [&](int q) {
        Logits l;
        for (int i = 0; i < plan.drafts; ++i) best(s.forward_mtp_top2_batch({{q, 40 + i, i, 1.0f}}), l);
        return l;
    };

    // A snapshot kept on the GPU, restored after other tokens. Their rows stay in the pages: a draft must write its own.
    auto snapshot = s.make_snapshot(2);
    s.save(2, snapshot);
    const Logits drafted = some_drafts(2);
    run(2, kPrefill, 3, 1);
    s.restore(2, snapshot);
    FAF_CHECK(some_drafts(2) == drafted, tag, ": drafts read rows left by other tokens");
    check(run(2, kPrefill, 1, 1) == at[kPrefill + 1], "a step after a restored snapshot");
    passed("a restored snapshot");

    // Two slots on the same page of 256 rows.
    for (const int q : {1, 2, 3}) s.reset(q);
    run(1, 0, 256, 1);
    FAF_CHECK(s.publish_shared_prefix(1, ids, 256) && s.restore_shared_prefix(2, ids, 1), tag, ": no shared prefix");
    const Logits shared = run(2, 256, 6, 1);
    check(run(1, 256, 6, 1) == shared && state(2) == state(1), "a shared prefix");
    passed("a shared prefix");

    // Three slots in one draft step and one verify of 12 rows, each with its own tokens, against the same alone.
    s.import_state(3, after_prefill.data(), after_prefill.size(), kPrefill);
    std::vector<typename Session::BatchRun> all;
    std::vector<typename Session::MtpDraftRun> first;
    Logits alone, together;
    std::vector<std::vector<uint8_t>> kept;
    for (const int q : {1, 2, 3}) {
        auto before = s.make_snapshot(q);
        s.save(q, before);
        first.push_back({q, 40 * q, 0, 1.0f});
        all.push_back({q, part(30 * q, 2 + q), 1});
        best(s.forward_mtp_top2_batch({first.back()}), alone);
        std::vector<typename Session::BatchRun> v = {all.back()};
        const Logits l = s.forward_batch_verify(v);
        alone.insert(alone.end(), l.begin(), l.end());
        s.keep_verify(q, q);
        kept.push_back(trunk(state(q), q));
        s.restore(q, before);
    }
    const auto tops = s.forward_mtp_top2_batch(first);
    const Logits l = s.forward_batch_verify(all);
    const size_t vocab = l.size() / 3;
    for (size_t q = 0; q < 3; ++q) {
        best(std::vector{tops[q]}, together);
        together.insert(together.end(), l.begin() + (ptrdiff_t)(vocab * q), l.begin() + (ptrdiff_t)(vocab * (q + 1)));
    }
    FAF_CHECK(together == alone, tag, ": slots in one batch differ from the same slots alone");
    s.keep_verify_batch({{1, 1, 0}, {2, 2, 0}, {3, 3, 0}});
    for (const int q : {1, 2, 3}) FAF_CHECK(trunk(state(q), q) == kept[(size_t)q - 1], tag, ": slot ", q, "'s state after the batch");
    passed("three slots in a batch");
}

// The logits of a prefill and of 3 steps, and after each the best two values of 3 drafts.
template <typename Backend>
std::vector<float> some_logits(const typename Backend::Model &model, KvFormat kv) {
    using Session = typename Backend::Session;
    Backend backend(model, 1024, 512, true, 0, {}, kv, 1);
    Session &s = backend.session();
    std::vector<float> out;
    for (int step = 0; step < 4; ++step) {
        std::vector<int32_t> ids;
        for (int i = 0; i < (step ? 1 : 262); ++i) ids.push_back((i * 37 + step * 11) % 499);
        std::vector<typename Session::BatchRun> r = {{0, ids, 1}};
        const auto l = s.forward_batch(r);
        out.insert(out.end(), l.begin(), l.end());
        for (int i = 0; i < 3; ++i) {
            std::vector<typename Session::MtpDraftRun> d = {{0, 50 * i + step, i, 1.0f}};
            for (const auto &t : s.forward_mtp_top2_batch(d)) out.push_back(t.best_v), out.push_back(t.second_v);
        }
    }
    return out;
}
double distance(const std::vector<float> &a, const std::vector<float> &b) {
    double e = 0, n = 0;
    for (size_t i = 0; i < a.size(); ++i) e += std::pow((double)a[i] - b[i], 2), n += (double)b[i] * b[i];
    return std::sqrt(e / n);
}

// An adapter on every attention projection.
template <typename Dims>
LoraAdapter random_adapter(const Dims &D) {
    LoraAdapter a;
    a.rank = 4, a.scale = 0.5f, a.source = "random", a.fingerprint = 42;
    std::mt19937 rng(8);
    std::uniform_real_distribution<float> u(-0.1f, 0.1f);
    const auto add = [&](LoraTargetKind kind, int64_t in, int64_t out) {
        LoraModule m;
        m.target = kind, m.layer = 0, m.peft_name = lora_target_name(kind), m.rank = a.rank, m.in_dim = in, m.out_dim = out;
        m.a_bf16.resize((size_t)(a.rank * in)), m.b_bf16.resize((size_t)(a.rank * out));
        for (auto *v : {&m.a_bf16, &m.b_bf16})
            for (uint16_t &x : *v) x = f32_to_bf16_bits(u(rng));
        a.modules.push_back(std::move(m));
    };
    add(LoraTargetKind::QProj, D.d, D.hq * D.hd * 2), add(LoraTargetKind::KProj, D.d, D.hkv * D.hd);
    add(LoraTargetKind::VProj, D.d, D.hkv * D.hd), add(LoraTargetKind::OProj, D.hq * D.hd, D.d);
    add(LoraTargetKind::IndexQkProj, D.d, (D.idx_h + 1) * D.idx_d);
    return a;
}

template <typename Backend, typename Dims>
void all_paths(const std::string &arch, const Dims &dims, const std::vector<KvFormat> &formats, bool adapter,
               const Plan &plan) {
    const test_support::TempDir dir("faf_paths", arch);
    const std::string path = dir.path + "/random.faf";
    write_random_model(path, arch, dims);
    typename Backend::Model model(path, path + ".ngram", Act::BF16);
    if (adapter) {
        const auto without = some_logits<Backend>(model, formats[0]);
        model.set_lora(random_adapter(dims));
        FAF_CHECK(distance(some_logits<Backend>(model, formats[0]), without) > 0.02, arch, ": the adapter changes nothing");
    }
    for (const KvFormat kv : formats) {
        paths<Backend>(model, kv, arch + " kv " + kv_format_name(kv) + (adapter ? " with an adapter" : ""), plan);
    }
}

template <typename Backend, typename Dims>
void near_bf16(const std::string &arch, const Dims &dims) {
    const test_support::TempDir dir("faf_near", arch);
    const auto path = [&](Fault f) { return dir.path + "/random" + std::to_string((int)f) + ".faf"; };
    const auto load = [&](Fault f, Act act) {
        return std::make_unique<typename Backend::Model>(path(f), path(f) + ".ngram", act);
    };
    write_random_model(path(Fault::None), arch, dims);
    {
        const auto model = load(Fault::None, Act::BF16);
        const auto bf16 = some_logits<Backend>(*model, KvFormat::Act);
        const double q8 = distance(some_logits<Backend>(*model, KvFormat::Q8), bf16),
                     rot6 = distance(some_logits<Backend>(*model, KvFormat::Rot6), bf16);
        std::printf("%s: logits of a prefill, steps and drafts off BF16's: q8 %.4f, rot6 %.4f\n", arch.c_str(), q8, rot6);
        FAF_CHECK(rot6 < 3 * q8, arch, ": rot6's logits are ", rot6, " off BF16's, q8's ", q8);
    }
    {
        const auto model = load(Fault::None, Act::F32);
        bool refused = false;
        try {
            Backend backend(*model, 1024, 512, true, 0, {}, KvFormat::Rot6, 1);
        } catch (const std::exception &e) {
            refused = std::string(e.what()).find("rot6 K/V needs BF16 activations") != std::string::npos;
        }
        FAF_CHECK(refused, arch, ": rot6 with FP32 activations was not refused");
    }
    for (const Fault fault : {Fault::TrunkV, Fault::MtpKNorm}) {
        write_random_model(path(fault), arch, dims, fault);
        const auto model = load(fault, Act::BF16);
        Backend backend(*model, 1024, 512, true, 0, {}, KvFormat::Rot6, 1);
        std::string error;
        try {
            std::vector<typename Backend::Session::BatchRun> r = {{0, {1, 2, 3}, 1}};
            backend.session().forward_batch(r);
        } catch (const std::exception &e) {
            error = e.what();
        }
        const char *where = fault == Fault::TrunkV ? " layer 0 K/V cache: rot6 K/V: V of head"
                                                   : " MTP layer K/V cache: rot6 K/V: K of head";
        FAF_CHECK(error.find(where) != std::string::npos, arch, ": a K/V row out of range gave '", error, "'");
        std::printf("PASS: %s reports a K/V row out of rot6's range:%s\n", arch.c_str(), where);
    }
}

template <typename Backend, typename Dims>
void small_chunk(const std::string &arch, const Dims &dims, const std::vector<int64_t> &chunks,
                 const std::vector<KvFormat> &formats) {
    const test_support::TempDir dir("faf_small_chunk", arch);
    const std::string path = dir.path + "/random.faf";
    write_random_model(path, arch, dims);
    const typename Backend::Model model(path, path + ".ngram", Act::BF16);
    for (const int64_t chunk : chunks)
        for (const KvFormat kv : formats) {
            const char *name = kv_format_name(kv);
            const auto small = run_session<Backend>(model, chunk, chunk, kv);
            const auto large = run_session<Backend>(model, 1024, chunk, kv);
            FAF_CHECK(small == large, arch, " kv ", name, ": chunk ", chunk, " differs from chunk 1024 in ",
                      small.size() == large.size() ? "bytes" : "size");
            const size_t digest = std::hash<std::string_view>{}({(const char *)small.data(), small.size()});
            std::printf("PASS: %s kv %s: chunk %lld gives the %zu bytes of chunk 1024, digest %016zx\n", arch.c_str(),
                        name, (long long)chunk, small.size(), digest);
        }
}

}  // namespace

int main(int argc, char **argv) {
    try {
        bool qwen4exp = false, only_paths = false, adapter = false, near = false;
        std::vector<KvFormat> formats = {KvFormat::Act, KvFormat::Q8, KvFormat::Rot6};
        std::vector<int64_t> chunks;
        for (int i = 1; i < argc; ++i) {
            if (std::string(argv[i]) == "--qwen4exp") qwen4exp = true;
            else if (std::string(argv[i]) == "--paths") only_paths = true;
            else if (std::string(argv[i]) == "--near") near = true;
            else if (std::string(argv[i]) == "--adapter") only_paths = adapter = true;
            else if (std::string(argv[i]) == "--kv" && i + 1 < argc) formats = {parse_kv_format(argv[++i])};
            else chunks.push_back(std::atoll(argv[i]));
        }
        if (chunks.empty()) chunks = {32, 64, 256, 511};
        for (const int64_t c : chunks) FAF_CHECK(c >= 8 && c <= 512, "chunk ", c, ", expected 8..512");
        std::setvbuf(stdout, nullptr, _IOLBF, 0);
        ple_mtp();
        std::puts("PASS: Qwen PLE and MTP state and accepted activations match after full, partial and dropped verifies");
        if (qwen4exp) {
            Qwen4ExpDims D;
            D.experts = 12;
            if (only_paths || near) D.qsa_budget = 128;  // gathered attention, as in the small qwen4moe
            if (near) near_bf16<Qwen4ExpBackend>("qwen4exp", D);
            else if (only_paths)  // the LM head over its full vocabulary is slow
                all_paths<Qwen4ExpBackend>("qwen4exp", D, formats, adapter, {3, 1, {{4, 2}, {2, 1}}});
            else small_chunk<Qwen4ExpBackend>("qwen4exp", D, chunks, formats);
        } else {
            Qwen4MoeDims D;
            D.d = 128, D.r = 64, D.vocab = 512, D.experts = 8, D.inter = 128, D.top_k = 2, D.qsa_budget = 128;
            D.gk = 2, D.gv = 4, D.gz = D.gv * 128, D.conv_c = 2 * D.gk * 128 + D.gz, D.gstride = D.conv_c + D.gz + 2 * D.gv;
            D.hq = 2, D.hkv = 1;
            if (only_paths || near) D.hq = 16, D.hkv = 2;  // as in the model: a prefill takes the kernel for two tokens
            D.idx_col = 2 * (D.hq + D.hkv) * D.hd, D.astride = D.idx_col + (D.idx_h + 1) * D.idx_d;
            D.ple_e = D.d, D.ple_ld = (D.H + 1) * D.d;
            if (near) near_bf16<Qwen4MoeBackend>("qwen4moe", D);
            else if (only_paths) all_paths<Qwen4MoeBackend>("qwen4moe", D, formats, adapter, {});
            else small_chunk<Qwen4MoeBackend>("qwen4moe", D, chunks, formats);
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
