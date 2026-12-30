// Unit tests for lossless reply-token realignment (realign_prompt_tokens) and prefix-reuse diagnostics through Engine.
#include "common/check.hpp"
#include "serve/engine.hpp"
#include "serve/prompt_cache.hpp"
#include "serve/resume_loss.hpp"
#include "tools/test_support.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace faf;

class FakeBackend final : public LmBackend {
public:
    explicit FakeBackend(int64_t vocab, int64_t cap = 4096) : vocab_(vocab), cap_(cap) {}

    int64_t capacity() const override { return cap_; }
    int64_t max_chunk() const override { return 512; }
    int64_t logits_row() const override { return vocab_; }
    int64_t pos() const override { return pos_; }
    void reset() override {
        pos_ = 0;
        snaps_[0] = snaps_[1] = snaps_[2] = -1;
    }
    void save_snapshot(int slot) override {
        if (slot >= 0 && slot < 3) snaps_[slot] = pos_;
    }
    int64_t snapshot_pos(int slot) const override { return (slot >= 0 && slot < 3) ? snaps_[slot] : -1; }
    bool can_restore_snapshot(int slot) const override { return snapshot_pos(slot) >= 0; }
    void restore_snapshot(int slot) override {
        if (slot >= 0 && slot < 3 && snaps_[slot] >= 0) pos_ = snaps_[slot];
    }
    void set_next_reply(std::vector<int32_t> tokens) { reply_ = std::move(tokens); reply_idx_ = 0; }
    void set_ablit_enabled(bool) override {}

    std::vector<float> forward(const std::vector<int32_t> &ids, bool want_logits) override {
        pos_ += (int64_t)ids.size();
        if (!want_logits) return {};
        std::vector<float> logits((size_t)vocab_, -10.0f);
        const int32_t pick = (reply_idx_ < reply_.size()) ? reply_[reply_idx_++] : 0;
        logits[(size_t)pick] = 10.0f;
        return logits;
    }
    void export_snapshot(int, HostBuffer &, int64_t = 0) override {}
    uint64_t snapshot_bytes(int, int64_t = 0) const override { return 0; }
    void import_state(const HostBuffer &, int64_t, int64_t = 0) override {}
    std::string state_fingerprint() const override { return "fake"; }
    std::string describe() const override { return "fake"; }

private:
    int64_t vocab_ = 0, cap_ = 0, pos_ = 0;
    int64_t snaps_[3] = {-1, -1, -1};
    std::vector<int32_t> reply_;
    size_t reply_idx_ = 0;
};

struct SyncSink final : GenerationSink {
    std::promise<GenerationResult> done;
    void on_start() override {}
    void on_events(std::vector<OutputEvent> &) override {}
    void on_done(const GenerationResult &r) override { done.set_value(r); }
    bool cancelled() override { return false; }
};

GenerationResult run_req(Engine &eng, std::vector<int32_t> prompt, int64_t max_tokens = 4, bool greedy = true) {
    GenerationRequest req;
    req.id = 1;
    req.prompt = std::move(prompt);
    req.sampling.temperature = greedy ? 0.0 : 0.6;
    req.max_tokens = max_tokens;
    req.capture_tokens = true;
    auto sink = std::make_shared<SyncSink>();
    auto fut = sink->done.get_future();
    eng.submit(std::move(req), sink);
    return fut.get();
}

}  // namespace

int main() {
    // Merges: 256="ab", 257="bc", 258="abc", 259="cd", 260="de"
    const auto path = test_support::write_synthetic_tokenizer(
        "test_resume_loss", {{"a", "b"}, {"b", "c"}, {"a", "bc"}, {"c", "d"}, {"d", "e"}});
    const Tokenizer tok(path);
    const int32_t im_start = tok.id_of("<|im_start|>");
    const int32_t im_end = tok.id_of("<|im_end|>");

    // 1. Byte-exact BPE merge/split realignment inside reply ("a","b","c" vs "abc", followed by "d","e").
    {
        const std::vector<int32_t> live = {im_start, 'x', 'y', 'a', 'b', 'c', 'd', im_end};
        std::vector<int32_t> prompt = {im_start, 'x', 'y', 258, 'd', 'e'};
        const std::string before = tok.decode(prompt);
        const RealignResult r = realign_prompt_tokens(prompt, live, tok, /*min_lcp=*/3);
        FAF_CHECK(r.changed && r.new_lcp == 7 && r.saved_tokens == 4,
                  "expected full byte-exact realign to 7, got changed=", r.changed, " lcp=", r.new_lcp,
                  " saved=", r.saved_tokens);
        FAF_CHECK(tok.decode(prompt) == before, "realign altered decoded bytes");
        FAF_CHECK(prompt == (std::vector<int32_t>{im_start, 'x', 'y', 'a', 'b', 'c', 'd', 'e'}),
                  "unexpected realigned tokens");
    }

    // 2. Respects min_lcp: divergence before reply_start is never rewritten.
    {
        const std::vector<int32_t> live = {im_start, 'x', 'a', 'b', 'c', 'd'};
        std::vector<int32_t> prompt = {im_start, 'x', 258, 'd', 'e'};
        const std::vector<int32_t> orig = prompt;
        const RealignResult r = realign_prompt_tokens(prompt, live, tok, /*min_lcp=*/4);
        FAF_CHECK(!r.changed && prompt == orig, "realign must not cross min_lcp");
    }

    // 3. Never rewrites when decoded bytes actually differ.
    {
        const std::vector<int32_t> live = {im_start, 'x', 'a', 'b', 'c', 'd'};
        std::vector<int32_t> prompt = {im_start, 'x', 258, 'z', 'e'};
        const RealignResult r = realign_prompt_tokens(prompt, live, tok, /*min_lcp=*/2);
        // "abc" matches identically; loop stops at 'd' vs 'z' cleanly at boundary.
        FAF_CHECK(r.changed && r.new_lcp == 5 && tok.decode(prompt) == tok.decode({im_start, 'x', 258, 'z', 'e'}),
                  "expected safe partial realign before byte mismatch");
        std::vector<int32_t> totally_diff = {im_start, 'x', 'q', 'w', 'e'};
        const RealignResult r2 = realign_prompt_tokens(totally_diff, live, tok, /*min_lcp=*/2);
        FAF_CHECK(!r2.changed, "realign must not fire on differing bytes");
    }

    // 4. Never crosses mismatched added tokens.
    {
        const std::vector<int32_t> live = {im_start, 'x', im_end, 'a', 'b'};
        std::vector<int32_t> prompt = {im_start, 'x', 256, 'c'};
        const RealignResult r = realign_prompt_tokens(prompt, live, tok, /*min_lcp=*/2);
        FAF_CHECK(!r.changed, "realign must not cross an added token");
    }

    // 5. Keeps at least 1 suffix token past new_lcp even when bytes match live completely.
    {
        const std::vector<int32_t> live = {im_start, 'x', 'a', 'b', 'c'};
        std::vector<int32_t> prompt = {im_start, 'x', 258};
        const RealignResult r = realign_prompt_tokens(prompt, live, tok, /*min_lcp=*/2);
        FAF_CHECK(!r.changed, "realign must not produce a zero-suffix prompt");
    }

    // 6. Never touches token 0 (uncensor cache tag guard).
    {
        const std::vector<int32_t> live = {'a', 'b', 'c'};
        std::vector<int32_t> prompt = {256, 'c', 'd'};
        const RealignResult r = realign_prompt_tokens(prompt, live, tok, /*min_lcp=*/0);
        FAF_CHECK(!r.changed, "realign must not touch token 0");
    }

    // 7. End-to-end through Engine: turn 1 emits ['a','b','c','d',im_end]; turn 2 replays [258,'d'] + ['e'].
    //    Realignment restores live cache hit; turn 3 mutating system prompt reports miss_kind="diverged" & diverge_at.
    {
        FakeBackend be(tok.size());
        Engine::Options opt;
        opt.prefix_index = false;
        Engine eng(be, tok, opt);

        be.set_next_reply({'a', 'b', 'c', 'd', im_end});
        const GenerationResult t1 = run_req(eng, {im_start, 's', 'y', 's', im_end, im_start, 'u'}, /*max_tokens=*/5);
        FAF_CHECK(t1.reuse_mode == "cold" && t1.miss_kind == "cache_off",
                  "turn 1 expected cold/cache_off, got ", t1.reuse_mode, "/", t1.miss_kind);
        FAF_CHECK(t1.realigned_tokens == 0, "turn 1 must not realign");

        // Replay turn 1's assistant bytes merged as token 258 ("abc") + 'd' + trailing 'e'
        be.set_next_reply({'o', 'k', im_end});
        const GenerationResult t2 = run_req(eng, {im_start, 's', 'y', 's', im_end, im_start, 'u', 258, 'd', 'e'},
                                            /*max_tokens=*/3);
        FAF_CHECK(t2.reuse_mode == "live" && t2.realigned_tokens == 4 && t2.cached_tokens == 11,
                  "turn 2 expected live hit via realign (saved=4, cached=11), got mode=", t2.reuse_mode,
                  " realigned=", t2.realigned_tokens, " cached=", t2.cached_tokens);
        FAF_CHECK(t2.miss_kind.empty() && t2.diverge_at == -1,
                  "turn 2 clean hit must have empty miss_kind, got ", t2.miss_kind, "@", t2.diverge_at);

        // Mutate system prompt at index 2 -> diverged at token 2
        be.set_next_reply({im_end});
        const GenerationResult t3 = run_req(eng, {im_start, 's', 'Z', 's', im_end, im_start, 'u'}, /*max_tokens=*/1);
        FAF_CHECK(t3.reuse_mode == "cold" && t3.miss_kind == "diverged" && t3.diverge_at == 2 && t3.lcp_tokens == 2,
                  "turn 3 expected cold/diverged@2 (lcp=2), got ", t3.reuse_mode, "/", t3.miss_kind, "@",
                  t3.diverge_at, " lcp=", t3.lcp_tokens);
    }

    // 2-slot Tekken backend that blocks inside export_snapshot() so turn 2 arrives while slot 0 is busy+exporting.
    class DualExportBackend final : public LmBackend {
    public:
        explicit DualExportBackend(int64_t vocab, int64_t cap = 4096) : vocab_(vocab), cap_(cap) {}

        int n_seqs() const override { return 2; }
        int64_t capacity() const override { return cap_; }
        int64_t max_chunk() const override { return 512; }
        int64_t logits_row() const override { return vocab_; }
        int64_t pos() const override { return pos(0); }
        int64_t pos(int seq) const override { return pos_[seq]; }
        void reset() override { reset(0), reset(1); }
        void reset(int seq) override {
            pos_[seq] = 0;
            for (int s = 0; s < 4; ++s) snaps_[seq][s] = -1;
        }
        void save_snapshot(int slot) override { save_snapshot(0, slot); }
        void save_snapshot(int seq, int slot) override {
            if (slot >= 0 && slot < 4) snaps_[seq][slot] = pos_[seq];
        }
        int64_t snapshot_pos(int slot) const override { return snapshot_pos(0, slot); }
        int64_t snapshot_pos(int seq, int slot) const override { return (slot >= 0 && slot < 4) ? snaps_[seq][slot] : -1; }
        bool can_restore_snapshot(int slot) const override { return can_restore_snapshot(0, slot); }
        bool can_restore_snapshot(int seq, int slot) const override { return snapshot_pos(seq, slot) >= 0; }
        void restore_snapshot(int slot) override { restore_snapshot(0, slot); }
        void restore_snapshot(int seq, int slot) override {
            if (slot >= 0 && slot < 4 && snaps_[seq][slot] >= 0) pos_[seq] = snaps_[seq][slot];
        }
        void set_ablit_enabled(bool) override {}
        void set_next_reply(std::vector<int32_t> tokens) { reply_ = std::move(tokens), reply_idx_ = 0; }

        std::vector<float> forward(const std::vector<int32_t> &ids, bool want_logits) override {
            return forward_seq(0, ids, want_logits);
        }
        LogitRows forward_rows(int seq, const std::vector<int32_t> &ids, int64_t n_logits, bool, int64_t,
                               const LogitMasks *) override {
            return LogitRows::from_full(forward_seq(seq, ids, n_logits > 0), vocab_);
        }
        std::vector<LogitRows> verify_batch(const std::vector<VerifyRun> &runs, bool, int64_t) override {
            std::vector<LogitRows> out;
            out.reserve(runs.size());
            for (const auto &r : runs) out.push_back(LogitRows::from_full(forward_seq(r.seq, r.ids, true), vocab_));
            return out;
        }
        void keep_verify(int, int64_t, int32_t) override {}
        void drop_verify(int) override {}

        void export_snapshot(int, HostBuffer &, int64_t = 0) override {}
        void export_snapshot(int seq, int slot, HostBuffer &out, int64_t = 0) override {
            if (pause_first_export_.exchange(false)) {
                export_entered.set_value();
                release_export.get_future().wait();
            }
            const uint64_t n = snapshot_bytes(seq, slot, 0);
            out.resize(n);
        }
        uint64_t snapshot_bytes(int, int64_t = 0) const override { return 16; }
        uint64_t snapshot_bytes(int, int, int64_t = 0) const override { return 16; }
        void import_state(const HostBuffer &, int64_t, int64_t = 0) override {}
        void import_state(int seq, const HostBuffer &, int64_t n, int64_t = 0) override {
            pos_[seq] = n;
            for (int s = 0; s < 4; ++s) snaps_[seq][s] = -1;
        }
        std::string state_fingerprint() const override { return "dual-fake"; }
        std::string describe() const override { return "dual-fake"; }

        std::atomic<bool> pause_first_export_{true};
        std::promise<void> export_entered;
        std::promise<void> release_export;

    private:
        std::vector<float> forward_seq(int seq, const std::vector<int32_t> &ids, bool want_logits) {
            pos_[seq] += (int64_t)ids.size();
            if (!want_logits) return {};
            std::vector<float> logits((size_t)vocab_, -10.0f);
            const size_t i = reply_idx_.fetch_add(1);
            const int32_t pick = (i < reply_.size()) ? reply_[i] : 0;
            logits[(size_t)pick] = 10.0f;
            return logits;
        }
        int64_t vocab_ = 0, cap_ = 0;
        int64_t pos_[2] = {0, 0};
        int64_t snaps_[2][4] = {{-1, -1, -1, -1}, {-1, -1, -1, -1}};
        std::vector<int32_t> reply_;
        std::atomic<size_t> reply_idx_{0};
    };

    // 8. 2-slot Tekken [THINK][/THINK] tail-strip exporting race: turn 2 arrives while slot 0 is still exporting
    //    its PromptCache state, with turn 1's last 2 tokens replaced. Must stay pinned to slot 0 (vram_turn), never
    //    ping-pong to empty slot 1 (cold).
    {
        // Minimal Tekken tokenizer JSON: added ids 0..10 including [INST], [THINK], [/THINK], </s>, [TOOL_CALLS].
        const std::string tpath = "/tmp/faf_test_tekken_resume_loss.json";
        {
            std::string json = "{\"config\":{\"default_vocab_size\":266,\"default_num_special_tokens\":10},\"special_tokens\":[";
            const char *specials[] = {"<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[THINK]", "[/THINK]",
                                      "[TOOL_CALLS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]"};
            for (size_t i = 0; i < 10; ++i) {
                if (i) json += ',';
                json += "{\"rank\":" + std::to_string(i) + ",\"token_str\":\"" + specials[i] + "\",\"is_control\":true}";
            }
            json += "],\"vocab\":[";
            for (int i = 0; i < 256; ++i) {
                if (i) json += ',';
                json += "{\"rank\":" + std::to_string(i) + ",\"token_bytes\":\"";
                // base64 of 1 byte i
                static constexpr char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
                json += kB64[(i >> 2) & 63];
                json += kB64[(i << 4) & 63];
                json += "==\"}";
            }
            json += "]}";
            std::FILE *f = std::fopen(tpath.c_str(), "wb");
            FAF_CHECK(f != nullptr, "open ", tpath);
            std::fwrite(json.data(), 1, json.size(), f);
            std::fclose(f);
        }
        const Tokenizer ttok(tpath);
        const int32_t inst = ttok.id_of("[INST]");
        const int32_t think_s = ttok.id_of("[THINK]");
        const int32_t think_e = ttok.id_of("[/THINK]");
        const int32_t eos = ttok.id_of("</s>");
        const int32_t tok_a = ttok.byte_token('a'), tok_b = ttok.byte_token('b'), tok_c = ttok.byte_token('c'),
                      tok_d = ttok.byte_token('d'), tok_e = ttok.byte_token('e');

        PromptCache::Options pc_opt;
        pc_opt.disk = false;
        PromptCache pc("", 0, "dual-fake", pc_opt);

        DualExportBackend dbe(ttok.size());
        Engine::Options opt;
        opt.prefix_index = false;
        opt.cache = &pc;
        Engine eng(dbe, ttok, opt);

        dbe.set_next_reply({tok_d, eos});
        // Turn 1 ends with [THINK][/THINK], so cut = P - 2 = 6; slot 0 stays busy+exporting in export_snapshot().
        const std::vector<int32_t> p1 = {inst, tok_a, tok_b, tok_c, tok_d, tok_e, think_s, think_e};
        auto entered_fut = dbe.export_entered.get_future();
        GenerationRequest r1;
        r1.id = 1;
        r1.prompt = p1;
        r1.sampling.temperature = 0.0;
        r1.max_tokens = 2;
        auto s1 = std::make_shared<SyncSink>();
        auto f1 = s1->done.get_future();
        eng.submit(std::move(r1), s1);

        FAF_CHECK(entered_fut.wait_for(std::chrono::seconds(5)) == std::future_status::ready,
                  "turn 1 never entered export_snapshot");

        // Turn 2 strips [THINK][/THINK] and appends reply+tool tokens while slot 0 is still exporting.
        const std::vector<int32_t> p2 = {inst, tok_a, tok_b, tok_c, tok_d, tok_e, tok_d, tok_c};
        GenerationRequest r2;
        r2.id = 2;
        r2.prompt = p2;
        r2.sampling.temperature = 0.0;
        r2.max_tokens = 1;
        auto s2 = std::make_shared<SyncSink>();
        auto f2 = s2->done.get_future();
        eng.submit(std::move(r2), s2);

        // Give dispatch() a moment to run and confirm it parked r2 on slot 0 instead of sending it to empty slot 1.
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        FAF_CHECK(f2.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready,
                  "turn 2 escaped to slot 1 while slot 0 was exporting turn_pos");

        dbe.release_export.set_value();
        const GenerationResult res1 = f1.get();
        const GenerationResult res2 = f2.get();
        FAF_CHECK(res1.finish_reason == "stop", "turn 1 expected stop, got ", res1.finish_reason);
        FAF_CHECK(res2.reuse_mode == "vram_turn" && res2.cached_tokens == 6,
                  "turn 2 expected vram_turn cached=6 on slot 0, got mode=", res2.reuse_mode,
                  " cached=", res2.cached_tokens);
        std::remove(tpath.c_str());
    }

    std::printf("test_resume_loss: OK\n");
    return 0;
}
