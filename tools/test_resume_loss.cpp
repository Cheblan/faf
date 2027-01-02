// Unit tests for lossless reply-token realignment (realign_prompt_tokens) and prefix-reuse diagnostics through Engine.
#include "common/check.hpp"
#include "serve/engine.hpp"
#include "serve/http_server.hpp"
#include "serve/prompt_cache.hpp"
#include "serve/resume_loss.hpp"
#include <httplib.h>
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

    // 9. Minimal RealignPatch extraction, stacked patches, allocation-free common_prefix_with_patches, edit stop.
    {
        // Two disjoint BPE splits/merges separated by matching tokens 'x','y'.
        const std::vector<int32_t> live = {im_start, 's', 'a', 'b', 'c', 'x', 'y', 'c', 'd', 'e', im_end};
        std::vector<int32_t> client = {im_start, 's', 258, 'x', 'y', 259, 'e', 'q'};
        const std::string before = tok.decode(client);
        const RealignResult r = realign_prompt_tokens(client, live, tok, /*min_lcp=*/2);
        FAF_CHECK(r.changed && r.patches.size() == 2 && r.new_lcp == 10,
                  "expected 2 minimal patches and new_lcp=10, got patches=", r.patches.size(), " lcp=", r.new_lcp);
        FAF_CHECK(r.patches[0].live_pos == 2 && r.patches[0].client_ids == (std::vector<int32_t>{258}) &&
                      r.patches[0].live_ids == (std::vector<int32_t>{'a', 'b', 'c'}),
                  "unexpected patch 0");
        FAF_CHECK(r.patches[1].live_pos == 7 && r.patches[1].client_ids == (std::vector<int32_t>{259}) &&
                      r.patches[1].live_ids == (std::vector<int32_t>{'c', 'd'}),
                  "unexpected patch 1");
        FAF_CHECK(tok.decode(client) == before, "minimal patch realign altered bytes");

        // Replay unpatched client prefix with saved patches:
        std::vector<int32_t> replay = {im_start, 's', 258, 'x', 'y', 259, 'e', 'q'};
        FAF_CHECK(common_prefix_with_patches(live, replay, r.patches) == 10,
                  "common_prefix_with_patches expected 10");
        int64_t app_tok = 0, last_end = 0;
        size_t app_cnt = 0;
        FAF_CHECK(apply_realign_patches(replay, r.patches, &app_tok, &app_cnt, &last_end) &&
                      app_cnt == 2 && app_tok == 5 && last_end == 9,
                  "apply_realign_patches mismatch: cnt=", app_cnt, " tok=", app_tok, " end=", last_end);
        FAF_CHECK(replay == (std::vector<int32_t>{im_start, 's', 'a', 'b', 'c', 'x', 'y', 'c', 'd', 'e', 'q'}),
                  "unexpected replayed tokens");

        // Edit in patch 1's region: patch 0 still applies cleanly, patch 1 stops cleanly.
        std::vector<int32_t> edited = {im_start, 's', 258, 'x', 'y', 'z', 'e', 'q'};
        FAF_CHECK(common_prefix_with_patches(live, edited, r.patches) == 7,
                  "common_prefix_with_patches expected stop at 7 on edit");
        FAF_CHECK(apply_realign_patches(edited, r.patches, &app_tok, &app_cnt, &last_end) && app_cnt == 1,
                  "expected only patch 0 to apply after edit in patch 1");
        FAF_CHECK(edited == (std::vector<int32_t>{im_start, 's', 'a', 'b', 'c', 'x', 'y', 'z', 'e', 'q'}),
                  "edited prompt corrupted");

        // Guard token 0: patch with live_pos == 0 is ignored.
        std::vector<RealignPatch> bad = {{0, {im_start}, {'a'}}};
        std::vector<int32_t> p0 = {im_start, 's'};
        FAF_CHECK(!apply_realign_patches(p0, bad) && p0[0] == im_start, "patch at live_pos=0 must be rejected");
    }

    // 10. Footmenkingdom 2-slot regression: realign_patches survive reply_start advance across turns,
    //     keeping slot 1 pinned without bouncing onto slot 0, accumulating a 2nd patch, and pruning on real edit.
    {
        class DualQwenBackend final : public LmBackend {
        public:
            explicit DualQwenBackend(int64_t vocab, int64_t cap = 4096) : vocab_(vocab), cap_(cap) {}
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
                for (const auto &r : runs) out.push_back(LogitRows::from_full(forward_seq(r.seq, r.ids, true), vocab_));
                return out;
            }
            void keep_verify(int, int64_t, int32_t) override {}
            void drop_verify(int) override {}
            void export_snapshot(int, HostBuffer &, int64_t = 0) override {}
            uint64_t snapshot_bytes(int, int64_t = 0) const override { return 0; }
            void import_state(const HostBuffer &, int64_t, int64_t = 0) override {}
            std::string state_fingerprint() const override { return "dualq"; }
            std::string describe() const override { return "dualq"; }
        private:
            std::vector<float> forward_seq(int seq, const std::vector<int32_t> &ids, bool want_logits) {
                pos_[seq] += (int64_t)ids.size();
                if (!want_logits) return {};
                std::vector<float> logits((size_t)vocab_, -10.0f);
                const int32_t pick = (reply_idx_ < reply_.size()) ? reply_[reply_idx_++] : 0;
                logits[(size_t)pick] = 10.0f;
                return logits;
            }
            int64_t vocab_ = 0, cap_ = 0;
            int64_t pos_[2] = {0, 0};
            int64_t snaps_[2][4] = {{-1, -1, -1, -1}, {-1, -1, -1, -1}};
            std::vector<int32_t> reply_;
            size_t reply_idx_ = 0;
        };

        DualQwenBackend dqb(tok.size(), 65536);
        Engine::Options opt;
        opt.prefix_index = false;
        opt.think_end_guard = false;
        opt.text_end_guard = false;
        Engine eng(dqb, tok, opt);

        // Fresh never-used slots report idle_seconds relative to Engine start, not monotonic host epoch 0.
        {
            const auto init_st = eng.stats();
            for (size_t k = 0; k < init_st.slot_stats.size(); ++k) {
                FAF_CHECK(init_st.slot_stats[k].idle_seconds >= 0.0 && init_st.slot_stats[k].idle_seconds < 60.0,
                          "slot ", k, " initial idle_seconds out of range: ", init_st.slot_stats[k].idle_seconds);
            }
        }

        // Slot 0 holds main agent conversation.
        dqb.set_next_reply({im_end});
        const GenerationResult main0 = run_req(eng, {im_start, 'M', 'A', 'I', 'N', im_end, im_start, 'u'}, 1);
        FAF_CHECK(main0.finish_reason == "stop", "main0 failed");

        // Slot 1 Turn 1 emits A = ['a','b','c','d',im_end] (with uncensor_cache_tag to test token 0 safety).
        dqb.set_next_reply({'a', 'b', 'c', 'd', im_end});
        {
            GenerationRequest r;
            r.id = 10;
            r.prompt = {im_start, 'S', 'U', 'B', im_end, im_start, 'u'};
            r.uncensor_cache_tag = true;
            r.sampling.temperature = 0.0;
            r.max_tokens = 5;
            auto s = std::make_shared<SyncSink>();
            auto f = s->done.get_future();
            eng.submit(std::move(r), s);
            const auto t1 = f.get();
            FAF_CHECK(t1.finish_reason == "stop", "sub t1 failed");
        }
        const int64_t slot0_before = eng.stats().slot_live_tokens[0];

        // Turn 2 replays BPE-shifted A' (258 = "abc", 'd') + new user 'u2', emits B = ['c','d','e',im_end].
        dqb.set_next_reply({'c', 'd', 'e', im_end});
        {
            GenerationRequest r;
            r.id = 11;
            r.prompt = {im_start, 'S', 'U', 'B', im_end, im_start, 'u', 258, 'd', im_start, '2'};
            r.uncensor_cache_tag = true;
            r.sampling.temperature = 0.0;
            r.max_tokens = 4;
            auto s = std::make_shared<SyncSink>();
            auto f = s->done.get_future();
            eng.submit(std::move(r), s);
            const auto t2 = f.get();
            FAF_CHECK(t2.reuse_mode == "live" && t2.realigned_tokens == 4 && t2.cached_tokens == 11,
                      "sub t2 expected live realign saved=4 cached=11, got mode=", t2.reuse_mode,
                      " realigned=", t2.realigned_tokens, " cached=", t2.cached_tokens);
        }
        FAF_CHECK(eng.stats().slot_live_tokens[0] == slot0_before, "slot 0 was disturbed on Turn 2!");

        // Turn 3 (exact footmenkingdom bug!): replays unpatched A' (258,'d') AND unpatched B' (259,'e').
        // Must route back to slot 1 via saved patch 0, accumulate patch 1, leave slot 0 untouched, reuse full prefix!
        dqb.set_next_reply({im_end});
        {
            GenerationRequest r;
            r.id = 12;
            r.prompt = {im_start, 'S', 'U', 'B', im_end, im_start, 'u', 258, 'd', im_start, '2', 259, 'e', 'X'};
            r.uncensor_cache_tag = true;
            r.sampling.temperature = 0.0;
            r.max_tokens = 1;
            auto s = std::make_shared<SyncSink>();
            auto f = s->done.get_future();
            eng.submit(std::move(r), s);
            const auto t3 = f.get();
            FAF_CHECK(t3.reuse_mode == "live" && t3.cached_tokens == 16 && t3.realigned_tokens == 6,
                      "sub t3 expected live hit cached=16 realigned=6 on slot 1, got mode=", t3.reuse_mode,
                      " cached=", t3.cached_tokens, " realigned=", t3.realigned_tokens);
        }
        FAF_CHECK(eng.stats().slot_live_tokens[0] == slot0_before, "slot 0 was disturbed on Turn 3!");

        // Turn 4: real text edit in A' ('z' instead of 258) -> cleanly misses without corrupting tokens.
        dqb.set_next_reply({im_end});
        {
            GenerationRequest r;
            r.id = 13;
            r.prompt = {im_start, 'S', 'U', 'B', im_end, im_start, 'u', 'z', 'd', im_start, '2', 259, 'e', 'Y'};
            r.uncensor_cache_tag = true;
            r.sampling.temperature = 0.0;
            r.max_tokens = 1;
            auto s = std::make_shared<SyncSink>();
            auto f = s->done.get_future();
            eng.submit(std::move(r), s);
            const auto t4 = f.get();
            // No session_key + real edit at token 7 breaks cont, so slot 0 (coldest LRU) is picked cleanly.
            // (Patch-edit pruning at token 7 is already verified directly in test 9 and with session_key in test 13.)
            FAF_CHECK(t4.reuse_mode == "cold" && t4.realigned_tokens == 0,
                      "sub t4 expected cold with 0 realigned tokens after real edit, got mode=", t4.reuse_mode,
                      " realigned=", t4.realigned_tokens);
        }

        // 11. reset_idle_slot: NotFound, Ok (clears live_tokens & session_key).
        FAF_CHECK(eng.reset_idle_slot(-1) == Engine::SlotResetStatus::NotFound, "reset(-1) expected NotFound");
        FAF_CHECK(eng.reset_idle_slot(2) == Engine::SlotResetStatus::NotFound, "reset(2) expected NotFound");
        FAF_CHECK(eng.reset_idle_slot(1) == Engine::SlotResetStatus::Ok, "reset(1) expected Ok");
        FAF_CHECK(eng.stats().slot_live_tokens[1] == 0 && !eng.stats().slot_stats[1].has_session,
                  "slot 1 must be empty after reset_idle_slot");
    }

    // 12. Session header & JSON body extraction (priority, case-insensitivity, trimming, >256B, empty, non-zero).
    {
        httplib::Request req;
        FAF_CHECK(extract_session_key(req) == 0, "empty headers must yield 0");
        req.headers.emplace("conversation_id", "conv-u");
        FAF_CHECK(extract_session_key(req) == hash_session_id("conv-u"), "conversation_id mismatch");
        req.headers.emplace("thread-id", "thr-1");
        FAF_CHECK(extract_session_key(req) == hash_session_id("thr-1"), "thread-id must beat conversation_id");
        req.headers.emplace("session_id", "sess-u");
        FAF_CHECK(extract_session_key(req) == hash_session_id("sess-u"), "session_id must beat thread-id");
        req.headers.emplace("session-id", "  abc  ");
        const uint64_t k_s = extract_session_key(req);
        FAF_CHECK(k_s != 0 && k_s == hash_session_id("abc"), "Session-Id trim/hash mismatch");
        req.headers.emplace("x-task-id", "task-1");
        FAF_CHECK(extract_session_key(req) == hash_session_id("task-1"), "X-Task-Id must beat Session-Id");
        req.headers.emplace("x-conversation-id", "xconv-1");
        FAF_CHECK(extract_session_key(req) == hash_session_id("xconv-1"), "X-Conversation-Id must beat X-Task-Id");
        req.headers.emplace("helicone-session-id", "heli-1");
        FAF_CHECK(extract_session_key(req) == hash_session_id("heli-1"), "Helicone-Session-Id must beat X-Conversation-Id");
        req.headers.emplace("x-litellm-session-id", "lite-1");
        FAF_CHECK(extract_session_key(req) == hash_session_id("lite-1"), "X-Litellm-Session-Id must beat Helicone");
        req.headers.emplace("x-ons-session-id", "ons-1");
        FAF_CHECK(extract_session_key(req) == hash_session_id("ons-1"), "X-Ons-Session-Id must beat X-Litellm-Session-Id");
        req.headers.emplace("x-session-affinity", "aff-1");
        FAF_CHECK(extract_session_key(req) == hash_session_id("aff-1"), "X-Session-Affinity must beat X-Ons-Session-Id");
        req.headers.emplace("x-opencode-session", "ses_oc1");
        FAF_CHECK(extract_session_key(req) == hash_session_id("ses_oc1"), "X-Opencode-Session must beat X-Session-Affinity");
        req.headers.emplace("x-claude-code-session-id", "cc-1");
        FAF_CHECK(extract_session_key(req) == hash_session_id("cc-1"), "X-Claude-Code-Session-Id must beat X-Opencode-Session");
        req.headers.emplace("X-SESSION-ID", "primary-1");
        FAF_CHECK(extract_session_key(req) == hash_session_id("primary-1"), "X-Session-Id must beat X-Claude-Code-Session-Id");

        // JSON body fallbacks when no header matches:
        httplib::Request empty_req;
        const json::Value b_meta = json::Value::parse(R"({"metadata":{"session_id":"m-1"}})");
        FAF_CHECK(extract_session_key(empty_req, &b_meta) == hash_session_id("m-1"), "metadata.session_id mismatch");
        const json::Value b_lite = json::Value::parse(R"({"litellm_session_id":"l-1","metadata":{"session_id":"m-1"}})");
        FAF_CHECK(extract_session_key(empty_req, &b_lite) == hash_session_id("l-1"), "litellm_session_id must beat metadata");
        const json::Value b_sid = json::Value::parse(R"({"session_id":"s-1","litellm_session_id":"l-1"})");
        FAF_CHECK(extract_session_key(empty_req, &b_sid) == hash_session_id("s-1"), "session_id must beat litellm_session_id");
        const json::Value b_pck = json::Value::parse(R"({"prompt_cache_key":"pck-1","session_id":"s-1"})");
        FAF_CHECK(extract_session_key(empty_req, &b_pck) == hash_session_id("pck-1"), "prompt_cache_key must beat session_id");
        // Header always wins over JSON body:
        FAF_CHECK(extract_session_key(req, &b_pck) == hash_session_id("primary-1"), "header must beat body prompt_cache_key");

        FAF_CHECK(hash_session_id("") == 0 && hash_session_id("   ") == 0, "blank must yield 0");
        FAF_CHECK(hash_session_id(std::string(257, 'x')) == 0, ">256B must yield 0");
        FAF_CHECK(hash_session_id(std::string(256, 'x')) != 0, "256B must be accepted");
    }

    // 13. Session affinity (sess), soft fallback (does NOT steal shared system+tools!), parallel same session_key.
    {
        class DualAffBackend final : public LmBackend {
        public:
            explicit DualAffBackend(int64_t vocab, int64_t cap = 65536) : vocab_(vocab), cap_(cap) {}
            int n_seqs() const override { return 2; }
            int64_t capacity() const override { return cap_; }
            int64_t max_chunk() const override { return 8192; }
            int64_t logits_row() const override { return vocab_; }
            int64_t pos() const override { return pos(0); }
            int64_t pos(int seq) const override { return pos_[seq]; }
            void reset() override { reset(0), reset(1); }
            void reset(int seq) override { pos_[seq] = 0; }
            void save_snapshot(int) override {}
            int64_t snapshot_pos(int) const override { return -1; }
            bool can_restore_snapshot(int) const override { return false; }
            void restore_snapshot(int) override {}
            void set_ablit_enabled(bool) override {}
            std::vector<float> forward(const std::vector<int32_t> &ids, bool want_logits) override {
                return forward_seq(0, ids, want_logits);
            }
            LogitRows forward_rows(int seq, const std::vector<int32_t> &ids, int64_t n_logits, bool, int64_t,
                                   const LogitMasks *) override {
                return LogitRows::from_full(forward_seq(seq, ids, n_logits > 0), vocab_);
            }
            std::vector<LogitRows> verify_batch(const std::vector<VerifyRun> &runs, bool, int64_t) override {
                std::vector<LogitRows> out;
                for (const auto &r : runs) out.push_back(LogitRows::from_full(forward_seq(r.seq, r.ids, true), vocab_));
                return out;
            }
            void keep_verify(int, int64_t, int32_t) override {}
            void drop_verify(int) override {}
            void export_snapshot(int, HostBuffer &, int64_t = 0) override {}
            uint64_t snapshot_bytes(int, int64_t = 0) const override { return 0; }
            void import_state(const HostBuffer &, int64_t, int64_t = 0) override {}
            std::string state_fingerprint() const override { return "daff"; }
            std::string describe() const override { return "daff"; }
            std::atomic<bool> hold_first{false};
            std::promise<void> first_in;
            std::promise<void> release_first;
        private:
            std::vector<float> forward_seq(int seq, const std::vector<int32_t> &ids, bool want_logits) {
                pos_[seq] += (int64_t)ids.size();
                if (hold_first.exchange(false)) {
                    first_in.set_value();
                    release_first.get_future().wait();
                }
                if (!want_logits) return {};
                std::vector<float> logits((size_t)vocab_, -10.0f);
                logits[(size_t)im_end_id] = 10.0f;
                return logits;
            }
            int64_t vocab_ = 0, cap_ = 0;
            int64_t pos_[2] = {0, 0};
        public:
            int32_t im_end_id = 0;
        };

        DualAffBackend dab(tok.size(), 65536);
        dab.im_end_id = im_end;
        Engine::Options opt;
        opt.prefix_index = false;
        opt.think_end_guard = false;
        opt.text_end_guard = false;
        Engine eng(dab, tok, opt);

        // Build a 17,000-token prompt: [im_start, sys(2000), im_start, body(15000), im_start, 'u'].
        std::vector<int32_t> sys_pfx(2001, 's');
        sys_pfx[0] = im_start;
        std::vector<int32_t> p_live = sys_pfx;
        p_live.push_back(im_start);
        p_live.insert(p_live.end(), 15000, 'b');
        p_live.push_back(im_start);
        p_live.push_back('u');

        auto wait_idle = [&]() {
            for (int i = 0; i < 500 && eng.stats().busy != 0; ++i)
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
        };
        const uint64_t sid_a = hash_session_id("sess-alpha");
        // Seed slot 0 with session A.
        {
            GenerationRequest r;
            r.id = 20;
            r.prompt = p_live;
            r.session_key = sid_a;
            r.sampling.temperature = 0.0;
            r.max_tokens = 1;
            auto s = std::make_shared<SyncSink>();
            auto f = s->done.get_future();
            eng.submit(std::move(r), s);
            (void)f.get();
            wait_idle();
        }
        FAF_CHECK(eng.stats().slot_stats[0].has_session && eng.stats().slot_live_tokens[1] == 0,
                  "expected session A in slot 0 and slot 1 empty");

        // New conversation with ONLY shared system+tools (no session_key): must go to EMPTY slot 1, NOT steal slot 0!
        std::vector<int32_t> p_new = sys_pfx;
        p_new.push_back(im_start);
        p_new.insert(p_new.end(), 100, 'n');
        {
            GenerationRequest r;
            r.id = 21;
            r.prompt = p_new;
            r.sampling.temperature = 0.0;
            r.max_tokens = 1;
            auto s = std::make_shared<SyncSink>();
            auto f = s->done.get_future();
            eng.submit(std::move(r), s);
            (void)f.get();
            wait_idle();
        }
        FAF_CHECK(eng.stats().slot_live_tokens[1] == (int64_t)p_new.size() &&
                      eng.stats().slot_live_tokens[0] == (int64_t)p_live.size(),
                  "shared system+tools must not steal live slot 0");

        // Mutation deep in history WITH session_key=sid_a: must route back to slot 0 (sess), leaving slot 1 untouched!
        std::vector<int32_t> p_mut = p_live;
        p_mut[3000] = 'M';
        {
            GenerationRequest r;
            r.id = 22;
            r.prompt = p_mut;
            r.session_key = sid_a;
            r.sampling.temperature = 0.0;
            r.max_tokens = 1;
            auto s = std::make_shared<SyncSink>();
            auto f = s->done.get_future();
            eng.submit(std::move(r), s);
            (void)f.get();
            wait_idle();
        }
        FAF_CHECK(eng.stats().slot_live_tokens[0] == (int64_t)p_mut.size() &&
                      eng.stats().slot_live_tokens[1] == (int64_t)p_new.size(),
                  "session affinity must keep mutated request on slot 0");

        // Soft fallback (no session_key): mutating 1 token past system+1024 with c > n/2 keeps slot 0!
        std::vector<int32_t> p_soft = p_mut;
        p_soft[12000] = 'Q';
        {
            GenerationRequest r;
            r.id = 23;
            r.prompt = p_soft;
            r.sampling.temperature = 0.0;
            r.max_tokens = 1;
            auto s = std::make_shared<SyncSink>();
            auto f = s->done.get_future();
            eng.submit(std::move(r), s);
            (void)f.get();
            wait_idle();
        }
        FAF_CHECK(eng.stats().slot_live_tokens[0] == (int64_t)p_soft.size() &&
                      eng.stats().slot_live_tokens[1] == (int64_t)p_new.size(),
                  "soft fallback must keep request on slot 0 when c > system_pos+1024 && c > n/2");

        // Parallel subagents sharing X-Session-Id must NOT deadlock: while slot 0 is held, 2nd runs on slot 1!
        dab.hold_first.store(true);
        auto fin = dab.first_in.get_future();
        GenerationRequest par1;
        par1.id = 24;
        par1.prompt = {im_start, 'P', '1'};
        par1.session_key = sid_a;
        par1.sampling.temperature = 0.0;
        par1.max_tokens = 1;
        auto sp1 = std::make_shared<SyncSink>();
        auto fp1 = sp1->done.get_future();
        eng.submit(std::move(par1), sp1);
        FAF_CHECK(fin.wait_for(std::chrono::seconds(5)) == std::future_status::ready, "par1 never entered forward");

        // While slot 0 is busy with par1, reset_idle_slot(0) must return Busy!
        FAF_CHECK(eng.reset_idle_slot(0) == Engine::SlotResetStatus::Busy, "busy slot reset must return Busy");

        GenerationRequest par2;
        par2.id = 25;
        par2.prompt = {im_start, 'P', '2'};
        par2.session_key = sid_a;
        par2.sampling.temperature = 0.0;
        par2.max_tokens = 1;
        auto sp2 = std::make_shared<SyncSink>();
        auto fp2 = sp2->done.get_future();
        eng.submit(std::move(par2), sp2);
        // par2 is dispatched immediately to slot 1 (NOT parked waiting on slot 0's session_key!).
        // Wait briefly for dispatcher; note SeqBackend serializes fake forward_rows on GpuArbiter so par2 finishes
        // once par1 releases the fake GPU lock.
        bool par2_on_slot1 = false;
        for (int i = 0; i < 200; ++i) {
            const auto st = eng.stats();
            if (st.slot_request[0] == 24 && st.slot_request[1] == 25) {
                par2_on_slot1 = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        FAF_CHECK(par2_on_slot1, "par2 was blocked behind busy slot 0 with same session_key instead of slot 1!");
        dab.release_first.set_value();
        FAF_CHECK(fp1.wait_for(std::chrono::seconds(5)) == std::future_status::ready &&
                      fp2.wait_for(std::chrono::seconds(5)) == std::future_status::ready,
                  "par1/par2 failed to finish after releasing lock");
        (void)fp1.get();
        (void)fp2.get();
    }

    // 10. Opt-in save_slots_on_shutdown exports live slot KV state into PromptCache on clean Engine destruction.
    {
        class SaveBackend final : public LmBackend {
        public:
            explicit SaveBackend(int64_t vocab, int64_t cap = 4096) : vocab_(vocab), cap_(cap) {}
            int64_t capacity() const override { return cap_; }
            int64_t max_chunk() const override { return 512; }
            int64_t logits_row() const override { return vocab_; }
            int64_t pos() const override { return pos_; }
            void reset() override {
                pos_ = 0;
                snaps_[0] = snaps_[1] = snaps_[2] = snaps_[3] = -1;
            }
            void save_snapshot(int slot) override {
                if (slot >= 0 && slot < 4) snaps_[slot] = pos_;
            }
            int64_t snapshot_pos(int slot) const override { return (slot >= 0 && slot < 4) ? snaps_[slot] : -1; }
            bool can_restore_snapshot(int slot) const override { return snapshot_pos(slot) >= 0; }
            void restore_snapshot(int slot) override {
                if (slot >= 0 && slot < 4 && snaps_[slot] >= 0) pos_ = snaps_[slot];
            }
            void set_ablit_enabled(bool) override {}
            void set_next_reply(std::vector<int32_t> tokens) { reply_ = std::move(tokens), reply_idx_ = 0; }
            std::vector<float> forward(const std::vector<int32_t> &ids, bool want_logits) override {
                pos_ += (int64_t)ids.size();
                if (!want_logits) return {};
                std::vector<float> logits((size_t)vocab_, -10.0f);
                const int32_t pick = (reply_idx_ < reply_.size()) ? reply_[reply_idx_++] : 0;
                logits[(size_t)pick] = 10.0f;
                return logits;
            }
            void export_snapshot(int, HostBuffer &out, int64_t = 0) override {
                out.resize(16);
                std::fill_n(out.data(), 16, uint8_t{0x5a});
            }
            uint64_t snapshot_bytes(int, int64_t = 0) const override { return 16; }
            void import_state(const HostBuffer &, int64_t, int64_t = 0) override {}
            std::string state_fingerprint() const override { return "savefake"; }
            std::string describe() const override { return "savefake"; }
        private:
            int64_t vocab_ = 0, cap_ = 0, pos_ = 0;
            int64_t snaps_[4] = {-1, -1, -1, -1};
            std::vector<int32_t> reply_;
            size_t reply_idx_ = 0;
        };

        auto make_cache = [&](const std::string &dir) {
            PromptCache::Options co;
            co.disk = true;
            co.ram_margin = 0;
            co.disk_free_margin = 0;
            co.mem_available = [] { return 64ull << 30; };
            co.disk_free = [] { return 64ull << 30; };
            return std::make_unique<PromptCache>(dir, 64ull << 20, "savefake", co);
        };

        const auto run_case = [&](bool save_on_shutdown, bool one_shot, const std::string &tag) -> bool {
            const test_support::TempDir dir("test_resume_loss_shutdown", tag);
            auto cache = make_cache(dir.path);
            SaveBackend sb(tok.size());
            sb.set_next_reply({'x', 'y', im_end});
            std::vector<int32_t> live_tokens;
            {
                Engine::Options opt;
                opt.cache = cache.get();
                opt.prefix_index = false;
                opt.think_end_guard = false;
                opt.text_end_guard = false;
                opt.save_slots_on_shutdown = save_on_shutdown;
                Engine eng(sb, tok, opt);

                GenerationRequest r;
                r.id = 42;
                r.prompt = {im_start, 'S', 'D', im_end, im_start, 'u'};
                r.one_shot = one_shot;
                r.sampling.temperature = 0.0;
                r.max_tokens = 3;
                r.capture_tokens = true;
                auto s = std::make_shared<SyncSink>();
                auto f = s->done.get_future();
                eng.submit(std::move(r), s);
                const auto res = f.get();
                live_tokens = res.tokens;
                FAF_CHECK(live_tokens.size() == 8, "expected 8 live tokens, got ", live_tokens.size());
            }  // Engine destructor runs shutdown save here before cache goes out of scope.
            return cache->contains(live_tokens.data(), (int64_t)live_tokens.size());
        };

        FAF_CHECK(run_case(true, false, "on"), "save_slots_on_shutdown=true must save live slot state");
        FAF_CHECK(!run_case(false, false, "off"), "save_slots_on_shutdown=false must not save live slot state");
        FAF_CHECK(!run_case(true, true, "oneshot"), "one_shot slot must not be persisted on shutdown");
    }

    std::printf("test_resume_loss: OK\n");
    return 0;
}
