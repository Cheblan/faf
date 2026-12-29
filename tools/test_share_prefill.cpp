// share-running-prefill (Engine::await_prefill): of several requests with the same start one computes it, the others
// wait for its state. The stand-in model's state is a hash of its tokens and of where its forwards ended, and its
// answer spells that state out: a wrong state, or one cut differently than a lone request's, gives another answer.
#include "common/check.hpp"
#include "common/log.hpp"
#include "serve/engine.hpp"
#include "serve/prompt_cache.hpp"
#include "serve/tokenizer.hpp"
#include "tools/test_support.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

using namespace faf;
using namespace std::chrono_literals;

namespace {

using Tokens = std::vector<int32_t>;

constexpr int64_t kChunk = 8192, kSys = 12000, kUser = 600, kAnswer = 6;
constexpr auto kDeadlock = 120s;

void sleep_ms(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

class HashModel : public test_support::StubLmBackend {
public:
    struct State {
        int64_t pos = 0;
        uint64_t hash = 1;
    };

    HashModel(int n_seqs, int64_t vocab) : seqs_((size_t)n_seqs), vocab_(vocab) {}

    using StubLmBackend::pos, StubLmBackend::save_snapshot, StubLmBackend::snapshot_pos, StubLmBackend::export_snapshot,
        StubLmBackend::can_restore_snapshot, StubLmBackend::restore_snapshot, StubLmBackend::snapshot_bytes,
        StubLmBackend::import_state;

    int n_seqs() const override { return (int)seqs_.size(); }
    int64_t capacity() const override { return 32768; }
    int64_t max_chunk() const override { return kChunk; }
    int64_t logits_row() const override { return vocab_; }
    int64_t pos(int seq) const override { return at(seq).live.pos; }
    void reset() override {
        std::lock_guard<std::mutex> lock(mu_);
        for (Seq &s : seqs_) s = {};
        published_.clear();
        failed_ = false;
    }
    void reset(int seq) override {
        std::lock_guard<std::mutex> lock(mu_);
        seqs_[(size_t)seq] = {};
    }
    bool failed() const override { return failed_; }

    LogitRows forward_rows(int seq, const Tokens &ids, int64_t n_logits, bool, int64_t, const LogitMasks *) override {
        const int64_t from = at(seq).live.pos;
        {
            std::unique_lock<std::mutex> lock(gate_mu_);
            if (from == hold_at) {
                hold_at = -1, held_ = true;
                gate_cv_.notify_all();
                FAF_CHECK(gate_cv_.wait_for(lock, kDeadlock, [&] { return !held_; }), "the test never let go");
            }
            if (from == fail_at) {
                fail_at = -1, failed_ = fail_all;
                throw Error("the stand-in model failed as told");
            }
            if (jitter_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(rng_() % jitter_us));
        }
        LogitRows row = step(seq, ids);
        return n_logits > 0 ? std::move(row) : LogitRows{};
    }
    std::vector<LogitRows> verify_batch(const std::vector<VerifyRun> &runs, bool, int64_t) override {
        std::vector<LogitRows> out;
        for (const VerifyRun &run : runs) {
            FAF_CHECK(run.ids.size() == 1, "a verify of ", run.ids.size(), " tokens: this model drafts nothing");
            out.push_back(step(run.seq, run.ids));
        }
        return out;
    }
    void keep_verify(int, int64_t, int32_t) override {}

    void save_snapshot(int seq, int slot) override {
        std::lock_guard<std::mutex> lock(mu_);
        seqs_[(size_t)seq].snaps[slot] = seqs_[(size_t)seq].live;
    }
    int64_t snapshot_pos(int seq, int slot) const override {
        std::lock_guard<std::mutex> lock(mu_);
        const auto &snaps = seqs_[(size_t)seq].snaps;
        return snaps.count(slot) ? snaps.at(slot).pos : -1;
    }
    bool can_restore_snapshot(int seq, int slot) const override { return snapshot_pos(seq, slot) >= 0; }
    void restore_snapshot(int seq, int slot) override {
        std::lock_guard<std::mutex> lock(mu_);
        Seq &s = seqs_[(size_t)seq];
        s.live = s.snaps.at(slot);
        std::erase_if(s.snaps, [&](const auto &e) { return e.second.pos > s.live.pos; });  // of what is dropped now
    }
    void export_snapshot(int seq, int slot, HostBuffer &out, int64_t) override {
        out = HostBuffer(sizeof(uint64_t));
        std::memcpy(out.data(), &at(seq).snaps.at(slot).hash, sizeof(uint64_t));
    }
    uint64_t snapshot_bytes(int, int, int64_t) const override { return sizeof(uint64_t); }
    void import_state(int seq, const HostBuffer &in, int64_t n, int64_t) override {
        std::lock_guard<std::mutex> lock(mu_);
        seqs_[(size_t)seq] = {};  // as in the real sessions: no older snapshot belongs to the new state
        seqs_[(size_t)seq].live.pos = n;
        std::memcpy(&seqs_[(size_t)seq].live.hash, in.data(), sizeof(uint64_t));
    }

    bool publish_shared_prefix(int seq, const Tokens &tokens, int64_t pos) override {
        std::lock_guard<std::mutex> lock(mu_);
        const State &s = seqs_[(size_t)seq].live;
        FAF_CHECK(s.pos == pos, "published at ", pos, ", the state is at ", s.pos);
        if (!lose_published) published_[Tokens(tokens.begin(), tokens.begin() + pos)] = s;
        return true;
    }
    int64_t probe_shared_prefix(const Tokens &tokens, int64_t max) const override {
        std::lock_guard<std::mutex> lock(mu_);
        ++probes;
        int64_t best = 0;
        for (const auto &[key, s] : published_)
            if (s.pos <= max && s.pos > best && std::equal(key.begin(), key.end(), tokens.begin())) best = s.pos;
        return best;
    }
    bool restore_shared_prefix(int seq, const Tokens &tokens, int64_t pages) override {
        std::lock_guard<std::mutex> lock(mu_);
        const auto it = published_.find(Tokens(tokens.begin(), tokens.begin() + pages * 256));
        if (it == published_.end()) return false;
        seqs_[(size_t)seq] = {};
        seqs_[(size_t)seq].live = it->second;
        return true;
    }

    // The next prefill chunk that starts at `pos` stops inside the model, with the GPU turn, until let_go().
    void hold(int64_t pos) {
        std::lock_guard<std::mutex> lock(gate_mu_);
        hold_at = pos;
    }
    void wait_held() {
        std::unique_lock<std::mutex> lock(gate_mu_);
        FAF_CHECK(gate_cv_.wait_for(lock, kDeadlock, [&] { return held_; }), "the held chunk never came");
    }
    void let_go() {
        std::lock_guard<std::mutex> lock(gate_mu_);
        held_ = false;
        gate_cv_.notify_all();
    }

    // Set before the requests they concern. fail_at: the next prefill chunk that starts there throws.
    int64_t fail_at = -1;
    bool fail_all = false;        // ... and takes the state of all slots with it
    bool lose_published = false;  // the page pool evicts what it gets at once
    bool take_back = false;       // ... or when a slot goes on from it: Mistral 5 with MTP writes the last row again
    bool hash_borders = true;      // false: the state is a hash of the tokens alone
    unsigned jitter_us = 0;
    mutable std::atomic<int64_t> probes{0};

private:
    struct Seq {
        State live;
        std::map<int, State> snaps;
    };
    LogitRows step(int seq, const Tokens &ids) {
        std::lock_guard<std::mutex> lock(mu_);
        State &s = seqs_[(size_t)seq].live;
        if (take_back)
            std::erase_if(published_, [&](const auto &e) { return e.second.pos == s.pos && e.second.hash == s.hash; });
        for (int32_t id : ids) s.hash = (s.hash ^ (uint64_t)id) * 0x100000001b3ull;
        if (hash_borders) s.hash = (s.hash ^ ids.size()) * 0x9e3779b97f4a7c15ull, s.hash ^= s.hash >> 29;
        s.pos += (int64_t)ids.size();
        std::vector<float> row((size_t)vocab_, -10.0f);
        row['a' + s.hash % 26] = 10.0f;
        return LogitRows::from_full(std::move(row), vocab_);
    }
    Seq at(int seq) const {
        std::lock_guard<std::mutex> lock(mu_);
        return seqs_[(size_t)seq];
    }

    mutable std::mutex mu_;
    std::vector<Seq> seqs_;
    std::map<Tokens, State> published_;
    int64_t vocab_;
    std::atomic<bool> failed_{false};
    std::mutex gate_mu_;
    std::condition_variable gate_cv_;
    int64_t hold_at = -1;
    bool held_ = false;
    std::mt19937 rng_{1};
};

struct Request : GenerationSink {
    std::mutex mu;
    std::condition_variable cv;
    GenerationResult res;
    bool done = false;
    bool stuck = false;  // on_prefill doesn't return until this is false: a request whose thread stands still
    std::atomic<bool> cancel{false};

    void on_start() override {}
    void on_events(std::vector<OutputEvent> &) override {}
    void on_prefill(const PrefillProgress &) override {
        std::unique_lock<std::mutex> lock(mu);
        FAF_CHECK(cv.wait_for(lock, kDeadlock, [&] { return !stuck; }), "the test never let go of on_prefill");
    }
    void on_done(const GenerationResult &r) override {
        std::lock_guard<std::mutex> lock(mu);
        res = r, done = true;
        cv.notify_all();
    }
    bool cancelled() override { return cancel; }

    const GenerationResult &wait() {
        std::unique_lock<std::mutex> lock(mu);
        FAF_CHECK(cv.wait_for(lock, kDeadlock, [&] { return done; }), "a request never finished: deadlock");
        return res;
    }
    void unstick() {
        std::lock_guard<std::mutex> lock(mu);
        stuck = false;
        cv.notify_all();
    }
};
using RequestPtr = std::shared_ptr<Request>;

const Tokenizer *g_tok = nullptr;

struct Setup {
    bool share = true;         // the option
    bool cache = true;         // the prompt cache (RAM only)
    bool keep = true;          // false: the page pool and the prompt cache lose a state as soon as it is saved
    bool take_back = false;    // HashModel::take_back
    int64_t shared_chunk = 0;  // 0: chunks end where a lone request's do, whoever decodes meanwhile
};

struct Server {
    HashModel model;
    PromptCache cache;
    std::unique_ptr<Engine> engine;

    explicit Server(int slots, Setup with = {})
        : model(slots, g_tok->size()), cache("", 256ull << 20, "hash-model", [&] {
              PromptCache::Options o;
              o.disk = false, o.prefault = false, o.ram_margin = with.keep ? 0 : 1ull << 60;
              return o;
          }()) {
        model.lose_published = !with.keep, model.take_back = with.take_back;
        Engine::Options o;
        o.cache = with.cache ? &cache : nullptr;
        o.shared_chunk = with.shared_chunk;
        o.share_running_prefill = with.share;
        engine = std::make_unique<Engine>(model, *g_tok, o);
    }
    RequestPtr send(const Tokens &prompt, RequestPtr r = std::make_shared<Request>()) {
        GenerationRequest req;
        req.prompt = prompt;
        req.max_tokens = kAnswer;
        req.sampling.temperature = 0;
        req.capture_tokens = true;
        engine->submit(std::move(req), r);
        return r;
    }
    int64_t waits() const { return engine->stats().prefill_waits; }
    int64_t computed() const { return engine->stats().prefill_tokens; }
    void wait_for_waits(int64_t n) {
        for (int k = 0; waits() < n; ++k, sleep_ms(1))
            FAF_CHECK(k < 60000, "only ", waits(), " of ", n, " requests wait");
    }
};

// A chat prompt: system prompt number `sys` (n_sys tokens), one user message number `user`, the reply's start.
Tokens chat(int sys, int user, int64_t n_sys = kSys, int64_t n_user = kUser) {
    const int32_t im_start = g_tok->id_of("<|im_start|>");
    Tokens t;
    for (int64_t k = 0; k < n_sys; ++k) t.push_back(k == 0 ? im_start : (int32_t)('A' + (k * 7 + k / 26 + sys) % 26));
    for (int64_t k = 0; k < n_user; ++k) t.push_back(k == 0 ? im_start : (int32_t)('A' + (k * 5 + user) % 26));
    t.push_back(im_start);
    for (int64_t k = 0; k < 3; ++k) t.push_back('x');
    return t;
}

// What a request computes that has the server to itself. (Without a prompt cache no chunk ends at the system prompt.)
const Tokens &lone_answer(const Tokens &prompt, bool cache, bool borders) {
    static std::map<std::tuple<bool, bool, Tokens>, Tokens> known;
    auto it = known.find({cache, borders, prompt});
    if (it == known.end()) {
        Server s(1, {.share = false, .cache = cache});
        s.model.hash_borders = borders;
        it = known.emplace(std::tuple(cache, borders, prompt), s.send(prompt)->wait().tokens).first;
        FAF_CHECK((int64_t)it->second.size() >= (int64_t)prompt.size() + kAnswer - 1, "the lone request gave ",
                    it->second.size(), " tokens for a prompt of ", prompt.size());
    }
    return it->second;
}

void check_answer(const RequestPtr &r, const Tokens &prompt, int64_t cached, const char *who, bool cache = true,
                  bool borders = true) {
    const GenerationResult &res = r->wait();
    FAF_CHECK(res.finish_reason == "length", who, ": finished with '", res.finish_reason, "' ", res.error);
    FAF_CHECK(res.tokens == lone_answer(prompt, cache, borders), who, ": another answer than the same request alone");
    FAF_CHECK(cached < 0 || res.cached_tokens == cached, who, ": ", res.cached_tokens, " cached tokens, not ", cached);
}
void check_eq(int64_t got, int64_t want, const char *what) {
    FAF_CHECK(got == want, what, ": ", got, ", expected ", want);
}

const int64_t kTail = kUser + 4;  // what a request computes after the system prompt

void three_follow(Setup with) {
    const Tokens p[] = {chat(0, 0), chat(0, 1), chat(0, 2), chat(0, 3)};
    Server s(4, with);
    s.model.hold(0);
    const auto a = s.send(p[0]);
    s.model.wait_held();
    const RequestPtr f[] = {s.send(p[1]), s.send(p[2]), s.send(p[3])};
    s.wait_for_waits(3);
    s.model.let_go();
    check_answer(a, p[0], 0, "the first");
    for (int k = 0; k < 3; ++k) check_answer(f[k], p[k + 1], kSys, "a follower");
    check_eq(s.computed(), kSys + 4 * kTail, "tokens computed");
}
void three_follow_one() { three_follow({}); }

void four_at_once(Setup with) {  // nobody is held: whoever comes first computes, whatever the threads do
    Server s(4, with);
    RequestPtr r[4];
    for (int k = 0; k < 4; ++k) r[k] = s.send(chat(0, k));
    for (int k = 0; k < 4; ++k) check_answer(r[k], chat(0, k), -1, "one of four");
    check_eq(s.computed(), kSys + 4 * kTail, "tokens computed");
}
void all_at_once() { four_at_once({}); }

void first_cancelled(Setup with) {
    Server s(3, with);
    s.model.hold(0);
    const auto a = s.send(chat(0, 0));
    s.model.wait_held();
    const auto b = s.send(chat(0, 1)), c = s.send(chat(0, 2));
    s.wait_for_waits(2);
    a->cancel = true;
    s.model.let_go();
    FAF_CHECK(a->wait().finish_reason == "cancelled", "the cancelled request: ", a->res.finish_reason);
    check_answer(b, chat(0, 1), -1, "a follower");
    check_answer(c, chat(0, 2), -1, "the other follower");
    check_eq(s.computed(), kSys + 2 * kTail, "tokens computed");  // one follower goes on from the first chunk's end
}
void leader_cancelled() { first_cancelled({}); }

void leader_fails(bool all_states) {
    Server s(3);
    s.model.hold(0);
    s.model.fail_at = 0, s.model.fail_all = all_states;
    const auto a = s.send(chat(0, 0));
    s.model.wait_held();
    const auto b = s.send(chat(0, 1)), c = s.send(chat(0, 2));
    s.wait_for_waits(2);
    s.model.let_go();
    FAF_CHECK(a->wait().finish_reason == "error", "the failed request: ", a->res.finish_reason);
    check_answer(b, chat(0, 1), -1, "a follower");
    check_answer(c, chat(0, 2), -1, "the other follower");
    check_eq(s.computed(), kSys + 2 * kTail, "tokens computed");
}
void leader_fails_alone() { leader_fails(false); }
void leader_fails_with_all_states() { leader_fails(true); }

void one_follows(Setup with, int64_t cached) {
    Server s(2, with);
    s.model.hold(0);
    const auto a = s.send(chat(0, 0));
    s.model.wait_held();
    const auto b = s.send(chat(0, 1));
    s.wait_for_waits(1);
    s.model.let_go();
    check_answer(a, chat(0, 0), 0, "the first", with.cache);
    check_answer(b, chat(0, 1), cached, "the follower", with.cache);
    check_eq(s.computed(), 2 * (kSys + kTail) - b->res.cached_tokens, "tokens computed");
}
void state_evicted() { one_follows({.keep = false}, 0); }  // gone before the follower takes it
void prompt_cache_off() { one_follows({.cache = false}, kChunk); }  // only what the page pool holds

void probe_page_boundary() {
    // The first turn leaves a snapshot and a published page at kChunk. The new tail differs from its reply.
    for (int slots : {1, 2})
        for (int extra : {1, 256, 257}) {
            Server s(slots, {.cache = false});
            Tokens p(kChunk, 'A');
            check_answer(s.send(p), p, 0, "prime", false);
            p.resize(kChunk + extra, 'B');
            const int64_t before = s.model.probes;
            check_answer(s.send(p), p, kChunk, "extend", false);
            check_eq(s.model.probes > before, extra > 256, "probe only if another page fits before the last token");
        }
    // A snapshot one token short of the published page must still lose to it.
    Server s(1, {.cache = false});
    Tokens p(kChunk, 'A');
    check_answer(s.send(p), p, 0, "prime", false);
    p.pop_back();
    check_answer(s.send(p), p, 0, "shorten", false);
    p.resize(kChunk + 1, 'A');
    check_answer(s.send(p), p, kChunk, "longer shared prefix", false);
}

void pages_taken_back() {  // the followers take over at the system prompt's end, from the prompt cache
    three_follow({.take_back = true}), four_at_once({.take_back = true}), first_cancelled({.take_back = true});
    one_follows({.cache = false, .take_back = true}, -1);  // without one a follower mostly has to compute all of it
}

void follower_cancelled() {
    Server s(2);
    s.model.hold(0);
    const auto a = s.send(chat(0, 0));
    s.model.wait_held();
    const auto b = s.send(chat(0, 1));
    s.wait_for_waits(1);
    b->cancel = true;
    FAF_CHECK(b->wait().finish_reason == "cancelled", "the cancelled follower: ", b->res.finish_reason);
    FAF_CHECK(!a->done, "the first request finished while it was held");
    s.model.let_go();
    check_answer(a, chat(0, 0), 0, "the first");
    check_answer(s.send(chat(0, 2)), chat(0, 2), kSys, "a later request");
    check_eq(s.computed(), kSys + 2 * kTail, "tokens computed");
}

// Prompts that have only part of the system prompt in common with the running one.
void part_in_common(int64_t common, bool strict_prefix, int64_t cached) {
    const Tokens first = chat(0, 0);
    Tokens p = strict_prefix ? Tokens(first.begin(), first.begin() + common) : first;
    if (!strict_prefix) p[(size_t)common] = 'z';
    Server s(2);
    s.model.hold(0);
    const auto a = s.send(first);
    s.model.wait_held();
    const auto b = s.send(p);
    if (cached > 0) s.wait_for_waits(1);
    else sleep_ms(20);
    check_eq(s.waits(), cached > 0, "requests that wait");
    s.model.let_go();
    check_answer(a, first, 0, "the first");
    check_answer(b, p, cached, "the second");
    check_eq(s.computed(), (int64_t)first.size() + (int64_t)p.size() - cached, "tokens computed");
}
void strict_prefix() { part_in_common(9000, true, kChunk); }
void strict_prefix_inside_the_chunk() { part_in_common(5000, true, 0); }
void differs_after_the_chunk() { part_in_common(10000, false, kChunk); }
void differs_inside_the_chunk() { part_in_common(5000, false, 0); }

void pinned_continuation() {
    Server s(2, {.cache = false});
    Tokens first = chat(0, 0), next = first;
    next.push_back('A');
    s.model.hold(0);
    const auto a = s.send(first);
    s.model.wait_held();
    const auto b = s.send(next);
    const auto pinned = s.engine->stats();
    const auto c = s.send(chat(1, 0));
    const auto bypass = s.engine->stats();
    s.model.let_go();
    check_eq(pinned.queued, 1, "the continuation waits for its own slot");
    // Only the continuation is still queued, even if the unrelated request has already finished.
    check_eq(bypass.queued, 1, "the unrelated request takes the idle slot");
    check_answer(a, first, 0, "the first", false);
    check_answer(b, next, kSys + kUser, "the continuation", false);
    check_answer(c, chat(1, 0), 0, "the unrelated request", false);
}

void slots_full() {  // a third request with the same start has no slot yet
    Server s(2);
    s.model.hold(0);
    const auto a = s.send(chat(0, 0));
    s.model.wait_held();
    const auto b = s.send(chat(0, 1)), c = s.send(chat(0, 2)), d = s.send(chat(1, 3));
    s.wait_for_waits(1);
    s.model.let_go();
    check_answer(a, chat(0, 0), 0, "the first");
    check_answer(b, chat(0, 1), kSys, "the follower");
    check_answer(c, chat(0, 2), kSys, "the queued one");
    check_answer(d, chat(1, 3), 0, "another system prompt");
    check_eq(s.computed(), 2 * kSys + 4 * kTail, "tokens computed");
}

void shutdown() {
    Server s(3);
    s.model.hold(0);
    const auto a = s.send(chat(0, 0));
    s.model.wait_held();
    const auto b = s.send(chat(0, 1)), c = s.send(chat(0, 2));
    s.wait_for_waits(2);
    std::thread end([&] { s.engine.reset(); });
    sleep_ms(5);
    s.model.let_go();
    end.join();  // running requests finish first
    check_answer(a, chat(0, 0), 0, "the first");
    check_answer(b, chat(0, 1), -1, "a follower");
    check_answer(c, chat(0, 2), -1, "the other follower");
}

void leader_stuck() {  // its thread stands still, the GPU is free: the follower stops waiting and computes
    constexpr int64_t n_sys = 2000;
    Server s(2);
    auto a = std::make_shared<Request>();
    a->stuck = true;
    s.send(chat(0, 0, n_sys), a);
    while (s.engine->stats().busy == 0) sleep_ms(1);
    sleep_ms(50);
    const auto t0 = std::chrono::steady_clock::now();
    const auto b = s.send(chat(0, 1, n_sys));
    check_answer(b, chat(0, 1, n_sys), 0, "the follower");
    const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    FAF_CHECK(!a->done, "the stuck request finished");
    check_eq(s.waits(), 1, "requests that wait");
    FAF_CHECK(waited < 2000 * 0.3e-3 + 5, "the follower took ", waited, " s beside a stuck request");  // 5: a busy host
    a->unstick();
    check_answer(a, chat(0, 0, n_sys), -1, "the stuck request");
}

void nothing_in_common(bool share) {  // different prompts, or the option off: as ever
    Server s(4, {.share = share});
    s.model.hold(0);
    const auto a = s.send(chat(0, 0));
    s.model.wait_held();
    RequestPtr r[3];
    for (int k = 0; k < 3; ++k) r[k] = s.send(chat(share ? k + 1 : 0, k + 1));
    sleep_ms(20);
    check_eq(s.waits(), 0, "requests that wait");
    s.model.let_go();
    check_answer(a, chat(0, 0), 0, "the first");
    for (int k = 0; k < 3; ++k) check_answer(r[k], chat(share ? k + 1 : 0, k + 1), share ? 0 : -1, "another");
    if (share) check_eq(s.computed(), 4 * (kSys + kTail), "tokens computed");
}
void four_different_prompts() { nothing_in_common(true); }
void option_off() { nothing_in_common(false); }

void anything_goes(bool chunk_shared) {  // random prompts and cancellations on slots that hold old conversations
    static unsigned seed = 0;
    std::mt19937 rng(++seed);
    Server s(4, {.take_back = seed % 3 == 0, .shared_chunk = chunk_shared ? 512 : 0});
    s.model.hash_borders = !chunk_shared;  // chunk-shared cuts by who decodes, with the option and without it
    s.model.jitter_us = 2000;
    std::vector<std::pair<RequestPtr, Tokens>> sent;
    for (int k = 0; k < 24; ++k) {
        const int user = (int)(rng() % 5);  // it sets the length too: no prompt is the start of another
        const Tokens p = chat((int)(rng() % 3), user, kSys, 100 + 150 * user);
        sent.emplace_back(s.send(p), p);
        if (rng() % 5 == 0) sent[rng() % sent.size()].first->cancel = true;
        if (rng() % 4 == 0) std::this_thread::sleep_for(std::chrono::microseconds(rng() % 4000));
    }
    for (const auto &[r, p] : sent) {
        if (r->wait().finish_reason == "cancelled" && r->cancel) continue;
        check_answer(r, p, -1, "a random request", true, !chunk_shared);
    }
}
void random_mix() { anything_goes(false); }
void random_mix_chunk_shared() { anything_goes(true); }

}  // namespace

int main(int argc, char **argv) {  // test_share_prefill [rounds] [one test's name]
    const std::string tok_path = test_support::write_synthetic_tokenizer("test_share_prefill");
    const Tokenizer tok(tok_path);
    std::remove(tok_path.c_str());
    g_tok = &tok;
    set_log_level(LogLevel::Error);
    const std::pair<const char *, void (*)()> tests[] = {
        {"three_follow_one", three_follow_one},
        {"all_at_once", all_at_once},
        {"leader_cancelled", leader_cancelled},
        {"leader_fails_alone", leader_fails_alone},
        {"leader_fails_with_all_states", leader_fails_with_all_states},
        {"state_evicted", state_evicted},
        {"prompt_cache_off", prompt_cache_off},
        {"probe_page_boundary", probe_page_boundary},
        {"pages_taken_back", pages_taken_back},
        {"follower_cancelled", follower_cancelled},
        {"strict_prefix", strict_prefix},
        {"strict_prefix_inside_the_chunk", strict_prefix_inside_the_chunk},
        {"differs_after_the_chunk", differs_after_the_chunk},
        {"differs_inside_the_chunk", differs_inside_the_chunk},
        {"pinned_continuation", pinned_continuation},
        {"slots_full", slots_full},
        {"shutdown", shutdown},
        {"leader_stuck", leader_stuck},
        {"four_different_prompts", four_different_prompts},
        {"option_off", option_off},
        {"random_mix", random_mix},
        {"random_mix_chunk_shared", random_mix_chunk_shared},
    };
    for (int round = 0, rounds = argc > 1 ? std::atoi(argv[1]) : 1; round < rounds; ++round) {
        for (const auto &[name, test] : tests) {
            if (argc > 2 && std::string(argv[2]) != name) continue;
            try {
                test();
            } catch (const std::exception &e) {
                std::printf("  [FAIL] %s, round %d: %s\n", name, round, e.what());
                return 1;
            }
            if (rounds == 1) std::printf("  [PASS] %s\n", name);
        }
    }
    std::printf("All share-running-prefill tests passed\n");
    return 0;
}
