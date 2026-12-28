// GpuArbiter's ordering of waiting prefills (serve/seq_backend.hpp), host only: least attained service first, ties
// round-robin, a bounded number of passes, a fresh count per request, the bounded hold for a slot between two chunks,
// and no waiter left asleep.

#include "common/check.hpp"
#include "common/kv_pool_error.hpp"
#include "serve/seq_backend.hpp"
#include "tools/test_support.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#ifdef __linux__
#include <sched.h>
#endif

namespace {

using namespace faf;
using namespace std::chrono_literals;

class FakeBackend : public test_support::StubLmBackend {
public:
    std::function<void(int seq)> on_forward, on_snapshot;
    std::function<void(size_t runs)> on_keep_batch;
    std::atomic<bool> broken{false};

    int n_seqs() const override { return 8; }
    int64_t capacity() const override { return 1 << 20; }
    int64_t max_chunk() const override { return 4096; }
    int64_t logits_row() const override { return 1; }
    void reset() override { broken = false; }
    void reset(int) override {}
    using test_support::StubLmBackend::save_snapshot;
    void save_snapshot(int seq, int) override {
        if (on_snapshot) on_snapshot(seq);
    }
    Top2 forward_mtp_top2(int, int32_t, int64_t, float) override { return {}; }
    std::string state_fingerprint() const override { return "fake"; }
    std::string describe() const override { return "fake"; }
    LogitRows forward_rows(int seq, const std::vector<int32_t> &, int64_t, bool, int64_t, const LogitMasks *) override {
        if (on_forward) on_forward(seq);
        return {};
    }
    LogitRows forward_image_prefill(int seq, const std::vector<int32_t> &, const PrefillImage &,
                                    const std::vector<int64_t> &, int64_t, bool, int64_t, const LogitMasks *) override {
        if (on_forward) on_forward(seq);
        return {};
    }
    std::vector<LogitRows> verify_batch(const std::vector<VerifyRun> &runs, bool, int64_t) override {
        return std::vector<LogitRows>(runs.size());
    }
    void keep_verify(int, int64_t, int32_t) override {}
    void keep_verify_batch(const std::vector<VerifyResolve> &runs) override {
        if (on_keep_batch) on_keep_batch(runs.size());
    }
    void drop_verify(int) override {}
    bool failed() const override { return broken; }
};

void prefill(SeqBackend &sb, int64_t n) { sb.forward_rows(std::vector<int32_t>((size_t)n, 1), 0, false, 0); }

double ms_of(const std::function<void()> &f) {
    const auto t0 = std::chrono::steady_clock::now();
    f();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void wait_for(const char *what, const std::function<bool()> &ok) {
    const auto end = std::chrono::steady_clock::now() + 10s;
    while (!ok()) {
        FAF_CHECK(std::chrono::steady_clock::now() < end, "timed out waiting for ", what);
        std::this_thread::sleep_for(50us);
    }
}

// A watchdog: a hang anywhere ends the process with a message instead of stalling the run.
template <class F> void within(const char *what, std::chrono::seconds limit, F f) {
    std::future<void> done = std::async(std::launch::async, f);
    if (done.wait_for(limit) != std::future_status::ready) {
        std::fprintf(stderr, "  [FAIL] %s: not done after %lld s (deadlock or lost wakeup)\n", what,
                     (long long)limit.count());
        std::_Exit(1);
    }
    done.get();
}

// This thread and the ones it starts, on one CPU (Linux): a woken waiter then runs after its waker moved on.
struct OneCpu {
#ifdef __linux__
    cpu_set_t before;
    OneCpu() {
        FAF_CHECK(sched_getaffinity(0, sizeof before, &before) == 0, "sched_getaffinity");
        int cpu = 0;
        while (!CPU_ISSET(cpu, &before)) ++cpu;
        cpu_set_t one;
        CPU_ZERO(&one);
        CPU_SET(cpu, &one);
        FAF_CHECK(sched_setaffinity(0, sizeof one, &one) == 0, "sched_setaffinity");
    }
    ~OneCpu() { sched_setaffinity(0, sizeof before, &before); }
#endif
};

struct Slots {
    FakeBackend be;
    GpuArbiter arb{be};
    std::vector<std::unique_ptr<SeqBackend>> s;
    std::mutex mu;
    std::vector<int> order;  // the seqs of the queued prefills, as their chunks ran
    std::vector<std::thread> threads;
    std::atomic<int> active{0};
    std::atomic<size_t> ran{0};
    std::atomic<bool> recording{false};
    std::chrono::microseconds gap{0};            // host time between a queued thread's calls
    std::chrono::microseconds snapshot_cost{0};  // what its snapshot saves take on the GPU
    Slots() {
        for (int k = 0; k < 8; ++k) s.push_back(std::make_unique<SeqBackend>(arb, k));
        be.on_forward = [this](int seq) { record(seq); };
        be.on_snapshot = [this](int seq) {
            std::this_thread::sleep_for(snapshot_cost);
            record(seq);
        };
    }
    void record(int seq) {
        if (!recording) return;
        std::lock_guard<std::mutex> lock(mu);
        order.push_back(seq);
        ++ran;
    }
    std::vector<int> finish() {
        for (std::thread &t : threads) t.join();
        threads.clear();
        return order;
    }
    // The decode steps a prefill chunk waits for while seq 7 decodes (the default yield).
    void quantum() {
        for (int64_t i = 0; i < GpuArbiter::kDefaultPrefillYieldBatches; ++i) {
            s[7]->forward_verify_rows({1, 2}, 2, false, 0);
            s[7]->keep_verify();
        }
    }
    // Queues each seq's chunks (one thread a seq, in this order) behind a held GPU, then releases it. A "chunk" of 0
    // rows is a snapshot save.
    void queue(const std::vector<std::pair<int, std::vector<int64_t>>> &work) {
        if (arb.decoding_count()) quantum();
        std::atomic<bool> held{false}, release{false};
        std::thread blocker([&] {
            arb.run(6, GpuArbiter::Kind::Call, [&] {
                held = true;
                while (!release) std::this_thread::sleep_for(50us);
            });
        });
        wait_for("the held GPU", [&] { return held.load(); });
        recording = true;
        for (const auto &[seq, chunks] : work) {
            const int queued = arb.prefill_waiting_count();
            ++active;
            threads.emplace_back([this, seq = seq, chunks = chunks] {
                for (size_t i = 0; i < chunks.size(); ++i) {
                    if (i) std::this_thread::sleep_for(gap);
                    if (chunks[i]) prefill(*s[(size_t)seq], chunks[i]);
                    else s[(size_t)seq]->save_snapshot(0);
                }
                --active;
            });
            wait_for("a queued prefill", [&] { return arb.prefill_waiting_count() == queued + 1; });
        }
        release = true;
        blocker.join();
        wait_for("the first pick", [&] { return ran > 0; });
    }
    // One pick at a time: seq 7 decodes, so every further prefill chunk takes a quantum of verify batches -
    // by then every unfinished prefill is queued again.
    std::vector<int> step_all() {
        while (active > 0) {
            wait_for("every prefill queued", [&] { return arb.prefill_waiting_count() == active; });
            if (active == 0) break;
            const size_t before = ran;
            quantum();
            wait_for("the next pick", [&] { return ran > before; });
        }
        return finish();
    }
};

std::string str(const std::vector<int> &v) {
    std::string out;
    for (int x : v) out += std::to_string(x) + " ";
    return out;
}

void test_short_before_long() {
    Slots t;
    prefill(*t.s[0], 4096), prefill(*t.s[0], 4096);  // seq 0: 8192 rows of a long prompt behind it
    t.arb.set_decoding(7, true);
    t.queue({{0, {4096, 4096}}, {1, {1024, 1024}}});
    const std::vector<int> got = t.step_all();
    FAF_CHECK(got == (std::vector<int>{1, 1, 0, 0}), "short before long: ran ", str(got));
    std::printf("  [PASS] test_short_before_long\n");
}

// Without decoders the wake order of the waiters is the scheduler's: both queue orders, the same pick.
void expect_pick(const char *what, void (*history)(Slots &), int first, int second) {
    for (bool swap : {false, true}) {
        Slots t;
        history(t);
        t.queue({{swap ? second : first, {1024}}, {swap ? first : second, {1024}}});
        for (std::thread &th : t.threads) th.join();
        t.threads.clear();
        FAF_CHECK(t.order == (std::vector<int>{first, second}), what, ": ran ", str(t.order));
    }
}

void test_short_first_without_decoders() {
    expect_pick("no decoders", [](Slots &t) { prefill(*t.s[0], 4096); }, 1, 0);
    std::printf("  [PASS] test_short_first_without_decoders\n");
}

void test_image_rows_count() {
    expect_pick("image rows count", [](Slots &t) {
        t.s[0]->forward_image_prefill(std::vector<int32_t>(4096, 1), PrefillImage{}, {}, 0, false, 0);
        prefill(*t.s[1], 1024);
    }, 1, 0);
    std::printf("  [PASS] test_image_rows_count\n");
}

void test_ties_round_robin() {
    Slots t;
    t.arb.set_decoding(7, true);
    t.queue({{0, {1024, 1024, 1024}}, {1, {1024, 1024, 1024}}});
    const std::vector<int> got = t.step_all();
    FAF_CHECK(got.size() == 6, "ties: ran ", str(got));
    for (size_t i = 1; i < got.size(); ++i) FAF_CHECK(got[i] != got[i - 1], "ties must alternate: ran ", str(got));
    std::printf("  [PASS] test_ties_round_robin\n");
}

void test_pass_bound() {
    Slots t;
    for (int i = 0; i < 4; ++i) prefill(*t.s[0], 4096);
    t.arb.set_decoding(7, true);
    t.queue({{0, {1024}}, {1, std::vector<int64_t>(10, 256)}});
    const std::vector<int> got = t.step_all();
    FAF_CHECK(got == (std::vector<int>{1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1}), "4 passes, then it goes: ran ", str(got));
    std::printf("  [PASS] test_pass_bound\n");
}

void test_pass_bound_several_waiting() {
    Slots t;
    for (int k = 0; k < 3; ++k)
        for (int i = 0; i < 4; ++i) prefill(*t.s[(size_t)k], 4096);
    t.arb.set_decoding(7, true);
    t.queue({{0, {1024}}, {1, {1024}}, {2, {1024}}, {3, std::vector<int64_t>(8, 256)}});
    const std::vector<int> got = t.step_all();
    for (int k = 0; k < 3; ++k) {
        const size_t passes = (size_t)(std::find(got.begin(), got.end(), k) - got.begin());
        FAF_CHECK(passes <= 4, "seq ", k, " was passed over ", passes, " times: ran ", str(got));
    }
    FAF_CHECK(got[0] == 3 && got[1] == 3, "the short one still leads: ran ", str(got));
    std::printf("  [PASS] test_pass_bound_several_waiting\n");
}

void test_new_request_starts_at_zero() {
    expect_pick("a new request has no attained rows", [](Slots &t) {
        prefill(*t.s[0], 4096), prefill(*t.s[0], 4096);  // a request cancelled mid-prefill: no decode, no reset
        t.s[0]->begin_request();
        prefill(*t.s[1], 2048);
    }, 0, 1);
    std::printf("  [PASS] test_new_request_starts_at_zero\n");
}

// A full-size chunk can be queued before another slot switches from prefill to decode.
void test_recheck_shared_chunk() {
    Slots t;
    std::atomic<bool> held{false}, release{false};
    std::thread blocker([&] {
        t.arb.run(6, GpuArbiter::Kind::Call, [&] {
            held = true;
            while (!release) std::this_thread::sleep_for(50us);
        });
    });
    wait_for("the held GPU", [&] { return held.load(); });
    bool ran = false;
    LogitRows out;
    std::thread queued([&] {
        ran = t.s[1]->try_prefill(std::vector<int32_t>(8192, 1), 0, false, 0, nullptr, 1024, out);
    });
    wait_for("the full chunk", [&] { return t.arb.prefill_waiting_count() == 1; });
    t.arb.set_decoding(7, true);
    release = true;
    blocker.join();
    within("recheck the queued chunk", 5s, [&] { queued.join(); });
    FAF_CHECK(!ran, "ran a stale full prefill beside a decoder");
    within("retry the shared chunk without a wasted turn", 5s, [&] {
        FAF_CHECK(t.s[1]->try_prefill(std::vector<int32_t>(1024, 1), 0, false, 0, nullptr, 1024, out),
                    "shared chunk declined");
    });
    t.arb.set_decoding(7, false);
    std::printf("  [PASS] test_recheck_shared_chunk\n");
}

// A decoding slot's own long forward must not yield to a prefill that waits for decode batches: only that slot
// can run them.
void test_no_yield_to_a_gated_prefill() {
    Slots t;
    prefill(*t.s[0], 4096);
    t.arb.set_decoding(0, true);
    std::thread other([&] { prefill(*t.s[1], 256); });
    wait_for("the gated prefill", [&] { return t.arb.prefill_waiting_count() == 1; });
    within("a decoding slot's forward beside a gated prefill", 5s, [&] { prefill(*t.s[0], 1024); });
    t.arb.set_decoding(0, false);
    within("the gated prefill once decode ends", 5s, [&] { other.join(); });
    std::printf("  [PASS] test_no_yield_to_a_gated_prefill\n");
}

// A failed call, reset at once: the prefills it leaves behind are refused one by one, and each that leaves must wake
// the ones that yielded to it (nothing else happens on the arbiter afterwards). On one CPU the reset is done before the
// waiters look again.
void test_refused_prefill_wakes_the_rest() {
    [[maybe_unused]] const OneCpu pin;
    for (int round = 0; round < 200; ++round) {
        Slots t;
        prefill(*t.s[1], 4096);
        std::atomic<bool> held{false}, release{false};
        std::thread failing([&] {
            try {
                t.arb.run(0, GpuArbiter::Kind::Call, [&] {
                    held = true;
                    while (!release) std::this_thread::sleep_for(50us);
                    t.be.broken = true;
                    throw std::runtime_error("injected");
                });
            } catch (const std::runtime_error &) {
                t.arb.reset(0);
            }
        });
        wait_for("the held GPU", [&] { return held.load(); });
        std::this_thread::sleep_for(3ms);  // seq 1's hold is over: its deadline would wake the waiters by itself
        std::vector<std::thread> waiters;
        for (int seq : {1, 2}) {  // seq 1 first: it wakes first, and yields to seq 2 (fewer rows)
            waiters.emplace_back([&t, seq] {
                try {
                    prefill(*t.s[(size_t)seq], 1024);
                } catch (const std::exception &) {
                }
            });
            wait_for("a queued prefill", [&] { return t.arb.prefill_waiting_count() == seq; });
        }
        release = true;
        within("the refused prefills", 5s, [&] {
            failing.join();
            for (std::thread &w : waiters) w.join();
        });
    }
    std::printf("  [PASS] test_refused_prefill_wakes_the_rest\n");
}

// Without decoders only the hold keeps a pick open for the slot that just ran: the short prompt runs through while the
// long one waits. The scheduler can keep a thread away longer than the hold, hence a few tries; without a hold every
// try fails (the long prompt takes the GPU during the 500 us host gap).
void test_short_runs_back_to_back() {
    const std::vector<int> want{1, 1, 1, 0};
    std::vector<int> got;
    for (int attempt = 0; attempt < 5 && got != want; ++attempt) {
        Slots t;
        prefill(*t.s[0], 4096), prefill(*t.s[0], 4096);
        t.gap = 500us;
        t.queue({{0, {4096}}, {1, {1024, 1024, 1024}}});
        got = t.finish();
    }
    FAF_CHECK(got == want, "back to back: ran ", str(got));
    std::printf("  [PASS] test_short_runs_back_to_back\n");
}

// The holder never comes back (a request cancelled mid-prefill, or one that ends without decoding): nothing notifies,
// the hold ends by the clock. Later rounds arrive in the hold's last microseconds, where deciding and sleeping on two
// clock readings would sleep for good.
void test_hold_expires_unsignalled() {
    Slots t;
    prefill(*t.s[0], 4096), prefill(*t.s[0], 4096);
    double longest = 0;
    within("a prefill held for a slot that is gone", 60s, [&] {
        for (int i = 0; i < 3000; ++i) {
            t.s[1]->begin_request();
            prefill(*t.s[1], 256);  // seq 1 holds: seq 0 has more rows
            if (i >= 20) {
                const auto until = std::chrono::steady_clock::now() +
                                   std::chrono::duration<double>(GpuArbiter::kPrefillHoldSeconds) -
                                   std::chrono::nanoseconds(i % 600 * 50);
                while (std::chrono::steady_clock::now() < until) {}
            }
            const double ms = ms_of([&] { prefill(*t.s[0], 1024); });
            if (i < 20) longest = std::max(longest, ms);
        }
    });
    FAF_CHECK(longest > 1.0, "nothing was held: the longest wait was ", longest, " ms");
    std::printf("  [PASS] test_hold_expires_unsignalled\n");
}

// What shows the holder is not coming back ends the hold at once, for a prefill already asleep on it. The quickest of
// a few tries: one still held would sleep until the deadline every time.
void test_hold_ends_early() {
    const std::pair<const char *, void (*)(Slots &)> ends[] = {
        {"set_decoding", [](Slots &t) { t.s[1]->set_decoding(true), t.s[1]->set_decoding(false); }},
        {"begin_request", [](Slots &t) { t.s[1]->begin_request(); }},
        {"reset", [](Slots &t) { t.s[1]->reset(); }},
    };
    for (const auto &[what, end] : ends) {
        double quickest = 1e9;
        for (int i = 0; i < 10; ++i) {
            Slots t;
            prefill(*t.s[0], 4096);
            prefill(*t.s[1], 256);
            std::atomic<bool> done{false};
            std::thread held([&] { prefill(*t.s[0], 1024), done = true; });
            wait_for("the held prefill", [&] { return done || t.arb.prefill_waiting_count() == 1; });
            const bool lapsed = done;  // the hold ran out before this thread looked: this try shows nothing
            const double ms = ms_of([&] { end(t), held.join(); });
            if (!lapsed) quickest = std::min(quickest, ms);
        }
        FAF_CHECK(quickest < 1e9, what, ": the hold ran out before it could be ended, every try");
        FAF_CHECK(quickest < 1.0, what, " leaves the hold on: ", quickest, " ms");
    }
    // A failed call ends it as well: no slot continues its prefill across a failure.
    double quickest = 1e9;
    for (int i = 0; i < 5; ++i) {
        Slots t;
        prefill(*t.s[0], 4096);
        prefill(*t.s[1], 256);
        try {
            t.arb.run(2, GpuArbiter::Kind::Call, [&] {
                t.be.broken = true;
                throw std::runtime_error("injected");
            });
        } catch (const std::runtime_error &) {
        }
        t.s[0]->reset();  // the whole backend; seq 1 has not reset yet
        quickest = std::min(quickest, ms_of([&] { prefill(*t.s[0], 1024); }));
    }
    FAF_CHECK(quickest < 1.0, "a failed call leaves the hold on: ", quickest, " ms");
    std::printf("  [PASS] test_hold_ends_early\n");
}

// While a hold is on, nothing but a prefill outside decode with more rows than the holder waits for it.
void test_only_prefills_are_held() {
    const std::pair<const char *, void (*)(Slots &)> others[] = {
        {"the holder's next chunk", [](Slots &t) { prefill(*t.s[1], 1024); }},
        {"a prefill with fewer rows", [](Slots &t) { prefill(*t.s[2], 1024); }},
        {"a short forward", [](Slots &t) { prefill(*t.s[0], 64); }},
        {"a snapshot", [](Slots &t) { t.s[0]->save_snapshot(0); }},
        {"a hint", [](Slots &t) { t.arb.run(0, GpuArbiter::Kind::Hint, [] {}); }},
        {"a draft", [](Slots &t) { t.s[0]->forward_mtp_top2(1, 0); }},
        {"a verify and its resolution",
         [](Slots &t) { t.s[0]->forward_verify_rows({1, 2}, 2, false, 0), t.s[0]->keep_verify(); }},
        {"a decoding slot's long forward", [](Slots &t) {
             t.s[0]->set_decoding(true);
             prefill(*t.s[0], 1024);
             t.s[0]->set_decoding(false);
         }},
    };
    for (const auto &[what, call] : others) {
        double quickest = 1e9;
        for (int i = 0; i < 5; ++i) {
            Slots t;
            prefill(*t.s[0], 4096);
            prefill(*t.s[1], 256);
            quickest = std::min(quickest, ms_of([&] { call(t); }));
        }
        FAF_CHECK(quickest < 1.0, what, " waited for the hold: ", quickest, " ms");
    }
    std::printf("  [PASS] test_only_prefills_are_held\n");
}

// Between two chunks the engine saves a snapshot, and a prompt's tail may be a short forward: the holder's own calls
// stop the hold's clock, so one that outlasts the hold still does not let the long prompt in.
void test_holder_calls_stop_the_hold_clock() {
    const std::vector<int> want{1, 1, 1, 1, 0};
    std::vector<int> got;
    for (int attempt = 0; attempt < 5 && got != want; ++attempt) {
        Slots t;
        prefill(*t.s[0], 4096), prefill(*t.s[0], 4096);
        t.gap = 200us, t.snapshot_cost = 5ms;
        t.queue({{0, {4096}}, {1, {1024, 0, 64, 1024}}});
        got = t.finish();
    }
    FAF_CHECK(got == want, "the holder's snapshot and short forward: ran ", str(got));
    std::printf("  [PASS] test_holder_calls_stop_the_hold_clock\n");
}

// ... but give it no new time: the host time between them adds up to kPrefillHoldSeconds and no more. A late wake of
// seq 0 lets a few more calls through, hence a few tries; with new time at every call seq 0 runs after all 101.
void test_holder_calls_do_not_extend_the_hold() {
    std::vector<int64_t> calls(101, 64);
    calls[0] = 1024;
    long at = (long)calls.size();
    for (int attempt = 0; attempt < 5 && at > 8; ++attempt) {
        Slots t;
        prefill(*t.s[0], 4096), prefill(*t.s[0], 4096);
        t.gap = 500us;
        t.queue({{0, {1024}}, {1, calls}});
        const std::vector<int> got = t.finish();
        at = (long)(std::find(got.begin(), got.end(), 0) - got.begin());
    }
    FAF_CHECK(at <= 8, "seq 0 ran only after ", at, " of the holder's calls, 500 us apart");
    std::printf("  [PASS] test_holder_calls_do_not_extend_the_hold\n");
}

void test_pass_bound_with_holds() {
    long most = 0;
    for (int attempt = 0; attempt < 5 && most < 4; ++attempt) {
        Slots t;
        for (int i = 0; i < 4; ++i) prefill(*t.s[0], 4096);
        t.gap = 100us;
        t.queue({{0, {1024}}, {1, std::vector<int64_t>(10, 256)}});
        const std::vector<int> got = t.finish();
        const long passes = (long)(std::find(got.begin(), got.end(), 0) - got.begin());
        FAF_CHECK(passes <= 4, "passed over ", passes, " times: ran ", str(got));
        most = std::max(most, passes);
    }
    FAF_CHECK(most == 4, "the holder got at most ", most, " turns in a row");
    std::printf("  [PASS] test_pass_bound_with_holds\n");
}

// Five waiting at once have no turn to give away: no hold, so one of them takes the GPU while the holder is on the host
// (held, the holder would come back to all five and could pass one a fifth time). The scheduler can keep all five away
// for the holder's 500 us, and six waiting are beyond the pass bound: such a try shows nothing. With a hold every try
// is one.
void test_no_hold_when_a_turn_is_due() {
    std::atomic<bool> one_ran{false};
    for (int attempt = 0; attempt < 5 && !one_ran; ++attempt) {
        Slots t;
        for (int k = 0; k < 5; ++k) prefill(*t.s[(size_t)k], 4096);
        std::atomic<bool> held{false}, release{false};
        t.be.on_snapshot = [&](int) {
            held = true;
            while (!release) std::this_thread::sleep_for(50us);
        };
        std::thread holder([&] {
            prefill(*t.s[5], 256);     // seq 5 holds ...
            t.s[5]->save_snapshot(0);  // ... and its hold is still on as this returns
            std::this_thread::sleep_for(500us);
            one_ran = t.ran > 0;
            for (int i = 0; i < 3; ++i) {
                prefill(*t.s[5], 256);
                std::this_thread::sleep_for(500us);
            }
        });
        wait_for("the holder's snapshot", [&] { return held.load(); });
        t.recording = true;
        for (int k = 0; k < 5; ++k) {
            t.threads.emplace_back([&t, k] { prefill(*t.s[(size_t)k], 1024); });
            wait_for("a queued prefill", [&] { return t.arb.prefill_waiting_count() == k + 1; });
        }
        release = true;
        holder.join();
        const std::vector<int> got = t.finish();
        for (int k = 0; one_ran && k < 5; ++k) {
            const long passes = (long)(std::find(got.begin(), got.end(), k) - got.begin());
            FAF_CHECK(passes <= 4, "seq ", k, " was passed over ", passes, " times: ran ", str(got));
        }
    }
    FAF_CHECK(one_ran, "a turn was due, yet no waiting prefill ran while seq 5 was away");
    std::printf("  [PASS] test_no_hold_when_a_turn_is_due\n");
}

// resolve_verify's batch is no call of run(): the batch itself has to wake the prefill behind it. A few tries for the
// two resolutions to land in one batch.
void test_batched_resolve_wakes_a_prefill() {
    size_t batched = 0;
    for (int attempt = 0; attempt < 5 && batched != 2; ++attempt) {
        Slots t;
        t.be.on_keep_batch = [&](size_t runs) {
            std::this_thread::sleep_for(1ms);  // the prefill, woken as the resolutions queued, is asleep again
            batched = runs;
        };
        std::atomic<bool> held{false}, release{false}, resolve{false};
        std::atomic<int> verified{0};
        std::thread blocker([&] {
            t.arb.run(6, GpuArbiter::Kind::Call, [&] {
                held = true;
                while (!release) std::this_thread::sleep_for(50us);
            });
        });
        wait_for("the held GPU", [&] { return held.load(); });
        std::vector<std::thread> decoders;
        for (int seq : {1, 2}) {
            t.arb.set_decoding(seq, true);
            decoders.emplace_back([&, seq] {
                t.s[(size_t)seq]->forward_verify_rows({1, 2}, 2, false, 0);
                ++verified;
                while (!resolve) std::this_thread::sleep_for(50us);
                t.s[(size_t)seq]->keep_verify();
            });
        }
        std::this_thread::sleep_for(5ms);  // both verifies are pending: one batch
        release = true;
        blocker.join();
        wait_for("both verifies", [&] { return verified == 2; });
        t.arb.set_decoding(1, false), t.arb.set_decoding(2, false);  // no verify quantum: only the resolutions are left
        std::thread waiting([&] { prefill(*t.s[0], 1024); });
        wait_for("the waiting prefill", [&] { return t.arb.prefill_waiting_count() == 1; });
        resolve = true;
        within("a prefill behind a batched resolve", 5s, [&] {
            waiting.join();
            for (std::thread &d : decoders) d.join();
        });
    }
    FAF_CHECK(batched == 2, "the two resolutions never ran as one batch");
    std::printf("  [PASS] test_batched_resolve_wakes_a_prefill\n");
}

// Slots doing random requests at once - prefill chunks, decode steps with their own long forwards, failures and
// resets, cancelled requests, host gaps on both sides of the hold - under the watchdog.
void test_stress() {
    for (uint32_t seed = 1; seed <= 3; ++seed) {
        FakeBackend be;
        GpuArbiter arb(be);
        std::atomic<uint32_t> calls{0};
        std::atomic<int> chunks{0}, failures{0}, batches{0};
        be.on_forward = [&](int) {
            const uint32_t n = ++calls;
            std::this_thread::sleep_for(std::chrono::microseconds(n % 7 * 10));
            if (n % 97 == seed) {
                be.broken = true;
                ++failures;
                throw std::runtime_error("injected");
            }
        };
        be.on_keep_batch = [&](size_t) {
            if (++batches % 31 == (int)seed) {
                be.broken = true;
                ++failures;
                throw std::runtime_error("injected");
            }
        };
        within("the stress run", 120s, [&] {
            std::vector<std::thread> threads;
            for (int seq = 0; seq < 6; ++seq)
                threads.emplace_back([&, seq] {
                    std::mt19937 rng(seed * 100 + (uint32_t)seq);
                    SeqBackend sb(arb, seq);
                    const int64_t sizes[] = {64, 200, 1024, 4096};
                    for (int request = 0; request < 60; ++request) {
                        try {
                            if (sb.stale()) sb.reset();
                            sb.begin_request();
                            for (int c = 1 + (int)(rng() % 8); c > 0; --c, ++chunks) {
                                prefill(sb, sizes[rng() % 4]);
                                if (rng() % 8 == 0) sb.save_snapshot(0);
                                if (rng() % 4 == 0)
                                    std::this_thread::sleep_for(std::chrono::microseconds(rng() % 3000));
                            }
                            if (rng() % 2) continue;  // cancelled during prefill, or no decode
                            sb.set_decoding(true);
                            for (int step = 1 + (int)(rng() % 6); step > 0; --step) {
                                sb.forward_verify_rows({1, 2}, 2, false, 0);
                                if (rng() % 4) sb.keep_verify();
                                else sb.drop_verify();
                                if (rng() % 8 == 0) prefill(sb, 200);
                            }
                            sb.set_decoding(false);
                        } catch (const std::exception &) {  // an injected failure, here or on another slot
                            sb.set_decoding(false);
                            sb.reset();
                        }
                    }
                });
            for (std::thread &th : threads) th.join();
        });
        // How many resolves batch, if any, is the scheduler's choice: batched_resolve_wakes_a_prefill covers that path.
        FAF_CHECK(chunks > 0 && failures > 0, "stress: ", chunks.load(), " chunks, ", failures.load(), " failures");
        std::printf("  [PASS] test_stress seed %u (%d prefill chunks, %d batched resolves, %d injected failures)\n",
                    seed, chunks.load(), batches.load(), failures.load());
    }
}

void test_group_batchability() {
    struct InterleavedBackend : FakeBackend {
        int64_t at = 0;
        bool active = false;
        bool batchable(int seq) const override {
            FAF_CHECK(!active || seq != 0, "batchability read during an active backend call");
            return seq != 0 || at % 4 == 0;
        }
        void keep_verify(int seq, int64_t rows, int32_t) override {
            if (seq == 0) at += rows;
        }
    } be;
    MtpHardwareProfile hw;
    GpuArbiter arb(be);
    arb.set_hw_profile(&hw, &hw);
    arb.set_decoding(0, true);
    arb.set_decoding(1, true);
    const auto available = [&] { return arb.group_timing(1, false, 1).available(); };
    FAF_CHECK(available(), "initially aligned slots");
    const auto probe = [&] {
        be.active = true;
        FAF_CHECK(!available(), "busy slot should disable the packed estimate");
        be.active = false;
    };
    arb.run(0, GpuArbiter::Kind::Call, probe);
    arb.run_concurrent(0, true, probe);
    for (int rows : {1, 3}) {
        (void)arb.verify(0, {0, std::vector<int32_t>(rows, 0), nullptr}, false, 1);
        arb.resolve_verify(0, rows, -1, false);
        FAF_CHECK(available() == (be.at == 4), "stale batchability after keep at ", be.at);
    }
}

void test_mixed_verify_wait() {
    struct Backend : FakeBackend {
        int slots = 2;
        bool mtp = false;
        int n_seqs() const override { return slots; }
        bool has_mtp() const override { return mtp; }
    };
    for (int slots : {1, 2, 3}) for (bool mtp : {false, true}) {
        Backend be;
        be.slots = slots;
        be.mtp = mtp;
        GpuArbiter arb(be);
        // Single-threaded: inspect the selected wait directly, independent of clocks and wakeups.
        const double normal = arb.batch_wait_locked();
        FAF_CHECK(normal > 0, "missing default verify wait");
        for (bool cands : {false, true}) {
            arb.set_decoding(0, true, true, cands, 128);
            FAF_CHECK(arb.batch_wait_locked() == normal, "one active slot");
            if (slots > 1) {
                const auto peer = [&](bool mode, int64_t vocab, bool skip) {
                    arb.set_decoding(1, true, false, mode, vocab);
                    FAF_CHECK(arb.batch_wait_locked() == (skip ? 0.0 : normal),
                              "verify wait: slots=", slots, " mtp=", mtp, " modes=", cands, "/", mode, " vocab=", vocab);
                    arb.set_decoding(1, false);
                    FAF_CHECK(arb.batch_wait_locked() == normal, "wait not restored after peer left");
                };
                peer(!cands, 128, slots == 2 && !mtp);
                peer(!cands, 0, false);  // reused slot, unknown format
                peer(!cands, 129, false);
                peer(cands, 128, false);
            }
            arb.set_decoding(0, false);
        }
        if (slots > 1) {
            arb.set_decoding(0, true);
            arb.set_decoding(1, true, true, true, 0);
            FAF_CHECK(arb.batch_wait_locked() == normal, "two unknown formats must still wait");
        }
    }
    std::printf("  [PASS] test_mixed_verify_wait\n");
}

void test_staggered_verifies_coalesce() {
    struct CoalesceBackend : public FakeBackend {
        std::mutex mu;
        std::vector<size_t> batch_sizes;
        std::vector<LogitRows> verify_batch(const std::vector<VerifyRun> &runs, bool, int64_t) override {
            std::this_thread::sleep_for(5ms);
            {
                std::lock_guard<std::mutex> lk(mu);
                batch_sizes.push_back(runs.size());
            }
            return std::vector<LogitRows>(runs.size());
        }
    } be;
    GpuArbiter arb(be);
    std::vector<std::thread> ths;
    for (int s = 0; s < 4; ++s) {
        ths.emplace_back([&, s] {
            SeqBackend sb(arb, s);
            sb.set_decoding(true);
            if (s >= 2) std::this_thread::sleep_for(2ms);
            for (int step = 0; step < 6; ++step) {
                (void)sb.forward_verify_rows({1}, 1, false, 0);
                std::this_thread::sleep_for(200us);
                sb.keep_verify();
            }
            sb.set_decoding(false);
        });
    }
    for (auto &t : ths) t.join();
    bool saw_full_4 = false;
    {
        std::lock_guard<std::mutex> lk(be.mu);
        for (size_t i = 1; i < be.batch_sizes.size(); ++i) {
            if (be.batch_sizes[i] == 4) saw_full_4 = true;
        }
        FAF_CHECK(saw_full_4, "staggered 2+2 decoding slots must coalesce to batch_size=4");
    }
    std::printf("  [PASS] test_staggered_verifies_coalesce (batches=%zu)\n", be.batch_sizes.size());
}

void test_fallback_row_serialized() {
    struct GuardBackend : public test_support::StubLmBackend {
        std::atomic<int> active{0};
        std::atomic<int> max_active{0};
        std::atomic<int> fallback_calls{0};
        std::atomic<int> resolve_calls{0};
        std::atomic<bool> broken{false};
        void enter() {
            const int n = active.fetch_add(1) + 1;
            int prev = max_active.load();
            while (n > prev && !max_active.compare_exchange_weak(prev, n)) {
            }
        }
        void leave() { active.fetch_sub(1); }
        int n_seqs() const override { return 4; }
        int64_t capacity() const override { return 4096; }
        int64_t max_chunk() const override { return 512; }
        int64_t logits_row() const override { return 8; }
        void reset() override { broken = false; }
        void reset(int) override {}
        std::string state_fingerprint() const override { return "guard"; }
        std::string describe() const override { return "guard"; }
        Top2 forward_mtp_top2(int, int32_t, int64_t, float) override { return {}; }
        std::vector<LogitRows> verify_batch(const std::vector<VerifyRun> &runs, bool, int64_t) override {
            enter();
            std::vector<LogitRows> out;
            out.reserve(runs.size());
            for (size_t i = 0; i < runs.size(); ++i) {
                LogitRows lr;
                lr.rows = (int64_t)runs[i].ids.size();
                lr.row = 8;
                lr.cands = 2;
                lr.shortlist = true;
                lr.cand_v.assign((size_t)(lr.rows * 2), 0.0f);
                lr.cand_id.assign((size_t)(lr.rows * 2), 0);
                lr.nan.assign((size_t)lr.rows, 0);
                lr.row_uncovered.assign((size_t)lr.rows, 1);
                lr.fallback_row = [this](int64_t) {
                    enter();
                    fallback_calls.fetch_add(1);
                    // Exceed GpuArbiter::kResolveWaitMaxSeconds (0.5 ms) so impatient slots fire solo keep_verify.
                    std::this_thread::sleep_for(3ms);
                    LogitRows f;
                    f.rows = 1;
                    f.row = 8;
                    f.full.assign(8, 1.0f);
                    leave();
                    return f;
                };
                out.push_back(std::move(lr));
            }
            leave();
            return out;
        }
        void keep_verify(int, int64_t, int32_t) override {
            enter();
            resolve_calls.fetch_add(1);
            std::this_thread::sleep_for(1ms);
            leave();
        }
        void keep_verify_batch(const std::vector<VerifyResolve> &runs) override {
            enter();
            resolve_calls.fetch_add((int)runs.size());
            std::this_thread::sleep_for(1ms);
            leave();
        }
        void drop_verify(int) override {
            enter();
            resolve_calls.fetch_add(1);
            std::this_thread::sleep_for(1ms);
            leave();
        }
        bool failed() const override { return broken; }
    };

    GuardBackend be;
    GpuArbiter arb(be);
    within("fallback_row_serialized", 15s, [&] {
        std::vector<std::thread> ths;
        for (int s = 0; s < 4; ++s) {
            ths.emplace_back([&, s] {
                SeqBackend sb(arb, s);
                sb.set_decoding(true);
                for (int rd = 0; rd < 8; ++rd) {
                    std::vector<int32_t> ids = {1, 2, 3, 4};
                    LogitRows lr = sb.forward_verify_rows(ids, 4, true, 8, nullptr);
                    if ((s + rd) % 2 == 0) {
                        LogitRows f = lr.row_of(0);
                        FAF_CHECK(f.rows == 1 && f.cands == 0 && f.full.size() == 8, "fallback row shape");
                        if (rd % 3 == 0) {
                            LogitRows f2 = lr.row_of(2);
                            FAF_CHECK(f2.rows == 1 && f2.cands == 0 && f2.full.size() == 8, "second fallback row shape");
                        }
                    }
                    if (rd % 4 == 3) sb.drop_verify();
                    else sb.keep_verify();
                }
                sb.set_decoding(false);
            });
        }
        for (auto &t : ths) t.join();
    });
    FAF_CHECK(be.fallback_calls.load() > 0 && be.resolve_calls.load() == 32,
              "expected fallback and resolve calls to execute");
    FAF_CHECK(be.max_active.load() == 1, "fallback_row overlapped with another GPU call (max_active=",
              be.max_active.load(), ")");
    std::printf("  [PASS] test_fallback_row_serialized (fallbacks=%d resolves=%d max_active=%d)\n",
                be.fallback_calls.load(), be.resolve_calls.load(), be.max_active.load());
}

void test_logit_masks_slice_row() {
    LogitMasks m;
    m.rows = 3;
    m.words = 1;
    m.bits = {0b0001u, 0b0010u, 0b0100u};
    auto bias = std::make_shared<LogitBias>();
    bias->id = {1};
    bias->v = {2.5f};
    m.bias = bias;

    LogitMasks s1 = m.slice_row(1);
    s1.check(1, 4, "slice_row");
    LogitRows lr = LogitRows::from_full({10.0f, 10.0f, 10.0f, 10.0f}, 4);
    apply_masks(lr, s1);
    FAF_CHECK(lr.full[0] == -std::numeric_limits<float>::infinity() && lr.full[1] == 12.5f &&
                  lr.full[2] == -std::numeric_limits<float>::infinity() &&
                  lr.full[3] == -std::numeric_limits<float>::infinity(),
              "slice_row(1) did not mask/bias row 1 accurately");
    std::printf("  [PASS] test_logit_masks_slice_row\n");
}

void test_kv_pool_exhausted_does_not_poison_siblings() {
    struct ExhaustBackend : FakeBackend {
        bool throw_kv_on_verify = false;
        std::vector<LogitRows> verify_batch(const std::vector<VerifyRun> &runs, bool, int64_t) override {
            if (throw_kv_on_verify) {
                broken = true;
                throw runtime::KvPoolExhaustedError("KV pool exhausted in verify_batch");
            }
            return std::vector<LogitRows>(runs.size());
        }
    };

    ExhaustBackend be;
    GpuArbiter arb(be);
    SeqBackend s0(arb, 0), s1(arb, 1), s2(arb, 2);

    // 1. Recoverable KvPoolExhaustedError in run() must NOT poison sibling slots even if backend reports failed().
    bool caught = false;
    try {
        arb.run(0, GpuArbiter::Kind::Prefill, [&] {
            be.broken = true;
            throw runtime::KvPoolExhaustedError("KV pool exhausted in prefill");
        }, 256);
    } catch (const runtime::KvPoolExhaustedError &) {
        caught = true;
    }
    FAF_CHECK(caught, "expected KvPoolExhaustedError from run()");
    FAF_CHECK(!arb.stale(0) && !arb.stale(1) && !arb.stale(2),
              "KvPoolExhaustedError in run() poisoned slots");
    bool s1_ran = false;
    arb.run(1, GpuArbiter::Kind::Call, [&] { s1_ran = true; });
    FAF_CHECK(s1_ran, "sibling slot 1 did not run after slot 0 KvPoolExhaustedError");

    // 2. Recoverable KvPoolExhaustedError in run_concurrent() must NOT poison sibling slots.
    be.broken = false;
    caught = false;
    try {
        arb.run_concurrent(0, false, [&] {
            be.broken = true;
            throw runtime::KvPoolExhaustedError("KV pool exhausted in run_concurrent");
        });
    } catch (const runtime::KvPoolExhaustedError &) {
        caught = true;
    }
    FAF_CHECK(caught, "expected KvPoolExhaustedError from run_concurrent()");
    FAF_CHECK(!arb.stale(1) && !arb.stale(2), "KvPoolExhaustedError in run_concurrent() poisoned sibling slots");

    // 3. Recoverable KvPoolExhaustedError in verify_batch() must propagate to the member without poisoning siblings.
    be.broken = false;
    be.throw_kv_on_verify = true;
    caught = false;
    try {
        (void)s0.forward_verify_rows({1, 2}, 2, false, 0, nullptr);
    } catch (const runtime::KvPoolExhaustedError &) {
        caught = true;
    }
    FAF_CHECK(caught, "expected KvPoolExhaustedError from verify_batch()");
    FAF_CHECK(!arb.stale(1) && !arb.stale(2), "KvPoolExhaustedError in verify_batch() poisoned sibling slots");

    // 4. A real fatal error with backend failed() MUST still poison sibling slots.
    be.throw_kv_on_verify = false;
    be.broken = false;
    caught = false;
    try {
        arb.run(0, GpuArbiter::Kind::Call, [&] {
            be.broken = true;
            throw std::runtime_error("fatal GPU fault");
        });
    } catch (const std::runtime_error &) {
        caught = true;
    }
    FAF_CHECK(caught, "expected runtime_error from fatal run()");
    FAF_CHECK(arb.stale(1) && arb.stale(2), "fatal error failed to poison sibling slots");
    std::printf("  [PASS] test_kv_pool_exhausted_does_not_poison_siblings\n");
}

}  // namespace

int main(int argc, char **argv) {
    std::printf("Running arbiter prefill tests...\n");
    const std::vector<std::pair<std::string, void (*)()>> tests = {
        {"short_before_long", test_short_before_long},
        {"short_first_without_decoders", test_short_first_without_decoders},
        {"image_rows_count", test_image_rows_count},
        {"ties_round_robin", test_ties_round_robin},
        {"pass_bound", test_pass_bound},
        {"pass_bound_several_waiting", test_pass_bound_several_waiting},
        {"new_request_starts_at_zero", test_new_request_starts_at_zero},
        {"recheck_shared_chunk", test_recheck_shared_chunk},
        {"no_yield_to_a_gated_prefill", test_no_yield_to_a_gated_prefill},
        {"refused_prefill_wakes_the_rest", test_refused_prefill_wakes_the_rest},
        {"short_runs_back_to_back", test_short_runs_back_to_back},
        {"hold_expires_unsignalled", test_hold_expires_unsignalled},
        {"hold_ends_early", test_hold_ends_early},
        {"only_prefills_are_held", test_only_prefills_are_held},
        {"holder_calls_stop_the_hold_clock", test_holder_calls_stop_the_hold_clock},
        {"holder_calls_do_not_extend_the_hold", test_holder_calls_do_not_extend_the_hold},
        {"pass_bound_with_holds", test_pass_bound_with_holds},
        {"no_hold_when_a_turn_is_due", test_no_hold_when_a_turn_is_due},
        {"batched_resolve_wakes_a_prefill", test_batched_resolve_wakes_a_prefill},
        {"stress", test_stress},
        {"group_batchability", test_group_batchability},
        {"mixed_verify_wait", test_mixed_verify_wait},
        {"staggered_verifies_coalesce", test_staggered_verifies_coalesce},
        {"fallback_row_serialized", test_fallback_row_serialized},
        {"logit_masks_slice_row", test_logit_masks_slice_row},
        {"kv_pool_exhausted_does_not_poison_siblings", test_kv_pool_exhausted_does_not_poison_siblings},
    };
    for (const auto &[name, test] : tests) {
        if (argc > 1 && name != argv[1]) continue;
        try {
            test();
        } catch (const std::exception &e) {
            std::printf("  [FAIL] %s: %s\n", name.c_str(), e.what());
            std::fflush(stdout);
            std::_Exit(1);  // the failed test's threads are still queued
        }
    }
    std::printf("All arbiter prefill tests passed!\n");
    return 0;
}
