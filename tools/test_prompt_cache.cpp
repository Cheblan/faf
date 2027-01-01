#include "common/check.hpp"
#include "serve/engine.hpp"
#include "serve/prompt_cache.hpp"
#include "serve/qwen_state.hpp"
#include "serve/server_config.hpp"
#include "serve/token_prefix.hpp"
#include "tools/test_support.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace faf;
namespace fs = std::filesystem;

struct TempDir : test_support::TempDir {
    explicit TempDir(const std::string &tag) : test_support::TempDir("faf_test_pcache", tag) {}
};

std::vector<int32_t> make_tokens(int64_t n, int32_t seed = 100) {
    std::vector<int32_t> t((size_t)n);
    for (int64_t i = 0; i < n; ++i) t[(size_t)i] = seed + (int32_t)i;
    return t;
}

HostBuffer make_state(size_t bytes, uint8_t fill) {
    HostBuffer b(bytes);
    std::memset(b.data(), fill, bytes);
    return b;
}

void test_mtp_override() {
    TempDir dir("mtp");
    const std::string layout = "q8g64";
    const auto original = faf_hash64(layout.data(), layout.size());
    auto key = [&](const char *source, float value, bool mtp = true) {
        std::map<std::string, std::string> meta{{"layout", layout}};
        if (source) meta["mtp_source"] = source;
        FafTensor t;
        t.name = "mtp.pre_fc_norm_hidden.weight";
        t.shape = {1};
        const auto path = dir.path + "/weights.faf";
        FafWriter writer(path, meta, {t});
        writer.write(0, FafRole::Data, &value, sizeof value);
        writer.finish();
        return qwen_state_layout_hash(FafFile(path), mtp);
    };
    const auto a = key("head", 1);
    FAF_CHECK(a != original && a != key("head", 2), "MTP override shares a cache key with different weights");
    FAF_CHECK(a == key("copy", 1), "renaming an identical MTP override changed its key");
    FAF_CHECK(key("head", 1, false) == original && key("checkpoint", 1) == original &&
              key(nullptr, 1) == original && key("", 1) == original, "changed a non-override cache key");
}

void test_token_prefix() {
    for (size_t n : {0, 1, 15, 16, 17, 31, 32, 33, 257}) {
        auto a = make_tokens(n);
        auto b = make_tokens(n + 3);
        FAF_CHECK(common_token_prefix(a, b) == (int64_t)n && common_token_prefix(b, a) == (int64_t)n,
                    "shorter key must bound the prefix at ", n);
        for (size_t i = 0; i < n; ++i) {
            b[i] ^= INT32_MIN;  // a differing high bit, including negative image keys
            FAF_CHECK(common_token_prefix(a, b) == (int64_t)i, "missed mismatch at ", i, " of ", n);
            b[i] = a[i];
        }
    }

    PromptCache::Options opts;
    opts.disk = opts.prefault = false;
    opts.mem_available = [] { return 100ull << 30; };
    PromptCache cache("", 0, "test-prefix", opts);
    const auto prompt = make_tokens(257);
    auto add = [&](int n, int diff) {
        auto key = make_tokens(n);
        key[(size_t)diff] = -1;
        FAF_CHECK(cache.put(key, PromptCache::Kind::System, make_state(256, 1)), "put failed");
    };
    add(200, 32);
    add(201, 32);  // tie: retain the first entry
    add(202, 15);  // token 32 matches, but the earlier mismatch must still count
    auto hit = cache.nearest(prompt);
    FAF_CHECK(hit.common == 32 && hit.tokens == 200, "wrong tie or skipped an earlier mismatch");
    add(258, 257);
    hit = cache.nearest(prompt);
    FAF_CHECK(hit.common == 257 && hit.tokens == 258, "missed longer prefix");

    for (int n : {255, 256})
        FAF_CHECK(cache.put(make_tokens(n), PromptCache::Kind::System, make_state(256, 1)), "put failed");
    FAF_CHECK(cache.best(prompt, 255) == 255 && cache.best(prompt, 256, 255) == 256, "upper bound is inclusive");
    FAF_CHECK(cache.best(prompt, 258, 256) == 0 && cache.best(prompt, 255, 255) == 0, "a tie cannot improve the slot");
    auto changed = prompt;
    changed[0] = -1;
    FAF_CHECK(cache.best(changed, 256, 255) == 0, "a longer entry must still match from token zero");
    std::printf("  [PASS] test_token_prefix\n");
}

// Regression test for Bug #1:
// Base B is evicted from RAM (drop_ram = true) and queued to write_entry(), which fails (EACCES on dir).
// write_entry()'s catch(...) used to call release_locked(B) which cleared B.drop_ram = false, so writer()'s
// catch skipped remove_locked(B), leaving B alive with neither RAM nor disk file while delta D still referenced B.
void test_bug1_write_failure_drops_base_and_delta() {
    TempDir dir("bug1");
    std::atomic<uint64_t> fake_avail{1ull << 30};

    PromptCache::Options opts;
    opts.ram_margin = 100ull << 20;
    opts.idle_seconds = 3600;
    opts.write_gib_per_hour = 0;
    opts.disk_free_margin = 0;
    opts.prefault = false;
    opts.max_spares = 0;
    opts.room_wait_seconds = 0.2;
    opts.mem_available = [&] { return fake_avail.load(); };
    opts.disk_free = [] { return 100ull << 30; };

    PromptCache cache(dir.path, 64ull << 20, "test-fp-bug1", opts);
    const std::vector<int32_t> base_tok = make_tokens(500, 10);
    const std::vector<int32_t> delta_tok = make_tokens(600, 10);  // extends base_tok

    FAF_CHECK(cache.put(base_tok, PromptCache::Kind::System, make_state(256 << 10, 0x11)), "put base failed");
    FAF_CHECK(cache.put(delta_tok, PromptCache::Kind::Turn, make_state(64 << 10, 0x22), false, 500),
                "put delta failed");

    // Make this model's cache subdir read-only so write_entry() fails on open(partial, O_CREAT).
    FAF_CHECK(::chmod(cache.cache_dir().c_str(), 0555) == 0, "chmod 0555 failed");

    // Trigger RAM eviction of base_tok (and/or delta_tok).
    fake_avail.store(50ull << 20);
    (void)cache.make_room_for(128 << 10);
    cache.flush();

    ::chmod(cache.cache_dir().c_str(), 0755);
    fake_avail.store(1ull << 30);

    const PromptCacheStats st = cache.stats();
    FAF_CHECK(st.write_failures >= 1, "expected at least 1 write failure, got ", st.write_failures);
    FAF_CHECK(!cache.contains(base_tok.data(), (int64_t)base_tok.size()),
                "zombie base still in cache after eviction write failure");
    FAF_CHECK(!cache.contains(delta_tok.data(), (int64_t)delta_tok.size()),
                "orphaned delta still in cache after base write failure");

    // Subsequent operations must not crash.
    cache.write_idle();
    cache.flush();
    std::printf("  [PASS] test_bug1_write_failure_drops_base_and_delta\n");
}

// Regression test for Bug #2:
// Base B has drop_ram = true (evicted from RAM while queued/writing) AND readers > 0 (a concurrent with_state
// holds its RAM). Once B finishes writing to disk, disk_room_locked() evicts B's file from disk while B->readers > 0.
// When the reader exits, release_locked(B) must remove B (and cascade to D) instead of dropping RAM and leaving
// a zombie base in entries_.
void test_bug2_disk_evict_with_deferred_drop_ram() {
    TempDir dir("bug2");
    std::atomic<uint64_t> fake_avail{1ull << 30};

    PromptCache::Options opts;
    opts.ram_margin = 100ull << 20;
    opts.idle_seconds = 0.02;
    opts.write_gib_per_hour = 0;
    opts.disk_free_margin = 0;
    opts.prefault = false;
    opts.max_spares = 0;
    opts.room_wait_seconds = 0.05;
    opts.mem_available = [&] { return fake_avail.load(); };
    opts.disk_free = [] { return 100ull << 30; };

    // Small 2.2 MiB disk cap so a newer 1.2 MiB entry evicts B (1 MiB) from disk.
    PromptCache cache(dir.path, (2200ull << 10), "test-fp-bug2", opts);

    // Slow entry S_slow (1.5 MiB) queued ahead of B keeps the writer busy while we pin B in with_state().
    // Wait: S_slow would also consume disk cap, so keep S_slow smaller or let S_slow be 1 MiB and B be 1 MiB,
    // and let X be 1.5 MiB so X evicts both S_slow and B!
    const std::vector<int32_t> slow_tok = make_tokens(400, 10000);
    const std::vector<int32_t> base_tok = make_tokens(500, 10);
    const std::vector<int32_t> delta_tok = make_tokens(600, 10);
    const std::vector<int32_t> newer_tok = make_tokens(700, 20000);

    FAF_CHECK(cache.put(slow_tok, PromptCache::Kind::System, make_state(1 << 20, 0x01)), "put slow failed");
    FAF_CHECK(cache.put(base_tok, PromptCache::Kind::System, make_state(1 << 20, 0x11)), "put base failed");
    FAF_CHECK(cache.put(delta_tok, PromptCache::Kind::Turn, make_state(128 << 10, 0x22), false, 500),
                "put delta failed");

    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    cache.write_idle();  // queues slow_tok, base_tok, delta_tok

    bool hit = cache.with_state(base_tok, (int64_t)base_tok.size(), [&](const HostBuffer &, int64_t, int64_t) {
        // B is now pinned with readers >= 1. Mark B for drop_ram while it's queued/writing, then flush to disk.
        fake_avail.store(50ull << 20);
        (void)cache.make_room_for(64 << 10);
        cache.flush();
        fake_avail.store(1ull << 30);

        // Now put a newer 1.5 MiB entry and write it to disk, forcing disk_room_locked to evict B.
        FAF_CHECK(cache.put(newer_tok, PromptCache::Kind::System, make_state(1536 << 10, 0x33)), "put newer failed");
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        cache.write_idle();
        cache.flush();
    });
    FAF_CHECK(hit, "expected with_state(base_tok) to hit");

    // Regardless of whether B was still queued when make_room_for ran or was evicted directly,
    // B must never be left in a zombie state (neither in RAM nor on disk) with D still in the cache.
    const bool has_b = cache.contains(base_tok.data(), (int64_t)base_tok.size());
    const bool has_d = cache.contains(delta_tok.data(), (int64_t)delta_tok.size());
    if (has_b) {
        FAF_CHECK(cache.in_ram(base_tok.data(), (int64_t)base_tok.size()) ||
                        cache.on_disk(base_tok.data(), (int64_t)base_tok.size()),
                    "zombie base left in cache after reader release");
    } else {
        FAF_CHECK(!has_d, "orphaned delta left in cache after base removal");
    }
    cache.write_idle();
    cache.flush();
    std::printf("  [PASS] test_bug2_disk_evict_with_deferred_drop_ram\n");
}

void test_ram_only_mode() {
    std::atomic<uint64_t> fake_avail{1ull << 30};

    PromptCache::Options opts;
    opts.disk = false;
    opts.ram_margin = 100ull << 20;
    opts.idle_seconds = 0.01;
    opts.prefault = false;
    opts.max_spares = 0;
    opts.room_wait_seconds = 0.05;
    opts.mem_available = [&] { return fake_avail.load(); };

    // Empty dir and 0 max_bytes must be accepted in RAM-only mode without touching any filesystem.
    PromptCache cache("", 0, "test-fp-ram", opts);
    const std::vector<int32_t> base_tok = make_tokens(500, 10);
    const std::vector<int32_t> delta_tok = make_tokens(600, 10);

    FAF_CHECK(cache.put(base_tok, PromptCache::Kind::System, make_state(256 << 10, 0x11)), "put base failed");
    FAF_CHECK(cache.put(delta_tok, PromptCache::Kind::Turn, make_state(64 << 10, 0x22), false, 500),
                "put delta failed");

    bool from_ram = false;
    bool hit = cache.with_state(delta_tok, (int64_t)delta_tok.size(),
                                [&](const HostBuffer &, int64_t, int64_t) {}, &from_ram);
    FAF_CHECK(hit && from_ram, "expected RAM hit in RAM-only mode");

    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    cache.write_idle();
    cache.flush();
    PromptCacheStats st = cache.stats();
    FAF_CHECK(st.writes == 0 && st.disk_entries == 0 && st.bytes == 0,
                "RAM-only mode must never write to disk");

    // Evict from RAM under memory pressure -> dropped cleanly without disk writes.
    fake_avail.store(50ull << 20);
    (void)cache.make_room_for(64 << 10);
    cache.flush();
    st = cache.stats();
    FAF_CHECK(st.ram_only_dropped >= 1 && st.writes == 0,
                "RAM-only eviction should drop entries without disk writes");
    std::printf("  [PASS] test_ram_only_mode\n");
}

void test_evict_only_mode() {
    TempDir dir("evict_only");
    std::atomic<uint64_t> fake_avail{1ull << 30};

    PromptCache::Options opts;
    opts.disk = true;
    opts.ram_margin = 100ull << 20;
    opts.idle_seconds = 0;  // evict-only: never write on idle timer
    opts.write_gib_per_hour = 0;
    opts.disk_free_margin = 0;
    opts.prefault = false;
    opts.max_spares = 0;
    opts.room_wait_seconds = 0.5;
    opts.mem_available = [&] { return fake_avail.load(); };
    opts.disk_free = [] { return 100ull << 30; };

    PromptCache cache(dir.path, 64ull << 20, "test-fp-evict-only", opts);
    const std::vector<int32_t> tok = make_tokens(500, 77);
    FAF_CHECK(cache.put(tok, PromptCache::Kind::System, make_state(256 << 10, 0x44)), "put failed");

    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    cache.write_idle();
    cache.flush();
    FAF_CHECK(cache.stats().writes == 0 && !cache.on_disk(tok.data(), (int64_t)tok.size()),
                "evict-only mode must not write on idle");

    fake_avail.store(50ull << 20);
    (void)cache.make_room_for(64 << 10);
    cache.flush();
    const PromptCacheStats st = cache.stats();
    FAF_CHECK(st.writes_evict >= 1 && cache.on_disk(tok.data(), (int64_t)tok.size()),
                "evict-only mode must write on RAM eviction");
    std::printf("  [PASS] test_evict_only_mode\n");
}

void test_config_options() {
    ServerSettings s(faf_server_options("/tmp/models"));
    FAF_CHECK(s.text("prompt-cache") == "on", "default prompt-cache should be 'on'");
    FAF_CHECK(s.number("prompt-cache-idle-s") == 0.0, "default prompt-cache-idle-s should be 0 (evict-only)");

    s.load({"--prompt-cache", "ram", "--prompt-cache-idle-s", "300"});
    FAF_CHECK(s.text("prompt-cache") == "ram", "expected prompt-cache=ram");
    FAF_CHECK(s.number("prompt-cache-idle-s") == 300.0, "expected prompt-cache-idle-s=300");
    std::printf("  [PASS] test_config_options\n");
}

void test_slot_lru_scoring() {
    // 1. Small 16k (idle 20s, heat 1) vs large 500k (idle 60s, heat 1): 16k has higher eff_idle -> evicted first.
    const double s_16k = slot_evict_effective_idle(20.0, 16384, 1.0);
    const double s_500k = slot_evict_effective_idle(60.0, 500000, 1.0);
    FAF_CHECK(s_16k > s_500k, "16k idle 20s should evict before 500k idle 60s");

    // 2. 3x 500k (idle 120s, heat 1) vs active 250k (idle 30s, heat 6): 500k evicted first.
    const double s_500k_120 = slot_evict_effective_idle(120.0, 500000, 1.0);
    const double s_250k_hot = slot_evict_effective_idle(30.0, 250000, 6.0);
    FAF_CHECK(s_500k_120 > s_250k_hot, "stale 500k should evict before active hot 250k");

    // 3. Anti-stickiness: abandoned hot 250k (idle 900s, heat 10) vs fresh 32k (idle 60s, heat 1): 250k evicted first.
    const double s_250k_abandoned = slot_evict_effective_idle(900.0, 250000, 10.0);
    const double s_32k_fresh = slot_evict_effective_idle(60.0, 32768, 1.0);
    FAF_CHECK(s_250k_abandoned > s_32k_fresh, "abandoned hot 250k must not stick forever");

    // 4. Equal freshness & heat: 250k vs 500k (both idle 30s, heat 3): 250k evicted first.
    const double s_250k_eq = slot_evict_effective_idle(30.0, 250000, 3.0);
    const double s_500k_eq = slot_evict_effective_idle(30.0, 500000, 3.0);
    FAF_CHECK(s_250k_eq > s_500k_eq, "equal freshness & heat should evict smaller 250k before 500k");
    std::printf("  [PASS] test_slot_lru_scoring\n");
}

void test_ram_only_evicts_turn_before_system() {
    PromptCache::Options opts;
    opts.disk = opts.prefault = false;
    opts.ram_margin = 500ull << 20;
    opts.ram_watch_headroom = 0;
    opts.room_wait_seconds = 0;
    opts.mem_available = [] { return 502ull << 20; };

    PromptCache cache("", 0, "test-fp-turn-vs-sys", opts);
    const std::vector<int32_t> sys_tok = make_tokens(200, 1);
    std::vector<int32_t> turn_tok = sys_tok;
    for (int i = 0; i < 40; ++i) turn_tok.push_back(1000 + i);

    FAF_CHECK(cache.put(sys_tok, PromptCache::Kind::System, make_state(1 << 20, 0x11)), "put sys failed");
    FAF_CHECK(cache.put(turn_tok, PromptCache::Kind::Turn, make_state(4 << 20, 0x22)), "put turn failed");

    // A 4 MiB reservation is 2 MiB over budget. Force one eviction pass before
    // either lookup refreshes the older system entry. No spare can cover the deficit.
    (void)cache.make_room_for(4ull << 20);
    FAF_CHECK(cache.stats().ram_evicted == 1, "expected exactly one eviction");

    bool sys_hit = cache.with_state(sys_tok, (int64_t)sys_tok.size(), [&](const HostBuffer &) {});
    bool turn_hit = cache.with_state(turn_tok, (int64_t)turn_tok.size(), [&](const HostBuffer &) {});
    FAF_CHECK(sys_hit, "System entry must survive RAM pressure while Turn is evicted first");
    FAF_CHECK(!turn_hit, "Turn entry should have been evicted first");
    std::printf("  [PASS] test_ram_only_evicts_turn_before_system\n");
}

void test_write_fail_sets_no_room() {
    if (::geteuid() == 0) {
        std::printf("  [SKIP] test_write_fail_sets_no_room (running as root)\n");
        return;
    }
    TempDir dir("noroom");
    std::atomic<uint64_t> fake_avail{2ull << 30};
    PromptCache::Options opts;
    opts.disk = true;
    opts.idle_seconds = 0.01;
    opts.ram_margin = 100ull << 20;
    opts.disk_free_margin = 1ull << 20;
    opts.mem_available = [&] { return fake_avail.load(); };
    opts.disk_free = [] { return 10ull << 30; };

    PromptCache cache(dir.path, 64ull << 20, "test-fp-noroom", opts);
    const std::vector<int32_t> tok = make_tokens(300, 55);
    FAF_CHECK(cache.put(tok, PromptCache::Kind::System, make_state(256 << 10, 0x33)), "put failed");

    FAF_CHECK(::chmod(cache.cache_dir().c_str(), 0555) == 0, "chmod failed");
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    cache.write_idle();
    cache.flush();
    const int64_t fails_after_first = cache.stats().write_failures;
    FAF_CHECK(fails_after_first == 1, "expected 1 write failure on read-only dir");

    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    cache.write_idle();
    cache.flush();
    FAF_CHECK(cache.stats().write_failures == fails_after_first,
                "failed write must mark no_room=true so idle scan does not retry endlessly");
    ::chmod(cache.cache_dir().c_str(), 0755);
    std::printf("  [PASS] test_write_fail_sets_no_room\n");
}

void test_readonly_dir_fails_fast() {
    if (::geteuid() == 0) {
        std::printf("  [SKIP] test_readonly_dir_fails_fast (running as root)\n");
        return;
    }
    TempDir dir("roprobe");
    FAF_CHECK(::chmod(dir.path.c_str(), 0555) == 0, "chmod failed");
    PromptCache::Options opts;
    opts.disk = true;
    opts.mem_available = [] { return 2ull << 30; };
    opts.disk_free = [] { return 10ull << 30; };

    bool threw = false;
    try {
        PromptCache cache(dir.path, 64ull << 20, "test-fp-ro", opts);
    } catch (const std::exception &ex) {
        threw = std::string(ex.what()).find("not writable") != std::string::npos;
    }
    bool threw_child = false;
    try {
        PromptCache::probe_dir_writable(dir.path + "/nested/child");
    } catch (const std::exception &ex) {
        threw_child = std::string(ex.what()).find("not writable") != std::string::npos;
    }
    ::chmod(dir.path.c_str(), 0755);
    FAF_CHECK(threw, "PromptCache ctor must throw with 'not writable' on read-only dir");
    FAF_CHECK(threw_child, "PromptCache::probe_dir_writable must throw with 'not writable' on read-only parent");
    std::printf("  [PASS] test_readonly_dir_fails_fast\n");
}

void test_prefault_watch_margin_no_oscillation() {
    PromptCache::Options opts;
    opts.disk = false;
    opts.ram_tier = true;
    opts.ram_margin = 2ull << 30;
    opts.ram_watch_seconds = 0.02;
    opts.ram_watch_headroom = 1ull << 30;
    opts.prefault = true;
    opts.max_spares = 2;
    opts.mem_available = [] { return 4500ull << 20; };

    PromptCache cache("", 1ull << 30, "test-fp-osc", opts);
    FAF_CHECK(cache.put(make_tokens(100, 77), PromptCache::Kind::Turn, make_state(4 << 20, 0x44), true),
                "put failed");
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    const int64_t pref = cache.stats().prefaulted;
    FAF_CHECK(pref <= 2, "prefault must not oscillate with watch_margin (prefaulted=", pref, ")");
    std::printf("  [PASS] test_prefault_watch_margin_no_oscillation (prefaulted=%lld)\n", (long long)pref);
}

void test_heat_cap_and_bonus_scale() {
    FAF_CHECK(kSlotLruHeatCap == 8.0, "expected kSlotLruHeatCap == 8.0");
    const double eff_full = slot_evict_effective_idle(100.0, 131072, 8.0, nullptr, 1.0);
    const double eff_disk = slot_evict_effective_idle(100.0, 131072, 8.0, nullptr, 0.2);
    const double bonus_full = 100.0 - eff_full;
    const double bonus_disk = 100.0 - eff_disk;
    FAF_CHECK(std::abs(bonus_disk - 0.2 * bonus_full) < 1e-9, "bonus_scale=0.2 must scale total bonus by 0.2");
    const double finished_subagent = slot_evict_effective_idle(30.0, 125000, 0.0, nullptr, 1.0);
    const double active_main = slot_evict_effective_idle(30.0, 84000, kSlotLruHeatCap, nullptr, 1.0);
    FAF_CHECK(finished_subagent > active_main,
                "finished subagent (heat=0) must have higher eff_idle than hot active main agent");
    std::printf("  [PASS] test_heat_cap_and_bonus_scale\n");
}

void set_file_mtime(const std::string &path, time_t sec) {
    struct timespec ts[2] = {{sec, 0}, {sec, 0}};
    FAF_CHECK(::utimensat(AT_FDCWD, path.c_str(), ts, 0) == 0, "utimensat failed on ", path);
}

void write_dummy_file(const std::string &path, size_t bytes, uint8_t fill = 0x5a) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    FAF_CHECK((bool)out, "failed to create dummy file ", path);
    std::vector<char> buf(bytes, (char)fill);
    out.write(buf.data(), (std::streamsize)buf.size());
    out.close();
    FAF_CHECK((bool)out, "failed to write dummy file ", path);
}

void test_shared_subdirs_preserve_and_lru_evict() {
    TempDir dir("subdirs");
    PromptCache::Options opts;
    opts.disk = true;
    opts.ram_margin = 100ull << 20;
    opts.idle_seconds = 0.01;
    opts.write_gib_per_hour = 0;
    opts.disk_free_margin = 0;
    opts.prefault = false;
    opts.max_spares = 0;
    opts.mem_available = [] { return 2ull << 30; };
    opts.disk_free = [] { return 100ull << 30; };

    const std::string fp_a = "qwen4exp-state-v2 srcA layout-1111 bf16 L48 mtp";
    const std::string fp_b = "mistral5-state-v1 near-native w-2222 bf16 kv-bf16 B40";
    const std::vector<int32_t> tok_a = make_tokens(300, 1000);
    const std::vector<int32_t> tok_b = make_tokens(300, 2000);
    const std::vector<int32_t> tok_b2 = make_tokens(300, 3000);

    std::string dir_a, dir_b, file_a;
    {
        PromptCache cache_a(dir.path, 4ull << 20, fp_a, opts);
        dir_a = cache_a.cache_dir();
        FAF_CHECK(cache_a.dir() == dir.path, "dir() must return configured root");
        FAF_CHECK(fs::path(dir_a).parent_path() == fs::path(dir.path), "cache_dir() must live inside root");
        FAF_CHECK(fs::path(dir_a).filename().string().find("qwen4exp-state-v2-srcA-") == 0,
                  "unexpected subdir name: ", dir_a);
        FAF_CHECK(cache_a.put(tok_a, PromptCache::Kind::System, make_state(1 << 20, 0xaa)), "put A failed");
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
        cache_a.write_idle();
        cache_a.flush();
        FAF_CHECK(cache_a.on_disk(tok_a.data(), (int64_t)tok_a.size()), "A must be flushed to disk");
        for (const auto &de : fs::directory_iterator(dir_a)) {
            if (de.path().extension() == ".pcache") file_a = de.path().string();
        }
        FAF_CHECK(!file_a.empty(), "expected .pcache file inside model A subdir");
    }

    // Drop a live-looking .partial inside model A's subdir + a legacy root .pcache file + a corrupt file inside B's subdir.
    const std::string partial_a = dir_a + "/inflight.pcache.partial";
    write_dummy_file(partial_a, 4096, 0x11);
    const std::string legacy_root = dir.path + "/legacy-old.pcache";
    write_dummy_file(legacy_root, 1 << 20, 0x22);
    const time_t now_t = std::time(nullptr);
    set_file_mtime(legacy_root, now_t - 600);  // oldest
    set_file_mtime(file_a, now_t - 300);       // newer than legacy

    // Model B starts with 4 MiB cap: A (1 MiB) + legacy (1 MiB) = 2 MiB <= 4 MiB -> NOTHING wiped!
    {
        PromptCache cache_b(dir.path, 4ull << 20, fp_b, opts);
        dir_b = cache_b.cache_dir();
        FAF_CHECK(dir_b != dir_a, "distinct fingerprints must use distinct subdirs");
        FAF_CHECK(fs::path(dir_b).filename().string().find("mistral5-state-v1-near-native-") == 0,
                  "unexpected subdir name: ", dir_b);
        const PromptCacheStats st0 = cache_b.stats();
        FAF_CHECK(st0.invalid == 0, "other models' caches must never be counted as invalid");
        FAF_CHECK(st0.foreign_entries == 2, "expected 2 foreign entries (model A + legacy root), got ", st0.foreign_entries);
        FAF_CHECK(fs::exists(file_a), "model A .pcache must survive model B startup under cap");
        FAF_CHECK(fs::exists(legacy_root), "legacy root .pcache must survive model B startup under cap");
        FAF_CHECK(fs::exists(partial_a), ".partial in sibling subdir must never be deleted by another model");

        // Write 1.2 MiB into B: total ~3.2 MiB <= 4 MiB -> still preserves both foreign entries.
        FAF_CHECK(cache_b.put(tok_b, PromptCache::Kind::System, make_state(1200 << 10, 0xbb)), "put B failed");
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
        cache_b.write_idle();
        cache_b.flush();
        FAF_CHECK(fs::exists(legacy_root) && fs::exists(file_a), "foreign entries must stay while total <= cap");

        // Write another 1.2 MiB into B: total ~4.4 MiB > 4 MiB -> MUST evict oldest foreign entry (legacy_root) first,
        // keeping newer model A entry intact!
        FAF_CHECK(cache_b.put(tok_b2, PromptCache::Kind::System, make_state(1200 << 10, 0xcc)), "put B2 failed");
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
        cache_b.write_idle();
        cache_b.flush();
        FAF_CHECK(!fs::exists(legacy_root), "oldest foreign entry (legacy_root) must be evicted over cap");
        FAF_CHECK(fs::exists(file_a), "newer foreign entry (model A) must survive when evicting legacy suffices");
        FAF_CHECK(fs::exists(partial_a), "sibling .partial must remain untouched");
    }

    // Corrupt file inside model A's OWN subdir must still be dropped and counted in invalid.
    const std::string corrupt_a = dir_a + "/corrupt.pcache";
    write_dummy_file(corrupt_a, 8192, 0xde);
    {
        PromptCache cache_a2(dir.path, 4ull << 20, fp_a, opts);
        FAF_CHECK(!fs::exists(corrupt_a), "corrupt .pcache in own subdir must be dropped");
        FAF_CHECK(cache_a2.stats().invalid == 1, "expected stats.invalid == 1 for own corrupt file");
        FAF_CHECK(cache_a2.on_disk(tok_a.data(), (int64_t)tok_a.size()),
                  "model A's valid cache must still be intact after switching to B and back");
        FAF_CHECK(cache_a2.stats().foreign_entries == 2, "model B's 2 entries must be preserved");
    }

    // Tight cap on startup: 1.5 MiB cap with A (1 MiB, oldest) + B (2.4 MiB) -> evicts A's file, leaves sibling .partial
    // (so dir_a is not empty and stays intact for partial). Remove partial first to test empty subdir cleanup.
    fs::remove(partial_a);
    set_file_mtime(file_a, now_t - 900);
    {
        PromptCache cache_b2(dir.path, 3ull << 20, fp_b, opts);
        FAF_CHECK(!fs::exists(file_a), "oldest foreign entry (model A) must be evicted at startup over 3 MiB cap");
        FAF_CHECK(!fs::exists(dir_a), "emptied sibling subdir must be cleaned up after last .pcache eviction");
        FAF_CHECK(cache_b2.on_disk(tok_b.data(), (int64_t)tok_b.size()) &&
                      cache_b2.on_disk(tok_b2.data(), (int64_t)tok_b2.size()),
                  "newer model B entries must remain intact");
    }

    std::printf("  [PASS] test_shared_subdirs_preserve_and_lru_evict\n");
}

}  // namespace

int main() {
    std::printf("Running prompt cache & slot LRU tests...\n");
    test_mtp_override();
    test_token_prefix();
    test_bug1_write_failure_drops_base_and_delta();
    test_bug2_disk_evict_with_deferred_drop_ram();
    test_ram_only_mode();
    test_evict_only_mode();
    test_config_options();
    test_slot_lru_scoring();
    test_heat_cap_and_bonus_scale();
    test_ram_only_evicts_turn_before_system();
    test_write_fail_sets_no_room();
    test_readonly_dir_fails_fast();
    test_prefault_watch_margin_no_oscillation();
    test_shared_subdirs_preserve_and_lru_evict();
    std::printf("All prompt cache & slot LRU tests passed!\n");
    return 0;
}
