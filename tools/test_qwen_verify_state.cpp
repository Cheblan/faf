// Weight-free checks of Qwen partial verify resolution using the runtime's paged BF16 kernels.
#include "common/check.hpp"
#include "runtime/qwen_tail_replay.hpp"
#include "kernels/kv8.hpp"
#include "kernels/qsa_indexer.hpp"
#include "runtime/kv_session_helpers.hpp"

#include <cstdint>
#include <cstdio>
#include <exception>
#include <vector>

using namespace faf;
using namespace faf::kernels;

namespace {

DeviceBuffer<uint16_t> words(size_t count, size_t seed) {
    std::vector<uint16_t> data(count);
    for (size_t i = 0; i < count; ++i) data[i] = (uint16_t)(0x3d80 + (i * 13 + i / 17 + seed) % 512);
    return DeviceBuffer<uint16_t>::from_host(data, "BF16 rows");
}

void tails(bool batched) {
    constexpr int W = 32, stride = 2 * W, capacity = 256, blocks = 64;
    constexpr Act act = Act::BF16;
    constexpr struct { int pos, verify, keep; } cases[] = {
        {0, 2, 1}, {9, 2, 1}, {10, 2, 1}, {11, 3, 2}, {30, 2, 1}, {31, 4, 2}, {8, 15, 10}, {254, 3, 2},
    };
    constexpr int n = sizeof(cases) / sizeof(cases[0]);
    constexpr int q_words = 3 * W, tail_words = q_words + 2 * 32 * W;
    constexpr int key_bytes = blocks * W * sizeof(uint16_t);
    const int64_t page_bytes = key_bytes + kv8_bytes(capacity, W);
    auto raw = words(n * 48 * stride, 25);
    auto old = words(n * tail_words, 139);
    auto norm = DeviceBuffer<float>::from_host(std::vector<float>(W, 1.f), "norm");
    auto inv = DeviceBuffer<float>::from_host(std::vector<float>(W / 2, 0.03f), "inverse frequency");
    const int qstride = batched ? stride : W;  // MTP projection slice or compact trunk rows
    auto bt = DeviceBuffer<int32_t>::from_host({13, 0, 2, 4, 1, 3, 5, 15, 12, 11, 10, 9, 8, 7, 6, 14}, "block table");
    auto err = DeviceBuffer<uint32_t>::from_host({0, 0, 0}, "KV8 errors");

    std::vector<uint16_t> ref_tail, ref_next;
    std::vector<uint8_t> ref_kept_pages, ref_pages;
    // Always replay, filter only, filter and batch, then exercise empty/singleton/mixed leftovers.
    for (int mode : {0, 1, 2, 3}) {
        auto pages = DeviceBuffer<uint8_t>::from_host(std::vector<uint8_t>(2 * n * page_bytes), "pages");
        auto tail = DeviceBuffer<uint16_t>::from_host(std::vector<uint16_t>(n * tail_words), "verify tail");
        auto next = DeviceBuffer<uint16_t>::from_host(std::vector<uint16_t>(n * tail_words), "next tail");
        QsaBlockKeysRun q[n];
        Kv8CommitRun kv[n];
        auto scalar = [&](int i, int p, int rows, uint16_t *src, uint16_t *in, uint16_t *out) {
            qsa_block_keys(src, qstride, rows, p, in, out, W, norm.get(), 1e-5f, inv.get(), W, pages.get(),
                           blocks, act, nullptr, 1.f, {}, i, bt.get() + 2 * i, page_bytes);
            kv8_commit(src, src + W, stride, rows, p, in + q_words, out + q_words, pages.get() + key_bytes,
                       capacity, W, act, err.get(), nullptr, bt.get() + 2 * i, page_bytes);
        };
        for (int i = 0; i < n; ++i) {
            const auto [p, rows, keep] = cases[i];
            auto *src = raw.get() + i * 48 * stride;
            auto *in = old.get() + i * tail_words;
            auto *out = tail.get() + i * tail_words;
            if (batched) {
                q[i] = {src, in, out, bt.get() + 2 * i, rows, p, i};
                kv[i] = {src, src + W, in + q_words, out + q_words, bt.get() + 2 * i, rows, p};
            } else {
                scalar(i, p, rows, src, in, out);
            }
        }
        if (batched) {
            qsa_block_keys_batch(q, n, qstride, W, norm.get(), 1e-5f, inv.get(), W, pages.get(), blocks,
                                 act, nullptr, 1.f, page_bytes);
            kv8_commit_batch(kv, n, stride, pages.get() + key_bytes, capacity, W, act, err.get(), nullptr, page_bytes);
        }
        runtime::QwenTailReplay replay(mode >= 2);
        struct Group { int last, nq, nk; };
        constexpr Group groups[] = {{1, 0, 0}, {2, 1, 0}, {4, 2, 1}, {7, 3, 2}};
        int group = 0;
        for (int i = 0; i < n; ++i) {
            const auto [p, rows, keep] = cases[i];
            auto *src = raw.get() + i * 48 * stride;
            auto *out = tail.get() + i * tail_words;
            auto *in = old.get() + i * tail_words;
            if (mode == 0) {
                scalar(i, p, keep, src, in, out);
                continue;
            }
            replay.add_qsa(rows, {src, in, out, bt.get() + 2 * i, keep, p, i});
            replay.add_kv8(rows, {src, src + W, in + q_words, out + q_words, bt.get() + 2 * i, keep, p});
            const auto [last, nq, nk] = mode == 3 ? groups[group] : Group{n - 1, 6, 3};
            if (i != last) continue;
            ++group;
            FAF_CHECK(replay.nq == nq && replay.nk == nk, "unexpected compacted replay counts");
            FAF_CHECK(replay.flush_qsa(qstride, W, norm.get(), 1e-5f, inv.get(), W, pages.get(), 1.f,
                                       page_bytes, nullptr) == (mode >= 2 && nq > 1), "wrong QSA replay path");
            FAF_CHECK(replay.flush_kv8(W, pages.get() + key_bytes, err.get(), page_bytes, nullptr) ==
                          (mode >= 2 && nk > 1), "wrong KV8 replay path");
        }
        if (mode == 0) ref_kept_pages = pages.to_host();
        else FAF_CHECK(pages.to_host() == ref_kept_pages, "partial page mismatch, batched=", batched);
        // Continue with different rows, consuming both live tails and overwriting rejected groups.
        for (int i = 0; i < n; ++i) {
            const auto [p, rows, keep] = cases[i];
            auto *src = raw.get() + i * 48 * stride;
            auto *out = tail.get() + i * tail_words;
            scalar(i, p + keep, 32, src + rows * stride, out, next.get() + i * tail_words);
        }
        if (mode == 0) {
            ref_tail = tail.to_host();
            ref_next = next.to_host();
            ref_pages = pages.to_host();
        } else {
            FAF_CHECK(tail.to_host() == ref_tail, "partial tail mismatch, batched=", batched);
            FAF_CHECK(next.to_host() == ref_next, "continued tail mismatch, batched=", batched);
            FAF_CHECK(pages.to_host() == ref_pages, "continued page mismatch, batched=", batched);
        }
        report_kv8_error(err.to_host().data(), "verify state");
    }
}

}  // namespace

int main() {
    try {
        for (int group : {4, 32})
            for (int p = 0; p < 2 * group; ++p)
                for (int rows = 2; rows <= 64; ++rows)
                    FAF_CHECK(runtime::kv_verify_reuse_tail(p, rows, group) == (p / group == (p + rows) / group),
                              "tail boundary mismatch at ", p, " + ", rows, ", group ", group);
        tails(false);
        tails(true);
        std::puts("PASS: Qwen scalar and batched verify tails and continuation are bit-identical");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
