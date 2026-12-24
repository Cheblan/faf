// Mistral 5 Nano's sparse attention at decode and verify sizes: the shipped kernels against the tiled ones
// (FAF_DSA_TILED=1), by cache format, context length and rows.
//
// The dsa_dec line of test_mistral5_kernels times one row over a BF16 cache of zeros that never leaves the GPU's
// caches. A forward has it harder: the default cache is KV8 behind a page table, the expert weights read since the last
// token have pushed it out to DRAM, and the picks are scattered. So a time here is one pass over 8 layers, each with
// its own cache, after a copy large enough to empty the GPU's caches. The picks come in runs of two rows, touch as many
// 32-row groups and share as many keys between rows as those of the first sparse layer on two long coding prompts.
//
// Every shape also compares the results of both, FP32 partials included, bit for bit.
// Run: bench_dsa_tiled [rounds = 9] [longest context = 65536] [most rows = 16]

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/attention_mqa.hpp"
#include "kernels/attention_mqa_tiled.hpp"
#include "kernels/kv8.hpp"
#include "runtime/device_buffer.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace faf;
using namespace faf::kernels;

namespace {

constexpr int64_t H = 16, D = 256, P = 256, kTopk = 2048, kLayers = 8, kMaxRows = 16;

struct Context {
    int64_t len;
    int64_t groups;   // 32-row groups the picks of a row touch; 0: no more than topk keys, all are read
    double distinct;  // keys that many rows can pick from, over topk
};
constexpr Context kContexts[] = {{64, 0, 0},          {512, 0, 0},          {2048, 0, 0},
                                 {4096, 116, 1.45}, {16384, 340, 2.75}, {65536, 570, 3.8}};

struct Times {
    double median, lo, hi;
};
Times times(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return {v[v.size() / 2], v.front(), v.back()};
}

std::vector<int32_t> make_picks(const Context &c, std::mt19937 &rng) {
    std::vector<int32_t> picks(kMaxRows * kTopk, -1);
    if (c.groups == 0) return picks;
    std::vector<int32_t> group(c.len / 32 - 1), pairs;
    std::iota(group.begin(), group.end(), 0);
    std::shuffle(group.begin(), group.end(), rng);
    for (int64_t g = 0; g < c.groups; ++g)
        for (int i = 0; i < 16; ++i) pairs.push_back(group[g] * 32 + 2 * i);
    std::shuffle(pairs.begin(), pairs.end(), rng);
    pairs.resize(static_cast<size_t>(c.distinct * kTopk / 2));
    for (int64_t t = 0; t < kMaxRows; ++t) {
        std::shuffle(pairs.begin(), pairs.end(), rng);
        int32_t *row = &picks[t * kTopk];
        for (int64_t i = 0; i < kTopk / 2; ++i) row[2 * i] = pairs[i], row[2 * i + 1] = pairs[i] + 1;
        std::sort(row, row + kTopk);
        row[kTopk - 1] = static_cast<int32_t>(c.len - 1 + t);  // the row itself
    }
    return picks;
}

}  // namespace

int main(int argc, char **argv) {
    try {
        const int rounds = argc > 1 ? std::atoi(argv[1]) : 9;
        const int64_t max_len = argc > 2 ? std::atoll(argv[2]) : 65536, max_rows = argc > 3 ? std::atoll(argv[3]) : 16;
        FAF_CHECK(rounds > 0, "rounds must be positive");
        hipStream_t stream = nullptr;
        FAF_HIP_CHECK(hipStreamCreate(&stream), "stream");
        std::mt19937 rng(2048);
        std::uniform_real_distribution<float> u(-1.25f, 1.25f);
        const auto bf16 = [&] {
            const float x = u(rng);
            uint32_t b;
            std::memcpy(&b, &x, 4);
            return static_cast<uint16_t>((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
        };

        // One page of all layers in each format, copied to every page; the page table is a random order.
        const int64_t pages = max_len / P + 1;
        const int64_t layer8 = static_cast<int64_t>(kv8_bytes(P, D)), layer16 = 2 * P * D * 2;
        const int64_t stride8 = kLayers * layer8, stride16 = kLayers * layer16;
        std::vector<uint8_t> page8(stride8);
        std::vector<uint16_t> page16(stride16 / 2);
        for (auto &b : page8) b = static_cast<uint8_t>(rng());
        for (int64_t l = 0; l < kLayers; ++l) {  // params: scale 0.01, zero -1.25 (fp16)
            const std::vector<uint32_t> k(P / kKv8Group * D, 0xbd00211fu), v(P * D / kKv8Block, 0xbd00211fu);
            std::memcpy(&page8[l * layer8 + P * D], k.data(), k.size() * 4);
            std::memcpy(&page8[(l + 1) * layer8 - static_cast<int64_t>(v.size()) * 4], v.data(), v.size() * 4);
        }
        for (auto &x : page16) x = bf16();
        DeviceBuffer<uint8_t> pool8(pages * stride8, "kv8 pool"), pool16(pages * stride16, "bf16 pool");
        FAF_HIP_CHECK(hipMemcpy(pool8.get(), page8.data(), stride8, hipMemcpyHostToDevice), "page8");
        FAF_HIP_CHECK(hipMemcpy(pool16.get(), page16.data(), stride16, hipMemcpyHostToDevice), "page16");
        const auto copy = [&](uint8_t *to, const uint8_t *from, size_t bytes) {
            FAF_HIP_CHECK(hipMemcpyAsync(to, from, bytes, hipMemcpyDeviceToDevice, stream), "copy");
        };
        for (int64_t i = 1; i < pages; ++i) {
            copy(pool8.get() + i * stride8, pool8.get(), stride8);
            copy(pool16.get() + i * stride16, pool16.get(), stride16);
        }
        std::vector<int32_t> h_table(pages);
        std::iota(h_table.begin(), h_table.end(), 0);
        std::shuffle(h_table.begin(), h_table.end(), rng);
        const auto table = DeviceBuffer<int32_t>::from_host(h_table, "table");

        std::vector<uint16_t> h_new((H + 2) * D * kMaxRows), h_tail(kv8_tail_bytes(D, Act::BF16) / 2);
        for (auto &x : h_new) x = bf16();
        for (auto &x : h_tail) x = bf16();
        const auto rows = DeviceBuffer<uint16_t>::from_host(h_new, "rows");
        const auto tail = DeviceBuffer<uint16_t>::from_host(h_tail, "tail");
        const uint16_t *q = rows.get(), *k_new = q + kMaxRows * H * D, *v_new = k_new + kMaxRows * D;

        constexpr size_t kFlush = 96u << 20;  // the memory-side cache holds 32 MB
        DeviceBuffer<uint8_t> flush_a(kFlush, "flush"), flush_b(kFlush, "flush");
        const size_t n_ws = dsa_mqa_split_workspace_bytes(kMaxRows, H, D) / sizeof(float);
        DeviceBuffer<uint16_t> out[2] = {{kLayers * kMaxRows * H * D, "out"}, {kLayers * kMaxRows * H * D, "out"}};
        DeviceBuffer<float> ws[2] = {{n_ws, "ws"}, {n_ws, "ws"}};
        hipEvent_t start, stop;
        FAF_HIP_CHECK(hipEventCreate(&start), "event");
        FAF_HIP_CHECK(hipEventCreate(&stop), "event");

        std::printf("microseconds per layer, median (lowest-highest) of %d rounds of %lld layers\n", rounds,
                    static_cast<long long>(kLayers));
        std::printf("%5s %8s %5s | %26s | %26s | %6s | %s\n", "cache", "context", "rows", "shipped", "tiled", "ratio",
                    "limit");
        bool same = true, within = true;
        for (const bool kv8 : {true, false}) {
            for (const Context &c : kContexts) {
                if (c.len > max_len) continue;
                const auto picks = DeviceBuffer<int32_t>::from_host(make_picks(c, rng), "picks");
                for (const int64_t T : {1, 2, 4, 8, 16}) {
                    if (T > max_rows) continue;
                    const int64_t pos0 = c.len - 1 - (c.groups == 0 ? T : 0);
                    const auto pass = [&](bool tiled) {
                        for (int64_t l = 0; l < kLayers; ++l) {
                            uint16_t *o = out[tiled].get() + l * T * H * D;
                            const float scale = 1.0f / 16.0f;
                            bool launched = true;
                            if (kv8) {
                                Kv8View kv{};
                                kv.store = pool8.get() + l * layer8, kv.capacity = P, kv.W = D, kv.tail_in = tail.get();
                                kv.k_new = k_new, kv.v_new = v_new, kv.new_ts = D, kv.pos0 = pos0;
                                kv.block_table = table.get(), kv.page_stride = stride8;
                                if (tiled)
                                    launched = dsa_mqa_attention_kv8_tiled(q, kv, picks.get(), o, T, pos0, H, D, kTopk,
                                                                           scale, Act::BF16, stream, ws[1].get());
                                else
                                    dsa_mqa_attention_kv8(q, kv, picks.get(), o, T, pos0, H, D, kTopk, scale, Act::BF16,
                                                          stream, ws[0].get());
                            } else {
                                const uint8_t *k = pool16.get() + l * layer16, *v = k + P * D * 2;
                                if (tiled)
                                    launched = dsa_mqa_attention_tiled(q, k, v, picks.get(), o, T, pos0, H, D, kTopk,
                                                                       scale, Act::BF16, stream, ws[1].get(),
                                                                       table.get(), stride16);
                                else
                                    dsa_mqa_attention(q, k, v, picks.get(), o, T, pos0, H, D, kTopk, scale, Act::BF16,
                                                      stream, ws[0].get(), table.get(), stride16);
                            }
                            FAF_CHECK(launched, "the tiled kernels don't cover this shape");
                        }
                    };
                    std::vector<double> us[2];
                    for (int r = -1; r < rounds; ++r) {  // round -1 loads the kernels
                        for (const bool tiled : {r % 2 != 0, r % 2 == 0}) {
                            copy(flush_b.get(), flush_a.get(), kFlush);
                            FAF_HIP_CHECK(hipEventRecord(start, stream), "record");
                            pass(tiled);
                            FAF_HIP_CHECK(hipEventRecord(stop, stream), "record");
                            FAF_HIP_CHECK(hipEventSynchronize(stop), "wait");
                            float ms = 0.0f;
                            FAF_HIP_CHECK(hipEventElapsedTime(&ms, start, stop), "elapsed");
                            if (r >= 0) us[tiled].push_back(ms * 1000.0 / kLayers);
                        }
                    }
                    const Times a = times(us[0]), b = times(us[1]);
                    const double ratio = b.median / a.median, limit = kv8 && T == 1 && c.groups > 0 ? 0.7 : 1.0;
                    auto o0 = out[0].to_host(), o1 = out[1].to_host();
                    auto w0 = ws[0].to_host(), w1 = ws[1].to_host();
                    const size_t n_out = kLayers * T * H * D, n_part = dsa_mqa_split_workspace_bytes(T, H, D);
                    const bool equal = std::memcmp(o0.data(), o1.data(), n_out * 2) == 0 &&
                                       std::memcmp(w0.data(), w1.data(), n_part) == 0;
                    same &= equal;
                    within &= ratio <= limit;
                    std::printf("%5s %8lld %5lld | %8.1f (%6.1f-%7.1f) | %8.1f (%6.1f-%7.1f) | %6.2f | %.2f %s%s\n",
                                kv8 ? "kv8" : "bf16", static_cast<long long>(c.len), static_cast<long long>(T),
                                a.median, a.lo, a.hi, b.median, b.lo, b.hi, ratio, limit,
                                ratio <= limit ? "ok" : "OVER", equal ? "" : ", RESULTS DIFFER");
                }
            }
        }
        std::printf("results: %s; times: %s\n", same ? "bit-identical" : "DIFFERENT",
                    within ? "every line within its limit" : "at least one line over its limit");
        return same ? 0 : 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAILED: %s\n", e.what());
        return 1;
    }
}
