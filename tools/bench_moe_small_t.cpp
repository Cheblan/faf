// Micro-benchmark & 0-ULP Bit-Identity check for small-T (T=2..5) MoE gather_swiglu deduplication.
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "formats/q4.hpp"
#include "kernels/linear_q4.hpp"
#include "kernels/moe_grouped.hpp"
#include "kernels/panel16.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/q4_device.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using strix::DeviceBuffer;
using strix::Q4Device;
namespace kernels = strix::kernels;

namespace {

Q4Device synthetic_q4(int64_t N, int64_t K, int64_t G, uint8_t code, bool panel16, const std::string &name,
                      hipStream_t stream) {
    strix::Q4Weight w;
    w.N = N, w.K = K, w.G = G;
    w.q.resize((size_t)(N * K / 2), code);
    w.scale.resize((size_t)(N * (K / G)), 0x3c00);
    w.minv.resize((size_t)(N * (K / G)), 0x0000);
    Q4Device dev = Q4Device::upload(w, name);
    if (!panel16) return dev;
    Q4Device p;
    p.q = DeviceBuffer<uint8_t>(dev.q.size(), name + ".p16.q");
    p.scale = DeviceBuffer<uint16_t>(dev.scale.size(), name + ".p16.s");
    p.minv = DeviceBuffer<uint16_t>(dev.minv.size(), name + ".p16.m");
    p.N = N; p.K = K; p.G = G;
    kernels::repack_q4_to_panel16(dev.q.get(), dev.scale.get(), dev.minv.get(),
                                  p.q.get(), p.scale.get(), p.minv.get(), N, K, G, stream);
    STRIX_HIP_CHECK(hipStreamSynchronize(stream), "repack panel16");
    return p;
}

// Per-token unique routing (each token picks A distinct experts; across T tokens exactly `uniq` distinct experts).
std::vector<int32_t> routes_per_token_distinct(int64_t T, int64_t A, int64_t E, int uniq, std::mt19937 &rng) {
    STRIX_CHECK(uniq >= A && uniq <= T * A && uniq <= E, "invalid uniq=", uniq);
    std::vector<int32_t> pool((size_t)E);
    std::iota(pool.begin(), pool.end(), 0);
    std::shuffle(pool.begin(), pool.end(), rng);
    pool.resize((size_t)uniq);

    std::vector<int32_t> ids((size_t)(T * A));
    // Assign first `uniq` slots so every expert in pool appears at least once, ensuring distinctness per token.
    std::vector<std::vector<int32_t>> per_tok((size_t)T);
    for (int i = 0; i < uniq; ++i) {
        int t = i % (int)T;
        per_tok[(size_t)t].push_back(pool[(size_t)i]);
    }
    for (int t = 0; t < (int)T; ++t) {
        std::vector<int32_t> rest;
        for (int32_t e : pool) {
            if (std::find(per_tok[(size_t)t].begin(), per_tok[(size_t)t].end(), e) == per_tok[(size_t)t].end())
                rest.push_back(e);
        }
        std::shuffle(rest.begin(), rest.end(), rng);
        while ((int)per_tok[(size_t)t].size() < A) {
            per_tok[(size_t)t].push_back(rest.back());
            rest.pop_back();
        }
        std::shuffle(per_tok[(size_t)t].begin(), per_tok[(size_t)t].end(), rng);
        for (int a = 0; a < (int)A; ++a) ids[(size_t)(t * A + a)] = per_tok[(size_t)t][(size_t)a];
    }
    return ids;
}

void verify_bit_identity(hipStream_t stream) {
    constexpr int64_t E = 512, A = 10, D = 2560, Inter = 640, G = 128;
    std::mt19937 rng(12345);
    for (bool p16 : {false, true}) {
        Q4Device w = synthetic_q4(E * 2 * Inter, D, G, 0x5a, p16, "bi_w", stream);
        auto wv = w.view();
        wv.layout = p16 ? strix::WeightLayout::Panel16 : strix::WeightLayout::RowMajor;
        for (int64_t T : {2, 3, 4, 5}) {
            std::vector<int32_t> ids = routes_per_token_distinct(T, A, E, (int)(T * A * 2 / 3), rng);
            auto d_ids = DeviceBuffer<int32_t>::from_host(ids, "ids");
            std::vector<uint16_t> hx((size_t)(T * D));
            for (size_t i = 0; i < hx.size(); ++i) hx[i] = (uint16_t)(0x3b80 + (i % 97));
            auto d_x = DeviceBuffer<uint16_t>::from_host(hx, "x");
            DeviceBuffer<uint16_t> y_ref((size_t)(T * A * Inter), "y_ref");
            DeviceBuffer<uint16_t> y_ded((size_t)(T * A * Inter), "y_ded");
            DeviceBuffer<uint32_t> err(4, "err");
            STRIX_HIP_CHECK(hipMemsetAsync(err.get(), 0, 16, stream), "zero err");
            size_t ws_bytes = kernels::moe_dedup_small_bytes(T, A);
            DeviceBuffer<uint8_t> ws(ws_bytes, "ws");

            kernels::linear_q4_experts_gather_swiglu(d_x.get(), wv, E, d_ids.get(), T, A,
                                                     y_ref.get(), kernels::Act::BF16, err.get(), stream);
            kernels::moe_dedup_small(d_ids.get(), T, A, E, ws.get(), ws_bytes, err.get(), stream);
            kernels::linear_q4_experts_gather_swiglu_dedup(d_x.get(), wv, E, ws.get(), ws_bytes, T, A,
                                                           y_ded.get(), kernels::Act::BF16, err.get(), stream);
            STRIX_HIP_CHECK(hipStreamSynchronize(stream), "sync");

            std::vector<uint16_t> hr(y_ref.size()), hd(y_ded.size());
            STRIX_HIP_CHECK(hipMemcpy(hr.data(), y_ref.get(), hr.size() * 2, hipMemcpyDeviceToHost), "d2h r");
            STRIX_HIP_CHECK(hipMemcpy(hd.data(), y_ded.get(), hd.size() * 2, hipMemcpyDeviceToHost), "d2h d");
            STRIX_CHECK(std::memcmp(hr.data(), hd.data(), hr.size() * 2) == 0,
                        "0-ULP mismatch at p16=", p16, " T=", T);
        }
    }
    std::printf("0-ULP Bit-Identity check (RowMajor + Panel16, T=2..5): PASS\n");
}

void bench_shape(const char *label, int64_t E, int64_t A, int64_t D, int64_t Inter, int64_t G, bool panel16,
                 const std::vector<std::pair<int64_t, std::vector<int>>> &cases,
                 const Q4Device &flush_w, const DeviceBuffer<uint16_t> &flush_x, DeviceBuffer<uint16_t> &flush_y,
                 hipStream_t stream) {
    std::printf("\n=== %s (E=%lld A=%lld D=%lld Inter=%lld q4g%lld %s, cold MALL, median) ===\n",
                label, (long long)E, (long long)A, (long long)D, (long long)Inter, (long long)G,
                panel16 ? "Panel16" : "RowMajor");
    std::printf("%-3s %-4s %-10s %-10s %-10s %-11s\n", "T", "U", "base_us", "dedup_us", "delta", "GB/s");

    const Q4Device w = synthetic_q4(E * 2 * Inter, D, G, 0x55, panel16, "w", stream);
    auto wv = w.view();
    wv.layout = panel16 ? strix::WeightLayout::Panel16 : strix::WeightLayout::RowMajor;
    hipEvent_t start, stop;
    STRIX_HIP_CHECK(hipEventCreate(&start), "start");
    STRIX_HIP_CHECK(hipEventCreate(&stop), "stop");

    auto time_fn = [&](auto fn, int iters = 15) -> float {
        fn();
        STRIX_HIP_CHECK(hipStreamSynchronize(stream), "warmup");
        std::vector<float> times;
        times.reserve((size_t)iters);
        for (int i = 0; i < iters; ++i) {
            kernels::linear_q4(flush_x.get(), flush_w.view(), flush_y.get(), 1, kernels::Act::BF16, stream);
            STRIX_HIP_CHECK(hipEventRecord(start, stream), "start");
            fn();
            STRIX_HIP_CHECK(hipEventRecord(stop, stream), "stop");
            STRIX_HIP_CHECK(hipEventSynchronize(stop), "sync");
            float ms = 0.0f;
            STRIX_HIP_CHECK(hipEventElapsedTime(&ms, start, stop), "elapsed");
            times.push_back(ms);
        }
        std::sort(times.begin(), times.end());
        return times[times.size() / 2] * 1000.0f;  // median us
    };

    std::mt19937 rng(4242);
    for (const auto &[T, uniqs] : cases) {
        std::vector<uint16_t> x_host((size_t)(T * D), 0x3c00);
        auto d_x = DeviceBuffer<uint16_t>::from_host(x_host, "x");
        DeviceBuffer<uint16_t> h_swi((size_t)(T * A * Inter), "h");
        DeviceBuffer<uint32_t> err(4, "err");
        STRIX_HIP_CHECK(hipMemsetAsync(err.get(), 0, 16, stream), "zero err");
        size_t ws_bytes = kernels::moe_dedup_small_bytes(T, A);
        DeviceBuffer<uint8_t> ws(ws_bytes, "ws");

        for (int uniq : uniqs) {
            std::vector<int32_t> ids = routes_per_token_distinct(T, A, E, uniq, rng);
            auto d_ids = DeviceBuffer<int32_t>::from_host(ids, "ids");
            float base_us = time_fn([&] {
                kernels::linear_q4_experts_gather_swiglu(d_x.get(), wv, E, d_ids.get(), T, A,
                                                         h_swi.get(), kernels::Act::BF16, err.get(), stream);
            });
            // Weight bytes per unique expert for Q4 G128 gate_up: (2*Inter * D) * (0.5 + 4/128)
            double bytes_per_exp = (double)(2 * Inter * D) * (0.5 + 4.0 / (double)G);
            if (T == 1) {
                double base_gbps = ((double)uniq * bytes_per_exp) / (base_us * 1e-6) / 1e9;
                std::printf("%-3lld %-4d %-10.1f %-10s %-10s %-11.1f\n",
                            (long long)T, uniq, base_us, "-", "-", base_gbps);
                continue;
            }
            float dedup_us = time_fn([&] {
                kernels::moe_dedup_small(d_ids.get(), T, A, E, ws.get(), ws_bytes, err.get(), stream);
                kernels::linear_q4_experts_gather_swiglu_dedup(d_x.get(), wv, E, ws.get(), ws_bytes, T, A,
                                                               h_swi.get(), kernels::Act::BF16, err.get(), stream);
            });
            double gbps = ((double)uniq * bytes_per_exp) / (dedup_us * 1e-6) / 1e9;
            double pct = (dedup_us - base_us) / base_us * 100.0;
            std::printf("%-3lld %-4d %-10.1f %-10.1f %+6.1f%%    %-11.1f\n",
                        (long long)T, uniq, base_us, dedup_us, pct, gbps);
        }
    }
    STRIX_HIP_CHECK(hipEventDestroy(start), "destroy start");
    STRIX_HIP_CHECK(hipEventDestroy(stop), "destroy stop");
}

}  // namespace

int main() {
    hipStream_t stream = nullptr;
    STRIX_HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "stream");
    verify_bit_identity(stream);

    // 40+ MB read-only Q4 weight buffer to evict MALL cleanly without dirty writebacks.
    Q4Device flush_w = synthetic_q4(8192, 9216, 128, 0x33, false, "mall_flush_w", stream);
    std::vector<uint16_t> fx(9216, 0x3c00);
    auto flush_x = DeviceBuffer<uint16_t>::from_host(fx, "mall_flush_x");
    DeviceBuffer<uint16_t> flush_y(8192, "mall_flush_y");
    bench_shape("125B", 512, 10, 2560, 640, 128, false,
                {{1, {10}},
                 {2, {12, 15, 18, 20}},
                 {3, {15, 20, 25, 30}},
                 {4, {18, 24, 30, 36, 40}},
                 {5, {22, 28, 35, 42, 50}}},
                flush_w, flush_x, flush_y, stream);
    bench_shape("35B", 256, 8, 2048, 512, 128, true,
                {{1, {8}},
                 {2, {10, 12, 14, 16}},
                 {3, {14, 18, 21, 24}},
                 {4, {18, 22, 27, 32}},
                 {5, {22, 28, 34, 40}}},
                flush_w, flush_x, flush_y, stream);
    bench_shape("35B", 256, 8, 2048, 512, 128, false,
                {{1, {8}},
                 {2, {10, 12, 14, 16}},
                 {3, {14, 18, 21, 24}},
                 {4, {18, 22, 27, 32}},
                 {5, {22, 28, 34, 40}}},
                flush_w, flush_x, flush_y, stream);
    STRIX_HIP_CHECK(hipStreamDestroy(stream), "destroy");
    return 0;
}
