// Partial Mistral 5 verifies. Compare every bit of convolution history and recurrent state
// after each replay. --bench times a full 32-layer stack on hardware after validation.
#include "common/bf16.hpp"
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/gdp.hpp"
#include "runtime/device_buffer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <type_traits>
#include <vector>

using namespace faf;
using namespace faf::kernels;

namespace {

template <typename T>
void compare(const DeviceBuffer<T> &ref, const DeviceBuffer<T> &got) {
    const auto a = ref.to_host(), b = got.to_host();
    FAF_CHECK(a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0,
              "GDP replay changed ", ref.name());
}

template <typename T>
void run(int layers, int heads, int rows, bool special, bool bench, hipStream_t stream) {
    constexpr bool bf16 = std::is_same_v<T, uint16_t>;
    constexpr Act act = bf16 ? Act::BF16 : Act::F32;
    GdpFrontShape s;
    s.T = rows;
    s.Hk = s.Hv = heads;
    const int64_t C = s.channels(), S = heads * s.Dv * s.Dk;
    s.in_ts = C + heads * s.Dv;
    s.db_ts = heads * (1 + s.nh);
    const int group = std::min<int>(layers, 512 / rows);  // kGdpWyStripTokens+Tail (retired upstream): replay batch
    std::mt19937 rng(747 + rows * 37 + layers);
    auto fill = [&]<typename U>(size_t n) {
        std::vector<U> v(n);
        std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
        for (size_t i = 0; i < n; ++i) {
            float x = (rng() % 5 == 0) ? -0.0f : dist(rng);
            if (special && i % 997 == 0) x = std::numeric_limits<float>::infinity();
            if (special && i % 1571 == 0) x = std::numeric_limits<float>::quiet_NaN();
            if constexpr (std::is_same_v<U, uint16_t>) v[i] = f32_to_bf16_bits(x);
            else v[i] = x;
        }
        return v;
    };
    auto proj = DeviceBuffer<T>::from_host(fill.template operator()<T>(layers * rows * s.in_ts), "proj");
    auto db = DeviceBuffer<T>::from_host(fill.template operator()<T>(layers * rows * s.db_ts), "db");
    auto w = DeviceBuffer<float>::from_host(fill.template operator()<float>(layers * C * 4), "conv_w");
    auto gates = DeviceBuffer<float>::from_host(fill.template operator()<float>(layers * heads * 2), "gates");
    const auto initial_conv = fill.template operator()<T>(layers * 3 * C);
    const auto initial_state = fill.template operator()<float>(layers * S);
    auto ca = DeviceBuffer<T>::from_host(initial_conv, "conv"), cb = DeviceBuffer<T>::from_host(initial_conv, "conv B");
    auto sa = DeviceBuffer<float>::from_host(initial_state, "S"), sb = DeviceBuffer<float>::from_host(initial_state, "S B");
    DeviceBuffer<T> qkv(group * rows * C, "qkv"), out(rows * heads * s.Dv, "out");
    DeviceBuffer<float> beta(group * rows * heads * s.nh, "beta"), g(group * rows * heads, "g");

    auto replay = [&](bool batch, bool reset) {
        for (int start = 0; start < layers; start += group) {
            const int n = std::min(group, layers - start);
            GdpReplayBatch args{};
            for (int i = 0; i < n; ++i) {
                const int l = start + i;
                const T *x = proj.get() + l * rows * s.in_ts, *d = db.get() + l * rows * s.db_ts;
                const float *cw = w.get() + l * C * 4, *a = gates.get() + 2 * l * heads, *dt = a + heads;
                T *conv = (batch ? cb : ca).get() + l * 3 * C;
                float *state = (batch ? sb : sa).get() + l * S;
                if (batch) {
                    args.layers[i] = {x, d, cw, a, dt, conv, state};
                } else {
                    gdp_front(x, d, s, cw, conv, conv, reset, a, dt, qkv.get(), beta.get(), g.get(), act, stream);
                    gdp_delta_rule(qkv.get(), beta.get(), g.get(), rows, heads, s.Dk, heads, s.Dv, s.nh, state,
                                   state, reset, out.get(), act, stream);
                }
            }
            if (batch) gdp_replay(args, n, s, reset, qkv.get(), beta.get(), g.get(), act, stream);
        }
    };
    for (bool reset : {false, true, false}) {
        replay(false, reset);
        // Poison scratch so a missing K/V or gate store cannot inherit the reference result.
        FAF_HIP_CHECK(hipMemsetAsync(qkv.get(), 0xff, qkv.size() * sizeof(T), stream), "poison qkv");
        FAF_HIP_CHECK(hipMemsetAsync(beta.get(), 0xff, beta.size() * sizeof(float), stream), "poison beta");
        FAF_HIP_CHECK(hipMemsetAsync(g.get(), 0xff, g.size() * sizeof(float), stream), "poison g");
        replay(true, reset);
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
        compare(ca, cb);
        compare(sa, sb);
    }
    std::printf("[PASS] %s layers=%d heads=%d rows=%d special=%d state_bytes=%zu launches=%d->%d\n",
                bf16 ? "bf16" : "f32", layers, heads, rows, special, 3 * (ca.size() * sizeof(T) + sa.size() * 4),
                2 * layers, 2 * ((layers + group - 1) / group));
    if (!bench) return;

    hipEvent_t start, end;
    FAF_HIP_CHECK(hipEventCreate(&start), "start");
    FAF_HIP_CHECK(hipEventCreate(&end), "end");
    constexpr int rounds = 5, reps = 32;
    double sum[2]{}, sq[2]{};
    for (int i = 0; i < rounds; ++i) {
        for (int order = 0; order < 2; ++order) {
            const int b = order ^ (i & 1);
            FAF_HIP_CHECK(hipEventRecord(start, stream), "start");
            for (int j = 0; j < reps; ++j) replay(b, false);
            FAF_HIP_CHECK(hipEventRecord(end, stream), "end");
            FAF_HIP_CHECK(hipEventSynchronize(end), "wait");
            float ms = 0;
            FAF_HIP_CHECK(hipEventElapsedTime(&ms, start, end), "elapsed");
            const double us = ms * 1000.0 / reps;
            sum[b] += us;
            sq[b] += us * us;
        }
        compare(ca, cb);
        compare(sa, sb);
    }
    for (int b : {0, 1}) {
        const double avg = sum[b] / rounds;
        const double sd = std::sqrt(std::max(0.0, (sq[b] - sum[b] * avg) / (rounds - 1)));
        std::printf("  %s %.2f +/- %.2f us (%d x %d)\n", b ? "batched" : "serial", avg, sd, rounds, reps);
    }
    FAF_HIP_CHECK(hipEventDestroy(start), "start");
    FAF_HIP_CHECK(hipEventDestroy(end), "end");
}

}  // namespace

int main(int argc, char **argv) {
    try {
        const bool bench = argc == 2 && std::strcmp(argv[1], "--bench") == 0;
        FAF_CHECK(argc == 1 || bench, "usage: bench_gdp_replay [--bench]");
        hipStream_t stream;
        FAF_HIP_CHECK(hipStreamCreate(&stream), "stream");
        if (bench) {
            for (int rows : {1, 2, 4, 7, 15, 16, 17, 31})
                run<uint16_t>(32, 24, rows, false, true, stream);
        } else {
            for (int rows : {1, 2, 3, 7, 15, 16, 17, 31}) {
                run<uint16_t>(3, 2, rows, false, false, stream);
                run<float>(2, 1, rows, false, false, stream);
            }
            run<uint16_t>(32, 1, 17, false, false, stream);
            run<uint16_t>(32, 24, 1, false, false, stream);
            run<uint16_t>(4, 3, 5, true, false, stream);
            run<float>(4, 3, 5, true, false, stream);
        }
        FAF_HIP_CHECK(hipStreamDestroy(stream), "stream");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
