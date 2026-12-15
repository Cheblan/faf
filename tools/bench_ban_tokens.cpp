// CPU only. Build this file against both revisions with the same flags:
// g++ -std=c++20 -O3 -march=native -flto -DNDEBUG -I. tools/bench_ban_tokens.cpp serve/sampler.cpp -o bench_guard
#include "serve/sampler.hpp"

#include <algorithm>
#include <cstdio>
#include <ctime>
#include <random>
#include <string_view>

int main() {
    constexpr int n = 248077, stride = 248320, count = 32;
    const std::vector<int32_t> ids{n - 3, n - 5};
    std::mt19937 rng(42);
    std::normal_distribution<float> normal(0, 3);
    std::vector<float> data(count * stride);
    for (float &x : data) x = normal(rng);
    auto rows = strix::LogitRows::from_full(std::move(data), stride);
    std::puts("case,trial,cpu_us_per_row,blocked,checksum");
    for (std::string_view name : {"miss", "last", "hit", "tie", "penalty", "logprob"}) {
        // Force the only higher value to the last valid id, a banned win, or a tie to its left.
        const float threshold = name == "last" || name == "hit" || name == "tie" ? 100 : 0;
        for (int r = 0; r < count; ++r) {
            float *x = rows.full.data() + r * stride;
            x[n - 1] = name == "last" ? 101 : -1;
            x[n - 7] = name == "tie" ? 100 : -1;
        }
        strix::SamplingParams p;
        p.temperature = 0;
        p.top_k = 1;
        p.top_p = 1;
        if (name == "penalty") p.presence_penalty = 0.5;
        strix::Sampler sampler(p, n);
        for (int i = 0; i < 128; ++i) sampler.observe((i * 7919) % n);
        const int calls = name == "logprob" ? count : 8 * count;
        for (int trial = 0; trial <= 5; ++trial) {
            int blocked = 0;
            double checksum = 0;
            const auto start = std::clock();
            for (int i = 0; i < calls; ++i) {
                const int r = i % count;
                float *x = rows.full.data() + r * stride;
                x[ids[0]] = threshold;
                x[ids[1]] = threshold - 1;
                blocked += strix::ban_tokens(rows, r, ids);
                if (name == "penalty" || name == "logprob") {
                    const auto id = sampler.sample(rows, r);
                    checksum += id;
                    if (name == "logprob") checksum += sampler.compute_logprob(rows, r, id, 5).logprob;
                }
            }
            const auto elapsed = std::clock() - start;
            if (trial) std::printf("%s,%d,%.4f,%d,%.12f\n", name.data(), trial,
                                   1e6 * elapsed / CLOCKS_PER_SEC / calls, blocked, checksum);
        }
    }
}
