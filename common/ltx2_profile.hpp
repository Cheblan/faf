#pragma once
// GPU profiler for the LTX-2.5 path (runtime/ltx2_gen + serve/video_backend_ltx). Gated behind
// STRIX_LTX2_PROFILE=1. Off (the shipping default) tick()/tick_total() just run the work - zero cost.
//
// On, each region is timed with a pair of hipEvents + a synchronize. The DiT/VAE kernels all run on
// one stream in issue order, so syncing after a region does not reorder GPU work - it only makes the
// host wait, which is what an accurate per-region GPU-time breakdown needs.
//
// tick() categories are components (summed in the report). tick_total() categories are whole-stage
// totals (listed separately, NOT added to the component sum), so a nested total + its own components
// don't double count.

#include "common/hip_runtime.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace strix {

class Ltx2Profiler {
public:
    static Ltx2Profiler &get() {
        static Ltx2Profiler p;
        return p;
    }

    // Call once before any tick(). Enables iff STRIX_LTX2_PROFILE is set to a non-empty, non-'0' value.
    void enable(hipStream_t stream) {
        const char *e = std::getenv("STRIX_LTX2_PROFILE");
        on_ = e != nullptr && e[0] != '\0' && e[0] != '0';
        stream_ = stream;
    }

    bool on() const { return on_; }

    void reset() {
        comp_ms_.clear();
        comp_n_.clear();
        tot_ms_.clear();
        tot_n_.clear();
    }

    template <typename F>
    void tick(const char *cat, F &&work) {
        if (!on_) {
            work();
            return;
        }
        comp_ms_[cat] += time_region(stream_, work);
        ++comp_n_[cat];
    }

    template <typename F>
    void tick_total(const char *cat, F &&work) {
        if (!on_) {
            work();
            return;
        }
        tot_ms_[cat] += time_region(stream_, work);
        ++tot_n_[cat];
    }

    void report(const char *title) const {
        if (!on_) return;
        std::fprintf(stderr, "\n==== %s ====\n", title);
        if (!tot_ms_.empty()) {
            std::fprintf(stderr, "  -- stage totals --\n");
            for (const auto &kv : by_time(tot_ms_))
                std::fprintf(stderr, "  [total] %-20s %10.1f ms  n=%d\n", kv.first.c_str(), kv.second,
                             tot_n_.at(kv.first));
        }
        if (!comp_ms_.empty()) {
            double sum = 0;
            for (const auto &kv : comp_ms_) sum += kv.second;
            std::fprintf(stderr, "  -- components (sum %.1f ms) --\n", sum);
            for (const auto &kv : by_time(comp_ms_))
                std::fprintf(stderr, "  %-22s %10.1f ms  %5.1f%%  n=%-6d %8.3f ms/call\n", kv.first.c_str(),
                             kv.second, sum > 0 ? 100.0 * kv.second / sum : 0.0, comp_n_.at(kv.first),
                             comp_n_.at(kv.first) > 0 ? kv.second / comp_n_.at(kv.first) : 0.0);
        }
        std::fflush(stderr);
    }

private:
    static std::vector<std::pair<std::string, double>> by_time(const std::map<std::string, double> &m) {
        std::vector<std::pair<std::string, double>> v(m.begin(), m.end());
        std::sort(v.begin(), v.end(), [](const auto &a, const auto &b) { return a.second > b.second; });
        return v;
    }

    template <typename F>
    static double time_region(hipStream_t s, F &&work) {
        hipEvent_t a, b;
        (void)hipEventCreate(&a);
        (void)hipEventCreate(&b);
        (void)hipEventRecord(a, s);
        work();
        (void)hipEventRecord(b, s);
        (void)hipEventSynchronize(b);
        float ms = 0.f;
        (void)hipEventElapsedTime(&ms, a, b);
        (void)hipEventDestroy(a);
        (void)hipEventDestroy(b);
        return static_cast<double>(ms);
    }

    bool on_ = false;
    hipStream_t stream_ = nullptr;
    std::map<std::string, double> comp_ms_;
    std::map<std::string, int> comp_n_;
    std::map<std::string, double> tot_ms_;
    std::map<std::string, int> tot_n_;
};

}  // namespace strix
