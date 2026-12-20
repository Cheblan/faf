#pragma once

#include "common/hip_check.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace strix {

struct PrefillProfiler {
    enum Cat { kPleH2D = 0, kDenseLin = 1, kMoeGrouped = 2, kAttnGdnKv = 3, kOther = 4, kNumCats = 5 };
    bool enabled = false;
    const char *arch = "";
    int64_t T = 0;
    hipStream_t stream = nullptr;
    double ple_wait_ms = 0.0;
    std::chrono::steady_clock::time_point t_cpu0;

    struct Span {
        hipEvent_t ev_start = nullptr;
        hipEvent_t ev_stop = nullptr;
        Cat cat = kOther;
    };
    std::vector<Span> spans;
    hipEvent_t ev_fwd_start = nullptr;
    hipEvent_t ev_fwd_stop = nullptr;
    std::vector<hipEvent_t> pool;

    static bool env_on() {
        static const bool on = [] {
            const char *v = std::getenv("STRIX_PREFILL_PROFILE");
            return v && v[0] == '1';
        }();
        return on;
    }

    void begin(const char *arch_name, int64_t tokens, hipStream_t s) {
        enabled = env_on() && tokens >= 512;
        if (!enabled) return;
        arch = arch_name;
        T = tokens;
        stream = s;
        ple_wait_ms = 0.0;
        t_cpu0 = std::chrono::steady_clock::now();
        ev_fwd_start = alloc_ev();
        STRIX_HIP_CHECK(hipEventRecord(ev_fwd_start, stream), "prefill_profile fwd start");
    }

    hipEvent_t alloc_ev() {
        hipEvent_t ev = nullptr;
        STRIX_HIP_CHECK(hipEventCreate(&ev), "prefill_profile event create");
        pool.push_back(ev);
        return ev;
    }

    size_t push(Cat c) {
        if (!enabled) return 0;
        Span sp;
        sp.ev_start = alloc_ev();
        sp.ev_stop = alloc_ev();
        sp.cat = c;
        STRIX_HIP_CHECK(hipEventRecord(sp.ev_start, stream), "prefill_profile span start");
        spans.push_back(sp);
        return spans.size() - 1;
    }

    void pop(size_t idx) {
        if (!enabled) return;
        STRIX_HIP_CHECK(hipEventRecord(spans[idx].ev_stop, stream), "prefill_profile span stop");
    }

    void end_and_report() {
        if (!enabled) return;
        ev_fwd_stop = alloc_ev();
        STRIX_HIP_CHECK(hipEventRecord(ev_fwd_stop, stream), "prefill_profile fwd stop");
        STRIX_HIP_CHECK(hipStreamSynchronize(stream), "prefill_profile sync");
        float total_gpu_ms = 0.0f;
        STRIX_HIP_CHECK(hipEventElapsedTime(&total_gpu_ms, ev_fwd_start, ev_fwd_stop), "prefill_profile total");
        double cat_ms[kNumCats] = {};
        for (const auto &sp : spans) {
            float dt = 0.0f;
            STRIX_HIP_CHECK(hipEventElapsedTime(&dt, sp.ev_start, sp.ev_stop), "prefill_profile span");
            cat_ms[sp.cat] += (double)dt;
        }
        const double accounted = cat_ms[kPleH2D] + cat_ms[kDenseLin] + cat_ms[kMoeGrouped] + cat_ms[kAttnGdnKv];
        cat_ms[kOther] = std::max(0.0, (double)total_gpu_ms - accounted);
        const double wall_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cpu0).count();
        const double denom = total_gpu_ms > 0.0f ? (double)total_gpu_ms : 1.0;
        std::fprintf(stderr,
                     "[PREFILL_PROFILE] arch=%s T=%lld wall=%.2fms gpu=%.2fms | ple_wait=%.2fms ple_h2d=%.2fms | "
                     "dense_lin=%.2fms (%.1f%%) moe_grouped=%.2fms (%.1f%%) attn_gdn_kv=%.2fms (%.1f%%) other=%.2fms (%.1f%%)\n",
                     arch, (long long)T, wall_ms, (double)total_gpu_ms, ple_wait_ms, cat_ms[kPleH2D],
                     cat_ms[kDenseLin], 100.0 * cat_ms[kDenseLin] / denom,
                     cat_ms[kMoeGrouped], 100.0 * cat_ms[kMoeGrouped] / denom,
                     cat_ms[kAttnGdnKv], 100.0 * cat_ms[kAttnGdnKv] / denom,
                     cat_ms[kOther], 100.0 * cat_ms[kOther] / denom);
        std::fflush(stderr);
        for (hipEvent_t ev : pool) (void)hipEventDestroy(ev);
        pool.clear();
        spans.clear();
        enabled = false;
    }

    ~PrefillProfiler() {
        for (hipEvent_t ev : pool) (void)hipEventDestroy(ev);
    }
};

struct PrefillSpanGuard {
    PrefillProfiler &p;
    size_t idx = 0;
    PrefillSpanGuard(PrefillProfiler &prof, PrefillProfiler::Cat c) : p(prof) {
        if (p.enabled) idx = p.push(c);
    }
    ~PrefillSpanGuard() {
        if (p.enabled) p.pop(idx);
    }
};

}  // namespace strix
