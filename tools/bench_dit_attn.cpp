// Phase 2 microbench: pixtral attention at the Wan2.2-TI2V-5B DiT shapes, isolated from the
// engine so kernel TFLOPS can be compared against the engine's end-to-end ~2.3 TFLOPS.
//
// Self-attn: pixtral_vision_attn(q, k, v, out, n, heads=24, hd=128) - the per-layer call the
// DiT forward makes (runtime/wan_dit.cpp). Cross-attn: pixtral_vision_attn_split with the
// text-encoder length (512, zero-padded) as n_kv.
//
// The n=27280 row is reference-scale. It runs LAST and stdout is unbuffered: the engine has a
// size-dependent hang at >=~8k tokens, and this isolates whether the attention kernel itself
// survives it (if it hangs here, the kernel is the suspect; if not, the hang is elsewhere).
//
// FLOPs per self-attn call = 4 * heads * n^2 * hd (QK^T and PV, 2 FLOP per MAC).

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "kernels/vision.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strix;
using namespace strix::kernels;

namespace {

template <typename T>
struct GpuBuf {
    T *ptr = nullptr;
    size_t count = 0;
    explicit GpuBuf(size_t n) : count(n) {
        if (n > 0) STRIX_HIP_CHECK(hipMalloc(&ptr, n * sizeof(T)));
    }
    ~GpuBuf() {
        if (ptr) (void)hipFree(ptr);
    }
    GpuBuf(const GpuBuf &) = delete;
    GpuBuf &operator=(const GpuBuf &) = delete;
};

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return static_cast<uint16_t>(u >> 16);
}

struct Result {
    double ms = 0;
    double tflops = 0;
};

// Times one attention call shape; returns median over trials after 8 warmups.
Result bench_attn(int64_t n, int64_t heads, int64_t hd, int trials) {
    const size_t row = (size_t)heads * hd;
    std::vector<uint16_t> hq((size_t)n * row), hk((size_t)n * row), hv((size_t)n * row);
    {
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
        for (auto &v : hq) v = f32_to_bf16(ud(rng));
        for (auto &v : hk) v = f32_to_bf16(ud(rng));
        for (auto &v : hv) v = f32_to_bf16(ud(rng));
    }
    GpuBuf<uint16_t> q(hq.size()), k(hk.size()), v(hv.size()), out((size_t)n * row);
    STRIX_HIP_CHECK(hipMemcpy(q.ptr, hq.data(), hq.size() * 2, hipMemcpyHostToDevice));
    STRIX_HIP_CHECK(hipMemcpy(k.ptr, hk.data(), hk.size() * 2, hipMemcpyHostToDevice));
    STRIX_HIP_CHECK(hipMemcpy(v.ptr, hv.data(), hv.size() * 2, hipMemcpyHostToDevice));

    hipStream_t stream = nullptr;
    STRIX_HIP_CHECK(hipStreamCreate(&stream));
    for (int i = 0; i < 8; ++i) pixtral_vision_attn(q.ptr, k.ptr, v.ptr, out.ptr, n, heads, hd, Act::BF16, stream);
    STRIX_HIP_CHECK(hipStreamSynchronize(stream));

    std::vector<double> samples;
    hipEvent_t ev0, ev1;
    STRIX_HIP_CHECK(hipEventCreate(&ev0));
    STRIX_HIP_CHECK(hipEventCreate(&ev1));
    for (int i = 0; i < trials; ++i) {
        STRIX_HIP_CHECK(hipEventRecord(ev0, stream));
        pixtral_vision_attn(q.ptr, k.ptr, v.ptr, out.ptr, n, heads, hd, Act::BF16, stream);
        STRIX_HIP_CHECK(hipEventRecord(ev1, stream));
        STRIX_HIP_CHECK(hipEventSynchronize(ev1));
        float ms = 0;
        STRIX_HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
        samples.push_back((double)ms);
        std::printf("  n=%lld trial %d: %.3f ms\n", (long long)n, i, ms);
        std::fflush(stdout);
    }
    STRIX_HIP_CHECK(hipEventDestroy(ev0));
    STRIX_HIP_CHECK(hipEventDestroy(ev1));
    STRIX_HIP_CHECK(hipStreamDestroy(stream));

    std::sort(samples.begin(), samples.end());
    Result r;
    r.ms = samples[samples.size() / 2];
    r.tflops = (4.0 * heads * (double)n * n * hd) / (r.ms * 1e-3) / 1e12;
    return r;
}

// Times one attention call shape via the tiled WMMA kernel (pixtral_vision_attn_split with
// uniform strides = self-attn shape, or asymmetric = cross-attn). Returns median over trials.
Result bench_attn_wmma(int64_t n_q, int64_t n_kv, int64_t heads, int64_t hd, int trials, int force = 0) {
    const size_t row = (size_t)heads * hd;
    std::vector<uint16_t> hq((size_t)n_q * row), hk((size_t)n_kv * row), hv((size_t)n_kv * row);
    {
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
        for (auto &v : hq) v = f32_to_bf16(ud(rng));
        for (auto &v : hk) v = f32_to_bf16(ud(rng));
        for (auto &v : hv) v = f32_to_bf16(ud(rng));
    }
    GpuBuf<uint16_t> q(hq.size()), k(hk.size()), v(hv.size()), out((size_t)n_q * row);
    STRIX_HIP_CHECK(hipMemcpy(q.ptr, hq.data(), hq.size() * 2, hipMemcpyHostToDevice));
    STRIX_HIP_CHECK(hipMemcpy(k.ptr, hk.data(), hk.size() * 2, hipMemcpyHostToDevice));
    STRIX_HIP_CHECK(hipMemcpy(v.ptr, hv.data(), hv.size() * 2, hipMemcpyHostToDevice));

    hipStream_t stream = nullptr;
    STRIX_HIP_CHECK(hipStreamCreate(&stream));
    auto call = [&]() {
        pixtral_vision_attn_split(q.ptr, k.ptr, v.ptr, out.ptr, n_q, n_kv, heads, hd, row, row, row, row, false,
                                  Act::BF16, stream, force);
    };
    for (int i = 0; i < 8; ++i) call();
    STRIX_HIP_CHECK(hipStreamSynchronize(stream));

    std::vector<double> samples;
    hipEvent_t ev0, ev1;
    STRIX_HIP_CHECK(hipEventCreate(&ev0));
    STRIX_HIP_CHECK(hipEventCreate(&ev1));
    for (int i = 0; i < trials; ++i) {
        STRIX_HIP_CHECK(hipEventRecord(ev0, stream));
        call();
        STRIX_HIP_CHECK(hipEventRecord(ev1, stream));
        STRIX_HIP_CHECK(hipEventSynchronize(ev1));
        float ms = 0;
        STRIX_HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
        samples.push_back((double)ms);
        std::printf("  n_q=%lld n_kv=%lld trial %d: %.3f ms\n", (long long)n_q, (long long)n_kv, i, ms);
        std::fflush(stdout);
    }
    STRIX_HIP_CHECK(hipEventDestroy(ev0));
    STRIX_HIP_CHECK(hipEventDestroy(ev1));
    STRIX_HIP_CHECK(hipStreamDestroy(stream));

    std::sort(samples.begin(), samples.end());
    Result r;
    r.ms = samples[samples.size() / 2];
    r.tflops = (4.0 * heads * (double)n_q * (double)n_kv * hd) / (r.ms * 1e-3) / 1e12;
    return r;
}

}  // namespace

int main(int argc, char **argv) {
    const int trials = (argc > 1) ? std::atoi(argv[1]) : 5;
    setvbuf(stdout, nullptr, _IONBF, 0);  // survive a hang on the ref-scale row

    const int64_t heads = 24, hd = 128;
    std::printf("pixtral attention microbench: heads=%lld hd=%lld, trials=%d (median), 8 warmups\n\n", (long long)heads,
                (long long)hd, trials);
    std::printf("%-22s %8s %10s %9s\n", "shape", "n_q/n_kv", "ms", "TFLOPS");

    // Safe shapes first; reference scale last (hang isolation).
    const Result r256 = bench_attn(128, heads, hd, trials);
    std::printf("%-22s %8s %10.3f %9.2f   (256px video)\n", "self-attn 256px (prod)", "128", r256.ms, r256.tflops);
    const Result r512 = bench_attn(2304, heads, hd, trials);
    std::printf("%-22s %8s %10.3f %9.2f   (512px short-test)\n", "self-attn 512px (prod)", "2304", r512.ms,
                r512.tflops);
    const Result w512 = bench_attn_wmma(2304, 2304, heads, hd, trials);
    std::printf("%-22s %8s %10.3f %9.2f   speedup %.0fx\n", "self-attn 512px wmma", "2304", w512.ms, w512.tflops,
                w512.tflops / r512.tflops);
    const Result xs = bench_attn_wmma(2304, 512, heads, hd, trials, -1);
    std::printf("%-22s %8s %10.3f %9.2f   (cross-attn shape)\n", "cross-attn 512px scalar", "2304/512", xs.ms,
                xs.tflops);
    const Result wx = bench_attn_wmma(2304, 512, heads, hd, trials, 1);
    std::printf("%-22s %8s %10.3f %9.2f   speedup %.1fx\n", "cross-attn 512px wmma", "2304/512", wx.ms, wx.tflops,
                xs.ms / wx.ms);
    const Result wxc = bench_attn_wmma(27280, 512, heads, hd, trials, 1);
    std::printf("%-22s %8s %10.3f %9.2f   (ref-scale cross)\n", "cross-attn ref wmma", "27280/512", wxc.ms,
                wxc.tflops);
    // Ref-scale self-attn through the production (non-split) entry; the split entry caps n_kv at
    // kMaxVisionSeq (8192), so split(27280, 27280) is not a legal call.
    const Result wref = bench_attn(27280, heads, hd, trials);
    std::printf("%-22s %8s %10.3f %9.2f\n", "self-attn ref wmma", "27280", wref.ms, wref.tflops);

    std::printf("\nengine end-to-end reference: ~2.3 TFLOPS (512px, 24 steps, CFG) - compare the 512px rows above.\n");
    return 0;
}
