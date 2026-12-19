// Phase 2 kernel-level bench: quantized (Q8) DiT GEMM throughput vs BF16 at Qwen-Image-2.1's MMDiT
// denoiser shapes. Tests the Phase 0 finding that MALL-resident quantized weights (Q8 halves the
// footprint, HT4 quarters it) should move the DiT's large projections out of the weight-streaming regime
// and into the 20-33 TFLOPS cache-resident band, a 2-3x compute speedup over streaming BF16 (~9.5).
//
// This is the kernel-level half of Phase 2; the runtime swap + quality report follow once the speedup is
// confirmed here. Only shapes with K%128==0 and N%128==0 are benchable by linear_q8 (the small-K
// projections, e.g. img_in K=64, stay BF16 in production).
//
// Run on an idle GPU; read medians. Usage: bench_dit_quant [trials]

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "formats/q8.hpp"
#include "kernels/linear_q8.hpp"
#include "kernels/linear_wmma.hpp"
#include "runtime/q8_device.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strix;
using namespace strix::kernels;

namespace {

struct Shape {
    const char *name;
    int64_t M, N, K;
};

struct Result {
    double ms = 0, tflops = 0;
};

template <typename F>
Result timeit(F &&f, hipStream_t stream, int trials) {
    for (int i = 0; i < 8; ++i) f();
    STRIX_HIP_CHECK(hipStreamSynchronize(stream));
    std::vector<double> s;
    hipEvent_t e0, e1;
    STRIX_HIP_CHECK(hipEventCreate(&e0));
    STRIX_HIP_CHECK(hipEventCreate(&e1));
    for (int i = 0; i < trials; ++i) {
        STRIX_HIP_CHECK(hipEventRecord(e0, stream));
        f();
        STRIX_HIP_CHECK(hipEventRecord(e1, stream));
        STRIX_HIP_CHECK(hipEventSynchronize(e1));
        float ms = 0;
        STRIX_HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
        s.push_back(ms);
    }
    STRIX_HIP_CHECK(hipEventDestroy(e0));
    STRIX_HIP_CHECK(hipEventDestroy(e1));
    std::sort(s.begin(), s.end());
    Result r;
    r.ms = s[s.size() / 2];
    return r;
}

}  // namespace

int main(int argc, char **argv) {
    const int trials = (argc > 1) ? std::atoi(argv[1]) : 5;
    const Shape shapes[] = {
        {"dit qkv    M=4096", 4096, 12288, 4096},
        {"dit o      M=4096", 4096, 4096, 4096},
        {"dit ffn_up M=4096", 4096, 12288, 4096},
        {"dit ffn_dn M=4096", 4096, 4096, 12288},
    };

    std::printf("trials=%d (median), 8 warmups; Q8 G64/G128 vs BF16 at DiT shapes\n\n", trials);
    std::printf("%-20s %10s %10s %10s %10s %8s\n", "shape", "BF16 TF", "Q8g64 TF", "Q8g128 TF", "Q8g64 MB",
                "g64/BF16");
    for (const Shape &s : shapes) {
        const int64_t M = s.M, N = s.N, K = s.K;
        std::vector<uint16_t> hx((size_t)M * K);
        std::vector<float> hw((size_t)N * K);
        {
            std::mt19937 rng(12345);
            std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
            for (auto &v : hx) {
                float f = ud(rng);
                uint32_t u;
                std::memcpy(&u, &f, sizeof(u));
                v = (uint16_t)(u >> 16);
            }
            for (auto &v : hw) v = ud(rng);
        }
        hipStream_t stream = nullptr;
        STRIX_HIP_CHECK(hipStreamCreate(&stream));
        uint16_t *dxb = nullptr;
        STRIX_HIP_CHECK(hipMalloc((void **)&dxb, (size_t)M * K * 2));
        STRIX_HIP_CHECK(hipMemcpy(dxb, hx.data(), (size_t)M * K * 2, hipMemcpyHostToDevice));
        uint8_t *dyb = nullptr;
        STRIX_HIP_CHECK(hipMalloc((void **)&dyb, (size_t)M * N * 2));

        // BF16 baseline (needs the weight device buffer).
        uint16_t *dwb = nullptr;
        STRIX_HIP_CHECK(hipMalloc((void **)&dwb, (size_t)N * K * 2));
        {
            std::vector<uint16_t> hw16((size_t)N * K);
            for (size_t i = 0; i < hw.size(); ++i) {
                uint32_t u;
                float f = hw[i];
                std::memcpy(&u, &f, sizeof(u));
                hw16[i] = (uint16_t)(u >> 16);
            }
            STRIX_HIP_CHECK(hipMemcpy(dwb, hw16.data(), (size_t)N * K * 2, hipMemcpyHostToDevice));
        }
        Result rbf = timeit([&] { linear_bf16w_wmma(dxb, dwb, dyb, M, N, K, Act::BF16, Act::BF16, stream); }, stream,
                            trials);
        rbf.tflops = (2.0 * (double)M * N * K) / (rbf.ms * 1e-3) / 1e12;

        // Q8 G64 / G128.
        double q64 = 0, q128 = 0;
        double q64_mb = 0;
        for (int g = 0; g < 2; ++g) {
            const int64_t G = g ? 128 : 64;
            Q8Weight w = quantize_q8(hw.data(), N, K, G);
            Q8Device dev = Q8Device::upload(w, "q8");
            Q8DeviceView v = dev.view();
            Result r = timeit([&] { linear_q8(dxb, v, dyb, M, Act::BF16, Act::BF16, stream); }, stream, trials);
            r.tflops = (2.0 * (double)M * N * K) / (r.ms * 1e-3) / 1e12;
            if (g) q128 = r.tflops;
            else {
                q64 = r.tflops;
                q64_mb = (double)(w.q.size() + w.scale.size() * 2 + w.minv.size() * 2) / (1024.0 * 1024.0);
            }
        }
        std::printf("%-20s %10.1f %10.1f %10.1f %10.1f %8.2fx\n", s.name, rbf.tflops, q64, q128, q64_mb,
                    q64 / rbf.tflops);
        STRIX_HIP_CHECK(hipFree(dxb));
        STRIX_HIP_CHECK(hipFree(dwb));
        STRIX_HIP_CHECK(hipFree(dyb));
        STRIX_HIP_CHECK(hipStreamDestroy(stream));
    }
    return 0;
}
