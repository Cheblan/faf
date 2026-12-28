// Phase 0 spike benchmark: BF16 GEMM throughput at Qwen-Image-2.1's MMDiT denoiser shapes
// (kernels::linear_bf16w_wmma - the kernel family a diffusion backend would be built on).
// Shapes from Qwen/Qwen-Image-2.1 transformer/config.json (rev b3179ad355be): hidden 4096
// (32 heads x 128), 32 layers, mlp_ratio 3 -> FFN 12288.
//
// Gate (IMAGE_VIDEO_PLAN.md, Phase 0): the DiT rows must reach >= 80% of this kernel
// family's practical peak on the machine - the large-square calibration rows - or the plan
// adds a hipBLASLt escape hatch for dense BF16. The calibration rows are the reference
// because the build toolchain (ci-runner:builder) ships no library GEMM to compare against.
//
// Run on an idle GPU where possible (the box may be serving an LLM; under contention read
// medians, not single runs). M < 32 is below the engine's WMMA threshold (kWmmaMinTokens)
// in production - those rows are reference only.

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "kernels/linear_wmma.hpp"
#include "kernels/vision.hpp"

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

// bench() closes over the stream for the gemm lambda; declared at namespace scope to keep bench() tidy.
static hipStream_t stream_ = nullptr;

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

// f32 -> bf16 by truncation: the bench measures speed, and both operands go through the
// same path, so the rounding mode is not part of what is being measured.
inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return static_cast<uint16_t>(u >> 16);
}

struct Shape {
    const char *name;
    int64_t M, N, K;
    bool calibration = false;
    bool wan = false;  // Wan2.2-TI2V-5B DiT shape: bench vision_linear_bias AND linear_bf16w_wmma
};

struct Result {
    double ms = 0;  // median over trials
    double tflops = 0;
    double gb_s = 0;  // weight bytes moved per second
};

Result bench(const Shape &s, Act out_act, int trials, bool use_vlb = false) {
    const int64_t M = s.M, N = s.N, K = s.K;
    std::vector<uint16_t> hx((size_t)M * K), hw((size_t)N * K);
    {
        std::mt19937 rng(12345);
        std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
        for (auto &v : hx) v = f32_to_bf16(ud(rng));
        for (auto &v : hw) v = f32_to_bf16(ud(rng));
    }
    GpuBuf<uint16_t> dx((size_t)M * K), dw((size_t)N * K);
    // vision_linear_bias takes the bias in the activation dtype (bf16 here); zeros so the add is cheap.
    GpuBuf<uint16_t> db((size_t)N);
    const size_t y_bytes = (out_act == Act::F32) ? (size_t)M * N * 4 : (size_t)M * N * 2;
    GpuBuf<uint8_t> dy(y_bytes);
    STRIX_HIP_CHECK(hipMemcpy(dx.ptr, hx.data(), hx.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    STRIX_HIP_CHECK(hipMemcpy(dw.ptr, hw.data(), hw.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    if (use_vlb) STRIX_HIP_CHECK(hipMemset(db.ptr, 0, (size_t)N * sizeof(uint16_t)));

    auto gemm = [&](void *y) {
        if (use_vlb)
            kernels::vision_linear_bias(dx.ptr, dw.ptr, db.ptr, y, M, N, K, Act::BF16, stream_);
        else
            kernels::linear_bf16w_wmma(dx.ptr, dw.ptr, y, M, N, K, Act::BF16, out_act, stream_);
    };

    hipStream_t stream = nullptr;
    stream_ = stream;
    STRIX_HIP_CHECK(hipStreamCreate(&stream));
    // 8 untimed warmups so the SMU clocks settle (bench_ht4's protocol).
    for (int i = 0; i < 8; ++i)
        gemm(dy.ptr);
    STRIX_HIP_CHECK(hipStreamSynchronize(stream));

    std::vector<double> samples;
    hipEvent_t ev0, ev1;
    STRIX_HIP_CHECK(hipEventCreate(&ev0));
    STRIX_HIP_CHECK(hipEventCreate(&ev1));
    for (int i = 0; i < trials; ++i) {
        STRIX_HIP_CHECK(hipEventRecord(ev0, stream));
        gemm(dy.ptr);
        STRIX_HIP_CHECK(hipEventRecord(ev1, stream));
        STRIX_HIP_CHECK(hipEventSynchronize(ev1));
        float ms = 0;
        STRIX_HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
        samples.push_back((double)ms);
    }
    STRIX_HIP_CHECK(hipEventDestroy(ev0));
    STRIX_HIP_CHECK(hipEventDestroy(ev1));
    STRIX_HIP_CHECK(hipStreamDestroy(stream));

    std::sort(samples.begin(), samples.end());
    Result r;
    r.ms = samples[samples.size() / 2];
    r.tflops = (2.0 * (double)M * N * K) / (r.ms * 1e-3) / 1e12;
    r.gb_s = ((double)N * K * 2) / (r.ms * 1e-3) / 1e9;
    return r;
}

}  // namespace

int main(int argc, char **argv) {
    const int trials = (argc > 1) ? std::atoi(argv[1]) : 5;

    hipDeviceProp_t prop {};
    STRIX_HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("device: %s  CUs=%d  mem=%.1f GB  clock=%.0f MHz\n", prop.name, prop.multiProcessorCount,
                prop.totalGlobalMem / (1024.0 * 1024 * 1024), prop.clockRate / 1000.0);
    std::printf("trials=%d (median), 8 warmups each; wan rows bench BOTH kernels (vlb vs wmma), out=BF16 unless noted\n\n",
                trials);

    // Qwen-Image-2.1 MMDiT per-stream projections: hidden 4096, FFN 12288.
    // M = sequence tokens: 4096 = 1024^2 with 2x2 patchify, 16384 = 1024^2 with patch 1,
    // 8192 = CFG batch-2 at 4096 tokens. M=1/32 are below kWmmaMinTokens (reference only).
    const Shape shapes[] = {
        {"calib square-8k", 8192, 8192, 8192, true},
        {"calib 16k x 8k", 16384, 8192, 8192, true},
        {"dit qkv     M=4096", 4096, 12288, 4096},
        {"dit o       M=4096", 4096, 4096, 4096},
        {"dit ffn_up  M=4096", 4096, 12288, 4096},
        {"dit ffn_dn  M=4096", 4096, 4096, 12288},
        {"dit qkv     M=16384", 16384, 12288, 4096},
        {"dit o       M=16384", 16384, 4096, 4096},
        {"dit ffn_up  M=16384", 16384, 12288, 4096},
        {"dit ffn_dn  M=16384", 16384, 4096, 12288},
        {"dit qkv     M=8192 (CFG2)", 8192, 12288, 4096},
        {"dit ffn_dn  M=8192 (CFG2)", 8192, 4096, 12288},
        {"dit qkv     M=32", 32, 12288, 4096},
        {"dit qkv     M=1", 1, 12288, 4096},
        // Wan2.2-TI2V-5B DiT: hidden 3072 (24 heads x 128), ffn 14336, 30 layers.
        // M=2304 = 512px short-test tokens; M=27280 = 704x1280 ref-scale tokens (GEMM-only rows,
        // hang-safe: the size-dependent hang lives in the attention/workspace path, not here).
        {"wan qkv/o   M=2304", 2304, 3072, 3072, false, true},
        {"wan ffn_up  M=2304", 2304, 14336, 3072, false, true},
        {"wan ffn_dn  M=2304", 2304, 3072, 14336, false, true},
        {"wan qkv/o   M=27280", 27280, 3072, 3072, false, true},
        {"wan ffn_up  M=27280", 27280, 14336, 3072, false, true},
        {"wan ffn_dn  M=27280", 27280, 3072, 14336, false, true},
        // LTX-2.5 video DiT feed-forward: hidden 4096 (32 heads x 128), ffn 16384. M=11776 = 46 latent
        // frames x 16 x 16 at 512px. These are the ff_video GEMMs (weights 134 MB, exceed L2).
        {"ltx2 ff_up  M=11776", 11776, 16384, 4096, false, true},
        {"ltx2 ff_dn  M=11776", 11776, 4096, 16384, false, true},
        // Wan2.2 VAE decode VT conv3d shapes (anchor7 log): the long-K GEMMs behind im2col.
        {"vae vt0 3520x1024x27648", 3520, 1024, 27648, false, true},
        {"vae vt1 14080x1024x27648", 14080, 1024, 27648, false, true},
        {"vae vt2 56320x512x27648", 56320, 512, 27648, false, true},
        {"vae vt3 56320x512x13824", 56320, 512, 13824, false, true},
    };

    double calib_peak = 0;
    for (const Shape &s : shapes)
        if (s.calibration) calib_peak = std::max(calib_peak, bench(s, Act::BF16, trials).tflops);

    std::printf("%-34s %6s %6s %6s %10s %9s %9s %7s\n", "shape", "M", "N", "K", "ms", "TFLOPS", "GB/s(w)", "%peak");
    double dit_min_ratio = 1e30;
    bool dit_seen = false;
    for (const Shape &s : shapes) {
        if (s.wan) {
            // The two candidate GEMM kernels side by side: the dev-stage vision_linear_bias the
            // video path uses today vs the tuned linear_bf16w_wmma family the bench calibrates on.
            const Result rv = bench(s, Act::BF16, trials, true);
            const Result rw = bench(s, Act::BF16, trials, false);
            const char *names[2] = {"  vlb vision_linear_bias", "  wmma linear_bf16w_wmma"};
            const Result *rs[2] = {&rv, &rw};
            for (int k = 0; k < 2; ++k) {
                const Result &r = *rs[k];
                const double ratio = 100.0 * r.tflops / calib_peak;
                std::printf("%-34s %6lld %6lld %6lld %10.3f %9.1f %9.1f %6.1f%%\n", names[k],
                            (long long)s.M, (long long)s.N, (long long)s.K, r.ms, r.tflops, r.gb_s, ratio);
            }
            std::printf("%-34s -> wmma/vlb = %.2fx\n", "", rw.tflops / (rv.tflops > 0 ? rv.tflops : 1.0));
            continue;
        }
        const Result r = bench(s, Act::BF16, trials);
        const double ratio = 100.0 * r.tflops / calib_peak;
        std::printf("%-34s %6lld %6lld %6lld %10.3f %9.1f %9.1f %6.1f%%%s\n", s.name, (long long)s.M, (long long)s.N,
                    (long long)s.K, r.ms, r.tflops, r.gb_s, ratio, s.calibration ? "  (calib)" : "");
        if (!s.calibration && s.M >= 4096) {
            dit_min_ratio = std::min(dit_min_ratio, ratio);
            dit_seen = true;
        }
    }

    // One FP32-output row to show the out-act cost at the heaviest DiT shape.
    const Result r32 = bench({"dit ffn_dn M=16384 (out F32)", 16384, 4096, 12288}, Act::F32, trials);
    std::printf("\nout=F32 reference: %-24s %10.3f ms %9.1f TFLOPS\n", "dit ffn_dn M=16384", r32.ms, r32.tflops);

    if (dit_seen) {
        std::printf("\nGate: worst DiT row (M>=4096) = %.1f%% of calibration peak (%.1f TFLOPS) - %s\n", dit_min_ratio,
                    calib_peak, dit_min_ratio >= 80.0 ? "PASS (>=80%)" : "FAIL (<80%): consider a hipBLASLt escape hatch");
    }
    return 0;
}
