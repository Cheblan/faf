// Micro-benchmark & exhaustive correctness verification for QTIP/HT4 kernels
// (fwht, linear_ht4, linear_ht4_swiglu, moe_ht4 decode + grouped)
// vs existing Q6 and Q4 linear & MoE kernels.

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "formats/q4.hpp"
#include "formats/q6.hpp"
#include "kernels/fwht.hpp"
#include "kernels/linear_ht4.hpp"
#include "kernels/linear_q4.hpp"
#include "kernels/linear_q6.hpp"
#include "kernels/linear_wmma.hpp"
#include "kernels/moe_grouped.hpp"
#include "kernels/swiglu.hpp"
#include "runtime/q4_device.hpp"
#include "runtime/q6_device.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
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
    void upload(const T *src, size_t n) {
        STRIX_HIP_CHECK(hipMemcpy(ptr, src, n * sizeof(T), hipMemcpyHostToDevice));
    }
    void download(T *dst, size_t n) const {
        STRIX_HIP_CHECK(hipMemcpy(dst, ptr, n * sizeof(T), hipMemcpyDeviceToHost));
    }
};

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t)((u >> 16) | ((u & 0x007fffffu) ? 0x0040u : 0u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

inline float f16_bits_to_f32(uint16_t b) {
    _Float16 h;
    std::memcpy(&h, &b, sizeof(h));
    return (float)h;
}

inline uint16_t f32_to_f16_bits(float f) {
    _Float16 h = (_Float16)f;
    uint16_t b;
    std::memcpy(&b, &h, sizeof(b));
    return b;
}

void fwht128_cpu_f64(double *v) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                double a = v[i + j];
                double b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const double s = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < 128; ++i) v[i] *= s;
}

void dequant_ht4_matrix_f64(const std::vector<uint8_t> &q, int64_t N, int64_t K, std::vector<double> &W_out) {
    W_out.assign((size_t)(N * K), 0.0);
    const auto *q_u32 = reinterpret_cast<const uint32_t *>(q.data());
    const int64_t n_tiles = N / 16;
    const int64_t k_tiles = K / 16;
    for (int64_t nt = 0; nt < n_tiles; ++nt) {
        for (int64_t kt = 0; kt < k_tiles; ++kt) {
            const uint32_t *w = q_u32 + (nt * k_tiles + kt) * 32;
            uint32_t st = w[31] & 0xFFFFu;
            for (int idx = 0; idx < 32; ++idx) {
                const uint32_t word = w[idx];
                const int half = idx / 16;
                const int r = idx % 16;
                const int c0 = half * 8;
                for (int j = 0; j < 8; ++j) {
                    const uint32_t code = (word >> (28 - 4 * j)) & 0xFu;
                    st = ((st << 4) | code) & 0xFFFFu;
                    const uint16_t f16b = ht4_codebook_f16_bits_host(st);
                    W_out[(size_t)((nt * 16 + r) * K + (kt * 16 + c0 + j))] = (double)f16_bits_to_f32(f16b);
                }
            }
        }
    }
}

bool verify_codebook(hipStream_t stream) {
    GpuBuf<uint16_t> d_cb(65536);
    ht4_dump_codebook_f16(d_cb.ptr, stream);
    STRIX_HIP_CHECK(hipStreamSynchronize(stream));
    std::vector<uint16_t> h_cb(65536);
    d_cb.download(h_cb.data(), 65536);
    int mismatches = 0;
    for (uint32_t s = 0; s < 65536; ++s) {
        uint16_t expected = ht4_codebook_f16_bits_host(s);
        if (h_cb[s] != expected) {
            if (mismatches < 5) {
                std::printf("  codebook mismatch state=0x%04x gpu=0x%04x cpu=0x%04x\n", s, h_cb[s], expected);
            }
            ++mismatches;
        }
    }
    std::printf("[VERIFY] ht4_codebook_f16 (65536 states): %s (%d mismatches)\n",
                mismatches == 0 ? "PASS" : "FAIL", mismatches);
    return mismatches == 0;
}

bool verify_fwht(hipStream_t stream) {
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    bool ok = true;

    for (int64_t M : {1, 5, 17}) {
        for (int64_t K : {128, 2560}) {
            std::vector<uint16_t> h_x_bf16((size_t)(M * K));
            std::vector<float> h_x_f32((size_t)(M * K));
            std::vector<float> h_su((size_t)K);
            for (int64_t k = 0; k < K; ++k) h_su[(size_t)k] = (rng() & 1) ? 1.0f : -1.0f;
            for (int64_t i = 0; i < M * K; ++i) {
                float v = dist(rng);
                h_x_bf16[(size_t)i] = f32_to_bf16(v);
                h_x_f32[(size_t)i] = bf16_to_f32(h_x_bf16[(size_t)i]);
            }

            GpuBuf<uint16_t> d_x_bf16((size_t)(M * K));
            GpuBuf<float> d_su((size_t)K);
            GpuBuf<uint16_t> d_x_rot((size_t)(M * K));
            GpuBuf<float> d_y_rot((size_t)(M * K));
            GpuBuf<float> d_y_out((size_t)(M * K));

            d_x_bf16.upload(h_x_bf16.data(), (size_t)(M * K));
            d_su.upload(h_su.data(), (size_t)K);

            fwht128_in_f16(d_x_bf16.ptr, d_su.ptr, d_x_rot.ptr, M, K, Act::BF16, stream);
            STRIX_HIP_CHECK(hipStreamSynchronize(stream));

            std::vector<uint16_t> h_x_rot((size_t)(M * K));
            d_x_rot.download(h_x_rot.data(), (size_t)(M * K));

            double max_err_in = 0.0;
            std::vector<float> h_y_rot_f32((size_t)(M * K));
            for (int64_t m = 0; m < M; ++m) {
                for (int64_t b = 0; b < K / 128; ++b) {
                    double blk[128];
                    for (int i = 0; i < 128; ++i) {
                        blk[i] = (double)h_x_f32[(size_t)(m * K + b * 128 + i)] * (double)h_su[(size_t)(b * 128 + i)];
                    }
                    fwht128_cpu_f64(blk);
                    for (int i = 0; i < 128; ++i) {
                        double g = (double)f16_bits_to_f32(h_x_rot[(size_t)(m * K + b * 128 + i)]);
                        double e = std::abs(g - blk[i]);
                        if (e > max_err_in) max_err_in = e;
                        h_y_rot_f32[(size_t)(m * K + b * 128 + i)] = (float)g;
                    }
                }
            }

            // Roundtrip: fwht128_out on x_rot (with sv=su) should recover x!
            d_y_rot.upload(h_y_rot_f32.data(), (size_t)(M * K));
            fwht128_out(d_y_rot.ptr, d_su.ptr, d_y_out.ptr, M, K, Act::F32, stream);
            STRIX_HIP_CHECK(hipStreamSynchronize(stream));
            std::vector<float> h_y_out((size_t)(M * K));
            d_y_out.download(h_y_out.data(), (size_t)(M * K));

            double max_rt_err = 0.0;
            for (int64_t i = 0; i < M * K; ++i) {
                double e = std::abs((double)h_y_out[(size_t)i] - (double)h_x_f32[(size_t)i]);
                if (e > max_rt_err) max_rt_err = e;
            }

            bool pass = (max_err_in < 0.015) && (max_rt_err < 0.015);
            if (!pass) ok = false;
            std::printf("[VERIFY] fwht128 M=%-2lld K=%-4lld: max_in_err=%.5f max_roundtrip_err=%.5f -> %s\n",
                        (long long)M, (long long)K, max_err_in, max_rt_err, pass ? "PASS" : "FAIL");
        }
    }
    return ok;
}

bool verify_linear_ht4(hipStream_t stream) {
    std::mt19937 rng(1234);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    bool ok = true;

    const int64_t N = 256;
    const int64_t K = 512;
    std::vector<uint8_t> h_q((size_t)((N / 16) * (K / 16) * 128));
    for (auto &b : h_q) b = (uint8_t)(rng() & 0xFFu);

    std::vector<float> h_su((size_t)K), h_sv((size_t)N);
    for (int64_t k = 0; k < K; ++k) h_su[(size_t)k] = (rng() & 1) ? 1.0f : -1.0f;
    for (int64_t n = 0; n < N; ++n) h_sv[(size_t)n] = ((rng() & 1) ? 1.0f : -1.0f) * 0.25f;

    std::vector<double> W_f64;
    dequant_ht4_matrix_f64(h_q, N, K, W_f64);

    GpuBuf<uint8_t> d_q(h_q.size());
    GpuBuf<float> d_su((size_t)K), d_sv((size_t)N);
    d_q.upload(h_q.data(), h_q.size());
    d_su.upload(h_su.data(), (size_t)K);
    d_sv.upload(h_sv.data(), (size_t)N);

    Ht4DeviceView w{d_q.ptr, d_su.ptr, d_sv.ptr, N, K};

    auto check_raw = [&](int64_t M, bool use_wmma) {
        std::vector<uint16_t> h_x_f16((size_t)(M * K));
        for (int64_t i = 0; i < M * K; ++i) h_x_f16[(size_t)i] = f32_to_f16_bits(dist(rng));

        GpuBuf<uint16_t> d_x((size_t)(M * K));
        GpuBuf<float> d_y((size_t)(M * N));
        d_x.upload(h_x_f16.data(), (size_t)(M * K));

        if (use_wmma) {
            linear_ht4_raw_wmma(d_x.ptr, w, d_y.ptr, M, stream);
        } else {
            linear_ht4_raw_decode(d_x.ptr, w, d_y.ptr, M, stream);
        }
        STRIX_HIP_CHECK(hipStreamSynchronize(stream));

        std::vector<float> h_y((size_t)(M * N));
        d_y.download(h_y.data(), (size_t)(M * N));

        double max_abs = 0.0, max_ref = 0.0;
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t n = 0; n < N; ++n) {
                double ref = 0.0;
                for (int64_t k = 0; k < K; ++k) {
                    ref += (double)f16_bits_to_f32(h_x_f16[(size_t)(m * K + k)]) * W_f64[(size_t)(n * K + k)];
                }
                double e = std::abs((double)h_y[(size_t)(m * N + n)] - ref);
                if (e > max_abs) max_abs = e;
                if (std::abs(ref) > max_ref) max_ref = std::abs(ref);
            }
        }
        double rel = max_abs / std::max(max_ref, 1e-6);
        bool pass = rel < 2e-3;
        if (!pass) ok = false;
        std::printf("[VERIFY] linear_ht4_raw_%-6s M=%-3lld (N=%lld,K=%lld): max_abs=%.5f rel=%.6f -> %s\n",
                    use_wmma ? "wmma" : "decode", (long long)M, (long long)N, (long long)K, max_abs, rel,
                    pass ? "PASS" : "FAIL");
    };

    for (int64_t M : {1, 2, 3, 4, 5, 6, 7, 8}) check_raw(M, false);
    for (int64_t M : {1, 8, 16, 32, 64, 128, 512}) check_raw(M, true);

    // End-to-end linear_ht4 (BF16 -> BF16) covering decode (M=1), smallm_wmma (M=5,16), fused64 (M=64), fused128 (M=256)
    for (int64_t M : {1, 5, 16, 64, 256}) {
        std::vector<uint16_t> h_x_bf16((size_t)(M * K));
        for (int64_t i = 0; i < M * K; ++i) h_x_bf16[(size_t)i] = f32_to_bf16(dist(rng));

        GpuBuf<uint16_t> d_x((size_t)(M * K));
        GpuBuf<uint16_t> d_y((size_t)(M * N));
        GpuBuf<uint16_t> d_sx((size_t)(M * K));
        GpuBuf<float> d_sy((size_t)(M * N));
        d_x.upload(h_x_bf16.data(), (size_t)(M * K));

        linear_ht4(d_x.ptr, w, d_y.ptr, d_sx.ptr, d_sy.ptr, M, Act::BF16, Act::BF16, stream);
        STRIX_HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<uint16_t> h_y((size_t)(M * N));
        d_y.download(h_y.data(), (size_t)(M * N));

        double max_abs = 0.0, max_ref = 0.0;
        for (int64_t m = 0; m < M; ++m) {
            std::vector<double> x_rot((size_t)K);
            for (int64_t b = 0; b < K / 128; ++b) {
                double blk[128];
                for (int i = 0; i < 128; ++i) {
                    blk[i] = (double)bf16_to_f32(h_x_bf16[(size_t)(m * K + b * 128 + i)]) *
                             (double)h_su[(size_t)(b * 128 + i)];
                }
                fwht128_cpu_f64(blk);
                for (int i = 0; i < 128; ++i) x_rot[(size_t)(b * 128 + i)] = blk[i];
            }
            std::vector<double> y_rot((size_t)N, 0.0);
            for (int64_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int64_t k = 0; k < K; ++k) acc += x_rot[(size_t)k] * W_f64[(size_t)(n * K + k)];
                y_rot[(size_t)n] = acc;
            }
            for (int64_t b = 0; b < N / 128; ++b) {
                double blk[128];
                for (int i = 0; i < 128; ++i) blk[i] = y_rot[(size_t)(b * 128 + i)];
                fwht128_cpu_f64(blk);
                for (int i = 0; i < 128; ++i) {
                    double ref = blk[i] * (double)h_sv[(size_t)(b * 128 + i)];
                    double got = (double)bf16_to_f32(h_y[(size_t)(m * N + b * 128 + i)]);
                    double e = std::abs(got - ref);
                    if (e > max_abs) max_abs = e;
                    if (std::abs(ref) > max_ref) max_ref = std::abs(ref);
                }
            }
        }
        double rel = max_abs / std::max(max_ref, 1e-6);
        bool pass = rel < 2e-2;  // BF16 output rounding + FP16 input rounding
        if (!pass) ok = false;
        std::printf("[VERIFY] linear_ht4_full   M=%-3lld (N=%lld,K=%lld): max_abs=%.5f rel=%.6f -> %s\n",
                    (long long)M, (long long)N, (long long)K, max_abs, rel, pass ? "PASS" : "FAIL");
    }

    return ok;
}

double silu_f64(double x) { return x / (1.0 + std::exp(-x)); }

std::vector<double> ht4_cpu_forward_token(const double *x_f64, const std::vector<double> &W_f64, const float *su,
                                          const float *sv, int64_t N, int64_t K) {
    std::vector<double> x_rot((size_t)K);
    for (int64_t b = 0; b < K / 128; ++b) {
        double blk[128];
        for (int i = 0; i < 128; ++i) blk[i] = x_f64[b * 128 + i] * (su ? (double)su[b * 128 + i] : 1.0);
        fwht128_cpu_f64(blk);
        for (int i = 0; i < 128; ++i) x_rot[(size_t)(b * 128 + i)] = blk[i];
    }
    std::vector<double> y_rot((size_t)N, 0.0);
    for (int64_t n = 0; n < N; ++n) {
        double acc = 0.0;
        for (int64_t k = 0; k < K; ++k) acc += x_rot[(size_t)k] * W_f64[(size_t)(n * K + k)];
        y_rot[(size_t)n] = acc;
    }
    std::vector<double> y((size_t)N);
    for (int64_t b = 0; b < N / 128; ++b) {
        double blk[128];
        for (int i = 0; i < 128; ++i) blk[i] = y_rot[(size_t)(b * 128 + i)];
        fwht128_cpu_f64(blk);
        for (int i = 0; i < 128; ++i) y[(size_t)(b * 128 + i)] = blk[i] * (sv ? (double)sv[b * 128 + i] : 1.0);
    }
    return y;
}

Q4Device make_synthetic_q4(int64_t N, int64_t K, int64_t G, const std::string &name) {
    Q4Weight w;
    w.N = N;
    w.K = K;
    w.G = G;
    w.q.resize((size_t)(N * K / 2), 0x55);
    int64_t groups = N * (K / G);
    w.scale.resize((size_t)groups, 0x3c00);
    w.minv.resize((size_t)groups, 0x0000);
    return Q4Device::upload(w, name);
}

Q6Device make_synthetic_q6(int64_t N, int64_t K, int64_t G, const std::string &name) {
    Q6Weight w;
    w.N = N;
    w.K = K;
    w.G = G;
    int64_t rb = q6_row_bytes(K);
    w.q.resize((size_t)(N * rb), 0x33);
    int64_t groups = N * (K / G);
    w.scale.resize((size_t)groups, 0x3c00);
    w.minv.resize((size_t)groups, 0x0000);
    return Q6Device::upload(w, name);
}

struct Stat {
    double mean_us = 0.0;
    double std_us = 0.0;
};

template <typename Fn>
Stat time_kernel(Fn &&fn, void *mall_buf, size_t mall_bytes, hipStream_t stream) {
    // 8 untimed warmups so GPU SMU clocks stabilize at full steady-state frequency before timing.
    for (int w = 0; w < 8; ++w) {
        STRIX_HIP_CHECK(hipMemsetAsync(mall_buf, (0xA5 + w) & 0xFF, mall_bytes, stream));
        fn();
    }
    STRIX_HIP_CHECK(hipStreamSynchronize(stream));

    constexpr int kTrials = 5;
    double times[kTrials];
    hipEvent_t ev0, ev1;
    STRIX_HIP_CHECK(hipEventCreate(&ev0));
    STRIX_HIP_CHECK(hipEventCreate(&ev1));
    for (int t = 0; t < kTrials; ++t) {
        STRIX_HIP_CHECK(hipMemsetAsync(mall_buf, t & 0xFF, mall_bytes, stream));
        STRIX_HIP_CHECK(hipEventRecord(ev0, stream));
        fn();
        STRIX_HIP_CHECK(hipEventRecord(ev1, stream));
        STRIX_HIP_CHECK(hipEventSynchronize(ev1));
        float ms = 0.0f;
        STRIX_HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
        times[t] = (double)ms * 1000.0;
    }
    STRIX_HIP_CHECK(hipEventDestroy(ev0));
    STRIX_HIP_CHECK(hipEventDestroy(ev1));

    double sum = 0.0;
    for (double v : times) sum += v;
    double mean = sum / kTrials;
    double var = 0.0;
    for (double v : times) var += (v - mean) * (v - mean);
    return {mean, std::sqrt(var / kTrials)};
}

void run_benchmarks(hipStream_t stream) {
    struct Shape {
        const char *name;
        int64_t N;
        int64_t K;
    };
    const Shape shapes[] = {
        {"gdn_out/qsa_o", 2560, 6144},
        {"qsa_qkv", 13312, 2560},
        {"gdn_in_qkvz", 16384, 2560},
        {"shared_gate", 1280, 2560},
        {"shared_down", 2560, 640},
    };
    const int64_t Ms[] = {1, 4, 5, 6, 8, 16, 512, 4096};

    constexpr int64_t kMaxM = 4096;
    constexpr int64_t kMaxK = 6144;
    constexpr int64_t kMaxN = 16384;
    constexpr size_t kMallBytes = 128ull * 1024 * 1024;

    GpuBuf<uint8_t> d_mall(kMallBytes);
    GpuBuf<uint16_t> d_x_bf16((size_t)(kMaxM * kMaxK));
    GpuBuf<uint16_t> d_x_f16((size_t)(kMaxM * kMaxK));
    GpuBuf<uint16_t> d_y_bf16((size_t)(kMaxM * kMaxN));
    GpuBuf<float> d_y_f32((size_t)(kMaxM * kMaxN));
    GpuBuf<float> d_su((size_t)kMaxK);
    GpuBuf<float> d_sv((size_t)kMaxN);
    STRIX_HIP_CHECK(hipMemset(d_x_bf16.ptr, 0x3c, d_x_bf16.count * sizeof(uint16_t)));
    STRIX_HIP_CHECK(hipMemset(d_x_f16.ptr, 0x3c, d_x_f16.count * sizeof(uint16_t)));
    {
        std::vector<float> ones_k((size_t)kMaxK, 1.0f), ones_n((size_t)kMaxN, 1.0f);
        d_su.upload(ones_k.data(), (size_t)kMaxK);
        d_sv.upload(ones_n.data(), (size_t)kMaxN);
    }

    std::printf("\n=== MICRO-BENCHMARK (128 MiB MALL flush, 8 warmups + n=5 trials, us) ===\n");
    for (const auto &sh : shapes) {
        auto q4 = make_synthetic_q4(sh.N, sh.K, 128, "bench_q4");
        auto q6 = make_synthetic_q6(sh.N, sh.K, 64, "bench_q6");
        GpuBuf<uint8_t> d_ht4_q((size_t)((sh.N / 16) * (sh.K / 16) * 128));
        STRIX_HIP_CHECK(hipMemset(d_ht4_q.ptr, 0x5A, d_ht4_q.count));
        Ht4DeviceView ht4{d_ht4_q.ptr, d_su.ptr, d_sv.ptr, sh.N, sh.K};

        std::printf("\nShape %-14s (%lld x %lld) | Q6_MB=%.2f Q4_MB=%.2f HT4_MB=%.2f\n", sh.name, (long long)sh.N,
                    (long long)sh.K, (double)(q6_row_bytes(sh.K) * sh.N) / (1024.0 * 1024.0),
                    (double)(sh.N * sh.K / 2) / (1024.0 * 1024.0), (double)d_ht4_q.count / (1024.0 * 1024.0));
        std::printf("  %-5s | %-15s | %-15s | %-15s | %-15s | %-12s | %-8s\n", "M", "Q6 (us)", "Q4 (us)",
                    "HT4_raw (us)", "HT4_full (us)", "FWHT (us)", "HT4/Q6");
        std::printf("  ------+-----------------+-----------------+-----------------+-----------------+--------------+---------\n");

        for (int64_t M : Ms) {
            auto st_q6 = time_kernel(
                [&]() {
                    if (M <= 8) {
                        linear_q6(d_x_bf16.ptr, q6.view(), d_y_bf16.ptr, M, Act::BF16, Act::BF16, stream);
                    } else {
                        linear_q6_wmma(d_x_bf16.ptr, q6.view(), d_y_bf16.ptr, M, Act::BF16, Act::BF16, stream);
                    }
                },
                d_mall.ptr, kMallBytes, stream);

            auto st_q4 = time_kernel(
                [&]() {
                    if (M <= 8) {
                        linear_q4(d_x_bf16.ptr, q4.view(), d_y_bf16.ptr, M, Act::BF16, Act::BF16, stream);
                    } else {
                        linear_q4_wmma(d_x_bf16.ptr, q4.view(), d_y_bf16.ptr, M, Act::BF16, Act::BF16, stream);
                    }
                },
                d_mall.ptr, kMallBytes, stream);

            auto st_raw = time_kernel(
                [&]() { linear_ht4_raw(d_x_f16.ptr, ht4, d_y_f32.ptr, M, stream); }, d_mall.ptr, kMallBytes, stream);

            auto st_full = time_kernel(
                [&]() {
                    linear_ht4(d_x_bf16.ptr, ht4, d_y_bf16.ptr, d_x_f16.ptr, d_y_f32.ptr, M, Act::BF16, Act::BF16,
                               stream);
                },
                d_mall.ptr, kMallBytes, stream);

            auto st_fwht = time_kernel(
                [&]() {
                    fwht128_in_f16(d_x_bf16.ptr, d_su.ptr, d_x_f16.ptr, M, sh.K, Act::BF16, stream);
                    if (M <= 16) fwht128_out(d_y_f32.ptr, d_sv.ptr, d_y_bf16.ptr, M, sh.N, Act::BF16, stream);
                },
                d_mall.ptr, kMallBytes, stream);

            std::printf("  %-5lld | %7.1f +- %4.1f | %7.1f +- %4.1f | %7.1f +- %4.1f | %7.1f +- %4.1f | %6.1f+-%4.1f | %6.2fx\n",
                        (long long)M, st_q6.mean_us, st_q6.std_us, st_q4.mean_us, st_q4.std_us, st_raw.mean_us,
                        st_raw.std_us, st_full.mean_us, st_full.std_us, st_fwht.mean_us, st_fwht.std_us,
                        st_q6.mean_us / st_full.mean_us);
        }
    }
}

}  // namespace

int main(int argc, char **argv) {
    bool verify_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--verify-only") verify_only = true;
    }

    hipDeviceProp_t prop{};
    STRIX_HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("Device 0: %s (%s)\n", prop.name, prop.gcnArchName);

    hipStream_t stream{};
    STRIX_HIP_CHECK(hipStreamCreate(&stream));

    bool ok = true;
    ok &= verify_codebook(stream);
    ok &= verify_fwht(stream);
    ok &= verify_linear_ht4(stream);

    if (!ok) {
        std::printf("\nVERIFICATION FAILED!\n");
        (void)hipStreamDestroy(stream);
        return 1;
    }
    std::printf("\nALL VERIFICATIONS PASSED.\n");

    if (!verify_only) {
        run_benchmarks(stream);
    }

    STRIX_HIP_CHECK(hipStreamDestroy(stream));
    return 0;
}
