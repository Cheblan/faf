// test_ltx2_voc_kernels: CPU-vs-GPU check of the LTX-2.5 vocoder kernels (kernels/ltx2_voc.hip).
// im2col_1d is a pure rearrangement -> bit-exact gate. snakebeta uses expf/sinf, so it is compared
// with a small absolute tolerance (the GPU's transcendental rounding vs the CPU reference).

#include "kernels/ltx2_voc.hpp"
#include "runtime/device_buffer.hpp"

#include <common/bf16.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
int g_pass = 0;

void report(const std::string &name, size_t n, size_t mism) {
    if (mism == 0) {
        ++g_pass;
        std::printf("  PASS  %-28s (%zu elems)\n", name.c_str(), n);
    } else {
        ++g_fail;
        std::printf("  FAIL  %-28s (%zu/%zu mismatch)\n", name.c_str(), mism, n);
    }
}

std::vector<uint16_t> rand_bits(size_t n, std::mt19937 &rng) {
    std::vector<uint16_t> v(n);
    std::uniform_int_distribution<unsigned> d(0, 0xFFFF);
    for (auto &x : v) x = (uint16_t)d(rng);
    return v;
}

// ---- CPU references ----

void cpu_im2col_1d(const std::vector<uint16_t> &x, std::vector<uint16_t> &out, int64_t L, int64_t C, int64_t k,
                   int64_t d, int64_t p, int64_t ld) {
    const int64_t K = C * k;
    for (int64_t l = 0; l < L; ++l)
        for (int64_t kk = 0; kk < K; ++kk) {
            const int64_t c = kk / k, tap = kk % k;
            const int64_t j = l + tap * d - p;
            uint16_t v = 0;
            if (j >= 0 && j < L) v = x[j * C + c];
            out[l * ld + kk] = v;
        }
}

void cpu_snakebeta(const std::vector<uint16_t> &x, const std::vector<uint16_t> &alpha,
                   const std::vector<uint16_t> &beta, std::vector<uint16_t> &out, int64_t n, int64_t C, float eps) {
    for (int64_t i = 0; i < n; ++i) {
        const int64_t c = i % C;
        const float xv = strix::bf16_bits_to_f32(x[i]);
        const float a = expf(strix::bf16_bits_to_f32(alpha[c]));
        const float b = expf(strix::bf16_bits_to_f32(beta[c]));
        const float s = sinf(xv * a);
        out[i] = strix::f32_to_bf16_bits(xv + (s * s) / (b + eps));
    }
}

}  // namespace

int main() {
    std::printf("test_ltx2_voc_kernels: CPU-vs-GPU checks\n");
    std::mt19937 rng(12345);

    // ---- im2col_1d (bit-exact) ----
    {
        const int64_t L = 17, C = 8, k = 3, d = 5, p = (k - 1) * d / 2;  // p = 5
        const int64_t K = C * k, ld = K;
        auto x = rand_bits((size_t)(L * C), rng);
        std::vector<uint16_t> gpu((size_t)(L * ld), 0), cpu((size_t)(L * ld), 0);
        void *d_x, *d_out;
        hipMalloc(&d_x, x.size() * 2);
        hipMalloc(&d_out, gpu.size() * 2);
        hipMemcpy(d_x, x.data(), x.size() * 2, hipMemcpyHostToDevice);
        strix::kernels::im2col_1d(d_x, d_out, L, C, k, d, p, ld, 0);
        hipMemcpy(gpu.data(), d_out, gpu.size() * 2, hipMemcpyDeviceToHost);
        hipFree(d_x);
        hipFree(d_out);
        cpu_im2col_1d(x, cpu, L, C, k, d, p, ld);
        size_t mism = 0;
        for (size_t i = 0; i < gpu.size(); ++i) mism += gpu[i] != cpu[i];
        report("im2col_1d k3 d5", (size_t)(L * ld), mism);
    }

    // ---- snakebeta (tolerance) ----
    {
        const int64_t n = 4096, C = 64;
        auto x = rand_bits((size_t)n, rng);
        auto alpha = rand_bits((size_t)C, rng);
        auto beta = rand_bits((size_t)C, rng);
        std::vector<uint16_t> gpu((size_t)n), cpu((size_t)n);
        void *d_x, *d_a, *d_b, *d_out;
        hipMalloc(&d_x, x.size() * 2);
        hipMalloc(&d_a, alpha.size() * 2);
        hipMalloc(&d_b, beta.size() * 2);
        hipMalloc(&d_out, gpu.size() * 2);
        hipMemcpy(d_x, x.data(), x.size() * 2, hipMemcpyHostToDevice);
        hipMemcpy(d_a, alpha.data(), alpha.size() * 2, hipMemcpyHostToDevice);
        hipMemcpy(d_b, beta.data(), beta.size() * 2, hipMemcpyHostToDevice);
        strix::kernels::snakebeta(d_x, d_a, d_b, d_out, n, C, 1e-9f, 0);
        hipMemcpy(gpu.data(), d_out, gpu.size() * 2, hipMemcpyDeviceToHost);
        hipFree(d_x);
        hipFree(d_a);
        hipFree(d_b);
        hipFree(d_out);
        cpu_snakebeta(x, alpha, beta, cpu, n, C, 1e-9f);
        size_t mism = 0;
        double worst = 0;
        for (size_t i = 0; i < gpu.size(); ++i) {
            const float g = strix::bf16_bits_to_f32(gpu[i]), c = strix::bf16_bits_to_f32(cpu[i]);
            const float e = std::fabs(g - c);
            worst = std::max(worst, (double)e);
            if (e > 1e-2f) ++mism;  // bf16 rounding + transcendental tolerance
        }
        report("snakebeta (tol 1e-2)", (size_t)n, mism);
        std::printf("        worst abs diff %.3e\n", worst);
    }

    std::printf("test_ltx2_voc_kernels: %d pass, %d fail\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
