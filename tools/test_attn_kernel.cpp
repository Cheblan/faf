// Kernel-level parity: pixtral attention (scalar hd128 kernel vs tiled WMMA kernel) against an
// fp64 CPU reference, at the Wan DiT shape (heads=24, hd=128). The scalar kernel runs at n <= 1024,
// the WMMA kernel above (kDitAttnMinWmma), so each size exercises one path; the CPU reference is
// the ground truth for both.
//
// Usage: test_attn_kernel [n]   (default 512; engine-relevant sizes: 1984, 2304)

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "kernels/vision.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strix;
using namespace strix::kernels;

namespace {

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return static_cast<uint16_t>(u >> 16);
}
inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, sizeof(u));
    return f;
}

}  // namespace

int main(int argc, char **argv) {
    const int64_t n = (argc > 1) ? std::atoll(argv[1]) : 512;
    const int64_t heads = 24, hd = 128;
    const int64_t row = heads * hd;
    const float scale = 1.0f / std::sqrt((float)hd);

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
    std::vector<uint16_t> hq((size_t)n * row), hk((size_t)n * row), hv((size_t)n * row);
    for (auto &v : hq) v = f32_to_bf16(ud(rng));
    for (auto &v : hk) v = f32_to_bf16(ud(rng));
    for (auto &v : hv) v = f32_to_bf16(ud(rng));

    // fp64 CPU reference: per head, S = Q K^T * scale, row softmax, O = P V.
    std::vector<float> ref((size_t)n * row);
    {
        std::vector<double> s((size_t)n * n);
        for (int64_t h = 0; h < heads; ++h) {
            for (int64_t i = 0; i < n; ++i) {
                const uint16_t *qi = &hq[i * row + h * hd];
                double m = -1e300, sum = 0;
                for (int64_t j = 0; j < n; ++j) {
                    const uint16_t *kj = &hk[j * row + h * hd];
                    double dot = 0;
                    for (int64_t d = 0; d < hd; ++d) dot += (double)bf16_to_f32(qi[d]) * bf16_to_f32(kj[d]);
                    s[i * n + j] = dot * scale;
                    if (s[i * n + j] > m) m = s[i * n + j];
                }
                for (int64_t j = 0; j < n; ++j) {
                    s[i * n + j] = std::exp(s[i * n + j] - m);
                    sum += s[i * n + j];
                }
                for (int64_t d = 0; d < hd; ++d) {
                    double acc = 0;
                    for (int64_t j = 0; j < n; ++j) acc += s[i * n + j] * bf16_to_f32(hv[j * row + h * hd + d]);
                    ref[i * row + h * hd + d] = (float)(acc / sum);
                }
            }
        }
    }

    // Engine kernel through the public wrapper (scalar at n <= 1024, WMMA above).
    std::vector<uint16_t> hgq(hq), hgk(hk), hgv(hv), hout((size_t)n * row, 0);
    size_t q_bytes = hq.size() * 2, k_bytes = hk.size() * 2, v_bytes = hv.size() * 2, o_bytes = hout.size() * 2;
    void *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
    STRIX_HIP_CHECK(hipMalloc(&dq, q_bytes));
    STRIX_HIP_CHECK(hipMalloc(&dk, k_bytes));
    STRIX_HIP_CHECK(hipMalloc(&dv, v_bytes));
    STRIX_HIP_CHECK(hipMalloc(&dout, o_bytes));
    STRIX_HIP_CHECK(hipMemcpy(dq, hq.data(), q_bytes, hipMemcpyHostToDevice));
    STRIX_HIP_CHECK(hipMemcpy(dk, hk.data(), k_bytes, hipMemcpyHostToDevice));
    STRIX_HIP_CHECK(hipMemcpy(dv, hv.data(), v_bytes, hipMemcpyHostToDevice));
    pixtral_vision_attn(dq, dk, dv, dout, n, heads, hd, Act::BF16, nullptr);
    STRIX_HIP_CHECK(hipDeviceSynchronize());
    STRIX_HIP_CHECK(hipMemcpy(hout.data(), dout, o_bytes, hipMemcpyDeviceToHost));

    double num = 0, den = 0, max_abs = 0;
    for (size_t i = 0; i < hout.size(); ++i) {
        const double e = (double)bf16_to_f32(hout[i]) - ref[i];
        num += e * e;
        den += (double)ref[i] * ref[i];
        max_abs = std::max(max_abs, std::fabs(e));
    }
    const char *path = (n > 1024) ? "WMMA (tiled)" : "scalar hd128";
    std::printf("n=%lld heads=%lld hd=%lld  path=%s\n", (long long)n, (long long)heads, (long long)hd, path);
    std::printf("engine-vs-CPU-fp64:  rel_L2=%.6f  max_abs=%.6f\n", std::sqrt(num / (den + 1e-30)), max_abs);
    std::printf("%s\n", std::sqrt(num / (den + 1e-30)) < 0.02 ? "PASS (<0.02 bf16 noise)" : "FAIL");
    hipFree(dq);
    hipFree(dk);
    hipFree(dv);
    hipFree(dout);
    return 0;
}
