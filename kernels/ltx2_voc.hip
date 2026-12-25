// LTX-2.5 vocoder kernels (LTX2VocoderWithBWE). See runtime/ltx2_voc.hpp for the structure.
//
// The vocoder is a 1D conv net over the time axis. All convs run channels-LAST [L, C] on the device
// (the diffusers module is channels-first [B, C, L]; the runtime transposes at the boundaries). The
// building blocks here:
//   - snakebeta:  x + sin(x*exp(alpha))^2 / (exp(beta)+eps), per-channel alpha/beta (logscale).
//   - im2col_1d:  dilated "same"-pad unfold for Conv1d. out[l, c*k + tap] = x[l + tap*d - p, c]
//                 (0 when OOB), tap order (c, tap) c-outer matching a Conv1d weight [Cout, Cin, k]
//                 reshaped row-major to [Cout, Cin*k], so vision_linear_bias consumes it verbatim.

#include "kernels/ltx2_voc.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/math_utils.hpp"

#include <hip/hip_runtime.h>

#include <cmath>

namespace strix::kernels {
namespace {

constexpr int64_t kVocBlock = 256;

unsigned voc_grid(int64_t total) {
    const int64_t need = (total + kVocBlock - 1) / kVocBlock;
    return (unsigned)(need < 1 ? 1 : (need > (1LL << 22) ? (1LL << 22) : need));
}

// SnakeBeta over a flat channels-last buffer: element i has channel i % C. alpha/beta are [C] bf16
// stored in logscale (the kernel exponentiates them). out = x + sin(x*exp(alpha))^2 / (exp(beta)+eps).
__global__ void snakebeta_kernel(const uint16_t *x, const uint16_t *alpha, const uint16_t *beta, uint16_t *out,
                                 int64_t n, int64_t C, float eps) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        const int64_t c = i % C;
        const float xv = bf16_bits_to_f32(x[i]);
        const float a = expf(bf16_bits_to_f32(alpha[c]));
        const float b = expf(bf16_bits_to_f32(beta[c]));
        const float s = sinf(xv * a);
        out[i] = f32_to_bf16_bits(xv + (s * s) / (b + eps));
    }
}

// Dilated "same"-pad unfold for Conv1d over channels-last [L, C]. p = (k-1)*d/2 (the symmetric pad
// PyTorch's padding="same" uses for stride 1). out[l, c*k + tap] = x[l + tap*d - p, c], 0 when OOB.
// The (c, tap) c-outer tap order matches a Conv1d weight [Cout, Cin, k] reshaped to [Cout, Cin*k].
__global__ void im2col_1d_kernel(const uint16_t *x, uint16_t *out, int64_t L, int64_t C, int64_t k, int64_t d,
                                 int64_t p, int64_t ld) {
    const int64_t K = C * k;
    const int64_t total = L * K;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t kk = idx % K;
        const int64_t l = idx / K;
        const int64_t c = kk / k, tap = kk % k;
        const int64_t j = l + tap * d - p;
        uint16_t v = 0;
        if (j >= 0 && j < L) v = x[j * C + c];
        out[l * ld + kk] = v;
    }
}

}  // namespace

void snakebeta(const void *x, const void *alpha, const void *beta, void *out, int64_t n, int64_t C, float eps,
               hipStream_t stream) {
    const char *fn = "snakebeta";
    STRIX_CHECK(x != nullptr && alpha != nullptr && beta != nullptr && out != nullptr, fn, ": null pointer");
    STRIX_CHECK(n >= 0 && C >= 1, fn, ": n=", n, " C=", C);
    snakebeta_kernel<<<voc_grid(n), kVocBlock, 0, stream>>>((const uint16_t *)x, (const uint16_t *)alpha,
                                                            (const uint16_t *)beta, (uint16_t *)out, n, C, eps);
    STRIX_HIP_CHECK(hipGetLastError(), fn, ": launch");
}

void im2col_1d(const void *x, void *out, int64_t L, int64_t C, int64_t k, int64_t d, int64_t p, int64_t ld,
               hipStream_t stream) {
    const char *fn = "im2col_1d";
    STRIX_CHECK(x != nullptr && out != nullptr, fn, ": null pointer");
    STRIX_CHECK(L >= 1 && C >= 1 && k >= 1 && d >= 1, fn, ": L=", L, " C=", C, " k=", k, " d=", d);
    STRIX_CHECK(ld >= C * k, fn, ": ld ", ld, " < C*k ", C * k);
    im2col_1d_kernel<<<voc_grid(L * C * k), kVocBlock, 0, stream>>>((const uint16_t *)x, (uint16_t *)out, L, C, k, d,
                                                                    p, ld);
    STRIX_HIP_CHECK(hipGetLastError(), fn, ": launch");
}

}  // namespace strix::kernels
