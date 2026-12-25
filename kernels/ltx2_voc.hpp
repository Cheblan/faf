#pragma once

// LTX-2.5 vocoder kernels (LTX2VocoderWithBWE, audio path). The vocoder is a 1D conv net over the
// time axis; all convs run channels-LAST [L, C] on the device (the diffusers module is channels-first
// [B, C, L]; the runtime transposes at the boundaries). BF16 activations, FP32 math, one rounding at
// the store — the same convention as the rest of the trunk.
//
// Kernels:
//   - snakebeta:  x + sin(x*exp(alpha))^2 / (exp(beta)+eps), per-channel alpha/beta (logscale).
//   - im2col_1d:  dilated "same"-pad unfold for Conv1d.

#include "kernels/types.hpp"
#include "common/hip_runtime.hpp"

#include <cstdint>

namespace strix::kernels {

// SnakeBeta activation over a flat channels-last buffer of n elements with C channels (element i has
// channel i % C). alpha/beta are [C] BF16 in logscale (exponentiated inside). eps is the SnakeBeta
// epsilon (1e-9). out = x + sin(x*exp(alpha))^2 / (exp(beta)+eps), computed in FP32.
void snakebeta(const void *x, const void *alpha, const void *beta, void *out, int64_t n, int64_t C, float eps,
               hipStream_t stream);

// Dilated "same"-pad unfold for Conv1d over channels-last [L, C]. p = (k-1)*d/2 is the symmetric pad
// PyTorch's padding="same" uses for stride 1. out[l, c*k + tap] = x[l + tap*d - p, c] (0 when OOB).
// The (c, tap) c-outer tap order matches a Conv1d weight [Cout, Cin, k] reshaped row-major to
// [Cout, Cin*k], so vision_linear_bias consumes the weight verbatim. ld >= C*k is the output row
// stride (padded up for the BF16 GEMM's K%16==0 requirement when C*k is not a multiple of 16).
void im2col_1d(const void *x, void *out, int64_t L, int64_t C, int64_t k, int64_t d, int64_t p, int64_t ld,
               hipStream_t stream);

}  // namespace strix::kernels
