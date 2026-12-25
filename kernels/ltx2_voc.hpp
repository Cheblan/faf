#pragma once

// LTX-2.5 vocoder kernels (LTX2VocoderWithBWE, audio path). The vocoder is a 1D conv net over the
// time axis; all convs run channels-LAST [L, C] on the device (the diffusers module is channels-first
// [B, C, L]; the runtime transposes at the boundaries). BF16 activations, FP32 math, one rounding at
// the store — the same convention as the rest of the trunk.
//
// Kernels:
//   - snakebeta:  x + sin(x*exp(alpha))^2 / (exp(beta)+eps), per-channel alpha/beta (logscale).
//   - im2col_1d:  dilated "same"-pad unfold for Conv1d.
//   - zero_stuff_1d: stride-s zero-stuff for the ConvTranspose1d upsamplers.
//   - antialias_up / antialias_down: depthwise Kaiser-sinc up/down-sample (AntiAliasAct1d, resampler).
//   - stft_im2col / stft_mel_log: causal STFT (MelSTFT) unfold + fused magnitude/mel/log.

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

// Stride-s zero-stuff for the ConvTranspose1d upsamplers: z [L*s, C] with z[i*s, c] = x[i, c] and every
// other row 0. The transpose is then a stride-1 cross-correlation of z with the tap-flipped weight (the
// runtime builds that weight host-side at load), so the upsampler is zero_stuff + im2col_1d + GEMM.
void zero_stuff_1d(const void *x, void *z, int64_t L, int64_t C, int64_t s, hipStream_t stream);

// Depthwise up-sample (UpSample1d): out [L*r, C] = crop(pad_left, pad_right) of
//   scale * conv_transpose1d(replicate_pad(x, pad_in, pad_in), depthwise filter f [k], stride r, pad 0).
// Every channel shares the single filter f [k] (depthwise, same across channels). The replicate pad
// clamps to the edge (x[clamp(i - pad_in, 0, L-1)]). out length is exactly L*r for the (r, k, pad_in,
// pad_left, pad_right) tuples the vocoder uses (antialias r2 k12; resampler r3 k43).
void antialias_up(const void *x, void *out, int64_t L, int64_t C, const void *f, int64_t k, int64_t r, int64_t pad_in,
                  int64_t pad_left, float scale, hipStream_t stream);

// Depthwise down-sample (DownSample1d): out [L_out, C] = conv1d(replicate_pad(x, pad_left, pad_right),
// depthwise filter f [k], stride r, pad 0), L_out = (L + pad_left + pad_right - k) / r + 1 (floor).
// Every channel shares the single filter f [k].
void antialias_down(const void *x, void *out, int64_t L, int64_t C, const void *f, int64_t k, int64_t r,
                    int64_t pad_left, int64_t pad_right, hipStream_t stream);

// Causal-STFT unfold (MelSTFT, in_channels=1): col [frames, k] with
// col[f, t] = x[(f*hop + t - left_pad)*stride + ch] (0 when OOB; x has N samples per channel).
// stride/ch select one channel of an interleaved [N, C] buffer (stride=1, ch=0 contiguous). ld >= k is the
// output row stride. left_pad is the causal left-pad (window - hop).
void stft_im2col(const void *x, void *col, int64_t N, int64_t frames, int64_t k, int64_t hop, int64_t left_pad,
                 int64_t ld, int64_t stride, int64_t ch, hipStream_t stream);

// Fused STFT head: from spec [frames, 2*n_freqs] (real | imag halves) and mel_basis [mel_bins, n_freqs]
// produce log_mel [frames, mel_bins] = log(max(sum_f mel_basis[m,f] * sqrt(re^2+im^2), 1e-5)). FP32 math,
// one rounding at the store. n_freqs = spec row width / 2.
void stft_mel_log(const void *spec, const void *mel_basis, void *log_mel, int64_t frames, int64_t n_freqs,
                  int64_t mel_bins, hipStream_t stream);

// out = (a + b + c) / 3 (FP32 accumulation, one rounding) — the resnet-branch mean.
void mean3(const void *a, const void *b, const void *c, void *out, int64_t n, hipStream_t stream);

// Mel channels-last reorder: out [T, 2*M] with out[t, c*M + m] = in[t, m, c] (the vocoder's
// flatten(1,2) of the transposed mel; in is the audio-VAE mel [T, M, 2]).
void transpose_last2(const void *in, void *out, int64_t T, int64_t M, hipStream_t stream);

}  // namespace strix::kernels
