// LTX-2.5 vocoder kernels (LTX2VocoderWithBWE). See runtime/ltx2_voc.hpp for the structure.
//
// The vocoder is a 1D conv net over the time axis. All convs run channels-LAST [L, C] on the device
// (the diffusers module is channels-first [B, C, L]; the runtime transposes at the boundaries). The
// building blocks here:
//   - snakebeta:  x + sin(x*exp(alpha))^2 / (exp(beta)+eps), per-channel alpha/beta (logscale).
//   - im2col_1d:  dilated "same"-pad unfold for Conv1d. out[l, c*k + tap] = x[l + tap*d - p, c]
//                 (0 when OOB), tap order (c, tap) c-outer matching a Conv1d weight [Cout, Cin, k]
//                 reshaped row-major to [Cout, Cin*k], so vision_linear_bias consumes it verbatim.
//   - zero_stuff_1d / antialias_up / antialias_down / stft_im2col / stft_mel_log: the ConvTranspose1d
//     upsampler scatter, the Kaiser-sinc antialias up/down-sample, and the causal MelSTFT (see hpp).
//   - mean3 / transpose_last2: the resnet-branch mean and the mel channels-last reorder.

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
    // Match diffusers SnakeBeta BF16 semantics: torch.exp/sin/mul/div/add on BF16 round each intermediate
    // back to BF16, so we round every step (logscale alpha/beta are BF16 params; exp result is BF16).
    const auto rbf = [](float v) { return bf16_bits_to_f32(f32_to_bf16_bits(v)); };
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        const int64_t c = i % C;
        const float xv = bf16_bits_to_f32(x[i]);
        const float a = rbf(expf(bf16_bits_to_f32(alpha[c])));
        const float b = rbf(expf(bf16_bits_to_f32(beta[c])));
        const float xa = rbf(xv * a);            // hidden_states * alpha
        const float s = rbf(sinf(xa));           // torch.sin(...)
        const float s2 = rbf(s * s);             // .pow(2)
        const float inv = rbf(1.0f / (b + eps)); // 1.0 / (amplitude + eps)
        out[i] = f32_to_bf16_bits(xv + rbf(inv * s2));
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

// Stride-s zero-stuff: z [L*s, C], z[m, c] = (m % s == 0) ? x[(m/s)*C + c] : 0. The ConvTranspose1d
// upsampler is then a stride-1 cross-correlation of z with the tap-flipped weight (im2col_1d + GEMM).
__global__ void zero_stuff_1d_kernel(const uint16_t *x, uint16_t *z, int64_t L, int64_t C, int64_t s) {
    const int64_t total = L * s * C;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t c = idx % C;
        const int64_t m = idx / C;  // zero-stuffed row
        z[idx] = (m % s == 0) ? x[(m / s) * C + c] : (uint16_t)0;
    }
}

// Depthwise up-sample (UpSample1d). out [L*r, C]: out[j,c] = scale * sum over taps t (t % r ==
// (j+pad_left) % r) of x_pad[(j+pad_left-t)/r, c] * f[t], x_pad = replicate_pad(x, pad_in) (edge
// clamp). This is crop(pad_left, -pad_right) of scale * conv_transpose1d(replicate_pad(x, pad_in),
// depthwise f, stride r, pad 0); the output length is exactly L*r for the vocoder's (r,k,pad) tuples.
// f is the shared [k] bf16 filter (same for every channel).
__global__ void antialias_up_kernel(const uint16_t *x, uint16_t *out, const uint16_t *f, int64_t k, int64_t L, int64_t C,
                                    int64_t r, int64_t pad_in, int64_t pad_left, float scale) {
    const int64_t total = L * r * C;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t c = idx % C;
        const int64_t j = (idx / C) % (L * r);
        const int64_t jj = j + pad_left;  // index into the conv_transpose output
        float acc = 0.f;
        for (int64_t t = jj % r; t < k; t += r) {
            const int64_t num = jj - t;
            if (num < 0) break;
            const int64_t i = num / r;
            if (i >= L + 2 * pad_in) break;
            const int64_t xi = i - pad_in;
            const int64_t xc = (xi < 0) ? 0 : (xi >= L ? L - 1 : xi);  // replicate clamp
            acc += bf16_bits_to_f32(x[xc * C + c]) * bf16_bits_to_f32(f[t]);
        }
        out[idx] = f32_to_bf16_bits(scale * acc);
    }
}

// Depthwise down-sample (DownSample1d). out [L_out, C], L_out = (L + pad_left + pad_right - k)/r + 1:
// out[j,c] = sum_t x_pad[j*r + t, c] * f[t], x_pad = replicate_pad(x, pad_left, pad_right) (edge clamp).
// f is the shared [k] bf16 filter.
__global__ void antialias_down_kernel(const uint16_t *x, uint16_t *out, const uint16_t *f, int64_t k, int64_t L, int64_t C,
                                      int64_t r, int64_t pad_left, int64_t pad_right) {
    const int64_t L_out = (L + pad_left + pad_right - k) / r + 1;
    const int64_t total = L_out * C;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t c = idx % C;
        const int64_t j = idx / C;
        float acc = 0.f;
        for (int64_t t = 0; t < k; ++t) {
            const int64_t m = j * r + t;
            const int64_t xs = m - pad_left;
            const int64_t xc = (xs < 0) ? 0 : (xs >= L ? L - 1 : xs);  // replicate clamp
            acc += bf16_bits_to_f32(x[xc * C + c]) * bf16_bits_to_f32(f[t]);
        }
        out[idx] = f32_to_bf16_bits(acc);
    }
}

// Causal-STFT unfold (in_channels=1): col [frames, k], col[f, t] = x[(f*hop + t - left_pad)*stride + ch]
// (0 when OOB; x has N samples per channel). stride/ch select one channel of an interleaved [N, C] buffer
// (stride=1, ch=0 for a contiguous single-channel signal).
__global__ void stft_im2col_kernel(const uint16_t *x, uint16_t *col, int64_t N, int64_t frames, int64_t k,
                                   int64_t hop, int64_t left_pad, int64_t ld, int64_t stride, int64_t ch) {
    const int64_t total = frames * k;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t f = idx / k, t = idx % k;
        const int64_t src = f * hop + t - left_pad;
        col[f * ld + t] = (src >= 0 && src < N) ? x[src * stride + ch] : (uint16_t)0;
    }
}

// Fused STFT head: log_mel [frames, mel_bins] from spec [frames, 2*n_freqs] (real|imag halves) and
// mel_basis [mel_bins, n_freqs]: log(max(sum_f mel_basis[m,f]*sqrt(re^2+im^2), 1e-5)). FP32 math.
__global__ void stft_mel_log_kernel(const uint16_t *spec, const uint16_t *mel_basis, uint16_t *log_mel, int64_t frames,
                                    int64_t n_freqs, int64_t mel_bins) {
    const int64_t total = frames * mel_bins;
    const int64_t spec_w = 2 * n_freqs;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t f = idx / mel_bins, m = idx % mel_bins;
        float acc = 0.f;
        for (int64_t fr = 0; fr < n_freqs; ++fr) {
            const float re = bf16_bits_to_f32(spec[f * spec_w + fr]);
            const float im = bf16_bits_to_f32(spec[f * spec_w + n_freqs + fr]);
            const float mag = sqrtf(re * re + im * im);
            acc += bf16_bits_to_f32(mel_basis[m * n_freqs + fr]) * mag;
        }
        log_mel[idx] = f32_to_bf16_bits(logf(fmaxf(acc, 1e-5f)));
    }
}

// out = (a + b + c) / 3 in FP32, one rounding at the store (the resnet-branch mean; matches torch.mean's
// FP32 accumulation better than three chained bf16 adds).
__global__ void mean3_kernel(const uint16_t *a, const uint16_t *b, const uint16_t *c, uint16_t *out, int64_t n) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        const float v = (bf16_bits_to_f32(a[i]) + bf16_bits_to_f32(b[i]) + bf16_bits_to_f32(c[i])) * (1.0f / 3.0f);
        out[i] = f32_to_bf16_bits(v);
    }
}

// Mel channels-last reorder: out [T, 2*M] with out[t, c*M + m] = in[t, m, c] (the vocoder's
// flatten(1,2) of [B, 2, M, T] after transpose(2,3); in is the audio-VAE mel [T, M, 2]).
__global__ void transpose_last2_kernel(const uint16_t *in, uint16_t *out, int64_t T, int64_t M) {
    const int64_t total = T * 2 * M;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t m = idx % M;
        const int64_t c = (idx / M) % 2;
        const int64_t t = idx / (2 * M);
        out[t * 2 * M + c * M + m] = in[t * 2 * M + m * 2 + c];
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

void zero_stuff_1d(const void *x, void *z, int64_t L, int64_t C, int64_t s, hipStream_t stream) {
    const char *fn = "zero_stuff_1d";
    STRIX_CHECK(x != nullptr && z != nullptr, fn, ": null pointer");
    STRIX_CHECK(L >= 1 && C >= 1 && s >= 1, fn, ": L=", L, " C=", C, " s=", s);
    zero_stuff_1d_kernel<<<voc_grid(L * s * C), kVocBlock, 0, stream>>>((const uint16_t *)x, (uint16_t *)z, L, C, s);
    STRIX_HIP_CHECK(hipGetLastError(), fn, ": launch");
}

void antialias_up(const void *x, void *out, int64_t L, int64_t C, const void *f, int64_t k, int64_t r, int64_t pad_in,
                  int64_t pad_left, float scale, hipStream_t stream) {
    const char *fn = "antialias_up";
    STRIX_CHECK(x != nullptr && out != nullptr && f != nullptr, fn, ": null pointer");
    STRIX_CHECK(L >= 1 && C >= 1 && k >= 1 && r >= 1 && pad_in >= 0 && pad_left >= 0, fn, ": L=", L, " C=", C, " k=", k,
                " r=", r);
    antialias_up_kernel<<<voc_grid(L * r * C), kVocBlock, 0, stream>>>(
        (const uint16_t *)x, (uint16_t *)out, (const uint16_t *)f, k, L, C, r, pad_in, pad_left, scale);
    STRIX_HIP_CHECK(hipGetLastError(), fn, ": launch");
}

void antialias_down(const void *x, void *out, int64_t L, int64_t C, const void *f, int64_t k, int64_t r,
                    int64_t pad_left, int64_t pad_right, hipStream_t stream) {
    const char *fn = "antialias_down";
    STRIX_CHECK(x != nullptr && out != nullptr && f != nullptr, fn, ": null pointer");
    STRIX_CHECK(L >= 1 && C >= 1 && k >= 1 && r >= 1 && pad_left >= 0 && pad_right >= 0, fn, ": L=", L, " C=", C, " k=", k,
                " r=", r);
    const int64_t L_out = (L + pad_left + pad_right - k) / r + 1;
    STRIX_CHECK(L_out >= 1, fn, ": L_out=", L_out, " (L=", L, " k=", k, " r=", r, ")");
    antialias_down_kernel<<<voc_grid(L_out * C), kVocBlock, 0, stream>>>(
        (const uint16_t *)x, (uint16_t *)out, (const uint16_t *)f, k, L, C, r, pad_left, pad_right);
    STRIX_HIP_CHECK(hipGetLastError(), fn, ": launch");
}

void stft_im2col(const void *x, void *col, int64_t N, int64_t frames, int64_t k, int64_t hop, int64_t left_pad,
                 int64_t ld, int64_t stride, int64_t ch, hipStream_t stream) {
    const char *fn = "stft_im2col";
    STRIX_CHECK(x != nullptr && col != nullptr, fn, ": null pointer");
    STRIX_CHECK(N >= 1 && frames >= 1 && k >= 1 && hop >= 1 && ld >= k && stride >= 1, fn, ": N=", N, " frames=", frames,
                " k=", k);
    stft_im2col_kernel<<<voc_grid(frames * k), kVocBlock, 0, stream>>>(
        (const uint16_t *)x, (uint16_t *)col, N, frames, k, hop, left_pad, ld, stride, ch);
    STRIX_HIP_CHECK(hipGetLastError(), fn, ": launch");
}

void stft_mel_log(const void *spec, const void *mel_basis, void *log_mel, int64_t frames, int64_t n_freqs,
                  int64_t mel_bins, hipStream_t stream) {
    const char *fn = "stft_mel_log";
    STRIX_CHECK(spec != nullptr && mel_basis != nullptr && log_mel != nullptr, fn, ": null pointer");
    STRIX_CHECK(frames >= 1 && n_freqs >= 1 && mel_bins >= 1, fn, ": frames=", frames);
    stft_mel_log_kernel<<<voc_grid(frames * mel_bins), kVocBlock, 0, stream>>>(
        (const uint16_t *)spec, (const uint16_t *)mel_basis, (uint16_t *)log_mel, frames, n_freqs, mel_bins);
    STRIX_HIP_CHECK(hipGetLastError(), fn, ": launch");
}

void mean3(const void *a, const void *b, const void *c, void *out, int64_t n, hipStream_t stream) {
    const char *fn = "mean3";
    STRIX_CHECK(a != nullptr && b != nullptr && c != nullptr && out != nullptr, fn, ": null pointer");
    STRIX_CHECK(n >= 1, fn, ": n=", n);
    mean3_kernel<<<voc_grid(n), kVocBlock, 0, stream>>>((const uint16_t *)a, (const uint16_t *)b, (const uint16_t *)c,
                                                        (uint16_t *)out, n);
    STRIX_HIP_CHECK(hipGetLastError(), fn, ": launch");
}

void transpose_last2(const void *in, void *out, int64_t T, int64_t M, hipStream_t stream) {
    const char *fn = "transpose_last2";
    STRIX_CHECK(in != nullptr && out != nullptr, fn, ": null pointer");
    STRIX_CHECK(T >= 1 && M >= 1, fn, ": T=", T, " M=", M);
    transpose_last2_kernel<<<voc_grid(T * 2 * M), kVocBlock, 0, stream>>>((const uint16_t *)in, (uint16_t *)out, T, M);
    STRIX_HIP_CHECK(hipGetLastError(), fn, ": launch");
}

}  // namespace strix::kernels
