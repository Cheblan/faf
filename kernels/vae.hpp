#pragma once

// Qwen-Image-2.1 VAE decoder kernels (AutoencoderKLQwenImage21, image path).
//
// The decoder is a pure 2-D conv net for images (the temporal axis is pinned to T=1: CausalConv3d
// folds the single frame away, first_chunk truncates DupUp3D's temporal expansion, and the first
// frame makes the upsampler's time_conv a no-op). Feature maps are channels-last: a [H, W, C] map
// is the row-major matrix [H*W, C] (row = h*W + w), so the per-position channel RMSNorm is exactly
// rmsnorm_standard over rows, and a conv is im2col -> vision_linear_bias (the WMMA GEMM with the
// bias fused on the FP32 accumulator).
//
// Kernels here (everything else reuses the trunk: rmsnorm_standard, act_silu, vision_linear_bias,
// residual_add):
//   - im2col_3x3:      [H, W, C] -> [H*W, C*9] zero-padded 3x3 unfolding (K order = (C, kh, kw),
//                      matching a [Cout, Cin, 3, 3] weight reshaped to [Cout, Cin*9]);
//   - dup_up3d:        the parameter-free DupUp3D skip in channels-last form. Three modes, verified
//                      bit-exact against the literal repeat/reshape/permute reference:
//                        mode 0 (i=0,1, in==out): out[2h+a, 2w+b, c] = in[h, w, c]      (nearest 2x)
//                        mode 1 (i=2):            out[2h+a, 2w+b, c] = in[h, w, 2c+1]
//                        mode 2 (i=3):            out[2h+a, 2w+b, c] = in[h, w, 2c+a]
//                      (a = row sub-position, b = column sub-position); also serves the upsampler's
//                      nearest 2x step (mode 0 with in_c == out_c);
//   - vae_attn:        single-head, non-causal, full spatial attention over n = H*W positions with
//                      head_dim = C (the mid_block). One block per query row, FP32 online softmax,
//                      q staged in shared, scores in shared [n]; scale = 1/sqrt(hd). BF16 in/out.
//   - clamp_range:     in-place elementwise clamp to [lo, hi] (the decoder's final clamp to [-1, 1]).
//
// FLUX.2 VAE (AutoencoderKLFlux2) additions - the same conv-as-im2col+GEMM scheme, plus the pieces
// this VAE has and the Qwen one did not (GroupNorm instead of RMSNorm, a stride-2 downsample, a
// K%16 != 0 conv_in, and the DiT's patchified latent layout):
//   - vae_groupnorm:     true channels-last GroupNorm (nn.GroupNorm semantics: per group, the stats span
//                        the group's channels AND all spatial rows - NOT per-position), affine, FP32
//                        weight/bias; two-pass (mean, then centered var) so it is deterministic and
//                        numerically stable; in-place ok (the stats passes only read);
//   - im2col_3x3_ks:     im2col_3x3 with a K stride - columns [C*9, k_stride) zero-filled, for convs whose
//                        Cin*9 is not a multiple of 16 (the encoder's conv_in, K = 3*9 = 27 -> 32);
//   - im2col_3x3_s2:     the encoder Downsample2D's unfold: stride 2, pad (0, 1, 0, 1) (bottom/right only),
//                        tap (oh*2+kh, ow*2+kw); out rows = (H-2)/2+1 x (W-2)/2+1;
//   - vae_patchify_bn:   the DiT encode layout: 2x2 patchify (token channel c*4 + ph*2 + pw) fused with the
//                        BatchNorm running-stats normalize (x - mean) / sd, FP32 stats [4*C];
//   - vae_unpatchify_denorm: the inverse (x * sd + mean, then un-patchify);
//   - vae_slice_cols:    take the first C_out columns of each row (encode's mode() = mean = first 32 of 64).
//
// All run on the activation dtype (BF16) with the engine's FP32-math / one-rounding convention.

#include "kernels/types.hpp"
#include "common/hip_runtime.hpp"

#include <cstdint>

namespace strix::kernels {

// 3x3 zero-padded unfold: x [H, W, C] -> out [H*W, C*9], out[(h*W+w), c*9 + kh*3 + kw] =
// x[h+kh-1, w+kw-1, c] (0 when out of bounds). pad is 1 here (the decoder's only 3x3 padding).
void im2col_3x3(const void *x, void *out, int64_t H, int64_t W, int64_t C, hipStream_t stream);

// DupUp3D skip / nearest 2x upsample in channels-last form. in [H, W, in_c] -> out [2H, 2W, out_c].
// mode 0: out[c] = in[c] (nearest, in_c == out_c); mode 1: in[2c+1]; mode 2: in[2c + (row & 1)].
void dup_up3d(const void *in, void *out, int64_t H, int64_t W, int64_t in_c, int64_t out_c, int64_t mode,
              hipStream_t stream);

// Single-head non-causal attention over n = H*W positions, head_dim = hd (qkv fused [n, 3*hd]:
// q | k | v). out [n, hd]. scale = 1/sqrt(hd) applied inside. Requires (n + hd) FP32 of shared.
void vae_attn(const void *qkv, void *out, int64_t n, int64_t hd, hipStream_t stream);

// In-place elementwise clamp of x [n] to [lo, hi].
void clamp_range(void *x, int64_t n, float lo, float hi, hipStream_t stream);

// ---------------------------------------------------------------- FLUX.2 additions

// Channels-last GroupNorm (nn.GroupNorm semantics): x [rows, C], out [rows, C]; w/b FP32 [C]; G groups of
// cg = C/G channels (C % G == 0). Per group g: mean/var (biased) over the group's cg channels x ALL rows
// (two-pass FP32: mean first, then centered sum of squares), out[r, c] = (x[r, c] - mean[g]) * rstd[g] *
// w[c] + b[c] with rstd = rsqrt(var + eps). stats is a caller-owned FP32 scratch of 2*G floats
// ([0, G) mean | [G, 2G) rstd), overwritten by every call - the kernel layer allocates nothing. In-place
// (out == x) is allowed: the two stats passes only read, and the apply pass reads x[i] before writing it.
void vae_groupnorm(const void *x, const float *w, const float *b, void *out, float *stats, int64_t rows, int64_t C,
                   int64_t G, float eps, hipStream_t stream);

// im2col_3x3 with a K stride: out [H*W, k_stride], out[pos, c*9 + kh*3 + kw] = x[h+kh-1, w+kw-1, c] (0 out of
// bounds) as im2col_3x3, and out[pos, k] = 0 for k in [C*9, k_stride). k_stride >= C*9, rounded to 16 for the
// WMMA GEMM (the encoder's conv_in: K = 27 -> 32).
void im2col_3x3_ks(const void *x, void *out, int64_t H, int64_t W, int64_t C, int64_t k_stride, hipStream_t stream);

// The encoder Downsample2D's unfold (pad (0,1,0,1), stride 2, kernel 3): out [Ho*Wo, C*9],
// Ho = (H-2)/2+1, Wo = (W-2)/2+1 (H, W >= 2), out[(oh*Wo+ow), c*9 + kh*3 + kw] = x[oh*2+kh, ow*2+kw, c]
// (0 when out of bounds). K order (C, kh, kw) as im2col_3x3.
void im2col_3x3_s2(const void *x, void *out, int64_t H, int64_t W, int64_t C, hipStream_t stream);

// The DiT's patchified latent layout, fused with the BatchNorm running-stats transform (affine=False).
// Patchify (encode): x [H*W, C] (H, W even) -> out [(H/2)*(W/2), 4*C],
//   out[(h2*W2+w2), c*4 + ph*2 + pw] = (x[(2*h2+ph)*W + (2*w2+pw), c] - mean[ci]) / sd[ci], ci = c*4+ph*2+pw.
// Un-patchify (decode): x [H2*W2, 4*C] -> out [(2*H2)*(2*W2), C],
//   out[(2*h2+ph)*W + (2*w2+pw), c] = x[h2*W2+w2, ci] * sd[ci] + mean[ci].
// mean/sd are FP32 [4*C] on the device (sd = sqrt(running_var + eps); the engine's bn stats).
void vae_patchify_bn(const void *x, void *out, int64_t H, int64_t W, int64_t C, const float *mean, const float *sd,
                     hipStream_t stream);
void vae_unpatchify_denorm(const void *x, void *out, int64_t H2, int64_t W2, int64_t C, const float *mean,
                           const float *sd, hipStream_t stream);

// out [rows, C_out] = the first C_out columns of x [rows, C_in] (C_out <= C_in) - the encoder's
// mode(): the posterior mean is the first latent_channels of the 2*latent_channels quant_conv output.
void vae_slice_cols(const void *x, void *out, int64_t rows, int64_t C_in, int64_t C_out, hipStream_t stream);

}  // namespace strix::kernels
