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

}  // namespace strix::kernels
