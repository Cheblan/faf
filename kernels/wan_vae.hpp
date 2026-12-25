#pragma once

// Wan2.2-TI2V-5B VAE decoder kernels (AutoencoderKLWan, video path). The image VAE kernels
// (kernels/vae.hpp) are 2-D only (T pinned to 1); Wan's decoder is a true 3-D causal conv net with a
// chunked frame loop and per-site temporal caches, so it needs its own kernels.
//
// Feature maps are channels-last with an explicit frame axis: a [T, H, W, C] map is the row-major
// matrix [T*H*W, C] (row = (t*H + h)*W + w). Conv weights arrive as the checkpoint's [Cout, Cin, kt,
// kh, kw] BF16 rows; reshaped to [Cout, Cin*kt*kh*kw] their K order is (C, dt, dh, dw), so every
// im2col here emits that same order and pairs with vision_linear_bias.
//
// Kernels (everything else — rmsnorm_standard, act_silu, vision_linear_bias, residual_add,
// clamp_range, vae_attn — is reused from the trunk):
//   - im2col_causal:  [T, H, W, C] -> [T*H*W, C*kt*kh*kw] zero-padded unfold with causal temporal
//                     front-padding. An optional cache prefix [cache_T, H, W, C] (the previous
//                     chunk's tail frames) is prepended ahead of `front_pad` zeros, exactly mirroring
//                     WanCausalConv3d.forward's cat([cache_x, x]) + reduced front pad. Covers the
//                     (3,3,3) resnet/conv_in/conv_out convs and the (3,1,1) upsampler time_conv.
//   - im2col_2d_3x3:  [T, H, W, C] -> [T*H*W, C*9] per-frame 3x3 unfold (the resample conv2d; no
//                     temporal mixing), K order (C, kh, kw).
//   - nearest2x:      [T, H, W, C] -> [T, 2H, 2W, C] per-frame nearest 2x (the resample's Upsample).
//   - temporal_interleave: [T, H, W, 2C] -> [2T, H, W, C]; out[2t+g] = group g of frame t (the
//                     upsampler's frame-doubling reshape/stack).
//   - dup_up3d_temporal:   the WanResidualUpBlock avg-shortcut (DupUp3D): channel repeat + temporal
//                     (ft) and spatial (fs) duplication with channel-to-space mapping, optional
//                     first_chunk trim of ft-1 leading frames.
//   - unpatchify:       [T, H, W, c*p*p] -> [T, H*p, W*p, c]; out[t, h*p+p2, w*p+p1, c] =
//                     x[t, h, w, c*p*p + p1*p + p2] (the decoder's final patch un-fold).
//
// All run on the activation dtype (BF16) with the engine's FP32-math / one-rounding convention.

#include "kernels/types.hpp"
#include "common/hip_runtime.hpp"

#include <cstdint>

namespace strix::kernels {

// Causal unfold. x [T, H, W, C]; cache (may be null) [cache_T, H, W, C]; out [T*H*W, C*kt*kh*kw].
// Effective temporal buffer E = [front_pad zeros][cache cache_T][x T]; output frame t tap dt reads
// E[t+dt] (dt in [0,kt)). Spatial taps read x/cache at (h+dh-pad_h, w+dw-pad_w), 0 when out of
// bounds. K order = (C, dt, dh, dw). front_pad = kt-1-cache_T for a fully-cached chunk.
void im2col_causal(const void *x, const void *cache, void *out, int64_t T, int64_t H, int64_t W, int64_t C,
                   int64_t kt, int64_t kh, int64_t kw, int64_t pad_h, int64_t pad_w, int64_t front_pad,
                   int64_t cache_T, hipStream_t stream, int64_t row0 = 0, int64_t row_n = -1);

// Valid 3x3x3 conv unfold over a PRE-PADDED tensor (x holds T+2 temporal frames; no temporal
// padding, spatial zero pad via pad_h/pad_w). out[t, c*27+dt*9+dh*3+dw] = x[t+dt, h+dh-pad_h,
// w+dw-pad_w, c]. row_n limits emitted rows (pass T*H*W for a full valid conv).
void im2col_valid3d(const void *x, void *out, int64_t T, int64_t H, int64_t W, int64_t C, int64_t pad_h,
                    int64_t pad_w, hipStream_t stream, int64_t row0 = 0, int64_t row_n = -1);

// Per-frame 3x3 zero-padded unfold (resample conv2d): x [T, H, W, C] -> out [T*H*W, C*9],
// out[(t*H+h)*W+w, c*9 + kh*3 + kw] = x[t, h+kh-1, w+kw-1, c] (0 out of bounds). No temporal mixing.
void im2col_2d_3x3(const void *x, void *out, int64_t T, int64_t H, int64_t W, int64_t C, hipStream_t stream,
                   int64_t row0 = 0, int64_t row_n = -1);

// 2D causal conv unfold (LTX-2.5 audio VAE, LTX2AudioCausalConv2d causality_axis="height"):
// x [H, W, C] -> out [H*W rows at ld stride]; out[(h*W+w)*ld + ci*9 + kh*3 + kw] = x[h+kh-2, w+kw-1, ci]
// (0 OOB). H is zero-padded at the FRONT by 2 (causal), W symmetrically by 1. Tap order matches a
// Conv2d weight [Cout, Cin, 3, 3] reshaped row-major to [Cout, Cin*9]. ld >= C*9 is the output row
// stride (the audio conv_in pads Cin=8 -> K=72 up to ld=80 for the BF16 GEMM's K%16==0).
void im2col_2d_causal_h(const void *x, void *out, int64_t H, int64_t W, int64_t C, int64_t ld, hipStream_t stream);

// Per-frame nearest 2x: x [T, H, W, C] -> out [T, 2H, 2W, C]; out[t, 2h+a, 2w+b, c] = x[t, h, w, c].
void nearest2x(const void *x, void *out, int64_t T, int64_t H, int64_t W, int64_t C, hipStream_t stream);

// Frame doubling: x [T, H, W, 2C] -> out [2T, H, W, C]; out[2t+g, h, w, c] = x[t, h, w, g*C + c].
void temporal_interleave(const void *x, void *out, int64_t T, int64_t H, int64_t W, int64_t C, hipStream_t stream);

// DupUp3D avg-shortcut: x [T, H, W, in_c] -> out [out_T, H*fs, W*fs, out_c], where
// out_T = T*ft - (first_chunk ? ft-1 : 0). repeats = out_c*ft*fs*fs / in_c must be integral.
// out[t*ft+ft_i - (first_chunk?ft-1:0), h*fs+fs1, w*fs+fs2, oc] = x[t, h, w, ic],
// ic = (oc*ft*fs*fs + ft_i*fs*fs + fs1*fs + fs2) / repeats.
void dup_up3d_temporal(const void *x, void *out, int64_t T, int64_t H, int64_t W, int64_t in_c, int64_t out_c,
                       int64_t ft, int64_t fs, bool first_chunk, hipStream_t stream);

// Unpatchify: x [T, H, W, c*p*p] -> out [T, H*p, W*p, c];
// out[t, h*p+p2, w*p+p1, c] = x[t, h, w, c*p*p + p1*p + p2].
void unpatchify(const void *x, void *out, int64_t T, int64_t H, int64_t W, int64_t c, int64_t p, hipStream_t stream);

}  // namespace strix::kernels
