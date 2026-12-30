#pragma once

// The LTX-2.5 video conv-VAE DECODER inside the engine: latents -> video, batch 1, BF16. Mirrors
// diffusers 0.44.0.dev0 AutoencoderKLLTX2Video's decoder path (decoder_causal=false,
// timestep_conditioning=false, inject_noise=false, all resnets in==out so no shortcut convs),
// validated tensor-by-tensor by formats/convert_ltx2.cpp's as-is copy into ltx2_vae.faf.
//
// Structure (channels-last [T, H, W, C] BF16 throughout, FP32 math, one rounding at the store):
//   conv_in (128->1024 k3) -> mid_block (2 resnets @1024)
//   -> up0: conv 1024->2048 k3 + pixel-shuffle (1,2,2) uf2 -> 512 @ (T, 2H, 2W) + 2 resnets
//   -> up1: conv 512->1024  k3 + pixel-shuffle (2,1,1) uf1 -> 512 @ (2T-1, H, W) + 4 resnets
//   -> up2: conv 512->2048  k3 + pixel-shuffle (2,2,2) uf2 -> 256 @ (2(2T-1)-1, 2H, 2W) + 6 resnets
//   -> up3: conv 256->1024  k3 + pixel-shuffle (2,2,2) uf2 -> 128 @ (..., 4H, 4W) + 4 resnets
//   -> norm_out (PerChannelRMSNorm) -> SiLU -> conv_out (128->48 k3) -> unpatchify(p=4) -> [T, 4H, 4W, 3].
//
// A k3 conv with causal=false edge-replicates the temporal axis ((k-1)/2 = 1 frame each side) and
// zero-pads space; that is materialized as a [T+2, H, W, C] buffer (3 frame copies) and fed to
// kernels::im2col_causal (front_pad=0, cache_T=0, pad_h=pad_w=1, rows 0..T-1) + vision_linear_bias.
// The upsampler shuffle is kernels::ltx2_up_shuffle; the final pixel shuffle is kernels::unpatchify.
//
// Weights are BF16 rows in ltx2_vae.faf under their as-is diffusers names (decoder.*).

#include "common/hip_runtime.hpp"
#include "formats/faf.hpp"
#include "kernels/norm.hpp"  // Act
#include "runtime/device_buffer.hpp"
#include "runtime/faf_loader.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace strix {

class Ltx2Vae {
public:
    // Loads ltx2_vae.faf (decoder.* tensors only) to the device. act must be BF16.
    explicit Ltx2Vae(const std::string &faf, kernels::Act act);

    // latents: [Tp, Hp, Wp, 128] BF16 channels-LAST (packed) on the device — the DiT's output
    // layout ([B, seq, 128], seq = (f*Hp + h)*Wp + w). video: [T, H*4, W*4, 3] BF16
    // channels-LAST on the device, T = (Tp-1)*8 + 1, H = Hp*32, W = Wp*32.
    void decode(const void *latents_cl, int64_t Tp, int64_t Hp, int64_t Wp, void *video_cl, hipStream_t stream);

    // The encoder's mirror image (diffusers LTX2VideoEncoder3d, encoder_causal=true): a single
    // [-1,1] image -> the packed NORMALIZED frame-0 latent the I2V path pins (serve/video_backend_ltx's
    // STRIX_LTX2_I2V_FRAME0). image_f32_cl: host fp32 [H, W, 3] channels-LAST, [-1,1]; H, W multiples
    // of 32. latents_mean/std: the 128-channel denorm stats (ltx2_vae_norm.bin: mean[128] then
    // std[128], fp32). Returns [Hp*Wp, 128] fp32 (host), row = h*Wp + w, Hp = H/32, Wp = W/32.
    // T = 1 only: at T = 1 the encoder's causal convs (left-pad frame-0 replication) reduce to
    // conv3d_k3's both-side edge replication, so the decoder's conv primitive is exact here.
    std::vector<float> encode(const float *image_f32_cl, int64_t H, int64_t W, const float *latents_mean,
                              const float *latents_std, hipStream_t stream);

    // Scratch bytes the last decode needed (for tooling / sizing checks).
    size_t last_scratch_bytes() const { return last_scratch_; }

private:
    kernels::Act act_;
    std::unique_ptr<FafDevice> w_;
    std::unordered_map<std::string, const uint16_t *> weights_;
    DeviceBuffer<float> ones_buf_;  // PerChannelRMSNorm gain-free via rmsnorm_standard's w = ones
    float *ones_ = nullptr;

    // arena (grows on demand; 256 B aligned)
    std::unique_ptr<DeviceBuffer<uint8_t>> arena_;
    size_t arena_off_ = 0, last_scratch_ = 0;
    void arena_reset(size_t need);
    void *arena_alloc(size_t bytes);

    const uint16_t *tensor(const std::string &name, std::vector<int64_t> shape) const;

    // x [T, H, W, Cin] -> out [T*H*W, Cout]; k3, stride 1, causal=false temporal edge pad +
    // spatial zero pad. wname/bname name the .faf tensors (weight [Cout, Cin, 3, 3, 3], bias [Cout]).
    // xpad [T+2, H, W, Cin] and col [T*H*W, Cin*27] are reusable scratch (sized by decode()).
    void conv3d_k3(const void *x, int64_t T, int64_t H, int64_t W, int64_t Cin, int64_t Cout,
                   const std::string &wname, const std::string &bname, void *out, void *xpad, void *col,
                   hipStream_t stream);

    // PerChannelRMSNorm over the channel axis (channels-last: last dim), eps 1e-8, gain-free.
    void rms(const void *x, void *out, int64_t rows, int64_t C, hipStream_t stream);
    void silu(void *x, int64_t n, hipStream_t stream);

    // One LTX2VideoResnetBlock3d (in==out, no shortcut/noise/timestep): rms -> silu -> conv1 ->
    // rms -> silu -> conv2 -> x + h. pre names the .faf prefix ("mid_block.resnets.0" etc).
    // s1/s2 are reusable scratch (activation-sized); xpad/col as in conv3d_k3.
    void resnet(const void *x, void *out, int64_t T, int64_t H, int64_t W, int64_t C, const std::string &pre,
                void *s1, void *s2, void *xpad, void *col, hipStream_t stream);

    // Upsampler: conv (Cin -> Cp*st*sh*sw) + ltx2_up_shuffle -> [T*st-(st-1), H*sh, W*sw, Cp].
    // pre names the .faf prefix ("up_blocks.0.upsamplers.0"). conv_out is reusable scratch.
    void upsampler(const void *x, void *out, int64_t T, int64_t H, int64_t W, int64_t Cin, int64_t Cp, int64_t st,
                   int64_t sh, int64_t sw, const std::string &pre, void *conv_out, void *xpad, void *col,
                   hipStream_t stream);

    // Downsampler (LTX2VideoDownsampler3d): temporal prepend -> residual (space_to_depth + group
    // mean) + conv -> space_to_depth -> add. x [T, H, W, Cin] -> out [T/st, H/sh, W/sw, Cout];
    // group_size = Cin*st*sh*sw/Cout. pre names the .faf prefix ("down_blocks.0.downsamplers.0").
    // x2/conv_out/s2d/res are reusable scratch (sized by encode()).
    void downsampler(const void *x, void *out, int64_t T, int64_t H, int64_t W, int64_t Cin, int64_t Cout,
                     int64_t st, int64_t sh, int64_t sw, const std::string &pre, void *x2, void *conv_out,
                     void *s2d, void *res, void *xpad, void *col, hipStream_t stream);
};

}  // namespace strix
