#pragma once

// The Wan2.2-TI2V-5B VAE *decoder* (AutoencoderKLWan) inside the engine: denormalized video latents
// -> RGB video frames. Unlike the image VAE (QwenImageVae, a pure 2-D net with T pinned to 1), Wan's
// decoder is a true 3-D causal conv net: a chunked frame loop (one latent frame per chunk) with
// per-site temporal caches (feat_cache), an upsampler time_conv that doubles frames for every chunk
// after the first, and DupUp3D avg-shortcuts with a first_chunk temporal trim.
//
//   post_quant_conv(1x1x1) -> conv_in(3x3x3) -> mid_block{resnet0, attn, resnet1}
//     -> up_blocks 0..3 {3 resnets + [time_conv+interleave / nearest2x + resample conv2d + DupUp3D]}
//     -> norm_out -> silu -> conv_out(3x3x3, ->12ch) -> unpatchify(x2 ->3ch) -> clamp[-1,1]
//
// Geometry (pinned from vae/config.json + the checkpoint): z_dim=48, decoder dims
// [1024,1024,1024,512,256], 3 resnets per up_block, up0/up1 = upsample3d (temporal x2), up2 =
// upsample2d, up3 = none; spatial x8 then unpatchify x2 = x16; temporal 1 + 4*(T_lat-1) frames.
//
// Feature maps are channels-last with a frame axis: [T, H, W, C] is the row-major matrix [T*H*W, C]
// (row = (t*H + h)*W + w). A conv is im2col_causal (or im2col_2d_3x3 for the resample) ->
// vision_linear_bias (WMMA GEMM, bias on the FP32 accumulator). The per-position channel RMSNorm is
// rmsnorm_standard over rows; the mid-block attention is the single-head vae_attn over H*W.
//
// Weights arrive as BF16 rows (formats/convert_wan.cpp stores the checkpoint's tensors as-is, FP32 ->
// RTNE BF16); norm gammas are widened to FP32. Denormalization (z * std + mean) is the sampling
// loop's job: decode() takes already-denormalized latents. BF16, batch 1.

#include "common/hip_runtime.hpp"
#include "formats/faf.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/faf_loader.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace strix {

struct WanVaeDims {
    int64_t z_dim = 48;                                  // latent channels (post_quant_conv in/out)
    int64_t conv_in_c = 1024;                            // conv_in out == mid width == up0/up1 in/out
    std::array<int64_t, 4> up_in = {1024, 1024, 1024, 512};   // up_block i input channels
    std::array<int64_t, 4> up_out = {1024, 1024, 512, 256};   // up_block i output channels
    int64_t base = 256;                                 // conv_out in == norm_out width (up3 out)
    int64_t out_ch = 12;                                // conv_out channels (pre-unpatchify)
    int64_t patch = 2;                                  // unpatchify factor (out_ch / patch^2 = 3)
    int64_t spatial_scale = 16;                         // latent -> frame spatial factor
    int64_t temporal_scale = 4;                         // latent -> frame temporal factor
};

class WanVae {
public:
    // path: a wan_vae.faf from convert_wan's BF16 pass. Loads the whole file to the device (FafDevice)
    // and shape-checks every decoder/post_quant tensor the forward reads.
    explicit WanVae(const std::string &path, kernels::Act act = kernels::Act::BF16);

    const WanVaeDims &dims() const { return dims_; }
    kernels::Act act() const { return act_; }
    const std::string &path() const { return path_; }

    // Decode video latents z [T_lat*H_lat*W_lat, z_dim] (channels-last, activation dtype, already
    // denormalized) to frames out [T_out*H_out*W_out, 3] (channels-last, clamped [-1, 1]), where
    // T_out = 1 + temporal_scale*(T_lat-1), H_out = H_lat*spatial_scale, W_out = W_lat*spatial_scale.
    // The stream is synced by the caller.
    void decode(const void *z, int64_t T_lat, int64_t H_lat, int64_t W_lat, void *out, hipStream_t stream) const;

    // Denormalization stats for the sampling loop (z_denorm[c] = z[c]*std[c] + mean[c]); parsed from
    // the file meta (convert_wan stores vae/config.json's latents_mean/std). decode() takes
    // denormalized input.
    const std::vector<double> &latents_mean() const { return latents_mean_; }
    const std::vector<double> &latents_std() const { return latents_std_; }

private:
    // --- stage helpers (channels-last [T,H,W,C]; x/in/out are activation-dtype device pointers) ---
    // Causal 3-D conv: im2col_causal (+ optional cache prefix) -> vision_linear_bias. front_pad and
    // cache_T satisfy front_pad + cache_T == kt-1. cache may be null (cache_T == 0).
    void conv3d(const void *x, const void *cache, int64_t T, int64_t H, int64_t W, int64_t Cin, int64_t Cout,
                const std::string &wname, const std::string &bname, int64_t kt, int64_t kh, int64_t kw,
                int64_t pad_h, int64_t pad_w, int64_t front_pad, int64_t cache_T, void *out,
                hipStream_t stream) const;
    void conv1x1(const void *x, int64_t rows, int64_t Cin, int64_t Cout, const std::string &wname,
                 const std::string &bname, void *out, hipStream_t stream) const;
    // Per-frame 3x3 zero-padded conv2d (the upsampler's resample.1): im2col_2d_3x3 -> vision_linear_bias.
    void conv2d_3x3(const void *x, int64_t T, int64_t H, int64_t W, int64_t Cin, int64_t Cout,
                    const std::string &wname, const std::string &bname, void *out, hipStream_t stream) const;
    void rms(const void *x, const std::string &gname, void *out, int64_t rows, int64_t D, hipStream_t stream) const;
    void silu(void *x, int64_t n, hipStream_t stream) const;
    // One WanResidualBlock (shortcut + norm1/silu/conv1 + norm2/silu/conv2 + residual). Causal 3x3x3.
    void resnet(const void *x, const void *cache1, const void *cache2, int64_t T, int64_t H, int64_t W, int64_t Cin,
                int64_t Cout, const std::string &prefix, int64_t front_pad, int64_t cache_T, void *out,
                hipStream_t stream) const;
    // Mid-block single-head spatial attention over H*W (per frame), residual.
    void attention(const void *x, int64_t T, int64_t H, int64_t W, int64_t C, const std::string &prefix, void *out,
                   hipStream_t stream) const;

    // --- load helpers ---
    float *upload_wide(const uint16_t *dev_bits, int64_t n, const std::string &name);
    std::vector<float> read_back_wide(const uint16_t *dev_bits, int64_t n, const char *fn);
    static bool ends_with(const std::string &s, const std::string &suf);
    const uint16_t *weight(const std::string &name) const;
    const float *gamma(const std::string &name) const;

    std::string path_;
    kernels::Act act_;
    std::unique_ptr<FafDevice> w_;
    WanVaeDims dims_;
    std::unordered_map<std::string, const uint16_t *> weights_;  // conv/linear weights + biases (BF16)
    std::unordered_map<std::string, const float *> gammas_;      // widened FP32 norm gammas
    std::vector<DeviceBuffer<float>> widened_;
    std::vector<double> latents_mean_, latents_std_;  // denormalization stats (z_dim each)
};

}  // namespace strix
