#pragma once

// The Qwen-Image-2.1 VAE *decoder* (AutoencoderKLQwenImage21) inside the engine: denormalized
// latents -> RGB image. The image path is a pure 2-D conv net (the temporal axis is pinned to T=1:
// CausalConv3d folds the single frame away, first_chunk truncates DupUp3D's temporal expansion, and
// the first frame makes the upsampler's time_conv a no-op), so this runtime never touches time.
//
//   post_quant_conv(1x1) -> conv_in(3x3) -> mid_block{resnet0, attn, resnet1}
//     -> 5 up_blocks{3 resnets + [nearest2x + resample conv + DupUp3D skip]} -> norm_out -> silu
//     -> conv_out(3x3) -> clamp[-1, 1]
//
// Feature maps are channels-last: a [H, W, C] map is the row-major matrix [H*W, C] (row = h*W + w),
// so the per-position channel RMSNorm is rmsnorm_standard over rows and a conv is im2col ->
// vision_linear_bias (WMMA GEMM, bias on the FP32 accumulator). The up-block skip DupUp3D is the
// parameter-free channels-last mapping verified bit-exact against the literal repeat/reshape/permute
// reference (kernels/vae.hpp documents the three modes). Mid-block attention is single-head,
// non-causal, full spatial over H*W (vae_attn).
//
// Weights arrive as BF16 rows (formats/convert_qwen_image.cpp build_vae, FP32 -> RTNE BF16); the norm
// gammas are widened to FP32 (the engine convention) and every tensor is shape-checked at load. The
// denormalization (z * std + mean) is the *sampling loop's* job, not this decoder's: decode() takes
// already-denormalized latents and emits the clamped [-1, 1] image. BF16, batch 1.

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

struct QwenImageVaeDims {
    int64_t z_dim = 64;                  // latent channels (post_quant_conv out)
    int64_t conv_in_c = 1152;            // conv_in out == mid_block width
    std::array<int64_t, 5> up_in = {1152, 1152, 1152, 576, 288};   // up_block i input channels
    std::array<int64_t, 5> up_out = {1152, 1152, 576, 288, 144};   // up_block i output channels
    int64_t base = 144;                  // decoder_base_dim == conv_out in == norm_out width
    int64_t spatial_scale = 16;          // latent -> image spatial factor (4 upsamples of 2x)
};

class QwenImageVae {
public:
    // path: a qwen_image_vae.faf from convert_qwen_image's BF16 pass. Loads the whole file to the
    // device (FafDevice) and shape-checks every decoder/post_quant tensor the forward reads.
    explicit QwenImageVae(const std::string &path, kernels::Act act = kernels::Act::BF16);

    const QwenImageVaeDims &dims() const { return dims_; }
    kernels::Act act() const { return act_; }
    const std::string &path() const { return path_; }

    // Decode latents z [rows_lat = H_lat*W_lat, z_dim] (channels-last, activation dtype, already
    // denormalized) to the image out [rows_img = (H_lat*spatial_scale)*(W_lat*spatial_scale), 4]
    // (channels-last, clamped [-1, 1]). The stream is synced by the caller.
    void decode(const void *z, int64_t H_lat, int64_t W_lat, void *out, hipStream_t stream) const;

    // The denormalization statistics for the sampling loop: z_denorm[c] = z[c] * std[c] + mean[c]
    // per latent channel. Parsed from the file meta (convert_qwen_image stores vae/config.json's
    // latents_mean / latents_std as comma-separated %.6g); decode() itself takes denormalized input.
    const std::vector<double> &latents_mean() const { return latents_mean_; }
    const std::vector<double> &latents_std() const { return latents_std_; }

private:
    // --- stage helpers (all channels-last; x/in/out are activation-dtype device pointers) ---
    void conv3x3(const void *x, int64_t H, int64_t W, int64_t Cin, int64_t Cout, const std::string &wname,
                 const std::string &bname, void *out, hipStream_t stream) const;
    void conv1x1(const void *x, int64_t rows, int64_t Cin, int64_t Cout, const std::string &wname,
                 const std::string &bname, void *out, hipStream_t stream) const;
    void rms(const void *x, const std::string &gname, void *out, int64_t rows, int64_t D, hipStream_t stream) const;
    void silu(void *x, int64_t n, hipStream_t stream) const;
    void resnet(const void *x, int64_t H, int64_t W, int64_t Cin, int64_t Cout, const std::string &prefix, void *out,
                hipStream_t stream) const;
    void attention(const void *x, int64_t H, int64_t W, int64_t C, const std::string &prefix, void *out,
                   hipStream_t stream) const;
    void upsample_skip(const void *x, const void *x_copy, int64_t H, int64_t W, int64_t in_c, int64_t out_c, int64_t i,
                       void *out, hipStream_t stream) const;

    // --- load helpers ---
    float *upload_wide(const uint16_t *dev_bits, int64_t n, const std::string &name);
    std::vector<float> read_back_wide(const uint16_t *dev_bits, int64_t n, const char *fn);
    static bool ends_with(const std::string &s, const std::string &suf);
    const uint16_t *weight(const std::string &name) const;  // throws, naming it, if absent
    const float *gamma(const std::string &name) const;

    std::string path_;
    kernels::Act act_;
    std::unique_ptr<FafDevice> w_;
    QwenImageVaeDims dims_;
    std::unordered_map<std::string, const uint16_t *> weights_;  // conv/linear weights + biases (BF16)
    std::unordered_map<std::string, const float *> gammas_;      // widened FP32 norm gammas
    std::vector<DeviceBuffer<float>> widened_;                   // keeps the FP32 gammas alive
    std::vector<double> latents_mean_, latents_std_;             // denormalization stats (z_dim each)
};

}  // namespace strix
