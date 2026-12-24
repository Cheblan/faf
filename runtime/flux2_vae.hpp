#pragma once

// The FLUX.2 VAE (diffusers AutoencoderKLFlux2, as in FLUX.2-klein-9B) inside the engine: the full
// autoencoder - encode (RGB image -> latents) and decode (latents -> RGB image). Structure pinned from
// diffusers 0.43.0 (models/autoencoders/autoencoder_kl_flux2.py + vae.py + unets/unet_2d_blocks.py) and
// from pipelines/flux2/pipeline_flux2_klein.py (the latent layout the DiT consumes); verified against the
// diffusers golden on CPU by tools/parity_flux2_vae.cpp + tools/ref_flux2_vae.py (max abs diff < 2e-3).
//
//   ENCODE  (image [H*W, 3] channels-last, RGB in [-1, 1] -> posterior mode [H/8 * W/8, 32])
//     conv_in(3x3, 3->128) -> 4 down_blocks{2 ResnetBlock2D + [Downsample2D on blocks 0..2]}
//       (block widths 128/256/512/512; Downsample2D = zero-pad (0,1,0,1) + 3x3 stride-2 conv)
//     -> mid_block{resnet0, attention, resnet1} at 512
//     -> conv_norm_out GroupNorm(512, 32, eps 1e-6) -> SiLU -> conv_out(3x3, 512->64)
//     -> quant_conv(1x1, 64->64) -> mode() = mean = the FIRST 32 of the 64 channels (vae_slice_cols).
//
//   DECODE  (latents [H_lat*W_lat, 32] -> image [(8*H_lat)*(8*W_lat), 3], RGB in [-1, 1], NOT clamped)
//     post_quant_conv(1x1, 32->32) -> conv_in(3x3, 32->512)
//     -> mid_block{resnet0, attention, resnet1} -> 4 up_blocks{3 ResnetBlock2D + [Upsample2D on blocks
//        0..2]} (up widths 512/512/256/128; Upsample2D = nearest 2x + 3x3 conv)
//     -> conv_norm_out GroupNorm(128, 32) -> SiLU -> conv_out(3x3, 128->3).
//
//   ResnetBlock2D (pre-norm, no temb): GroupNorm(eps 1e-6) -> SiLU -> conv1(3x3) -> GroupNorm -> SiLU ->
//   conv2(3x3) -> + shortcut (1x1 conv iff in != out channels, else identity).
//   Attention (mid_block, single head: heads = 512/512 = 1, dim_head = 512): GroupNorm(512, 32, eps 1e-6)
//   -> to_q/to_k/to_v (Linear, bias) -> non-causal full-spatial SDPA over H*W positions, scale
//   1/sqrt(512) (vae_attn on the fused qkv) -> to_out.0 (Linear, bias) -> + residual.
//
// THE LAYOUT THE DiT EXPECTS (pipeline_flux2_klein.py, _encode_vae_image / prepare_latents / the decode
// tail - this is what encode_dit / decode_dit emit and consume):
//   The DiT never sees the raw 32-channel latents. It consumes PATCHIFIED + BatchNorm-normalized tokens:
//     - patchify 2x2: latent [32, h, w] -> [128, h/2, w/2]; token channel ci = c*4 + ph*2 + pw
//       (c in [0,32), ph/pw the position inside the 2x2 patch - the permute(0,1,3,5,2,4) order);
//     - normalize (vae.bn, affine=False): (x - running_mean) / sqrt(running_var + batch_norm_eps),
//       eps = 1e-4 (vae/config.json; the converter does not store it - kBatchNormEps below);
//     - pack: [128, H2, W2] -> [H2*W2, 128] tokens, row = h2*W2 + w2 (row-major over the patch grid).
//   So encode_dit(img) -> [(H/16)*(W/16), 128] channels-last tokens (the DiT's image conditioning /
//   reference latents after _pack_latents), and decode_dit(tok) is the pipeline's decode tail reversed:
//   denormalize (x * sd + mean) -> un-patchify -> decode. The raw encode()/decode() are the diffusers
//   VAE semantics themselves (mode() <-> post_quant_conv+decoder); the bn stats live in the .faf
//   (bn.running_mean / bn.running_var, BF16 [128]) and are exposed via bn_mean() / bn_sd().
//
// Feature maps are channels-last: a [H, W, C] map is the row-major matrix [H*W, C] (row = h*W + w), so a
// conv is im2col -> vision_linear_bias (WMMA GEMM, bias on the FP32 accumulator) exactly as in
// runtime/qwen_image_vae.cpp. The norm is a TRUE GroupNorm (diffusers nn.GroupNorm: per group, stats span
// the group's channels AND all spatial rows - kernels/vae: vae_groupnorm), NOT the Qwen VAE's per-position
// channel RMSNorm; a per-row GroupNorm is a different function and diverges from the golden by O(1).
// The encoder's conv_in has K = 3*9 = 27 (not a multiple of 16): im2col_3x3_ks zero-pads the unfold to
// K = 32 against a load-time zero-padded copy of the weight.
//
// Weights arrive BF16 as-is (formats/convert_flux2.cpp build_vae copies the BF16 checkpoint verbatim;
// the checkpoint itself is BF16, so the golden fp32 upcast and our BF16->FP32 widening are the same
// values). The norm gammas/biases and the bn stats are widened to FP32 (the engine convention); the
// attention to_q/to_k/to_v are fused at load into one to_qkv GEMM (the rows are independent dot
// products - same arithmetic). force_upcast=true in the config: diffusers 0.43 does not consume it in
// encode/decode (the golden runs the whole VAE in fp32 via from_pretrained(torch_dtype=float32)); the
// engine's equivalent is BF16 weights + FP32 kernel math (one rounding per stored activation), the same
// convention the Qwen-Image VAE verified under. BF16, batch 1.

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

// batch_norm_eps from vae/config.json (the pipeline normalizes with sqrt(running_var + eps)); the .faf
// meta does not carry it, so it is pinned here - it is part of the FLUX.2 VAE definition.
inline constexpr double kFlux2BatchNormEps = 1e-4;

struct Flux2VaeDims {
    int64_t z_dim = 32;                 // latent channels (post_quant_conv, encode mode out)
    int64_t enc_z = 64;                 // quant_conv in/out == 2 * z_dim (double_z)
    int64_t base = 512;                 // mid-block width, encoder and decoder
    int64_t patch = 2;                  // DiT patch size per side (token channels = 4 * z_dim = 128)
    std::array<int64_t, 4> down_c = {128, 256, 512, 512};  // down_blocks i output channels
    std::array<int64_t, 4> up_c = {512, 512, 256, 128};    // up_blocks i output channels
    int64_t spatial_scale = 8;          // latent -> image spatial factor (3 downsamples / upsamples of 2x)
};

class Flux2Vae {
public:
    // path: a flux2_vae.faf from convert_flux2's VAE pass (all 251 tensors, names as-is, BF16). Loads
    // the whole file to the device (FafDevice) and shape-checks every tensor the forward reads.
    explicit Flux2Vae(const std::string &path, kernels::Act act = kernels::Act::BF16);

    const Flux2VaeDims &dims() const { return dims_; }
    kernels::Act act() const { return act_; }
    const std::string &path() const { return path_; }

    // --- diffusers VAE semantics (raw latents) ---

    // Encode: image in [rows = H*W, 3] (channels-last, activation dtype, RGB in [-1, 1]) -> posterior
    // mode out [H/8 * W/8, 32] (channels-last; mode() = the mean, the first 32 of the 64 quant_conv
    // channels - the logvar half is discarded, as pipeline_flux2_klein.py's sample_mode="argmax" does).
    // H and W must be multiples of 8. The stream is synced by the caller.
    void encode(const void *img, int64_t H, int64_t W, void *out_z, hipStream_t stream) const;

    // Decode: latents z [rows_lat = H_lat*W_lat, 32] (channels-last, activation dtype, already
    // denormalized - see decode_dit for the DiT layout) -> image out [rows_img = (8*H_lat)*(8*W_lat), 3]
    // (channels-last, RGB in [-1, 1], NOT clamped - diffusers returns the raw conv_out; the pipeline's
    // postprocess clips at uint8 conversion).
    void decode(const void *z, int64_t H_lat, int64_t W_lat, void *out, hipStream_t stream) const;

    // --- the DiT layout (patchified + bn-normalized tokens; see the header comment) ---

    // Encode straight to DiT tokens: image [H*W, 3] -> out [(H/16)*(W/16), 4*z_dim = 128] channels-last
    // (encode + patchify + bn normalize). H and W must be multiples of 16.
    void encode_dit(const void *img, int64_t H, int64_t W, void *out_tok, hipStream_t stream) const;

    // Decode from DiT tokens: tok [H_tok*W_tok, 128] (bn-normalized) -> denormalize + un-patchify ->
    // a (2*H_tok x 2*W_tok) latent grid -> decode -> image [(16*H_tok)*(16*W_tok), 3]. H_tok/W_tok are
    // the patch-grid sides (the DiT's latent_height/2, latent_width/2).
    void decode_dit(const void *tok, int64_t H_tok, int64_t W_tok, void *out, hipStream_t stream) const;

    // The DiT normalization statistics (4*z_dim = 128 each): normalize = (x - mean) / sd, denormalize =
    // x * sd + mean, sd = sqrt(bn.running_var + kFlux2BatchNormEps). bn_mean()/bn_sd() are the host
    // doubles (the device FP32 copies feed vae_patchify_bn / vae_unpatchify_denorm).
    const std::vector<double> &bn_mean() const { return bn_mean_; }
    const std::vector<double> &bn_sd() const { return bn_sd_; }

private:
    // --- stage helpers (all channels-last; x/in/out are activation-dtype device pointers) ---
    void conv3x3(const void *x, int64_t H, int64_t W, int64_t Cin, int64_t Cout, const std::string &wname,
                 const std::string &bname, void *out, hipStream_t stream) const;
    void conv3x3_padk(const void *x, int64_t H, int64_t W, int64_t Cin, int64_t Cout, const std::string &wname,
                      const std::string &bname, void *out, hipStream_t stream) const;  // the K=27 conv_in
    void conv3x3_s2(const void *x, int64_t H, int64_t W, int64_t Cin, int64_t Cout, const std::string &wname,
                    const std::string &bname, void *out, hipStream_t stream) const;     // Downsample2D
    void conv1x1(const void *x, int64_t rows, int64_t Cin, int64_t Cout, const std::string &wname,
                 const std::string &bname, void *out, hipStream_t stream) const;
    // gn/resnet/attention take `stats`: a caller-owned FP32 scratch [2*kNormGroups] (mean | rstd) for the
    // GroupNorm kernel - one per encode/decode call (the kernel layer allocates nothing).
    void gn(const void *x, const std::string &wname, const std::string &bname, void *out, float *stats, int64_t rows,
            int64_t C, hipStream_t stream) const;
    void silu(void *x, int64_t n, hipStream_t stream) const;
    void resnet(const void *x, int64_t H, int64_t W, int64_t Cin, int64_t Cout, const std::string &prefix, void *out,
                float *stats, hipStream_t stream) const;
    void attention(const void *x, int64_t H, int64_t W, int64_t C, const std::string &prefix, void *out,
                   float *stats, hipStream_t stream) const;

    // --- load helpers ---
    float *upload_wide(const uint16_t *dev_bits, int64_t n, const std::string &name);
    std::vector<float> read_back_wide(const uint16_t *dev_bits, int64_t n, const char *fn);
    std::vector<uint16_t> read_back_bits(const uint16_t *dev_bits, int64_t n, const char *fn);
    static bool ends_with(const std::string &s, const std::string &suf);
    const uint16_t *weight(const std::string &name) const;  // throws, naming it, if absent
    const float *norm_p(const std::string &name) const;     // widened FP32 norm gamma/bias

    std::string path_;
    kernels::Act act_;
    std::unique_ptr<FafDevice> w_;
    Flux2VaeDims dims_;
    std::unordered_map<std::string, const uint16_t *> weights_;    // conv/linear weights + biases (BF16)
    std::unordered_map<std::string, const float *> norm_params_;   // widened FP32 norm gammas/biases
    std::unordered_map<std::string, std::unique_ptr<DeviceBuffer<float>>> owned_f_;   // widened + bn stats
    std::unordered_map<std::string, std::unique_ptr<DeviceBuffer<uint16_t>>> owned_u16_;  // fused/padded BF16
    std::vector<double> bn_mean_, bn_sd_;  // DiT normalization stats (4*z_dim each)
    const float *bn_mean_dev_ = nullptr, *bn_sd_dev_ = nullptr;  // their FP32 device copies (vae_patchify_bn)

    static constexpr double kGroupNormEps = 1e-6;  // resnet_eps / conv_norm_out / attention group_norm eps
};

}  // namespace strix
