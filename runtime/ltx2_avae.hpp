#pragma once

// The LTX-2.5 audio conv-VAE DECODER inside the engine: audio latents -> mel spectrogram, batch 1,
// BF16. Mirrors diffusers 0.44.0.dev0 AutoencoderKLLTX2Audio's decoder path (norm_type="pixel",
// causality_axis="height", mid_block_add_attention=false, no temb), validated tensor-by-tensor by
// formats/convert_ltx2.cpp's as-is copy into ltx2_avae.faf.
//
// Structure (channels-last [H, W, C] BF16 throughout, FP32 math, one rounding at the store). H is the
// audio frame axis (causal), W is the mel axis. LATENT_DOWNSAMPLE_FACTOR = 4:
//   conv_in (8->512 k3 causal) -> mid (2 resnets @512)
//   -> up.2: 3 resnets @512 + upsample(nearest2x -> conv 512->512 k3 -> crop H row 0)  H:18->35, W:16->32
//   -> up.1: 3 resnets 512->256 + upsample(nearest2x -> conv 256->256 k3 -> crop)      H:35->69, W:32->64
//   -> up.0: 3 resnets 256->128 (no upsample)
//   -> norm_out (pixel RMS) -> SiLU -> conv_out (128->2 k3 causal) -> [Tm, 64, 2].
// with Tm = 4*Ta - 3 (the causal crop drops LATENT_DOWNSAMPLE_FACTOR-1 = 3 frames).
//
// A causal k3 conv (LTX2AudioCausalConv2d, causality_axis="height") zero-pads H at the FRONT by 2 and
// W symmetrically by 1; that is kernels::im2col_2d_causal_h + vision_linear_bias (the Conv2d weight
// [Cout, Cin, 3, 3] reshaped row-major to [Cout, Cin*9] is consumed verbatim). The 1x1 nin_shortcut
// (in!=out resnets) is a pointwise vision_linear_bias (no unfold). The upsample is kernels::nearest2x
// + a causal conv + a contiguous crop of the first H row. The pixel norm is a gain-free RMS over the
// channel axis (eps 1e-6) via rmsnorm_standard with w = ones.
//
// Weights are BF16 rows in ltx2_avae.faf under their as-is diffusers names (decoder.*).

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

class Ltx2Avae {
public:
    // Loads ltx2_avae.faf (decoder.* tensors only) to the device. act must be BF16.
    explicit Ltx2Avae(const std::string &faf, kernels::Act act);

    // latents: [Ta, M, 8] BF16 channels-LAST on the device (M = latent_mel_bins = 16; the pipeline's
    // unpacked+denormalized audio latent transposed to channels-last). mel: [Tm, 64, 2] BF16
    // channels-LAST on the device, Tm = 4*Ta - 3.
    void decode(const void *latents_cl, int64_t Ta, int64_t M, void *mel_cl, hipStream_t stream);

    // Scratch bytes the last decode needed (for tooling / sizing checks).
    size_t last_scratch_bytes() const { return last_scratch_; }

private:
    kernels::Act act_;
    std::unique_ptr<FafDevice> w_;
    std::unordered_map<std::string, const uint16_t *> weights_;
    DeviceBuffer<float> ones_buf_;  // pixel RMS is gain-free via rmsnorm_standard's w = ones
    float *ones_ = nullptr;
    DeviceBuffer<uint16_t> conv_in_w_pad_;  // conv_in weight [512, 72] zero-padded to [512, 80] (K%16==0)

    // arena (grows on demand; 256 B aligned)
    std::unique_ptr<DeviceBuffer<uint8_t>> arena_;
    size_t arena_off_ = 0, last_scratch_ = 0;
    void arena_reset(size_t need);
    void *arena_alloc(size_t bytes);

    const uint16_t *tensor(const std::string &name, std::vector<int64_t> shape) const;

    // Causal k3 conv (LTX2AudioCausalConv2d, height-causal): x [H, W, Cin] -> out [H*W, Cout].
    // wname/bname name the .faf tensors (weight [Cout, Cin, 3, 3], bias [Cout]). col [H*W, Cin*9] is
    // reusable scratch (sized by decode()).
    void conv2d_causal(const void *x, int64_t H, int64_t W, int64_t Cin, int64_t Cout, const std::string &wname,
                       const std::string &bname, void *out, void *col, hipStream_t stream);

    // Pointwise 1x1 causal conv (the nin_shortcut): x [H, W, Cin] -> out [H*W, Cout]. No unfold.
    void conv1x1(const void *x, int64_t rows, int64_t Cin, int64_t Cout, const std::string &wname,
                 const std::string &bname, void *out, hipStream_t stream);

    // Pixel RMS over the channel axis (channels-last: last dim), eps 1e-6, gain-free.
    void pixel_norm(const void *x, void *out, int64_t rows, int64_t C, hipStream_t stream);
    void silu(void *x, int64_t n, hipStream_t stream);

    // One LTX2AudioResnetBlock (norm_type="pixel", no temb, no dropout). pre names the .faf prefix
    // ("mid.block_1" etc). has_shortcut: in!=out resnets apply a 1x1 nin_shortcut to the residual.
    // s1/s2 are reusable scratch (activation-sized); col as in conv2d_causal.
    void resnet(const void *x, void *out, int64_t H, int64_t W, int64_t Cin, int64_t Cout, const std::string &pre,
                bool has_shortcut, void *s1, void *s2, void *col, hipStream_t stream);

    // Upsample: nearest2x (H,W -> 2H,2W) -> causal conv (Cin->Cout k3) -> crop the first H row, so the
    // result is [2H-1, 2W, Cout]. conv_out / up2x are reusable scratch.
    void upsample(const void *x, void *out, int64_t H, int64_t W, int64_t Cin, int64_t Cout,
                  const std::string &pre, void *up2x, void *conv_out, void *col, hipStream_t stream);
};

}  // namespace strix
