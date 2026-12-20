#pragma once

// The Wan2.2-TI2V-5B end-to-end VIDEO generator: prompt-embedding + noise -> UniPC denoise loop (DiT)
// -> latent denorm -> causal 3-D VAE decode -> RGB frames. It owns the DiT and VAE runtimes and the
// host-only UniPC scheduler (runtime/wan_unipc.hpp); this class is the sampling loop the design puts the
// scheduler/patchify/denorm in (VIDEO_DESIGN.md).
//
// Data flow (mirrors ref_wan_e2e.py so the two can be compared):
//   1. the initial latent z_init [C=48, T, H, W] (channels-first fp32, NORMALIZED space) seeds the loop;
//   2. each step patchifies the latent to [tokens, 192] bf16 (patch pack (c, ph, pw)), runs one WanDiT
//      step for the velocity, unpatchifies it back to [C, T, H, W] (patch pack (ph, pw, oc));
//   3. the velocity is converted to x0 and fed through the UniC corrector + UniP predictor (diffusers
//      step(): corrector BEFORE the predictor, x0 stored in the model-output ring, last_sample /
//      lower_order_nums / this_order tracked);
//   4. after the last step the normalized latent is denormalized (z*latents_std + latents_mean) and the
//      VAE decodes it to clamped [-1, 1] frames [T_out*H_out*W_out, 3] bf16 (channels-last).
//
// Batch 1. The caller synchronizes the stream. Text is UMT5 embeddings [text_len, 4096] (bf16-rounded
// fp32 accepted; rounded to bf16 here) - for the e2e gate these come from a golden, UMT5 is a later slice.

#include "common/hip_runtime.hpp"
#include "runtime/wan_dit.hpp"
#include "runtime/wan_unipc.hpp"
#include "runtime/wan_vae.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strix {

// Classifier-free guidance options for generate(). With guidance_scale > 1 and a non-empty negative
// embedding, every UniPC step runs a SECOND DiT forward on the negative text and combines
// vel = uncond + guidance_scale * (cond - uncond) (diffusers pipeline_wan CFG); the negative text is
// zero-padded to 512 positions like the positive one. guidance_scale == 1.0 disables CFG entirely.
struct WanGenOptions {
    double guidance_scale = 1.0;
    const float *neg_text = nullptr;  // [neg_text_len, text_dim] fp32 (bf16-rounded UMT5 embeds)
    int64_t neg_text_len = 0;
};

class WanVideoGenerator {
public:
    // dit_path / vae_path: wan_dit.faf + wan_vae.faf from convert_wan's BF16 pass. Both are loaded to the
    // device at construction (shape-checked).
    WanVideoGenerator(const std::string &dit_path, const std::string &vae_path);

    const WanDiT &dit() const { return *dit_; }
    const WanVae &vae() const { return *vae_; }
    const WanUniPCConfig &unipc() const { return unipc_; }
    // The final normalized latent [C*T*H*W] channels-first fp32 from the most recent generate() (for
    // golden comparison of the loop itself, independent of the VAE).
    const std::vector<double> &final_latent() const { return x_final_; }

    // One full video generation. text: [text_len, text_dim] fp32 (bf16-rounded UMT5 embeddings).
    // z_init: [C*T*H*W] fp32 channels-first normalized initial latent. T/H/W are the LATENT dims (the
    // VAE's spatial/temporal scale and the DiT's [1,2,2] patch are applied internally). num_steps UniPC
    // steps. Writes clamped [-1,1] frames [T_out*H_out*W_out, 3] bf16 channels-last to out_frames.
    // opts carries the CFG settings (guidance_scale + negative embedding); default = no CFG.
    void generate(const float *text, int64_t text_len, const std::vector<float> &z_init, int64_t T, int64_t H,
                  int64_t W, int64_t num_steps, std::vector<uint16_t> &out_frames, hipStream_t stream,
                  const WanGenOptions &opts = {});

private:
    std::unique_ptr<WanDiT> dit_;
    std::unique_ptr<WanVae> vae_;
    WanUniPCConfig unipc_;
    std::vector<double> x_final_;
};

}  // namespace strix
