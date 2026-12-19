#pragma once

// The Qwen-Image-2.1 txt2img sampling loop: prompt embeddings -> N-step flow-match denoise ->
// denormalize -> VAE decode -> clamped [-1,1] image. This is the layer the DiT header names as
// "the timestep schedule, text encoding and VAE decode live one layer up": it owns the schedule
// (runtime/qwen_image_scheduler.hpp), the text-encoder forward, the per-step Euler update, the
// denormalization (z * std + mean from the VAE's meta), and the VAE decode, wiring the three verified
// runtimes (QwenImageTxt, QwenImageDiT, QwenImageVae) together.
//
// Semantics pinned from diffusers' QwenImage21Pipeline.__call__ + FlowMatchEulerDiscreteScheduler:
//   - the DiT consumes t = sigma (the pipeline passes timestep/1000 and timesteps = sigma*1000);
//   - step 0 is the DiT "extract" (joint sequence + prefix K/V cache), steps 1+ are cached image-only
//     steps; the text stream is step-independent, so the cache stays valid across the loop;
//   - the Euler update is x <- x + (sigma_next - sigma) * v in FP32 math with one rounding to BF16
//     (the scheduler upcasts the sample to FP32, then casts back to the model dtype);
//   - denormalization is per latent channel, z <- z * std[c] + mean[c], in FP32 math with one rounding
//     to BF16 before the decode (the pipeline casts mean/std to the latent dtype; BF16 latents make the
//     extra FP32 precision immaterial);
//   - the initial noise is N(0, 1) over [grid_h*grid_w, in_ch] (the pipeline's randn_tensor), seeded
//     for reproducibility.
//
// Batch 1, BF16. The caller supplies the stream + synchronizes it; the prompt tokenization lives in
// runtime/qwen_image_prompt.hpp (this class takes the resulting ids + drop_idx, not a Tokenizer).

#include "common/hip_runtime.hpp"
#include "runtime/qwen_image.hpp"
#include "runtime/qwen_image_scheduler.hpp"
#include "runtime/qwen_image_txt.hpp"
#include "runtime/qwen_image_vae.hpp"

#include <cstdint>
#include <functional>
#include <vector>

namespace strix {

// Optional arbiter hook: wraps one GPU quantum (a text-encode / denoise step / VAE decode) so the caller can
// submit it to a GPU scheduler (GpuArbiter::run_gen) that interleaves it with LLM decode. Null => run inline.
using GenSubmit = std::function<void(const std::function<void()> &)>;

struct QwenImageGenOptions {
    int num_steps = 28;              // flow-match denoise steps
    int height = 1024;               // output image height  (must be a multiple of the spatial scale)
    int width = 1024;                // output image width
    uint64_t seed = 1234;            // initial-noise seed (reproducible samples)
    FlowMatchSchedulerConfig sched;  // Qwen-Image-2.1 scheduler defaults
};

class QwenImageGenerator {
public:
    QwenImageGenerator(const QwenImageTxt &txt, const QwenImageDiT &dit, const QwenImageVae &vae)
        : txt_(txt), dit_(dit), vae_(vae) {}

    const QwenImageTxt &txt() const { return txt_; }
    const QwenImageDiT &dit() const { return dit_; }
    const QwenImageVae &vae() const { return vae_; }

    // The latent grid for an output size: the DiT grid == the VAE latent grid (patch_size 1, the VAE
    // compresses 16x spatially, one token per 16x16 pixel tile).
    int64_t latent_h(int height) const { return (int64_t)height / vae_.dims().spatial_scale; }
    int64_t latent_w(int width) const { return (int64_t)width / vae_.dims().spatial_scale; }

    // Generate one image. `ids`/`drop_idx` come from encode_qwen_image_prompt (the full template ids +
    // the leading system tokens to drop). Returns the clamped [-1, 1] image [H*W, 4] BF16 (channels-
    // last, row = h*W + w). Allocates its scratch/cache/buffers per call; the stream is the caller's
    // and is synchronized before returning.
    std::vector<uint16_t> generate(const std::vector<int32_t> &ids, int64_t drop_idx,
                                   const QwenImageGenOptions &opt, hipStream_t stream,
                                   const GenSubmit *submit = nullptr) const;

private:
    const QwenImageTxt &txt_;
    const QwenImageDiT &dit_;
    const QwenImageVae &vae_;
};

}  // namespace strix
