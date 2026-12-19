#pragma once

// Qwen-Image-2.1 checkpoint -> three .faf files (Phase 1, BF16 pass; GPTQ/HT4 is Phase 2).
//
//   qwen_image_dit.faf   the MMDiT denoiser (transformer/): 32 single-stream blocks, hidden 4096,
//                        MHA 32x128, SwiGLU FFN 12288, shared modulation. Fusions at conversion
//                        (merge_plan row-concat convention, [gate | up] for swiglu):
//                          attn.to_q/to_k/to_v        -> attn.qkv          [12288, 4096]
//                          img_mlp.gate_layer/proj    -> img_mlp.gate_up   [24576, 4096]
//                        txt_in.text_norm is stored as the EFFECTIVE zero-centered scale
//                        (checkpoint holds scale-1; the converter adds 1, RTNE) so the runtime
//                        uses the plain RMSNorm kernel. attn.to_out.0 -> attn.to_out;
//                        modulation.1 -> modulation.
//   qwen_image_txt.faf   the Qwen3-VL text side only (text_encoder/, model.language_model.*):
//                        embed_tokens, 36 layers (q_norm/k_norm QK-norm, GQA 32:8), final norm.
//                        lm_head and model.visual.* are NOT written (no logits; vision is Phase 3).
//                        Fusions: k_proj+v_proj -> self_attn.kv [2048, 4096];
//                        gate_proj+up_proj -> mlp.gate_up [24576, 4096]. Names drop the
//                        "model.language_model." prefix.
//   qwen_image_vae.faf   AutoencoderKLQwenImage21 (vae/): all 237 tensors, names as-is. The
//                        checkpoint stores FP32; rows are written BF16 (RTNE) - the pipeline runs
//                        the VAE in the pipeline dtype anyway. latents_mean/std (64 each) ride in
//                        the file metadata as comma-separated floats (not derivable from shapes).
//
// Everything is bit-exact from the checkpoint except the two documented roundings (text_norm +1,
// VAE fp32->bf16). Shapes are validated here (BF16/FP32, 2D linears sharing K, 1D norms, convs);
// cross-tensor consistency (hidden size etc.) is checked too. The runtime shape-checks again at
// load (vision-tower pattern); dims the shapes can't express (heads, rope axes, eps) ride in meta.
//
// Single-threaded for now (33 GB read + ~31 GB write; NVMe-bound). --plan-only logs the plan.

#include "formats/convert_qwen4exp.hpp"  // ConvertOptions

#include <cstdint>
#include <string>
#include <vector>

namespace strix {

// Config values the tensor shapes can't express, parsed from the three config.json files by the
// converter's main (house pattern: the formats lib stays JSON-free). Everything else (layer
// counts, hidden sizes, fusion shapes) is derived from / validated against the checkpoint shapes.
struct QwenImageConfig {
    // DiT (transformer/config.json; rope theta/axes are model-class defaults, see the .cpp meta)
    int64_t dit_layers = 0, dit_hidden = 0, dit_heads = 0, dit_head_dim = 0, dit_mlp = 0;
    int64_t dit_in_ch = 0, dit_patch = 1;
    double dit_eps = 0;
    // Text (text_encoder/config.json -> text_config)
    int64_t txt_layers = 0, txt_hidden = 0, txt_heads = 0, txt_kv_heads = 0, txt_head_dim = 0, txt_vocab = 0;
    double txt_rope_theta = 0, txt_rms_eps = 0;
    // VAE (vae/config.json)
    int64_t vae_z_dim = 0, vae_spatial = 0, vae_temporal = 0;
    std::vector<double> latents_mean, latents_std;
};

struct QwenImageResult {
    std::string dit_path, txt_path, vae_path;
    size_t tensors = 0;
    uint64_t source_bytes = 0, output_bytes = 0;
    double seconds = 0;
};

// opt.src_dir: the repo root containing transformer/, text_encoder/, vae/ (+ their configs).
// opt.out_dir: created if missing; the three .faf files are written there.
// opt.plan_only: read headers, log the plan, write nothing.
QwenImageResult convert_qwen_image(const ConvertOptions &opt, const QwenImageConfig &cfg);

}  // namespace strix
