#pragma once

// FLUX.2-klein-9B checkpoint -> three .faf files (BF16 pass; the checkpoint is already BF16, so the
// whole conversion is bit-exact copies - no rounding anywhere). Mirrors convert_qwen_image's pattern.
//
// Ground truth: transformer/diffusion_pytorch_model.safetensors.index.json + the shard headers of
// black-forest-labs/FLUX.2-klein-9B (233 tensors, all BF16, 18.16 GB), validated against
// diffusers 0.43.0's Flux2Transformer2DModel. Two corrections vs the pre-check meta dump, INDEX WINS:
//   - the double-block context projections are named attn.add_q_proj/add_k_proj/add_v_proj
//     (the dump said add_q/add_k/add_v);
//   - proj_out.weight is [128, 4096] (the dump said [512, 4096]). transformer/config.json agrees:
//     patch_size=1 (NOT 2), in_channels=128, out_channels=null -> diffusers resolves
//     out_channels or in_channels = 128, and proj_out = Linear(hidden, patch_size^2 * out_channels)
//     = [128, 4096]. The 128 channels are the VAE's own patchified latent: 32 latent channels x the
//     VAE's 2x2 patch_size (vae/config.json), so the DiT patchifies nothing further (patch_size=1).
//
//   flux2_dit.faf   Flux2Transformer2DModel (transformer/): hidden 4096 (32 heads x 128), 8
//                   double-stream blocks + 24 single-stream (parallel, ViT-22B-style) blocks,
//                   SwiGLU FFN 12288 (mlp_ratio 3), context_embedder 12288->4096, RoPE theta 2000
//                   over 4 axes (32,32,32,32), timestep+guidance embedder (256 in-channels,
//                   guidance_embeds=false). Fusions at conversion (merge_plan row-concat convention):
//                     attn.to_q/to_k/to_v                    -> attn.qkv        [12288, 4096]
//                     attn.add_q_proj/add_k_proj/add_v_proj  -> attn.add_qkv     [12288, 4096]
//                   Everything else is stored AS-IS, including the checkpoint's own fusions:
//                     single attn.to_qkv_mlp_proj [36864, 4096] = [q|k|v|gate|up]
//                       (row blocks 4096x3 + 12288x2; diffusers Flux2ParallelSelfAttention)
//                     single attn.to_out [4096, 16384] = [attn_out|mlp_out]
//                     ff/ff_context.linear_in [24576, 4096] = [gate|up], Flux2SwiGLU = SiLU(g)*u;
//                       ff/ff_context.linear_out [4096, 12288]
//                   attn.to_out.0 -> attn.to_out (Sequential index dropped, qwen-image convention).
//                   Modulations ride as-is: double img/txt [24576, 4096] = 2 sets of (shift, scale,
//                   gate) x 4096 after SiLU(temb), zero-centred scale (1+scale); single [12288, 4096]
//                   = 1 set; norm_out.linear [8192, 4096] = AdaLayerNormContinuous (shift|scale).
//   flux2_txt.faf   the Qwen3-8B text side only (text_encoder/, 36 layers, hidden 4096, GQA 32:8,
//                   head_dim 128, FFN 12288, vocab 151936): embed_tokens, all 36 decoder layers
//                   (q_norm/k_norm QK-norm, the two layernorms), final norm. lm_head is NOT written
//                   (no logits). Fusions, same as convert_qwen_image's txt path:
//                     k_proj+v_proj      -> self_attn.kv     [2048, 4096]
//                     gate_proj+up_proj  -> mlp.gate_up      [24576, 4096]
//                   Names drop the "model." prefix (a plain Qwen3ForCausalLM - there is no
//                   "model.language_model." wrapper like Qwen-Image's Qwen3-VL). The FLUX.2 runtime
//                   feeds the DiT the hidden states of layers [9, 18, 27] CONCATENATED
//                   (3 x 4096 = 12288 = joint_attention_dim = context_embedder's input); the
//                   converter writes all 36 layers, the concat/slice is runtime work.
//   flux2_vae.faf   AutoencoderKLFlux2 (vae/): ALL 251 tensors as-is - 250 BF16 (copied verbatim;
//                   the checkpoint is already BF16, unlike qwen-image's FP32 VAE - an FP32 tensor
//                   would be written BF16 RTNE, kept as a defensive path) + 1 I64
//                   (bn.num_batches_tracked, a BatchNorm counter). Config values
//                   ride in meta: latent_channels 32, patch_size [2, 2], sample_size 1024, in/out
//                   channels 3, block channels, force_upcast, batch-norm eps/momentum, quant-conv
//                   flags. bn.num_batches_tracked is a rank-0 I64 scalar; faf requires rank >= 1
//                   (validate_record), so it is stored as [1] - same 8 bytes, value as-is. NOTE:
//                   this vae/config.json carries NO latents_mean/latents_std and no
//                   scale_factor_* keys (unlike qwen-image's VAE) - nothing to carry; if a future
//                   release adds them, parse_configs picks them up and they ride in meta.
//
// Shapes/dtypes are validated here (BF16 DiT/TE, 2D linears sharing K in merges, 1D norms, the VAE's
// conv/BN/att tensors); cross-tensor consistency (hidden size, layer counts, in/out channels) is
// checked too. Dims the shapes can't express (heads, rope theta/axes, eps, modulation layout, the
// VAE's scaling config) ride in meta. Single-threaded (18 GB read + ~19 GB write; NVMe-bound).
// --plan-only logs the plan.

#include "formats/convert_qwen4exp.hpp"  // ConvertOptions

#include <cstdint>
#include <string>
#include <vector>

namespace strix {

// Config values the tensor shapes can't express, parsed from the three config.json files by the
// converter's main (house pattern: the formats lib stays JSON-free). Everything else (layer counts,
// hidden sizes, fusion shapes) is derived from / validated against the checkpoint shapes.
struct Flux2Config {
    // DiT (transformer/config.json)
    int64_t dit_layers = 0, dit_single_layers = 0;  // num_layers (double), num_single_layers
    int64_t dit_hidden = 0, dit_heads = 0, dit_head_dim = 0, dit_mlp = 0;
    int64_t dit_in_ch = 0, dit_patch = 1, dit_out_ch = 0;
    int64_t dit_joint_dim = 0, dit_timestep_guidance_ch = 0;
    bool dit_guidance_embeds = false;
    double dit_rope_theta = 0, dit_eps = 0;
    std::vector<int64_t> dit_axes_dims_rope;  // [32, 32, 32, 32]
    // Text (text_encoder/config.json - a plain Qwen3ForCausalLM config, no text_config wrapper)
    int64_t txt_layers = 0, txt_hidden = 0, txt_heads = 0, txt_kv_heads = 0, txt_head_dim = 0;
    int64_t txt_vocab = 0, txt_mlp = 0;
    double txt_rope_theta = 0, txt_rms_eps = 0;
    // VAE (vae/config.json - AutoencoderKLFlux2)
    int64_t vae_z_dim = 0;             // latent_channels
    int64_t vae_in_ch = 0, vae_out_ch = 0, vae_sample_size = 0;
    std::vector<int64_t> vae_patch_size;  // [2, 2]
    bool vae_force_upcast = false;
    // Optional in some releases (absent in FLUX.2-klein-9B's vae/config.json): parsed only if present.
    bool have_latents_stats = false;
    std::vector<double> latents_mean, latents_std;
    int64_t vae_scale_spatial = 0, vae_scale_temporal = 0;
};

struct Flux2Result {
    std::string dit_path, txt_path, vae_path;
    size_t tensors = 0;
    uint64_t source_bytes = 0, output_bytes = 0;
    double seconds = 0;
};

// opt.src_dir: the repo root containing transformer/, text_encoder/, vae/ (+ their configs).
// opt.out_dir: created if missing; the three .faf files are written there.
// opt.plan_only: read headers, log the plan, write nothing.
Flux2Result convert_flux2(const ConvertOptions &opt, const Flux2Config &cfg);

}  // namespace strix
