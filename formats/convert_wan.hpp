#pragma once

// Wan2.2-TI2V-5B checkpoint -> three .faf files (Phase 4, BF16 pass; quantization was falsified and
// skipped - see VIDEO_DESIGN.md). Mirrors convert_qwen_image's container conventions but the Wan DiT
// is stored AS-IS (no row fusions): the Wan runtime is new, so it reads the checkpoint's own tensor
// names (attn1/attn2 to_q/to_k/to_v/to_out, ffn.net.0/2, per-block scale_shift_table, condition_
// embedder, patch_embedding, proj_out) and the VAE's 3D causal conv weights ([out,in,kt,kh,kw]).
//
//   wan_dit.faf   WanTransformer3DModel (transformer/): 30 blocks, hidden 3072 (24x128), FFN 14336,
//                 48-ch latents, patch [1,2,2], 3D RoPE, cross-attn to UMT5. Has biases (unlike the
//                 image DiT); qk-norm (norm_q/norm_k) and per-block scale_shift_table ride as-is.
//   wan_vae.faf   AutoencoderKLWan (vae/): 3D causal conv, temporal x4 / spatial x16, pure conv,
//                 48-ch latents. latents_mean/std (48 each) ride in metadata.
//   wan_txt.faf   UMT5-XXL text encoder (text_encoder/): names as-is.
//
// The checkpoint is FP32; every tensor is written BF16 rows (RTNE) - the single documented rounding.
// Shapes are validated (finite FP32); dims the shapes can't express (heads, rope, patch, eps, latents)
// ride in meta. Single-threaded; --plan-only logs the plan.

#include "formats/convert_qwen4exp.hpp"  // ConvertOptions

#include <cstdint>
#include <string>
#include <vector>

namespace strix {

struct WanConfig {
    // DiT (transformer/config.json)
    int64_t dit_layers = 0, dit_hidden = 0, dit_heads = 0, dit_head_dim = 0, dit_ffn = 0;
    int64_t dit_in_ch = 0, dit_text_dim = 0, dit_freq_dim = 0, dit_rope_max = 0;
    int64_t dit_patch_t = 1, dit_patch_h = 2, dit_patch_w = 2;
    double dit_eps = 0;
    // VAE (vae/config.json)
    int64_t vae_z_dim = 0, vae_spatial = 0, vae_temporal = 0, vae_base = 0, vae_dec_base = 0;
    int64_t vae_in_ch = 0, vae_num_res = 0;
    std::vector<int64_t> vae_dim_mult;
    std::vector<double> latents_mean, latents_std;
};

struct WanResult {
    std::string dit_path, txt_path, vae_path;
    size_t tensors = 0;
    uint64_t source_bytes = 0, output_bytes = 0;
    double seconds = 0;
};

// opt.src_dir: repo root containing transformer/, vae/, text_encoder/. opt.out_dir: written .faf files.
WanResult convert_wan(const ConvertOptions &opt, const WanConfig &cfg);

}  // namespace strix
