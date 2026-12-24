#pragma once

// LTX-2.5 (Lightricks, LTX-2.x Community License) Diffusers checkpoint -> the .faf set for the
// LTX2 spike. Same as-is policy as convert_wan: tensor names and shapes ride verbatim from the
// checkpoint (the LTX2 runtime is new, so it reads the checkpoint's own names). The source is
// already BF16 end to end, so the pass is a verbatim copy; an F32 tensor would be RTNE-rounded
// (the single documented rounding).
//
//   ltx2_dit.faf   LTX2VideoTransformer3DModel (transformer/): joint video+audio DiT, 48 blocks,
//                  video 32 heads x 128, audio 32 x 64, 128-ch latents, patch 1x1x1 (the VAE does
//                  all compression: scale 8/32/32), 3D split RoPE theta 1e4, RMS qk-norm across
//                  heads, gated attention, prompt adaLN-single, keyframe abs-pos embedding.
//   ltx2_txt.faf   Gemma4 unified text encoder (text_encoder/), names as-is (model.*).
//   ltx2_conn.faf  LTX2TextConnectors (connectors/): per-modality 1D connector transformers +
//                  the 49-layer Gemma projections (video hidden 4096, audio hidden 2048).
//   ltx2_vae.faf   AutoencoderKLLTX2Video (vae/): causal 3D conv VAE, spatial patchify 4.
//   ltx2_avae.faf  AutoencoderKLLTX2Audio (audio_vae/).
//   ltx2_voc.faf   LTX2 vocoder (vocoder/): BWE generator + mel STFT bases.
//   ltx2_dur.faf   LTX2DurationHead (duration_head/): auto clip length.
//
// Shard selection is INDEX-DRIVEN: transformer/ ships a stale unreferenced 8-shard copy next to the
// live 4-shard set and connectors/ ships a monolithic duplicate, so a directory's index json (when
// present) names the only shards read; a directory without an index must hold exactly one
// *.safetensors. Meta carries every config.json key flattened to dotted names, plus a derived
// block (hidden sizes, layer counts cross-checked against the tensor names).

#include "formats/convert_qwen4exp.hpp"  // ConvertOptions

#include <cstdint>
#include <string>

namespace strix {

struct Ltx2Result {
    size_t tensors = 0;
    uint64_t source_bytes = 0, output_bytes = 0;
    double seconds = 0;
};

Ltx2Result convert_ltx2(const ConvertOptions &o);

}  // namespace strix
