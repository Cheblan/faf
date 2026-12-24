#pragma once

// The LTX-2.5 joint video+audio DiT inside the engine: one denoise step, batch 1, BF16. Mirrors
// diffusers 0.44.0.dev0 LTX2VideoTransformer3DModel (validated tensor-by-tensor by
// formats/convert_ltx2.cpp's as-is copy; the block math is replayed from
// /tmp/ltx2_transformer_ltx2.py which the golden reference tools/gold_ltx2.py runs on CPU).
//
// Semantics (distilled 8-step T2V path, unguided, guidance_scale 1.0):
//   - inputs are the packed latents the conv VAE produces: video [Tv, 128] (row = (f*H + h)*W + w,
//     patch 1x1x1) and audio [Ta, 128], plus the connector text tokens [Nt, 4096] / [Nt, 2048];
//   - proj_in / audio_proj_in [dim, 128] project the latents;
//   - per-token adaLN: time_embed (sinusoid 256 -> MLP 4096 -> silu -> linear [9*dim]) gives
//     temb [Tv, 9*dim]; the block's scale_shift_table (9, dim) adds to the reshaped
//     [Tv, 9, dim] and the 9 params are (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp,
//     gate_mlp, shift_text_q, scale_text_q, gate_text_q);
//   - video self-attn: RMSNorm (affine-free) -> mod -> q/k/v -> per-head QK-RMSNorm -> split rope
//     (host-computed cos/sin from the (f,h,w) grid, theta 1e4, 3 axes x 682 freqs + 2 identity pads,
//     head h takes slice [h*64, h*64+64) of the axis-interleaved vector) -> pixtral attention ->
//     per-head 2*sigmoid(gate) -> to_out -> x + gate_msa * attn;
//   - cross-attn (text): RMSNorm -> mod by (prompt_scale_shift_table + temb_prompt from sigma) ->
//     q from video, k/v from the modulated text tokens -> attention -> x + gate_text_q * attn;
//   - a2v / v2a: RMSNorm each side -> mod by (video_a2v_cross_attn_scale_shift_table[:4] +
//     temb_ca_scale_shift) -> q/k/v across streams with their own split rope (ca_video/ca_audio
//     cross coords) -> attention -> x + gate (per-token scalar) * attn;
//   - FF: RMSNorm -> mod -> Linear [4*dim] -> gelu_pytorch_tanh -> Linear [dim, 4*dim] (video has
//     no bias; audio ff has bias on both) -> x + gate_mlp * ff;
//   - audio stream mirrors with the audio tables/rope/dims (32 heads x 64);
//   - out: norm_out (LayerNorm affine-free) -> mod by (scale_shift_table + embedded_timestep) ->
//     proj_out [128, dim] -> the velocity (video), same for audio.
//
// The rope cos/sin are computed on the host per forward (grid + theta + fps; a few hundred KB) and
// uploaded; everything else is the standard kernel set (linear_bf16w_wmma / vision_linear_bias,
// rmsnorm_zc, pixtral_vision_attn_split, vision_gelu) plus kernels/ltx2_dit.hip's elementwise ops.
// Weights are BF16 rows in ltx2_dit.faf under their as-is diffusers names.

#include "common/hip_runtime.hpp"
#include "formats/faf.hpp"
#include "kernels/norm.hpp"  // Act
#include "runtime/device_buffer.hpp"
#include "runtime/faf_loader.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strix {

struct Ltx2GenDims {
    int64_t layers = 0;      // 48
    int64_t vdim = 0;        // 4096
    int64_t vheads = 0;      // 32
    int64_t vhd = 0;         // 128
    int64_t adim = 0;        // 2048
    int64_t aheads = 0;      // 32
    int64_t ahd = 0;         // 64
    int64_t vff = 0;         // 16384
    int64_t aff = 0;         // 8192
    int64_t latent_ch = 0;   // 128
    int64_t vtxt = 0;        // 4096 (cross-attn text dim)
    int64_t atxt = 0;        // 2048
    double theta = 10000.0;
    float eps = 1e-6f;
    int64_t t_mult = 1000;
    double fps = 24.0;
    int64_t scale0 = 8, scale1 = 32, scale2 = 32;  // vae_scale_factors
    int64_t causal_offset = 1;
};

struct Ltx2FwdInput {
    const void *vid = nullptr;    // [Tv, latent_ch] BF16 packed latents
    const void *aud = nullptr;    // [Ta, latent_ch] BF16
    const void *vt = nullptr;     // [Nt, vtxt] BF16 video-stream text tokens
    const void *at = nullptr;     // [Nt, atxt] BF16 audio-stream text tokens
    const float *vid_t = nullptr; // [Tv] timesteps already * t_mult (sigma * 1000)
    const float *aud_t = nullptr; // [Ta]
    int64_t frames = 0;           // latent grid F
    int64_t height = 0;           // latent grid H
    int64_t width = 0;            // latent grid W
    int64_t audio_frames = 0;     // latent audio frames Ta
    int64_t text_rows = 0;        // Nt: rows of vt/at (connector token count)
    double fps = 0.0;             // video fps for the rope (0 -> use Ltx2GenDims::fps)
    const float *text_mask = nullptr;  // [Nt] device fp32; 0 = pad text token (masked out of cross-attn)
    bool pre_projected = false;   // vid/aud are already post-proj_in hidden states ([Tv,vdim]/[Ta,adim])
    void *out_vid = nullptr;      // [Tv, latent_ch] velocity
    void *out_aud = nullptr;      // [Ta, latent_ch]
    hipStream_t stream = nullptr;
};

class Ltx2Gen {
  public:
    explicit Ltx2Gen(const std::string &faf, kernels::Act act = kernels::Act::BF16);
    const Ltx2GenDims &dims() const { return d_; }
    void forward(const Ltx2FwdInput &in);

  private:
    struct AttnW {
        const uint16_t *q = nullptr, *k = nullptr, *v = nullptr;  // [dim, dim]
        const uint16_t *qb = nullptr, *kb = nullptr, *vb = nullptr;
        const uint16_t *nq = nullptr, *nk = nullptr;              // [heads*hd] RMS gains (widened fp32)
        float *nqw = nullptr, *nkw = nullptr;
        const uint16_t *gate = nullptr, *gateb = nullptr;         // [dim, dim]
        const uint16_t *out = nullptr, *outb = nullptr;           // [dim, dim]
    };
    struct BlockW {
        AttnW self, cross, a2v, v2a;
        AttnW aself, across;
        const uint16_t *ff1 = nullptr, *ff1b = nullptr, *ff2 = nullptr, *ff2b = nullptr;
        const uint16_t *aff1 = nullptr, *aff1b = nullptr, *aff2 = nullptr, *aff2b = nullptr;
        const uint16_t *table = nullptr;      // [9, vdim]
        const uint16_t *atable = nullptr;     // [9, adim]
        const uint16_t *ptable = nullptr;     // [2, vdim]
        const uint16_t *aptable = nullptr;    // [2, adim]
        const uint16_t *a2vtable = nullptr;   // [5, vdim]
        const uint16_t *aa2vtable = nullptr;  // [5, adim]
    };

    const uint16_t *tensor(const std::string &name, std::vector<int64_t> shape) const;
    float *upload_zero(int64_t n, const char *what);
    float *upload_norm(const std::string &name, int64_t n);  // bf16 RMS gain -> widened FP32 device buffer

    kernels::Act act_ = kernels::Act::BF16;
    std::unique_ptr<FafDevice> w_;
    Ltx2GenDims d_;

    // model-level
    const uint16_t *proj_in_w_ = nullptr, *proj_in_b_ = nullptr;
    const uint16_t *aproj_in_w_ = nullptr, *aproj_in_b_ = nullptr;
    const uint16_t *proj_out_w_ = nullptr, *proj_out_b_ = nullptr;
    const uint16_t *aproj_out_w_ = nullptr, *aproj_out_b_ = nullptr;
    const uint16_t *final_table_ = nullptr;    // [2, vdim]
    const uint16_t *afinal_table_ = nullptr;   // [2, adim]
    // time embedders: sinusoid -> linear_1 [H1, 256] (+b) -> gelu -> linear_2 [dim, H1] (+b) ->
    // silu -> linear [n*dim, dim] (+b)
    struct TimeEmbW {
        const uint16_t *l1 = nullptr, *l1b = nullptr, *l2 = nullptr, *l2b = nullptr, *lin = nullptr, *linb = nullptr;
        int64_t h1 = 0;
        int64_t mid = 0;  // TimestepEmbedding hidden dim (video 4096, audio 2048)
    };
    TimeEmbW temb_v_, temb_a_, temb_prompt_, temb_aprompt_, temb_ca_v_, temb_ca_a_, temb_ca_gate_v_,
        temb_ca_gate_a_;
    DeviceBuffer<float> zero_v_buf_, zero_a_buf_, ones_v_buf_, ones_a_buf_, zero_ln_buf_, ones_ln_buf_;
    float *zero_v_ = nullptr, *zero_a_ = nullptr;   // affine-free RMSNorm weights (all zero)
    float *ones_v_ = nullptr, *ones_a_ = nullptr;   // LayerNorm gain (norm_out)
    float *zero_ln_ = nullptr, *ones_ln_ = nullptr;  // LayerNorm bias / gain=1 for the audio norm_out

    std::vector<BlockW> blocks_;
    std::vector<DeviceBuffer<float>> norm_bufs_;  // widened qk-norm gains (keep alive)

    // scratch: one growing device arena, reset and bump-allocated per forward
    std::unique_ptr<DeviceBuffer<uint8_t>> arena_;
    size_t arena_off_ = 0;
    void arena_reset(size_t need);
    void *sb(size_t bytes);  // bump-allocate `bytes` (256-aligned) from the arena
};

}  // namespace strix
