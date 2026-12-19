#pragma once

// The Wan2.2-TI2V-5B DiT (WanTransformer3DModel) inside the engine: one denoise step of the video
// sampling loop, batch 1, BF16. Structurally the Qwen-Image DiT's cousin (adaLN-modulated transformer
// with self-attention + cross-attention + FFN and rotary embeddings) but with Wan's own conventions:
// 48-channel latents patchified by a [1,2,2] Conv3d, a 3-axis (t/h/w) rotate-half rope with 44/42/42
// head segments, across-heads qk RMSNorm (over the full hidden, not per head), a per-block [6, hidden]
// modulation table (linear scale/shift/gate, no tanh), UMT5 text as cross-attention context (not a
// rope-advancing prefix), and gelu_tanh in the text projection and FFN.
//
// The checkpoint's DiT tensors arrive as BF16 rows (formats/convert_wan.cpp, FP32 -> RTNE BF16, names
// as-is); everything the forward reads is shape-checked here at load. Norm weights (the qk norms and
// cross-attn norm2's affine) are widened to FP32; the affine-free layernorms (norm1/norm3/norm_out)
// run through layernorm_f32 with ones/zeros. Math is FP32 per stage, activations BF16, one rounding
// where an op stores.
//
// This class runs ONE step on a patchified latent grid: it takes the noisy latents as [tokens, 192]
// (the [1,2,2] patch pack of the [48, T, H, W] latents, patch rows in (t, h_blk, w_blk) order and
// channels within a patch as (c, ph, pw)), the UMT5 text embedding as [text_len, 4096], and the
// sampled timestep, and returns the predicted velocity as [tokens, 192]. The patchify / unpatchify
// rearrangements, the timestep schedule and the text encoding live one layer up (the sampling loop /
// smoke tool); the stream is synchronized by the caller, not here.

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

struct WanDiTDims {
    int64_t hidden = 3072;
    int64_t heads = 24;
    int64_t head_dim = 128;
    int64_t layers = 30;
    int64_t ffn_dim = 14336;
    int64_t in_ch = 48;          // latent channels
    int64_t patch_in = 192;      // in_ch * pt * ph * pw (pt=1, ph=2, pw=2)
    int64_t text_dim = 4096;     // UMT5 hidden
    int64_t freq_dim = 256;      // sinusoidal timestep width
    int64_t a0 = 22, a1 = 21;    // rope axis-pair counts (t=22, h=21, w=21 -> 44/42/42 head dims)
    float eps = 1e-6f;
};

// One denoise step's I/O (activation dtype throughout). ppf/pph/ppw are the patch-grid dims (the
// latent [T, H, W] divided by the [pt, ph, pw] patch); tokens = ppf*pph*ppw. The rope positions are
// derived from them (token r sits at (r/(pph*ppw), (r/ppw)%pph, r%ppw)).
struct WanDiTStep {
    const void *z_patch = nullptr;  // [tokens, patch_in]: the noisy patchified latents
    const void *text = nullptr;     // [text_len, text_dim]: UMT5 embeddings
    int64_t text_len = 0;
    float timestep = 0.0f;          // the sampled timestep (e.g. t in [0, 1000])
    int64_t ppf = 0, pph = 0, ppw = 0;
    void *out_patch = nullptr;      // [tokens, patch_in]: the predicted velocity
};

class WanDiT {
public:
    // path: a wan_dit.faf from convert_wan's BF16 pass. Loads the whole file to the device (FafDevice)
    // and shape-checks every tensor the forward reads, naming the first miss.
    explicit WanDiT(const std::string &path, kernels::Act act = kernels::Act::BF16);

    const WanDiTDims &dims() const { return dims_; }
    kernels::Act act() const { return act_; }
    const std::string &path() const { return path_; }

    // One denoise step. The stream is synchronized by the caller.
    void forward(const WanDiTStep &step, hipStream_t stream) const;

private:
    struct PerLayer {
        const uint16_t *q1 = nullptr, *k1 = nullptr, *v1 = nullptr, *o1 = nullptr;   // attn1 to_q/to_k/to_v/to_out
        const uint16_t *q2 = nullptr, *k2 = nullptr, *v2 = nullptr, *o2 = nullptr;   // attn2
        const uint16_t *ffn_up = nullptr, *ffn_up_b = nullptr, *ffn_dn = nullptr, *ffn_dn_b = nullptr;
        const uint16_t *sst = nullptr;  // [6, hidden] block modulation table
        const float *norm_q = nullptr, *norm_k = nullptr;   // attn1 qk norms (widened)
        const float *nq2 = nullptr, *nk2 = nullptr;         // attn2 qk norms (widened)
        const float *ln2_w = nullptr, *ln2_b = nullptr;     // norm2 affine (widened)
    };

    float *upload_wide(const uint16_t *dev_bits, int64_t n, const std::string &name);
    std::vector<float> read_back_wide(const uint16_t *dev_bits, int64_t n, const char *fn);
    static bool ends_with(const std::string &s, const std::string &suf);
    const uint16_t *weight(const std::string &name) const;
    const float *gamma(const std::string &name) const;

    std::string path_;
    kernels::Act act_;
    std::unique_ptr<FafDevice> w_;
    WanDiTDims dims_;
    std::unordered_map<std::string, const uint16_t *> weights_;
    std::unordered_map<std::string, const float *> gammas_;
    std::vector<PerLayer> layers_;
    std::vector<DeviceBuffer<float>> widened_;
    DeviceBuffer<float> inv_freq_;      // [head_dim/2]: the 3-axis rope frequencies (t, h, w segments)
    DeviceBuffer<float> ln_ones_, ln_zeros_;  // layernorm_f32's affine for the affine-free norms
};

}  // namespace strix
