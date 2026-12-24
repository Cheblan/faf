#pragma once

// The FLUX.2 (klein) DiT inside the engine: one denoise step + the 4-step rectified-flow sampler,
// txt2img, batch 1, BF16. Mirrors runtime/qwen_image.{hpp,cpp} (same kernel set: linear WMMA,
// layernorm, RMSNorm+rope, the pixtral attention) with FLUX.2's own block math
// (diffusers 0.43.0 Flux2Transformer2DModel, validated tensor-by-tensor by formats/convert_flux2.cpp).
//
// Semantics (pipeline_flux2_klein.py + transformer_flux2.py):
//   - the joint sequence is [text | image]: context_embedder [12288 -> 4096] on the Flux2Txt
//     conditioning (the [n, 3*4096] row-major embedding), x_embedder [128 -> 4096] on the packed
//     noisy latents (row = h2*W2 + w2, bn-normalized - the VAE's patchified layout);
//   - 4-axis RoPE (32,32,32,32, theta 2000) over ids (T, H, W, L): text tokens (0,0,0,l), image
//     tokens (0,h,w,0). The pair order is the reference's [T | H | W | L] (Flux2PosEmbed cats the
//     axes in ids order); the T axis sits at 0 for every token, so its 16 pairs are the identity
//     (zero frequencies). The engine feeds dit_norm_rope a0 = T+H pairs, a1 = W pairs with
//     inv_freq = [0 x16 (T) | H | W | L] - axis0 carries the identity + H pairs sharing
//     pos3[0] = the H position; axis1 = W, axis2 = L; pos3 = (H, W, L) per row;
//   - the timestep enters as t/1000 (sigma); the model re-multiplies by 1000 through two bf16
//     roundings (emulated bit-for-bit), then the 256-wide sinusoid (cos|sin, max_period 10000,
//     downscale_freq_shift 0) -> two bias-free linears -> temb; silu(temb) feeds every modulation
//     head: double img/txt [24576] = 2 sets of (shift, scale, gate), single [12288] = 1 set,
//     norm_out.linear [8192] = (scale | shift) (AdaLayerNormContinuous chunks scale first);
//   - double blocks: per-stream LN -> adaLN (1+scale)*x + shift -> per-stream qkv (attn.qkv for
//     img, attn.add_qkv for txt) -> per-stream QK-RMSNorm (norm_q/norm_k vs norm_added_q/k) ->
//     rope -> FULL joint attention -> to_out (img) / to_add_out (txt) -> plain gate residual
//     (no tanh) -> per-stream LN+adaLN -> per-stream SwiGLU FF (ff / ff_context);
//   - single blocks (24, ViT-22B-parallel): shared LN+adaLN over the joint stream -> fused
//     to_qkv_mlp_proj [36864] = [q|k|v|gate|up] -> QK-norm + rope -> full attention into the
//     [attn|mlp] cat buffer (swiglu_strided writes the mlp half in place) -> to_out [4096,16384]
//     -> gate residual;
//   - out: norm_out (LN -> (1+scale)*x + shift) -> proj_out [128, 4096] -> the velocity.
//
// Sampler: the distilled 4-step schedule (FlowMatchEulerDiscreteScheduler, use_dynamic_shifting,
// exponential time shift): sigmas = linspace(1, 1/4, 4) shifted by mu = compute_empirical_mu
// (image_seq_len, num_steps), Euler x <- x + (sigma' - sigma) * v with the reference's exact
// rounding chain (bf16(dt*v), then one bf16 rounding of the sum). guidance_scale is ignored for
// the distilled model - no CFG, single batch, no negative pass.
//
// Weights arrive bit-exact as BF16 rows in flux2_dit.faf; everything the forward reads is
// shape-checked at load. Norms are widened to FP32 (the engine convention). Scratch is
// caller-owned (the tower pattern); the stream is synchronized by the caller, not here.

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

struct Flux2GenDims {
    int64_t hidden = 0;         // 4096
    int64_t heads = 0;          // 32
    int64_t head_dim = 128;     // rope + attention head dim
    int64_t inter = 0;          // 12288 (mlp_ratio 3)
    int64_t double_layers = 0;  // 8
    int64_t single_layers = 0;  // 24
    int64_t in_ch = 0;          // 128 (the VAE's patchified latent channels)
    int64_t joint_dim = 0;      // 12288 (context_embedder's input = 3 x 4096 Flux2Txt taps)
    int64_t t_dim = 256;        // sinusoidal timestep width
    int64_t axes[4] = {32, 32, 32, 32};
    float eps = 1e-6f;
    float rope_theta = 2000.0f;
};

// One denoise step (activation dtype throughout). timestep = sigma in [0, 1] (the pipeline's
// t/1000 == the shifted sigma; the model multiplies by 1000 internally).
struct Flux2GenStep {
    const void *latents = nullptr;   // [grid_h * grid_w, in_ch]: the noisy latents (packed)
    const void *txt_emb = nullptr;   // [txt_len, joint_dim]: the Flux2Txt conditioning
    int64_t txt_len = 0;
    float timestep = 0.0f;
    void *noise_pred = nullptr;      // [grid_h * grid_w, in_ch]: out
};

struct Flux2GenOptions {
    int64_t num_steps = 4;
    uint64_t seed = 0;  // the house N(0,1) init; ignored when latents_init is set
    // Packed initial latents [grid_h * grid_w, in_ch] BF16 (host). Set for parity runs that must
    // start from the reference's exact noise (torch's randn), else generate() draws its own.
    const std::vector<uint16_t> *latents_init = nullptr;
};

// Scratch pointers for one forward (the caller owns the memory - the tower pattern).
struct Flux2Scratch {
    void *x = nullptr;         // [rows, hidden]: the persistent joint stream ([txt | img])
    void *ln = nullptr;        // [rows, hidden]: norm / adaLN scratch
    void *attn = nullptr;      // [rows, hidden]: attention output
    void *proj = nullptr;      // [rows, hidden]: to_out / ff output
    void *qkv = nullptr;       // [rows, 3 * hidden]: the double blocks' joint qkv
    void *gu = nullptr;        // [rows, 2 * inter]: the double blocks' gate_up
    void *h = nullptr;         // [rows, inter]: the double blocks' swiglu output
    void *qkvm = nullptr;      // [rows, 3 * hidden + 2 * inter]: the single blocks' fused qkv+mlp
    void *cat = nullptr;       // [rows, hidden + inter]: the single blocks' [attn | mlp] to_out input
    void *temb1 = nullptr;     // [hidden]
    void *temb2 = nullptr;     // [hidden] (becomes silu(temb))
    void *mod_img = nullptr;   // [6 * hidden]: (shift|scale|gate) x 2, the img stream
    void *mod_txt = nullptr;   // [6 * hidden]: the txt stream
    void *mod_single = nullptr;  // [3 * hidden]: (shift|scale|gate)
    void *no_scale = nullptr;    // [2 * hidden]: norm_out's (scale | shift)
    void *sin_emb = nullptr;   // [t_dim]: the uploaded sinusoidal row
    int64_t *pos3 = nullptr;   // [rows, 3]: the uploaded rope positions (H, W, L)
};

struct Flux2ScratchBuffers {
    DeviceBuffer<uint8_t> x, ln, attn, proj, qkv, gu, h, qkvm, cat;
    DeviceBuffer<uint8_t> temb1, temb2, mod_img, mod_txt, mod_single, no_scale, sin_emb;
    DeviceBuffer<int64_t> pos3;
    int64_t rows_ = 0;

    void ensure(const class Flux2Gen &V, int64_t rows);
    Flux2Scratch scratch() const {
        return {x.get(),      ln.get(),     attn.get(),   proj.get(),    qkv.get(),  gu.get(),
                h.get(),      qkvm.get(),   cat.get(),    temb1.get(),   temb2.get(),
                mod_img.get(), mod_txt.get(), mod_single.get(), no_scale.get(), sin_emb.get(),
                pos3.get()};
    }
};

class Flux2Gen {
public:
    // path: a flux2_dit.faf from convert_flux2's BF16 pass. Loads the whole file to the device
    // (FafDevice) and shape-checks every tensor the forward reads, naming the first miss.
    explicit Flux2Gen(const std::string &path, kernels::Act act = kernels::Act::BF16);

    const Flux2GenDims &dims() const { return dims_; }
    kernels::Act act() const { return act_; }
    const std::string &path() const { return path_; }

    // One denoise step. The stream is synchronized by the caller.
    void forward(const Flux2GenStep &step, int64_t grid_h, int64_t grid_w, const Flux2Scratch &scratch,
                 hipStream_t stream) const;

    // The full rectified-flow denoise: emb_dev [txt_len, joint_dim] (device, BF16 - the Flux2Txt
    // output) -> the final packed latents (host BF16 [grid_h * grid_w, in_ch], after num_steps
    // Euler steps from opt's noise). The stream is synchronized by the caller.
    std::vector<uint16_t> generate(const void *emb_dev, int64_t txt_len, int64_t grid_h, int64_t grid_w,
                                   const Flux2GenOptions &opt, hipStream_t stream) const;

private:
    struct PerDouble {
        const uint16_t *qkv = nullptr, *add_qkv = nullptr, *to_out = nullptr, *to_add_out = nullptr;
        const uint16_t *ff_in = nullptr, *ff_out = nullptr, *ffc_in = nullptr, *ffc_out = nullptr;
        const float *norm_q = nullptr, *norm_k = nullptr, *norm_added_q = nullptr, *norm_added_k = nullptr;
    };
    struct PerSingle {
        const uint16_t *qkv_mlp = nullptr, *to_out = nullptr;
        const float *norm_q = nullptr, *norm_k = nullptr;
    };

    float *upload_wide(const std::string &name, int64_t n);
    std::vector<float> read_back_wide(const uint16_t *dev_bits, int64_t n, const char *fn);

    std::string path_;
    kernels::Act act_;
    std::unique_ptr<FafDevice> w_;
    Flux2GenDims dims_;
    // global weights
    const uint16_t *x_in_w_ = nullptr, *ctx_w_ = nullptr, *po_w_ = nullptr, *no_w_ = nullptr;
    const uint16_t *mod_img_w_ = nullptr, *mod_txt_w_ = nullptr, *mod_single_w_ = nullptr;
    const uint16_t *t1_w_ = nullptr, *t2_w_ = nullptr;
    std::vector<PerDouble> doubles_;
    std::vector<PerSingle> singles_;
    std::vector<DeviceBuffer<float>> widened_;  // every widened norm, kept alive
    DeviceBuffer<float> inv_freq_;              // [head_dim/2]: the 4-axis rope frequencies (T dropped)
    DeviceBuffer<float> ln_ones_, ln_zeros_;    // layernorm_f32's affine (the DiT's LNs are affine-free)
};

// ---- the distilled schedule (pipeline_flux2_klein.py step 6 + FlowMatchEulerDiscreteScheduler).

// The Euler update generate() applies per step (also exposed for the parity tool's step loop):
// x <- bf16(f32(x) + bf16(dt * v)) - the reference's rounding chain (scheduler.step upcasts the
// sample to FP32; the 0-dim fp32 dt does not promote the BF16 velocity, so dt*v rounds once, then
// the sum rounds once more). x and v are [n] BF16; v is not modified.
void flux2_euler_update(std::vector<uint16_t> &x, const std::vector<uint16_t> &v, float dt);

// compute_empirical_mu(image_seq_len, num_steps): the piecewise-linear mu of the pipeline.
double flux2_compute_empirical_mu(int64_t image_seq_len, int64_t num_steps);

// The sigmas the scheduler steps through: [num_steps + 1] fp32 values (sigmas[num_steps] == 0),
// linspace(1, 1/num_steps, num_steps) then the exponential dynamic shift
// s' = e^mu / (e^mu + (1/s - 1)), the reference's fp32 op order included.
std::vector<float> flux2_flow_schedule(int64_t num_steps, int64_t image_seq_len);

}  // namespace strix
