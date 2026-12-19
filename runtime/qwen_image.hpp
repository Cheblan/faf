#pragma once

// The Qwen-Image-2.1 DiT inside the engine: one denoise step, txt2img, batch 1, BF16.
//
// The checkpoint's DiT tensors arrive bit-exact as BF16 rows (formats/convert_qwen_image.cpp,
// merged qkv [3*hidden, hidden] and gate_up [2*inter, hidden] layouts, verified tensor by tensor
// against the checkpoint with tools/verify_qwen_image.cpp); everything the forward reads is
// shape-checked here at load, so a file that isn't this DiT fails at construction, named. The
// dimensions come from the file's metadata + tensor shapes (the vision-tower pattern), and the
// norms are widened to FP32 here (the engine's convention: math FP32, activations in the
// activation dtype, one rounding where an op stores).
//
// Semantics (diffusers' QwenImage21Transformer2DModel, causal_condition=True):
//   - the joint sequence is [text prefix | target image]; text tokens advance the 3-axis rope
//     position on all axes, image tokens pin the frame axis at P and lay h/w on a zero-centred
//     grid (kernels/dit_rope.hpp);
//   - modulation carries two rows - the sampled t (target-image tokens) and t=0 (text tokens) -
//     so each stream shares one scale/gate vector per leg (kernels/dit_adaln.hpp);
//   - step 0 ("extract") runs the whole joint sequence, caches each layer's post-rope prefix
//     K/V, and the image rows attend to prefix + their own block (pixtral_vision_attn_split);
//     steps 1+ ("cached") run the image rows only against the cached prefix (the text stream is
//     step-independent, which is what makes the cache valid);
//   - out: norm_out (scale-only adaLN) -> proj_out on the image rows -> the predicted velocity.
//
// The timestep schedule, text encoding and VAE decode live one layer up (serve/gen_backend): this
// class takes t in [0, 1] and returns the noise prediction. Scratch and the KV cache are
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

// Everything the file's shapes + metadata imply that the forward needs, checked at load.
struct QwenImageDims {
    int64_t hidden = 0;     // 4096
    int64_t heads = 0;      // 32 (MHA: Hq == Hk)
    int64_t head_dim = 128; // rope + attention head dim
    int64_t inter = 0;      // 12288 (mlp_ratio 3)
    int64_t layers = 0;     // 32
    int64_t in_ch = 0;      // 64 (4 latent channels x 2x2 patch pack)
    int64_t t_dim = 256;    // sinusoidal timestep width
    float eps = 1e-6f;
    int64_t rope_a0 = 8, rope_a1 = 28;  // axis-0/1 frequency-pair counts (axes 16/56/56)
    float rope_theta = 10000.0f;
};

// One denoise step's I/O (activation dtype throughout). extract = the request's first step:
// txt_emb [txt_len, hidden] is consumed and the prefix K/V is written to the cache. Later steps:
// txt_len = 0, txt_emb unused, the cache is read. noise_pred [grid_h * grid_w, in_ch].
struct QwenImageStep {
    const void *latents = nullptr;   // [grid_h * grid_w, in_ch]: the noisy latents
    const void *txt_emb = nullptr;   // [txt_len, hidden]: text-encoder embeddings (extract only)
    int64_t txt_len = 0;             // prefix length (> 0 only when extracting)
    float timestep = 0.0f;           // t in [0, 1] (the pipeline's t / 1000)
    void *noise_pred = nullptr;      // [grid_h * grid_w, in_ch]: out
};

// The per-request prefix K/V cache: per layer, k and v [cap, hidden], cap = txt_len + L_img.
// Allocated per request (the cache dies with it); ensure() reallocates on a size change.
struct QwenImageKVCache {
    std::vector<DeviceBuffer<uint8_t>> k, v;
    int64_t cap_ = 0, prefix_ = 0, l_img_ = 0;

    void ensure(const class QwenImageDiT &V, int64_t grid_h, int64_t grid_w, int64_t prefix);
};

// Scratch pointers for one forward (the caller owns the memory - the tower pattern). Every
// buffer is distinct; the kernels' in-place rules are stricter than the sizes need.
struct QwenImageScratch {
    void *x = nullptr;         // [rows, hidden]: the persistent stream
    void *ln = nullptr;        // [rows, hidden]: norm / modulate scratch
    void *qkv = nullptr;       // [rows, 3 * hidden]
    void *attn = nullptr;      // [rows, hidden]: attention output
    void *proj = nullptr;      // [rows, hidden]: to_out / mlp_out output
    void *gu = nullptr;        // [rows, 2 * inter]: gate_up output
    void *h = nullptr;         // [rows, inter]: swiglu output
    void *txt_normed = nullptr;  // [prefix, hidden]: txt_in scratch (extract only)
    void *temb1 = nullptr;     // [2, hidden]
    void *temb2 = nullptr;     // [2, hidden] (becomes silu(temb))
    void *mod = nullptr;       // [2, 4 * hidden]: the shared modulation table
    void *no_scale = nullptr;  // [2, hidden]: norm_out's scale
    void *sin_emb = nullptr;   // [2, t_dim]: the uploaded sinusoidal rows
    int64_t *pos3 = nullptr;   // [rows, 3]: the uploaded rope positions
};

struct QwenImageScratchBytes {
    int64_t rows = 0, prefix = 0, l_img = 0;
    size_t x = 0, ln = 0, qkv = 0, attn = 0, proj = 0, gu = 0, h = 0, txt_normed = 0;
    size_t temb1 = 0, temb2 = 0, mod = 0, no_scale = 0, sin_emb = 0;  // elements
    size_t pos3 = 0;                                                  // int64 elements
    size_t kv_layer = 0;                                             // elements per k (and v) per layer
};

struct QwenImageScratchBuffers {
    DeviceBuffer<uint8_t> x, ln, qkv, attn, proj, gu, h, txt_normed;
    DeviceBuffer<uint8_t> temb1, temb2, mod, no_scale, sin_emb;
    DeviceBuffer<int64_t> pos3;
    int64_t rows_ = 0;

    void ensure(const QwenImageDiT &V, int64_t grid_h, int64_t grid_w, int64_t prefix);
    QwenImageScratch scratch() const {
        return {x.get(),          ln.get(),      qkv.get(),       attn.get(),  proj.get(),
                gu.get(),         h.get(),       txt_normed.get(), temb1.get(), temb2.get(),
                mod.get(),        no_scale.get(), sin_emb.get(),  pos3.get()};
    }
};

class QwenImageDiT {
public:
    // path: a qwen_image_dit.faf from convert_qwen_image's BF16 pass. Loads the whole file to the
    // device (FafDevice) and shape-checks every tensor the forward reads, naming the first miss.
    explicit QwenImageDiT(const std::string &path, kernels::Act act = kernels::Act::BF16);

    const QwenImageDims &dims() const { return dims_; }
    kernels::Act act() const { return act_; }
    const std::string &path() const { return path_; }

    // Element counts for one forward; `full` = the extract step (the joint sequence), else the
    // image-only cached steps.
    QwenImageScratchBytes scratch_bytes(int64_t grid_h, int64_t grid_w, int64_t prefix, bool full) const;

    // One denoise step. extract writes the cache's prefix rows; !extract reads them (the cache
    // must hold this request's prefix - same txt_len and grid as the extract step). The stream is
    // synchronized by the caller.
    void forward(const QwenImageStep &step, int64_t grid_h, int64_t grid_w, bool extract,
                 const QwenImageKVCache &cache, const QwenImageScratch &scratch, hipStream_t stream) const;

private:
    struct PerLayer {
        const uint16_t *qkv = nullptr, *to_out = nullptr, *gate_up = nullptr, *mlp_out = nullptr;
        const float *norm_q = nullptr, *norm_k = nullptr;  // widened FP32, kept alive
    };

    // BF16 file tensor -> device FP32, kept alive (the vision tower's pattern).
    float *upload_wide(const std::string &name, int64_t n);
    std::vector<float> read_back_wide(const uint16_t *dev_bits, int64_t n, const char *fn);

    std::string path_;
    kernels::Act act_;
    std::unique_ptr<FafDevice> w_;
    QwenImageDims dims_;
    // global weights
    const uint16_t *img_in_w_ = nullptr, *txt_in_w_ = nullptr, *txt_out_w_ = nullptr;
    const uint16_t *t1_w_ = nullptr, *t2_w_ = nullptr, *mod_w_ = nullptr, *no_w_ = nullptr, *po_w_ = nullptr;
    const float *text_norm_w_ = nullptr;  // rmsnorm_zc: the file stores scale-1, (1+w) = scale
    std::vector<PerLayer> layers_;
    std::vector<DeviceBuffer<float>> widened_;  // every widened norm, kept alive
    DeviceBuffer<float> inv_freq_;              // [head_dim/2]: the 3-axis rope frequencies
    DeviceBuffer<float> ln_ones_, ln_zeros_;    // layernorm_f32's affine (the DiT's LNs are affine-free)
};

}  // namespace strix
