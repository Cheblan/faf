#pragma once

// The LTX-2.5 text connector inside the engine: the packed per-layer text-encoder hidden states
// [seq, caption_channels * 49] -> the per-modality video [seq, 4096] / audio [seq, 2048] cross-attn
// tokens the DiT consumes. Mirrors diffusers 0.44.0.dev0 LTX2TextConnectors (per_modality_projections
// = True, the LTX-2.3+ path) op-for-op at BF16 (FP32 math inside each kernel, one rounding at the
// store - the same contract as runtime/ltx2_gen.cpp).
//
// Per forward (batch 1), mirroring LTX2TextConnectors.forward:
//   - per_token_rms_norm on the 4D [seq, 3840, 49] view of the packed input (variance over the 3840
//     dim, eps 1e-6, no affine), flatten, zero the masked (padding) rows;
//   - per-modality rescale: video *= sqrt(4096/3840), audio *= sqrt(2048/3840), then the biased
//     Linear projections video_text_proj_in [4096, 188160] / audio_text_proj_in [2048, 188160];
//   - per modality, LTX2ConnectorTransformer1d: learnable registers (128) replace the padded tail
//     (valid tokens stable-argsort to the front in original order, tail <- registers tiled by
//     absolute position), the attention mask is then overwritten with all-zeros (full attention),
//     split-RoPE (theta 1e4, base_seq_len 4096, double-precision freqs) is computed once on the
//     host, and 8 blocks run: RMSNorm(affine-free) -> gated attention (full-dim QK-RMSNorm +
//     split rope + per-head 2*sigmoid gate) -> residual; RMSNorm(affine-free) -> FF
//     (Linear -> gelu_tanh -> Linear, both biased) -> residual; then norm_out (affine-free);
//   - the video output is multiplied by the binary mask, which the register path makes all-ones
//     (the returned mask is the all-zeros additive mask binarized), so the tokens are unmasked.
//
// The split-RoPE rotation matches kernels::ltx2_rope_split (verified against the reference's
// apply_split_rotary_emb): with r = hd/2, out[:r] = x[:r]*cos - x[r:]*sin, out[r:] = x[r:]*cos +
// x[:r]*sin. The connector's cos/sin come from LTX2RotaryPosEmbed1d (rope_type "split"): head h
// takes the contiguous slice [h*per, (h+1)*per) (per = hd/2) of the freqs vector
//   freqs_vec[i] = theta^(i / (dim/2 - 1)) * pi/2   (float64 -> float32),
//   angle[s, i]  = (2 * s / base_seq_len - 1) * freqs_vec[i]   (float32),
// stored [seq, heads, hd/2] FP32 (the reference's [B, H, T, D/2] after swapaxes, batch 1).
//
// Weights are BF16 rows in ltx2_conn.faf under their as-is diffusers names
// (video_text_proj_in.*, video_connector.transformer_blocks.{i}.attn1.*, ...). The affine-free
// norms (norm1/norm2/norm_out, elementwise_affine=False) ship no weight - the engine uses zero
// gains. The QK norms (norm_q/norm_k, elementwise_affine=True) are widened to FP32 (engine
// convention: rmsnorm_standard applies the raw gain).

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

struct Ltx2ConnDims {
    int64_t caption_channels = 0;  // 3840
    int64_t proj_factor = 0;      // 49 (text_proj_in_factor)
    int64_t packed = 0;           // caption_channels * proj_factor = 188160
    int64_t vdim = 0;             // 4096 (video_hidden_dim)
    int64_t adim = 0;             // 2048 (audio_hidden_dim)
    int64_t vheads = 0;           // 32
    int64_t vhd = 0;              // 128
    int64_t aheads = 0;           // 32
    int64_t ahd = 0;              // 64
    int64_t layers = 0;           // 8
    int64_t registers = 0;        // 128 (learnable_registers)
    double theta = 10000.0;
    int64_t base_seq_len = 4096;
    float eps = 1e-6f;
    double video_scale = 0.0;  // sqrt(vdim / caption_channels)
    double audio_scale = 0.0;  // sqrt(adim / caption_channels)
};

struct Ltx2ConnInput {
    const void *pe = nullptr;    // [seq, packed] BF16 packed TE hidden states (stack(dim=-1).flatten)
    const float *mask = nullptr;  // [seq] HOST fp32 binary (1 = valid token, 0 = padding); null = all valid.
                                  // The engine uploads it to the device (per-token norm masking) and reads
                                  // it on the host to build the register-gather order.
    int64_t seq = 0;
    void *vt_out = nullptr;  // [seq, vdim] BF16 video-stream text tokens
    void *at_out = nullptr;  // [seq, adim] BF16 audio-stream text tokens
    float *amask_out = nullptr;  // [seq] device fp32 binary mask (all ones on the register path); optional
    hipStream_t stream = nullptr;
};

class Ltx2Conn {
  public:
    // path: an ltx2_conn.faf from convert_ltx2's as-is copy. Loads the whole file to the device
    // (FafDevice) and shape-checks every tensor the forward reads, naming the first miss.
    explicit Ltx2Conn(const std::string &faf, kernels::Act act = kernels::Act::BF16);

    const Ltx2ConnDims &dims() const { return d_; }
    kernels::Act act() const { return act_; }

    void forward(const Ltx2ConnInput &in);

  private:
    struct BlockW {
        const uint16_t *q = nullptr, *qb = nullptr;
        const uint16_t *k = nullptr, *kb = nullptr;
        const uint16_t *v = nullptr, *vb = nullptr;
        const float *nq = nullptr, *nk = nullptr;  // widened FP32 QK-norm gains [dim]
        const uint16_t *gate = nullptr, *gateb = nullptr;  // [heads, dim] + [heads]
        const uint16_t *out = nullptr, *outb = nullptr;    // [dim, dim] + [dim]
        const uint16_t *ff1 = nullptr, *ff1b = nullptr;    // [4*dim, dim] + [4*dim]
        const uint16_t *ff2 = nullptr, *ff2b = nullptr;    // [dim, 4*dim] + [dim]
    };

    const uint16_t *tensor(const std::string &name, std::vector<int64_t> shape) const;
    float *upload_norm(const std::string &name, int64_t n);  // bf16 gain -> widened FP32 device buffer

    // Build the connector split-RoPE cos/sin [seq, heads, hd/2] FP32 (host, double-precision freqs).
    void build_rope(int64_t seq, int64_t dim, int64_t heads, int64_t hd, std::vector<float> &cos,
                    std::vector<float> &sin) const;

    kernels::Act act_ = kernels::Act::BF16;
    std::unique_ptr<FafDevice> w_;
    Ltx2ConnDims d_;

    const uint16_t *vproj_w_ = nullptr, *vproj_b_ = nullptr;  // video_text_proj_in [vdim, packed]
    const uint16_t *aproj_w_ = nullptr, *aproj_b_ = nullptr;  // audio_text_proj_in [adim, packed]
    const uint16_t *vreg_ = nullptr;                          // video_connector.learnable_registers [regs, vdim]
    const uint16_t *areg_ = nullptr;                          // audio_connector.learnable_registers [regs, adim]
    std::vector<BlockW> vblocks_, ablocks_;
    std::vector<DeviceBuffer<float>> norm_bufs_;  // widened QK-norm gains (keep alive)
    DeviceBuffer<float> zero_buf_;                // affine-free norm zero gain [max(vdim, adim)]
    float *zero_ = nullptr;

    // scratch: one growing device arena, reset and bump-allocated per forward
    std::unique_ptr<DeviceBuffer<uint8_t>> arena_;
    size_t arena_off_ = 0;
    void arena_reset(size_t need);
    void *sb(size_t bytes);  // bump-allocate `bytes` (256-aligned) from the arena
};

}  // namespace strix
