#pragma once

// The Wan2.2-TI2V-5B UMT5-XXL text encoder (UMT5EncoderModel) inside the engine: one encode of a
// tokenized prompt to its [seq, 4096] embedding, batch 1, BF16. This is the piece that turns a prompt's
// token ids into the text embedding the Wan DiT consumes as cross-attention context (the DiT's own
// text projection is part of the DiT, not here). The encoder is a 24-layer UMT5: shared word embedding,
// per-block pre-norm self-attention with a binned relative-position bias added to the unscaled q·k
// scores, and a pre-norm gated GEGLU FFN, closed by a final RMSNorm.
//
// The checkpoint's UMT5 tensors arrive as BF16 rows (formats/convert_wan.cpp copies them verbatim;
// names as-is: shared.weight, encoder.block.{i}.layer.{0,1}.*, encoder.final_layer_norm.weight). The
// layer-norm / final-norm weights are widened to FP32 here (rmsnorm_standard wants FP32); the
// relative_attention_bias [32, heads] stays BF16 (the attention kernel indexes it). Math is FP32 per
// stage, activations BF16, one rounding where an op stores.
//
// The relative-position bucket matrix is a host-side integer function of the sequence length (it does
// not depend on the weights), so encode() computes it for the given seq and uploads it; every layer's
// attention kernel then gathers its own bias from it. The caller synchronizes the stream, not here.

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

struct WanTxtDims {
    int64_t d_model = 4096;
    int64_t d_ff = 10240;
    int64_t d_kv = 64;
    int64_t heads = 64;
    int64_t layers = 24;
    int64_t vocab = 256384;
    int64_t num_buckets = 32;
    int64_t max_distance = 128;
    float eps = 1e-6f;
};

class WanTxt {
public:
    explicit WanTxt(const std::string &path, kernels::Act act);

    // Encode token_ids [seq] (host int32) with attention_mask [seq] (host int32, 1 valid / 0 pad) to the
    // embedding out [seq, d_model] (device BF16). mask_eff and the bucket matrix are derived here.
    void encode(const int32_t *token_ids, const int32_t *attention_mask, int64_t seq, void *out,
                hipStream_t stream) const;

    const WanTxtDims &dims() const { return dims_; }

private:
    struct PerLayer {
        const float *ln_attn = nullptr;  // layer.0.layer_norm.weight (FP32)
        const float *ln_ff = nullptr;    // layer.1.layer_norm.weight (FP32)
        const uint16_t *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr;
        const uint16_t *rel_bias = nullptr;  // SelfAttention.relative_attention_bias.weight [num_buckets, heads]
        const uint16_t *wi0 = nullptr, *wi1 = nullptr, *wo = nullptr;
    };

    std::string path_;
    kernels::Act act_;
    WanTxtDims dims_;
    std::unique_ptr<FafDevice> w_;
    std::unordered_map<std::string, const uint16_t *> weights_;
    std::unordered_map<std::string, const float *> gammas_;
    std::vector<DeviceBuffer<float>> widened_;
    DeviceBuffer<uint16_t> zero_bias_;  // [max N] BF16 zeros: the UMT5 linears have no bias
    const uint16_t *embed_ = nullptr;
    const float *final_ln_ = nullptr;
    std::vector<PerLayer> layers_;

    const uint16_t *weight(const std::string &name) const;
    const float *gamma(const std::string &name) const;
    float *upload_wide(const uint16_t *dev_bits, int64_t n, const std::string &name);
    static std::vector<float> read_back_wide(const uint16_t *dev_bits, int64_t n, const char *fn);
    static int32_t relative_position_bucket(int64_t rel_pos, int64_t num_buckets, int64_t max_distance);
};

}  // namespace strix
