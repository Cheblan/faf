#pragma once

// The LTX-2.5 vocoder (LTX2VocoderWithBWE) inside the engine: mel spectrogram -> waveform, batch 1,
// BF16. Mirrors diffusers 0.44.0.dev0 LTX2VocoderWithBWE, validated tensor-by-tensor by
// formats/convert_ltx2.cpp's as-is copy into ltx2_voc.faf.
//
// Structure (channels-LAST [L, C] BF16 throughout, FP32 math, one rounding at the store). The diffusers
// module is channels-first [B, C, L]; the runtime transposes at the boundaries. The full path:
//   stage-1 LTX2Vocoder: mel [B,2,Tm,64] -> transpose+flatten -> conv_in(128->1536 k7)
//     -> 6x [ConvTranspose1d upsample + mean of 3 ResBlocks] -> act_out(AntiAlias SnakeBeta)
//     -> conv_out(24->2 k7)  => 16 kHz waveform
//   -> pad to hop multiple -> MelSTFT -> BWE LTX2Vocoder (same shape, 512 hidden) -> + resampler skip
//     -> clamp [-1,1]  => 48 kHz waveform.
//
// Building blocks (kernels/ltx2_voc.hpp + the trunk):
//   - Conv1d (dilated, padding="same"): kernels::im2col_1d + vision_linear_bias. p = (k-1)*d/2.
//   - SnakeBeta: kernels::snakebeta.
//   - ConvTranspose1d / UpSample1d / DownSample1d (antialias): TODO kernels.
//   - MelSTFT (causal STFT): TODO.
//
// Weights are BF16 rows in ltx2_voc.faf under their as-is diffusers names (vocoder.*, bwe_generator.*,
// mel_stft.*).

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

class Ltx2Voc {
public:
    // Loads ltx2_voc.faf to the device. act must be BF16.
    explicit Ltx2Voc(const std::string &faf, kernels::Act act);

    // ---- building blocks (channels-last [L, C] BF16) ----

    // Conv1d (dilated, padding="same"): x [L, Cin] -> out [L, Cout]. p = (k-1)*d/2. wname names the
    // .faf weight [Cout, Cin, k] (consumed verbatim reshaped to [Cout, Cin*k]); bname the bias [Cout].
    // col [L, ld] is reusable scratch (ld = Cin*k padded up to a multiple of 16 for the BF16 GEMM).
    void conv1d(const void *x, int64_t L, int64_t Cin, int64_t Cout, int64_t k, int64_t d,
                const std::string &wname, const std::string &bname, void *out, void *col, hipStream_t stream);

    // SnakeBeta over a flat channels-last buffer: out = x + sin(x*exp(alpha))^2 / (exp(beta)+eps).
    // alpha/beta are [C] .faf tensors (logscale).
    void snakebeta(const void *x, const std::string &aname, const std::string &bname, void *out, int64_t n,
                   int64_t C, hipStream_t stream);

    // Scratch bytes the last call needed (for tooling / sizing checks).
    size_t last_scratch_bytes() const { return last_scratch_; }

private:
    kernels::Act act_;
    std::unique_ptr<FafDevice> w_;
    std::unordered_map<std::string, const uint16_t *> weights_;

    // arena (grows on demand; 256 B aligned)
    std::unique_ptr<DeviceBuffer<uint8_t>> arena_;
    size_t arena_off_ = 0, last_scratch_ = 0;
    void arena_reset(size_t need);
    void *arena_alloc(size_t bytes);

    const uint16_t *tensor(const std::string &name, std::vector<int64_t> shape) const;
};

}  // namespace strix
