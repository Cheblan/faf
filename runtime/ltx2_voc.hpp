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

// Reusable scratch buffers for the LTX2VocoderWithBWE forward (all channels-last BF16). Sized to the
// pipeline peak by forward(); the pipeline is strictly sequential so every stage reuses the same pool.
struct VocScratch {
    void *A = nullptr;    // ping-pong activation
    void *B = nullptr;    // ping-pong activation
    void *R0 = nullptr;   // resnet-branch outputs (mean of 3)
    void *R1 = nullptr;
    void *R2 = nullptr;
    void *XT = nullptr;   // resnet antialias/conv scratch [L, C]
    void *XT2 = nullptr;
    void *UP = nullptr;   // antialias up intermediate [2L, C]
    void *col = nullptr;  // conv / upsampler unfold scratch
    void *z = nullptr;    // ConvTranspose1d zero-stuffed scratch [L*s, Cin]
    void *spec = nullptr; // STFT spec [frames, 514]
    void *logmel = nullptr; // per-channel log-mel [frames, 64]
};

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

    // ---- LTX2VocoderWithBWE forward ----

    // mel_cl: audio-VAE mel [Tm, 64, 2] BF16 channels-LAST on the device (the ltx2_avae decode output).
    // wav_cl: [3*Tm*160, 2] BF16 channels-LAST 48 kHz waveform on the device (the caller compares against
    // the golden's [1, 2, 3*Tm*160] after a host transpose). Tm = mel frames (golden: 69).
    void forward(const void *mel_cl, int64_t Tm, void *wav_cl, hipStream_t stream);

    // Scratch bytes the last call needed (for tooling / sizing checks).
    size_t last_scratch_bytes() const { return last_scratch_; }

private:
    kernels::Act act_;
    std::unique_ptr<FafDevice> w_;
    std::unordered_map<std::string, const uint16_t *> weights_;
    // Derived weights built host-side at load: the tap-flipped ConvTranspose1d GEMM weights
    // (derived_[wname] = [Cout, Cin*k] with W[co, ci*k+tap] = w[ci, co, k-1-tap]) and the recomputed
    // hann resampler filter. zero_bias_ is a zeroed buffer for the bias-less convs (conv_out, STFT basis).
    std::unordered_map<std::string, DeviceBuffer<uint16_t>> derived_;
    std::unordered_map<std::string, const uint16_t *> derived_ptr_;
    DeviceBuffer<uint16_t> zero_bias_;
    uint16_t *zero_bias_p_ = nullptr;

    // arena (grows on demand; 256 B aligned)
    std::unique_ptr<DeviceBuffer<uint8_t>> arena_;
    size_t arena_off_ = 0, last_scratch_ = 0;
    void arena_reset(size_t need);
    void *arena_alloc(size_t bytes);
    // Optional intermediate dump (set from LTX2_VOC_DEBUG in forward); no-op when empty.
    std::string dbg_dir_;
    void dump_dbg(const char *name, const void *ptr, int64_t elems, hipStream_t stream) const;

    const uint16_t *tensor(const std::string &name, std::vector<int64_t> shape) const;
    // Build the tap-flipped GEMM weight for a ConvTranspose1d upsampler [Cin, Cout, k] -> derived_[wname].
    void build_conv_transpose_weight(const std::string &wname);
    // Zero-pad a Conv1d weight [Cout, Cin, k] to [Cout, ld] (ld = K padded up to a multiple of 16) for the
    // BF16 WMMA GEMM's K%16==0 requirement -> derived_[wname].
    void build_padded_conv_weight(const std::string &wname);

    // ConvTranspose1d (upsampler): x [L, Cin] -> out [L*s, Cout]. wname [Cin, Cout, k] (flipped at load),
    // bname [Cout]. z [L*s, Cin] + col [L*s, Cin*k] reusable scratch. p = (k-s)//2; L_out = L*s.
    void conv_transpose1d(const void *x, int64_t L, int64_t Cin, int64_t Cout, int64_t k, int64_t s,
                          const std::string &wname, const std::string &bname, void *out, void *z, void *col,
                          hipStream_t stream);

    // AntiAliasAct1d = antialias_up(r2 k12) -> SnakeBeta -> antialias_down(r2 k12): x [L, C] -> out [L, C].
    // upf/dwf name the .faf [1,1,12] filters; aname/bname the snakebeta alpha/beta [C]. up [2L, C] scratch.
    void antialias_act(const void *x, int64_t L, int64_t C, const std::string &upf, const std::string &dwf,
                       const std::string &aname, const std::string &bname, void *up, void *out, hipStream_t stream);

    // One ResBlock (3 dilations 1/3/5, antialias snakebeta): out = x + sum_j delta_j. pre names the .faf
    // prefix ("vocoder.resnets.N"). XT/XT2 [L, C], UP [2L, C], col scratch.
    void resnet_block(const void *x, void *out, int64_t L, int64_t C, int64_t k, const std::string &pre, void *xt,
                      void *xt2, void *up, void *col, hipStream_t stream);

    // One upsample stage: ConvTranspose1d (Cin->Cout, stride s, kernel k) then the mean of the 3 ResBlocks
    // (resnets stage*3 .. stage*3+2). x [L, Cin] -> out [L*s, Cout]. r0/r1/r2 [L*s, Cout] scratch.
    void upsample_stage(const void *x, int64_t L, int64_t Cin, int64_t Cout, int64_t s, int64_t k, int64_t stage,
                        const std::string &prefix, const int64_t *resnet_ks, void *out, void *r0, void *r1, void *r2,
                        void *xt, void *xt2, void *up, void *col, void *z, hipStream_t stream);

    // The LTX2Vocoder body (conv_in + upsample stages + act_out + conv_out), shared by the main vocoder and
    // the BWE generator. x [L_in, Cin] -> out [L_out, out_ch]. prefix "vocoder" / "bwe_generator".
    void run_vocoder(const void *x, int64_t L_in, int64_t Cin, int64_t hidden, int64_t out_ch, int64_t n_up,
                     const int64_t *ups_s, const int64_t *ups_k, const int64_t *resnet_ks, const std::string &prefix,
                     void *out, VocScratch &sc, hipStream_t stream);

    // MelSTFT over the 2 channels of the 16 kHz waveform x [N, 2] -> bwe_in [N/80, 128] (c*64+m ordering).
    void mel_stft_bwe(const void *x, int64_t N, void *bwe_in, void *col, void *spec, void *logmel, hipStream_t stream);
};

}  // namespace strix
