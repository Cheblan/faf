// LTX-2.5 audio conv-VAE decoder runtime. See runtime/ltx2_avae.hpp for the structure + semantics.
//
// Mirrors diffusers AutoencoderKLLTX2Audio's decoder (norm_type="pixel", causality_axis="height",
// mid_block_add_attention=false, no temb). The causal k3 conv is kernels::im2col_2d_causal_h +
// vision_linear_bias; the 1x1 nin_shortcut is a pointwise vision_linear_bias; the upsample is
// kernels::nearest2x + a causal conv + a contiguous crop of the first H row; the pixel norm is a
// gain-free RMS over the channel axis (eps 1e-6) via rmsnorm_standard with w = ones.
//
// Scratch: the pipeline is strictly sequential, so decode() allocates ONE fixed pool of reusable
// buffers (activation ping-pong/scratch + col) sized to the pipeline peak; nothing is freed mid-decode.

#include "runtime/ltx2_avae.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/dit_adaln.hpp"  // act_silu
#include "kernels/ltx2_dit.hpp"   // ltx2_add
#include "kernels/norm.hpp"       // rmsnorm_standard
#include "kernels/vision.hpp"     // vision_linear_bias
#include "kernels/wan_vae.hpp"    // im2col_2d_causal_h, nearest2x

#include <algorithm>
#include <cstring>

namespace strix {

// ---------------------------------------------------------------- load

const uint16_t *Ltx2Avae::tensor(const std::string &name, std::vector<int64_t> shape) const {
    return w_->bf16(name, std::move(shape));
}

void Ltx2Avae::arena_reset(size_t need) {
    need = need + need / 2 + (1u << 20);
    if (!arena_ || arena_->size() < need) {
        size_t cap = std::max(need, arena_ ? arena_->size() * 2 : (size_t)1 << 22);
        arena_ = std::make_unique<DeviceBuffer<uint8_t>>(cap, "ltx2 avae scratch");
    }
    arena_off_ = 0;
}

void *Ltx2Avae::arena_alloc(size_t bytes) {
    arena_off_ = (arena_off_ + 255) & ~(size_t)255;
    STRIX_CHECK(arena_off_ + bytes <= arena_->size(), "Ltx2Avae: scratch overflow (want ", bytes, " B, cap ",
                arena_->size(), " B)");
    void *p = arena_->get() + arena_off_;
    arena_off_ += bytes;
    return p;
}

Ltx2Avae::Ltx2Avae(const std::string &faf, kernels::Act act) : act_(act) {
    const char *fn = "Ltx2Avae::Ltx2Avae";
    STRIX_CHECK(act == kernels::Act::BF16, fn, ": only BF16 is supported, got ", kernels::act_name(act));
    w_ = std::make_unique<FafDevice>(faf, 8);
    const FafFile &f = w_->file();
    const auto &T = [&](const std::string &n) -> const FafTensor & { return f.get(n); };

    // Load every decoder.* tensor (weights + biases) verbatim as BF16.
    for (const auto &t : f.tensors()) {
        if (t.name.rfind("decoder.", 0) != 0) continue;
        STRIX_CHECK(t.encoding == FafEncoding::BF16, fn, ": ", t.name, " is not BF16");
        weights_[t.name] = tensor(t.name, t.shape);
    }

    // Verify the fixed decoder structure against the weight shapes (channels-first Conv2d [Cout, Cin, 3, 3]).
    auto chk = [&](const char *name, int64_t d0, int64_t d1) {
        const FafTensor &t = T(name);
        STRIX_CHECK(t.shape.size() == 4 && t.shape[0] == d0 && t.shape[1] == d1, fn, ": ", name, " shape [", d0,
                    ", ", d1, ", 3, 3] got rank ", t.shape.size());
    };
    chk("decoder.conv_in.conv.weight", 512, 8);
    chk("decoder.conv_out.conv.weight", 2, 128);
    chk("decoder.mid.block_1.conv1.conv.weight", 512, 512);
    chk("decoder.up.2.block.0.conv1.conv.weight", 512, 512);
    chk("decoder.up.2.upsample.conv.conv.weight", 512, 512);
    chk("decoder.up.1.block.0.conv1.conv.weight", 256, 512);
    chk("decoder.up.1.block.0.nin_shortcut.conv.weight", 256, 512);
    chk("decoder.up.1.upsample.conv.conv.weight", 256, 256);
    chk("decoder.up.0.block.0.conv1.conv.weight", 128, 256);
    chk("decoder.up.0.block.0.nin_shortcut.conv.weight", 128, 256);

    // The pixel norm is gain-free: rmsnorm_standard with w = ones.
    std::vector<float> o(512, 1.0f);
    ones_buf_ = DeviceBuffer<float>::from_host(o, "ltx2 avae ones");
    ones_ = ones_buf_.get();

    // The conv_in weight is [512, 8, 3, 3] = [512, 72]; K=72 is not a multiple of 16, which the BF16
    // matrix-core GEMM requires. Zero-pad it to [512, 80] (K 72..79 = 0) so conv2d_causal can run the
    // conv_in with an unfold row stride of 80. The FafDevice load is synchronous, so cin_w is resident.
    const uint16_t *cin_w = weights_.at("decoder.conv_in.conv.weight");
    conv_in_w_pad_ = DeviceBuffer<uint16_t>(512 * 80, "ltx2 avae conv_in pad");
    STRIX_HIP_CHECK(hipMemset(conv_in_w_pad_.get(), 0, 512 * 80 * 2), fn, ": conv_in pad memset");
    STRIX_HIP_CHECK(hipMemcpy2D(conv_in_w_pad_.get(), 80 * 2, cin_w, 72 * 2, 72 * 2, 512, hipMemcpyDeviceToDevice),
                    fn, ": conv_in pad copy");
}

// ---------------------------------------------------------------- primitives

void Ltx2Avae::pixel_norm(const void *x, void *out, int64_t rows, int64_t C, hipStream_t stream) {
    kernels::rmsnorm_standard(x, ones_, out, rows, C, 1e-6f, act_, stream);
}

void Ltx2Avae::silu(void *x, int64_t n, hipStream_t stream) { kernels::act_silu(x, n, act_, stream); }

void Ltx2Avae::conv2d_causal(const void *x, int64_t H, int64_t W, int64_t Cin, int64_t Cout, const std::string &wname,
                             const std::string &bname, void *out, void *col, hipStream_t stream) {
    const int64_t K = Cin * 9;
    // The conv_in (Cin=8 -> K=72) is not a multiple of 16, which the BF16 matrix-core GEMM requires;
    // pad the unfold row stride to 80 and consume a zero-padded weight (K 72..79 = 0). Every other conv
    // has Cin >= 128 so K = Cin*9 is already a multiple of 16 and ld == K.
    const int64_t ld = (K % 16 == 0) ? K : ((K + 15) / 16) * 16;
    kernels::im2col_2d_causal_h(x, col, H, W, Cin, ld, stream);
    const uint16_t *w = weights_.at(wname);
    if (ld != K) {
        // conv_in: wname's weight is [Cout, Cin, 3, 3] = [Cout, K]; use the pre-padded [Cout, ld] copy.
        w = conv_in_w_pad_.get();
    }
    kernels::vision_linear_bias(col, w, weights_.at(bname), out, H * W, Cout, ld, act_, stream);
}

void Ltx2Avae::conv1x1(const void *x, int64_t rows, int64_t Cin, int64_t Cout, const std::string &wname,
                       const std::string &bname, void *out, hipStream_t stream) {
    kernels::vision_linear_bias(x, weights_.at(wname), weights_.at(bname), out, rows, Cout, Cin, act_, stream);
}

void Ltx2Avae::resnet(const void *x, void *out, int64_t H, int64_t W, int64_t Cin, int64_t Cout,
                      const std::string &pre, bool has_shortcut, void *s1, void *s2, void *col,
                      hipStream_t stream) {
    const int64_t rows = H * W;
    // h = silu(pn1(x)); c1 = conv1(h); h = silu(pn2(c1)); c2 = conv2(h); out = (shortcut(x) ? : x) + c2.
    pixel_norm(x, s1, rows, Cin, stream);
    silu(s1, rows * Cin, stream);
    conv2d_causal(s1, H, W, Cin, Cout, pre + ".conv1.conv.weight", pre + ".conv1.conv.bias", s2, col, stream);
    pixel_norm(s2, s1, rows, Cout, stream);
    silu(s1, rows * Cout, stream);
    conv2d_causal(s1, H, W, Cout, Cout, pre + ".conv2.conv.weight", pre + ".conv2.conv.bias", s2, col, stream);
    if (has_shortcut) {
        conv1x1(x, rows, Cin, Cout, pre + ".nin_shortcut.conv.weight", pre + ".nin_shortcut.conv.bias", s1, stream);
        kernels::ltx2_add(s1, s2, out, rows * Cout, act_, stream);
    } else {
        kernels::ltx2_add(x, s2, out, rows * Cout, act_, stream);
    }
}

void Ltx2Avae::upsample(const void *x, void *out, int64_t H, int64_t W, int64_t Cin, int64_t Cout,
                        const std::string &pre, void *up2x, void *conv_out, void *col, hipStream_t stream) {
    // nearest2x [H, W, Cin] -> [2H, 2W, Cin]; causal conv -> [2H, 2W, Cout]; crop the first H row so the
    // result is [2H-1, 2W, Cout]. Rows 1..2H-1 of the conv output are contiguous, so the crop is one copy.
    kernels::nearest2x(x, up2x, 1, H, W, Cin, stream);
    conv2d_causal(up2x, 2 * H, 2 * W, Cin, Cout, pre + ".conv.conv.weight", pre + ".conv.conv.bias", conv_out, col,
                  stream);
    const size_t row = (size_t)(2 * W) * Cout * 2;
    STRIX_HIP_CHECK(hipMemcpyAsync((uint8_t *)out, (const uint8_t *)conv_out + row, (size_t)(2 * H - 1) * row,
                                   hipMemcpyDeviceToDevice, stream),
                    "ltx2 avae upsample crop");
}

// ---------------------------------------------------------------- decode

void Ltx2Avae::decode(const void *latents_cl, int64_t Ta, int64_t M, void *mel_cl, hipStream_t stream) {
    const char *fn = "Ltx2Avae::decode";
    STRIX_CHECK(Ta >= 1 && M >= 1, fn, ": Ta=", Ta, " M=", M);
    const int64_t latent_ch = 8;
    const int64_t mel_bins = 64;

    // Stage shapes (H, W, C) along the chain (H = audio frames, W = mel):
    //   conv_in  -> (Ta, M, 512)
    //   mid x2   -> (Ta, M, 512)
    //   up.2 x3  -> (Ta, M, 512) ; upsample -> (2Ta-1, 2M, 512)
    //   up.1 x3  -> (2Ta-1, 2M, 256) ; upsample -> (4Ta-3, 4M, 256)
    //   up.0 x3  -> (4Ta-3, 4M, 128)
    //   conv_out -> (4Ta-3, 4M, 2)
    const int64_t H1 = 2 * Ta - 1;
    const int64_t H2 = 2 * H1 - 1;  // == 4Ta - 3
    STRIX_CHECK(H2 == 4 * Ta - 3, fn, ": temporal math ", H2, " != ", 4 * Ta - 3);
    const int64_t W1 = 2 * M, W2 = 4 * M;

    auto act_bytes = [](int64_t H, int64_t W, int64_t C) { return (size_t)H * W * C * 2; };
    auto col_bytes = [](int64_t rows, int64_t K) { return (size_t)rows * K * 2; };
    size_t peak_act = 0, peak_col = 0;
    struct Conv { int64_t H, W, Cin, Cout; };
    // Every causal conv in the chain (the upsample convs run at the pre-crop 2H x 2W size).
    const Conv convs[] = {
        {Ta, M, 8, 512},        // conv_in
        {Ta, M, 512, 512},      // mid resnets (x2)
        {Ta, M, 512, 512},      // up.2 resnets (x3)
        {H1, W1, 512, 512},     // up.2 upsample conv (pre-crop)
        {H1, W1, 512, 256},     // up.1.block.0 (shortcut)
        {H1, W1, 256, 256},     // up.1 resnets (x2)
        {H2, W2, 256, 256},     // up.1 upsample conv (pre-crop)
        {H2, W2, 256, 128},     // up.0.block.0 (shortcut)
        {H2, W2, 128, 128},     // up.0 resnets (x2)
        {H2, W2, 128, 2},       // conv_out
    };
    for (const auto &c : convs) {
        const int64_t K = c.Cin * 9;
        const int64_t ld = (K % 16 == 0) ? K : ((K + 15) / 16) * 16;
        peak_col = std::max(peak_col, col_bytes(c.H * c.W, ld));
    }
    peak_act = std::max(peak_act, act_bytes(Ta, M, 512));
    peak_act = std::max(peak_act, act_bytes(2 * Ta, 2 * M, 512));   // up.2 upsample pre-crop (up2x/conv_out)
    peak_act = std::max(peak_act, act_bytes(H1, W1, 256));
    peak_act = std::max(peak_act, act_bytes(2 * H1, 2 * W1, 256));  // up.1 upsample pre-crop (up2x/conv_out)
    peak_act = std::max(peak_act, act_bytes(H2, W2, 128));

    // One fixed pool, reused by every stage (the pipeline is strictly sequential).
    arena_reset(3 * peak_act + peak_col);
    void *A = arena_alloc(peak_act);
    void *B = arena_alloc(peak_act);
    void *S1 = arena_alloc(peak_act);  // resnet norm scratch / shortcut output
    void *S2 = arena_alloc(peak_act);  // resnet conv scratch
    void *col = arena_alloc(peak_col);
    // Zero the col once: the conv_in unfold pads K 72..79 (ld=80) which the GEMM still reads; the
    // zero-padded weight makes those taps contribute 0, but a NaN bit pattern there would not.
    STRIX_HIP_CHECK(hipMemsetAsync(col, 0, peak_col, stream), "ltx2 avae col zero");
    last_scratch_ = arena_off_;

    // ---- conv_in: latents are channels-last [Ta, M, 8] on the device.
    void *cur = A, *nxt = B;
    conv2d_causal(latents_cl, Ta, M, latent_ch, 512, "decoder.conv_in.conv.weight", "decoder.conv_in.conv.bias", cur,
                  col, stream);

    // ---- mid_block: 2 resnets @512 (in==out, no shortcut).
    for (int i = 0; i < 2; ++i) {
        resnet(cur, nxt, Ta, M, 512, 512, "decoder.mid.block_" + std::to_string(i + 1), false, S1, S2, col, stream);
        std::swap(cur, nxt);
    }

    // ---- up.2: 3 resnets @512 + upsample -> (H1, W1, 512).
    for (int i = 0; i < 3; ++i) {
        resnet(cur, nxt, Ta, M, 512, 512, "decoder.up.2.block." + std::to_string(i), false, S1, S2, col, stream);
        std::swap(cur, nxt);
    }
    upsample(cur, nxt, Ta, M, 512, 512, "decoder.up.2.upsample", S1, S2, col, stream);  // S1=up2x, S2=conv_out
    std::swap(cur, nxt);

    // ---- up.1: 3 resnets 512->256 + upsample -> (H2, W2, 256).
    resnet(cur, nxt, H1, W1, 512, 256, "decoder.up.1.block.0", true, S1, S2, col, stream);
    std::swap(cur, nxt);
    for (int i = 1; i < 3; ++i) {
        resnet(cur, nxt, H1, W1, 256, 256, "decoder.up.1.block." + std::to_string(i), false, S1, S2, col, stream);
        std::swap(cur, nxt);
    }
    upsample(cur, nxt, H1, W1, 256, 256, "decoder.up.1.upsample", S1, S2, col, stream);
    std::swap(cur, nxt);

    // ---- up.0: 3 resnets 256->128 (no upsample).
    resnet(cur, nxt, H2, W2, 256, 128, "decoder.up.0.block.0", true, S1, S2, col, stream);
    std::swap(cur, nxt);
    for (int i = 1; i < 3; ++i) {
        resnet(cur, nxt, H2, W2, 128, 128, "decoder.up.0.block." + std::to_string(i), false, S1, S2, col, stream);
        std::swap(cur, nxt);
    }

    // ---- norm_out (pixel RMS) -> SiLU -> conv_out (128->2).
    const int64_t rows2 = H2 * W2;
    pixel_norm(cur, nxt, rows2, 128, stream);
    silu(nxt, rows2 * 128, stream);
    std::swap(cur, nxt);  // cur = silu(pn(...))
    conv2d_causal(cur, H2, W2, 128, 2, "decoder.conv_out.conv.weight", "decoder.conv_out.conv.bias", nxt, col, stream);
    std::swap(cur, nxt);  // cur = conv_out [H2, W2, 2]
    // The mel is channels-last [H2, W2, 2]; the caller compares against the golden's channels-first
    // [1, 2, H2, W2] after a host transpose.
    STRIX_HIP_CHECK(hipMemcpyAsync(mel_cl, cur, act_bytes(H2, W2, 2), hipMemcpyDeviceToDevice, stream),
                    "ltx2 avae mel copy");
}

}  // namespace strix
