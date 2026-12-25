// LTX-2.5 video conv-VAE decoder runtime. See runtime/ltx2_vae.hpp for the structure + semantics.
//
// The decoder's upsampler strides are fixed for the LTX-2.5 checkpoint (verified against the
// instantiated diffusers model + the weight shapes at load):
//   up0: conv 1024->4096, stride (2,2,2)  -> Cp 512, 2 resnets
//   up1: conv  512->4096, stride (2,2,2)  -> Cp 512, 4 resnets
//   up2: conv  512-> 512, stride (2,1,1)  -> Cp 256, 6 resnets   (temporal only)
//   up3: conv  256-> 512, stride (1,2,2)  -> Cp 128, 4 resnets   (spatial only)
// where Cp = conv_out / (st*sh*sw). conv_in 128->1024, conv_out 128->48, patch_size 4.
// Temporal: T1 = 2Tp-1, T2 = 2T1-1, T3 = 2T2-1 = (Tp-1)*8+1. Spatial: 2x per up0/up1, then
// up3 2x, then unpatchify 4x -> 32x total.
//
// Scratch: the pipeline is strictly sequential, so decode() allocates ONE fixed pool of reusable
// buffers (4 activation ping-pong/scratch + 1 xpad + 1 col, each sized to the pipeline peak) and
// every primitive reuses them; nothing is freed mid-decode.

#include "runtime/ltx2_vae.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/dit_adaln.hpp"  // act_silu
#include "kernels/ltx2_dit.hpp"   // ltx2_add, ltx2_up_shuffle
#include "kernels/norm.hpp"       // rmsnorm_standard
#include "kernels/vision.hpp"     // vision_linear_bias
#include "kernels/wan_vae.hpp"    // im2col_valid3d, unpatchify

#include <algorithm>
#include <cstring>

namespace strix {

// Cap on the conv3d_k3 im2col scratch. The full im2col for a 720p conv_out is ~47 GB ([6.8M rows,
// 128*27]) which OOMs the decoder; conv3d_k3 tiles im2col+GEMM over rows so col stays within this
// budget (chunk = kColBudget / (K*2) rows per launch).
constexpr size_t kColBudget = (size_t)8 << 30;  // 8 GiB

// ---------------------------------------------------------------- load

const uint16_t *Ltx2Vae::tensor(const std::string &name, std::vector<int64_t> shape) const {
    return w_->bf16(name, std::move(shape));
}

void Ltx2Vae::arena_reset(size_t need) {
    need = need + need / 2 + (1u << 20);
    if (!arena_ || arena_->size() < need) {
        size_t cap = std::max(need, arena_ ? arena_->size() * 2 : (size_t)1 << 22);
        arena_ = std::make_unique<DeviceBuffer<uint8_t>>(cap, "ltx2 vae scratch");
    }
    arena_off_ = 0;
}

void *Ltx2Vae::arena_alloc(size_t bytes) {
    arena_off_ = (arena_off_ + 255) & ~(size_t)255;
    STRIX_CHECK(arena_off_ + bytes <= arena_->size(), "Ltx2Vae: scratch overflow (want ", bytes, " B, cap ",
                arena_->size(), " B)");
    void *p = arena_->get() + arena_off_;
    arena_off_ += bytes;
    return p;
}

Ltx2Vae::Ltx2Vae(const std::string &faf, kernels::Act act) : act_(act) {
    const char *fn = "Ltx2Vae::Ltx2Vae";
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

    // Verify the fixed decoder structure against the weight shapes.
    auto chk = [&](const char *name, int64_t d0, int64_t d1) {
        const FafTensor &t = T(name);
        STRIX_CHECK(t.shape.size() >= 2 && t.shape[0] == d0 && t.shape[1] == d1, fn, ": ", name, " shape [", d0,
                    ", ", d1, ", ...] got rank ", t.shape.size());
    };
    chk("decoder.conv_in.conv.weight", 1024, 128);
    chk("decoder.conv_out.conv.weight", 48, 128);
    chk("decoder.mid_block.resnets.0.conv1.conv.weight", 1024, 1024);
    chk("decoder.up_blocks.0.upsamplers.0.conv.conv.weight", 4096, 1024);
    chk("decoder.up_blocks.1.upsamplers.0.conv.conv.weight", 4096, 512);
    chk("decoder.up_blocks.2.upsamplers.0.conv.conv.weight", 512, 512);
    chk("decoder.up_blocks.3.upsamplers.0.conv.conv.weight", 512, 256);
    chk("decoder.up_blocks.0.resnets.0.conv1.conv.weight", 512, 512);
    chk("decoder.up_blocks.1.resnets.0.conv1.conv.weight", 512, 512);
    chk("decoder.up_blocks.2.resnets.0.conv1.conv.weight", 256, 256);
    chk("decoder.up_blocks.3.resnets.0.conv1.conv.weight", 128, 128);

    // PerChannelRMSNorm is gain-free: rmsnorm_standard with w = ones.
    std::vector<float> o(1024, 1.0f);
    ones_buf_ = DeviceBuffer<float>::from_host(o, "ltx2 vae ones");
    ones_ = ones_buf_.get();
}

// ---------------------------------------------------------------- primitives
// All take the reusable scratch pool (xpad, col, s1, s2) sized to the pipeline peak by decode().

void Ltx2Vae::rms(const void *x, void *out, int64_t rows, int64_t C, hipStream_t stream) {
    kernels::rmsnorm_standard(x, ones_, out, rows, C, 1e-8f, act_, stream);
}

void Ltx2Vae::silu(void *x, int64_t n, hipStream_t stream) { kernels::act_silu(x, n, act_, stream); }

void Ltx2Vae::conv3d_k3(const void *x, int64_t T, int64_t H, int64_t W, int64_t Cin, int64_t Cout,
                        const std::string &wname, const std::string &bname, void *out, void *xpad, void *col,
                        hipStream_t stream) {
    const int64_t K = Cin * 27;
    const int64_t rows = T * H * W;
    // Temporal edge pad (causal=false: (k-1)/2 = 1 frame each side) -> [T+2, H, W, Cin]:
    //   xpad[0] = x[0]; xpad[1..T] = x[0..T-1]; xpad[T+1] = x[T-1].
    const size_t frame = (size_t)(H * W * Cin * 2);
    STRIX_HIP_CHECK(hipMemcpyAsync((uint8_t *)xpad, x, frame, hipMemcpyDeviceToDevice, stream), "ltx2 vae xpad 0");
    STRIX_HIP_CHECK(hipMemcpyAsync((uint8_t *)xpad + frame, x, (size_t)T * frame, hipMemcpyDeviceToDevice, stream),
                    "ltx2 vae xpad mid");
    STRIX_HIP_CHECK(
        hipMemcpyAsync((uint8_t *)xpad + (size_t)(T + 1) * frame, (const uint8_t *)x + (size_t)(T - 1) * frame,
                       frame, hipMemcpyDeviceToDevice, stream),
        "ltx2 vae xpad last");
    // Valid conv over the padded tensor: rows 0..T-1, spatial zero pad 1. The kernel stages
    // t in [0, T) reading xpad[t+dt] <= xpad[T+1], in bounds for the T+2-frame xpad.
    // Tile im2col+GEMM over rows so col stays within kColBudget (the full im2col for a 720p conv_out
    // is ~47 GB). im2col_valid3d writes out[(rowbase+r)*K] (absolute row); offsetting the out pointer
    // by -row0*K*2 lands chunk c's rows at col[0..nrows*K), and vision_linear_bias reads col[0..nrows*K)
    // writing out[row0*Cout ..]. r_lo/r_hi in the kernel keep every write inside that window.
    const int64_t chunk = std::max<int64_t>(1, std::min<int64_t>(rows, (int64_t)(kColBudget / ((size_t)K * 2))));
    for (int64_t row0 = 0; row0 < rows; row0 += chunk) {
        const int64_t nrows = std::min(chunk, rows - row0);
        kernels::im2col_valid3d(xpad, (uint8_t *)col - row0 * (size_t)K * 2, T, H, W, Cin, 1, 1, stream, row0,
                                nrows);
        kernels::vision_linear_bias(col, weights_.at(wname), weights_.at(bname),
                                    (uint8_t *)out + row0 * (size_t)Cout * 2, nrows, Cout, K, act_, stream);
    }
}

void Ltx2Vae::resnet(const void *x, void *out, int64_t T, int64_t H, int64_t W, int64_t C, const std::string &pre,
                     void *s1, void *s2, void *xpad, void *col, hipStream_t stream) {
    const int64_t rows = T * H * W;
    // h = silu(rms(x)); c1 = conv1(h); h = silu(rms(c1)); c2 = conv2(h); out = x + c2.
    rms(x, s1, rows, C, stream);
    silu(s1, rows * C, stream);
    conv3d_k3(s1, T, H, W, C, C, pre + ".conv1.conv.weight", pre + ".conv1.conv.bias", s2, xpad, col, stream);
    rms(s2, s1, rows, C, stream);
    silu(s1, rows * C, stream);
    conv3d_k3(s1, T, H, W, C, C, pre + ".conv2.conv.weight", pre + ".conv2.conv.bias", s2, xpad, col, stream);
    kernels::ltx2_add(x, s2, out, rows * C, act_, stream);
}

void Ltx2Vae::upsampler(const void *x, void *out, int64_t T, int64_t H, int64_t W, int64_t Cin, int64_t Cp,
                        int64_t st, int64_t sh, int64_t sw, const std::string &pre, void *conv_out, void *xpad,
                        void *col, hipStream_t stream) {
    const int64_t S = st * sh * sw;
    const int64_t Cout = Cp * S;  // conv out channels (verified at load)
    conv3d_k3(x, T, H, W, Cin, Cout, pre + ".conv.conv.weight", pre + ".conv.conv.bias", conv_out, xpad, col,
              stream);
    kernels::ltx2_up_shuffle(conv_out, out, T, H, W, Cp, st, sh, sw, act_, stream);
}

// ---------------------------------------------------------------- decode

void Ltx2Vae::decode(const void *latents_cl, int64_t Tp, int64_t Hp, int64_t Wp, void *video_cl,
                     hipStream_t stream) {
    const char *fn = "Ltx2Vae::decode";
    STRIX_CHECK(Tp >= 1 && Hp >= 1 && Wp >= 1, fn, ": Tp=", Tp, " Hp=", Hp, " Wp=", Wp);
    const int64_t latent_ch = 128;

    // Stage shapes (T, H, W, C) along the chain:
    //   conv_in  -> (Tp, Hp, Wp, 1024)
    //   mid x2   -> (Tp, Hp, Wp, 1024)
    //   up0 conv -> (Tp, Hp, Wp, 4096) ; shuffle (2,2,2) -> (T1, 2Hp, 2Wp, 512) ; resnet x2
    //   up1 conv -> (T1, 2Hp, 2Wp, 4096) ; shuffle (2,2,2) -> (T2, 4Hp, 4Wp, 512) ; resnet x4
    //   up2 conv -> (T2, 4Hp, 4Wp, 512) ; shuffle (2,1,1) -> (T3, 4Hp, 4Wp, 256) ; resnet x6
    //   up3 conv -> (T3, 4Hp, 4Wp, 512) ; shuffle (1,2,2) -> (T3, 8Hp, 8Wp, 128) ; resnet x4
    //   conv_out -> (T3, 8Hp, 8Wp, 48) ; unpatchify -> (T3, 32Hp, 32Wp, 3)
    // with T1 = 2Tp-1, T2 = 2T1-1, T3 = 2T2-1 = (Tp-1)*8+1.
    const int64_t T1 = 2 * Tp - 1;
    const int64_t T2 = 2 * T1 - 1;
    const int64_t T3 = 2 * T2 - 1;  // == (Tp-1)*8 + 1
    STRIX_CHECK(T3 == (Tp - 1) * 8 + 1, fn, ": temporal math ", T3, " != ", (Tp - 1) * 8 + 1);

    auto col_bytes = [](int64_t rows, int64_t K) { return (size_t)rows * K * 2; };
    auto act_bytes = [](int64_t T, int64_t H, int64_t W, int64_t C) { return (size_t)T * H * W * C * 2; };
    auto xpad_bytes = [](int64_t T, int64_t H, int64_t W, int64_t C) { return (size_t)(T + 2) * H * W * C * 2; };
    size_t peak_col = 0, peak_act = 0, peak_xpad = 0;
    struct Conv { int64_t T, H, W, Cin, Cout; };
    const Conv convs[] = {
        {Tp, Hp, Wp, 128, 1024},          // conv_in
        {Tp, Hp, Wp, 1024, 1024},         // mid resnets (x2)
        {Tp, Hp, Wp, 1024, 4096},         // up0 conv
        {T1, 2 * Hp, 2 * Wp, 512, 4096},  // up1 conv
        {T2, 4 * Hp, 4 * Wp, 512, 512},   // up2 conv
        {T3, 4 * Hp, 4 * Wp, 256, 512},   // up3 conv
        {T3, 8 * Hp, 8 * Wp, 128, 48},    // conv_out
    };
    for (const auto &c : convs) {
        peak_col = std::max(peak_col, col_bytes(c.T * c.H * c.W, c.Cin * 27));
        peak_xpad = std::max(peak_xpad, xpad_bytes(c.T, c.H, c.W, c.Cin));
    }
    peak_col = std::min(peak_col, kColBudget);  // conv3d_k3 tiles over rows to fit this
    peak_act = std::max(peak_act, act_bytes(Tp, Hp, Wp, 1024));
    peak_act = std::max(peak_act, act_bytes(Tp, Hp, Wp, 4096));
    peak_act = std::max(peak_act, act_bytes(T1, 2 * Hp, 2 * Wp, 4096));
    peak_act = std::max(peak_act, act_bytes(T1, 2 * Hp, 2 * Wp, 512));
    peak_act = std::max(peak_act, act_bytes(T2, 4 * Hp, 4 * Wp, 512));
    peak_act = std::max(peak_act, act_bytes(T2, 4 * Hp, 4 * Wp, 256));
    peak_act = std::max(peak_act, act_bytes(T3, 4 * Hp, 4 * Wp, 512));
    peak_act = std::max(peak_act, act_bytes(T3, 8 * Hp, 8 * Wp, 128));
    peak_act = std::max(peak_act, act_bytes(T3, 8 * Hp, 8 * Wp, 48));

    // One fixed pool, reused by every stage (the pipeline is strictly sequential).
    arena_reset(4 * peak_act + peak_col + peak_xpad);
    void *A = arena_alloc(peak_act);
    void *B = arena_alloc(peak_act);
    void *S1 = arena_alloc(peak_act);  // resnet scratch / upsampler conv_out
    void *S2 = arena_alloc(peak_act);  // resnet scratch
    void *xpad = arena_alloc(peak_xpad);
    void *col = arena_alloc(peak_col);
    last_scratch_ = arena_off_;

    // ---- conv_in: latents are packed channels-last [Tp, Hp, Wp, 128] (the DiT's output layout).
    void *cur = A, *nxt = B;
    conv3d_k3(latents_cl, Tp, Hp, Wp, latent_ch, 1024, "decoder.conv_in.conv.weight",
              "decoder.conv_in.conv.bias", cur, xpad, col, stream);

    // ---- mid_block: 2 resnets @ 1024.
    for (int i = 0; i < 2; ++i) {
        resnet(cur, nxt, Tp, Hp, Wp, 1024, "decoder.mid_block.resnets." + std::to_string(i), S1, S2, xpad, col,
               stream);
        std::swap(cur, nxt);
    }

    // ---- up0: conv 1024->4096 + shuffle (2,2,2) -> (T1, 2Hp, 2Wp, 512); 2 resnets @512.
    upsampler(cur, nxt, Tp, Hp, Wp, 1024, 512, 2, 2, 2, "decoder.up_blocks.0.upsamplers.0", S1, xpad, col, stream);
    std::swap(cur, nxt);
    for (int i = 0; i < 2; ++i) {
        resnet(cur, nxt, T1, 2 * Hp, 2 * Wp, 512, "decoder.up_blocks.0.resnets." + std::to_string(i), S1, S2, xpad,
               col, stream);
        std::swap(cur, nxt);
    }

    // ---- up1: conv 512->4096 + shuffle (2,2,2) -> (T2, 4Hp, 4Wp, 512); 4 resnets @512.
    upsampler(cur, nxt, T1, 2 * Hp, 2 * Wp, 512, 512, 2, 2, 2, "decoder.up_blocks.1.upsamplers.0", S1, xpad, col,
              stream);
    std::swap(cur, nxt);
    for (int i = 0; i < 4; ++i) {
        resnet(cur, nxt, T2, 4 * Hp, 4 * Wp, 512, "decoder.up_blocks.1.resnets." + std::to_string(i), S1, S2, xpad,
               col, stream);
        std::swap(cur, nxt);
    }

    // ---- up2: conv 512->512 + shuffle (2,1,1) -> (T3, 4Hp, 4Wp, 256); 6 resnets @256.
    upsampler(cur, nxt, T2, 4 * Hp, 4 * Wp, 512, 256, 2, 1, 1, "decoder.up_blocks.2.upsamplers.0", S1, xpad, col,
              stream);
    std::swap(cur, nxt);
    for (int i = 0; i < 6; ++i) {
        resnet(cur, nxt, T3, 4 * Hp, 4 * Wp, 256, "decoder.up_blocks.2.resnets." + std::to_string(i), S1, S2, xpad,
               col, stream);
        std::swap(cur, nxt);
    }

    // ---- up3: conv 256->512 + shuffle (1,2,2) -> (T3, 8Hp, 8Wp, 128); 4 resnets @128.
    upsampler(cur, nxt, T3, 4 * Hp, 4 * Wp, 256, 128, 1, 2, 2, "decoder.up_blocks.3.upsamplers.0", S1, xpad, col,
              stream);
    std::swap(cur, nxt);
    for (int i = 0; i < 4; ++i) {
        resnet(cur, nxt, T3, 8 * Hp, 8 * Wp, 128, "decoder.up_blocks.3.resnets." + std::to_string(i), S1, S2, xpad,
               col, stream);
        std::swap(cur, nxt);
    }

    // ---- norm_out (PerChannelRMSNorm) -> SiLU -> conv_out (128->48) -> unpatchify(p=4).
    const int64_t rows3 = T3 * 8 * Hp * 8 * Wp;
    rms(cur, nxt, rows3, 128, stream);
    silu(nxt, rows3 * 128, stream);
    std::swap(cur, nxt);  // cur = silu(rms(...))
    conv3d_k3(cur, T3, 8 * Hp, 8 * Wp, 128, 48, "decoder.conv_out.conv.weight", "decoder.conv_out.conv.bias", nxt,
              xpad, col, stream);
    std::swap(cur, nxt);  // cur = conv_out [T3, 8Hp, 8Wp, 48]
    kernels::unpatchify(cur, video_cl, T3, 8 * Hp, 8 * Wp, 3, 4, stream);
}

}  // namespace strix
