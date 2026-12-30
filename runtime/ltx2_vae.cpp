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
#include "kernels/ltx2_dit.hpp"   // ltx2_add, ltx2_up_shuffle, ltx2_patchify, ltx2_space_to_depth,
                                  // ltx2_group_mean, ltx2_temporal_prepend, ltx2_norm_pack
#include "kernels/norm.hpp"       // rmsnorm_standard
#include "kernels/vision.hpp"     // vision_linear_bias
#include "kernels/wan_vae.hpp"    // im2col_valid3d, unpatchify

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "common/bf16.hpp"

namespace strix {

namespace {
// Env-gated encoder intermediate dump (STRIX_LTX2_ENC_DUMP=<dir>): copies a device BF16 activation
// to <dir>/<name>.f32 as host fp32 (channels-last, row-major). Synchronizes the stream first so the
// captured values reflect the completed stage. No-op when the env var is unset/empty.
void enc_dump(const char *name, const void *dev, int64_t n, hipStream_t stream) {
    const char *dir = std::getenv("STRIX_LTX2_ENC_DUMP");
    if (dir == nullptr || dir[0] == '\0') return;
    STRIX_HIP_CHECK(hipStreamSynchronize(stream), "enc dump sync");
    std::vector<uint16_t> host((size_t)n);
    STRIX_HIP_CHECK(hipMemcpy(host.data(), dev, (size_t)n * 2, hipMemcpyDeviceToHost), "enc dump dl ", name);
    std::vector<float> f32((size_t)n);
    for (int64_t i = 0; i < n; ++i) f32[i] = bf16_bits_to_f32(host[i]);
    const std::string path = std::string(dir) + "/" + name + ".f32";
    std::FILE *fp = std::fopen(path.c_str(), "wb");
    STRIX_CHECK(fp != nullptr, "enc dump open ", path);
    std::fwrite(f32.data(), 4, f32.size(), fp);
    std::fclose(fp);
}
// Same but for an fp32 device buffer (the uploaded input image), no bf16 widening.
void enc_dump_f32(const char *name, const float *dev, int64_t n, hipStream_t stream) {
    const char *dir = std::getenv("STRIX_LTX2_ENC_DUMP");
    if (dir == nullptr || dir[0] == '\0') return;
    STRIX_HIP_CHECK(hipStreamSynchronize(stream), "enc dump sync");
    std::vector<float> host((size_t)n);
    STRIX_HIP_CHECK(hipMemcpy(host.data(), dev, (size_t)n * 4, hipMemcpyDeviceToHost), "enc dump dl ", name);
    const std::string path = std::string(dir) + "/" + name + ".f32";
    std::FILE *fp = std::fopen(path.c_str(), "wb");
    STRIX_CHECK(fp != nullptr, "enc dump open ", path);
    std::fwrite(host.data(), 4, host.size(), fp);
    std::fclose(fp);
}
}  // namespace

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

    // Load every decoder.* and encoder.* tensor (weights + biases) verbatim as BF16. The encoder
    // tensors (84) feed encode(); the decoder tensors feed decode().
    for (const auto &t : f.tensors()) {
        if (t.name.rfind("decoder.", 0) != 0 && t.name.rfind("encoder.", 0) != 0) continue;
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

    // Verify the fixed encoder structure against the weight shapes (LTX2VideoEncoder3d: conv_in
    // 48->128; down blocks 4/6/4/2 resnets @128/256/512/1024 + downsamplers 128->256 (1,2,2),
    // 256->512 (2,1,1), 512->1024 (2,2,2), 1024->1024 (2,2,2); mid 2 resnets @1024; conv_out
    // 1024->129 — encode() uses the first 128 output rows, the 129th only feeds the logvar trick).
    chk("encoder.conv_in.conv.weight", 128, 48);
    chk("encoder.conv_out.conv.weight", 129, 1024);
    chk("encoder.down_blocks.0.resnets.0.conv1.conv.weight", 128, 128);
    chk("encoder.down_blocks.0.downsamplers.0.conv.conv.weight", 64, 128);
    chk("encoder.down_blocks.1.resnets.0.conv1.conv.weight", 256, 256);
    chk("encoder.down_blocks.1.downsamplers.0.conv.conv.weight", 256, 256);
    chk("encoder.down_blocks.2.resnets.0.conv1.conv.weight", 512, 512);
    chk("encoder.down_blocks.2.downsamplers.0.conv.conv.weight", 128, 512);
    chk("encoder.down_blocks.3.resnets.0.conv1.conv.weight", 1024, 1024);
    chk("encoder.down_blocks.3.downsamplers.0.conv.conv.weight", 128, 1024);
    chk("encoder.mid_block.resnets.0.conv1.conv.weight", 1024, 1024);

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

void Ltx2Vae::downsampler(const void *x, void *out, int64_t T, int64_t H, int64_t W, int64_t Cin, int64_t Cout,
                          int64_t st, int64_t sh, int64_t sw, const std::string &pre, void *x2, void *conv_out,
                          void *s2d, void *res, void *xpad, void *col, hipStream_t stream) {
    const int64_t S = st * sh * sw;
    const int64_t conv_ch = Cout / S;   // conv out channels (verified at load)
    const int64_t gs = Cin * S / Cout;  // group_size (verified at load)
    const int64_t T2 = T + st - 1;
    const int64_t rows2 = (T2 / st) * (H / sh) * (W / sw);
    // a. temporal prepend: x2 = cat([x[:, :, :st-1], x]).
    kernels::ltx2_temporal_prepend(x, x2, T, H, W, Cin, st, act_, stream);
    // b. residual = group_mean(space_to_depth(x2)): the downsampler's residual path runs on the
    //    PREPENDED tensor (diffusers computes it after the cat), so T2 (not T) is space-to-depth'd.
    kernels::ltx2_space_to_depth(x2, s2d, T2, H, W, Cin, st, sh, sw, act_, stream);
    kernels::ltx2_group_mean(s2d, res, rows2, Cout, gs, act_, stream);
    // c. h = conv k3 (stride 1) over x2, then space_to_depth.
    conv3d_k3(x2, T2, H, W, Cin, conv_ch, pre + ".conv.conv.weight", pre + ".conv.conv.bias", conv_out, xpad, col,
              stream);
    kernels::ltx2_space_to_depth(conv_out, s2d, T2, H, W, conv_ch, st, sh, sw, act_, stream);
    // d. out = h + residual.
    kernels::ltx2_add(s2d, res, out, rows2 * Cout, act_, stream);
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

// ---------------------------------------------------------------- encode

std::vector<float> Ltx2Vae::encode(const float *image_f32_cl, int64_t H, int64_t W, const float *latents_mean,
                                   const float *latents_std, hipStream_t stream) {
    const char *fn = "Ltx2Vae::encode";
    STRIX_CHECK(image_f32_cl != nullptr && latents_mean != nullptr && latents_std != nullptr, fn, ": null pointer");
    STRIX_CHECK(H >= 32 && W >= 32 && H % 32 == 0 && W % 32 == 0, fn, ": H=", H, " W=", W,
                " must be multiples of 32 (patchify 4 x three 2x downsamplers)");

    // Stage geometry, T = 1 throughout (a single image; each downsampler's temporal prepend of
    // st-1 frames is undone by its space-to-depth). (Hp, Wp) = (H/4, W/4) after patchify:
    //   patchify -> conv_in (48->128) / block0 resnets: (Hp,   Wp,   128)
    //   block0 downsampler (1,2,2) 128->256:  -> (Hp/2, Wp/2, 256)  + block1 resnets
    //   block1 downsampler (2,1,1) 256->512:  -> (Hp/2, Wp/2, 512)  + block2 resnets
    //   block2 downsampler (2,2,2) 512->1024: -> (Hp/4, Wp/4, 1024) + block3 resnets
    //   block3 downsampler (2,2,2) 1024->1024: -> (Hp/8, Wp/8, 1024) + mid resnets
    //   norm_out + SiLU + conv_out (1024->128 = the first 128 of the 129 rows): (Hp/8, Wp/8, 128)
    const int64_t Hp = H / 4, Wp = W / 4;
    const int64_t out_rows = (Hp / 8) * (Wp / 8);  // final latent rows (Hp/8 * Wp/8 = (H/32)*(W/32))

    auto act_bytes = [](int64_t n) { return (size_t)n * 2; };
    // Peak activation / prepend / conv-out / s2d / residual element counts (see the stage list).
    const int64_t peak_act = Hp * Wp * 128;    // conv_in / block0-2 resnets / block1 downsampler out
    // Downsampler scratch peaks = the max over all four blocks. block2 (512->1024, stride (2,2,2))
    // is the widest: its prepend x2 = T2*(Hp/2)*(Wp/2)*512 = Hp*Wp*256 and its residual
    // space-to-depth = (Hp/4)*(Wp/4)*512*8 = Hp*Wp*256 (blocks 0/1/3 peak at Hp*Wp*128).
    const int64_t peak_x2 = Hp * Wp * 256;     // block2 prepend (T2=2, 60*80*512)
    const int64_t peak_cov = Hp * Wp * 128;    // block1 downsampler conv out (T2=2, 256 ch)
    const int64_t peak_s2d = Hp * Wp * 256;    // block2 residual s2d (30*40*512*8)
    const int64_t peak_res = Hp * Wp * 128;    // block1 residual (gs=1)
    // Peak im2col: the block2 downsampler conv is the widest (rows = T2*(Hp/2)*(Wp/2) = Hp*Wp/2,
    // K = 512*27); conv3d_k3 tiles rows to kColBudget, so cap the buffer there.
    const int64_t peak_col = std::min<int64_t>((int64_t)(Hp * Wp / 2) * 512 * 27, (int64_t)(kColBudget / 2));
    // Peak xpad: (T+2) frames; the block2 downsampler conv runs T2=2 -> 4 frames @ (Hp/2, Wp/2, 512).
    const int64_t peak_xpad = (int64_t)4 * (Hp / 2) * (Wp / 2) * 512;

    const size_t img_bytes = (size_t)H * W * 3 * 4;
    arena_reset(4 * act_bytes(peak_act) + act_bytes(peak_x2) + act_bytes(peak_cov) + act_bytes(peak_s2d) +
                act_bytes(peak_res) + (size_t)peak_col * 2 + act_bytes(peak_xpad) + img_bytes +
                (size_t)out_rows * 128 * 4 + 2 * 128 * 4);
    void *d_img = arena_alloc(img_bytes);                 // fp32 [H, W, 3] uploaded image
    void *A = arena_alloc(act_bytes(peak_act));           // ping-pong
    void *B = arena_alloc(act_bytes(peak_act));
    void *S1 = arena_alloc(act_bytes(peak_act));          // resnet scratch
    void *S2 = arena_alloc(act_bytes(peak_act));          // resnet scratch
    void *X2 = arena_alloc(act_bytes(peak_x2));           // downsampler prepend
    void *CO = arena_alloc(act_bytes(peak_cov));          // downsampler conv out
    void *S2D = arena_alloc(act_bytes(peak_s2d));         // downsampler space-to-depth
    void *RES = arena_alloc(act_bytes(peak_res));         // downsampler residual
    void *xpad = arena_alloc(act_bytes(peak_xpad));
    void *col = arena_alloc((size_t)peak_col * 2);
    void *out_f32 = arena_alloc((size_t)out_rows * 128 * 4);  // fp32 [out_rows, 128]
    // The denorm stats arrive on the host; ltx2_norm_pack reads them on the device, so stage them.
    void *d_mean = arena_alloc(128 * 4), *d_std = arena_alloc(128 * 4);
    STRIX_HIP_CHECK(hipMemcpy(d_mean, latents_mean, 128 * 4, hipMemcpyHostToDevice), "ltx2 vae enc: mean up");
    STRIX_HIP_CHECK(hipMemcpy(d_std, latents_std, 128 * 4, hipMemcpyHostToDevice), "ltx2 vae enc: std up");
    last_scratch_ = arena_off_;

    STRIX_HIP_CHECK(hipMemcpy(d_img, image_f32_cl, img_bytes, hipMemcpyHostToDevice), "ltx2 vae enc: up image");
    enc_dump_f32("00_input_image", (const float *)d_img, (int64_t)H * W * 3, stream);

    // ---- patchify (4x4, p_t=1): fp32 [H, W, 3] -> BF16 [Hp, Wp, 48] channels-last.
    void *cur = A, *nxt = B;
    kernels::ltx2_patchify((const float *)d_img, cur, H, W, 4, stream);
    enc_dump("01_patchify", cur, Hp * Wp * 48, stream);

    // ---- conv_in: 48 -> 128.
    conv3d_k3(cur, 1, Hp, Wp, 48, 128, "encoder.conv_in.conv.weight", "encoder.conv_in.conv.bias", nxt, xpad, col,
              stream);
    std::swap(cur, nxt);
    enc_dump("02_conv_in", cur, Hp * Wp * 128, stream);

    // ---- down blocks: N resnets (in==out) + one downsampler each.
    struct Block {
        int n_resnets;
        int64_t H, W, C;      // resnet geometry (post previous downsampler)
        int64_t st, sh, sw;   // downsampler stride
        int64_t Cout;         // downsampler out channels
    };
    const Block blocks[] = {
        {4, Hp, Wp, 128, 1, 2, 2, 256},     // spatial
        {6, Hp / 2, Wp / 2, 256, 2, 1, 1, 512},   // temporal
        {4, Hp / 2, Wp / 2, 512, 2, 2, 2, 1024},  // spatiotemporal
        {2, Hp / 4, Wp / 4, 1024, 2, 2, 2, 1024}, // spatiotemporal
    };
    for (int b = 0; b < 4; ++b) {
        const Block &bl = blocks[b];
        for (int i = 0; i < bl.n_resnets; ++i) {
            resnet(cur, nxt, 1, bl.H, bl.W, bl.C, "encoder.down_blocks." + std::to_string(b) + ".resnets." +
                                                    std::to_string(i),
                   S1, S2, xpad, col, stream);
            std::swap(cur, nxt);
            enc_dump(("03_blk" + std::to_string(b) + "_res" + std::to_string(i)).c_str(), cur, bl.H * bl.W * bl.C,
                     stream);
        }
        const std::string pre = "encoder.down_blocks." + std::to_string(b) + ".downsamplers.0";
        downsampler(cur, nxt, 1, bl.H, bl.W, bl.C, bl.Cout, bl.st, bl.sh, bl.sw, pre, X2, CO, S2D, RES, xpad, col,
                    stream);
        std::swap(cur, nxt);
        const int64_t ds_rows = ((1 + bl.st - 1) / bl.st) * (bl.H / bl.sh) * (bl.W / bl.sw);
        enc_dump(("04_blk" + std::to_string(b) + "_ds").c_str(), cur, ds_rows * bl.Cout, stream);
    }

    // ---- mid_block: 2 resnets @1024 on (Hp/8, Wp/8).
    for (int i = 0; i < 2; ++i) {
        resnet(cur, nxt, 1, Hp / 8, Wp / 8, 1024, "encoder.mid_block.resnets." + std::to_string(i), S1, S2, xpad,
               col, stream);
        std::swap(cur, nxt);
        enc_dump(("05_mid" + std::to_string(i)).c_str(), cur, (Hp / 8) * (Wp / 8) * 1024, stream);
    }

    // ---- norm_out (PerChannelRMSNorm) -> SiLU -> conv_out (1024 -> 128 = the first 128 of the
    // 129 rows; the 129th channel only feeds diffusers' logvar repeat trick) -> normalize + pack.
    const int64_t rows8 = (Hp / 8) * (Wp / 8);
    rms(cur, nxt, rows8, 1024, stream);
    silu(nxt, rows8 * 1024, stream);
    std::swap(cur, nxt);  // cur = silu(rms(...))
    enc_dump("06_norm_silu", cur, rows8 * 1024, stream);
    conv3d_k3(cur, 1, Hp / 8, Wp / 8, 1024, 128, "encoder.conv_out.conv.weight", "encoder.conv_out.conv.bias", nxt,
              xpad, col, stream);
    std::swap(cur, nxt);  // cur = conv_out [Hp/8, Wp/8, 128] (rows already h*Wp8 + w8 = the packed order)
    enc_dump("07_conv_out", cur, rows8 * 128, stream);
    kernels::ltx2_norm_pack(cur, (const float *)d_mean, (const float *)d_std, (float *)out_f32, rows8, 128, stream);

    // ---- download the packed normalized frame-0 latent [out_rows, 128] fp32.
    std::vector<float> latent((size_t)out_rows * 128);
    STRIX_HIP_CHECK(hipMemcpy(latent.data(), out_f32, latent.size() * 4, hipMemcpyDeviceToHost),
                    "ltx2 vae enc: down latent");
    STRIX_HIP_CHECK(hipStreamSynchronize(stream), "ltx2 vae enc: sync");
    return latent;
}

}  // namespace strix
