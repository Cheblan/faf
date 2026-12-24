#include "runtime/flux2_vae.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/dit_adaln.hpp"  // act_silu
#include "kernels/residual.hpp"   // residual_add
#include "kernels/vae.hpp"        // im2col_3x3, im2col_3x3_ks, im2col_3x3_s2, dup_up3d, vae_attn, vae_groupnorm,
                                  // vae_patchify_bn, vae_unpatchify_denorm, vae_slice_cols
#include "kernels/vision.hpp"     // vision_linear_bias

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strix {

namespace {
// norm_num_groups from vae/config.json (every GroupNorm of this VAE: the resnets' norm1/norm2, the
// conv_norm_outs and the mid-block attention's group_norm). The .faf meta does not carry it; C is
// always 128/256/512 here, divisible by 32 (checked at every gn() call through the kernel's own check).
constexpr int64_t kNormGroups = 32;
constexpr int64_t kSpatialScale = 8;    // latent -> image factor (3 downsamples / upsamples of 2x)
constexpr int64_t kPatch = 2;           // DiT patch size per side
}  // namespace

// ---------------------------------------------------------------- load

Flux2Vae::Flux2Vae(const std::string &path, kernels::Act act) : path_(path), act_(act) {
    const char *fn = "Flux2Vae";
    STRIX_CHECK(act == kernels::Act::BF16, fn, ": only BF16 is supported, got ", kernels::act_name(act));
    w_ = std::make_unique<FafDevice>(path, 8);
    const auto &f = w_->file();
    STRIX_CHECK(f.meta("arch") == "flux2_vae", fn, ": arch=", f.meta("arch"));

    std::unordered_map<std::string, std::vector<int64_t>> shape_of;
    for (const auto &t : f.tensors()) shape_of[t.name] = t.shape;
    auto has = [&](const std::string &n) { return shape_of.count(n) != 0; };
    auto dim0 = [&](const char *n) {
        STRIX_CHECK(has(n), fn, ": missing tensor ", n);
        return shape_of[n][0];
    };

    // --- channel structure, derived from the weights and cross-checked against the meta ---
    dims_.z_dim = dim0("post_quant_conv.weight");
    dims_.enc_z = dim0("quant_conv.weight");
    STRIX_CHECK(dims_.enc_z == 2 * dims_.z_dim, fn, ": quant_conv out ", dims_.enc_z, " != 2*z_dim ", 2 * dims_.z_dim);
    STRIX_CHECK(shape_of["post_quant_conv.weight"].size() == 4 && shape_of["post_quant_conv.weight"][2] == 1 &&
                    shape_of["post_quant_conv.weight"][3] == 1,
                fn, ": post_quant_conv.weight must be [z, z, 1, 1]");
    dims_.base = dim0("encoder.conv_norm_out.weight");
    STRIX_CHECK(dim0("decoder.conv_in.weight") == dims_.base, fn, ": decoder.conv_in out != encoder base ",
                dims_.base);
    for (int64_t i = 0; i < 4; ++i) {
        dims_.down_c[i] = dim0(("encoder.down_blocks." + std::to_string(i) + ".resnets.0.conv1.weight").c_str());
        dims_.up_c[i] = dim0(("decoder.up_blocks." + std::to_string(i) + ".resnets.0.conv1.weight").c_str());
    }
    STRIX_CHECK(dims_.down_c[3] == dims_.base, fn, ": down_c[3]=", dims_.down_c[3], " != base=", dims_.base);
    STRIX_CHECK(dims_.up_c[0] == dims_.base, fn, ": up_c[0]=", dims_.up_c[0], " != base=", dims_.base);
    STRIX_CHECK(dim0("decoder.conv_norm_out.weight") == dims_.up_c[3], fn, ": decoder.conv_norm_out != up_c[3]");
    // conv_out.weight is [out=3, in=up_c[3], k, k]: the INPUT channels (dim 1) meet the last up block.
    STRIX_CHECK(shape_of["decoder.conv_out.weight"][1] == dims_.up_c[3], fn, ": decoder.conv_out in != up_c[3]");
    STRIX_CHECK(shape_of["encoder.conv_out.weight"][0] == dims_.enc_z, fn, ": encoder.conv_out out != enc_z");
    // conv_in.weight is [out=128, in=3, k, k]: the RGB input is dim 1.
    STRIX_CHECK(shape_of["encoder.conv_in.weight"][1] == 3, fn, ": encoder.conv_in in != 3");
    // The down/up sampler structure: blocks 0..2 downsample/upsample, the final block does not.
    for (int64_t i = 0; i < 4; ++i) {
        const bool ds = has("encoder.down_blocks." + std::to_string(i) + ".downsamplers.0.conv.weight");
        STRIX_CHECK(ds == (i < 3), fn, ": encoder.down_blocks.", i, " downsampler present=", ds, " expected ", i < 3);
        const bool us = has("decoder.up_blocks." + std::to_string(i) + ".upsamplers.0.conv.weight");
        STRIX_CHECK(us == (i < 3), fn, ": decoder.up_blocks.", i, " upsampler present=", us, " expected ", i < 3);
    }
    // Mid-block attention (single head, dim_head = base) on both sides.
    for (const char *side : {"encoder", "decoder"}) {
        const std::string p = std::string(side) + ".mid_block.attentions.0.";
        STRIX_CHECK(has(p + "to_q.weight") && has(p + "to_k.weight") && has(p + "to_v.weight") &&
                        has(p + "to_out.0.weight") && has(p + "group_norm.weight"),
                    fn, ": missing mid attention tensors under ", p);
        const std::vector<int64_t> expect_cc = {dims_.base, dims_.base};
        STRIX_CHECK(shape_of[p + "to_q.weight"] == expect_cc, fn, ": ", p, "to_q.weight shape");
        STRIX_CHECK(has(std::string(side) + ".mid_block.resnets.0.norm1.weight") &&
                        has(std::string(side) + ".mid_block.resnets.1.norm2.bias"),
                    fn, ": missing ", side, " mid resnets");
    }
    // Meta cross-checks (the converter stores the config values it read).
    STRIX_CHECK(f.meta("z_dim") == std::to_string(dims_.z_dim), fn, ": meta z_dim=", f.meta("z_dim"), " != ",
                dims_.z_dim);
    STRIX_CHECK(f.meta("in_channels") == "3" && f.meta("out_channels") == "3", fn, ": meta channels");
    STRIX_CHECK(f.meta("patch_size") == "2,2", fn, ": meta patch_size=", f.meta("patch_size"));
    dims_.patch = kPatch;
    dims_.spatial_scale = kSpatialScale;
    const std::string ss = f.meta("sample_size");  // informational (tile size on the diffusers side)
    (void)ss;

    // --- load every tensor the forward reads ---
    // Norm gammas/biases are widened to FP32 (the engine convention); conv/linear weights and biases
    // stay BF16 (vision_linear_bias adds the bias on the FP32 accumulator).
    auto is_norm_param = [](const std::string &n) {
        static const std::vector<std::string> suffixes = {"norm1.weight",  "norm1.bias",  "norm2.weight",
                                                          "norm2.bias",    "group_norm.weight", "group_norm.bias",
                                                          "conv_norm_out.weight", "conv_norm_out.bias"};
        for (const auto &s : suffixes)
            if (ends_with(n, s)) return true;
        return false;
    };
    for (const auto &t : f.tensors()) {
        const std::string &name = t.name;
        if (name.rfind("encoder.", 0) != 0 && name.rfind("decoder.", 0) != 0 && name.rfind("quant_conv.", 0) != 0 &&
            name.rfind("post_quant_conv.", 0) != 0)
            continue;
        if (is_norm_param(name)) {
            norm_params_[name] = upload_wide(w_->bf16(name, t.shape), t.shape[0], name);
        } else {
            weights_[name] = w_->bf16(name, t.shape);
        }
    }

    // The attention to_q/to_k/to_v are fused into one GEMM per side: the rows are independent dot
    // products, so the fused GEMM is arithmetically the three separate ones. BF16 rows concatenated.
    for (const char *side : {"encoder", "decoder"}) {
        const std::string p = std::string(side) + ".mid_block.attentions.0.";
        const int64_t C = dims_.base;
        std::vector<uint16_t> wq((size_t)3 * C * C), bq((size_t)3 * C);
        const char *parts[3] = {"to_q", "to_k", "to_v"};
        for (int64_t j = 0; j < 3; ++j) {
            const std::string wn = p + parts[j] + ".weight", bn = p + parts[j] + ".bias";
            STRIX_CHECK(has(wn) && has(bn), fn, ": missing ", wn, " / ", bn);
            std::vector<uint16_t> hw = read_back_bits(weights_[wn], C * C, fn);
            std::vector<uint16_t> hb = read_back_bits(weights_[bn], C, fn);
            std::memcpy(wq.data() + (size_t)j * C * C, hw.data(), (size_t)C * C * 2);
            std::memcpy(bq.data() + (size_t)j * C, hb.data(), (size_t)C * 2);
        }
        auto bw = std::make_unique<DeviceBuffer<uint16_t>>(DeviceBuffer<uint16_t>::from_host(
            wq, p + "to_qkv.weight (fused)"));
        weights_[p + "to_qkv.weight"] = bw->get();
        owned_u16_[p + "to_qkv.weight"] = std::move(bw);
        auto bb = std::make_unique<DeviceBuffer<uint16_t>>(
            DeviceBuffer<uint16_t>::from_host(bq, p + "to_qkv.bias (fused)"));
        weights_[p + "to_qkv.bias"] = bb->get();
        owned_u16_[p + "to_qkv.bias"] = std::move(bb);
    }

    // The encoder's conv_in has K = 3*9 = 27 (not a multiple of 16): a zero-padded [128, 32] copy of
    // the weight feeds im2col_3x3_ks's K = 32 unfold (the 5 pad columns are zero, so the GEMM adds
    // nothing for them).
    {
        const int64_t K = 27, Ks = 32, Cout = dims_.down_c[0];
        STRIX_CHECK(K == 3 * 9, fn, ": conv_in K assumption");
        std::vector<uint16_t> hw = read_back_bits(weights_["encoder.conv_in.weight"], Cout * K, fn);
        std::vector<uint16_t> padded((size_t)Cout * Ks, 0);
        for (int64_t r = 0; r < Cout; ++r)
            std::memcpy(padded.data() + (size_t)r * Ks, hw.data() + (size_t)r * K, (size_t)K * 2);
        auto b = std::make_unique<DeviceBuffer<uint16_t>>(
            DeviceBuffer<uint16_t>::from_host(padded, "encoder.conv_in.weight (K padded to 32)"));
        weights_["encoder.conv_in.weight_ks32"] = b->get();
        owned_u16_["encoder.conv_in.weight_ks32"] = std::move(b);
    }

    // --- the DiT BatchNorm stats: bf16 running_mean / running_var -> FP32 mean + sd = sqrt(var + eps) ---
    {
        const int64_t n = 4 * dims_.z_dim;
        STRIX_CHECK(has("bn.running_mean") && has("bn.running_var") && shape_of["bn.running_mean"][0] == n, fn,
                    ": bn running stats [", n, "]");
        std::vector<float> mean = read_back_wide(w_->bf16("bn.running_mean", shape_of["bn.running_mean"]), n, fn);
        std::vector<float> var = read_back_wide(w_->bf16("bn.running_var", shape_of["bn.running_var"]), n, fn);
        bn_mean_.resize((size_t)n);
        bn_sd_.resize((size_t)n);
        std::vector<float> dm((size_t)n), ds((size_t)n);
        for (int64_t j = 0; j < n; ++j) {
            bn_mean_[j] = mean[j];
            bn_sd_[j] = std::sqrt((double)var[j] + kFlux2BatchNormEps);
            dm[j] = (float)bn_mean_[j];
            ds[j] = (float)bn_sd_[j];
        }
        auto bm = std::make_unique<DeviceBuffer<float>>(DeviceBuffer<float>::from_host(dm, "bn.running_mean (fp32)"));
        bn_mean_dev_ = bm->get();
        owned_f_["bn.running_mean"] = std::move(bm);
        auto bs = std::make_unique<DeviceBuffer<float>>(DeviceBuffer<float>::from_host(ds, "bn.running_var (fp32 sd)"));
        bn_sd_dev_ = bs->get();
        owned_f_["bn.running_var"] = std::move(bs);
    }
}

float *Flux2Vae::upload_wide(const uint16_t *dev_bits, int64_t n, const std::string &name) {
    DeviceBuffer<float> buf =
        DeviceBuffer<float>::from_host(read_back_wide(dev_bits, n, "Flux2Vae::upload_wide"), name + " (fp32)");
    float *p = buf.get();
    owned_f_[name] = std::make_unique<DeviceBuffer<float>>(std::move(buf));
    return p;
}

std::vector<float> Flux2Vae::read_back_wide(const uint16_t *dev_bits, int64_t n, const char *fn) {
    std::vector<uint16_t> bits = read_back_bits(dev_bits, n, fn);
    std::vector<float> out((size_t)n);
    for (int64_t j = 0; j < n; ++j) {
        uint32_t u = (uint32_t)bits[j] << 16;  // bf16 bits into the high half of an fp32
        std::memcpy(&out[j], &u, 4);
    }
    return out;
}

std::vector<uint16_t> Flux2Vae::read_back_bits(const uint16_t *dev_bits, int64_t n, const char *fn) {
    std::vector<uint16_t> bits((size_t)n);
    STRIX_HIP_CHECK(hipMemcpy(bits.data(), dev_bits, (size_t)n * 2, hipMemcpyDeviceToHost), fn, ": read back ", n,
                    " bf16");
    return bits;
}

bool Flux2Vae::ends_with(const std::string &s, const std::string &suf) {
    return s.size() >= suf.size() && std::equal(suf.rbegin(), suf.rend(), s.rbegin());
}

const uint16_t *Flux2Vae::weight(const std::string &name) const {
    auto it = weights_.find(name);
    STRIX_CHECK(it != weights_.end(), "Flux2Vae: missing weight ", name);
    return it->second;
}

const float *Flux2Vae::norm_p(const std::string &name) const {
    auto it = norm_params_.find(name);
    STRIX_CHECK(it != norm_params_.end(), "Flux2Vae: missing norm param ", name);
    return it->second;
}

// ---------------------------------------------------------------- stages

void Flux2Vae::conv3x3(const void *x, int64_t H, int64_t W, int64_t Cin, int64_t Cout, const std::string &wname,
                       const std::string &bname, void *out, hipStream_t stream) const {
    const int64_t rows = H * W;
    const int64_t K = Cin * 9;
    STRIX_CHECK(K % 16 == 0, "Flux2Vae::conv3x3", ": K=", K, " not a multiple of 16 (use conv3x3_padk)");
    DeviceBuffer<uint16_t> col((size_t)rows * K, "flux2 vae im2col");
    kernels::im2col_3x3(x, col.get(), H, W, Cin, stream);
    kernels::vision_linear_bias(col.get(), weight(wname), weight(bname), out, rows, Cout, K, act_, stream);
}

void Flux2Vae::conv3x3_padk(const void *x, int64_t H, int64_t W, int64_t Cin, int64_t Cout, const std::string &wname,
                            const std::string &bname, void *out, hipStream_t stream) const {
    // The encoder's conv_in: K = Cin*9 = 27, unfolded to Ks = 32 zero columns against the load-time
    // zero-padded weight copy (wname must be the "_ks32" tensor).
    const int64_t rows = H * W;
    const int64_t K = Cin * 9;
    const int64_t Ks = (K + 15) / 16 * 16;
    STRIX_CHECK(wname.size() > 5 && wname.substr(wname.size() - 5) == "_ks32", "Flux2Vae::conv3x3_padk",
                ": wname=", wname, " must be the K-padded weight copy");
    DeviceBuffer<uint16_t> col((size_t)rows * Ks, "flux2 vae im2col ks");
    kernels::im2col_3x3_ks(x, col.get(), H, W, Cin, Ks, stream);
    kernels::vision_linear_bias(col.get(), weight(wname), weight(bname), out, rows, Cout, Ks, act_, stream);
}

void Flux2Vae::conv3x3_s2(const void *x, int64_t H, int64_t W, int64_t Cin, int64_t Cout, const std::string &wname,
                          const std::string &bname, void *out, hipStream_t stream) const {
    // Downsample2D: pad (0,1,0,1) + 3x3 stride-2 conv == im2col_3x3_s2 + GEMM.
    const int64_t Ho = (H - 2) / 2 + 1, Wo = (W - 2) / 2 + 1;
    const int64_t rows = Ho * Wo;
    const int64_t K = Cin * 9;
    STRIX_CHECK(K % 16 == 0, "Flux2Vae::conv3x3_s2", ": K=", K, " not a multiple of 16");
    DeviceBuffer<uint16_t> col((size_t)rows * K, "flux2 vae im2col s2");
    kernels::im2col_3x3_s2(x, col.get(), H, W, Cin, stream);
    kernels::vision_linear_bias(col.get(), weight(wname), weight(bname), out, rows, Cout, K, act_, stream);
}

void Flux2Vae::conv1x1(const void *x, int64_t rows, int64_t Cin, int64_t Cout, const std::string &wname,
                       const std::string &bname, void *out, hipStream_t stream) const {
    kernels::vision_linear_bias(x, weight(wname), weight(bname), out, rows, Cout, Cin, act_, stream);
}

void Flux2Vae::gn(const void *x, const std::string &wname, const std::string &bname, void *out, float *stats,
                  int64_t rows, int64_t C, hipStream_t stream) const {
    kernels::vae_groupnorm(x, norm_p(wname), norm_p(bname), out, stats, rows, C, kNormGroups, kGroupNormEps, stream);
}

void Flux2Vae::silu(void *x, int64_t n, hipStream_t stream) const { kernels::act_silu(x, n, act_, stream); }

void Flux2Vae::resnet(const void *x, int64_t H, int64_t W, int64_t Cin, int64_t Cout, const std::string &prefix,
                      void *out, float *stats, hipStream_t stream) const {
    const int64_t rows = H * W;
    // Shortcut: a 1x1 conv only when the block changes width (conv_shortcut exists iff in != out).
    DeviceBuffer<uint16_t> hbuf;
    const void *h = x;
    const std::string cs_w = prefix + "conv_shortcut.weight";
    if (weights_.count(cs_w)) {
        hbuf = DeviceBuffer<uint16_t>((size_t)rows * Cout, "flux2 vae cs");
        conv1x1(x, rows, Cin, Cout, cs_w, prefix + "conv_shortcut.bias", hbuf.get(), stream);
        h = hbuf.get();
    }
    // norm1 -> silu -> conv1
    DeviceBuffer<uint16_t> t1((size_t)rows * Cin, "flux2 vae t1");
    gn(x, prefix + "norm1.weight", prefix + "norm1.bias", t1.get(), stats, rows, Cin, stream);
    silu(t1.get(), rows * Cin, stream);
    DeviceBuffer<uint16_t> c1((size_t)rows * Cout, "flux2 vae c1");
    conv3x3(t1.get(), H, W, Cin, Cout, prefix + "conv1.weight", prefix + "conv1.bias", c1.get(), stream);
    // norm2 -> silu -> conv2 (in-place on c1: the GN stats passes only read, the apply pass is elementwise)
    gn(c1.get(), prefix + "norm2.weight", prefix + "norm2.bias", c1.get(), stats, rows, Cout, stream);
    silu(c1.get(), rows * Cout, stream);
    DeviceBuffer<uint16_t> c2((size_t)rows * Cout, "flux2 vae c2");
    conv3x3(c1.get(), H, W, Cout, Cout, prefix + "conv2.weight", prefix + "conv2.bias", c2.get(), stream);
    kernels::residual_add(c2.get(), h, out, rows * Cout, act_, stream);
}

void Flux2Vae::attention(const void *x, int64_t H, int64_t W, int64_t C, const std::string &prefix, void *out,
                         float *stats, hipStream_t stream) const {
    const int64_t rows = H * W;
    DeviceBuffer<uint16_t> t((size_t)rows * C, "flux2 vae attn gn");
    gn(x, prefix + "group_norm.weight", prefix + "group_norm.bias", t.get(), stats, rows, C, stream);
    DeviceBuffer<uint16_t> qkv((size_t)rows * 3 * C, "flux2 vae qkv");
    conv1x1(t.get(), rows, C, 3 * C, prefix + "to_qkv.weight", prefix + "to_qkv.bias", qkv.get(), stream);
    DeviceBuffer<uint16_t> attn((size_t)rows * C, "flux2 vae attn out");
    kernels::vae_attn(qkv.get(), attn.get(), rows, C, stream);
    DeviceBuffer<uint16_t> p((size_t)rows * C, "flux2 vae proj");
    conv1x1(attn.get(), rows, C, C, prefix + "to_out.0.weight", prefix + "to_out.0.bias", p.get(), stream);
    kernels::residual_add(p.get(), x, out, rows * C, act_, stream);
}

// ---------------------------------------------------------------- forward

void Flux2Vae::encode(const void *img, int64_t H, int64_t W, void *out_z, hipStream_t stream) const {
    const char *fn = "Flux2Vae::encode";
    STRIX_CHECK(img != nullptr && out_z != nullptr, fn, ": null pointer");
    STRIX_CHECK(H >= 8 && W >= 8 && H % 8 == 0 && W % 8 == 0, fn, ": H=", H, " W=", W, " (multiples of 8)");
    // GroupNorm scratch (mean | rstd, 2*kNormGroups FP32), one per forward call; the kernel layer owns nothing.
    DeviceBuffer<float> gn_stats((size_t)2 * kNormGroups, "flux2 vae gn stats");

    // conv_in (3x3, 3 -> 128; K = 27 -> the padded unfold).
    DeviceBuffer<uint16_t> x((size_t)H * W * dims_.down_c[0], "flux2 vae enc x");
    conv3x3_padk(img, H, W, 3, dims_.down_c[0], "encoder.conv_in.weight_ks32", "encoder.conv_in.bias", x.get(),
                 stream);
    int64_t Hc = H, Wc = W;

    // 4 down blocks: 2 resnets each + Downsample2D on blocks 0..2.
    for (int64_t i = 0; i < 4; ++i) {
        const std::string p = "encoder.down_blocks." + std::to_string(i) + ".";
        DeviceBuffer<uint16_t> y((size_t)Hc * Wc * dims_.down_c[i], "flux2 vae enc r0");
        resnet(x.get(), Hc, Wc, i == 0 ? dims_.down_c[0] : dims_.down_c[i - 1], dims_.down_c[i], p + "resnets.0.",
               y.get(), gn_stats.get(), stream);
        DeviceBuffer<uint16_t> z((size_t)Hc * Wc * dims_.down_c[i], "flux2 vae enc r1");
        resnet(y.get(), Hc, Wc, dims_.down_c[i], dims_.down_c[i], p + "resnets.1.", z.get(), gn_stats.get(), stream);
        if (i < 3) {
            DeviceBuffer<uint16_t> d((size_t)((Hc - 2) / 2 + 1) * ((Wc - 2) / 2 + 1) * dims_.down_c[i],
                                     "flux2 vae enc ds");
            conv3x3_s2(z.get(), Hc, Wc, dims_.down_c[i], dims_.down_c[i], p + "downsamplers.0.conv.weight",
                       p + "downsamplers.0.conv.bias", d.get(), stream);
            Hc = (Hc - 2) / 2 + 1;
            Wc = (Wc - 2) / 2 + 1;
            x = std::move(d);
        } else {
            x = std::move(z);
        }
    }

    // mid_block: resnet0 -> attention -> resnet1 (base channels).
    {
        DeviceBuffer<uint16_t> y((size_t)Hc * Wc * dims_.base, "flux2 vae enc mid0");
        resnet(x.get(), Hc, Wc, dims_.base, dims_.base, "encoder.mid_block.resnets.0.", y.get(), gn_stats.get(),
               stream);
        x = std::move(y);
    }
    {
        DeviceBuffer<uint16_t> y((size_t)Hc * Wc * dims_.base, "flux2 vae enc midattn");
        attention(x.get(), Hc, Wc, dims_.base, "encoder.mid_block.attentions.0.", y.get(), gn_stats.get(), stream);
        x = std::move(y);
    }
    {
        DeviceBuffer<uint16_t> y((size_t)Hc * Wc * dims_.base, "flux2 vae enc mid1");
        resnet(x.get(), Hc, Wc, dims_.base, dims_.base, "encoder.mid_block.resnets.1.", y.get(), gn_stats.get(),
               stream);
        x = std::move(y);
    }

    // conv_norm_out -> silu -> conv_out (3x3, base -> enc_z) -> quant_conv (1x1) -> mode = first z_dim.
    const int64_t rows_lat = Hc * Wc;
    {
        DeviceBuffer<uint16_t> y((size_t)rows_lat * dims_.base, "flux2 vae enc normout");
        gn(x.get(), "encoder.conv_norm_out.weight", "encoder.conv_norm_out.bias", y.get(), gn_stats.get(), rows_lat,
           dims_.base, stream);
        x = std::move(y);
    }
    silu(x.get(), rows_lat * dims_.base, stream);
    {
        DeviceBuffer<uint16_t> y((size_t)rows_lat * dims_.enc_z, "flux2 vae enc convout");
        conv3x3(x.get(), Hc, Wc, dims_.base, dims_.enc_z, "encoder.conv_out.weight", "encoder.conv_out.bias",
                y.get(), stream);
        x = std::move(y);
    }
    {
        DeviceBuffer<uint16_t> y((size_t)rows_lat * dims_.enc_z, "flux2 vae quant");
        conv1x1(x.get(), rows_lat, dims_.enc_z, dims_.enc_z, "quant_conv.weight", "quant_conv.bias", y.get(), stream);
        x = std::move(y);
    }
    kernels::vae_slice_cols(x.get(), out_z, rows_lat, dims_.enc_z, dims_.z_dim, stream);
}

void Flux2Vae::decode(const void *z, int64_t H_lat, int64_t W_lat, void *out, hipStream_t stream) const {
    const char *fn = "Flux2Vae::decode";
    STRIX_CHECK(z != nullptr && out != nullptr, fn, ": null pointer");
    STRIX_CHECK(H_lat >= 1 && W_lat >= 1, fn, ": H_lat=", H_lat, " W_lat=", W_lat);
    const int64_t rows0 = H_lat * W_lat;
    // GroupNorm scratch (mean | rstd), one per forward call (see encode).
    DeviceBuffer<float> gn_stats((size_t)2 * kNormGroups, "flux2 vae gn stats");

    // post_quant_conv (1x1, z_dim -> z_dim).
    DeviceBuffer<uint16_t> x((size_t)rows0 * dims_.z_dim, "flux2 vae dec x");
    conv1x1(z, rows0, dims_.z_dim, dims_.z_dim, "post_quant_conv.weight", "post_quant_conv.bias", x.get(), stream);
    // conv_in (3x3, z_dim -> base).
    DeviceBuffer<uint16_t> x2((size_t)rows0 * dims_.base, "flux2 vae dec conv_in");
    conv3x3(x.get(), H_lat, W_lat, dims_.z_dim, dims_.base, "decoder.conv_in.weight", "decoder.conv_in.bias",
            x2.get(), stream);
    int64_t H = H_lat, W = W_lat;
    x = std::move(x2);

    // mid_block: resnet0 -> attention -> resnet1.
    {
        DeviceBuffer<uint16_t> y((size_t)rows0 * dims_.base, "flux2 vae dec mid0");
        resnet(x.get(), H, W, dims_.base, dims_.base, "decoder.mid_block.resnets.0.", y.get(), gn_stats.get(),
               stream);
        x = std::move(y);
    }
    {
        DeviceBuffer<uint16_t> y((size_t)rows0 * dims_.base, "flux2 vae dec midattn");
        attention(x.get(), H, W, dims_.base, "decoder.mid_block.attentions.0.", y.get(), gn_stats.get(), stream);
        x = std::move(y);
    }
    {
        DeviceBuffer<uint16_t> y((size_t)rows0 * dims_.base, "flux2 vae dec mid1");
        resnet(x.get(), H, W, dims_.base, dims_.base, "decoder.mid_block.resnets.1.", y.get(), gn_stats.get(),
               stream);
        x = std::move(y);
    }

    // 4 up blocks: 3 resnets each + (i < 3) nearest-2x + resample conv.
    for (int64_t i = 0; i < 4; ++i) {
        const std::string p = "decoder.up_blocks." + std::to_string(i) + ".";
        const int64_t rows = H * W;
        const int64_t in_c = (i == 0) ? dims_.base : dims_.up_c[i - 1];
        DeviceBuffer<uint16_t> y1((size_t)rows * dims_.up_c[i], "flux2 vae dec u0");
        resnet(x.get(), H, W, in_c, dims_.up_c[i], p + "resnets.0.", y1.get(), gn_stats.get(), stream);
        DeviceBuffer<uint16_t> y2((size_t)rows * dims_.up_c[i], "flux2 vae dec u1");
        resnet(y1.get(), H, W, dims_.up_c[i], dims_.up_c[i], p + "resnets.1.", y2.get(), gn_stats.get(), stream);
        DeviceBuffer<uint16_t> y3((size_t)rows * dims_.up_c[i], "flux2 vae dec u2");
        resnet(y2.get(), H, W, dims_.up_c[i], dims_.up_c[i], p + "resnets.2.", y3.get(), gn_stats.get(), stream);
        if (i < 3) {
            // Upsample2D: nearest 2x (dup_up3d mode 0) then the 3x3 resample conv.
            DeviceBuffer<uint16_t> up((size_t)(4 * rows) * dims_.up_c[i], "flux2 vae dec up");
            kernels::dup_up3d(y3.get(), up.get(), H, W, dims_.up_c[i], dims_.up_c[i], 0, stream);
            DeviceBuffer<uint16_t> rs((size_t)(4 * rows) * dims_.up_c[i], "flux2 vae dec resample");
            conv3x3(up.get(), 2 * H, 2 * W, dims_.up_c[i], dims_.up_c[i], p + "upsamplers.0.conv.weight",
                    p + "upsamplers.0.conv.bias", rs.get(), stream);
            H *= 2;
            W *= 2;
            x = std::move(rs);
        } else {
            x = std::move(y3);
        }
    }

    // conv_norm_out -> silu -> conv_out (3x3, up_c[3] -> 3). No clamp: diffusers returns the raw
    // conv_out; the pipeline's postprocess clips at uint8 conversion.
    const int64_t rows = H * W;
    {
        DeviceBuffer<uint16_t> y((size_t)rows * dims_.up_c[3], "flux2 vae dec normout");
        gn(x.get(), "decoder.conv_norm_out.weight", "decoder.conv_norm_out.bias", y.get(), gn_stats.get(), rows,
           dims_.up_c[3], stream);
        x = std::move(y);
    }
    silu(x.get(), rows * dims_.up_c[3], stream);
    {
        DeviceBuffer<uint16_t> y((size_t)rows * 3, "flux2 vae dec convout");
        conv3x3(x.get(), H, W, dims_.up_c[3], 3, "decoder.conv_out.weight", "decoder.conv_out.bias", y.get(), stream);
        x = std::move(y);
    }
    STRIX_HIP_CHECK(hipMemcpyAsync(out, x.get(), (size_t)rows * 3 * 2, hipMemcpyDeviceToDevice, stream), fn,
                    ": out copy");
}

void Flux2Vae::encode_dit(const void *img, int64_t H, int64_t W, void *out_tok, hipStream_t stream) const {
    const char *fn = "Flux2Vae::encode_dit";
    STRIX_CHECK(img != nullptr && out_tok != nullptr, fn, ": null pointer");
    STRIX_CHECK(H % 16 == 0 && W % 16 == 0 && H >= 16 && W >= 16, fn, ": H=", H, " W=", W, " (multiples of 16)");
    const int64_t H_lat = H / kSpatialScale, W_lat = W / kSpatialScale;
    DeviceBuffer<uint16_t> z((size_t)H_lat * W_lat * dims_.z_dim, "flux2 vae dit z");
    encode(img, H, W, z.get(), stream);
    // patchify 2x2 + bn normalize: [(H/16)*(W/16), 4*z_dim] tokens, row-major, channel c*4+ph*2+pw.
    const int64_t rows_tok = (H_lat / 2) * (W_lat / 2);
    DeviceBuffer<uint16_t> tok((size_t)rows_tok * 4 * dims_.z_dim, "flux2 vae dit tok");
    kernels::vae_patchify_bn(z.get(), tok.get(), H_lat, W_lat, dims_.z_dim, bn_mean_dev_, bn_sd_dev_, stream);
    STRIX_HIP_CHECK(hipMemcpyAsync(out_tok, tok.get(), (size_t)rows_tok * 4 * dims_.z_dim * 2,
                                   hipMemcpyDeviceToDevice, stream),
                    fn, ": out copy");
}

void Flux2Vae::decode_dit(const void *tok, int64_t H_tok, int64_t W_tok, void *out, hipStream_t stream) const {
    const char *fn = "Flux2Vae::decode_dit";
    STRIX_CHECK(tok != nullptr && out != nullptr, fn, ": null pointer");
    STRIX_CHECK(H_tok >= 1 && W_tok >= 1, fn, ": H_tok=", H_tok, " W_tok=", W_tok);
    // denormalize (x * sd + mean) + un-patchify -> the (2*H_tok x 2*W_tok) latent grid, then decode.
    const int64_t H_lat = 2 * H_tok, W_lat = 2 * W_tok;
    DeviceBuffer<uint16_t> z((size_t)H_lat * W_lat * dims_.z_dim, "flux2 vae dit z");
    kernels::vae_unpatchify_denorm(tok, z.get(), H_tok, W_tok, dims_.z_dim, bn_mean_dev_, bn_sd_dev_, stream);
    decode(z.get(), H_lat, W_lat, out, stream);
}

}  // namespace strix
