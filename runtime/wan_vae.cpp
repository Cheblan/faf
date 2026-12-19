#include "runtime/wan_vae.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/dit_adaln.hpp"  // act_silu
#include "kernels/norm.hpp"       // rmsnorm_standard
#include "kernels/residual.hpp"   // residual_add
#include "kernels/vae.hpp"        // vae_attn, clamp_range
#include "kernels/vision.hpp"     // vision_linear_bias
#include "kernels/wan_vae.hpp"    // im2col_causal, im2col_2d_3x3, nearest2x, temporal_interleave,
                                   // dup_up3d_temporal, unpatchify

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strix {

// ---------------------------------------------------------------- load

WanVae::WanVae(const std::string &path, kernels::Act act) : path_(path), act_(act) {
    const char *fn = "WanVae";
    STRIX_CHECK(act == kernels::Act::BF16, fn, ": only BF16 is supported, got ", kernels::act_name(act));
    w_ = std::make_unique<FafDevice>(path, 8);
    const auto &f = w_->file();
    STRIX_CHECK(f.meta("model").find("Wan2.2") != std::string::npos, fn, ": model=", f.meta("model"));

    std::unordered_map<std::string, std::vector<int64_t>> shape_of;
    for (const auto &t : f.tensors()) shape_of[t.name] = t.shape;

    // Load every decoder / post_quant tensor. Gammas are widened to FP32 (the engine convention);
    // conv/linear weights and biases stay BF16 (vision_linear_bias adds the bias on the FP32 accumulator).
    for (const auto &t : f.tensors()) {
        const std::string &name = t.name;
        if (name.rfind("decoder.", 0) != 0 && name.rfind("post_quant_conv.", 0) != 0) continue;
        const auto &sh = shape_of[name];
        if (ends_with(name, ".gamma")) {
            gammas_[name] = upload_wide(w_->bf16(name, sh), sh[0], name);
        } else {
            weights_[name] = w_->bf16(name, sh);
        }
    }

    // Derive + validate the channel structure from the weights themselves.
    auto dim0 = [&](const char *n) {
        STRIX_CHECK(shape_of.count(n), fn, ": missing tensor ", n);
        return shape_of[n][0];
    };
    auto dim1 = [&](const char *n) {
        STRIX_CHECK(shape_of.count(n), fn, ": missing tensor ", n);
        STRIX_CHECK(shape_of[n].size() >= 2, fn, ": ", n, " rank < 2");
        return shape_of[n][1];
    };
    dims_.z_dim = dim0("post_quant_conv.weight");
    dims_.conv_in_c = dim0("decoder.conv_in.weight");
    STRIX_CHECK(shape_of.count("decoder.conv_out.weight"), fn, ": missing decoder.conv_out.weight");
    dims_.out_ch = shape_of["decoder.conv_out.weight"][0];
    dims_.base = shape_of["decoder.conv_out.weight"][1];
    for (int64_t i = 0; i < 4; ++i) {
        const std::string n = "decoder.up_blocks." + std::to_string(i) + ".resnets.0.conv1.weight";
        STRIX_CHECK(shape_of.count(n), fn, ": missing ", n);
        dims_.up_out[i] = shape_of[n][0];
        dims_.up_in[i] = shape_of[n][1];
    }
    STRIX_CHECK(dims_.up_in[0] == dims_.conv_in_c, fn, ": up_in[0]=", dims_.up_in[0], " != conv_in_c=", dims_.conv_in_c);
    for (int64_t i = 1; i < 4; ++i)
        STRIX_CHECK(dims_.up_in[i] == dims_.up_out[i - 1], fn, ": up_in[", i, "]=", dims_.up_in[i],
                    " != up_out[", i - 1, "]=", dims_.up_out[i - 1]);
    STRIX_CHECK(dims_.up_out[3] == dims_.base, fn, ": up_out[3]=", dims_.up_out[3], " != base=", dims_.base);
    STRIX_CHECK(dims_.out_ch % (dims_.patch * dims_.patch) == 0, fn, ": out_ch=", dims_.out_ch,
                " not divisible by patch^2=", dims_.patch * dims_.patch);

    const std::string ss = f.meta("spatial_scale");
    dims_.spatial_scale = ss.empty() ? 16 : std::stoll(ss);
    const std::string ts = f.meta("temporal_scale");
    dims_.temporal_scale = ts.empty() ? 4 : std::stoll(ts);

    // Denormalization statistics (the sampling loop applies z * std + mean before decode). The
    // converter stores vae/config.json's latents_mean / latents_std as comma-separated %.6g meta.
    auto parse_meta_doubles = [&](const char *key) {
        std::vector<double> out;
        const std::string s = f.meta(key);  // throws, naming the file, if absent
        const char *p = s.c_str();
        while (*p) {
            char *end = nullptr;
            const double v = std::strtod(p, &end);
            if (end == p) break;
            out.push_back(v);
            p = end;
            if (*p == ',') ++p;
        }
        STRIX_CHECK((int64_t)out.size() == dims_.z_dim, fn, ": meta ", key, " has ", out.size(), " values, expected ",
                    dims_.z_dim);
        return out;
    };
    latents_mean_ = parse_meta_doubles("latents_mean");
    latents_std_ = parse_meta_doubles("latents_std");
}

float *WanVae::upload_wide(const uint16_t *dev_bits, int64_t n, const std::string &name) {
    DeviceBuffer<float> buf =
        DeviceBuffer<float>::from_host(read_back_wide(dev_bits, n, "WanVae::upload_wide"), name);
    float *p = buf.get();
    widened_.push_back(std::move(buf));
    return p;
}

std::vector<float> WanVae::read_back_wide(const uint16_t *dev_bits, int64_t n, const char *fn) {
    std::vector<uint16_t> bits((size_t)n);
    STRIX_HIP_CHECK(hipMemcpy(bits.data(), dev_bits, (size_t)n * 2, hipMemcpyDeviceToHost), fn, ": read back ", n,
                    " bf16");
    std::vector<float> out((size_t)n);
    for (int64_t j = 0; j < n; ++j) {
        uint32_t u = (uint32_t)bits[j] << 16;  // bf16 bits into the high half of an fp32
        std::memcpy(&out[j], &u, 4);
    }
    return out;
}

bool WanVae::ends_with(const std::string &s, const std::string &suf) {
    return s.size() >= suf.size() && std::equal(suf.rbegin(), suf.rend(), s.rbegin());
}

const uint16_t *WanVae::weight(const std::string &name) const {
    auto it = weights_.find(name);
    STRIX_CHECK(it != weights_.end(), "WanVae: missing weight ", name);
    return it->second;
}

const float *WanVae::gamma(const std::string &name) const {
    auto it = gammas_.find(name);
    STRIX_CHECK(it != gammas_.end(), "WanVae: missing gamma ", name);
    return it->second;
}

// ---------------------------------------------------------------- stages

void WanVae::conv3d(const void *x, const void *cache, int64_t T, int64_t H, int64_t W, int64_t Cin, int64_t Cout,
                    const std::string &wname, const std::string &bname, int64_t kt, int64_t kh, int64_t kw,
                    int64_t pad_h, int64_t pad_w, int64_t front_pad, int64_t cache_T, void *out,
                    hipStream_t stream) const {
    const int64_t rows = T * H * W;
    const int64_t K = Cin * kt * kh * kw;
    DeviceBuffer<uint16_t> col((size_t)rows * K, "wan im2col_causal");
    kernels::im2col_causal(x, cache, col.get(), T, H, W, Cin, kt, kh, kw, pad_h, pad_w, front_pad, cache_T, stream);
    kernels::vision_linear_bias(col.get(), weight(wname), weight(bname), out, rows, Cout, K, act_, stream);
}

void WanVae::conv1x1(const void *x, int64_t rows, int64_t Cin, int64_t Cout, const std::string &wname,
                     const std::string &bname, void *out, hipStream_t stream) const {
    kernels::vision_linear_bias(x, weight(wname), weight(bname), out, rows, Cout, Cin, act_, stream);
}

void WanVae::conv2d_3x3(const void *x, int64_t T, int64_t H, int64_t W, int64_t Cin, int64_t Cout,
                        const std::string &wname, const std::string &bname, void *out, hipStream_t stream) const {
    const int64_t rows = T * H * W;
    const int64_t K = Cin * 9;
    DeviceBuffer<uint16_t> col((size_t)rows * K, "wan im2col_2d");
    kernels::im2col_2d_3x3(x, col.get(), T, H, W, Cin, stream);
    kernels::vision_linear_bias(col.get(), weight(wname), weight(bname), out, rows, Cout, K, act_, stream);
}

void WanVae::rms(const void *x, const std::string &gname, void *out, int64_t rows, int64_t D,
                 hipStream_t stream) const {
    kernels::rmsnorm_standard(x, gamma(gname), out, rows, D, 0.0f, act_, stream);
}

void WanVae::silu(void *x, int64_t n, hipStream_t stream) const { kernels::act_silu(x, n, act_, stream); }

void WanVae::resnet(const void *x, const void *cache1, const void *cache2, int64_t T, int64_t H, int64_t W, int64_t Cin,
                    int64_t Cout, const std::string &prefix, int64_t front_pad, int64_t cache_T, void *out,
                    hipStream_t stream) const {
    const int64_t rows = T * H * W;
    // Shortcut: a 1x1x1 conv only when the block changes width (conv_shortcut exists iff in != out).
    DeviceBuffer<uint16_t> hbuf;
    const void *h = x;
    const std::string cs_w = prefix + "conv_shortcut.weight";
    if (weights_.count(cs_w)) {
        hbuf = DeviceBuffer<uint16_t>((size_t)rows * Cout, "wan cs");
        conv1x1(x, rows, Cin, Cout, cs_w, prefix + "conv_shortcut.bias", hbuf.get(), stream);
        h = hbuf.get();
    }
    // norm1 -> silu -> conv1 (causal 3x3x3)
    DeviceBuffer<uint16_t> t1((size_t)rows * Cin, "wan t1");
    rms(x, prefix + "norm1.gamma", t1.get(), rows, Cin, stream);
    silu(t1.get(), rows * Cin, stream);
    DeviceBuffer<uint16_t> c1((size_t)rows * Cout, "wan c1");
    conv3d(t1.get(), cache1, T, H, W, Cin, Cout, prefix + "conv1.weight", prefix + "conv1.bias", 3, 3, 3, 1, 1,
           front_pad, cache_T, c1.get(), stream);
    // norm2 -> silu -> conv2 (in-place on c1)
    rms(c1.get(), prefix + "norm2.gamma", c1.get(), rows, Cout, stream);
    silu(c1.get(), rows * Cout, stream);
    DeviceBuffer<uint16_t> c2((size_t)rows * Cout, "wan c2");
    conv3d(c1.get(), cache2, T, H, W, Cout, Cout, prefix + "conv2.weight", prefix + "conv2.bias", 3, 3, 3, 1, 1,
           front_pad, cache_T, c2.get(), stream);
    kernels::residual_add(c2.get(), h, out, rows * Cout, act_, stream);
}

void WanVae::attention(const void *x, int64_t T, int64_t H, int64_t W, int64_t C, const std::string &prefix, void *out,
                       hipStream_t stream) const {
    // Single-head spatial attention per frame (the mid-block always runs at T=1 per chunk).
    STRIX_CHECK(T == 1, "WanVae::attention: mid attention expects T=1, got ", T);
    const int64_t rows = H * W;
    DeviceBuffer<uint16_t> t((size_t)rows * C, "wan attn_norm");
    rms(x, prefix + "norm.gamma", t.get(), rows, C, stream);
    DeviceBuffer<uint16_t> qkv((size_t)rows * 3 * C, "wan qkv");
    conv1x1(t.get(), rows, C, 3 * C, prefix + "to_qkv.weight", prefix + "to_qkv.bias", qkv.get(), stream);
    DeviceBuffer<uint16_t> attn((size_t)rows * C, "wan attn_out");
    kernels::vae_attn(qkv.get(), attn.get(), rows, C, stream);
    DeviceBuffer<uint16_t> p((size_t)rows * C, "wan proj");
    conv1x1(attn.get(), rows, C, C, prefix + "proj.weight", prefix + "proj.bias", p.get(), stream);
    kernels::residual_add(p.get(), x, out, rows * C, act_, stream);
}

// ---------------------------------------------------------------- forward

void WanVae::decode(const void *z, int64_t T_lat, int64_t H_lat, int64_t W_lat, void *out,
                    hipStream_t stream) const {
    const char *fn = "WanVae::decode";
    STRIX_CHECK(z != nullptr && out != nullptr, fn, ": null pointer");
    STRIX_CHECK(T_lat >= 1 && H_lat >= 1 && W_lat >= 1, fn, ": T_lat=", T_lat, " H_lat=", H_lat, " W_lat=", W_lat);
    // The chunked frame loop with per-site temporal caches lands next; a single latent frame needs no
    // cache (every causal conv runs with front_pad=2 and the upsampler takes the "Rep" first-chunk branch).
    STRIX_CHECK(T_lat == 1, fn, ": T_lat=", T_lat, " > 1 not implemented yet (cache path pending)");

    const int64_t Z = dims_.z_dim;
    int64_t H = H_lat, W = W_lat;
    const int64_t rows0 = H * W;

    // post_quant_conv (1x1x1, Z -> Z), then conv_in (3x3x3 causal, Z -> conv_in_c).
    DeviceBuffer<uint16_t> x((size_t)rows0 * Z, "wan x");
    conv1x1(z, rows0, Z, Z, "post_quant_conv.weight", "post_quant_conv.bias", x.get(), stream);
    {
        DeviceBuffer<uint16_t> y((size_t)rows0 * dims_.conv_in_c, "wan conv_in");
        conv3d(x.get(), nullptr, 1, H, W, Z, dims_.conv_in_c, "decoder.conv_in.weight", "decoder.conv_in.bias", 3, 3, 3,
               1, 1, 2, 0, y.get(), stream);
        x = std::move(y);
    }

    // mid_block: resnet0 -> attention -> resnet1 (all at T=1, H_lat x W_lat, conv_in_c channels).
    const int64_t Mc = dims_.conv_in_c;
    {
        DeviceBuffer<uint16_t> y((size_t)rows0 * Mc, "wan mid0");
        resnet(x.get(), nullptr, nullptr, 1, H, W, Mc, Mc, "decoder.mid_block.resnets.0.", 2, 0, y.get(), stream);
        x = std::move(y);
    }
    {
        DeviceBuffer<uint16_t> y((size_t)rows0 * Mc, "wan midattn");
        attention(x.get(), 1, H, W, Mc, "decoder.mid_block.attentions.0.", y.get(), stream);
        x = std::move(y);
    }
    {
        DeviceBuffer<uint16_t> y((size_t)rows0 * Mc, "wan mid1");
        resnet(x.get(), nullptr, nullptr, 1, H, W, Mc, Mc, "decoder.mid_block.resnets.1.", 2, 0, y.get(), stream);
        x = std::move(y);
    }

    // up_blocks 0..3: 3 resnets each; blocks 0/1 = upsample3d, block 2 = upsample2d, block 3 = none.
    // For the single (first) chunk the upsample3d time_conv is skipped ("Rep" branch), so the upsampler
    // is just nearest-2x + resample conv2d, and the DupUp3D avg-shortcut trims ft-1 leading frames.
    for (int64_t i = 0; i < 4; ++i) {
        const int64_t in_c = dims_.up_in[i], out_c = dims_.up_out[i];
        const std::string prefix = "decoder.up_blocks." + std::to_string(i) + ".";
        const int64_t rows = H * W;
        DeviceBuffer<uint16_t> x_copy((size_t)rows * in_c, "wan xcopy");
        STRIX_HIP_CHECK(hipMemcpyAsync(x_copy.get(), x.get(), (size_t)rows * in_c * 2, hipMemcpyDeviceToDevice, stream),
                        fn, ": xcopy");
        int64_t cur_c = in_c;
        for (int64_t j = 0; j < 3; ++j) {
            const int64_t rc_in = (j == 0) ? in_c : cur_c;
            const int64_t rc_out = (j == 0) ? out_c : cur_c;
            DeviceBuffer<uint16_t> y((size_t)rows * rc_out, "wan resnet");
            resnet(x.get(), nullptr, nullptr, 1, H, W, rc_in, rc_out, prefix + "resnets." + std::to_string(j) + ".", 2,
                   0, y.get(), stream);
            x = std::move(y);
            cur_c = rc_out;
        }
        STRIX_CHECK(cur_c == out_c, fn, ": up_block ", i, " resnets ended at ", cur_c, " channels, expected ", out_c);
        if (i < 3) {  // up_flag: upsampler + DupUp3D avg-shortcut
            const int64_t H2 = 2 * H, W2 = 2 * W;
            const int64_t rows2 = H2 * W2;
            // nearest-2x (the resample's Upsample step), then the 3x3 resample conv2d.
            DeviceBuffer<uint16_t> up((size_t)rows2 * out_c, "wan up");
            kernels::nearest2x(x.get(), up.get(), 1, H, W, out_c, stream);
            DeviceBuffer<uint16_t> rs((size_t)rows2 * out_c, "wan resample");
            conv2d_3x3(up.get(), 1, H2, W2, out_c, out_c, prefix + "upsampler.resample.1.weight",
                       prefix + "upsampler.resample.1.bias", rs.get(), stream);
            // DupUp3D avg-shortcut from the pre-resnet feature map (ft=2 for upsample3d, ft=1 for upsample2d).
            const int64_t ft = (i < 2) ? 2 : 1;
            DeviceBuffer<uint16_t> skip((size_t)rows2 * out_c, "wan skip");
            kernels::dup_up3d_temporal(x_copy.get(), skip.get(), 1, H, W, in_c, out_c, ft, 2, true, stream);
            DeviceBuffer<uint16_t> y((size_t)rows2 * out_c, "wan upout");
            kernels::residual_add(rs.get(), skip.get(), y.get(), rows2 * out_c, act_, stream);
            x = std::move(y);
            H = H2;
            W = W2;
        }
    }

    // norm_out -> silu -> conv_out (3x3x3 causal, base -> out_ch) -> unpatchify -> clamp[-1, 1].
    const int64_t rows = H * W;
    {
        DeviceBuffer<uint16_t> y((size_t)rows * dims_.base, "wan normout");
        rms(x.get(), "decoder.norm_out.gamma", y.get(), rows, dims_.base, stream);
        x = std::move(y);
    }
    silu(x.get(), rows * dims_.base, stream);
    DeviceBuffer<uint16_t> co((size_t)rows * dims_.out_ch, "wan convout");
    conv3d(x.get(), nullptr, 1, H, W, dims_.base, dims_.out_ch, "decoder.conv_out.weight", "decoder.conv_out.bias", 3,
           3, 3, 1, 1, 2, 0, co.get(), stream);
    const int64_t c = dims_.out_ch / (dims_.patch * dims_.patch);  // 12 -> 3
    const int64_t Ho = H * dims_.patch, Wo = W * dims_.patch;
    DeviceBuffer<uint16_t> un((size_t)Ho * Wo * c, "wan unpatch");
    kernels::unpatchify(co.get(), un.get(), 1, H, W, c, dims_.patch, stream);
    kernels::clamp_range(un.get(), Ho * Wo * c, -1.0f, 1.0f, stream);
    STRIX_HIP_CHECK(hipMemcpyAsync(out, un.get(), (size_t)Ho * Wo * c * 2, hipMemcpyDeviceToDevice, stream), fn,
                    ": out copy");
}

}  // namespace strix
