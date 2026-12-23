#include "runtime/qwen_image_vae.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/dit_adaln.hpp"  // act_silu
#include "kernels/norm.hpp"       // rmsnorm_standard
#include "kernels/residual.hpp"   // residual_add
#include "kernels/vae.hpp"        // im2col_3x3, dup_up3d, vae_attn, clamp_range
#include "kernels/vision.hpp"     // vision_linear_bias

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strix {

namespace {
constexpr int64_t kSpatialScale = 16;  // latent -> image spatial factor (4 upsamples of 2x)
}  // namespace

// ---------------------------------------------------------------- load

QwenImageVae::QwenImageVae(const std::string &path, kernels::Act act) : path_(path), act_(act) {
    const char *fn = "QwenImageVae";
    STRIX_CHECK(act == kernels::Act::BF16, fn, ": only BF16 is supported, got ", kernels::act_name(act));
    w_ = std::make_unique<FafDevice>(path, 8);
    const auto &f = w_->file();
    STRIX_CHECK(f.meta("arch") == "qwen_image_vae", fn, ": arch=", f.meta("arch"));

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
    dims_.z_dim = dim0("post_quant_conv.weight");
    dims_.conv_in_c = dim0("decoder.conv_in.weight");
    STRIX_CHECK(shape_of.count("decoder.conv_out.weight"), fn, ": missing decoder.conv_out.weight");
    dims_.base = shape_of["decoder.conv_out.weight"][1];
    for (int64_t i = 0; i < 5; ++i) {
        const std::string n = "decoder.up_blocks." + std::to_string(i) + ".resnets.0.conv1.weight";
        STRIX_CHECK(shape_of.count(n), fn, ": missing ", n);
        dims_.up_out[i] = shape_of[n][0];
        dims_.up_in[i] = shape_of[n][1];
    }
    STRIX_CHECK(dims_.up_in[0] == dims_.conv_in_c, fn, ": up_in[0]=", dims_.up_in[0], " != conv_in_c=", dims_.conv_in_c);
    for (int64_t i = 1; i < 5; ++i)
        STRIX_CHECK(dims_.up_in[i] == dims_.up_out[i - 1], fn, ": up_in[", i, "]=", dims_.up_in[i],
                    " != up_out[", i - 1, "]=", dims_.up_out[i - 1]);
    STRIX_CHECK(dims_.up_out[4] == dims_.base, fn, ": up_out[4]=", dims_.up_out[4], " != base=", dims_.base);

    const std::string ss = f.meta("scale_factor_spatial");
    dims_.spatial_scale = ss.empty() ? kSpatialScale : std::stoll(ss);
    STRIX_CHECK(dims_.spatial_scale == kSpatialScale, fn, ": spatial_scale=", dims_.spatial_scale, " != ", kSpatialScale);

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

float *QwenImageVae::upload_wide(const uint16_t *dev_bits, int64_t n, const std::string &name) {
    DeviceBuffer<float> buf = DeviceBuffer<float>::from_host(read_back_wide(dev_bits, n, "QwenImageVae::upload_wide"),
                                                             name);
    float *p = buf.get();
    widened_.push_back(std::move(buf));
    return p;
}

std::vector<float> QwenImageVae::read_back_wide(const uint16_t *dev_bits, int64_t n, const char *fn) {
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

bool QwenImageVae::ends_with(const std::string &s, const std::string &suf) {
    return s.size() >= suf.size() && std::equal(suf.rbegin(), suf.rend(), s.rbegin());
}

const uint16_t *QwenImageVae::weight(const std::string &name) const {
    auto it = weights_.find(name);
    STRIX_CHECK(it != weights_.end(), "QwenImageVae: missing weight ", name);
    return it->second;
}

const float *QwenImageVae::gamma(const std::string &name) const {
    auto it = gammas_.find(name);
    STRIX_CHECK(it != gammas_.end(), "QwenImageVae: missing gamma ", name);
    return it->second;
}

// ---------------------------------------------------------------- stages

void QwenImageVae::conv3x3(const void *x, int64_t H, int64_t W, int64_t Cin, int64_t Cout, const std::string &wname,
                           const std::string &bname, void *out, hipStream_t stream) const {
    const int64_t rows = H * W;
    const int64_t K = Cin * 9;
    if (std::getenv("WAN_VAE_DEBUG"))
        std::fprintf(stderr, "DEBUG conv3x3 H=%ld W=%ld Cin=%ld rows=%ld K=%ld\n", (long)H, (long)W, (long)Cin,
                     (long)rows, (long)K), fflush(stderr);
    DeviceBuffer<uint16_t> col((size_t)rows * K, "vae im2col");
    kernels::im2col_3x3(x, col.get(), H, W, Cin, stream);
    kernels::vision_linear_bias(col.get(), weight(wname), weight(bname), out, rows, Cout, K, act_, stream);
}

void QwenImageVae::conv1x1(const void *x, int64_t rows, int64_t Cin, int64_t Cout, const std::string &wname,
                           const std::string &bname, void *out, hipStream_t stream) const {
    kernels::vision_linear_bias(x, weight(wname), weight(bname), out, rows, Cout, Cin, act_, stream);
}

void QwenImageVae::rms(const void *x, const std::string &gname, void *out, int64_t rows, int64_t D,
                       hipStream_t stream) const {
    kernels::rmsnorm_standard(x, gamma(gname), out, rows, D, 0.0f, act_, stream);
}

void QwenImageVae::silu(void *x, int64_t n, hipStream_t stream) const { kernels::act_silu(x, n, act_, stream); }

void QwenImageVae::resnet(const void *x, int64_t H, int64_t W, int64_t Cin, int64_t Cout, const std::string &prefix,
                          void *out, hipStream_t stream) const {
    const int64_t rows = H * W;
    // Shortcut: a 1x1 conv only when the block changes width (conv_shortcut exists iff in != out).
    DeviceBuffer<uint16_t> hbuf;
    const void *h = x;
    const std::string cs_w = prefix + "conv_shortcut.weight";
    if (weights_.count(cs_w)) {
        hbuf = DeviceBuffer<uint16_t>((size_t)rows * Cout, "vae cs");
        conv1x1(x, rows, Cin, Cout, cs_w, prefix + "conv_shortcut.bias", hbuf.get(), stream);
        h = hbuf.get();
    }
    // norm1 -> silu -> conv1
    DeviceBuffer<uint16_t> t1((size_t)rows * Cin, "vae t1");
    rms(x, prefix + "norm1.gamma", t1.get(), rows, Cin, stream);
    silu(t1.get(), rows * Cin, stream);
    DeviceBuffer<uint16_t> c1((size_t)rows * Cout, "vae c1");
    conv3x3(t1.get(), H, W, Cin, Cout, prefix + "conv1.weight", prefix + "conv1.bias", c1.get(), stream);
    // norm2 -> silu -> conv2 (in-place on c1)
    rms(c1.get(), prefix + "norm2.gamma", c1.get(), rows, Cout, stream);
    silu(c1.get(), rows * Cout, stream);
    DeviceBuffer<uint16_t> c2((size_t)rows * Cout, "vae c2");
    conv3x3(c1.get(), H, W, Cout, Cout, prefix + "conv2.weight", prefix + "conv2.bias", c2.get(), stream);
    kernels::residual_add(c2.get(), h, out, rows * Cout, act_, stream);
}

void QwenImageVae::attention(const void *x, int64_t H, int64_t W, int64_t C, const std::string &prefix, void *out,
                             hipStream_t stream) const {
    const int64_t rows = H * W;
    DeviceBuffer<uint16_t> t((size_t)rows * C, "vae attn_norm");
    rms(x, prefix + "norm.gamma", t.get(), rows, C, stream);
    DeviceBuffer<uint16_t> qkv((size_t)rows * 3 * C, "vae qkv");
    conv1x1(t.get(), rows, C, 3 * C, prefix + "to_qkv.weight", prefix + "to_qkv.bias", qkv.get(), stream);
    DeviceBuffer<uint16_t> attn((size_t)rows * C, "vae attn_out");
    kernels::vae_attn(qkv.get(), attn.get(), rows, C, stream);
    DeviceBuffer<uint16_t> p((size_t)rows * C, "vae proj");
    conv1x1(attn.get(), rows, C, C, prefix + "proj.weight", prefix + "proj.bias", p.get(), stream);
    kernels::residual_add(p.get(), x, out, rows * C, act_, stream);
}

void QwenImageVae::upsample_skip(const void *x, const void *x_copy, int64_t H, int64_t W, int64_t in_c, int64_t out_c,
                                 int64_t i, void *out, hipStream_t stream) const {
    const int64_t H2 = 2 * H, W2 = 2 * W;
    const int64_t rows2 = H2 * W2;
    const std::string prefix = "decoder.up_blocks." + std::to_string(i) + ".";
    // nearest 2x upsample of the resnets output (mode 0: in_c == out_c), then the 3x3 resample conv.
    DeviceBuffer<uint16_t> up((size_t)rows2 * out_c, "vae up");
    kernels::dup_up3d(x, up.get(), H, W, out_c, out_c, 0, stream);
    DeviceBuffer<uint16_t> rs((size_t)rows2 * out_c, "vae resample");
    conv3x3(up.get(), H2, W2, out_c, out_c, prefix + "upsampler.resample.1.weight",
            prefix + "upsampler.resample.1.bias", rs.get(), stream);
    // DupUp3D skip from the pre-resnet feature map (mode 0/1/2 by block, verified against the source).
    const int64_t mode = (i < 2) ? 0 : (i == 2 ? 1 : 2);
    DeviceBuffer<uint16_t> skip((size_t)rows2 * out_c, "vae skip");
    kernels::dup_up3d(x_copy, skip.get(), H, W, in_c, out_c, mode, stream);
    kernels::residual_add(rs.get(), skip.get(), out, rows2 * out_c, act_, stream);
}

// ---------------------------------------------------------------- forward

void QwenImageVae::decode(const void *z, int64_t H_lat, int64_t W_lat, void *out, hipStream_t stream) const {
    const char *fn = "QwenImageVae::decode";
    STRIX_CHECK(z != nullptr && out != nullptr, fn, ": null pointer");
    STRIX_CHECK(H_lat >= 1 && W_lat >= 1, fn, ": H_lat=", H_lat, " W_lat=", W_lat);
    const int64_t rows0 = H_lat * W_lat;
    const int64_t Z = dims_.z_dim;

    // post_quant_conv (1x1, Z -> Z).
    DeviceBuffer<uint16_t> x((size_t)rows0 * Z, "vae x");
    conv1x1(z, rows0, Z, Z, "post_quant_conv.weight", "post_quant_conv.bias", x.get(), stream);
    int64_t H = H_lat, W = W_lat;

    // conv_in (3x3, Z -> conv_in_c).
    {
        DeviceBuffer<uint16_t> y((size_t)rows0 * dims_.conv_in_c, "vae conv_in");
        conv3x3(x.get(), H, W, Z, dims_.conv_in_c, "decoder.conv_in.weight", "decoder.conv_in.bias", y.get(), stream);
        x = std::move(y);
    }

    // mid_block: resnet0 -> attention -> resnet1.
    const int64_t Mc = dims_.conv_in_c;
    {
        DeviceBuffer<uint16_t> y((size_t)rows0 * Mc, "vae mid0");
        resnet(x.get(), H, W, Mc, Mc, "decoder.mid_block.resnets.0.", y.get(), stream);
        x = std::move(y);
    }
    {
        DeviceBuffer<uint16_t> y((size_t)rows0 * Mc, "vae midattn");
        attention(x.get(), H, W, Mc, "decoder.mid_block.attentions.0.", y.get(), stream);
        x = std::move(y);
    }
    {
        DeviceBuffer<uint16_t> y((size_t)rows0 * Mc, "vae mid1");
        resnet(x.get(), H, W, Mc, Mc, "decoder.mid_block.resnets.1.", y.get(), stream);
        x = std::move(y);
    }

    // up_blocks 0..4: 3 resnets each, then (i < 4) nearest-2x + resample conv + DupUp3D skip.
    for (int64_t i = 0; i < 5; ++i) {
        const int64_t in_c = dims_.up_in[i], out_c = dims_.up_out[i];
        const std::string prefix = "decoder.up_blocks." + std::to_string(i) + ".";
        const int64_t rows = H * W;
        DeviceBuffer<uint16_t> x_copy;
        const void *x_copy_ptr = nullptr;
        if (i < 4) {  // the skip needs the pre-resnet feature map
            x_copy = DeviceBuffer<uint16_t>((size_t)rows * in_c, "vae xcopy");
            STRIX_HIP_CHECK(hipMemcpyAsync(x_copy.get(), x.get(), (size_t)rows * in_c * 2, hipMemcpyDeviceToDevice,
                                           stream),
                            fn, ": xcopy");
            x_copy_ptr = x_copy.get();
        }
        int64_t cur_c = in_c;
        for (int64_t j = 0; j < 3; ++j) {
            const int64_t rc_in = (j == 0) ? in_c : cur_c;
            const int64_t rc_out = (j == 0) ? out_c : cur_c;
            DeviceBuffer<uint16_t> y((size_t)rows * rc_out, "vae resnet");
            resnet(x.get(), H, W, rc_in, rc_out, prefix + "resnets." + std::to_string(j) + ".", y.get(), stream);
            x = std::move(y);
            cur_c = rc_out;
        }
        STRIX_CHECK(cur_c == out_c, fn, ": up_block ", i, " resnets ended at ", cur_c, " channels, expected ", out_c);
        if (i < 4) {
            DeviceBuffer<uint16_t> y((size_t)(4 * rows) * out_c, "vae upout");
            upsample_skip(x.get(), x_copy_ptr, H, W, in_c, out_c, i, y.get(), stream);
            x = std::move(y);
            H *= 2;
            W *= 2;
        }
    }

    // norm_out -> silu -> conv_out (3x3, base -> 4) -> clamp[-1, 1].
    const int64_t rows = H * W;
    {
        DeviceBuffer<uint16_t> y((size_t)rows * dims_.base, "vae normout");
        rms(x.get(), "decoder.norm_out.gamma", y.get(), rows, dims_.base, stream);
        x = std::move(y);
    }
    silu(x.get(), rows * dims_.base, stream);
    {
        DeviceBuffer<uint16_t> y((size_t)rows * 4, "vae convout");
        conv3x3(x.get(), H, W, dims_.base, 4, "decoder.conv_out.weight", "decoder.conv_out.bias", y.get(), stream);
        x = std::move(y);
    }
    kernels::clamp_range(x.get(), rows * 4, -1.0f, 1.0f, stream);
    STRIX_HIP_CHECK(hipMemcpyAsync(out, x.get(), (size_t)rows * 4 * 2, hipMemcpyDeviceToDevice, stream), fn,
                    ": out copy");
}

}  // namespace strix
