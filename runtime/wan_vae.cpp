#include <algorithm>
#include <chrono>
#include <cstdio>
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
    // Band the unfold+GEMM so the col tile stays L2-resident: the GEMM re-reads the A operand
    // once per N-tile block (Cout/128 of them), which at full-col scale is Cout/128 DRAM passes.
    DeviceBuffer<uint16_t> col((size_t)rows * K, "wan im2col_causal");
    const auto t0 = std::chrono::steady_clock::now();
    kernels::im2col_causal(x, cache, col.get(), T, H, W, Cin, kt, kh, kw, pad_h, pad_w, front_pad, cache_T, stream);
    STRIX_HIP_CHECK(hipStreamSynchronize(stream));
    const auto t1 = std::chrono::steady_clock::now();
    kernels::vision_linear_bias(col.get(), weight(wname), weight(bname), out, rows, Cout, K, act_, stream);
    STRIX_HIP_CHECK(hipStreamSynchronize(stream));
    const double t3d = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    const double tim2col = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::fprintf(stderr,
                 "VT conv3d T=%lld H=%lld W=%lld Cin=%lld Cout=%lld rows=%lld K=%lld colMB=%.0f im2col=%.1f gemm=%.1f\n",
                 (long long)T, (long long)H, (long long)W, (long long)Cin, (long long)Cout, (long long)rows,
                 (long long)K, (double)rows * K * 2 / 1e6, tim2col, t3d);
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
    const auto t0 = std::chrono::steady_clock::now();
    kernels::im2col_2d_3x3(x, col.get(), T, H, W, Cin, stream);
    STRIX_HIP_CHECK(hipStreamSynchronize(stream));
    const auto t1 = std::chrono::steady_clock::now();
    kernels::vision_linear_bias(col.get(), weight(wname), weight(bname), out, rows, Cout, K, act_, stream);
    STRIX_HIP_CHECK(hipStreamSynchronize(stream));
    const double t2d = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    const double tim2col = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::fprintf(stderr,
                 "VT conv2d T=%lld H=%lld W=%lld Cin=%lld Cout=%lld rows=%lld K=%lld colMB=%.0f im2col=%.1f gemm=%.1f\n",
                 (long long)T, (long long)H, (long long)W, (long long)Cin, (long long)Cout, (long long)rows,
                 (long long)K, (double)rows * K * 2 / 1e6, tim2col, t2d);
}

void WanVae::rms(const void *x, const std::string &gname, void *out, int64_t rows, int64_t D,
                 hipStream_t stream) const {
    kernels::rmsnorm_standard(x, gamma(gname), out, rows, D, 0.0f, act_, stream);
}

void WanVae::silu(void *x, int64_t n, hipStream_t stream) const { kernels::act_silu(x, n, act_, stream); }

void WanVae::cache_update(WanVaeCacheSite &site, const void *x, int64_t T, int64_t H, int64_t W, int64_t C,
                          hipStream_t stream) const {
    const int64_t frame = H * W * C; // uint16 elements per frame
    const uint16_t *src = (const uint16_t *)x;
    uint16_t *dst = site.buf.get();
    const char *fn = "WanVae::cache_update";
    if (T >= 2) {
        // cache_x = x's last 2 frames.
        STRIX_HIP_CHECK(hipMemcpyAsync(dst, src + (T - 2) * frame, (size_t)2 * frame * sizeof(uint16_t),
                                       hipMemcpyDeviceToDevice, stream),
                        fn, ": tail");
        site.count = 2;
    } else if (site.count >= 1) {
        // T == 1: prepend the site's current last frame (cc3d_cached: cat([fc[idx][:, -1:], x])).
        const uint16_t *prev_last = dst + (site.count - 1) * frame;
        if (site.count == 1) {
            // dst[0:frame] already holds prev_last; append x at dst[frame:2*frame].
            STRIX_HIP_CHECK(hipMemcpyAsync(dst + frame, src, (size_t)frame * sizeof(uint16_t),
                                           hipMemcpyDeviceToDevice, stream),
                            fn, ": prepend c1");
        } else {
            // count == 2: shift prev_last (dst[frame:2*frame]) to dst[0:frame], then x to dst[frame:2*frame].
            STRIX_HIP_CHECK(hipMemcpyAsync(dst, prev_last, (size_t)frame * sizeof(uint16_t), hipMemcpyDeviceToDevice,
                                           stream),
                            fn, ": prepend c2a");
            STRIX_HIP_CHECK(hipMemcpyAsync(dst + frame, src, (size_t)frame * sizeof(uint16_t),
                                           hipMemcpyDeviceToDevice, stream),
                            fn, ": prepend c2b");
        }
        site.count = 2;
    } else {
        // T == 1, no previous cache: store x's single frame.
        STRIX_HIP_CHECK(hipMemcpyAsync(dst, src, (size_t)frame * sizeof(uint16_t), hipMemcpyDeviceToDevice, stream),
                        fn, ": first");
        site.count = 1;
    }
}

void WanVae::resnet(const void *x, WanVaeCacheSite &cs1, WanVaeCacheSite &cs2, int64_t T, int64_t H, int64_t W,
                    int64_t Cin, int64_t Cout, const std::string &prefix, void *out, hipStream_t stream) const {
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
    // norm1 -> silu -> conv1 (causal 3x3x3, cache cs1), then refresh cs1 from conv1's input.
    DeviceBuffer<uint16_t> t1((size_t)rows * Cin, "wan t1");
    rms(x, prefix + "norm1.gamma", t1.get(), rows, Cin, stream);
    silu(t1.get(), rows * Cin, stream);
    DeviceBuffer<uint16_t> c1((size_t)rows * Cout, "wan c1");
    conv3d(t1.get(), cs1.count > 0 ? cs1.buf.get() : nullptr, T, H, W, Cin, Cout, prefix + "conv1.weight",
           prefix + "conv1.bias", 3, 3, 3, 1, 1, 2 - cs1.count, cs1.count, c1.get(), stream);
    cache_update(cs1, t1.get(), T, H, W, Cin, stream);
    // norm2 -> silu -> conv2 (in-place on c1, cache cs2), then refresh cs2 from conv2's input.
    rms(c1.get(), prefix + "norm2.gamma", c1.get(), rows, Cout, stream);
    silu(c1.get(), rows * Cout, stream);
    DeviceBuffer<uint16_t> c2((size_t)rows * Cout, "wan c2");
    conv3d(c1.get(), cs2.count > 0 ? cs2.buf.get() : nullptr, T, H, W, Cout, Cout, prefix + "conv2.weight",
           prefix + "conv2.bias", 3, 3, 3, 1, 1, 2 - cs2.count, cs2.count, c2.get(), stream);
    cache_update(cs2, c1.get(), T, H, W, Cout, stream);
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

    const int64_t Z = dims_.z_dim;                        // 48 latent channels
    const int64_t Mc = dims_.conv_in_c;                   // 1024: conv_in / mid / up0 / up1 width
    const int64_t base = dims_.base;                      // 256: conv_out input width
    const int64_t patch = dims_.patch;                    // 2
    const int64_t c_pix = dims_.out_ch / (patch * patch); // 12 -> 3
    const int64_t T_out = 1 + dims_.temporal_scale * (T_lat - 1);
    const int64_t H_img = dims_.spatial_scale * H_lat;
    const int64_t W_img = dims_.spatial_scale * W_lat;
    const int64_t rows0 = H_lat * W_lat;

    // feat_cache: 32 per-site temporal caches (the decoder's fc list), each holding CACHE_T=2 frames.
    // Shapes follow the channel structure and the spatial resolution at each conv site:
    //   0      conv_in                (H,   W,   Z)
    //   1..4   mid resnets           (H,   W,   Mc)
    //   5..10  up0 resnets           (H,   W,   Mc)
    //   11     up0 time_conv         (H,   W,   Mc)
    //   12..17 up1 resnets           (2H,  2W,  Mc)
    //   18     up1 time_conv         (2H,  2W,  Mc)
    //   19     up2 resnet0.conv1     (4H,  4W,  Mc)
    //   20..24 up2 rest              (4H,  4W,  up_out[2])
    //   25     up3 resnet0.conv1     (8H,  8W,  up_in[3])
    //   26..31 up3 rest + conv_out   (8H,  8W,  base)
    auto mk = [&](int64_t H, int64_t W, int64_t C, const char *nm) {
        WanVaeCacheSite s;
        s.buf = DeviceBuffer<uint16_t>((size_t)2 * H * W * C, nm);
        s.count = 0;
        return s;
    };
    std::vector<WanVaeCacheSite> caches;
    caches.reserve(32);
    caches.push_back(mk(H_lat, W_lat, Z, "wan cache conv_in"));
    for (int i = 0; i < 11; ++i) caches.push_back(mk(H_lat, W_lat, Mc, "wan cache mid/up0"));
    for (int i = 0; i < 7; ++i) caches.push_back(mk(2 * H_lat, 2 * W_lat, Mc, "wan cache up1"));
    caches.push_back(mk(4 * H_lat, 4 * W_lat, Mc, "wan cache up2 r0"));
    for (int i = 0; i < 5; ++i) caches.push_back(mk(4 * H_lat, 4 * W_lat, dims_.up_out[2], "wan cache up2"));
    caches.push_back(mk(8 * H_lat, 8 * W_lat, dims_.up_in[3], "wan cache up3 r0"));
    for (int i = 0; i < 6; ++i) caches.push_back(mk(8 * H_lat, 8 * W_lat, base, "wan cache up3/out"));
    STRIX_CHECK(caches.size() == 32, fn, ": cache sites ", caches.size());

    // post_quant_conv (1x1x1, Z -> Z) over every latent frame at once (no temporal mixing).
    DeviceBuffer<uint16_t> pq((size_t)T_lat * rows0 * Z, "wan postquant");
    conv1x1(z, T_lat * rows0, Z, Z, "post_quant_conv.weight", "post_quant_conv.bias", pq.get(), stream);

    int64_t out_frame = 0;  // output-frame offset accumulated across chunks
    for (int64_t chunk = 0; chunk < T_lat; ++chunk) {
        const bool first_chunk = (chunk == 0);
        int64_t site = 0;
        int64_t T_cur = 1;
        int64_t H = H_lat, W = W_lat;
        const uint16_t *xin = pq.get() + (size_t)chunk * rows0 * Z;

        // conv_in (causal 3x3x3, Z -> Mc), cache site 0.
        DeviceBuffer<uint16_t> x((size_t)rows0 * Mc, "wan conv_in");
        conv3d(xin, caches[site].count > 0 ? caches[site].buf.get() : nullptr, 1, H, W, Z, Mc,
               "decoder.conv_in.weight", "decoder.conv_in.bias", 3, 3, 3, 1, 1, 2 - caches[site].count,
               caches[site].count, x.get(), stream);
        cache_update(caches[site], xin, 1, H, W, Z, stream);
        ++site;

        // mid_block: resnet0 -> attention -> resnet1 (always T=1 here).
        {
            const int64_t s1 = site, s2 = site + 1;
            site += 2;
            DeviceBuffer<uint16_t> y((size_t)rows0 * Mc, "wan mid0");
            resnet(x.get(), caches[s1], caches[s2], 1, H, W, Mc, Mc, "decoder.mid_block.resnets.0.", y.get(), stream);
            x = std::move(y);
        }
        {
            DeviceBuffer<uint16_t> y((size_t)rows0 * Mc, "wan midattn");
            attention(x.get(), 1, H, W, Mc, "decoder.mid_block.attentions.0.", y.get(), stream);
            x = std::move(y);
        }
        {
            const int64_t s1 = site, s2 = site + 1;
            site += 2;
            DeviceBuffer<uint16_t> y((size_t)rows0 * Mc, "wan mid1");
            resnet(x.get(), caches[s1], caches[s2], 1, H, W, Mc, Mc, "decoder.mid_block.resnets.1.", y.get(), stream);
            x = std::move(y);
        }

        // up_blocks 0..3: 3 resnets each; 0/1 = upsample3d (time_conv + frame interleave), 2 = upsample2d,
        // 3 = none. Every causal conv reads its cache site then refreshes it from the conv input.
        for (int64_t i = 0; i < 4; ++i) {
            const int64_t in_c = dims_.up_in[i], out_c = dims_.up_out[i];
            const std::string prefix = "decoder.up_blocks." + std::to_string(i) + ".";
            const int64_t rows = H * W;
            const int64_t T_in = T_cur;  // frames at this block's input (DupUp3D shortcut source)
            DeviceBuffer<uint16_t> x_copy((size_t)rows * in_c * T_in, "wan xcopy");
            STRIX_HIP_CHECK(hipMemcpyAsync(x_copy.get(), x.get(), (size_t)rows * in_c * T_in * 2,
                                           hipMemcpyDeviceToDevice, stream),
                            fn, ": xcopy");
            int64_t cur_c = in_c;
            for (int64_t j = 0; j < 3; ++j) {
                const int64_t rc_in = (j == 0) ? in_c : cur_c;
                const int64_t rc_out = (j == 0) ? out_c : cur_c;
                const int64_t s1 = site, s2 = site + 1;
                site += 2;
                DeviceBuffer<uint16_t> y((size_t)T_cur * rows * rc_out, "wan resnet");
                resnet(x.get(), caches[s1], caches[s2], T_cur, H, W, rc_in, rc_out,
                       prefix + "resnets." + std::to_string(j) + ".", y.get(), stream);
                x = std::move(y);
                cur_c = rc_out;
            }
            STRIX_CHECK(cur_c == out_c, fn, ": up_block ", i, " ended at ", cur_c, " channels");
            if (i < 3) {  // up_flag: upsampler + DupUp3D avg-shortcut
                const int64_t ft = (i < 2) ? 2 : 1;
                if (i < 2) {
                    // upsample3d: time_conv (+ frame interleave) unless this is the first chunk ("Rep").
                    // The site is consumed even in the Rep branch (the reference's fi counter increments).
                    const int64_t tc_site = site++;
                    if (!first_chunk) {
                        WanVaeCacheSite &tc = caches[tc_site];
                        // Chunk 1 still sees the "Rep" marker: time_conv runs with no cache; later chunks
                        // use the stored tail. cache_x mirrors resample_up3d's bookkeeping.
                        const void *tc_cache = (chunk == 1) ? nullptr : (tc.count > 0 ? tc.buf.get() : nullptr);
                        const int64_t tc_cache_T = (chunk == 1) ? 0 : tc.count;
                        DeviceBuffer<uint16_t> tc_out((size_t)T_cur * rows * 2 * out_c, "wan timeconv");
                        conv3d(x.get(), tc_cache, T_cur, H, W, out_c, 2 * out_c,
                               prefix + "upsampler.time_conv.weight", prefix + "upsampler.time_conv.bias", 3, 1, 1, 0,
                               0, 2 - tc_cache_T, tc_cache_T, tc_out.get(), stream);
                        if (chunk == 1 && T_cur == 1) {
                            // "Rep" warm-up: cache_x = [zeros][x] (resample_up3d's zeros_like prepend).
                            const int64_t frame = rows * out_c;
                            STRIX_HIP_CHECK(hipMemsetAsync(tc.buf.get(), 0, (size_t)frame * 2, stream), fn,
                                            ": tc zero");
                            STRIX_HIP_CHECK(hipMemcpyAsync(tc.buf.get() + frame, x.get(), (size_t)frame * 2,
                                                           hipMemcpyDeviceToDevice, stream),
                                            fn, ": tc rep");
                            tc.count = 2;
                        } else {
                            cache_update(tc, x.get(), T_cur, H, W, out_c, stream);
                        }
                        DeviceBuffer<uint16_t> y((size_t)2 * T_cur * rows * out_c, "wan interleave");
                        kernels::temporal_interleave(tc_out.get(), y.get(), T_cur, H, W, out_c, stream);
                        x = std::move(y);
                        T_cur *= 2;
                    }
                    // first_chunk: "Rep" branch - no time_conv, no interleave (site already consumed).
                }
                // Spatial 2x: nearest-2x (T_cur frames) + resample conv2d.
                const int64_t H2 = 2 * H, W2 = 2 * W;
                const int64_t rows2 = H2 * W2;
                DeviceBuffer<uint16_t> up((size_t)T_cur * rows2 * out_c, "wan up");
                kernels::nearest2x(x.get(), up.get(), T_cur, H, W, out_c, stream);
                DeviceBuffer<uint16_t> rs((size_t)T_cur * rows2 * out_c, "wan resample");
                conv2d_3x3(up.get(), T_cur, H2, W2, out_c, out_c, prefix + "upsampler.resample.1.weight",
                           prefix + "upsampler.resample.1.bias", rs.get(), stream);
                // DupUp3D avg-shortcut from the pre-resnet feature map (ft frames in, out_T = T_in*ft - trim).
                DeviceBuffer<uint16_t> skip((size_t)T_cur * rows2 * out_c, "wan skip");
                kernels::dup_up3d_temporal(x_copy.get(), skip.get(), T_in, H, W, in_c, out_c, ft, 2, first_chunk,
                                           stream);
                DeviceBuffer<uint16_t> y((size_t)T_cur * rows2 * out_c, "wan upout");
                kernels::residual_add(rs.get(), skip.get(), y.get(), T_cur * rows2 * out_c, act_, stream);
                x = std::move(y);
                H = H2;
                W = W2;
            }
        }

        // norm_out -> silu -> conv_out (causal 3x3x3, base -> out_ch), cache site 31.
        const int64_t rows = H * W;
        {
            DeviceBuffer<uint16_t> y((size_t)T_cur * rows * base, "wan normout");
            rms(x.get(), "decoder.norm_out.gamma", y.get(), T_cur * rows, base, stream);
            x = std::move(y);
        }
        silu(x.get(), T_cur * rows * base, stream);
        DeviceBuffer<uint16_t> co((size_t)T_cur * rows * dims_.out_ch, "wan convout");
        conv3d(x.get(), caches[site].count > 0 ? caches[site].buf.get() : nullptr, T_cur, H, W, base, dims_.out_ch,
               "decoder.conv_out.weight", "decoder.conv_out.bias", 3, 3, 3, 1, 1, 2 - caches[site].count,
               caches[site].count, co.get(), stream);
        cache_update(caches[site], x.get(), T_cur, H, W, base, stream);

        // unpatchify this chunk's frames straight into `out` at the running frame offset.
        const int64_t Ho = H * patch, Wo = W * patch;
        STRIX_CHECK(Ho == H_img && Wo == W_img, fn, ": chunk spatial ", Ho, "x", Wo, " != ", H_img, "x", W_img);
        STRIX_CHECK(out_frame + T_cur <= T_out, fn, ": frame overflow");
        kernels::unpatchify(co.get(), static_cast<uint16_t *>(out) + (size_t)out_frame * H_img * W_img * c_pix, T_cur,
                            H, W, c_pix, patch, stream);
        out_frame += T_cur;
    }
    STRIX_CHECK(out_frame == T_out, fn, ": produced ", out_frame, " frames, expected ", T_out);
    kernels::clamp_range(out, (size_t)T_out * H_img * W_img * c_pix, -1.0f, 1.0f, stream);
}

}  // namespace strix
