// LTX-2.5 vocoder runtime. See runtime/ltx2_voc.hpp for the structure + semantics.
//
// This file implements the load, the foundational building blocks (conv1d, snakebeta, conv_transpose1d,
// antialias_act), and the full LTX2VocoderWithBWE forward (run_vocoder + mel_stft_bwe + resampler skip).

#include "runtime/ltx2_voc.hpp"

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/ltx2_dit.hpp"  // ltx2_add
#include "kernels/ltx2_voc.hpp"
#include "kernels/vae.hpp"  // clamp_range
#include "kernels/vision.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

namespace strix {
namespace {

// The resampler's hann UpSample1d filter (ratio=3), recomputed host-side (persistent=False, not in the
// .faf). Mirrors diffusers UpSample1d window_type="hann": width=ceil(6/0.99)=7, kernel=2*width*ratio+1,
// filter[i] = sinc(t)*cos(clamp(t)*pi/6/2)^2 * rolloff / ratio with t=(i/ratio - width)*rolloff.
std::vector<float> hann_resampler_filter(int64_t ratio) {
    const float rolloff = 0.99f;
    const int64_t lpw = 6;
    const int64_t width = (int64_t)std::ceil(lpw / rolloff);  // 7
    const int64_t k = 2 * width * ratio + 1;
    std::vector<float> f((size_t)k);
    for (int64_t i = 0; i < k; ++i) {
        const double t = ((double)i / (double)ratio - (double)width) * (double)rolloff;
        const double tc = std::clamp(t, -(double)lpw, (double)lpw);
        const double window = std::cos(tc * M_PI / (double)lpw / 2.0);
        double sinc;
        if (t == 0.0)
            sinc = 1.0;
        else
            sinc = std::sin(M_PI * t) / (M_PI * t);
        f[(size_t)i] = (float)(sinc * window * window * (double)rolloff / (double)ratio);
    }
    return f;
}

}  // namespace


// ---------------------------------------------------------------- load

const uint16_t *Ltx2Voc::tensor(const std::string &name, std::vector<int64_t> shape) const {
    return w_->bf16(name, std::move(shape));
}

void Ltx2Voc::arena_reset(size_t need) {
    need = need + need / 2 + (1u << 20);
    if (!arena_ || arena_->size() < need) {
        size_t cap = std::max(need, arena_ ? arena_->size() * 2 : (size_t)1 << 22);
        arena_ = std::make_unique<DeviceBuffer<uint8_t>>(cap, "ltx2 voc scratch");
    }
    arena_off_ = 0;
}

void *Ltx2Voc::arena_alloc(size_t bytes) {
    arena_off_ = (arena_off_ + 255) & ~(size_t)255;
    STRIX_CHECK(arena_off_ + bytes <= arena_->size(), "Ltx2Voc: scratch overflow (want ", bytes, " B, cap ",
                arena_->size(), " B)");
    void *p = arena_->get() + arena_off_;
    arena_off_ += bytes;
    return p;
}

void Ltx2Voc::dump_dbg(const char *name, const void *ptr, int64_t elems, hipStream_t stream) const {
    if (dbg_dir_.empty()) return;
    std::vector<uint16_t> h((size_t)elems);
    STRIX_HIP_CHECK(hipMemcpy(h.data(), ptr, (size_t)elems * 2, hipMemcpyDeviceToHost), "dump ", name);
    std::vector<float> f((size_t)elems);
    for (size_t i = 0; i < h.size(); ++i) {
        uint32_t u = (uint32_t)h[i] << 16;
        std::memcpy(&f[i], &u, 4);
    }
    std::string path = dbg_dir_ + "/" + name + ".bin";
    std::ofstream o(path, std::ios::binary);
    o.write((const char *)f.data(), (std::streamsize)(f.size() * 4));
    float mn = 1e30f, mx = -1e30f, ab = 0;
    for (float v : f) {
        mn = std::min(mn, v);
        mx = std::max(mx, v);
        ab += std::fabs(v);
    }
    std::printf("  [dbg] %-18s n=%lld min=%.4f max=%.4f mean|.|=%.6f\n", name, (long long)elems, mn, mx,
                ab / (float)f.size());
}

Ltx2Voc::Ltx2Voc(const std::string &faf, kernels::Act act) : act_(act) {
    const char *fn = "Ltx2Voc::Ltx2Voc";
    STRIX_CHECK(act == kernels::Act::BF16, fn, ": only BF16 is supported, got ", kernels::act_name(act));
    w_ = std::make_unique<FafDevice>(faf, 8);
    const FafFile &f = w_->file();

    // Load every tensor verbatim as BF16.
    for (const auto &t : f.tensors()) {
        STRIX_CHECK(t.encoding == FafEncoding::BF16, fn, ": ", t.name, " is not BF16");
        weights_[t.name] = tensor(t.name, t.shape);
    }

    // Derived weights:
    //  - ConvTranspose1d upsamplers: tap-flipped GEMM weights [Cout, Cin*k].
    //  - Conv1d weights with K = Cin*k not a multiple of 16 (the 24-channel conv_out / last resnets):
    //    zero-padded [Cout, ld] copies so the BF16 WMMA GEMM's K%16==0 holds.
    //  - A zeroed bias buffer for the bias-less convs (conv_out, the STFT basis conv).
    //  - The recomputed hann resampler filter (persistent=False, not in the .faf).
    auto is_conv1d = [](const std::string &n) {
        return n.find(".conv_in.weight") != std::string::npos || n.find(".conv_out.weight") != std::string::npos ||
               n.find(".convs1.") != std::string::npos || n.find(".convs2.") != std::string::npos;
    };
    for (const auto &t : f.tensors()) {
        if (t.shape.size() != 3) continue;
        if (t.name.find(".upsamplers.") != std::string::npos) {
            build_conv_transpose_weight(t.name);
        } else if (is_conv1d(t.name)) {
            const int64_t Cin = t.shape[1], k = t.shape[2];
            if ((Cin * k) % 16 != 0) build_padded_conv_weight(t.name);
        }
    }
    zero_bias_ = DeviceBuffer<uint16_t>(514, "ltx2 voc zero bias");
    STRIX_HIP_CHECK(hipMemset(zero_bias_.get(), 0, 514 * 2), fn, ": zero bias");
    zero_bias_p_ = zero_bias_.get();
    {
        auto hf = hann_resampler_filter(3);
        std::vector<uint16_t> hfb(hf.size());
        for (size_t i = 0; i < hf.size(); ++i) hfb[i] = f32_to_bf16_bits(hf[i]);
        DeviceBuffer<uint16_t> buf = DeviceBuffer<uint16_t>::from_host(hfb, "ltx2 voc hann filter");
        derived_ptr_["resampler.filter"] = buf.get();
        derived_.emplace("resampler.filter", std::move(buf));
    }
}

// ---------------------------------------------------------------- building blocks

void Ltx2Voc::conv1d(const void *x, int64_t L, int64_t Cin, int64_t Cout, int64_t k, int64_t d,
                     const std::string &wname, const std::string &bname, void *out, void *col,
                     hipStream_t stream) {
    const int64_t K = Cin * k;
    const int64_t p = (k - 1) * d / 2;  // PyTorch padding="same" symmetric pad for stride 1.
    const int64_t ld = (K % 16 == 0) ? K : ((K + 15) / 16) * 16;
    kernels::im2col_1d(x, col, L, Cin, k, d, p, ld, stream);
    // Weights with K%16!=0 were zero-padded to [Cout, ld] at load; use the padded copy then.
    const uint16_t *w = (ld != K) ? derived_ptr_.at(wname) : weights_.at(wname);
    kernels::vision_linear_bias(col, w, weights_.at(bname), out, L, Cout, ld, act_, stream);
}

void Ltx2Voc::build_conv_transpose_weight(const std::string &wname) {
    const char *fn = "Ltx2Voc::build_conv_transpose_weight";
    const FafTensor &t = w_->file().get(wname);
    STRIX_CHECK(t.shape.size() == 3, fn, ": ", wname, " rank ", t.shape.size());
    const int64_t Cin = t.shape[0], Cout = t.shape[1], k = t.shape[2];
    const uint16_t *w = weights_.at(wname);
    std::vector<uint16_t> h((size_t)(Cin * Cout * k));
    STRIX_HIP_CHECK(hipMemcpy(h.data(), w, h.size() * 2, hipMemcpyDeviceToHost), fn, ": down ", wname);
    std::vector<uint16_t> wt((size_t)(Cout * Cin * k));
    for (int64_t ci = 0; ci < Cin; ++ci)
        for (int64_t co = 0; co < Cout; ++co)
            for (int64_t tap = 0; tap < k; ++tap)
                wt[(size_t)(co * Cin * k + ci * k + tap)] = h[(size_t)(ci * Cout * k + co * k + (k - 1 - tap))];
    DeviceBuffer<uint16_t> buf = DeviceBuffer<uint16_t>::from_host(wt, "ltx2 voc ct " + wname);
    derived_ptr_[wname] = buf.get();
    derived_.emplace(wname, std::move(buf));
}

void Ltx2Voc::build_padded_conv_weight(const std::string &wname) {
    const char *fn = "Ltx2Voc::build_padded_conv_weight";
    const FafTensor &t = w_->file().get(wname);
    STRIX_CHECK(t.shape.size() == 3, fn, ": ", wname, " rank ", t.shape.size());
    const int64_t Cout = t.shape[0], Cin = t.shape[1], k = t.shape[2];
    const int64_t K = Cin * k;
    const int64_t ld = ((K + 15) / 16) * 16;
    const uint16_t *w = weights_.at(wname);
    DeviceBuffer<uint16_t> buf((size_t)(Cout * ld), "ltx2 voc pad " + wname);
    STRIX_HIP_CHECK(hipMemset(buf.get(), 0, (size_t)(Cout * ld) * 2), fn, ": memset ", wname);
    STRIX_HIP_CHECK(hipMemcpy2D(buf.get(), (size_t)ld * 2, w, (size_t)K * 2, (size_t)K * 2, Cout,
                                hipMemcpyDeviceToDevice),
                    fn, ": pad ", wname);
    derived_ptr_[wname] = buf.get();
    derived_.emplace(wname, std::move(buf));
}

void Ltx2Voc::snakebeta(const void *x, const std::string &aname, const std::string &bname, void *out, int64_t n,
                        int64_t C, hipStream_t stream) {
    kernels::snakebeta(x, weights_.at(aname), weights_.at(bname), out, n, C, 1e-9f, stream);
}

// ---------------------------------------------------------------- ConvTranspose1d + antialias

void Ltx2Voc::conv_transpose1d(const void *x, int64_t L, int64_t Cin, int64_t Cout, int64_t k, int64_t s,
                               const std::string &wname, const std::string &bname, void *out, void *z, void *col,
                               hipStream_t stream) {
    const char *fn = "Ltx2Voc::conv_transpose1d";
    STRIX_CHECK((k - s) % 2 == 0, fn, ": k-s must be even (k=", k, " s=", s, ")");
    const int64_t p = (k - s) / 2;
    const int64_t pad_c = k - 1 - p;  // im2col left pad on the zero-stuffed signal
    const int64_t M = L * s;          // zero-stuffed length == L_out (k-s even => exact)
    const int64_t K = Cin * k;        // %16==0 for every upsampler
    kernels::zero_stuff_1d(x, z, L, Cin, s, stream);
    kernels::im2col_1d(z, col, M, Cin, k, 1, pad_c, K, stream);
    kernels::vision_linear_bias(col, derived_ptr_.at(wname), weights_.at(bname), out, M, Cout, K, act_, stream);
}

void Ltx2Voc::antialias_act(const void *x, int64_t L, int64_t C, const std::string &upf, const std::string &dwf,
                            const std::string &aname, const std::string &bname, void *up, void *out,
                            hipStream_t stream) {
    // AntiAliasAct1d = DownSample1d(SnakeBeta(UpSample1d(x))). antialias r2 k12: UpSample1d kaiser
    // pad_in=5, pad_left=15, scale=2; DownSample1d pad_left=5, pad_right=6. Length L -> L.
    kernels::antialias_up(x, up, L, C, weights_.at(upf), 12, 2, 5, 15, 2.0f, stream);   // up [2L, C]
    snakebeta(up, aname, bname, up, 2 * L * C, C, stream);                              // in-place
    kernels::antialias_down(up, out, 2 * L, C, weights_.at(dwf), 12, 2, 5, 6, stream);  // out [L, C]
}

void Ltx2Voc::resnet_block(const void *x, void *out, int64_t L, int64_t C, int64_t k, const std::string &pre,
                           void *xt, void *xt2, void *up, void *col, hipStream_t stream) {
    const char *fn = "Ltx2Voc::resnet_block";
    STRIX_HIP_CHECK(hipMemcpyAsync(out, x, (size_t)(L * C * 2), hipMemcpyDeviceToDevice, stream), fn, ": residual copy");
    const int64_t dil[3] = {1, 3, 5};
    for (int j = 0; j < 3; ++j) {
        const std::string a1 = pre + ".acts1." + std::to_string(j);
        const std::string a2 = pre + ".acts2." + std::to_string(j);
        // The ResBlock is sequential: x = x + xt each branch, so branch j's act1 sees the ACCUMULATED
        // residual (out), not the original input.
        antialias_act(out, L, C, a1 + ".upsample.filter", a1 + ".downsample.filter", a1 + ".act.alpha",
                      a1 + ".act.beta", up, xt, stream);  // xt = act1(out)
        dump_dbg((pre + ".act1_" + std::to_string(j)).c_str(), xt, L * C, stream);
        conv1d(xt, L, C, C, k, dil[j], pre + ".convs1." + std::to_string(j) + ".weight",
               pre + ".convs1." + std::to_string(j) + ".bias", xt2, col, stream);  // xt2 = conv1(xt)
        dump_dbg((pre + ".conv1_" + std::to_string(j)).c_str(), xt2, L * C, stream);
        antialias_act(xt2, L, C, a2 + ".upsample.filter", a2 + ".downsample.filter", a2 + ".act.alpha",
                      a2 + ".act.beta", up, xt, stream);  // xt = act2(xt2)
        conv1d(xt, L, C, C, k, 1, pre + ".convs2." + std::to_string(j) + ".weight",
               pre + ".convs2." + std::to_string(j) + ".bias", xt2, col, stream);  // xt2 = conv2(xt)
        dump_dbg((pre + ".delta_" + std::to_string(j)).c_str(), xt2, L * C, stream);
        kernels::ltx2_add(out, xt2, out, L * C, act_, stream);  // out += xt2
    }
}

void Ltx2Voc::upsample_stage(const void *x, int64_t L, int64_t Cin, int64_t Cout, int64_t s, int64_t k,
                             int64_t stage, const std::string &prefix, const int64_t *resnet_ks, void *out,
                             void *r0, void *r1, void *r2, void *xt, void *xt2, void *up, void *col, void *z,
                             hipStream_t stream) {
    conv_transpose1d(x, L, Cin, Cout, k, s, prefix + ".upsamplers." + std::to_string(stage) + ".weight",
                     prefix + ".upsamplers." + std::to_string(stage) + ".bias", out, z, col, stream);
    const int64_t Ls = L * s;
    dump_dbg((prefix + ".up" + std::to_string(stage)).c_str(), out, Ls * Cout, stream);
    const int64_t base = stage * 3;
    resnet_block(out, r0, Ls, Cout, resnet_ks[0], prefix + ".resnets." + std::to_string(base + 0), xt, xt2, up,
                 col, stream);
    resnet_block(out, r1, Ls, Cout, resnet_ks[1], prefix + ".resnets." + std::to_string(base + 1), xt, xt2, up,
                 col, stream);
    resnet_block(out, r2, Ls, Cout, resnet_ks[2], prefix + ".resnets." + std::to_string(base + 2), xt, xt2, up,
                 col, stream);
    kernels::mean3(r0, r1, r2, out, Ls * Cout, stream);  // out = mean (overwrites the upsampler output)
}

void Ltx2Voc::run_vocoder(const void *x, int64_t L_in, int64_t Cin, int64_t hidden, int64_t out_ch, int64_t n_up,
                          const int64_t *ups_s, const int64_t *ups_k, const int64_t *resnet_ks,
                          const std::string &prefix, void *out, VocScratch &sc, hipStream_t stream) {
    conv1d(x, L_in, Cin, hidden, 7, 1, prefix + ".conv_in.weight", prefix + ".conv_in.bias", sc.B, sc.col,
           stream);
    dump_dbg((prefix + ".conv_in").c_str(), sc.B, L_in * hidden, stream);
    void *cur = sc.B, *nxt = sc.A;
    int64_t L = L_in, C = hidden;
    for (int64_t i = 0; i < n_up; ++i) {
        const int64_t Cout = C / 2;
        upsample_stage(cur, L, C, Cout, ups_s[i], ups_k[i], i, prefix, resnet_ks, nxt, sc.R0, sc.R1, sc.R2,
                       sc.XT, sc.XT2, sc.UP, sc.col, sc.z, stream);
        dump_dbg((prefix + ".stage" + std::to_string(i)).c_str(), nxt, L * ups_s[i] * Cout, stream);
        L *= ups_s[i];
        C = Cout;
        std::swap(cur, nxt);
    }
    // act_out: AntiAliasAct1d(SnakeBeta) on [L, C] (C = 24 main / 16 BWE).
    antialias_act(cur, L, C, prefix + ".act_out.upsample.filter", prefix + ".act_out.downsample.filter",
                  prefix + ".act_out.act.alpha", prefix + ".act_out.act.beta", sc.UP, sc.XT, stream);
    dump_dbg((prefix + ".act_out").c_str(), sc.XT, L * C, stream);
    // conv_out: C -> out_ch, k7 p3, NO bias (zero bias). K may need ld padding (24*7=168).
    const int64_t Kc = C * 7;
    const int64_t ldc = (Kc % 16 == 0) ? Kc : ((Kc + 15) / 16) * 16;
    kernels::im2col_1d(sc.XT, sc.col, L, C, 7, 1, 3, ldc, stream);
    const uint16_t *wc = (ldc != Kc) ? derived_ptr_.at(prefix + ".conv_out.weight")
                                     : weights_.at(prefix + ".conv_out.weight");
    kernels::vision_linear_bias(sc.col, wc, zero_bias_p_, out, L, out_ch, ldc, act_, stream);
}

void Ltx2Voc::mel_stft_bwe(const void *x, int64_t N, void *bwe_in, void *col, void *spec, void *logmel,
                           hipStream_t stream) {
    const char *fn = "Ltx2Voc::mel_stft_bwe";
    const int64_t hop = 80, win = 512, left_pad = win - hop;  // 432
    const int64_t frames = N / hop;
    const int64_t n_freqs = 257, mel_bins = 64;
    STRIX_CHECK(N % hop == 0, fn, ": N=", N, " not a multiple of hop=", hop);
    const uint16_t *basis = weights_.at("mel_stft.stft_fn.forward_basis");  // [514, 1, 512] -> [514, 512]
    const uint16_t *mel_basis = weights_.at("mel_stft.mel_basis");          // [64, 257]
    for (int c = 0; c < 2; ++c) {
        // x [N, 2] channels-last: channel c is x[n*2 + c] (stride 2, offset c).
        kernels::stft_im2col(x, col, N, frames, win, hop, left_pad, win, 2, c, stream);
        kernels::vision_linear_bias(col, basis, zero_bias_p_, spec, frames, 2 * n_freqs, win, act_, stream);
        kernels::stft_mel_log(spec, mel_basis, logmel, frames, n_freqs, mel_bins, stream);
        // logmel [frames, 64] -> bwe_in [frames, 128] column block c*64.
        STRIX_HIP_CHECK(hipMemcpy2DAsync((uint8_t *)bwe_in + (size_t)c * mel_bins * 2, (size_t)mel_bins * 2 * 2,
                                         logmel, (size_t)mel_bins * 2, (size_t)mel_bins * 2, frames,
                                         hipMemcpyDeviceToDevice, stream),
                        fn, ": logmel concat c=", c);
    }
}

void Ltx2Voc::forward(const void *mel_cl, int64_t Tm, void *wav_cl, hipStream_t stream) {
    const char *fn = "Ltx2Voc::forward";
    const int64_t mel_bins = 64, hop = 80;
    const int64_t N = Tm * 160;
    STRIX_CHECK(N % hop == 0, fn, ": N=", N, " not a multiple of hop=", hop);
    const int64_t frames = N / hop;
    const int64_t N48 = N * 3;

    const int64_t main_ups_s[6] = {5, 2, 2, 2, 2, 2};
    const int64_t main_ups_k[6] = {11, 4, 4, 4, 4, 4};
    const int64_t bwe_ups_s[5] = {6, 5, 2, 2, 2};
    const int64_t bwe_ups_k[5] = {12, 11, 4, 4, 4};
    const int64_t resnet_ks[3] = {3, 7, 11};

    // ---- scratch sizing: walk both vocoder configs for the pipeline peak ----
    int64_t peak_col = 0, peak_act = 0, peak_up = 0, peak_z = 0;
    auto walk = [&](int64_t L_in, int64_t hidden, int64_t n_up, const int64_t *ups_s, const int64_t *ups_k) {
        auto upd_col = [&](int64_t rows, int64_t K) {
            const int64_t ld = (K % 16 == 0) ? K : ((K + 15) / 16) * 16;
            peak_col = std::max(peak_col, rows * ld * 2);
        };
        auto upd_act = [&](int64_t L, int64_t C) {
            peak_act = std::max(peak_act, L * C * 2);
            peak_up = std::max(peak_up, 2 * L * C * 2);
        };
        upd_col(L_in, 128 * 7);
        upd_act(L_in, hidden);
        int64_t L = L_in, C = hidden;
        for (int64_t i = 0; i < n_up; ++i) {
            const int64_t Cout = C / 2;
            peak_z = std::max(peak_z, L * ups_s[i] * C * 2);
            upd_col(L * ups_s[i], C * ups_k[i]);  // upsampler unfold on the zero-stuffed signal
            L *= ups_s[i];
            C = Cout;
            upd_act(L, C);
            for (int64_t rk : resnet_ks) upd_col(L, C * rk);
        }
        upd_act(L, C);          // act_out
        upd_col(L, C * 7);      // conv_out
    };
    walk(Tm, 1536, 6, main_ups_s, main_ups_k);
    walk(frames, 512, 5, bwe_ups_s, bwe_ups_k);
    const int64_t spec_bytes = frames * (2 * 257) * 2;
    const int64_t logmel_bytes = frames * mel_bins * 2;
    const int64_t voc_in_bytes = Tm * 128 * 2;
    const int64_t wav16_bytes = N * 2 * 2;
    const int64_t bwe_in_bytes = frames * 128 * 2;
    const int64_t res_bytes = N48 * 2 * 2;
    const int64_t skip_bytes = N48 * 2 * 2;

    const int64_t need = 7 * peak_act + peak_up + peak_col + peak_z + spec_bytes + logmel_bytes + voc_in_bytes +
                        wav16_bytes + bwe_in_bytes + res_bytes + skip_bytes;
    arena_reset((size_t)need);
    last_scratch_ = (size_t)need;
    VocScratch sc;
    sc.A = arena_alloc((size_t)peak_act);
    sc.B = arena_alloc((size_t)peak_act);
    sc.R0 = arena_alloc((size_t)peak_act);
    sc.R1 = arena_alloc((size_t)peak_act);
    sc.R2 = arena_alloc((size_t)peak_act);
    sc.XT = arena_alloc((size_t)peak_act);
    sc.XT2 = arena_alloc((size_t)peak_act);
    sc.UP = arena_alloc((size_t)peak_up);
    sc.col = arena_alloc((size_t)peak_col);
    sc.z = arena_alloc((size_t)peak_z);
    sc.spec = arena_alloc((size_t)spec_bytes);
    sc.logmel = arena_alloc((size_t)logmel_bytes);
    void *voc_in = arena_alloc((size_t)voc_in_bytes);
    void *wav16 = arena_alloc((size_t)wav16_bytes);
    void *bwe_in = arena_alloc((size_t)bwe_in_bytes);
    void *residual = arena_alloc((size_t)res_bytes);
    void *skip = arena_alloc((size_t)skip_bytes);

    // Optional intermediate dumps (LTX2_VOC_DEBUG=<dir>): write each stage's channels-last BF16 buffer to
    // <dir>/<name>.bin as fp32 (cast from bf16) for parity debugging.
    if (const char *d = std::getenv("LTX2_VOC_DEBUG")) dbg_dir_ = d;

    // 1. mel reorder: [Tm, 64, 2] -> voc_in [Tm, 128] (128 = c*64+m).
    kernels::transpose_last2(mel_cl, voc_in, Tm, mel_bins, stream);
    dump_dbg("1_voc_in", voc_in, Tm * 128, stream);
    // 2. main vocoder -> wav16 [N, 2] (16 kHz).
    run_vocoder(voc_in, Tm, 128, 1536, 2, 6, main_ups_s, main_ups_k, resnet_ks, "vocoder", wav16, sc, stream);
    dump_dbg("2_wav16", wav16, N * 2, stream);
    // 3. mel_stft -> bwe_in [frames, 128].
    mel_stft_bwe(wav16, N, bwe_in, sc.col, sc.spec, sc.logmel, stream);
    dump_dbg("3_bwe_in", bwe_in, frames * 128, stream);
    // 4. BWE generator -> residual [N48, 2] (48 kHz).
    run_vocoder(bwe_in, frames, 128, 512, 2, 5, bwe_ups_s, bwe_ups_k, resnet_ks, "bwe_generator", residual, sc,
                stream);
    dump_dbg("4_residual", residual, N48 * 2, stream);
    // 5. resampler skip + residual -> wav_cl [N48, 2], clamped to [-1, 1].
    kernels::antialias_up(wav16, skip, N, 2, derived_ptr_.at("resampler.filter"), 43, 3, 7, 42, 3.0f, stream);
    dump_dbg("5_skip", skip, N48 * 2, stream);
    kernels::ltx2_add(residual, skip, wav_cl, N48 * 2, act_, stream);
    kernels::clamp_range(wav_cl, N48 * 2, -1.0f, 1.0f, stream);
    dump_dbg("6_out", wav_cl, N48 * 2, stream);
}

}  // namespace strix
