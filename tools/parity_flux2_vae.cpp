// CPU parity harness for the FLUX.2 VAE runtime (runtime/flux2_vae.cpp): a host-only mirror of the
// engine forward - the SAME flux2_vae.faf weights (BF16, upcast to FP32 here), the SAME stage structure
// stage-for-stage (conv3x3 / conv3x3_s2 / conv1x1 / groupnorm / silu / resnet / attention / encode /
// decode / encode_dit / decode_dit, channels-last [rows, C] fp32 throughout) - in plain FP32 with
// OpenMP, so the whole autoencoder runs on a CPU-only host. tools/ref_flux2_vae.py drives it against
// the diffusers AutoencoderKLFlux2 golden (fp32, CPU) and checks max abs diff < 2e-3 on decode,
// encode, round-trip, and the DiT token layout (patchify + bn normalize / denorm + un-patchify).
//
// The runtime itself is the HIP/WMMA path (BF16 activations, FP32 kernel math); this tool verifies the
// architecture, weight interpretation and the DiT layout the runtime emits. Where the runtime pads (the
// conv_in's K = 27 -> 32 zero columns for the WMMA GEMM), the zeros contribute nothing and this tool
// runs the raw K = 27 - arithmetically identical.
//
// I/O: raw FP32 little-endian, channels-last [rows, C] (row = h*W + w). Pixel convention: RGB in
// [-1, 1]. Latents: the posterior mode (first 32 of the 64 quant_conv channels). DiT tokens:
// [(H/16)*(W/16), 128], token channel ci = c*4 + ph*2 + pw, bn-normalized (running stats, eps 1e-4).
//
// Usage:
//   parity_flux2_vae <vae.faf> info
//   parity_flux2_vae <vae.faf> decode      <z.bin> <H_lat> <W_lat> <out.bin>
//   parity_flux2_vae <vae.faf> encode      <img.bin> <H> <W> <out.bin>
//   parity_flux2_vae <vae.faf> dit_encode  <img.bin> <H> <W> <out.bin>
//   parity_flux2_vae <vae.faf> dit_decode  <tok.bin> <H_tok> <W_tok> <out.bin>
//   parity_flux2_vae <vae.faf> roundtrip   <img.bin> <H> <W> <z.bin> <out.bin>
//   parity_flux2_vae <vae.faf> dump <dir> encode <img.bin> <H> <W>
//   parity_flux2_vae <vae.faf> dump <dir> decode <z.bin> <H_lat> <W_lat>
//
// 'dump <dir> ...' records every intermediate activation of the forward (channels-last fp32 bins,
// <dir>/<stage>.bin) at each major stage - conv_in, each down/up-block resnet + sampler, the mid
// resnets/attention, both conv_norm_outs, conv_out, quant_conv, mode - so tools/ref_flux2_vae.py
// --stages can compare them stage-for-stage against diffusers forward hooks and print the first
// stage whose max|diff| exceeds the threshold. Stage names: e_conv_in, e_db{i}_r{0,1}, e_db{i}_ds,
// e_mid_r0, e_mid_attn, e_mid_r1, e_norm_out, e_conv_out, e_quant, e_mode (encode); d_pqc,
// d_conv_in, d_mid_r0, d_mid_attn, d_mid_r1, d_ub{i}_r{0,1,2}, d_ub{i}_up, d_ub{i}_rs, d_norm_out,
// d_conv_out (decode; d_ub{i}_up = the nearest-2x step alone, d_ub{i}_rs = after the resample conv).

#include "common/check.hpp"
#include "formats/faf.hpp"

// OpenMP pragmas only (parallel / for schedule(static)) - no <omp.h>, matching the repo's
// ht_trellis_cpu convention (the header is not in the ci-runner's clang resource dir).
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

using namespace strix;

namespace {

// ---------------------------------------------------------------- file I/O

std::vector<float> read_bin(const std::string &path) {
    FILE *f = std::fopen(path.c_str(), "rb");
    STRIX_CHECK(f != nullptr, "parity_flux2_vae: cannot open ", path);
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    STRIX_CHECK(n > 0 && n % 4 == 0, "parity_flux2_vae: ", path, " bad size ", n);
    std::vector<float> v((size_t)n / 4);
    STRIX_CHECK(std::fread(v.data(), 4, v.size(), f) == v.size(), "parity_flux2_vae: short read ", path);
    std::fclose(f);
    return v;
}

void write_bin(const std::string &path, const std::vector<float> &v) {
    FILE *f = std::fopen(path.c_str(), "wb");
    STRIX_CHECK(f != nullptr, "parity_flux2_vae: cannot write ", path);
    STRIX_CHECK(std::fwrite(v.data(), 4, v.size(), f) == v.size(), "parity_flux2_vae: short write ", path);
    std::fclose(f);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// ---------------------------------------------------------------- the CPU mirror

struct Weight {
    std::vector<int64_t> shape;
    std::vector<float> v;  // BF16 -> FP32 upcast (the checkpoint is BF16; the golden's fp32 load sees
                           // the same values)
};

class CpuVae {
public:
    void load(const std::string &faf_path);

    // encode: img [H*W, 3] -> mode [H/8 * W/8, 32] (channels-last)
    void encode(const std::vector<float> &img, int64_t H, int64_t W, std::vector<float> &out_z) const;
    // decode: z [H_lat*W_lat, 32] -> [(8*H_lat)*(8*W_lat), 3]
    void decode(const std::vector<float> &z, int64_t H_lat, int64_t W_lat, std::vector<float> &out) const;
    // DiT layout: encode -> [(H/16)*(W/16), 128] bn-normalized tokens
    void encode_dit(const std::vector<float> &img, int64_t H, int64_t W, std::vector<float> &out_tok) const;
    // DiT layout: tokens [H_tok*W_tok, 128] -> [(16*H_tok)*(16*W_tok), 3]
    void decode_dit(const std::vector<float> &tok, int64_t H_tok, int64_t W_tok, std::vector<float> &out) const;

    int64_t z_dim() const { return z_dim_; }
    int64_t base() const { return base_; }
    const std::vector<double> &bn_mean() const { return bn_mean_; }
    const std::vector<double> &bn_sd() const { return bn_sd_; }

    // --- stage dump (debug): record every intermediate activation the forward computes ---
    void set_dump(bool on) { dump_on_ = on; }
    const std::map<std::string, std::vector<float>> &dumps() const { return dumps_; }

private:
    void rec(const std::string &name, const std::vector<float> &v) const {
        if (dump_on_) dumps_[name] = v;
    }
    // --- stages (mirror runtime/flux2_vae.cpp; fp32, channels-last) ---
    void conv3x3(const std::vector<float> &x, int64_t H, int64_t W, int64_t Cin, int64_t Cout,
                 const std::string &wn, const std::string &bn, std::vector<float> &out) const;
    void conv3x3_s2(const std::vector<float> &x, int64_t H, int64_t W, int64_t Cin, int64_t Cout,
                    const std::string &wn, const std::string &bn, std::vector<float> &out) const;
    void conv1x1(const std::vector<float> &x, int64_t rows, int64_t Cin, int64_t Cout, const std::string &wn,
                 const std::string &bn, std::vector<float> &out) const;
    void groupnorm(const std::vector<float> &x, const std::string &wn, const std::string &bn,
                   std::vector<float> &out, int64_t rows, int64_t C) const;
    static void silu(std::vector<float> &x);
    void resnet(const std::vector<float> &x, int64_t H, int64_t W, int64_t Cin, int64_t Cout,
                const std::string &prefix, std::vector<float> &out) const;
    void attention(const std::vector<float> &x, int64_t H, int64_t W, int64_t C, const std::string &prefix,
                   std::vector<float> &out) const;
    const std::vector<float> &t(const std::string &name) const;
    const Weight &tw(const std::string &name) const;

    std::map<std::string, Weight> w_;
    std::vector<double> bn_mean_, bn_sd_;
    int64_t z_dim_ = 32, enc_z_ = 64, base_ = 512;
    std::array<int64_t, 4> down_c_ = {128, 256, 512, 512}, up_c_ = {512, 512, 256, 128};
    mutable bool dump_on_ = false;
    mutable std::map<std::string, std::vector<float>> dumps_;
    static constexpr int64_t kGroups = 32;
    static constexpr double kGnEps = 1e-6;
    static constexpr double kBnEps = 1e-4;  // batch_norm_eps (vae/config.json)
};

const Weight &CpuVae::tw(const std::string &name) const {
    auto it = w_.find(name);
    STRIX_CHECK(it != w_.end(), "parity_flux2_vae: missing tensor ", name);
    return it->second;
}

const std::vector<float> &CpuVae::t(const std::string &name) const { return tw(name).v; }

void CpuVae::load(const std::string &faf_path) {
    const char *fn = "CpuVae::load";
    FafFile f(faf_path);
    STRIX_CHECK(f.meta("arch") == "flux2_vae", fn, ": arch=", f.meta("arch"));
    for (const auto &ft : f.tensors()) {
        STRIX_CHECK(ft.encoding == FafEncoding::BF16 || ft.encoding == FafEncoding::I64, fn,
                    ": tensor ", ft.name, " encoding ", (int)ft.encoding, " (expected BF16)");
        Weight wt;
        wt.shape = ft.shape;
        const uint16_t *bits = (const uint16_t *)f.data(ft, FafRole::Data);
        const int64_t n = ft.numel();
        wt.v.resize((size_t)n);
        for (int64_t j = 0; j < n; ++j) wt.v[j] = bf16_to_f32(bits[j]);
        w_[ft.name] = std::move(wt);
    }
    // Structure (same derivations as the runtime).
    auto dim0 = [&](const char *n) { return w_.at(n).shape[0]; };
    z_dim_ = dim0("post_quant_conv.weight");
    enc_z_ = dim0("quant_conv.weight");
    STRIX_CHECK(enc_z_ == 2 * z_dim_, fn, ": quant_conv != 2*z_dim");
    base_ = dim0("encoder.conv_norm_out.weight");
    for (int64_t i = 0; i < 4; ++i) {
        down_c_[i] = dim0(("encoder.down_blocks." + std::to_string(i) + ".resnets.0.conv1.weight").c_str());
        up_c_[i] = dim0(("decoder.up_blocks." + std::to_string(i) + ".resnets.0.conv1.weight").c_str());
    }
    STRIX_CHECK(down_c_[3] == base_ && up_c_[0] == base_, fn, ": base mismatch");
    // Fuse the attention to_q/to_k/to_v (the runtime fuses them into one GEMM; same arithmetic).
    for (const char *side : {"encoder", "decoder"}) {
        const std::string p = std::string(side) + ".mid_block.attentions.0.";
        const int64_t C = base_;
        Weight fused;
        fused.shape = {3 * C, C};
        fused.v.resize((size_t)3 * C * C);
        Weight fb;
        fb.shape = {3 * C};
        fb.v.resize((size_t)3 * C);
        const char *parts[3] = {"to_q", "to_k", "to_v"};
        for (int64_t j = 0; j < 3; ++j) {
            const std::string wn = p + parts[j] + ".weight", bn = p + parts[j] + ".bias";
            const Weight &W = tw(wn);
            const std::vector<int64_t> expect_w = {C, C};
            STRIX_CHECK(W.shape == expect_w, fn, ": ", wn, " shape");
            std::memcpy(fused.v.data() + (size_t)j * C * C, W.v.data(), (size_t)C * C * 4);
            const Weight &B = tw(bn);
            std::memcpy(fb.v.data() + (size_t)j * C, B.v.data(), (size_t)C * 4);
        }
        w_[p + "to_qkv.weight"] = std::move(fused);
        w_[p + "to_qkv.bias"] = std::move(fb);
    }
    // DiT bn stats: mean + sd = sqrt(var + eps) (the pipeline's running-stats transform, affine=False).
    const int64_t n = 4 * z_dim_;
    STRIX_CHECK(w_.at("bn.running_mean").shape[0] == n, fn, ": bn.running_mean size");
    bn_mean_.resize((size_t)n);
    bn_sd_.resize((size_t)n);
    const Weight &m = tw("bn.running_mean"), &v = tw("bn.running_var");
    for (int64_t j = 0; j < n; ++j) {
        bn_mean_[j] = m.v[j];
        bn_sd_[j] = std::sqrt((double)v.v[j] + kBnEps);
    }
    std::printf("loaded %s: %zu tensors, z_dim=%lld base=%lld down=[%lld %lld %lld %lld] up=[%lld %lld %lld %lld]\n",
                faf_path.c_str(), w_.size(), (long long)z_dim_, (long long)base_, (long long)down_c_[0],
                (long long)down_c_[1], (long long)down_c_[2], (long long)down_c_[3], (long long)up_c_[0],
                (long long)up_c_[1], (long long)up_c_[2], (long long)up_c_[3]);
}

// GEMM: out[r, n] = sum_k x[r, k] * w[n, k] + b[n]  (w row-major [N, K], the checkpoint layout).
static void gemm(const std::vector<float> &x, const std::vector<float> &w, const std::vector<float> &b,
                 std::vector<float> &out, int64_t M, int64_t N, int64_t K) {
    #pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < M; ++r) {
        const float *xr = x.data() + (size_t)r * K;
        float *orow = out.data() + (size_t)r * N;
        for (int64_t n = 0; n < N; ++n) {
            const float *wr = w.data() + (size_t)n * K;
            float acc = b[n];
            for (int64_t k = 0; k < K; ++k) acc += xr[k] * wr[k];
            orow[n] = acc;
        }
    }
}

void CpuVae::conv1x1(const std::vector<float> &x, int64_t rows, int64_t Cin, int64_t Cout, const std::string &wn,
                     const std::string &bn, std::vector<float> &out) const {
    out.assign((size_t)rows * Cout, 0.f);
    gemm(x, t(wn), t(bn), out, rows, Cout, Cin);
}

    // 3x3 pad-1 conv, direct (no im2col buffer): each thread gathers its 3x3xCin window once, then GEMMs.
void CpuVae::conv3x3(const std::vector<float> &x, int64_t H, int64_t W, int64_t Cin, int64_t Cout,
                     const std::string &wn, const std::string &bn, std::vector<float> &out) const {
    const int64_t rows = H * W, K = Cin * 9;
    out.assign((size_t)rows * Cout, 0.f);
    const Weight &Wt = tw(wn);
    const std::vector<float> &bias = t(bn);
    const std::vector<int64_t> expect4 = {Cout, Cin, 3, 3};
    STRIX_CHECK(Wt.shape == expect4, "parity: ", wn, " shape");
    #pragma omp parallel
    {
        std::vector<float> local_win((size_t)K);
        #pragma omp for schedule(static)
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t h = r / W, w = r % W;
            for (int64_t c = 0; c < Cin; ++c)
                for (int64_t kh = 0; kh < 3; ++kh)
                    for (int64_t kw = 0; kw < 3; ++kw) {
                        const int64_t hh = h + kh - 1, ww = w + kw - 1;
                        local_win[c * 9 + kh * 3 + kw] =
                            (hh >= 0 && hh < H && ww >= 0 && ww < W) ? x[(hh * W + ww) * Cin + c] : 0.f;
                    }
            float *orow = out.data() + (size_t)r * Cout;
            for (int64_t n = 0; n < Cout; ++n) {
                const float *wr = Wt.v.data() + (size_t)n * K;
                float acc = bias[n];
                for (int64_t k = 0; k < K; ++k) acc += local_win[k] * wr[k];
                orow[n] = acc;
            }
        }
    }
}

// Downsample2D: pad (0,1,0,1) + 3x3 stride-2 conv. Ho = (H-2)/2+1, Wo = (W-2)/2+1.
void CpuVae::conv3x3_s2(const std::vector<float> &x, int64_t H, int64_t W, int64_t Cin, int64_t Cout,
                        const std::string &wn, const std::string &bn, std::vector<float> &out) const {
    const int64_t Ho = (H - 2) / 2 + 1, Wo = (W - 2) / 2 + 1;
    const int64_t rows = Ho * Wo, K = Cin * 9;
    out.assign((size_t)rows * Cout, 0.f);
    const Weight &Wt = tw(wn);
    const std::vector<float> &bias = t(bn);
    const std::vector<int64_t> expect4 = {Cout, Cin, 3, 3};
    STRIX_CHECK(Wt.shape == expect4, "parity: ", wn, " shape");
    #pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t oh = r / Wo, ow = r % Wo;
        float *orow = out.data() + (size_t)r * Cout;
        for (int64_t n = 0; n < Cout; ++n) {
            const float *wr = Wt.v.data() + (size_t)n * K;
            float acc = bias[n];
            for (int64_t c = 0; c < Cin; ++c)
                for (int64_t kh = 0; kh < 3; ++kh)
                    for (int64_t kw = 0; kw < 3; ++kw) {
                        const int64_t hh = oh * 2 + kh, ww = ow * 2 + kw;
                        if (hh < H && ww < W) acc += x[(hh * W + ww) * Cin + c] * wr[c * 9 + kh * 3 + kw];
                    }
            orow[n] = acc;
        }
    }
}

// True GroupNorm (diffusers nn.GroupNorm): per group, the mean/var (biased) span the group's cg = C/G
// channels AND all `rows` spatial positions - NOT per position. Two-pass stats (mean, then centered sum
// of squares) in fp64; the golden's fp32 Welford agrees to ~1e-7. The old per-(row, group) reduction
// was the structural bug: a per-position GN is a different function and diverged from the golden by
// O(1) at every stage while staying internally self-consistent. out may alias x (the stats are read
// from x only, before any write).
void CpuVae::groupnorm(const std::vector<float> &x, const std::string &wn, const std::string &bn,
                       std::vector<float> &out, int64_t rows, int64_t C) const {
    const int64_t G = kGroups, cg = C / G;
    STRIX_CHECK(C % G == 0, "parity: C=", C, " groups=", G);
    const std::vector<float> &gw = t(wn), &gb = t(bn);
    std::vector<double> mean((size_t)G), rstd((size_t)G);
    #pragma omp parallel for schedule(static)
    for (int64_t g = 0; g < G; ++g) {
        double sum = 0.0;
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t j = 0; j < cg; ++j) sum += x[(size_t)r * C + g * cg + j];
        const double m = sum / (double)(rows * cg);
        mean[(size_t)g] = m;
        double var = 0.0;
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t j = 0; j < cg; ++j) {
                const double d = (double)x[(size_t)r * C + g * cg + j] - m;
                var += d * d;
            }
        rstd[(size_t)g] = 1.0 / std::sqrt(var / (double)(rows * cg) + kGnEps);
    }
    out.assign((size_t)rows * C, 0.f);
    #pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t c = 0; c < C; ++c) {
            const int64_t g = c / cg;
            out[(size_t)r * C + c] = (float)(((double)x[(size_t)r * C + c] - mean[(size_t)g]) * rstd[(size_t)g] *
                                             (double)gw[(size_t)c] + (double)gb[(size_t)c]);
        }
}

void CpuVae::silu(std::vector<float> &x) {
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < x.size(); ++i) x[i] = x[i] / (1.0f + std::exp(-x[i]));
}

void CpuVae::resnet(const std::vector<float> &x, int64_t H, int64_t W, int64_t Cin, int64_t Cout,
                    const std::string &prefix, std::vector<float> &out) const {
    const int64_t rows = H * W;
    // Shortcut: 1x1 conv iff the block changes width (conv_shortcut exists iff in != out).
    std::vector<float> h;
    const std::vector<float> *hp = &x;
    if (w_.count(prefix + "conv_shortcut.weight")) {
        conv1x1(x, rows, Cin, Cout, prefix + "conv_shortcut.weight", prefix + "conv_shortcut.bias", h);
        hp = &h;
    }
    std::vector<float> t1;
    groupnorm(x, prefix + "norm1.weight", prefix + "norm1.bias", t1, rows, Cin);
    silu(t1);
    std::vector<float> c1;
    conv3x3(t1, H, W, Cin, Cout, prefix + "conv1.weight", prefix + "conv1.bias", c1);
    std::vector<float> t2;
    groupnorm(c1, prefix + "norm2.weight", prefix + "norm2.bias", t2, rows, Cout);
    silu(t2);
    std::vector<float> c2;
    conv3x3(t2, H, W, Cout, Cout, prefix + "conv2.weight", prefix + "conv2.bias", c2);
    out.assign((size_t)rows * Cout, 0.f);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < out.size(); ++i) out[i] = c2[i] + (*hp)[i];
}

void CpuVae::attention(const std::vector<float> &x, int64_t H, int64_t W, int64_t C, const std::string &prefix,
                       std::vector<float> &out) const {
    const int64_t rows = H * W;
    std::vector<float> t;
    groupnorm(x, prefix + "group_norm.weight", prefix + "group_norm.bias", t, rows, C);
    std::vector<float> qkv;
    conv1x1(t, rows, C, 3 * C, prefix + "to_qkv.weight", prefix + "to_qkv.bias", qkv);
    // Single-head non-causal full spatial attention, scale 1/sqrt(C) (vae_attn's semantics).
    const float scale = 1.0f / std::sqrt((float)C);
    std::vector<float> attn((size_t)rows * C);
    #pragma omp parallel
    {
        std::vector<float> ls((size_t)rows);
        #pragma omp for schedule(static)
        for (int64_t r = 0; r < rows; ++r) {
            const float *q = qkv.data() + (size_t)r * 3 * C;
            const float *kb = qkv.data() + C;  // k starts at column C
            float mx = -INFINITY;
            for (int64_t j = 0; j < rows; ++j) {
                const float *kj = kb + (size_t)j * 3 * C;
                float dot = 0.f;
                for (int64_t d = 0; d < C; ++d) dot += q[d] * kj[d];
                ls[j] = dot * scale;
                mx = std::fmax(mx, ls[j]);
            }
            float sum = 0.f;
            for (int64_t j = 0; j < rows; ++j) {
                ls[j] = std::exp(ls[j] - mx);
                sum += ls[j];
            }
            const float inv = 1.0f / sum;
            const float *vb = kb + C;  // v starts at column 2C
            float *orow = attn.data() + (size_t)r * C;
            for (int64_t d = 0; d < C; ++d) {
                float acc = 0.f;
                for (int64_t j = 0; j < rows; ++j) acc += ls[j] * inv * vb[(size_t)j * 3 * C + d];
                orow[d] = acc;
            }
        }
    }
    std::vector<float> p;
    conv1x1(attn, rows, C, C, prefix + "to_out.0.weight", prefix + "to_out.0.bias", p);
    out.assign((size_t)rows * C, 0.f);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < out.size(); ++i) out[i] = p[i] + x[i];
}

void CpuVae::encode(const std::vector<float> &img, int64_t H, int64_t W, std::vector<float> &out_z) const {
    STRIX_CHECK(H % 8 == 0 && W % 8 == 0, "parity: encode H=", H, " W=", W);
    const int64_t Z = z_dim_, EZ = enc_z_;
    std::vector<float> x;
    conv3x3(img, H, W, 3, down_c_[0], "encoder.conv_in.weight", "encoder.conv_in.bias", x);
    rec("e_conv_in", x);
    int64_t Hc = H, Wc = W;
    for (int64_t i = 0; i < 4; ++i) {
        const std::string p = "encoder.down_blocks." + std::to_string(i) + ".";
        std::vector<float> y;
        resnet(x, Hc, Wc, i == 0 ? down_c_[0] : down_c_[i - 1], down_c_[i], p + "resnets.0.", y);
        rec("e_db" + std::to_string(i) + "_r0", y);
        std::vector<float> z;
        resnet(y, Hc, Wc, down_c_[i], down_c_[i], p + "resnets.1.", z);
        rec("e_db" + std::to_string(i) + "_r1", z);
        if (i < 3) {
            conv3x3_s2(z, Hc, Wc, down_c_[i], down_c_[i], p + "downsamplers.0.conv.weight",
                       p + "downsamplers.0.conv.bias", x);
            rec("e_db" + std::to_string(i) + "_ds", x);
            Hc = (Hc - 2) / 2 + 1;
            Wc = (Wc - 2) / 2 + 1;
        } else {
            x = std::move(z);
        }
    }
    std::vector<float> y;
    resnet(x, Hc, Wc, base_, base_, "encoder.mid_block.resnets.0.", y);
    rec("e_mid_r0", y);
    x = std::move(y);
    attention(x, Hc, Wc, base_, "encoder.mid_block.attentions.0.", y);
    rec("e_mid_attn", y);
    x = std::move(y);
    resnet(x, Hc, Wc, base_, base_, "encoder.mid_block.resnets.1.", y);
    rec("e_mid_r1", y);
    x = std::move(y);
    const int64_t rows_lat = Hc * Wc;
    groupnorm(x, "encoder.conv_norm_out.weight", "encoder.conv_norm_out.bias", y, rows_lat, base_);
    x = std::move(y);
    rec("e_norm_out", x);  // the GN output, before SiLU (conv_act is a separate diffusers module)
    silu(x);
    conv3x3(x, Hc, Wc, base_, EZ, "encoder.conv_out.weight", "encoder.conv_out.bias", y);
    x = std::move(y);
    rec("e_conv_out", x);
    conv1x1(x, rows_lat, EZ, EZ, "quant_conv.weight", "quant_conv.bias", y);
    rec("e_quant", y);
    // mode() = the mean = the first Z of the 2*Z quant_conv channels.
    out_z.assign((size_t)rows_lat * Z, 0.f);
    for (int64_t r = 0; r < rows_lat; ++r)
        for (int64_t c = 0; c < Z; ++c) out_z[r * Z + c] = y[r * EZ + c];
    rec("e_mode", out_z);
}

void CpuVae::decode(const std::vector<float> &z, int64_t H_lat, int64_t W_lat, std::vector<float> &out) const {
    const int64_t rows0 = H_lat * W_lat;
    std::vector<float> x, y;
    conv1x1(z, rows0, z_dim_, z_dim_, "post_quant_conv.weight", "post_quant_conv.bias", x);
    rec("d_pqc", x);
    conv3x3(x, H_lat, W_lat, z_dim_, base_, "decoder.conv_in.weight", "decoder.conv_in.bias", y);
    int64_t H = H_lat, W = W_lat;
    x = std::move(y);
    rec("d_conv_in", x);
    resnet(x, H, W, base_, base_, "decoder.mid_block.resnets.0.", y);
    rec("d_mid_r0", y);
    x = std::move(y);
    attention(x, H, W, base_, "decoder.mid_block.attentions.0.", y);
    rec("d_mid_attn", y);
    x = std::move(y);
    resnet(x, H, W, base_, base_, "decoder.mid_block.resnets.1.", y);
    rec("d_mid_r1", y);
    x = std::move(y);
    for (int64_t i = 0; i < 4; ++i) {
        const std::string p = "decoder.up_blocks." + std::to_string(i) + ".";
        const int64_t rows = H * W;
        const int64_t in_c = (i == 0) ? base_ : up_c_[i - 1];
        resnet(x, H, W, in_c, up_c_[i], p + "resnets.0.", y);
        rec("d_ub" + std::to_string(i) + "_r0", y);
        std::vector<float> y2;
        resnet(y, H, W, up_c_[i], up_c_[i], p + "resnets.1.", y2);
        rec("d_ub" + std::to_string(i) + "_r1", y2);
        std::vector<float> y3;
        resnet(y2, H, W, up_c_[i], up_c_[i], p + "resnets.2.", y3);
        rec("d_ub" + std::to_string(i) + "_r2", y3);
        if (i < 3) {
            // Upsample2D: nearest 2x then the 3x3 resample conv.
            std::vector<float> up((size_t)4 * rows * up_c_[i]);
            for (int64_t h = 0; h < H; ++h)
                for (int64_t w = 0; w < W; ++w)
                    for (int64_t a = 0; a < 2; ++a)
                        for (int64_t b = 0; b < 2; ++b)
                            for (int64_t c = 0; c < up_c_[i]; ++c)
                                up[((2 * h + a) * 2 * W + (2 * w + b)) * up_c_[i] + c] =
                                    y3[(h * W + w) * up_c_[i] + c];
            rec("d_ub" + std::to_string(i) + "_up", up);  // the nearest-2x step alone (no diffusers hook)
            conv3x3(up, 2 * H, 2 * W, up_c_[i], up_c_[i], p + "upsamplers.0.conv.weight",
                    p + "upsamplers.0.conv.bias", x);
            rec("d_ub" + std::to_string(i) + "_rs", x);
            H *= 2;
            W *= 2;
        } else {
            x = std::move(y3);
        }
    }
    const int64_t rows = H * W;
    groupnorm(x, "decoder.conv_norm_out.weight", "decoder.conv_norm_out.bias", y, rows, up_c_[3]);
    x = std::move(y);
    rec("d_norm_out", x);  // the GN output, before SiLU
    silu(x);
    conv3x3(x, H, W, up_c_[3], 3, "decoder.conv_out.weight", "decoder.conv_out.bias", out);
    rec("d_conv_out", out);
}

void CpuVae::encode_dit(const std::vector<float> &img, int64_t H, int64_t W, std::vector<float> &out_tok) const {
    STRIX_CHECK(H % 16 == 0 && W % 16 == 0, "parity: dit_encode H=", H, " W=", W);
    const int64_t H_lat = H / 8, W_lat = W / 8, Z = z_dim_;
    std::vector<float> z;
    encode(img, H, W, z);
    // patchify 2x2 (token channel c*4 + ph*2 + pw) + bn normalize (x - mean) / sd.
    const int64_t H2 = H_lat / 2, W2 = W_lat / 2;
    out_tok.assign((size_t)H2 * W2 * 4 * Z, 0.f);
    for (int64_t h2 = 0; h2 < H2; ++h2)
        for (int64_t w2 = 0; w2 < W2; ++w2)
            for (int64_t c = 0; c < Z; ++c)
                for (int64_t ph = 0; ph < 2; ++ph)
                    for (int64_t pw = 0; pw < 2; ++pw) {
                        const int64_t ci = c * 4 + ph * 2 + pw;
                        const float v = z[((2 * h2 + ph) * W_lat + (2 * w2 + pw)) * Z + c];
                        out_tok[(h2 * W2 + w2) * 4 * Z + ci] = (v - (float)bn_mean_[ci]) / (float)bn_sd_[ci];
                    }
}

void CpuVae::decode_dit(const std::vector<float> &tok, int64_t H_tok, int64_t W_tok,
                        std::vector<float> &out) const {
    // denormalize (x * sd + mean) + un-patchify -> latent [2*H_tok, 2*W_tok, Z] -> decode.
    const int64_t Z = z_dim_, H_lat = 2 * H_tok, W_lat = 2 * W_tok;
    std::vector<float> z((size_t)H_lat * W_lat * Z);
    for (int64_t h2 = 0; h2 < H_tok; ++h2)
        for (int64_t w2 = 0; w2 < W_tok; ++w2)
            for (int64_t c = 0; c < Z; ++c)
                for (int64_t ph = 0; ph < 2; ++ph)
                    for (int64_t pw = 0; pw < 2; ++pw) {
                        const int64_t ci = c * 4 + ph * 2 + pw;
                        const float v = tok[(h2 * W_tok + w2) * 4 * Z + ci];
                        z[((2 * h2 + ph) * W_lat + (2 * w2 + pw)) * Z + c] = v * (float)bn_sd_[ci] + (float)bn_mean_[ci];
                    }
    decode(z, H_lat, W_lat, out);
}

}  // namespace

int main(int argc, char **argv) {
    try {
        STRIX_CHECK(argc >= 3,
                    "usage: parity_flux2_vae <vae.faf> "
                    "<info|decode|encode|dit_encode|dit_decode|roundtrip|dump> ...",
                    "(decode <z.bin> <H_lat> <W_lat> <out.bin>; encode/dit_encode/dit_decode <in.bin> <H> <W> "
                    "<out.bin>; roundtrip <img.bin> <H> <W> <z.bin> <out.bin>; dump <dir> <encode|decode> "
                    "<in.bin> <H> <W>)");
        const std::string faf = argv[1];
        const std::string mode = argv[2];
        CpuVae vae;
        vae.load(faf);
        const int64_t Z = vae.z_dim();
        if (mode == "info") {
            std::printf("bn_mean[0..3]: %.6g %.6g %.6g %.6g\n", vae.bn_mean()[0], vae.bn_mean()[1], vae.bn_mean()[2],
                        vae.bn_mean()[3]);
            std::printf("bn_sd[0..3]:   %.6g %.6g %.6g %.6g\n", vae.bn_sd()[0], vae.bn_sd()[1], vae.bn_sd()[2],
                        vae.bn_sd()[3]);
            return 0;
        }
        if (mode == "dump") {
            // dump <dir> <encode|decode> <in.bin> <H> <W>: run the forward with stage recording on and
            // write every intermediate activation to <dir>/<stage>.bin (channels-last fp32).
            STRIX_CHECK(argc == 8, "dump: expected <dir> <encode|decode> <in.bin> <H> <W>");
            const std::string dir = argv[3];
            const std::string side = argv[4];
            std::filesystem::create_directories(dir);
            vae.set_dump(true);
            const auto t_dump = std::chrono::steady_clock::now();
            if (side == "encode") {
                const int64_t H = std::atoll(argv[6]), W = std::atoll(argv[7]);
                const std::vector<float> img = read_bin(argv[5]);
                STRIX_CHECK((int64_t)img.size() == H * W * 3, "dump encode: img.bin has ", img.size(),
                            " floats, expected ", H * W * 3);
                std::vector<float> z;
                vae.encode(img, H, W, z);
            } else if (side == "decode") {
                const int64_t H = std::atoll(argv[6]), W = std::atoll(argv[7]);
                const std::vector<float> z = read_bin(argv[5]);
                STRIX_CHECK((int64_t)z.size() == H * W * Z, "dump decode: z.bin has ", z.size(), " floats, expected ",
                            H * W * Z);
                std::vector<float> out;
                vae.decode(z, H, W, out);
            } else {
                STRIX_CHECK(false, "dump: side must be encode|decode, got '", side, "'");
            }
            for (const auto &kv : vae.dumps()) {
                const std::string p = dir + "/" + kv.first + ".bin";
                write_bin(p, kv.second);
                std::printf("dump: %s (%zu floats)\n", p.c_str(), kv.second.size());
            }
            std::printf("dump %s: %zu stages in %.1f s\n", side.c_str(), vae.dumps().size(),
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dump).count());
            return 0;
        }
        const auto t0 = std::chrono::steady_clock::now();
        if (mode == "decode") {
            STRIX_CHECK(argc == 7, "decode: expected <z.bin> <H_lat> <W_lat> <out.bin>");
            const int64_t H = std::atoll(argv[4]), W = std::atoll(argv[5]);
            const std::vector<float> z = read_bin(argv[3]);
            STRIX_CHECK((int64_t)z.size() == H * W * Z, "decode: z.bin has ", z.size(), " floats, expected ",
                        H * W * Z);
            std::vector<float> out;
            vae.decode(z, H, W, out);
            const int64_t rows = (8 * H) * (8 * W);
            STRIX_CHECK((int64_t)out.size() == rows * 3, "decode: out size");
            write_bin(argv[6], out);
            std::printf("decode: z [%lld,%lld,%lld] -> out [%lld,%lld,3] in %.1f s\n", (long long)H, (long long)W,
                        (long long)Z, (long long)(8 * H), (long long)(8 * W),
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            return 0;
        }
        if (mode == "encode" || mode == "dit_encode") {
            STRIX_CHECK(argc == 7, mode, ": expected <img.bin> <H> <W> <out.bin>");
            const int64_t H = std::atoll(argv[4]), W = std::atoll(argv[5]);
            const std::vector<float> img = read_bin(argv[3]);
            STRIX_CHECK((int64_t)img.size() == H * W * 3, mode, ": img.bin has ", img.size(), " floats, expected ",
                        H * W * 3);
            std::vector<float> out;
            if (mode == "encode") {
                vae.encode(img, H, W, out);
                const int64_t rows = (H / 8) * (W / 8);
                STRIX_CHECK((int64_t)out.size() == rows * Z, mode, ": out size");
                std::printf("encode: img [%lld,%lld,3] -> z [%lld,%lld,%lld] in %.1f s\n", (long long)H,
                            (long long)W, (long long)(H / 8), (long long)(W / 8), (long long)Z,
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            } else {
                vae.encode_dit(img, H, W, out);
                const int64_t rows = (H / 16) * (W / 16);
                STRIX_CHECK((int64_t)out.size() == rows * 4 * Z, mode, ": out size");
                std::printf("dit_encode: img [%lld,%lld,3] -> tok [%lld,%lld,%lld] in %.1f s\n", (long long)H,
                            (long long)W, (long long)(H / 16), (long long)(W / 16), (long long)(4 * Z),
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
            write_bin(argv[6], out);
            return 0;
        }
        if (mode == "dit_decode") {
            STRIX_CHECK(argc == 7, "dit_decode: expected <tok.bin> <H_tok> <W_tok> <out.bin>");
            const int64_t H_tok = std::atoll(argv[4]), W_tok = std::atoll(argv[5]);
            const std::vector<float> tok = read_bin(argv[3]);
            STRIX_CHECK((int64_t)tok.size() == H_tok * W_tok * 4 * Z, "dit_decode: tok.bin has ", tok.size(),
                        " floats, expected ", H_tok * W_tok * 4 * Z);
            std::vector<float> out;
            vae.decode_dit(tok, H_tok, W_tok, out);
            const int64_t rows = (16 * H_tok) * (16 * W_tok);
            STRIX_CHECK((int64_t)out.size() == rows * 3, "dit_decode: out size");
            write_bin(argv[6], out);
            std::printf("dit_decode: tok [%lld,%lld,%lld] -> out [%lld,%lld,3] in %.1f s\n", (long long)H_tok,
                        (long long)W_tok, (long long)(4 * Z), (long long)(16 * H_tok), (long long)(16 * W_tok),
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            return 0;
        }
        if (mode == "roundtrip") {
            STRIX_CHECK(argc == 8, "roundtrip: expected <img.bin> <H> <W> <z.bin> <out.bin>");
            const int64_t H = std::atoll(argv[4]), W = std::atoll(argv[5]);
            const std::vector<float> img = read_bin(argv[3]);
            STRIX_CHECK((int64_t)img.size() == H * W * 3, "roundtrip: img.bin size");
            std::vector<float> z, out;
            vae.encode(img, H, W, z);
            write_bin(argv[6], z);
            vae.decode(z, H / 8, W / 8, out);
            const int64_t rows = H * W;
            STRIX_CHECK((int64_t)out.size() == rows * 3, "roundtrip: out size");
            write_bin(argv[7], out);
            std::printf("roundtrip: img [%lld,%lld,3] -> z [%lld,%lld,%lld] -> out in %.1f s\n", (long long)H,
                        (long long)W, (long long)(H / 8), (long long)(W / 8), (long long)Z,
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            return 0;
        }
        STRIX_CHECK(false, "parity_flux2_vae: unknown mode '", mode, "'");
        return 2;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "parity_flux2_vae: %s\n", e.what());
        return 1;
    }
}
