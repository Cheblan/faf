// test_wan_vae_kernels: CPU-vs-GPU bit-exact check of the Wan VAE decoder kernels
// (kernels/wan_vae.hip). Each test fills a random BF16-bit input, runs the GPU kernel and a plain
// C++ reference of the same index mapping, and compares the raw uint16 bits (these kernels are pure
// copies/rearrangements, so bit-exactness is the right gate). The index mappings mirror
// ref_wan_vae.py / the diffusers source; end-to-end correctness vs the golden decode is checked
// separately by the Wan VAE runtime smoke tool.

#include "kernels/wan_vae.hpp"
#include "runtime/device_buffer.hpp"

#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
int g_pass = 0;

void report(const std::string &name, size_t n, size_t mism) {
    if (mism == 0) {
        ++g_pass;
        std::printf("  PASS  %-28s (%zu elems)\n", name.c_str(), n);
    } else {
        ++g_fail;
        std::printf("  FAIL  %-28s (%zu/%zu mismatch)\n", name.c_str(), mism, n);
    }
}

std::vector<uint16_t> rand_bits(size_t n, std::mt19937 &rng) {
    std::vector<uint16_t> v(n);
    std::uniform_int_distribution<unsigned> d(0, 0xFFFF);
    for (auto &x : v) x = (uint16_t)d(rng);
    return v;
}

// ---- CPU references (same index mapping as the kernels) ----

void cpu_im2col_causal(const std::vector<uint16_t> &x, const std::vector<uint16_t> *cache,
                       std::vector<uint16_t> &out, int64_t T, int64_t H, int64_t W, int64_t C, int64_t kt, int64_t kh,
                       int64_t kw, int64_t pad_h, int64_t pad_w, int64_t front_pad, int64_t cache_T) {
    const int64_t K = C * kt * kh * kw;
    for (int64_t pos = 0; pos < T * H * W; ++pos) {
        const int64_t w = pos % W, h = (pos / W) % H, t = pos / (H * W);
        for (int64_t k = 0; k < K; ++k) {
            const int64_t dw = k % kw, dh = (k / kw) % kh, dt = (k / (kw * kh)) % kt, c = k / (kw * kh * kt);
            const int64_t jt = t + dt;
            uint16_t v = 0;
            if (jt >= front_pad) {
                const int64_t jh = h + dh - pad_h, jw = w + dw - pad_w;
                if (jh >= 0 && jh < H && jw >= 0 && jw < W) {
                    if (jt < front_pad + cache_T)
                        v = (*cache)[((jt - front_pad) * H + jh) * W * C + jw * C + c];
                    else
                        v = x[((jt - front_pad - cache_T) * H + jh) * W * C + jw * C + c];
                }
            }
            out[pos * K + k] = v;
        }
    }
}

void cpu_im2col_2d_3x3(const std::vector<uint16_t> &x, std::vector<uint16_t> &out, int64_t T, int64_t H, int64_t W,
                       int64_t C) {
    const int64_t K = C * 9;
    for (int64_t pos = 0; pos < T * H * W; ++pos) {
        const int64_t w = pos % W, h = (pos / W) % H, t = pos / (H * W);
        for (int64_t k = 0; k < K; ++k) {
            const int64_t kw_ = k % 3, kh_ = (k / 3) % 3, c = k / 9;
            const int64_t jh = h + kh_ - 1, jw = w + kw_ - 1;
            uint16_t v = 0;
            if (jh >= 0 && jh < H && jw >= 0 && jw < W) v = x[(t * H + jh) * W * C + jw * C + c];
            out[pos * K + k] = v;
        }
    }
}

void cpu_nearest2x(const std::vector<uint16_t> &x, std::vector<uint16_t> &out, int64_t T, int64_t H, int64_t W,
                   int64_t C) {
    for (int64_t t = 0; t < T; ++t)
        for (int64_t h = 0; h < H; ++h)
            for (int64_t w = 0; w < W; ++w)
                for (int64_t c = 0; c < C; ++c) {
                    const uint16_t v = x[(t * H + h) * W * C + w * C + c];
                    for (int a = 0; a < 2; ++a)
                        for (int b = 0; b < 2; ++b) out[(t * 2 * H + 2 * h + a) * 2 * W * C + (2 * w + b) * C + c] = v;
                }
}

void cpu_temporal_interleave(const std::vector<uint16_t> &x, std::vector<uint16_t> &out, int64_t T, int64_t H,
                             int64_t W, int64_t C) {
    for (int64_t t = 0; t < T; ++t)
        for (int64_t h = 0; h < H; ++h)
            for (int64_t w = 0; w < W; ++w)
                for (int64_t c = 0; c < C; ++c) {
                    out[(2 * t) * H * W * C + (h * W + w) * C + c] = x[((t * H + h) * W + w) * 2 * C + c];
                    out[(2 * t + 1) * H * W * C + (h * W + w) * C + c] = x[((t * H + h) * W + w) * 2 * C + C + c];
                }
}

void cpu_dup_up3d_temporal(const std::vector<uint16_t> &x, std::vector<uint16_t> &out, int64_t T, int64_t H, int64_t W,
                           int64_t in_c, int64_t out_c, int64_t ft, int64_t fs, bool first_chunk) {
    const int64_t repeats = out_c * ft * fs * fs / in_c;
    const int64_t trim = first_chunk ? ft - 1 : 0;
    const int64_t out_T = T * ft - trim;
    for (int64_t to = 0; to < out_T; ++to) {
        const int64_t f = to + trim, t = f / ft, ft_i = f % ft;
        for (int64_t h = 0; h < H; ++h)
            for (int64_t w = 0; w < W; ++w)
                for (int64_t oc = 0; oc < out_c; ++oc)
                    for (int64_t fs1 = 0; fs1 < fs; ++fs1)
                        for (int64_t fs2 = 0; fs2 < fs; ++fs2) {
                            const int64_t s = ft_i * fs * fs + fs1 * fs + fs2;
                            const int64_t ic = (oc * ft * fs * fs + s) / repeats;
                            out[to * (H * fs) * (W * fs) * out_c + (h * fs + fs1) * (W * fs) * out_c +
                                (w * fs + fs2) * out_c + oc] = x[(t * H + h) * W * in_c + w * in_c + ic];
                        }
    }
}

// ---- GPU runners ----

void test_im2col_causal(const std::string &name, int64_t T, int64_t H, int64_t W, int64_t C, int64_t kt, int64_t kh,
                        int64_t kw, int64_t pad_h, int64_t pad_w, int64_t cache_T, std::mt19937 &rng) {
    const int64_t front_pad = kt - 1 - cache_T;
    const int64_t nx = T * H * W * C;
    const int64_t nc = cache_T * H * W * C;
    const int64_t K = C * kt * kh * kw;
    auto x = rand_bits((size_t)nx, rng);
    std::vector<uint16_t> cache;
    if (cache_T > 0) cache = rand_bits((size_t)nc, rng);
    strix::DeviceBuffer<uint16_t> xd((size_t)nx, "t_x"), cd(cache_T ? (size_t)nc : 1, "t_cache"),
        od((size_t)T * H * W * K, "t_out");
    xd.upload(x);
    if (cache_T) cd.upload(cache);
    strix::kernels::im2col_causal(xd.get(), cache_T ? cd.get() : nullptr, od.get(), T, H, W, C, kt, kh, kw, pad_h,
                                  pad_w, front_pad, cache_T, nullptr);
    auto got = od.to_host();
    std::vector<uint16_t> ref((size_t)T * H * W * K);
    cpu_im2col_causal(x, cache_T ? &cache : nullptr, ref, T, H, W, C, kt, kh, kw, pad_h, pad_w, front_pad, cache_T);
    size_t mism = 0;
    for (size_t i = 0; i < ref.size(); ++i) mism += (got[i] != ref[i]);
    report(name, (size_t)T * H * W * K, mism);
}

void test_im2col_2d_3x3(int64_t T, int64_t H, int64_t W, int64_t C, std::mt19937 &rng) {
    const int64_t nx = T * H * W * C, K = C * 9;
    auto x = rand_bits((size_t)nx, rng);
    strix::DeviceBuffer<uint16_t> xd((size_t)nx, "t_x"), od((size_t)T * H * W * K, "t_out");
    xd.upload(x);
    strix::kernels::im2col_2d_3x3(xd.get(), od.get(), T, H, W, C, nullptr);
    auto got = od.to_host();
    std::vector<uint16_t> ref((size_t)T * H * W * K);
    cpu_im2col_2d_3x3(x, ref, T, H, W, C);
    size_t mism = 0;
    for (size_t i = 0; i < ref.size(); ++i) mism += (got[i] != ref[i]);
    report("im2col_2d_3x3", (size_t)T * H * W * K, mism);
}

void test_nearest2x(int64_t T, int64_t H, int64_t W, int64_t C, std::mt19937 &rng) {
    const int64_t nx = T * H * W * C;
    auto x = rand_bits((size_t)nx, rng);
    strix::DeviceBuffer<uint16_t> xd((size_t)nx, "t_x"), od((size_t)T * 2 * H * 2 * W * C, "t_out");
    xd.upload(x);
    strix::kernels::nearest2x(xd.get(), od.get(), T, H, W, C, nullptr);
    auto got = od.to_host();
    std::vector<uint16_t> ref((size_t)T * 2 * H * 2 * W * C);
    cpu_nearest2x(x, ref, T, H, W, C);
    size_t mism = 0;
    for (size_t i = 0; i < ref.size(); ++i) mism += (got[i] != ref[i]);
    report("nearest2x", (size_t)T * 2 * H * 2 * W * C, mism);
}

void test_temporal_interleave(int64_t T, int64_t H, int64_t W, int64_t C, std::mt19937 &rng) {
    const int64_t nx = T * H * W * 2 * C;
    auto x = rand_bits((size_t)nx, rng);
    strix::DeviceBuffer<uint16_t> xd((size_t)nx, "t_x"), od((size_t)2 * T * H * W * C, "t_out");
    xd.upload(x);
    strix::kernels::temporal_interleave(xd.get(), od.get(), T, H, W, C, nullptr);
    auto got = od.to_host();
    std::vector<uint16_t> ref((size_t)2 * T * H * W * C);
    cpu_temporal_interleave(x, ref, T, H, W, C);
    size_t mism = 0;
    for (size_t i = 0; i < ref.size(); ++i) mism += (got[i] != ref[i]);
    report("temporal_interleave", (size_t)2 * T * H * W * C, mism);
}

void test_dup_up3d_temporal(int64_t T, int64_t H, int64_t W, int64_t in_c, int64_t out_c, int64_t ft, int64_t fs,
                            bool first_chunk, std::mt19937 &rng) {
    const int64_t nx = T * H * W * in_c;
    const int64_t trim = first_chunk ? ft - 1 : 0;
    const int64_t out_T = T * ft - trim;
    auto x = rand_bits((size_t)nx, rng);
    strix::DeviceBuffer<uint16_t> xd((size_t)nx, "t_x"),
        od((size_t)out_T * H * fs * W * fs * out_c, "t_out");
    xd.upload(x);
    strix::kernels::dup_up3d_temporal(xd.get(), od.get(), T, H, W, in_c, out_c, ft, fs, first_chunk, nullptr);
    auto got = od.to_host();
    std::vector<uint16_t> ref((size_t)out_T * H * fs * W * fs * out_c);
    cpu_dup_up3d_temporal(x, ref, T, H, W, in_c, out_c, ft, fs, first_chunk);
    size_t mism = 0;
    for (size_t i = 0; i < ref.size(); ++i) mism += (got[i] != ref[i]);
    char nm[64];
    std::snprintf(nm, sizeof(nm), "dup_up3d_temporal T%lld fc%d", (long long)T, (int)first_chunk);
    report(nm, (size_t)out_T * H * fs * W * fs * out_c, mism);
}

void cpu_unpatchify(const std::vector<uint16_t> &x, std::vector<uint16_t> &out, int64_t T, int64_t H, int64_t W,
                    int64_t c, int64_t p) {
    const int64_t Ho = H * p, Wo = W * p;
    for (int64_t t = 0; t < T; ++t)
        for (int64_t h = 0; h < H; ++h)
            for (int64_t w = 0; w < W; ++w)
                for (int64_t ci = 0; ci < c; ++ci)
                    for (int64_t p1 = 0; p1 < p; ++p1)
                        for (int64_t p2 = 0; p2 < p; ++p2) {
                            const uint16_t v =
                                x[(t * H + h) * W * c * p * p + w * c * p * p + ci * p * p + p1 * p + p2];
                            out[(t * Ho + h * p + p2) * Wo * c + (w * p + p1) * c + ci] = v;
                        }
}

void test_unpatchify(int64_t T, int64_t H, int64_t W, int64_t c, int64_t p, std::mt19937 &rng) {
    const int64_t nx = T * H * W * c * p * p;
    auto x = rand_bits((size_t)nx, rng);
    strix::DeviceBuffer<uint16_t> xd((size_t)nx, "t_x"), od((size_t)T * H * p * W * p * c, "t_out");
    xd.upload(x);
    strix::kernels::unpatchify(xd.get(), od.get(), T, H, W, c, p, nullptr);
    auto got = od.to_host();
    std::vector<uint16_t> ref((size_t)T * H * p * W * p * c);
    cpu_unpatchify(x, ref, T, H, W, c, p);
    size_t mism = 0;
    for (size_t i = 0; i < ref.size(); ++i) mism += (got[i] != ref[i]);
    char nm[64];
    std::snprintf(nm, sizeof(nm), "unpatchify T%lld p%lld", (long long)T, (long long)p);
    report(nm, (size_t)T * H * p * W * p * c, mism);
}

}  // namespace

int main() {
    std::mt19937 rng(12345);
    std::printf("test_wan_vae_kernels: CPU-vs-GPU bit-exact checks\n");
    // (3,3,3) causal convs: first chunk (no cache) and cached chunk.
    test_im2col_causal("im2col_causal_3x3x3_nocache", 2, 3, 3, 5, 3, 3, 3, 1, 1, 0, rng);
    test_im2col_causal("im2col_causal_3x3x3_cache2", 2, 3, 3, 5, 3, 3, 3, 1, 1, 2, rng);
    test_im2col_causal("im2col_causal_3x3x3_cache2_T1", 1, 4, 4, 6, 3, 3, 3, 1, 1, 2, rng);
    // (3,1,1) causal time_conv.
    test_im2col_causal("im2col_causal_3x1x1_nocache", 3, 2, 2, 4, 3, 1, 1, 0, 0, 0, rng);
    test_im2col_causal("im2col_causal_3x1x1_cache2", 3, 2, 2, 4, 3, 1, 1, 0, 0, 2, rng);
    test_im2col_2d_3x3(2, 3, 3, 4, rng);
    test_nearest2x(2, 3, 3, 4, rng);
    test_temporal_interleave(2, 3, 3, 4, rng);
    // DupUp3D: up0/up1-like (ft=2,fs=2,in==out) first+not, and up2-like (ft=1,fs=2,in=2*out).
    test_dup_up3d_temporal(1, 3, 3, 8, 8, 2, 2, true, rng);
    test_dup_up3d_temporal(2, 3, 3, 8, 8, 2, 2, false, rng);
    test_dup_up3d_temporal(2, 2, 2, 8, 4, 1, 2, false, rng);
    test_unpatchify(1, 3, 3, 3, 2, rng);
    test_unpatchify(2, 2, 4, 3, 2, rng);
    std::printf("== %d passed, %d failed ==\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
