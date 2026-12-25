// test_ltx2_voc_kernels: CPU-vs-GPU check of the LTX-2.5 vocoder kernels (kernels/ltx2_voc.hip).
// im2col_1d is a pure rearrangement -> bit-exact gate. snakebeta uses expf/sinf, so it is compared
// with a small absolute tolerance (the GPU's transcendental rounding vs the CPU reference).

#include "kernels/ltx2_voc.hpp"
#include "kernels/vision.hpp"
#include "runtime/device_buffer.hpp"

#include <common/bf16.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <utility>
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

// bf16 bits of uniform floats in [lo, hi] (keeps arithmetic tests in a sane magnitude range).
std::vector<uint16_t> rand_bf16(size_t n, std::mt19937 &rng, float lo, float hi) {
    std::vector<uint16_t> v(n);
    std::uniform_real_distribution<float> d(lo, hi);
    for (auto &x : v) x = strix::f32_to_bf16_bits(d(rng));
    return v;
}

// ---- CPU references ----

void cpu_im2col_1d(const std::vector<uint16_t> &x, std::vector<uint16_t> &out, int64_t L, int64_t C, int64_t k,
                   int64_t d, int64_t p, int64_t ld) {
    const int64_t K = C * k;
    for (int64_t l = 0; l < L; ++l)
        for (int64_t kk = 0; kk < K; ++kk) {
            const int64_t c = kk / k, tap = kk % k;
            const int64_t j = l + tap * d - p;
            uint16_t v = 0;
            if (j >= 0 && j < L) v = x[j * C + c];
            out[l * ld + kk] = v;
        }
}

// Conv1d cross-correlation, padding="same" (p=(k-1)*d/2), weight [Cout, Cin, k] reshaped [Cout, Cin*k].
void cpu_conv1d(const std::vector<uint16_t> &x, const std::vector<uint16_t> &w, const std::vector<uint16_t> &bias,
                std::vector<uint16_t> &y, int64_t L, int64_t Cin, int64_t Cout, int64_t k, int64_t d) {
    const int64_t p = (k - 1) * d / 2;
    for (int64_t l = 0; l < L; ++l)
        for (int64_t co = 0; co < Cout; ++co) {
            float acc = strix::bf16_bits_to_f32(bias[co]);
            for (int64_t ci = 0; ci < Cin; ++ci)
                for (int64_t tap = 0; tap < k; ++tap) {
                    const int64_t j = l + tap * d - p;
                    if (j >= 0 && j < L)
                        acc += strix::bf16_bits_to_f32(x[j * Cin + ci]) *
                               strix::bf16_bits_to_f32(w[co * Cin * k + ci * k + tap]);
                }
            y[l * Cout + co] = strix::f32_to_bf16_bits(acc);
        }
}

void cpu_snakebeta(const std::vector<uint16_t> &x, const std::vector<uint16_t> &alpha,
                   const std::vector<uint16_t> &beta, std::vector<uint16_t> &out, int64_t n, int64_t C, float eps) {
    // Mirror the kernel's BF16-rounding semantics (diffusers SnakeBeta rounds each intermediate).
    const auto rbf = [](float v) { return strix::bf16_bits_to_f32(strix::f32_to_bf16_bits(v)); };
    for (int64_t i = 0; i < n; ++i) {
        const int64_t c = i % C;
        const float xv = strix::bf16_bits_to_f32(x[i]);
        const float a = rbf(expf(strix::bf16_bits_to_f32(alpha[c])));
        const float b = rbf(expf(strix::bf16_bits_to_f32(beta[c])));
        const float xa = rbf(xv * a);
        const float s = rbf(sinf(xa));
        const float s2 = rbf(s * s);
        const float inv = rbf(1.0f / (b + eps));
        out[i] = strix::f32_to_bf16_bits(xv + rbf(inv * s2));
    }
}

void cpu_zero_stuff(const std::vector<uint16_t> &x, std::vector<uint16_t> &z, int64_t L, int64_t C, int64_t s) {
    for (int64_t m = 0; m < L * s; ++m)
        for (int64_t c = 0; c < C; ++c) z[m * C + c] = (m % s == 0) ? x[(m / s) * C + c] : (uint16_t)0;
}

// ConvTranspose1d scatter reference: y [L_out, Cout], L_out = (L-1)*s - 2p + k.
// y[j,co] = bias[co] + sum_{ci,t: i*s+t-p==j} x[i,ci]*w[ci,co,t].
void cpu_conv_transpose(const std::vector<uint16_t> &x, const std::vector<uint16_t> &w,
                        const std::vector<uint16_t> &bias, std::vector<uint16_t> &y, int64_t L, int64_t Cin,
                        int64_t Cout, int64_t k, int64_t s, int64_t p) {
    const int64_t L_out = (L - 1) * s - 2 * p + k;
    for (int64_t j = 0; j < L_out; ++j)
        for (int64_t co = 0; co < Cout; ++co) {
            float acc = strix::bf16_bits_to_f32(bias[co]);
            for (int64_t ci = 0; ci < Cin; ++ci)
                for (int64_t t = 0; t < k; ++t) {
                    const int64_t num = j - t + p;  // i*s == num
                    if (num % s != 0) continue;
                    const int64_t i = num / s;
                    if (i < 0 || i >= L) continue;
                    acc += strix::bf16_bits_to_f32(x[i * Cin + ci]) *
                           strix::bf16_bits_to_f32(w[ci * Cout * k + co * k + t]);
                }
            y[j * Cout + co] = strix::f32_to_bf16_bits(acc);
        }
}

void cpu_antialias_up(const std::vector<uint16_t> &x, std::vector<uint16_t> &out, const std::vector<uint16_t> &f,
                      int64_t k, int64_t L, int64_t C, int64_t r, int64_t pad_in, int64_t pad_left, float scale) {
    for (int64_t j = 0; j < L * r; ++j)
        for (int64_t c = 0; c < C; ++c) {
            float acc = 0.f;
            const int64_t jj = j + pad_left;
            for (int64_t t = jj % r; t < k; t += r) {
                const int64_t num = jj - t;
                if (num < 0) break;
                const int64_t i = num / r;
                if (i >= L + 2 * pad_in) break;
                const int64_t xi = i - pad_in;
                const int64_t xc = (xi < 0) ? 0 : (xi >= L ? L - 1 : xi);
                acc += strix::bf16_bits_to_f32(x[xc * C + c]) * strix::bf16_bits_to_f32(f[t]);
            }
            out[j * C + c] = strix::f32_to_bf16_bits(scale * acc);
        }
}

void cpu_antialias_down(const std::vector<uint16_t> &x, std::vector<uint16_t> &out, const std::vector<uint16_t> &f,
                        int64_t k, int64_t L, int64_t C, int64_t r, int64_t pad_left, int64_t pad_right) {
    const int64_t L_out = (L + pad_left + pad_right - k) / r + 1;
    for (int64_t j = 0; j < L_out; ++j)
        for (int64_t c = 0; c < C; ++c) {
            float acc = 0.f;
            for (int64_t t = 0; t < k; ++t) {
                const int64_t m = j * r + t, xs = m - pad_left;
                const int64_t xc = (xs < 0) ? 0 : (xs >= L ? L - 1 : xs);
                acc += strix::bf16_bits_to_f32(x[xc * C + c]) * strix::bf16_bits_to_f32(f[t]);
            }
            out[j * C + c] = strix::f32_to_bf16_bits(acc);
        }
}

void cpu_stft_im2col(const std::vector<uint16_t> &x, std::vector<uint16_t> &col, int64_t N, int64_t frames, int64_t k,
                     int64_t hop, int64_t left_pad, int64_t ld) {
    for (int64_t f = 0; f < frames; ++f)
        for (int64_t t = 0; t < k; ++t) {
            const int64_t src = f * hop + t - left_pad;
            col[f * ld + t] = (src >= 0 && src < N) ? x[src] : (uint16_t)0;
        }
}

void cpu_stft_mel_log(const std::vector<uint16_t> &spec, const std::vector<uint16_t> &mel_basis,
                      std::vector<uint16_t> &log_mel, int64_t frames, int64_t n_freqs, int64_t mel_bins) {
    const int64_t spec_w = 2 * n_freqs;
    for (int64_t f = 0; f < frames; ++f)
        for (int64_t m = 0; m < mel_bins; ++m) {
            float acc = 0.f;
            for (int64_t fr = 0; fr < n_freqs; ++fr) {
                const float re = strix::bf16_bits_to_f32(spec[f * spec_w + fr]);
                const float im = strix::bf16_bits_to_f32(spec[f * spec_w + n_freqs + fr]);
                const float mag = sqrtf(re * re + im * im);
                acc += strix::bf16_bits_to_f32(mel_basis[m * n_freqs + fr]) * mag;
            }
            log_mel[f * mel_bins + m] = strix::f32_to_bf16_bits(logf(fmaxf(acc, 1e-5f)));
        }
}

// Tolerance compare of two bf16 buffers (returns mismatches where |a-b| > tol, and the worst diff).
std::pair<size_t, double> cmp_tol(const std::vector<uint16_t> &a, const std::vector<uint16_t> &b, float tol) {
    size_t mism = 0;
    double worst = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        const double e = std::fabs((double)strix::bf16_bits_to_f32(a[i]) - (double)strix::bf16_bits_to_f32(b[i]));
        worst = std::max(worst, e);
        if (e > tol) ++mism;
    }
    return {mism, worst};
}

}  // namespace

int main() {
    std::printf("test_ltx2_voc_kernels: CPU-vs-GPU checks\n");
    std::mt19937 rng(12345);

    // ---- im2col_1d (bit-exact) ----
    {
        const int64_t L = 17, C = 8, k = 3, d = 5, p = (k - 1) * d / 2;  // p = 5
        const int64_t K = C * k, ld = K;
        auto x = rand_bits((size_t)(L * C), rng);
        std::vector<uint16_t> gpu((size_t)(L * ld), 0), cpu((size_t)(L * ld), 0);
        void *d_x, *d_out;
        hipMalloc(&d_x, x.size() * 2);
        hipMalloc(&d_out, gpu.size() * 2);
        hipMemcpy(d_x, x.data(), x.size() * 2, hipMemcpyHostToDevice);
        strix::kernels::im2col_1d(d_x, d_out, L, C, k, d, p, ld, 0);
        hipMemcpy(gpu.data(), d_out, gpu.size() * 2, hipMemcpyDeviceToHost);
        hipFree(d_x);
        hipFree(d_out);
        cpu_im2col_1d(x, cpu, L, C, k, d, p, ld);
        size_t mism = 0;
        for (size_t i = 0; i < gpu.size(); ++i) mism += gpu[i] != cpu[i];
        report("im2col_1d k3 d5", (size_t)(L * ld), mism);
    }

    // ---- snakebeta (tolerance) ----
    {
        const int64_t n = 4096, C = 64;
        auto x = rand_bits((size_t)n, rng);
        auto alpha = rand_bits((size_t)C, rng);
        auto beta = rand_bits((size_t)C, rng);
        std::vector<uint16_t> gpu((size_t)n), cpu((size_t)n);
        void *d_x, *d_a, *d_b, *d_out;
        hipMalloc(&d_x, x.size() * 2);
        hipMalloc(&d_a, alpha.size() * 2);
        hipMalloc(&d_b, beta.size() * 2);
        hipMalloc(&d_out, gpu.size() * 2);
        hipMemcpy(d_x, x.data(), x.size() * 2, hipMemcpyHostToDevice);
        hipMemcpy(d_a, alpha.data(), alpha.size() * 2, hipMemcpyHostToDevice);
        hipMemcpy(d_b, beta.data(), beta.size() * 2, hipMemcpyHostToDevice);
        strix::kernels::snakebeta(d_x, d_a, d_b, d_out, n, C, 1e-9f, 0);
        hipMemcpy(gpu.data(), d_out, gpu.size() * 2, hipMemcpyDeviceToHost);
        hipFree(d_x);
        hipFree(d_a);
        hipFree(d_b);
        hipFree(d_out);
        cpu_snakebeta(x, alpha, beta, cpu, n, C, 1e-9f);
        size_t mism = 0;
        double worst = 0;
        for (size_t i = 0; i < gpu.size(); ++i) {
            const float g = strix::bf16_bits_to_f32(gpu[i]), c = strix::bf16_bits_to_f32(cpu[i]);
            const float e = std::fabs(g - c);
            worst = std::max(worst, (double)e);
            if (e > 1e-2f) ++mism;  // bf16 rounding + transcendental tolerance
        }
        report("snakebeta (tol 1e-2)", (size_t)n, mism);
        std::printf("        worst abs diff %.3e\n", worst);
    }

    // ---- zero_stuff_1d (bit-exact) + the ConvTranspose1d recipe vs a CPU scatter reference ----
    {
        const int64_t L = 5, Cin = 4, Cout = 6, k = 4, s = 2, p = (k - s) / 2;  // p=1; k-s even -> L_out = L*s
        const int64_t L_out = (L - 1) * s - 2 * p + k;  // = 10 = L*s
        auto x = rand_bits((size_t)(L * Cin), rng);
        auto w = rand_bf16((size_t)(Cin * Cout * k), rng, -1.f, 1.f);  // [Cin, Cout, k]
        auto bias = rand_bf16((size_t)Cout, rng, -1.f, 1.f);
        const int64_t pad_c = k - 1 - p;  // = 2
        std::vector<uint16_t> z((size_t)(L * s * Cin), 0), col((size_t)(L * s * Cin * k), 0);
        void *d_x, *d_z, *d_col;
        hipMalloc(&d_x, x.size() * 2);
        hipMalloc(&d_z, z.size() * 2);
        hipMalloc(&d_col, col.size() * 2);
        hipMemcpy(d_x, x.data(), x.size() * 2, hipMemcpyHostToDevice);
        strix::kernels::zero_stuff_1d(d_x, d_z, L, Cin, s, 0);
        strix::kernels::im2col_1d(d_z, d_col, L * s, Cin, k, 1, pad_c, Cin * k, 0);
        hipMemcpy(z.data(), d_z, z.size() * 2, hipMemcpyDeviceToHost);
        hipMemcpy(col.data(), d_col, col.size() * 2, hipMemcpyDeviceToHost);
        hipFree(d_x);
        hipFree(d_z);
        hipFree(d_col);
        std::vector<uint16_t> z_cpu((size_t)(L * s * Cin), 0);
        cpu_zero_stuff(x, z_cpu, L, Cin, s);
        size_t mism_z = 0;
        for (size_t i = 0; i < z.size(); ++i) mism_z += z[i] != z_cpu[i];
        report("zero_stuff_1d", z.size(), mism_z);
        // recipe: y[j,co] = bias + sum_{ci,tap} col[j, ci*k+tap] * w[ci,co,k-1-tap]
        std::vector<uint16_t> y_recipe((size_t)(L_out * Cout), 0);
        for (int64_t j = 0; j < L_out; ++j)
            for (int64_t co = 0; co < Cout; ++co) {
                float acc = strix::bf16_bits_to_f32(bias[co]);
                for (int64_t ci = 0; ci < Cin; ++ci)
                    for (int64_t tap = 0; tap < k; ++tap) {
                        const float wv = strix::bf16_bits_to_f32(w[ci * Cout * k + co * k + (k - 1 - tap)]);
                        acc += strix::bf16_bits_to_f32(col[j * Cin * k + ci * k + tap]) * wv;
                    }
                y_recipe[j * Cout + co] = strix::f32_to_bf16_bits(acc);
            }
        std::vector<uint16_t> y_ref((size_t)(L_out * Cout), 0);
        cpu_conv_transpose(x, w, bias, y_ref, L, Cin, Cout, k, s, p);
        const auto rz = cmp_tol(y_recipe, y_ref, 0.03f);
        report("conv_transpose recipe", y_recipe.size(), rz.first);
        std::printf("        worst abs diff %.3e\n", rz.second);
    }

    // ---- conv1d with ld padding (K%16 != 0): im2col + zero-padded weight + vision_linear_bias vs CPU.
    // Exercises the 24-channel resnet/conv_out path (K=72 -> ld=80) where the col pad columns are
    // uninitialized and must be neutralized by the zero-padded weight.
    {
        const int64_t L = 64, Cin = 24, Cout = 24, k = 3, d = 1;  // K=72, ld=80
        const int64_t K = Cin * k;
        const int64_t ld = ((K + 15) / 16) * 16;
        auto x = rand_bf16((size_t)(L * Cin), rng, -1.f, 1.f);
        auto w = rand_bf16((size_t)(Cout * Cin * k), rng, -0.5f, 0.5f);  // [Cout, Cin, k]
        auto bias = rand_bf16((size_t)Cout, rng, -0.5f, 0.5f);
        std::vector<uint16_t> y_ref((size_t)(L * Cout));
        cpu_conv1d(x, w, bias, y_ref, L, Cin, Cout, k, d);
        std::vector<uint16_t> wp((size_t)(Cout * ld), 0);  // zero-pad [Cout, K] -> [Cout, ld]
        for (int64_t co = 0; co < Cout; ++co)
            for (int64_t kk = 0; kk < K; ++kk) wp[(size_t)(co * ld + kk)] = w[(size_t)(co * K + kk)];
        std::vector<uint16_t> y_gpu((size_t)(L * Cout));
        void *d_x, *d_col, *d_w, *d_b, *d_y;
        hipMalloc(&d_x, x.size() * 2);
        hipMalloc(&d_col, (size_t)L * ld * 2);
        hipMalloc(&d_w, wp.size() * 2);
        hipMalloc(&d_b, bias.size() * 2);
        hipMalloc(&d_y, y_gpu.size() * 2);
        hipMemcpy(d_x, x.data(), x.size() * 2, hipMemcpyHostToDevice);
        hipMemcpy(d_w, wp.data(), wp.size() * 2, hipMemcpyHostToDevice);
        hipMemcpy(d_b, bias.data(), bias.size() * 2, hipMemcpyHostToDevice);
        // Fill the col pad columns with finite garbage (simulating reused arena memory) to prove the
        // zero-padded weight neutralizes them (finite * 0 == 0).
        auto garbage = rand_bf16((size_t)L * ld, rng, -4.f, 4.f);
        hipMemcpy(d_col, garbage.data(), garbage.size() * 2, hipMemcpyHostToDevice);
        strix::kernels::im2col_1d(d_x, d_col, L, Cin, k, d, (k - 1) * d / 2, ld, 0);
        strix::kernels::vision_linear_bias(d_col, (const uint16_t *)d_w, d_b, d_y, L, Cout, ld,
                                           strix::kernels::Act::BF16, 0);
        hipMemcpy(y_gpu.data(), d_y, y_gpu.size() * 2, hipMemcpyDeviceToHost);
        hipFree(d_x);
        hipFree(d_col);
        hipFree(d_w);
        hipFree(d_b);
        hipFree(d_y);
        const auto rz = cmp_tol(y_gpu, y_ref, 0.03f);
        report("conv1d ld-pad K72 (finite pad cols)", y_gpu.size(), rz.first);
        std::printf("        worst abs diff %.3e\n", rz.second);
    }

    // ---- antialias_up (tolerance) ----
    {
        const int64_t L = 33, C = 8, r = 2, k = 12, pad_in = 5, pad_left = 15;
        auto x = rand_bf16((size_t)(L * C), rng, -1.f, 1.f);
        auto f = rand_bf16((size_t)k, rng, -0.5f, 0.5f);
        std::vector<uint16_t> gpu((size_t)(L * r * C)), cpu((size_t)(L * r * C));
        void *d_x, *d_f, *d_out;
        hipMalloc(&d_x, x.size() * 2);
        hipMalloc(&d_f, f.size() * 2);
        hipMalloc(&d_out, gpu.size() * 2);
        hipMemcpy(d_x, x.data(), x.size() * 2, hipMemcpyHostToDevice);
        hipMemcpy(d_f, f.data(), f.size() * 2, hipMemcpyHostToDevice);
        strix::kernels::antialias_up(d_x, d_out, L, C, d_f, k, r, pad_in, pad_left, 2.0f, 0);
        hipMemcpy(gpu.data(), d_out, gpu.size() * 2, hipMemcpyDeviceToHost);
        hipFree(d_x);
        hipFree(d_f);
        hipFree(d_out);
        cpu_antialias_up(x, cpu, f, k, L, C, r, pad_in, pad_left, 2.0f);
        const auto rz = cmp_tol(gpu, cpu, 0.03f);
        report("antialias_up r2 k12", gpu.size(), rz.first);
        std::printf("        worst abs diff %.3e\n", rz.second);
    }

    // ---- antialias_down (tolerance) ----
    {
        const int64_t L = 64, C = 8, r = 2, k = 12, pad_left = 5, pad_right = 6;
        auto x = rand_bf16((size_t)(L * C), rng, -1.f, 1.f);
        auto f = rand_bf16((size_t)k, rng, -0.5f, 0.5f);
        const int64_t L_out = (L + pad_left + pad_right - k) / r + 1;  // = L/2
        std::vector<uint16_t> gpu((size_t)(L_out * C)), cpu((size_t)(L_out * C));
        void *d_x, *d_f, *d_out;
        hipMalloc(&d_x, x.size() * 2);
        hipMalloc(&d_f, f.size() * 2);
        hipMalloc(&d_out, gpu.size() * 2);
        hipMemcpy(d_x, x.data(), x.size() * 2, hipMemcpyHostToDevice);
        hipMemcpy(d_f, f.data(), f.size() * 2, hipMemcpyHostToDevice);
        strix::kernels::antialias_down(d_x, d_out, L, C, d_f, k, r, pad_left, pad_right, 0);
        hipMemcpy(gpu.data(), d_out, gpu.size() * 2, hipMemcpyDeviceToHost);
        hipFree(d_x);
        hipFree(d_f);
        hipFree(d_out);
        cpu_antialias_down(x, cpu, f, k, L, C, r, pad_left, pad_right);
        const auto rz = cmp_tol(gpu, cpu, 0.03f);
        report("antialias_down r2 k12", gpu.size(), rz.first);
        std::printf("        worst abs diff %.3e\n", rz.second);
    }

    // ---- stft_im2col (bit-exact) ----
    {
        const int64_t N = 1000, frames = 12, k = 512, hop = 80, left_pad = 432, ld = k;
        auto x = rand_bits((size_t)N, rng);
        std::vector<uint16_t> gpu((size_t)(frames * ld), 0), cpu((size_t)(frames * ld), 0);
        void *d_x, *d_out;
        hipMalloc(&d_x, x.size() * 2);
        hipMalloc(&d_out, gpu.size() * 2);
        hipMemcpy(d_x, x.data(), x.size() * 2, hipMemcpyHostToDevice);
        strix::kernels::stft_im2col(d_x, d_out, N, frames, k, hop, left_pad, ld, 1, 0, 0);
        hipMemcpy(gpu.data(), d_out, gpu.size() * 2, hipMemcpyDeviceToHost);
        hipFree(d_x);
        hipFree(d_out);
        cpu_stft_im2col(x, cpu, N, frames, k, hop, left_pad, ld);
        size_t mism = 0;
        for (size_t i = 0; i < gpu.size(); ++i) mism += gpu[i] != cpu[i];
        report("stft_im2col", gpu.size(), mism);
    }

    // ---- stft_mel_log (tolerance) ----
    {
        const int64_t frames = 16, n_freqs = 257, mel_bins = 64;
        const int64_t spec_w = 2 * n_freqs;
        auto spec = rand_bf16((size_t)(frames * spec_w), rng, -1.f, 1.f);
        auto mel_basis = rand_bf16((size_t)(mel_bins * n_freqs), rng, -0.5f, 0.5f);
        std::vector<uint16_t> gpu((size_t)(frames * mel_bins)), cpu((size_t)(frames * mel_bins));
        void *d_s, *d_m, *d_out;
        hipMalloc(&d_s, spec.size() * 2);
        hipMalloc(&d_m, mel_basis.size() * 2);
        hipMalloc(&d_out, gpu.size() * 2);
        hipMemcpy(d_s, spec.data(), spec.size() * 2, hipMemcpyHostToDevice);
        hipMemcpy(d_m, mel_basis.data(), mel_basis.size() * 2, hipMemcpyHostToDevice);
        strix::kernels::stft_mel_log(d_s, d_m, d_out, frames, n_freqs, mel_bins, 0);
        hipMemcpy(gpu.data(), d_out, gpu.size() * 2, hipMemcpyDeviceToHost);
        hipFree(d_s);
        hipFree(d_m);
        hipFree(d_out);
        cpu_stft_mel_log(spec, mel_basis, cpu, frames, n_freqs, mel_bins);
        const auto rz = cmp_tol(gpu, cpu, 0.15f);
        report("stft_mel_log", gpu.size(), rz.first);
        std::printf("        worst abs diff %.3e\n", rz.second);
    }

    std::printf("test_ltx2_voc_kernels: %d pass, %d fail\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
