// GPU unit tests & gfx1151 micro-benchmarks for HT3 MoE kernels (kernels/moe_ht3.{hpp,hip})
// and optional live timing of libht_trellis_hip.so bits=3 encoding throughput.

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "formats/faf.hpp"
#include "kernels/ht3_device.hpp"
#include "kernels/linear_ht4.hpp"
#include "kernels/linear_q4.hpp"
#include "kernels/moe_grouped.hpp"
#include "kernels/moe_ht3.hpp"
#include "runtime/device_buffer.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace faf;
using namespace faf::kernels;

namespace {

void fwht128_cpu(float *v) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += len * 2) {
            for (int j = 0; j < len; ++j) {
                float a = v[i + j];
                float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const float inv = 1.0f / std::sqrt(128.0f);
    for (int i = 0; i < 128; ++i) v[i] *= inv;
}

float f16_bits_to_f32_cpu(uint16_t bits) {
    _Float16 h;
    std::memcpy(&h, &bits, 2);
    return static_cast<float>(h);
}

uint16_t f32_to_bf16_cpu(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32_cpu(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

float clamped_relu2_cpu(float x, float cs) {
    if (x <= 0.0f) return 0.0f;
    float c = cs * std::tanh(x / cs);
    float r = std::max(0.0f, c);
    return r * r;
}

// Reconstruct effective dense weight matrix W_eff [N, K] = diag(sv) * H_128 * W_rot * H_128 * diag(su).
std::vector<float> dequant_ht3_expert_cpu(const uint32_t *q_u32, const float *su, const float *sv, int64_t N,
                                          int64_t K) {
    std::vector<float> w_rot(static_cast<size_t>(N * K), 0.0f);
    const int64_t n_tiles = N / 16, k_tiles = K / 16;
    for (int64_t nt = 0; nt < n_tiles; ++nt) {
        for (int64_t kt = 0; kt < k_tiles; ++kt) {
            const uint32_t *words = q_u32 + (nt * k_tiles + kt) * 24;
            for (int r = 0; r < 16; ++r) {
                for (int c = 0; c < 16; ++c) {
                    const uint16_t st = ht3_tile_state16_host(words, r, c);
                    const uint16_t f16 = ht4_codebook_f16_bits_host(st);
                    w_rot[(nt * 16 + r) * K + (kt * 16 + c)] = f16_bits_to_f32_cpu(f16);
                }
            }
        }
    }
    // Unrotate columns (H_128 * diag(su)) and rows (diag(sv) * H_128)
    for (int64_t r = 0; r < N; ++r) {
        for (int64_t k0 = 0; k0 < K; k0 += 128) fwht128_cpu(&w_rot[r * K + k0]);
        for (int64_t k = 0; k < K; ++k) w_rot[r * K + k] *= su[k];
    }
    std::vector<float> col(128);
    for (int64_t k = 0; k < K; ++k) {
        for (int64_t n0 = 0; n0 < N; n0 += 128) {
            for (int i = 0; i < 128; ++i) col[i] = w_rot[(n0 + i) * K + k];
            fwht128_cpu(col.data());
            for (int i = 0; i < 128; ++i) w_rot[(n0 + i) * K + k] = col[i] * sv[n0 + i];
        }
    }
    return w_rot;
}

void fill_random_ht3(std::mt19937 &rng, int64_t E, int64_t N, int64_t K, bool shared_su, std::vector<uint8_t> &q,
                     std::vector<float> &su, std::vector<float> &sv) {
    std::uniform_int_distribution<int> u3(0, 7);
    std::uniform_int_distribution<int> u_sign(0, 1);
    std::uniform_real_distribution<float> u_rms(0.02f, 0.08f);

    q.resize(static_cast<size_t>((E * N / 8) * K * 3));
    su.resize(static_cast<size_t>(E * K));
    sv.resize(static_cast<size_t>(E * N));

    auto *q_u32 = reinterpret_cast<uint32_t *>(q.data());
    const int64_t total_tiles = E * (N / 16) * (K / 16);
    uint8_t codes[256];
    for (int64_t t = 0; t < total_tiles; ++t) {
        for (int i = 0; i < 256; ++i) codes[i] = static_cast<uint8_t>(u3(rng));
        pack_ht3_tile_u32(codes, q_u32 + t * 24);
    }
    for (int64_t k = 0; k < K; ++k) su[k] = u_sign(rng) ? 1.0f : -1.0f;
    for (int64_t e = 1; e < E; ++e) {
        for (int64_t k = 0; k < K; ++k) {
            su[e * K + k] = shared_su ? su[k] : (u_sign(rng) ? 1.0f : -1.0f);
        }
    }
    for (int64_t i = 0; i < E * N; ++i) {
        sv[i] = (u_sign(rng) ? 1.0f : -1.0f) * u_rms(rng);
    }
}

void test_faf_v7_roundtrip() {
    FafTensor t;
    t.name = "blk.3.experts.w1";
    t.encoding = FafEncoding::HT3;
    t.shape = {512 * 4096, 768};
    t.group_size = 0;
    t.experts = 512;
    auto comps = faf_components(t);
    FAF_CHECK(comps.size() == 3, "HT3 must have 3 components");
    FAF_CHECK(comps[0].role == FafRole::Q && comps[0].bytes == (512LL * 4096 / 8) * 768 * 3, "bad HT3 Q bytes");
    FAF_CHECK(comps[1].role == FafRole::Su && comps[1].bytes == 512LL * 768 * 4, "bad HT3 Su bytes");
    FAF_CHECK(comps[2].role == FafRole::Sv && comps[2].bytes == 512LL * 4096 * 4, "bad HT3 Sv bytes");
    FAF_CHECK(faf_layout_token(t) == "ht3", "bad layout token");
    std::printf("PASS: test_faf_v7_roundtrip (Q=%llu B, Su=%llu B, Sv=%llu B)\n",
                (unsigned long long)comps[0].bytes, (unsigned long long)comps[1].bytes,
                (unsigned long long)comps[2].bytes);
}

void test_ht3_moe_correctness_and_bit_identity(hipStream_t stream, bool shared_w1_su) {
    std::mt19937 rng(shared_w1_su ? 42 : 99);
    std::uniform_real_distribution<float> u_x(-0.5f, 0.5f);
    std::uniform_real_distribution<float> u_norm(0.7f, 1.3f);

    const int64_t E = 6, K = 256, I = 256, A = 4;
    const float clamp_scale = 16.0f, norm_eps = 1e-6f;

    std::vector<uint8_t> w1_q, w2_q;
    std::vector<float> w1_su, w1_sv, w2_su, w2_sv;
    fill_random_ht3(rng, E, I, K, shared_w1_su, w1_q, w1_su, w1_sv);
    fill_random_ht3(rng, E, K, I, false, w2_q, w2_su, w2_sv);

    std::vector<float> norm_w(K);
    for (auto &v : norm_w) v = u_norm(rng);

    // Precompute CPU dequantized expert matrices
    std::vector<std::vector<float>> W1_cpu(E), W2_cpu(E);
    for (int64_t e = 0; e < E; ++e) {
        W1_cpu[e] = dequant_ht3_expert_cpu(reinterpret_cast<const uint32_t *>(w1_q.data()) + e * (I / 16) * (K / 16) * 24,
                                           &w1_su[e * K], &w1_sv[e * I], I, K);
        W2_cpu[e] = dequant_ht3_expert_cpu(reinterpret_cast<const uint32_t *>(w2_q.data()) + e * (K / 16) * (I / 16) * 24,
                                           &w2_su[e * I], &w2_sv[e * K], K, I);
    }

    DeviceBuffer<uint8_t> d_w1_q(w1_q.size(), "w1_q"), d_w2_q(w2_q.size(), "w2_q");
    DeviceBuffer<float> d_w1_su(w1_su.size(), "w1_su"), d_w1_sv(w1_sv.size(), "w1_sv"),
        d_w2_su(w2_su.size(), "w2_su"), d_w2_sv(w2_sv.size(), "w2_sv");
    DeviceBuffer<float> d_norm_w(K, "norm_w");
    FAF_HIP_CHECK(hipMemcpy(d_w1_q.get(), w1_q.data(), w1_q.size(), hipMemcpyHostToDevice));
    FAF_HIP_CHECK(hipMemcpy(d_w2_q.get(), w2_q.data(), w2_q.size(), hipMemcpyHostToDevice));
    FAF_HIP_CHECK(hipMemcpy(d_w1_su.get(), w1_su.data(), w1_su.size() * 4, hipMemcpyHostToDevice));
    FAF_HIP_CHECK(hipMemcpy(d_w1_sv.get(), w1_sv.data(), w1_sv.size() * 4, hipMemcpyHostToDevice));
    FAF_HIP_CHECK(hipMemcpy(d_w2_su.get(), w2_su.data(), w2_su.size() * 4, hipMemcpyHostToDevice));
    FAF_HIP_CHECK(hipMemcpy(d_w2_sv.get(), w2_sv.data(), w2_sv.size() * 4, hipMemcpyHostToDevice));
    FAF_HIP_CHECK(hipMemcpy(d_norm_w.get(), norm_w.data(), K * 4, hipMemcpyHostToDevice));

    Ht3ExpertsView w1{d_w1_q.get(), d_w1_su.get(), d_w1_sv.get(), E, I, K, !shared_w1_su};
    Ht3ExpertsView w2{d_w2_q.get(), d_w2_su.get(), d_w2_sv.get(), E, K, I, true};

    Ht3MoeScratch sc;
    DeviceBuffer<uint32_t> d_err(4, "err");
    FAF_HIP_CHECK(hipMemset(d_err.get(), 0, 16));

    // Test M = 1, 7 (dedup), 16 (dedup boundary), 33 (grouped fast), 64 (grouped full)
    const int64_t M_max = 64;
    std::vector<float> x_f32(M_max * K), coef(M_max * A);
    std::vector<uint16_t> x_bf16(M_max * K);
    std::vector<int32_t> ids(M_max * A);
    for (int64_t i = 0; i < M_max * K; ++i) {
        x_f32[i] = u_x(rng);
        x_bf16[i] = f32_to_bf16_cpu(x_f32[i]);
    }
    for (int64_t m = 0; m < M_max; ++m) {
        float sum = 0.0f;
        for (int64_t a = 0; a < A; ++a) {
            ids[m * A + a] = static_cast<int32_t>((m + a * 2) % E);
            coef[m * A + a] = 0.1f + 0.1f * static_cast<float>(a + 1);
            sum += coef[m * A + a];
        }
        for (int64_t a = 0; a < A; ++a) coef[m * A + a] /= sum;
    }

    // CPU FP32 reference for all M_max rows (BF16 input rounding)
    std::vector<float> ref_y(M_max * K, 0.0f);
    for (int64_t m = 0; m < M_max; ++m) {
        std::vector<float> xm(K);
        for (int64_t k = 0; k < K; ++k) xm[k] = bf16_to_f32_cpu(x_bf16[m * K + k]);
        std::vector<float> acc(K, 0.0f);
        for (int64_t a = 0; a < A; ++a) {
            const int32_t e = ids[m * A + a];
            const float c = coef[m * A + a];
            std::vector<float> h(I, 0.0f);
            for (int64_t i = 0; i < I; ++i) {
                double s = 0.0;
                for (int64_t k = 0; k < K; ++k) s += static_cast<double>(xm[k]) * W1_cpu[e][i * K + k];
                h[i] = bf16_to_f32_cpu(f32_to_bf16_cpu(clamped_relu2_cpu(bf16_to_f32_cpu(f32_to_bf16_cpu(static_cast<float>(s))), clamp_scale)));
            }
            for (int64_t k = 0; k < K; ++k) {
                double s = 0.0;
                for (int64_t i = 0; i < I; ++i) s += static_cast<double>(h[i]) * W2_cpu[e][k * I + i];
                acc[k] += c * static_cast<float>(s);
            }
        }
        double ss = 0.0;
        for (int64_t k = 0; k < K; ++k) {
            acc[k] = bf16_to_f32_cpu(f32_to_bf16_cpu(acc[k]));
            ss += static_cast<double>(acc[k]) * acc[k];
        }
        float inv = 1.0f / std::sqrt(static_cast<float>(ss / K) + norm_eps);
        for (int64_t k = 0; k < K; ++k) ref_y[m * K + k] = acc[k] * inv * norm_w[k];
    }

    DeviceBuffer<uint16_t> d_x(M_max * K, "x"), d_h(M_max * A * (I + 64), "h"), d_y(M_max * K, "y");
    DeviceBuffer<uint16_t> d_y_packed(M_max * K, "y_packed");
    DeviceBuffer<float> d_coef(M_max * A, "coef"), d_partial(M_max * A * K, "partial");
    DeviceBuffer<int32_t> d_ids(M_max * A, "ids");
    const size_t ws_bytes = std::max(moe_route_workspace_bytes(M_max, A, E), moe_dedup_small_bytes(16, A));
    DeviceBuffer<uint8_t> d_ws(ws_bytes, "ws");

    FAF_HIP_CHECK(hipMemcpy(d_x.get(), x_bf16.data(), M_max * K * 2, hipMemcpyHostToDevice));
    FAF_HIP_CHECK(hipMemcpy(d_ids.get(), ids.data(), M_max * A * 4, hipMemcpyHostToDevice));
    FAF_HIP_CHECK(hipMemcpy(d_coef.get(), coef.data(), M_max * A * 4, hipMemcpyHostToDevice));

    // 1. Run single-row decode for rows 0..15 individually -> golden bit-exact reference for M <= 16
    std::vector<uint16_t> solo_rows(16 * K);
    for (int64_t m = 0; m < 16; ++m) {
        linear_ht3_experts_gather_clamped_relu2(d_x.get() + m * K, w1, d_ids.get() + m * A, 1, A, d_h.get(),
                                                clamp_scale, Act::BF16, sc, d_err.get(), stream, w2.su,
                                                w2.su_per_expert, true);
        linear_ht3_experts_combine(d_h.get(), w2, d_ids.get() + m * A, d_coef.get() + m * A, 1, A, d_y.get(),
                                   Act::BF16, sc, d_partial.get(), d_err.get(), stream, d_norm_w.get(), norm_eps, true);
        FAF_HIP_CHECK(hipStreamSynchronize(stream));
        FAF_HIP_CHECK(hipMemcpy(solo_rows.data() + m * K, d_y.get(), K * 2, hipMemcpyDeviceToHost));
    }

    auto check_vs_ref = [&](const char *tag, const std::vector<uint16_t> &got, int64_t M) {
        double dot = 0, na = 0, nb = 0, max_abs = 0;
        for (int64_t i = 0; i < M * K; ++i) {
            double g = bf16_to_f32_cpu(got[i]);
            double r = ref_y[i];
            dot += g * r;
            na += g * g;
            nb += r * r;
            max_abs = std::max(max_abs, std::abs(g - r));
        }
        double cos = dot / (std::sqrt(na * nb) + 1e-30);
        std::printf("  [%s shared_su=%d M=%lld] cos=%.7f max_abs=%.5f\n", tag, (int)shared_w1_su, (long long)M, cos,
                    max_abs);
        FAF_CHECK(cos > 0.9998, tag, ": low cosine ", cos);
    };
    check_vs_ref("decode_M1", solo_rows, 16);

    // 2. Verify dedup M=2, 4, 7, 16 are 100.000% 0-ULP BIT-IDENTICAL to solo_rows!
    for (int64_t M : {int64_t(2), int64_t(4), int64_t(7), int64_t(16)}) {
        moe_dedup_small(d_ids.get(), M, A, E, d_ws.get(), ws_bytes, d_err.get(), stream);
        linear_ht3_experts_gather_clamped_relu2_dedup(d_x.get(), w1, d_ids.get(), d_ws.get(), ws_bytes, M, A, d_h.get(),
                                                      clamp_scale, Act::BF16, sc, d_err.get(), stream, w2.su,
                                                      w2.su_per_expert, true);
        linear_ht3_experts_combine_dedup(d_h.get(), w2, d_ids.get(), d_coef.get(), d_ws.get(), ws_bytes,
                                         d_partial.get(), M, A, d_y.get(), Act::BF16, sc, d_err.get(), stream,
                                         d_norm_w.get(), norm_eps, true);
        FAF_HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<uint16_t> got(M * K);
        FAF_HIP_CHECK(hipMemcpy(got.data(), d_y.get(), M * K * 2, hipMemcpyDeviceToHost));
        int diffs = 0;
        for (int64_t i = 0; i < M * K; ++i) {
            if (got[i] != solo_rows[i]) ++diffs;
        }
        std::printf("  [dedup_0ulp shared_su=%d M=%lld] bit_diffs=%d / %lld\n", (int)shared_w1_su, (long long)M, diffs,
                    (long long)(M * K));
        FAF_CHECK(diffs == 0, "dedup not 0-ULP bit-identical to M=1 decode: diffs=", diffs);
    }

    // 3. Verify grouped WMMA M=33 (fast path) and M=64 (full 64-row path) + y_packed_f16 + run-identity
    for (int64_t M : {int64_t(33), int64_t(64)}) {
        const int64_t h_ld = I + 64;
        std::vector<uint16_t> run1(M * K), run2(M * K);
        for (int pass = 0; pass < 2; ++pass) {
            moe_group_routes(d_ids.get(), M, A, E, d_ws.get(), ws_bytes, d_err.get(), stream);
            linear_ht3_experts_gather_clamped_relu2_grouped(d_x.get(), w1, d_ws.get(), ws_bytes, M, A, d_h.get(),
                                                            clamp_scale, Act::BF16, sc, stream, h_ld, w2.su,
                                                            w2.su_per_expert, true);
            linear_ht3_experts_combine_grouped(d_h.get(), w2, d_ids.get(), d_coef.get(), d_ws.get(), ws_bytes,
                                               d_partial.get(), M, A, d_y.get(), Act::BF16, sc, stream, d_norm_w.get(),
                                               norm_eps, h_ld, true, d_y_packed.get(), true);
            FAF_HIP_CHECK(hipStreamSynchronize(stream));
            auto &dst = (pass == 0) ? run1 : run2;
            FAF_HIP_CHECK(hipMemcpy(dst.data(), d_y.get(), M * K * 2, hipMemcpyDeviceToHost));
        }
        check_vs_ref("grouped_wmma", run1, M);
        FAF_CHECK(run1 == run2, "grouped WMMA not deterministic across runs at M=", M);
    }

    uint32_t h_err[4] = {};
    FAF_HIP_CHECK(hipMemcpy(h_err, d_err.get(), 16, hipMemcpyDeviceToHost));
    FAF_CHECK(h_err[0] == 0, "unexpected expert error flag");
    std::printf("PASS: test_ht3_moe_correctness_and_bit_identity (shared_w1_su=%d)\n", (int)shared_w1_su);
}

void bench_ht3_mistral5_shapes(hipStream_t stream) {
    // Exact Mistral 5 Nano MoE geometry: E=512, top_k=10, K=768, I=4096
    const int64_t E = 512, K = 768, I = 4096, A = 10;
    const float clamp_scale = 16.0f, norm_eps = 1e-6f;
    const size_t q1_bytes = static_cast<size_t>((E * I / 8) * K * 3);
    const size_t q2_bytes = static_cast<size_t>((E * K / 8) * I * 3);

    DeviceBuffer<uint8_t> d_w1_q(q1_bytes, "bw1_q"), d_w2_q(q2_bytes, "bw2_q");
    DeviceBuffer<float> d_w1_su(K, "bw1_su"), d_w1_sv(E * I, "bw1_sv"), d_w2_su(E * I, "bw2_su"),
        d_w2_sv(E * K, "bw2_sv"), d_norm(K, "bnorm");
    FAF_HIP_CHECK(hipMemset(d_w1_q.get(), 0x5A, q1_bytes));
    FAF_HIP_CHECK(hipMemset(d_w2_q.get(), 0xA5, q2_bytes));
    std::vector<float> ones_k(K, 1.0f), ones_ei(E * I, 0.05f), ones_ek(E * K, 0.05f);
    FAF_HIP_CHECK(hipMemcpy(d_w1_su.get(), ones_k.data(), K * 4, hipMemcpyHostToDevice));
    FAF_HIP_CHECK(hipMemcpy(d_w1_sv.get(), ones_ei.data(), E * I * 4, hipMemcpyHostToDevice));
    FAF_HIP_CHECK(hipMemcpy(d_w2_su.get(), ones_ei.data(), E * I * 4, hipMemcpyHostToDevice));
    FAF_HIP_CHECK(hipMemcpy(d_w2_sv.get(), ones_ek.data(), E * K * 4, hipMemcpyHostToDevice));
    FAF_HIP_CHECK(hipMemcpy(d_norm.get(), ones_k.data(), K * 4, hipMemcpyHostToDevice));

    Ht3ExpertsView w1{d_w1_q.get(), d_w1_su.get(), d_w1_sv.get(), E, I, K, false};
    Ht3ExpertsView w2{d_w2_q.get(), d_w2_su.get(), d_w2_sv.get(), E, K, I, true};

    const int64_t M_max = 512;
    const int64_t h_ld = I + 64;
    DeviceBuffer<uint16_t> d_x(M_max * K, "bx"), d_h(M_max * A * h_ld, "bh"), d_y(M_max * K, "by");
    DeviceBuffer<float> d_coef(M_max * A, "bcoef"), d_partial(M_max * A * K, "bpartial");
    DeviceBuffer<int32_t> d_ids(M_max * A, "bids");
    DeviceBuffer<uint32_t> d_err(4, "berr");
    const size_t ws_bytes = std::max(moe_route_workspace_bytes(M_max, A, E), moe_dedup_small_bytes(32, A));
    DeviceBuffer<uint8_t> d_ws(ws_bytes, "bws");
    FAF_HIP_CHECK(hipMemset(d_x.get(), 0x3C, M_max * K * 2));
    FAF_HIP_CHECK(hipMemset(d_err.get(), 0, 16));

    // Worst-case disjoint routing for M=1..64, balanced across 512 experts for M=512
    std::vector<int32_t> ids(M_max * A);
    std::vector<float> coef(M_max * A, 0.1f);
    for (int64_t s = 0; s < M_max * A; ++s) ids[s] = static_cast<int32_t>(s % E);
    FAF_HIP_CHECK(hipMemcpy(d_ids.get(), ids.data(), ids.size() * 4, hipMemcpyHostToDevice));
    FAF_HIP_CHECK(hipMemcpy(d_coef.get(), coef.data(), coef.size() * 4, hipMemcpyHostToDevice));

    Ht3MoeScratch sc;
    hipEvent_t e0, e1;
    FAF_HIP_CHECK(hipEventCreate(&e0));
    FAF_HIP_CHECK(hipEventCreate(&e1));

    std::printf("\n=== Mistral 5 HT3 MoE Micro-Bench (E=512, top_k=10, K=768, I=4096) ===\n");
    hipEvent_t e2;
    FAF_HIP_CHECK(hipEventCreate(&e2));
    auto time_path = [&](int64_t M, bool use_grouped, bool use_dedup) {
        auto run_w1 = [&]() {
            if (use_grouped) {
                moe_group_routes(d_ids.get(), M, A, E, d_ws.get(), ws_bytes, d_err.get(), stream);
                linear_ht3_experts_gather_clamped_relu2_grouped(d_x.get(), w1, d_ws.get(), ws_bytes, M, A, d_h.get(),
                                                                clamp_scale, Act::BF16, sc, stream, h_ld, w2.su,
                                                                w2.su_per_expert, true);
            } else if (use_dedup) {
                moe_dedup_small(d_ids.get(), M, A, E, d_ws.get(), ws_bytes, d_err.get(), stream);
                linear_ht3_experts_gather_clamped_relu2_dedup(d_x.get(), w1, d_ids.get(), d_ws.get(), ws_bytes, M, A,
                                                              d_h.get(), clamp_scale, Act::BF16, sc, d_err.get(),
                                                              stream, w2.su, w2.su_per_expert, true);
            } else {
                linear_ht3_experts_gather_clamped_relu2(d_x.get(), w1, d_ids.get(), M, A, d_h.get(), clamp_scale,
                                                        Act::BF16, sc, d_err.get(), stream, w2.su, w2.su_per_expert,
                                                        true);
            }
        };
        auto run_w2 = [&]() {
            if (use_grouped) {
                linear_ht3_experts_combine_grouped(d_h.get(), w2, d_ids.get(), d_coef.get(), d_ws.get(), ws_bytes,
                                                   d_partial.get(), M, A, d_y.get(), Act::BF16, sc, stream,
                                                   d_norm.get(), norm_eps, h_ld, true, nullptr, true);
            } else if (use_dedup) {
                linear_ht3_experts_combine_dedup(d_h.get(), w2, d_ids.get(), d_coef.get(), d_ws.get(), ws_bytes,
                                                 d_partial.get(), M, A, d_y.get(), Act::BF16, sc, d_err.get(), stream,
                                                 d_norm.get(), norm_eps, true);
            } else {
                linear_ht3_experts_combine(d_h.get(), w2, d_ids.get(), d_coef.get(), M, A, d_y.get(), Act::BF16, sc,
                                           d_partial.get(), d_err.get(), stream, d_norm.get(), norm_eps, true);
            }
        };
        for (int w = 0; w < 3; ++w) {
            run_w1();
            run_w2();
        }
        FAF_HIP_CHECK(hipStreamSynchronize(stream));
        const int iters = (M <= 8) ? 30 : (M <= 64 ? 10 : 5);
        FAF_HIP_CHECK(hipEventRecord(e0, stream));
        for (int it = 0; it < iters; ++it) run_w1();
        FAF_HIP_CHECK(hipEventRecord(e1, stream));
        for (int it = 0; it < iters; ++it) run_w2();
        FAF_HIP_CHECK(hipEventRecord(e2, stream));
        FAF_HIP_CHECK(hipEventSynchronize(e2));
        float ms1 = 0.0f, ms2 = 0.0f;
        FAF_HIP_CHECK(hipEventElapsedTime(&ms1, e0, e1));
        FAF_HIP_CHECK(hipEventElapsedTime(&ms2, e1, e2));
        const double us1 = (ms1 * 1000.0) / iters;
        const double us2 = (ms2 * 1000.0) / iters;
        const double us = us1 + us2;
        const int64_t uniq = std::min<int64_t>(M * A, E);
        const double w_bytes = static_cast<double>(uniq) * (2.0 * I * K * 3.0 / 8.0);
        const double gbps = (w_bytes / (us * 1e-6)) / 1e9;
        const double gbps1 = ((w_bytes * 0.5) / (us1 * 1e-6)) / 1e9;
        const double gbps2 = ((w_bytes * 0.5) / (us2 * 1e-6)) / 1e9;
        const double flops = static_cast<double>(M * A) * (4.0 * I * K);
        const double tflops = (flops / (us * 1e-6)) / 1e12;
        const char *tag = use_grouped ? "grouped" : (use_dedup ? "dedup  " : "per_slt");
        std::printf("  M=%3lld (U=%3lld) [%s] | W1=%7.1fus (%5.1fGB/s) W2=%7.1fus (%5.1fGB/s) | tot=%7.1fus (%5.1fGB/s, %.2fTF/s)\n",
                    (long long)M, (long long)uniq, tag, us1, gbps1, us2, gbps2, us, gbps, tflops);
    };

    for (int64_t M : {int64_t(1), int64_t(2), int64_t(4), int64_t(8), int64_t(16), int64_t(17), int64_t(24), int64_t(32)}) {
        time_path(M, false, M >= 2);
        if (M >= 16) time_path(M, true, false);
    }
    for (int64_t M : {int64_t(33), int64_t(64), int64_t(512)}) {
        time_path(M, true, false);
    }

    // True cold-DRAM M=1 sweep (cycles 50 disjoint 10-expert slices = 1.18 GiB >> 32 MiB MALL)
    {
        constexpr int kColdSlices = 50;
        DeviceBuffer<int32_t> d_ids_cold(kColdSlices * A, "bids_cold");
        std::vector<int32_t> h_ids_cold(kColdSlices * A);
        for (int s = 0; s < kColdSlices; ++s) {
            for (int a = 0; a < A; ++a) h_ids_cold[s * A + a] = (s * A + a) % E;
        }
        FAF_HIP_CHECK(hipMemcpy(d_ids_cold.get(), h_ids_cold.data(), h_ids_cold.size() * 4, hipMemcpyHostToDevice));
        for (int s = 0; s < 5; ++s) {
            const int32_t *ip = d_ids_cold.get() + s * A;
            linear_ht3_experts_gather_clamped_relu2(d_x.get(), w1, ip, 1, A, d_h.get(), clamp_scale, Act::BF16, sc,
                                                    d_err.get(), stream, w2.su, w2.su_per_expert, true);
            linear_ht3_experts_combine(d_h.get(), w2, ip, d_coef.get(), 1, A, d_y.get(), Act::BF16, sc, d_partial.get(),
                                       d_err.get(), stream, d_norm.get(), norm_eps, true);
        }
        FAF_HIP_CHECK(hipStreamSynchronize(stream));
        FAF_HIP_CHECK(hipEventRecord(e0, stream));
        for (int s = 0; s < kColdSlices; ++s) {
            const int32_t *ip = d_ids_cold.get() + s * A;
            linear_ht3_experts_gather_clamped_relu2(d_x.get(), w1, ip, 1, A, d_h.get(), clamp_scale, Act::BF16, sc,
                                                    d_err.get(), stream, w2.su, w2.su_per_expert, true);
        }
        FAF_HIP_CHECK(hipEventRecord(e1, stream));
        for (int s = 0; s < kColdSlices; ++s) {
            const int32_t *ip = d_ids_cold.get() + s * A;
            linear_ht3_experts_combine(d_h.get(), w2, ip, d_coef.get(), 1, A, d_y.get(), Act::BF16, sc, d_partial.get(),
                                       d_err.get(), stream, d_norm.get(), norm_eps, true);
        }
        FAF_HIP_CHECK(hipEventRecord(e2, stream));
        FAF_HIP_CHECK(hipEventSynchronize(e2));
        float ms1 = 0.0f, ms2 = 0.0f;
        FAF_HIP_CHECK(hipEventElapsedTime(&ms1, e0, e1));
        FAF_HIP_CHECK(hipEventElapsedTime(&ms2, e1, e2));
        const double us1 = (ms1 * 1000.0) / kColdSlices, us2 = (ms2 * 1000.0) / kColdSlices, us = us1 + us2;
        const double w_half = static_cast<double>(A) * (static_cast<double>(I) * K * 3.0 / 8.0);
        std::printf("  M=  1 COLD_DRAM (U=10, 50 slices) | W1=%6.1fus (%5.1fGB/s) W2=%6.1fus (%5.1fGB/s) | tot=%6.1fus (%5.1fGB/s)\n",
                    us1, (w_half / (us1 * 1e-6)) / 1e9, us2, (w_half / (us2 * 1e-6)) / 1e9, us,
                    ((2.0 * w_half) / (us * 1e-6)) / 1e9);
    }

    // Skewed/shared routing at M=16..33 (64 unique hot experts -> 2.5..5.2 slots/expert)
    std::vector<int32_t> skew_ids(M_max * A);
    for (int64_t s = 0; s < M_max * A; ++s) skew_ids[s] = static_cast<int32_t>(s % 64);
    FAF_HIP_CHECK(hipMemcpy(d_ids.get(), skew_ids.data(), skew_ids.size() * 4, hipMemcpyHostToDevice));
    std::printf("  --- Skewed routing (U=64 hot experts across M=16..33) ---\n");
    for (int64_t M : {int64_t(16), int64_t(17), int64_t(24), int64_t(32), int64_t(33)}) {
        auto skew_run = [&](bool use_grouped) {
            auto rw1 = [&]() {
                if (use_grouped) {
                    moe_group_routes(d_ids.get(), M, A, E, d_ws.get(), ws_bytes, d_err.get(), stream);
                    linear_ht3_experts_gather_clamped_relu2_grouped(d_x.get(), w1, d_ws.get(), ws_bytes, M, A,
                                                                    d_h.get(), clamp_scale, Act::BF16, sc, stream,
                                                                    h_ld, w2.su, w2.su_per_expert, true);
                } else {
                    moe_dedup_small(d_ids.get(), M, A, E, d_ws.get(), ws_bytes, d_err.get(), stream);
                    linear_ht3_experts_gather_clamped_relu2_dedup(d_x.get(), w1, d_ids.get(), d_ws.get(), ws_bytes, M,
                                                                  A, d_h.get(), clamp_scale, Act::BF16, sc, d_err.get(),
                                                                  stream, w2.su, w2.su_per_expert, true);
                }
            };
            auto rw2 = [&]() {
                if (use_grouped) {
                    linear_ht3_experts_combine_grouped(d_h.get(), w2, d_ids.get(), d_coef.get(), d_ws.get(), ws_bytes,
                                                       d_partial.get(), M, A, d_y.get(), Act::BF16, sc, stream,
                                                       d_norm.get(), norm_eps, h_ld, true, nullptr, true);
                } else {
                    linear_ht3_experts_combine_dedup(d_h.get(), w2, d_ids.get(), d_coef.get(), d_ws.get(), ws_bytes,
                                                     d_partial.get(), M, A, d_y.get(), Act::BF16, sc, d_err.get(),
                                                     stream, d_norm.get(), norm_eps, true);
                }
            };
            for (int w = 0; w < 3; ++w) {
                rw1();
                rw2();
            }
            FAF_HIP_CHECK(hipStreamSynchronize(stream));
            FAF_HIP_CHECK(hipEventRecord(e0, stream));
            for (int it = 0; it < 15; ++it) rw1();
            FAF_HIP_CHECK(hipEventRecord(e1, stream));
            for (int it = 0; it < 15; ++it) rw2();
            FAF_HIP_CHECK(hipEventRecord(e2, stream));
            FAF_HIP_CHECK(hipEventSynchronize(e2));
            float ms1 = 0.0f, ms2 = 0.0f;
            FAF_HIP_CHECK(hipEventElapsedTime(&ms1, e0, e1));
            FAF_HIP_CHECK(hipEventElapsedTime(&ms2, e1, e2));
            const double us1 = (ms1 * 1000.0) / 15.0, us2 = (ms2 * 1000.0) / 15.0;
            std::printf("  M=%3lld SKEW64 [%s] | W1=%7.1fus W2=%7.1fus | tot=%7.1fus\n", (long long)M,
                        use_grouped ? "grouped" : "dedup  ", us1, us2, us1 + us2);
        };
        if (M <= 32) skew_run(false);
        skew_run(true);
    }

    // Realistic uniform random E=512 routing (distinct within token) across M=16..33
    {
        std::mt19937 rrng(123);
        std::vector<int32_t> rand_ids(M_max * A);
        std::vector<int32_t> pool(E);
        for (int64_t e = 0; e < E; ++e) pool[e] = static_cast<int32_t>(e);
        for (int64_t m = 0; m < M_max; ++m) {
            for (int64_t a = 0; a < A; ++a) {
                std::uniform_int_distribution<int64_t> d(a, E - 1);
                std::swap(pool[a], pool[d(rrng)]);
                rand_ids[m * A + a] = pool[a];
            }
        }
        FAF_HIP_CHECK(hipMemcpy(d_ids.get(), rand_ids.data(), rand_ids.size() * 4, hipMemcpyHostToDevice));
        std::printf("  --- Random E=512 routing across M=16..33 ---\n");
        for (int64_t M : {int64_t(16), int64_t(17), int64_t(24), int64_t(32), int64_t(33)}) {
            auto r_run = [&](bool use_grouped) {
                auto rw1 = [&]() {
                    if (use_grouped) {
                        moe_group_routes(d_ids.get(), M, A, E, d_ws.get(), ws_bytes, d_err.get(), stream);
                        linear_ht3_experts_gather_clamped_relu2_grouped(d_x.get(), w1, d_ws.get(), ws_bytes, M, A,
                                                                        d_h.get(), clamp_scale, Act::BF16, sc, stream,
                                                                        h_ld, w2.su, w2.su_per_expert, true);
                    } else {
                        moe_dedup_small(d_ids.get(), M, A, E, d_ws.get(), ws_bytes, d_err.get(), stream);
                        linear_ht3_experts_gather_clamped_relu2_dedup(d_x.get(), w1, d_ids.get(), d_ws.get(), ws_bytes,
                                                                      M, A, d_h.get(), clamp_scale, Act::BF16, sc,
                                                                      d_err.get(), stream, w2.su, w2.su_per_expert, true);
                    }
                };
                auto rw2 = [&]() {
                    if (use_grouped) {
                        linear_ht3_experts_combine_grouped(d_h.get(), w2, d_ids.get(), d_coef.get(), d_ws.get(),
                                                           ws_bytes, d_partial.get(), M, A, d_y.get(), Act::BF16, sc,
                                                           stream, d_norm.get(), norm_eps, h_ld, true, nullptr, true);
                    } else {
                        linear_ht3_experts_combine_dedup(d_h.get(), w2, d_ids.get(), d_coef.get(), d_ws.get(), ws_bytes,
                                                         d_partial.get(), M, A, d_y.get(), Act::BF16, sc, d_err.get(),
                                                         stream, d_norm.get(), norm_eps, true);
                    }
                };
                for (int w = 0; w < 3; ++w) {
                    rw1();
                    rw2();
                }
                FAF_HIP_CHECK(hipStreamSynchronize(stream));
                FAF_HIP_CHECK(hipEventRecord(e0, stream));
                for (int it = 0; it < 15; ++it) rw1();
                FAF_HIP_CHECK(hipEventRecord(e1, stream));
                for (int it = 0; it < 15; ++it) rw2();
                FAF_HIP_CHECK(hipEventRecord(e2, stream));
                FAF_HIP_CHECK(hipEventSynchronize(e2));
                float ms1 = 0.0f, ms2 = 0.0f;
                FAF_HIP_CHECK(hipEventElapsedTime(&ms1, e0, e1));
                FAF_HIP_CHECK(hipEventElapsedTime(&ms2, e1, e2));
                const double us1 = (ms1 * 1000.0) / 15.0, us2 = (ms2 * 1000.0) / 15.0;
                std::printf("  M=%3lld RAND512 [%s] | W1=%7.1fus W2=%7.1fus | tot=%7.1fus\n", (long long)M,
                            use_grouped ? "grouped" : "dedup  ", us1, us2, us1 + us2);
            };
            if (M <= 32) r_run(false);
            r_run(true);
        }
    }

    FAF_HIP_CHECK(hipEventDestroy(e2));
    FAF_HIP_CHECK(hipEventDestroy(e0));
    FAF_HIP_CHECK(hipEventDestroy(e1));
}

void bench_ht3_encoder(const std::string &so_path) {
    void *h = dlopen(so_path.c_str(), RTLD_NOW);
    FAF_CHECK(h != nullptr, "dlopen failed: ", dlerror());
    using PreflightFn = int (*)();
    using EncodeFn = int (*)(const float *, const float *, uint8_t *, int, int, int);
    auto preflight = reinterpret_cast<PreflightFn>(dlsym(h, "ht_hip_preflight"));
    auto encode = reinterpret_cast<EncodeFn>(dlsym(h, "ht_encode_bits_hip"));
    FAF_CHECK(preflight && encode, "missing symbols in ", so_path);
    FAF_CHECK(preflight() == 0, "ht_hip_preflight failed");

    std::vector<float> cb(65536);
    for (uint32_t st = 0; st < 65536; ++st) {
        cb[st] = f16_bits_to_f32_cpu(ht4_codebook_f16_bits_host(st));
    }
    const int n_tiles = 4096;
    std::mt19937 rng(7);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::vector<float> tiles(static_cast<size_t>(n_tiles) * 256);
    for (auto &v : tiles) v = norm(rng);
    std::vector<uint8_t> codes(static_cast<size_t>(n_tiles) * 256);

    // Total tiles for 28 trunk layers of Mistral 5 Nano (512 experts x 24,576 tiles)
    const double total_28L_tiles = 28.0 * 512.0 * 24576.0;
    std::printf("\n=== libht_trellis_hip bits=3 Encoder Throughput (n_tiles=%d) ===\n", n_tiles);
    for (int beam : {32, 64, 128}) {
        // Warmup
        FAF_CHECK(encode(tiles.data(), cb.data(), codes.data(), 512, beam, 3) == 0, "warmup encode failed");
        auto t0 = std::chrono::steady_clock::now();
        FAF_CHECK(encode(tiles.data(), cb.data(), codes.data(), n_tiles, beam, 3) == 0, "encode failed");
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double tps = n_tiles / sec;
        double hrs_28L = (total_28L_tiles / tps) / 3600.0;
        std::printf("  HT3 beam=%3d | %6.2f s for %d tiles | %8.1f tiles/s | est 28L (352.3M tiles): %.2f hours\n", beam,
                    sec, n_tiles, tps, hrs_28L);
    }
    dlclose(h);
}

void test_ht3_w2_4k_dedup_0ulp(hipStream_t stream) {
    // Exercise w2.K = 4096 (I = 4096 -> KS=16/8 combine path) across M=1 vs dedup M=2, 4, 7
    const int64_t E = 16, K = 256, I = 4096, A = 4, M_max = 7;
    const float clamp_scale = 16.0f, norm_eps = 1e-6f;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> u_x(-0.5f, 0.5f);
    std::uniform_real_distribution<float> u_norm(0.7f, 1.3f);

    std::vector<uint8_t> w1_q, w2_q;
    std::vector<float> w1_su, w1_sv, w2_su, w2_sv;
    fill_random_ht3(rng, E, I, K, true, w1_q, w1_su, w1_sv);
    fill_random_ht3(rng, E, K, I, false, w2_q, w2_su, w2_sv);

    std::vector<float> norm_w(K), coef(M_max * A);
    for (auto &v : norm_w) v = u_norm(rng);
    std::vector<uint16_t> x_bf16(M_max * K);
    for (auto &v : x_bf16) v = f32_to_bf16_cpu(u_x(rng));
    std::vector<int32_t> ids(M_max * A);
    for (int64_t m = 0; m < M_max; ++m) {
        float sum = 0.0f;
        for (int64_t a = 0; a < A; ++a) {
            ids[m * A + a] = static_cast<int32_t>((m + a * 3) % E);
            coef[m * A + a] = 0.1f + 0.1f * static_cast<float>(a + 1);
            sum += coef[m * A + a];
        }
        for (int64_t a = 0; a < A; ++a) coef[m * A + a] /= sum;
    }

    DeviceBuffer<uint8_t> d_w1_q(w1_q.size(), "w1q_4k"), d_w2_q(w2_q.size(), "w2q_4k");
    DeviceBuffer<float> d_w1_su(w1_su.size(), "w1su_4k"), d_w1_sv(w1_sv.size(), "w1sv_4k"),
        d_w2_su(w2_su.size(), "w2su_4k"), d_w2_sv(w2_sv.size(), "w2sv_4k"), d_norm(K, "nw_4k"),
        d_coef(M_max * A, "coef_4k"), d_partial(M_max * A * K, "part_4k");
    DeviceBuffer<uint16_t> d_x(M_max * K, "x_4k"), d_h(M_max * A * (I + 64), "h_4k"), d_y(M_max * K, "y_4k");
    DeviceBuffer<int32_t> d_ids(M_max * A, "ids_4k");
    DeviceBuffer<uint32_t> d_err(4, "err_4k");
    const size_t ws_bytes = moe_dedup_small_bytes(16, A);
    DeviceBuffer<uint8_t> d_ws(ws_bytes, "ws_4k");
    FAF_HIP_CHECK(hipMemset(d_err.get(), 0, 16));
    FAF_HIP_CHECK(hipMemcpy(d_w1_q.get(), w1_q.data(), w1_q.size(), hipMemcpyHostToDevice));
    FAF_HIP_CHECK(hipMemcpy(d_w2_q.get(), w2_q.data(), w2_q.size(), hipMemcpyHostToDevice));
    FAF_HIP_CHECK(hipMemcpy(d_w1_su.get(), w1_su.data(), w1_su.size() * 4, hipMemcpyHostToDevice));
    FAF_HIP_CHECK(hipMemcpy(d_w1_sv.get(), w1_sv.data(), w1_sv.size() * 4, hipMemcpyHostToDevice));
    FAF_HIP_CHECK(hipMemcpy(d_w2_su.get(), w2_su.data(), w2_su.size() * 4, hipMemcpyHostToDevice));
    FAF_HIP_CHECK(hipMemcpy(d_w2_sv.get(), w2_sv.data(), w2_sv.size() * 4, hipMemcpyHostToDevice));
    FAF_HIP_CHECK(hipMemcpy(d_norm.get(), norm_w.data(), K * 4, hipMemcpyHostToDevice));
    FAF_HIP_CHECK(hipMemcpy(d_x.get(), x_bf16.data(), x_bf16.size() * 2, hipMemcpyHostToDevice));
    FAF_HIP_CHECK(hipMemcpy(d_ids.get(), ids.data(), ids.size() * 4, hipMemcpyHostToDevice));
    FAF_HIP_CHECK(hipMemcpy(d_coef.get(), coef.data(), coef.size() * 4, hipMemcpyHostToDevice));

    Ht3ExpertsView w1{d_w1_q.get(), d_w1_su.get(), d_w1_sv.get(), E, I, K, false};
    Ht3ExpertsView w2{d_w2_q.get(), d_w2_su.get(), d_w2_sv.get(), E, K, I, true};
    Ht3MoeScratch sc;
    std::vector<uint16_t> solo(M_max * K);
    for (int64_t m = 0; m < M_max; ++m) {
        linear_ht3_experts_gather_clamped_relu2(d_x.get() + m * K, w1, d_ids.get() + m * A, 1, A, d_h.get(),
                                                clamp_scale, Act::BF16, sc, d_err.get(), stream, w2.su,
                                                w2.su_per_expert, true);
        linear_ht3_experts_combine(d_h.get(), w2, d_ids.get() + m * A, d_coef.get() + m * A, 1, A, d_y.get(),
                                   Act::BF16, sc, d_partial.get(), d_err.get(), stream, d_norm.get(), norm_eps, true);
        FAF_HIP_CHECK(hipStreamSynchronize(stream));
        FAF_HIP_CHECK(hipMemcpy(solo.data() + m * K, d_y.get(), K * 2, hipMemcpyDeviceToHost));
    }
    for (int64_t M : {int64_t(2), int64_t(4), int64_t(7)}) {
        moe_dedup_small(d_ids.get(), M, A, E, d_ws.get(), ws_bytes, d_err.get(), stream);
        linear_ht3_experts_gather_clamped_relu2_dedup(d_x.get(), w1, d_ids.get(), d_ws.get(), ws_bytes, M, A, d_h.get(),
                                                      clamp_scale, Act::BF16, sc, d_err.get(), stream, w2.su,
                                                      w2.su_per_expert, true);
        linear_ht3_experts_combine_dedup(d_h.get(), w2, d_ids.get(), d_coef.get(), d_ws.get(), ws_bytes,
                                         d_partial.get(), M, A, d_y.get(), Act::BF16, sc, d_err.get(), stream,
                                         d_norm.get(), norm_eps, true);
        FAF_HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<uint16_t> got(M * K);
        FAF_HIP_CHECK(hipMemcpy(got.data(), d_y.get(), M * K * 2, hipMemcpyDeviceToHost));
        int diffs = 0;
        for (int64_t i = 0; i < M * K; ++i) {
            if (got[i] != solo[i]) ++diffs;
        }
        std::printf("  [dedup_0ulp w2.K=4096 M=%lld] bit_diffs=%d / %lld\n", (long long)M, diffs, (long long)(M * K));
        FAF_CHECK(diffs == 0, "w2.K=4096 dedup not 0-ULP bit-identical to M=1 decode: diffs=", diffs);
    }
    std::printf("PASS: test_ht3_w2_4k_dedup_0ulp\n");
}

}  // namespace

int main(int argc, char **argv) {
    bool do_bench = false;
    std::string enc_so;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--bench") do_bench = true;
        else if (a == "--bench-encoder" && i + 1 < argc) enc_so = argv[++i];
    }

    test_faf_v7_roundtrip();

    hipStream_t stream = nullptr;
    FAF_HIP_CHECK(hipStreamCreate(&stream));
    test_ht3_moe_correctness_and_bit_identity(stream, true);
    test_ht3_moe_correctness_and_bit_identity(stream, false);
    test_ht3_w2_4k_dedup_0ulp(stream);
    if (do_bench) bench_ht3_mistral5_shapes(stream);
    if (!enc_so.empty()) bench_ht3_encoder(enc_so);
    FAF_HIP_CHECK(hipStreamDestroy(stream));
    std::printf("\nALL PASS: test_ht3_moe\n");
    return 0;
}
