#include "common/bf16.hpp"
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "formats/q8.hpp"
#include "kernels/linear_q8.hpp"
#include "kernels/logits_topk.hpp"
#include "kernels/mtp_pick.hpp"
#include "kernels/rabitq_head.hpp"
#include "kernels/types.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/q8_device.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

using faf::DeviceBuffer;
using faf::Q8Device;
using faf::Q8Weight;
namespace kernels = faf::kernels;

namespace {

bool float_bits_eq(float a, float b) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}

void test_rotation_orthogonality() {
    std::cout << "[test_rotation_orthogonality] checking norm & dot preservation...\n";
    for (int64_t K : {512LL, 1024LL, 2048LL, 2560LL, 3072LL}) {
        std::mt19937_64 rng(static_cast<uint64_t>(K) * 1337ull);
        std::normal_distribution<float> gauss(0.0f, 1.0f);
        std::vector<float> signs(static_cast<size_t>(3 * K));
        for (float &s : signs) s = (rng() & 1ull) ? 1.0f : -1.0f;

        std::vector<float> a(static_cast<size_t>(K)), b(static_cast<size_t>(K));
        double na2 = 0.0, nb2 = 0.0, dot0 = 0.0;
        for (int64_t k = 0; k < K; ++k) {
            a[static_cast<size_t>(k)] = gauss(rng);
            b[static_cast<size_t>(k)] = (k == 7) ? 50.0f : gauss(rng);  // outlier channel
            na2 += static_cast<double>(a[static_cast<size_t>(k)]) * a[static_cast<size_t>(k)];
            nb2 += static_cast<double>(b[static_cast<size_t>(k)]) * b[static_cast<size_t>(k)];
            dot0 += static_cast<double>(a[static_cast<size_t>(k)]) * b[static_cast<size_t>(k)];
        }
        kernels::rabitq_rotate_host(a.data(), K, signs.data());
        kernels::rabitq_rotate_host(b.data(), K, signs.data());
        double ra2 = 0.0, rb2 = 0.0, dot1 = 0.0, max_b = 0.0;
        for (int64_t k = 0; k < K; ++k) {
            ra2 += static_cast<double>(a[static_cast<size_t>(k)]) * a[static_cast<size_t>(k)];
            rb2 += static_cast<double>(b[static_cast<size_t>(k)]) * b[static_cast<size_t>(k)];
            dot1 += static_cast<double>(a[static_cast<size_t>(k)]) * b[static_cast<size_t>(k)];
            max_b = std::max(max_b, static_cast<double>(std::abs(b[static_cast<size_t>(k)])));
        }
        const double err_na = std::abs(ra2 - na2) / na2;
        const double err_nb = std::abs(rb2 - nb2) / nb2;
        const double err_dot = std::abs(dot1 - dot0) / std::sqrt(na2 * nb2);
        FAF_CHECK(err_na < 1e-5 && err_nb < 1e-5 && err_dot < 1e-5, "rotation not orthogonal for K=", K,
                  " err_na=", err_na, " err_nb=", err_nb, " err_dot=", err_dot);
        // Outlier should be well spread across K coordinates.
        const double rms_b = std::sqrt(rb2 / static_cast<double>(K));
        FAF_CHECK(max_b < 8.0 * rms_b, "outlier not spread for K=", K, " max=", max_b, " rms=", rms_b);
    }
    std::cout << "  PASS\n";
}

struct TestRefs {
    std::vector<float> logits;
    std::vector<kernels::LogitCand> cands;
    std::vector<uint32_t> nan;
    std::vector<kernels::MtpPick> picks;
};

TestRefs run_full_q8_ref(const DeviceBuffer<uint16_t> &d_x, const Q8Device &d_w, int64_t T, int64_t n_valid,
                         const DeviceBuffer<float> &d_inv_T, const DeviceBuffer<uint32_t> &d_err,
                         const DeviceBuffer<kernels::EmbeddingError> &d_emb, hipStream_t stream) {
    DeviceBuffer<float> d_logits(static_cast<size_t>(T * d_w.N), "ref_logits");
    kernels::linear_q8(d_x.get(), d_w.view(), d_logits.get(), T, kernels::Act::BF16, kernels::Act::F32, stream);
    DeviceBuffer<kernels::LogitCand> d_cands(static_cast<size_t>(T * kernels::kLogitCands), "ref_cands");
    DeviceBuffer<uint32_t> d_nan(static_cast<size_t>(T), "ref_nan");
    const size_t tws_b = kernels::logits_topk_workspace_bytes(T, n_valid);
    DeviceBuffer<uint8_t> d_tws(tws_b, "ref_tws");
    kernels::logits_topk(d_logits.get(), T, d_w.N, n_valid, d_cands.get(), d_nan.get(), d_tws.get(), tws_b, stream);

    std::vector<float> h_inv_T = d_inv_T.to_host();
    DeviceBuffer<kernels::MtpPick> d_picks(static_cast<size_t>(T), "ref_picks");
    for (int64_t t = 0; t < T; ++t) {
        kernels::mtp_pick(d_logits.get() + t * d_w.N, n_valid, h_inv_T[static_cast<size_t>(t)], d_err.get(),
                          d_err.get() + 3, d_err.get() + 6, d_emb.get(), d_picks.get() + t, stream);
    }
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync ref");
    return {d_logits.to_host(), d_cands.to_host(), d_nan.to_host(), d_picks.to_host()};
}

int64_t gpu_bytes() {
    int64_t total = 0;
    for (const auto &c : faf::GpuMemoryTally::snapshot()) total += c.second;
    return total;
}

void test_subspace_check() {
    auto accepts = [](int64_t sub_R, int64_t sub_hi) {
        try {
            kernels::check_rabitq_subspace("test", sub_R, sub_hi);
            return true;
        } catch (const std::exception &) {
            return false;
        }
    };
    const int64_t good[][2] = {{0, 0}, {32, 0}, {96, 0}, {160, 0}, {160, 32}, {160, 96}, {160, 160}, {128, 64}, {256, 64},
                               {512, 64}, {1024, 64}};
    const int64_t bad[][2] = {{160, 64}, {224, 64}, {256, 32}, {100, 0}, {1056, 0}, {256, 288}, {256, 48}, {256, -64},
                              {-32, 0}, {0, 64}};
    for (const auto &c : good) FAF_CHECK(accepts(c[0], c[1]), "sub_R=", c[0], " sub_hi=", c[1], " was rejected");
    for (const auto &c : bad) FAF_CHECK(!accepts(c[0], c[1]), "sub_R=", c[0], " sub_hi=", c[1], " was accepted");
    std::cout << "  PASS subspace split check\n";
}

void verify_config(const Q8Device &d_w, const DeviceBuffer<uint16_t> &d_x, const DeviceBuffer<float> &d_inv_T,
                   const DeviceBuffer<uint32_t> &d_err, const DeviceBuffer<kernels::EmbeddingError> &d_emb,
                   const TestRefs &ref, int64_t T, int64_t n_valid, int32_t k_thr, float margin,
                   const kernels::RabitqHeadConfig &cfg, const char *label, hipStream_t stream) {
    const int64_t gpu_before = gpu_bytes();
    kernels::RabitqHead h = kernels::build_rabitq_head(d_w.view(), cfg, 8);
    const int64_t allocated = gpu_bytes() - gpu_before;
    const int64_t planned = (int64_t)kernels::rabitq_head_bytes(h.N, h.K, cfg);
    FAF_CHECK(allocated == planned && (int64_t)h.bytes == planned, label, ": allocated ", allocated, " bytes, h.bytes ",
              h.bytes, ", rabitq_head_bytes ", planned);
    FAF_CHECK((h.mag_bits.size() > 0) == (h.P < h.K || cfg.keep_mag_bits), label, ": unexpected mag_bits");
    const size_t ws_b = kernels::rabitq_workspace_bytes(T, h.N_pad, h.K, h.x_bits, kernels::kRabitqDefaultSurv0Cap,
                                                      kernels::kRabitqDefaultSurv1Cap, kernels::kRabitqDefaultSurv2Cap,
                                                      h.sub_R, h.sub_lo);
    DeviceBuffer<uint8_t> d_ws(ws_b, "rq_ws");
    DeviceBuffer<kernels::LogitCand> d_cands(static_cast<size_t>(T * kernels::kLogitCands), "rq_cands");
    DeviceBuffer<uint32_t> d_nan(static_cast<size_t>(T), "rq_nan");
    DeviceBuffer<kernels::MtpPick> d_picks(static_cast<size_t>(T), "rq_picks");
    DeviceBuffer<float> d_u_miss(static_cast<size_t>(T), "rq_umiss");

    kernels::rabitq_head_forward(d_x.get(), h, d_w.view(), T, n_valid, k_thr, margin, d_inv_T.get(), d_err.get(),
                                 d_err.get() + 3, d_err.get() + 6, d_emb.get(), d_cands.get(), d_nan.get(),
                                 d_picks.get(), d_ws.get(), ws_b, stream, d_u_miss.get());
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync rq");

    const auto got_cands = d_cands.to_host();
    const auto got_nan = d_nan.to_host();
    const auto got_picks = d_picks.to_host();
    const auto got_u = d_u_miss.to_host();
    const auto st = kernels::rabitq_stats(d_ws.get(), T, h.N_pad, h.K, h.x_bits, kernels::kRabitqDefaultSurv0Cap,
                                          kernels::kRabitqDefaultSurv1Cap, kernels::kRabitqDefaultSurv2Cap, h.sub_R,
                                          h.sub_lo);
    std::vector<int32_t> h_s0(static_cast<size_t>(T)), h_s1(static_cast<size_t>(T)), h_s2(static_cast<size_t>(T)),
        h_ovf(static_cast<size_t>(T));
    FAF_HIP_CHECK(hipMemcpy(h_s0.data(), st.surv0_cnt, T * 4, hipMemcpyDeviceToHost), "copy s0");
    FAF_HIP_CHECK(hipMemcpy(h_s1.data(), st.surv1_cnt, T * 4, hipMemcpyDeviceToHost), "copy s1");
    FAF_HIP_CHECK(hipMemcpy(h_s2.data(), st.surv2_cnt, T * 4, hipMemcpyDeviceToHost), "copy s2");
    FAF_HIP_CHECK(hipMemcpy(h_ovf.data(), st.overflow, T * 4, hipMemcpyDeviceToHost), "copy ovf");

    for (int64_t t = 0; t < T; ++t) {
        FAF_CHECK(got_nan[static_cast<size_t>(t)] == ref.nan[static_cast<size_t>(t)], label, " nan mismatch t=", t);
        FAF_CHECK(h_ovf[static_cast<size_t>(t)] == 0, label, " unexpected overflow t=", t, " s0=", h_s0[t],
                  " s1=", h_s1[t], " s2=", h_s2[t]);
        FAF_CHECK(std::isfinite(got_u[static_cast<size_t>(t)]) || got_u[static_cast<size_t>(t)] == -INFINITY, label,
                  " unexpected +inf u_miss t=", t);

        // Verify top-k_thr are 0-ULP bit-identical!
        for (int r = 0; r < k_thr; ++r) {
            const auto &rc = ref.cands[static_cast<size_t>(t * kernels::kLogitCands + r)];
            const auto &gc = got_cands[static_cast<size_t>(t * kernels::kLogitCands + r)];
            FAF_CHECK(gc.id == rc.id && float_bits_eq(gc.v, rc.v), label, " 0-ULP mismatch t=", t, " r=", r,
                      " ref=(", rc.id, ",", rc.v, ") got=(", gc.id, ",", gc.v, ") s0=", h_s0[t], " s1=", h_s1[t],
                      " s2=", h_s2[t]);
        }
        // Verify best pick is 0-ULP identical.
        const auto &rp = ref.picks[static_cast<size_t>(t)];
        const auto &gp = got_picks[static_cast<size_t>(t)];
        FAF_CHECK(gp.best == rp.best && float_bits_eq(gp.best_v, rp.best_v), label, " pick mismatch t=", t);

        // Verify u_miss rigorously upper-bounds EVERY logit not in the exact shortlist!
        if (margin < 0.0f) {
            const float best_v = ref.cands[static_cast<size_t>(t * kernels::kLogitCands)].v;
            const float keep_floor = best_v + margin;
            const float *lr = ref.logits.data() + t * d_w.N;
            auto sl = kernels::rabitq_shortlist(d_ws.get(), T, h.N_pad, h.K, h.x_bits, kernels::kRabitqDefaultSurv0Cap,
                                                kernels::kRabitqDefaultSurv1Cap, kernels::kRabitqDefaultSurv2Cap,
                                                h.sub_R, h.sub_lo);
            std::vector<int32_t> h_ids(static_cast<size_t>(h_s2[static_cast<size_t>(t)]));
            if (!h_ids.empty()) {
                FAF_HIP_CHECK(hipMemcpy(h_ids.data(), sl.ids + t * kernels::kRabitqDefaultSurv2Cap, h_ids.size() * 4,
                                        hipMemcpyDeviceToHost),
                              "copy sl ids");
            }
            std::vector<uint8_t> kept(static_cast<size_t>(n_valid), 0);
            for (int32_t id : h_ids) {
                if (id >= 0 && id < n_valid) kept[static_cast<size_t>(id)] = 1;
            }
            for (int64_t id = 0; id < n_valid; ++id) {
                if (!kept[static_cast<size_t>(id)]) {
                    FAF_CHECK(lr[id] <= keep_floor + 1e-4f, label, " margin miss t=", t, " id=", id, " v=", lr[id],
                              " floor=", keep_floor, " u_miss=", got_u[static_cast<size_t>(t)]);
                    FAF_CHECK(lr[id] <= got_u[static_cast<size_t>(t)], label, " u_miss violated t=", t,
                              " id=", id, " v=", lr[id], " u_miss=", got_u[static_cast<size_t>(t)]);
                }
            }
        }
    }
    std::cout << "  PASS " << label << " (s0=" << h_s0[0] << " s1=" << h_s1[0] << " s2=" << h_s2[0]
              << " bytes=" << (h.bytes / (1024 * 1024)) << "MiB)" << std::endl;
}

void test_correctness_and_edge_cases(hipStream_t stream) {
    std::cout << "[test_correctness_and_edge_cases] K=2048, N=16384, n_valid=16100, T=8...\n";
    constexpr int64_t N = 16384, K = 2048, G = 64, n_valid = 16100, T = 8;
    std::mt19937_64 rng(20261229);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    // Build anisotropic W with a non-zero mean direction, outlier channel, and deliberate exact tie rows.
    std::vector<float> W(static_cast<size_t>(N * K));
    std::vector<float> mu(static_cast<size_t>(K));
    for (int64_t k = 0; k < K; ++k) mu[static_cast<size_t>(k)] = 0.005f * gauss(rng);
    for (int64_t n = 0; n < N; ++n) {
        const float row_scale = (n == 123) ? 3.5f : (n == 500 || n == 12000) ? 2.5f : (0.15f + 0.02f * std::abs(gauss(rng)));
        for (int64_t k = 0; k < K; ++k) {
            float v = mu[static_cast<size_t>(k)] + row_scale * gauss(rng) / std::sqrt(static_cast<float>(K));
            if (k == 13) v *= 4.0f;  // heavy outlier column
            W[static_cast<size_t>(n * K + k)] = v;
        }
    }
    // Give each test target a small correlated top-20 neighborhood (realistic LLM logits).
    for (int64_t t = 0; t < T; ++t) {
        const int64_t target = (t == 0) ? 12000 : (t == 1) ? 123 : (t == 2) ? 500 : (1000 + t * 1337);
        for (int64_t j = 1; j <= 24; ++j) {
            const int64_t nb = (target + j * 577) % n_valid;
            if (nb == target || nb == 123 || nb == 9999 || nb == 500 || nb == 12000) continue;
            // For tie row t=1, keep neighbors strictly weaker (0.75) so exact tie (123 == 9999) stays #1 and #2.
            const float base_mix = (target == 123) ? 0.78f : 0.90f;
            const float mix = base_mix - 0.012f * static_cast<float>(j);
            for (int64_t k = 0; k < K; ++k) {
                W[static_cast<size_t>(nb * K + k)] =
                    mix * W[static_cast<size_t>(target * K + k)] + 0.05f * gauss(rng) / std::sqrt(static_cast<float>(K));
            }
        }
    }
    // Deliberate exact tie between rows 123 and 9999 (lowest ID must win).
    std::memcpy(&W[static_cast<size_t>(9999 * K)], &W[static_cast<size_t>(123 * K)], static_cast<size_t>(K) * 4);
    // Out-of-range padding row with huge value must be ignored by n_valid.
    for (int64_t k = 0; k < K; ++k) W[static_cast<size_t>(16200 * K + k)] = 10.0f;

    Q8Weight w_q8 = faf::quantize_q8(W.data(), N, K, G);
    Q8Device d_w = Q8Device::upload(w_q8, "test_rq_w");

    std::vector<uint16_t> x_bf16(static_cast<size_t>(T * K));
    for (int64_t t = 0; t < T; ++t) {
        // Row t aligns strongly with a distinct vocab row plus a small cluster of 24 neighbors (realistic LLM top-20 tail).
        const int64_t target = (t == 0) ? 12000 : (t == 1) ? 123 : (t == 2) ? 500 : (1000 + t * 1337);
        const float gain = (t == 1) ? 25.0f : 12.0f;
        for (int64_t k = 0; k < K; ++k) {
            float v = gain * W[static_cast<size_t>(target * K + k)] + 0.05f * gauss(rng);
            if (t == 3 && k == 13) v += 5.0f;  // activation outlier spike
            x_bf16[static_cast<size_t>(t * K + k)] = faf::f32_to_bf16_bits(v);
        }
    }
    DeviceBuffer<uint16_t> d_x = DeviceBuffer<uint16_t>::from_host(x_bf16, "test_rq_x");
    std::vector<float> h_inv_T = {1.0f, 1.0f, 1.0f / 0.6f, 1.0f / 0.8f, 1.0f, 1.0f, 1.0f / 0.7f, 1.0f};
    DeviceBuffer<float> d_inv_T = DeviceBuffer<float>::from_host(h_inv_T, "test_rq_invT");
    DeviceBuffer<uint32_t> d_err(16, "test_rq_err");
    FAF_HIP_CHECK(hipMemset(d_err.get(), 0, 16 * 4), "zero err");
    std::vector<kernels::EmbeddingError> h_emb(1);
    std::memset(h_emb.data(), 0, sizeof(kernels::EmbeddingError));
    DeviceBuffer<kernels::EmbeddingError> d_emb = DeviceBuffer<kernels::EmbeddingError>::from_host(h_emb, "test_rq_emb");

    const TestRefs ref = run_full_q8_ref(d_x, d_w, T, n_valid, d_inv_T, d_err, d_emb, stream);
    // Verify tie was picked as lowest id (123 < 9999)
    FAF_CHECK(ref.cands[static_cast<size_t>(1 * kernels::kLogitCands)].id == 123, "tie setup broken");

    // Sweep x_bits, use_mean, use_col_scale, prefix_dim, k_thr, and margin.
    verify_config(d_w, d_x, d_inv_T, d_err, d_emb, ref, T, n_valid, 1, 0.0f, {1024, 4, 8.5f, 1.0f, true, 0.0f, false},
                  "xb=4 P=1024 k=1 mean", stream);
    verify_config(d_w, d_x, d_inv_T, d_err, d_emb, ref, T, n_valid, 1, 0.0f, {1024, 5, 8.5f, 1.0f, true, 0.0f, false},
                  "xb=5 P=1024 k=1 mean", stream);
    verify_config(d_w, d_x, d_inv_T, d_err, d_emb, ref, T, n_valid, 1, 0.0f, {1024, 6, 8.5f, 1.0f, true, 0.0f, false},
                  "xb=6 P=1024 k=1 mean", stream);
    verify_config(d_w, d_x, d_inv_T, d_err, d_emb, ref, T, n_valid, 1, 0.0f, {1024, 8, 8.5f, 1.0f, true, 0.0f, false},
                  "xb=8 P=1024 k=1 mean", stream);
    verify_config(d_w, d_x, d_inv_T, d_err, d_emb, ref, T, n_valid, 20, 0.0f, {1024, 6, 8.5f, 1.0f, true, 0.0f, true},
                  "xb=6 P=1024 k=20 mean+col", stream);
    verify_config(d_w, d_x, d_inv_T, d_err, d_emb, ref, 1, n_valid, 1, -2.0f, {1024, 6, 8.5f, 1.0f, false, 0.0f, false},
                  "xb=6 P=1024 k=1 margin=-2.0 nomean", stream);
    verify_config(d_w, d_x, d_inv_T, d_err, d_emb, ref, T, n_valid, 20, 0.0f, {2048, 6, 8.5f, 1.0f, true, 0.0f, false},
                  "xb=6 P=K=2048 k=20 fullprefix", stream);

    // Build a deterministic orthonormal [256, K] basis via Gram-Schmidt on random vectors and test:
    //  (1) pure int8 subspace (sub_R=64, sub_hi=64)
    //  (2) mixed int8 + rot-Q4 subspace (sub_R=256, sub_hi=64 -> sub_lo=192, FWHT-64)
    //  (3) mixed int8 + rot-Q4 with P=K (skipping stage1_tail_kernel)
    {
        std::mt19937_64 brng(99);
        std::normal_distribution<float> bgauss(0.0f, 1.0f);
        const int64_t R_test = 256;
        std::vector<float> E_f32(static_cast<size_t>(R_test * K));
        for (int64_t r = 0; r < R_test; ++r) {
            float *er = E_f32.data() + r * K;
            for (int64_t k = 0; k < K; ++k) er[k] = bgauss(brng);
            for (int64_t p = 0; p < r; ++p) {
                const float *ep = E_f32.data() + p * K;
                double d = 0.0;
                for (int64_t k = 0; k < K; ++k) d += static_cast<double>(er[k]) * ep[k];
                for (int64_t k = 0; k < K; ++k) er[k] -= static_cast<float>(d) * ep[k];
            }
            double n2 = 0.0;
            for (int64_t k = 0; k < K; ++k) n2 += static_cast<double>(er[k]) * er[k];
            const float inv = 1.0f / static_cast<float>(std::sqrt(n2));
            for (int64_t k = 0; k < K; ++k) er[k] *= inv;
        }
        std::vector<uint16_t> E_bf16(E_f32.size());
        for (size_t i = 0; i < E_f32.size(); ++i) E_bf16[i] = faf::f32_to_bf16_bits(E_f32[i]);

        kernels::RabitqHeadConfig c_q8{1024, 6, 8.5f, 1.0f, true, 0.0f, false};
        c_q8.sub_R = 64;
        c_q8.sub_hi = 64;
        c_q8.sub_e_bf16 = E_bf16.data();
        verify_config(d_w, d_x, d_inv_T, d_err, d_emb, ref, T, n_valid, 20, 0.0f, c_q8,
                      "sub_q8 R=64 P=1024 xb=6 k=20", stream);

        kernels::RabitqHeadConfig c_q8_auto{1024, 6, 8.5f, 1.0f, true, 0.0f, false};
        c_q8_auto.sub_R = 64;
        c_q8_auto.sub_hi = 0;  // all-int8 subspace branch
        c_q8_auto.sub_e_bf16 = E_bf16.data();
        verify_config(d_w, d_x, d_inv_T, d_err, d_emb, ref, T, n_valid, 20, 0.0f, c_q8_auto,
                      "sub_q8 R=64 sub_hi=0 P=1024 xb=6 k=20", stream);

        kernels::RabitqHeadConfig c_mix{1024, 6, 8.5f, 1.0f, true, 0.0f, false};
        c_mix.sub_R = 256;
        c_mix.sub_hi = 64;
        c_mix.sub_e_bf16 = E_bf16.data();
        verify_config(d_w, d_x, d_inv_T, d_err, d_emb, ref, T, n_valid, 20, 0.0f, c_mix,
                      "sub_mix R=256(64q8+192q4) P=1024 xb=6 k=20", stream);

        kernels::RabitqHeadConfig c_mix_pk{2048, 4, 8.5f, 1.0f, true, 0.0f, false};
        c_mix_pk.sub_R = 256;
        c_mix_pk.sub_hi = 64;
        c_mix_pk.sub_e_bf16 = E_bf16.data();
        verify_config(d_w, d_x, d_inv_T, d_err, d_emb, ref, T, n_valid, 1, 0.0f, c_mix_pk,
                      "sub_mix R=256(64q8+192q4) P=K xb=4 k=1", stream);
        c_mix_pk.keep_mag_bits = true;
        verify_config(d_w, d_x, d_inv_T, d_err, d_emb, ref, T, n_valid, 1, 0.0f, c_mix_pk,
                      "sub_mix P=K keep_mag_bits", stream);

        // Item 1: SmoothQuant x_rms_hint + partial mean subtraction (mean_scale=0.3f) on an input WITH real 8x sink channels.
        std::vector<uint16_t> x_sink = x_bf16;
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t k = 0; k < 16; ++k) {
                const float v = faf::bf16_bits_to_f32(x_sink[static_cast<size_t>(t * K + k)]);
                x_sink[static_cast<size_t>(t * K + k)] = faf::f32_to_bf16_bits(v * 8.0f);
            }
        }
        DeviceBuffer<uint16_t> d_x_sink = DeviceBuffer<uint16_t>::from_host(x_sink, "test_x_sink");
        TestRefs ref_sink = run_full_q8_ref(d_x_sink, d_w, T, n_valid, d_inv_T, d_err, d_emb, stream);
        std::vector<float> fake_x_rms(static_cast<size_t>(K), 1.0f);
        for (int64_t k = 0; k < 16; ++k) fake_x_rms[static_cast<size_t>(k)] = 8.0f;
        kernels::RabitqHeadConfig c_sq{2048, 6, 8.5f, 1.0f, true};
        c_sq.mean_scale = 0.3f;
        c_sq.x_rms_hint = fake_x_rms.data();
        verify_config(d_w, d_x_sink, d_inv_T, d_err, d_emb, ref_sink, T, n_valid, 1, 0.0f, c_sq,
                      "smoothquant mean_scale=0.3 P=K xb=6 k=1", stream);

        // Item 2: Signed 5-bit k=2*h+l using v_dot8_i32_iu4 + v_bcnt_u32_b32 inline asm.
        kernels::RabitqHeadConfig c_d8{1024, 5, 8.5f, 1.0f, true};
        c_d8.use_dot8_k5 = true;
        c_d8.mean_scale = 0.0f;
        verify_config(d_w, d_x, d_inv_T, d_err, d_emb, ref, T, n_valid, 20, 0.0f, c_d8,
                      "dot8_k5 mean_scale=0.0 P=1024 k=20", stream);

        kernels::RabitqHeadConfig c_d8_ms{1024, 5, 8.5f, 1.0f, true};
        c_d8_ms.use_dot8_k5 = true;
        c_d8_ms.mean_scale = 0.3f;
        verify_config(d_w, d_x, d_inv_T, d_err, d_emb, ref, T, n_valid, 1, 0.0f, c_d8_ms,
                      "dot8_k5 mean_scale=0.3 P=1024 k=1", stream);

        kernels::RabitqHeadConfig c_d8_pk{2048, 5, 8.5f, 1.0f, true};
        c_d8_pk.use_dot8_k5 = true;
        c_d8_pk.mean_scale = 0.3f;
        c_d8_pk.sub_R = 64;
        c_d8_pk.sub_hi = 64;
        c_d8_pk.sub_e_bf16 = E_bf16.data();
        verify_config(d_w, d_x, d_inv_T, d_err, d_emb, ref, T, n_valid, 1, 0.0f, c_d8_pk,
                      "dot8_k5 sub_q8 R=64 P=K k=1", stream);
    }

    // Test solo (T=1) == batch (T=8) bit-identity of top-20 candidates (XB=4).
    kernels::RabitqHead h = kernels::build_rabitq_head(d_w.view(), {1024, 4, 8.5f, 1.0f, true, 0.0f, false}, 8);
    const size_t ws_b = kernels::rabitq_workspace_bytes(T, h.N_pad, h.K, h.x_bits, kernels::kRabitqDefaultSurv0Cap,
                                                      kernels::kRabitqDefaultSurv1Cap, kernels::kRabitqDefaultSurv2Cap,
                                                      h.sub_R, h.sub_lo);
    DeviceBuffer<uint8_t> d_ws(ws_b, "det_ws");
    DeviceBuffer<kernels::LogitCand> d_batch(static_cast<size_t>(T * kernels::kLogitCands), "det_batch");
    DeviceBuffer<uint32_t> d_bnan(static_cast<size_t>(T), "det_bnan");
    kernels::rabitq_head_forward(d_x.get(), h, d_w.view(), T, n_valid, 20, 0.0f, d_inv_T.get(), d_err.get(),
                                 d_err.get() + 3, d_err.get() + 6, d_emb.get(), d_batch.get(), d_bnan.get(), nullptr,
                                 d_ws.get(), ws_b, stream);
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync batch det");
    const auto h_batch = d_batch.to_host();
    for (int64_t t = 0; t < T; ++t) {
        DeviceBuffer<kernels::LogitCand> d_solo(kernels::kLogitCands, "det_solo");
        DeviceBuffer<uint32_t> d_snan(1, "det_snan");
        kernels::rabitq_head_forward(d_x.get() + t * K, h, d_w.view(), 1, n_valid, 20, 0.0f, d_inv_T.get() + t,
                                     d_err.get(), d_err.get() + 3, d_err.get() + 6, d_emb.get(), d_solo.get(),
                                     d_snan.get(), nullptr, d_ws.get(), ws_b, stream);
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync solo det");
        const auto h_solo = d_solo.to_host();
        for (int r = 0; r < kernels::kLogitCands; ++r) {
            const auto &sb = h_batch[static_cast<size_t>(t * kernels::kLogitCands + r)];
            const auto &ss = h_solo[static_cast<size_t>(r)];
            FAF_CHECK(sb.id == ss.id && float_bits_eq(sb.v, ss.v), "solo!=batch t=", t, " r=", r);
        }
    }
    std::cout << "  PASS solo(T=1) == batch(T=8) bit-identity\n";

    // Test zero input vector (x == 0): must NOT set false NaN flag.
    {
        std::vector<uint16_t> x_zero(static_cast<size_t>(K), 0);
        DeviceBuffer<uint16_t> d_xz = DeviceBuffer<uint16_t>::from_host(x_zero, "zero_x");
        DeviceBuffer<kernels::LogitCand> d_zc(kernels::kLogitCands, "zero_c");
        DeviceBuffer<uint32_t> d_zn(1, "zero_n");
        DeviceBuffer<float> d_zu(1, "zero_u");
        kernels::rabitq_head_forward(d_xz.get(), h, d_w.view(), 1, n_valid, 1, 0.0f, d_inv_T.get(), d_err.get(),
                                     d_err.get() + 3, d_err.get() + 6, d_emb.get(), d_zc.get(), d_zn.get(), nullptr,
                                     d_ws.get(), ws_b, stream, d_zu.get());
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync zero");
        FAF_CHECK(d_zn.to_host()[0] == 0, "zero input falsely flagged as NaN");
        std::cout << "  PASS finite x==0 produces nan==0\n";
    }

    // Test seed_clamp_k + widened margin (Rank 2) & MR=16 (Rank 1) & flat-row u_miss & K=3072 KS=2 parity!
    {
        kernels::RabitqHeadConfig c_clamp{2048, 6, 8.5f, 1.0f, true, 0.0f, false};
        kernels::RabitqHead hc = kernels::build_rabitq_head(d_w.view(), c_clamp, 8);
        const int64_t T16 = 16;
        std::vector<uint16_t> x16(static_cast<size_t>(T16 * K));
        for (int64_t i = 0; i < T16; ++i) {
            std::copy_n(x_bf16.data() + (i % T) * K, K, x16.data() + i * K);
        }
        DeviceBuffer<uint16_t> d_x16 = DeviceBuffer<uint16_t>::from_host(x16, "x16");
        const size_t ws16_b = kernels::rabitq_workspace_bytes(T16, hc.N_pad, hc.K, hc.x_bits);
        DeviceBuffer<uint8_t> d_ws16(ws16_b, "ws16");
        DeviceBuffer<kernels::LogitCand> d_c16(static_cast<size_t>(T16 * kernels::kLogitCands), "c16");
        DeviceBuffer<uint32_t> d_n16(static_cast<size_t>(T16), "n16");
        DeviceBuffer<float> d_u16(static_cast<size_t>(T16), "u16");
        kernels::rabitq_head_forward(d_x16.get(), hc, d_w.view(), T16, n_valid, 1, -5.5f, nullptr, nullptr, nullptr,
                                     nullptr, nullptr, d_c16.get(), d_n16.get(), nullptr, d_ws16.get(), ws16_b,
                                     stream, d_u16.get(), nullptr, kernels::kRabitqDefaultSurv0Cap,
                                     kernels::kRabitqDefaultSurv1Cap, kernels::kRabitqDefaultSurv2Cap,
                                     /*seed_clamp_k=*/24);
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync mr16 clamp");
        const auto h_c16 = d_c16.to_host();
        const auto h_n16 = d_n16.to_host();
        const auto h_u16 = d_u16.to_host();
        for (int64_t i = 0; i < T16; ++i) {
            FAF_CHECK(h_n16[static_cast<size_t>(i)] == 0 && std::isfinite(h_u16[static_cast<size_t>(i)]),
                      "MR16/clamp failed row ", i);
            const auto &got0 = h_c16[static_cast<size_t>(i * kernels::kLogitCands)];
            const auto &exp0 = ref.cands[static_cast<size_t>((i % T) * kernels::kLogitCands)];
            FAF_CHECK(got0.id == exp0.id && float_bits_eq(got0.v, exp0.v),
                      "MR16/clamp argmax mismatch row ", i);
        }
        // Flat high-entropy row with seed_clamp_k=24:
        //  (a) margin=-5.5f overflows surv2_cap=4096 on pure i.i.d. noise -> MUST fail closed with u_flat=+INF (nan==0).
        //  (b) row 0 with margin=-500.0f forces seed_clamp_k=24 clamp -> MUST return finite u_flat and satisfy
        //      ref.logits[id] <= u_flat (0-ULP) across all unkept valid rows.
        std::mt19937 frng(314159);
        std::normal_distribution<float> fnd(0.0f, 0.25f);
        std::vector<uint16_t> xf(static_cast<size_t>(K));
        for (auto &v : xf) v = faf::f32_to_bf16_bits(fnd(frng));
        DeviceBuffer<uint16_t> d_xf = DeviceBuffer<uint16_t>::from_host(xf, "xf");
        DeviceBuffer<kernels::LogitCand> d_cf(kernels::kLogitCands, "cf");
        DeviceBuffer<uint32_t> d_nf(1, "nf");
        DeviceBuffer<float> d_uf(1, "uf");
        const auto slf = kernels::rabitq_shortlist(d_ws16.get(), 1, hc.N_pad, hc.K, hc.x_bits);
        // (a) overflow fail-closed (use explicit cap=4096 so this flat input reliably exercises overflow)
        constexpr int32_t kOvCap = 4096;
        const auto slf_ov = kernels::rabitq_shortlist(d_ws16.get(), 1, hc.N_pad, hc.K, hc.x_bits,
                                                      kernels::kRabitqDefaultSurv0Cap, kernels::kRabitqDefaultSurv1Cap,
                                                      kOvCap);
        kernels::rabitq_head_forward(d_xf.get(), hc, d_w.view(), 1, n_valid, 1, -5.5f, nullptr, nullptr, nullptr,
                                     nullptr, nullptr, d_cf.get(), d_nf.get(), nullptr, d_ws16.get(), ws16_b,
                                     stream, d_uf.get(), nullptr, kernels::kRabitqDefaultSurv0Cap,
                                     kernels::kRabitqDefaultSurv1Cap, kOvCap,
                                     /*seed_clamp_k=*/24);
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync flat clamp overflow");
        int32_t cnt_ov = 0;
        FAF_HIP_CHECK(hipMemcpy(&cnt_ov, slf_ov.cnt, sizeof(int32_t), hipMemcpyDeviceToHost), "copy flat ov cnt");
        FAF_CHECK(d_nf.to_host()[0] == 0 && d_uf.to_host()[0] == std::numeric_limits<float>::infinity() &&
                      cnt_ov > kOvCap,
                  "flat clamp -5.5 expected fail-closed overflow, got u=", d_uf.to_host()[0], " cnt=", cnt_ov);
        // (b) non-overflowing row 0 with margin=-500.0f (forces seed_clamp_k=24 to actually clamp thr_key!).
        kernels::rabitq_head_forward(d_x.get(), hc, d_w.view(), 1, n_valid, 1, -500.0f, nullptr, nullptr, nullptr,
                                     nullptr, nullptr, d_cf.get(), d_nf.get(), nullptr, d_ws16.get(), ws16_b,
                                     stream, d_uf.get(), nullptr, kernels::kRabitqDefaultSurv0Cap,
                                     kernels::kRabitqDefaultSurv1Cap, kernels::kRabitqDefaultSurv2Cap,
                                     /*seed_clamp_k=*/24);
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync clamp row0");
        const float u_flat = d_uf.to_host()[0];
        FAF_CHECK(d_nf.to_host()[0] == 0 && std::isfinite(u_flat), "clamp row0 nan/inf u=", u_flat);
        int32_t cnt_f = 0;
        FAF_HIP_CHECK(hipMemcpy(&cnt_f, slf.cnt, sizeof(int32_t), hipMemcpyDeviceToHost), "copy clamp cnt");
        FAF_CHECK(cnt_f > 0 && cnt_f <= kernels::kRabitqDefaultSurv2Cap, "clamp row0 bad cnt=", cnt_f);
        std::vector<int32_t> ids_f(static_cast<size_t>(cnt_f));
        FAF_HIP_CHECK(hipMemcpy(ids_f.data(), slf.ids, static_cast<size_t>(cnt_f) * sizeof(int32_t),
                                hipMemcpyDeviceToHost),
                      "copy clamp ids");
        std::vector<uint8_t> kept_f(static_cast<size_t>(n_valid), 0);
        for (int32_t id : ids_f) {
            if (id >= 0 && id < n_valid) kept_f[static_cast<size_t>(id)] = 1;
        }
        for (int64_t id = 0; id < n_valid; ++id) {
            if (!kept_f[static_cast<size_t>(id)]) {
                FAF_CHECK(ref.logits[static_cast<size_t>(id)] <= u_flat, "clamp row0 u_miss violated id=", id,
                          " v=", ref.logits[static_cast<size_t>(id)], " u=", u_flat);
            }
        }
        std::cout << "  PASS MR=16 + seed_clamp_k=24 exact argmax + overflow & clamped u_miss (ov_cnt=" << cnt_ov
                  << ", cnt=" << cnt_f << ")\n";

        // K = 3072 (KS = 2 split-K exact parity between seed_exact_thr and stage3_q8_exact).
        const int64_t K3 = 3072, N3 = 8192, nv3 = 8000, T3 = 4;
        std::mt19937 rng3(99);
        std::normal_distribution<float> nd3(0.0f, 1.0f);
        std::vector<float> wf3(static_cast<size_t>(N3 * K3));
        for (auto &v : wf3) v = nd3(rng3);
        const Q8Weight w_q8_3 = faf::quantize_q8(wf3.data(), N3, K3, 64);
        const Q8Device d_w3 = Q8Device::upload(w_q8_3, "test_rq_w3");
        std::vector<uint16_t> x3(static_cast<size_t>(T3 * K3));
        for (auto &v : x3) v = faf::f32_to_bf16_bits(nd3(rng3));
        // Non-orthonormal BF16 E (1.03x scaled rows) verifying exact E w_perp folding!
        std::vector<uint16_t> E3(static_cast<size_t>(64 * K3), 0);
        for (int64_t r = 0; r < 64; ++r) E3[static_cast<size_t>(r * K3 + r)] = faf::f32_to_bf16_bits(1.03f);
        DeviceBuffer<uint16_t> d_x3 = DeviceBuffer<uint16_t>::from_host(x3, "x3");
        DeviceBuffer<float> d_inv3(T3, "inv3");
        std::vector<float> h_inv3(T3, 1.0f);
        FAF_HIP_CHECK(hipMemcpy(d_inv3.get(), h_inv3.data(), T3 * 4, hipMemcpyHostToDevice), "inv3");
        DeviceBuffer<uint32_t> d_err3(16, "err3");
        FAF_HIP_CHECK(hipMemset(d_err3.get(), 0, 16 * 4), "zero err3");
        std::vector<kernels::EmbeddingError> h_emb3(1);
        std::memset(h_emb3.data(), 0, sizeof(kernels::EmbeddingError));
        DeviceBuffer<kernels::EmbeddingError> d_emb3 = DeviceBuffer<kernels::EmbeddingError>::from_host(h_emb3, "emb3");
        TestRefs ref3 = run_full_q8_ref(d_x3, d_w3, T3, nv3, d_inv3, d_err3, d_emb3, stream);
        kernels::RabitqHeadConfig c3{K3, 6, 8.5f, 1.0f, true};
        c3.sub_R = 64;
        c3.sub_hi = 64;
        c3.sub_e_bf16 = E3.data();
        verify_config(d_w3, d_x3, d_inv3, d_err3, d_emb3, ref3, T3, nv3, 1, 0.0f, c3,
                      "K=3072 KS=2 seed parity + non-ortho E_bf16", stream);
    }

    // Test NaN propagation and fail-closed survivor cap overflow (u_miss == +inf).
    std::vector<uint16_t> x_nan = x_bf16;
    x_nan[static_cast<size_t>(1 * K + 42)] = 0x7FC0;  // quiet NaN in BF16 for row 1
    DeviceBuffer<uint16_t> d_x_nan = DeviceBuffer<uint16_t>::from_host(x_nan, "nan_x");
    DeviceBuffer<float> d_u(static_cast<size_t>(T), "nan_u");
    DeviceBuffer<uint32_t> d_nn(static_cast<size_t>(T), "nan_flag");
    kernels::rabitq_head_forward(d_x_nan.get(), h, d_w.view(), T, n_valid, 1, 0.0f, d_inv_T.get(), d_err.get(),
                                 d_err.get() + 3, d_err.get() + 6, d_emb.get(), d_batch.get(), d_nn.get(), nullptr,
                                 d_ws.get(), ws_b, stream, d_u.get());
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync nan");
    const auto h_nn = d_nn.to_host();
    const auto h_nu = d_u.to_host();
    FAF_CHECK(h_nn[1] == 1 && h_nu[1] == INFINITY, "NaN row did not fail closed");
    FAF_CHECK(h_nn[0] == 0 && h_nu[0] != INFINITY, "Healthy row poisoned by NaN sibling");
    std::cout << "  PASS NaN isolation & fail-closed\n";

    // Force survivor-cap overflow with surv0_cap=4.
    const size_t ovf_ws_b = kernels::rabitq_workspace_bytes(1, h.N_pad, h.K, h.x_bits, 4, 4, 4);
    DeviceBuffer<uint8_t> d_ows(ovf_ws_b, "ovf_ws");
    DeviceBuffer<float> d_ou(1, "ovf_u");
    kernels::rabitq_head_forward(d_x.get(), h, d_w.view(), 1, n_valid, 1, -10.0f, d_inv_T.get(), d_err.get(),
                                 d_err.get() + 3, d_err.get() + 6, d_emb.get(), d_batch.get(), d_nn.get(), nullptr,
                                 d_ows.get(), ovf_ws_b, stream, d_ou.get(), nullptr, 4, 4, 4);
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync ovf");
    const auto h_ou = d_ou.to_host();
    FAF_CHECK(h_ou[0] == INFINITY, "overflow did not set u_miss = +INFINITY (got ", h_ou[0], ")");
    std::cout << "  PASS survivor-cap overflow fail-closed\n";
}

}  // namespace

int main() {
    hipStream_t stream{};
    FAF_HIP_CHECK(hipStreamCreate(&stream), "create stream");
    test_rotation_orthogonality();
    test_subspace_check();
    test_correctness_and_edge_cases(stream);
    FAF_HIP_CHECK(hipStreamDestroy(stream), "destroy stream");
    std::cout << "[test_rabitq_head] ALL TESTS PASSED\n";
    return 0;
}
