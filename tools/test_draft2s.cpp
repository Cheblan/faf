#include "common/bf16.hpp"
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "formats/q4.hpp"
#include "formats/q8.hpp"
#include "kernels/draft2s.hpp"
#include "kernels/linear_q8.hpp"
#include "kernels/logits_topk.hpp"
#include "kernels/mtp_pick.hpp"
#include "kernels/types.hpp"
#include "runtime/act_pca.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/mtp_inputs.hpp"
#include "runtime/q4_device.hpp"
#include "runtime/q8_device.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sys/stat.h>
#include <unistd.h>
#include <limits>
#include <random>
#include <utility>
#include <vector>

using faf::DeviceBuffer;
using faf::Q4Device;
using faf::Q4Weight;
using faf::Q8Device;
using faf::Q8Weight;
namespace kernels = faf::kernels;

namespace {

void test_act_pca() {
    std::cout << "[test_act_pca] verifying low-rank orthonormal basis & cache...\n";
    constexpr int64_t N = 640, K = 2560, R = 512, TrueRank = 16;
    std::mt19937_64 rng(42);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    // Build TrueRank random orthonormal vectors A [TrueRank, K]
    std::vector<double> A((size_t)(TrueRank * K));
    for (int64_t r = 0; r < TrueRank; ++r) {
        double *ap = A.data() + r * K;
        for (int64_t k = 0; k < K; ++k) ap[k] = gauss(rng);
        for (int64_t p = 0; p < r; ++p) {
            const double *pp = A.data() + p * K;
            double dot = 0.0;
            for (int64_t k = 0; k < K; ++k) dot += ap[k] * pp[k];
            for (int64_t k = 0; k < K; ++k) ap[k] -= dot * pp[k];
        }
        double n2 = 0.0;
        for (int64_t k = 0; k < K; ++k) n2 += ap[k] * ap[k];
        const double inv = 1.0 / std::sqrt(n2);
        for (int64_t k = 0; k < K; ++k) ap[k] *= inv;
    }

    // U = Z @ A + tiny noise
    std::vector<uint16_t> U_bf16((size_t)(N * K));
    for (int64_t i = 0; i < N; ++i) {
        std::vector<double> coef((size_t)TrueRank);
        for (int64_t r = 0; r < TrueRank; ++r) coef[(size_t)r] = 3.0 * gauss(rng);
        for (int64_t k = 0; k < K; ++k) {
            double v = 0.01 * gauss(rng);
            for (int64_t r = 0; r < TrueRank; ++r) v += coef[(size_t)r] * A[(size_t)(r * K + k)];
            U_bf16[(size_t)(i * K + k)] = faf::f32_to_bf16_bits((float)v);
        }
    }

    const std::vector<uint16_t> E_bf16 = faf::compute_act_pca_basis_bf16(U_bf16.data(), N, K, R);
    FAF_CHECK((int64_t)E_bf16.size() == R * K, "bad E_bf16 size");

    // Check orthonormality ||E E^T - I||_max < 2e-2 (BF16 quantization tolerance over K=2560)
    double max_err = 0.0;
    for (int64_t i = 0; i < 64; ++i) {
        for (int64_t j = 0; j < 64; ++j) {
            double dot = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                dot += (double)faf::bf16_bits_to_f32(E_bf16[(size_t)(i * K + k)]) *
                       (double)faf::bf16_bits_to_f32(E_bf16[(size_t)(j * K + k)]);
            }
            const double tgt = (i == j) ? 1.0 : 0.0;
            max_err = std::max(max_err, std::abs(dot - tgt));
        }
    }
    FAF_CHECK(max_err < 2e-2, "E orthonormality max_err = ", max_err);

    // Check captured variance of U > 99%
    double tot_e = 0.0, cap_e = 0.0;
    for (int64_t i = 0; i < 64; ++i) {
        std::vector<double> u((size_t)K);
        for (int64_t k = 0; k < K; ++k) {
            u[(size_t)k] = (double)faf::bf16_bits_to_f32(U_bf16[(size_t)(i * K + k)]);
            tot_e += u[(size_t)k] * u[(size_t)k];
        }
        for (int64_t r = 0; r < TrueRank; ++r) {
            double dot = 0.0;
            for (int64_t k = 0; k < K; ++k) dot += u[(size_t)k] * (double)faf::bf16_bits_to_f32(E_bf16[(size_t)(r * K + k)]);
            cap_e += dot * dot;
        }
    }
    const double frac = cap_e / tot_e;
    FAF_CHECK(frac > 0.99, "captured energy fraction too low: ", frac);

    // Cache roundtrip test
    const std::string cpath = "/tmp/test_act_pca_cache.bin";
    faf::save_act_pca_cache(cpath, "test_fp_v1", R, K, E_bf16);
    std::vector<uint16_t> loaded;
    FAF_CHECK(faf::load_act_pca_cache(cpath, "test_fp_v1", R, K, loaded) && loaded == E_bf16,
                "cache roundtrip failed");
    FAF_CHECK(!faf::load_act_pca_cache(cpath, "wrong_fp", R, K, loaded), "cache fingerprint mismatch failed");
    std::remove(cpath.c_str());

    // Portable SPCA v3 fingerprint + <weights_dir>/calibration/ layout + fail-fast write-probe tests
    namespace fs = std::filesystem;
    const fs::path base = fs::temp_directory_path() / ("faf_calib_test_" + std::to_string((long long)::getpid()));
    fs::remove_all(base);
    const fs::path dir_a = base / "a", dir_b = base / "b", ro_dir = base / "ro", fb_dir = base / "fb";
    fs::create_directories(dir_a);
    fs::create_directories(dir_b);
    fs::create_directories(ro_dir / "calibration");
    fs::create_directories(fb_dir);
    auto write_fake_faf = [](const fs::path &p, uint64_t hdr_hash, uint8_t pad_byte) {
        std::vector<uint8_t> buf(256, pad_byte);
        std::memcpy(buf.data(), "FASTASFK", 8);
        std::memcpy(buf.data() + 48, &hdr_hash, 8);
        std::ofstream os(p, std::ios::binary);
        os.write(reinterpret_cast<const char *>(buf.data()), (std::streamsize)buf.size());
    };
    const fs::path wa = dir_a / "weights.faf", wb = dir_b / "other_name.faf", wc = dir_b / "diff.faf";
    write_fake_faf(wa, 0x123456789ABCDEF0ULL, 0xAA);
    write_fake_faf(wb, 0x123456789ABCDEF0ULL, 0xAA);
    write_fake_faf(wc, 0x0FEDCBA987654321ULL, 0xAA);
    const std::string fp_a = faf::compute_act_pca_fingerprint(wa.string(), "m", "tag_v3");
    const std::string fp_b = faf::compute_act_pca_fingerprint(wb.string(), "m", "tag_v3");
    const std::string fp_c = faf::compute_act_pca_fingerprint(wc.string(), "m", "tag_v3");
    const std::string fp_tag = faf::compute_act_pca_fingerprint(wa.string(), "m", "tag_v4");
    FAF_CHECK(fp_a == fp_b, "portable PCA fingerprint must ignore path/filename");
    FAF_CHECK(fp_a != fp_c && fp_a != fp_tag, "portable PCA fingerprint must reflect hash and tag");

    const std::string p_prim = faf::calibration_primary_path(wa.string(), "draft2s_pca_r1024.bin");
    FAF_CHECK(p_prim == (dir_a / "calibration" / "draft2s_pca_r1024.bin").string(), "primary calibration path");
    FAF_CHECK(faf::select_writable_calibration_path(p_prim, "", "test") == p_prim, "creates calibration/ dir");
    FAF_CHECK(fs::is_directory(dir_a / "calibration"), "calibration/ dir must exist after probe");
    for (const auto &ent : fs::directory_iterator(dir_a / "calibration")) {
        FAF_CHECK(ent.path().string().find(".write_probe.") == std::string::npos, "write probe file leaked");
    }

    // Read-only dir with stale cache must fall back to writable fallback dir, and fail fast without one.
    if (::geteuid() != 0) {
        const fs::path ro_cal = ro_dir / "calibration" / "draft2s_pca_r1024.bin";
        FAF_CHECK(faf::save_act_pca_cache(ro_cal.string(), "stale_fp", R, K, E_bf16), "seed ro cache");
        ::chmod((ro_dir / "calibration").c_str(), 0555);
        std::vector<uint16_t> ro_hit;
        FAF_CHECK(faf::load_act_pca_cache(ro_cal.string(), "stale_fp", R, K, ro_hit), "ro valid hit readable");
        FAF_CHECK(faf::has_valid_act_pca_cache(ro_cal.string(), "stale_fp", R), "header-only hit must pass");
        FAF_CHECK(!faf::has_valid_act_pca_cache(ro_cal.string(), fp_a, R), "header-only stale fp rejected");
        FAF_CHECK(!faf::has_valid_act_pca_cache(ro_cal.string(), "stale_fp", R + 1), "header-only wrong R rejected");
        FAF_CHECK(!faf::load_act_pca_cache(ro_cal.string(), fp_a, R, K, ro_hit), "ro stale file rejected");
        const std::string fb_path =
            faf::calibration_fallback_path((ro_dir / "weights.faf").string(), "draft2s_pca_r1024.bin", fb_dir.string());
        FAF_CHECK(faf::select_writable_calibration_path(ro_cal.string(), fb_path, "test") == fb_path,
                  "stale ro primary must fall back to writable fallback");
        // Flat directory with multiple models must get distinct fallback paths.
        const std::string fb_other =
            faf::calibration_fallback_path((ro_dir / "other.faf").string(), "draft2s_pca_r1024.bin", fb_dir.string());
        FAF_CHECK(fb_path != fb_other, "flat dir models must not collide in fallback cache");
        const std::string prim_m1 = faf::calibration_primary_path((dir_a / "qwen38.faf").string(), "qwen38.faf.pca_r1024.bin");
        const std::string prim_m2 = faf::calibration_primary_path((dir_a / "qwen4.faf").string(), "qwen4.faf.pca_r1024.bin");
        FAF_CHECK(prim_m1 != prim_m2, "flat dir models must not collide in primary calibration/");
        bool threw = false;
        try {
            (void)faf::select_writable_calibration_path(ro_cal.string(), "", "test");
        } catch (const std::exception &) {
            threw = true;
        }
        FAF_CHECK(threw, "ro primary with no fallback must fail fast");
        ::chmod((ro_dir / "calibration").c_str(), 0755);
    }
    fs::remove_all(base);

    std::cout << "  PASS (max_ortho_err=" << max_err << ", captured_var=" << frac << ")\n";
}

void test_draft2s_gpu(hipStream_t stream) {
    std::cout << "[test_draft2s_gpu] verifying exact Q8 gather, row_map, batching, and NaN handling...\n";
    constexpr int64_t N_full = 4096, K = 2560, G = 64, R = 256, T = 4;
    std::mt19937_64 rng(12345);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    // Generate low-rank W_f32 [N_full, K] in span of first R=256 PCA axes so P_q4 preview is sharp & deterministic
    std::vector<float> W_f32((size_t)(N_full * K), 0.0f);
    std::vector<float> x_f32((size_t)(T * K), 0.0f);
    std::vector<uint16_t> x_bf16((size_t)(T * K));
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t k = 0; k < R; ++k) x_f32[(size_t)(t * K + k)] = gauss(rng);
        for (int64_t k = 0; k < K; ++k) x_bf16[(size_t)(t * K + k)] = faf::f32_to_bf16_bits(x_f32[(size_t)(t * K + k)]);
    }
    for (int64_t n = 0; n < N_full; ++n) {
        for (int64_t k = 0; k < R; ++k) W_f32[(size_t)(n * K + k)] = 0.25f * gauss(rng);
    }

    Q8Weight w_q8 = faf::quantize_q8(W_f32.data(), N_full, K, G);
    Q8Device d_w_q8 = Q8Device::upload(w_q8, "test_w_q8");

    // Subset row_map (2048 rows, non-contiguous stride-2 / shuffled)
    std::vector<int32_t> row_map(2048);
    for (int64_t i = 0; i < 2048; ++i) row_map[(size_t)i] = (int32_t)(i * 2 + (i & 1));
    Q8Weight sub_q8{2048, K, G, {}, {}, {}};
    sub_q8.q.resize((size_t)(2048 * K));
    sub_q8.scale.resize((size_t)(2048 * (K / G)));
    sub_q8.minv.resize(sub_q8.scale.size());
    for (int64_t i = 0; i < 2048; ++i) {
        const int64_t src = row_map[(size_t)i];
        std::memcpy(&sub_q8.q[(size_t)(i * K)], &w_q8.q[(size_t)(src * K)], (size_t)K);
        std::memcpy(&sub_q8.scale[(size_t)(i * (K / G))], &w_q8.scale[(size_t)(src * (K / G))], (size_t)(K / G) * 2);
        std::memcpy(&sub_q8.minv[(size_t)(i * (K / G))], &w_q8.minv[(size_t)(src * (K / G))], (size_t)(K / G) * 2);
    }
    Q8Device d_sub_q8 = Q8Device::upload(sub_q8, "test_sub_q8");

    // Identity E [R, K] on first R coords (captures 100% of W & x)
    std::vector<uint16_t> E_bf16((size_t)(R * K), 0);
    for (int64_t r = 0; r < R; ++r) E_bf16[(size_t)(r * K + r)] = faf::f32_to_bf16_bits(1.0f);
    DeviceBuffer<uint16_t> d_E = DeviceBuffer<uint16_t>::from_host(E_bf16, "test_E");

    std::vector<float> P_sub_f32((size_t)(2048 * R));
    for (int64_t i = 0; i < 2048; ++i) {
        const int64_t src = row_map[(size_t)i];
        std::memcpy(&P_sub_f32[(size_t)(i * R)], &W_f32[(size_t)(src * K)], (size_t)R * sizeof(float));
    }
    Q4Weight P_sub_q4 = faf::quantize_q4(P_sub_f32.data(), 2048, R, G);
    Q4Device d_P_sub = Q4Device::upload(P_sub_q4, "test_P_sub");
    DeviceBuffer<int32_t> d_map = DeviceBuffer<int32_t>::from_host(row_map, "test_map");

    DeviceBuffer<uint16_t> d_x = DeviceBuffer<uint16_t>::from_host(x_bf16, "test_x");
    const std::vector<float> inv_T = {1.0f, 1.0f / 0.6f, 1.0f, 1.0f / 0.8f};
    struct Run { int32_t token_id; float inv_T; };
    std::vector<Run> runs;
    for (int32_t r = 0; r < T; ++r) runs.push_back({42 + r, inv_T[r]});
    DeviceBuffer<int32_t> inputs(2 * T, "test_inputs");
    faf::PinnedHostBuffer staging(2 * T * sizeof(int32_t), "test_input_staging");
    const float *d_inv_T = faf::upload_mtp_inputs(runs, true, staging, inputs, stream);
    DeviceBuffer<uint32_t> d_err(16, "test_err");
    FAF_HIP_CHECK(hipMemset(d_err.get(), 0, 16 * 4), "zero err");

    // Reference Q8 forward on sub_q8
    DeviceBuffer<float> d_logits((size_t)(T * 2048), "ref_logits");
    DeviceBuffer<kernels::LogitCand> d_ref_cands((size_t)(T * kernels::kLogitCands), "ref_cands");
    DeviceBuffer<uint32_t> d_ref_nan((size_t)T, "ref_nan");
    const size_t tws_bytes = kernels::logits_topk_workspace_bytes(T, 2048);
    DeviceBuffer<uint8_t> d_tws(tws_bytes, "ref_tws");
    DeviceBuffer<kernels::MtpPick> d_ref_picks((size_t)T, "ref_picks");

    kernels::linear_q8(d_x.get(), d_sub_q8.view(), d_logits.get(), T, kernels::Act::BF16, kernels::Act::F32, stream);
    kernels::logits_topk(d_logits.get(), T, 2048, 2048, d_ref_cands.get(), d_ref_nan.get(), d_tws.get(), tws_bytes, stream);
    for (int64_t r = 0; r < T; ++r) {
        kernels::mtp_pick(d_logits.get() + r * 2048, 2048, inv_T[(size_t)r], d_err.get(), d_err.get() + 3, d_err.get() + 6,
                          reinterpret_cast<const kernels::EmbeddingError *>(d_err.get() + 9), d_ref_picks.get() + r,
                          stream);
    }

    // 2-Stage forward
    const size_t ws_bytes = kernels::draft2s_workspace_bytes(T, N_full, R, 1024);
    DeviceBuffer<uint8_t> d_ws(ws_bytes, "d2s_ws");
    DeviceBuffer<kernels::LogitCand> d_2s_cands((size_t)(T * kernels::kLogitCands), "d2s_cands");
    DeviceBuffer<uint32_t> d_2s_nan((size_t)T, "d2s_nan");
    DeviceBuffer<kernels::MtpPick> d_2s_picks((size_t)T, "d2s_picks");

    kernels::Draft2SParams params{d_E.get(), d_P_sub.view(), d_w_q8.view(), d_map.get(), R, 2048, 512, 1024};
    kernels::draft2s_forward(d_x.get(), params, T, 2048, d_inv_T, d_err.get(), d_err.get() + 3, d_err.get() + 6,
                             reinterpret_cast<const kernels::EmbeddingError *>(d_err.get() + 9), d_2s_cands.get(),
                             d_2s_nan.get(), d_2s_picks.get(), d_ws.get(), ws_bytes, stream);

    std::vector<kernels::LogitCand> ref_c((size_t)(T * kernels::kLogitCands)), d2s_c((size_t)(T * kernels::kLogitCands));
    std::vector<kernels::MtpPick> ref_p((size_t)T), d2s_p((size_t)T);
    std::vector<uint32_t> d2s_nan((size_t)T);
    FAF_HIP_CHECK(hipMemcpyAsync(ref_c.data(), d_ref_cands.get(), ref_c.size() * sizeof(kernels::LogitCand),
                                   hipMemcpyDeviceToHost, stream), "copy ref_c");
    FAF_HIP_CHECK(hipMemcpyAsync(d2s_c.data(), d_2s_cands.get(), d2s_c.size() * sizeof(kernels::LogitCand),
                                   hipMemcpyDeviceToHost, stream), "copy d2s_c");
    FAF_HIP_CHECK(hipMemcpyAsync(ref_p.data(), d_ref_picks.get(), ref_p.size() * sizeof(kernels::MtpPick),
                                   hipMemcpyDeviceToHost, stream), "copy ref_p");
    FAF_HIP_CHECK(hipMemcpyAsync(d2s_p.data(), d_2s_picks.get(), d2s_p.size() * sizeof(kernels::MtpPick),
                                   hipMemcpyDeviceToHost, stream), "copy d2s_p");
    FAF_HIP_CHECK(hipMemcpyAsync(d2s_nan.data(), d_2s_nan.get(), d2s_nan.size() * 4, hipMemcpyDeviceToHost, stream),
                    "copy d2s_nan");
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync test_draft2s_gpu");

    const auto packed = inputs.to_host();
    FAF_CHECK(std::memcmp(packed.data() + T, inv_T.data(), T * sizeof(float)) == 0, "inv_T bits differ");
    for (int64_t t = 0; t < T; ++t) {
        FAF_CHECK(packed[t] == runs[t].token_id, "token ID mismatch at row ", t);
        const int32_t ref_orig_best = row_map[(size_t)ref_p[(size_t)t].best];
        FAF_CHECK(d2s_nan[(size_t)t] == 0 && d2s_p[(size_t)t].nan == 0, "unexpected NaN at t=", t);
        FAF_CHECK(d2s_p[(size_t)t].best == ref_orig_best, "top1 mismatch t=", t, " got=", d2s_p[(size_t)t].best,
                    " want=", ref_orig_best);
        FAF_CHECK(std::abs(d2s_p[(size_t)t].best_v - ref_p[(size_t)t].best_v) < 1e-4f, "best_v mismatch t=", t);
        FAF_CHECK(std::abs(d2s_p[(size_t)t].second_v - ref_p[(size_t)t].second_v) < 1e-4f, "second_v mismatch t=", t);
        FAF_CHECK(std::abs(d2s_p[(size_t)t].p_top1 - ref_p[(size_t)t].p_top1) < 1e-2f, "p_top1 mismatch t=", t,
                    " got=", d2s_p[(size_t)t].p_top1, " want=", ref_p[(size_t)t].p_top1);
        for (int i = 0; i < 5; ++i) {
            const int32_t rc = row_map[(size_t)ref_c[(size_t)(t * kernels::kLogitCands + i)].id];
            const int32_t dc = d2s_c[(size_t)(t * kernels::kLogitCands + i)].id;
            FAF_CHECK(rc == dc, "cand mismatch at t=", t, " rank=", i, " got=", dc, " want=", rc);
        }
    }

    // NaN propagation check
    std::vector<uint16_t> x_nan((size_t)K, 0x7FC0u);  // BF16 QNaN
    DeviceBuffer<uint16_t> d_x_nan = DeviceBuffer<uint16_t>::from_host(x_nan, "test_x_nan");
    runs = {{91, 0.625f}};
    d_inv_T = faf::upload_mtp_inputs(runs, true, staging, inputs, stream);
    FAF_CHECK(d_inv_T == reinterpret_cast<const float *>(inputs.get() + 1), "stale temperature offset");
    kernels::draft2s_forward(d_x_nan.get(), params, 1, 2048, d_inv_T, d_err.get(), d_err.get() + 3,
                             d_err.get() + 6, reinterpret_cast<const kernels::EmbeddingError *>(d_err.get() + 9),
                             d_2s_cands.get(), d_2s_nan.get(), d_2s_picks.get(), d_ws.get(), ws_bytes, stream);
    uint32_t nan_flag = 0;
    kernels::MtpPick nan_pick{};
    FAF_HIP_CHECK(hipMemcpyAsync(&nan_flag, d_2s_nan.get(), 4, hipMemcpyDeviceToHost, stream), "nan flag");
    FAF_HIP_CHECK(hipMemcpyAsync(&nan_pick, d_2s_picks.get(), sizeof(nan_pick), hipMemcpyDeviceToHost, stream), "nan pick");
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync nan");
    FAF_CHECK(nan_flag == 1u && nan_pick.nan == 1u, "NaN propagation failed");
    const auto single = inputs.to_host();
    FAF_CHECK(single[0] == 91 && std::memcmp(&single[1], &runs[0].inv_T, sizeof(float)) == 0, "single input");
    runs = {{12, 1.f}};
    FAF_CHECK(!faf::upload_mtp_inputs(runs, false, staging, inputs, stream), "dense head got temperatures");
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync dense input");
    const auto dense = inputs.to_host();
    FAF_CHECK(dense[0] == 12 && dense[1] == single[1], "dense upload should touch IDs only");

    std::cout << "  PASS (T=1/4, row_map remap, p_top1, top-20, NaN)\n";
}

// mtp-vocab-filter auto: a head of all rows, the filter's first. A step over those must give the bytes of a head built
// from them alone, also as a stretch of a mixed batch; over all rows it must find the rows after them. p_top1 is
// compared with a tolerance: the shortlist is filled in atomic order, and its FP32 sum follows that order.
void test_draft2s_narrow_prefix(hipStream_t stream) {
    std::cout << "[test_draft2s_narrow_prefix] a narrow step against a head of the narrow rows alone...\n";
    constexpr int64_t N = 4096, K = 2560, G = 64, R = 512, V = 2051, T = 4;  // V: past the shortlist, inside a 16-row panel
    std::mt19937_64 rng(7);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::vector<int32_t> ids((size_t)N);
    for (int64_t i = 0; i < N; ++i) ids[(size_t)i] = (int32_t)i;
    std::shuffle(ids.begin(), ids.end(), rng);
    std::sort(ids.begin(), ids.begin() + V), std::sort(ids.begin() + V, ids.end());
    std::vector<float> W((size_t)(N * K), 0.0f), P((size_t)(N * R));
    for (int64_t n = 0; n < N; ++n)
        for (int64_t k = 0; k < R; ++k) W[(size_t)(n * K + k)] = 0.25f * gauss(rng);
    for (int64_t i = 0; i < N; ++i)
        std::memcpy(&P[(size_t)(i * R)], &W[(size_t)(ids[(size_t)i] * K)], (size_t)R * sizeof(float));
    std::vector<uint16_t> E((size_t)(R * K), 0), x((size_t)(T * K));
    for (int64_t r = 0; r < R; ++r) E[(size_t)(r * K + r)] = faf::f32_to_bf16_bits(1.0f);
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = faf::f32_to_bf16_bits(i % 97 == 0 ? 0.0f : i % 101 == 0 ? -0.0f : gauss(rng));

    Q8Device d_w = Q8Device::upload(faf::quantize_q8(W.data(), N, K, G), "prefix_w");
    Q4Device d_all = Q4Device::upload(faf::quantize_q4(P.data(), N, R, G), "prefix_all");
    Q4Device d_own = Q4Device::upload(faf::quantize_q4(P.data(), V, R, G), "prefix_own");
    auto d_E = DeviceBuffer<uint16_t>::from_host(E, "prefix_E");
    auto d_x = DeviceBuffer<uint16_t>::from_host(x, "prefix_x");
    auto d_map = DeviceBuffer<int32_t>::from_host(ids, "prefix_map");
    auto d_inv_T = DeviceBuffer<float>::from_host({1.0f, 1.0f / 0.6f, 1.0f, 1.25f}, "prefix_inv_T");
    DeviceBuffer<uint32_t> d_err(16, "prefix_err");
    FAF_HIP_CHECK(hipMemset(d_err.get(), 0, 16 * 4), "zero err");
    const size_t ws_bytes = kernels::draft2s_workspace_bytes(T, N, R, 1024);
    DeviceBuffer<uint8_t> d_ws(ws_bytes, "prefix_ws");

    struct Launch { int64_t t0, t1, v; };
    struct Out {
        std::vector<std::vector<uint8_t>> rows;  // all but p_top1
        std::vector<float> p_top1;
    };
    // The outputs of T rows, one launch per entry.
    const auto run = [&](const Q4Device &p, const std::vector<Launch> &launches) {
        DeviceBuffer<kernels::LogitCand> cands((size_t)(T * kernels::kLogitCands), "prefix_cands");
        DeviceBuffer<uint32_t> nan((size_t)T, "prefix_nan");
        DeviceBuffer<kernels::MtpPick> picks((size_t)T, "prefix_picks");
        FAF_HIP_CHECK(hipMemset(cands.get(), 0, cands.size() * sizeof(kernels::LogitCand)), "zero cands");
        FAF_HIP_CHECK(hipMemset(nan.get(), 0, nan.size() * sizeof(uint32_t)), "zero nan");
        FAF_HIP_CHECK(hipMemset(picks.get(), 0, picks.size() * sizeof(kernels::MtpPick)), "zero picks");
        FAF_HIP_CHECK(hipMemset(d_ws.get(), 0xA5, ws_bytes), "dirty workspace");
        for (const Launch &l : launches) {
            faf::Q4DeviceView view = p.view();
            view.N = l.v;
            const kernels::Draft2SParams params{d_E.get(), view, d_w.view(), d_map.get(), R, l.v, 512, 1024};
            kernels::draft2s_forward(d_x.get() + l.t0 * K, params, l.t1 - l.t0, l.v, d_inv_T.get() + l.t0, d_err.get(),
                                     d_err.get() + 3, d_err.get() + 6,
                                     reinterpret_cast<const kernels::EmbeddingError *>(d_err.get() + 9),
                                     cands.get() + l.t0 * kernels::kLogitCands, nan.get() + l.t0, picks.get() + l.t0,
                                     d_ws.get(), ws_bytes, stream);
        }
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync prefix");
        Out out{std::vector<std::vector<uint8_t>>((size_t)T), {}};
        const auto c = cands.to_host();
        const auto n = nan.to_host();
        auto p_host = picks.to_host();
        for (size_t t = 0; t < (size_t)T; ++t) {
            out.p_top1.push_back(std::exchange(p_host[t].p_top1, 0.0f));
            const auto put = [&](const void *s, size_t bytes) {
                out.rows[t].insert(out.rows[t].end(), (const uint8_t *)s, (const uint8_t *)s + bytes);
            };
            put(&c[t * kernels::kLogitCands], kernels::kLogitCands * sizeof(kernels::LogitCand));
            put(&n[t], sizeof(n[t])), put(&p_host[t], sizeof(p_host[t]));
        }
        return out;
    };
    const auto same = [](const Out &a, const Out &b, size_t t) {
        return a.rows[t] == b.rows[t] && std::abs(a.p_top1[t] - b.p_top1[t]) <= 1e-5f * std::abs(b.p_top1[t]);
    };
    const auto own = run(d_own, {{0, T, V}});
    const auto narrow = run(d_all, {{0, T, V}}), wide = run(d_all, {{0, T, N}});
    const auto mixed = run(d_all, {{0, 3, V}, {3, T, N}});
    for (size_t t = 0; t < (size_t)T; ++t) {
        FAF_CHECK(same(narrow, own, t), "row ", t, ": a narrow step differs from the narrow rows' own head");
        FAF_CHECK(wide.rows[t] != own.rows[t], "row ", t, ": the wide step found nothing new");
        FAF_CHECK(same(mixed, t < 3 ? own : wide, t), "mixed batch, row ", t);
    }
    std::cout << "  PASS\n";
}

}  // namespace

int main() {
    hipStream_t stream = nullptr;
    FAF_HIP_CHECK(hipStreamCreate(&stream), "stream create");
    test_act_pca();
    test_draft2s_gpu(stream);
    test_draft2s_narrow_prefix(stream);
    FAF_HIP_CHECK(hipStreamDestroy(stream), "stream destroy");
    std::cout << "ALL DRAFT2S TESTS PASSED.\n";
    return 0;
}
