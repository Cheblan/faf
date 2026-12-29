#include "common/bf16.hpp"
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "formats/faf.hpp"
#include "formats/q8.hpp"
#include "kernels/linear_q8.hpp"
#include "kernels/logits_topk.hpp"
#include "kernels/rabitq_head.hpp"
#include "kernels/types.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/q8_device.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using faf::DeviceBuffer;
using faf::Q8Device;
using faf::Q8Weight;
namespace kernels = faf::kernels;

namespace {

struct Args {
    std::string faf_path;
    int64_t N = 131072;
    int64_t K = 3072;
    int64_t G = 64;
    int64_t P = 0;
    int x_bits = 6;
    float z = 8.5f;
    float mag_tau = 1.0f;
    float margin = 0.0f;
    int32_t k_thr = 1;
    bool use_mean = true;
    bool use_col_scale = false;
    int warmup = 5;
    int iters = 25;
    std::vector<int> Ts = {1, 2, 4, 8, 16, 24, 32};
};

Args parse_args(int argc, char **argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        auto next = [&]() -> std::string {
            FAF_CHECK(i + 1 < argc, "missing value for ", s);
            return argv[++i];
        };
        if (s == "--faf") a.faf_path = next();
        else if (s == "--N") a.N = std::stoll(next());
        else if (s == "--K") a.K = std::stoll(next());
        else if (s == "--G") a.G = std::stoll(next());
        else if (s == "--P") a.P = std::stoll(next());
        else if (s == "--x-bits") a.x_bits = std::stoi(next());
        else if (s == "--z") a.z = std::stof(next());
        else if (s == "--mag-tau") a.mag_tau = std::stof(next());
        else if (s == "--margin") a.margin = std::stof(next());
        else if (s == "--k-thr") a.k_thr = std::stoi(next());
        else if (s == "--mean") a.use_mean = (next() != "0");
        else if (s == "--col-scale") a.use_col_scale = (next() != "0");
        else if (s == "--warmup") a.warmup = std::stoi(next());
        else if (s == "--iters") a.iters = std::stoi(next());
        else if (s == "--T") {
            a.Ts.clear();
            std::string list = next();
            size_t pos = 0;
            while (pos < list.size()) {
                size_t comma = list.find(',', pos);
                if (comma == std::string::npos) comma = list.size();
                a.Ts.push_back(std::stoi(list.substr(pos, comma - pos)));
                pos = comma + 1;
            }
        }
    }
    return a;
}

float time_ms(hipStream_t stream, int warmup, int iters, auto &&fn) {
    for (int i = 0; i < warmup; ++i) fn();
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "warmup sync");
    hipEvent_t e0{}, e1{};
    FAF_HIP_CHECK(hipEventCreate(&e0), "e0");
    FAF_HIP_CHECK(hipEventCreate(&e1), "e1");
    FAF_HIP_CHECK(hipEventRecord(e0, stream), "rec0");
    for (int i = 0; i < iters; ++i) fn();
    FAF_HIP_CHECK(hipEventRecord(e1, stream), "rec1");
    FAF_HIP_CHECK(hipEventSynchronize(e1), "sync e1");
    float ms = 0.0f;
    FAF_HIP_CHECK(hipEventElapsedTime(&ms, e0, e1), "elapsed");
    FAF_HIP_CHECK(hipEventDestroy(e0), "d0");
    FAF_HIP_CHECK(hipEventDestroy(e1), "d1");
    return ms / static_cast<float>(iters);
}

}  // namespace

int main(int argc, char **argv) {
    Args a = parse_args(argc, argv);
    hipStream_t stream{};
    FAF_HIP_CHECK(hipStreamCreate(&stream), "stream");

    Q8Weight w_q8;
    std::vector<float> h_mean_hint;
    if (!a.faf_path.empty()) {
        faf::FafFile rd(a.faf_path);
        const faf::FafTensor *t = rd.find("lm_head.weight");
        if (!t) t = rd.find("model.lm_head.weight");
        FAF_CHECK(t != nullptr, "lm_head.weight not found in ", a.faf_path);
        FAF_CHECK(t->encoding == faf::FafEncoding::Q8RowMajor && t->shape.size() == 2,
                  "lm_head.weight must be Q8RowMajor [N, K]");
        w_q8.N = t->shape[0];
        w_q8.K = t->shape[1];
        w_q8.G = t->group_size;
        const int64_t gpr = w_q8.K / w_q8.G;
        w_q8.q.resize(static_cast<size_t>(w_q8.N * w_q8.K));
        w_q8.scale.resize(static_cast<size_t>(w_q8.N * gpr));
        w_q8.minv.resize(static_cast<size_t>(w_q8.N * gpr));
        std::memcpy(w_q8.q.data(), rd.data(*t, faf::FafRole::Q), w_q8.q.size());
        std::memcpy(w_q8.scale.data(), rd.data(*t, faf::FafRole::Scale), w_q8.scale.size() * 2);
        std::memcpy(w_q8.minv.data(), rd.data(*t, faf::FafRole::Min), w_q8.minv.size() * 2);
        a.N = w_q8.N;
        a.K = w_q8.K;
        a.G = w_q8.G;
        std::printf("Loaded REAL %s from %s: N=%lld K=%lld G=%lld\n", t->name.c_str(), a.faf_path.c_str(),
                    (long long)a.N, (long long)a.K, (long long)a.G);
        // Compute a few real row directions to make realistic hidden states.
        h_mean_hint.assign(static_cast<size_t>(a.K), 0.0f);
        for (int64_t r = 0; r < std::min<int64_t>(16, a.N); ++r) {
            const uint8_t *qr = w_q8.q.data() + r * a.K;
            const uint16_t *sr = w_q8.scale.data() + r * gpr;
            const uint16_t *mr = w_q8.minv.data() + r * gpr;
            for (int64_t gi = 0; gi < gpr; ++gi) {
                const float sc = faf::bf16_bits_to_f32(sr[gi]);
                const float mn = faf::bf16_bits_to_f32(mr[gi]);
                for (int64_t i = 0; i < a.G; ++i) {
                    h_mean_hint[static_cast<size_t>(gi * a.G + i)] += static_cast<float>(qr[gi * a.G + i]) * sc + mn;
                }
            }
        }
    } else {
        std::mt19937_64 rng(7);
        std::normal_distribution<float> gauss(0.0f, 1.0f);
        std::vector<float> W(static_cast<size_t>(a.N * a.K));
        const float inv = 1.0f / std::sqrt(static_cast<float>(a.K));
        for (size_t i = 0; i < W.size(); ++i) W[i] = gauss(rng) * inv;
        w_q8 = faf::quantize_q8(W.data(), a.N, a.K, a.G);
        std::printf("Synthetic Q8 lm_head: N=%lld K=%lld G=%lld\n", (long long)a.N, (long long)a.K, (long long)a.G);
    }

    Q8Device d_w = Q8Device::upload(w_q8, "bench_w");
    kernels::RabitqHeadConfig cfg;
    cfg.prefix_dim = a.P;
    cfg.x_bits = a.x_bits;
    cfg.z = a.z;
    cfg.mag_tau = a.mag_tau;
    cfg.use_mean = a.use_mean;
    cfg.use_col_scale = a.use_col_scale;
    kernels::RabitqHead rq = kernels::build_rabitq_head(d_w.view(), cfg, 16);
    std::printf("Split-RaBitQ: P=%lld x_bits=%d z=%.2f mag_tau=%.2f mean=%d col=%d prefix=%.2fMiB total=%.2fMiB\n",
                (long long)rq.P, rq.x_bits, rq.z, cfg.mag_tau, (int)rq.use_mean, (int)rq.use_col_scale,
                (rq.N_pad * rq.P / 8.0) / (1024.0 * 1024.0), rq.bytes / (1024.0 * 1024.0));

    const int max_T = *std::max_element(a.Ts.begin(), a.Ts.end());
    std::mt19937_64 xrng(123);
    std::normal_distribution<float> xgauss(0.0f, 1.0f);
    std::vector<uint16_t> h_x(static_cast<size_t>(max_T * a.K));
    const int64_t gpr = a.K / a.G;
    for (int t = 0; t < max_T; ++t) {
        // Aim each activation roughly at a real vocab row (mimics confident LLM hidden state).
        const int64_t tgt = static_cast<int64_t>((t * 7919 + 1024) % a.N);
        const uint8_t *qr = w_q8.q.data() + tgt * a.K;
        const uint16_t *sr = w_q8.scale.data() + tgt * gpr;
        const uint16_t *mr = w_q8.minv.data() + tgt * gpr;
        double wn2 = 0.0;
        std::vector<float> rw(static_cast<size_t>(a.K));
        for (int64_t gi = 0; gi < gpr; ++gi) {
            const float sc = faf::bf16_bits_to_f32(sr[gi]);
            const float mn = faf::bf16_bits_to_f32(mr[gi]);
            for (int64_t i = 0; i < a.G; ++i) {
                float v = static_cast<float>(qr[gi * a.G + i]) * sc + mn;
                rw[static_cast<size_t>(gi * a.G + i)] = v;
                wn2 += static_cast<double>(v) * v;
            }
        }
        // Real RMSNorm hidden states have bounded norm (~sqrt(K)*scale), never dividing by near-zero dead token rows.
        const double wnorm = std::sqrt(std::max(1e-9, wn2));
        const float target_xnorm = 20.0f;
        const float noise = target_xnorm * 0.25f / std::sqrt(static_cast<float>(a.K));
        const float gain = static_cast<float>(target_xnorm / wnorm);
        for (int64_t k = 0; k < a.K; ++k) {
            h_x[static_cast<size_t>(t * a.K + k)] =
                faf::f32_to_bf16_bits(gain * rw[static_cast<size_t>(k)] + noise * xgauss(xrng));
        }
    }
    DeviceBuffer<uint16_t> d_x = DeviceBuffer<uint16_t>::from_host(h_x, "bench_x");
    DeviceBuffer<float> d_logits(static_cast<size_t>(max_T * a.N), "bench_logits");
    const size_t tws_b = kernels::logits_topk_workspace_bytes(max_T, a.N);
    DeviceBuffer<uint8_t> d_tws(tws_b, "bench_tws");
    DeviceBuffer<kernels::LogitCand> d_cands(static_cast<size_t>(max_T * kernels::kLogitCands), "bench_cands");
    DeviceBuffer<uint32_t> d_nan(static_cast<size_t>(max_T), "bench_nan");
    const size_t rws_b = kernels::rabitq_workspace_bytes(max_T, rq.N_pad, rq.K, rq.x_bits);
    DeviceBuffer<uint8_t> d_rws(rws_b, "bench_rws");
    DeviceBuffer<float> d_u(static_cast<size_t>(max_T), "bench_u");

    std::printf("%4s | %8s | %8s | %7s | %8s | %8s | %8s | %4s\n", "T", "Q8+top", "RaBitQ", "speedup", "surv0", "surv1",
                "surv2", "ovf");
    for (int T : a.Ts) {
        const float ms_q8 = time_ms(stream, a.warmup, a.iters, [&]() {
            kernels::linear_q8(d_x.get(), d_w.view(), d_logits.get(), T, kernels::Act::BF16, kernels::Act::F32,
                               stream);
            kernels::logits_topk(d_logits.get(), T, a.N, a.N, d_cands.get(), d_nan.get(), d_tws.get(), tws_b, stream);
        });
        const float ms_rq = time_ms(stream, a.warmup, a.iters, [&]() {
            kernels::rabitq_head_forward(d_x.get(), rq, d_w.view(), T, a.N, a.k_thr, a.margin, nullptr, nullptr,
                                         nullptr, nullptr, nullptr, d_cands.get(), d_nan.get(), nullptr, d_rws.get(),
                                         rws_b, stream, d_u.get());
        });
        const auto st = kernels::rabitq_stats(d_rws.get(), T, rq.N_pad, rq.K, rq.x_bits);
        std::vector<int32_t> s0(static_cast<size_t>(T)), s1(static_cast<size_t>(T)), s2(static_cast<size_t>(T)),
            ovf(static_cast<size_t>(T));
        FAF_HIP_CHECK(hipMemcpy(s0.data(), st.surv0_cnt, T * 4, hipMemcpyDeviceToHost), "s0");
        FAF_HIP_CHECK(hipMemcpy(s1.data(), st.surv1_cnt, T * 4, hipMemcpyDeviceToHost), "s1");
        FAF_HIP_CHECK(hipMemcpy(s2.data(), st.surv2_cnt, T * 4, hipMemcpyDeviceToHost), "s2");
        FAF_HIP_CHECK(hipMemcpy(ovf.data(), st.overflow, T * 4, hipMemcpyDeviceToHost), "ovf");
        double a0 = 0, a1 = 0, a2 = 0;
        int tot_ovf = 0;
        for (int t = 0; t < T; ++t) {
            a0 += s0[static_cast<size_t>(t)];
            a1 += s1[static_cast<size_t>(t)];
            a2 += s2[static_cast<size_t>(t)];
            tot_ovf += ovf[static_cast<size_t>(t)];
        }
        std::printf("%4d | %7.3fms | %7.3fms | %6.2fx | %8.1f | %8.1f | %8.1f | %4d\n", T, ms_q8, ms_rq, ms_q8 / ms_rq,
                    a0 / T, a1 / T, a2 / T, tot_ovf);
    }

    FAF_HIP_CHECK(hipStreamDestroy(stream), "destroy");
    return 0;
}
