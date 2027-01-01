// LM-head LoRA on the GPU (no model): kernels/logits_lora against its host twin, z = A * h through linear_bf16w,
// and the two-stage head with the delta against the full row with it. Synthetic weights; the PEFT reader and the
// reference arithmetic themselves are tools/test_lm_head_lora.cpp's (host only).

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "formats/q4.hpp"
#include "formats/q8.hpp"
#include "kernels/draft2s.hpp"
#include "kernels/linear.hpp"
#include "kernels/linear_q8.hpp"
#include "kernels/logits_lora.hpp"
#include "kernels/logits_topk.hpp"
#include "kernels/types.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/lm_head_lora.hpp"
#include "runtime/q4_device.hpp"
#include "runtime/q8_device.hpp"
#include "runtime/qwen4exp.hpp"
#include "serve/lm_head_lora.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using faf::DeviceBuffer;
using faf::LmHeadLora;
namespace kernels = faf::kernels;

namespace {

static_assert(faf::kLmHeadLoraMaxRank == kernels::kLogitsLoraMaxRank, "the loader's rank limit is the kernel's");

template <typename T>
std::vector<T> read_back(const T *dev, size_t n, hipStream_t stream) {
    std::vector<T> host(n);
    FAF_HIP_CHECK(hipMemcpyAsync(host.data(), dev, n * sizeof(T), hipMemcpyDeviceToHost, stream), "read back");
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "read back sync");
    return host;
}

// A host adapter of random values: A ~ N(0, a_sd), B in {0, -0.25 .. -4.75} like the published tiers.
LmHeadLora synth(int64_t rank, int64_t d, int64_t vocab, float scale, float a_sd, std::mt19937_64 &rng) {
    LmHeadLora l;
    l.rank = rank, l.d = d, l.vocab = vocab, l.scale = scale, l.source = "synthetic";
    std::normal_distribution<float> gauss(0.0f, a_sd);
    l.a_bf16.resize((size_t)(rank * d));
    l.b_bf16.resize((size_t)(vocab * rank));
    for (uint16_t &v : l.a_bf16) v = faf::f32_to_bf16_bits(gauss(rng));
    for (uint16_t &v : l.b_bf16) v = faf::f32_to_bf16_bits(rng() % 3 == 0 ? 0.0f : -0.25f * (float)(rng() % 20));
    return l;
}

// lora_B [vocab, rank] -> [rank, vocab]: the whole-row delta's layout (kernels/logits_lora.hip).
std::vector<uint16_t> transpose_b(const std::vector<uint16_t> &b, int64_t vocab, int64_t rank) {
    std::vector<uint16_t> bt((size_t)(rank * vocab));
    for (int64_t id = 0; id < vocab; ++id)
        for (int64_t j = 0; j < rank; ++j) bt[(size_t)(j * vocab + id)] = b[(size_t)(id * rank + j)];
    return bt;
}

// kernels::logits_lora against lm_head_lora_add_reference, bit for bit (the same fma chain), over the launch
// shapes: one row, the serving maximum, a rank that splits the rows over several launches, ids short of the row.
void test_rows(hipStream_t stream) {
    struct Case {
        int64_t rank, rows, n, ld;
        float scale;
    };
    const Case cases[] = {{29, 1, 5000, 5000, 1.0f}, {29, 24, 5000, 5000, 0.8f}, {256, 40, 1000, 1024, 1.0f},
                          {1, 3, 257, 300, -2.5f},   {7, 5, 1, 64, 1.0f},      {37, 17, 5000, 5000, 0.8f}};
    std::mt19937_64 rng(2024);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    for (const Case &c : cases) {
        const LmHeadLora l = synth(c.rank, 1, c.n, c.scale, 1.0f, rng);
        std::vector<float> logits((size_t)(c.rows * c.ld)), z((size_t)(c.rows * c.rank));
        for (float &v : logits) v = 9.0f * gauss(rng);
        for (float &v : z) v = gauss(rng);
        auto d_logits = DeviceBuffer<float>::from_host(logits, "test_logits");
        auto d_z = DeviceBuffer<float>::from_host(z, "test_z");
        auto d_b = DeviceBuffer<uint16_t>::from_host(l.b_bf16, "test_b");
        auto d_bt = DeviceBuffer<uint16_t>::from_host(transpose_b(l.b_bf16, c.n, c.rank), "test_b_t");
        kernels::logits_lora(d_logits.get(), c.rows, c.ld, c.n,
                             {d_b.get(), d_bt.get(), c.n, d_z.get(), c.rank, c.scale}, stream);
        const std::vector<float> got = read_back(d_logits.get(), logits.size(), stream);
        std::vector<float> want = logits;
        faf::lm_head_lora_add_reference(l, z.data(), c.rows, want.data(), c.ld, c.n);
        int64_t moved = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            FAF_CHECK(std::memcmp(&got[i], &want[i], 4) == 0, "rank ", c.rank, ", rows ", c.rows, ", n ", c.n, ": logit [",
                        i / (size_t)c.ld, ", ", i % (size_t)c.ld, "] = ", got[i], ", the reference adds to ", want[i]);
            if ((int64_t)(i % (size_t)c.ld) >= c.n)
                FAF_CHECK(std::memcmp(&got[i], &logits[i], 4) == 0, "an id past n moved: ", i % (size_t)c.ld);
            moved += got[i] != logits[i];
        }
        FAF_CHECK(moved > c.rows * c.n / 4, "only ", moved, " of ", c.rows * c.n, " logits moved - the case checks nothing");
    }
    std::printf("  [PASS] test_rows (bit-identical to the host reference; launch split, n < ld)\n");
}

// Force a late fallback as well as the exact group limit. +0 and -0 are distinct dictionary entries.
void test_groups(hipStream_t stream) {
    constexpr int n = 128 * kernels::kLogitsLoraMaxGroups, rank = 16, d = 128, rows = 3, ld = n + 7;
    faf::LoraModule m;
    m.rank = rank, m.in_dim = d, m.out_dim = n;
    m.a_bf16.assign(rank * d, faf::f32_to_bf16_bits(0.013f));
    m.b_bf16.assign(n * rank, faf::f32_to_bf16_bits(-0.11f));
    for (int i = 0; i < n; ++i) {
        const int g = i % kernels::kLogitsLoraMaxGroups;
        m.b_bf16[i * rank] = (uint16_t)(g == 0 ? 0 : g == 1 ? 0x8000 : 0x3a00 + g);
    }
    std::vector<uint16_t> h(rows * d);
    for (int i = 0; i < rows * d; ++i) h[i] = faf::f32_to_bf16_bits(0.7f - 0.01f * i);
    auto dh = DeviceBuffer<uint16_t>::from_host(h, "test_h");
    DeviceBuffer<float> scratch;
    for (int groups : {kernels::kLogitsLoraMaxGroups, 0}) {
        if (!groups) m.b_bf16.back() = 0;
        const auto dev = faf::upload_lm_head_lora(m, 0.8f, 123, d, n);
        FAF_CHECK(dev.groups == groups && dev.fingerprint == 123, "unexpected grouping or fingerprint");
        FAF_CHECK(dev.group_ids.size() == (groups ? n : 0) &&
                      dev.b_t_bf16.size() == (size_t)(groups ? groups : n) * rank,
                  "unexpected map or transpose size");
        const auto view = dev.project(dh.get(), rows, rows, d, kernels::Act::BF16, scratch, stream);
        std::vector<float> ref(rows * ld, 0.125f);
        auto dy = DeviceBuffer<float>::from_host(ref, "test_logits");
        kernels::logits_lora(dy.get(), rows, ld, n - 1, view, stream);
        const auto got = read_back(dy.get(), ref.size(), stream);
        const auto z = scratch.to_host();
        faf::lora_linear_delta_reference_f32_fma(m, dev.scale, z.data(), rows, ref.data(), ld);
        for (int t = 0; t < rows; ++t) ref[t * ld + n - 1] = 0.125f;
        FAF_CHECK(got[0] != 0.125f && !std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)),
                  "grouped or fallback logit mismatch, groups=", groups);
    }
    m.out_dim = n - 1;
    m.b_bf16.resize((size_t)m.out_dim * rank);
    FAF_CHECK(!faf::upload_lm_head_lora(m, 0.8f, 123, d, n - 1).groups, "small vocabulary must stay dense");
    std::printf("  [PASS] test_groups (byte equality, group cap, dense fallback, n < ld)\n");
}

// z = A * h through linear_bf16w - BF16 rows (the served activation dtype) and FP32 rows - against the FP64
// reference: FP32 accumulation in the kernel's order, so a tolerance scaled by sum |a| |h|.
void test_z(hipStream_t stream) {
    constexpr int64_t rank = 29, d = 2560, rows = 24;
    std::mt19937_64 rng(77);
    std::normal_distribution<float> gauss(0.0f, 2.0f);
    const LmHeadLora l = synth(rank, d, 8, 1.0f, 0.05f, rng);
    std::vector<float> h((size_t)(rows * d));
    std::vector<uint16_t> h_bf16(h.size());
    for (size_t i = 0; i < h.size(); ++i) h_bf16[i] = faf::f32_to_bf16_bits(gauss(rng)), h[i] = faf::bf16_bits_to_f32(h_bf16[i]);
    std::vector<float> want((size_t)(rows * rank)), bound(want.size());
    faf::lm_head_lora_z_reference(l, h.data(), rows, want.data());
    for (int64_t t = 0; t < rows; ++t)
        for (int64_t j = 0; j < rank; ++j) {
            double s = 0.0;
            for (int64_t k = 0; k < d; ++k)
                s += std::fabs((double)faf::bf16_bits_to_f32(l.a_bf16[(size_t)(j * d + k)]) * (double)h[(size_t)(t * d + k)]);
            bound[(size_t)(t * rank + j)] = (float)(1e-5 * s + 1e-6);
        }
    auto d_a = DeviceBuffer<uint16_t>::from_host(l.a_bf16, "test_a");
    auto d_h16 = DeviceBuffer<uint16_t>::from_host(h_bf16, "test_h_bf16");
    auto d_h32 = DeviceBuffer<float>::from_host(h, "test_h_f32");
    DeviceBuffer<float> d_z((size_t)(rows * rank), "test_z");
    double max_err = 0.0;
    for (const kernels::Act act : {kernels::Act::BF16, kernels::Act::F32}) {
        const void *x = act == kernels::Act::BF16 ? (const void *)d_h16.get() : (const void *)d_h32.get();
        kernels::linear_bf16w(x, d_a.get(), d_z.get(), rows, rank, d, act, kernels::Act::F32, stream);
        const std::vector<float> got = read_back(d_z.get(), want.size(), stream);
        for (size_t i = 0; i < got.size(); ++i) {
            const double err = std::fabs((double)got[i] - (double)want[i]);
            FAF_CHECK(err <= bound[i], act == kernels::Act::BF16 ? "BF16" : "FP32", " rows: z[", i / rank, ", ", i % rank,
                        "] = ", got[i], ", expected ", want[i], " +- ", bound[i]);
            max_err = std::max(max_err, err);
        }
    }
    std::printf("  [PASS] test_z (BF16 and FP32 rows, max |err| %.3g)\n", max_err);
}

// The two-stage head with the adapter against the full row with it: Q8 head -> logits_lora -> logits_topk on one
// side, draft2s_forward(lora) on the other (the delta on the preview scores and on the exact candidates). The
// adapter is strong enough to change the candidates, which the test asserts - otherwise it would pass without it.
void test_two_stage(hipStream_t stream) {
    constexpr int64_t N = 4096, K = 2560, G = 64, R = 256, T = 4, rank = 8;
    constexpr int kTop = 5;
    std::mt19937_64 rng(12345);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    // W and x live in the first R coordinates and E is the identity on them, so the preview is W's own Q4.
    std::vector<float> w((size_t)(N * K), 0.0f), p((size_t)(N * R));
    std::vector<uint16_t> x((size_t)(T * K), 0), e((size_t)(R * K), 0);
    for (int64_t t = 0; t < T; ++t)
        for (int64_t k = 0; k < R; ++k) x[(size_t)(t * K + k)] = faf::f32_to_bf16_bits(gauss(rng));
    for (int64_t n = 0; n < N; ++n)
        for (int64_t k = 0; k < R; ++k) p[(size_t)(n * R + k)] = w[(size_t)(n * K + k)] = 0.25f * gauss(rng);
    for (int64_t r = 0; r < R; ++r) e[(size_t)(r * K + r)] = faf::f32_to_bf16_bits(1.0f);
    const faf::Q8Device d_w = faf::Q8Device::upload(faf::quantize_q8(w.data(), N, K, G), "test_w_q8");
    const faf::Q4Device d_p = faf::Q4Device::upload(faf::quantize_q4(p.data(), N, R, G), "test_p_q4");
    auto d_e = DeviceBuffer<uint16_t>::from_host(e, "test_e");
    auto d_x = DeviceBuffer<uint16_t>::from_host(x, "test_x");

    // The adapter: z ~ N(0, 0.8^2) per direction, half of the ids pushed by -4 * z[id % rank] - several logits.
    LmHeadLora l = synth(rank, K, N, 1.0f, 0.05f, rng);
    for (int64_t id = 0; id < N; ++id)
        for (int64_t j = 0; j < rank; ++j)
            l.b_bf16[(size_t)(id * rank + j)] = faf::f32_to_bf16_bits(id % 2 == 0 && j == id % rank ? -4.0f : 0.0f);
    auto d_a = DeviceBuffer<uint16_t>::from_host(l.a_bf16, "test_a");
    auto d_b = DeviceBuffer<uint16_t>::from_host(l.b_bf16, "test_b");
    auto d_bt = DeviceBuffer<uint16_t>::from_host(transpose_b(l.b_bf16, N, rank), "test_b_t");
    DeviceBuffer<float> d_z((size_t)(T * rank), "test_z");
    kernels::linear_bf16w(d_x.get(), d_a.get(), d_z.get(), T, rank, K, kernels::Act::BF16, kernels::Act::F32, stream);
    const kernels::LogitsLora ll{d_b.get(), d_bt.get(), N, d_z.get(), rank, l.scale};

    // The full rows: plain, then with the delta - which must be the host reference's, given the device's z.
    DeviceBuffer<float> d_logits((size_t)(T * N), "test_logits");
    DeviceBuffer<kernels::LogitCand> d_plain((size_t)(T * kernels::kLogitCands), "test_plain_cands");
    DeviceBuffer<kernels::LogitCand> d_full((size_t)(T * kernels::kLogitCands), "test_full_cands");
    DeviceBuffer<kernels::LogitCand> d_2s((size_t)(T * kernels::kLogitCands), "test_2s_cands");
    DeviceBuffer<uint32_t> d_nan((size_t)(3 * T), "test_nan");
    const size_t tws_bytes = kernels::logits_topk_workspace_bytes(T, N);
    DeviceBuffer<uint8_t> d_tws(tws_bytes, "test_topk_ws");
    kernels::linear_q8(d_x.get(), d_w.view(), d_logits.get(), T, kernels::Act::BF16, kernels::Act::F32, stream);
    kernels::logits_topk(d_logits.get(), T, N, N, d_plain.get(), d_nan.get(), d_tws.get(), tws_bytes, stream);
    std::vector<float> want = read_back(d_logits.get(), (size_t)(T * N), stream);
    kernels::logits_lora(d_logits.get(), T, N, N, ll, stream);
    kernels::logits_topk(d_logits.get(), T, N, N, d_full.get(), d_nan.get() + T, d_tws.get(), tws_bytes, stream);
    const std::vector<float> got = read_back(d_logits.get(), (size_t)(T * N), stream);
    const std::vector<float> z = read_back(d_z.get(), (size_t)(T * rank), stream);
    faf::lm_head_lora_add_reference(l, z.data(), T, want.data(), N, N);
    FAF_CHECK(std::memcmp(got.data(), want.data(), got.size() * 4) == 0, "the full rows with the delta differ from "
                "the host reference's");

    // The two-stage head with the delta.
    const size_t ws_bytes = kernels::draft2s_workspace_bytes(T, N, R, 1024);
    DeviceBuffer<uint8_t> d_ws(ws_bytes, "test_2s_ws");
    const kernels::Draft2SParams params{d_e.get(), d_p.view(), d_w.view(), nullptr, R, N, 512, 1024};
    kernels::draft2s_forward(d_x.get(), params, T, N, nullptr, nullptr, nullptr, nullptr, nullptr, d_2s.get(),
                             d_nan.get() + 2 * T, nullptr, d_ws.get(), ws_bytes, stream, &ll);

    const size_t nc = (size_t)(T * kernels::kLogitCands);
    const auto plain = read_back(d_plain.get(), nc, stream), full = read_back(d_full.get(), nc, stream);
    const auto two = read_back(d_2s.get(), nc, stream);
    const auto nan = read_back(d_nan.get(), (size_t)(3 * T), stream);
    int64_t changed = 0;
    for (int64_t t = 0; t < T; ++t) {
        FAF_CHECK(nan[(size_t)t] == 0 && nan[(size_t)(T + t)] == 0 && nan[(size_t)(2 * T + t)] == 0, "NaN flag at row ", t);
        for (int i = 0; i < kTop; ++i) {
            const kernels::LogitCand &f = full[(size_t)(t * kernels::kLogitCands + i)];
            const kernels::LogitCand &s = two[(size_t)(t * kernels::kLogitCands + i)];
            FAF_CHECK(f.id == s.id, "row ", t, " candidate ", i, ": the two-stage head has id ", s.id, " (", s.v,
                        "), the full row ", f.id, " (", f.v, ")");
            FAF_CHECK(std::fabs(f.v - s.v) < 2e-4f, "row ", t, " candidate ", i, " (id ", f.id, "): ", s.v, " vs the full "
                        "row's ", f.v);
            changed += plain[(size_t)(t * kernels::kLogitCands + i)].id != f.id;
        }
    }
    FAF_CHECK(changed > 0, "the adapter changed none of the top ", kTop, " candidates - the test checks nothing");

    // A NaN in z reaches the row's flag on both paths (the delta is part of the logit).
    std::vector<float> z_nan = z;
    z_nan[0] = std::nanf("");
    auto d_z_nan = DeviceBuffer<float>::from_host(z_nan, "test_z_nan");
    const kernels::LogitsLora ll_nan{d_b.get(), d_bt.get(), N, d_z_nan.get(), rank, l.scale};
    kernels::draft2s_forward(d_x.get(), params, T, N, nullptr, nullptr, nullptr, nullptr, nullptr, d_2s.get(),
                             d_nan.get(), nullptr, d_ws.get(), ws_bytes, stream, &ll_nan);
    const auto nan2 = read_back(d_nan.get(), (size_t)T, stream);
    FAF_CHECK(nan2[0] == 1u && nan2[1] == 0u, "a NaN in row 0's z: flags ", nan2[0], ", ", nan2[1], ", expected 1, 0");
    std::printf("  [PASS] test_two_stage (top-%d of %lld rows equal to the full row's, %lld of them moved by the adapter; "
                "NaN)\n", kTop, (long long)T, (long long)changed);
}

// Compare the same loaded adapter and z in both layouts. Time only the correction, including both grouped launches.
void compare_adapter(const char *path, bool bench, hipStream_t stream) {
    const auto adapter = faf::load_lora(path);
    const auto *m = adapter.find_lm_head();
    FAF_CHECK(m, "expected an lm_head adapter");
    const int64_t d = m->in_dim, n = m->out_dim;
    const auto dev = faf::upload_lm_head_lora(*m, adapter.scale, adapter.fingerprint, d, n);
    FAF_CHECK(dev.groups, "adapter did not qualify for grouping");
    auto bt = DeviceBuffer<uint16_t>::from_host(transpose_b(m->b_bf16, n, m->rank), "dense B^T");
    std::mt19937_64 rng(2026);
    std::normal_distribution<float> normal;
    const int64_t max_rows = faf::Qwen4ExpSession::kMaxLogits;
    std::vector<uint16_t> h((size_t)(max_rows * d));
    for (auto &v : h) v = faf::f32_to_bf16_bits(normal(rng));
    auto dh = DeviceBuffer<uint16_t>::from_host(h, "h");
    DeviceBuffer<float> scratch;
    std::printf("vocab=%lld rank=%lld groups=%d device_bytes=%zu\n", (long long)n, (long long)m->rank, dev.groups, dev.bytes);
    for (int rows : {1, 4, 8, 16, 17, 24, 64}) {
        const auto grouped = dev.project(dh.get(), rows, max_rows, d, kernels::Act::BF16, scratch, stream);
        const kernels::LogitsLora dense{grouped.b, bt.get(), n, grouped.z, grouped.rank, grouped.scale};
        std::vector<float> input((size_t)(rows * n));
        for (float &v : input) v = normal(rng);
        auto y = DeviceBuffer<float>::from_host(input, "logits");
        auto run = [&](const kernels::LogitsLora &view) {
            kernels::logits_lora(y.get(), rows, n, n, view, stream);
        };
        run(dense);
        const auto ref = read_back(y.get(), input.size(), stream);
        y.upload(input);
        run(grouped);
        const auto got = read_back(y.get(), input.size(), stream);
        FAF_CHECK(!std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)), "logit mismatch, rows=", rows);
        std::printf("rows=%d: %zu identical logits\n", rows, ref.size());
        if (!bench) continue;
        hipEvent_t start, stop;
        FAF_HIP_CHECK(hipEventCreate(&start), "start");
        FAF_HIP_CHECK(hipEventCreate(&stop), "stop");
        auto measure = [&](const kernels::LogitsLora &view) {
            constexpr int reps = 100;
            y.upload(input);
            for (int i = 0; i < 20; ++i) run(view);
            FAF_HIP_CHECK(hipEventRecord(start, stream), "start");
            for (int i = 0; i < reps; ++i) run(view);
            FAF_HIP_CHECK(hipEventRecord(stop, stream), "stop");
            FAF_HIP_CHECK(hipEventSynchronize(stop), "sync");
            float ms;
            FAF_HIP_CHECK(hipEventElapsedTime(&ms, start, stop), "elapsed");
            return ms * 1000.f / reps;
        };
        for (int trial = 0; trial < 5; ++trial) {
            const float a = measure(trial % 2 ? grouped : dense);
            const float b = measure(trial % 2 ? dense : grouped);
            std::printf("  trial=%d dense_us=%.3f grouped_us=%.3f\n", trial + 1, trial % 2 ? b : a, trial % 2 ? a : b);
        }
        FAF_HIP_CHECK(hipEventDestroy(start), "start");
        FAF_HIP_CHECK(hipEventDestroy(stop), "stop");
    }
}

// The served shape (248,320 ids x rank 29) at the verify depths: milliseconds per launch and the DRAM the launch
// must move (B^T once + the rows' read-modify-write). Run: test_logits_lora bench
void bench_rows(hipStream_t stream) {
    constexpr int64_t N = 248320, rank = 29;
    constexpr int kReps = 200;
    std::mt19937_64 rng(99);
    const LmHeadLora l = synth(rank, 1, N, 1.0f, 1.0f, rng);
    auto d_bt = DeviceBuffer<uint16_t>::from_host(transpose_b(l.b_bf16, N, rank), "bench_b_t");
    auto d_b = DeviceBuffer<uint16_t>::from_host(l.b_bf16, "bench_b");
    std::vector<float> z((size_t)(24 * rank), 0.5f);
    auto d_z = DeviceBuffer<float>::from_host(z, "bench_z");
    std::printf("  %-6s %-11s %-10s %-10s %-12s %-9s\n", "rows", "ms/launch", "MB moved", "GB/s", "MB (old B)", "speedup");
    for (const int64_t rows : {(int64_t)1, (int64_t)4, (int64_t)8, (int64_t)24}) {
        auto d_logits = DeviceBuffer<float>((size_t)(rows * N), "bench_logits");
        FAF_HIP_CHECK(hipMemsetAsync(d_logits.get(), 0, (size_t)(rows * N) * 4, stream), "bench memset");
        const kernels::LogitsLora ll{d_b.get(), d_bt.get(), N, d_z.get(), rank, l.scale};
        for (int i = 0; i < 20; ++i) kernels::logits_lora(d_logits.get(), rows, N, N, ll, stream);
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "bench warmup");
        hipEvent_t t0, t1;
        FAF_HIP_CHECK(hipEventCreate(&t0), "event");
        FAF_HIP_CHECK(hipEventCreate(&t1), "event");
        FAF_HIP_CHECK(hipEventRecord(t0, stream), "record");
        for (int i = 0; i < kReps; ++i) kernels::logits_lora(d_logits.get(), rows, N, N, ll, stream);
        FAF_HIP_CHECK(hipEventRecord(t1, stream), "record");
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "bench sync");
        float ms = 0.0f;
        FAF_HIP_CHECK(hipEventElapsedTime(&ms, t0, t1), "elapsed");
        ms /= (float)kReps;
        // B^T is read once per tile (kRowTile = 8 rows), so 24 rows cross it three times.
        const int64_t tiles = (rows + 7) / 8;
        const double b_t_mb = (double)(rank * N) * 2 / 1e6;
        const double rows_mb = (double)(rows * N) * 8 / 1e6;  // read + write of the delta's rows
        const double new_mb = (double)tiles * b_t_mb + rows_mb;
        const double old_mb = (double)rows * b_t_mb + rows_mb;
        const double old_ms = old_mb / 75.0;  // the [ids, rank] kernel's measured 75 GB/s (its B row is re-read per row)
        std::printf("  %-6lld %-11.3f %-10.1f %-10.1f %-12.1f %-9.1fx\n", (long long)rows, ms, new_mb,
                    new_mb / ms, old_mb, old_ms / ms);
        FAF_HIP_CHECK(hipEventDestroy(t0), "destroy");
        FAF_HIP_CHECK(hipEventDestroy(t1), "destroy");
    }
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "bench end");
}

}  // namespace

int main(int argc, char **argv) {
    hipStream_t stream = nullptr;
    FAF_HIP_CHECK(hipStreamCreate(&stream), "stream create");
    const bool bench = argc > 1 && std::strcmp(argv[1], "bench") == 0;
    if (argc == 3 && (bench || std::strcmp(argv[1], "--adapter") == 0)) {
        compare_adapter(argv[2], bench, stream);
        FAF_HIP_CHECK(hipStreamDestroy(stream), "stream destroy");
        return 0;
    }
    if (bench) {
        std::printf("LM-head LoRA whole-row bench (%lld ids, rank 29)...\n", (long long)248320);
        bench_rows(stream);
        FAF_HIP_CHECK(hipStreamDestroy(stream), "stream destroy");
        return 0;
    }
    std::printf("Running LM-head LoRA GPU tests...\n");
    test_rows(stream);
    test_groups(stream);
    test_z(stream);
    test_two_stage(stream);
    FAF_HIP_CHECK(hipStreamDestroy(stream), "stream destroy");
    std::printf("All LM-head LoRA GPU tests passed!\n");
    return 0;
}
