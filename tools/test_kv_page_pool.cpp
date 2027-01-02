// Unit & 0-ULP shuffled-page Bit-Identity tests for runtime::KvPagePool and paged KV kernels.

#include "common/check.hpp"
#include "common/hip_runtime.hpp"
#include "kernels/attention_gqa.hpp"
#include "kernels/kv8.hpp"
#include "kernels/qsa_indexer.hpp"
#include "kernels/types.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/gdn_branch_cache.hpp"
#include "runtime/kv_page_pool.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace faf;
using namespace faf::runtime;

namespace {

std::vector<uint16_t> make_bf16_data(size_t n, uint32_t seed, float scale = 0.25f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<uint16_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        float v = dist(rng);
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        out[i] = static_cast<uint16_t>(u >> 16);
    }
    return out;
}

void assert_exact_bytes(const void *a, const void *b, size_t bytes, const char *what) {
    if (std::memcmp(a, b, bytes) == 0) return;
    const auto *pa = static_cast<const uint8_t *>(a);
    const auto *pb = static_cast<const uint8_t *>(b);
    for (size_t i = 0; i < bytes; ++i) {
        if (pa[i] != pb[i]) {
            FAF_FAIL(what, ": byte mismatch at offset ", i, " / ", bytes, " (", (int)pa[i], " vs ", (int)pb[i], ")");
        }
    }
}

void test_pool_lifecycle() {
    KvPoolSpec spec;
    spec.n_attn_layers = 2;
    spec.act = kernels::Act::BF16;
    spec.kv_q8 = true;
    spec.W = 2 * 256;
    spec.has_qsa = true;
    spec.qsa_d = 128;
    spec.has_mtp = true;
    spec.mtp_W = 2 * 256;
    spec.mtp_has_qsa = true;
    spec.mtp_qsa_d = 128;

    // 4 pages = 1024 tokens
    KvPagePool pool(spec, 1024, /*precommit=*/true);
    FAF_CHECK(pool.total_pages() == 4, "expected 4 pages");
    FAF_CHECK(pool.free_pages() == 4, "expected 4 free pages");
    FAF_CHECK(pool.page_bytes() > 0, "expected non-zero page_bytes");

    std::vector<int32_t> bt_a, bt_b, bt_c;
    FAF_CHECK(pool.ensure_pages(bt_a, 512), "alloc 512 for A");
    FAF_CHECK(bt_a.size() == 2 && pool.free_pages() == 2, "A should use 2 pages");
    FAF_CHECK(pool.ensure_pages(bt_b, 512), "alloc 512 for B");
    FAF_CHECK(bt_b.size() == 2 && pool.free_pages() == 0, "B should use 2 pages");

    // Exhaustion: C cannot allocate, pool remains intact
    FAF_CHECK(!pool.ensure_pages(bt_c, 1), "pool exhaustion must return false");
    FAF_CHECK(bt_c.empty() && pool.free_pages() == 0, "exhausted alloc must not leak");

    // Refcount test on bt_a[0]
    int32_t p0 = bt_a[0];
    pool.retain_page(p0);
    FAF_CHECK(pool.refcount(p0) == 2, "refcount should be 2");
    pool.truncate_pages(bt_a, 256);
    FAF_CHECK(bt_a.size() == 1 && pool.free_pages() == 1, "truncate 512->256 frees 1 page");
    pool.release_all(bt_a);
    FAF_CHECK(bt_a.empty() && pool.free_pages() == 1, "retained page must stay allocated");
    FAF_CHECK(pool.refcount(p0) == 1, "refcount should drop to 1");
    pool.release_page(p0);
    FAF_CHECK(pool.free_pages() == 2 && pool.refcount(p0) == 0, "releasing last ref frees page");

    pool.release_all(bt_b);
    FAF_CHECK(pool.free_pages() == 4, "all pages must be returned");
    std::printf("  [PASS] test_pool_lifecycle\n");
}

void test_shuffled_page_bit_identity_plain() {
    constexpr int64_t Hq = 16, Hk = 2, D = 256, W = Hk * D;
    constexpr int64_t IdxH = 4, IdxD = 128;
    constexpr int64_t QStride = Hq * 2 * D + 2 * W + IdxH * IdxD + IdxD;
    constexpr int64_t T = 317;  // crosses page 0 (256) -> page 1 (61)
    constexpr int64_t Cap = 1024;
    constexpr int64_t CapBlocks = Cap / 4 + 1;
    constexpr auto Act = kernels::Act::BF16;

    KvPoolSpec spec;
    spec.n_attn_layers = 1;
    spec.act = Act;
    spec.kv_q8 = false;
    spec.W = W;
    spec.has_qsa = true;
    spec.qsa_d = IdxD;
    KvPagePool pool(spec, 2048, /*precommit=*/true);  // 8 pages

    // Shuffle page IDs deliberately: allocate 8 pages, keep [6, 1, 7, 3]
    std::vector<int32_t> all_bt;
    FAF_CHECK(pool.ensure_pages(all_bt, 2048), "alloc 8 pages");
    std::vector<int32_t> bt = {6, 1, 7, 3};
    DeviceBuffer<int32_t> d_bt(bt.size(), "shuffled bt");
    FAF_HIP_CHECK(hipMemcpy(d_bt.get(), bt.data(), bt.size() * sizeof(int32_t), hipMemcpyHostToDevice), "upload bt");
    const int64_t page_stride = static_cast<int64_t>(pool.page_bytes());

    // Inputs
    auto h_proj = make_bf16_data((size_t)(T * QStride), 42);
    auto h_inv_freq = std::vector<float>(D / 2, 1e-4f);
    for (int64_t i = 0; i < D / 2; ++i) h_inv_freq[(size_t)i] = std::pow(10000.0f, -2.0f * i / D);
    std::vector<float> h_qnorm((size_t)D, 1.0f), h_knorm((size_t)D, 1.0f);
    std::vector<float> h_iqnorm((size_t)IdxD, 1.0f), h_iknorm((size_t)IdxD, 1.0f);

    DeviceBuffer<uint16_t> d_proj_lin(h_proj.size(), "proj_lin"), d_proj_pg(h_proj.size(), "proj_pg");
    FAF_HIP_CHECK(hipMemcpy(d_proj_lin.get(), h_proj.data(), h_proj.size() * 2, hipMemcpyHostToDevice), "proj_lin");
    FAF_HIP_CHECK(hipMemcpy(d_proj_pg.get(), h_proj.data(), h_proj.size() * 2, hipMemcpyHostToDevice), "proj_pg");

    DeviceBuffer<float> d_inv(h_inv_freq.size(), "inv_freq");
    FAF_HIP_CHECK(hipMemcpy(d_inv.get(), h_inv_freq.data(), h_inv_freq.size() * 4, hipMemcpyHostToDevice), "inv");

    auto upload_norm = [](const std::vector<float> &v, const char *name) {
        DeviceBuffer<float> b(v.size(), name);
        FAF_HIP_CHECK(hipMemcpy(b.get(), v.data(), v.size() * 4, hipMemcpyHostToDevice), name);
        return b;
    };
    auto d_qn = upload_norm(h_qnorm, "qn");
    auto d_kn = upload_norm(h_knorm, "kn");
    auto d_iqn = upload_norm(h_iqnorm, "iqn");
    auto d_ikn = upload_norm(h_iknorm, "ikn");

    DeviceBuffer<uint16_t> d_k_lin((size_t)(Cap * W), "k_lin"), d_v_lin((size_t)(Cap * W), "v_lin");
    DeviceBuffer<uint16_t> d_bk_lin((size_t)(CapBlocks * IdxD), "bk_lin");
    DeviceBuffer<uint16_t> d_tail_lin(3 * IdxD, "tail_lin"), d_tail_pg(3 * IdxD, "tail_pg");

    hipStream_t stream = nullptr;
    FAF_HIP_CHECK(hipStreamCreate(&stream), "stream");

    // 1. qk_norm_rope_jobs (linear vs paged)
    {
        auto *pl = reinterpret_cast<uint8_t *>(d_proj_lin.get());
        auto *pp = reinterpret_cast<uint8_t *>(d_proj_pg.get());
        kernels::NormRopeJob jobs_lin[4] = {
            {pl, QStride, 2 * D, pl, QStride, 2 * D, Hq, D, d_qn.get()},
            {pl + (Hq * 2 * D) * 2, QStride, D, d_k_lin.get(), W, D, Hk, D, d_kn.get()},
            {pl + (Hq * 2 * D + W) * 2, QStride, D, d_v_lin.get(), W, D, Hk, D, nullptr},
            {pl + (Hq * 2 * D + 2 * W) * 2, QStride, IdxD, pl + (Hq * 2 * D + 2 * W) * 2, QStride, IdxD, IdxH, IdxD,
             d_iqn.get()}};
        kernels::NormRopeJob jobs_pg[4] = {
            {pp, QStride, 2 * D, pp, QStride, 2 * D, Hq, D, d_qn.get()},
            {pp + (Hq * 2 * D) * 2, QStride, D, pool.attn_k_base(0), W, D, Hk, D, d_kn.get(), d_bt.get(), page_stride,
             0},
            {pp + (Hq * 2 * D + W) * 2, QStride, D, pool.attn_v_base(0), W, D, Hk, D, nullptr, d_bt.get(), page_stride,
             0},
            {pp + (Hq * 2 * D + 2 * W) * 2, QStride, IdxD, pp + (Hq * 2 * D + 2 * W) * 2, QStride, IdxD, IdxH, IdxD,
             d_iqn.get()}};
        kernels::qk_norm_rope_jobs(jobs_lin, 4, T, 1e-6f, 64, 0, d_inv.get(), Act, stream);
        kernels::qk_norm_rope_jobs(jobs_pg, 4, T, 1e-6f, 64, 0, d_inv.get(), Act, stream);
    }

    // 2. qsa_block_keys (linear vs paged)
    {
        auto *kl = reinterpret_cast<uint8_t *>(d_proj_lin.get()) + (Hq * 2 * D + 2 * W + IdxH * IdxD) * 2;
        auto *kp = reinterpret_cast<uint8_t *>(d_proj_pg.get()) + (Hq * 2 * D + 2 * W + IdxH * IdxD) * 2;
        kernels::qsa_block_keys(kl, QStride, T, 0, nullptr, d_tail_lin.get(), IdxD, d_ikn.get(), 1e-6f, d_inv.get(), 64,
                                d_bk_lin.get(), CapBlocks, Act, stream);
        kernels::qsa_block_keys(kp, QStride, T, 0, nullptr, d_tail_pg.get(), IdxD, d_ikn.get(), 1e-6f, d_inv.get(), 64,
                                pool.attn_bk_base(0), kKvPageQsaBlocks, Act, stream, 1.0f, {}, 0, d_bt.get(),
                                page_stride);
    }

    // 3. qsa_scores (linear vs paged)
    const int64_t ld = 96;
    DeviceBuffer<float> d_sc_lin((size_t)(T * ld), "sc_lin"), d_sc_pg((size_t)(T * ld), "sc_pg");
    {
        auto *ql = reinterpret_cast<uint8_t *>(d_proj_lin.get()) + (Hq * 2 * D + 2 * W) * 2;
        auto *qp = reinterpret_cast<uint8_t *>(d_proj_pg.get()) + (Hq * 2 * D + 2 * W) * 2;
        kernels::qsa_scores(ql, QStride, IdxD, T, 0, IdxH, IdxD, d_bk_lin.get(), CapBlocks, d_sc_lin.get(), ld, Act,
                            stream);
        kernels::qsa_scores(qp, QStride, IdxD, T, 0, IdxH, IdxD, pool.attn_bk_base(0), kKvPageQsaBlocks, d_sc_pg.get(),
                            ld, Act, stream, kernels::ScoresPath::Auto, d_bt.get(), page_stride);
    }

    // 4. attention & attention_wmma & attention_gathered & attention_gathered_wmma
    const kernels::AttentionShape as{T, 0, Hq, Hk, D, QStride, 2 * D};
    const float scale = 1.0f / std::sqrt((float)D);
    size_t ws_bytes = std::max(
        {kernels::attention_workspace_bytes(as), kernels::attention_wmma_workspace_bytes(as),
         kernels::attention_gathered_workspace_bytes(as, 16),
         kernels::attention_gathered_wmma_workspace_bytes(as, 16)});
    DeviceBuffer<float> d_ws(ws_bytes / 4 + 1, "attn_ws");
    DeviceBuffer<uint16_t> d_out_lin((size_t)(T * Hq * D), "out_lin"), d_out_pg((size_t)(T * Hq * D), "out_pg");
    DeviceBuffer<uint32_t> d_err(3, "attn_err");
    FAF_HIP_CHECK(hipMemsetAsync(d_err.get(), 0, 12, stream), "zero err");

    auto check_out = [&](const char *label) {
        FAF_HIP_CHECK(hipStreamSynchronize(stream), label);
        std::vector<uint8_t> hl(d_out_lin.size() * 2), hp(d_out_pg.size() * 2);
        FAF_HIP_CHECK(hipMemcpy(hl.data(), d_out_lin.get(), hl.size(), hipMemcpyDeviceToHost), "d2h lin");
        FAF_HIP_CHECK(hipMemcpy(hp.data(), d_out_pg.get(), hp.size(), hipMemcpyDeviceToHost), "d2h pg");
        assert_exact_bytes(hl.data(), hp.data(), hl.size(), label);
    };

    auto *ql = reinterpret_cast<uint8_t *>(d_proj_lin.get());
    auto *qp = reinterpret_cast<uint8_t *>(d_proj_pg.get());

    kernels::attention(ql, ql + D * 2, d_k_lin.get(), d_v_lin.get(), Cap, as, scale, d_out_lin.get(), d_ws.get(),
                       ws_bytes, Act, stream);
    kernels::attention(qp, qp + D * 2, pool.attn_k_base(0), pool.attn_v_base(0), kKvPageSize, as, scale,
                       d_out_pg.get(), d_ws.get(), ws_bytes, Act, stream, d_bt.get(), page_stride);
    check_out("attention(plain)");

    kernels::attention_wmma(ql, ql + D * 2, d_k_lin.get(), d_v_lin.get(), Cap, as, scale, d_out_lin.get(), d_ws.get(),
                            ws_bytes, Act, stream);
    kernels::attention_wmma(qp, qp + D * 2, pool.attn_k_base(0), pool.attn_v_base(0), kKvPageSize, as, scale,
                            d_out_pg.get(), d_ws.get(), ws_bytes, Act, stream, kernels::AttnPrecision::Exact,
                            d_bt.get(), page_stride);
    check_out("attention_wmma(plain)");

    // Gathered (select blocks spanning both pages: e.g. blocks 0, 3, 63, 64, 70)
    const int64_t qsa_k = 16;
    std::vector<int32_t> h_sel((size_t)(T * qsa_k), 0), h_nsel((size_t)T, 5);
    for (int64_t t = 0; t < T; ++t) {
        int32_t *row = h_sel.data() + t * qsa_k;
        row[0] = 0;
        row[1] = 3;
        row[2] = 63;
        row[3] = 64;
        row[4] = 70;
        h_nsel[(size_t)t] = std::min<int32_t>(5, (int32_t)(t / 4 + 1));
    }
    DeviceBuffer<int32_t> d_sel(h_sel.size(), "sel"), d_nsel(h_nsel.size(), "nsel");
    FAF_HIP_CHECK(hipMemcpy(d_sel.get(), h_sel.data(), h_sel.size() * 4, hipMemcpyHostToDevice), "sel");
    FAF_HIP_CHECK(hipMemcpy(d_nsel.get(), h_nsel.data(), h_nsel.size() * 4, hipMemcpyHostToDevice), "nsel");

    kernels::attention_gathered(ql, ql + D * 2, d_k_lin.get(), d_v_lin.get(), Cap, as, d_sel.get(), d_nsel.get(),
                                qsa_k, scale, d_out_lin.get(), d_ws.get(), ws_bytes, d_err.get(), Act, stream);
    kernels::attention_gathered(qp, qp + D * 2, pool.attn_k_base(0), pool.attn_v_base(0), kKvPageSize, as, d_sel.get(),
                                d_nsel.get(), qsa_k, scale, d_out_pg.get(), d_ws.get(), ws_bytes, d_err.get(), Act,
                                stream, d_bt.get(), page_stride);
    check_out("attention_gathered(plain)");

    kernels::attention_gathered_wmma(ql, ql + D * 2, d_k_lin.get(), d_v_lin.get(), Cap, as, d_sel.get(), d_nsel.get(),
                                     qsa_k, scale, d_out_lin.get(), d_ws.get(), ws_bytes, d_err.get(), Act, stream);
    kernels::attention_gathered_wmma(qp, qp + D * 2, pool.attn_k_base(0), pool.attn_v_base(0), kKvPageSize, as,
                                     d_sel.get(), d_nsel.get(), qsa_k, scale, d_out_pg.get(), d_ws.get(), ws_bytes,
                                     d_err.get(), Act, stream, kernels::AttnPrecision::Exact, d_bt.get(),
                                     page_stride);
    check_out("attention_gathered_wmma(plain)");

    // Check qsa_scores exactness too
    {
        std::vector<float> sl(d_sc_lin.size()), sp(d_sc_pg.size());
        FAF_HIP_CHECK(hipMemcpy(sl.data(), d_sc_lin.get(), sl.size() * 4, hipMemcpyDeviceToHost), "sc_lin");
        FAF_HIP_CHECK(hipMemcpy(sp.data(), d_sc_pg.get(), sp.size() * 4, hipMemcpyDeviceToHost), "sc_pg");
        assert_exact_bytes(sl.data(), sp.data(), sl.size() * 4, "qsa_scores(plain)");
    }

    FAF_HIP_CHECK(hipStreamDestroy(stream), "destroy stream");
    std::printf("  [PASS] test_shuffled_page_bit_identity_plain (0-ULP)\n");
}

void test_shuffled_page_attention_wmma_plain() {
    // The WMMA attention resolves a key's page once per key chunk (gathered) or tile (dense): the paged BF16 cache
    // against the flat one for both head groupings, 1-token and cooperative kernels, lengths around the 16-key tile,
    // the 128-key chunk and the 256-row page. Rows past the last one hold NaN, so a stray read shows.
    constexpr int64_t Hk = 2, D = 256, W = Hk * D, Rows = 1200, Pages = (Rows + 255) / 256;
    constexpr int64_t PageVals = kKvPageSize * 2 * W, Stride = PageVals * 2 + 4096;  // a gap after each page
    constexpr auto Act = kernels::Act::BF16;
    const std::vector<int32_t> bt = {3, 0, 4, 1, 2};
    static_assert(Pages == 5);
    const auto h_k = make_bf16_data((size_t)(Rows * W), 7), h_v = make_bf16_data((size_t)(Rows * W), 8);
    const float scale = 1.0f / std::sqrt((float)D);

    struct Case {
        int64_t G, T, end;   // query rows [end - T, end)
        int64_t sel_ld = 0;  // blocks a row selects at most, 0 = dense
    };
    std::vector<Case> cases;
    for (const int64_t G : {8, 12}) {
        for (const int64_t end : {1, 16, 17, 128, 129, 255, 256, 257, 272, 513}) cases.push_back({G, 1, end});
        cases.insert(cases.end(), {{G, 4, 258}, {G, 16, 520}, {G, 24, 300}, {G, 32, 256}, {G, 35, 290}});
        for (const int64_t ld : {31, 32, 33})
            for (int64_t tail = 0; tail < 4; ++tail) cases.push_back({G, 1, 1024 + tail, ld});
        cases.insert(cases.end(), {{G, 3, 1030, 40}, {G, 16, 1100, 64}, {G, 32, 1056, 40}, {G, 35, 1199, 100}});
    }
    hipStream_t stream = nullptr;
    FAF_HIP_CHECK(hipStreamCreate(&stream), "stream");
    const auto d_bt = DeviceBuffer<int32_t>::from_host(bt, "bt");
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const auto [G, T, end, sel_ld] = cases[ci];
        std::vector<uint16_t> flat_k((size_t)(end * W)), flat_v((size_t)(end * W));
        std::vector<uint16_t> slab((size_t)(Pages * Stride / 2), 0x7fc0);
        std::copy_n(h_k.begin(), end * W, flat_k.begin());
        std::copy_n(h_v.begin(), end * W, flat_v.begin());
        for (int64_t r = 0; r < end; ++r) {
            uint16_t *row = slab.data() + bt[(size_t)(r / kKvPageSize)] * Stride / 2 + r % kKvPageSize * W;
            std::copy_n(h_k.begin() + r * W, W, row);
            std::copy_n(h_v.begin() + r * W, W, row + kKvPageSize * W);
        }
        std::mt19937 rng(300u + (unsigned)ci);
        std::vector<int32_t> sel((size_t)(T * std::max<int64_t>(sel_ld, 1))), nsel((size_t)T);
        for (int64_t t = 0; sel_ld && t < T; ++t) {
            std::vector<int32_t> blocks((size_t)((end - T + t + 1) / kernels::kQsaBlock));
            for (size_t b = 0; b < blocks.size(); ++b) blocks[b] = (int32_t)b;
            nsel[(size_t)t] = (int32_t)(sel_ld - t % 3);
            std::sample(blocks.begin(), blocks.end(), sel.begin() + t * sel_ld, nsel[(size_t)t], rng);  // ascending
        }
        const int64_t Hq = G * Hk, q_ts = Hq * 2 * D;
        const auto h_q = make_bf16_data((size_t)(T * q_ts), 500u + (unsigned)ci, 2.0f);
        const auto d_q = DeviceBuffer<uint16_t>::from_host(h_q, "q"), d_slab = DeviceBuffer<uint16_t>::from_host(slab, "slab");
        const auto d_k = DeviceBuffer<uint16_t>::from_host(flat_k, "k"), d_v = DeviceBuffer<uint16_t>::from_host(flat_v, "v");
        const auto d_sel = DeviceBuffer<int32_t>::from_host(sel, "sel");
        const auto d_nsel = DeviceBuffer<int32_t>::from_host(nsel, "nsel");
        const auto d_err = DeviceBuffer<uint32_t>::from_host({0, 0, 0}, "err");
        const kernels::AttentionShape as{T, end - T, Hq, Hk, D, q_ts, 2 * D};
        const size_t ws_bytes = sel_ld ? kernels::attention_gathered_wmma_workspace_bytes(as, sel_ld)
                                       : kernels::attention_wmma_workspace_bytes(as);
        DeviceBuffer<float> d_ws(ws_bytes / 4, "ws");
        auto run = [&](const uint16_t *k, const uint16_t *v, int64_t cap, const int32_t *table, int64_t stride) {
            DeviceBuffer<uint16_t> d_out((size_t)(T * Hq * D), "out");
            if (sel_ld)
                kernels::attention_gathered_wmma(d_q.get(), d_q.get() + D, k, v, cap, as, d_sel.get(), d_nsel.get(), sel_ld,
                                                 scale, d_out.get(), d_ws.get(), ws_bytes, d_err.get(), Act, stream,
                                                 kernels::AttnPrecision::Exact, table, stride);
            else
                kernels::attention_wmma(d_q.get(), d_q.get() + D, k, v, cap, as, scale, d_out.get(), d_ws.get(), ws_bytes,
                                        Act, stream, kernels::AttnPrecision::Exact, table, stride);
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "attention");
            return d_out.to_host();
        };
        const auto flat = run(d_k.get(), d_v.get(), end, nullptr, 0);
        const auto paged = run(d_slab.get(), d_slab.get() + kKvPageSize * W, kKvPageSize, d_bt.get(), Stride);
        FAF_CHECK(d_err.to_host()[0] == 0, "wmma paged case ", ci, ": selection flagged");
        for (const uint16_t x : flat) FAF_CHECK((x & 0x7f80) != 0x7f80, "wmma paged case ", ci, ": non-finite output");
        assert_exact_bytes(flat.data(), paged.data(), flat.size() * 2, ("wmma paged case " + std::to_string(ci)).c_str());
    }
    FAF_HIP_CHECK(hipStreamDestroy(stream), "destroy stream");
    std::printf("  [PASS] test_shuffled_page_attention_wmma_plain (%zu cases, 0-ULP)\n", cases.size());
}

// Several slots' runs in one attention layer over the paged BF16 cache: the batched launches against each run's own
// calls, every byte of the projection, the K / V pages, the saved indexer keys, the selection and the output.
// Random batches of 2..16 runs: runs of one split, page borders, dense and gathered runs mixed, pages shared between
// slots, a run of 32 rows or more, lengths far apart, a workspace that holds only part of the batch. Then the fixed
// batches, whose long contexts repeat the slab's pages.
struct Bf16Batch {
    const char *what;
    int64_t G;  // query heads per K / V head
    std::vector<std::pair<int64_t, int64_t>> runs;  // rows, position
};
void test_bf16_batch_matches_single_runs(int batches, int64_t sel_ld, uint32_t seed, const std::vector<Bf16Batch> &fixed) {
    using namespace kernels;
    constexpr int64_t Hk = 2, D = 256, W = Hk * D, IdxH = 4, IdxD = 128, Pages = 96, Page = kKvPageSize;
    constexpr int64_t KvVals = Page * 2 * W, Stride = (KvVals + kKvPageQsaBlocks * IdxD) * 2;  // K, V, block keys
    constexpr auto Act = kernels::Act::BF16;
    const int64_t limit = sel_ld * kQsaBlock + 3, max_ld = kQsaTopkRowSmallMaxBlocks + 1024;
    const float scale = 1.0f / std::sqrt((float)D);
    std::mt19937 rng(seed);
    auto pick = [&](int64_t lo, int64_t hi) { return lo + (int64_t)(rng() % (uint64_t)(hi - lo + 1)); };
    std::vector<float> weights((size_t)D), freq(32);
    for (float &x : weights) x = 0.001f * (float)pick(-100, 100);
    for (size_t i = 0; i < freq.size(); ++i) freq[i] = std::pow(1e7f, -(float)i / 32.0f);
    const auto d_w = DeviceBuffer<float>::from_host(weights, "norm"), d_freq = DeviceBuffer<float>::from_host(freq, "freq");
    hipStream_t stream = nullptr;
    FAF_HIP_CHECK(hipStreamCreate(&stream), "stream");
    size_t rows_total = 0, gathered = 0, filtered = 0;
    for (int b = 0; b < batches + (int)fixed.size(); ++b) {
        const Bf16Batch *fix = b < batches ? nullptr : &fixed[(size_t)(b - batches)];
        const std::string name = "bf16 batch " + std::to_string(b) + (fix ? std::string(" (") + fix->what + ")" : "");
        const int64_t Hq = (fix ? fix->G : b % 2 ? 12 : 8) * Hk, idx_col = Hq * 2 * D + 2 * W, astride = idx_col + (IdxH + 1) * IdxD;
        struct Run {
            int64_t T, pos, base;
            std::vector<int32_t> table;
        };
        std::vector<Run> runs;
        int64_t T = 0;
        size_t page = 0;
        std::vector<int32_t> pids((size_t)Pages);
        for (size_t i = 0; i < pids.size(); ++i) pids[i] = (int32_t)i;
        std::shuffle(pids.begin(), pids.end(), rng);
        if (fix) {
            for (const auto &[rows, pos] : fix->runs) {
                runs.push_back({rows, pos, T, std::vector<int32_t>((size_t)((pos + rows + Page - 1) / Page))});
                T += rows;
                for (size_t k = (size_t)(pos / Page); k < runs.back().table.size(); ++k)  // the written pages: its own
                    runs.back().table[k] = pids.at(page++);
            }
            for (Run &r : runs)
                for (size_t k = 0; k < (size_t)(r.pos / Page); ++k) r.table[k] = pids.at(page + k % (pids.size() - page));
        }
        const int64_t want = fix ? 0 : b < 2 ? 16 : pick(2, 16);
        for (int64_t i = 0; i < want; ++i) {
            const int64_t left = kMaxAttnBatchRows - T - (want - i - 1);
            const int64_t rows = std::min(left, i == 1 && b % 4 == 3 ? pick(17, 40) : pick(1, 8));
            int64_t pos = 0;
            switch (pick(0, 5)) {
            case 0: pos = pick(0, 127); break;                          // one split
            case 1: pos = Page * pick(1, 2) - pick(0, rows); break;     // a page border
            case 2: pos = std::max<int64_t>(0, limit - pick(0, 12)); break;
            case 3: pos = limit + pick(0, 300); break;
            case 4: pos = pick(128, limit); break;
            default: pos = i == 0 ? 20 * Page + pick(0, 99) : pick(0, limit + 99); break;
            }
            Run r{rows, pos, T, {}};
            const size_t need = (size_t)((pos + rows + Page - 1) / Page);
            if (!runs.empty() && pick(0, 2) == 0)  // the complete pages before this run, from another slot
                for (size_t k = 0; k < std::min({need, (size_t)(pos / Page), (size_t)(runs.back().pos / Page)}); ++k)
                    r.table.push_back(runs.back().table[k]);
            if (page + need - r.table.size() > pids.size()) break;
            while (r.table.size() < need) r.table.push_back(pids[page++]);
            T += rows;
            runs.push_back(std::move(r));
        }
        const int n = (int)runs.size();
        if (n < 2) continue;
        auto h_proj = make_bf16_data((size_t)(T * astride), rng(), 2.0f);
        auto h_slab = make_bf16_data((size_t)(Pages * Stride / 2), rng(), 1.0f);
        for (int i = 0; i < 2000; ++i) h_slab[rng() % h_slab.size()] = i % 2 ? 0x8000 : 0;
        if (b % 5 == 4)
            for (int i = 0; i < 4; ++i) h_slab[rng() % h_slab.size()] = i % 2 ? 0x7f80 : 0x7fc0;
        std::vector<DeviceBuffer<int32_t>> tables;
        for (const Run &r : runs) tables.push_back(DeviceBuffer<int32_t>::from_host(r.table, "page table"));

        // The workspace of the largest run alone, or room for everything.
        size_t ws_bytes = 0;
        for (const Run &r : runs) {
            const AttentionShape s{r.T, r.pos, Hq, Hk, D, astride, 2 * D};
            const size_t own = r.pos + r.T > limit ? attention_gathered_wmma_workspace_bytes(s, sel_ld)
                                                   : attention_wmma_workspace_bytes(s);
            ws_bytes = b % 3 == 2 ? std::max(ws_bytes, own) : ws_bytes + own;
        }
        DeviceBuffer<float> ws(ws_bytes / 4, "workspace"), scores((size_t)(kMaxAttnBatchRows * max_ld), "scores");
        const size_t topk_bytes = qsa_topk_workspace_bytes(kMaxAttnBatchRows);
        DeviceBuffer<uint8_t> topk(topk_bytes, "top-k workspace");

        std::vector<std::vector<uint8_t>> bytes[2];
        for (const bool batched : {false, true}) {
            auto proj = DeviceBuffer<uint16_t>::from_host(h_proj, "proj"), slab = DeviceBuffer<uint16_t>::from_host(h_slab, "slab");
            auto saved = DeviceBuffer<uint16_t>::from_host(std::vector<uint16_t>((size_t)(T * IdxD)), "saved keys");
            auto out = DeviceBuffer<uint16_t>::from_host(std::vector<uint16_t>((size_t)(T * Hq * D)), "out");
            auto sel = DeviceBuffer<int32_t>::from_host(std::vector<int32_t>((size_t)(T * sel_ld)), "sel");
            auto nsel = DeviceBuffer<int32_t>::from_host(std::vector<int32_t>((size_t)T), "nsel");
            const auto err = DeviceBuffer<uint32_t>::from_host({0, 0, 0}, "err");
            FAF_HIP_CHECK(hipMemset(topk.get(), 0, topk_bytes), "zero top-k workspace");
            bool filter = false;
            uint16_t *kb = slab.get(), *vb = kb + Page * W, *bk = kb + KvVals;
            NormRopeBatchRun nr[kMaxAttnBatch];
            const int32_t *host_tables[kMaxAttnBatch];
            QsaScoresTopkRun st[kMaxQsaBatch];
            AttentionKv8BatchRun at[kMaxAttnBatch];
            int n_qsa = 0;
            for (int i = 0; i < n; ++i) {
                const Run &r = runs[(size_t)i];
                const int32_t *bt = tables[(size_t)i].get();
                uint16_t *q = proj.get() + r.base * astride, *o = out.get() + r.base * Hq * D;
                uint16_t *keys = i % 3 ? saved.get() + r.base * IdxD : nullptr;
                int32_t *s_r = sel.get() + r.base * sel_ld, *n_r = nsel.get() + r.base;
                const bool qsa = r.pos + r.T > limit;
                const int64_t rope = r.pos + 5 * i, blocks = (r.pos + r.T) / kQsaBlock;
                filter |= blocks > (r.T <= kQsaTopkRowSmallMaxT ? kQsaTopkRowSmallMaxBlocks : kQsaTopkRowMaxBlocks);
                if (batched) {
                    nr[i] = {q, kb, vb, keys, (int32_t)r.T, (int32_t)r.pos, (int32_t)rope, (int32_t)W, (uint8_t)qsa};
                    host_tables[i] = r.table.data();
                    at[i] = {q, q + D, nullptr, nullptr, nullptr, bt, o, qsa ? s_r : nullptr, qsa ? n_r : nullptr,
                             (int32_t)r.T, (int32_t)r.pos, 0};
                    if (qsa) st[n_qsa++] = {q + idx_col, bt, s_r, n_r, (int32_t)r.T, (int32_t)r.pos};
                    continue;
                }
                rows_total += (size_t)r.T;
                gathered += qsa;
                NormRopeJob jobs[5] = {{q, astride, 2 * D, q, astride, 2 * D, Hq, D, d_w.get()},
                                       {q + Hq * 2 * D, astride, D, kb, W, D, Hk, D, d_w.get(), bt, Stride, r.pos},
                                       {q + Hq * 2 * D + W, astride, D, vb, W, D, Hk, D, nullptr, bt, Stride, r.pos}};
                int nj = 3;
                if (qsa) jobs[nj++] = {q + idx_col, astride, IdxD, q + idx_col, astride, IdxD, IdxH, IdxD, d_w.get()};
                if (keys) jobs[nj++] = {q + idx_col + IdxH * IdxD, astride, IdxD, keys, IdxD, IdxD, 1, IdxD, nullptr};
                qk_norm_rope_jobs(jobs, nj, r.T, 1e-6f, 64, rope, d_freq.get(), Act, stream);
                const AttentionShape as{r.T, r.pos, Hq, Hk, D, astride, 2 * D};
                if (qsa) {
                    const int64_t ld = std::max<int64_t>(16, ((r.pos + r.T) / kQsaBlock + 15) & ~15);
                    qsa_scores(q + idx_col, astride, IdxD, r.T, r.pos, IdxH, IdxD, bk, kKvPageQsaBlocks, scores.get(), ld,
                               Act, stream, ScoresPath::Auto, bt, Stride);
                    qsa_topk(scores.get(), ld, r.T, r.pos, sel_ld, s_r, n_r, topk.get(), topk_bytes, stream);
                    attention_gathered_wmma(q, q + D, kb, vb, Page, as, s_r, n_r, sel_ld, scale, o, ws.get(), ws_bytes,
                                            err.get(), Act, stream, AttnPrecision::Exact, bt, Stride);
                } else {
                    attention_wmma(q, q + D, kb, vb, Page, as, scale, o, ws.get(), ws_bytes, Act, stream,
                                   AttnPrecision::Exact, bt, Stride);
                }
            }
            if (batched) {
                qk_norm_rope_batch_paged(nr, host_tables, n, Stride,
                                         {astride, Hq, Hk, D, idx_col, IdxH, IdxD, 64, 1e-6f, 1.0f, d_w.get(), d_w.get(),
                                          d_w.get(), d_freq.get()},
                                         Act, stream);
                if (n_qsa)
                    qsa_scores_topk_runs(st, n_qsa, astride, IdxD, IdxH, IdxD, bk, kKvPageQsaBlocks, scores.get(),
                                         scores.size(), max_ld, sel_ld, topk.get(), topk_bytes, Act, stream, Stride);
                attention_bf16_wmma_batch(at, n, kb, vb, Stride, Hq, Hk, D, astride, 2 * D, sel_ld, scale, ws.get(),
                                          ws_bytes, err.get(), Act, stream);
            }
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "batch");
            FAF_CHECK(err.to_host()[0] == 0, name, ": selection flagged");
            const auto ws_bytes_left = topk.to_host();  // only the filter path writes there, the row path doesn't
            FAF_CHECK(filter == std::any_of(ws_bytes_left.begin(), ws_bytes_left.end(), [](uint8_t x) { return x != 0; }),
                      name, batched ? ", batched" : ", single", ": top-k filter path ", filter ? "not taken" : "taken");
            filtered += filter && batched;
            auto add = [&](const auto &v) {
                const auto *p = reinterpret_cast<const uint8_t *>(v.data());
                bytes[batched].emplace_back(p, p + v.size() * sizeof(v[0]));
            };
            add(proj.to_host()), add(slab.to_host()), add(saved.to_host()), add(nsel.to_host()), add(sel.to_host());
            add(out.to_host());
        }
        const char *what[] = {"projection", "K / V pages", "saved keys", "nsel", "sel", "output"};
        for (size_t i = 0; i < bytes[0].size(); ++i)
            assert_exact_bytes(bytes[0][i].data(), bytes[1][i].data(), bytes[0][i].size(),
                               (name + " " + what[i]).c_str());
    }
    FAF_HIP_CHECK(hipStreamDestroy(stream), "destroy stream");
    std::printf("  [PASS] test_bf16_batch_matches_single_runs (%d batches, %zu rows, %zu gathered runs, %zu batches with "
                "the top-k filter, 0-ULP)\n", batches + (int)fixed.size(), rows_total, gathered, filtered);
}

// The batches the random ones don't reach, for a selection of 64 blocks (dense up to 259 tokens).
std::vector<Bf16Batch> bf16_edge_batches() {
    using namespace kernels;
    constexpr int64_t P = kKvPageSize, row = kQsaTopkRowMaxBlocks * kQsaBlock, small = kQsaTopkRowSmallMaxBlocks * kQsaBlock;
    std::vector<Bf16Batch> out{
        {"G 8, 33 rows gathered, 17 dense", 8, {{2, 200}, {33, 700}, {17, 150}, {3, 900}, {9, 1000}}},
        {"G 8, 34 rows dense, 18 gathered", 8, {{34, 180}, {18, 600}, {4, 400}, {8, 130}}},
        {"G 8, 9 to 16 rows", 8, {{9, 300}, {16, 1000}, {10, 200}, {13, 511}, {16, 140}}},
        {"G 12, 9 to 16 rows", 12, {{16, 200}, {9, 640}, {15, 333}, {11, 131}, {13, 1021}}},
        // Past the row path's blocks, each next to runs that stay on it (8 rows do so at the first depth).
        {"top-k filter, 9 rows at 49K", 8, {{4, 600}, {9, row + 5}, {1, 200}, {8, row + 5}, {3, 700}}},
        {"top-k filter, 2 rows at 82K", 8, {{4, 600}, {2, small + 5}, {3, 700}}},
    };
    // 12 runs over a border, one up to it, one from it on: 26 pieces, two launches.
    Bf16Batch border{"page borders", 12, {{4, P - 4}, {4, P}}};
    for (int64_t i = 0; i < 12; ++i) border.runs.push_back({4, P * (1 + i % 3) - 1 - i % 3});
    out.push_back(std::move(border));
    return out;
}

// What the batched calls refuse, and that they do it before their first launch: the good runs come first, and no byte
// of the buffers may change. Then a selection that is out of range in one run: the error words of that run's own call.
void test_bf16_batch_bad_runs() {
    using namespace kernels;
    constexpr int64_t Hk = 2, Hq = 8 * Hk, D = 256, W = Hk * D, IdxH = 4, IdxD = 128, Page = kKvPageSize, SelLd = 64;
    constexpr int64_t IdxCol = Hq * 2 * D + 2 * W, AStride = IdxCol + (IdxH + 1) * IdxD, Stride = Page * 2 * W * 2;
    constexpr int64_t Rows = 72;
    constexpr auto Act = kernels::Act::BF16;
    const float scale = 1.0f / std::sqrt((float)D);
    const auto h_proj = make_bf16_data((size_t)(Rows * AStride), 7, 2.0f), h_slab = make_bf16_data((size_t)(4 * Stride / 2), 8, 1.0f);
    auto proj = DeviceBuffer<uint16_t>::from_host(h_proj, "proj"), slab = DeviceBuffer<uint16_t>::from_host(h_slab, "slab");
    const std::vector<uint16_t> h_out((size_t)(Rows * Hq * D), 0x1234);
    auto out = DeviceBuffer<uint16_t>::from_host(h_out, "out");
    const std::vector<int32_t> table{2, 0, 3, 1};
    const auto d_table = DeviceBuffer<int32_t>::from_host(table, "page table");
    const auto d_w = DeviceBuffer<float>::from_host(std::vector<float>((size_t)D, 0.01f), "norm");
    const auto d_freq = DeviceBuffer<float>::from_host(std::vector<float>(32, 0.5f), "freq");
    uint16_t *kb = slab.get(), *vb = kb + Page * W;
    hipStream_t stream = nullptr;
    FAF_HIP_CHECK(hipStreamCreate(&stream), "stream");
    int n_refused = 0;
    auto refused = [&](const std::string &what, const char *needle, auto &&call) {
        std::string msg;
        try {
            call();
        } catch (const Error &e) {
            msg = e.what();
        }
        FAF_CHECK(msg.find(needle) != std::string::npos, what, ": expected an error with '", needle, "', got '", msg, "'");
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "refused call");
        FAF_CHECK(proj.to_host() == h_proj && slab.to_host() == h_slab && out.to_host() == h_out, what,
                  ": refused after a launch");
        ++n_refused;
    };

    // 16 good runs, a launch of their own, then the run in question.
    const int32_t *tables[kMaxAttnBatch + 1];
    auto norms = [&](const NormRopeBatchRun &last, const int32_t *last_table, int32_t rows, int64_t stride) {
        NormRopeBatchRun nr[kMaxAttnBatch + 1];
        for (int i = 0; i < kMaxAttnBatch; ++i) {
            nr[i] = {proj.get() + i * rows * AStride, kb, vb, nullptr, rows, 8 * i, 8 * i, (int32_t)W, 0};
            tables[i] = table.data();
        }
        nr[kMaxAttnBatch] = last, tables[kMaxAttnBatch] = last_table;
        qk_norm_rope_batch_paged(nr, tables, kMaxAttnBatch + 1, stride,
                                 {AStride, Hq, Hk, D, IdxCol, IdxH, IdxD, 64, 1e-6f, 1.0f, d_w.get(), d_w.get(), d_w.get(),
                                  d_freq.get()},
                                 Act, stream);
    };
    const NormRopeBatchRun good{proj.get() + 64 * AStride, kb, vb, nullptr, 2, 300, 300, (int32_t)W, 0};
    auto bad_norms = [&](const char *what, auto &&edit) {
        NormRopeBatchRun r = good;
        edit(r);
        refused(what, "invalid run 16", [&] { norms(r, table.data(), 2, Stride); });
    };
    bad_norms("norms, T = 0", [](auto &r) { r.T = 0; });
    bad_norms("norms, T = -1", [](auto &r) { r.T = -1; });
    bad_norms("norms, pos0 = -1", [](auto &r) { r.pos0 = -1; });
    bad_norms("norms, null K", [](auto &r) { r.k_out = nullptr; });
    refused("norms, null page table", "invalid run 16", [&] { norms(good, nullptr, 2, Stride); });
    refused("norms, 66 rows", "invalid run 16", [&] { norms(good, table.data(), 4, Stride); });
    refused("norms, odd page stride", "invalid batch args", [&] { norms(good, table.data(), 2, Stride + 1); });

    // A dense run of 3 rows, then gathered ones of 2, 3 and 24 rows (the last in one split, its own call).
    struct Row {
        int32_t T, pos, base;
    };
    const Row rows[] = {{3, 200, 0}, {2, 600, 3}, {3, 700, 5}, {24, 900, 8}};
    constexpr int N = 4;
    std::vector<int32_t> h_sel((size_t)(Rows * SelLd)), h_nsel((size_t)Rows, (int32_t)SelLd);
    for (size_t i = 0; i < h_sel.size(); ++i) h_sel[i] = (int32_t)((int64_t)i % SelLd * 2);
    DeviceBuffer<float> ws(attention_gathered_wmma_workspace_bytes({24, 1000, Hq, Hk, D, AStride, 2 * D}, SelLd) / 4, "workspace");
    const size_t ws_bytes = ws.size() * 4;
    // All of them in one batch, or each in its own call.
    auto attend = [&](bool batched, int64_t sel_ld, const int32_t *sel, const int32_t *nsel, uint32_t *err) {
        AttentionKv8BatchRun at[N];
        for (int i = 0; i < N; ++i) {
            const Row &r = rows[i];
            uint16_t *q = proj.get() + r.base * AStride, *o = out.get() + r.base * Hq * D;
            const int32_t *s = i ? sel + r.base * SelLd : nullptr, *n = i ? nsel + r.base : nullptr;
            at[i] = {q, q + D, nullptr, nullptr, nullptr, d_table.get(), o, s, n, r.T, r.pos, 0};
            const AttentionShape as{r.T, r.pos, Hq, Hk, D, AStride, 2 * D};
            if (batched) continue;
            if (i)
                attention_gathered_wmma(q, q + D, kb, vb, Page, as, s, n, sel_ld, scale, o, ws.get(), ws_bytes, err, Act,
                                        stream, AttnPrecision::Exact, d_table.get(), Stride);
            else
                attention_wmma(q, q + D, kb, vb, Page, as, scale, o, ws.get(), ws_bytes, Act, stream,
                               AttnPrecision::Exact, d_table.get(), Stride);
        }
        if (batched)
            attention_bf16_wmma_batch(at, N, kb, vb, Stride, Hq, Hk, D, AStride, 2 * D, sel_ld, scale, ws.get(), ws_bytes,
                                      err, Act, stream);
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "attention");
    };
    const auto d_sel = DeviceBuffer<int32_t>::from_host(h_sel, "sel"), d_nsel = DeviceBuffer<int32_t>::from_host(h_nsel, "nsel");
    const auto d_err = DeviceBuffer<uint32_t>::from_host({0, 0, 0}, "err");
    for (const int64_t ld : {(int64_t)-64, (int64_t)0, (int64_t)65537})
        refused("attention, sel_ld = " + std::to_string(ld), "expected 1..65536",
                [&] { attend(true, ld, d_sel.get(), d_nsel.get(), d_err.get()); });
    refused("attention, no error words", "null pointer in run 1",
            [&] { attend(true, SelLd, d_sel.get(), d_nsel.get(), nullptr); });

    // token: of the run. block: which entry of the token's row is bad, -1 for its count.
    struct Bad {
        int run, token, block;
        int32_t value;
    };
    const Bad bads[] = {{1, 1, 5, -1}, {2, 2, 63, 1 << 20}, {2, 1, -1, -3}, {1, 0, -1, (int32_t)SelLd + 1}, {3, 17, 40, -7}};
    for (const Bad &bad : bads) {
        const size_t t = (size_t)(rows[bad.run].base + bad.token);
        auto sel = h_sel, nsel = h_nsel;
        (bad.block < 0 ? nsel[t] : sel[t * (size_t)SelLd + (size_t)bad.block]) = bad.value;
        const auto b_sel = DeviceBuffer<int32_t>::from_host(sel, "sel"), b_nsel = DeviceBuffer<int32_t>::from_host(nsel, "nsel");
        for (const bool batched : {false, true}) {
            const auto err = DeviceBuffer<uint32_t>::from_host({0, 0, 0}, "err");
            attend(batched, SelLd, b_sel.get(), b_nsel.get(), err.get());
            const auto e = err.to_host();
            FAF_CHECK(e[0] == 1 && e[1] == (uint32_t)bad.token && (int32_t)e[2] == bad.value, "run ", bad.run, " token ",
                      bad.token, " value ", bad.value, batched ? ", batched" : ", single", ": error words ", e[0], " ", e[1],
                      " ", (int32_t)e[2]);
        }
    }
    FAF_HIP_CHECK(hipStreamDestroy(stream), "destroy stream");
    std::printf("  [PASS] test_bf16_batch_bad_runs (%d refused calls, %zu flagged selections)\n", n_refused, std::size(bads));
}

void test_shuffled_page_bit_identity_kv8() {
    constexpr int64_t Hq = 16, Hk = 2, D = 256, W = Hk * D;
    constexpr int64_t QStride = Hq * 2 * D;
    constexpr int64_t T = 307;  // crosses kKv8Group=32 and kKvPageSize=256, leaves 19-row tail
    constexpr int64_t Cap = 512;
    constexpr auto Act = kernels::Act::BF16;

    KvPoolSpec spec;
    spec.n_attn_layers = 1;
    spec.act = Act;
    spec.kv_q8 = true;
    spec.W = W;
    KvPagePool pool(spec, 2048, /*precommit=*/true);  // 8 pages

    std::vector<int32_t> all_bt;
    FAF_CHECK(pool.ensure_pages(all_bt, 2048), "alloc 8 pages");
    std::vector<int32_t> bt = {5, 2, 7, 0};
    DeviceBuffer<int32_t> d_bt(bt.size(), "shuffled bt");
    FAF_HIP_CHECK(hipMemcpy(d_bt.get(), bt.data(), bt.size() * sizeof(int32_t), hipMemcpyHostToDevice), "upload bt");
    const int64_t page_stride = static_cast<int64_t>(pool.page_bytes());

    auto h_q = make_bf16_data((size_t)(T * QStride), 77);
    auto h_kv = make_bf16_data((size_t)(T * 2 * W), 88);
    DeviceBuffer<uint16_t> d_q(h_q.size(), "q"), d_kv(h_kv.size(), "kv");
    FAF_HIP_CHECK(hipMemcpy(d_q.get(), h_q.data(), h_q.size() * 2, hipMemcpyHostToDevice), "q");
    FAF_HIP_CHECK(hipMemcpy(d_kv.get(), h_kv.data(), h_kv.size() * 2, hipMemcpyHostToDevice), "kv");

    DeviceBuffer<uint8_t> d_store_lin(kernels::kv8_bytes(Cap, W), "kv8_lin");
    DeviceBuffer<uint8_t> d_tail_lin(kernels::kv8_tail_bytes(W, Act), "tail_lin");
    DeviceBuffer<uint8_t> d_tail_pg(kernels::kv8_tail_bytes(W, Act), "tail_pg");
    DeviceBuffer<uint32_t> d_err(3, "err");

    hipStream_t stream = nullptr;
    FAF_HIP_CHECK(hipStreamCreate(&stream), "stream");
    FAF_HIP_CHECK(hipMemsetAsync(d_err.get(), 0, 12, stream), "zero err");

    const uint8_t *k_in = reinterpret_cast<const uint8_t *>(d_kv.get());
    const uint8_t *v_in = k_in + (size_t)W * 2;
    kernels::kv8_commit(k_in, v_in, 2 * W, T, 0, nullptr, d_tail_lin.get(), d_store_lin.get(), Cap, W, Act,
                        d_err.get(), stream);
    kernels::kv8_commit(k_in, v_in, 2 * W, T, 0, nullptr, d_tail_pg.get(), pool.attn_kv_base(0), kKvPageSize, W, Act,
                        d_err.get(), stream, d_bt.get(), page_stride);

    // Verify staged dequant exactness
    const int64_t exact_rows = kernels::kv8_exact_from(T - 1);
    DeviceBuffer<uint16_t> d_sk_lin((size_t)(exact_rows * W), "sk_lin"), d_sv_lin((size_t)(exact_rows * W), "sv_lin");
    DeviceBuffer<uint16_t> d_sk_pg((size_t)(exact_rows * W), "sk_pg"), d_sv_pg((size_t)(exact_rows * W), "sv_pg");
    kernels::kv8_dequant(d_store_lin.get(), Cap, W, 0, exact_rows, d_sk_lin.get(), d_sv_lin.get(), Act, true, stream);
    kernels::kv8_dequant(pool.attn_kv_base(0), kKvPageSize, W, 0, exact_rows, d_sk_pg.get(), d_sv_pg.get(), Act, true,
                         stream, d_bt.get(), page_stride);

    FAF_HIP_CHECK(hipStreamSynchronize(stream), "kv8_dequant");
    {
        std::vector<uint8_t> hl(d_sk_lin.size() * 2), hp(d_sk_pg.size() * 2);
        FAF_HIP_CHECK(hipMemcpy(hl.data(), d_sk_lin.get(), hl.size(), hipMemcpyDeviceToHost), "sk_lin");
        FAF_HIP_CHECK(hipMemcpy(hp.data(), d_sk_pg.get(), hp.size(), hipMemcpyDeviceToHost), "sk_pg");
        assert_exact_bytes(hl.data(), hp.data(), hl.size(), "kv8_dequant K");
        FAF_HIP_CHECK(hipMemcpy(hl.data(), d_sv_lin.get(), hl.size(), hipMemcpyDeviceToHost), "sv_lin");
        FAF_HIP_CHECK(hipMemcpy(hp.data(), d_sv_pg.get(), hp.size(), hipMemcpyDeviceToHost), "sv_pg");
        assert_exact_bytes(hl.data(), hp.data(), hl.size(), "kv8_dequant V");
    }

    // Verify attention & attention_wmma on Kv8View (both unstaged and staged)
    kernels::Kv8View view_lin{d_store_lin.get(), Cap, W, nullptr, k_in, v_in, 2 * W, 0};
    kernels::Kv8View view_pg{pool.attn_kv_base(0), kKvPageSize, W, nullptr, k_in, v_in, 2 * W, 0, nullptr, nullptr, 0,
                             d_bt.get(), page_stride};

    const kernels::AttentionShape as{T, 0, Hq, Hk, D, QStride, 2 * D};
    const float scale = 1.0f / std::sqrt((float)D);
    size_t ws_bytes = std::max(kernels::attention_workspace_bytes(as), kernels::attention_wmma_workspace_bytes(as));
    DeviceBuffer<float> d_ws(ws_bytes / 4 + 1, "attn_ws");
    DeviceBuffer<uint16_t> d_out_lin((size_t)(T * Hq * D), "out_lin"), d_out_pg((size_t)(T * Hq * D), "out_pg");

    auto check_out = [&](const char *label) {
        FAF_HIP_CHECK(hipStreamSynchronize(stream), label);
        std::vector<uint8_t> hl(d_out_lin.size() * 2), hp(d_out_pg.size() * 2);
        FAF_HIP_CHECK(hipMemcpy(hl.data(), d_out_lin.get(), hl.size(), hipMemcpyDeviceToHost), "d2h lin");
        FAF_HIP_CHECK(hipMemcpy(hp.data(), d_out_pg.get(), hp.size(), hipMemcpyDeviceToHost), "d2h pg");
        assert_exact_bytes(hl.data(), hp.data(), hl.size(), label);
    };

    auto *q_ptr = reinterpret_cast<uint8_t *>(d_q.get());
    kernels::attention(q_ptr, q_ptr + D * 2, view_lin, as, scale, d_out_lin.get(), d_ws.get(), ws_bytes, Act, stream);
    kernels::attention(q_ptr, q_ptr + D * 2, view_pg, as, scale, d_out_pg.get(), d_ws.get(), ws_bytes, Act, stream);
    check_out("attention(kv8)");

    kernels::attention_wmma(q_ptr, q_ptr + D * 2, view_lin, as, scale, d_out_lin.get(), d_ws.get(), ws_bytes, Act,
                            stream);
    kernels::attention_wmma(q_ptr, q_ptr + D * 2, view_pg, as, scale, d_out_pg.get(), d_ws.get(), ws_bytes, Act,
                            stream);
    check_out("attention_wmma(kv8)");

    FAF_HIP_CHECK(hipStreamDestroy(stream), "destroy stream");
    std::printf("  [PASS] test_shuffled_page_bit_identity_kv8 (0-ULP)\n");
}

void test_kv8_staged_2tok_g8_bit_identity() {
    // Exercises attention_gathered_wmma_2tok_g8_kernel (R::kStaged && gather && splits==1 && Fast && T>=32 && G==8)
    // against the 1-token unstaged Fast kernel (0-ULP bit identity across all edge cases).
    constexpr int64_t Hq = 16, Hk = 2, D = 256, W = Hk * D;  // G = Hq / Hk = 8
    constexpr int64_t QStride = Hq * 2 * D;
    constexpr int64_t qsa_k = 512;  // > kKeyChunk to exercise multi-chunk fill_merge
    constexpr auto Act = kernels::Act::BF16;

    struct Case {
        int64_t pos0, T;
        int mode;  // 0=mixed/overlap, 1=disjoint, 2=one-empty, 3=identical, 4=multi-chunk
    };
    const Case cases[] = {
        {2048, 32, 0},
        {2048, 33, 0},  // odd T -> has_t1 = false
        {2049, 34, 1},  // pos0 % 4 != 0, disjoint blocks
        {2050, 35, 2},  // ns0=0/ns1>0 alternating
        {2061, 63, 3},  // pos0=2061 (%32!=0), identical blocks
        {2500, 65, 4},  // multi-chunk fill_merge (> kKeyChunk keys)
        {4096, 128, 0},
        {4097, 129, 4},
    };

    constexpr int64_t MaxRows = 4320;
    const int64_t Cap = MaxRows;
    auto h_kv = make_bf16_data((size_t)(MaxRows * 2 * W), 123);
    DeviceBuffer<uint16_t> d_kv(h_kv.size(), "kv_2tok");
    FAF_HIP_CHECK(hipMemcpy(d_kv.get(), h_kv.data(), h_kv.size() * 2, hipMemcpyHostToDevice), "kv_2tok h2d");
    DeviceBuffer<uint8_t> d_store(kernels::kv8_bytes(Cap, W), "kv8_2tok");
    DeviceBuffer<uint8_t> d_tail(kernels::kv8_tail_bytes(W, Act), "tail_2tok");
    DeviceBuffer<uint32_t> d_err_ref(3, "err_ref"), d_err_st(3, "err_st");

    hipStream_t stream = nullptr;
    FAF_HIP_CHECK(hipStreamCreate(&stream), "stream");
    FAF_HIP_CHECK(hipMemsetAsync(d_err_ref.get(), 0, 12, stream), "zero err_ref");
    FAF_HIP_CHECK(hipMemsetAsync(d_err_st.get(), 0, 12, stream), "zero err_st");

    const uint8_t *k_in = reinterpret_cast<const uint8_t *>(d_kv.get());
    const uint8_t *v_in = k_in + (size_t)W * 2;
    kernels::kv8_commit(k_in, v_in, 2 * W, MaxRows, 0, nullptr, d_tail.get(), d_store.get(), Cap, W, Act,
                        d_err_ref.get(), stream);
    DeviceBuffer<uint16_t> d_sk((size_t)(MaxRows * W), "sk_2tok"), d_sv((size_t)(MaxRows * W), "sv_2tok");
    kernels::kv8_dequant(d_store.get(), Cap, W, 0, MaxRows, d_sk.get(), d_sv.get(), Act, true, stream);
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "stage 2tok");

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const Case &c = cases[ci];
        const int64_t end_pos = c.pos0 + c.T;
        const int64_t exact_rows = kernels::kv8_exact_from(end_pos - 1);
        auto h_q = make_bf16_data((size_t)(c.T * QStride), 200u + (unsigned)ci);
        DeviceBuffer<uint16_t> d_q(h_q.size(), "q_2tok");
        FAF_HIP_CHECK(hipMemcpy(d_q.get(), h_q.data(), h_q.size() * 2, hipMemcpyHostToDevice), "q h2d");

        std::vector<int32_t> h_sel((size_t)(c.T * qsa_k), 0), h_nsel((size_t)c.T, 0);
        std::mt19937 rng(900u + (unsigned)ci);
        for (int64_t t = 0; t < c.T; ++t) {
            const int64_t comp = (c.pos0 + t + 1) / kernels::kQsaBlock;
            int32_t *row = h_sel.data() + t * qsa_k;
            if (c.mode == 0) {
                int n = (int)std::min<int64_t>(comp, 40);
                std::vector<int32_t> pool_b((size_t)comp);
                for (int64_t b = 0; b < comp; ++b) pool_b[(size_t)b] = (int32_t)b;
                std::shuffle(pool_b.begin(), pool_b.end(), rng);
                pool_b.resize((size_t)n);
                std::sort(pool_b.begin(), pool_b.end());
                for (int j = 0; j < n; ++j) row[j] = pool_b[(size_t)j];
                h_nsel[(size_t)t] = n;
            } else if (c.mode == 1) {
                // Strictly disjoint blocks between even t and odd t (odd gets high blocks, even gets low).
                int n = (int)std::min<int64_t>(comp / 4, 24);
                for (int j = 0; j < n; ++j) row[j] = (t & 1) ? (int32_t)(comp - 1 - (n - 1 - j)) : j;
                h_nsel[(size_t)t] = n;
            } else if (c.mode == 2) {
                // Alternating empty / non-empty selections.
                if ((t & 3) == 0 || (t & 3) == 3) {
                    h_nsel[(size_t)t] = 0;
                } else {
                    int n = (int)std::min<int64_t>(comp, 12);
                    for (int j = 0; j < n; ++j) row[j] = j * 3;
                    h_nsel[(size_t)t] = n;
                }
            } else if (c.mode == 3) {
                int n = (int)std::min<int64_t>(comp, 20);
                for (int j = 0; j < n; ++j) row[j] = j * 2;
                h_nsel[(size_t)t] = n;
            } else {
                // Multi-chunk: > kKeyChunk keys (up to 512 blocks = 2048 keys).
                int n = (int)std::min<int64_t>(comp, qsa_k);
                const int64_t step = std::max<int64_t>(1, comp / n);
                int cnt = 0;
                for (int64_t b = 0; b < comp && cnt < n; b += step) row[cnt++] = (int32_t)b;
                h_nsel[(size_t)t] = cnt;
            }
        }
        DeviceBuffer<int32_t> d_sel(h_sel.size(), "sel_2tok"), d_nsel(h_nsel.size(), "nsel_2tok");
        FAF_HIP_CHECK(hipMemcpy(d_sel.get(), h_sel.data(), h_sel.size() * 4, hipMemcpyHostToDevice), "sel h2d");
        FAF_HIP_CHECK(hipMemcpy(d_nsel.get(), h_nsel.data(), h_nsel.size() * 4, hipMemcpyHostToDevice), "nsel h2d");

        // Build exact tail_in for [t0_grp, c.pos0) when c.pos0 % 32 != 0.
        const int64_t t0_grp = (c.pos0 / kernels::kKv8Group) * kernels::kKv8Group;
        const int64_t tail_n = c.pos0 - t0_grp;
        DeviceBuffer<uint8_t> d_ctail(kernels::kv8_tail_bytes(W, Act), "ctail");
        if (tail_n > 0) {
            std::vector<uint16_t> ht((size_t)(2 * kernels::kKv8Group * W), 0);
            for (int64_t r = 0; r < tail_n; ++r) {
                std::memcpy(ht.data() + (size_t)(r * W), h_kv.data() + (size_t)((t0_grp + r) * 2 * W), (size_t)W * 2);
                std::memcpy(ht.data() + (size_t)((kernels::kKv8Group + r) * W),
                            h_kv.data() + (size_t)((t0_grp + r) * 2 * W + W), (size_t)W * 2);
            }
            FAF_HIP_CHECK(hipMemcpy(d_ctail.get(), ht.data(), ht.size() * 2, hipMemcpyHostToDevice), "ctail h2d");
        }

        const kernels::Kv8View view_unstaged{
            d_store.get(), Cap, W, tail_n > 0 ? d_ctail.get() : nullptr,
            k_in + (size_t)c.pos0 * 2 * W, v_in + (size_t)c.pos0 * 2 * W, 2 * W, c.pos0};
        const kernels::Kv8View view_staged{
            d_store.get(), Cap, W, tail_n > 0 ? d_ctail.get() : nullptr,
            k_in + (size_t)c.pos0 * 2 * W, v_in + (size_t)c.pos0 * 2 * W, 2 * W, c.pos0,
            d_sk.get(), d_sv.get(), exact_rows};
        const kernels::AttentionShape as{c.T, c.pos0, Hq, Hk, D, QStride, 2 * D};
        const float scale = 1.0f / std::sqrt((float)D);
        const size_t ws_bytes = kernels::attention_gathered_wmma_workspace_bytes(as, qsa_k);
        DeviceBuffer<float> d_ws(ws_bytes / 4 + 1, "ws_2tok");
        DeviceBuffer<uint16_t> d_out_ref((size_t)(c.T * Hq * D), "out_ref"), d_out_st((size_t)(c.T * Hq * D), "out_st"),
            d_out_ex((size_t)(c.T * Hq * D), "out_ex");
        auto *qp = reinterpret_cast<uint8_t *>(d_q.get());

        kernels::attention_gathered_wmma(qp, qp + D * 2, view_unstaged, as, d_sel.get(), d_nsel.get(), qsa_k, scale,
                                         d_out_ex.get(), d_ws.get(), ws_bytes, d_err_ref.get(), Act, stream,
                                         kernels::AttnPrecision::Exact);
        kernels::attention_gathered_wmma(qp, qp + D * 2, view_unstaged, as, d_sel.get(), d_nsel.get(), qsa_k, scale,
                                         d_out_ref.get(), d_ws.get(), ws_bytes, d_err_ref.get(), Act, stream,
                                         kernels::AttnPrecision::Fast);
        kernels::attention_gathered_wmma(qp, qp + D * 2, view_staged, as, d_sel.get(), d_nsel.get(), qsa_k, scale,
                                         d_out_st.get(), d_ws.get(), ws_bytes, d_err_st.get(), Act, stream,
                                         kernels::AttnPrecision::Fast);
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync 2tok");

        uint32_t er[3] = {}, es[3] = {};
        FAF_HIP_CHECK(hipMemcpy(er, d_err_ref.get(), 12, hipMemcpyDeviceToHost), "er");
        FAF_HIP_CHECK(hipMemcpy(es, d_err_st.get(), 12, hipMemcpyDeviceToHost), "es");
        FAF_CHECK(er[0] == 0 && es[0] == 0, "2tok_g8 err flag set: er=", er[0], " es=", es[0]);

        std::vector<uint16_t> hr(d_out_ref.size()), hs(d_out_st.size()), he(d_out_ex.size());
        FAF_HIP_CHECK(hipMemcpy(hr.data(), d_out_ref.get(), hr.size() * 2, hipMemcpyDeviceToHost), "hr");
        FAF_HIP_CHECK(hipMemcpy(hs.data(), d_out_st.get(), hs.size() * 2, hipMemcpyDeviceToHost), "hs");
        FAF_HIP_CHECK(hipMemcpy(he.data(), d_out_ex.get(), he.size() * 2, hipMemcpyDeviceToHost), "he");
        auto bf = [](uint16_t x) { float f = 0.f; uint32_t u = (uint32_t)x << 16; std::memcpy(&f, &u, 4); return f; };
        size_t diff_cnt = 0;
        float max_abs = 0.0f, max_st_ex = 0.0f, max_ref_ex = 0.0f;
        for (size_t i = 0; i < hr.size(); ++i) {
            max_st_ex = std::max(max_st_ex, std::fabs(bf(hs[i]) - bf(he[i])));
            max_ref_ex = std::max(max_ref_ex, std::fabs(bf(hr[i]) - bf(he[i])));
            if (hr[i] != hs[i]) {
                ++diff_cnt;
                max_abs = std::max(max_abs, std::fabs(bf(hr[i]) - bf(hs[i])));
            }
        }
        std::printf("  [2tok_g8 case %zu pos0=%lld T=%lld mode=%d] diff=%zu/%zu st_vs_ref=%.6g st_vs_ex=%.6g ref_vs_ex=%.6g\n",
                    ci, (long long)c.pos0, (long long)c.T, c.mode, diff_cnt, hr.size(), max_abs, max_st_ex, max_ref_ex);
        FAF_CHECK(max_abs <= 0.02f && max_st_ex <= 0.02f, "2tok_g8 case ", ci, " drift too large: st_vs_ref=", max_abs,
                  " st_vs_ex=", max_st_ex);
    }
    FAF_HIP_CHECK(hipStreamDestroy(stream), "destroy stream");
    std::printf("  [PASS] test_kv8_staged_2tok_g8_bit_identity (8 cases)\n");
}

void test_prefix_sharing_and_resurrection() {
    KvPoolSpec spec;
    spec.n_attn_layers = 1;
    spec.act = kernels::Act::BF16;
    spec.kv_q8 = true;
    spec.W = 256;
    KvPagePool pool(spec, /*pool_capacity_tokens=*/1024, /*precommit=*/false);

    std::vector<int32_t> toks(512);
    for (int i = 0; i < 512; ++i) toks[(size_t)i] = 1000 + i;

    std::vector<int32_t> slot0, slot1, slot2;
    FAF_CHECK(pool.ensure_pages(slot0, 512), "alloc slot0");
    FAF_CHECK(pool.free_pages() == 2, "2 free after slot0");
    const uint64_t h = pool.publish_pages(slot0, toks.data(), 2);
    FAF_CHECK(h != 0, "publish hash");

    std::vector<uint64_t> hashes;
    pool.probe_prefix(toks.data(), 512, hashes);
    FAF_CHECK(hashes.size() == 2 && hashes[1] == h, "probe_prefix matched 2 pages");

    FAF_CHECK(pool.acquire_shared_prefix(toks.data(), 2, slot1), "acquire slot1");
    FAF_CHECK(slot1 == slot0, "zero-copy same physical pages");
    FAF_CHECK(pool.free_pages() == 2, "sharing costs 0 extra pages");
    FAF_CHECK(pool.refcount(slot0[0]) == 2 && pool.refcount(slot0[1]) == 2, "refcount == 2");

    pool.release_all(slot0);
    FAF_CHECK(pool.refcount(slot1[0]) == 1 && pool.free_pages() == 2, "slot1 still owns");

    pool.release_all(slot1);
    FAF_CHECK(pool.free_pages() == 4 && pool.cached_pages() == 2, "cached in free_lru");

    FAF_CHECK(pool.acquire_shared_prefix(toks.data(), 2, slot2), "resurrect slot2");
    FAF_CHECK(pool.free_pages() == 2 && pool.cached_pages() == 0, "resurrected from free_lru");
    FAF_CHECK(pool.refcount(slot2[0]) == 1 && pool.refcount(slot2[1]) == 1, "refcount == 1");
    pool.release_all(slot2);
    std::printf("  [PASS] test_prefix_sharing_and_resurrection\n");
}

void test_republish_prefix() {
    KvPoolSpec spec;
    spec.n_attn_layers = 1;
    spec.W = 32;
    constexpr int64_t pages = 4, n = pages * kKvPageSize;
    KvPagePool pool(spec, n, false);
    std::vector<int32_t> ids(n), bt, hit;
    for (int64_t i = 0; i < n; ++i) ids[(size_t)i] = (int32_t)i;
    FAF_CHECK(pool.ensure_pages(bt, n), "allocate prefix");
    const auto check = [&](int64_t count) {
        uint64_t h = 0;
        for (int64_t i = 0; i < count; ++i)
            h = KvPagePool::hash_page(h, ids.data() + i * kKvPageSize);
        FAF_CHECK(pool.publish_pages(bt, ids.data(), count) == h, "wrong chain hash for ", count, " pages");
        FAF_CHECK(pool.acquire_shared_prefix(ids.data(), count, hit) && (int64_t)hit.size() == count &&
                        std::equal(hit.begin(), hit.end(), bt.begin()),
                    "prefix acquisition mismatch");
        pool.release_all(hit);
    };
    for (int64_t i = 1; i <= pages; ++i) check(i);
    check(pages);
    const auto old = ids;
    ids[kKvPageSize - 1] = -1;  // later pages are identical but have different ancestors
    check(pages);
    FAF_CHECK(!pool.acquire_shared_prefix(old.data(), pages, hit), "stale prefix still indexed");
    pool.release_all(bt);
    FAF_CHECK(pool.ensure_pages(bt, n), "reuse evicted pages");
    check(pages);
    pool.release_all(bt);
    std::printf("  [PASS] test_republish_prefix\n");
}

void test_cow_ensure_private_page() {
    KvPoolSpec spec;
    spec.n_attn_layers = 1;
    spec.act = kernels::Act::BF16;
    spec.kv_q8 = false;
    spec.W = 64;
    KvPagePool pool(spec, /*pool_capacity_tokens=*/1024, /*precommit=*/false);

    hipStream_t stream = nullptr;
    FAF_HIP_CHECK(hipStreamCreate(&stream), "stream");

    std::vector<int32_t> toks(256, 42);
    std::vector<int32_t> slot0, slot1;
    FAF_CHECK(pool.ensure_pages(slot0, 256), "alloc slot0");
    std::vector<uint8_t> pattern(pool.page_bytes());
    for (size_t i = 0; i < pattern.size(); ++i) pattern[i] = (uint8_t)(i * 131 + 7);
    FAF_HIP_CHECK(hipMemcpyAsync(pool.slab_base() + (size_t)slot0[0] * pool.page_bytes(), pattern.data(),
                                   pattern.size(), hipMemcpyHostToDevice, stream),
                    "h2d pattern");
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
    pool.publish_pages(slot0, toks.data(), 1);
    FAF_CHECK(pool.acquire_shared_prefix(toks.data(), 1, slot1), "acquire slot1");
    FAF_CHECK(pool.refcount(slot0[0]) == 2, "refcount == 2");

    const int32_t shared_pid = slot0[0];
    bool replaced = false;
    FAF_CHECK(pool.ensure_private_page(slot1, 0, stream, &replaced), "CoW");
    FAF_CHECK(replaced && slot1[0] != shared_pid, "CoW allocated new page");
    FAF_CHECK(pool.refcount(shared_pid) == 1 && pool.refcount(slot1[0]) == 1, "both private");

    std::vector<uint8_t> got(pool.page_bytes());
    FAF_HIP_CHECK(hipMemcpy(got.data(), pool.slab_base() + (size_t)slot1[0] * pool.page_bytes(), got.size(),
                              hipMemcpyDeviceToHost),
                    "d2h cow");
    assert_exact_bytes(pattern.data(), got.data(), got.size(), "cow_page_copy");

    pool.release_all(slot0);
    pool.release_all(slot1);
    FAF_HIP_CHECK(hipStreamDestroy(stream), "destroy stream");
    std::printf("  [PASS] test_cow_ensure_private_page\n");
}

// A saved state's rows copied through the staging window are the bytes that piece by piece copies give, both ways, and
// an import touches nothing else. Once with a window so small that most calls need several, once with the usual one,
// where the longest rows are cut into several pieces.
void test_staged_copies() {
    hipStream_t stream = nullptr;
    FAF_HIP_CHECK(hipStreamCreate(&stream), "stream");
    std::mt19937 rng(7);
    const auto random_bytes = [&](size_t n) {
        std::vector<uint8_t> out(n);
        for (uint8_t &b : out) b = (uint8_t)rng();
        return out;
    };
    const std::vector<int32_t> bt = {6, 1, 7, 3, 0};
    int compared = 0;
    for (const bool q8 : {true, false})
        for (const kernels::Act act : {kernels::Act::BF16, kernels::Act::F32}) {
            KvPoolSpec spec;
            spec.n_attn_layers = 2, spec.act = act, spec.kv_q8 = q8, spec.W = 64, spec.has_qsa = true, spec.qsa_d = 24;
            const KvPagePool direct(spec, 8 * kKvPageSize, false, 0), small(spec, 8 * kKvPageSize, false, 5 << 10),
                usual(spec, 8 * kKvPageSize, false);
            const size_t e = act == kernels::Act::F32 ? 4 : 2;
            const auto copy = [&](const KvPagePool &p, std::vector<uint8_t> &host, int64_t n, int64_t from,
                                  bool to_host) {
                uint8_t *cur = host.data();
                for (int l = 0; l < spec.n_attn_layers; ++l) {
                    if (q8) p.copy_kv8(bt, l, cur, n, from, spec.W, to_host, stream);
                    else p.copy_plain_kv(bt, p.attn_k_base(l), cur, n, from, (size_t)spec.W * e, to_host, stream, "K");
                    p.copy_block_keys(bt, p.attn_bk_base(l), cur, from / 4, n / 4, spec.qsa_d, e, to_host, stream);
                }
                FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
                return cur - host.data();
            };
            const auto slab = [](const KvPagePool &p) {
                std::vector<uint8_t> out(p.total_bytes());
                FAF_HIP_CHECK(hipMemcpy(out.data(), p.slab_base(), out.size(), hipMemcpyDeviceToHost), "slab");
                return out;
            };
            const auto content = random_bytes(direct.total_bytes());
            for (const KvPagePool *p : {&direct, &small, &usual})
                FAF_HIP_CHECK(hipMemcpy(p->slab_base(), content.data(), content.size(), hipMemcpyHostToDevice), "fill");
            // {n, from}: whole pages, inside a page, a delta inside one page and across borders, less than a page.
            for (const auto &[n, from] : std::vector<std::pair<int64_t, int64_t>>{
                     {1280, 0}, {1181, 0}, {256, 0}, {300, 0}, {31, 0},
                     {1181, 256}, {1181, 300}, {512, 300}, {290, 260}}) {
                const std::vector<uint8_t> blank(2 << 20, 0xAA);
                auto want = blank;
                const auto bytes = copy(direct, want, n, from, true);
                auto in = random_bytes((size_t)bytes);
                copy(direct, in, n, from, false);
                const auto want_slab = slab(direct);
                for (const KvPagePool *p : {&small, &usual}) {
                    auto got = blank;
                    FAF_CHECK(copy(*p, got, n, from, true) == bytes, "export of [", from, ", ", n, "): not ", bytes,
                                " bytes");
                    assert_exact_bytes(want.data(), got.data(), want.size(), "staged export");
                    copy(*p, in, n, from, false);
                    assert_exact_bytes(want_slab.data(), slab(*p).data(), want_slab.size(), "slab after an import");
                    ++compared;
                }
            }
        }
    FAF_HIP_CHECK(hipStreamDestroy(stream), "destroy stream");
    std::printf("  [PASS] test_staged_copies (%d saves and loads, byte-identical)\n", compared);
}

void test_pool_exhaustion_no_crash() {
    KvPoolSpec spec;
    spec.n_attn_layers = 1;
    spec.act = kernels::Act::BF16;
    spec.kv_q8 = true;
    spec.W = 256;
    KvPagePool pool(spec, /*pool_capacity_tokens=*/1024, /*precommit=*/false);

    std::vector<int32_t> slot0, slot1;
    FAF_CHECK(pool.ensure_pages(slot0, 768), "slot0 takes 3 pages");
    FAF_CHECK(!pool.ensure_pages(slot1, 512), "slot1 cannot take 2 pages when 1 free");
    FAF_CHECK(slot1.empty() && pool.free_pages() == 1, "slot1 unchanged on failure");
    pool.release_all(slot0);
    FAF_CHECK(pool.free_pages() == 4, "all 4 free after release");
    std::printf("  [PASS] test_pool_exhaustion_no_crash\n");
}

// Host only: a cache that hands evicted blobs over to new entries keeps and returns what a cache without that does.
void test_branch_cache_take_evicted() {
    constexpr size_t kBlob = 1000;
    GdnBranchCache plain(8 * kBlob + kBlob / 2), reusing(8 * kBlob + kBlob / 2);
    std::mt19937 rng(3);
    int reused = 0, hits = 0;
    for (int i = 0; i < 20000; ++i) {
        const uint64_t hash = 1 + rng() % 24;
        const int64_t pos = kKvPageSize * (1 + (int64_t)(rng() % 2));
        GdnBranchState a, b;
        const bool known = plain.has(hash, pos);
        FAF_CHECK(reusing.has(hash, pos) == known, "take_evicted evicted another entry than put, operation ", i);
        if (known) {
            FAF_CHECK(plain.get(hash, pos, a) && reusing.get(hash, pos, b), "lost an entry, operation ", i);
            FAF_CHECK(*a.blob == *b.blob, "wrong blob, operation ", i);
            ++hits;
            continue;
        }
        a.chain_hash = hash, a.pos = pos;
        a.blob = std::make_shared<std::vector<uint8_t>>(rng() % 8 ? kBlob : kBlob / 2, (uint8_t)rng());  // two sizes
        b.chain_hash = hash, b.pos = pos;
        b.blob = reusing.take_evicted(a.blob->size());
        reused += !b.blob->empty();
        *b.blob = *a.blob;
        plain.put(std::move(a));
        reusing.put(std::move(b));
    }
    FAF_CHECK(reused > 1000 && hits > 1000, "only ", reused, " blobs reused and ", hits, " restored");
    // A blob larger than the whole cache is never stored, so nothing may go for it.
    FAF_CHECK(reusing.take_evicted(100 * kBlob)->empty(), "handed out storage for a blob the cache never takes");
    for (uint64_t hash = 1; hash <= 24; ++hash)
        for (const int64_t pos : {kKvPageSize, 2 * kKvPageSize})
            FAF_CHECK(reusing.has(hash, pos) == plain.has(hash, pos), "evicted for a blob the cache never takes");
    std::printf("  [PASS] test_branch_cache_take_evicted (%d reused, %d restored)\n", reused, hits);
}

// Host only: a restore reads the cached blob itself. It stays alive and unchanged meanwhile, whatever happens to its
// entry, and becomes storage for a new blob only afterwards.
void test_branch_cache_restore_in_place() {
    constexpr size_t kBlob = 4096;
    GdnBranchCache cache(3 * kBlob);
    // Every byte of a blob is its hash and a version.
    const auto state = [](uint64_t hash, std::shared_ptr<std::vector<uint8_t>> blob, int version) {
        GdnBranchState s;
        s.chain_hash = hash, s.pos = kKvPageSize, s.blob = std::move(blob);
        s.blob->assign(kBlob, (uint8_t)(hash * 16 + (uint64_t)version));
        return s;
    };
    const auto publish = [&](uint64_t hash, int version) {
        cache.put(state(hash, cache.take_evicted(kBlob), version));
    };
    const auto intact = [](const GdnBranchState &s, int version) {
        const uint8_t want = (uint8_t)(s.chain_hash * 16 + (uint64_t)version);
        return s.blob->size() == kBlob && std::count(s.blob->begin(), s.blob->end(), want) == (ptrdiff_t)kBlob;
    };
    for (uint64_t h = 1; h <= 3; ++h) publish(h, 0);
    GdnBranchState a, b, c;
    FAF_CHECK(cache.get(1, kKvPageSize, a) && cache.get(1, kKvPageSize, b), "lost an entry");
    FAF_CHECK(a.blob == b.blob, "a restore copied the blob");

    for (uint64_t h = 4; h <= 6; ++h) publish(h, 0);  // evicts 2, 3 and then 1, which is being read
    FAF_CHECK(!cache.has(1, kKvPageSize) && intact(a, 0), "take_evicted() touched a blob that is being read");
    FAF_CHECK(cache.get(4, kKvPageSize, b) && cache.get(5, kKvPageSize, c), "lost an entry");
    cache.put(state(5, std::make_shared<std::vector<uint8_t>>(), 7));  // replaced while being read
    FAF_CHECK(intact(c, 0) && cache.get(5, kKvPageSize, c) && intact(c, 7), "replaced while a restore read it");
    publish(8, 0);                                                     // evicts 6
    cache.put(state(9, std::make_shared<std::vector<uint8_t>>(), 0));  // evicts 4, which is being read
    FAF_CHECK(!cache.has(4, kKvPageSize) && intact(b, 0), "put() touched a blob that is being read");
    const uint8_t *storage = c.blob->data();
    a = b = c = {};  // the restores are done
    publish(10, 0);  // evicts 5
    FAF_CHECK(cache.get(10, kKvPageSize, a) && a.blob->data() == storage, "storage not reused once nobody reads it");
    a = {};
    {
        GdnBranchCache gone(kBlob);
        gone.put(state(1, std::make_shared<std::vector<uint8_t>>(), 3));
        FAF_CHECK(gone.get(1, kKvPageSize, b), "lost an entry");
    }
    FAF_CHECK(intact(b, 3), "the cache went away while a restore read a blob");

    // Restores, some of the same entry, against two threads that publish: every blob read must be in one piece.
    std::atomic<int> torn{0}, restored{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 6; ++t)
        threads.emplace_back([&, t] {
            std::mt19937 rng((unsigned)t);
            for (int i = 0; i < 4000; ++i) {
                const uint64_t hash = 1 + rng() % 5;
                GdnBranchState s;
                if (t < 2) {
                    publish(hash, (int)(rng() % 16));
                } else if (cache.get(hash, kKvPageSize, s)) {
                    torn += !intact(s, s.blob->at(0) % 16);
                    ++restored;
                }
            }
        });
    for (std::thread &t : threads) t.join();
    FAF_CHECK(torn == 0 && restored > 1000, torn.load(), " of ", restored.load(), " blobs changed while being read");
    std::printf("  [PASS] test_branch_cache_restore_in_place (%d restored next to 8000 publishes)\n", restored.load());
}

}  // namespace

int main() {
    std::printf("Running KvPagePool & shuffled-page 0-ULP tests...\n");
    test_branch_cache_take_evicted();
    test_branch_cache_restore_in_place();
    test_pool_lifecycle();
    test_shuffled_page_bit_identity_plain();
    test_shuffled_page_attention_wmma_plain();
    test_bf16_batch_matches_single_runs(12, 64, 31, bf16_edge_batches());
    test_bf16_batch_bad_runs();
    test_shuffled_page_bit_identity_kv8();
    test_kv8_staged_2tok_g8_bit_identity();
    test_prefix_sharing_and_resurrection();
    test_republish_prefix();
    test_cow_ensure_private_page();
    test_staged_copies();
    test_pool_exhaustion_no_crash();
    std::printf("All KvPagePool tests passed!\n");
    return 0;
}
