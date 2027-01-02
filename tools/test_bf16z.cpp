// Unit test + gfx1151 bandwidth benchmark for kernels/bf16z (0-ULP lossless 12-bpw BF16 KV cache).
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/attention_gqa.hpp"
#include "kernels/attention_mqa.hpp"
#include "kernels/attention_mqa_tiled.hpp"
#include "kernels/bf16z.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/kv_page_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace faf;
using namespace faf::kernels;

namespace {

uint16_t make_bf16_with_exp(uint8_t sign, uint8_t exp, uint8_t mant) {
    return static_cast<uint16_t>((uint32_t(sign & 1) << 15) | (uint32_t(exp) << 7) | (mant & 0x7Fu));
}

void test_host_roundtrip() {
    for (int64_t W : {256LL, 512LL}) {
        std::mt19937 rng(42 + (int)W);
        std::vector<uint16_t> src(kBf16zPageRows * W), dst(kBf16zPageRows * W);
        for (size_t i = 0; i < src.size(); ++i) {
            uint8_t e = (i % 997 == 0) ? static_cast<uint8_t>(rng() & 0xFFu)
                                       : static_cast<uint8_t>(kBf16zDefaultBase + (rng() % 15));
            src[i] = make_bf16_with_exp(rng() & 1, e, rng() & 0x7F);
        }
        src[0] = 0x0000; src[1] = 0x8000; src[2] = 0x7F80; src[3] = 0xFF80;
        src[4] = 0x7FC1; src[5] = 0x7F81; src[6] = 0x0001; src[7] = 0x807F;

        std::vector<uint8_t> plane(bf16z_plane_bytes(W), 0);
        std::vector<uint16_t> raw_fb(kBf16zPageRows * W, 0);
        bool ok = bf16z_encode_page_host(src.data(), W, kBf16zDefaultBase, plane.data(), raw_fb.data());
        FAF_CHECK(ok, "expected compressed fit for typical page W=", W);
        bf16z_decode_page_host(plane.data(), raw_fb.data(), W, dst.data());
        FAF_CHECK(src == dst, "host 0-ULP roundtrip mismatch W=", W);

        std::vector<uint16_t> noisy(kBf16zPageRows * W);
        for (auto &v : noisy) v = static_cast<uint16_t>(rng() & 0xFFFFu);
        bool ok2 = bf16z_encode_page_host(noisy.data(), W, kBf16zDefaultBase, plane.data(), raw_fb.data());
        FAF_CHECK(!ok2, "expected overflow fallback for random noise W=", W);
        bf16z_decode_page_host(plane.data(), raw_fb.data(), W, dst.data());
        FAF_CHECK(noisy == dst, "host raw-fallback 0-ULP mismatch W=", W);
    }
    std::printf("[PASS] bf16z host 0-ULP roundtrip (W=256/512, NaN/Inf/subnormals/overflow)\n");
}

void test_all_bf16_patterns_and_bases(hipStream_t stream) {
    constexpr int64_t W = 256;  // 256 rows * 256 cols = exactly 65,536 values!
    const size_t stride = bf16z_plane_bytes(W);
    std::vector<uint16_t> all_bits(kBf16zPageRows * W);
    for (size_t i = 0; i < all_bits.size(); ++i) all_bits[i] = static_cast<uint16_t>(i);
    auto d_src = DeviceBuffer<uint16_t>::from_host(all_bits, "all_bf16_src");
    auto d_out = DeviceBuffer<uint16_t>(all_bits.size(), "all_bf16_out");
    auto d_plane = DeviceBuffer<uint8_t>(stride, "all_bf16_plane");
    auto d_raw_slab = DeviceBuffer<uint16_t>(2 * kBf16zPageRows * W, "all_bf16_raw");
    auto d_next = DeviceBuffer<uint32_t>::from_host(std::vector<uint32_t>{0}, "all_bf16_next");
    auto d_err = DeviceBuffer<uint32_t>::from_host(std::vector<uint32_t>{0}, "all_bf16_err");
    auto d_state = DeviceBuffer<uint32_t>::from_host(std::vector<uint32_t>{0, 0}, "all_bf16_state");
    Bf16zOverflow ovf{d_raw_slab.get(), d_next.get(), d_err.get(), d_state.get(), 2, W};

    // Test both compressed (row-by-row with band values + subset of edge patterns) and raw-overflow modes.
    // Zero d_plane once; subsequent iterations let bf16z_encode_paged_plane reclaim the previous raw_slot!
    FAF_HIP_CHECK(hipMemsetAsync(d_plane.get(), 0, stride, stream), "zero plane");
    for (uint32_t base : {0u, 1u, 115u, 116u, 240u, 241u, 255u}) {
        // 1) All 65,536 patterns at once (raw overflow path)
        bf16z_encode_paged_plane(d_src.get(), W, kBf16zPageRows, 0, d_plane.get(), (int64_t)stride,
                                 nullptr, W, base, ovf, stream);
        bf16z_expand_paged_plane(d_plane.get(), (int64_t)stride, nullptr, W, 0, kBf16zPageRows,
                                 d_out.get(), W, ovf, stream);
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "all_bits raw sync");
        FAF_CHECK(d_err.to_host()[0] == 0u, "unexpected err_flag on base=", base);
        FAF_CHECK(d_out.to_host() == all_bits, "all 65536 raw mismatch base=", base);

        // 2) Compressed path with all 256 exponents (sign 0/1, mant 0/0x7F) spread across 256 rows (<= 2 escapes/row)
        std::vector<uint16_t> comp(kBf16zPageRows * W);
        for (int64_t r = 0; r < kBf16zPageRows; ++r) {
            for (int64_t c = 0; c < W; ++c) {
                if (c < 2) {
                    comp[r * W + c] = make_bf16_with_exp(static_cast<uint8_t>(c), static_cast<uint8_t>(r),
                                                         static_cast<uint8_t>((r + c * 127) & 0x7Fu));
                } else {
                    const uint32_t e = (base + static_cast<uint32_t>(c % 15)) & 0xFFu;
                    comp[r * W + c] = make_bf16_with_exp(static_cast<uint8_t>(c & 1), static_cast<uint8_t>(e),
                                                         static_cast<uint8_t>(c & 0x7Fu));
                }
            }
        }
        auto d_comp = DeviceBuffer<uint16_t>::from_host(comp, "comp_src");
        bf16z_encode_paged_plane(d_comp.get(), W, kBf16zPageRows, 0, d_plane.get(), (int64_t)stride,
                                 nullptr, W, base, ovf, stream);
        bf16z_expand_paged_plane(d_plane.get(), (int64_t)stride, nullptr, W, 0, kBf16zPageRows,
                                 d_out.get(), W, ovf, stream);
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "comp sync");
        FAF_CHECK(d_err.to_host()[0] == 0u, "unexpected err_flag comp base=", base);
        FAF_CHECK(d_out.to_host() == comp, "compressed boundary base mismatch base=", base);
        // Ensure zero raw promotions (and prior raw slot reclaimed!) when base <= 241
        if (base <= 241u) {
            FAF_CHECK(d_state.to_host()[0] == 0u && d_state.to_host()[1] == 0u,
                      "raw slot not reclaimed / unexpected promotion for boundary base=", base);
        }
    }
    std::printf("[PASS] bf16z all 65536 patterns x boundary e_base (0,1,115,116,240,241,255)\n");
}

void test_gpu_roundtrip_and_rollback(hipStream_t stream) {
    for (int64_t W : {256LL, 512LL}) {
        constexpr int n_pages = 4;
        const size_t stride = bf16z_plane_bytes(W);
        std::vector<uint8_t> h_plane(n_pages * stride, 0);
        auto d_plane = DeviceBuffer<uint8_t>::from_host(h_plane, "bf16z_plane");
        auto d_raw_slab = DeviceBuffer<uint16_t>(4 * kBf16zPageRows * W, "bf16z_raw");
        auto d_next = DeviceBuffer<uint32_t>::from_host(std::vector<uint32_t>{0}, "bf16z_next");
        auto d_err = DeviceBuffer<uint32_t>::from_host(std::vector<uint32_t>{0}, "bf16z_err");
        auto d_state = DeviceBuffer<uint32_t>::from_host(std::vector<uint32_t>(4, 0u), "bf16z_state");
        Bf16zOverflow ovf{d_raw_slab.get(), d_next.get(), d_err.get(), d_state.get(), 4, W};

        std::vector<int32_t> h_bt{2, 0, 3, 1};
        auto d_bt = DeviceBuffer<int32_t>::from_host(h_bt, "bf16z_bt");

        std::mt19937 rng(1234 + (int)W);
        constexpr int64_t total_rows = 3 * kBf16zPageRows;
        std::vector<uint16_t> truth(total_rows * W);
        for (size_t i = 0; i < truth.size(); ++i) {
            uint8_t e = (i % 4099 == 0) ? static_cast<uint8_t>(rng() & 0xFFu)
                                        : static_cast<uint8_t>(kBf16zDefaultBase + (rng() % 15));
            truth[i] = make_bf16_with_exp(rng() & 1, e, rng() & 0x7F);
        }
        truth[255 * W + 0] = 0x7FC3;
        truth[255 * W + 1] = 0x8000;
        truth[256 * W + 0] = 0xFF80;
        truth[256 * W + 1] = 0x0001;

        int64_t pos = 0;
        const int64_t chunks[] = {1, 7, 33, 250, 1, 15, 200, 1, 260};
        for (int64_t c : chunks) {
            std::vector<uint16_t> sub(truth.begin() + pos * W, truth.begin() + (pos + c) * W);
            auto d_sub = DeviceBuffer<uint16_t>::from_host(sub, "bf16z_sub");
            bf16z_encode_paged_plane(d_sub.get(), W, c, pos, d_plane.get(), (int64_t)stride,
                                     d_bt.get(), W, kBf16zDefaultBase, ovf, stream);
            pos += c;
        }
        FAF_CHECK(pos == total_rows, "chunk sum mismatch");

        // MTP rollback torture: overwrite row 17 fifty times with distinct escape-heavy values!
        for (int rep = 0; rep < 50; ++rep) {
            std::vector<uint16_t> row(W);
            for (int64_t c = 0; c < W; ++c) {
                uint8_t e = (c < 16) ? static_cast<uint8_t>((rep + c) & 0xFFu)
                                     : static_cast<uint8_t>(kBf16zDefaultBase + ((rep + c) % 15));
                row[c] = make_bf16_with_exp(rep & 1, e, (rep * 7 + c) & 0x7F);
            }
            if (rep == 49) std::copy(row.begin(), row.end(), truth.begin() + 17 * W);
            auto d_row = DeviceBuffer<uint16_t>::from_host(row, "bf16z_row");
            bf16z_encode_paged_plane(d_row.get(), W, 1, 17, d_plane.get(), (int64_t)stride,
                                     d_bt.get(), W, kBf16zDefaultBase, ovf, stream);
        }

        auto d_out = DeviceBuffer<uint16_t>(total_rows * W, "bf16z_out");
        bf16z_expand_paged_plane(d_plane.get(), (int64_t)stride, d_bt.get(), W, 0, total_rows,
                                 d_out.get(), W, ovf, stream);
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "bf16z sync");
        FAF_CHECK(d_err.to_host()[0] == 0u, "unexpected overflow slab exhaustion");
        auto st = d_state.to_host();
        for (uint32_t s : st) FAF_CHECK(s == 0u, "expected 0 raw promotions after rollback compaction");
        FAF_CHECK(d_out.to_host() == truth, "GPU 0-ULP roundtrip mismatch W=", W);

        // Partial range expand [250, 270) straddling page border 256
        auto d_part = DeviceBuffer<uint16_t>(20 * W, "bf16z_part");
        bf16z_expand_paged_plane(d_plane.get(), (int64_t)stride, d_bt.get(), W, 250, 270,
                                 d_part.get(), W, ovf, stream);
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "bf16z part sync");
        auto got_part = d_part.to_host();
        FAF_CHECK(std::memcmp(got_part.data(), truth.data() + 250 * W, 20 * W * 2) == 0,
                  "partial expand mismatch W=", W);

        // Forced raw-overflow promotion on logical page 3 (physical page 1)
        std::vector<uint16_t> noise(kBf16zPageRows * W);
        for (auto &v : noise) v = static_cast<uint16_t>(rng() & 0xFFFFu);
        auto d_noise = DeviceBuffer<uint16_t>::from_host(noise, "bf16z_noise");
        bf16z_encode_paged_plane(d_noise.get(), W, kBf16zPageRows, 3 * kBf16zPageRows, d_plane.get(),
                                 (int64_t)stride, d_bt.get(), W, kBf16zDefaultBase, ovf, stream);
        auto d_nout = DeviceBuffer<uint16_t>(kBf16zPageRows * W, "bf16z_nout");
        bf16z_expand_paged_plane(d_plane.get(), (int64_t)stride, d_bt.get(), W,
                                 3 * kBf16zPageRows, 4 * kBf16zPageRows, d_nout.get(), W, ovf, stream);
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "bf16z overflow sync");
        FAF_CHECK(d_err.to_host()[0] == 0u, "unexpected err_flag");
        auto st_after = d_state.to_host();
        int used = 0;
        for (uint32_t s : st_after) used += (s != 0u);
        FAF_CHECK(used == 1, "expected exactly 1 used overflow slot, got ", used);
        FAF_CHECK(d_nout.to_host() == noise, "raw-overflow 0-ULP mismatch W=", W);

        // Reclaim test (CRITICAL-2): re-init logical page 3 with clean data -> slot must be freed!
        std::vector<uint16_t> clean(kBf16zPageRows * W, make_bf16_with_exp(0, kBf16zDefaultBase + 3, 0x2A));
        auto d_clean = DeviceBuffer<uint16_t>::from_host(clean, "bf16z_clean");
        bf16z_encode_paged_plane(d_clean.get(), W, kBf16zPageRows, 3 * kBf16zPageRows, d_plane.get(),
                                 (int64_t)stride, d_bt.get(), W, kBf16zDefaultBase, ovf, stream);
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "bf16z reclaim sync");
        auto st_reclaim = d_state.to_host();
        for (uint32_t s : st_reclaim) FAF_CHECK(s == 0u, "overflow slot was not reclaimed on page re-init!");
    }
    std::printf("[PASS] bf16z GPU 0-ULP roundtrip (shuffled pages, 50x MTP rollback, overflow + reclaim)\n");
}

void test_dirty_page_reuse(hipStream_t stream) {
    // CRITICAL-1: dirty physical page with >=4-escape rows reused via partial write (local_start=0, local_end=16).
    constexpr int64_t W = 256;
    const size_t stride = bf16z_plane_bytes(W);
    auto d_plane = DeviceBuffer<uint8_t>(stride, "dirty_plane");
    FAF_HIP_CHECK(hipMemsetAsync(d_plane.get(), 0, stride, stream), "dirty zero");
    auto d_raw = DeviceBuffer<uint16_t>(2 * kBf16zPageRows * W, "dirty_raw");
    auto d_next = DeviceBuffer<uint32_t>::from_host(std::vector<uint32_t>{0}, "dirty_next");
    auto d_err = DeviceBuffer<uint32_t>::from_host(std::vector<uint32_t>{0}, "dirty_err");
    auto d_state = DeviceBuffer<uint32_t>::from_host(std::vector<uint32_t>{0, 0}, "dirty_state");
    Bf16zOverflow ovf{d_raw.get(), d_next.get(), d_err.get(), d_state.get(), 2, W};

    // First fill 32 rows each with 6 escapes (fits in esc[] without raw overflow!).
    std::vector<uint16_t> dirty(kBf16zPageRows * W, make_bf16_with_exp(0, kBf16zDefaultBase + 1, 0x11));
    for (int r = 0; r < 32; ++r) {
        for (int c = 0; c < 6; ++c) dirty[r * W + c * 8] = make_bf16_with_exp(1, 200u + (r % 20), 0x33);
    }
    auto d_dirty = DeviceBuffer<uint16_t>::from_host(dirty, "dirty_data");
    bf16z_encode_paged_plane(d_dirty.get(), W, kBf16zPageRows, 0, d_plane.get(), (int64_t)stride,
                             nullptr, W, kBf16zDefaultBase, ovf, stream);

    // Partial re-init: write only rows [0, 16) with 0 escapes.
    std::vector<uint16_t> fresh(16 * W, make_bf16_with_exp(0, kBf16zDefaultBase + 2, 0x44));
    auto d_fresh = DeviceBuffer<uint16_t>::from_host(fresh, "fresh_data");
    bf16z_encode_paged_plane(d_fresh.get(), W, 16, 0, d_plane.get(), (int64_t)stride,
                             nullptr, W, kBf16zDefaultBase, ovf, stream);

    // Now write rows [16, 32) with 0 escapes (local_start=16 != 0): if row_esc[16..31] wasn't zeroed by
    // the local_start==0 re-init, these rows would falsely inherit stale >=4-escape slices!
    std::vector<uint16_t> fresh2(16 * W, make_bf16_with_exp(0, kBf16zDefaultBase + 5, 0x55));
    auto d_fresh2 = DeviceBuffer<uint16_t>::from_host(fresh2, "fresh2_data");
    bf16z_encode_paged_plane(d_fresh2.get(), W, 16, 16, d_plane.get(), (int64_t)stride,
                             nullptr, W, kBf16zDefaultBase, ovf, stream);

    auto d_out = DeviceBuffer<uint16_t>(32 * W, "dirty_out");
    bf16z_expand_paged_plane(d_plane.get(), (int64_t)stride, nullptr, W, 0, 32, d_out.get(), W, ovf, stream);
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "dirty sync");
    auto got = d_out.to_host();
    FAF_CHECK(std::memcmp(got.data(), fresh.data(), 16 * W * 2) == 0, "dirty reuse rows [0,16) mismatch");
    FAF_CHECK(std::memcmp(got.data() + 16 * W, fresh2.data(), 16 * W * 2) == 0, "dirty reuse rows [16,32) mismatch");
    FAF_CHECK(d_err.to_host()[0] == 0u, "dirty reuse err_flag set");
    std::printf("[PASS] bf16z dirty physical page reuse (CRITICAL-1 row_esc zeroing)\n");
}

void test_batch_kv_encode(hipStream_t stream) {
    constexpr int64_t W = 512;
    const size_t stride = bf16z_plane_bytes(W);
    constexpr int n_phys = 8;
    auto d_k = DeviceBuffer<uint8_t>(n_phys * stride, "batch_k");
    auto d_v = DeviceBuffer<uint8_t>(n_phys * stride, "batch_v");
    FAF_HIP_CHECK(hipMemsetAsync(d_k.get(), 0, n_phys * stride, stream), "zero batch_k");
    FAF_HIP_CHECK(hipMemsetAsync(d_v.get(), 0, n_phys * stride, stream), "zero batch_v");
    auto d_raw = DeviceBuffer<uint16_t>(2 * kBf16zPageRows * W, "batch_raw");
    auto d_next = DeviceBuffer<uint32_t>::from_host(std::vector<uint32_t>{0}, "batch_next");
    auto d_err = DeviceBuffer<uint32_t>::from_host(std::vector<uint32_t>{0}, "batch_err");
    auto d_state = DeviceBuffer<uint32_t>::from_host(std::vector<uint32_t>{0, 0}, "batch_state");
    Bf16zOverflow ovf{d_raw.get(), d_next.get(), d_err.get(), d_state.get(), 2, W};

    std::mt19937 rng(777);
    const std::vector<std::vector<int32_t>> bts{{0, 4}, {1, 5}, {2, 6}, {3, 7}};
    const int64_t pos0s[4] = {0, 250, 12, 100};  // run 1 crosses page boundary!
    const int64_t Ts[4] = {5, 12, 7, 1};
    std::vector<DeviceBuffer<int32_t>> d_bts;
    std::vector<DeviceBuffer<uint16_t>> d_ks, d_vs;
    std::vector<std::vector<uint16_t>> h_ks(4), h_vs(4);
    Bf16zBatchRun runs[4]{};
    for (int i = 0; i < 4; ++i) {
        h_ks[i].resize(Ts[i] * W);
        h_vs[i].resize(Ts[i] * W);
        for (size_t j = 0; j < h_ks[i].size(); ++j) {
            uint8_t ek = (j % 113 == 0) ? 210u : static_cast<uint8_t>(kBf16zDefaultBase + (rng() % 15));
            uint8_t ev = (j % 127 == 0) ? 5u : static_cast<uint8_t>(kBf16zDefaultBase + (rng() % 15));
            h_ks[i][j] = make_bf16_with_exp(rng() & 1, ek, rng() & 0x7F);
            h_vs[i][j] = make_bf16_with_exp(rng() & 1, ev, rng() & 0x7F);
        }
        d_bts.push_back(DeviceBuffer<int32_t>::from_host(bts[i], "b_bt"));
        d_ks.push_back(DeviceBuffer<uint16_t>::from_host(h_ks[i], "b_k"));
        d_vs.push_back(DeviceBuffer<uint16_t>::from_host(h_vs[i], "b_v"));
        runs[i] = {d_ks.back().get(), d_vs.back().get(), d_bts.back().get(), W, Ts[i], pos0s[i]};
    }
    bf16z_encode_paged_kv_batch(runs, 4, d_k.get(), d_v.get(), (int64_t)stride, W, kBf16zDefaultBase, ovf, stream);

    for (int i = 0; i < 4; ++i) {
        auto d_ok = DeviceBuffer<uint16_t>(Ts[i] * W, "ok");
        auto d_ov = DeviceBuffer<uint16_t>(Ts[i] * W, "ov");
        bf16z_expand_paged_plane(d_k.get(), (int64_t)stride, d_bts[i].get(), W, pos0s[i], pos0s[i] + Ts[i],
                                 d_ok.get(), W, ovf, stream);
        bf16z_expand_paged_plane(d_v.get(), (int64_t)stride, d_bts[i].get(), W, pos0s[i], pos0s[i] + Ts[i],
                                 d_ov.get(), W, ovf, stream);
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "batch verify");
        FAF_CHECK(d_ok.to_host() == h_ks[i] && d_ov.to_host() == h_vs[i], "batch KV mismatch run=", i);
    }
    FAF_CHECK(d_err.to_host()[0] == 0u, "batch err_flag set");
    std::printf("[PASS] bf16z batched K+V encode (4 disjoint runs, incl. page-crossing run)\n");
}

void test_kv_pool_cow_copy_and_exhaustion(hipStream_t stream) {
    runtime::KvPoolSpec spec;
    spec.n_attn_layers = 1;
    spec.act = Act::BF16;
    spec.kv_bf16z = true;
    spec.bf16z_e_base = kBf16zMistral5Base;
    spec.W = 256;
    spec.has_qsa = false;
    spec.has_mtp = false;
    // 4 pages = 1024 tokens; overflow slab gets floor(16) slots.
    runtime::KvPagePool pool(spec, 4 * runtime::kKvPageSize, /*precommit=*/true, /*staging_bytes=*/64 * 1024);
    const size_t expected_ovf_bytes = static_cast<size_t>(pool.bf16z_overflow().max_slots) *
                                      static_cast<size_t>(kBf16zPageRows * spec.W) * sizeof(uint16_t);
    FAF_CHECK(pool.bf16z_overflow_bytes() == expected_ovf_bytes, "bf16z_overflow_bytes() units mismatch");

    std::vector<int32_t> bt_a, bt_b;
    FAF_CHECK(pool.ensure_pages(bt_a, runtime::kKvPageSize), "alloc page A");
    std::vector<int32_t> toks(runtime::kKvPageSize, 42);
    auto d_bt_a = DeviceBuffer<int32_t>::from_host(bt_a, "bt_a");

    // Fill page A's K plane with random noise -> forces raw_slot >= 0 promotion!
    std::mt19937 rng(2027);
    std::vector<uint16_t> noise_a(kBf16zPageRows * spec.W);
    for (auto &v : noise_a) v = static_cast<uint16_t>(rng() & 0xFFFFu);
    auto d_na = DeviceBuffer<uint16_t>::from_host(noise_a, "noise_a");
    bf16z_encode_paged_plane(d_na.get(), spec.W, kBf16zPageRows, 0, pool.attn_k_base(0),
                             (int64_t)pool.page_bytes(), d_bt_a.get(), spec.W, spec.bf16z_e_base,
                             pool.bf16z_overflow(), stream);
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "encode noise_a");

    // Publish page A and acquire it into slot B (refcount = 2).
    pool.publish_pages(bt_a, toks.data(), 1);
    FAF_CHECK(pool.acquire_shared_prefix(toks.data(), 1, bt_b), "acquire shared prefix");
    FAF_CHECK(bt_a[0] == bt_b[0] && pool.refcount(bt_a[0]) == 2, "expected shared page refcount 2");

    // CoW on slot B -> must deep-copy raw_slot overflow buffer (CRITICAL-3)!
    bool replaced = false;
    FAF_CHECK(pool.ensure_private_page(bt_b, 0, stream, &replaced) && replaced, "expected CoW replace");
    FAF_CHECK(bt_a[0] != bt_b[0], "expected distinct physical page after CoW");
    auto d_bt_b = DeviceBuffer<int32_t>::from_host(bt_b, "bt_b");
    std::vector<uint16_t> noise_b(kBf16zPageRows * spec.W, make_bf16_with_exp(0, kBf16zMistral5Base + 1, 0x77));
    auto d_nb = DeviceBuffer<uint16_t>::from_host(noise_b, "noise_b");
    bf16z_encode_paged_plane(d_nb.get(), spec.W, kBf16zPageRows, 0, pool.attn_k_base(0),
                             (int64_t)pool.page_bytes(), d_bt_b.get(), spec.W, spec.bf16z_e_base,
                             pool.bf16z_overflow(), stream);
    auto d_chk_a = DeviceBuffer<uint16_t>(kBf16zPageRows * spec.W, "chk_a");
    bf16z_expand_paged_plane(pool.attn_k_base(0), (int64_t)pool.page_bytes(), d_bt_a.get(), spec.W,
                             0, kBf16zPageRows, d_chk_a.get(), spec.W, pool.bf16z_overflow(), stream);
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "verify slot A after CoW");
    FAF_CHECK(d_chk_a.to_host() == noise_a, "CRITICAL-3 CoW deep-copy failed: slot A corrupted by slot B write!");

    // Chunked copy_bf16z_kv D2H + H2D roundtrip across small 64 KiB staging window (HIGH-1 + MEDIUM-1)!
    std::vector<uint8_t> host_buf(kBf16zPageRows * spec.W * sizeof(uint16_t), 0);
    uint8_t *cur = host_buf.data();
    pool.copy_bf16z_kv(bt_a, pool.attn_k_base(0), cur, kBf16zPageRows, 0, true, stream, "test K export");
    FAF_CHECK(std::memcmp(host_buf.data(), noise_a.data(), host_buf.size()) == 0, "copy_bf16z_kv D2H mismatch");
    // Import delta [10, 260) -> actually [10, 256) into slot B using spec.bf16z_e_base (116)!
    std::vector<uint16_t> delta((kBf16zPageRows - 10) * spec.W);
    for (size_t i = 0; i < delta.size(); ++i)
        delta[i] = make_bf16_with_exp(i & 1, static_cast<uint8_t>(kBf16zMistral5Base + (i % 15)), i & 0x7F);
    uint8_t *icur = reinterpret_cast<uint8_t *>(delta.data());
    pool.copy_bf16z_kv(bt_b, pool.attn_k_base(0), icur, kBf16zPageRows, 10, false, stream, "test K import");
    auto d_chk_b = DeviceBuffer<uint16_t>((kBf16zPageRows - 10) * spec.W, "chk_b");
    bf16z_expand_paged_plane(pool.attn_k_base(0), (int64_t)pool.page_bytes(), d_bt_b.get(), spec.W,
                             10, kBf16zPageRows, d_chk_b.get(), spec.W, pool.bf16z_overflow(), stream);
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "verify delta import");
    FAF_CHECK(d_chk_b.to_host() == delta, "copy_bf16z_kv H2D delta mismatch");
    pool.check_bf16z_overflow("test_kv_pool ok", stream);

    // Exhaustion fail-closed test (CRITICAL-2): force > max_slots promotions with a tiny 1-page-pool-style loop
    // by promoting page A + B repeatedly via raw slab direct? Easiest: write a direct flag test + reset recovery!
    const uint32_t one = 1u;
    FAF_HIP_CHECK(hipMemcpy(pool.bf16z_overflow().err_flag, &one, sizeof(uint32_t), hipMemcpyHostToDevice),
                  "plant err_flag");
    bool threw = false;
    try {
        pool.check_bf16z_overflow("expected_throw", stream);
    } catch (const std::exception &) {
        threw = true;
    }
    FAF_CHECK(threw, "check_bf16z_overflow failed to throw on err_flag == 1");
    pool.release_all(bt_a);
    pool.release_all(bt_b);
    pool.reset_bf16z_overflow(stream);
    pool.check_bf16z_overflow("after_reset", stream);
    std::printf("[PASS] bf16z KvPagePool CoW deep-copy, chunked copy_bf16z_kv, overflow_bytes, fail-closed + reset\n");
}

void test_mistral5_bf16z_rows_exact(hipStream_t stream) {
    // Compare dsa_mqa_attention_bf16z_tiled (Bf16zRows LOW-1) against dsa_mqa_attention_bf16z on
    // normal rows + 1..3-escape rows + >=4-escape rows + raw_slot >= 0 overflow page.
    constexpr int64_t Hq = 16, D = 256, T = 4, pos0 = 260, topk = 64;
    const int64_t total_rows = 512;
    const size_t stride = bf16z_plane_bytes(D);
    auto d_k = DeviceBuffer<uint8_t>(2 * stride, "m5_k");
    auto d_v = DeviceBuffer<uint8_t>(2 * stride, "m5_v");
    FAF_HIP_CHECK(hipMemsetAsync(d_k.get(), 0, 2 * stride, stream), "zero m5_k");
    FAF_HIP_CHECK(hipMemsetAsync(d_v.get(), 0, 2 * stride, stream), "zero m5_v");
    auto d_raw = DeviceBuffer<uint16_t>(4 * kBf16zPageRows * D, "m5_raw");
    auto d_next = DeviceBuffer<uint32_t>::from_host(std::vector<uint32_t>{0}, "m5_next");
    auto d_err = DeviceBuffer<uint32_t>::from_host(std::vector<uint32_t>{0}, "m5_err");
    auto d_state = DeviceBuffer<uint32_t>::from_host(std::vector<uint32_t>(4, 0u), "m5_state");
    Bf16zOverflow ovf{d_raw.get(), d_next.get(), d_err.get(), d_state.get(), 4, D};

    std::mt19937 rng(999);
    std::vector<uint16_t> hk(total_rows * D), hv(total_rows * D);
    for (int64_t r = 0; r < kBf16zPageRows; ++r) {
        for (int64_t c = 0; c < D; ++c) {
            hk[r * D + c] = make_bf16_with_exp(rng() & 1, kBf16zMistral5Base + (rng() % 15), rng() & 0x7F);
            hv[r * D + c] = make_bf16_with_exp(rng() & 1, kBf16zMistral5Base + (rng() % 15), rng() & 0x7F);
        }
        if (r == 10) {
            for (int c = 0; c < 2; ++c) hk[r * D + c * 9] = make_bf16_with_exp(0, 140u, 0x15);
        } else if (r == 20) {
            for (int c = 0; c < 6; ++c) hv[r * D + c * 7] = make_bf16_with_exp(1, 90u, 0x22);
        }
    }
    // Page 1: force raw overflow!
    for (int64_t r = kBf16zPageRows; r < total_rows; ++r) {
        for (int64_t c = 0; c < D; ++c) {
            hk[r * D + c] = make_bf16_with_exp(rng() & 1, 80u + (rng() % 100), rng() & 0x7F);
            hv[r * D + c] = make_bf16_with_exp(rng() & 1, 80u + (rng() % 100), rng() & 0x7F);
        }
    }
    auto d_hk = DeviceBuffer<uint16_t>::from_host(hk, "m5_hk");
    auto d_hv = DeviceBuffer<uint16_t>::from_host(hv, "m5_hv");
    std::vector<int32_t> bt{1, 0};  // shuffled
    auto d_bt = DeviceBuffer<int32_t>::from_host(bt, "m5_bt");
    bf16z_encode_paged_kv(d_hk.get(), d_hv.get(), D, total_rows, 0, d_k.get(), d_v.get(),
                          (int64_t)stride, d_bt.get(), D, kBf16zMistral5Base, ovf, stream);

    std::vector<uint16_t> hq(T * Hq * D);
    for (auto &v : hq) {
        float f = 0.05f * (static_cast<int>(rng() % 17) - 8);
        uint32_t u; std::memcpy(&u, &f, 4);
        v = static_cast<uint16_t>(u >> 16);
    }
    std::vector<int32_t> hidx(T * topk);
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < topk; ++j) hidx[t * topk + j] = (j == 0) ? 10 : (j == 1) ? 20 : (j * 4 + t);
    }
    auto d_q = DeviceBuffer<uint16_t>::from_host(hq, "m5_q");
    auto d_idx = DeviceBuffer<int32_t>::from_host(hidx, "m5_idx");
    auto d_ot = DeviceBuffer<uint16_t>(T * Hq * D, "m5_ot");
    auto d_or = DeviceBuffer<uint16_t>(T * Hq * D, "m5_or");
    auto d_sws = DeviceBuffer<float>(T * Hq * 8 * (D + 2), "m5_sws");
    Bf16zView zv{d_k.get(), d_v.get(), d_bt.get(), (int64_t)stride, D, ovf};
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    FAF_CHECK(dsa_mqa_attention_bf16z_tiled(d_q.get(), zv, d_idx.get(), d_ot.get(), T, pos0, Hq, D, topk,
                                            scale, Act::BF16, stream, d_sws.get()),
              "expected tiled bf16z kernel to cover");
    dsa_mqa_attention_bf16z(d_q.get(), zv, d_idx.get(), d_or.get(), T, pos0, Hq, D, topk, scale, Act::BF16, stream);
    // Compare tiled bf16z against plain BF16 tiled (MUST be 0-ULP bit-identical!) AND against fallback.
    auto d_op = DeviceBuffer<uint16_t>(T * Hq * D, "m5_op");
    auto d_kp = DeviceBuffer<uint16_t>(total_rows * D, "m5_kp");
    auto d_vp = DeviceBuffer<uint16_t>(total_rows * D, "m5_vp");
    // Write raw K/V into shuffled physical pages at stride = total_rows * D? Simpler: page-aligned flat bt={0,1}.
    std::vector<int32_t> bt_lin{0, 1};
    auto d_bt_lin = DeviceBuffer<int32_t>::from_host(bt_lin, "m5_bt_lin");
    FAF_HIP_CHECK(hipMemcpyAsync(d_kp.get(), hk.data(), hk.size() * 2, hipMemcpyHostToDevice, stream), "kp");
    FAF_HIP_CHECK(hipMemcpyAsync(d_vp.get(), hv.data(), hv.size() * 2, hipMemcpyHostToDevice, stream), "vp");
    FAF_CHECK(dsa_mqa_attention_tiled(d_q.get(), d_kp.get(), d_vp.get(), d_idx.get(), d_op.get(), T, pos0, Hq, D, topk,
                                      scale, Act::BF16, stream, d_sws.get(), d_bt_lin.get(),
                                      static_cast<int64_t>(kBf16zPageRows * D) * 2),
              "expected plain tiled kernel to cover");
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "m5 attn sync");
    auto got_t = d_ot.to_host();
    auto got_p = d_op.to_host();
    auto got_r = d_or.to_host();
    FAF_CHECK(got_t == got_p, "dsa_mqa_attention_bf16z_tiled is NOT 0-ULP identical to plain dsa_mqa_attention_tiled!");
    float max_diff = 0.0f;
    for (size_t i = 0; i < got_t.size(); ++i) {
        uint32_t ut = uint32_t(got_t[i]) << 16, ur = uint32_t(got_r[i]) << 16;
        float ft, fr; std::memcpy(&ft, &ut, 4); std::memcpy(&fr, &ur, 4);
        max_diff = std::max(max_diff, std::fabs(ft - fr));
    }
    FAF_CHECK(d_err.to_host()[0] == 0u, "m5 err_flag set");
    std::printf("[PASS] bf16z Mistral5 Bf16zRows tiled 0-ULP vs plain tiled (vs fallback max_diff=%.5f)\n", max_diff);
}

void test_bf16z_reader_direct(hipStream_t stream) {
    constexpr int64_t W = 512;
    constexpr int64_t n_rows = 2 * kBf16zPageRows;
    const size_t stride = bf16z_plane_bytes(W);
    auto d_k = DeviceBuffer<uint8_t>(2 * stride, "rd_k");
    auto d_v = DeviceBuffer<uint8_t>(2 * stride, "rd_v");
    FAF_HIP_CHECK(hipMemsetAsync(d_k.get(), 0, 2 * stride, stream), "zero rd_k");
    FAF_HIP_CHECK(hipMemsetAsync(d_v.get(), 0, 2 * stride, stream), "zero rd_v");
    auto d_raw = DeviceBuffer<uint16_t>(4 * kBf16zPageRows * W, "rd_raw");
    auto d_next = DeviceBuffer<uint32_t>::from_host(std::vector<uint32_t>{0}, "rd_next");
    auto d_err = DeviceBuffer<uint32_t>::from_host(std::vector<uint32_t>{0}, "rd_err");
    auto d_state = DeviceBuffer<uint32_t>::from_host(std::vector<uint32_t>(4, 0u), "rd_state");
    Bf16zOverflow ovf{d_raw.get(), d_next.get(), d_err.get(), d_state.get(), 4, W};

    std::mt19937 rng(314159);
    std::vector<int32_t> bt{1, 0};
    auto d_bt = DeviceBuffer<int32_t>::from_host(bt, "rd_bt");

    for (uint32_t base : {0u, 1u, 115u, 116u, 240u, 241u, 255u}) {
        std::vector<uint16_t> hk(n_rows * W), hv(n_rows * W);
        // Page 0: mix of 0 escapes, 1..3 escapes (inline row_esc), and >=4 escapes (esc[] slice).
        for (int64_t r = 0; r < kBf16zPageRows; ++r) {
            for (int64_t c = 0; c < W; ++c) {
                const uint32_t e = (base + static_cast<uint32_t>((r + c) % 15)) & 0xFFu;
                hk[r * W + c] = make_bf16_with_exp((r + c) & 1, static_cast<uint8_t>(e), (r * 3 + c) & 0x7F);
                hv[r * W + c] = make_bf16_with_exp((r ^ c) & 1, static_cast<uint8_t>(e), (r * 5 + c) & 0x7F);
            }
            if (r % 5 == 1) {
                hk[r * W + 3] = 0x7FC1; hk[r * W + 37] = 0x8000; hk[r * W + 511] = 0xFF80;
                hv[r * W + 0] = 0x0001; hv[r * W + 33] = 0x7F80; hv[r * W + 280] = 0x807F;
            } else if (r == 40 || r == 41) {
                for (int k = 0; k < 12; ++k) {
                    hk[r * W + k * 41] = make_bf16_with_exp(k & 1, static_cast<uint8_t>((base + 100u + k) & 0xFFu), 0x5A);
                    hv[r * W + k * 39] = make_bf16_with_exp((k + 1) & 1, static_cast<uint8_t>((base + 150u + k) & 0xFFu), 0x2D);
                }
            }
        }
        // Page 1: force raw_slot >= 0 overflow on BOTH K and V.
        for (int64_t r = kBf16zPageRows; r < n_rows; ++r) {
            for (int64_t c = 0; c < W; ++c) {
                hk[r * W + c] = static_cast<uint16_t>(rng() & 0xFFFFu);
                hv[r * W + c] = static_cast<uint16_t>(rng() & 0xFFFFu);
            }
        }
        auto d_hk = DeviceBuffer<uint16_t>::from_host(hk, "rd_hk");
        auto d_hv = DeviceBuffer<uint16_t>::from_host(hv, "rd_hv");
        bf16z_encode_paged_kv(d_hk.get(), d_hv.get(), W, n_rows, 0, d_k.get(), d_v.get(),
                              (int64_t)stride, d_bt.get(), W, base, ovf, stream);
        auto d_ko = DeviceBuffer<uint16_t>(hk.size(), "rd_ko");
        auto d_vo = DeviceBuffer<uint16_t>(hv.size(), "rd_vo");
        Bf16zView zv{d_k.get(), d_v.get(), d_bt.get(), (int64_t)stride, W, ovf};
        bf16z_reader_probe_gpu(zv, n_rows, d_ko.get(), d_vo.get(), stream);
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "reader probe sync");
        FAF_CHECK(d_err.to_host()[0] == 0u, "reader probe err_flag on base=", base);
        FAF_CHECK(d_ko.to_host() == hk, "Bf16zReader load_k_resolved mismatch base=", base);
        FAF_CHECK(d_vo.to_host() == hv, "Bf16zReader load_v_resolved mismatch base=", base);
    }
    std::printf("[PASS] bf16z Bf16zReader direct load_k_resolved/load_v_resolved/patch_{k,v}_row (7 bases, esc/raw_slot)\n");
}

void test_kv_pool_native_pcache_and_mtp(hipStream_t stream) {
    constexpr int64_t W = 256;
    faf::runtime::KvPoolSpec spec;
    spec.n_attn_layers = 2;
    spec.act = Act::BF16;
    spec.kv_bf16z = true;
    spec.bf16z_e_base = kBf16zDefaultBase;
    spec.W = W;
    spec.has_qsa = false;
    spec.has_mtp = true;
    spec.mtp_bf16z = true;  // explicitly exercise the opt-in mtp_bf16z hook
    spec.mtp_W = W;
    spec.mtp_has_qsa = false;

    const size_t plane_sz = bf16z_plane_bytes(W);
    const size_t expected_page = 6 * plane_sz;  // 2 attn * (K+V) + MTP (K+V), already 256B-aligned? Check via API.
    const size_t actual_page = faf::runtime::KvPagePool::bytes_per_page(spec);
    FAF_CHECK(actual_page < 6 * bf16z_raw_plane_bytes(W), "MTP bf16z should shrink page bytes vs raw BF16");
    FAF_CHECK(actual_page >= expected_page && actual_page < expected_page + 6 * 256,
              "unexpected bf16z MTP page_bytes=", actual_page);

    faf::runtime::KvPagePool pool(spec, 8 * kBf16zPageRows, /*precommit=*/true);
    std::vector<int32_t> bt_src, bt_dst;
    FAF_CHECK(pool.ensure_pages(bt_src, 4 * kBf16zPageRows), "ensure bt_src");
    FAF_CHECK(pool.ensure_pages(bt_dst, 4 * kBf16zPageRows), "ensure bt_dst");
    auto d_bt_src = DeviceBuffer<int32_t>::from_host(bt_src, "nat_bt_src");
    auto d_bt_dst = DeviceBuffer<int32_t>::from_host(bt_dst, "nat_bt_dst");

    std::mt19937 rng(777);
    const int64_t N = 800;  // 3 full pages + 32-row tail
    std::vector<uint16_t> h_k(static_cast<size_t>(N * W)), h_v(static_cast<size_t>(N * W));
    for (int64_t r = 0; r < N; ++r) {
        const bool is_ovf_page = (r >= kBf16zPageRows && r < 2 * kBf16zPageRows);  // page 1 overflows!
        for (int64_t c = 0; c < W; ++c) {
            if (is_ovf_page) {
                h_k[r * W + c] = static_cast<uint16_t>(rng() & 0xFFFFu);
                h_v[r * W + c] = static_cast<uint16_t>(rng() & 0xFFFFu);
            } else {
                const uint8_t e = (r % 17 == 0 && c == 5) ? 200u : static_cast<uint8_t>(kBf16zDefaultBase + (rng() % 15));
                h_k[r * W + c] = make_bf16_with_exp(rng() & 1, e, rng() & 0x7F);
                h_v[r * W + c] = make_bf16_with_exp(rng() & 1, e, rng() & 0x7F);
            }
        }
    }
    auto d_k = DeviceBuffer<uint16_t>::from_host(h_k, "nat_k");
    auto d_v = DeviceBuffer<uint16_t>::from_host(h_v, "nat_v");
    bf16z_encode_paged_kv(d_k.get(), d_v.get(), W, N, 0, pool.mtp_k_base(), pool.mtp_v_base(),
                          (int64_t)pool.page_bytes(), d_bt_src.get(), W, kBf16zDefaultBase,
                          pool.bf16z_overflow(), stream);
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "nat encode src");
    pool.check_bf16z_overflow("nat encode src", stream);

    // Pre-populate bt_dst page 0 and page 1 with overflow pages so import MUST release stale raw_slots first!
    std::vector<uint16_t> h_noise(static_cast<size_t>(2 * kBf16zPageRows * W));
    for (auto &x : h_noise) x = static_cast<uint16_t>(rng() & 0xFFFFu);
    auto d_noise = DeviceBuffer<uint16_t>::from_host(h_noise, "nat_noise");
    bf16z_encode_paged_plane(d_noise.get(), W, 2 * kBf16zPageRows, 0, pool.mtp_k_base(),
                             (int64_t)pool.page_bytes(), d_bt_dst.get(), W, kBf16zDefaultBase,
                             pool.bf16z_overflow(), stream);
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "nat encode dst noise");

    // 1) Full-range export/import [0, 800) with page 1 overflow.
    const size_t base_k = faf::runtime::KvPagePool::bf16z_native_bytes(W, N, 0);
    const size_t ovf_k = pool.bf16z_native_ovf_bytes(bt_src, pool.mtp_k_base(), N, 0, stream);
    const size_t raw_b = bf16z_raw_plane_bytes(W);
    FAF_CHECK(ovf_k == sizeof(faf::runtime::KvPagePool::Bf16zNativeOvfHdr) + raw_b,
              "expected exactly 1 overflow page, got ovf_k=", ovf_k);
    FAF_CHECK(base_k < static_cast<size_t>(N * W) * 2 * 80 / 100,
              "expected native bf16z bytes < 80% raw, got ", base_k);

    std::vector<uint8_t> blob(base_k);
    std::vector<std::pair<faf::runtime::KvPagePool::Bf16zNativeOvfHdr, std::vector<uint16_t>>> ovf_out;
    uint8_t *cur = blob.data();
    pool.export_bf16z_kv_native(bt_src, pool.mtp_k_base(), cur, N, 0, 4u, ovf_out, stream, "nat exp k");
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "nat exp sync");
    FAF_CHECK(static_cast<size_t>(cur - blob.data()) == base_k, "nat exp size mismatch");
    FAF_CHECK(ovf_out.size() == 1 && ovf_out[0].first.plane_id == 4u && ovf_out[0].first.page_idx == 1u,
              "nat exp ovf hdr mismatch");
    // Serialized overflow page header MUST have raw_slot == -1.
    const auto *ser_hdr = reinterpret_cast<const Bf16zPageHdr *>(blob.data() + plane_sz);
    FAF_CHECK(ser_hdr->raw_slot == -1, "serialized overflow page header must clear raw_slot");

    uint8_t *rcur = blob.data();
    pool.import_bf16z_kv_native(bt_dst, pool.mtp_k_base(), rcur, N, 0, stream, "nat imp k");
    for (const auto &[oh, raw_pg] : ovf_out) {
        pool.import_bf16z_native_ovf(bt_dst, pool.mtp_k_base(), oh.page_idx, N, 0,
                                     reinterpret_cast<const uint8_t *>(raw_pg.data()), stream, "nat imp ovf");
    }
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "nat imp sync");
    FAF_CHECK(static_cast<size_t>(rcur - blob.data()) == base_k, "nat imp size mismatch");
    pool.check_bf16z_overflow("nat imp check", stream);

    std::vector<uint16_t> got_k(h_k.size(), 0);
    uint8_t *gcur = reinterpret_cast<uint8_t *>(got_k.data());
    pool.copy_bf16z_kv(bt_dst, pool.mtp_k_base(), gcur, N, 0, true, stream, "nat verify k");
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "nat verify sync");
    FAF_CHECK(got_k == h_k, "native bf16z full export/import mismatch!");

    // 2) Unaligned delta [100, 800): head [100,256) + full [256,768) + tail [768,800).
    // Seed bt_dst with rows [0, 100) from h_k (already matching), then scramble [100, 800) with noise first.
    bf16z_encode_paged_plane(d_noise.get(), W, 256, 0, pool.mtp_v_base(),
                             (int64_t)pool.page_bytes(), d_bt_dst.get(), W, kBf16zDefaultBase,
                             pool.bf16z_overflow(), stream);
    bf16z_encode_paged_plane(d_k.get(), W, 100, 0, pool.mtp_v_base(),
                             (int64_t)pool.page_bytes(), d_bt_dst.get(), W, kBf16zDefaultBase,
                             pool.bf16z_overflow(), stream);
    // Use mtp_v_base on src for delta [100, 800) (V has page 1 overflow too).
    const size_t base_v = faf::runtime::KvPagePool::bf16z_native_bytes(W, N, 100);
    std::vector<uint8_t> dblob(base_v);
    std::vector<std::pair<faf::runtime::KvPagePool::Bf16zNativeOvfHdr, std::vector<uint16_t>>> dovf;
    uint8_t *dcur = dblob.data();
    pool.export_bf16z_kv_native(bt_src, pool.mtp_v_base(), dcur, N, 100, 5u, dovf, stream, "nat exp v delta");
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "nat exp v delta sync");
    FAF_CHECK(dovf.size() == 1 && dovf[0].first.page_idx == 1u, "delta ovf mismatch");

    uint8_t *rdcur = dblob.data();
    pool.import_bf16z_kv_native(bt_dst, pool.mtp_v_base(), rdcur, N, 100, stream, "nat imp v delta");
    for (const auto &[oh, raw_pg] : dovf) {
        pool.import_bf16z_native_ovf(bt_dst, pool.mtp_v_base(), oh.page_idx, N, 100,
                                     reinterpret_cast<const uint8_t *>(raw_pg.data()), stream, "nat imp v ovf");
    }
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "nat imp v delta sync");
    std::vector<uint16_t> got_v(h_v.size(), 0);
    uint8_t *gvcur = reinterpret_cast<uint8_t *>(got_v.data());
    pool.copy_bf16z_kv(bt_dst, pool.mtp_v_base(), gvcur, N, 0, true, stream, "nat verify v delta");
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "nat verify v delta sync");
    // Rows [0, 100) came from h_k, rows [100, 800) came from h_v.
    for (int64_t r = 0; r < N; ++r) {
        for (int64_t c = 0; c < W; ++c) {
            const uint16_t want = (r < 100) ? h_k[r * W + c] : h_v[r * W + c];
            FAF_CHECK(got_v[r * W + c] == want, "delta mismatch at r=", r, " c=", c);
        }
    }
    // 3) C4 corruption / bounds rejections:
    {
        auto expect_throw = [&](auto &&fn, const char *label) {
            bool threw = false;
            try { fn(); } catch (...) { threw = true; }
            FAF_CHECK(threw, "expected throw for ", label);
        };
        // Corrupt hdr.raw_slot >= 0
        std::vector<uint8_t> bad1 = blob;
        reinterpret_cast<Bf16zPageHdr *>(bad1.data())->raw_slot = 7;
        expect_throw([&] {
            uint8_t *p = bad1.data();
            pool.import_bf16z_kv_native(bt_dst, pool.mtp_k_base(), p, N, 0, stream, "bad raw_slot");
        }, "corrupt hdr.raw_slot");
        // Corrupt row_esc slice (off + cnt > kBf16zMaxEsc)
        std::vector<uint8_t> bad2 = blob;
        uint64_t *re = reinterpret_cast<uint64_t *>(bad2.data() + bf16z_row_esc_offset(W));
        re[0] = 1ull | (200ull << 8) | (100ull << 24);
        expect_throw([&] {
            uint8_t *p = bad2.data();
            pool.import_bf16z_kv_native(bt_dst, pool.mtp_k_base(), p, N, 0, stream, "bad row_esc");
        }, "corrupt row_esc");
        // Out-of-range page_idx (< p_first or == p_last)
        std::vector<uint8_t> dummy_raw(raw_b, 0);
        expect_throw([&] {
            pool.import_bf16z_native_ovf(bt_dst, pool.mtp_v_base(), 0u, N, 100, dummy_raw.data(), stream, "ovf < p_first");
        }, "ovf page_idx < p_first");
        expect_throw([&] {
            pool.import_bf16z_native_ovf(bt_dst, pool.mtp_v_base(), 3u, N, 100, dummy_raw.data(), stream, "ovf == p_last");
        }, "ovf page_idx == p_last");
        // Straddling <256-row delta [200, 300) (n_full == 0)
        const size_t sb = faf::runtime::KvPagePool::bf16z_native_bytes(W, 300, 200);
        FAF_CHECK(sb == static_cast<size_t>(100 * W) * 2, "straddling <256 delta should be raw BF16");
        std::vector<uint8_t> sblob(sb);
        std::vector<std::pair<faf::runtime::KvPagePool::Bf16zNativeOvfHdr, std::vector<uint16_t>>> sovf;
        uint8_t *sc = sblob.data();
        pool.export_bf16z_kv_native(bt_src, pool.mtp_k_base(), sc, 300, 200, 4u, sovf, stream, "straddle exp");
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "straddle exp sync");
        FAF_CHECK(sovf.empty(), "straddling <256 delta must have 0 ovf entries");
        // n_full == 1 direct copy_spans path: [256, 512)
        const size_t one_b = faf::runtime::KvPagePool::bf16z_native_bytes(W, 512, 256);
        FAF_CHECK(one_b == plane_sz, "n_full == 1 should equal plane_sz");
        std::vector<uint8_t> oblob(one_b);
        std::vector<std::pair<faf::runtime::KvPagePool::Bf16zNativeOvfHdr, std::vector<uint16_t>>> oovf;
        uint8_t *oc = oblob.data();
        pool.export_bf16z_kv_native(bt_src, pool.mtp_k_base(), oc, 512, 256, 4u, oovf, stream, "one pg exp");
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "one pg exp sync");
        FAF_CHECK(oovf.size() == 1 && oovf[0].first.page_idx == 1u, "one pg ovf mismatch");
    }
    // Verify stale raw_slot release prevented overflow slab exhaustion across repeated imports!
    pool.check_bf16z_overflow("nat post-delta", stream);
    std::printf("[PASS] bf16z native .pcache (full + delta + overflow reclaim + C4 rejects + boundaries) & MTP pool layout\n");
}

void test_gqa_bf16z_0ulp(hipStream_t stream) {
    // Tests C1 (out_t_pad with inline bf16z) and C2 (2tok_g8 & 4tok_g12 with Bf16zReader) at exact 0-ULP vs plain BF16!
    std::mt19937 rng(202701);
    auto run_case = [&](int64_t Hq, int64_t Hk, int64_t hd, int64_t T, int64_t pos0, bool gather, bool use_out_pad) {
        const int64_t W = Hk * hd;
        const int64_t total_rows = pos0 + T;
        const int64_t n_pages = (total_rows + kBf16zPageRows - 1) / kBf16zPageRows;
        const size_t stride = bf16z_plane_bytes(W);
        std::vector<uint16_t> hk(static_cast<size_t>(total_rows * W)), hv(static_cast<size_t>(total_rows * W));
        for (int64_t r = 0; r < total_rows; ++r) {
            for (int64_t c = 0; c < W; ++c) {
                const uint8_t e = (r % 97 == 0 && c % 43 == 0) ? 140u : static_cast<uint8_t>(kBf16zDefaultBase + (rng() % 15));
                hk[r * W + c] = make_bf16_with_exp(rng() & 1, e, rng() & 0x7F);
                hv[r * W + c] = make_bf16_with_exp(rng() & 1, e, rng() & 0x7F);
            }
        }
        // Force page 0 to have raw_slot overflow as well!
        for (int64_t r = 0; r < std::min<int64_t>(total_rows, kBf16zPageRows); ++r) {
            for (int64_t c = 0; c < W; ++c) {
                hk[r * W + c] = make_bf16_with_exp(rng() & 1, static_cast<uint8_t>(80 + (rng() % 100)), rng() & 0x7F);
            }
        }
        auto d_hk = DeviceBuffer<uint16_t>::from_host(hk, "gqa_hk");
        auto d_hv = DeviceBuffer<uint16_t>::from_host(hv, "gqa_hv");
        auto d_kz = DeviceBuffer<uint8_t>(static_cast<size_t>(n_pages) * stride, "gqa_kz");
        auto d_vz = DeviceBuffer<uint8_t>(static_cast<size_t>(n_pages) * stride, "gqa_vz");
        FAF_HIP_CHECK(hipMemsetAsync(d_kz.get(), 0, d_kz.size(), stream), "zkz");
        FAF_HIP_CHECK(hipMemsetAsync(d_vz.get(), 0, d_vz.size(), stream), "zvz");
        auto d_raw = DeviceBuffer<uint16_t>(static_cast<size_t>(4 * kBf16zPageRows * W), "gqa_raw");
        auto d_next = DeviceBuffer<uint32_t>::from_host(std::vector<uint32_t>{0}, "gqa_n");
        auto d_err = DeviceBuffer<uint32_t>::from_host(std::vector<uint32_t>{0}, "gqa_e");
        auto d_st = DeviceBuffer<uint32_t>::from_host(std::vector<uint32_t>(4, 0u), "gqa_s");
        Bf16zOverflow ovf{d_raw.get(), d_next.get(), d_err.get(), d_st.get(), 4, W};
        std::vector<int32_t> bt(static_cast<size_t>(n_pages));
        for (int64_t i = 0; i < n_pages; ++i) bt[i] = static_cast<int32_t>(n_pages - 1 - i);
        auto d_bt = DeviceBuffer<int32_t>::from_host(bt, "gqa_bt");
        bf16z_encode_paged_kv(d_hk.get(), d_hv.get(), W, total_rows, 0, d_kz.get(), d_vz.get(),
                              (int64_t)stride, d_bt.get(), W, kBf16zDefaultBase, ovf, stream);

        const int64_t q_ts = Hq * 2 * hd;
        std::vector<uint16_t> hq(static_cast<size_t>(T * q_ts));
        for (auto &v : hq) {
            float f = 0.05f * (static_cast<int>(rng() % 17) - 8);
            uint32_t u; std::memcpy(&u, &f, 4); v = static_cast<uint16_t>(u >> 16);
        }
        auto d_q = DeviceBuffer<uint16_t>::from_host(hq, "gqa_q");
        const AttentionShape as{T, pos0, Hq, Hk, hd, q_ts, 2 * hd};
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        const int64_t sel_ld = 128;
        const size_t ws_b = std::max(attention_wmma_workspace_bytes(as),
                                     gather ? attention_gathered_wmma_workspace_bytes(as, sel_ld) : 0);
        auto d_ws = DeviceBuffer<float>(std::max<size_t>(1, ws_b / 4), "gqa_ws");
        auto d_aerr = DeviceBuffer<uint32_t>::from_host(std::vector<uint32_t>(3, 0u), "gqa_aerr");
        const int64_t out_t_pad = use_out_pad ? T : 0;
        const size_t out_elems = static_cast<size_t>(T * Hq * hd);
        auto d_ob = DeviceBuffer<uint16_t>(out_elems, "gqa_ob");
        auto d_oz = DeviceBuffer<uint16_t>(out_elems, "gqa_oz");
        Bf16zView zv{d_kz.get(), d_vz.get(), d_bt.get(), (int64_t)stride, W, ovf};
        if (gather) {
            const int64_t max_blk = total_rows / 4;
            std::vector<int32_t> hsel(static_cast<size_t>(T * sel_ld), 0);
            std::vector<int32_t> hnsel(static_cast<size_t>(T), 0);
            for (int64_t t = 0; t < T; ++t) {
                const int64_t nblk = std::min<int64_t>(sel_ld, (pos0 + t + 1) / 4);
                hnsel[t] = static_cast<int32_t>(nblk);
                for (int64_t b = 0; b < nblk; ++b) hsel[t * sel_ld + b] = static_cast<int32_t>(b * std::max<int64_t>(1, max_blk / sel_ld));
            }
            auto d_sel = DeviceBuffer<int32_t>::from_host(hsel, "gqa_sel");
            auto d_nsel = DeviceBuffer<int32_t>::from_host(hnsel, "gqa_nsel");
            attention_gathered_wmma(d_q.get(), d_q.get() + hd, d_hk.get(), d_hv.get(), total_rows, as,
                                    d_sel.get(), d_nsel.get(), sel_ld, scale, d_ob.get(), d_ws.get(), ws_b,
                                    d_aerr.get(), Act::BF16, stream, AttnPrecision::Exact, nullptr, 0, out_t_pad);
            attention_gathered_wmma(d_q.get(), d_q.get() + hd, zv, as,
                                    d_sel.get(), d_nsel.get(), sel_ld, scale, d_oz.get(), d_ws.get(), ws_b,
                                    d_aerr.get(), Act::BF16, stream, AttnPrecision::Exact, out_t_pad);
        } else {
            attention_wmma(d_q.get(), d_q.get() + hd, d_hk.get(), d_hv.get(), total_rows, as, scale,
                           d_ob.get(), d_ws.get(), ws_b, Act::BF16, stream, AttnPrecision::Exact);
            attention_wmma(d_q.get(), d_q.get() + hd, zv, as, scale,
                           d_oz.get(), d_ws.get(), ws_b, Act::BF16, stream, AttnPrecision::Exact);
        }
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "gqa sync");
        FAF_CHECK(d_err.to_host()[0] == 0u, "gqa bf16z err_flag set");
        FAF_CHECK(d_ob.to_host() == d_oz.to_host(),
                  "GQA bf16z NOT 0-ULP! Hq=", Hq, " Hk=", Hk, " T=", T, " pos0=", pos0, " gather=", gather,
                  " pad=", use_out_pad);
    };
    run_case(16, 2, 256, 32, 1024, false, false);  // 2tok_g8 dense
    run_case(16, 2, 256, 32, 1024, true, false);   // 2tok_g8 gathered
    run_case(24, 2, 256, 32, 1024, false, false);  // 4tok_g12 dense
    run_case(24, 2, 256, 32, 1024, true, false);   // 4tok_g12 gathered
    run_case(24, 2, 256, 512, 512, true, true);    // G=12 4tok_g12 + out_t_pad=512
    run_case(8, 2, 256, 512, 512, true, true);     // G=4 attention_partial_wmma_kernel + out_t_pad=512 (C1!)
    std::printf("[PASS] bf16z GQA attention_wmma 0-ULP (2tok_g8, 4tok_g12, partial G=4, gathered, out_t_pad=512)\n");
}

void test_midpage_promote_and_exhaust_recovery(hipStream_t stream) {
    constexpr int64_t W = 256;
    const size_t stride = bf16z_plane_bytes(W);
    auto d_p = DeviceBuffer<uint8_t>(2 * stride, "mp_p");
    FAF_HIP_CHECK(hipMemsetAsync(d_p.get(), 0, 2 * stride, stream), "zero mp");
    auto d_raw = DeviceBuffer<uint16_t>(1 * kBf16zPageRows * W, "mp_raw");  // ONLY 1 overflow slot!
    auto d_next = DeviceBuffer<uint32_t>::from_host(std::vector<uint32_t>{0}, "mp_n");
    auto d_err = DeviceBuffer<uint32_t>::from_host(std::vector<uint32_t>{0}, "mp_e");
    auto d_st = DeviceBuffer<uint32_t>::from_host(std::vector<uint32_t>(1, 0u), "mp_s");
    Bf16zOverflow ovf{d_raw.get(), d_next.get(), d_err.get(), d_st.get(), 1, W};

    std::mt19937 rng(555);
    std::vector<uint16_t> full(kBf16zPageRows * W);
    // First half [0, 128): mix of 1..3 inline escapes + >=4 esc[] rows (fits in compressed mode).
    for (int64_t r = 0; r < 128; ++r) {
        for (int64_t c = 0; c < W; ++c) {
            full[r * W + c] = make_bf16_with_exp(rng() & 1, static_cast<uint8_t>(kBf16zDefaultBase + (rng() % 15)), rng() & 0x7F);
        }
        if (r % 4 == 0) {
            full[r * W + 1] = 0x7FC1; full[r * W + 77] = 0x8000;
        } else if (r == 10 || r == 11) {
            for (int k = 0; k < 10; ++k) full[r * W + k * 21] = make_bf16_with_exp(k & 1, static_cast<uint8_t>(200 + k), 0x33);
        }
    }
    // Second half [128, 256): pure noise -> forces promote_page_to_raw mid-page!
    for (int64_t r = 128; r < kBf16zPageRows; ++r) {
        for (int64_t c = 0; c < W; ++c) full[r * W + c] = static_cast<uint16_t>(rng() & 0xFFFFu);
    }
    auto d_full = DeviceBuffer<uint16_t>::from_host(full, "mp_full");
    bf16z_encode_paged_plane(d_full.get(), W, 128, 0, d_p.get(), (int64_t)stride, nullptr, W, kBf16zDefaultBase, ovf, stream);
    bf16z_encode_paged_plane(d_full.get() + 128 * W, W, 128, 128, d_p.get(), (int64_t)stride, nullptr, W, kBf16zDefaultBase, ovf, stream);
    auto d_out = DeviceBuffer<uint16_t>(full.size(), "mp_out");
    bf16z_expand_paged_plane(d_p.get(), (int64_t)stride, nullptr, W, 0, kBf16zPageRows, d_out.get(), W, ovf, stream);
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "mp sync");
    FAF_CHECK(d_err.to_host()[0] == 0u, "mid-page promote should succeed with 1 slot");
    FAF_CHECK(d_out.to_host() == full, "mid-page promote lost bits in [0, 128) or [128, 256)!");

    // Real GPU exhaust: encode a second overflowing page into page 1 -> MUST set err_flag = 1 on device!
    bf16z_encode_paged_plane(d_full.get() + 128 * W, W, 128, 256, d_p.get(), (int64_t)stride, nullptr, W, kBf16zDefaultBase, ovf, stream);
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "mp exhaust sync");
    FAF_CHECK(d_err.to_host()[0] != 0u, "expected real device overflow exhaust to set err_flag");
    std::printf("[PASS] bf16z mid-page promote (inline + esc[]) & real GPU overflow exhaust\n");

    // Probe W=32, 64, 96 (M2 fix)
    for (int64_t w : {32LL, 64LL, 96LL}) {
        const size_t ps = bf16z_plane_bytes(w);
        auto dp = DeviceBuffer<uint8_t>(ps, "m2_k");
        auto dq = DeviceBuffer<uint8_t>(ps, "m2_v");
        FAF_HIP_CHECK(hipMemsetAsync(dp.get(), 0, ps, stream), "m2zk");
        FAF_HIP_CHECK(hipMemsetAsync(dq.get(), 0, ps, stream), "m2zv");
        std::vector<uint16_t> h(static_cast<size_t>(4 * w));
        for (size_t i = 0; i < h.size(); ++i) h[i] = make_bf16_with_exp(i & 1, static_cast<uint8_t>(kBf16zDefaultBase + (i % 15)), i & 0x7F);
        auto dh = DeviceBuffer<uint16_t>::from_host(h, "m2_h");
        auto ko = DeviceBuffer<uint16_t>(h.size(), "m2_ko");
        auto vo = DeviceBuffer<uint16_t>(h.size(), "m2_vo");
        Bf16zOverflow novf{};
        bf16z_encode_paged_kv(dh.get(), dh.get(), w, 4, 0, dp.get(), dq.get(), (int64_t)ps, nullptr, w, kBf16zDefaultBase, novf, stream);
        bf16z_reader_probe_gpu({dp.get(), dq.get(), nullptr, (int64_t)ps, w, novf}, 4, ko.get(), vo.get(), stream);
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "m2 sync");
        FAF_CHECK(ko.to_host() == h && vo.to_host() == h, "bf16z_reader_probe_gpu mismatch for W=", w);
    }
    // NEW CRITICAL-1 / NEW HIGH-1 / mtp_bf16z=false checks:
    {
        faf::runtime::KvPoolSpec mspec;
        mspec.n_attn_layers = 1;
        mspec.act = Act::BF16;
        mspec.kv_bf16z = true;
        mspec.W = 256;
        mspec.has_mtp = true;
        mspec.mtp_bf16z = false;
        mspec.mtp_W = 256;
        faf::runtime::KvPagePool mpool(mspec, 4 * kBf16zPageRows, /*precommit=*/false);
        std::vector<int32_t> ptoks(kBf16zPageRows, 42);
        std::vector<int32_t> bt1, bt2;
        FAF_CHECK(mpool.ensure_pages(bt1, kBf16zPageRows), "mpool ensure bt1");
        mpool.publish_pages(bt1, ptoks.data(), 1);
        mpool.release_all(bt1);
        FAF_CHECK(mpool.cached_pages() == 1, "expected 1 cached page");
        mpool.reset_bf16z_overflow(stream);
        std::vector<int32_t> got_p;
        FAF_CHECK(!mpool.acquire_shared_prefix(ptoks.data(), 1, got_p),
                  "reset_bf16z_overflow MUST clear prefix_map_!");
        FAF_CHECK(mpool.cached_pages() == 0, "expected 0 cached pages after reset_bf16z_overflow");

        // CoW ensure_private_page popping an unindexed dead page holding raw_slot >= 0 must NOT leak it!
        faf::runtime::KvPoolSpec cspec = mspec;
        cspec.mtp_bf16z = true;
        faf::runtime::KvPagePool cpool(cspec, 4 * kBf16zPageRows, /*precommit=*/true);
        const int32_t max_slots = cpool.bf16z_overflow().max_slots;
        std::vector<uint16_t> noise(static_cast<size_t>(kBf16zPageRows * 256));
        for (size_t i = 0; i < noise.size(); ++i) noise[i] = static_cast<uint16_t>((i * 7919u + 12345u) & 0xFFFFu);
        auto d_noise = DeviceBuffer<uint16_t>::from_host(noise, "nh1_noise");
        std::vector<int32_t> bta;
        FAF_CHECK(cpool.ensure_pages(bta, kBf16zPageRows), "cpool ensure bta");
        auto d_bta = DeviceBuffer<int32_t>::from_host(bta, "nh1_bta");
        for (int iter = 0; iter < max_slots + 8; ++iter) {
            bf16z_encode_paged_plane(d_noise.get(), 256, kBf16zPageRows, 0, cpool.attn_k_base(0),
                                     (int64_t)cpool.page_bytes(), d_bta.get(), 256, kBf16zDefaultBase,
                                     cpool.bf16z_overflow(), stream);
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "nh1 enc");
            cpool.retain_page(bta[0]);
            std::vector<int32_t> btb{bta[0]};
            // Free a dead unindexed page? Even simpler: release btb's copy after CoW so the next iter pops it from lru_head_.
            FAF_CHECK(cpool.ensure_private_page(btb, 0, stream), "nh1 cow");
            cpool.release_page(bta[0]);
            bta[0] = btb[0];
            d_bta = DeviceBuffer<int32_t>::from_host(bta, "nh1_bta2");
            cpool.check_bf16z_overflow("nh1 cow leak check", stream);
        }
        std::printf("[PASS] bf16z NEW CRITICAL-1 (reset clears prefix_map_), NEW HIGH-1 (CoW reclaim), mtp_bf16z=false\n");
    }
    std::printf("[PASS] bf16z_reader_probe_gpu W=32/64/96 exact 0-ULP (M2)\n");
}

void bench_gpu_bw(hipStream_t stream) {
    constexpr int64_t W = 512;
    constexpr int n_pages = 512;  // 128 MiB raw BF16 (> 32 MiB MALL!)
    const size_t stride = bf16z_plane_bytes(W);
    std::mt19937 rng(99);
    std::vector<uint16_t> raw(static_cast<size_t>(n_pages) * kBf16zPageRows * W);
    for (size_t i = 0; i < raw.size(); ++i) {
        uint8_t e = (i % 3331 == 0) ? 131u : static_cast<uint8_t>(kBf16zDefaultBase + (rng() % 15));
        raw[i] = make_bf16_with_exp(rng() & 1, e, rng() & 0x7F);
    }
    std::vector<uint16_t> q(W);
    for (int i = 0; i < W; ++i) {
        float v = 0.01f * ((i % 17) - 8);
        uint32_t u; std::memcpy(&u, &v, 4);
        q[i] = static_cast<uint16_t>(u >> 16);
    }
    auto d_raw = DeviceBuffer<uint16_t>::from_host(raw, "b_raw");
    auto d_z = DeviceBuffer<uint8_t>(static_cast<size_t>(n_pages) * stride, "b_z");
    auto d_q = DeviceBuffer<uint16_t>::from_host(q, "b_q");
    auto d_or = DeviceBuffer<float>(n_pages * 8, "b_or");
    auto d_oz = DeviceBuffer<float>(n_pages * 8, "b_oz");
    auto d_next = DeviceBuffer<uint32_t>::from_host(std::vector<uint32_t>{0}, "b_n");
    auto d_err = DeviceBuffer<uint32_t>::from_host(std::vector<uint32_t>{0}, "b_e");
    Bf16zOverflow ovf{nullptr, d_next.get(), d_err.get(), nullptr, 0, W};

    bf16z_encode_paged_plane(d_raw.get(), W, static_cast<int64_t>(n_pages) * kBf16zPageRows, 0,
                             d_z.get(), (int64_t)stride, nullptr, W, kBf16zDefaultBase, ovf, stream);
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "bench encode");

    auto time_it = [&](auto &&fn) {
        for (int i = 0; i < 3; ++i) fn();
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "warmup");
        hipEvent_t e0, e1;
        FAF_HIP_CHECK(hipEventCreate(&e0), "e0");
        FAF_HIP_CHECK(hipEventCreate(&e1), "e1");
        std::vector<float> ms;
        for (int i = 0; i < 15; ++i) {
            FAF_HIP_CHECK(hipEventRecord(e0, stream), "rec0");
            fn();
            FAF_HIP_CHECK(hipEventRecord(e1, stream), "rec1");
            FAF_HIP_CHECK(hipEventSynchronize(e1), "sync1");
            float t = 0; FAF_HIP_CHECK(hipEventElapsedTime(&t, e0, e1), "el");
            ms.push_back(t);
        }
        FAF_HIP_CHECK(hipEventDestroy(e0), "d0");
        FAF_HIP_CHECK(hipEventDestroy(e1), "d1");
        std::sort(ms.begin(), ms.end());
        return ms[ms.size() / 2];
    };

    const double raw_gb = static_cast<double>(raw.size()) * 2.0 / 1e9;
    const double t_raw = time_it([&] {
        bf16z_bench_dot_gpu(d_raw.get(), d_z.get(), (int64_t)stride, n_pages, W, d_q.get(),
                            d_or.get(), nullptr, ovf, stream);
    });
    const double t_z = time_it([&] {
        bf16z_bench_dot_gpu(d_raw.get(), d_z.get(), (int64_t)stride, n_pages, W, d_q.get(),
                            nullptr, d_oz.get(), ovf, stream);
    });
    const double t_enc = time_it([&] {
        bf16z_encode_paged_plane(d_raw.get(), W, static_cast<int64_t>(n_pages) * kBf16zPageRows, 0,
                                 d_z.get(), (int64_t)stride, nullptr, W, kBf16zDefaultBase, ovf, stream);
    });
    std::printf("[BENCH] W=512 (128 MiB raw BF16 -> %.1f MiB bf16z, %.2f bpw):\n",
                (double)n_pages * stride / 1048576.0, (double)stride * 16.0 / (kBf16zPageRows * W * 2));
    std::printf("  encode     : %.3f ms (%.1f GB/s eff_raw)\n", t_enc, raw_gb / (t_enc / 1000.0));
    std::printf("  raw fdot2  : %.3f ms (%.1f GB/s eff_raw)\n", t_raw, raw_gb / (t_raw / 1000.0));
    std::printf("  bf16z fdot2: %.3f ms (%.1f GB/s eff_raw) -> %.3fx speedup!\n",
                t_z, raw_gb / (t_z / 1000.0), t_raw / t_z);
}

}  // namespace

int main() {
    test_host_roundtrip();
    hipStream_t stream = nullptr;
    FAF_HIP_CHECK(hipStreamCreate(&stream), "stream");
    test_all_bf16_patterns_and_bases(stream);
    test_gpu_roundtrip_and_rollback(stream);
    test_dirty_page_reuse(stream);
    test_batch_kv_encode(stream);
    test_kv_pool_cow_copy_and_exhaustion(stream);
    test_mistral5_bf16z_rows_exact(stream);
    test_bf16z_reader_direct(stream);
    test_kv_pool_native_pcache_and_mtp(stream);
    test_gqa_bf16z_0ulp(stream);
    test_midpage_promote_and_exhaust_recovery(stream);
    bench_gpu_bw(stream);
    FAF_HIP_CHECK(hipStreamDestroy(stream), "destroy");
    std::printf("All bf16z tests passed!\n");
    return 0;
}
