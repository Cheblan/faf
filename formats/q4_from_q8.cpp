#include "formats/q4_from_q8.hpp"

#include "common/check.hpp"

#include <algorithm>
#include <atomic>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strix {

namespace {

constexpr int64_t kRowsPerItem = 1024;

template <typename W>
W slice_rows(const W &src, int64_t r0, int64_t r1, int64_t row_bytes) {
    const int64_t gpr = src.K / src.G;
    W w;
    w.N = r1 - r0, w.K = src.K, w.G = src.G;
    w.q.assign(src.q.begin() + r0 * row_bytes, src.q.begin() + r1 * row_bytes);
    w.scale.assign(src.scale.begin() + r0 * gpr, src.scale.begin() + r1 * gpr);
    w.minv.assign(src.minv.begin() + r0 * gpr, src.minv.begin() + r1 * gpr);
    return w;
}

template <typename SrcW, void (*CheckSrc)(const SrcW &, const char *), std::vector<float> (*DequantSrc)(const SrcW &)>
Q4Weight quantize_q4_from_rows(const SrcW &src, int64_t row_bytes, int64_t G, int threads, const char *fn_name) {
    CheckSrc(src, (std::string(fn_name) + ": src").c_str());
    STRIX_CHECK(q4_group_size_supported(G), fn_name, ": Q4 group size ", G, ", expected 32, 64 or 128");
    STRIX_CHECK(src.K % G == 0, fn_name, ": K = ", src.K, " is not a multiple of the Q4 group size ", G);
    STRIX_CHECK(threads >= 1 && threads <= 64, fn_name, ": threads ", threads, ", expected 1..64");

    const int64_t items = (src.N + kRowsPerItem - 1) / kRowsPerItem;
    std::vector<Q4Weight> parts((size_t)items);
    std::atomic<int64_t> next{0};
    std::mutex err_mu;
    std::string first_err;
    auto worker = [&] {
        for (;;) {
            const int64_t i = next.fetch_add(1);
            if (i >= items) return;
            {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!first_err.empty()) return;
            }
            const int64_t r0 = i * kRowsPerItem, r1 = std::min(src.N, r0 + kRowsPerItem);
            try {
                const SrcW rows = slice_rows(src, r0, r1, row_bytes);
                const std::vector<float> f = DequantSrc(rows);
                parts[(size_t)i] = quantize_q4(f.data(), rows.N, rows.K, G);
            } catch (const std::exception &e) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (first_err.empty())
                    first_err = "rows [" + std::to_string(r0) + ", " + std::to_string(r1) + "): " + e.what();
                return;
            }
        }
    };
    const int n = (int)std::min<int64_t>(threads, items);
    std::vector<std::thread> pool;
    pool.reserve((size_t)n);
    try {
        for (int t = 0; t < n; ++t) pool.emplace_back(worker);
    } catch (const std::exception &e) {
        next.store(items);
        for (std::thread &th : pool) th.join();
        STRIX_FAIL(fn_name, ": starting worker ", pool.size() + 1, " of ", n, " failed: ", e.what());
    }
    for (std::thread &th : pool) th.join();
    STRIX_CHECK(first_err.empty(), fn_name, ": ", first_err);

    Q4Weight out;
    for (const Q4Weight &p : parts) append_rows_q4(out, p, fn_name);
    STRIX_CHECK(out.N == src.N && out.K == src.K && out.G == G, fn_name, ": result [", out.N, ", ", out.K, "] G ",
                out.G, ", expected [", src.N, ", ", src.K, "] G ", G);
    check_q4(out, (std::string(fn_name) + ": result").c_str());
    return out;
}

}  // namespace

Q4Weight quantize_q4_from_q8(const Q8Weight &src, int64_t G, int threads) {
    return quantize_q4_from_rows<Q8Weight, check_q8, dequantize_q8>(src, src.K, G, threads, "quantize_q4_from_q8");
}

Q4Weight quantize_q4_from_q6(const Q6Weight &src, int64_t G, int threads) {
    return quantize_q4_from_rows<Q6Weight, check_q6, dequantize_q6>(src, q6_row_bytes(src.K), G, threads,
                                                                   "quantize_q4_from_q6");
}

}  // namespace strix
