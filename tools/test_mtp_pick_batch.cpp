#include "common/check.hpp"
#include "kernels/mtp_pick.hpp"
#include "runtime/device_buffer.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

using namespace faf;

namespace {

struct Run {
    float inv_T;
};

void check(int rows, int n) {
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    const float temps[] = {0.5f, 1.25f, 2.f, 1.f, -1.f, nan, inf, 0.f};
    std::vector<Run> runs(rows);
    std::vector<float> x(rows * n);
    for (int r = 0; r < rows; ++r) {
        runs[r].inv_T = r < 8 ? temps[r] : 0.125f * r;
        float *row = x.data() + r * n;
        for (int i = 0; i < n; ++i) row[i] = float((i * 37 + (r < 2 ? 0 : r)) % 211 - 105) / 16.f;
        if (r < 2 && n > 2) row[1] = row[n - 1] = 10.f;
        if (r == 2) row[n - 1] = nan;
        if (r == 3) std::fill_n(row, n, nan);
        if (r == 8) row[0] = row[n - 1] = inf;
        if (r == 9) std::fill_n(row, n, -inf);
    }
    auto logits = DeviceBuffer<float>::from_host(x, "logits");
    auto err = DeviceBuffer<uint32_t>::from_host({1, 2, 3, 4, 5, 6, 7, 8, 9}, "errors");
    auto emb = DeviceBuffer<kernels::EmbeddingError>::from_host({{0x123456789abcdef0ULL}}, "embedding error");
    DeviceBuffer<kernels::MtpPick> ref(rows, "scalar picks"), got(rows, "batched picks");
    for (int r = 0; r < rows; ++r)
        kernels::mtp_pick(logits.get() + r * n, n, runs[r].inv_T, err.get(), err.get() + 3, err.get() + 6,
                          emb.get(), ref.get() + r, nullptr);
    kernels::mtp_pick_rows(logits.get(), n, runs, err.get(), err.get() + 3, err.get() + 6, emb.get(), got.get(), nullptr);
    const auto a = ref.to_host(), b = got.to_host();
    // All 64 bytes, including p_top1, the NaN flag, and the shared error record in every row.
    for (int r = 0; r < rows; ++r)
        FAF_CHECK(std::memcmp(&a[r], &b[r], sizeof(a[r])) == 0, "pick mismatch rows=", rows, " n=", n, " row=", r);
    if (rows >= 2 && n > 2) {
        FAF_CHECK(b[0].best == 1 && b[0].best_v == 10.f && b[0].second_v == 10.f, "tie mismatch");
        FAF_CHECK(b[0].p_top1 < b[1].p_top1, "temperatures did not affect identical rows");
    }
    if (rows >= 4) FAF_CHECK(b[2].nan && b[3].nan && !b[1].nan, "NaN flags");
}

}  // namespace

int main() {
    try {
        check(1, 13);
        check(2, 1);
        check(2, 512);
        check(3, 1024);
        check(8, 1025);
        check(16, 4097);
        check(2, 65537);
        check(17, 129);
        std::puts("PASS MTP row picks match scalar calls bit for bit");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
