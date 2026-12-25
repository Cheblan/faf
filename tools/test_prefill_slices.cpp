// Unit tests for runtime/prefill_slices.hpp: a wide prefill forward is cut exactly where consecutive
// kPrefillPassRows-row forwards are. Host-only; no GPU.
//
// Usage: test_prefill_slices

#include "common/check.hpp"
#include "runtime/prefill_slices.hpp"

#include <algorithm>
#include <cstdio>
#include <vector>

namespace {

using namespace faf::runtime;
constexpr int64_t kPass = kPrefillPassRows;

// The GDP strip loop of Mistral5Session: 510 tokens, and a rest of up to 32 joins the strip before it.
int64_t gdp_strip(int64_t t, int64_t T) {
    const int64_t left = prefill_slice(t, T, kPass);
    return left <= 510 + 32 ? left : 510;
}

// Slice starts of rows [first, T), shifted by base.
void cut(std::vector<int64_t> &out, int64_t first, int64_t T, int64_t max_rows, int64_t base) {
    for (int64_t t = first; t < T; t += max_rows == 510 ? gdp_strip(t, T) : prefill_slice(t, T, max_rows))
        out.push_back(base + t);
}

// max_rows as in Mistral5Session: 510-token GDP strips, whole-pass DSA batches, 512-row MTP slices. first = 1: the
// MTP catch-up of a sequence's first forward has no pair for row 0.
void test_joined_is_split() {
    std::vector<int64_t> joined, split;
    for (int64_t max_rows : {int64_t(510), int64_t(512), 2 * kPass})
        for (int64_t first : {0, 1})
            for (int64_t T = kPass + 1; T <= 2 * kPass; ++T) {
                joined.clear(), split.clear();
                cut(joined, first, T, max_rows, 0);
                cut(split, first, kPass, max_rows, 0);
                cut(split, 0, T - kPass, max_rows, kPass);
                FAF_CHECK(joined == split, "T = ", T, ", max_rows = ", max_rows, ", first = ", first);
            }
}

void test_one_pass_unchanged() {
    for (int64_t T = 1; T <= kPass; ++T)
        for (int64_t max_rows : {int64_t(510), T})
            for (int64_t t = 0; t < T; t += max_rows)
                FAF_CHECK(prefill_slice(t, T, max_rows) == std::min(max_rows, T - t), "T = ", T, ", t = ", t);
}

void test_small_tail() {
    for (int64_t T = 1; T <= 2 * kPass; ++T) {
        const int64_t n = T - kPass;
        FAF_CHECK(prefill_small_tail(T) == (n >= 1 && n <= 32 ? n : 0), "T = ", T, ": ", prefill_small_tail(T));
    }
    FAF_CHECK(prefill_small_tail(2 * kPass + 5) == 5, "three passes");
}

}  // namespace

int main() {
    try {
        test_joined_is_split();
        test_one_pass_unchanged();
        test_small_tail();
        std::printf("test_prefill_slices: all passed\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "test_prefill_slices: %s\n", e.what());
        return 1;
    }
}
