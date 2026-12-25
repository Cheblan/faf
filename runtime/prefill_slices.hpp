#pragma once
// How a prefill forward is cut where the cut is part of the arithmetic.

#include <algorithm>
#include <cstdint>

namespace faf::runtime {

// A wider forward gives the bits of consecutive forwards of this many rows. Four things depend on where a forward
// ends, so inside a wider one they stop and restart at every multiple of kPrefillPassRows: the 10-token blocks of the
// GDP scan, the DSA scoring batches (1-15 rows take the decode reduction), the KV8 commit / staging that goes with
// them, and the MTP catch-up slices (below 29 rows Q8 leaves WMMA). Every other prefill kernel computes a row from
// that row alone.
inline constexpr int64_t kPrefillPassRows = 8192;
// Forwards up to here run the decode / small-batch kernels.
inline constexpr int64_t kSmallForwardRows = 32;

// Rows of the slice that starts at row t of a T-row forward: at most max_rows, never across a pass border.
constexpr int64_t prefill_slice(int64_t t, int64_t T, int64_t max_rows) {
    return std::min({max_rows, T - t, kPrefillPassRows - t % kPrefillPassRows});
}

// Rows at the end of a T-row forward that must run as a forward of their own, because alone they would take the
// small-batch kernels; 0 = none.
constexpr int64_t prefill_small_tail(int64_t T) {
    const int64_t tail = T % kPrefillPassRows;
    return T > kPrefillPassRows && tail <= kSmallForwardRows ? tail : 0;
}

}  // namespace faf::runtime
