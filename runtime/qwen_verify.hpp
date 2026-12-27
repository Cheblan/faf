#pragma once

#include <cstdint>
#include <utility>

namespace faf::runtime {

// PLE and MTP read the committed buffers, then overwrite an entire output each. During verification
// they can use the same spare-set policy as GDN. A drop leaves both inputs intact. A partial keep
// replaces them directly from the accepted history window and activation row.
template <typename SeqState>
uint8_t *qwen_ple_state_out(const SeqState &sq) {
    return (sq.gdn_to_spare ? sq.ple_state_spare : sq.ple_state).get();
}

template <typename SeqState>
uint8_t *qwen_mtp_prev_out(const SeqState &sq) {
    return (sq.gdn_to_spare ? sq.mtp_prev_spare : sq.mtp_prev).get();
}

template <typename SeqState>
void qwen_keep_ple_mtp(SeqState &sq) {
    if (sq.ple_state.size()) std::swap(sq.ple_state, sq.ple_state_spare);
    if (sq.mtp_prev.size()) std::swap(sq.mtp_prev, sq.mtp_prev_spare);
}

}  // namespace faf::runtime
