#pragma once

#include "formats/q6.hpp"
#include "formats/q8.hpp"
#include "kernels/draft2s.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/q4_device.hpp"
#include "runtime/q6_device.hpp"
#include "runtime/q8_device.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace faf::runtime {

Q6Weight slice_q6_rows(const char *fn, const Q6DeviceView &v, const std::vector<int32_t> &selected_rows);
Q8Weight slice_q8_rows(const char *fn, const Q8DeviceView &v, const std::vector<int32_t> &selected_rows);

struct Head2SGuard {
    float m0 = 0.5f;
    float kappa = 0.12f;
    float w_perp_scale = 0.0f;
    float q4_row_rms = 0.0f;
};

void build_head_2s_impl(const char *fn, const Q8DeviceView &w_q8, int64_t vocab,
                        const std::vector<uint16_t> &e_bf16, int64_t R,
                        const std::vector<int32_t> &selected_rows, int32_t M_cand, int32_t cap, int threads,
                        const char *tag, DeviceBuffer<uint16_t> &out_E, Q4Device &out_P,
                        DeviceBuffer<int32_t> &out_map, size_t &out_bytes, Head2SGuard *out_guard = nullptr);

// The two-stage draft head's launch parameters (Head: a model's Head2S). A narrow step scores the head's first V_narrow
// rows, a wide one all V.
template <typename Head>
kernels::Draft2SParams draft2s_params(const Head &h, const Q8DeviceView &w_q8, bool wide) {
    const int64_t v = wide ? h.V : h.V_narrow;
    Q4DeviceView p = h.P_q4.view();
    p.N = v;
    return {h.E_bf16.get(), p, w_q8, h.row_map.size() ? h.row_map.get() : nullptr, h.R, v, h.M_cand, h.cap};
}

}  // namespace faf::runtime
