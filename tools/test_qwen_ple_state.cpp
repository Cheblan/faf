// Weight-free checks of tentative Qwen PLE and MTP state with the BF16 runtime kernels.
#include "common/check.hpp"
#include "kernels/norm.hpp"
#include "kernels/ple.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/qwen_verify.hpp"

#include <cstdint>
#include <cstdio>
#include <exception>
#include <utility>
#include <vector>

using namespace faf;
using namespace faf::kernels;

namespace {

DeviceBuffer<uint16_t> words(size_t count, size_t seed) {
    std::vector<uint16_t> data(count);
    for (size_t i = 0; i < count; ++i) data[i] = (uint16_t)(0x3d80 + (i * 13 + i / 17 + seed) % 512);
    return DeviceBuffer<uint16_t>::from_host(data, "BF16 rows");
}

// Compare a chain of speculative decisions with a straight forward over exactly the accepted rows.
// The MTP input of each step reads the previous step's committed streams.
void ple_mtp() {
    constexpr int H = 2, d = 32, width = H * d, ld = width + d, taps = 3, dilation = 2, S = (taps - 1) * dilation;
    constexpr size_t row = width * sizeof(uint16_t);
    constexpr Act act = Act::BF16;
    struct Slot {
        DeviceBuffer<uint8_t> ple_state, mtp_prev, ple_state_spare, mtp_prev_spare;
        bool gdn_to_spare = false;
    };
    auto init = [](size_t n) { return DeviceBuffer<uint8_t>::from_host(std::vector<uint8_t>(n), "state"); };
    Slot ref{init(S * row), init(row), {}, {}};
    Slot sq{init(S * row), init(row), init(S * row), init(row)};
    auto w = DeviceBuffer<float>::from_host(std::vector<float>(width, 0.05f), "norm");
    auto conv = DeviceBuffer<float>::from_host(std::vector<float>(width * taps, 0.125f), "convolution");
    auto copy = [](void *dst, const void *src, size_t n) {
        FAF_HIP_CHECK(hipMemcpyAsync(dst, src, n, hipMemcpyDeviceToDevice, nullptr), "state copy");
    };
    constexpr struct { int rows, keep; } steps[] = {
        {6, 6}, {3, 0}, {4, 2}, {2, 1}, {1, 1}, {5, 0}, {6, 5}, {2, 2},
    };
    int seed = 0;
    for (const auto [rows, keep] : steps) {
        seed += 37;
        auto kv = words(rows * ld, seed);
        auto forward = [&](Slot &slot, int T, bool verify) {
            const PleShape sh{T, H, d, taps, dilation, ld};
            auto x = words(T * width, seed + 7);
            DeviceBuffer<uint16_t> hist((S + T) * width, "history"), prev(width, "MTP input");
            DeviceBuffer<float> sigma(H * T, "sigma");
            slot.gdn_to_spare = verify;
            ple_gate(kv.get(), x.get(), w.get(), w.get(), w.get(), slot.ple_state.get(), sh, 1e-5f, hist.get(),
                     sigma.get(), act, nullptr);
            ple_conv(hist.get(), sigma.get(), kv.get(), conv.get(), sh, x.get(), runtime::qwen_ple_state_out(slot),
                     act, nullptr);
            group_rmsnorm_zc(slot.mtp_prev.get(), w.get(), prev.get(), 1, H, d, 1e-5f, act, nullptr);
            copy(runtime::qwen_mtp_prev_out(slot), x.get() + (T - 1) * width, row);
            slot.gdn_to_spare = false;
            if (verify) {
                FAF_CHECK(slot.ple_state.to_host() == ref.ple_state.to_host(), "verify changed committed PLE");
                FAF_CHECK(slot.mtp_prev.to_host() == ref.mtp_prev.to_host(), "verify changed committed MTP");
                if (keep == rows) runtime::qwen_keep_ple_mtp(slot);
                else if (keep) {
                    copy(slot.ple_state.get(), hist.get() + keep * width, S * row);
                    copy(slot.mtp_prev.get(), x.get() + (keep - 1) * width, row);
                }
            }
            auto out = x.to_host();
            out.resize(keep * width);
            return std::make_pair(prev.to_host(), out);
        };
        auto speculative = forward(sq, rows, true);
        if (keep) FAF_CHECK(speculative == forward(ref, keep, false), "activation mismatch at ", rows, "/", keep);
        FAF_CHECK(sq.ple_state.to_host() == ref.ple_state.to_host(), "PLE mismatch at ", rows, "/", keep);
        FAF_CHECK(sq.mtp_prev.to_host() == ref.mtp_prev.to_host(), "MTP mismatch at ", rows, "/", keep);
    }
}

}  // namespace

int main() {
    try {
        ple_mtp();
        std::puts("PASS: Qwen PLE and MTP state and accepted activations match after full, partial and dropped verifies");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
