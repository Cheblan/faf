// Compare the HT4 mixer-to-FFN handoff with both original launches, including stored BF16 residuals.
#include "common/bf16.hpp"
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/wide_residual.hpp"
#include "runtime/device_buffer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace faf;
using namespace faf::kernels;

static void compare(int T, int D) {
    constexpr int S = 3;
    std::mt19937 rng(231 + T);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<uint16_t> st(T * S * D);
    std::vector<float> y(T * D), sv(D), su(D), norm(D);
    for (auto &v : st) v = f32_to_bf16_bits(dist(rng));
    for (auto &v : y) v = dist(rng);
    for (auto &v : sv) v = dist(rng);
    for (auto &v : su) v = dist(rng);
    for (auto &v : norm) v = 1.f + dist(rng);
    // The first two terms cancel. Summing stream 2 before stream 1 loses the third term.
    st[0] = f32_to_bf16_bits(0x1p28f);
    st[D] = f32_to_bf16_bits(-0x1p28f);
    st[2 * D] = f32_to_bf16_bits(1.f);
    sv[0] = 0.f;
    su[0] = norm[0] = 1.f;
    if (T > 1) {
        y[D] = -0.f;
        y[D + 128] = INFINITY;
        st[S * D + 7] = f32_to_bf16_bits(NAN);
    }

    using F = DeviceBuffer<float>;
    using U = DeviceBuffer<uint16_t>;
    auto a = U::from_host(st, "split"), b = U::from_host(st, "fused");
    U x(T * D, "split x"), z(T * D, "fused x");
    auto dy = F::from_host(y, "y"), dv = F::from_host(sv, "sv"), du = F::from_host(su, "su");
    auto nw = F::from_host(norm, "norm"), wl = F::from_host({-.1f, .2f, .8f}, "write");
    auto ret = F::from_host({.3f, .3f, -.9f}, "retention"), rl = F::from_host({.5f, .5f, -.3f}, "read");
    auto read = [&] {
        wide_residual_read_rmsnorm_fwht128_in_f16(a.get(), rl.get(), nw.get(), du.get(), nullptr, x.get(),
                                                  T, S, D, 1e-5f, Act::BF16, nullptr);
    };
    fwht128_out_wide_residual_write(a.get(), dy.get(), dv.get(), nullptr, wl.get(), ret.get(), .1f, T, S, D,
                                    Act::BF16, nullptr);
    read();
    auto fuse = [&](int t, int s, int d, Act act) {
        return try_ht4_residual_to_ffn(b.get(), dy.get(), dv.get(), wl.get(), ret.get(), .1f, rl.get(), nw.get(),
                                       du.get(), z.get(), t, s, d, 1e-5f, act, nullptr);
    };
    FAF_CHECK(!fuse(0, S, D, Act::BF16) && !fuse(17, S, D, Act::BF16) && !fuse(T, 2, D, Act::BF16) &&
                  !fuse(T, S, D - 1, Act::BF16) && !fuse(T, S, 3200, Act::BF16) && !fuse(T, S, D, Act::F32),
              "accepted an unsupported shape or dtype");
    FAF_CHECK(fuse(T, S, D, Act::BF16), "missed the fused path");
    FAF_HIP_CHECK(hipDeviceSynchronize(), "HT4 residual");
    auto ref = a.to_host();
    FAF_CHECK(ref == b.to_host(), "BF16 streams differ at T=", T, " D=", D);
    const auto expected = x.to_host();
    FAF_CHECK(expected == z.to_host(), "F16 FFN input differs at T=", T, " D=", D);
    if (T == 1) {
        std::swap_ranges(ref.begin() + D, ref.begin() + 2 * D, ref.begin() + 2 * D);
        a.upload(ref);
        rl.upload({.5f, -.3f, .5f});
        read();
        FAF_CHECK(expected != x.to_host(), "reordered-sum control was insensitive");
    }
    std::printf("[PASS] HT4 residual T=%d D=%d: %zu bytes identical\n", T, D, (ref.size() + expected.size()) * 2);
}

int main() {
    try {
        FAF_HIP_CHECK(hipSetDevice(0), "set device");
        compare(1, 512);
        for (int t : {1, 2, 3, 8, 15, 16}) compare(t, 3072);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAILED: %s\n", e.what());
        return 1;
    }
}
