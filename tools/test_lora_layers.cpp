// GPU unit tests for generalized PEFT LoRA kernels (kernels/lora_linear.hpp + runtime/lora_device.hpp).
// Verifies FP64 host ref vs HIP across r in {1,8,16,64,256}, M in {1,4,16,17,64}, BF16/F32, col_offset slices,
// cross-M determinism, scale=0 exact no-op, canonical ablit ordering, and FAF_CHECK fail-closed guards.

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/ablit.hpp"
#include "kernels/lora_linear.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/lm_head_lora.hpp"
#include "runtime/lora_device.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace faf;

template <typename Fn>
void expect_error(const char *tag, Fn &&fn) {
    bool caught = false;
    try {
        fn();
    } catch (const Error &) {
        caught = true;
    }
    FAF_CHECK(caught, "test_lora_layers: expected FAF_CHECK error for ", tag);
}

void test_lora_kernels_matrix(hipStream_t stream) {
    for (int64_t r : {1, 8, 16, 64, 256}) {
        const int64_t in_dim = 192;
        const int64_t out_dim = 128;
        const int64_t ld = 192;
        const int64_t col_offset = 32;
        const float scale = 0.375f;

        LoraModule mod;
        mod.target = LoraTargetKind::QProj;
        mod.layer = 0;
        mod.peft_name = "layers.0.self_attn.q_proj";
        mod.rank = r;
        mod.in_dim = in_dim;
        mod.out_dim = out_dim;
        mod.a_bf16.resize((size_t)(r * in_dim));
        mod.b_bf16.resize((size_t)(out_dim * r));
        std::vector<uint16_t> b_t((size_t)(r * out_dim));
        for (size_t i = 0; i < mod.a_bf16.size(); ++i)
            mod.a_bf16[i] = f32_to_bf16_bits(0.03125f * (float)((int)(i * 7 % 11) - 5));
        for (int64_t o = 0; o < out_dim; ++o) {
            for (int64_t j = 0; j < r; ++j) {
                const uint16_t h = f32_to_bf16_bits(0.0625f * (float)((int)((o * 13 + j * 5) % 9) - 4));
                mod.b_bf16[(size_t)(o * r + j)] = h;
                b_t[(size_t)(j * out_dim + o)] = h;
            }
        }
        auto a_dev = DeviceBuffer<uint16_t>::from_host(mod.a_bf16, "a");
        auto bt_dev = DeviceBuffer<uint16_t>::from_host(b_t, "bt");

        // Prepare reference 64-row input and base output.
        std::vector<float> x64_f32((size_t)(64 * in_dim));
        std::vector<uint16_t> x64_bf16((size_t)(64 * in_dim));
        std::vector<float> y64_base_f32((size_t)(64 * ld));
        std::vector<uint16_t> y64_base_bf16((size_t)(64 * ld));
        for (size_t i = 0; i < x64_f32.size(); ++i) {
            x64_bf16[i] = f32_to_bf16_bits(std::sin(0.17f * (float)i) * 1.5f);
            x64_f32[i] = bf16_bits_to_f32(x64_bf16[i]);
        }
        for (size_t i = 0; i < y64_base_f32.size(); ++i) {
            y64_base_bf16[i] = f32_to_bf16_bits(std::cos(0.11f * (float)i) * 2.0f);
            y64_base_f32[i] = bf16_bits_to_f32(y64_base_bf16[i]);
        }

        std::vector<float> row0_m1_f32;
        for (int64_t M : {1, 4, 16, 17, 64}) {
            // F32 path vs FP64 host ref and exact F32-FMA host ref
            std::vector<float> x_m(x64_f32.begin(), x64_f32.begin() + M * in_dim);
            std::vector<float> y_m(y64_base_f32.begin(), y64_base_f32.begin() + M * ld);
            std::vector<float> y_ref64 = y_m;
            std::vector<float> y_ref32 = y_m;
            auto x_dev = DeviceBuffer<float>::from_host(x_m, "x_f32");
            auto y_dev = DeviceBuffer<float>::from_host(y_m, "y_f32");
            DeviceBuffer<float> z_dev((size_t)(M * r), "z");
            kernels::lora_proj_a(x_dev.get(), a_dev.get(), z_dev.get(), M, r, in_dim, kernels::Act::F32, stream);
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
            std::vector<float> z_host = z_dev.to_host();
            kernels::lora_proj_b_add(y_dev.get(), M, ld, col_offset, out_dim, bt_dev.get(), out_dim,
                                     z_dev.get(), r, scale, kernels::Act::F32, stream);
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
            std::vector<float> got_f32 = y_dev.to_host();

            lora_linear_delta_reference_f64(mod, (double)scale, x_m.data(), M, y_ref64.data(), ld, col_offset);
            lora_linear_delta_reference_f32_fma(mod, scale, z_host.data(), M, y_ref32.data(), ld, col_offset);

            double max_err = 0.0, max_mag = 0.0;
            for (int64_t t = 0; t < M; ++t) {
                for (int64_t o = 0; o < ld; ++o) {
                    const size_t idx = (size_t)(t * ld + o);
                    if (o < col_offset || o >= col_offset + out_dim) {
                        FAF_CHECK(got_f32[idx] == y_m[idx], "out-of-slice column altered");
                    } else {
                        FAF_CHECK(got_f32[idx] == y_ref32[idx], "lora_proj_b_add F32 not bit-exact vs f32_fma ref");
                        max_err = std::max(max_err, std::fabs((double)got_f32[idx] - (double)y_ref64[idx]));
                        max_mag = std::max(max_mag, std::fabs((double)y_ref64[idx]));
                    }
                }
            }
            FAF_CHECK(max_err <= 2e-4 * (1.0 + max_mag), "r=", r, " M=", M, " F32 err=", max_err);
            if (M == 1) {
                row0_m1_f32.assign(got_f32.begin(), got_f32.begin() + ld);
            } else {
                // Exact row-0 determinism across decode (M=1,4,16) and prefill (M=17,64).
                for (int64_t o = 0; o < ld; ++o)
                    FAF_CHECK(got_f32[(size_t)o] == row0_m1_f32[(size_t)o],
                              "row 0 drifted between M=1 and M=", M, " at r=", r, " col=", o);
            }

            // BF16 path
            std::vector<uint16_t> xb_m(x64_bf16.begin(), x64_bf16.begin() + M * in_dim);
            std::vector<uint16_t> yb_m(y64_base_bf16.begin(), y64_base_bf16.begin() + M * ld);
            auto xb_dev = DeviceBuffer<uint16_t>::from_host(xb_m, "x_bf16");
            auto yb_dev = DeviceBuffer<uint16_t>::from_host(yb_m, "y_bf16");
            kernels::lora_proj_a(xb_dev.get(), a_dev.get(), z_dev.get(), M, r, in_dim, kernels::Act::BF16, stream);
            kernels::lora_proj_b_add(yb_dev.get(), M, ld, col_offset, out_dim, bt_dev.get(), out_dim,
                                     z_dev.get(), r, scale, kernels::Act::BF16, stream);
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
            std::vector<uint16_t> got_bf16 = yb_dev.to_host();
            for (int64_t t = 0; t < M; ++t) {
                for (int64_t o = 0; o < ld; ++o) {
                    const size_t idx = (size_t)(t * ld + o);
                    if (o < col_offset || o >= col_offset + out_dim) {
                        FAF_CHECK(got_bf16[idx] == yb_m[idx], "BF16 out-of-slice column altered");
                    } else {
                        const float g = bf16_bits_to_f32(got_bf16[idx]);
                        const float w = bf16_bits_to_f32(f32_to_bf16_bits(y_ref64[idx]));
                        FAF_CHECK(std::fabs(g - w) <= 0.02f * (1.0f + std::fabs(w)),
                                  "BF16 mismatch r=", r, " M=", M, ": ", g, " vs ", w);
                    }
                }
            }

            // scale == 0 exact no-op
            auto y0_dev = DeviceBuffer<uint16_t>::from_host(yb_m, "y0");
            kernels::lora_proj_b_add(y0_dev.get(), M, ld, col_offset, out_dim, bt_dev.get(), out_dim,
                                     z_dev.get(), r, 0.0f, kernels::Act::BF16, stream);
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
            FAF_CHECK(y0_dev.to_host() == yb_m, "scale=0 altered BF16 output");
        }
        std::printf("  [PASS] lora_linear matrix r=%lld (M=1,4,16,17,64, F32+BF16+det+noop)\n", (long long)r);
    }
}

void test_canonical_ablit_order(hipStream_t stream) {
    // Verify canonical sublayer order: y = W*x -> y += LoRA -> ablit_project(y, r, w).
    constexpr int64_t M = 8, d = 64, r = 4;
    std::vector<float> y_w(M * d), x(M * d), dir(d, 0.0f);
    dir[0] = 1.0f;
    for (int64_t i = 0; i < M * d; ++i) {
        x[i] = 0.25f * std::sin(0.3f * (float)i);
        y_w[i] = 1.0f + 0.1f * (float)(i % 7);
    }
    std::vector<uint16_t> a(r * d, f32_to_bf16_bits(0.125f)), bt(r * d, f32_to_bf16_bits(0.5f));
    auto x_d = DeviceBuffer<float>::from_host(x, "x");
    auto y_d = DeviceBuffer<float>::from_host(y_w, "y");
    auto a_d = DeviceBuffer<uint16_t>::from_host(a, "a");
    auto bt_d = DeviceBuffer<uint16_t>::from_host(bt, "bt");
    auto r_d = DeviceBuffer<float>::from_host(dir, "r");
    DeviceBuffer<float> z_d(M * r, "z");
    kernels::lora_proj_a(x_d.get(), a_d.get(), z_d.get(), M, r, d, kernels::Act::F32, stream);
    kernels::lora_proj_b_add(y_d.get(), M, d, 0, d, bt_d.get(), d, z_d.get(), r, 1.0f, kernels::Act::F32, stream);
    kernels::ablit_project(y_d.get(), r_d.get(), 1.0f, M, d, kernels::Act::F32, stream, /*positive_only=*/false);
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
    std::vector<float> got = y_d.to_host();
    // Projecting out e_0 strictly after LoRA must zero col 0 regardless of the LoRA delta on col 0.
    for (int64_t t = 0; t < M; ++t) {
        FAF_CHECK(std::fabs(got[(size_t)(t * d)]) <= 1e-5f,
                  "ablit after LoRA did not cancel col 0: ", got[(size_t)(t * d)]);
    }
    std::printf("  [PASS] test_canonical_ablit_order\n");
}

void test_guard_refusals(hipStream_t stream) {
    DeviceBuffer<float> buf(64, "buf");
    DeviceBuffer<uint16_t> w(64, "w");
    expect_error("null x", [&] { kernels::lora_proj_a(nullptr, w.get(), buf.get(), 1, 4, 8, kernels::Act::F32, stream); });
    expect_error("rank=0", [&] { kernels::lora_proj_a(buf.get(), w.get(), buf.get(), 1, 0, 8, kernels::Act::F32, stream); });
    expect_error("rank=257", [&] { kernels::lora_proj_a(buf.get(), w.get(), buf.get(), 1, 257, 8, kernels::Act::F32, stream); });
    expect_error("oob col slice", [&] {
        kernels::lora_proj_b_add(buf.get(), 1, 8, 6, 4, w.get(), 4, buf.get(), 4, 1.0f, kernels::Act::F32, stream);
    });
    expect_error("NaN scale", [&] {
        kernels::lora_proj_b_add(buf.get(), 1, 8, 0, 4, w.get(), 4, buf.get(), 4,
                                 std::numeric_limits<float>::quiet_NaN(), kernels::Act::F32, stream);
    });
    std::printf("  [PASS] test_guard_refusals\n");
}

}  // namespace

int main() {
    hipStream_t stream = nullptr;
    FAF_HIP_CHECK(hipStreamCreate(&stream), "stream");
    std::printf("Running GPU LoRA layer tests...\n");
    test_lora_kernels_matrix(stream);
    test_canonical_ablit_order(stream);
    test_guard_refusals(stream);
    FAF_HIP_CHECK(hipStreamDestroy(stream), "destroy stream");
    std::printf("All GPU LoRA layer tests passed!\n");
    return 0;
}
