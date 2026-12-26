// Unit tests for Q8 routed MoE expert kernels (decode + grouped prefill + Panel16 + MoeSharedAdd).

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "formats/q5.hpp"
#include "formats/q8.hpp"
#include "kernels/linear_q4.hpp"
#include "kernels/linear_q8.hpp"
#include "kernels/moe_grouped.hpp"
#include "kernels/panel16.hpp"
#include "kernels/swiglu.hpp"
#include "runtime/q5_device.hpp"
#include "runtime/q8_device.hpp"
#include "runtime/qweight.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

using namespace faf;
using namespace faf::kernels;

namespace {

float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t)((u >> 16) | ((u & 0x007fffffu) ? 0x0040u : 0u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

float silu_f32(float v) { return v / (1.0f + std::exp(-v)); }

Q8Device make_q8_panel16(const Q8Device &src, hipStream_t stream) {
    Q8Device p;
    p.q = DeviceBuffer<uint8_t>(src.q.size(), "p16_q");
    p.scale = DeviceBuffer<uint16_t>(src.scale.size(), "p16_s");
    p.minv = DeviceBuffer<uint16_t>(src.minv.size(), "p16_m");
    p.N = src.N;
    p.K = src.K;
    p.G = src.G;
    repack_q8_to_panel16(src.q.get(), src.scale.get(), src.minv.get(), p.q.get(), p.scale.get(), p.minv.get(),
                         src.N, src.K, src.G, stream);
    return p;
}

std::vector<float> make_rand_f32(size_t n, std::mt19937 &rng, float scale = 0.5f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float &x : v) x = dist(rng);
    return v;
}

void check_close(const char *tag, const std::vector<float> &got, const std::vector<float> &ref, float max_abs,
                 float max_rel) {
    FAF_CHECK(got.size() == ref.size(), tag, ": size mismatch ", got.size(), " vs ", ref.size());
    double worst_abs = 0.0, worst_rel = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        FAF_CHECK(std::isfinite(got[i]), tag, ": non-finite output at ", i);
        const double diff = std::abs((double)got[i] - (double)ref[i]);
        const double denom = std::max(1e-2, std::abs((double)ref[i]));
        worst_abs = std::max(worst_abs, diff);
        worst_rel = std::max(worst_rel, diff / denom);
    }
    FAF_CHECK(worst_abs <= max_abs || worst_rel <= max_rel, tag, ": error too high (max_abs=", worst_abs,
                ", max_rel=", worst_rel, ")");
}

void check_bit_exact(const char *tag, const std::vector<uint16_t> &a, const std::vector<uint16_t> &b) {
    FAF_CHECK(a.size() == b.size(), tag, ": bit-exact size mismatch");
    for (size_t i = 0; i < a.size(); ++i) {
        FAF_CHECK(a[i] == b[i], tag, ": mismatch at ", i, " (", a[i], " vs ", b[i], ")");
    }
}

std::vector<float> download_act_as_f32(const void *ptr, size_t n, Act act) {
    std::vector<float> out(n);
    if (act == Act::F32) {
        FAF_HIP_CHECK(hipMemcpy(out.data(), ptr, n * 4, hipMemcpyDeviceToHost), "d2h f32");
    } else {
        std::vector<uint16_t> tmp(n);
        FAF_HIP_CHECK(hipMemcpy(tmp.data(), ptr, n * 2, hipMemcpyDeviceToHost), "d2h bf16");
        for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(tmp[i]);
    }
    return out;
}

void test_decode_experts(int64_t E, int64_t M, int64_t A, int64_t N_gu, int64_t K, int64_t G, Act act,
                         hipStream_t stream) {
    const int64_t I = N_gu / 2;
    std::mt19937 rng(42 + (uint32_t)(G + M * 17 + (act == Act::BF16 ? 1000 : 0)));

    const std::vector<float> wgu_f32 = make_rand_f32((size_t)(E * N_gu * K), rng, 0.3f);
    const std::vector<float> wdn_f32 = make_rand_f32((size_t)(E * K * I), rng, 0.3f);
    const Q8Weight wgu_q8 = quantize_q8(wgu_f32.data(), E * N_gu, K, G);
    const Q8Weight wdn_q8 = quantize_q8(wdn_f32.data(), E * K, I, G);
    const std::vector<float> wgu_dq = dequantize_q8(wgu_q8);
    const std::vector<float> wdn_dq = dequantize_q8(wdn_q8);

    const Q8Device d_gu_rm = Q8Device::upload(wgu_q8, "gu_rm");
    const Q8Device d_dn_rm = Q8Device::upload(wdn_q8, "dn_rm");
    const Q8Device d_gu_p16 = make_q8_panel16(d_gu_rm, stream);
    const Q8Device d_dn_p16 = make_q8_panel16(d_dn_rm, stream);

    std::vector<float> x_f32 = make_rand_f32((size_t)(M * K), rng, 0.8f);
    if (act == Act::BF16) {
        for (float &v : x_f32) v = bf16_to_f32(f32_to_bf16(v));
    }

    std::vector<int32_t> ids((size_t)(M * A));
    std::vector<float> coef((size_t)(M * A));
    for (int64_t m = 0; m < M; ++m) {
        float sum = 0.f;
        for (int64_t a = 0; a < A; ++a) {
            ids[m * A + a] = (int32_t)((m * 3 + a * 2 + 1) % E);
            coef[m * A + a] = 0.1f * (float)(a + 1);
            sum += coef[m * A + a];
        }
        for (int64_t a = 0; a < A; ++a) coef[m * A + a] /= sum;
    }

    // CPU reference
    std::vector<float> ref_gather((size_t)(M * A * N_gu), 0.f);
    std::vector<float> ref_h((size_t)(M * A * I), 0.f);
    std::vector<float> ref_y((size_t)(M * K), 0.f);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t a = 0; a < A; ++a) {
            const int32_t e = ids[m * A + a];
            for (int64_t n = 0; n < N_gu; ++n) {
                double s = 0.0;
                for (int64_t k = 0; k < K; ++k) s += (double)x_f32[m * K + k] * (double)wgu_dq[(e * N_gu + n) * K + k];
                ref_gather[(m * A + a) * N_gu + n] = (float)s;
            }
            for (int64_t j = 0; j < I; ++j) {
                float g = ref_gather[(m * A + a) * N_gu + j];
                float u = ref_gather[(m * A + a) * N_gu + I + j];
                if (act == Act::BF16) {
                    g = bf16_to_f32(f32_to_bf16(g));
                    u = bf16_to_f32(f32_to_bf16(u));
                    ref_h[(m * A + a) * I + j] = bf16_to_f32(f32_to_bf16(bf16_to_f32(f32_to_bf16(silu_f32(g))) * u));
                } else {
                    ref_h[(m * A + a) * I + j] = silu_f32(g) * u;
                }
            }
        }
        for (int64_t n = 0; n < K; ++n) {
            double acc = 0.0;
            for (int64_t a = 0; a < A; ++a) {
                const int32_t e = ids[m * A + a];
                double d = 0.0;
                for (int64_t k = 0; k < I; ++k) d += (double)ref_h[(m * A + a) * I + k] * (double)wdn_dq[(e * K + n) * I + k];
                acc += (double)coef[m * A + a] * d;
            }
            ref_y[m * K + n] = (float)acc;
        }
    }

    DeviceBuffer<uint16_t> d_x_bf16;
    DeviceBuffer<float> d_x_f32;
    const void *dx = nullptr;
    if (act == Act::BF16) {
        std::vector<uint16_t> xb(x_f32.size());
        for (size_t i = 0; i < xb.size(); ++i) xb[i] = f32_to_bf16(x_f32[i]);
        d_x_bf16 = DeviceBuffer<uint16_t>::from_host(xb, "x_bf16");
        dx = d_x_bf16.get();
    } else {
        d_x_f32 = DeviceBuffer<float>::from_host(x_f32, "x_f32");
        dx = d_x_f32.get();
    }
    DeviceBuffer<int32_t> d_ids = DeviceBuffer<int32_t>::from_host(ids, "ids");
    DeviceBuffer<float> d_coef = DeviceBuffer<float>::from_host(coef, "coef");
    DeviceBuffer<uint32_t> d_err(3, "err");
    FAF_HIP_CHECK(hipMemsetAsync(d_err.get(), 0, 12, stream), "memset err");

    const size_t es = (act == Act::BF16) ? 2 : 4;
    DeviceBuffer<uint8_t> d_gather_rm((size_t)(M * A * N_gu) * es, "g_rm");
    DeviceBuffer<uint8_t> d_gather_p16((size_t)(M * A * N_gu) * es, "g_p16");
    DeviceBuffer<uint8_t> d_h_rm((size_t)(M * A * I) * es, "h_rm");
    DeviceBuffer<uint8_t> d_h_p16((size_t)(M * A * I) * es, "h_p16");
    DeviceBuffer<uint8_t> d_y_rm((size_t)(M * K) * es, "y_rm");
    DeviceBuffer<uint8_t> d_y_p16((size_t)(M * K) * es, "y_p16");

    Q8DeviceView gu_rm_v = d_gu_rm.view();
    Q8DeviceView dn_rm_v = d_dn_rm.view();
    Q8DeviceView gu_p16_v = d_gu_p16.view();
    Q8DeviceView dn_p16_v = d_dn_p16.view();
    gu_p16_v.layout = WeightLayout::Panel16;
    dn_p16_v.layout = WeightLayout::Panel16;

    linear_q8_experts_gather(dx, gu_rm_v, E, d_ids.get(), M, A, d_gather_rm.get(), act, d_err.get(), stream);
    linear_q8_experts_gather(dx, gu_p16_v, E, d_ids.get(), M, A, d_gather_p16.get(), act, d_err.get(), stream);

    linear_q8_experts_gather_swiglu(dx, gu_rm_v, E, d_ids.get(), M, A, d_h_rm.get(), act, d_err.get(), stream);
    linear_q8_experts_gather_swiglu(dx, gu_p16_v, E, d_ids.get(), M, A, d_h_p16.get(), act, d_err.get(), stream);

    linear_q8_experts_combine(d_h_rm.get(), dn_rm_v, E, d_ids.get(), d_coef.get(), M, A, d_y_rm.get(), act, d_err.get(),
                              stream);
    linear_q8_experts_combine(d_h_p16.get(), dn_p16_v, E, d_ids.get(), d_coef.get(), M, A, d_y_p16.get(), act,
                              d_err.get(), stream);

    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync decode");
    check_expert_error(d_err.get(), "decode q8");

    const float tol_abs = (act == Act::BF16) ? 0.08f : 1e-4f;
    const float tol_rel = (act == Act::BF16) ? 0.02f : 1e-4f;
    check_close("decode_gather", download_act_as_f32(d_gather_rm.get(), (size_t)(M * A * N_gu), act), ref_gather,
                tol_abs, tol_rel);
    check_close("decode_swiglu", download_act_as_f32(d_h_rm.get(), (size_t)(M * A * I), act), ref_h, tol_abs, tol_rel);
    check_close("decode_combine", download_act_as_f32(d_y_rm.get(), (size_t)(M * K), act), ref_y, tol_abs, tol_rel);

    if (act == Act::BF16) {
        std::vector<uint16_t> a((size_t)(M * A * I)), b((size_t)(M * A * I));
        FAF_HIP_CHECK(hipMemcpy(a.data(), d_h_rm.get(), a.size() * 2, hipMemcpyDeviceToHost), "d2h h_rm");
        FAF_HIP_CHECK(hipMemcpy(b.data(), d_h_p16.get(), b.size() * 2, hipMemcpyDeviceToHost), "d2h h_p16");
        check_bit_exact("decode_swiglu_p16", a, b);

        std::vector<uint16_t> ya((size_t)(M * K)), yb((size_t)(M * K));
        FAF_HIP_CHECK(hipMemcpy(ya.data(), d_y_rm.get(), ya.size() * 2, hipMemcpyDeviceToHost), "d2h y_rm");
        FAF_HIP_CHECK(hipMemcpy(yb.data(), d_y_p16.get(), yb.size() * 2, hipMemcpyDeviceToHost), "d2h y_p16");
        check_bit_exact("decode_combine_p16", ya, yb);
    }

    // Invalid expert id check
    std::vector<int32_t> bad_ids = ids;
    bad_ids[1] = (int32_t)E;
    DeviceBuffer<int32_t> d_bad_ids = DeviceBuffer<int32_t>::from_host(bad_ids, "bad_ids");
    FAF_HIP_CHECK(hipMemsetAsync(d_err.get(), 0, 12, stream), "memset err2");
    linear_q8_experts_combine(d_h_rm.get(), dn_rm_v, E, d_bad_ids.get(), d_coef.get(), M, A, d_y_rm.get(), act,
                              d_err.get(), stream);
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync err2");
    uint32_t host_err[3]{};
    FAF_HIP_CHECK(hipMemcpy(host_err, d_err.get(), 12, hipMemcpyDeviceToHost), "d2h err2");
    FAF_CHECK(host_err[0] == 1 && (int32_t)host_err[1] == E && host_err[2] == 1,
                "decode bad id err mismatch");
    std::vector<float> y_bad = download_act_as_f32(d_y_rm.get(), (size_t)(M * K), act);
    FAF_CHECK(std::isnan(y_bad[0]), "decode bad id did not write NaN");
}

void test_grouped_experts(int64_t E, int64_t M, int64_t A, int64_t N_gu, int64_t K, int64_t G, hipStream_t stream) {
    const int64_t I = N_gu / 2;
    std::mt19937 rng(1337 + (uint32_t)(M + G));

    const std::vector<float> wgu_f32 = make_rand_f32((size_t)(E * N_gu * K), rng, 0.25f);
    const std::vector<float> wdn_f32 = make_rand_f32((size_t)(E * K * I), rng, 0.25f);
    const Q8Weight wgu_q8 = quantize_q8(wgu_f32.data(), E * N_gu, K, G);
    const Q8Weight wdn_q8 = quantize_q8(wdn_f32.data(), E * K, I, G);
    const std::vector<float> wgu_dq = dequantize_q8(wgu_q8);
    const std::vector<float> wdn_dq = dequantize_q8(wdn_q8);

    const Q8Device d_gu_rm = Q8Device::upload(wgu_q8, "gg_gu_rm");
    const Q8Device d_dn_rm = Q8Device::upload(wdn_q8, "gg_dn_rm");
    const Q8Device d_gu_p16 = make_q8_panel16(d_gu_rm, stream);
    const Q8Device d_dn_p16 = make_q8_panel16(d_dn_rm, stream);

    Q8DeviceView gu_rm = d_gu_rm.view(), dn_rm = d_dn_rm.view();
    Q8DeviceView gu_p16 = d_gu_p16.view(), dn_p16 = d_dn_p16.view();
    gu_p16.layout = WeightLayout::Panel16;
    dn_p16.layout = WeightLayout::Panel16;

    std::vector<float> x_f32 = make_rand_f32((size_t)(M * K), rng, 0.6f);
    std::vector<uint16_t> x_bf16(x_f32.size());
    for (size_t i = 0; i < x_f32.size(); ++i) {
        x_bf16[i] = f32_to_bf16(x_f32[i]);
        x_f32[i] = bf16_to_f32(x_bf16[i]);
    }

    std::vector<float> sh_f32 = make_rand_f32((size_t)(M * K), rng, 0.4f);
    std::vector<uint16_t> sh_bf16(sh_f32.size());
    for (size_t i = 0; i < sh_f32.size(); ++i) {
        sh_bf16[i] = f32_to_bf16(sh_f32[i]);
        sh_f32[i] = bf16_to_f32(sh_bf16[i]);
    }
    std::vector<float> gate_logits = make_rand_f32((size_t)M, rng, 1.5f);

    std::vector<int32_t> ids((size_t)(M * A));
    std::vector<float> coef((size_t)(M * A));
    for (int64_t m = 0; m < M; ++m) {
        float sum = 0.f;
        for (int64_t a = 0; a < A; ++a) {
            // skewed + uniform mix so experts exceed 64 and 128 slots in tiles
            ids[m * A + a] = (a == 0) ? 0 : (int32_t)((m * 7 + a * 5) % E);
            coef[m * A + a] = 0.1f * (float)(a + 1);
            sum += coef[m * A + a];
        }
        for (int64_t a = 0; a < A; ++a) coef[m * A + a] /= sum;
    }

    std::vector<float> ref_y((size_t)(M * K), 0.f);
    std::vector<float> ref_y_shared((size_t)(M * K), 0.f);
    for (int64_t m = 0; m < M; ++m) {
        std::vector<float> h_m((size_t)(A * I), 0.f);
        for (int64_t a = 0; a < A; ++a) {
            const int32_t e = ids[m * A + a];
            for (int64_t j = 0; j < I; ++j) {
                double sg = 0.0, su = 0.0;
                for (int64_t k = 0; k < K; ++k) {
                    sg += (double)x_f32[m * K + k] * (double)wgu_dq[(e * N_gu + j) * K + k];
                    su += (double)x_f32[m * K + k] * (double)wgu_dq[(e * N_gu + I + j) * K + k];
                }
                h_m[a * I + j] = silu_f32((float)sg) * (float)su;
            }
        }
        const float g_sh = 1.0f / (1.0f + std::exp(-gate_logits[m]));
        for (int64_t n = 0; n < K; ++n) {
            double acc = 0.0;
            for (int64_t a = 0; a < A; ++a) {
                const int32_t e = ids[m * A + a];
                double d = 0.0;
                for (int64_t k = 0; k < I; ++k) d += (double)h_m[a * I + k] * (double)wdn_dq[(e * K + n) * I + k];
                acc += (double)coef[m * A + a] * d;
            }
            ref_y[m * K + n] = (float)acc;
            ref_y_shared[m * K + n] = bf16_to_f32(f32_to_bf16((float)acc)) + g_sh * sh_f32[m * K + n];
        }
    }

    const size_t ws_bytes = moe_route_workspace_bytes(M, A, E);
    DeviceBuffer<uint8_t> d_ws(ws_bytes, "moe_ws");
    DeviceBuffer<uint16_t> d_x = DeviceBuffer<uint16_t>::from_host(x_bf16, "gx");
    DeviceBuffer<uint16_t> d_sh = DeviceBuffer<uint16_t>::from_host(sh_bf16, "gsh");
    DeviceBuffer<float> d_glog = DeviceBuffer<float>::from_host(gate_logits, "glog");
    DeviceBuffer<int32_t> d_ids = DeviceBuffer<int32_t>::from_host(ids, "gids");
    DeviceBuffer<float> d_coef = DeviceBuffer<float>::from_host(coef, "gcoef");
    DeviceBuffer<uint32_t> d_err(3, "gerr");
    DeviceBuffer<uint32_t> d_rerr(3, "grerr");
    DeviceBuffer<uint16_t> d_gu((size_t)(M * A * N_gu), "ggu");
    DeviceBuffer<uint16_t> d_h((size_t)(M * A * I), "gh");
    DeviceBuffer<uint16_t> d_h2((size_t)(M * A * I), "gh2");
    DeviceBuffer<float> d_partial((size_t)(M * A * K), "gpartial");
    DeviceBuffer<uint16_t> d_y((size_t)(M * K), "gy");
    DeviceBuffer<uint16_t> d_y2((size_t)(M * K), "gy2");

    FAF_HIP_CHECK(hipMemsetAsync(d_err.get(), 0, 12, stream), "memset gerr");
    FAF_HIP_CHECK(hipMemsetAsync(d_rerr.get(), 0, 12, stream), "memset grerr");
    moe_group_routes(d_ids.get(), M, A, E, d_ws.get(), ws_bytes, d_err.get(), stream);

    // 1. Test non-fused paths (F32, WmmaBf16) + SwiGLU manually
    for (MoeMath math : {MoeMath::F32, MoeMath::WmmaBf16}) {
        const Q8DeviceView &gu = (math == MoeMath::F32) ? gu_p16 : gu_rm;
        const Q8DeviceView &dn = (math == MoeMath::F32) ? dn_p16 : dn_rm;
        linear_q8_experts_gather_grouped(d_x.get(), gu, E, d_ws.get(), ws_bytes, M, A, d_gu.get(), Act::BF16, math,
                                         stream);
        swiglu(d_gu.get(), d_h.get(), M * A, I, Act::BF16, stream);
        linear_q8_experts_combine_grouped(d_h.get(), dn, E, d_ids.get(), d_coef.get(), d_ws.get(), ws_bytes,
                                          d_partial.get(), M, A, d_y.get(), Act::BF16, math, stream);
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync nonfused");
        check_close(math == MoeMath::F32 ? "grouped_f32" : "grouped_wmma_bf16",
                    download_act_as_f32(d_y.get(), (size_t)(M * K), Act::BF16), ref_y, 0.12f, 0.03f);
    }

    // 2. Test F16 fused SwiGLU + h_f16 paths (Narrow, Wide256) + Panel16 parity + MoeSharedAdd
    for (MoeMath math : {MoeMath::WmmaF16Narrow, MoeMath::WmmaF16Wide256}) {
        for (bool h_f16 : {false, true}) {
            linear_q8_experts_gather_grouped_swiglu(d_x.get(), gu_rm, E, d_ws.get(), ws_bytes, M, A, d_h.get(),
                                                    Act::BF16, math, stream, h_f16);
            linear_q8_experts_combine_grouped(d_h.get(), dn_rm, E, d_ids.get(), d_coef.get(), d_ws.get(), ws_bytes,
                                              d_partial.get(), M, A, d_y.get(), Act::BF16, math, stream, nullptr, h_f16);
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync wmma f16");
            check_close("grouped_wmma_f16", download_act_as_f32(d_y.get(), (size_t)(M * K), Act::BF16), ref_y, 0.12f,
                        0.03f);
        }
    }

    // Panel16 bit-exact parity vs RowMajor on Narrow and Wide256 + MoeSharedAdd
    const MoeSharedAdd shared{d_sh.get(), d_glog.get(), 1, (uint32_t)E, d_rerr.get()};
    for (MoeMath math : {MoeMath::WmmaF16Narrow, MoeMath::WmmaF16Wide256}) {
        linear_q8_experts_gather_grouped_swiglu(d_x.get(), gu_rm, E, d_ws.get(), ws_bytes, M, A, d_h.get(), Act::BF16,
                                                math, stream, true);
        linear_q8_experts_combine_grouped(d_h.get(), dn_rm, E, d_ids.get(), d_coef.get(), d_ws.get(), ws_bytes,
                                          d_partial.get(), M, A, d_y.get(), Act::BF16, math, stream, &shared, true);

        linear_q8_experts_gather_grouped_swiglu(d_x.get(), gu_p16, E, d_ws.get(), ws_bytes, M, A, d_h2.get(), Act::BF16,
                                                math, stream, true);
        linear_q8_experts_combine_grouped(d_h2.get(), dn_p16, E, d_ids.get(), d_coef.get(), d_ws.get(), ws_bytes,
                                          d_partial.get(), M, A, d_y2.get(), Act::BF16, math, stream, &shared, true);

        FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync p16 parity");
        std::vector<uint16_t> ha((size_t)(M * A * I)), hb((size_t)(M * A * I));
        std::vector<uint16_t> ya((size_t)(M * K)), yb((size_t)(M * K));
        FAF_HIP_CHECK(hipMemcpy(ha.data(), d_h.get(), ha.size() * 2, hipMemcpyDeviceToHost), "d2h ha");
        FAF_HIP_CHECK(hipMemcpy(hb.data(), d_h2.get(), hb.size() * 2, hipMemcpyDeviceToHost), "d2h hb");
        FAF_HIP_CHECK(hipMemcpy(ya.data(), d_y.get(), ya.size() * 2, hipMemcpyDeviceToHost), "d2h ya");
        FAF_HIP_CHECK(hipMemcpy(yb.data(), d_y2.get(), yb.size() * 2, hipMemcpyDeviceToHost), "d2h yb");
        check_bit_exact("grouped_h_p16", ha, hb);
        check_bit_exact("grouped_y_p16", ya, yb);
        check_close("grouped_shared", download_act_as_f32(d_y2.get(), (size_t)(M * K), Act::BF16), ref_y_shared, 0.12f,
                    0.03f);
    }

    check_expert_error(d_err.get(), "grouped q8");
    check_expert_error(d_rerr.get(), "grouped q8 shared");
}

void test_qweight_q8_experts_and_inject(hipStream_t stream) {
    // Real Qwen4-35B-A3B geometry slice: d=2048, inter=512 (N_gu=1024), E=16, A=8, M=8, plus combine_reduce_inject_inv.
    constexpr int64_t E = 16, M = 8, A = 8, K = 2048, I = 512, N_gu = 2 * I, G = 64, H = 4;
    std::mt19937 rng(777);
    const Q8Weight gu_q8 = quantize_q8(make_rand_f32((size_t)(E * N_gu * K), rng, 0.2f).data(), E * N_gu, K, G);
    const Q8Weight dn_q8 = quantize_q8(make_rand_f32((size_t)(E * K * I), rng, 0.2f).data(), E * K, I, G);
    Q8Device d_gu = Q8Device::upload(gu_q8, "qw_gu");
    Q8Device d_dn = Q8Device::upload(dn_q8, "qw_dn");

    QWeightView gu_v = qweight(d_gu.view());
    QWeightView dn_v = qweight(d_dn.view());
    std::vector<QWeightView *> plist = {&gu_v, &dn_v};
    repack_to_panel16(plist, "test_q8_experts");
    FAF_CHECK(gu_v.q8.layout == WeightLayout::Panel16 && dn_v.q8.layout == WeightLayout::Panel16,
                "repack_to_panel16 did not convert Q8 expert views");

    std::vector<uint16_t> x_u((size_t)(M * K));
    std::vector<uint16_t> sh_y((size_t)(M * K));
    std::vector<uint16_t> x_streams((size_t)(M * H * K));
    for (size_t i = 0; i < x_u.size(); ++i) x_u[i] = f32_to_bf16(0.05f * (float)((int)(i % 13) - 6));
    for (size_t i = 0; i < sh_y.size(); ++i) sh_y[i] = f32_to_bf16(0.03f * (float)((int)(i % 11) - 5));
    for (size_t i = 0; i < x_streams.size(); ++i) x_streams[i] = f32_to_bf16(0.1f * (float)((int)(i % 9) - 4));

    std::vector<int32_t> ids((size_t)(M * A));
    std::vector<float> coef((size_t)(M * A), 1.0f / (float)A);
    for (int64_t m = 0; m < M; ++m)
        for (int64_t a = 0; a < A; ++a) ids[m * A + a] = (int32_t)((m + a) % E);

    DeviceBuffer<uint16_t> d_x = DeviceBuffer<uint16_t>::from_host(x_u, "qwx");
    DeviceBuffer<uint16_t> d_sh = DeviceBuffer<uint16_t>::from_host(sh_y, "qwsh");
    DeviceBuffer<uint16_t> d_xs = DeviceBuffer<uint16_t>::from_host(x_streams, "qwxs");
    DeviceBuffer<float> d_glog = DeviceBuffer<float>::from_host(std::vector<float>(M, 0.25f), "qwglog");
    DeviceBuffer<float> d_win = DeviceBuffer<float>::from_host(std::vector<float>(M * H, 0.5f), "qwwin");
    DeviceBuffer<float> d_inv((size_t)(M * H), "qwinv");
    DeviceBuffer<int32_t> d_ids = DeviceBuffer<int32_t>::from_host(ids, "qwids");
    DeviceBuffer<float> d_coef = DeviceBuffer<float>::from_host(coef, "qwcoef");
    DeviceBuffer<uint32_t> d_err(3, "qwerr");
    DeviceBuffer<uint32_t> d_rerr(3, "qwrerr");
    FAF_HIP_CHECK(hipMemsetAsync(d_err.get(), 0, 12, stream), "memset qwerr");
    FAF_HIP_CHECK(hipMemsetAsync(d_rerr.get(), 0, 12, stream), "memset qwrerr");

    const size_t ws_bytes = moe_route_workspace_bytes(M, A, E);
    DeviceBuffer<uint8_t> d_ws(ws_bytes, "qwws");
    DeviceBuffer<uint16_t> d_h((size_t)(M * A * I), "qwh");
    DeviceBuffer<float> d_partial((size_t)(M * A * K), "qwpartial");
    DeviceBuffer<uint16_t> d_y((size_t)(M * K), "qwy");

    // Decode QWeightView dispatch
    linear_qw_experts_gather_swiglu(d_x.get(), gu_v, E, d_ids.get(), M, A, d_h.get(), Act::BF16, d_err.get(), stream);
    linear_qw_experts_combine(d_h.get(), dn_v, E, d_ids.get(), d_coef.get(), M, A, d_y.get(), Act::BF16, d_err.get(),
                              stream);

    // Grouped WmmaF16 + h_f16 (K=2048 multi-window accuracy check vs decode)
    moe_group_routes(d_ids.get(), M, A, E, d_ws.get(), ws_bytes, d_err.get(), stream);
    linear_qw_experts_gather_grouped_swiglu(d_x.get(), gu_v, E, d_ws.get(), ws_bytes, M, A, d_h.get(), Act::BF16,
                                            MoeMath::WmmaF16, stream, true);
    DeviceBuffer<uint16_t> d_yg((size_t)(M * K), "qwyg");
    linear_qw_experts_combine_grouped(d_h.get(), dn_v, E, d_ids.get(), d_coef.get(), d_ws.get(), ws_bytes,
                                      d_partial.get(), M, A, d_yg.get(), Act::BF16, MoeMath::WmmaF16, stream, nullptr,
                                      true);
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync decode vs grouped");
    check_close("qweight_2048_decode_vs_grouped", download_act_as_f32(d_yg.get(), (size_t)(M * K), Act::BF16),
                download_act_as_f32(d_y.get(), (size_t)(M * K), Act::BF16), 0.08f, 0.02f);

    // Grouped WmmaF16 + h_f16 + combine_reduce_inject_inv (d=2048) via QWeightView dispatch
    const MoeSharedAdd shared_inject{d_sh.get(), d_glog.get(), 1, (uint32_t)E, d_rerr.get(),
                                     d_xs.get(), d_win.get(),  1e-6f, d_inv.get(), H};
    linear_qw_experts_combine_grouped(d_h.get(), dn_v, E, d_ids.get(), d_coef.get(), d_ws.get(), ws_bytes,
                                      d_partial.get(), M, A, d_y.get(), Act::BF16, MoeMath::WmmaF16, stream,
                                      &shared_inject, true);
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync qweight inject");
    check_expert_error(d_err.get(), "qweight experts");
    check_expert_error(d_rerr.get(), "qweight experts inject");

    std::vector<float> inv_h = d_inv.to_host();
    std::vector<uint16_t> xs_h = d_xs.to_host();
    std::vector<uint16_t> y_h = d_y.to_host();
    for (size_t idx = 0; idx < inv_h.size(); ++idx) {
        const float v = inv_h[idx];
        FAF_CHECK(std::isfinite(v) && v > 0.f, "invalid inv[", idx, "]=", v, " xs0=", bf16_to_f32(xs_h[0]),
                    " y0=", bf16_to_f32(y_h[0]), " can_inject check");
    }
}

void test_q8_dedup_and_p16_combine_0ulp(int64_t G, hipStream_t stream) {
    constexpr int64_t E = 16, A = 8, K = 512, N_gu = 1024, I = 512, N_dn = 512, M_max = 21;
    std::mt19937 rng(2026 + (uint32_t)G);
    const Q8Weight wgu_q8 = quantize_q8(make_rand_f32((size_t)(E * N_gu * K), rng, 0.25f).data(), E * N_gu, K, G);
    const Q8Weight wdn_q8 = quantize_q8(make_rand_f32((size_t)(E * N_dn * I), rng, 0.25f).data(), E * N_dn, I, G);
    const Q8Device d_gu_rm = Q8Device::upload(wgu_q8, "d_gu_rm");
    const Q8Device d_dn_rm = Q8Device::upload(wdn_q8, "d_dn_rm");
    const Q8Device d_gu_p16 = make_q8_panel16(d_gu_rm, stream);
    const Q8Device d_dn_p16 = make_q8_panel16(d_dn_rm, stream);

    Q8DeviceView gu_rm = d_gu_rm.view(), gu_p16 = d_gu_p16.view(), dn_p16 = d_dn_p16.view();
    gu_p16.layout = WeightLayout::Panel16;
    dn_p16.layout = WeightLayout::Panel16;

    std::vector<uint16_t> x_h((size_t)(M_max * K)), h_in((size_t)(M_max * A * I));
    for (auto &v : x_h) v = f32_to_bf16(make_rand_f32(1, rng, 0.6f)[0]);
    for (auto &v : h_in) v = f32_to_bf16(make_rand_f32(1, rng, 0.6f)[0]);

    std::vector<int32_t> ids((size_t)(M_max * A));
    std::vector<float> coef((size_t)(M_max * A));
    for (int64_t m = 0; m < M_max; ++m) {
        float sum = 0.f;
        for (int64_t a = 0; a < A; ++a) {
            // Deliberately create heavy expert reuse across tokens.
            ids[m * A + a] = (int32_t)((m + a * 3) % E);
            coef[m * A + a] = 0.05f * (float)(a + 1);
            sum += coef[m * A + a];
        }
        for (int64_t a = 0; a < A; ++a) coef[m * A + a] /= sum;
    }

    auto d_x = DeviceBuffer<uint16_t>::from_host(x_h, "dedup_x");
    auto d_hin = DeviceBuffer<uint16_t>::from_host(h_in, "dedup_hin");
    auto d_ids = DeviceBuffer<int32_t>::from_host(ids, "dedup_ids");
    auto d_coef = DeviceBuffer<float>::from_host(coef, "dedup_coef");
    auto d_err = DeviceBuffer<uint32_t>(3, "dedup_err");
    FAF_HIP_CHECK(hipMemsetAsync(d_err.get(), 0, 12, stream), "err0");
    const size_t ws_bytes = moe_dedup_small_bytes(M_max, A);
    auto d_ws = DeviceBuffer<uint8_t>(ws_bytes, "dedup_ws");
    auto d_part = DeviceBuffer<float>((size_t)(M_max * A * N_dn), "dedup_part");
    auto d_h_ref = DeviceBuffer<uint16_t>((size_t)(M_max * A * I), "dedup_h_ref");
    auto d_h_ded = DeviceBuffer<uint16_t>((size_t)(M_max * A * I), "dedup_h_ded");
    auto d_y_row0 = DeviceBuffer<uint16_t>((size_t)(M_max * N_dn), "dedup_y_row0");
    auto d_y_batch = DeviceBuffer<uint16_t>((size_t)(M_max * N_dn), "dedup_y_batch");

    // 1. gather_swiglu_dedup == gather_swiglu (0-ULP) for RowMajor & Panel16, M in {2, 4, 8, 16}
    for (int64_t M : {int64_t(2), int64_t(4), int64_t(8), int64_t(16)}) {
        moe_dedup_small(d_ids.get(), M, A, E, d_ws.get(), ws_bytes, d_err.get(), stream);
        for (int p16 = 0; p16 < 2; ++p16) {
            const Q8DeviceView &gv = p16 ? gu_p16 : gu_rm;
            linear_q8_experts_gather_swiglu(d_x.get(), gv, E, d_ids.get(), M, A, d_h_ref.get(), Act::BF16,
                                            d_err.get(), stream);
            linear_q8_experts_gather_swiglu_dedup(d_x.get(), gv, E, d_ws.get(), ws_bytes, M, A, d_h_ded.get(),
                                                  Act::BF16, d_err.get(), stream);
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync gather dedup");
            std::vector<uint16_t> a((size_t)(M * A * I)), b((size_t)(M * A * I));
            FAF_HIP_CHECK(hipMemcpy(a.data(), d_h_ref.get(), a.size() * 2, hipMemcpyDeviceToHost), "d2h a");
            FAF_HIP_CHECK(hipMemcpy(b.data(), d_h_ded.get(), b.size() * 2, hipMemcpyDeviceToHost), "d2h b");
            check_bit_exact("q8_gather_swiglu_dedup", a, b);
        }
    }

    // 2. q8_p16_combine_dedup_k512: T=1 row-by-row MUST be 0-ULP identical to batched T in {2,4,8,16,17,21}!
    for (int64_t m = 0; m < M_max; ++m) {
        moe_dedup_small(d_ids.get() + m * A, 1, A, E, d_ws.get(), ws_bytes, d_err.get(), stream);
        const bool ok = try_q8_p16_combine_dedup_k512(d_hin.get() + m * A * I, dn_p16, E, d_coef.get() + m * A,
                                                      d_ws.get(), ws_bytes, d_part.get(), 1, A,
                                                      d_y_row0.get() + m * N_dn, Act::BF16, stream);
        FAF_CHECK(ok, "try_q8_p16_combine_dedup_k512 returned false at M=1 G=", G);
    }
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync q8 combine T=1");
    std::vector<uint16_t> y_ref = d_y_row0.to_host();
    for (int64_t M : {int64_t(2), int64_t(4), int64_t(8), int64_t(16), int64_t(17), int64_t(21)}) {
        moe_dedup_small(d_ids.get(), M, A, E, d_ws.get(), ws_bytes, d_err.get(), stream);
        const bool ok = try_q8_p16_combine_dedup_k512(d_hin.get(), dn_p16, E, d_coef.get(), d_ws.get(), ws_bytes,
                                                      d_part.get(), M, A, d_y_batch.get(), Act::BF16, stream);
        FAF_CHECK(ok, "try_q8_p16_combine_dedup_k512 returned false at M=", M, " G=", G);
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync q8 combine M");
        std::vector<uint16_t> got((size_t)(M * N_dn));
        FAF_HIP_CHECK(hipMemcpy(got.data(), d_y_batch.get(), got.size() * 2, hipMemcpyDeviceToHost), "d2h got");
        std::vector<uint16_t> want(y_ref.begin(), y_ref.begin() + M * N_dn);
        check_bit_exact("q8_p16_combine_dedup_k512_T1_vs_M", want, got);
    }
}

void test_q5_p16_combine_0ulp(hipStream_t stream) {
    constexpr int64_t E = 16, A = 8, I = 512, N_dn = 512, G = 64, M_max = 21;
    std::mt19937 rng(9001);
    const Q5Weight wdn_q5 = quantize_q5(make_rand_f32((size_t)(E * N_dn * I), rng, 0.25f).data(), E * N_dn, I, G);
    const Q5Device d_rm = Q5Device::upload(wdn_q5, "q5_dn_rm");
    Q5Device d_p16;
    d_p16.q = DeviceBuffer<uint8_t>(d_rm.q.size(), "q5_p16_q");
    d_p16.scale = DeviceBuffer<uint16_t>(d_rm.scale.size(), "q5_p16_s");
    d_p16.minv = DeviceBuffer<uint16_t>(d_rm.minv.size(), "q5_p16_m");
    d_p16.N = d_rm.N; d_p16.K = d_rm.K; d_p16.G = d_rm.G;
    repack_q5_to_panel16(d_rm.q.get(), d_rm.scale.get(), d_rm.minv.get(), d_p16.q.get(), d_p16.scale.get(),
                         d_p16.minv.get(), d_rm.N, d_rm.K, d_rm.G, stream);
    Q5DeviceView dn_p16 = d_p16.view();
    dn_p16.layout = Q5Layout::Panel16;

    std::vector<uint16_t> h_in((size_t)(M_max * A * I));
    for (auto &v : h_in) v = f32_to_bf16(make_rand_f32(1, rng, 0.6f)[0]);
    std::vector<int32_t> ids((size_t)(M_max * A));
    std::vector<float> coef((size_t)(M_max * A));
    for (int64_t m = 0; m < M_max; ++m) {
        float sum = 0.f;
        for (int64_t a = 0; a < A; ++a) {
            ids[m * A + a] = (int32_t)((m * 2 + a * 5) % E);
            coef[m * A + a] = 0.05f * (float)(a + 1);
            sum += coef[m * A + a];
        }
        for (int64_t a = 0; a < A; ++a) coef[m * A + a] /= sum;
    }
    auto d_hin = DeviceBuffer<uint16_t>::from_host(h_in, "q5_hin");
    auto d_ids = DeviceBuffer<int32_t>::from_host(ids, "q5_ids");
    auto d_coef = DeviceBuffer<float>::from_host(coef, "q5_coef");
    auto d_err = DeviceBuffer<uint32_t>(3, "q5_err");
    FAF_HIP_CHECK(hipMemsetAsync(d_err.get(), 0, 12, stream), "q5_err0");
    const size_t ws_bytes = moe_dedup_small_bytes(M_max, A);
    auto d_ws = DeviceBuffer<uint8_t>(ws_bytes, "q5_ws");
    auto d_part = DeviceBuffer<float>((size_t)(M_max * A * N_dn), "q5_part");
    auto d_y_row0 = DeviceBuffer<uint16_t>((size_t)(M_max * N_dn), "q5_y_row0");
    auto d_y_batch = DeviceBuffer<uint16_t>((size_t)(M_max * N_dn), "q5_y_batch");

    for (int64_t m = 0; m < M_max; ++m) {
        moe_dedup_small(d_ids.get() + m * A, 1, A, E, d_ws.get(), ws_bytes, d_err.get(), stream);
        FAF_CHECK(try_q5_p16_combine_dedup_k512(d_hin.get() + m * A * I, dn_p16, E, d_coef.get() + m * A,
                                                d_ws.get(), ws_bytes, d_part.get(), 1, A,
                                                d_y_row0.get() + m * N_dn, Act::BF16, stream),
                  "try_q5_p16_combine_dedup_k512 false at M=1");
    }
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync q5 combine T=1");
    std::vector<uint16_t> y_ref = d_y_row0.to_host();
    for (int64_t M : {int64_t(2), int64_t(4), int64_t(8), int64_t(16), int64_t(17), int64_t(21)}) {
        moe_dedup_small(d_ids.get(), M, A, E, d_ws.get(), ws_bytes, d_err.get(), stream);
        FAF_CHECK(try_q5_p16_combine_dedup_k512(d_hin.get(), dn_p16, E, d_coef.get(), d_ws.get(), ws_bytes,
                                                d_part.get(), M, A, d_y_batch.get(), Act::BF16, stream),
                  "try_q5_p16_combine_dedup_k512 false at M=", M);
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync q5 combine M");
        std::vector<uint16_t> got((size_t)(M * N_dn));
        FAF_HIP_CHECK(hipMemcpy(got.data(), d_y_batch.get(), got.size() * 2, hipMemcpyDeviceToHost), "d2h q5");
        std::vector<uint16_t> want(y_ref.begin(), y_ref.begin() + M * N_dn);
        check_bit_exact("q5_p16_combine_dedup_k512_T1_vs_M", want, got);
    }
}

}  // namespace

int main() {
    hipStream_t stream = nullptr;
    FAF_HIP_CHECK(hipStreamCreate(&stream), "hipStreamCreate");

    std::cout << "Testing decode Q8 experts (BF16/F32, RowMajor/Panel16, G=32/64/128)... " << std::flush;
    test_decode_experts(8, 1, 4, 256, 256, 64, Act::BF16, stream);
    test_decode_experts(8, 5, 4, 256, 256, 32, Act::BF16, stream);
    test_decode_experts(8, 2, 4, 256, 256, 128, Act::BF16, stream);
    test_decode_experts(8, 2, 4, 256, 256, 64, Act::F32, stream);
    std::cout << "PASS\n";

    std::cout << "Testing Q8 small_dedup + 0-ULP T=1..21 p16_combine_dedup (G=32,64) and Q5 (G=64)... "
              << std::flush;
    test_q8_dedup_and_p16_combine_0ulp(32, stream);
    test_q8_dedup_and_p16_combine_0ulp(64, stream);
    test_q5_p16_combine_0ulp(stream);
    std::cout << "PASS\n";

    std::cout << "Testing grouped Q8 experts (F32/WmmaBf16/WmmaF16 Narrow/Wide/Wide256, Panel16, MoeSharedAdd)... "
              << std::flush;
    test_grouped_experts(8, 48, 4, 512, 256, 64, stream);
    test_grouped_experts(8, 160, 4, 256, 256, 32, stream);
    test_grouped_experts(8, 32, 4, 256, 256, 128, stream);
    std::cout << "PASS\n";

    std::cout << "Testing QWeightView + Panel16 + combine_reduce_inject_inv (d=2048, I=512, E=16, A=8)... "
              << std::flush;
    test_qweight_q8_experts_and_inject(stream);
    std::cout << "PASS\n";

    FAF_HIP_CHECK(hipStreamDestroy(stream), "hipStreamDestroy");
    std::cout << "All Q8 expert kernel tests passed.\n";
    return 0;
}
