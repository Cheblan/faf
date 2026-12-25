// Decides which Mistral 5 Nano prefill ideas are worth building, at the served shapes (T = 8192) and without model
// weights. Every reference is the production kernel through its production launcher.
//
//   A1  routed-expert W1 then W2, with the hidden tensor h in a small ring instead of 681 MB: does h stay in MALL?
//   A2  the GDP front + scan strips on one stream beside the W1/W2 pair on another, against both in sequence
//   A5  the GDP scan with 20 heads (one per WGP) against 24, and 24 as 20 + 4
//   A4  gdp_front alone, all strips of one layer
//   A6  fused residual write+read and decay_beta in 8 token strips against one pass
//
// A1 needs an h address the production kernels do not have: prefill_ideas_ring.hip compiles the production
// bodies with a shifted h pointer. Its ring-free form must match the production bytes (checked) and speed (printed;
// A1 gives no verdict when it is off by more than 2%).
//
// Each timed launch follows an untimed run of the same case, so caches and clocks are in that case's steady state.
// The cases of a group are interleaved. Times are GPU event times; two streams are joined with hipStreamWaitEvent.
//
// Run: bench_prefill_ideas [--repeats 20] [--smoke]
//   --smoke: tiny shapes, only to see that everything launches and the ring variant is correct. No verdicts.

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "kernels/gdp.hpp"
#include "kernels/linear_wmma.hpp"
#include "kernels/moe_grouped.hpp"
#include "kernels/moe_mxfp4.hpp"
#include "kernels/wide_residual.hpp"
#include "runtime/device_buffer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using faf::DeviceBuffer;
using faf::Mxfp4DeviceView;
using namespace faf::kernels;

namespace faf::bench {  // prefill_ideas_ring.hip
void ring_w1(const uint16_t *x, const Mxfp4DeviceView &w1, int64_t E, const int32_t *ws, int64_t M, int64_t A,
             uint16_t *h, float clamp_scale, int64_t h_ld, int ring_tiles, hipStream_t stream);
void ring_w2(const uint16_t *h, const Mxfp4DeviceView &w2, int64_t E, const int32_t *ids, const float *coef,
             const int32_t *ws, uint16_t *partial, int64_t M, int64_t A, uint16_t *y, const float *norm_w, float eps,
             int64_t h_ld, int ring_tiles, hipStream_t stream);
}  // namespace faf::bench

namespace {

struct Dims {
    int64_t T, experts, latent, hidden, d, heads, wgps;  // wgps: heads of the "one per WGP" scan
};
constexpr Dims kFull{8192, 512, 768, 4096, 3072, 24, 20};
constexpr Dims kSmoke{512, 32, 128, 256, 1024, 6, 5};
constexpr int64_t kTopK = 10, kNumRes = 3, kDk = 128, kDv = 64, kNh = 3, kTile = 128;
constexpr float kClamp = 16.0f, kEps = 1e-5f, kMaxForget = 0.1f;

// No measured per-chunk expert load is published. Popularity exp(N(0, kSkew)) and 10 distinct experts per token.
constexpr double kSkew = 0.7;

struct Stat {
    double q1, med, q3;
};
Stat stat(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    auto at = [&](double p) {
        const double i = p * (double)(v.size() - 1);
        const size_t lo = (size_t)i, hi = std::min(lo + 1, v.size() - 1);
        return v[lo] + (i - (double)lo) * (v[hi] - v[lo]);
    };
    return {at(0.25), at(0.5), at(0.75)};
}

template <typename F>
std::vector<double> zip(const std::vector<double> &a, const std::vector<double> &b, F f) {
    std::vector<double> r(a.size());
    for (size_t i = 0; i < a.size(); ++i) r[i] = f(a[i], b[i]);
    return r;
}

class Bench {
public:
    explicit Bench(int repeats) : repeats_(repeats) {
        FAF_HIP_CHECK(hipStreamCreateWithFlags(&a, hipStreamNonBlocking), "stream a");
        FAF_HIP_CHECK(hipStreamCreateWithFlags(&b, hipStreamNonBlocking), "stream b");
        for (hipEvent_t *e : {&start_, &stop_, &join_}) FAF_HIP_CHECK(hipEventCreate(e), "event");
    }
    ~Bench() {
        for (hipEvent_t e : {start_, stop_, join_}) (void)hipEventDestroy(e);
        (void)hipStreamDestroy(a);
        (void)hipStreamDestroy(b);
    }
    void sync() {
        FAF_HIP_CHECK(hipStreamSynchronize(b), "sync b");
        FAF_HIP_CHECK(hipStreamSynchronize(a), "sync a");
    }
    // Stream a waits for everything submitted to b.
    void join() {
        FAF_HIP_CHECK(hipEventRecord(join_, b), "join record");
        FAF_HIP_CHECK(hipStreamWaitEvent(a, join_, 0), "join wait");
    }

    struct Case {
        std::string name;
        std::function<void()> run;
    };
    // Interleaved ms per case and repeat; prints one line per case, ratios against case 0.
    std::vector<std::vector<double>> group(const char *title, const std::vector<Case> &cases) {
        std::vector<std::vector<double>> ms(cases.size());
        for (const Case &c : cases) c.run();
        sync();
        for (int r = 0; r < repeats_; ++r) {
            for (size_t i = 0; i < cases.size(); ++i) {
                const size_t k = (i + (size_t)r) % cases.size();
                cases[k].run();
                sync();
                FAF_HIP_CHECK(hipEventRecord(start_, a), "start");
                cases[k].run();
                FAF_HIP_CHECK(hipEventRecord(stop_, a), "stop");
                FAF_HIP_CHECK(hipEventSynchronize(stop_), "stop sync");
                float t = 0.0f;
                FAF_HIP_CHECK(hipEventElapsedTime(&t, start_, stop_), "elapsed");
                ms[k].push_back(t);
            }
        }
        std::printf("\n%s\n  %-46s %9s  %-19s %7s\n", title, "case", "median ms", "quartiles", "ratio");
        for (size_t i = 0; i < cases.size(); ++i) {
            const Stat s = stat(ms[i]);
            const Stat q = stat(zip(ms[i], ms[0], [](double x, double y) { return x / y; }));
            std::printf("  %-46s %9.3f  %8.3f .. %-8.3f %6.3f\n", cases[i].name.c_str(), s.med, s.q1, s.q3, q.med);
        }
        return ms;
    }

    hipStream_t a = nullptr, b = nullptr;

private:
    int repeats_;
    hipEvent_t start_ = nullptr, stop_ = nullptr, join_ = nullptr;
};

// `v` per repeat against the report's stop threshold. Quartiles on both sides of it give no verdict.
void verdict(bool smoke, const char *idea, const char *what, const std::vector<double> &v, double threshold,
             const char *unit) {
    const Stat s = stat(v);
    const char *res = smoke                ? "none (--smoke)"
                      : s.q1 >= threshold ? "BUILD"
                      : s.q3 < threshold  ? "STOP"
                                          : "UNCLEAR, use --repeats 60";
    std::printf("DECISION %s: %s = %.3f %s [%.3f .. %.3f], stop below %.2f -> %s\n", idea, what, s.med, unit, s.q1, s.q3,
                threshold, res);
}

void fill(void *dst, size_t bytes, const void *pool, size_t pool_bytes) {
    for (size_t off = 0; off < bytes; off += pool_bytes)
        FAF_HIP_CHECK(hipMemcpy(static_cast<uint8_t *>(dst) + off, pool, std::min(pool_bytes, bytes - off),
                                hipMemcpyHostToDevice), "fill");
}

struct Random {
    explicit Random(uint32_t seed) : rng(seed), bf16(8u << 20), bytes(64u << 20) {
        std::normal_distribution<float> n(0.0f, 1.0f);
        for (uint16_t &v : bf16) {
            const float f = n(rng);
            uint32_t u;
            std::memcpy(&u, &f, 4);
            v = (uint16_t)(u >> 16);
        }
        for (size_t i = 0; i + 4 <= bytes.size(); i += 4) {
            const uint32_t u = (uint32_t)rng();
            std::memcpy(&bytes[i], &u, 4);
        }
    }
    DeviceBuffer<uint16_t> act(int64_t n, const char *name) {
        DeviceBuffer<uint16_t> b((size_t)n, name);
        fill(b.get(), (size_t)n * 2, bf16.data(), bf16.size() * 2);
        return b;
    }
    DeviceBuffer<float> f32(int64_t n, float mean, float sd, const char *name) {
        std::normal_distribution<float> dist(mean, sd);
        std::vector<float> v((size_t)n);
        for (float &f : v) f = dist(rng);
        return DeviceBuffer<float>::from_host(v, name);
    }
    std::mt19937 rng;
    std::vector<uint16_t> bf16;
    std::vector<uint8_t> bytes;
};

struct Mxfp4 {
    DeviceBuffer<uint8_t> q, scale;
    Mxfp4DeviceView view;
};
Mxfp4 random_mxfp4(Random &rnd, int64_t N, int64_t K, const char *name) {
    Mxfp4 w{DeviceBuffer<uint8_t>((size_t)(N * K / 2), name), DeviceBuffer<uint8_t>((size_t)(N * K / 32), name), {}};
    std::vector<uint8_t> sc(1u << 20);
    for (uint8_t &s : sc) s = (uint8_t)(118 + rnd.rng() % 6);  // 2^-9 .. 2^-4
    fill(w.q.get(), w.q.size(), rnd.bytes.data(), rnd.bytes.size());
    fill(w.scale.get(), w.scale.size(), sc.data(), sc.size());
    w.view = {w.q.get(), w.scale.get(), N, K, 32, faf::WeightLayout::RowMajor};
    return w;
}

// top-10 distinct experts per token by Gumbel noise on log popularity.
std::vector<int32_t> draw_routes(int64_t T, int64_t E, std::mt19937 &rng) {
    std::normal_distribution<double> pop(0.0, kSkew);
    std::extreme_value_distribution<double> gumbel(0.0, 1.0);
    std::vector<double> logp((size_t)E), key((size_t)E);
    for (double &p : logp) p = pop(rng);
    std::vector<int32_t> order((size_t)E), ids;
    for (int64_t t = 0; t < T; ++t) {
        for (size_t e = 0; e < (size_t)E; ++e) key[e] = logp[e] + gumbel(rng);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + kTopK, order.end(),
                          [&](int32_t x, int32_t y) { return key[(size_t)x] > key[(size_t)y]; });
        ids.insert(ids.end(), order.begin(), order.begin() + kTopK);
    }
    return ids;
}

int run(int repeats, bool smoke) {
    const Dims dm = smoke ? kSmoke : kFull;
    const int64_t T = dm.T, S = T * kTopK, E = dm.experts, h_ld = dm.hidden + 64;
    const Act act = Act::BF16;
    hipDeviceProp_t prop{};
    FAF_HIP_CHECK(hipGetDeviceProperties(&prop, 0), "device");
    std::printf("bench_prefill_ideas on %s (%s): T=%lld, %d interleaved repeats%s\n", prop.name, prop.gcnArchName,
                (long long)T, repeats, smoke ? ", SMOKE SHAPES: times mean nothing" : "");

    Bench bench(repeats);
    Random rnd(20261224);

    // ---- routed experts (Mistral5Session::run_moe_ffn, T > 32) ----
    const Mxfp4 w1 = random_mxfp4(rnd, E * dm.hidden, dm.latent, "experts.w1");
    Mxfp4 w2 = random_mxfp4(rnd, E * dm.latent, dm.hidden, "experts.w2");
    {
        Mxfp4 col{DeviceBuffer<uint8_t>(w2.q.size(), "w2_col"), DeviceBuffer<uint8_t>(w2.scale.size(), "w2_col_scale"),
                  w2.view};
        repack_mxfp4_to_col_major(w2.q.get(), w2.scale.get(), col.q.get(), col.scale.get(), E, dm.latent, dm.hidden,
                                  bench.a);
        bench.sync();
        col.view.q = col.q.get(), col.view.scale = col.scale.get();
        col.view.layout = faf::WeightLayout::ColMajor;
        w2 = std::move(col);
    }
    const std::vector<int32_t> ids_host = draw_routes(T, E, rnd.rng);
    std::vector<int64_t> load((size_t)E, 0);
    for (int32_t id : ids_host) ++load[(size_t)id];
    int64_t tiles = 0;
    for (int64_t n : load) tiles += (n + kTile - 1) / kTile;
    std::vector<int64_t> sorted = load;
    std::sort(sorted.begin(), sorted.end());
    std::printf("routes: %lld slots, slots per expert min %lld / median %lld / max %lld, %lld tiles of up to 128 rows "
                "(%.0f%% full)\n", (long long)S, (long long)sorted.front(), (long long)sorted[sorted.size() / 2],
                (long long)sorted.back(), (long long)tiles, 100.0 * (double)S / (double)(tiles * kTile));

    const auto ids = DeviceBuffer<int32_t>::from_host(ids_host, "moe_ids");
    const auto coef = rnd.f32(S, 0.1f, 0.02f, "moe_weights");
    const auto lat = rnd.act(T * dm.latent, "moe_lat");
    const auto expert_norm = rnd.f32(dm.latent, 1.0f, 0.1f, "moe_expert_norm");
    const int64_t h_rows = smoke ? tiles * kTile : S;  // smoke: also room for one ring slot per tile
    DeviceBuffer<uint16_t> h((size_t)(h_rows * h_ld), "moe_h");
    DeviceBuffer<float> partial((size_t)(S * dm.latent), "moe_partial");
    DeviceBuffer<uint16_t> moe_y((size_t)(T * dm.latent), "moe_e_acc");
    DeviceBuffer<uint8_t> ws(moe_route_workspace_bytes(T, kTopK, E), "moe_ws");
    DeviceBuffer<uint32_t> err(4, "moe_err");
    FAF_HIP_CHECK(hipMemsetAsync(err.get(), 0, 16, bench.a), "err");
    moe_group_routes(ids.get(), T, kTopK, E, ws.get(), ws.size(), err.get(), bench.a);
    bench.sync();
    const auto *wsi = reinterpret_cast<const int32_t *>(ws.get());

    auto prod_w1 = [&](hipStream_t s) {
        linear_mxfp4_experts_gather_clamped_relu2_grouped(lat.get(), w1.view, E, ws.get(), ws.size(), T, kTopK, h.get(),
                                                          kClamp, act, s, h_ld);
    };
    auto prod_w2 = [&](hipStream_t s) {
        linear_mxfp4_experts_combine_grouped(h.get(), w2.view, E, ids.get(), coef.get(), ws.get(), ws.size(),
                                             partial.get(), T, kTopK, moe_y.get(), act, s, expert_norm.get(), kEps,
                                             h_ld, /*bf16_partial=*/true);
    };
    auto ring_w1 = [&](int ring) {
        faf::bench::ring_w1(lat.get(), w1.view, E, wsi, T, kTopK, h.get(), kClamp, h_ld, ring, bench.a);
    };
    auto ring_w2 = [&](int ring) {
        faf::bench::ring_w2(h.get(), w2.view, E, ids.get(), coef.get(), wsi,
                            reinterpret_cast<uint16_t *>(partial.get()), T, kTopK, moe_y.get(), expert_norm.get(), kEps,
                            h_ld, ring, bench.a);
    };

    // The variant computes the production bytes without a ring (and with one slot per tile); a real ring must not.
    {
        const size_t bytes = moe_y.size() * 2;
        auto result = [&] {
            bench.sync();
            std::vector<uint16_t> v(moe_y.size());
            FAF_HIP_CHECK(hipMemcpy(v.data(), moe_y.get(), bytes, hipMemcpyDeviceToHost), "moe_y");
            FAF_HIP_CHECK(hipMemsetAsync(moe_y.get(), 0xff, bytes, bench.a), "moe_y");
            FAF_HIP_CHECK(hipMemsetAsync(h.get(), 0xff, h.size() * 2, bench.a), "h");
            return v;
        };
        FAF_HIP_CHECK(hipMemsetAsync(h.get(), 0xff, h.size() * 2, bench.a), "h");
        prod_w1(bench.a), prod_w2(bench.a);
        const std::vector<uint16_t> want = result();
        prod_w1(bench.a), prod_w2(bench.a);
        FAF_CHECK(result() == want, "two production runs differ");
        ring_w1(0), ring_w2(0);
        FAF_CHECK(result() == want, "the bench variant without a ring differs from the production kernels");
        if (h_rows >= tiles * kTile) {
            ring_w1((int)tiles), ring_w2((int)tiles);
            FAF_CHECK(result() == want, "a ring with one slot per tile differs from the production kernels");
        }
        ring_w1(8), ring_w2(8);
        FAF_CHECK(result() != want, "a ring of 8 tiles gives the production bytes: the ring is not in use");
        std::printf("bench variant: ring-free bytes equal production%s, an 8-tile ring overwrites h as intended\n",
                    h_rows >= tiles * kTile ? ", also with one ring slot per tile" : "");
    }

    // ---- GDP mixer (run_gdp_prefill) ----
    GdpFrontShape fs;
    fs.T = T, fs.Hk = fs.Hv = dm.heads, fs.Dk = kDk, fs.Dv = kDv, fs.nh = kNh;
    const int64_t gdp_c = fs.channels(), gdp_o = dm.heads * kDv, db_n = dm.heads * (1 + kNh);
    fs.in_ts = gdp_c + gdp_o, fs.db_ts = db_n;
    const auto proj = rnd.act(T * fs.in_ts, "gdp_proj");
    auto db = rnd.act(T * db_n, "gdp_db");
    const auto conv_w = rnd.f32(gdp_c * 4, 0.25f, 0.1f, "gdp_conv1d");
    const auto a_log = rnd.f32(dm.heads, 0.0f, 0.5f, "gdp_A_log");
    const auto dt_bias = rnd.f32(dm.heads, -4.0f, 1.0f, "gdp_dt_bias");
    auto conv = rnd.act(3 * gdp_c, "gdp_conv_state");
    DeviceBuffer<float> state((size_t)(dm.heads * kDv * kDk), "gdp_s");
    FAF_HIP_CHECK(hipMemsetAsync(state.get(), 0, state.size() * 4, bench.a), "gdp_s");
    DeviceBuffer<uint16_t> qkv((size_t)(kGdpWyStripTokens * gdp_c), "gdp_qkv");
    DeviceBuffer<float> beta((size_t)(kGdpWyStripTokens * dm.heads * kNh), "gdp_beta");
    DeviceBuffer<float> g((size_t)(kGdpWyStripTokens * dm.heads), "gdp_g");
    DeviceBuffer<uint16_t> gdp_y((size_t)(T * gdp_o), "gdp_normed");

    auto for_strips = [&](auto fn) {
        for (int64_t t0 = 0; t0 < T; t0 += kGdpWyStripTokens) fn(t0, std::min<int64_t>(kGdpWyStripTokens, T - t0));
    };
    auto front = [&](int64_t t0, int64_t nt) {
        GdpFrontShape sf = fs;
        sf.T = nt;
        gdp_front(proj.get() + t0 * fs.in_ts, db.get() + t0 * db_n, sf, conv_w.get(), conv.get(), conv.get(), false,
                  a_log.get(), dt_bias.get(), qkv.get(), beta.get(), g.get(), act, bench.a);
    };
    // Heads [first, first + n): their q, k and v take n * 704 consecutive columns here, so the parts read the same
    // bytes as the whole. (The columns belong to other heads than in the model; the kernel does not care.)
    auto scan = [&](int64_t t0, int64_t nt, int64_t first, int64_t n) {
        gdp_wy_wmma_prefill(qkv.get() + first * (gdp_c / dm.heads), gdp_c, beta.get() + first * nt * kNh,
                            g.get() + first * nt, state.get() + first * kDv * kDk, state.get() + first * kDv * kDk,
                            gdp_y.get() + (t0 * dm.heads + first * nt) * kDv, nt, n, n, false, /*half_u=*/true, bench.a);
    };
    auto gdp_mixer = [&] {
        for_strips([&](int64_t t0, int64_t nt) { front(t0, nt), scan(t0, nt, 0, dm.heads); });
    };

    // ---- fused residual (finish_ffn_write into an ME block) + decay_beta ----
    auto streams = rnd.act(T * kNumRes * dm.d, "streams");
    const auto ffn_out = rnd.act(T * dm.d, "ffn_out");
    const auto routed_out = rnd.act(T * dm.d, "routed_out");
    const auto logit = rnd.f32(kNumRes, 0.0f, 0.5f, "residual_logits");
    const auto norm_w = rnd.f32(dm.d, 1.0f, 0.1f, "norm_w");
    std::vector<float> signs((size_t)dm.d);
    for (float &v : signs) v = (rnd.rng() & 1u) ? 1.0f : -1.0f;
    const auto su = DeviceBuffer<float>::from_host(signs, "su");
    const auto decay_w = rnd.act(db_n * dm.d, "gdp_decay_beta");
    DeviceBuffer<uint16_t> x_buf((size_t)(T * dm.d), "x_buf"), x_rot((size_t)(T * dm.d), "x_f16"),
        s_in((size_t)(T * dm.d), "s_in");
    DeviceBuffer<uint16_t> decay_out((size_t)(T * db_n), "decay_out");
    auto residual = [&](int64_t strip, bool reuse_x) {
        for (int64_t t0 = 0; t0 < T; t0 += strip) {
            const int64_t off = t0 * dm.d;
            uint16_t *x = x_buf.get() + (reuse_x ? 0 : off);
            wide_residual_write_read_rmsnorm_fwht128_in_f16(
                streams.get() + off * kNumRes, ffn_out.get() + off, routed_out.get() + off, logit.get(), logit.get(),
                kMaxForget, logit.get(), norm_w.get(), su.get(), x, x_rot.get() + off, strip, kNumRes, dm.d, kEps, act,
                bench.a, logit.get(), norm_w.get(), s_in.get() + off);
            linear_bf16w_wmma(x, decay_w.get(), decay_out.get() + t0 * db_n, strip, db_n, dm.d, act, act, bench.a);
        }
    };

    const auto minus = [](double x, double y) { return x - y; };
    const auto ratio = [](double x, double y) { return x / y; };
    char label[96];

    // ---- A1 ----
    {
        const int rings[] = {8, 12, 16, 24, 31};
        std::vector<Bench::Case> cases = {
            {"W1 + W2, production", [&] { prod_w1(bench.a), prod_w2(bench.a); }},
            {"W1 + W2, bench variant without ring", [&] { ring_w1(0), ring_w2(0); }},
        };
        for (int r : rings) {
            std::snprintf(label, sizeof label, "W1 + W2, h ring of %d tiles (%.1f MiB)", r,
                          (double)(r * kTile * h_ld * 2) / 1048576.0);
            cases.push_back({label, [&, r] { ring_w1(r), ring_w2(r); }});
        }
        const size_t w2_at = cases.size();
        cases.push_back({"W2 alone, production", [&] { prod_w2(bench.a); }});
        cases.push_back({"W2 alone, resident h ring of 8 tiles", [&] { ring_w2(8); }});
        const auto ms =
            bench.group("A1  hidden tensor of the routed experts in a ring (reduce included)", cases);

        size_t best = 2;
        for (size_t i = 3; i < w2_at; ++i)
            if (stat(ms[i]).med < stat(ms[best]).med) best = i;
        std::printf("  upper bound from W2 alone: %.3f ms per layer\n", stat(zip(ms[w2_at], ms[w2_at + 1], minus)).med);
        const double vs_prod = stat(zip(ms[1], ms[0], ratio)).med;
        std::printf("  bench variant without ring / production = %.3f (must be within 0.98 .. 1.02)\n", vs_prod);
        if (!smoke && std::fabs(vs_prod - 1.0) > 0.02)
            std::printf("DECISION A1: none, the bench variant does not run at the production speed\n");
        else
            verdict(smoke, "A1", ("saving with " + cases[best].name.substr(9)).c_str(), zip(ms[1], ms[best], minus), 2.0,
                    "ms per MoE layer (28 layers)");
    }

    // ---- A2 ----
    {
        const auto ms = bench.group("A2  GDP front + scan beside W1/W2", {
            {"GDP strips, then W1 + W2, one stream", [&] { gdp_mixer(), prod_w1(bench.a), prod_w2(bench.a); }},
            {"GDP strips beside W1 + W2, two streams",
             [&] { prod_w1(bench.b), prod_w2(bench.b), gdp_mixer(), bench.join(); }},
            {"GDP strips alone", gdp_mixer},
            {"W1 + W2 alone", [&] { prod_w1(bench.a), prod_w2(bench.a); }},
        });
        verdict(smoke, "A2", "saving", zip(ms[0], ms[1], minus), 2.0, "ms per ME block (20 blocks)");
    }

    // ---- A5 ----
    {
        const int64_t H = dm.heads, W = dm.wgps;
        char all[48], one[48], split[48];
        std::snprintf(all, sizeof all, "scan, %lld heads", (long long)H);
        std::snprintf(one, sizeof one, "scan, %lld heads", (long long)W);
        std::snprintf(split, sizeof split, "scan, %lld heads, then %lld", (long long)W, (long long)(H - W));
        const auto ms = bench.group("A5  GDP scan, all strips of one layer, by grid size", {
            {all, [&] { for_strips([&](int64_t t0, int64_t nt) { scan(t0, nt, 0, H); }); }},
            {one, [&] { for_strips([&](int64_t t0, int64_t nt) { scan(t0, nt, 0, W); }); }},
            {split, [&] { for_strips([&](int64_t t0, int64_t nt) { scan(t0, nt, 0, W), scan(t0, nt, W, H - W); }); }},
        });
        verdict(smoke, "A5", "24 heads / 20 heads", zip(ms[0], ms[1], ratio), 1.24, "x");
    }

    // ---- A4 ----
    {
        const auto ms = bench.group("A4  gdp_front alone, all strips of one layer",
                                    {{"gdp_front", [&] { for_strips(front); }}});
        verdict(smoke, "A4", "gdp_front", ms[0], 1.5, "ms per GDP layer (32 layers)");
    }

    // ---- A6: the report has no stop threshold; its low estimate is 5 ms per 8K over 31 fused launches ----
    {
        const int64_t strip = T / 8;
        const auto ms = bench.group("A6  fused residual + decay_beta", {
            {"one pass", [&] { residual(T, false); }},
            {"8 strips", [&] { residual(strip, false); }},
            {"8 strips, all writing x_buf to the same strip", [&] { residual(strip, true); }},
        });
        const size_t best = stat(ms[2]).med < stat(ms[1]).med ? 2 : 1;
        verdict(smoke, "A6", "saving of the better strip form", zip(ms[0], ms[best], minus), 0.16,
                "ms per layer (31 launches)");
    }
    return 0;
}

}  // namespace

int main(int argc, char **argv) {
    int repeats = 20;
    bool smoke = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--smoke") == 0) smoke = true;
        else if (std::strcmp(argv[i], "--repeats") == 0 && i + 1 < argc) repeats = std::atoi(argv[++i]);
        else repeats = 0;
    }
    if (repeats < 1) {
        std::fprintf(stderr, "usage: %s [--repeats N >= 1] [--smoke]\n", argv[0]);
        return 2;
    }
    try {
        return run(repeats, smoke);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "bench_prefill_ideas: %s\n", e.what());
        return 1;
    }
}
