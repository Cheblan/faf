// GPU test of the Qwen attention over the rot6 K/V cache (kernels/attention_gqa.hpp, Rot6Attention). The reference is the
// BF16 attention on K and V decoded by the host codec: the sums before the rotation back must have the same bits, for
// every kernel a shape can take, and the output must be the host's rotation back and gate of those sums.
// tools/test_rot6.cpp checks the store itself, tools/test_qwen_ple_state.cpp whole sessions.
//
// Usage: test_rot6_gqa [8|12]   (query heads per K/V head, default both)

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "kernels/attention_gqa.hpp"
#include "kernels/rope.hpp"
#include "kernels/rot6.hpp"
#include "kernels/rot6_math.hpp"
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

using namespace faf;
using namespace faf::kernels;

namespace {

constexpr int64_t D = kRot6Dim, Hk = 2, W = Hk * D, kPage = 256, kPages = 10, kRows = kPage * kPages;
constexpr uint16_t kOpen = 0x42c8;   // a gate of 100: its sigmoid is exactly 1 in FP32
hipStream_t g_stream = nullptr;

using Rows = std::vector<uint16_t>;
using Floats = std::vector<float>;

template <typename T>
DeviceBuffer<T> upload(const std::vector<T> &v, const char *name) { return DeviceBuffer<T>::from_host(v, name); }
template <typename T>
std::vector<T> download(const T *p, size_t n) {
    FAF_HIP_CHECK(hipStreamSynchronize(g_stream), "download");
    std::vector<T> v(n);
    FAF_HIP_CHECK(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost), "download");
    return v;
}
template <typename T>
void same(const std::vector<T> &got, const std::vector<T> &want, const std::string &what) {
    FAF_CHECK(got.size() == want.size(), what, ": ", got.size(), " values, expected ", want.size());
    for (size_t i = 0; i < got.size(); ++i)
        FAF_CHECK(std::memcmp(&got[i], &want[i], sizeof(T)) == 0, what, ": value ", i, " of ", got.size(), " is ", got[i],
                    ", expected ", want[i]);
}
bool throws(const std::function<void()> &f) {
    try {
        f();
    } catch (const Error &) {
        return true;
    }
    return false;
}
float f32(uint16_t b) { return rot6_math::bf16_to_f32(b); }
uint16_t bf16(float f) { return rot6_math::f32_to_bf16(f); }

struct ErrorWords {
    DeviceBuffer<uint32_t> d{3, "err"};
    ErrorWords() { FAF_HIP_CHECK(hipMemset(d.get(), 0, 12), "err"); }
    std::vector<uint32_t> read() const { return download(d.get(), 3); }
};

// The same K/V rows four ways: rot6 flat and in shuffled pages, and their decoded values in BF16 pages.
struct Cache {
    size_t rot_stride = rot6_bytes(kPage, Hk) + 512, bf_stride = (size_t)(2 * kPage * W) * 2;
    std::vector<int32_t> table;  // the 10 pages in any order, then again and again: positions up to 40000
    Rows k, v;                   // the rows as given, [kRows][Hk][D]
    Rows dk, dv;                 // decoded by the host from the flat store
    DeviceBuffer<uint8_t> flat{rot6_bytes(kRows, Hk), "flat"}, paged{rot_stride * kPages, "paged"}, bf{bf_stride * kPages, "bf"};
    DeviceBuffer<int32_t> d_table;
    DeviceBuffer<uint16_t> d_dk, d_dv;

    Cache() : k((size_t)(kRows * W)), v(k.size()), dk(k.size()), dv(k.size()) {
        std::mt19937 rng(11);
        std::normal_distribution<float> normal;
        for (int64_t i = 0; i < kRows * W; ++i) {
            k[(size_t)i] = bf16(normal(rng) + (i % D == 7 ? 4.f : 0.f));
            v[(size_t)i] = bf16(normal(rng) * std::ldexp(1.f, (int)(i / D % 7) - 3));
        }
        std::fill_n(k.begin() + 40 * W, D, (uint16_t)0);  // a head of zeros
        std::vector<int32_t> perm((size_t)kPages);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int64_t p = 0; p < 40000 / kPage + 2; ++p) table.push_back(perm[(size_t)(p % kPages)]);
        d_table = upload(table, "table");
        const auto hk = upload(k, "k"), hv = upload(v, "v");
        ErrorWords err;
        rot6_commit(hk.get(), hv.get(), W, D, kRows, 0, flat.get(), kRows, Hk, Act::BF16, err.d.get(), g_stream);
        rot6_commit(hk.get(), hv.get(), W, D, kRows, 0, paged.get(), kPage, Hk, Act::BF16, err.d.get(), g_stream,
                    d_table.get(), (int64_t)rot_stride);
        FAF_CHECK(err.read()[0] == 0, "commit error");
        const auto s = download(flat.get(), flat.size());
        std::vector<uint8_t> pages(bf.size());
        for (int64_t r = 0; r < kRows; ++r)
            for (int64_t h = 0; h < Hk; ++h)
                for (const bool is_v : {false, true}) {
                    const int64_t at = r * Hk + h;
                    uint16_t scale;
                    std::memcpy(&scale, s.data() + rot6_scale_offset(kRows, Hk) + 4 * at + 2 * is_v, 2);
                    uint16_t *out = (is_v ? dv : dk).data() + at * D;
                    rot6_math::decode_head(s.data() + (is_v ? rot6_v_offset(kRows, Hk) : 0) + at * kRot6KRow, scale, out);
                    std::memcpy(pages.data() + (size_t)table[(size_t)(r / kPage)] * bf_stride +
                                    (size_t)((is_v ? kPage * W : 0) + (r % kPage) * W + h * D) * 2, out, D * 2);
                }
        FAF_HIP_CHECK(hipMemcpy(bf.get(), pages.data(), pages.size(), hipMemcpyHostToDevice), "pages");
        d_dk = upload(dk, "decoded K"), d_dv = upload(dv, "decoded V");
    }
    Rot6Attention view(bool pages) const {
        return pages ? Rot6Attention{{paged.get(), kPage, Hk, d_table.get(), (int64_t)rot_stride}}
                     : Rot6Attention{{flat.get(), kRows, Hk}};
    }
    const uint8_t *bf_k() const { return bf.get(); }
    const uint8_t *bf_v() const { return bf.get() + (size_t)(kPage * W) * 2; }
};

struct Case {
    int64_t T, pos0;
    int64_t blocks;      // blocks of 4 keys a query may select (both models: 512), 0: dense
    const char *kernel;  // what the shape takes, for the log
};

// q | gate pairs as the projection lays them out, and a selection of complete blocks a query.
struct Queries {
    AttentionShape s;
    int64_t sel_ld;
    Rows q, turned;  // [T][Hq][q | gate], q as the model has it / rotated; gates from -6 to 6
    std::vector<int32_t> sel, nsel;
    Queries(int64_t Hq, const Case &c, uint32_t seed, bool all_blocks = false)
        : s{c.T, c.pos0, Hq, Hk, D, Hq * 2 * D, 2 * D}, sel_ld(c.blocks), q((size_t)(c.T * s.q_ts)) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> normal;
        for (size_t i = 0; i < q.size(); ++i)
            q[i] = bf16(i / D % 2 ? std::fmin(std::fmax(2.f * normal(rng), -6.f), 6.f) : 2.f * normal(rng));
        turned = q;
        for (int64_t i = 0; i < c.T * Hq; ++i) {
            float x[D];
            for (int64_t j = 0; j < D; ++j) x[j] = f32(q[(size_t)(i * 2 * D + j)]);
            rot6_math::rotate(x);
            for (int64_t j = 0; j < D; ++j) turned[(size_t)(i * 2 * D + j)] = bf16(x[j]);
        }
        if (!sel_ld) return;
        sel.assign((size_t)(c.T * sel_ld), -1), nsel.resize((size_t)c.T);
        for (int64_t t = 0; t < c.T; ++t) {
            const int64_t complete = (c.pos0 + t + 1) / 4;
            std::vector<int32_t> all((size_t)complete);
            std::iota(all.begin(), all.end(), 0);
            if (!all_blocks) {
                // Neighbouring queries share most blocks, as QSA's do.
                std::mt19937 pick((uint32_t)(seed + (uint32_t)t / 3));
                std::shuffle(all.begin(), all.end(), pick);
                all.resize((size_t)std::min<int64_t>(complete, sel_ld - t % 3));
                std::sort(all.begin(), all.end());
            }
            nsel[(size_t)t] = (int32_t)all.size();
            std::copy(all.begin(), all.end(), sel.begin() + t * sel_ld);
        }
    }
    Queries open() const {
        Queries o = *this;
        for (size_t i = 0; i < q.size(); ++i)
            if (i / D % 2) o.q[i] = o.turned[i] = kOpen;
        return o;
    }
    size_t ws_bytes() const {
        return sel_ld ? attention_gathered_wmma_workspace_bytes(s, sel_ld) : attention_wmma_workspace_bytes(s);
    }
    int64_t splits() const { return (int64_t)(ws_bytes() / (size_t)(s.T * s.Hq * (D + 2) * 4)); }
};

struct Result {
    Rows out;
    Floats ws;
};
// kv: the rot6 cache, or null for the BF16 kernels on the decoded pages.
Result attend(const Cache &c, const Queries &x, const Rot6Attention *kv, int64_t t_pad = 0) {
    const auto q = upload(x.turned, "q");
    const float scale = 1.f / 16;
    const size_t n = x.ws_bytes();
    DeviceBuffer<float> ws(n / 4 + 64, "workspace");
    DeviceBuffer<uint16_t> out((size_t)(x.s.T * x.s.Hq * D) + 64, "out");
    FAF_HIP_CHECK(hipMemset(ws.get(), 0x55, ws.size() * 4), "fill");
    FAF_HIP_CHECK(hipMemset(out.get(), 0x55, out.size() * 2), "fill");
    ErrorWords err;
    const int64_t stride = (int64_t)c.bf_stride;
    if (x.sel_ld) {
        const auto sel = upload(x.sel, "sel");
        const auto nsel = upload(x.nsel, "nsel");
        if (kv)
            attention_gathered_wmma(q.get(), q.get() + D, *kv, x.s, sel.get(), nsel.get(), x.sel_ld, scale, out.get(),
                                    ws.get(), n, err.d.get(), Act::BF16, g_stream, t_pad);
        else
            attention_gathered_wmma(q.get(), q.get() + D, c.bf_k(), c.bf_v(), kPage, x.s, sel.get(), nsel.get(), x.sel_ld,
                                    scale, out.get(), ws.get(), n, err.d.get(), Act::BF16, g_stream, AttnPrecision::Exact,
                                    c.d_table.get(), stride);
        report_attention_error(err.read().data(), "selection");
    } else if (kv) {
        attention_wmma(q.get(), q.get() + D, *kv, x.s, scale, out.get(), ws.get(), n, Act::BF16, g_stream);
    } else {
        attention_wmma(q.get(), q.get() + D, c.bf_k(), c.bf_v(), kPage, x.s, scale, out.get(), ws.get(), n, Act::BF16,
                       g_stream, AttnPrecision::Exact, c.d_table.get(), stride);
    }
    Result r{download(out.get(), out.size()), download(ws.get(), ws.size())};
    FAF_CHECK(std::all_of(r.out.end() - 64, r.out.end(), [](uint16_t v) { return v == 0x5555; }) &&
                  std::all_of(r.ws.end() - 64, r.ws.end(), [](float v) { return rot6_math::f2u(v) == 0x55555555u; }),
              "wrote past the output or the workspace");
    r.out.resize(r.out.size() - 64), r.ws.resize(r.ws.size() - 64);
    return r;
}

// One query head's sums merged as the combine kernels do (splits in order, L over a tree of 256), divided by L.
void merged(const Result &r, const Queries &x, int64_t at, float (&a)[D]) {
    const int64_t n = x.splits();
    const float *p = r.ws.data() + at * n * (D + 2);
    float M = -INFINITY, l[256] = {};
    for (int64_t i = 0; i < n; ++i) M = std::fmax(M, p[i * (D + 2)]);
    std::fill(a, a + D, 0.f);
    for (int64_t i = 0; i < n; ++i) {
        const float *pi = p + i * (D + 2), f = pi[0] == -INFINITY ? 0.f : std::exp(pi[0] - M);
        l[i % 256] = std::fma(pi[1], f, l[i % 256]);
        for (int64_t d = 0; f != 0.f && d < D; ++d) a[d] = std::fma(pi[2 + d], f, a[d]);
    }
    for (int s = 128; s > 0; s /= 2)
        for (int i = 0; i < s; ++i) l[i] += l[i + s];
    for (float &v : a) v /= l[0];
}

// The output from the sums on the host: turned back, then the gate. The gate's exp may round differently there, and so
// may the exp that weights several splits: one BF16 step then, no difference with one split and open gates.
void check_output(const Result &r, const Queries &x, bool exact, const std::string &what) {
    int64_t off = 0;
    for (int64_t at = 0; at < x.s.T * x.s.Hq; ++at) {
        float a[D];
        merged(r, x, at, a);
        rot6_math::unrotate(a);
        for (int64_t d = 0; d < D; ++d) {
            const float g = f32(x.turned[(size_t)(at * 2 * D + D + d)]);
            const uint16_t want = bf16(a[d] * (1.f / (1.f + std::exp(-g)))), got = r.out[(size_t)(at * D + d)];
            // A value near 0 is the rest of a cancellation: there the step is that of the head's size.
            const bool close = got == want || (!exact && (std::abs((int)got - (int)want) <= 1 ||
                                                          std::fabs(f32(got) - f32(want)) < 2e-6f));
            FAF_CHECK(close, what, ": head ", at, " dim ", d, " is ", f32(got), ", expected ", f32(want));
            off += got != want;
        }
    }
    FAF_CHECK(off * 50 <= x.s.T * x.s.Hq * D, what, ": ", off, " values a step off");
}

void test_kernels(const Cache &c, int64_t G, const std::vector<Case> &cases) {
    for (const Case &k : cases) {
        const Queries x(G * Hk, k, (uint32_t)(k.T * 131 + k.pos0)), open = x.open();
        const int64_t n = x.splits();
        const std::string tag = std::string(k.blocks ? "gathered" : "dense") + " G " + std::to_string(G) + " T " +
                                std::to_string(k.T) + " at " + std::to_string(k.pos0) + " (" + k.kernel + ", " +
                                std::to_string(n) + " splits)";
        const Rot6Attention pages = c.view(true);
        const Result got = attend(c, open, &pages), ref = attend(c, open, nullptr);
        // The sums before the rotation back: the BF16 kernels' bits on the decoded rows.
        if (n > 1) {
            same(got.ws, ref.ws, tag + ": the splits' sums");
        } else {
            Rows a(ref.out.size());
            for (int64_t at = 0; at < k.T * x.s.Hq; ++at) {
                float h[D];
                merged(got, x, at, h);
                for (int64_t d = 0; d < D; ++d) a[(size_t)(at * D + d)] = bf16(h[d]);
            }
            same(a, ref.out, tag + ": the sums over their weight");
        }
        check_output(got, open, n == 1, tag + ": output, open gates");
        const Result gated = attend(c, x, &pages);
        same(gated.ws, got.ws, tag + ": the gate reached the sums");
        check_output(gated, x, false, tag + ": output");

        // The expanded copy and, where the rows fit, the flat store: the same bits, sums and output.
        if (k.pos0 + k.T <= kRows) {
            Rot6Attention copy = pages;
            const int64_t rows = k.pos0 + k.T;
            DeviceBuffer<uint16_t> ck((size_t)(rows * W), "copy K"), cv((size_t)(rows * W), "copy V");
            rot6_expand(pages.kv, 0, rows, ck.get(), cv.get(), g_stream);
            copy.copy_k = ck.get(), copy.copy_v = cv.get(), copy.copy_rows = rows;
            const Rot6Attention expanded = copy, flat = c.view(false);
            for (const Rot6Attention *v : {&expanded, &flat}) {
                const Result r = attend(c, x, v);
                const std::string what = tag + (v == &expanded ? ": expanded" : ": flat");
                same(r.ws, gated.ws, what + " sums");
                same(r.out, gated.out, what + " output");
            }
        }
        if (k.blocks && n == 1 && k.T % 16 == 0) {  // the o_proj's packed layout: [columns / 16][T][16] in F16
            const Result packed = attend(c, x, &pages, k.T);
            for (int64_t t = 0; t < k.T; ++t)
                for (int64_t col = 0; col < x.s.Hq * D; ++col) {
                    const float want = f32(gated.out[(size_t)(t * x.s.Hq * D + col)]);
                    _Float16 f;
                    std::memcpy(&f, &packed.out[(size_t)((col / 16 * k.T + t) * 16 + col % 16)], 2);
                    FAF_CHECK((float)f == want || std::fabs(want) < 0x1p-14f, tag, ": packed row ", t, " column ", col,
                              " is ", (float)f, ", expected ", want);
                }
        }
        std::printf("  [PASS] %s\n", tag.c_str());
    }
}

// Dense and gathered over every block, and a batch of rows against one row at a time: equal bits at decode sizes.
void test_same_keys(const Cache &c, int64_t G) {
    const Rot6Attention pages = c.view(true);
    const Queries dense(G * Hk, {7, 594, 0, ""}, 5);
    Queries all(G * Hk, {7, 594, 160, ""}, 5, true);
    all.q = dense.q, all.turned = dense.turned;
    const Result a = attend(c, dense, &pages), b = attend(c, all, &pages);
    same(b.out, a.out, "gathered over every block against dense");
    const size_t row_q = (size_t)dense.s.q_ts, row_o = (size_t)(G * Hk * D);
    for (int64_t t = 0; t < 7; ++t) {
        Queries one = dense;
        one.s.T = 1, one.s.pos0 += t;
        one.turned.assign(dense.turned.begin() + (ptrdiff_t)(row_q * (size_t)t),
                          dense.turned.begin() + (ptrdiff_t)(row_q * (size_t)(t + 1)));
        same(attend(c, one, &pages).out, Rows(a.out.begin() + (ptrdiff_t)(row_o * (size_t)t),
                                              a.out.begin() + (ptrdiff_t)(row_o * (size_t)(t + 1))), "one row at a time");
    }
    // Controls: q that was not rotated, and a store without its last row, both show.
    Queries plain = dense;
    plain.turned = dense.q;
    FAF_CHECK(attend(c, plain, &pages).out != a.out, "control: the rotation of q has no effect");
    Queries shorter(G * Hk, {1, 600, 0, ""}, 5), longer = shorter;
    shorter.s.pos0 = 599;
    FAF_CHECK(attend(c, shorter, &pages).out != attend(c, longer, &pages).out, "control: the query's own row is not read");
    std::printf("  [PASS] G %lld: gathered over every block, one row at a time\n", (long long)G);
}

// Close to the exact attention on the K/V that were written, with Q from the kernel, and far from it without the gate's
// basis: the whole recipe of a session.
void test_recipe(const Cache &c, int64_t G) {
    const Case k{5, 300, 0, ""};
    const Queries x(G * Hk, k, 77);
    Queries turned = x;
    {
        const auto q = upload(x.q, "q");
        rot6_rotate(q.get(), x.s.q_ts, x.s.q_hs, q.get(), x.s.q_ts, x.s.q_hs, k.T, x.s.Hq, Act::BF16, g_stream);
        turned.turned = download(q.get(), x.q.size());
        same(turned.turned, x.turned, "rotated q");
    }
    const Rot6Attention pages = c.view(true);
    const Rows out = attend(c, turned, &pages).out;
    double e = 0, n = 0;
    for (int64_t t = 0; t < k.T; ++t)
        for (int64_t h = 0; h < x.s.Hq; ++h) {
            const int64_t rows = k.pos0 + t + 1, kh = h / G, at = (t * x.s.Hq + h);
            std::vector<double> s((size_t)rows), o((size_t)D);
            double top = -1e30, sum = 0;
            for (int64_t r = 0; r < rows; ++r) {
                for (int64_t d = 0; d < D; ++d)
                    s[(size_t)r] += (double)f32(x.q[(size_t)(at * 2 * D + d)]) * f32(c.k[(size_t)(r * W + kh * D + d)]) / 16;
                top = std::max(top, s[(size_t)r]);
            }
            for (double &v : s) sum += v = std::exp(v - top);
            for (int64_t r = 0; r < rows; ++r)
                for (int64_t d = 0; d < D; ++d) o[(size_t)d] += s[(size_t)r] / sum * f32(c.v[(size_t)(r * W + kh * D + d)]);
            for (int64_t d = 0; d < D; ++d) {
                const double g = 1 / (1 + std::exp(-(double)f32(x.q[(size_t)(at * 2 * D + D + d)]))),
                             want = o[(size_t)d] * g, diff = want - f32(out[(size_t)(at * D + d)]);
                e += diff * diff, n += want * want;
            }
        }
    const double rel = std::sqrt(e / n);
    FAF_CHECK(rel < 0.08, "the attention over rot6 is ", rel, " off the exact one");
    std::printf("  [PASS] G %lld: %.4f off the exact attention on the original K/V\n", (long long)G, rel);
}

// The write path of a forward: norm, RoPE, commit. 20 rows in one call, or one call a row, give the same page bytes.
void test_write_path() {
    constexpr int64_t T = 20, pos0 = 250, ts = W + W;  // K | V, across a page
    std::mt19937 rng(4);
    std::normal_distribution<float> normal;
    Rows in((size_t)(T * ts));
    for (auto &v : in) v = bf16(3.f * normal(rng));
    Floats norm((size_t)D);
    for (auto &v : norm) v = 0.1f * normal(rng);
    const auto d_in = upload(in, "in");
    const auto d_norm = upload(norm, "norm"), freq = upload(rope_inv_freq(1e7f, 64), "inv_freq");
    const std::vector<int32_t> table = {2, 0};
    const auto d_table = upload(table, "table");
    const size_t stride = rot6_bytes(kPage, Hk);
    ErrorWords err;
    const auto write = [&](int64_t step) {
        DeviceBuffer<uint8_t> store(3 * stride, "store");
        DeviceBuffer<uint16_t> rows((size_t)(T * ts), "rows");
        FAF_HIP_CHECK(hipMemset(store.get(), 0xA5, store.size()), "fill");
        for (int64_t a = 0; a < T; a += step) {
            const int64_t n = std::min(step, T - a);
            const uint16_t *src = d_in.get() + a * ts;
            const NormRopeJob jobs[] = {{src, ts, D, rows.get(), ts, D, Hk, D, d_norm.get()},
                                        {src + W, ts, D, rows.get() + W, ts, D, Hk, D, nullptr}};
            qk_norm_rope_jobs(jobs, 2, n, 1e-6f, 64, pos0 + a, freq.get(), Act::BF16, g_stream);
            rot6_commit(rows.get(), rows.get() + W, ts, D, n, pos0 + a, store.get(), kPage, Hk, Act::BF16, err.d.get(),
                        g_stream, d_table.get(), (int64_t)stride);
        }
        return download(store.get(), store.size());
    };
    const auto batch = write(T);
    FAF_CHECK(write(1) == batch && write(7) == batch, "page bytes depend on the batch");
    FAF_CHECK(err.read()[0] == 0, "commit error");
    std::printf("  [PASS] norm, RoPE and commit: one row at a time writes the batch's page bytes\n");
}

void test_refusals(const Cache &c) {
    const Queries x(8 * Hk, {1, 300, 0, ""}, 1);
    const auto refuses = [&](const char *what, const std::function<void(Rot6Attention &)> &change) {
        Rot6Attention kv = c.view(false);
        change(kv);
        FAF_CHECK(throws([&] { attend(c, x, &kv); }), "accepted ", what);
    };
    refuses("a store with other heads", [](Rot6Attention &k) { k.kv.H = 1; });
    refuses("a store that ends before the query", [](Rot6Attention &k) { k.kv.capacity = 300; });
    refuses("an expanded copy without the query's own row",
            [&](Rot6Attention &k) { k.copy_k = c.d_dk.get(), k.copy_v = c.d_dv.get(), k.copy_rows = 300; });
    DeviceBuffer<float> buf(1 << 16, "buffer");
    const Rot6Attention kv = c.view(false);
    FAF_CHECK(throws([&] {
        attention_wmma(buf.get(), buf.get(), kv, x.s, 1.f / 16, buf.get(), buf.get(), x.ws_bytes(), Act::F32, g_stream);
    }), "accepted FP32 activations");
    std::printf("  [PASS] refusals\n");
}

}  // namespace

int main(int argc, char **argv) {
    try {
        std::setvbuf(stdout, nullptr, _IOLBF, 0);
        const int only = argc > 1 ? std::atoi(argv[1]) : 0;
        FAF_CHECK(only == 0 || only == 8 || only == 12, "Usage: test_rot6_gqa [8|12]");
        FAF_HIP_CHECK(hipStreamCreate(&g_stream), "stream");
        const Cache c;
        if (only != 12) {
            test_write_path();
            test_refusals(c);
            test_same_keys(c, 8);
            test_recipe(c, 8);
            test_kernels(c, 8, {{1, 0, 0, "one token"}, {3, 700, 0, "one token"}, {16, 2400, 96, "one token"},
                                {20, 250, 0, "one token"}, {33, 330, 0, "two tokens"}, {32, 2300, 96, "two tokens"}});
        }
        if (only != 8) {
            test_same_keys(c, 12);
            test_recipe(c, 12);
            test_kernels(c, 12, {{1, 2100, 512, "one token"}, {3, 255, 0, "one token"}, {20, 250, 0, "one token"},
                                 {34, 230, 0, "four tokens"}, {32, 2300, 96, "four tokens"}, {32, 33000, 40, "one token"}});
        }
        FAF_HIP_CHECK(hipStreamDestroy(g_stream), "stream");
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("test_rot6_gqa: all passed\n");
    return 0;
}
