// GPU test of the rot6 K/V cache: the kernels (kernels/rot6.hip) against the host codec, byte for byte, and its pages
// in runtime::KvPagePool. tools/test_rot6_codec.cpp checks the codec itself.
//
// Usage: test_rot6

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "kernels/attention_mqa.hpp"
#include "kernels/kv8.hpp"
#include "kernels/rot6.hpp"
#include "kernels/rot6_math.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/kv_page_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace faf;
using namespace faf::runtime;
using namespace faf::kernels;

namespace {

constexpr int64_t D = kRot6Dim;
constexpr int64_t kCap = 512;  // rows of the flat stores: two pages
hipStream_t g_stream = nullptr;

using Bytes = std::vector<uint8_t>;
using Rows = std::vector<uint16_t>;

void sync(const char *what) { FAF_HIP_CHECK(hipStreamSynchronize(g_stream), what); }
template <typename T>
DeviceBuffer<T> upload(const std::vector<T> &v, const char *name) {
    DeviceBuffer<T> d(v.size(), name);
    FAF_HIP_CHECK(hipMemcpy(d.get(), v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice), name);
    return d;
}
template <typename T>
std::vector<T> download(const T *p, size_t n) {
    sync("download");
    std::vector<T> v(n);
    FAF_HIP_CHECK(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost), "download");
    return v;
}
template <typename T>
size_t first_difference(const std::vector<T> &a, const std::vector<T> &b) {
    FAF_CHECK(a.size() == b.size(), "sizes ", a.size(), " and ", b.size());
    return (size_t)(std::mismatch(a.begin(), a.end(), b.begin()).first - a.begin());
}
template <typename T>
void same(const std::vector<T> &got, const std::vector<T> &want, const std::string &what) {
    const size_t i = first_difference(got, want);
    FAF_CHECK(i == want.size(), what, ": element ", i, " of ", want.size(), " is ", (int)got[i], ", expected ",
                (int)want[i]);
}
bool throws(const std::function<void()> &f) {
    try {
        f();
    } catch (const Error &) {
        return true;
    }
    return false;
}

// T rows of H heads of K and of V at k + t ts + h hs, as the Qwen projections lay out a head and its gate (hs = 512)
// and Mistral 5's merged projection a row (ts = q + K + V). Everything between the heads is 0x7fc1, a NaN.
struct Input {
    int64_t T, H, ts, hs, v_at;
    Rows data;
    const uint16_t *head(bool v, int64_t t, int64_t h) const { return data.data() + (v ? v_at : 0) + t * ts + h * hs; }
    uint16_t *head(bool v, int64_t t, int64_t h) { return data.data() + (v ? v_at : 0) + t * ts + h * hs; }
};
Input make_input(int64_t T, int64_t H, int64_t hs, uint32_t seed) {
    Input in{T, H, 2 * H * hs + 64, hs, H * hs, {}};
    in.data.assign((size_t)(T * in.ts), 0x7fc1);
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal;
    for (int64_t t = 0; t < T; ++t)
        for (int64_t h = 0; h < H; ++h)
            for (const bool v : {false, true}) {
                uint16_t *x = in.head(v, t, h);
                const int kind = (int)((t * 2 + h * 5 + v) % 16);  // most rows are noise of some size
                const float size = std::ldexp(1.f, (int)(rng() % 24) - 12);
                for (int64_t i = 0; i < D; ++i) {
                    float f = normal(rng) * size;
                    if (kind == 0) f = 0.f;
                    else if (kind == 1) f = i % 2 ? -size : size;
                    else if (kind == 2) f = i == 200 ? 1e6f * size : f;
                    else if (kind == 3) f = i % 2 ? 0x1p-130f : -0.f;  // stored as zero
                    else if (kind == 4) f = i == (t * 7) % D ? size : 0.f;
                    else if (kind == 5) f += 3.f * size;
                    x[i] = rot6_math::f32_to_bf16(f);
                }
            }
    return in;
}

// The host codec's bytes for rows at pos0 .. of a flat store that held 0xA5.
Bytes host_store(const Input &in, int64_t pos0) {
    Bytes s(rot6_bytes(kCap, in.H), 0xA5);
    for (int64_t t = 0; t < in.T; ++t)
        for (int64_t h = 0; h < in.H; ++h)
            for (const bool v : {false, true}) {
                const int64_t at = (pos0 + t) * in.H + h;
                uint16_t scale = 0;
                rot6_math::encode_head(in.head(v, t, h), s.data() + (v ? rot6_v_offset(kCap, in.H) : 0) + at * kRot6KRow,
                                       scale);
                std::memcpy(s.data() + rot6_scale_offset(kCap, in.H) + 4 * at + 2 * v, &scale, 2);
            }
    return s;
}

struct Store {
    DeviceBuffer<uint8_t> d;
    explicit Store(int64_t H) : d(rot6_bytes(kCap, H), "rot6 store") {
        FAF_HIP_CHECK(hipMemset(d.get(), 0xA5, d.size()), "fill");
    }
};

KvPoolSpec rot6_spec(int layers, int64_t H, bool mtp) {
    KvPoolSpec s;
    s.n_attn_layers = layers, s.kv = KvFormat::Rot6, s.W = H * D, s.has_mtp = mtp, s.mtp_W = mtp ? H * D : 0;
    return s;
}

// Rows [0, kCap) of a paged store in the flat layout.
Bytes flatten(const KvPagePool &pool, const uint8_t *base, const std::vector<int32_t> &bt, int64_t H) {
    const Bytes slab = download(pool.slab_base(), pool.total_bytes());
    Bytes out(rot6_bytes(kCap, H));
    const auto plane = [&](int64_t flat, int64_t paged, int64_t row) {
        for (int64_t p = 0; p < 2; ++p)
            std::memcpy(out.data() + flat + p * 256 * row,
                        slab.data() + (base - pool.slab_base()) + (size_t)bt[(size_t)p] * pool.page_bytes() + paged,
                        (size_t)(256 * row));
    };
    plane(0, 0, H * kRot6KRow);
    plane(rot6_v_offset(kCap, H), rot6_v_offset(256, H), H * kRot6VRow);
    plane(rot6_scale_offset(kCap, H), rot6_scale_offset(256, H), H * 4);
    return out;
}

void test_commit_and_expand(int64_t H, int64_t hs) {
    constexpr int64_t T = 301, pos0 = 130;  // ends inside a group of 4 scales, crosses a page
    const Input in = make_input(T, H, hs, (uint32_t)(77 + H));
    const auto d_in = upload(in.data, "in");
    const uint16_t *k = d_in.get(), *v = k + in.v_at;
    DeviceBuffer<uint32_t> err(3, "err");
    FAF_HIP_CHECK(hipMemset(err.get(), 0, 12), "err");
    const Bytes want = host_store(in, pos0);
    const std::string tag = " (H = " + std::to_string(H) + ")";
    const auto commit_flat = [&](Store &s, int64_t a, int64_t b) {
        rot6_commit(k + a * in.ts, v + a * in.ts, in.ts, in.hs, b - a, pos0 + a, s.d.get(), kCap, H, Act::BF16, err.get(),
                    g_stream);
    };

    Store batch(H), split(H), single(H);
    commit_flat(batch, 0, T);
    same(download(batch.d.get(), batch.d.size()), want, "one call against the host codec" + tag);
    std::mt19937 rng(3);
    for (int64_t a = 0; a < T;) {
        const int64_t b = std::min<int64_t>(T, a + 1 + (int64_t)(rng() % 70));
        commit_flat(split, a, b);
        a = b;
    }
    same(download(split.d.get(), split.d.size()), want, "random pieces" + tag);
    for (int64_t t = T - 1; t >= 0; --t) commit_flat(single, t, t + 1);  // from the end: no row needs an earlier one
    const Bytes one_by_one = download(single.d.get(), single.d.size());
    same(one_by_one, want, "one row at a time" + tag);
    {
        // Control: one input value a step away changes the store, in its own row only.
        Input other = in;
        uint16_t *x = other.head(false, 12, H - 1);
        x[17] = rot6_math::f32_to_bf16(rot6_math::bf16_to_f32(x[17]) * 1.5f);
        const Bytes b = host_store(other, pos0);
        const size_t row0 = (size_t)(((pos0 + 12) * H + H - 1) * kRot6KRow), i = first_difference(one_by_one, b);
        FAF_CHECK(i >= row0 && i < row0 + (size_t)kRot6KRow, "control: a changed row shows at byte ", i);
    }

    // Two sequences and a third run in one batched call, pages in any order; the MTP store works the same way.
    KvPagePool pool(rot6_spec(2, H, true), 8 * kKvPageSize, true);
    const std::vector<int32_t> bt_a = {5, 2}, bt_b = {7, 0};
    const auto d_a = upload(bt_a, "table a"), d_b = upload(bt_b, "table b");
    const int64_t stride = (int64_t)pool.page_bytes();
    FAF_HIP_CHECK(hipMemset(pool.slab_base(), 0xA5, pool.total_bytes()), "fill");
    for (uint8_t *base : {pool.attn_kv_base(1), pool.mtp_kv_base()}) {
        const Rot6CommitRun runs[] = {{k, v, d_a.get(), 200, (int32_t)pos0},
                                      {k, v, d_b.get(), (int32_t)T, (int32_t)pos0},
                                      {k + 200 * in.ts, v + 200 * in.ts, d_a.get(), (int32_t)(T - 200), (int32_t)pos0 + 200}};
        rot6_commit_batch(runs, 3, in.ts, in.hs, base, kKvPageSize, H, Act::BF16, err.get(), g_stream, stride);
        same(flatten(pool, base, bt_a, H), want, "paged, two runs" + tag);
        same(flatten(pool, base, bt_b, H), want, "paged, one run" + tag);
    }
    {
        // The stores of the other layer and pages nobody owns kept their bytes.
        const Bytes slab = download(pool.slab_base(), pool.total_bytes());
        for (int32_t p = 0; p < 8; ++p) {
            const bool owned = p == 5 || p == 2 || p == 7 || p == 0;
            const size_t n = owned ? pool.attn_kv_offset(1) : pool.page_bytes();
            const auto at = slab.begin() + (ptrdiff_t)((size_t)p * pool.page_bytes());
            FAF_CHECK(std::all_of(at, at + (ptrdiff_t)n, [](uint8_t b) { return b == 0xA5; }), "wrote outside page ", p);
        }
    }
    uint32_t e[3];
    FAF_HIP_CHECK(hipMemcpy(e, err.get(), 12, hipMemcpyDeviceToHost), "err");
    report_rot6_error(e, "valid rows");

    // Expansion, flat and paged, any range: the canonical decode. Guard values around each output.
    const Rot6View flat{batch.d.get(), kCap, H}, paged{pool.attn_kv_base(1), kKvPageSize, H, d_b.get(), stride};
    const auto d_plane = [&](const uint8_t *s, bool is_v, int64_t r, int64_t h, uint16_t *out) {
        const int64_t at = r * H + h;
        uint16_t scale;
        std::memcpy(&scale, s + rot6_scale_offset(kCap, H) + 4 * at + 2 * is_v, 2);
        rot6_math::decode_head(s + (is_v ? rot6_v_offset(kCap, H) : 0) + at * kRot6KRow, scale, out);
    };
    for (const auto &[r0, r1] : std::vector<std::pair<int64_t, int64_t>>{
             {pos0, pos0 + T}, {pos0 + 1, pos0 + 2}, {255, 257}, {256, pos0 + T}, {200, 200}}) {
        const int64_t n = r1 - r0, W = H * D;
        Rows wk((size_t)(n * W + 16), 0x1234), wv = wk;
        for (int64_t r = r0; r < r1; ++r)
            for (int64_t h = 0; h < H; ++h) {
                d_plane(want.data(), false, r, h, wk.data() + 8 + (r - r0) * W + h * D);
                d_plane(want.data(), true, r, h, wv.data() + 8 + (r - r0) * W + h * D);
            }
        for (const Rot6View &view : {flat, paged}) {
            const auto gk = upload(Rows(wk.size(), 0x1234), "K"), gv = upload(Rows(wk.size(), 0x1234), "V");
            rot6_expand(view, r0, r1, const_cast<uint16_t *>(gk.get()) + 8, const_cast<uint16_t *>(gv.get()) + 8, g_stream);
            const std::string what = (view.block_table ? " paged [" : " flat [") + std::to_string(r0) + ", " +
                                     std::to_string(r1) + ")" + tag;
            same(download(gk.get(), wk.size()), wk, "expanded K" + what);
            same(download(gv.get(), wv.size()), wv, "expanded V" + what);
        }
    }
    std::printf("  [PASS] commit and expand, H = %lld\n", (long long)H);
}

// The scale's sum has a fixed order. Another one changes the rounded scale of about one row in 10^5, too few for random
// rows to show, so this looks for such rows on the host and compares those: half of them show a sum from the first
// value to the last, half the kernel's own tree with the lanes joined from the far end.
void test_sum_order() {
    constexpr int64_t T = 8;
    Input in = make_input(T, 1, D, 1);
    std::mt19937 rng(13);
    std::normal_distribution<float> normal;
    int64_t found = 0, tried = 0;
    for (; found < T && tried < 20000000; ++tried) {
        uint16_t *x = in.head(tried & 1, found, 0);
        float y[kRot6Dim];
        for (int64_t i = 0; i < D; ++i) {
            x[i] = rot6_math::f32_to_bf16(normal(rng));
            y[i] = rot6_math::bf16_to_f32(x[i]);
        }
        rot6_math::rotate(y);
        float other = 0.f;
        if (found % 2) {
            for (float v : y) other += v * v;
        } else {
            float l[32];
            for (int i = 0; i < 32; ++i) {
                const float *a = y + 4 * i, *b = a + 128;
                l[i] = ((a[0] * a[0] + a[1] * a[1]) + (a[2] * a[2] + a[3] * a[3])) +
                       ((b[0] * b[0] + b[1] * b[1]) + (b[2] * b[2] + b[3] * b[3]));
            }
            for (int n = 16; n > 0; n /= 2)
                for (int i = 0; i < n; ++i) l[i] += l[i + n];
            other = l[0];
        }
        bool ok;
        found += rot6_math::scale_bits(rot6_math::mean_square(y), ok) != rot6_math::scale_bits(other * 0x1p-8f, ok);
    }
    FAF_CHECK(found == T, "only ", found, " rows in ", tried);
    const auto d = upload(in.data, "in");
    Store s(1);
    DeviceBuffer<uint32_t> err(3, "err");
    FAF_HIP_CHECK(hipMemset(err.get(), 0, 12), "err");
    rot6_commit(d.get(), d.get() + in.v_at, in.ts, in.hs, T, 0, s.d.get(), kCap, 1, Act::BF16, err.get(), g_stream);
    same(download(s.d.get(), s.d.size()), host_store(in, 0), "rows that show the sum order");
    std::printf("  [PASS] sum order (%lld rows of %lld tried)\n", (long long)found, (long long)tried);
}

void test_errors() {
    Input in = make_input(8, 2, D, 5);
    in.head(true, 6, 1)[100] = 0x7f80;  // Inf
    const auto run = [&](const Input &x, uint32_t (&e)[3]) {
        const auto d = upload(x.data, "in");
        Store s(2);
        DeviceBuffer<uint32_t> err(3, "err");
        FAF_HIP_CHECK(hipMemset(err.get(), 0, 12), "err");
        rot6_commit(d.get(), d.get() + x.v_at, x.ts, x.hs, x.T, 20, s.d.get(), kCap, 2, Act::BF16, err.get(), g_stream);
        same(download(s.d.get(), s.d.size()), host_store(x, 20), "a store with a bad row");  // the row as zeros
        FAF_HIP_CHECK(hipMemcpy(e, err.get(), 12, hipMemcpyDeviceToHost), "err");
    };
    uint32_t e[3];
    run(in, e);
    FAF_CHECK(e[0] == 1 && e[1] == 26 && e[2] == 3, "Inf reported as ", e[0], ", row ", e[1], ", ", e[2]);
    FAF_CHECK(throws([&] { report_rot6_error(e, "test"); }), "report_rot6_error did not throw");
    in.head(true, 6, 1)[100] = 0;
    for (const uint16_t bad : {(uint16_t)0x7fc0, (uint16_t)0xff7f, rot6_math::f32_to_bf16(1e21f)}) {  // NaN, -max, too large
        in.head(false, 3, 0)[0] = bad;
        run(in, e);
        FAF_CHECK(e[0] == 1 && e[1] == 23 && e[2] == 0, "value ", bad, " reported as ", e[0], ", row ", e[1], ", ", e[2]);
    }
    in.head(false, 3, 0)[0] = 0;
    run(in, e);
    FAF_CHECK(e[0] == 0, "an error for valid rows");

    Store s(1);
    const auto d = upload(Rows(2048), "in");
    uint32_t *const er = reinterpret_cast<uint32_t *>(s.d.get());
    const auto refuses = [&](const char *what, const std::function<void()> &f) { FAF_CHECK(throws(f), "accepted ", what); };
    refuses("FP32", [&] { rot6_commit(d.get(), d.get(), 256, 256, 1, 0, s.d.get(), kCap, 1, Act::F32, er, g_stream); });
    refuses("rows past the store",
            [&] { rot6_commit(d.get(), d.get(), 256, 256, 2, kCap - 1, s.d.get(), kCap, 1, Act::BF16, er, g_stream); });
    refuses("heads that overlap",
            [&] { rot6_commit(d.get(), d.get(), 256, 128, 1, 0, s.d.get(), kCap, 2, Act::BF16, er, g_stream); });
    refuses("an overlapping rotation",
            [&] { rot6_rotate(d.get(), 256, 256, d.get() + 128, 256, 256, 2, 1, Act::BF16, g_stream); });
    std::printf("  [PASS] errors\n");
}

// Rotation of Q in place between gate columns and into a packed buffer, and its inverse from BF16 and FP32.
void test_rotations() {
    constexpr int64_t T = 5, heads = 24, hs = 2 * D, ts = heads * hs + 32;
    std::mt19937 rng(9);
    std::normal_distribution<float> normal;
    Rows x((size_t)(T * ts));
    for (auto &v : x) v = rot6_math::f32_to_bf16(normal(rng));
    x[3] = 0x7f80;  // an Inf spreads over its own vector only
    std::vector<float> xf(x.size());
    for (size_t i = 0; i < x.size(); ++i) xf[i] = rot6_math::bf16_to_f32(x[i]) * 1.0001f;
    const auto host = [&](bool inverse, bool f32, int64_t t, int64_t h, uint16_t *out) {
        float y[kRot6Dim];
        for (int64_t i = 0; i < D; ++i) {
            const size_t at = (size_t)(t * ts + h * hs + i);
            y[i] = f32 ? xf[at] : rot6_math::bf16_to_f32(x[at]);
        }
        if (inverse) rot6_math::unrotate(y);
        else rot6_math::rotate(y);
        for (int64_t i = 0; i < D; ++i) out[i] = rot6_math::f32_to_bf16(y[i]);
    };
    // NaN payloads are not part of the contract.
    const auto plain = [](Rows r) {
        for (auto &v : r)
            if ((v & 0x7fff) > 0x7f80) v = 0x7fc0;
        return r;
    };
    const auto dx = upload(x, "x");
    const auto df = upload(xf, "xf");
    Rows forward;
    for (const bool inverse : {false, true}) {
        Rows in_place = x, packed((size_t)(T * heads * D)), packed_f = packed;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t h = 0; h < heads; ++h) {
                host(inverse, false, t, h, in_place.data() + t * ts + h * hs);
                host(inverse, false, t, h, packed.data() + (t * heads + h) * D);
                host(inverse, true, t, h, packed_f.data() + (t * heads + h) * D);
            }
        auto d1 = upload(x, "in place");
        DeviceBuffer<uint16_t> d2(packed.size(), "packed"), d3(packed.size(), "packed");
        if (inverse) {
            rot6_unrotate(d1.get(), Act::BF16, ts, hs, d1.get(), ts, hs, T, heads, g_stream);
            rot6_unrotate(dx.get(), Act::BF16, ts, hs, d2.get(), heads * D, D, T, heads, g_stream);
            rot6_unrotate(df.get(), Act::F32, ts, hs, d3.get(), heads * D, D, T, heads, g_stream);
            same(plain(download(d3.get(), d3.size())), plain(packed_f), "unrotate from FP32");
            FAF_CHECK(first_difference(plain(packed), forward) < packed.size(), "control: both directions agree");
        } else {
            rot6_rotate(d1.get(), ts, hs, d1.get(), ts, hs, T, heads, Act::BF16, g_stream);
            rot6_rotate(dx.get(), ts, hs, d2.get(), heads * D, D, T, heads, Act::BF16, g_stream);
            forward = plain(packed);
        }
        same(plain(download(d1.get(), d1.size())), plain(in_place), "in place");  // the columns between the heads too
        same(plain(download(d2.get(), d2.size())), plain(packed), "packed");
    }
    std::printf("  [PASS] rotations\n");
}

// The recipe of a model path, prefill: commit, rotate Q, expand, a BF16 attention kernel as it is, unrotate. Close to
// the same kernel on the original K/V, and far from it when one of the two rotations is left out.
void test_attention() {
    constexpr int64_t T = 48, Hq = 16;
    std::mt19937 rng(21);
    std::normal_distribution<float> normal;
    const auto random = [&](size_t n) {
        Rows r(n);
        for (auto &v : r) v = rot6_math::f32_to_bf16(normal(rng));
        return r;
    };
    const auto q = upload(random((size_t)(T * Hq * D)), "q"), k = upload(random((size_t)(T * D)), "k"),
               v = upload(random((size_t)(T * D)), "v");
    DeviceBuffer<uint16_t> qr(q.size(), "rotated q"), kx(k.size(), "staged K"), vx(v.size(), "staged V"), o(q.size(), "o");
    DeviceBuffer<uint32_t> err(3, "err");
    FAF_HIP_CHECK(hipMemset(err.get(), 0, 12), "err");
    Store s(1);
    const auto attend = [&](const uint16_t *aq, const uint16_t *ak, const uint16_t *av) {
        dsa_mqa_attention(aq, ak, av, nullptr, o.get(), T, 0, Hq, D, 2048, 1.f / 16, Act::BF16, g_stream);
    };
    attend(q.get(), k.get(), v.get());
    const Rows want = download(o.get(), o.size());

    rot6_commit(k.get(), v.get(), D, D, T, 0, s.d.get(), kCap, 1, Act::BF16, err.get(), g_stream);
    rot6_rotate(q.get(), Hq * D, D, qr.get(), Hq * D, D, T, Hq, Act::BF16, g_stream);
    rot6_expand({s.d.get(), kCap, 1}, 0, T, kx.get(), vx.get(), g_stream);
    attend(qr.get(), kx.get(), vx.get());
    const auto error = [&](const Rows &got) {
        double e = 0, n = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double a = rot6_math::bf16_to_f32(want[i]), d = a - rot6_math::bf16_to_f32(got[i]);
            e += d * d, n += a * a;
        }
        return std::sqrt(e / n);
    };
    const double not_turned_back = error(download(o.get(), o.size()));
    rot6_unrotate(o.get(), Act::BF16, Hq * D, D, o.get(), Hq * D, D, T, Hq, g_stream);
    const double e = error(download(o.get(), o.size()));
    attend(q.get(), kx.get(), vx.get());
    rot6_unrotate(o.get(), Act::BF16, Hq * D, D, o.get(), Hq * D, D, T, Hq, g_stream);
    const double q_as_is = error(download(o.get(), o.size()));
    FAF_CHECK(e < 0.06, "attention over rot6 differs by ", e);
    FAF_CHECK(not_turned_back > 0.5 && q_as_is > 0.2, "control: errors without a rotation ", not_turned_back, ", ", q_as_is);
    std::printf("  [PASS] attention over rot6: relative error %.4f (output not turned back %.2f, Q not rotated %.2f)\n", e,
                not_turned_back, q_as_is);
}

void test_pool_layout() {
    // webui/internal/memusage/memusage_test.go has the same page sizes.
    const auto page = [](KvFormat f, int layers, int64_t H, int64_t keys) {
        KvPoolSpec s = rot6_spec(layers, H, true);
        s.kv = f, s.has_qsa = s.mtp_has_qsa = true, s.qsa_d = s.mtp_qsa_d = 128, s.qsa_keys_per_page = keys;
        return KvPagePool::bytes_per_page(s);
    };
    FAF_CHECK(page(KvFormat::Rot6, 8, 1, 256) == 1483776 && page(KvFormat::Rot6, 12, 2, 64) == 2795520 &&
                    page(KvFormat::Rot6, 10, 2, 64) == 2365440, "rot6 page sizes");
    FAF_CHECK(page(KvFormat::Act, 10, 2, 64) == 5947392 && page(KvFormat::Q8, 10, 2, 64) == 3653632 &&
                    page(KvFormat::Q8, 8, 1, 256) == 2031616, "bf16 and q8 page sizes changed");
    const KvPagePool rot(rot6_spec(2, 2, true), kKvPageSize, false, 0);
    for (const size_t off : {rot.attn_kv_offset(0), rot.attn_kv_offset(1), rot.mtp_kv_offset()})
        for (const int64_t plane : {(int64_t)0, rot6_v_offset(256, 2), rot6_scale_offset(256, 2)})
            FAF_CHECK((off + (size_t)plane) % 256 == 0, "a plane at ", off + (size_t)plane);
    // An array the format doesn't have must stop, not point into another one.
    FAF_CHECK(throws([&] { rot.attn_k_base(0); }) && throws([&] { rot.attn_v_base(0); }) &&
                    throws([&] { rot.mtp_k_base(); }) && throws([&] { rot.mtp_v_base(); }) &&
                    throws([&] { rot.attn_kv_base(2); }), "a wrong base pointer of a rot6 pool");
    KvPoolSpec s = rot6_spec(1, 1, true);
    s.kv = KvFormat::Act;
    const KvPagePool act(s, kKvPageSize, false, 0);
    FAF_CHECK(throws([&] { act.attn_kv_base(0); }) && throws([&] { act.mtp_kv_base(); }), "a wrong base pointer of a bf16 pool");
    s = rot6_spec(1, 1, false), s.act = Act::F32;
    FAF_CHECK(throws([&] { KvPagePool::bytes_per_page(s); }), "rot6 with FP32 activations");
    s = rot6_spec(1, 1, false), s.W = 128;
    FAF_CHECK(throws([&] { KvPagePool::bytes_per_page(s); }), "rot6 with heads of 128");
    std::printf("  [PASS] pool layout\n");
}

// Saved rows: the same bytes through the staging window and piece by piece, independent of what lies past the state,
// and a restore into other pages gives the saved store back - whole, or a base and a delta on it.
void test_save_and_load(int64_t H) {
    const int64_t W = H * D, e = 384 * H;
    const std::vector<int32_t> from_bt = {6, 1, 7, 3}, to_bt = {2, 5, 0, 4};
    const KvPoolSpec spec = rot6_spec(2, H, true);
    const KvPagePool direct(spec, 8 * kKvPageSize, false, 0), small(spec, 8 * kKvPageSize, false, 5 << 10),
        usual(spec, 8 * kKvPageSize, false);
    std::mt19937 rng(7);
    const auto random = [&](size_t n) {
        Bytes b(n);
        for (auto &x : b) x = (uint8_t)rng();
        return b;
    };
    const auto set = [](const KvPagePool &p, const Bytes &b) {
        FAF_HIP_CHECK(hipMemcpy(p.slab_base(), b.data(), b.size(), hipMemcpyHostToDevice), "slab");
    };
    const auto base = [](const KvPagePool &p, int layer) { return layer < 2 ? p.attn_kv_base(layer) : p.mtp_kv_base(); };
    const auto copy = [&](const KvPagePool &p, const std::vector<int32_t> &bt, Bytes &host, int64_t n, int64_t from,
                          bool to_host) {
        uint8_t *cur = host.data();
        for (int l = 0; l < 3; ++l) p.copy_rot6(bt, base(p, l), cur, n, from, W, to_host, g_stream);
        sync("copy");
        FAF_CHECK(cur == host.data() + 3 * KvPagePool::rot6_state_bytes(n, from, W), "copied ", cur - host.data(), " bytes");
    };
    const Bytes content = random(direct.total_bytes());
    Bytes noise_after = content;  // the same state with other bytes past row 301
    for (int l = 0; l < 3; ++l) {
        const size_t at = (size_t)(base(direct, l) - direct.slab_base()) + 1 * direct.page_bytes() +
                          (size_t)rot6_scale_offset(256, H) + (size_t)((301 - 256) * H * 4);
        for (size_t i = 0; i < (size_t)(3 * H * 4); ++i) noise_after[at + i] ^= 0xff;
    }
    for (const KvPagePool *p : {&direct, &small, &usual}) set(*p, content);

    FAF_CHECK(KvPagePool::rot6_state_bytes(301, 0, W) == (size_t)(301 * e + 304 * 4 * H) &&
                    KvPagePool::rot6_state_bytes(301, 299, W) == (size_t)(2 * e + 8 * 4 * H) &&
                    KvPagePool::rot6_state_bytes(7, 7, W) == 0, "state size");
    int compared = 0;
    for (const auto &[n, from] : std::vector<std::pair<int64_t, int64_t>>{
             {1024, 0}, {301, 0}, {1, 0}, {3, 2}, {301, 255}, {301, 256}, {302, 301}, {777, 511}, {259, 130}}) {
        const size_t bytes = 3 * KvPagePool::rot6_state_bytes(n, from, W);
        Bytes want(bytes + 64, 0xAA);
        copy(direct, from_bt, want, n, from, true);
        FAF_CHECK(std::all_of(want.end() - 64, want.end(), [](uint8_t b) { return b == 0xAA; }), "wrote past the section");
        for (const KvPagePool *p : {&small, &usual}) {
            Bytes got(bytes + 64, 0xAA);
            copy(*p, from_bt, got, n, from, true);
            same(got, want, "staged save of [" + std::to_string(from) + ", " + std::to_string(n) + ")");
            ++compared;
        }
        if (n % 4) {  // the scales of the rows past n - 1 are zero
            const size_t spare = (size_t)((4 - n % 4) * H * 4), end = KvPagePool::rot6_state_bytes(n, from, W);
            FAF_CHECK(std::all_of(want.begin() + (ptrdiff_t)(end - spare), want.begin() + (ptrdiff_t)end,
                                  [](uint8_t b) { return b == 0; }), "rows past the state were saved");
        }
    }
    Bytes a(3 * KvPagePool::rot6_state_bytes(301, 0, W)), b = a;
    copy(usual, from_bt, a, 301, 0, true);
    set(usual, noise_after);
    copy(usual, from_bt, b, 301, 0, true);
    same(b, a, "a save depends on bytes past the state");

    // Whole, and a base of 130 rows with a delta: the same rows in another pool's pages.
    for (const bool delta : {false, true})
        for (const KvPagePool *p : {&direct, &small, &usual}) {
            set(usual, content);
            const int64_t cut = delta ? 130 : 301;
            Bytes first(3 * KvPagePool::rot6_state_bytes(cut, 0, W)), rest(3 * KvPagePool::rot6_state_bytes(301, cut, W));
            copy(usual, from_bt, first, cut, 0, true);
            if (delta) copy(usual, from_bt, rest, 301, cut, true);
            set(*p, random(p->total_bytes()));
            const Bytes before = download(p->slab_base(), p->total_bytes());
            copy(*p, to_bt, first, cut, 0, false);
            if (delta) copy(*p, to_bt, rest, 301, cut, false);
            Bytes again(a.size());
            copy(*p, to_bt, again, 301, 0, true);
            same(again, a, delta ? "base and delta" : "whole state");
            if (delta) {  // control: the delta alone is not the state
                copy(*p, to_bt, rest, 301, cut, false);
                set(*p, before);
                copy(*p, to_bt, rest, 301, cut, false);
                copy(*p, to_bt, again, 301, 0, true);
                FAF_CHECK(first_difference(again, a) < a.size(), "control: a delta without its base passed");
            }
            const Bytes after = download(p->slab_base(), p->total_bytes());
            for (const int32_t pid : {1, 3, 6, 7, 0, 4}) {  // pages no row of the state lies in
                const auto x = before.begin() + (ptrdiff_t)((size_t)pid * p->page_bytes());
                FAF_CHECK(std::equal(x, x + (ptrdiff_t)p->page_bytes(),
                                     after.begin() + (ptrdiff_t)((size_t)pid * p->page_bytes())), "a load wrote page ", pid);
            }
        }
    std::printf("  [PASS] save and load, H = %lld (%d staged saves)\n", (long long)H, compared);
}

}  // namespace

int main() {
    try {
        FAF_HIP_CHECK(hipStreamCreate(&g_stream), "stream");
        test_pool_layout();
        test_commit_and_expand(1, D);
        test_commit_and_expand(2, 2 * D);
        test_sum_order();
        test_errors();
        test_rotations();
        test_attention();
        test_save_and_load(1);
        test_save_and_load(2);
        FAF_HIP_CHECK(hipStreamDestroy(g_stream), "stream");
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("test_rot6: all passed\n");
    return 0;
}
