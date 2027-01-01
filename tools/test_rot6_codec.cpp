// Host test of the rot6 K/V codec (kernels/rot6_math.hpp) and the K/V format names (common/kv_format.hpp). No GPU.
// The stored bytes are a file format: when a literal below has to change, raise FAF_ROT6_VERSION with it.
//
// Usage: test_rot6_codec

#include "common/check.hpp"
#include "common/kv_format.hpp"
#include "kernels/rot6_math.hpp"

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

namespace {

using namespace faf;
using namespace faf::kernels;
using namespace faf::kernels::rot6_math;

constexpr int D = (int)kRot6Dim;

struct Head {
    uint8_t codes[kRot6KRow];
    uint16_t scale = 0;
    bool ok = false;
};
std::vector<uint16_t> to_bf16(const std::vector<float> &x) {
    std::vector<uint16_t> out(x.size());
    std::transform(x.begin(), x.end(), out.begin(), f32_to_bf16);
    return out;
}
std::vector<uint16_t> row(const std::function<float(int)> &f) {
    std::vector<float> x(D);
    for (int i = 0; i < D; ++i) x[(size_t)i] = f(i);
    return to_bf16(x);
}
Head encode_row(const std::vector<uint16_t> &x) {
    Head h;
    h.ok = encode_head(x.data(), h.codes, h.scale);
    return h;
}
// The stored values in the original basis.
std::vector<float> decode_row(const Head &h) {
    uint16_t b[D];
    decode_head(h.codes, h.scale, b);
    float y[D];
    for (int i = 0; i < D; ++i) y[i] = bf16_to_f32(b[i]);
    unrotate(y);
    return {y, y + D};
}
// Squared error over squared length.
double relative_error(const std::vector<uint16_t> &x, const Head &h) {
    const auto got = decode_row(h);
    double e = 0, n = 0;
    for (int i = 0; i < D; ++i) {
        const double a = bf16_to_f32(x[(size_t)i]), d = a - got[(size_t)i];
        e += d * d, n += a * a;
    }
    return e / n;
}
bool is_zero_row(const Head &h) {
    uint16_t b[D];
    decode_head(h.codes, h.scale, b);
    return h.scale == 0 && std::all_of(b, b + D, [](uint16_t v) { return v == 0; });  // +0, never -0
}

// Every entry of the rotation is a multiple of 2^-12 of at most 1, so FP32 rotates a unit vector exactly and doubles
// hold the products of two columns exactly.
void test_rotation() {
    std::vector<double> m((size_t)(D * D));
    for (int c = 0; c < D; ++c) {
        float x[D] = {};
        x[c] = 1.f;
        rotate(x);
        for (int i = 0; i < D; ++i) m[(size_t)(c * D + i)] = x[i];
        float back[D];
        std::copy(x, x + D, back);
        unrotate(back);
        for (int i = 0; i < D; ++i) FAF_CHECK(back[i] == (i == c ? 1.f : 0.f), "unrotate(rotate(e", c, "))[", i, "]");
    }
    const auto off_identity = [&](const std::vector<double> &q) {
        int bad = 0;
        for (int a = 0; a < D; ++a)
            for (int b = a; b < D; ++b) {
                double s = 0;
                for (int i = 0; i < D; ++i) s += q[(size_t)(a * D + i)] * q[(size_t)(b * D + i)];
                bad += s != (a == b ? 1.0 : 0.0);
            }
        return bad;
    };
    FAF_CHECK(off_identity(m) == 0, "the rotation is not orthogonal: ", off_identity(m), " wrong products");
    for (int r = 0; r < D; ++r) {
        float z[D] = {};
        z[r] = 1.f;
        unrotate(z);
        for (int c = 0; c < D; ++c) FAF_CHECK(z[c] == m[(size_t)(c * D + r)], "unrotate is not the transpose at ", r, ",", c);
    }
    // Spread: one dominant channel reaches every value, none above 0.34 of it.
    double top = 0;
    for (double v : m) top = std::max(top, std::fabs(v));
    FAF_CHECK(top <= 0.34, "a unit vector keeps an entry of ", top);
    auto broken = m;
    broken[1234] = -broken[1234] + 0x1p-12;
    FAF_CHECK(off_identity(broken) > 0, "control: a damaged matrix passed");
    std::printf("  [PASS] rotation is orthogonal and unrotate its inverse, exactly (largest entry %.3f)\n", top);
}

void test_levels() {
    for (uint32_t c = 0; c < 64; ++c) {
        FAF_CHECK(c == 0 || level(c) > level(c - 1), "levels not ascending at ", c);
        FAF_CHECK(level(c) == -level(63 - c), "levels not symmetric at ", c);
        FAF_CHECK(nearest_code(level(c)) == c, "level ", c, " encodes to ", nearest_code(level(c)));
    }
    FAF_CHECK(level(32) == 0x1.0969f8p-5f && level(40) == 0x1.27093ap-1f && level(63) == 0x1.d867d4p+1f,
                "level values changed: ", level(32), ", ", level(40), ", ", level(63));
    // Mean square error on N(0, 1) from the exact cell integrals; 6.442397e-4 is the Lloyd-Max optimum for 64 levels.
    const auto upper = [](double x) { return 0.5 * std::erfc(x / std::sqrt(2.0)); };
    const auto pdf = [](double x) { return std::exp(-x * x / 2) / std::sqrt(2 * M_PI); };
    double gain = 0;
    for (int i = 0; i < 32; ++i) {
        const double lo = i ? border((float)i) : 0, l = level(32 + (uint32_t)i);
        const double p = upper(lo) - (i < 31 ? upper(border((float)(i + 1))) : 0);
        const double m = pdf(lo) - (i < 31 ? pdf(border((float)(i + 1))) : 0);
        gain += 2 * (2 * l * m - l * l * p);
    }
    const double ratio = (1 - gain) / 6.442397e-4;
    FAF_CHECK(ratio > 1.0 && ratio < 1.011, "the levels' error is ", ratio, " of the Lloyd-Max optimum");
    std::printf("  [PASS] 64 levels, %.2f%% above the Lloyd-Max error\n", 100 * (ratio - 1));
}

// nearest_code against a search over all borders: a dense sweep, and every FP32 value close to a border.
void test_code_choice() {
    float b[32];
    for (int i = 1; i < 32; ++i) b[i] = border((float)i);
    const auto search = [&](float x) {
        const uint32_t i = (uint32_t)(std::upper_bound(b + 1, b + 32, std::fabs(x)) - (b + 1));
        return std::signbit(x) ? 31 - i : 32 + i;
    };
    int64_t n = 0;
    const auto check = [&](float x) {
        FAF_CHECK(nearest_code(x) == search(x), "code of ", x, ": ", nearest_code(x), ", expected ", search(x));
        ++n;
    };
    for (int i = 1; i < 32; ++i) {
        // A border is half way between its two levels, and belongs to the outer one.
        FAF_CHECK(nearest_code(b[i]) == 32u + (uint32_t)i && nearest_code(std::nextafter(b[i], 0.f)) == 31u + (uint32_t)i,
                    "the tie at border ", i);
        for (int32_t d = -4096; d <= 4096; ++d) {
            const float x = u2f(f2u(b[i]) + (uint32_t)d);
            check(x), check(-x);
        }
    }
    for (uint32_t u = 0; u < f2u(5.f); u += 997) check(u2f(u)), check(-u2f(u));
    for (float x : {0.f, -0.f, 3.7f, 16.f, 1e30f, std::numeric_limits<float>::max()}) check(x), check(-x);
    std::printf("  [PASS] code choice (%lld values)\n", (long long)n);
}

void test_packing() {
    uint32_t c[D];
    uint8_t p[kRot6KRow] = {};
    for (int shift = 0; shift < 64; ++shift) {  // every code at every position modulo 64
        for (int i = 0; i < D; ++i) c[i] = (uint32_t)(i + shift) & 63u;
        put_codes(p, c);
        for (int i = 0; i < D; ++i) FAF_CHECK(get_code(p, i) == c[i], "code ", i, " of row ", shift);
    }
    // Code i sits in bits 6 i .. 6 i + 5: 16 codes are three little-endian words.
    std::fill(c, c + D, 0u);
    c[1] = 63, c[5] = 1, c[255] = 32;
    put_codes(p, c);
    FAF_CHECK(p[0] == 0xc0 && p[1] == 0x0f && p[2] == 0 && p[3] == 0x40 && p[190] == 0 && p[191] == 0x80, "bit layout");
    std::printf("  [PASS] packing\n");
}

// The one decode: rounds level x scale once and is finite for everything the encoder can store.
void test_decode() {
    for (uint32_t c = 0; c < 64; ++c)
        for (uint32_t s = f32_to_bf16(0x1p-50f); s <= f32_to_bf16(0x1p60f); ++s) {
            const double exact = (double)level(c) * (double)bf16_to_f32(s);
            const float got = bf16_to_f32(value(c, bf16_to_f32((uint16_t)s)));
            FAF_CHECK(std::isfinite(got) && std::fabs(got - exact) <= std::fabs(exact) * 0x1.01p-8, "value of code ", c,
                        " at scale ", s, ": ", got, ", exactly ", exact);
        }
    std::printf("  [PASS] decode of all codes at all scales\n");
}

void test_special_rows() {
    std::mt19937 rng(5);
    std::normal_distribution<float> normal;
    FAF_CHECK(is_zero_row(encode_row(row([](int) { return 0.f; }))), "a zero row");
    FAF_CHECK(is_zero_row(encode_row(row([](int i) { return i % 2 ? -0.f : 0.f; }))), "a row of signed zeros");
    for (float tiny : {0x1p-133f, 0x1p-126f, 0x1p-60f}) {  // the first is a BF16 denormal
        const Head h = encode_row(row([&](int i) { return i % 3 ? tiny : -tiny; }));
        FAF_CHECK(h.ok && is_zero_row(h), "a row of ", tiny, " is not stored as zero");
    }
    struct Case {
        const char *name;
        std::function<float(int)> f;
    };
    const auto noise = row([&](int) { return normal(rng); });
    const auto at = [&](int i) { return bf16_to_f32(noise[(size_t)i]); };
    // Each row's shape is unlike a normal distribution, the error must stay near 6.5e-4 all the same. The bound leaves
    // room for one row of 256 values.
    for (const Case &k : std::initializer_list<Case>{
             {"noise", at},
             {"alternating signs", [](int i) { return i % 2 ? -1.5f : 1.5f; }},
             {"constant", [](int) { return 7.f; }},
             {"one value", [](int i) { return i == 77 ? 3.f : 0.f; }},
             {"outlier of 1e4 in noise", [&](int i) { return i == 200 ? 1e4f : at(i); }},
             {"outlier of -1e15 in noise", [&](int i) { return i == 3 ? -1e15f : at(i); }},
             {"two outliers", [&](int i) { return i == 3 ? 300.f : i == 131 ? -300.f : at(i); }},
             {"large", [&](int i) { return at(i) * 0x1p58f; }},
             {"small", [&](int i) { return at(i) * 0x1p-48f; }},
             {"denormals beside noise", [&](int i) { return i % 2 ? at(i) : 0x1p-130f; }},
         }) {
        const auto x = row(k.f);
        const Head h = encode_row(x);
        const double e = relative_error(x, h);
        FAF_CHECK(h.ok && e < 1.5e-3, k.name, ": relative error ", e);
    }
    // A power of two in front changes the scale alone.
    const Head a = encode_row(noise), b = encode_row(row([&](int i) { return at(i) * 1024.f; }));
    FAF_CHECK(!std::memcmp(a.codes, b.codes, sizeof a.codes) && bf16_to_f32(b.scale) == 1024.f * bf16_to_f32(a.scale),
                "codes depend on the scale");
    // Control: without the rotation an outlier costs every other value of the row.
    {
        float y[D];
        for (int i = 0; i < D; ++i) y[i] = i == 200 ? 1e4f : at(i);
        bool ok;
        const float s = bf16_to_f32(scale_bits(mean_square(y), ok));
        double e = 0, n = 0;
        for (int i = 0; i < D; ++i) {
            const double d = y[i] - value_f32(encode(y[i], s), s);
            e += d * d, n += (double)y[i] * y[i];
        }
        FAF_CHECK(e / n > 0.1, "control: the unrotated outlier row has an error of only ", e / n);
    }
    const float inf = std::numeric_limits<float>::infinity();
    for (float bad : {inf, -inf, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::max(), 1e30f}) {
        const Head h = encode_row(row([&](int i) { return i == 9 ? bad : at(i); }));
        FAF_CHECK(!h.ok && is_zero_row(h), "a row with ", bad, " was stored without an error");
    }
    std::printf("  [PASS] special rows\n");
}

void test_gaussian_error() {
    std::mt19937 rng(11);
    std::normal_distribution<float> normal(0.f, 0.3f);
    double e = 0, e_swapped = 0;
    constexpr int kRows = 4000;
    for (int r = 0; r < kRows; ++r) {
        const auto x = row([&](int) { return normal(rng); });
        Head h = encode_row(x);
        e += relative_error(x, h) / kRows;
        if (r >= 200) continue;
        // Control: one wrong code of 256 must show.
        uint32_t c[D];
        for (int i = 0; i < D; ++i) c[i] = get_code(h.codes, i);
        c[r] ^= 32u;
        put_codes(h.codes, c);
        e_swapped += relative_error(x, h) / 200;
    }
    // Lloyd-Max 6.442e-4, the polynomial +1.05%, the rounding to BF16 about +0.2%.
    FAF_CHECK(e > 6.38e-4 && e < 6.62e-4, "relative error on normal data ", e);
    FAF_CHECK(e_swapped > 1.5 * e, "control: a wrong code does not show, ", e_swapped);
    std::printf("  [PASS] relative error on normal data %.3e, the Lloyd-Max optimum is 6.442e-04\n", e);
}

// Bytes from a NumPy model written apart from this code (float32, the signs drawn from their seed).
void test_golden() {
    const auto x = row([](int i) { return (float)((i * 37) % 101 - 50) / 16.f; });
    const Head h = encode_row(x);
    const std::string want =
        "79ea7552498b603c412e007ee3676020066d6138c1a9b53dd0d017e89c6d9f042293bb619b64aa69222e6ca5923556a6"
        "9bd5cd72149736ebbdd6d45ebbec8116476af09495a347e17c4846a00276f006c5f724b5a6e2adede35c4f16511409da"
        "8c488a961aabb73789aa3a9215b89e90ac825bab7d212db9f5e98eaafd31e8db51cfc7796319c95a58a14a2a7aab5a86"
        "d4ad65f20b43a3ea1d9daa84a2fc95d15682a7dc48dbd39a1a191e9608bdaab8b9cf8962ae37d1a935f525d69124bad1";
    std::string got;
    for (uint8_t b : h.codes) {
        char s[3];
        std::snprintf(s, sizeof s, "%02x", b);
        got += s;
    }
    FAF_CHECK(got == want, "codes changed: ", got);
    FAF_CHECK(h.scale == 0x3fea, "scale changed: ", h.scale);
    uint16_t v[D];
    decode_head(h.codes, h.scale, v);
    FAF_CHECK(v[0] == 0x407b && v[1] == 0x3f98 && v[2] == 0xbe36 && v[3] == 0xbe98, "decoded values changed");
    auto other = x;
    other[100] = f32_to_bf16(1.25f + bf16_to_f32(other[100]));
    FAF_CHECK(std::memcmp(encode_row(other).codes, h.codes, sizeof h.codes) != 0, "control: another row, the same codes");
    FAF_CHECK(256 * rot6_row_bytes(1) == 99328 && 256 * rot6_row_bytes(2) == 198656, "store size");
    std::printf("  [PASS] golden bytes\n");
}

void test_format_names() {
    const auto throws = [](const std::function<void()> &f) {
        try {
            f();
        } catch (const Error &) {
            return true;
        }
        return false;
    };
    for (KvFormat f : {KvFormat::Act, KvFormat::Q8, KvFormat::Rot6}) FAF_CHECK(parse_kv_format(kv_format_name(f)) == f, "round trip");
    FAF_CHECK((uint32_t)parse_kv_format("bf16") == 0 && (uint32_t)parse_kv_format("q8") == 1 &&
                    (uint32_t)parse_kv_format("rot6") == 2, "the numbers in saved states");
    FAF_CHECK(throws([] { parse_kv_format("rot66"); }) && throws([] { kv_format_name((KvFormat)3); }), "an unknown format");
    // In fingerprints: bf16's and q8's tags keep existing .pcache files valid, rot6's carries the codec version.
    const auto tags = [](KvFormat f) {
        return std::string(kv_format_names(f).qwen_tag) + "|" + kv_format_names(f).mistral_tag;
    };
    FAF_CHECK(tags(KvFormat::Act) == "|kv-bf16" && tags(KvFormat::Q8) == " kv8|kv-q8" &&
                    tags(KvFormat::Rot6) == " rot6.1|kv-rot6.1", "fingerprint tags: ", tags(KvFormat::Rot6));
    check_kv_format("a model", KvFormat::Rot6, true);
    check_kv_format("a model", KvFormat::Q8, false);
    FAF_CHECK(throws([] { check_kv_format("a model", KvFormat::Rot6, false); }), "rot6 on a model without it must stop");
    std::printf("  [PASS] format names\n");
}

}  // namespace

int main() {
    try {
        test_rotation();
        test_levels();
        test_code_choice();
        test_packing();
        test_decode();
        test_special_rows();
        test_gaussian_error();
        test_golden();
        test_format_names();
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("test_rot6_codec: all passed\n");
    return 0;
}
