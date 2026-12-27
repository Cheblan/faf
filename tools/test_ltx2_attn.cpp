// test_ltx2_attn: CPU-vs-GPU check of the LTX-2.5 scalar attention kernel (kernels/ltx2_dit.hip's
// k_attn_scalar, via kernels::ltx2_attn_scalar). The connector's audio stream (hd=64) uses this
// kernel; a parity mismatch localized the error here, so this test exercises it directly against a
// fp32 softmax-attention reference at the connector's exact geometry (and a couple of other sizes).
//
// Usage: test_ltx2_attn   (no args; runs on the default stream, needs a GPU)

#include "kernels/ltx2_dit.hpp"

#include <common/bf16.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {

std::vector<uint16_t> rand_bf16(size_t n, std::mt19937 &rng, float lo, float hi) {
    std::vector<uint16_t> v(n);
    std::uniform_real_distribution<float> d(lo, hi);
    for (auto &x : v) x = strix::f32_to_bf16_bits(d(rng));
    return v;
}

// fp32 reference: out[r, h*hd+d] = sum_t softmax_t(q[r,h].k[t,h]*scale) * v[t,h,d].
// q/k/v are [n, heads*hd] bf16 rows; out is [n_q, heads*hd] bf16 rows.
void cpu_attn(const std::vector<uint16_t> &q, const std::vector<uint16_t> &k, const std::vector<uint16_t> &v,
              std::vector<uint16_t> &out, int64_t n_q, int64_t n_kv, int64_t heads, int64_t hd) {
    const float scale = 1.0f / std::sqrt((float)hd);
    std::vector<float> scores(n_kv);
    for (int64_t r = 0; r < n_q; ++r)
        for (int64_t h = 0; h < heads; ++h) {
            const uint16_t *qp = q.data() + (r * heads + h) * hd;
            // scores over all keys
            float mx = -1e30f;
            for (int64_t t = 0; t < n_kv; ++t) {
                const uint16_t *kp = k.data() + (t * heads + h) * hd;
                float dot = 0.0f;
                for (int64_t d = 0; d < hd; ++d) dot += strix::bf16_bits_to_f32(qp[d]) * strix::bf16_bits_to_f32(kp[d]);
                scores[t] = dot * scale;
                if (scores[t] > mx) mx = scores[t];
            }
            float sum = 0.0f;
            for (int64_t t = 0; t < n_kv; ++t) {
                scores[t] = std::exp(scores[t] - mx);
                sum += scores[t];
            }
            for (int64_t t = 0; t < n_kv; ++t) scores[t] /= sum;
            for (int64_t d = 0; d < hd; ++d) {
                float acc = 0.0f;
                for (int64_t t = 0; t < n_kv; ++t)
                    acc += scores[t] * strix::bf16_bits_to_f32(v.data()[(t * heads + h) * hd + d]);
                out[(r * heads + h) * hd + d] = strix::f32_to_bf16_bits(acc);
            }
        }
}

int check(const char *name, int64_t n_q, int64_t n_kv, int64_t heads, int64_t hd, std::mt19937 &rng, float lo,
          float hi) {
    const size_t nq = (size_t)(n_q * heads * hd), nkv = (size_t)(n_kv * heads * hd);
    auto q = rand_bf16(nq, rng, lo, hi), k = rand_bf16(nkv, rng, lo, hi), v = rand_bf16(nkv, rng, lo, hi);
    std::vector<uint16_t> gpu(nq, 0), cpu(nq, 0);
    void *d_q, *d_k, *d_v, *d_o;
    hipMalloc(&d_q, nq * 2);
    hipMalloc(&d_k, nkv * 2);
    hipMalloc(&d_v, nkv * 2);
    hipMalloc(&d_o, nq * 2);
    hipMemcpy(d_q, q.data(), nq * 2, hipMemcpyHostToDevice);
    hipMemcpy(d_k, k.data(), nkv * 2, hipMemcpyHostToDevice);
    hipMemcpy(d_v, v.data(), nkv * 2, hipMemcpyHostToDevice);
    hipMemset(d_o, 0, nq * 2);
    strix::kernels::ltx2_attn_scalar(d_q, d_k, d_v, d_o, n_q, n_kv, heads, hd, nullptr);
    hipMemcpy(gpu.data(), d_o, nq * 2, hipMemcpyDeviceToHost);
    hipFree(d_q);
    hipFree(d_k);
    hipFree(d_v);
    hipFree(d_o);
    cpu_attn(q, k, v, cpu, n_q, n_kv, heads, hd);
    // l2 / cos over the bf16 outputs upcast to fp32
    double se = 0, sg = 0, eg = 0;
    for (size_t i = 0; i < nq; ++i) {
        double a = strix::bf16_bits_to_f32(gpu[i]), b = strix::bf16_bits_to_f32(cpu[i]);
        se += (a - b) * (a - b);
        sg += b * b;
        eg += a * a;
    }
    double l2 = std::sqrt(se) / std::sqrt(sg + 1e-12);
    double dot = 0;
    for (size_t i = 0; i < nq; ++i)
        dot += (double)strix::bf16_bits_to_f32(gpu[i]) * strix::bf16_bits_to_f32(cpu[i]);
    double cos = dot / (std::sqrt(eg) * std::sqrt(sg) + 1e-12);
    const bool pass = l2 < 1e-2 && cos > 0.999;
    std::printf("  %s  n_q=%lld n_kv=%lld heads=%lld hd=%lld  l2=%.6f cos=%.8f  [%s]\n", name, (long long)n_q,
                (long long)n_kv, (long long)heads, (long long)hd, l2, cos, pass ? "PASS" : "FAIL");
    if (!pass) {
        // print the first few output elements (gpu vs cpu) to expose the error pattern
        const int64_t show = std::min<int64_t>((int64_t)8, (int64_t)(heads * hd));
        std::printf("      gpu[0..]: ");
        for (int64_t i = 0; i < show; ++i) std::printf("%.4f ", strix::bf16_bits_to_f32(gpu[i]));
        std::printf("\n      cpu[0..]: ");
        for (int64_t i = 0; i < show; ++i) std::printf("%.4f ", strix::bf16_bits_to_f32(cpu[i]));
        std::printf("\n");
    }
    return pass ? 0 : 1;
}

// fp32 reference for the masked kernel: keys with tmask[t]==0 are excluded from the softmax.
void cpu_attn_masked(const std::vector<uint16_t> &q, const std::vector<uint16_t> &k, const std::vector<uint16_t> &v,
                     const std::vector<float> &tmask, std::vector<uint16_t> &out, int64_t n_q, int64_t n_kv,
                     int64_t heads, int64_t hd) {
    const float scale = 1.0f / std::sqrt((float)hd);
    std::vector<float> scores(n_kv);
    for (int64_t r = 0; r < n_q; ++r)
        for (int64_t h = 0; h < heads; ++h) {
            const uint16_t *qp = q.data() + (r * heads + h) * hd;
            float mx = -1e30f;
            for (int64_t t = 0; t < n_kv; ++t) {
                if (tmask[t] == 0.0f) {
                    scores[t] = -1e30f;
                    continue;
                }
                const uint16_t *kp = k.data() + (t * heads + h) * hd;
                float dot = 0.0f;
                for (int64_t d = 0; d < hd; ++d) dot += strix::bf16_bits_to_f32(qp[d]) * strix::bf16_bits_to_f32(kp[d]);
                scores[t] = dot * scale;
                if (scores[t] > mx) mx = scores[t];
            }
            float sum = 0.0f;
            for (int64_t t = 0; t < n_kv; ++t)
                if (tmask[t] != 0.0f) {
                    scores[t] = std::exp(scores[t] - mx);
                    sum += scores[t];
                }
            for (int64_t d = 0; d < hd; ++d) {
                float acc = 0.0f;
                for (int64_t t = 0; t < n_kv; ++t)
                    if (tmask[t] != 0.0f) acc += (scores[t] / sum) * strix::bf16_bits_to_f32(v.data()[(t * heads + h) * hd + d]);
                out[(r * heads + h) * hd + d] = strix::f32_to_bf16_bits(acc);
            }
        }
}

int check_masked(const char *name, int64_t n_q, int64_t n_kv, int64_t heads, int64_t hd, std::mt19937 &rng, float lo,
                 float hi, bool use_mask) {
    const size_t nq = (size_t)(n_q * heads * hd), nkv = (size_t)(n_kv * heads * hd);
    auto q = rand_bf16(nq, rng, lo, hi), k = rand_bf16(nkv, rng, lo, hi), v = rand_bf16(nkv, rng, lo, hi);
    std::vector<float> tmask((size_t)n_kv, 1.0f);
    if (use_mask) {
        std::uniform_real_distribution<float> d(0.0f, 1.0f);
        for (int64_t t = 0; t < n_kv; ++t) tmask[(size_t)t] = d(rng) < 0.3f ? 0.0f : 1.0f;  // ~30% masked
    }
    std::vector<uint16_t> gpu(nq, 0), cpu(nq, 0);
    void *d_q, *d_k, *d_v, *d_o, *d_m;
    hipMalloc(&d_q, nq * 2);
    hipMalloc(&d_k, nkv * 2);
    hipMalloc(&d_v, nkv * 2);
    hipMalloc(&d_o, nq * 2);
    hipMalloc(&d_m, (size_t)n_kv * 4);
    hipMemcpy(d_q, q.data(), nq * 2, hipMemcpyHostToDevice);
    hipMemcpy(d_k, k.data(), nkv * 2, hipMemcpyHostToDevice);
    hipMemcpy(d_v, v.data(), nkv * 2, hipMemcpyHostToDevice);
    hipMemcpy(d_m, tmask.data(), (size_t)n_kv * 4, hipMemcpyHostToDevice);
    hipMemset(d_o, 0, nq * 2);
    strix::kernels::ltx2_attn_masked(d_q, d_k, d_v, d_o, n_q, n_kv, heads, hd, (const float *)d_m, nullptr);
    hipMemcpy(gpu.data(), d_o, nq * 2, hipMemcpyDeviceToHost);
    hipFree(d_q);
    hipFree(d_k);
    hipFree(d_v);
    hipFree(d_o);
    hipFree(d_m);
    cpu_attn_masked(q, k, v, tmask, cpu, n_q, n_kv, heads, hd);
    double se = 0, sg = 0, eg = 0;
    for (size_t i = 0; i < nq; ++i) {
        double a = strix::bf16_bits_to_f32(gpu[i]), b = strix::bf16_bits_to_f32(cpu[i]);
        se += (a - b) * (a - b);
        sg += b * b;
        eg += a * a;
    }
    double l2 = std::sqrt(se) / std::sqrt(sg + 1e-12);
    double dot = 0;
    for (size_t i = 0; i < nq; ++i)
        dot += (double)strix::bf16_bits_to_f32(gpu[i]) * strix::bf16_bits_to_f32(cpu[i]);
    double cos = dot / (std::sqrt(eg) * std::sqrt(sg) + 1e-12);
    const bool pass = l2 < 1e-2 && cos > 0.999;
    std::printf("  %s  n_q=%lld n_kv=%lld heads=%lld hd=%lld mask=%d  l2=%.6f cos=%.8f  [%s]\n", name,
                (long long)n_q, (long long)n_kv, (long long)heads, (long long)hd, (int)use_mask, l2, cos,
                pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    std::printf("test_ltx2_attn: ltx2_attn_scalar CPU-vs-GPU\n");
    std::mt19937 rng(20261225);
    int fails = 0;
    // connector audio geometry (the failing case), a few magnitude ranges
    fails += check("connector-audio", 256, 256, 32, 64, rng, -1.0f, 1.0f);
    fails += check("connector-audio-wide", 256, 256, 32, 64, rng, -4.0f, 4.0f);
    // small / other geometries
    fails += check("tiny", 4, 4, 2, 64, rng, -1.0f, 1.0f);
    fails += check("hd32", 64, 64, 8, 32, rng, -1.0f, 1.0f);
    fails += check("hd16", 32, 32, 4, 16, rng, -1.0f, 1.0f);
    fails += check("cross-attn", 121, 256, 32, 64, rng, -1.0f, 1.0f);
    // isolation: single key (output must equal v[0] exactly) and two keys
    fails += check("single-key", 1, 1, 1, 64, rng, -1.0f, 1.0f);
    fails += check("two-key", 1, 2, 1, 64, rng, -1.0f, 1.0f);
    fails += check("two-key-hd2", 1, 2, 1, 2, rng, -1.0f, 1.0f);
    // masked kernel (k_attn_masked, used by the DiT): hd=64 and hd=128, with and without a pad mask
    fails += check_masked("masked-hd64", 64, 64, 8, 64, rng, -1.0f, 1.0f, false);
    fails += check_masked("masked-hd64-pad", 64, 64, 8, 64, rng, -1.0f, 1.0f, true);
    fails += check_masked("masked-hd128", 32, 48, 4, 128, rng, -1.0f, 1.0f, false);
    fails += check_masked("masked-hd128-pad", 32, 48, 4, 128, rng, -1.0f, 1.0f, true);
    std::printf("test_ltx2_attn: %s\n", fails ? "FAILURES" : "all PASS");
    return fails ? 1 : 0;
}
