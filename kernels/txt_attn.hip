#include "kernels/txt_attn.hpp"

#include "common/check.hpp"
#include "kernels/math_utils.hpp"
#include "kernels/rope_math.hpp"

#include <hip/hip_runtime.h>

namespace strix::kernels {
namespace {

// One thread per rotary pair (row, head, j): load the pair, rotate it by the token's angle, store.
// The pair's two halves live D/2 apart inside the head (rotate-half), exactly as rope_math documents.
template <typename T>
__global__ void rope_apply_half_kernel(const T *x, T *out, const float *inv_freq, int64_t rows, int64_t heads,
                                       int64_t D, int64_t pos0) {
    constexpr bool kBF16 = sizeof(T) == 2;
    const int64_t D2 = D / 2;
    const int64_t total = rows * heads * D2;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t j = idx % D2;
        const int64_t head = (idx / D2) % heads;
        const int64_t row = idx / (D2 * heads);
        const int64_t base = row * heads * D + head * D;
        float c, s;
        rope_math::cos_sin<kBF16>(pos0 + row, inv_freq[j], 1.0f, c, s);
        const float x0 = load(x, base + j);
        const float x1 = load(x, base + j + D2);
        float y0, y1;
        rope_math::rotate<kBF16>(x0, x1, c, s, y0, y1);
        store(out, base + j, y0);
        store(out, base + j + D2, y1);
    }
}

// One thread per output element: out[t, h, d] = in[t, h / (Hq/Hk), d]. Plain copy, no math.
template <typename T>
__global__ void kv_repeat_heads_kernel(const T *k, const T *v, T *k_out, T *v_out, int64_t rows, int64_t Hk,
                                       int64_t Hq, int64_t D) {
    const int64_t group = Hq / Hk;
    const int64_t total = rows * Hq * D;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t d = idx % D;
        const int64_t h = (idx / D) % Hq;
        const int64_t row = idx / (D * Hq);
        const int64_t src = row * Hk * D + (h / group) * D + d;
        const int64_t dst = row * Hq * D + h * D + d;
        k_out[dst] = k[src];
        v_out[dst] = v[src];
    }
}

constexpr int kTxtAttnBlock = 256;

unsigned txt_attn_grid(int64_t total) {
    const int64_t need = (total + kTxtAttnBlock - 1) / kTxtAttnBlock;
    return (unsigned)(need < 1 ? 1 : (need > 2147483647LL ? 2147483647LL : need));
}

}  // namespace

void rope_apply_half(const void *x, void *out, const float *inv_freq, int64_t rows, int64_t heads, int64_t D,
                     int64_t pos0, Act act, hipStream_t stream) {
    const char *fn = "rope_apply_half";
    STRIX_CHECK(x != nullptr && out != nullptr && inv_freq != nullptr, fn, ": null pointer");
    STRIX_CHECK(rows >= 1 && heads >= 1 && D >= 2 && D % 2 == 0, fn, ": rows=", rows, " heads=", heads, " D=", D);
    const unsigned grid = txt_attn_grid(rows * heads * (D / 2));
    if (act == Act::F32)
        rope_apply_half_kernel<float><<<grid, kTxtAttnBlock, 0, stream>>>((const float *)x, (float *)out, inv_freq,
                                                                         rows, heads, D, pos0);
    else
        rope_apply_half_kernel<uint16_t><<<grid, kTxtAttnBlock, 0, stream>>>((const uint16_t *)x, (uint16_t *)out,
                                                                            inv_freq, rows, heads, D, pos0);
}

void kv_repeat_heads(const void *k, const void *v, void *k_out, void *v_out, int64_t rows, int64_t Hk, int64_t Hq,
                     int64_t D, Act act, hipStream_t stream) {
    const char *fn = "kv_repeat_heads";
    STRIX_CHECK(k != nullptr && v != nullptr && k_out != nullptr && v_out != nullptr, fn, ": null pointer");
    STRIX_CHECK(rows >= 1 && Hk >= 1 && Hq >= 1 && Hq % Hk == 0, fn, ": Hq=", Hq, " is not a multiple of Hk=", Hk);
    const unsigned grid = txt_attn_grid(rows * Hq * D);
    if (act == Act::F32)
        kv_repeat_heads_kernel<float><<<grid, kTxtAttnBlock, 0, stream>>>((const float *)k, (const float *)v,
                                                                         (float *)k_out, (float *)v_out, rows, Hk, Hq,
                                                                         D);
    else
        kv_repeat_heads_kernel<uint16_t><<<grid, kTxtAttnBlock, 0, stream>>>((const uint16_t *)k,
                                                                            (const uint16_t *)v, (uint16_t *)k_out,
                                                                            (uint16_t *)v_out, rows, Hk, Hq, D);
}

}  // namespace strix::kernels
