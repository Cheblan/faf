// Elementwise + split-rope kernels for the LTX-2.5 joint video+audio DiT. BF16 rows, FP32 math, one
// rounding at the store. Grid-stride loops so any row count works; no fusion beyond the elementwise op
// itself (the GEMMs and attention stay in their own kernels, mirroring runtime/flux2_gen.cpp's call
// pattern of linear -> elementwise -> attention).
//
// The split-rope rotation matches transformers' apply_split_rotary_emb (diffusers LTX-2): with
// r = hd/2, q1 = q[..., :r], q2 = q[..., r:], cos/sin broadcast over the pair axis:
//   out1 = q1 * cos - q2 * sin
//   out2 = q2 * cos + q1 * sin
// computed in FP32 from BF16 inputs.

#include "kernels/ltx2_dit.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/math_utils.hpp"

#include <algorithm>

namespace strix::kernels {

namespace {

constexpr int kThreads = 256;
constexpr int64_t kMaxElems = 1ll << 40;  // far above any real activation; catches a size mix-up

constexpr int64_t kMaxBlocks = 1ll << 20;  // grid-stride covers the rest

int64_t grid_for(int64_t n) {
    return std::max<int64_t>(1, std::min<int64_t>((n + kThreads - 1) / kThreads, kMaxBlocks));
}

__global__ void __launch_bounds__(kThreads) k_mod_ss(const uint16_t *x, const uint16_t *scale,
                                                    const uint16_t *shift, uint16_t *out, int64_t n) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x)
        out[i] = f32_to_bf16_bits(bf16_bits_to_f32(x[i]) * (1.0f + bf16_bits_to_f32(scale[i])) +
                                  bf16_bits_to_f32(shift[i]));
}

__global__ void __launch_bounds__(kThreads) k_mod_ss_col(const uint16_t *x, const uint16_t *scale,
                                                        const uint16_t *shift, uint16_t *out, int64_t n,
                                                        int64_t d) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        int64_t c = i % d;
        out[i] = f32_to_bf16_bits(bf16_bits_to_f32(x[i]) * (1.0f + bf16_bits_to_f32(scale[c])) +
                                  bf16_bits_to_f32(shift[c]));
    }
}

__global__ void __launch_bounds__(kThreads) k_mod_add(const uint16_t *temb, const uint16_t *table,
                                                     uint16_t *out, int64_t n, int64_t td) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x)
        out[i] = f32_to_bf16_bits(bf16_bits_to_f32(temb[i]) + bf16_bits_to_f32(table[i % td]));
}

__global__ void __launch_bounds__(kThreads) k_mod_add2(const uint16_t *emb, const uint16_t *table,
                                                      uint16_t *out, int64_t n, int64_t d, int64_t td) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        int64_t r = i / td;
        int64_t rem = i % td;
        int64_t j = rem % d;
        out[i] = f32_to_bf16_bits(bf16_bits_to_f32(emb[r * d + j]) + bf16_bits_to_f32(table[rem]));
    }
}

__global__ void __launch_bounds__(kThreads) k_qkv_cat(const uint16_t *q, const uint16_t *k,
                                                     const uint16_t *v, uint16_t *out, int64_t rows,
                                                     int64_t d) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < rows * d; i += (int64_t)gridDim.x * blockDim.x) {
        int64_t r = i / d, c = i % d;
        out[r * 3 * d + c] = q[i];
        out[r * 3 * d + d + c] = k[i];
        out[r * 3 * d + 2 * d + c] = v[i];
    }
}

__global__ void __launch_bounds__(256) k_attn_scalar(const uint16_t *q, const uint16_t *k,
                                                     const uint16_t *v, uint16_t *out, int64_t n_q,
                                                     int64_t n_kv, int64_t heads, int64_t hd) {
    // wave64-native: one 64-lane wave per (query row, head); hd <= 64 so each lane holds <= 1 element
    const float scale = rsqrtf((float)hd);
    const int64_t warps = (int64_t)gridDim.x * (blockDim.x >> 6);
    const uint64_t mask = 0xffffffffffffffffull;
    const int64_t lane = threadIdx.x & 63;
    for (int64_t w = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 6; w < n_q * heads; w += warps) {
        const int64_t row = w / heads, h = w % heads;
        const uint16_t *qp = q + (row * heads + h) * hd;
        const int64_t stride = heads * hd;
        const float qv = lane < hd ? bf16_bits_to_f32(qp[lane]) : 0.0f;
        float m = -1e30f, s = 0.0f, o = 0.0f;
        for (int64_t t = 0; t < n_kv; ++t) {
            const uint16_t *kp = k + t * stride + h * hd;
            float dot = lane < hd ? qv * bf16_bits_to_f32(kp[lane]) : 0.0f;
            for (int off = 32; off > 0; off >>= 1) dot += __shfl_xor_sync(mask, dot, off);
            dot *= scale;
            const float mn = fmaxf(m, dot);
            const float corr = (m == -1e30f) ? 0.0f : expf(m - mn);
            const float p = expf(dot - mn);
            s = s * corr + p;
            const uint16_t *vp = v + t * stride + h * hd;
            o = o * corr + p * (lane < hd ? bf16_bits_to_f32(vp[lane]) : 0.0f);
            m = mn;
        }
        if (lane < hd) out[(row * heads + h) * hd + lane] = f32_to_bf16_bits(o / s);
    }
}

// Masked variant of k_attn_scalar: tmask [n_kv] fp32, 0 = pad (excluded from the softmax); hd <= 128
// (two elements per lane). tmask may be null (plain attention).
__global__ void __launch_bounds__(256) k_attn_masked(const uint16_t *q, const uint16_t *k,
                                                     const uint16_t *v, uint16_t *out, int64_t n_q,
                                                     int64_t n_kv, int64_t heads, int64_t hd,
                                                     const float *tmask) {
    const float scale = rsqrtf((float)hd);
    const int64_t warps = (int64_t)gridDim.x * (blockDim.x >> 6);
    const uint64_t mask = 0xffffffffffffffffull;
    const int64_t lane = threadIdx.x & 63;
    for (int64_t w = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 6; w < n_q * heads; w += warps) {
        const int64_t row = w / heads, h = w % heads;
        const uint16_t *qp = q + (row * heads + h) * hd;
        const int64_t stride = heads * hd;
        const float qv0 = lane < hd ? bf16_bits_to_f32(qp[lane]) : 0.0f;
        const float qv1 = (64 + lane) < hd ? bf16_bits_to_f32(qp[64 + lane]) : 0.0f;
        float m = -1e30f, s = 0.0f, o0 = 0.0f, o1 = 0.0f;
        for (int64_t t = 0; t < n_kv; ++t) {
            if (tmask != nullptr && tmask[t] == 0.0f) continue;
            const uint16_t *kp = k + t * stride + h * hd;
            float dot = (lane < hd ? qv0 * bf16_bits_to_f32(kp[lane]) : 0.0f) +
                        ((64 + lane) < hd ? qv1 * bf16_bits_to_f32(kp[64 + lane]) : 0.0f);
            for (int off = 32; off > 0; off >>= 1) dot += __shfl_xor_sync(mask, dot, off);
            dot *= scale;
            const float mn = fmaxf(m, dot);
            const float corr = (m == -1e30f) ? 0.0f : expf(m - mn);
            const float p = expf(dot - mn);
            s = s * corr + p;
            const uint16_t *vp = v + t * stride + h * hd;
            o0 = o0 * corr + p * (lane < hd ? bf16_bits_to_f32(vp[lane]) : 0.0f);
            o1 = o1 * corr + p * ((64 + lane) < hd ? bf16_bits_to_f32(vp[64 + lane]) : 0.0f);
            m = mn;
        }
        if (s == 0.0f) {
            if (lane < hd) out[(row * heads + h) * hd + lane] = 0;
            if ((64 + lane) < hd) out[(row * heads + h) * hd + 64 + lane] = 0;
            continue;
        }
        if (lane < hd) out[(row * heads + h) * hd + lane] = f32_to_bf16_bits(o0 / s);
        if ((64 + lane) < hd) out[(row * heads + h) * hd + 64 + lane] = f32_to_bf16_bits(o1 / s);
    }
}

__global__ void __launch_bounds__(kThreads) k_add_scaled(const uint16_t *x, const uint16_t *y,
                                                        const uint16_t *g, uint16_t *out, int64_t n) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x)
        out[i] = f32_to_bf16_bits(bf16_bits_to_f32(x[i]) + bf16_bits_to_f32(y[i]) * bf16_bits_to_f32(g[i]));
}

__global__ void __launch_bounds__(kThreads) k_add_scaled_row(const uint16_t *x, const uint16_t *y,
                                                            const uint16_t *g, uint16_t *out, int64_t rows,
                                                            int64_t d) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < rows * d; i += (int64_t)gridDim.x * blockDim.x) {
        float gv = bf16_bits_to_f32(g[i / d]);
        out[i] = f32_to_bf16_bits(bf16_bits_to_f32(x[i]) + bf16_bits_to_f32(y[i]) * gv);
    }
}

// g is a single [d] row broadcast over all n elements (uniform adaLN gate rows).
__global__ void __launch_bounds__(kThreads) k_add_scaled_col(const uint16_t *x, const uint16_t *y,
                                                             const uint16_t *g, uint16_t *out, int64_t n,
                                                             int64_t d) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x)
        out[i] = f32_to_bf16_bits(bf16_bits_to_f32(x[i]) +
                                  bf16_bits_to_f32(y[i]) * bf16_bits_to_f32(g[i % d]));
}

__global__ void __launch_bounds__(kThreads) k_row_add(const uint16_t *a, const uint16_t *b, uint16_t *out,
                                                      int64_t n) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x)
        out[i] = f32_to_bf16_bits(bf16_bits_to_f32(a[i]) + bf16_bits_to_f32(b[i]));
}

__global__ void __launch_bounds__(kThreads) k_add(const uint16_t *a, const uint16_t *b, uint16_t *out, int64_t n) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x)
        out[i] = f32_to_bf16_bits(bf16_bits_to_f32(a[i]) + bf16_bits_to_f32(b[i]));
}

__global__ void __launch_bounds__(kThreads) k_head_gate(const uint16_t *x, const uint16_t *gate, uint16_t *out,
                                                        int64_t rows, int64_t heads, int64_t hd) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < rows * heads * hd;
         i += (int64_t)gridDim.x * blockDim.x) {
        int64_t row = i / (heads * hd);
        int64_t head = (i / hd) % heads;
        float gv = bf16_bits_to_f32(gate[row * heads + head]);
        float g = 2.0f / (1.0f + expf(-gv));
        out[i] = f32_to_bf16_bits(bf16_bits_to_f32(x[i]) * g);
    }
}

__global__ void __launch_bounds__(kThreads) k_rope_split(const uint16_t *q, const float *cos, const float *sin,
                                                         uint16_t *out, int64_t rows, int64_t heads, int64_t hd) {
    int64_t r = hd / 2;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < rows * heads * r;
         i += (int64_t)gridDim.x * blockDim.x) {
        int64_t row = i / (heads * r);
        int64_t rem = i % (heads * r);
        int64_t head = rem / r;
        int64_t j = rem % r;
        int64_t base = row * heads * hd + head * hd;
        float q1 = bf16_bits_to_f32(q[base + j]);
        float q2 = bf16_bits_to_f32(q[base + r + j]);
        int64_t cbase = (row * heads + head) * r + j;
        float c = cos[cbase], s = sin[cbase];
        out[base + j] = f32_to_bf16_bits(q1 * c - q2 * s);
        out[base + r + j] = f32_to_bf16_bits(q2 * c + q1 * s);
    }
}

// Upsampler pixel shuffle (channel-to-space + temporal crop), channels-last. x [T, H, W, Cp*st*sh*sw]
// -> out [T*st-(st-1), H*sh, W*sw, Cp]:
//   out[f, h*sh+ih, w*sw+iw, c'] = x[t, h, w, c'*(st*sh*sw) + it*(sh*sw) + ih*sw + iw]
// with f = t*st + it - (st-1)  (t = (f+st-1)/st, it = (f+st-1)%st). Mirrors LTX2VideoUpsampler3d's
// reshape/permute/flatten + [:, :, st-1:] crop.
__global__ void __launch_bounds__(kThreads) k_up_shuffle(const uint16_t *x, uint16_t *out, int64_t T, int64_t H,
                                                         int64_t W, int64_t Cp, int64_t st, int64_t sh, int64_t sw) {
    const int64_t S = st * sh * sw;
    const int64_t Tout = T * st - (st - 1), Hout = H * sh, Wout = W * sw;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < Tout * Hout * Wout * Cp;
         i += (int64_t)gridDim.x * blockDim.x) {
        const int64_t cp = i % Cp;
        const int64_t ww = (i / Cp) % Wout;
        const int64_t hh = (i / (Cp * Wout)) % Hout;
        const int64_t f = i / (Cp * Wout * Hout);
        const int64_t fs = f + st - 1;
        const int64_t t = fs / st, it = fs % st;
        const int64_t h = hh / sh, ih = hh % sh;
        const int64_t w = ww / sw, iw = ww % sw;
        const int64_t oc = cp * S + it * (sh * sw) + ih * sw + iw;
        out[i] = x[((t * H + h) * W + w) * (Cp * S) + oc];
    }
}

}  // namespace

void ltx2_mod_ss(const void *x, const void *scale, const void *shift, void *out, int64_t n, Act act,
                 hipStream_t stream) {
    STRIX_CHECK(x != nullptr && scale != nullptr && shift != nullptr && out != nullptr, "ltx2_mod_ss: null pointer");
    STRIX_CHECK(n >= 1 && n <= kMaxElems, "ltx2_mod_ss: n = ", n);
    STRIX_CHECK(act == Act::BF16, "ltx2_mod_ss: activation dtype must be BF16, got ", (int)act);
    const int64_t blocks = grid_for(n);
    k_mod_ss<<<blocks, kThreads, 0, stream>>>((const uint16_t *)x, (const uint16_t *)scale,
                                              (const uint16_t *)shift, (uint16_t *)out, n);
    STRIX_HIP_CHECK_LAUNCH("ltx2_mod_ss", act_name(act), " n=", n);
}

void ltx2_mod_ss_col(const void *x, const void *scale, const void *shift, void *out, int64_t n, int64_t d, Act act,
                     hipStream_t stream) {
    STRIX_CHECK(x != nullptr && scale != nullptr && shift != nullptr && out != nullptr,
                "ltx2_mod_ss_col: null pointer");
    STRIX_CHECK(n >= 1 && d >= 1 && n <= kMaxElems, "ltx2_mod_ss_col: n = ", n, " d = ", d);
    STRIX_CHECK(act == Act::BF16, "ltx2_mod_ss_col: activation dtype must be BF16, got ", (int)act);
    const int64_t blocks = grid_for(n);
    k_mod_ss_col<<<blocks, kThreads, 0, stream>>>((const uint16_t *)x, (const uint16_t *)scale,
                                                  (const uint16_t *)shift, (uint16_t *)out, n, d);
    STRIX_HIP_CHECK_LAUNCH("ltx2_mod_ss_col", act_name(act), " n=", n, " d=", d);
}

void ltx2_mod_add(const void *temb, const void *table, void *out, int64_t rows, int64_t n, int64_t d, Act act,
                  hipStream_t stream) {
    STRIX_CHECK(temb != nullptr && table != nullptr && out != nullptr, "ltx2_mod_add: null pointer");
    STRIX_CHECK(rows >= 1 && n >= 1 && d >= 1 && rows * n * d <= kMaxElems, "ltx2_mod_add: rows=", rows,
                " n=", n, " d=", d);
    STRIX_CHECK(act == Act::BF16, "ltx2_mod_add: activation dtype must be BF16, got ", (int)act);
    const int64_t cnt = rows * n * d;
    const int64_t blocks = grid_for(cnt);
    k_mod_add<<<blocks, kThreads, 0, stream>>>((const uint16_t *)temb, (const uint16_t *)table, (uint16_t *)out,
                                               cnt, n * d);
    STRIX_HIP_CHECK_LAUNCH("ltx2_mod_add", act_name(act), " rows=", rows, " n=", n, " d=", d);
}

void ltx2_mod_add2(const void *emb, const void *table, void *out, int64_t rows, int64_t n, int64_t d, Act act,
                   hipStream_t stream) {
    STRIX_CHECK(emb != nullptr && table != nullptr && out != nullptr, "ltx2_mod_add2: null pointer");
    STRIX_CHECK(rows >= 1 && n >= 1 && d >= 1 && rows * n * d <= kMaxElems, "ltx2_mod_add2: rows=", rows,
                " n=", n, " d=", d);
    STRIX_CHECK(act == Act::BF16, "ltx2_mod_add2: activation dtype must be BF16, got ", (int)act);
    const int64_t cnt = rows * n * d;
    const int64_t blocks = grid_for(cnt);
    k_mod_add2<<<blocks, kThreads, 0, stream>>>((const uint16_t *)emb, (const uint16_t *)table, (uint16_t *)out,
                                                cnt, d, n * d);
    STRIX_HIP_CHECK_LAUNCH("ltx2_mod_add2", act_name(act), " rows=", rows, " n=", n, " d=", d);
}

void ltx2_qkv_cat(const void *q, const void *k, const void *v, void *out, int64_t rows, int64_t d, Act act,
                  hipStream_t stream) {
    STRIX_CHECK(q != nullptr && k != nullptr && v != nullptr && out != nullptr, "ltx2_qkv_cat: null pointer");
    STRIX_CHECK(rows >= 1 && d >= 1 && rows * d <= kMaxElems, "ltx2_qkv_cat: rows=", rows, " d=", d);
    STRIX_CHECK(act == Act::BF16, "ltx2_qkv_cat: activation dtype must be BF16, got ", (int)act);
    const int64_t blocks = grid_for(rows * d);
    k_qkv_cat<<<blocks, kThreads, 0, stream>>>((const uint16_t *)q, (const uint16_t *)k, (const uint16_t *)v,
                                               (uint16_t *)out, rows, d);
    STRIX_HIP_CHECK_LAUNCH("ltx2_qkv_cat", act_name(act), " rows=", rows, " d=", d);
}

void ltx2_attn_scalar(const void *q, const void *k, const void *v, void *out, int64_t n_q, int64_t n_kv,
                      int64_t heads, int64_t hd, hipStream_t stream) {
    STRIX_CHECK(q != nullptr && k != nullptr && v != nullptr && out != nullptr, "ltx2_attn_scalar: null pointer");
    STRIX_CHECK(n_q >= 1 && n_kv >= 1 && heads >= 1 && hd >= 2 && hd <= 64 && hd % 2 == 0,
                "ltx2_attn_scalar: n_q=", n_q, " n_kv=", n_kv, " heads=", heads, " hd=", hd);
    const int64_t warps = n_q * heads;
    const int64_t blocks = std::max<int64_t>(1, std::min<int64_t>((warps + 3) / 4, 8192));  // 4 waves per block
    k_attn_scalar<<<blocks, 256, 0, stream>>>((const uint16_t *)q, (const uint16_t *)k, (const uint16_t *)v,
                                              (uint16_t *)out, n_q, n_kv, heads, hd);
    STRIX_HIP_CHECK_LAUNCH("ltx2_attn_scalar", " n_q=", n_q, " n_kv=", n_kv, " heads=", heads, " hd=", hd);
}

void ltx2_attn_masked(const void *q, const void *k, const void *v, void *out, int64_t n_q, int64_t n_kv,
                      int64_t heads, int64_t hd, const float *tmask, hipStream_t stream) {
    STRIX_CHECK(q != nullptr && k != nullptr && v != nullptr && out != nullptr, "ltx2_attn_masked: null pointer");
    STRIX_CHECK(n_q >= 1 && n_kv >= 1 && heads >= 1 && hd >= 2 && hd <= 128 && hd % 2 == 0,
                "ltx2_attn_masked: n_q=", n_q, " n_kv=", n_kv, " heads=", heads, " hd=", hd);
    const int64_t warps = n_q * heads;
    const int64_t blocks = std::max<int64_t>(1, std::min<int64_t>((warps + 3) / 4, 8192));  // 4 waves per block
    k_attn_masked<<<blocks, 256, 0, stream>>>((const uint16_t *)q, (const uint16_t *)k, (const uint16_t *)v,
                                              (uint16_t *)out, n_q, n_kv, heads, hd, tmask);
    STRIX_HIP_CHECK_LAUNCH("ltx2_attn_masked", " n_q=", n_q, " n_kv=", n_kv, " heads=", heads, " hd=", hd);
}

void ltx2_add_scaled(const void *x, const void *y, const void *g, void *out, int64_t n, Act act,
                     hipStream_t stream) {
    STRIX_CHECK(x != nullptr && y != nullptr && g != nullptr && out != nullptr, "ltx2_add_scaled: null pointer");
    STRIX_CHECK(n >= 1 && n <= kMaxElems, "ltx2_add_scaled: n = ", n);
    STRIX_CHECK(act == Act::BF16, "ltx2_add_scaled: activation dtype must be BF16, got ", (int)act);
    const int64_t blocks = grid_for(n);
    k_add_scaled<<<blocks, kThreads, 0, stream>>>((const uint16_t *)x, (const uint16_t *)y,
                                                  (const uint16_t *)g, (uint16_t *)out, n);
    STRIX_HIP_CHECK_LAUNCH("ltx2_add_scaled", act_name(act), " n=", n);
}

void ltx2_add_scaled_col(const void *x, const void *y, const void *g, void *out, int64_t n, int64_t d, Act act,
                         hipStream_t stream) {
    STRIX_CHECK(x != nullptr && y != nullptr && g != nullptr && out != nullptr, "ltx2_add_scaled_col: null pointer");
    STRIX_CHECK(n >= 1 && d >= 1 && n <= kMaxElems, "ltx2_add_scaled_col: n = ", n, " d = ", d);
    STRIX_CHECK(act == Act::BF16, "ltx2_add_scaled_col: activation dtype must be BF16, got ", (int)act);
    const int64_t blocks = grid_for(n);
    k_add_scaled_col<<<blocks, kThreads, 0, stream>>>((const uint16_t *)x, (const uint16_t *)y,
                                                      (const uint16_t *)g, (uint16_t *)out, n, d);
    STRIX_HIP_CHECK_LAUNCH("ltx2_add_scaled_col", act_name(act), " n=", n, " d=", d);
}

void ltx2_row_add(const void *a, const void *b, void *out, int64_t n, Act act, hipStream_t stream) {
    STRIX_CHECK(a != nullptr && b != nullptr && out != nullptr, "ltx2_row_add: null pointer");
    STRIX_CHECK(n >= 1 && n <= kMaxElems, "ltx2_row_add: n = ", n);
    STRIX_CHECK(act == Act::BF16, "ltx2_row_add: activation dtype must be BF16, got ", (int)act);
    const int64_t blocks = grid_for(n);
    k_row_add<<<blocks, kThreads, 0, stream>>>((const uint16_t *)a, (const uint16_t *)b, (uint16_t *)out, n);
    STRIX_HIP_CHECK_LAUNCH("ltx2_row_add", act_name(act), " n=", n);
}

void ltx2_add_scaled_row(const void *x, const void *y, const void *g, void *out, int64_t rows, int64_t d, Act act,
                         hipStream_t stream) {
    STRIX_CHECK(x != nullptr && y != nullptr && g != nullptr && out != nullptr, "ltx2_add_scaled_row: null pointer");
    STRIX_CHECK(rows >= 1 && d >= 1 && rows * d <= kMaxElems, "ltx2_add_scaled_row: rows=", rows, " d=", d);
    STRIX_CHECK(act == Act::BF16, "ltx2_add_scaled_row: activation dtype must be BF16, got ", (int)act);
    const int64_t n = rows * d;
    const int64_t blocks = grid_for(n);
    k_add_scaled_row<<<blocks, kThreads, 0, stream>>>((const uint16_t *)x, (const uint16_t *)y,
                                                      (const uint16_t *)g, (uint16_t *)out, rows, d);
    STRIX_HIP_CHECK_LAUNCH("ltx2_add_scaled_row", act_name(act), " rows=", rows, " d=", d);
}

void ltx2_add(const void *a, const void *b, void *out, int64_t n, Act act, hipStream_t stream) {
    STRIX_CHECK(a != nullptr && b != nullptr && out != nullptr, "ltx2_add: null pointer");
    STRIX_CHECK(n >= 1 && n <= kMaxElems, "ltx2_add: n = ", n);
    STRIX_CHECK(act == Act::BF16, "ltx2_add: activation dtype must be BF16, got ", (int)act);
    const int64_t blocks = grid_for(n);
    k_add<<<blocks, kThreads, 0, stream>>>((const uint16_t *)a, (const uint16_t *)b, (uint16_t *)out, n);
    STRIX_HIP_CHECK_LAUNCH("ltx2_add", act_name(act), " n=", n);
}

void ltx2_head_gate(const void *x, const void *gate, void *out, int64_t rows, int64_t heads, int64_t hd, Act act,
                    hipStream_t stream) {
    STRIX_CHECK(x != nullptr && gate != nullptr && out != nullptr, "ltx2_head_gate: null pointer");
    STRIX_CHECK(rows >= 1 && heads >= 1 && hd >= 2 && rows * heads * hd <= kMaxElems,
                "ltx2_head_gate: rows=", rows, " heads=", heads, " hd=", hd);
    STRIX_CHECK(act == Act::BF16, "ltx2_head_gate: activation dtype must be BF16, got ", (int)act);
    const int64_t n = rows * heads * hd;
    const int64_t blocks = grid_for(n);
    k_head_gate<<<blocks, kThreads, 0, stream>>>((const uint16_t *)x, (const uint16_t *)gate, (uint16_t *)out,
                                                 rows, heads, hd);
    STRIX_HIP_CHECK_LAUNCH("ltx2_head_gate", act_name(act), " rows=", rows, " heads=", heads, " hd=", hd);
}

void ltx2_rope_split(const void *q, const float *cos, const float *sin, void *out, int64_t rows, int64_t heads,
                     int64_t hd, Act act, hipStream_t stream) {
    STRIX_CHECK(q != nullptr && cos != nullptr && sin != nullptr && out != nullptr, "ltx2_rope_split: null pointer");
    STRIX_CHECK(rows >= 1 && heads >= 1 && hd >= 2 && hd % 2 == 0, "ltx2_rope_split: rows=", rows,
                " heads=", heads, " hd=", hd);
    STRIX_CHECK(act == Act::BF16, "ltx2_rope_split: activation dtype must be BF16, got ", (int)act);
    const int64_t n = rows * heads * (hd / 2);
    const int64_t blocks = grid_for(n);
    k_rope_split<<<blocks, kThreads, 0, stream>>>((const uint16_t *)q, cos, sin, (uint16_t *)out, rows, heads, hd);
    STRIX_HIP_CHECK_LAUNCH("ltx2_rope_split", act_name(act), " rows=", rows, " heads=", heads, " hd=", hd);
}

void ltx2_up_shuffle(const void *x, void *out, int64_t T, int64_t H, int64_t W, int64_t Cp, int64_t st, int64_t sh,
                     int64_t sw, Act act, hipStream_t stream) {
    STRIX_CHECK(x != nullptr && out != nullptr, "ltx2_up_shuffle: null pointer");
    STRIX_CHECK(T >= 1 && H >= 1 && W >= 1 && Cp >= 1 && st >= 1 && sh >= 1 && sw >= 1,
                "ltx2_up_shuffle: T=", T, " H=", H, " W=", W, " Cp=", Cp, " st=", st, " sh=", sh, " sw=", sw);
    STRIX_CHECK(act == Act::BF16, "ltx2_up_shuffle: activation dtype must be BF16, got ", (int)act);
    const int64_t n = (T * st - (st - 1)) * (H * sh) * (W * sw) * Cp;
    const int64_t blocks = grid_for(n);
    k_up_shuffle<<<blocks, kThreads, 0, stream>>>((const uint16_t *)x, (uint16_t *)out, T, H, W, Cp, st, sh, sw);
    STRIX_HIP_CHECK_LAUNCH("ltx2_up_shuffle", act_name(act), " T=", T, " H=", H, " W=", W);
}

}  // namespace strix::kernels
