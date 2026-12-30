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
                                                        int64_t d, int64_t stride) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        int64_t c = i % d;
        // stride=0 -> single [d] row broadcast over all rows (uniform temb); stride>0 -> per-token
        // row of a [rows, stride] adaLN param buffer (per-token timestep, e.g. I2V frame-0 pinning).
        int64_t si = (i / d) * stride + c;
        out[i] = f32_to_bf16_bits(bf16_bits_to_f32(x[i]) * (1.0f + bf16_bits_to_f32(scale[si])) +
                                  bf16_bits_to_f32(shift[si]));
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

__global__ void __launch_bounds__(kThreads) k_bcast_row(const uint16_t *in, uint16_t *out, int64_t n,
                                                        int64_t total) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (int64_t)gridDim.x * blockDim.x)
        out[i] = in[i % n];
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
    // wave32-native: one 32-lane wave per (query row, head); hd <= 64 so each lane holds <= 2 elements
    // (lane and lane+32). 32-lane butterfly reduction (off 16..1).
    const float scale = rsqrtf((float)hd);
    const int64_t warps = (int64_t)gridDim.x * (blockDim.x >> 5);
    const uint64_t mask = 0xffffffffffffffffull;
    const int64_t lane = threadIdx.x & 31;
    for (int64_t w = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5; w < n_q * heads; w += warps) {
        const int64_t row = w / heads, h = w % heads;
        const uint16_t *qp = q + (row * heads + h) * hd;
        const int64_t stride = heads * hd;
        const float qv0 = lane < hd ? bf16_bits_to_f32(qp[lane]) : 0.0f;
        const float qv1 = (32 + lane) < hd ? bf16_bits_to_f32(qp[32 + lane]) : 0.0f;
        float m = -1e30f, s = 0.0f, o0 = 0.0f, o1 = 0.0f;
        for (int64_t t = 0; t < n_kv; ++t) {
            const uint16_t *kp = k + t * stride + h * hd;
            float dot = (lane < hd ? qv0 * bf16_bits_to_f32(kp[lane]) : 0.0f) +
                        ((32 + lane) < hd ? qv1 * bf16_bits_to_f32(kp[32 + lane]) : 0.0f);
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(mask, dot, off);
            dot *= scale;
            const float mn = fmaxf(m, dot);
            const float corr = (m == -1e30f) ? 0.0f : expf(m - mn);
            const float p = expf(dot - mn);
            s = s * corr + p;
            const uint16_t *vp = v + t * stride + h * hd;
            o0 = o0 * corr + p * (lane < hd ? bf16_bits_to_f32(vp[lane]) : 0.0f);
            o1 = o1 * corr + p * ((32 + lane) < hd ? bf16_bits_to_f32(vp[32 + lane]) : 0.0f);
            m = mn;
        }
        if (lane < hd) out[(row * heads + h) * hd + lane] = f32_to_bf16_bits(o0 / s);
        if ((32 + lane) < hd) out[(row * heads + h) * hd + 32 + lane] = f32_to_bf16_bits(o1 / s);
    }
}

// Masked variant of k_attn_scalar: tmask [n_kv] fp32, 0 = pad (excluded from the softmax); hd <= 128
// (four elements per lane on wave32: lane, lane+32, lane+64, lane+96). tmask may be null (plain
// attention). 32-lane butterfly reduction (off 16..1).
__global__ void __launch_bounds__(256) k_attn_masked(const uint16_t *q, const uint16_t *k,
                                                     const uint16_t *v, uint16_t *out, int64_t n_q,
                                                     int64_t n_kv, int64_t heads, int64_t hd,
                                                     const float *tmask) {
    const float scale = rsqrtf((float)hd);
    const int64_t warps = (int64_t)gridDim.x * (blockDim.x >> 5);
    const uint64_t mask = 0xffffffffffffffffull;
    const int64_t lane = threadIdx.x & 31;
    for (int64_t w = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5; w < n_q * heads; w += warps) {
        const int64_t row = w / heads, h = w % heads;
        const uint16_t *qp = q + (row * heads + h) * hd;
        const int64_t stride = heads * hd;
        const float qv0 = lane < hd ? bf16_bits_to_f32(qp[lane]) : 0.0f;
        const float qv1 = (32 + lane) < hd ? bf16_bits_to_f32(qp[32 + lane]) : 0.0f;
        const float qv2 = (64 + lane) < hd ? bf16_bits_to_f32(qp[64 + lane]) : 0.0f;
        const float qv3 = (96 + lane) < hd ? bf16_bits_to_f32(qp[96 + lane]) : 0.0f;
        float m = -1e30f, s = 0.0f, o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        for (int64_t t = 0; t < n_kv; ++t) {
            if (tmask != nullptr && tmask[t] == 0.0f) continue;
            const uint16_t *kp = k + t * stride + h * hd;
            float dot = (lane < hd ? qv0 * bf16_bits_to_f32(kp[lane]) : 0.0f) +
                        ((32 + lane) < hd ? qv1 * bf16_bits_to_f32(kp[32 + lane]) : 0.0f) +
                        ((64 + lane) < hd ? qv2 * bf16_bits_to_f32(kp[64 + lane]) : 0.0f) +
                        ((96 + lane) < hd ? qv3 * bf16_bits_to_f32(kp[96 + lane]) : 0.0f);
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(mask, dot, off);
            dot *= scale;
            const float mn = fmaxf(m, dot);
            const float corr = (m == -1e30f) ? 0.0f : expf(m - mn);
            const float p = expf(dot - mn);
            s = s * corr + p;
            const uint16_t *vp = v + t * stride + h * hd;
            o0 = o0 * corr + p * (lane < hd ? bf16_bits_to_f32(vp[lane]) : 0.0f);
            o1 = o1 * corr + p * ((32 + lane) < hd ? bf16_bits_to_f32(vp[32 + lane]) : 0.0f);
            o2 = o2 * corr + p * ((64 + lane) < hd ? bf16_bits_to_f32(vp[64 + lane]) : 0.0f);
            o3 = o3 * corr + p * ((96 + lane) < hd ? bf16_bits_to_f32(vp[96 + lane]) : 0.0f);
            m = mn;
        }
        if (s == 0.0f) {
            if (lane < hd) out[(row * heads + h) * hd + lane] = 0;
            if ((32 + lane) < hd) out[(row * heads + h) * hd + 32 + lane] = 0;
            if ((64 + lane) < hd) out[(row * heads + h) * hd + 64 + lane] = 0;
            if ((96 + lane) < hd) out[(row * heads + h) * hd + 96 + lane] = 0;
            continue;
        }
        if (lane < hd) out[(row * heads + h) * hd + lane] = f32_to_bf16_bits(o0 / s);
        if ((32 + lane) < hd) out[(row * heads + h) * hd + 32 + lane] = f32_to_bf16_bits(o1 / s);
        if ((64 + lane) < hd) out[(row * heads + h) * hd + 64 + lane] = f32_to_bf16_bits(o2 / s);
        if ((96 + lane) < hd) out[(row * heads + h) * hd + 96 + lane] = f32_to_bf16_bits(o3 / s);
    }
}

// Generic CAUSAL MHA attention for wide head dims (the Gemma4 text encoder uses hd=256/512, too
// wide for the WMMA tiling's LDS budget). Wave32-native: one 32-lane wave per (query row, head);
// each lane holds E=head_dim/32 elements of the head dim (lane, lane+32, ..., lane+32*(E-1)).
// Causal: query row r attends to keys t <= r. BF16 in/out, FP32 online-softmax accumulate.
// q/k/v/out are [n_q, heads*hd] / [n_kv, heads*hd] with row strides q_ts/k_ts/v_ts/o_ts.
template <int E>
__global__ void __launch_bounds__(256) k_attn_causal_wide(const uint16_t *q, const uint16_t *k,
                                                          const uint16_t *v, uint16_t *out, int64_t n_q,
                                                          int64_t n_kv, int64_t heads, int64_t hd, int64_t q_ts,
                                                          int64_t k_ts, int64_t v_ts, int64_t o_ts, float scale) {
    const int64_t warps = (int64_t)gridDim.x * (blockDim.x >> 5);
    const uint64_t mask = 0xffffffffffffffffull;
    const int64_t lane = threadIdx.x & 31;
    for (int64_t w = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5; w < n_q * heads; w += warps) {
        const int64_t row = w / heads, h = w % heads;
        const uint16_t *qp = q + row * q_ts + h * hd;
        float qv[E];
#pragma unroll
        for (int e = 0; e < E; ++e) qv[e] = (32 * e + lane) < hd ? bf16_bits_to_f32(qp[32 * e + lane]) : 0.0f;
        float m = -1e30f, s = 0.0f, o[E];
#pragma unroll
        for (int e = 0; e < E; ++e) o[e] = 0.0f;
        const int64_t tmax = row < n_kv ? row : n_kv - 1;  // causal: keys 0..min(row, n_kv-1)
        for (int64_t t = 0; t <= tmax; ++t) {
            const uint16_t *kp = k + t * k_ts + h * hd;
            float dot = 0.0f;
#pragma unroll
            for (int e = 0; e < E; ++e)
                dot += (32 * e + lane) < hd ? qv[e] * bf16_bits_to_f32(kp[32 * e + lane]) : 0.0f;
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(mask, dot, off);
            dot *= scale;
            const float mn = fmaxf(m, dot);
            const float corr = (m == -1e30f) ? 0.0f : expf(m - mn);
            const float p = expf(dot - mn);
            s = s * corr + p;
            const uint16_t *vp = v + t * v_ts + h * hd;
#pragma unroll
            for (int e = 0; e < E; ++e)
                o[e] = o[e] * corr + p * ((32 * e + lane) < hd ? bf16_bits_to_f32(vp[32 * e + lane]) : 0.0f);
            m = mn;
        }
        uint16_t *op = out + row * o_ts + h * hd;
        if (s == 0.0f) {
#pragma unroll
            for (int e = 0; e < E; ++e)
                if ((32 * e + lane) < hd) op[32 * e + lane] = 0;
            continue;
        }
#pragma unroll
        for (int e = 0; e < E; ++e)
            if ((32 * e + lane) < hd) op[32 * e + lane] = f32_to_bf16_bits(o[e] / s);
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
                                                             int64_t d, int64_t stride) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        int64_t gi = (i / d) * stride + (i % d);  // stride=0 -> single [d] row; else per-token row
        out[i] = f32_to_bf16_bits(bf16_bits_to_f32(x[i]) + bf16_bits_to_f32(y[i]) * bf16_bits_to_f32(g[gi]));
    }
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

// ---- LTX-2.5 VAE encoder kernels (runtime/ltx2_vae's encode) ----

// Patchify p x p (p_t = 1): channels-last fp32 image [H, W, 3] -> channels-last BF16 patches
// [H/p, W/p, 3*p*p]. Channel order (c, pw, ph) = diffusers' permute(0,1,3,7,5,2,4,6).flatten(1,4):
// out[(hh*Wp + ww)*(3*p*p) + c*p*p + pw*p + ph] = x[((hh*p+ph)*W + (ww*p+pw))*3 + c].
__global__ void __launch_bounds__(kThreads) k_patchify(const float *x, uint16_t *out, int64_t H, int64_t W,
                                                       int64_t p) {
    const int64_t Hp = H / p, Wp = W / p, C = 3, p2 = p * p;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < Hp * Wp * C * p2;
         i += (int64_t)gridDim.x * blockDim.x) {
        const int64_t ch = i % (C * p2);
        const int64_t ww = (i / (C * p2)) % Wp;
        const int64_t hh = i / (C * p2 * Wp);
        const int64_t c = ch / p2;
        const int64_t rem = ch % p2;
        const int64_t pw = rem / p;
        const int64_t ph = rem % p;
        out[i] = f32_to_bf16_bits(x[((hh * p + ph) * W + (ww * p + pw)) * C + c]);
    }
}

// Space-to-depth (k_up_shuffle's channel mapping inverted, no temporal crop): x [T, H, W, C] ->
// out [T/st, H/sh, W/sw, C*S]; out[t2, h2, w2, c*S + it*sh*sw + ih*sw + iw] =
// x[t2*st+it, h2*sh+ih, w2*sw+iw, c]. Pure data movement (BF16 copy, no arithmetic).
__global__ void __launch_bounds__(kThreads) k_space_to_depth(const uint16_t *x, uint16_t *out, int64_t T, int64_t H,
                                                             int64_t W, int64_t C, int64_t st, int64_t sh,
                                                             int64_t sw) {
    const int64_t S = st * sh * sw;
    const int64_t T2 = T / st, H2 = H / sh, W2 = W / sw;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < T2 * H2 * W2 * C * S;
         i += (int64_t)gridDim.x * blockDim.x) {
        const int64_t oc = i % (C * S);
        const int64_t w2 = (i / (C * S)) % W2;
        const int64_t h2 = (i / (C * S * W2)) % H2;
        const int64_t t2 = i / (C * S * W2 * H2);
        const int64_t c = oc / S;
        const int64_t rem = oc % S;
        const int64_t it = rem / (sh * sw);
        const int64_t rem2 = rem % (sh * sw);
        const int64_t ih = rem2 / sw;
        const int64_t iw = rem2 % sw;
        out[i] = x[(((t2 * st + it) * H + (h2 * sh + ih)) * W + (w2 * sw + iw)) * C + c];
    }
}

// Group mean: x [rows, G*gs] -> out [rows, G]; out[r, g] = the mean of gs consecutive channels.
// FP32 accumulation, one rounding at the store.
__global__ void __launch_bounds__(kThreads) k_group_mean(const uint16_t *x, uint16_t *out, int64_t rows, int64_t G,
                                                         int64_t gs) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < rows * G;
         i += (int64_t)gridDim.x * blockDim.x) {
        const int64_t r = i / G, g = i % G;
        const uint16_t *xp = x + (r * G + g) * gs;
        float s = 0.0f;
        for (int64_t j = 0; j < gs; ++j) s += bf16_bits_to_f32(xp[j]);
        out[i] = f32_to_bf16_bits(s / (float)gs);
    }
}

// Temporal prepend: x [T, H, W, C] -> out [T+st-1, H, W, C]; out[t] = x[t < st-1 ? t : t-(st-1)].
// Pure data movement (frame copies).
__global__ void __launch_bounds__(kThreads) k_temporal_prepend(const uint16_t *x, uint16_t *out, int64_t total,
                                                               int64_t frame, int64_t st) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (int64_t)gridDim.x * blockDim.x) {
        const int64_t t = i / frame;
        const int64_t src = t < st - 1 ? t : t - (st - 1);
        out[i] = x[src * frame + (i % frame)];
    }
}

// Per-channel affine normalize + fp32 store: x [rows, C] BF16 -> out [rows, C] fp32;
// out[i] = (bf16(x[i]) - mean[i%C]) / std[i%C].
__global__ void __launch_bounds__(kThreads) k_norm_pack(const uint16_t *x, const float *mean, const float *std,
                                                        float *out, int64_t n, int64_t C) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t)gridDim.x * blockDim.x) {
        const int64_t c = i % C;
        out[i] = (bf16_bits_to_f32(x[i]) - mean[c]) / std[c];
    }
}

// per_token_rms_norm over the packed TE hidden states (pe [seq, C*L], L innermost). One thread per
// (s, l); the C reduction is strided (stride L). Masked rows (mask[s] == 0) write zeros. FP32 math,
// one rounding at the store; 1/sqrtf (correctly rounded) to match the rmsnorm_zc convention.
__global__ void __launch_bounds__(kThreads) k_per_token_rmsnorm(const uint16_t *pe, const float *mask,
                                                                uint16_t *out, int64_t seq, int64_t C, int64_t L,
                                                                float eps) {
    const int64_t total = seq * L;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (int64_t)gridDim.x * blockDim.x) {
        const int64_t s = i / L, l = i % L;
        const uint16_t *xp = pe + s * C * L + l;
        uint16_t *op = out + s * C * L + l;
        if (mask != nullptr && mask[s] == 0.0f) {
            for (int64_t c = 0; c < C; ++c) op[c * L] = 0;
            continue;
        }
        float ss = 0.0f;
        for (int64_t c = 0; c < C; ++c) {
            const float v = bf16_bits_to_f32(xp[c * L]);
            ss += v * v;
        }
        const float inv = 1.0f / sqrtf(ss / (float)C + eps);
        for (int64_t c = 0; c < C; ++c) op[c * L] = f32_to_bf16_bits(bf16_bits_to_f32(xp[c * L]) * inv);
    }
}

__global__ void __launch_bounds__(kThreads) k_scale_const(const uint16_t *x, float scale, uint16_t *out,
                                                          int64_t n) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t)gridDim.x * blockDim.x)
        out[i] = f32_to_bf16_bits(bf16_bits_to_f32(x[i]) * scale);
}

__global__ void __launch_bounds__(kThreads) k_registers_gather(const uint16_t *in, const int32_t *order,
                                                               int64_t n_valid, const uint16_t *registers,
                                                               uint16_t *out, int64_t seq, int64_t dim,
                                                               int64_t n_reg) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < seq * dim;
         i += (int64_t)gridDim.x * blockDim.x) {
        const int64_t r = i / dim, d = i % dim;
        out[i] = (r < n_valid) ? in[(int64_t)order[r] * dim + d] : registers[(r % n_reg) * dim + d];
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

void ltx2_mod_ss_col(const void *x, const void *scale, const void *shift, void *out, int64_t n, int64_t d,
                     int64_t stride, Act act, hipStream_t stream) {
    STRIX_CHECK(x != nullptr && scale != nullptr && shift != nullptr && out != nullptr,
                "ltx2_mod_ss_col: null pointer");
    STRIX_CHECK(n >= 1 && d >= 1 && n <= kMaxElems, "ltx2_mod_ss_col: n = ", n, " d = ", d);
    STRIX_CHECK(act == Act::BF16, "ltx2_mod_ss_col: activation dtype must be BF16, got ", (int)act);
    const int64_t blocks = grid_for(n);
    k_mod_ss_col<<<blocks, kThreads, 0, stream>>>((const uint16_t *)x, (const uint16_t *)scale,
                                                  (const uint16_t *)shift, (uint16_t *)out, n, d, stride);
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

void ltx2_bcast_row(const void *in, void *out, int64_t rows, int64_t n, Act act, hipStream_t stream) {
    STRIX_CHECK(in != nullptr && out != nullptr, "ltx2_bcast_row: null pointer");
    STRIX_CHECK(rows >= 1 && n >= 1 && rows * n <= kMaxElems, "ltx2_bcast_row: rows=", rows, " n=", n);
    STRIX_CHECK(act == Act::BF16, "ltx2_bcast_row: activation dtype must be BF16, got ", (int)act);
    const int64_t total = rows * n;
    const int64_t blocks = grid_for(total);
    k_bcast_row<<<blocks, kThreads, 0, stream>>>((const uint16_t *)in, (uint16_t *)out, n, total);
    STRIX_HIP_CHECK_LAUNCH("ltx2_bcast_row", act_name(act), " rows=", rows, " n=", n);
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
    const int64_t blocks = std::max<int64_t>(1, std::min<int64_t>((warps + 7) / 8, 8192));  // 8 waves per block (wave32)
    k_attn_scalar<<<blocks, 256, 0, stream>>>((const uint16_t *)q, (const uint16_t *)k, (const uint16_t *)v,
                                              (uint16_t *)out, n_q, n_kv, heads, hd);
    STRIX_HIP_CHECK_LAUNCH("ltx2_attn_scalar", " n_q=", n_q, " n_kv=", n_kv, " heads=", heads, " hd=", hd);
}

void ltx2_attn_causal_wide(const void *q, const void *k, const void *v, void *out, int64_t n_q, int64_t n_kv,
                           int64_t heads, int64_t hd, int64_t q_ts, int64_t k_ts, int64_t v_ts, int64_t o_ts,
                           float scale, hipStream_t stream) {
    STRIX_CHECK(q != nullptr && k != nullptr && v != nullptr && out != nullptr, "ltx2_attn_causal_wide: null pointer");
    STRIX_CHECK(n_q >= 1 && n_kv >= 1 && heads >= 1 && hd >= 256 && hd <= 512 && hd % 32 == 0,
                "ltx2_attn_causal_wide: n_q=", n_q, " n_kv=", n_kv, " heads=", heads, " hd=", hd);
    const int64_t E = hd / 32;  // 8 for hd=256, 16 for hd=512
    const int64_t warps = n_q * heads;
    const int64_t blocks = std::max<int64_t>(1, std::min<int64_t>((warps + 7) / 8, 8192));  // 8 waves per block
    if (E == 8)
        k_attn_causal_wide<8><<<blocks, 256, 0, stream>>>((const uint16_t *)q, (const uint16_t *)k,
                                                          (const uint16_t *)v, (uint16_t *)out, n_q, n_kv, heads, hd,
                                                          q_ts, k_ts, v_ts, o_ts, scale);
    else
        k_attn_causal_wide<16><<<blocks, 256, 0, stream>>>((const uint16_t *)q, (const uint16_t *)k,
                                                           (const uint16_t *)v, (uint16_t *)out, n_q, n_kv, heads, hd,
                                                           q_ts, k_ts, v_ts, o_ts, scale);
    STRIX_HIP_CHECK_LAUNCH("ltx2_attn_causal_wide", " n_q=", n_q, " n_kv=", n_kv, " heads=", heads, " hd=", hd);
}

void ltx2_attn_masked(const void *q, const void *k, const void *v, void *out, int64_t n_q, int64_t n_kv,
                      int64_t heads, int64_t hd, const float *tmask, hipStream_t stream) {
    STRIX_CHECK(q != nullptr && k != nullptr && v != nullptr && out != nullptr, "ltx2_attn_masked: null pointer");
    STRIX_CHECK(n_q >= 1 && n_kv >= 1 && heads >= 1 && hd >= 2 && hd <= 128 && hd % 2 == 0,
                "ltx2_attn_masked: n_q=", n_q, " n_kv=", n_kv, " heads=", heads, " hd=", hd);
    const int64_t warps = n_q * heads;
    const int64_t blocks = std::max<int64_t>(1, std::min<int64_t>((warps + 7) / 8, 8192));  // 8 waves per block (wave32)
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

void ltx2_add_scaled_col(const void *x, const void *y, const void *g, void *out, int64_t n, int64_t d,
                         int64_t stride, Act act, hipStream_t stream) {
    STRIX_CHECK(x != nullptr && y != nullptr && g != nullptr && out != nullptr, "ltx2_add_scaled_col: null pointer");
    STRIX_CHECK(n >= 1 && d >= 1 && n <= kMaxElems, "ltx2_add_scaled_col: n = ", n, " d = ", d);
    STRIX_CHECK(act == Act::BF16, "ltx2_add_scaled_col: activation dtype must be BF16, got ", (int)act);
    const int64_t blocks = grid_for(n);
    k_add_scaled_col<<<blocks, kThreads, 0, stream>>>((const uint16_t *)x, (const uint16_t *)y,
                                                      (const uint16_t *)g, (uint16_t *)out, n, d, stride);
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

void ltx2_patchify(const float *x, void *out, int64_t H, int64_t W, int64_t p, hipStream_t stream) {
    STRIX_CHECK(x != nullptr && out != nullptr, "ltx2_patchify: null pointer");
    STRIX_CHECK(H >= p && W >= p && H % p == 0 && W % p == 0, "ltx2_patchify: H=", H, " W=", W, " p=", p);
    const int64_t n = (H / p) * (W / p) * 3 * p * p;
    const int64_t blocks = grid_for(n);
    k_patchify<<<blocks, kThreads, 0, stream>>>(x, (uint16_t *)out, H, W, p);
    STRIX_HIP_CHECK_LAUNCH("ltx2_patchify", " n=", n);
}

void ltx2_space_to_depth(const void *x, void *out, int64_t T, int64_t H, int64_t W, int64_t C, int64_t st,
                         int64_t sh, int64_t sw, Act act, hipStream_t stream) {
    STRIX_CHECK(x != nullptr && out != nullptr, "ltx2_space_to_depth: null pointer");
    STRIX_CHECK(T >= st && H >= sh && W >= sw && T % st == 0 && H % sh == 0 && W % sw == 0 && C >= 1,
                "ltx2_space_to_depth: T=", T, " H=", H, " W=", W, " C=", C, " st=", st, " sh=", sh, " sw=", sw);
    STRIX_CHECK(act == Act::BF16, "ltx2_space_to_depth: activation dtype must be BF16, got ", (int)act);
    const int64_t n = (T / st) * (H / sh) * (W / sw) * C * st * sh * sw;
    const int64_t blocks = grid_for(n);
    k_space_to_depth<<<blocks, kThreads, 0, stream>>>((const uint16_t *)x, (uint16_t *)out, T, H, W, C, st, sh, sw);
    STRIX_HIP_CHECK_LAUNCH("ltx2_space_to_depth", act_name(act), " T=", T, " H=", H, " W=", W);
}

void ltx2_group_mean(const void *x, void *out, int64_t rows, int64_t G, int64_t gs, Act act, hipStream_t stream) {
    STRIX_CHECK(x != nullptr && out != nullptr, "ltx2_group_mean: null pointer");
    STRIX_CHECK(rows >= 1 && G >= 1 && gs >= 1, "ltx2_group_mean: rows=", rows, " G=", G, " gs=", gs);
    STRIX_CHECK(act == Act::BF16, "ltx2_group_mean: activation dtype must be BF16, got ", (int)act);
    const int64_t blocks = grid_for(rows * G);
    k_group_mean<<<blocks, kThreads, 0, stream>>>((const uint16_t *)x, (uint16_t *)out, rows, G, gs);
    STRIX_HIP_CHECK_LAUNCH("ltx2_group_mean", act_name(act), " rows=", rows, " G=", G, " gs=", gs);
}

void ltx2_temporal_prepend(const void *x, void *out, int64_t T, int64_t H, int64_t W, int64_t C, int64_t st,
                           Act act, hipStream_t stream) {
    STRIX_CHECK(x != nullptr && out != nullptr, "ltx2_temporal_prepend: null pointer");
    STRIX_CHECK(T >= 1 && H >= 1 && W >= 1 && C >= 1 && st >= 1, "ltx2_temporal_prepend: T=", T, " H=", H, " W=", W,
                " C=", C, " st=", st);
    STRIX_CHECK(act == Act::BF16, "ltx2_temporal_prepend: activation dtype must be BF16, got ", (int)act);
    const int64_t frame = H * W * C;
    const int64_t total = (T + st - 1) * frame;
    const int64_t blocks = grid_for(total);
    k_temporal_prepend<<<blocks, kThreads, 0, stream>>>((const uint16_t *)x, (uint16_t *)out, total, frame, st);
    STRIX_HIP_CHECK_LAUNCH("ltx2_temporal_prepend", act_name(act), " T=", T, " st=", st);
}

void ltx2_norm_pack(const void *x, const float *mean, const float *std, float *out, int64_t rows, int64_t C,
                    hipStream_t stream) {
    STRIX_CHECK(x != nullptr && mean != nullptr && std != nullptr && out != nullptr, "ltx2_norm_pack: null pointer");
    STRIX_CHECK(rows >= 1 && C >= 1, "ltx2_norm_pack: rows=", rows, " C=", C);
    const int64_t n = rows * C;
    const int64_t blocks = grid_for(n);
    k_norm_pack<<<blocks, kThreads, 0, stream>>>((const uint16_t *)x, mean, std, out, n, C);
    STRIX_HIP_CHECK_LAUNCH("ltx2_norm_pack", " rows=", rows, " C=", C);
}

void ltx2_per_token_rmsnorm(const void *pe, const float *mask, void *out, int64_t seq, int64_t C, int64_t L,
                            float eps, Act act, hipStream_t stream) {
    STRIX_CHECK(pe != nullptr && out != nullptr, "ltx2_per_token_rmsnorm: null pointer");
    STRIX_CHECK(seq >= 1 && C >= 1 && L >= 1, "ltx2_per_token_rmsnorm: seq=", seq, " C=", C, " L=", L);
    STRIX_CHECK(act == Act::BF16, "ltx2_per_token_rmsnorm: activation dtype must be BF16, got ", (int)act);
    const int64_t blocks = grid_for(seq * L);
    k_per_token_rmsnorm<<<blocks, kThreads, 0, stream>>>((const uint16_t *)pe, mask, (uint16_t *)out, seq, C, L, eps);
    STRIX_HIP_CHECK_LAUNCH("ltx2_per_token_rmsnorm", act_name(act), " seq=", seq, " C=", C, " L=", L);
}

void ltx2_scale_const(const void *x, float scale, void *out, int64_t n, Act act, hipStream_t stream) {
    STRIX_CHECK(x != nullptr && out != nullptr, "ltx2_scale_const: null pointer");
    STRIX_CHECK(n >= 1 && n <= kMaxElems, "ltx2_scale_const: n = ", n);
    STRIX_CHECK(act == Act::BF16, "ltx2_scale_const: activation dtype must be BF16, got ", (int)act);
    const int64_t blocks = grid_for(n);
    k_scale_const<<<blocks, kThreads, 0, stream>>>((const uint16_t *)x, scale, (uint16_t *)out, n);
    STRIX_HIP_CHECK_LAUNCH("ltx2_scale_const", act_name(act), " n=", n);
}

void ltx2_registers_gather(const void *in, const int32_t *order, int64_t n_valid, const void *registers, void *out,
                           int64_t seq, int64_t dim, int64_t n_reg, Act act, hipStream_t stream) {
    STRIX_CHECK(in != nullptr && order != nullptr && registers != nullptr && out != nullptr,
                "ltx2_registers_gather: null pointer");
    STRIX_CHECK(seq >= 1 && dim >= 1 && n_reg >= 1 && n_valid >= 0 && n_valid <= seq,
                "ltx2_registers_gather: seq=", seq, " dim=", dim, " n_reg=", n_reg, " n_valid=", n_valid);
    STRIX_CHECK(act == Act::BF16, "ltx2_registers_gather: activation dtype must be BF16, got ", (int)act);
    const int64_t blocks = grid_for(seq * dim);
    k_registers_gather<<<blocks, kThreads, 0, stream>>>((const uint16_t *)in, order, n_valid,
                                                        (const uint16_t *)registers, (uint16_t *)out, seq, dim,
                                                        n_reg);
    STRIX_HIP_CHECK_LAUNCH("ltx2_registers_gather", act_name(act), " seq=", seq, " dim=", dim);
}

}  // namespace strix::kernels
