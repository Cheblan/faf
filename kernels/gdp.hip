#include "kernels/gdp.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/fwht_device.hpp"
#include "kernels/math_utils.hpp"
#include "kernels/wmma.hpp"

namespace strix::kernels {

namespace {

__device__ __forceinline__ float sigmoid_f32(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float softplus_f32(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }

__device__ __forceinline__ float wave32_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
    return v;
}

constexpr int64_t kConvTile = 16;

template <typename T>
__launch_bounds__(256) __global__
void gdp_front_fused_kernel(const T *__restrict__ in_proj, int64_t in_ts, const float *__restrict__ conv_w,
                            const T *__restrict__ conv_state_in, T *__restrict__ conv_state_out, bool reset_state,
                            T *__restrict__ qkv_out, int64_t T_len, int64_t C, int64_t cblocks,
                            const T *__restrict__ decay_beta, int64_t db_ts, const float *__restrict__ A_log,
                            const float *__restrict__ dt_bias, float *__restrict__ beta, float *__restrict__ g,
                            int64_t Hv, int64_t nh) {
    const int64_t conv_blocks = cblocks * ((T_len + kConvTile - 1) / kConvTile);
    if (static_cast<int64_t>(blockIdx.x) >= conv_blocks) {
        const int64_t total = T_len * Hv;
        const int64_t idx = (static_cast<int64_t>(blockIdx.x) - conv_blocks) * blockDim.x + threadIdx.x;
        if (idx < total) {
            const int64_t t = idx / Hv;
            const int64_t h = idx - t * Hv;
            const float dec = load(decay_beta, t * db_ts + h);
            g[idx] = -expf(A_log[h]) * softplus_f32(dec + dt_bias[h]);
            for (int64_t hh = 0; hh < nh; ++hh) {
                const float bl = load(decay_beta, t * db_ts + Hv + h * nh + hh);
                beta[idx * nh + hh] = sigmoid_f32(bl);
            }
        }
        return;
    }

    const int64_t c = static_cast<int64_t>(blockIdx.x % cblocks) * blockDim.x + threadIdx.x;
    const int64_t tile = static_cast<int64_t>(blockIdx.x / cblocks);
    if (c >= C) return;

    const int64_t t0 = tile * kConvTile;
    const int64_t t1 = (t0 + kConvTile < T_len) ? (t0 + kConvTile) : T_len;

    const float w0 = conv_w[c * 4 + 0];
    const float w1 = conv_w[c * 4 + 1];
    const float w2 = conv_w[c * 4 + 2];
    const float w3 = conv_w[c * 4 + 3];

    float x[4];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int64_t i = t0 - 3 + j;
        x[j] = (i >= 0) ? load(in_proj, i * in_ts + c)
                        : (reset_state || conv_state_in == nullptr) ? 0.0f : load(conv_state_in, (3 + i) * C + c);
    }
    const float old0 = x[0], old1 = x[1], old2 = x[2];

    for (int64_t t = t0; t < t1; ++t) {
        x[3] = load(in_proj, t * in_ts + c);
        const float y = silu(x[0] * w0 + x[1] * w1 + x[2] * w2 + x[3] * w3);
        store(qkv_out, t * C + c, y);
        x[0] = x[1];
        x[1] = x[2];
        x[2] = x[3];
    }

    if (tile == 0 && conv_state_out != nullptr) {
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const int64_t i = T_len - 3 + r;
            const int64_t k = 3 + i;
            const float from_old = (k == 0) ? old0 : (k == 1) ? old1 : old2;
            store(conv_state_out, r * C + c, (i >= 0) ? load(in_proj, i * in_ts + c) : from_old);
        }
    }
}

// PerToken Householder-3 GDP recurrence:
// Grid: (Hv, Dv / 2), Block: 32 (1 Wave32). Each lane holds 4 rows of Dk=128 across 2 columns of Dv.
template <typename T>
__launch_bounds__(32) STRIX_CUMODE __global__
void gdp_per_token_kernel(const T *__restrict__ qkv, int64_t C, const float *__restrict__ beta,
                          const float *__restrict__ g, int64_t T_len, int64_t Hk, int64_t Dk, int64_t Hv, int64_t Dv,
                          int64_t nh, const float *__restrict__ state_in, float *__restrict__ state_out,
                          bool reset_state, T *__restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int64_t h = static_cast<int64_t>(blockIdx.x);
    const int64_t v0 = static_cast<int64_t>(blockIdx.y) * 2;
    const int64_t v1 = v0 + 1;
    if (h >= Hv || v0 >= Dv) return;

    const int64_t d0 = lane * 4;
    const int64_t q_off = 0;
    const int64_t k_off = Hk * Dk;
    const int64_t v_off = k_off + Hk * nh * Dk;

    const int64_t s_base = h * Dv * Dk;
    float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (!reset_state && state_in != nullptr) {
        const float4 f0 = *reinterpret_cast<const float4 *>(state_in + s_base + v0 * Dk + d0);
        s0[0] = f0.x;
        s0[1] = f0.y;
        s0[2] = f0.z;
        s0[3] = f0.w;
        if (v1 < Dv) {
            const float4 f1 = *reinterpret_cast<const float4 *>(state_in + s_base + v1 * Dk + d0);
            s1[0] = f1.x;
            s1[1] = f1.y;
            s1[2] = f1.z;
            s1[3] = f1.w;
        }
    }

    const float q_scale = rsqrtf(static_cast<float>(Dk));

    for (int64_t t = 0; t < T_len; ++t) {
        const float decay = expf(g[t * Hv + h]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s0[i] *= decay;
            s1[i] *= decay;
        }

        const T *tok = qkv + t * C;
        for (int64_t hh = 0; hh < nh; ++hh) {
            const int64_t kb = k_off + (h * nh + hh) * Dk + d0;
            float kv[4];
            float ksq = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                kv[i] = load(tok, kb + i);
                ksq += kv[i] * kv[i];
            }
            const float kinv = __shfl(rsqrtf(wave32_sum(ksq) + 1e-6f), 0, 32);
            float vh0 = 0.0f, vh1 = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                kv[i] *= kinv;
                vh0 += s0[i] * kv[i];
                vh1 += s1[i] * kv[i];
            }
            vh0 = __shfl(wave32_sum(vh0), 0, 32);
            vh1 = __shfl(wave32_sum(vh1), 0, 32);

            const float bt = beta[(t * Hv + h) * nh + hh];
            const int64_t vb = v_off + (h * nh + hh) * Dv;
            const float vv0 = load(tok, vb + v0);
            const float vv1 = (v1 < Dv) ? load(tok, vb + v1) : 0.0f;
            const float del0 = bt * (vv0 - vh0);
            const float del1 = bt * (vv1 - vh1);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s0[i] += kv[i] * del0;
                s1[i] += kv[i] * del1;
            }
        }

        const int64_t qb = q_off + h * Dk + d0;
        float qv[4];
        float qsq = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qv[i] = load(tok, qb + i);
            qsq += qv[i] * qv[i];
        }
        const float qinv = __shfl(rsqrtf(wave32_sum(qsq) + 1e-6f), 0, 32) * q_scale;
        float o0 = 0.0f, o1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qv[i] *= qinv;
            o0 += s0[i] * qv[i];
            o1 += s1[i] * qv[i];
        }
        o0 = wave32_sum(o0);
        o1 = wave32_sum(o1);
        if (lane == 0) {
            store(out, (t * Hv + h) * Dv + v0, o0);
            if (v1 < Dv) store(out, (t * Hv + h) * Dv + v1, o1);
        }
    }

    if (state_out != nullptr) {
        *reinterpret_cast<float4 *>(state_out + s_base + v0 * Dk + d0) = make_float4(s0[0], s0[1], s0[2], s0[3]);
        if (v1 < Dv) {
            *reinterpret_cast<float4 *>(state_out + s_base + v1 * Dk + d0) = make_float4(s1[0], s1[1], s1[2], s1[3]);
        }
    }
}

// Grid: (Hv, Dv / 16) = (24, 4) = 96 blocks; Block: 128 threads (4 waves).
// Each thread holds 16 rows (r_grp + 8*i) of 1 column (v_base + col) of S[128, 64].
template <typename T>
__launch_bounds__(128) __global__
void gdp_chunked_8tok_kernel(const T *__restrict__ qkv, int64_t C, const float *__restrict__ beta,
                             const float *__restrict__ g, int64_t T_len, int64_t Hk, int64_t Dk, int64_t Hv, int64_t Dv,
                             int64_t nh, const float *__restrict__ state_in, float *__restrict__ state_out,
                             bool reset_state, T *__restrict__ out) {
    constexpr int kCTok = 8;
    constexpr int kSteps = 24;   // 8 * 3
    constexpr int kColTile = 16; // columns per block
    __shared__ __align__(16) float s_K[kSteps * 128];   // 12 KiB
    __shared__ __align__(16) float s_Q[kCTok * 128];    // 4 KiB
    __shared__ float s_U[kSteps * kColTile];            // 1.5 KiB
    __shared__ float s_M[kSteps * kSteps];              // 2.25 KiB
    __shared__ float s_P[kCTok * kSteps];               // 0.75 KiB
    __shared__ float s_red[8 * kColTile];               // 0.5 KiB
    __shared__ float s_G[kSteps];
    __shared__ float s_beta[kSteps];
    __shared__ float s_exp_g[kSteps];
    __shared__ float s_exp_last_diff[kSteps];

    const int64_t h = static_cast<int64_t>(blockIdx.x);
    const int64_t v_base = static_cast<int64_t>(blockIdx.y) * kColTile;
    if (h >= Hv || v_base >= Dv) return;

    const int tid = threadIdx.x;  // 0..127
    const int col = tid & 15;     // 0..15
    const int r_grp = tid >> 4;   // 0..7
    const int64_t v_col = v_base + col;

    float S_reg[16];
    const int64_t s_base = h * Dv * Dk;
    if (!reset_state && state_in != nullptr) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            S_reg[i] = state_in[s_base + v_col * Dk + (r_grp + i * 8)];
        }
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) S_reg[i] = 0.0f;
    }

    const int64_t k_off = Hk * Dk;
    const int64_t v_off = k_off + Hk * nh * Dk;
    const float q_scale = rsqrtf(static_cast<float>(Dk));

    for (int64_t t0 = 0; t0 < T_len; t0 += kCTok) {
        const int n_tok = static_cast<int>((T_len - t0 < kCTok) ? (T_len - t0) : kCTok);
        const int n_st = n_tok * 3;

        // 1. Load K[n_st, 128], Q[n_tok, 128], V->s_U[n_st, 16], beta
        for (int idx = tid; idx < n_st * 128; idx += 128) {
            const int st = idx >> 7;
            const int d = idx & 127;
            const int tok = st / 3;
            const int hh = st - tok * 3;
            s_K[idx] = load(qkv, (t0 + tok) * C + k_off + (h * 3 + hh) * 128 + d);
        }
        for (int idx = tid; idx < n_tok * 128; idx += 128) {
            const int tok = idx >> 7;
            const int d = idx & 127;
            s_Q[idx] = load(qkv, (t0 + tok) * C + (h * 128 + d));
        }
        for (int idx = tid; idx < n_st * kColTile; idx += 128) {
            const int st = idx >> 4;
            const int c_l = idx & 15;
            const int tok = st / 3;
            const int hh = st - tok * 3;
            s_U[idx] = load(qkv, (t0 + tok) * C + v_off + (h * 3 + hh) * Dv + v_base + c_l);
        }
        if (tid < n_st) {
            const int tok = tid / 3;
            const int hh = tid - tok * 3;
            s_beta[tid] = beta[((t0 + tok) * Hv + h) * 3 + hh];
        }
        __syncthreads();

        // L2-normalize s_K and s_Q across 4 waves
        {
            const int wid = tid >> 5;
            const int lane = tid & 31;
            for (int st = wid; st < n_st; st += 4) {
                float sq = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float v = s_K[st * 128 + lane + i * 32];
                    sq += v * v;
                }
                const float inv = __shfl(rsqrtf(wave32_sum(sq) + 1e-6f), 0, 32);
#pragma unroll
                for (int i = 0; i < 4; ++i) s_K[st * 128 + lane + i * 32] *= inv;
            }
            for (int tok = wid; tok < n_tok; tok += 4) {
                float sq = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float v = s_Q[tok * 128 + lane + i * 32];
                    sq += v * v;
                }
                const float inv = __shfl(rsqrtf(wave32_sum(sq) + 1e-6f), 0, 32) * q_scale;
#pragma unroll
                for (int i = 0; i < 4; ++i) s_Q[tok * 128 + lane + i * 32] *= inv;
            }
        }
        if (tid == 0) {
            float cum = 0.0f;
            for (int st = 0; st < n_st; ++st) {
                if (st % 3 == 0) cum += g[(t0 + st / 3) * Hv + h];
                s_G[st] = cum;
                s_exp_g[st] = expf(cum);
            }
            const float g_last = s_G[n_st - 1];
            for (int st = 0; st < n_st; ++st) {
                s_exp_last_diff[st] = expf(g_last - s_G[st]);
            }
        }
        __syncthreads();

        // 2. Build M = I + A in s_M[n_st, n_st] and P = exp(G_q - G_s) * (Q @ K^T) in s_P[n_tok, n_st] in parallel
        for (int idx = tid; idx < n_st * n_st; idx += 128) {
            const int r = idx / n_st;
            const int c_i = idx - r * n_st;
            if (r == c_i) {
                s_M[r * kSteps + c_i] = 1.0f;
            } else if (c_i < r) {
                const float4 *kr = reinterpret_cast<const float4 *>(s_K + r * 128);
                const float4 *kc = reinterpret_cast<const float4 *>(s_K + c_i * 128);
                float dot = 0.0f;
#pragma unroll
                for (int d4 = 0; d4 < 32; ++d4) {
                    const float4 a = kr[d4], b = kc[d4];
                    dot += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
                }
                s_M[r * kSteps + c_i] = s_beta[r] * expf(s_G[r] - s_G[c_i]) * dot;
            } else {
                s_M[r * kSteps + c_i] = 0.0f;
            }
        }
        for (int idx = tid; idx < n_tok * n_st; idx += 128) {
            const int tok = idx / n_st;
            const int s = idx - tok * n_st;
            const int st_q = tok * 3 + 2;
            if (s <= st_q) {
                const float4 *qt = reinterpret_cast<const float4 *>(s_Q + tok * 128);
                const float4 *ks = reinterpret_cast<const float4 *>(s_K + s * 128);
                float dot = 0.0f;
#pragma unroll
                for (int d4 = 0; d4 < 32; ++d4) {
                    const float4 a = qt[d4], b = ks[d4];
                    dot += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
                }
                s_P[tok * kSteps + s] = expf(s_G[st_q] - s_G[s]) * dot;
            } else {
                s_P[tok * kSteps + s] = 0.0f;
            }
        }
        __syncthreads();

        // 3. Compute rhs = beta * (V - exp(G) * K S0) into s_U[st, col]
        for (int st = 0; st < n_st; ++st) {
            float part = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                part += s_K[st * 128 + (r_grp + i * 8)] * S_reg[i];
            }
            s_red[r_grp * kColTile + col] = part;
            __syncthreads();
            if (r_grp == 0) {
                float kS = 0.0f;
#pragma unroll
                for (int rg = 0; rg < 8; ++rg) kS += s_red[rg * kColTile + col];
                s_U[st * kColTile + col] = s_beta[st] * (s_U[st * kColTile + col] - s_exp_g[st] * kS);
            }
            __syncthreads();
        }

        // 4. Solve (I + A) U = rhs in-place in s_U[n_st, 16] (16 columns in parallel)
        if (r_grp == 0) {
            for (int st = 1; st < n_st; ++st) {
                float u_val = s_U[st * kColTile + col];
                for (int prev = 0; prev < st; ++prev) {
                    u_val -= s_M[st * kSteps + prev] * s_U[prev * kColTile + col];
                }
                s_U[st * kColTile + col] = u_val;
            }
        }
        __syncthreads();

        // 5. Output for each token (no expf, no d=0..127 loop!)
        for (int tok = 0; tok < n_tok; ++tok) {
            const int st_q = tok * 3 + 2;
            float part = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                part += s_Q[tok * 128 + (r_grp + i * 8)] * S_reg[i];
            }
            s_red[r_grp * kColTile + col] = part;
            __syncthreads();
            if (r_grp == 0) {
                float qS = 0.0f;
#pragma unroll
                for (int rg = 0; rg < 8; ++rg) qS += s_red[rg * kColTile + col];
                float o_val = s_exp_g[st_q] * qS;
                for (int s = 0; s <= st_q; ++s) {
                    o_val += s_P[tok * kSteps + s] * s_U[s * kColTile + col];
                }
                store(out, ((t0 + tok) * Hv + h) * Dv + v_col, o_val);
            }
            __syncthreads();
        }

        // 6. State update (no expf inside loop!)
        const float exp_last = s_exp_g[n_st - 1];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            float acc = S_reg[i] * exp_last;
            const int row = r_grp + i * 8;
            for (int s = 0; s < n_st; ++s) {
                acc += (s_K[s * 128 + row] * s_exp_last_diff[s]) * s_U[s * kColTile + col];
            }
            S_reg[i] = acc;
        }
        __syncthreads();
    }

    if (state_out != nullptr) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            state_out[s_base + v_col * Dk + (r_grp + i * 8)] = S_reg[i];
        }
    }
}

struct GdpWyPlanes {
    uint16_t *W;       // [CH, 48, 128]
    uint16_t *U0;      // [CH, 48, 64]
    uint16_t *P;       // [CH, 16, 48]
    uint16_t *Q;       // [CH, 16, 128]
    uint16_t *KsT;     // [CH, 128, 48]
    float *exp_last;   // [CH]
};

inline GdpWyPlanes make_gdp_wy_planes(void *ws, int64_t num_chunks, int64_t Hv) {
    auto align256 = [](size_t x) -> size_t { return (x + 255u) & ~size_t(255u); };
    const size_t ch = static_cast<size_t>(num_chunks * Hv);
    uint8_t *base = static_cast<uint8_t *>(ws);
    size_t off = 0;
    GdpWyPlanes p;
    p.W = reinterpret_cast<uint16_t *>(base + off);
    off += align256(ch * 48 * 128 * sizeof(uint16_t));
    p.U0 = reinterpret_cast<uint16_t *>(base + off);
    off += align256(ch * 48 * 64 * sizeof(uint16_t));
    p.P = reinterpret_cast<uint16_t *>(base + off);
    off += align256(ch * 16 * 48 * sizeof(uint16_t));
    p.Q = reinterpret_cast<uint16_t *>(base + off);
    off += align256(ch * 16 * 128 * sizeof(uint16_t));
    p.KsT = reinterpret_cast<uint16_t *>(base + off);
    off += align256(ch * 128 * 48 * sizeof(uint16_t));
    p.exp_last = reinterpret_cast<float *>(base + off);
    return p;
}

__device__ __forceinline__ float gdp_xor16(float x) {
    const int i = __float_as_int(x);
    return __int_as_float(__builtin_amdgcn_permlanex16(i, i, 0x76543210u, 0xfedcba98u, true, false));
}

__device__ __forceinline__ wmma_bf16x16 gdp_c_to_b(const wmma_f32x8 &c) {
    const bool upper = (threadIdx.x % 32) >= 16;
    wmma_u32x8 h;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const float own = c[v], other = gdp_xor16(own);
        const float even = upper ? other : own;
        const float odd = upper ? own : other;
        h[v] = static_cast<uint32_t>(f32_to_bf16_bits(even)) |
               (static_cast<uint32_t>(f32_to_bf16_bits(odd)) << 16);
    }
    return __builtin_bit_cast(wmma_bf16x16, h);
}

// Phase 1: grid = (num_chunks, Hv), block = 128 (4 waves).
// Computes per-chunk WY factors (W, U0, P, Q_scaled, KsT, exp_last) in parallel across all chunks and heads.
__launch_bounds__(128) __global__
void gdp_wy_phase1_kernel(const uint16_t *__restrict__ qkv, int64_t C, const float *__restrict__ beta,
                          const float *__restrict__ g, int64_t T_len, int64_t Hk, int64_t Hv, int64_t Dv,
                          GdpWyPlanes ws) {
    const int64_t c_idx = static_cast<int64_t>(blockIdx.x);
    const int64_t h = static_cast<int64_t>(blockIdx.y);
    const int64_t num_chunks = static_cast<int64_t>(gridDim.x);
    const int64_t ch_idx = h * num_chunks + c_idx;
    const int64_t t0 = c_idx * 16;
    const int n_tok = static_cast<int>((T_len - t0 < 16) ? (T_len - t0) : 16);
    const int n_st = n_tok * 3;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    constexpr int kSteps = 48;
    constexpr int kCTok = 16;

    alignas(16) __shared__ uint16_t s_K[kSteps][136];
    alignas(16) __shared__ union {
        struct {
            alignas(16) uint16_t Q[kCTok][136];
            alignas(16) float A[kSteps][49];
            alignas(16) uint16_t A_bf[kSteps][56];
        } p1;
        alignas(16) uint16_t KT[128][56];
        alignas(16) uint16_t VT[64][56];
    } u_lds;
    alignas(16) __shared__ uint16_t s_T[kSteps][56];
    alignas(16) __shared__ uint16_t s_Z[16][24];
    __shared__ float s_beta[kSteps];
    __shared__ float s_G[kSteps];
    __shared__ float s_exp_g[kSteps];
    __shared__ float s_exp_last_diff[kSteps];

    const int64_t k_off = Hk * 128;
    const int64_t v_off = k_off + Hk * 3 * 128;
    const float q_scale = rsqrtf(128.0f);

    // 1. Load & L2-normalize K[n_st, 128] -> s_K and Q[n_tok, 128] -> u_lds.p1.Q
    for (int st = wid; st < kSteps; st += 4) {
        if (st < n_st) {
            const int tok = st / 3;
            const int hh = st - tok * 3;
            const int64_t base = (t0 + tok) * C + k_off + (h * 3 + hh) * 128;
            float v[4];
            float sq = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[i] = load(qkv, base + lane + i * 32);
                sq += v[i] * v[i];
            }
            const float inv = __shfl(rsqrtf(wave32_sum(sq) + 1e-6f), 0, 32);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_K[st][lane + i * 32] = f32_to_bf16_bits(v[i] * inv);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) s_K[st][lane + i * 32] = 0;
        }
    }
    for (int tok = wid; tok < kCTok; tok += 4) {
        if (tok < n_tok) {
            const int64_t base = (t0 + tok) * C + h * 128;
            float v[4];
            float sq = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[i] = load(qkv, base + lane + i * 32);
                sq += v[i] * v[i];
            }
            const float inv = __shfl(rsqrtf(wave32_sum(sq) + 1e-6f), 0, 32) * q_scale;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                u_lds.p1.Q[tok][lane + i * 32] = f32_to_bf16_bits(v[i] * inv);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) u_lds.p1.Q[tok][lane + i * 32] = 0;
        }
    }
    if (tid < n_st) {
        const int tok = tid / 3;
        const int hh = tid - tok * 3;
        s_beta[tid] = beta[((t0 + tok) * Hv + h) * 3 + hh];
    }
    if (tid == 0) {
        float cum = 0.0f;
        for (int st = 0; st < n_st; ++st) {
            if (st % 3 == 0) cum += g[(t0 + st / 3) * Hv + h];
            s_G[st] = cum;
            s_exp_g[st] = expf(cum);
        }
        const float g_last = s_G[n_st - 1];
        for (int st = 0; st < n_st; ++st) {
            s_exp_last_diff[st] = expf(g_last - s_G[st]);
        }
        ws.exp_last[ch_idx] = s_exp_g[n_st - 1];
    }
    lds_barrier();

    // Write ws_Q = exp(G_q) * Q and ws_KsT = (exp(g_last - G) * K)^T directly
    uint16_t *dst_Q = ws.Q + ch_idx * (16 * 128);
    for (int idx = tid; idx < kCTok * 128; idx += 128) {
        const int tok = idx >> 7;
        const int d = idx & 127;
        const float val = (tok < n_tok) ? (bf16_bits_to_f32(u_lds.p1.Q[tok][d]) * s_exp_g[tok * 3 + 2]) : 0.0f;
        dst_Q[idx] = f32_to_bf16_bits(val);
    }
    uint16_t *dst_KsT = ws.KsT + ch_idx * (128 * 48);
    for (int idx = tid; idx < 128 * kSteps; idx += 128) {
        const int d = idx / kSteps;
        const int s = idx - d * kSteps;
        const float val = (s < n_st) ? (bf16_bits_to_f32(s_K[s][d]) * s_exp_last_diff[s]) : 0.0f;
        dst_KsT[idx] = f32_to_bf16_bits(val);
    }

    // 2a. Strictly lower-triangular A[48, 48] via WMMA (6 tiles across 4 waves)
    for (int tile_idx = wid; tile_idx < 6; tile_idx += 4) {
        const int rt = (tile_idx == 0) ? 0 : (tile_idx <= 2 ? 1 : 2);
        const int ct = (tile_idx == 0) ? 0 : (tile_idx <= 2 ? tile_idx - 1 : tile_idx - 3);
        wmma_f32x8 acc = {};
#pragma unroll
        for (int k = 0; k < 128; k += 16) {
            const wmma_bf16x16 a = wmma_load_rows_a16(&s_K[rt * 16][k], 136);
            const wmma_bf16x16 b = wmma_load_rows_a16(&s_K[ct * 16][k], 136);
            acc = wmma_bf16(a, b, acc);
        }
        const int c_col = ct * 16 + (lane & 15);
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int r = rt * 16 + wmma_c_row(v);
            const float val = (c_col < r && r < n_st) ? (s_beta[r] * expf(s_G[r] - s_G[c_col]) * acc[v]) : 0.0f;
            u_lds.p1.A[r][c_col] = val;
            u_lds.p1.A_bf[r][c_col] = f32_to_bf16_bits(val);
        }
    }

    // 2b. P[16, 48] -> ws_P directly via WMMA (3 tiles on waves 0..2)
    if (wid < 3) {
        const int ct = wid;
        wmma_f32x8 acc = {};
#pragma unroll
        for (int k = 0; k < 128; k += 16) {
            const wmma_bf16x16 a = wmma_load_rows_a16(&u_lds.p1.Q[0][k], 136);
            const wmma_bf16x16 b = wmma_load_rows_a16(&s_K[ct * 16][k], 136);
            acc = wmma_bf16(a, b, acc);
        }
        const int s = ct * 16 + (lane & 15);
        uint16_t *dst_P = ws.P + ch_idx * (16 * 48);
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int tok = wmma_c_row(v);
            const int st_q = tok * 3 + 2;
            const float val = (tok < n_tok && s <= st_q) ? (expf(s_G[st_q] - s_G[s]) * acc[v]) : 0.0f;
            dst_P[tok * 48 + s] = f32_to_bf16_bits(val);
        }
    }
    lds_barrier();

    // Zero upper/padding of s_T[48][56]
    for (int idx = tid; idx < kSteps * 56; idx += 128) {
        s_T[idx / 56][idx % 56] = 0;
    }
    lds_barrier();

    // 3a. Invert three 16x16 diagonal blocks (I + A_bb)^-1 in parallel on waves 0, 1, 2
    if (wid < 3) {
        const int b = wid;
        const int row = lane & 15;
        const int half = lane >> 4;
        float x[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) x[c] = (row == half * 8 + c) ? 1.0f : 0.0f;
#pragma unroll
        for (int q = 0; q < 15; ++q) {
            const float a = (row > q) ? u_lds.p1.A[b * 16 + row][b * 16 + q] : 0.0f;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float tq0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x[c]), q));
                const float tq1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x[c]), 16 + q));
                const float tq = (half == 0) ? tq0 : tq1;
                x[c] = fmaf(-a, tq, x[c]);
            }
        }
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            s_T[b * 16 + row][b * 16 + half * 8 + c] = f32_to_bf16_bits(x[c]);
        }
    }
    lds_barrier();

    // 3b. Off-diagonal blocks: T10 = -T11 @ A10 @ T00, T21 = -T22 @ A21 @ T11, Z20 = A20 @ T00
    auto load_block_t = [](const uint16_t (*mat)[56], int r0, int c0, int lane_id) -> wmma_bf16x16 {
        wmma_u32x8 v;
        const int col_m = c0 + (lane_id & 15);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t lo = mat[r0 + i * 2 + 0][col_m];
            const uint32_t hi = mat[r0 + i * 2 + 1][col_m];
            v[i] = lo | (hi << 16);
        }
        return __builtin_bit_cast(wmma_bf16x16, v);
    };

    if (wid == 0) {
        const wmma_f32x8 m10 = wmma_bf16(wmma_load_rows_a16(&u_lds.p1.A_bf[16][0], 56),
                                         load_block_t(s_T, 0, 0, lane), wmma_f32x8{});
        wmma_f32x8 t10 = wmma_bf16(wmma_load_rows_a16(&s_T[16][16], 56), gdp_c_to_b(m10), wmma_f32x8{});
        const int col_m = lane & 15;
#pragma unroll
        for (int v = 0; v < 8; ++v) s_T[16 + wmma_c_row(v)][col_m] = f32_to_bf16_bits(-t10[v]);
    } else if (wid == 1) {
        const wmma_f32x8 m21 = wmma_bf16(wmma_load_rows_a16(&u_lds.p1.A_bf[32][16], 56),
                                         load_block_t(s_T, 16, 16, lane), wmma_f32x8{});
        wmma_f32x8 t21 = wmma_bf16(wmma_load_rows_a16(&s_T[32][32], 56), gdp_c_to_b(m21), wmma_f32x8{});
        const int col_m = 16 + (lane & 15);
#pragma unroll
        for (int v = 0; v < 8; ++v) s_T[32 + wmma_c_row(v)][col_m] = f32_to_bf16_bits(-t21[v]);
    } else if (wid == 2) {
        const wmma_f32x8 z20 = wmma_bf16(wmma_load_rows_a16(&u_lds.p1.A_bf[32][0], 56),
                                         load_block_t(s_T, 0, 0, lane), wmma_f32x8{});
        const int col_m = lane & 15;
#pragma unroll
        for (int v = 0; v < 8; ++v) s_Z[wmma_c_row(v)][col_m] = f32_to_bf16_bits(z20[v]);
    }
    lds_barrier();

    // 3c. T20 = -T22 @ (Z20 + A21 @ T10)
    if (wid == 0) {
        wmma_f32x8 z = {};
        const int col_m = lane & 15;
#pragma unroll
        for (int v = 0; v < 8; ++v) z[v] = bf16_bits_to_f32(s_Z[wmma_c_row(v)][col_m]);
        z = wmma_bf16(wmma_load_rows_a16(&u_lds.p1.A_bf[32][16], 56), load_block_t(s_T, 16, 0, lane), z);
        const wmma_f32x8 t20 = wmma_bf16(wmma_load_rows_a16(&s_T[32][32], 56), gdp_c_to_b(z), wmma_f32x8{});
#pragma unroll
        for (int v = 0; v < 8; ++v) s_T[32 + wmma_c_row(v)][col_m] = f32_to_bf16_bits(-t20[v]);
    }
    lds_barrier();

    // 4. ws_W[48, 128] = T_inv @ (beta * exp(G) * K)
    for (int idx = tid; idx < 128 * kSteps; idx += 128) {
        const int d = idx / kSteps;
        const int s = idx - d * kSteps;
        const float val = (s < n_st) ? (bf16_bits_to_f32(s_K[s][d]) * s_beta[s] * s_exp_g[s]) : 0.0f;
        u_lds.KT[d][s] = f32_to_bf16_bits(val);
    }
    lds_barrier();

    uint16_t *dst_W = ws.W + ch_idx * (48 * 128);
    for (int tile = wid; tile < 24; tile += 4) {
        const int rt = tile >> 3;
        const int ct = tile & 7;
        wmma_f32x8 acc = {};
#pragma unroll
        for (int k = 0; k <= rt; ++k) {
            const wmma_bf16x16 a = wmma_load_rows_a16(&s_T[rt * 16][k * 16], 56);
            const wmma_bf16x16 b = wmma_load_rows_a16(&u_lds.KT[ct * 16][k * 16], 56);
            acc = wmma_bf16(a, b, acc);
        }
        const int d_col = ct * 16 + (lane & 15);
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int r = rt * 16 + wmma_c_row(v);
            dst_W[r * 128 + d_col] = f32_to_bf16_bits(acc[v]);
        }
    }
    lds_barrier();

    // 5. ws_U0[48, 64] = T_inv @ (beta * V)
    for (int idx = tid; idx < 64 * kSteps; idx += 128) {
        const int d = idx / kSteps;
        const int s = idx - d * kSteps;
        float val = 0.0f;
        if (s < n_st) {
            const int tok = s / 3;
            const int hh = s - tok * 3;
            val = s_beta[s] * load(qkv, (t0 + tok) * C + v_off + (h * 3 + hh) * Dv + d);
        }
        u_lds.VT[d][s] = f32_to_bf16_bits(val);
    }
    lds_barrier();

    uint16_t *dst_U0 = ws.U0 + ch_idx * (48 * 64);
    for (int tile = wid; tile < 12; tile += 4) {
        const int rt = tile >> 2;
        const int ct = tile & 3;
        wmma_f32x8 acc = {};
#pragma unroll
        for (int k = 0; k <= rt; ++k) {
            const wmma_bf16x16 a = wmma_load_rows_a16(&s_T[rt * 16][k * 16], 56);
            const wmma_bf16x16 b = wmma_load_rows_a16(&u_lds.VT[ct * 16][k * 16], 56);
            acc = wmma_bf16(a, b, acc);
        }
        const int d_col = ct * 16 + (lane & 15);
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int r = rt * 16 + wmma_c_row(v);
            dst_U0[r * 64 + d_col] = f32_to_bf16_bits(acc[v]);
        }
    }
}

// Phase 2: grid = (Hv, Dv / 16) = (24, 4) = 96 blocks, block = 128 (4 waves).
// Holds S[128, 16] in registers (2 tiles/wave = 16 floats/thread), 0 spills.
__launch_bounds__(128) __global__
void gdp_wy_phase2_kernel(int64_t T_len, int64_t Hv, int64_t Dv, int64_t num_chunks, const float *__restrict__ state_in,
                          float *__restrict__ state_out, bool reset_state, uint16_t *__restrict__ out,
                          GdpWyPlanes ws) {
    const int64_t h = static_cast<int64_t>(blockIdx.x);
    const int64_t v_base = static_cast<int64_t>(blockIdx.y) * 16;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int col = static_cast<int>(v_base) + (lane & 15);

    alignas(16) __shared__ uint16_t s_ST[16][136];
    alignas(16) __shared__ uint16_t s_UT[16][56];
    alignas(16) __shared__ uint16_t s_Q[16][136];
    alignas(16) __shared__ uint16_t s_P[16][56];
    alignas(16) __shared__ uint16_t s_mat[128][56];  // W[48][136] or KsT[128][56]

    const int64_t s_base = h * Dv * 128;
    wmma_f32x8 S[2];
#pragma unroll
    for (int rt = 0; rt < 2; ++rt) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int row = (wid * 2 + rt) * 16 + wmma_c_row(v);
            S[rt][v] = (reset_state || state_in == nullptr)
                           ? 0.0f
                           : state_in[s_base + static_cast<int64_t>(col) * 128 + row];
        }
    }

    for (int64_t c = 0; c < num_chunks; ++c) {
        const int64_t ch_idx = h * num_chunks + c;
        const int64_t t0 = c * 16;
        const int n_tok = static_cast<int>((T_len - t0 < 16) ? (T_len - t0) : 16);

#pragma unroll
        for (int rt = 0; rt < 2; ++rt) {
            const int r_base = (wid * 2 + rt) * 16;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                s_ST[lane & 15][r_base + wmma_c_row(v)] = f32_to_bf16_bits(S[rt][v]);
            }
        }
        const uint16_t *src_Q = ws.Q + ch_idx * (16 * 128);
        for (int idx = tid; idx < 16 * 128; idx += 128) {
            s_Q[idx >> 7][idx & 127] = src_Q[idx];
        }
        const uint16_t *src_P = ws.P + ch_idx * (16 * 48);
        for (int idx = tid; idx < 16 * 48; idx += 128) {
            const int r = idx / 48;
            s_P[r][idx - r * 48] = src_P[idx];
        }
        uint16_t *s_W = &s_mat[0][0];
        const uint16_t *src_W = ws.W + ch_idx * (48 * 128);
        for (int idx = tid; idx < 48 * 128; idx += 128) {
            s_W[(idx >> 7) * 136 + (idx & 127)] = src_W[idx];
        }
        lds_barrier();

        if (wid < 3) {
            wmma_f32x8 acc = {};
#pragma unroll
            for (int k = 0; k < 128; k += 16) {
                acc = wmma_bf16(wmma_load_rows_a16(&s_W[(wid * 16) * 136 + k], 136),
                                wmma_load_rows_a16(&s_ST[0][k], 136), acc);
            }
            const uint16_t *src_U0 = ws.U0 + ch_idx * (48 * 64);
            const int col_l = lane & 15;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int st = wid * 16 + wmma_c_row(v);
                const float u_val = bf16_bits_to_f32(src_U0[st * 64 + col]) - acc[v];
                s_UT[col_l][st] = f32_to_bf16_bits(u_val);
            }
        }
        lds_barrier();

        if (wid == 0) {
            wmma_f32x8 acc = {};
#pragma unroll
            for (int k = 0; k < 128; k += 16) {
                acc = wmma_bf16(wmma_load_rows_a16(&s_Q[0][k], 136), wmma_load_rows_a16(&s_ST[0][k], 136), acc);
            }
#pragma unroll
            for (int k = 0; k < 48; k += 16) {
                acc = wmma_bf16(wmma_load_rows_a16(&s_P[0][k], 56), wmma_load_rows_a16(&s_UT[0][k], 56), acc);
            }
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int tok = wmma_c_row(v);
                if (tok < n_tok) {
                    out[((t0 + tok) * Hv + h) * Dv + col] = f32_to_bf16_bits(acc[v]);
                }
            }
        }
        lds_barrier();

        const uint16_t *src_KsT = ws.KsT + ch_idx * (128 * 48);
        for (int idx = tid; idx < 128 * 48; idx += 128) {
            const int d = idx / 48;
            s_mat[d][idx - d * 48] = src_KsT[idx];
        }
        lds_barrier();

        const float exp_last = ws.exp_last[ch_idx];
#pragma unroll
        for (int rt = 0; rt < 2; ++rt) {
#pragma unroll
            for (int v = 0; v < 8; ++v) S[rt][v] *= exp_last;
#pragma unroll
            for (int k = 0; k < 48; k += 16) {
                S[rt] = wmma_bf16(wmma_load_rows_a16(&s_mat[(wid * 2 + rt) * 16][k], 56),
                                  wmma_load_rows_a16(&s_UT[0][k], 56), S[rt]);
            }
        }
        lds_barrier();
    }

    if (state_out != nullptr) {
#pragma unroll
        for (int rt = 0; rt < 2; ++rt) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int row = (wid * 2 + rt) * 16 + wmma_c_row(v);
                state_out[s_base + static_cast<int64_t>(col) * 128 + row] = S[rt][v];
            }
        }
    }
}
template <typename T>
__launch_bounds__(32) __global__
void gdp_gated_rmsnorm_kernel(const T *__restrict__ out_in, const T *__restrict__ gate, int64_t gate_ts,
                              int64_t gate_col, const float *__restrict__ o_norm_w, T *__restrict__ y_out,
                              int64_t T_len, int64_t Hv, int64_t Dv, float eps) {
    // 1 Wave32 per (t, h), Dv = 64 -> 2 elems per lane
    const int lane = threadIdx.x & 31;
    const int64_t h = static_cast<int64_t>(blockIdx.x);
    const int64_t t = static_cast<int64_t>(blockIdx.y);
    if (h >= Hv || t >= T_len) return;

    const int64_t d0 = lane;
    const int64_t d1 = lane + 32;
    const int64_t o_base = (t * Hv + h) * Dv;
    const int64_t g_base = t * gate_ts + gate_col + h * Dv;

    const float z0 = load(out_in, o_base + d0) * silu(load(gate, g_base + d0));
    const float z1 = load(out_in, o_base + d1) * silu(load(gate, g_base + d1));
    const float sq = wave32_sum(z0 * z0 + z1 * z1);
    const float inv = __shfl(rsqrtf(sq / static_cast<float>(Dv) + eps), 0, 32);

    store(y_out, o_base + d0, z0 * inv * o_norm_w[h * Dv + d0]);
    store(y_out, o_base + d1, z1 * inv * o_norm_w[h * Dv + d1]);
}

template <typename T>
__launch_bounds__(32) STRIX_CUMODE __global__
void gdp_gated_rmsnorm_fwht128_in_f16_kernel(const T *__restrict__ out_in, const T *__restrict__ gate, int64_t gate_ts,
                                             int64_t gate_col, const float *__restrict__ o_norm_w,
                                             const float *__restrict__ wo_su, uint16_t *__restrict__ out_rot_f16,
                                             int64_t T_len, int64_t Hv, float eps) {
    // 1 Wave32 per (t, h_pair), Dv = 64 -> 2 heads * 64 = 128 elems -> 4 elems/lane
    const int lane = threadIdx.x & 31;
    const int64_t h_pair = static_cast<int64_t>(blockIdx.x);
    const int64_t t = static_cast<int64_t>(blockIdx.y);
    if (t >= T_len || (h_pair * 2 + 1) >= Hv) return;

    const int sub_h = lane >> 4;     // 0 or 1
    const int sub_lane = lane & 15;  // 0..15
    const int64_t h = h_pair * 2 + sub_h;
    const int64_t d_in_h = sub_lane * 4;
    const int64_t o_base = (t * Hv + h) * 64 + d_in_h;
    const int64_t g_base = t * gate_ts + gate_col + h * 64 + d_in_h;

    float z[4];
    float sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        z[j] = load(out_in, o_base + j) * silu(load(gate, g_base + j));
        sq += z[j] * z[j];
    }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
    const float inv = rsqrtf(sq / 64.0f + eps);

    const int64_t d_full = h_pair * 128 + lane * 4;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = as_stored<T>(z[j] * inv * o_norm_w[h * 64 + d_in_h + j]);
    }
    if (wo_su != nullptr) {
        const float4 suf = *reinterpret_cast<const float4 *>(wo_su + d_full);
        v[0] *= suf.x;
        v[1] *= suf.y;
        v[2] *= suf.z;
        v[3] *= suf.w;
    }
    fwht128_wave(v[0], v[1], v[2], v[3], lane);
    const uint64_t packed =
        static_cast<uint64_t>(fwht_f32_to_f16(v[0] * kInvSqrt128)) |
        (static_cast<uint64_t>(fwht_f32_to_f16(v[1] * kInvSqrt128)) << 16) |
        (static_cast<uint64_t>(fwht_f32_to_f16(v[2] * kInvSqrt128)) << 32) |
        (static_cast<uint64_t>(fwht_f32_to_f16(v[3] * kInvSqrt128)) << 48);
    *reinterpret_cast<uint64_t *>(out_rot_f16 + t * (Hv * 64) + d_full) = packed;
}

}  // namespace

void gdp_front(const void *in_proj, const void *decay_beta, const GdpFrontShape &s, const float *conv_w,
               const void *conv_state_in, void *conv_state_out, bool reset_state, const float *A_log,
               const float *dt_bias, void *qkv_out, float *beta, float *g, Act act, hipStream_t stream) {
    if (s.T <= 0) return;
    const int64_t C = s.channels();
    const int64_t cblocks = (C + 255) / 256;
    const int64_t t_tiles = (s.T + kConvTile - 1) / kConvTile;
    const int64_t conv_blocks = cblocks * t_tiles;
    const int64_t gate_blocks = (s.T * s.Hv + 255) / 256;
    const dim3 grid_fused(static_cast<unsigned>(conv_blocks + gate_blocks));
    if (act == Act::BF16) {
        hipLaunchKernelGGL(gdp_front_fused_kernel<uint16_t>, grid_fused, dim3(256), 0, stream,
                           static_cast<const uint16_t *>(in_proj), s.in_ts, conv_w,
                           static_cast<const uint16_t *>(conv_state_in), static_cast<uint16_t *>(conv_state_out),
                           reset_state, static_cast<uint16_t *>(qkv_out), s.T, C, cblocks,
                           static_cast<const uint16_t *>(decay_beta), s.db_ts, A_log, dt_bias, beta, g, s.Hv, s.nh);
    } else {
        hipLaunchKernelGGL(gdp_front_fused_kernel<float>, grid_fused, dim3(256), 0, stream,
                           static_cast<const float *>(in_proj), s.in_ts, conv_w,
                           static_cast<const float *>(conv_state_in), static_cast<float *>(conv_state_out),
                           reset_state, static_cast<float *>(qkv_out), s.T, C, cblocks,
                           static_cast<const float *>(decay_beta), s.db_ts, A_log, dt_bias, beta, g, s.Hv, s.nh);
    }
    STRIX_HIP_CHECK(hipGetLastError(), "gdp launch");
}

size_t gdp_wy_workspace_bytes(int64_t max_T, int64_t Hv, int64_t Dk, int64_t Dv) {
    if (max_T < 32 || Hv <= 0 || Dk != 128 || Dv != 64) return 0;
    auto align256 = [](size_t x) -> size_t { return (x + 255u) & ~size_t(255u); };
    const size_t ch = static_cast<size_t>(((max_T + 15) / 16) * Hv);
    return align256(ch * 48 * 128 * sizeof(uint16_t)) +
           align256(ch * 48 * 64 * sizeof(uint16_t)) +
           align256(ch * 16 * 48 * sizeof(uint16_t)) +
           align256(ch * 16 * 128 * sizeof(uint16_t)) +
           align256(ch * 128 * 48 * sizeof(uint16_t)) +
           align256(ch * sizeof(float));
}

void gdp_delta_rule(const void *qkv, const float *beta, const float *g, int64_t T, int64_t Hk, int64_t Dk, int64_t Hv,
                    int64_t Dv, int64_t nh, const float *state_in, float *state_out, bool reset_state, void *out,
                    Act act, hipStream_t stream, GdpPath path, void *wy_ws) {
    if (T <= 0) return;
    STRIX_CHECK(Hk == Hv && Dk == 128 && Dv == 64 && nh == 3,
                "gdp_delta_rule: expected Hk=Hv, Dk=128, Dv=64, nh=3");
    const int64_t C = Hk * Dk + Hk * nh * Dk + Hv * nh * Dv;
    const bool use_chunked = (path == GdpPath::Chunked) || (path == GdpPath::Auto && T >= 32);
    if (use_chunked) {
        if (act == Act::BF16 && wy_ws != nullptr) {
            const int64_t num_chunks = (T + 15) / 16;
            const GdpWyPlanes planes = make_gdp_wy_planes(wy_ws, num_chunks, Hv);
            hipLaunchKernelGGL(gdp_wy_phase1_kernel, dim3(static_cast<unsigned>(num_chunks), static_cast<unsigned>(Hv)),
                               dim3(128), 0, stream, static_cast<const uint16_t *>(qkv), C, beta, g, T, Hk, Hv, Dv,
                               planes);
            hipLaunchKernelGGL(gdp_wy_phase2_kernel, dim3(static_cast<unsigned>(Hv), static_cast<unsigned>(Dv / 16)),
                               dim3(128), 0, stream, T, Hv, Dv, num_chunks, state_in, state_out, reset_state,
                               static_cast<uint16_t *>(out), planes);
        } else {
            const dim3 grid_ch(static_cast<unsigned>(Hv), static_cast<unsigned>(Dv / 16));
            if (act == Act::BF16) {
                hipLaunchKernelGGL(gdp_chunked_8tok_kernel<uint16_t>, grid_ch, dim3(128), 0, stream,
                                   static_cast<const uint16_t *>(qkv), C, beta, g, T, Hk, Dk, Hv, Dv, nh, state_in,
                                   state_out, reset_state, static_cast<uint16_t *>(out));
            } else {
                hipLaunchKernelGGL(gdp_chunked_8tok_kernel<float>, grid_ch, dim3(128), 0, stream,
                                   static_cast<const float *>(qkv), C, beta, g, T, Hk, Dk, Hv, Dv, nh, state_in,
                                   state_out, reset_state, static_cast<float *>(out));
            }
        }
    } else {
        const dim3 grid(static_cast<unsigned>(Hv), static_cast<unsigned>((Dv + 1) / 2));
        if (act == Act::BF16) {
            hipLaunchKernelGGL(gdp_per_token_kernel<uint16_t>, grid, dim3(32), 0, stream,
                               static_cast<const uint16_t *>(qkv), C, beta, g, T, Hk, Dk, Hv, Dv, nh, state_in,
                               state_out, reset_state, static_cast<uint16_t *>(out));
        } else {
            hipLaunchKernelGGL(gdp_per_token_kernel<float>, grid, dim3(32), 0, stream,
                               static_cast<const float *>(qkv), C, beta, g, T, Hk, Dk, Hv, Dv, nh, state_in,
                               state_out, reset_state, static_cast<float *>(out));
        }
    }
    STRIX_HIP_CHECK(hipGetLastError(), "gdp launch");
}

void gdp_gated_rmsnorm(const void *out_in, const void *gate, int64_t gate_ts, int64_t gate_col, const float *o_norm_w,
                       void *y_out, int64_t T, int64_t Hv, int64_t Dv, float eps, Act act, hipStream_t stream) {
    if (T <= 0) return;
    STRIX_CHECK(Dv == 64, "gdp_gated_rmsnorm: expected Dv=64");
    const dim3 grid(static_cast<unsigned>(Hv), static_cast<unsigned>(T));
    if (act == Act::BF16) {
        hipLaunchKernelGGL(gdp_gated_rmsnorm_kernel<uint16_t>, grid, dim3(32), 0, stream,
                           static_cast<const uint16_t *>(out_in), static_cast<const uint16_t *>(gate), gate_ts,
                           gate_col, o_norm_w, static_cast<uint16_t *>(y_out), T, Hv, Dv, eps);
    } else {
        hipLaunchKernelGGL(gdp_gated_rmsnorm_kernel<float>, grid, dim3(32), 0, stream,
                           static_cast<const float *>(out_in), static_cast<const float *>(gate), gate_ts, gate_col,
                           o_norm_w, static_cast<float *>(y_out), T, Hv, Dv, eps);
    }
    STRIX_HIP_CHECK(hipGetLastError(), "gdp launch");
}

void gdp_gated_rmsnorm_fwht128_in_f16(const void *out_in, const void *gate, int64_t gate_ts, int64_t gate_col,
                                      const float *o_norm_w, const float *wo_su, uint16_t *out_rot_f16, int64_t T,
                                      int64_t Hv, int64_t Dv, float eps, Act act, hipStream_t stream) {
    if (T <= 0) return;
    STRIX_CHECK(Dv == 64 && (Hv % 2) == 0, "gdp_gated_rmsnorm_fwht128_in_f16: expected Dv=64, even Hv");
    const dim3 grid(static_cast<unsigned>(Hv / 2), static_cast<unsigned>(T));
    if (act == Act::BF16) {
        hipLaunchKernelGGL(gdp_gated_rmsnorm_fwht128_in_f16_kernel<uint16_t>, grid, dim3(32), 0, stream,
                           static_cast<const uint16_t *>(out_in), static_cast<const uint16_t *>(gate), gate_ts,
                           gate_col, o_norm_w, wo_su, out_rot_f16, T, Hv, eps);
    } else {
        hipLaunchKernelGGL(gdp_gated_rmsnorm_fwht128_in_f16_kernel<float>, grid, dim3(32), 0, stream,
                           static_cast<const float *>(out_in), static_cast<const float *>(gate), gate_ts, gate_col,
                           o_norm_w, wo_su, out_rot_f16, T, Hv, eps);
    }
    STRIX_HIP_CHECK(hipGetLastError(), "gdp fused norm_rot launch");
}

}  // namespace strix::kernels
