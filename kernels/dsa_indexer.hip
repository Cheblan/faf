#include "kernels/dsa_indexer.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/math_utils.hpp"
#include "kernels/wmma.hpp"

#include <cfloat>

namespace strix::kernels {

namespace {

__device__ __forceinline__ float wave32_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float *smem) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = wave32_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float tot = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) tot = wave32_sum(tot);
    if (threadIdx.x == 0) smem[0] = tot;
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ uint16_t float_to_ordered_u16(float f) {
    const uint32_t b = __float_as_uint(f);
    const uint32_t ord = (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
    return static_cast<uint16_t>(ord >> 16);
}

template <typename T>
__launch_bounds__(256) __global__
void dsa_indexer_scores_coalesced_kernel(const T *__restrict__ q_idx, const T *__restrict__ k_cache,
                                         const float *__restrict__ w_idx, uint16_t *__restrict__ scores,
                                         int64_t scores_ld, int64_t T_len, int64_t pos0, int64_t H_idx, int64_t D_idx,
                                         int64_t topk, float weights_scale,
                                         const int32_t *__restrict__ block_table, int64_t page_stride_elems) {
    constexpr int kQT = 8;
    __shared__ __align__(16) float s_q[kQT * 8 * 128];  // up to 8 queries x 8 heads x 128 = 32 KiB
    __shared__ float s_w[kQT * 8];
    const int64_t q0 = static_cast<int64_t>(blockIdx.y) * kQT;
    const int64_t n_qt = (T_len - q0 < kQT) ? (T_len - q0) : kQT;
    if (n_qt <= 0) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int k_in_w = lane >> 4;   // 0 or 1 (2 keys per wave)
    const int k_lane = lane & 15;   // 0..15 (8 dims per lane)
    const int64_t s = static_cast<int64_t>(blockIdx.x) * 16 + wid * 2 + k_in_w;
    const int64_t p_max = pos0 + q0 + n_qt - 1;

    for (int idx = tid; idx < n_qt * H_idx * D_idx; idx += blockDim.x) {
        s_q[idx] = load(q_idx, q0 * H_idx * D_idx + idx);
    }
    for (int idx = tid; idx < n_qt * H_idx; idx += blockDim.x) {
        s_w[idx] = w_idx[q0 * H_idx + idx] * weights_scale;
    }
    __syncthreads();

    if (s > p_max) return;

    float k_reg[8];
    const int64_t k_off = block_table
        ? (static_cast<int64_t>(block_table[s >> 8]) * page_stride_elems + (s & 255) * D_idx)
        : (s * D_idx);
    const T *kp = k_cache + k_off + k_lane * 8;
    if constexpr (sizeof(T) == 2) {
        const uint4 u = *reinterpret_cast<const uint4 *>(kp);
        const uint32_t w4[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            k_reg[j * 2 + 0] = __uint_as_float(w4[j] << 16);
            k_reg[j * 2 + 1] = __uint_as_float(w4[j] & 0xFFFF0000u);
        }
    } else {
        const float4 f0 = *reinterpret_cast<const float4 *>(kp);
        const float4 f1 = *reinterpret_cast<const float4 *>(kp + 4);
        k_reg[0] = f0.x; k_reg[1] = f0.y; k_reg[2] = f0.z; k_reg[3] = f0.w;
        k_reg[4] = f1.x; k_reg[5] = f1.y; k_reg[6] = f1.z; k_reg[7] = f1.w;
    }

    for (int64_t qt = 0; qt < n_qt; ++qt) {
        const int64_t p = pos0 + q0 + qt;
        if (p + 1 <= topk || s > p) continue;
        float sc = 0.0f;
        for (int64_t h = 0; h < H_idx; ++h) {
            const float *qp = s_q + (qt * H_idx + h) * D_idx + k_lane * 8;
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) dot += qp[i] * k_reg[i];
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
            sc += s_w[qt * H_idx + h] * fmaxf(0.0f, dot);
        }
        if (k_lane == 0) scores[(q0 + qt) * scores_ld + s] = float_to_ordered_u16(sc);
    }
}

__launch_bounds__(128) __global__
void dsa_indexer_scores_wmma_kernel(const uint16_t *__restrict__ q_idx, const uint16_t *__restrict__ k_cache,
                                    const float *__restrict__ w_idx, uint16_t *__restrict__ scores, int64_t scores_ld,
                                    int64_t T_len, int64_t pos0, int64_t H_idx, int64_t topk, float weights_scale,
                                    const int32_t *__restrict__ block_table, int64_t page_stride_elems) {
    const int64_t k0 = static_cast<int64_t>(blockIdx.x) * 64;
    const int64_t t0 = static_cast<int64_t>(blockIdx.y) * 16;
    const int n_tok = static_cast<int>((T_len - t0 < 16) ? (T_len - t0) : 16);
    if (n_tok <= 0) return;
    const int64_t p_max = pos0 + t0 + n_tok - 1;
    if (p_max + 1 <= topk || k0 > p_max) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    alignas(16) __shared__ uint16_t s_K[64][136];
    alignas(16) __shared__ uint16_t s_Q[16][136];
    __shared__ float s_w[16][8];

    // k0 is a multiple of 64, which divides 256: all 64 keys in this block reside on one physical page.
    const uint16_t *k_base = block_table
        ? (k_cache + static_cast<int64_t>(block_table[k0 >> 8]) * page_stride_elems + (k0 & 255) * 128)
        : (k_cache + k0 * 128);

    // Load K[64, 128] into s_K[64][136] (each wave loads 16 keys: 1 key per step, 16 lanes x 8 BF16s)
    for (int k_off = 0; k_off < 16; ++k_off) {
        const int kj = wid * 16 + k_off;
        const int64_t s = k0 + kj;
        uint4 val = {0, 0, 0, 0};
        if (s <= p_max && lane < 16) {
            val = *reinterpret_cast<const uint4 *>(k_base + kj * 128 + lane * 8);
        }
        if (lane < 16) *reinterpret_cast<uint4 *>(&s_K[kj][lane * 8]) = val;
    }
    for (int idx = tid; idx < n_tok * H_idx; idx += 128) {
        const int qt = idx / H_idx;
        const int h = idx - qt * H_idx;
        s_w[qt][h] = w_idx[(t0 + qt) * H_idx + h] * weights_scale;
    }

    wmma_f32x8 acc_total = {};
    for (int64_t h = 0; h < H_idx; ++h) {
        for (int idx = tid; idx < 16 * 16; idx += 128) {
            const int qt = idx >> 4;
            const int d8 = (idx & 15) * 8;
            uint4 val = {0, 0, 0, 0};
            if (qt < n_tok) {
                val = *reinterpret_cast<const uint4 *>(q_idx + ((t0 + qt) * H_idx + h) * 128 + d8);
            }
            *reinterpret_cast<uint4 *>(&s_Q[qt][d8]) = val;
        }
        lds_barrier();

        wmma_f32x8 dot = {};
#pragma unroll
        for (int k = 0; k < 128; k += 16) {
            dot = wmma_bf16(wmma_load_rows_a16(&s_Q[0][k], 136),
                            wmma_load_rows_a16(&s_K[wid * 16][k], 136), dot);
        }
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int qt = wmma_c_row(v);
            if (qt < n_tok) acc_total[v] += s_w[qt][h] * fmaxf(0.0f, dot[v]);
        }
        lds_barrier();
    }

    const int64_t s = k0 + wid * 16 + (lane & 15);
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const int qt = wmma_c_row(v);
        if (qt < n_tok) {
            const int64_t p = pos0 + t0 + qt;
            if (p + 1 > topk && s <= p) scores[(t0 + qt) * scores_ld + s] = float_to_ordered_u16(acc_total[v]);
        }
    }
}

__device__ __forceinline__ int32_t topk_block_excl_scan(int32_t v, int lane, int warp, int32_t *warp_sums,
                                                        int32_t *warp_offs) {
    int32_t incl = v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int32_t add = __shfl_up(incl, off, 32);
        if (lane >= off) incl += add;
    }
    if (lane == 31) warp_sums[warp] = incl;
    __syncthreads();
    if (warp == 0) {
        int32_t wv = (lane < 8) ? warp_sums[lane] : 0;
        const int32_t orig = wv;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int32_t add = __shfl_up(wv, off, 32);
            if (lane >= off) wv += add;
        }
        if (lane < 8) warp_offs[lane] = wv - orig;
    }
    __syncthreads();
    return warp_offs[warp] + incl - v;
}

// Single-block 2-pass 8-bit radix select (256 bins, 4x fewer passes than 4-bit).
__launch_bounds__(256) __global__
void dsa_topk_select_kernel(const uint16_t *__restrict__ scores, int64_t scores_ld, int32_t *__restrict__ topk_out,
                            int64_t T_len, int64_t pos0, int64_t topk) {
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_hi_bucket;
    __shared__ int32_t s_rem;
    __shared__ uint32_t s_cutoff;
    __shared__ int32_t s_total_hi;
    __shared__ int32_t s_wsum_hi[8];
    __shared__ int32_t s_woff_hi[8];
    __shared__ int32_t s_wsum_tie[8];
    __shared__ int32_t s_woff_tie[8];

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= T_len) return;
    const int64_t p = pos0 + t;
    const int64_t P = p + 1;
    int32_t *out_row = topk_out + t * topk;

    if (P <= topk) {
        for (int64_t j = threadIdx.x; j < topk; j += blockDim.x) {
            out_row[j] = (j < P) ? static_cast<int32_t>(j) : -1;
        }
        return;
    }

    const uint16_t *sc_row = scores + t * scores_ld;
    // Pass 1: high byte (bits 8..15)
    s_hist[threadIdx.x] = 0u;
    __syncthreads();
    for (int64_t s = threadIdx.x; s < P; s += blockDim.x) {
        const uint16_t key = sc_row[s];
        atomicAdd(&s_hist[key >> 8], 1u);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int32_t rem = static_cast<int32_t>(topk);
        uint32_t hb = 0u;
        for (int b = 255; b >= 0; --b) {
            const int32_t c = static_cast<int32_t>(s_hist[b]);
            if (c >= rem) {
                hb = static_cast<uint32_t>(b);
                break;
            }
            rem -= c;
        }
        s_hi_bucket = hb;
        s_rem = rem;
    }
    __syncthreads();

    // Pass 2: low byte (bits 0..7) within s_hi_bucket
    const uint32_t hb = s_hi_bucket;
    s_hist[threadIdx.x] = 0u;
    __syncthreads();
    for (int64_t s = threadIdx.x; s < P; s += blockDim.x) {
        const uint16_t key = sc_row[s];
        if ((key >> 8) == hb) {
            atomicAdd(&s_hist[key & 0xFFu], 1u);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int32_t rem = s_rem;
        uint32_t lb = 0u;
        for (int b = 255; b >= 0; --b) {
            const int32_t c = static_cast<int32_t>(s_hist[b]);
            if (c >= rem) {
                lb = static_cast<uint32_t>(b);
                break;
            }
            rem -= c;
        }
        s_cutoff = (hb << 8) | lb;
        s_total_hi = 0;
    }
    __syncthreads();

    const uint32_t cutoff = s_cutoff;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t rb = (P * tid) / 256;
    const int64_t re = (P * (tid + 1)) / 256;

    int32_t c_hi = 0, c_tie = 0;
    for (int64_t s = rb; s < re; ++s) {
        const uint16_t key = sc_row[s];
        if (key > cutoff) ++c_hi;
        else if (key == cutoff) ++c_tie;
    }

    const int32_t off_hi = topk_block_excl_scan(c_hi, lane, warp, s_wsum_hi, s_woff_hi);
    const int32_t off_tie = topk_block_excl_scan(c_tie, lane, warp, s_wsum_tie, s_woff_tie);
    if (tid == 255) s_total_hi = off_hi + c_hi;
    __syncthreads();

    const int32_t total_hi = s_total_hi;
    const int32_t ties_needed = static_cast<int32_t>(topk) - total_hi;
    int32_t pos_hi = off_hi;
    int32_t pos_tie = off_tie;
    for (int64_t s = rb; s < re; ++s) {
        const uint16_t key = sc_row[s];
        if (key > cutoff) {
            if (pos_hi < static_cast<int32_t>(topk)) out_row[pos_hi] = static_cast<int32_t>(s);
            ++pos_hi;
        } else if (key == cutoff) {
            if (pos_tie < ties_needed && (total_hi + pos_tie) < static_cast<int32_t>(topk)) {
                out_row[total_hi + pos_tie] = static_cast<int32_t>(s);
            }
            ++pos_tie;
        }
    }
    for (int64_t j = total_hi + ((ties_needed > 0) ? ties_needed : 0) + tid; j < topk; j += blockDim.x) {
        out_row[j] = -1;
    }
}

// Multi-block parallel 2-pass 8-bit radix select for long contexts (inspired by kyojin dsa_topk_par).
constexpr int kTopkParNbMax = 64;
constexpr int kTopkOffHi = 0;
constexpr int kTopkOffLo = 256;
constexpr int kTopkOffState = 512;  // [0]=hi_bucket, [1]=count_above, [2]=cutoff, [3]=ties_needed
constexpr int kTopkOffCntHi = 516;
constexpr int kTopkOffCntTie = kTopkOffCntHi + kTopkParNbMax;
constexpr int kTopkOffSelOff = kTopkOffCntTie + kTopkParNbMax;
constexpr int kTopkOffTieOff = kTopkOffSelOff + kTopkParNbMax;
constexpr int kTopkOffTicket = kTopkOffTieOff + kTopkParNbMax;
constexpr int kTopkWsRow = kTopkOffTicket + 1;

__device__ __forceinline__ bool topk_take_ticket(int32_t *ticket, int nb) {
    __shared__ bool last_s;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last_s = (atomicAdd(ticket, 1) == nb - 1);
    __syncthreads();
    if (!last_s) return false;
    __threadfence();
    if (threadIdx.x == 0) *ticket = 0;
    return true;
}

__launch_bounds__(256) __global__
void dsa_topk_par_hi_kernel(const uint16_t *__restrict__ scores, int64_t scores_ld, int32_t *__restrict__ ws,
                            int64_t T_len, int64_t pos0, int64_t topk, int nb) {
    __shared__ int32_t s_hist[256];
    const int64_t t = static_cast<int64_t>(blockIdx.y);
    if (t >= T_len) return;
    const int64_t P = pos0 + t + 1;
    if (P <= topk) return;
    const int blk = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    int32_t *w = ws + t * kTopkWsRow;

    s_hist[tid] = 0;
    __syncthreads();

    const int64_t lo = (P * blk) / nb;
    const int64_t hi = (P * (blk + 1)) / nb;
    const uint16_t *sc_row = scores + t * scores_ld;
    for (int64_t s = lo + tid; s < hi; s += 256) {
        atomicAdd(&s_hist[sc_row[s] >> 8], 1);
    }
    __syncthreads();

    if (s_hist[tid] != 0) atomicAdd(&w[kTopkOffHi + tid], s_hist[tid]);

    if (topk_take_ticket(&w[kTopkOffTicket], nb) && tid == 0) {
        int32_t total = 0;
        int32_t hb = 0;
        for (int b = 255; b >= 0; --b) {
            const int32_t c = w[kTopkOffHi + b];
            if (total + c >= topk) {
                hb = b;
                break;
            }
            total += c;
        }
        w[kTopkOffState + 0] = hb;
        w[kTopkOffState + 1] = total;
    }
}

__launch_bounds__(256) __global__
void dsa_topk_par_lo_kernel(const uint16_t *__restrict__ scores, int64_t scores_ld, int32_t *__restrict__ ws,
                            int64_t T_len, int64_t pos0, int64_t topk, int nb) {
    __shared__ int32_t s_hist[256];
    const int64_t t = static_cast<int64_t>(blockIdx.y);
    if (t >= T_len) return;
    const int64_t P = pos0 + t + 1;
    if (P <= topk) return;
    const int blk = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    int32_t *w = ws + t * kTopkWsRow;
    const uint32_t hb = static_cast<uint32_t>(w[kTopkOffState + 0]);

    s_hist[tid] = 0;
    __syncthreads();

    const int64_t lo = (P * blk) / nb;
    const int64_t hi = (P * (blk + 1)) / nb;
    const uint16_t *sc_row = scores + t * scores_ld;
    for (int64_t s = lo + tid; s < hi; s += 256) {
        const uint16_t key = sc_row[s];
        if ((key >> 8) == hb) atomicAdd(&s_hist[key & 0xFFu], 1);
    }
    __syncthreads();

    if (s_hist[tid] != 0) atomicAdd(&w[kTopkOffLo + tid], s_hist[tid]);

    if (topk_take_ticket(&w[kTopkOffTicket], nb) && tid == 0) {
        const int32_t target = static_cast<int32_t>(topk) - w[kTopkOffState + 1];
        int32_t total = 0;
        int32_t lb = 0;
        for (int b = 255; b >= 0; --b) {
            const int32_t c = w[kTopkOffLo + b];
            if (total + c >= target) {
                lb = b;
                break;
            }
            total += c;
        }
        w[kTopkOffState + 2] = static_cast<int32_t>((hb << 8) | static_cast<uint32_t>(lb));
        w[kTopkOffState + 3] = target - total;
    }
}

__launch_bounds__(256) __global__
void dsa_topk_par_count_kernel(const uint16_t *__restrict__ scores, int64_t scores_ld, int32_t *__restrict__ ws,
                               int32_t *__restrict__ topk_out, int64_t T_len, int64_t pos0, int64_t topk, int nb) {
    __shared__ int32_t s_hi_cnt;
    __shared__ int32_t s_tie_cnt;
    const int64_t t = static_cast<int64_t>(blockIdx.y);
    if (t >= T_len) return;
    const int64_t P = pos0 + t + 1;
    if (P <= topk) return;
    const int blk = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    int32_t *w = ws + t * kTopkWsRow;
    const uint16_t cutoff = static_cast<uint16_t>(w[kTopkOffState + 2]);

    if (tid == 0) {
        s_hi_cnt = 0;
        s_tie_cnt = 0;
    }
    __syncthreads();

    const int64_t lo = (P * blk) / nb;
    const int64_t hi = (P * (blk + 1)) / nb;
    const uint16_t *sc_row = scores + t * scores_ld;
    int32_t c_hi = 0, c_tie = 0;
    for (int64_t s = lo + tid; s < hi; s += 256) {
        const uint16_t key = sc_row[s];
        if (key > cutoff) ++c_hi;
        else if (key == cutoff) ++c_tie;
    }
    if (c_hi) atomicAdd(&s_hi_cnt, c_hi);
    if (c_tie) atomicAdd(&s_tie_cnt, c_tie);
    __syncthreads();

    if (tid == 0) {
        w[kTopkOffCntHi + blk] = s_hi_cnt;
        w[kTopkOffCntTie + blk] = s_tie_cnt;
    }

    if (topk_take_ticket(&w[kTopkOffTicket], nb) && tid == 0) {
        int32_t ties_rem = w[kTopkOffState + 3];
        int32_t sel_off = 0;
        int32_t tie_off = 0;
        for (int b = 0; b < nb; ++b) {
            const int32_t bh = w[kTopkOffCntHi + b];
            const int32_t bt = w[kTopkOffCntTie + b];
            const int32_t admit_t = (bt < ties_rem) ? bt : ties_rem;
            w[kTopkOffSelOff + b] = sel_off;
            w[kTopkOffTieOff + b] = tie_off;
            sel_off += bh + admit_t;
            tie_off += admit_t;
            ties_rem -= admit_t;
        }
        int32_t *out_row = topk_out + t * topk;
        for (int64_t j = sel_off; j < topk; ++j) out_row[j] = -1;
    }
}

__launch_bounds__(256) __global__
void dsa_topk_par_write_kernel(const uint16_t *__restrict__ scores, int64_t scores_ld, const int32_t *__restrict__ ws,
                               int32_t *__restrict__ topk_out, int64_t T_len, int64_t pos0, int64_t topk, int nb) {
    __shared__ int32_t s_wsum_hi[8];
    __shared__ int32_t s_woff_hi[8];
    __shared__ int32_t s_wsum_tie[8];
    __shared__ int32_t s_woff_tie[8];
    const int64_t t = static_cast<int64_t>(blockIdx.y);
    if (t >= T_len) return;
    const int64_t P = pos0 + t + 1;
    if (P <= topk) {
        if (static_cast<int>(blockIdx.x) == 0) {
            int32_t *out_row = topk_out + t * topk;
            for (int64_t j = threadIdx.x; j < topk; j += 256) {
                out_row[j] = (j < P) ? static_cast<int32_t>(j) : -1;
            }
        }
        return;
    }
    const int blk = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int32_t *w = ws + t * kTopkWsRow;

    const uint16_t cutoff = static_cast<uint16_t>(w[kTopkOffState + 2]);
    const int32_t ties_needed = w[kTopkOffState + 3];
    const int32_t sel_base = w[kTopkOffSelOff + blk];
    const int32_t tie_base = w[kTopkOffTieOff + blk];

    const int64_t lo = (P * blk) / nb;
    const int64_t hi = (P * (blk + 1)) / nb;
    const int64_t span = hi - lo;
    const int64_t rb = lo + (span * tid) / 256;
    const int64_t re = lo + (span * (tid + 1)) / 256;

    const uint16_t *sc_row = scores + t * scores_ld;
    int32_t c_hi = 0, c_tie = 0;
    for (int64_t s = rb; s < re; ++s) {
        const uint16_t key = sc_row[s];
        if (key > cutoff) ++c_hi;
        else if (key == cutoff) ++c_tie;
    }

    const int32_t off_hi = topk_block_excl_scan(c_hi, lane, warp, s_wsum_hi, s_woff_hi);
    const int32_t off_tie = topk_block_excl_scan(c_tie, lane, warp, s_wsum_tie, s_woff_tie);

    int32_t *out_row = topk_out + t * topk;
    int32_t pos_hi = off_hi;
    int32_t pos_tie = off_tie;
    const int32_t total_hi_in_blk = w[kTopkOffCntHi + blk];
    for (int64_t s = rb; s < re; ++s) {
        const uint16_t key = sc_row[s];
        if (key > cutoff) {
            out_row[sel_base + pos_hi++] = static_cast<int32_t>(s);
        } else if (key == cutoff) {
            if (tie_base + pos_tie < ties_needed) {
                out_row[sel_base + total_hi_in_blk + pos_tie] = static_cast<int32_t>(s);
            }
            ++pos_tie;
        }
    }
}

template <typename T>
__launch_bounds__(256) __global__
void dsa_indexer_weights_proj_kernel(const T *__restrict__ x, const float *__restrict__ w_f32, float *__restrict__ out,
                                     int64_t T_len, int64_t H_idx, int64_t D, float scale) {
    __shared__ float smem[8];
    const int64_t h = static_cast<int64_t>(blockIdx.x);
    const int64_t t = static_cast<int64_t>(blockIdx.y);
    if (h >= H_idx || t >= T_len) return;
    float dot = 0.0f;
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
        dot += load(x, t * D + d) * w_f32[h * D + d];
    }
    const float tot = block_sum_256(dot, smem);
    if (threadIdx.x == 0) out[t * H_idx + h] = tot * scale;
}

template <typename T>
__launch_bounds__(256) __global__
void copy_k_idx_kernel(const T *__restrict__ k_in, T *__restrict__ k_cache, int64_t T_len, int64_t pos0, int64_t D,
                       const int32_t *__restrict__ block_table, int64_t page_stride_elems) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= T_len * D) return;
    const int64_t t = idx / D;
    const int64_t d = idx - t * D;
    const int64_t p = pos0 + t;
    const int64_t dst = block_table
        ? (static_cast<int64_t>(block_table[p >> 8]) * page_stride_elems + (p & 255) * D + d)
        : (p * D + d);
    k_cache[dst] = k_in[idx];
}

}  // namespace

size_t dsa_topk_workspace_bytes(int64_t max_T) {
    return (max_T <= 0) ? 0 : static_cast<size_t>(max_T) * kTopkWsRow * sizeof(int32_t);
}

void dsa_indexer_scores_topk(const void *q_idx, const void *k_cache, const float *w_idx, int32_t *topk_out,
                             uint16_t *scores_ws, int64_t scores_ld, int64_t T, int64_t pos0, int64_t H_idx,
                             int64_t D_idx, int64_t topk, float weights_scale, Act act, hipStream_t stream,
                             void *topk_ws, const int32_t *block_table, int64_t page_stride_bytes) {
    if (T <= 0) return;
    STRIX_CHECK(H_idx <= 8 && D_idx == 128, "dsa_indexer_scores_topk: expected H_idx<=8, D_idx=128");
    const int64_t elem_bytes = (act == Act::BF16) ? 2 : 4;
    if (block_table != nullptr) {
        STRIX_CHECK(page_stride_bytes > 0 && (page_stride_bytes % elem_bytes) == 0,
                    "dsa_indexer_scores_topk: invalid page_stride_bytes=", page_stride_bytes);
    }
    const int64_t page_stride_elems = block_table ? (page_stride_bytes / elem_bytes) : 0;
    if (pos0 + T > topk && q_idx != nullptr) {
        STRIX_CHECK(scores_ws != nullptr && scores_ld >= pos0 + T,
                    "dsa_indexer_scores_topk: scores_ws required when pos0 + T > topk");
        if (act == Act::BF16 && T >= 16) {
            const dim3 grid_sc(static_cast<unsigned>((pos0 + T + 63) / 64), static_cast<unsigned>((T + 15) / 16));
            hipLaunchKernelGGL(dsa_indexer_scores_wmma_kernel, grid_sc, dim3(128), 0, stream,
                               static_cast<const uint16_t *>(q_idx), static_cast<const uint16_t *>(k_cache), w_idx,
                               scores_ws, scores_ld, T, pos0, H_idx, topk, weights_scale, block_table,
                               page_stride_elems);
        } else {
            const dim3 grid_sc(static_cast<unsigned>((pos0 + T + 15) / 16), static_cast<unsigned>((T + 7) / 8));
            if (act == Act::BF16) {
                hipLaunchKernelGGL(dsa_indexer_scores_coalesced_kernel<uint16_t>, grid_sc, dim3(256), 0, stream,
                                   static_cast<const uint16_t *>(q_idx), static_cast<const uint16_t *>(k_cache), w_idx,
                                   scores_ws, scores_ld, T, pos0, H_idx, D_idx, topk, weights_scale, block_table,
                                   page_stride_elems);
            } else {
                hipLaunchKernelGGL(dsa_indexer_scores_coalesced_kernel<float>, grid_sc, dim3(256), 0, stream,
                                   static_cast<const float *>(q_idx), static_cast<const float *>(k_cache), w_idx,
                                   scores_ws, scores_ld, T, pos0, H_idx, D_idx, topk, weights_scale, block_table,
                                   page_stride_elems);
            }
        }
        STRIX_HIP_CHECK(hipGetLastError(), "dsa_indexer_scores launch");
    }

    if (topk_ws != nullptr && (pos0 + T) > topk) {
        const int64_t P_max = pos0 + T;
        int nb = static_cast<int>((P_max + 4095) / 4096);
        if (nb > kTopkParNbMax) nb = kTopkParNbMax;
        if (nb < 1) nb = 1;
        STRIX_HIP_CHECK(hipMemsetAsync(topk_ws, 0, dsa_topk_workspace_bytes(T), stream), "topk_ws memset");
        int32_t *ws = static_cast<int32_t *>(topk_ws);
        const dim3 grid(static_cast<unsigned>(nb), static_cast<unsigned>(T));
        hipLaunchKernelGGL(dsa_topk_par_hi_kernel, grid, dim3(256), 0, stream, scores_ws, scores_ld, ws, T, pos0, topk,
                           nb);
        hipLaunchKernelGGL(dsa_topk_par_lo_kernel, grid, dim3(256), 0, stream, scores_ws, scores_ld, ws, T, pos0, topk,
                           nb);
        hipLaunchKernelGGL(dsa_topk_par_count_kernel, grid, dim3(256), 0, stream, scores_ws, scores_ld, ws, topk_out, T,
                           pos0, topk, nb);
        hipLaunchKernelGGL(dsa_topk_par_write_kernel, grid, dim3(256), 0, stream, scores_ws, scores_ld, ws, topk_out, T,
                           pos0, topk, nb);
    } else {
        hipLaunchKernelGGL(dsa_topk_select_kernel, dim3((unsigned)T), dim3(256), 0, stream, scores_ws, scores_ld,
                           topk_out, T, pos0, topk);
    }
    STRIX_HIP_CHECK(hipGetLastError(), "dsa_topk launch");
}

void dsa_indexer_weights_proj(const void *x, const float *w_f32, float *out_f32, int64_t T, int64_t H_idx, int64_t D,
                              float scale, Act act, hipStream_t stream) {
    if (T <= 0) return;
    const dim3 grid(static_cast<unsigned>(H_idx), static_cast<unsigned>(T));
    if (act == Act::BF16) {
        hipLaunchKernelGGL(dsa_indexer_weights_proj_kernel<uint16_t>, grid, dim3(256), 0, stream,
                           static_cast<const uint16_t *>(x), w_f32, out_f32, T, H_idx, D, scale);
    } else {
        hipLaunchKernelGGL(dsa_indexer_weights_proj_kernel<float>, grid, dim3(256), 0, stream,
                           static_cast<const float *>(x), w_f32, out_f32, T, H_idx, D, scale);
    }
    STRIX_HIP_CHECK(hipGetLastError(), "dsa_indexer_weights_proj launch");
}

void copy_k_idx(const void *k_in, void *k_cache, int64_t T, int64_t pos0, int64_t D, Act act, hipStream_t stream,
                const int32_t *block_table, int64_t page_stride_bytes) {
    if (T <= 0) return;
    const int64_t elem_bytes = (act == Act::BF16) ? 2 : 4;
    if (block_table != nullptr) {
        STRIX_CHECK(page_stride_bytes > 0 && (page_stride_bytes % elem_bytes) == 0,
                    "copy_k_idx: invalid page_stride_bytes=", page_stride_bytes);
    }
    const int64_t page_stride_elems = block_table ? (page_stride_bytes / elem_bytes) : 0;
    const dim3 grid(static_cast<unsigned>((T * D + 255) / 256));
    if (act == Act::BF16) {
        hipLaunchKernelGGL(copy_k_idx_kernel<uint16_t>, grid, dim3(256), 0, stream,
                           static_cast<const uint16_t *>(k_in), static_cast<uint16_t *>(k_cache), T, pos0, D,
                           block_table, page_stride_elems);
    } else {
        hipLaunchKernelGGL(copy_k_idx_kernel<float>, grid, dim3(256), 0, stream, static_cast<const float *>(k_in),
                           static_cast<float *>(k_cache), T, pos0, D, block_table, page_stride_elems);
    }
    STRIX_HIP_CHECK(hipGetLastError(), "copy_k_idx launch");
}

}  // namespace strix::kernels
