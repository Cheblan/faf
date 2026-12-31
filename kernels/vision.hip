#include "kernels/vision.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/math_utils.hpp"
#include "kernels/wmma.hpp"
#include "kernels/wmma_gemm.hpp"

#include <cmath>
#include <cstdint>

namespace faf::kernels {

namespace {

template <typename T> __device__ inline float load_as_f32(const T *p);
template <> __device__ inline float load_as_f32<float>(const float *p) { return *p; }
template <> __device__ inline float load_as_f32<uint16_t>(const uint16_t *p) { return bf16_bits_to_f32(*p); }
template <typename T> __device__ inline void store_f32(T *p, float v);
template <> __device__ inline void store_f32<float>(float *p, float v) { *p = v; }
template <> __device__ inline void store_f32<uint16_t>(uint16_t *p, float v) { *p = f32_to_bf16_bits(v); }

constexpr int kThreads = 256;
constexpr int kGemmThreads = 512;

// ---------------------------------------------------------------- layernorm
// One block per row; FP32 stats (block reduce), write back after the reads of the row are done.
template <typename T>
__global__ void __launch_bounds__(kThreads) layernorm_kernel(const T *x, const float *g, const float *beta, T *out,
                                                             int64_t d, float eps) {
    const int64_t row = blockIdx.x;
    const T *xr = x + row * d;
    __shared__ float swarp[2][kThreads / 32];
    __shared__ float s_mean, s_inv;
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nwarp = kThreads / 32;
    // Two-pass (mean, then central second moment) like torch's layer_norm: one-pass E[x^2] - mean^2
    // cancels on the ViT's outlier columns (values in the thousands).
    float sum = 0;
    for (int64_t k = threadIdx.x; k < d; k += kThreads) sum += load_as_f32(xr + k);
    for (int o = 16; o; o >>= 1) sum += __shfl_down_sync(~0ull, sum, o);
    if (lane == 0) swarp[0][wid] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0;
        for (int i = 0; i < nwarp; ++i) m += swarp[0][i];
        s_mean = m / (float)d;
    }
    __syncthreads();
    const float mean = s_mean;
    float sq = 0;
    for (int64_t k = threadIdx.x; k < d; k += kThreads) {
        const float c = load_as_f32(xr + k) - mean;
        sq += c * c;
    }
    for (int o = 16; o; o >>= 1) sq += __shfl_down_sync(~0ull, sq, o);
    if (lane == 0) swarp[1][wid] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float q = 0;
        for (int i = 0; i < nwarp; ++i) q += swarp[1][i];
        s_inv = rsqrtf(q / (float)d + eps);
    }
    __syncthreads();
    const float inv = s_inv;
    T *orow = out + row * d;
    for (int64_t k = threadIdx.x; k < d; k += kThreads)
        store_f32(orow + k, (load_as_f32(xr + k) - mean) * inv * g[k] + beta[k]);
}

// ---------------------------------------------------------------- gelu
__device__ inline float gelu_one(float x, bool tanh_form) {
    if (tanh_form) return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));
}

template <typename T>
__global__ void __launch_bounds__(kThreads) gelu_kernel(T *x, int64_t n, bool tanh_form) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x)
        store_f32(x + i, gelu_one(load_as_f32(x + i), tanh_form));
}

// ---------------------------------------------------------------- position-table resample add
template <typename T>
__global__ void __launch_bounds__(kThreads) pos_add_kernel(const T *in, const uint16_t *table, const int32_t *idx,
                                                           const float *w, T *out, int64_t d, int64_t taps) {
    const int64_t row = blockIdx.x;
    const T *xr = in + row * d;
    const int32_t *ir = idx + row * taps;
    const float *wr = w + row * taps;
    float wt[4];
    const uint16_t *tp[4];
    const int nt = (int)taps;
    for (int t = 0; t < nt && t < 4; ++t) { wt[t] = wr[t]; tp[t] = table + (int64_t)ir[t] * d; }
    T *orow = out + row * d;
    for (int64_t k = threadIdx.x; k < d; k += kThreads) {
        float acc = load_as_f32(xr + k);
        for (int t = 0; t < nt && t < 4; ++t) acc += wt[t] * bf16_bits_to_f32(tp[t][k]);
        store_f32(orow + k, acc);
    }
}

// ---------------------------------------------------------------- rope (q, k slices of fused qkv)
// Row -> (h, w) from the grid in merge-block order (the tower's patch order).
__device__ inline void grid_hw(int64_t r, int64_t grid_h, int64_t grid_w, int64_t merge, int64_t &h, int64_t &w) {
    const int64_t blocks_w = grid_w / merge, m2 = merge * merge;
    const int64_t blk = r / m2, sub = r % m2;
    h = (blk / blocks_w) * merge + sub / merge;
    w = (blk % blocks_w) * merge + sub % merge;
}

template <typename T>
__global__ void __launch_bounds__(kThreads) rope_qk_kernel(T *qkv, int64_t n, int64_t heads, int64_t hd,
                                                           int64_t grid_h, int64_t grid_w, int64_t merge,
                                                           float theta) {
    const int64_t row = blockIdx.x;
    if (row >= n) return;
    int64_t h, w;
    grid_hw(row, grid_h, grid_w, merge, h, w);
    const int64_t spatial = hd / 2, nf = spatial / 2;  // 36, 18
    const float step = 1.0f / spatial;
    T *qrow = qkv + row * (3 * heads * hd);
    // One thread owns a full rotate_half PAIR (d, d + spatial) - never a single element - so no thread can
    // read a partner another thread already rotated. q columns [0, heads*hd), k columns [heads*hd, 2*).
    for (int64_t e = threadIdx.x; e < 2 * heads * spatial; e += kThreads) {
        const int64_t d = e % spatial, head = e / spatial;  // head counts q|k slices (2 * heads)
        const int64_t col = head * hd + d;                 // contiguous across the q and k slices
        const int64_t fi = d >= 2 * nf ? d - 2 * nf : d;  // [h | w | h | w]: the second half mirrors
        const bool use_w = fi >= nf && fi < 2 * nf;
        const float pos = (float)(use_w ? w : h);
        const float freq = powf(theta, -(float)(2 * (fi % nf)) * step);
        const float ang = pos * freq;
        const float c = cosf(ang), s = sinf(ang);
        const float a = load_as_f32(qrow + col), b = load_as_f32(qrow + col + spatial);
        store_f32(qrow + col, a * c - b * s);
        store_f32(qrow + col + spatial, b * c + a * s);
    }
}

// ---------------------------------------------------------------- GEMM + bias (single-rounding epilogue)
// One thread per output element y[m, n] = dot(x[m, :], W[n, :]) + bias[n]: dev-stage simple form (the ViT
// runs once per image; the x row is shared by the block and the W rows are L2-resident across m). The
// tuned path can later swap under the same contract.
template <typename T>
__global__ void __launch_bounds__(kThreads) linear_bias_kernel(const T *x, const uint16_t *w, const T *bias, T *y,
                                                              int64_t M, int64_t N, int64_t K) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    const int64_t m = idx / N, n = idx % N;
    const T *xr = x + m * K;
    const uint16_t *wr = w + n * K;
    float acc = 0.f;
    for (int64_t k = 0; k < K; ++k) acc += load_as_f32(xr + k) * bf16_bits_to_f32(wr[k]);
    store_f32(y + idx, acc + load_as_f32(bias + n));
}

// ---------------------------------------------------------------- GEMM + bias, BF16 activations (WMMA)
// y[m, n] = dot(x[m, :], W[n, :]) + bias[n] on the matrix cores: block 64 x-rows by 128 W-rows, 8 waves as 2 x 4,
// each wave 32 x 32 = 2 x 2 16x16 tiles. A K slice of 64 of both tiles is staged in LDS (rows padded to 72 so the
// 16-byte fragment reads spread over banks); x and W are both BF16, so the fragments are the stored values - no
// extra rounding, FP32 accumulation. Rows past M / N and K past the end are zero-filled; the host requires
// K % 16 == 0 (every tower K is) and 16-byte aligned x / w, so a 16-wide K run is all in or all out. The bias is
// added to the FP32 accumulator before the one rounding, as in linear_bias_kernel.
constexpr int kGemmBM = 128, kGemmBN = 128, kGemmBK = 64, kGemmLd = kGemmBK + 8;
// 16 waves (4x4) per 128x128 block: same 32x32 register blocking per wave as the old 64x128/8-wave
// shape, but the weight tile is read M/128 times instead of M/64 - the DiT GEMMs re-read w from DRAM
// once per M block, and at M=27280 that re-read (8 GB per qkv call) was the bandwidth wall.

template <int kBM, int kNT>
__global__ void __launch_bounds__(kNT) linear_bias_wmma_kernel(const uint16_t *x, const uint16_t *w,
                                                                   const uint16_t *bias, uint16_t *y, int64_t M,
                                                                   int64_t N, int64_t K) {
    __shared__ __attribute__((aligned(16))) uint16_t xs[kBM * kWmmaLd];
    __shared__ __attribute__((aligned(16))) uint16_t ws[kGemmBN * kWmmaLd];
    __shared__ int64_t xoff[kBM];
    const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int wm = wave / 4, wn = wave % 4;  // wave's 32 x 32 sub-tile
    const int64_t m0 = (int64_t)blockIdx.y * kBM, n0 = (int64_t)blockIdx.x * kGemmBN;
    const int rows_x = (int)min<int64_t>(kBM, M - m0), rows_w = (int)min<int64_t>(kGemmBN, N - n0);
    if (threadIdx.x < kBM) xoff[threadIdx.x] = (m0 + threadIdx.x) * K;
    wmma_f32x8 acc[2][2] = {};
    __syncthreads();
    // Software pipeline: fetch the next K slice while the matrix units consume the staged one (the
    // linear_bf16w_wmma_kernel scheme). The sync-stage version of this kernel measured 1.57x slower
    // at M=27280 K=3072 (bench_dit_gemm: 25.5 ms vs 16.3 ms) - the DiT's qkv/o GEMMs are that shape.
    WmmaXTile<uint16_t, kBM, 64, false, kNT> xt;
    WmmaWBf16<kGemmBN, kNT> wt;
    xt.fetch(x, xoff, rows_x, 0);
    wt.fetch(w, n0, rows_w, K, 0);
    for (int64_t k0 = 0; k0 < K; k0 += kWmmaKC) {
        xt.stage(xs, nullptr);
        wt.stage(ws);
        lds_barrier();
        if (k0 + kWmmaKC < K) {
            xt.fetch(x, xoff, rows_x, k0 + kWmmaKC);
            wt.fetch(w, n0, rows_w, K, k0 + kWmmaKC);
        }
        wmma_step<2, 2>(xs, ws, wm * 32, wn * 32, acc);
        lds_barrier();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int64_t n = n0 + wn * 32 + j * 16 + lane % 16;
            if (n >= N) continue;
            const float bn = bf16_bits_to_f32(bias[n]);
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int64_t m = m0 + wm * 32 + i * 16 + wmma_c_row(v);
                if (m < M) y[m * N + n] = f32_to_bf16_bits(acc[i][j][v] + bn);
            }
        }
}

// Sync-stage variant of the WMMA linear+bias: wins at long K (ffn_dn, K=14336: 228.6 ms vs 269.8 ms
// pipelined at M=27280) where the prefetch machinery costs more than it hides; the pipelined kernel
// wins at the K=3072 projection shapes (16.3 ms vs 25.5 ms). The wrapper below picks per shape.
__global__ void __launch_bounds__(kGemmThreads) linear_bias_wmma_sync_kernel(const uint16_t *x, const uint16_t *w,
                                                                        const uint16_t *bias, uint16_t *y, int64_t M,
                                                                        int64_t N, int64_t K) {
    __shared__ __attribute__((aligned(16))) uint16_t xs[kGemmBM * kGemmLd];
    __shared__ __attribute__((aligned(16))) uint16_t ws[kGemmBN * kGemmLd];
    const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
    const int wm = wave / 4, wn = wave % 4;  // wave's 32 x 32 sub-tile
    const int64_t m0 = (int64_t)blockIdx.y * kGemmBM, n0 = (int64_t)blockIdx.x * kGemmBN;
    wmma_f32x8 acc[2][2] = {};
    for (int64_t k0 = 0; k0 < K; k0 += kGemmBK) {
        wmma_f32x8 part[2][2] = {};  // this K slice's sum, added to acc with IEEE FP32 adds (see below)
        for (int i = tid; i < (kGemmBM + kGemmBN) * (kGemmBK / 8); i += kThreads) {
            const int r = i / (kGemmBK / 8), c = (i % (kGemmBK / 8)) * 8;
            const bool is_x = r < kGemmBM;
            const int rr = is_x ? r : r - kGemmBM;
            const int64_t grow = (is_x ? m0 : n0) + rr, gk = k0 + c;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (grow < (is_x ? M : N) && gk < K)
                v = *reinterpret_cast<const uint4 *>((is_x ? x : w) + grow * K + gk);
            *reinterpret_cast<uint4 *>((is_x ? xs : ws) + rr * kGemmLd + c) = v;
        }
        __syncthreads();
        const int kn = (int)min<int64_t>(kGemmBK, K - k0);  // a multiple of 16
        for (int kk = 0; kk < kn; kk += 16) {
            wmma_bf16x16 a[2], b[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) a[i] = wmma_load_rows_a16(xs + (wm * 32 + i * 16) * kGemmLd + kk, kGemmLd);
#pragma unroll
            for (int j = 0; j < 2; ++j) b[j] = wmma_load_rows_a16(ws + (wn * 32 + j * 16) * kGemmLd + kk, kGemmLd);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) part[i][j] += wmma_bf16(a[i], b[j], wmma_f32x8{});
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j) acc[i][j] += part[i][j];
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int64_t n = n0 + wn * 32 + j * 16 + lane % 16;
            if (n >= N) continue;
            const float bn = bf16_bits_to_f32(bias[n]);
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int64_t m = m0 + wm * 32 + i * 16 + wmma_c_row(v);
                if (m < M) y[m * N + n] = f32_to_bf16_bits(acc[i][j][v] + bn);
            }
        }
}

// ---------------------------------------------------------------- merge regroup (pure permutation)
template <typename T>
__global__ void __launch_bounds__(kThreads) merge_regroup_kernel(const T *in, T *out, int64_t d, int64_t m2,
                                                                int64_t total) {
    for (int64_t o = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; o < total; o += (int64_t)gridDim.x * blockDim.x) {
        const int64_t md = m2 * d;
        const int64_t u = o / md, rem = o % md, slot = rem / d, c = rem % d;
        store_f32(out + o, load_as_f32(in + (u * m2 + slot) * d + c));
    }
}
// ---------------------------------------------------------------- embedding-row scatter (pure copy)
// One block per image row: copies*d consecutive elements (stream copy c at offset c * d) of the merged
// row, written at the target row's stride out_ts (>= copies * d).
template <typename T>
__global__ void __launch_bounds__(kThreads) embedding_scatter_kernel(T *x, const int32_t *row_dev, const T *merged,
                                                                    int64_t d, int64_t out_ts, int64_t width) {
    const int64_t r = blockIdx.x;
    T *dst = x + (int64_t)row_dev[r] * out_ts;
    const T *src = merged + r * d;
    for (int64_t e = threadIdx.x; e < width; e += kThreads) store_f32(dst + e, load_as_f32(src + e % d));
}

// ---------------------------------------------------------------- attention, BF16 (WMMA, online softmax)
// Block (128 query rows, head), 8 waves of 16 rows; keys in tiles of 64. Per tile: K [64 keys x hd] and V transposed
// [hd x 64 keys] staged in LDS (head dim zero-padded to kAttnD = 80, 5 WMMA K steps), S = Q K^T on the matrix cores
// (fresh accumulator per 16-wide step, summed with FP32 adds - as the GEMM), scaled, keys past n masked, running max
// / sum per row in FP32 with exp2 on log2e-prescaled scores, P rounded to BF16 (via LDS, accumulator -> A-fragment layout) for O += P V.
// Accumulator element v of lane l is row 2v + l / 16, column l % 16, so a row's 16 columns sit in one half-wave and
// its max / sum reduce over xor 1, 2, 4, 8. The host requires hd % 8 == 0, hd <= kAttnD, 16-byte aligned qkv rows.
constexpr int kAttnRows = 128, kAttnKeys = 64, kAttnD = 80, kAttnLd = kAttnD + 8, kAttnKLd = kAttnKeys + 8;
constexpr int kAttnThreads = 256;  // 8 waves x 16 rows

// DiT image attention: hd=128, SEPARATE strided q/k/v (not a packed qkv), asymmetric n_q/n_kv, optional causal
// mask. Query tile 128 rows (8 waves x 16), key tile 32; head dim staged at 128 (8 WMMA K steps). LDS: qs
// 128*136 + ks 32*136 + vt 128*40 = ~52.5 KiB (< 64 KiB); P reuses the Q staging rows. n_kv above
// kDitAttnMinWmma takes this matrix-core path; smaller n_kv stays on the scalar kernel (cheap, verified).
// DIAT_ABL: timing-only ablation switch for the self-attn kernel (0 = shipped; 1 = staging+barriers
// only; 2 = no online softmax; 3 = no V transpose scatter). Never enabled in production builds.
#ifndef DIAT_ABL
#define DIAT_ABL 0
#endif

// LDS strides: 132/36 elements = 66/18 words = 2 mod 4, so a 16-row fragment's lanes 0..15 hit 16
// distinct banks (ld%8==0, i.e. 4 mod 4 == 0, forces the 2-way l/l+8 conflict; 4B-aligned rows with
// the 8x32-bit loader wmma_load_rows avoid both). Verified by the DIAT_ABL budget: fragment LDS
// reads were ~59% of the kernel and the V-transpose scatter another ~16% (16-way bank conflict).
constexpr int kDitRows = 128, kDitKeys = 32, kDitD = 128, kDitLd = 132, kDitKLd = 36;
constexpr int kDitThreads = 256;
constexpr int64_t kDitAttnMinWmma = 1024;
// Cross-attention has few keys (text length) but many queries (image tokens); the scalar kernel
// pays warp-per-query-row over every key, so a large n_q dominates even at small n_kv. Measured
// (bench_dit_attn): the matrix core wins by >10x once n_q passes ~2k, while n_kv stays 512.
constexpr int64_t kDitAttnCrossWmmaMin = 2048;

__global__ void __launch_bounds__(kAttnThreads) attn_wmma_kernel(const uint16_t *qkv, uint16_t *out, int64_t n,
                                                                 int64_t heads, int64_t hd, float scale) {
    __shared__ __attribute__((aligned(16))) uint16_t qs[kAttnRows * kAttnLd];
    __shared__ __attribute__((aligned(16))) uint16_t ks[kAttnKeys * kAttnLd];
    __shared__ __attribute__((aligned(16))) uint16_t vt[kAttnD * kAttnKLd];
    const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
    const int64_t q0 = (int64_t)blockIdx.x * kAttnRows, hh = blockIdx.y, stride = 3 * heads * hd;
    const int dv = (int)hd / 8;  // uint4 loads per row
    // Scores in the log2 domain: exp(x * scale) = exp2(x * scale * log2 e) - the hardware exp2, ~1 ulp.
    const float scale_log2e = scale * 1.4426950408889634f;
    // Q rows (zero past n and past hd).
    for (int i = tid; i < kAttnRows * (kAttnD / 8); i += kAttnThreads) {
        const int r = i / (kAttnD / 8), c = i % (kAttnD / 8);
        uint4 v = make_uint4(0, 0, 0, 0);
        if (q0 + r < n && c < dv) v = *reinterpret_cast<const uint4 *>(qkv + (q0 + r) * stride + hh * hd + c * 8);
        *reinterpret_cast<uint4 *>(qs + r * kAttnLd + c * 8) = v;
    }
    __syncthreads();
    wmma_bf16x16 qa[kAttnD / 16];
#pragma unroll
    for (int d = 0; d < kAttnD / 16; ++d) qa[d] = wmma_load_rows_a16(qs + wave * 16 * kAttnLd + d * 16, kAttnLd);
    wmma_f32x8 o[kAttnD / 16] = {};
    float mrow[8], lrow[8];
#pragma unroll
    for (int v = 0; v < 8; ++v) mrow[v] = -INFINITY, lrow[v] = 0.f;
    // P reuses the Q staging rows: every wave holds its Q fragments in registers before the loop's first barrier.
    static_assert(kAttnThreads / 32 * 16 * kAttnKLd <= kAttnRows * kAttnLd, "P must fit in the Q staging area");
    uint16_t *pw = qs + wave * 16 * kAttnKLd;
    for (int64_t k0 = 0; k0 < n; k0 += kAttnKeys) {
        __syncthreads();  // the previous tile's K / V reads are done
        for (int i = tid; i < kAttnKeys * (kAttnD / 8); i += kAttnThreads) {
            const int r = i / (kAttnD / 8), c = i % (kAttnD / 8);
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (k0 + r < n && c < dv) {
                const uint16_t *row = qkv + (k0 + r) * stride + hh * hd + c * 8;
                kv = *reinterpret_cast<const uint4 *>(row + heads * hd);
                vv = *reinterpret_cast<const uint4 *>(row + 2 * heads * hd);
            }
            *reinterpret_cast<uint4 *>(ks + r * kAttnLd + c * 8) = kv;
            const uint16_t *ve = reinterpret_cast<const uint16_t *>(&vv);
#pragma unroll
            for (int e = 0; e < 8; ++e) vt[(c * 8 + e) * kAttnKLd + r] = ve[e];
        }
        __syncthreads();
        // S for this wave's 16 rows x 64 keys: 4 tiles of 16 keys.
        wmma_f32x8 sc[kAttnKeys / 16];
#pragma unroll
        for (int t = 0; t < kAttnKeys / 16; ++t) {
            sc[t] = wmma_f32x8{};
#pragma unroll
            for (int d = 0; d < kAttnD / 16; ++d)
                sc[t] = wmma_bf16(qa[d], wmma_load_rows_a16(ks + t * 16 * kAttnLd + d * 16, kAttnLd), sc[t]);  // K = 80: short chain
            const bool masked = k0 + t * 16 + lane % 16 >= n;
#pragma unroll
            for (int v = 0; v < 8; ++v) sc[t][v] = masked ? -INFINITY : sc[t][v] * scale_log2e;
        }
        // Online softmax per row (v), over the half-wave's 16 lanes.
        float alpha[8];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            float mx = fmaxf(fmaxf(sc[0][v], sc[1][v]), fmaxf(sc[2][v], sc[3][v]));
#pragma unroll
            for (int o2 = 1; o2 < 16; o2 <<= 1) mx = fmaxf(mx, __shfl_xor(mx, o2, 32));
            const float mnew = fmaxf(mrow[v], mx);
            alpha[v] = exp2f(mrow[v] - mnew);  // exp2(-inf) = 0 on the first tile
            float sum = 0.f;
#pragma unroll
            for (int t = 0; t < kAttnKeys / 16; ++t) {
                const float pv = exp2f(sc[t][v] - mnew);
                sum += pv;
                pw[wmma_c_row(v) * kAttnKLd + t * 16 + lane % 16] = f32_to_bf16_bits(pv);
            }
#pragma unroll
            for (int o2 = 1; o2 < 16; o2 <<= 1) sum += __shfl_xor(sum, o2, 32);
            lrow[v] = lrow[v] * alpha[v] + sum;
            mrow[v] = mnew;
        }
#pragma unroll
        for (int d = 0; d < kAttnD / 16; ++d)
#pragma unroll
            for (int v = 0; v < 8; ++v) o[d][v] *= alpha[v];
        __syncthreads();  // P written (each wave reads only its own rows, but the block shares the barrier)
        // P V for this tile chained over its 64 keys on the matrix core, then added to O with FP32 adds (the long
        // accumulation over all keys stays IEEE, as the GEMM's).
        wmma_f32x8 op[kAttnD / 16] = {};
#pragma unroll
        for (int t = 0; t < kAttnKeys / 16; ++t) {
            const wmma_bf16x16 pa = wmma_load_rows_a16(pw + t * 16, kAttnKLd);
#pragma unroll
            for (int d = 0; d < kAttnD / 16; ++d)
                op[d] = wmma_bf16(pa, wmma_load_rows_a16(vt + d * 16 * kAttnKLd + t * 16, kAttnKLd), op[d]);
        }
#pragma unroll
        for (int d = 0; d < kAttnD / 16; ++d) o[d] += op[d];
    }
#pragma unroll
    for (int d = 0; d < kAttnD / 16; ++d) {
        const int64_t col = d * 16 + lane % 16;
        if (col >= hd) continue;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int64_t row = q0 + wave * 16 + wmma_c_row(v);
            if (row < n) out[row * heads * hd + hh * hd + col] = f32_to_bf16_bits(o[d][v] / lrow[v]);
        }
    }
}

// BF16 WMMA flash-attention for the DiT's split/strided/causal attention at hd=128. Same tiling + online-softmax
// scheme as attn_wmma_kernel (log2-domain exp2, P rounded to BF16 via LDS for the P V matrix-core step) but with
// independent q/k/v pointers + row strides, asymmetric n_q/n_kv, and a causal mask (query row r sees keys
// j <= r + causal_off; causal_off < 0 = every query sees all keys). Keys past n_kv and rows past n_q are masked.
template<int kD>
__global__ void __launch_bounds__(kDitThreads)
    dit_attn_split_wmma_kernel(const uint16_t *q, const uint16_t *k, const uint16_t *v, uint16_t *out, int64_t n_q,
                               int64_t n_kv, int64_t q_ts, int64_t k_ts, int64_t v_ts, int64_t o_ts, float scale,
                               int64_t causal_off) {
    // Head dim is a template param so this tiled matrix-core path serves hd=128 (video self/cross
    // attention) and hd=64 (audio<->video cross attention). Shadow the hd=128 globals so the body
    // below stays head-dim agnostic.
    constexpr int kDitD = kD;
    constexpr int kDitLd = kD + 4;
    __shared__ __attribute__((aligned(16))) uint16_t qs[kDitRows * kDitLd];
    __shared__ __attribute__((aligned(16))) uint16_t ks[kDitKeys * kDitLd];
    __shared__ __attribute__((aligned(16))) uint16_t vt[kDitD * kDitKLd];
    const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
    const int64_t q0 = (int64_t)blockIdx.x * kDitRows, hh = blockIdx.y;
    const float scale_log2e = scale * 1.4426950408889634f;
    for (int i = tid; i < kDitRows * (kDitD / 8); i += kDitThreads) {
        const int r = i / (kDitD / 8), c = i % (kDitD / 8);
        uint4 val = make_uint4(0, 0, 0, 0);
        if (q0 + r < n_q) val = *reinterpret_cast<const uint4 *>(q + (q0 + r) * q_ts + hh * kDitD + c * 8);
        *reinterpret_cast<uint4 *>(qs + r * kDitLd + c * 8) = val;
    }
    __syncthreads();
    wmma_bf16x16 qa[kDitD / 16];
#pragma unroll
    for (int d = 0; d < kDitD / 16; ++d) qa[d] = wmma_load_rows(qs + wave * 16 * kDitLd + d * 16, kDitLd);
    wmma_f32x8 o[kDitD / 16] = {};
    float mrow[8], lrow[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) mrow[t] = -INFINITY, lrow[t] = 0.f;
    static_assert(kDitThreads / 32 * 16 * kDitKLd <= kDitRows * kDitLd, "P must fit in the Q staging area");
    uint16_t *pw = qs + wave * 16 * kDitKLd;
    for (int64_t k0 = 0; k0 < n_kv; k0 += kDitKeys) {
        __syncthreads();
#if DIAT_ABL == 4
        // timing/correctness probe: reload Q fragments from LDS each tile to free the 64 VGPRs
        // they occupy across the whole loop (occupancy experiment, not shipped).
#pragma unroll
        for (int d = 0; d < kDitD / 16; ++d) qa[d] = wmma_load_rows(qs + wave * 16 * kDitLd + d * 16, kDitLd);
#endif
        // r fastest within a warp: the V transpose scatter (vt[(c*8+e)*ld + r]) then writes 32
        // consecutive banks per lane instead of a 16-way conflict; K staging drops 4-way -> 2-way.
        // Global K/V loads lose row coalescing (32 rows x 16B), but staging is ~0.6% of the kernel.
        for (int i = tid; i < kDitKeys * (kDitD / 8); i += kDitThreads) {
            const int r = i % kDitKeys, c = i / kDitKeys;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (k0 + r < n_kv) {
                kv = *reinterpret_cast<const uint4 *>(k + (k0 + r) * k_ts + hh * kDitD + c * 8);
                vv = *reinterpret_cast<const uint4 *>(v + (k0 + r) * v_ts + hh * kDitD + c * 8);
            }
            *reinterpret_cast<uint4 *>(ks + r * kDitLd + c * 8) = kv;
#if DIAT_ABL == 3
            // timing-only: no V transpose scatter (layout wrong for PV on purpose)
            *reinterpret_cast<uint4 *>(vt + r * kDitKLd + c * 8) = vv;
#else
            const uint16_t *ve = reinterpret_cast<const uint16_t *>(&vv);
#pragma unroll
            for (int e = 0; e < 8; ++e) vt[(c * 8 + e) * kDitKLd + r] = ve[e];
#endif
        }
        __syncthreads();
#if DIAT_ABL == 1
        // timing-only: staging + barriers only, no compute
        continue;
#endif
        wmma_f32x8 sc[kDitKeys / 16];
#pragma unroll
        for (int t = 0; t < kDitKeys / 16; ++t) {
            sc[t] = wmma_f32x8{};
#pragma unroll
            for (int d = 0; d < kDitD / 16; ++d)
                sc[t] = wmma_bf16(qa[d], wmma_load_rows(ks + t * 16 * kDitLd + d * 16, kDitLd), sc[t]);
            const int64_t col_g = k0 + t * 16 + (lane % 16);
#pragma unroll
            for (int rv = 0; rv < 8; ++rv) {
                const int64_t row_g = q0 + wave * 16 + wmma_c_row(rv);
                const bool bad = col_g >= n_kv || row_g >= n_q || (causal_off >= 0 && col_g > row_g + causal_off);
                sc[t][rv] = bad ? -INFINITY : sc[t][rv] * scale_log2e;
            }
        }
#if DIAT_ABL == 2
        // timing-only: no online softmax; P = raw scores rounded to bf16
        {
#pragma unroll
            for (int t = 0; t < kDitKeys / 16; ++t)
#pragma unroll
                for (int rv = 0; rv < 8; ++rv)
                    pw[wmma_c_row(rv) * kDitKLd + t * 16 + (lane % 16)] = f32_to_bf16_bits(sc[t][rv]);
        }
        __syncthreads();
        wmma_f32x8 op[kDitD / 16] = {};
#pragma unroll
        for (int t = 0; t < kDitKeys / 16; ++t) {
            const wmma_bf16x16 pa = wmma_load_rows(pw + t * 16, kDitKLd);
#pragma unroll
            for (int d = 0; d < kDitD / 16; ++d)
                op[d] = wmma_bf16(pa, wmma_load_rows(vt + d * 16 * kDitKLd + t * 16, kDitKLd), op[d]);
        }
#pragma unroll
        for (int d = 0; d < kDitD / 16; ++d) o[d] += op[d];
        continue;
#endif
        float alpha[8];
#pragma unroll
        for (int rv = 0; rv < 8; ++rv) {
            float mx = fmaxf(sc[0][rv], sc[1][rv]);
#pragma unroll
            for (int o2 = 1; o2 < 16; o2 <<= 1) mx = fmaxf(mx, __shfl_xor(mx, o2, 32));
            const float mnew = fmaxf(mrow[rv], mx);
            alpha[rv] = exp2f(mrow[rv] - mnew);
            float sum = 0.f;
#pragma unroll
            for (int t = 0; t < kDitKeys / 16; ++t) {
                const float pv = exp2f(sc[t][rv] - mnew);
                sum += pv;
                pw[wmma_c_row(rv) * kDitKLd + t * 16 + (lane % 16)] = f32_to_bf16_bits(pv);
            }
#pragma unroll
            for (int o2 = 1; o2 < 16; o2 <<= 1) sum += __shfl_xor(sum, o2, 32);
            lrow[rv] = lrow[rv] * alpha[rv] + sum;
            mrow[rv] = mnew;
        }
#pragma unroll
        for (int d = 0; d < kDitD / 16; ++d)
#pragma unroll
            for (int rv = 0; rv < 8; ++rv) o[d][rv] *= alpha[rv];
#if DIAT_ABL != 2
        __syncthreads();
        // PV accumulates straight into o (the old separate op[8] accumulator held 64 extra live
        // VGPRs through the matrix-core step - the VGPR diet that the occupancy analysis calls for).
#pragma unroll
        for (int t = 0; t < kDitKeys / 16; ++t) {
            const wmma_bf16x16 pa = wmma_load_rows(pw + t * 16, kDitKLd);
#pragma unroll
            for (int d = 0; d < kDitD / 16; ++d)
                o[d] = wmma_bf16(pa, wmma_load_rows(vt + d * 16 * kDitKLd + t * 16, kDitKLd), o[d]);
        }
#endif
    }
#pragma unroll
    for (int d = 0; d < kDitD / 16; ++d) {
        const int64_t col = d * 16 + (lane % 16);
#pragma unroll
        for (int rv = 0; rv < 8; ++rv) {
            const int64_t row = q0 + wave * 16 + wmma_c_row(rv);
            if (row < n_q) out[row * o_ts + hh * kDitD + col] = f32_to_bf16_bits(o[d][rv] / lrow[rv]);
        }
    }
}

// ---------------------------------------------------------------- attention (one segment, dense, non-causal)
// Block (row, head): 72-wide q in shared, scores over all keys in shared, softmax, PV.
template <typename T>
__global__ void __launch_bounds__(kThreads) attn_kernel(const T *qkv, T *out, int64_t n, int64_t heads, int64_t hd,
                                                        float scale) {
    const int64_t row = blockIdx.x, hh = blockIdx.y;
    const int64_t stride = 3 * heads * hd;
    const T *qbase = qkv + hh * hd, *vbase = qkv + (2 * heads * hd) + hh * hd;
    extern __shared__ float smem[];               // [n] scores, then [hd] q
    float *scores = smem;
    float *qs = smem + n;
    for (int64_t d = threadIdx.x; d < hd; d += kThreads) qs[d] = load_as_f32(qbase + row * stride + d);
    __syncthreads();
    float local_max = -INFINITY;
    for (int64_t j = threadIdx.x; j < n; j += kThreads) {
        const T *kj = qkv + heads * hd + hh * hd + j * stride;
        float dot = 0.f;
        for (int64_t d = 0; d < hd; ++d) dot += qs[d] * load_as_f32(kj + d);
        scores[j] = dot * scale;
        local_max = fmaxf(local_max, scores[j]);
    }
    // block max
    __shared__ float sred[kThreads / 32];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nwarp = kThreads / 32;
    for (int o = 16; o; o >>= 1) local_max = fmaxf(local_max, __shfl_down_sync(~0ull, local_max, o));
    if (lane == 0) sred[wid] = local_max;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = -INFINITY;
        for (int i = 0; i < nwarp; ++i) m = fmaxf(m, sred[i]);
        sred[0] = m;
    }
    __syncthreads();
    const float mx = sred[0];
    float lsum = 0.f;
    for (int64_t j = threadIdx.x; j < n; j += kThreads) {
        scores[j] = expf(scores[j] - mx);  // precise expf: the dev-stage reference parity beats the fast one
        lsum += scores[j];
    }
    float sm = lsum;
    for (int o = 16; o; o >>= 1) sm += __shfl_down_sync(~0ull, sm, o);
    __shared__ float sred2[kThreads / 32];
    if (lane == 0) sred2[wid] = sm;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < nwarp; ++i) s += sred2[i];
        sred2[0] = s;
    }
    __syncthreads();
    const float inv = 1.0f / sred2[0];
    // PV: one accumulator per output dim per thread group; threads cover hd columns, stride over keys.
    for (int64_t d = threadIdx.x; d < hd; d += kThreads) {
        float acc = 0.f;
        for (int64_t j = 0; j < n; ++j) acc += scores[j] * inv * load_as_f32(vbase + j * stride + d);
        store_f32(out + row * (heads * hd) + hh * hd + d, acc);
    }
}

}  // namespace

// ---------------------------------------------------------------- host launchers

namespace {

constexpr int64_t kElemsCap = 1ll << 40;

void check_aligned(const void *p, size_t es, const char *fn, const char *what) {
    FAF_CHECK(p != nullptr, fn, ": null ", what);
    FAF_CHECK(reinterpret_cast<uintptr_t>(p) % es == 0, fn, ": ", what, " = ", p, " not ", es, "-byte aligned");
}
dim3 grid_for(int64_t units, unsigned block = kThreads) {
    const int64_t blocks = (units + block - 1) / block;
    FAF_CHECK(blocks <= 2147483647ll, "kernel grid units ", units, " exceed the grid limit");
    return dim3((unsigned)blocks);
}

// For the one-block-per-row kernels (layernorm, pos_add, rope): grid.x = rows.
dim3 grid_rows(int64_t rows) {
    FAF_CHECK(rows <= 2147483647ll, "kernel rows ", rows, " exceed the grid limit");
    return dim3((unsigned)rows);
}

}  // namespace

void vision_layernorm(const void *x, const float *g, const float *beta, void *out, int64_t rows, int64_t d,
                      float eps, Act act, hipStream_t stream) {
    const char *fn = "vision_layernorm";
    FAF_CHECK(rows >= 1 && d >= 1, fn, ": rows = ", rows, ", d = ", d);
    FAF_CHECK(std::isfinite(eps) && eps > 0.f, fn, ": eps = ", eps);
    const size_t es = act_elem_size(fn, act);
    check_aligned(x, es, fn, "x");
    check_aligned(out, es, fn, "out");
    check_aligned(g, 4, fn, "g");
    check_aligned(beta, 4, fn, "beta");
    if (act == Act::F32)
        layernorm_kernel<float><<<grid_rows(rows), kThreads, 0, stream>>>((const float *)x, g, beta, (float *)out, d,
                                                                         eps);
    else
        layernorm_kernel<uint16_t><<<grid_rows(rows), kThreads, 0, stream>>>((const uint16_t *)x, g, beta,
                                                                            (uint16_t *)out, d, eps);
    FAF_HIP_CHECK_LAUNCH(fn, " rows=", rows, " d=", d, " ", act_name(act));
}

void vision_gelu(void *x, int64_t n, VisionGelu gelu, Act act, hipStream_t stream) {
    const char *fn = "vision_gelu";
    FAF_CHECK(n >= 1 && n <= kElemsCap, fn, ": n = ", n);
    const size_t es = act_elem_size(fn, act);
    check_aligned(x, es, fn, "x");
    const bool tanh_form = gelu == VisionGelu::Tanh;
    if (act == Act::F32)
        gelu_kernel<float><<<grid_for(n), kThreads, 0, stream>>>((float *)x, n, tanh_form);
    else
        gelu_kernel<uint16_t><<<grid_for(n), kThreads, 0, stream>>>((uint16_t *)x, n, tanh_form);
    FAF_HIP_CHECK_LAUNCH(fn, " n=", n, " ", act_name(act));
}

void vision_pos_add(const void *in, const uint16_t *table, const int32_t *idx, const float *w, void *out,
                    int64_t rows, int64_t d, int64_t taps, Act act, hipStream_t stream) {
    const char *fn = "vision_pos_add";
    FAF_CHECK(rows >= 1 && d >= 1, fn, ": rows = ", rows, ", d = ", d);
    FAF_CHECK(taps >= 1 && taps <= 4, fn, ": taps = ", taps, ", expected 1..4 (bilinear)");
    const size_t es = act_elem_size(fn, act);
    check_aligned(in, es, fn, "in");
    check_aligned(out, es, fn, "out");
    check_aligned(table, 2, fn, "table");
    check_aligned(idx, 4, fn, "idx");
    check_aligned(w, 4, fn, "w");
    if (act == Act::F32)
        pos_add_kernel<float><<<grid_rows(rows), kThreads, 0, stream>>>((const float *)in, table, idx, w,
                                                                        (float *)out, d, (int)taps);
    else
        pos_add_kernel<uint16_t><<<grid_rows(rows), kThreads, 0, stream>>>((const uint16_t *)in, table, idx, w,
                                                                           (uint16_t *)out, d, (int)taps);
    FAF_HIP_CHECK_LAUNCH(fn, " rows=", rows, " d=", d, " ", act_name(act));
}

void vision_rope_qk(void *qkv, int64_t n, int64_t heads, int64_t hd, int64_t grid_h, int64_t grid_w,
                    int64_t merge, float theta, Act act, hipStream_t stream) {
    const char *fn = "vision_rope_qk";
    FAF_CHECK(n >= 1 && heads >= 1, fn, ": n = ", n, ", heads = ", heads);
    FAF_CHECK(hd >= 2 && hd % 2 == 0 && (hd / 2) % 2 == 0, fn, ": head_dim ", hd,
                " must be even with an even half (freq pairs)");
    FAF_CHECK(grid_h >= 1 && grid_w >= 1 && merge >= 1 && grid_h % merge == 0 && grid_w % merge == 0,
                fn, ": grid ", grid_h, "x", grid_w, " merge ", merge);
    FAF_CHECK(n == grid_h * grid_w, fn, ": rows ", n, " != grid cells ", grid_h * grid_w);
    FAF_CHECK(std::isfinite(theta) && theta > 0.f, fn, ": theta = ", theta);
    const size_t es = act_elem_size(fn, act);
    check_aligned(qkv, es, fn, "qkv");
    if (act == Act::F32)
        rope_qk_kernel<float><<<grid_rows(n), kThreads, 0, stream>>>((float *)qkv, n, heads, hd, grid_h, grid_w,
                                                                    merge, theta);
    else
        rope_qk_kernel<uint16_t><<<grid_rows(n), kThreads, 0, stream>>>((uint16_t *)qkv, n, heads, hd, grid_h,
                                                                       grid_w, merge, theta);
    FAF_HIP_CHECK_LAUNCH(fn, " n=", n, " ", act_name(act));
}

void vision_attn(const void *qkv, void *out, int64_t n, int64_t heads, int64_t hd, Act act, hipStream_t stream) {
    const char *fn = "vision_attn";
    FAF_CHECK(n >= 1 && n <= kMaxVisionSeq, fn, ": n = ", n, ", expected 1..", kMaxVisionSeq,
                " (per-segment length; one image = one segment)");
    FAF_CHECK(heads >= 1 && hd >= 1 && heads * hd <= kElemsCap, fn, ": heads x head_dim = ", heads, " x ", hd);
    const size_t es = act_elem_size(fn, act);
    check_aligned(qkv, es, fn, "qkv");
    check_aligned(out, es, fn, "out");
    FAF_CHECK(!buffers_overlap(out, (size_t)(n * heads * hd) * es, qkv, (size_t)(n * 3 * heads * hd) * es),
                fn, ": out [", out, ", +", n * heads * hd * (int64_t)es,
                " B) overlaps qkv [", qkv, ", +", n * 3 * heads * hd * (int64_t)es,
                " B) - rows are read across all outputs (two buffers)");
    const float scale = (float)(1.0 / std::sqrt((double)hd));
    dim3 grid((unsigned)n, (unsigned)heads);
    const size_t smem = sizeof(float) * ((size_t)n + hd);
    FAF_CHECK(smem <= 64 * 1024, fn, ": shared memory ", smem, " exceeds the 64 KiB static cap");
    if (act == Act::F32)
        attn_kernel<float><<<grid, kThreads, smem, stream>>>((const float *)qkv, (float *)out, n, heads, hd, scale);
    else {
        // The WMMA path's preconditions: whole 16-byte loads of a head's columns, head dim within the padded tile.
        FAF_CHECK(hd % 8 == 0 && hd <= kAttnD, fn, ": BF16 needs head_dim % 8 == 0 and <= ", kAttnD, ", got ", hd);
        FAF_CHECK(reinterpret_cast<uintptr_t>(qkv) % 16 == 0, fn, ": BF16 needs 16-byte aligned qkv, got ", qkv);
        const dim3 g((unsigned)((n + kAttnRows - 1) / kAttnRows), (unsigned)heads);
        attn_wmma_kernel<<<g, kAttnThreads, 0, stream>>>((const uint16_t *)qkv, (uint16_t *)out, n, heads, hd, scale);
    }
    FAF_HIP_CHECK_LAUNCH(fn, " n=", n, " heads=", heads, " ", act_name(act));
}

void vision_linear_bias(const void *x, const uint16_t *w, const void *bias, void *y, int64_t M, int64_t N,
                        int64_t K, Act act, hipStream_t stream) {
    const char *fn = "vision_linear_bias";
    FAF_CHECK(M >= 1 && N >= 1 && K >= 1, fn, ": M,N,K = ", M, ", ", N, ", ", K);
    const size_t es = act_elem_size(fn, act);
    check_aligned(x, es, fn, "x");
    check_aligned(w, 2, fn, "w");
    check_aligned(bias, es, fn, "bias");
    check_aligned(y, es, fn, "y");
    FAF_CHECK(!buffers_overlap(y, (size_t)(M * N) * es, x, (size_t)(M * K) * es),
                fn, ": y overlaps x (in-place isn't supported)");
    const int64_t total = M * N;
    if (act == Act::F32)
        linear_bias_kernel<float><<<grid_for(total), kThreads, 0, stream>>>((const float *)x, w,
                                                                            (const float *)bias, (float *)y, M, N, K);
    else {
        // The WMMA path's preconditions: whole 16-wide K runs and 16-byte row loads.
        FAF_CHECK(K % 16 == 0, fn, ": BF16 needs K % 16 == 0, got K = ", K);
        FAF_CHECK(reinterpret_cast<uintptr_t>(x) % 16 == 0 && reinterpret_cast<uintptr_t>(w) % 16 == 0, fn,
                    ": BF16 needs 16-byte aligned x and w, got x = ", x, ", w = ", static_cast<const void *>(w));
        FAF_CHECK((N + kGemmBN - 1) / kGemmBN <= INT32_MAX && (M + kGemmBM - 1) / kGemmBM <= 65535, fn,
                    ": grid too large for M = ", M, ", N = ", N);
        if (getenv("FAF_GEMM_TRACE"))
            fprintf(stderr, "[gemm-trace] M=%ld N=%ld K=%ld wide=%d\n", (long)M, (long)N, (long)K,
                    (int)(N * K >= (1 << 24)));
        const dim3 grid((unsigned)((N + kGemmBN - 1) / kGemmBN), (unsigned)((M + kGemmBM - 1) / kGemmBM));
        // Tile pick (bench_dit_gemm A/B at M=27280): the 128-row block halves the weight re-read
        // (w traffic = M/BM * w), which dominates once N*K is large (ffn_up 183.7->94.3 ms,
        // ffn_dn 207.9->170.7 ms); at N*K=9.4M (qkv/o) the 64-row block's 2-blocks-per-CU
        // occupancy wins (16.3 vs 17.2 ms). K>8192 (sync kernel) always takes the 128-row tile.
        // The sync kernel zero-fills short K runs; the pipelined one stages whole 64-wide slices, so
        // K % 64 != 0 would read past the last K run (latent OOB since the pipelined kernel landed -
        // qwen's K=2592 VAE projections hit it; the old heap layout happened to keep it mapped).
        const char *frc = getenv("FAF_GEMM_FORCE");
        const bool force_pipe = frc && frc[0] == 'p' && K % 64 == 0;
        const bool force_sync = frc && frc[0] == 's';
        // The sync kernel now exists only for K % 64 != 0 (the pipelined one stages whole 64-wide
        // slices). "Sync wins at long K" was a 64-row-tile-era artifact: the 128-row pipelined kernel
        // beats sync on every long-K shape measured (ffn_dn 27280x3072x14336: 140.6 vs 171.3 ms;
        // VAE vt convs 24.2 vs 53.8; K=13824: 23.2 vs 44.2).
        if (!force_pipe && (K % 64 != 0 || force_sync))
            linear_bias_wmma_sync_kernel<<<grid, kGemmThreads, 0, stream>>>((const uint16_t *)x, w,
                                                                       (const uint16_t *)bias, (uint16_t *)y, M, N, K);
        else if (force_pipe || K > 8192 || N * K >= (1 << 24))
            linear_bias_wmma_kernel<128, kGemmThreads>
                <<<grid, kGemmThreads, 0, stream>>>((const uint16_t *)x, w, (const uint16_t *)bias, (uint16_t *)y, M, N, K);
        else
            linear_bias_wmma_kernel<64, 256>
                <<<dim3((unsigned)((N + kGemmBN - 1) / kGemmBN), (unsigned)((M + 63) / 64)), 256, 0, stream>>>(
                    (const uint16_t *)x, w, (const uint16_t *)bias, (uint16_t *)y, M, N, K);
    }
    FAF_HIP_CHECK_LAUNCH(fn, " M=", M, " N=", N, " K=", K, " ", act_name(act));
}

void vision_merge_regroup(const void *in, void *out, int64_t rows, int64_t d, int64_t merge, Act act,
                          hipStream_t stream) {
    const char *fn = "vision_merge_regroup";
    const int64_t m2 = merge * merge;
    FAF_CHECK(rows >= m2 && rows % m2 == 0 && d >= 1, fn, ": rows = ", rows, ", merge^2 = ", m2, ", d = ", d);
    const size_t es = act_elem_size(fn, act);
    check_aligned(in, es, fn, "in");
    check_aligned(out, es, fn, "out");
    const int64_t total = rows * d;
    if (act == Act::F32)
        merge_regroup_kernel<float><<<grid_for(total), kThreads, 0, stream>>>((const float *)in, (float *)out, d,
                                                                              m2, total);
    else
        merge_regroup_kernel<uint16_t><<<grid_for(total), kThreads, 0, stream>>>((const uint16_t *)in,
                                                                                 (uint16_t *)out, d, m2, total);
    FAF_HIP_CHECK_LAUNCH(fn, " rows=", rows, " d=", d, " ", act_name(act));
}

void vision_embedding_scatter(void *x, const int32_t *row_dev, int64_t rows, const void *merged, int64_t d,
                              int64_t total_rows, int64_t copies, int64_t out_ts, Act act, hipStream_t stream) {
    const char *fn = "vision_embedding_scatter";
    FAF_CHECK(rows >= 1 && d >= 1, fn, ": rows = ", rows, ", d = ", d);
    FAF_CHECK(copies >= 1 && out_ts >= copies * d, fn, ": copies = ", copies, ", out_ts = ", out_ts,
                ", expected out_ts >= copies * d = ", copies * d);
    FAF_CHECK(total_rows >= 1, fn, ": total_rows = ", total_rows);
    const size_t es = act_elem_size(fn, act);
    check_aligned(x, es, fn, "x");
    check_aligned(row_dev, 4, fn, "row_dev");
    check_aligned(merged, es, fn, "merged");
    // The row bounds live on the device - the caller (the session's image forward, which derives the
    // indices from its own host-side id list) validates them before the upload.
    if (act == Act::F32)
        embedding_scatter_kernel<float><<<grid_rows(rows), kThreads, 0, stream>>>(
            (float *)x, row_dev, (const float *)merged, d, out_ts, copies * d);
    else
        embedding_scatter_kernel<uint16_t><<<grid_rows(rows), kThreads, 0, stream>>>(
            (uint16_t *)x, row_dev, (const uint16_t *)merged, d, out_ts, copies * d);
    FAF_HIP_CHECK_LAUNCH(fn, " rows=", rows, " d=", d, " ", act_name(act));
}

namespace {

template <typename T>
__global__ void __launch_bounds__(kThreads)
    silu_mul_kernel(const T *gate, const T *up, T *out, int64_t n) {
    const int64_t idx = (int64_t)blockIdx.x * kThreads + threadIdx.x;
    if (idx >= n) return;
    const float g = load_as_f32(gate + idx);
    const float u = load_as_f32(up + idx);
    const float s = g / (1.0f + expf(-g));
    store_f32(out + idx, s * u);
}

template <typename T>
__global__ void __launch_bounds__(kThreads)
    pixtral_patch_embed_kernel(const T *pixels, const uint16_t *w, T *out, int64_t out_d, int64_t patch_in) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int64_t o = (int64_t)blockIdx.x * (kThreads / 32) + wid;
    const int64_t p = blockIdx.y;
    if (o >= out_d) return;
    const T *px = pixels + p * patch_in;
    const uint16_t *wr = w + o * patch_in;
    float acc = 0.0f;
    for (int64_t k = lane; k < patch_in; k += 32) {
        acc += load_as_f32(px + k) * bf16_bits_to_f32(wr[k]);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(~0ull, acc, off);
    if (lane == 0) store_f32(out + p * out_d + o, acc);
}

template <typename T>
__global__ void __launch_bounds__(kThreads)
    pixtral_rope_qk_kernel(T *q, T *k, int64_t n_patches, int64_t heads, int64_t hd, int64_t grid_w, float theta) {
    const int64_t half = hd / 2;
    const int64_t qtr = hd / 4;
    const int64_t pairs_per_row = heads * half;
    const int64_t gid = (int64_t)blockIdx.x * kThreads + threadIdx.x;
    if (gid >= n_patches * pairs_per_row) return;
    const int64_t p = gid / pairs_per_row;
    const int64_t rem = gid % pairs_per_row;
    const int64_t h_idx = rem / half;
    const int64_t i = rem % half;
    const int64_t gh = p / grid_w;
    const int64_t gw = p % grid_w;
    const float angle = (i < qtr) ? ((float)gh * powf(theta, -4.0f * (float)i / (float)hd))
                                  : ((float)gw * powf(theta, -(4.0f * (float)(i - qtr) + 2.0f) / (float)hd));
    const float c = cosf(angle);
    const float s = sinf(angle);
    const int64_t base = (p * heads + h_idx) * hd + 2 * i;
    auto rot = [&](T *buf) {
        const float a = load_as_f32(buf + base);
        const float b = load_as_f32(buf + base + 1);
        store_f32(buf + base, a * c - b * s);
        store_f32(buf + base + 1, a * s + b * c);
    };
    rot(q);
    rot(k);
}

// Fast WMMA FlashAttention for Pixtral vision (hd = 128, separate q/k/v BF16 [n, heads * 128]).
// 27,648 B LDS (fits in 32 KiB CU-mode): 32 query rows x 32 keys per tile, 2 waves x 16 rows.
constexpr int kPxRows = 32, kPxKeys = 32, kPxD = 128, kPxLd = kPxD + 8, kPxKLd = kPxKeys + 8;
constexpr int kPxThreads = 64;  // 2 waves x 16 rows

__global__ void __launch_bounds__(kPxThreads)
    pixtral_attn_hd128_wmma_kernel(const uint16_t *__restrict__ q, const uint16_t *__restrict__ k,
                                   const uint16_t *__restrict__ v, uint16_t *__restrict__ out, int64_t n,
                                   int64_t heads, float scale) {
    __shared__ __attribute__((aligned(16))) uint16_t qs[kPxRows * kPxLd];
    __shared__ __attribute__((aligned(16))) uint16_t ks[kPxKeys * kPxLd];
    __shared__ __attribute__((aligned(16))) uint16_t vt[kPxD * kPxKLd];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int64_t q0 = (int64_t)blockIdx.x * kPxRows, hh = blockIdx.y;
    const int64_t stride = heads * kPxD;
    const float scale_log2e = scale * 1.4426950408889634f;

    // Load Q rows [32, 128] (zero past n).
    for (int i = tid; i < kPxRows * (kPxD / 8); i += kPxThreads) {
        const int r = i / (kPxD / 8), c = i % (kPxD / 8);
        uint4 qv = make_uint4(0, 0, 0, 0);
        if (q0 + r < n) qv = *reinterpret_cast<const uint4 *>(q + (q0 + r) * stride + hh * kPxD + c * 8);
        *reinterpret_cast<uint4 *>(qs + r * kPxLd + c * 8) = qv;
    }
    __syncthreads();

    wmma_bf16x16 qa[kPxD / 16];
#pragma unroll
    for (int d = 0; d < kPxD / 16; ++d) qa[d] = wmma_load_rows_a16(qs + wave * 16 * kPxLd + d * 16, kPxLd);

    wmma_f32x8 o[kPxD / 16] = {};
    float mrow[8], lrow[8];
#pragma unroll
    for (int idx = 0; idx < 8; ++idx) mrow[idx] = -INFINITY, lrow[idx] = 0.f;

    static_assert((kPxThreads / 32) * 16 * kPxKLd <= kPxRows * kPxLd, "P must fit in Q staging area");
    uint16_t *pw = qs + wave * 16 * kPxKLd;

    for (int64_t k0 = 0; k0 < n; k0 += kPxKeys) {
        __syncthreads();
        for (int i = tid; i < kPxKeys * (kPxD / 8); i += kPxThreads) {
            const int r = i / (kPxD / 8), c = i % (kPxD / 8);
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (k0 + r < n) {
                const int64_t off = (k0 + r) * stride + hh * kPxD + c * 8;
                kv = *reinterpret_cast<const uint4 *>(k + off);
                vv = *reinterpret_cast<const uint4 *>(v + off);
            }
            *reinterpret_cast<uint4 *>(ks + r * kPxLd + c * 8) = kv;
            const uint16_t *ve = reinterpret_cast<const uint16_t *>(&vv);
#pragma unroll
            for (int e = 0; e < 8; ++e) vt[(c * 8 + e) * kPxKLd + r] = ve[e];
        }
        __syncthreads();

        // S for this wave's 16 rows x 32 keys: 2 tiles of 16 keys.
        wmma_f32x8 sc[kPxKeys / 16];
#pragma unroll
        for (int t = 0; t < kPxKeys / 16; ++t) {
            sc[t] = wmma_f32x8{};
#pragma unroll
            for (int d = 0; d < kPxD / 16; ++d)
                sc[t] = wmma_bf16(qa[d], wmma_load_rows_a16(ks + t * 16 * kPxLd + d * 16, kPxLd), sc[t]);
            const bool masked = k0 + t * 16 + (lane & 15) >= n;
#pragma unroll
            for (int idx = 0; idx < 8; ++idx) sc[t][idx] = masked ? -INFINITY : sc[t][idx] * scale_log2e;
        }

        // Online softmax per row over the half-wave's 16 lanes.
        float alpha[8];
#pragma unroll
        for (int idx = 0; idx < 8; ++idx) {
            float mx = fmaxf(sc[0][idx], sc[1][idx]);
#pragma unroll
            for (int o2 = 1; o2 < 16; o2 <<= 1) mx = fmaxf(mx, __shfl_xor(mx, o2, 32));
            const float mnew = fmaxf(mrow[idx], mx);
            alpha[idx] = exp2f(mrow[idx] - mnew);
            float sum = 0.f;
#pragma unroll
            for (int t = 0; t < kPxKeys / 16; ++t) {
                const float pv = exp2f(sc[t][idx] - mnew);
                sum += pv;
                pw[wmma_c_row(idx) * kPxKLd + t * 16 + (lane & 15)] = f32_to_bf16_bits(pv);
            }
#pragma unroll
            for (int o2 = 1; o2 < 16; o2 <<= 1) sum += __shfl_xor(sum, o2, 32);
            lrow[idx] = lrow[idx] * alpha[idx] + sum;
            mrow[idx] = mnew;
        }
#pragma unroll
        for (int d = 0; d < kPxD / 16; ++d)
#pragma unroll
            for (int idx = 0; idx < 8; ++idx) o[d][idx] *= alpha[idx];
        __syncthreads();

        // P V for this tile accumulated straight into FP32 o[d] (zero extra op[] VGPRs -> 0 spills).
#pragma unroll
        for (int t = 0; t < kPxKeys / 16; ++t) {
            const wmma_bf16x16 pa = wmma_load_rows_a16(pw + t * 16, kPxKLd);
#pragma unroll
            for (int d = 0; d < kPxD / 16; ++d)
                o[d] = wmma_bf16(pa, wmma_load_rows_a16(vt + d * 16 * kPxKLd + t * 16, kPxKLd), o[d]);
        }
    }

#pragma unroll
    for (int d = 0; d < kPxD / 16; ++d) {
        const int64_t col = d * 16 + (lane & 15);
#pragma unroll
        for (int idx = 0; idx < 8; ++idx) {
            const int64_t row = q0 + wave * 16 + wmma_c_row(idx);
            if (row < n) out[row * stride + hh * kPxD + col] = f32_to_bf16_bits(o[d][idx] / lrow[idx]);
        }
    }
}

template <typename T>
__global__ void __launch_bounds__(32)
    pixtral_attn_hd128_kernel(const T *q, const T *k, const T *v, T *out, int64_t n_q, int64_t n_kv, int64_t heads,
                              int64_t q_ts, int64_t k_ts, int64_t v_ts, int64_t o_ts, float scale,
                              int64_t causal_off) {
    const int lane = threadIdx.x & 31;
    const int64_t row = blockIdx.x;
    const int64_t h = blockIdx.y;
    const T *q_ptr = q + row * q_ts + h * 128 + lane * 4;
    float q_reg[4], acc[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        q_reg[e] = load_as_f32(q_ptr + e);
        acc[e] = 0.0f;
    }
    float m_i = -1e30f;
    float l_i = 0.0f;
    // causal_off < 0: every query sees all keys. Otherwise query row r sees keys j <= r + causal_off
    // (the DiT's causal text-prefix pass; every row keeps at least itself).
    const int64_t kv_limit =
        causal_off < 0 ? n_kv : (row + causal_off + 1 < n_kv ? row + causal_off + 1 : n_kv);
    for (int64_t j = 0; j < kv_limit; ++j) {
        const T *k_ptr = k + j * k_ts + h * 128 + lane * 4;
        const T *v_ptr = v + j * v_ts + h * 128 + lane * 4;
        float dot = 0.0f;
#pragma unroll
        for (int e = 0; e < 4; ++e) dot += q_reg[e] * load_as_f32(k_ptr + e);
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(~0ull, dot, off);
        const float sc = dot * scale;
        const float m_new = fmaxf(m_i, sc);
        const float alpha = expf(m_i - m_new);
        const float p = expf(sc - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[e] = acc[e] * alpha + p * load_as_f32(v_ptr + e);
    }
    const float inv_l = 1.0f / l_i;
    T *out_ptr = out + row * o_ts + h * 128 + lane * 4;
#pragma unroll
    for (int e = 0; e < 4; ++e) store_f32(out_ptr + e, acc[e] * inv_l);
}

template <typename T>
__global__ void __launch_bounds__(kThreads)
    pixtral_patch_merger_unfold_kernel(const T *in, T *out, int64_t grid_w, int64_t mh, int64_t mw, int64_t d,
                                       int64_t merge) {
    const int64_t m2 = merge * merge;
    const int64_t out_d = d * m2;
    const int64_t total = mh * mw * out_d;
    const int64_t gid = (int64_t)blockIdx.x * kThreads + threadIdx.x;
    if (gid >= total) return;
    const int64_t u = gid / out_d;
    const int64_t col = gid % out_d;
    const int64_t bh = u / mw, bw = u % mw;
    const int64_t c = col / m2;
    const int64_t sub = col % m2;
    const int64_t dh = sub / merge, dw = sub % merge;
    const int64_t in_row = (bh * merge + dh) * grid_w + (bw * merge + dw);
    out[gid] = in[in_row * d + c];
}

}  // namespace

void vision_silu_mul(const void *gate, const void *up, void *out, int64_t n, Act act, hipStream_t stream) {
    const char *fn = "vision_silu_mul";
    FAF_CHECK(n >= 1, fn, ": n = ", n);
    const size_t es = act_elem_size(fn, act);
    check_aligned(gate, es, fn, "gate");
    check_aligned(up, es, fn, "up");
    check_aligned(out, es, fn, "out");
    if (act == Act::F32)
        silu_mul_kernel<float><<<grid_for(n), kThreads, 0, stream>>>((const float *)gate, (const float *)up,
                                                                     (float *)out, n);
    else
        silu_mul_kernel<uint16_t><<<grid_for(n), kThreads, 0, stream>>>((const uint16_t *)gate, (const uint16_t *)up,
                                                                        (uint16_t *)out, n);
    FAF_HIP_CHECK_LAUNCH(fn, " n=", n);
}

void pixtral_patch_embed(const void *pixels, const uint16_t *w, void *out, int64_t n_patches, int64_t out_d,
                         int64_t patch_in, Act act, hipStream_t stream) {
    const char *fn = "pixtral_patch_embed";
    FAF_CHECK(n_patches >= 1 && out_d >= 1 && patch_in >= 1, fn, ": bad dims");
    const size_t es = act_elem_size(fn, act);
    check_aligned(pixels, es, fn, "pixels");
    check_aligned(w, 2, fn, "w");
    check_aligned(out, es, fn, "out");
    const dim3 grid((unsigned)((out_d + 7) / 8), (unsigned)n_patches);
    if (act == Act::F32)
        pixtral_patch_embed_kernel<float><<<grid, kThreads, 0, stream>>>((const float *)pixels, w, (float *)out,
                                                                         out_d, patch_in);
    else
        pixtral_patch_embed_kernel<uint16_t><<<grid, kThreads, 0, stream>>>((const uint16_t *)pixels, w,
                                                                            (uint16_t *)out, out_d, patch_in);
    FAF_HIP_CHECK_LAUNCH(fn, " n_patches=", n_patches);
}

void pixtral_rope_qk(void *q, void *k, int64_t n_patches, int64_t heads, int64_t hd, int64_t grid_h, int64_t grid_w,
                     float theta, Act act, hipStream_t stream) {
    const char *fn = "pixtral_rope_qk";
    FAF_CHECK(n_patches == grid_h * grid_w && hd % 4 == 0, fn, ": bad dims");
    const size_t es = act_elem_size(fn, act);
    check_aligned(q, es, fn, "q");
    check_aligned(k, es, fn, "k");
    const int64_t total = n_patches * heads * (hd / 2);
    if (act == Act::F32)
        pixtral_rope_qk_kernel<float><<<grid_for(total), kThreads, 0, stream>>>((float *)q, (float *)k, n_patches,
                                                                                heads, hd, grid_w, theta);
    else
        pixtral_rope_qk_kernel<uint16_t><<<grid_for(total), kThreads, 0, stream>>>((uint16_t *)q, (uint16_t *)k,
                                                                                   n_patches, heads, hd, grid_w, theta);
    FAF_HIP_CHECK_LAUNCH(fn, " n_patches=", n_patches);
}

void pixtral_vision_attn(const void *q, const void *k, const void *v, void *out, int64_t n, int64_t heads, int64_t hd,
                         Act act, hipStream_t stream) {
    const char *fn = "pixtral_vision_attn";
    FAF_CHECK(n >= 1 && heads >= 1 && hd == 128, fn, ": expected hd=128, got ", hd);
    const size_t es = act_elem_size(fn, act);
    check_aligned(q, es, fn, "q");
    check_aligned(k, es, fn, "k");
    check_aligned(v, es, fn, "v");
    check_aligned(out, es, fn, "out");
    const float scale = (float)(1.0 / std::sqrt((double)hd));
    const int64_t ts = heads * 128;
    const dim3 grid((unsigned)n, (unsigned)heads);
    if (act == Act::F32)
        pixtral_attn_hd128_kernel<float><<<grid, dim3(32), 0, stream>>>((const float *)q, (const float *)k,
                                                                        (const float *)v, (float *)out, n, n, heads,
                                                                        ts, ts, ts, ts, scale, -1);
    else if (n > kDitAttnMinWmma && ((uintptr_t)q % 16 == 0) && ((uintptr_t)k % 16 == 0) &&
             ((uintptr_t)v % 16 == 0))
        // Tiled matrix-core path (same kernel the split variant uses above the threshold): one block
        // per 128 query rows x head, 32-key tiles, online softmax. The scalar hd128 kernel is one
        // warp per (row, head) scanning every key with strided global loads - measured 0.23 TFLOPS
        // at n=2304 vs 10.5 TFLOPS here (45x); the Wan DiT self-attention is 77% of the forward.
        dit_attn_split_wmma_kernel<128><<<dim3((unsigned)((n + kDitRows - 1) / kDitRows), (unsigned)heads), kDitThreads,
                                     0, stream>>>(
            (const uint16_t *)q, (const uint16_t *)k, (const uint16_t *)v, (uint16_t *)out, n, n, ts, ts, ts, ts,
            scale, -1);
    else if (act == Act::BF16 && n >= 32 && ((uintptr_t)q % 16 == 0) && ((uintptr_t)k % 16 == 0) &&
             ((uintptr_t)v % 16 == 0)) {
        const dim3 wgrid((unsigned)((n + kPxRows - 1) / kPxRows), (unsigned)heads);
        pixtral_attn_hd128_wmma_kernel<<<wgrid, dim3(kPxThreads), 0, stream>>>(
            (const uint16_t *)q, (const uint16_t *)k, (const uint16_t *)v, (uint16_t *)out, n, heads, scale);
    } else
        pixtral_attn_hd128_kernel<uint16_t><<<grid, dim3(32), 0, stream>>>(
            (const uint16_t *)q, (const uint16_t *)k, (const uint16_t *)v, (uint16_t *)out, n, n, heads, ts, ts,
            ts, ts, scale, -1);
    FAF_HIP_CHECK_LAUNCH(fn, " n=", n);
}

// The DiT's attention with an asymmetric query/key count and strided q/k/v/out: step 0 reads
// q/k/v slices of one fused qkv buffer (row stride 3 * heads * hd) and runs the text pass
// (n_q = n_kv = prefix, causal when `causal`) and the image pass (n_q = L_img, n_kv = prefix +
// L_img, full); later steps read k/v from the prefix cache (row stride heads * hd) with q from the
// block's qkv buffer. Strides are in elements of the activation dtype.
void pixtral_vision_attn_split(const void *q, const void *k, const void *v, void *out, int64_t n_q, int64_t n_kv,
                               int64_t heads, int64_t hd, int64_t q_ts, int64_t k_ts, int64_t v_ts, int64_t o_ts,
                               bool causal, Act act, hipStream_t stream, int force_attn) {
    const char *fn = "pixtral_vision_attn_split";
    FAF_CHECK(n_q >= 1 && n_kv >= 1 && n_kv <= kMaxDitAttnSeq, fn, ": n_q=", n_q, " n_kv=", n_kv);
    FAF_CHECK(heads >= 1 && (hd == 128 || hd == 64), fn, ": expected hd=128 or 64, got ", hd);
    FAF_CHECK(hd == 128 || act == Act::BF16, fn, ": hd=64 requires bf16");
    const int64_t row_w = heads * hd;
    FAF_CHECK(q_ts >= row_w && k_ts >= row_w && v_ts >= row_w && o_ts >= row_w, fn, ": strides ", q_ts, "/", k_ts,
                "/", v_ts, "/", o_ts, " smaller than a row (", row_w, ")");
    const size_t es = act_elem_size(fn, act);
    check_aligned(q, es, fn, "q");
    check_aligned(k, es, fn, "k");
    check_aligned(v, es, fn, "v");
    check_aligned(out, es, fn, "out");
    const size_t o_bytes = ((size_t)(n_q - 1) * o_ts + row_w) * es, k_bytes = ((size_t)(n_kv - 1) * k_ts + row_w) * es,
                 v_bytes = k_bytes;
    FAF_CHECK(!buffers_overlap(out, o_bytes, k, k_bytes), fn, ": out overlaps k (keys are read across outputs)");
    FAF_CHECK(!buffers_overlap(out, o_bytes, v, v_bytes), fn, ": out overlaps v");
    const float scale = (float)(1.0 / std::sqrt((double)hd));
    const int64_t causal_off = causal ? 0 : -1;
    const dim3 grid((unsigned)n_q, (unsigned)heads);
    if (act == Act::F32)
        pixtral_attn_hd128_kernel<float><<<grid, dim3(32), 0, stream>>>((const float *)q, (const float *)k,
                                                                        (const float *)v, (float *)out, n_q, n_kv,
                                                                        heads, q_ts, k_ts, v_ts, o_ts, scale,
                                                                        causal_off);
    else if (hd == 64 || force_attn == 1 ||
             (force_attn == 0 && (n_kv > kDitAttnMinWmma || n_q >= kDitAttnCrossWmmaMin))) {
        const dim3 wgrid((unsigned)((n_q + kDitRows - 1) / kDitRows), (unsigned)heads);
        if (hd == 64)
            dit_attn_split_wmma_kernel<64><<<wgrid, kDitThreads, 0, stream>>>(
                (const uint16_t *)q, (const uint16_t *)k, (const uint16_t *)v, (uint16_t *)out, n_q, n_kv, q_ts,
                k_ts, v_ts, o_ts, scale, causal_off);
        else
            dit_attn_split_wmma_kernel<128><<<wgrid, kDitThreads, 0, stream>>>(
                (const uint16_t *)q, (const uint16_t *)k, (const uint16_t *)v, (uint16_t *)out, n_q, n_kv, q_ts,
                k_ts, v_ts, o_ts, scale, causal_off);
    }
    else
        pixtral_attn_hd128_kernel<uint16_t><<<grid, dim3(32), 0, stream>>>(
            (const uint16_t *)q, (const uint16_t *)k, (const uint16_t *)v, (uint16_t *)out, n_q, n_kv, heads, q_ts,
            k_ts, v_ts, o_ts, scale, causal_off);
    FAF_HIP_CHECK_LAUNCH(fn, " n_q=", n_q, " n_kv=", n_kv);
}

void pixtral_patch_merger_unfold(const void *in, void *out, int64_t grid_h, int64_t grid_w, int64_t d, int64_t merge,
                                 Act act, hipStream_t stream) {
    const char *fn = "pixtral_patch_merger_unfold";
    FAF_CHECK(grid_h % merge == 0 && grid_w % merge == 0 && d >= 1, fn, ": bad grid");
    const size_t es = act_elem_size(fn, act);
    check_aligned(in, es, fn, "in");
    check_aligned(out, es, fn, "out");
    const int64_t mh = grid_h / merge, mw = grid_w / merge;
    const int64_t total = mh * mw * d * merge * merge;
    if (act == Act::F32)
        pixtral_patch_merger_unfold_kernel<float><<<grid_for(total), kThreads, 0, stream>>>(
            (const float *)in, (float *)out, grid_w, mh, mw, d, merge);
    else
        pixtral_patch_merger_unfold_kernel<uint16_t><<<grid_for(total), kThreads, 0, stream>>>(
            (const uint16_t *)in, (uint16_t *)out, grid_w, mh, mw, d, merge);
    FAF_HIP_CHECK_LAUNCH(fn, " mh=", mh, " mw=", mw);
}

}  // namespace faf::kernels
