#include "kernels/attention_gqa.hpp"

#include "common/hip_check.hpp"
#include "kernels/device_info.hpp"
#include "kernels/kv8_math.hpp"
#include "kernels/rope_math.hpp"
#include "kernels/wmma.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

namespace faf::kernels {

namespace {

using rope_math::bf16_bits_to_f32;
using rope_math::f32_to_bf16_bits;

constexpr int kNormThreads = 256;
constexpr int kD = 256;       // head dim the attention kernel is built for
constexpr int kTile = 16;     // keys staged in LDS per step
constexpr int64_t kQsaTokens = 4;  // tokens per QSA indexer block (kernels/qsa_indexer.hpp kQsaBlock)
constexpr int kMaxGroup = 16; // query heads per KV head (one wave each; q for all of them in LDS)
constexpr int64_t kMaxPos = 1ll << 24;

__device__ inline float load(const float *p, int64_t i) { return p[i]; }
__device__ inline float load(const uint16_t *p, int64_t i) { return bf16_bits_to_f32(p[i]); }
__device__ inline void store(float *p, int64_t i, float v) { p[i] = v; }
__device__ inline void store(uint16_t *p, int64_t i, float v) { p[i] = f32_to_bf16_bits(v); }
template <typename T> __device__ inline float round_act(float v) { return v; }
template <> __device__ inline float round_act<uint16_t>(float v) { return rope_math::rb(v); }

// ---- q/k norm + RoPE: one block per (token, head) ------------------------------------------------

// One head: zero-centred RMSNorm (1 + w), then RoPE on the first 2 * half dims, written to o. Shared by the
// single-call and the multi-job kernel, so both compute exactly the same values.
// triple: this row's interleaved-mRoPE (t, h, w) section positions (kernels/rope.hpp MropePos), or null for
// the scalar pos (text-only: all sections equal pos, and pair j's angle is pos * inv_freq[j] as ever -
// bit-identical, the branch is outside the rotation math).
template <typename T>
__device__ inline void norm_rope_head(const T *x, T *o, int64_t D, const float *w, float eps, int64_t half, int64_t pos,
                                      const int64_t *triple, const float *inv_freq, float cos_sin_scale, float *row,
                                      float *red) {
    constexpr bool kBF16 = sizeof(T) == 2;
    // Same reduction shape as rmsnorm_zc (strided partials, tree), same per-element formula.
    float ss = 0.f;
    for (int64_t j = threadIdx.x; j < D; j += blockDim.x) {
        const float v = load(x, j);
        ss += v * v;
    }
    red[threadIdx.x] = ss;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(red[0] / (float)D + eps);
    for (int64_t j = threadIdx.x; j < D; j += blockDim.x) row[j] = round_act<T>((load(x, j) * inv) * (1.0f + w[j]));
    __syncthreads();  // all of x read and row complete before any write (in place is safe)
    for (int64_t j = threadIdx.x; j < D; j += blockDim.x) {
        if (j < half) {
            float c, s, y0, y1;
            rope_math::cos_sin<kBF16>(triple ? triple[j % 3] : pos, inv_freq[j], cos_sin_scale, c, s);
            rope_math::rotate<kBF16>(row[j], row[j + half], c, s, y0, y1);
            store(o, j, y0);
            store(o, j + half, y1);
        } else if (j >= 2 * half) {
            store(o, j, row[j]);
        }
    }
}

// Multi-job: blocks job-major, T * heads of each; a job without w copies its heads verbatim.
struct NormRopeJobsArg {
    NormRopeJob j[kMaxNormRopeJobs];
    int n;
    int64_t max_d;
    const int64_t *pos3 = nullptr;  // interleaved-mRoPE triples for rows 0..T-1 (null: scalar pos0 + t)
};

template <typename T>
__global__ void __launch_bounds__(kNormThreads)
    qk_norm_rope_jobs_kernel(NormRopeJobsArg a, int64_t T_, float eps, int64_t half, int64_t pos0,
                             const float *inv_freq, float cos_sin_scale) {
    extern __shared__ float row[];  // max D normalized values, then kNormThreads partial sums
    int64_t b = blockIdx.x;
    int k = 0;
    while (k + 1 < a.n && b >= T_ * a.j[k].heads) b -= T_ * a.j[k].heads, ++k;  // uniform across the block
    const NormRopeJob &jb = a.j[k];
    const int64_t t = b / jb.heads, h = b % jb.heads;
    const T *x = static_cast<const T *>(jb.in) + t * jb.in_ts + h * jb.in_hs;
    const int64_t pos = jb.out_pos0 + t;
    T *o = jb.out_block_table
               ? reinterpret_cast<T *>(static_cast<uint8_t *>(jb.out) +
                                       (int64_t)jb.out_block_table[pos >> 8] * jb.out_page_stride) +
                     (pos & 255) * jb.out_ts + h * jb.out_hs
               : static_cast<T *>(jb.out) + t * jb.out_ts + h * jb.out_hs;
    if (jb.w == nullptr) {
        for (int64_t j = threadIdx.x; j < jb.D; j += blockDim.x) o[j] = x[j];
        return;
    }
    norm_rope_head(x, o, jb.D, jb.w, eps, half, pos0 + t, a.pos3 ? a.pos3 + 3 * t : nullptr, inv_freq, cos_sin_scale,
                   row, row + a.max_d);
}

// ---- attention: partial softmax per (key split, KV head, token), one wave per query head --------

// Block = G waves (the query heads sharing KV head kh). K/V tiles of kTile keys are staged in LDS in
// the activation dtype, loaded with 16-byte vector loads and shared by the G waves. LDS rows are
// unpadded; their 16-byte chunks are XOR-swizzled by key (chunk c of key j lives at c ^ (j % 16)) so
// both the per-key score reads and the per-dim P*V reads are conflict-free 16-byte LDS reads.
// Scores: lane l takes key l % kTile over half of D; the halves are summed with a shuffle.
// Output: lane owns D / warpSize consecutive dims. Writes (m, l, acc[D]) unnormalized per
// (token, head, split).
template <typename T>
__device__ inline void unpack(const uint4 &u, float (&f)[16 / sizeof(T)]);
template <>
__device__ inline void unpack<uint16_t>(const uint4 &u, float (&f)[8]) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) f[2 * i] = __uint_as_float(w[i] << 16), f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
}
template <>
__device__ inline void unpack<float>(const uint4 &u, float (&f)[4]) {
    f[0] = __uint_as_float(u.x), f[1] = __uint_as_float(u.y), f[2] = __uint_as_float(u.z), f[3] = __uint_as_float(u.w);
}

// GATHER (QSA): query t attends to the tokens of its nsel[t] selected blocks sel[t * sel_ld + i] (4 each, in
// list order) and then its (pos + 1) % 4 tail tokens - key index j of the query maps to a position; otherwise keys
// 0..pos (dense, causal).
// R: the K/V reader (kernels/kv8_math.hpp) - the BF16 / FP32 cache or the 8-bit one.
template <typename T, bool GATHER, typename R>
__global__ void
#if defined(__HIP_DEVICE_COMPILE__)
    __attribute__((target("cumode")))
#endif
    attention_partial_kernel(const T *q, int64_t q_ts, int64_t q_hs, R kv,
                                         int64_t Hq, int64_t Hk, int64_t pos0, int64_t kps, float scale,
                                         float *ws, int64_t splits, const int32_t *sel, const int32_t *nsel,
                                         int64_t sel_ld, uint32_t *err) {
    constexpr int kVec = 16 / sizeof(T);        // elements per 16-byte chunk
    constexpr int kChunks = kD / kVec;          // chunks per row
    __shared__ uint4 ks[kTile][kChunks], vs[kTile][kChunks];
    extern __shared__ float qs_flat[];  // [G][kD], sized at launch
    float(*qs)[kD] = reinterpret_cast<float(*)[kD]>(qs_flat);
    const int G = (int)(Hq / Hk);
    const int lane = threadIdx.x % warpSize;
#if defined(__HIP_DEVICE_COMPILE__)
    const int wv = __builtin_amdgcn_readfirstlane((int)(threadIdx.x / warpSize));
#else
    const int wv = (int)(threadIdx.x / warpSize);
#endif
    const int64_t sp = blockIdx.x, kh = blockIdx.y, t = blockIdx.z;
    const int64_t h = kh * G + wv;
    const int64_t pos = pos0 + t;
    const int64_t tail_n = (pos + 1) % kQsaTokens, tail0 = pos + 1 - tail_n;
    const int64_t g0q = kv8_math::exact_from(pos);  // 8-bit K/V: the rows this query sees exact (kernels/kv8.hpp)
    // A selection outside the query's complete blocks (a bug upstream) sets err (err[1] = the token, err[2] = the
    // bad value; the first flag wins) and is clamped to a visible key, so nothing out of bounds is read and the
    // caller fails the request (check_attention_error).
    const int64_t complete = (pos + 1) / kQsaTokens;
    auto flag = [&](int64_t value) {
        if (atomicCAS(err, 0u, 1u) == 0u) err[1] = (uint32_t)t, err[2] = (uint32_t)value;
    };
    int64_t ns = GATHER ? nsel[t] : 0;
    if (GATHER && (ns < 0 || ns > sel_ld || ns > complete)) {
        if (threadIdx.x == 0 && sp == 0 && kh == 0) flag(ns);
        ns = ns < 0 ? 0 : min(ns, min(sel_ld, complete));
    }
    const int64_t n_sel_keys = ns * kQsaTokens;
    const int64_t n_keys = GATHER ? n_sel_keys + tail_n : pos + 1;  // causal either way
    const int32_t *sel_row = GATHER ? sel + t * sel_ld : nullptr;
    auto key_pos = [&](int64_t j) -> int64_t {
        if (!GATHER) return j;
        if (j >= n_sel_keys) return tail0 + (j - n_sel_keys);
        const int64_t b = sel_row[j / kQsaTokens];
        if (b < 0 || b >= complete) {
            flag(b);
            return pos;
        }
        return b * kQsaTokens + j % kQsaTokens;
    };
    const int64_t k_begin = sp * kps, k_end = min(n_keys, k_begin + kps);
    constexpr int kPerLane = kD / 32;           // output dims per lane (wave32)
    constexpr int kLaneChunks = kPerLane / kVec; // 1 (BF16) or 2 (F32)

    for (int i = threadIdx.x; i < G * kD; i += blockDim.x)
        qs[i / kD][i % kD] = load(q, t * q_ts + (kh * G + i / kD) * q_hs + i % kD);

    float m = -INFINITY, l = 0.f, acc[kPerLane];
#pragma unroll
    for (int e = 0; e < kPerLane; ++e) acc[e] = 0.f;

    const int key_lane = lane % kTile, half_sel = lane / kTile;  // wave32: 2 halves of D per key
    for (int64_t k0 = k_begin; k0 < k_end; k0 += kTile) {
        __syncthreads();  // previous tile consumed (and q staged, first time)
        const int64_t nk = min((int64_t)kTile, k_end - k0);
        for (int i = threadIdx.x; i < kTile * kChunks; i += blockDim.x) {
            const int j = i / kChunks, c = i % kChunks;
            uint4 kv4 = {0, 0, 0, 0}, vv4 = {0, 0, 0, 0};
            if (j < nk) {
                const int64_t row = key_pos(k0 + j), col = kh * kD + (int64_t)c * kVec;
                kv4 = kv.k(row, col, g0q);
                vv4 = kv.v(row, col, g0q);
            }
            ks[j][c ^ (j % 16)] = kv4;
            vs[j][c ^ (j % 16)] = vv4;
        }
        __syncthreads();
        float dot = 0.f;
#pragma unroll 4
        for (int c = half_sel * (kChunks / 2); c < (half_sel + 1) * (kChunks / 2); ++c) {
            float kf[kVec];
            unpack<T>(ks[key_lane][c ^ (key_lane % 16)], kf);
            const float *qr = &qs[wv][c * kVec];
#pragma unroll
            for (int e = 0; e < kVec; ++e) dot = fmaf(qr[e], kf[e], dot);
        }
        for (int off = kTile; off < warpSize; off <<= 1) dot += __shfl_xor(dot, off);
        const float s = key_lane < nk ? dot * scale : -INFINITY;
        float tile_max = s;
        for (int off = warpSize / 2; off > 0; off >>= 1) tile_max = fmaxf(tile_max, __shfl_xor(tile_max, off));
        const float m_new = fmaxf(m, tile_max);
        const float alpha = expf(m - m_new);  // m = -inf on the first tile: alpha = 0
        const float p = key_lane < nk ? expf(s - m_new) : 0.f;
        float psum = lane < kTile ? p : 0.f;
        for (int off = warpSize / 2; off > 0; off >>= 1) psum += __shfl_xor(psum, off);
        l = l * alpha + psum;
#pragma unroll
        for (int e = 0; e < kPerLane; ++e) acc[e] *= alpha;
        for (int j = 0; j < nk; ++j) {
            const float pj = __shfl(p, j);
#pragma unroll
            for (int cc = 0; cc < kLaneChunks; ++cc) {
                float vf[kVec];
                unpack<T>(vs[j][(lane * kLaneChunks + cc) ^ (j % 16)], vf);
#pragma unroll
                for (int e = 0; e < kVec; ++e) acc[cc * kVec + e] = fmaf(pj, vf[e], acc[cc * kVec + e]);
            }
        }
        m = m_new;
    }
    float *o = ws + ((t * Hq + h) * splits + sp) * (kD + 2);
    if (lane == 0) o[0] = m, o[1] = l;
#pragma unroll
    for (int e = 0; e < kPerLane; ++e) o[2 + lane * kPerLane + e] = acc[e];
}

// Merge the splits of one (token, head), divide by the softmax sum, times sigmoid(gate). The per-split
// maxima and weights are computed cooperatively (split counts reach the hundreds), then each thread
// sums its dim over the splits with independent loads.
constexpr int kMaxSplits = 1024;
template <typename T>
__global__ void __launch_bounds__(kD) attention_combine_kernel(const float *ws, int64_t splits, const T *gate,
                                                               int64_t q_ts, int64_t q_hs, int64_t Hq, T *out) {
    __shared__ float wgt[kMaxSplits], red[kD];
    const int64_t h = blockIdx.x, t = blockIdx.y;
    const float *p = ws + (t * Hq + h) * splits * (kD + 2);
    const int d = threadIdx.x;
    float mx = -INFINITY;
    for (int64_t i = d; i < splits; i += kD) mx = fmaxf(mx, p[i * (kD + 2)]);
    red[d] = mx;
    __syncthreads();
    for (int s = kD / 2; s > 0; s >>= 1) {
        if (d < s) red[d] = fmaxf(red[d], red[d + s]);
        __syncthreads();
    }
    const float M = red[0];
    __syncthreads();
    float lsum = 0.f;
    for (int64_t i = d; i < splits; i += kD) {
        const float mi = p[i * (kD + 2)];
        const float f = mi == -INFINITY ? 0.f : expf(mi - M);  // empty split: weight 0
        wgt[i] = f;
        lsum = fmaf(p[i * (kD + 2) + 1], f, lsum);
    }
    red[d] = lsum;
    __syncthreads();
    for (int s = kD / 2; s > 0; s >>= 1) {
        if (d < s) red[d] += red[d + s];
        __syncthreads();
    }
    const float L = red[0];
    float a = 0.f;
#pragma unroll 8
    for (int64_t i = 0; i < splits; ++i) {
        const float wi = wgt[i];
        if (wi != 0.f) a = fmaf(p[i * (kD + 2) + 2 + d], wi, a);
    }
    const float g = load(gate, t * q_ts + h * q_hs + d);
    store(out, t * Hq * kD + h * kD + d, (a / L) * (1.0f / (1.0f + expf(-g))));
}

// ---- attention on the matrix units (BF16, multi-token forwards) ----------------------------------

// Block = kWWaves waves for one (split, KV head, token); all waves walk the split's keys together, 16 per tile, and
// split the head dim D: wave w owns dims [kDW w, kDW (w + 1)). Per tile:
//   S [16 heads x 16 keys] = Q K^T - each wave its kDW dims (kDW / 16 WMMA steps, K rows read straight from the
//     cache through the selection), the partials summed through LDS;
//   the online softmax in FP32, computed identically by every wave (a row's 16 keys are one lane half's 16 lanes:
//     shuffle reductions), so all waves hold the same m, l, P;
//   O [16 x kDW] += P V_w - P as BF16 hi + lo from LDS, V_w (the wave's dims of the 16 keys) transposed in LDS.
// The C layout's row for element v (2v + lane / 16) is the same in S and O, so the softmax rescale of O is per
// element. Query rows past G are zero and never written. The softmax is split by rows across the waves (shared P
// and rescale factors in LDS); Q fragments stay in registers; the next tile's K / V rows load during this tile's
// softmax and P * V; gathered key positions come from a per-chunk LDS table. Measured (gathered
// at 8k, T = 512): 139.7 ms per 512 tokens (the first version: all of D in one wave, 240 VGPRs, occupancy 2, a
// 32-way conflicted V transpose) -> 33.6 (208 VGPRs, 16.7 KB LDS, occupancy 7); the vector kernel: 142.9.
constexpr int kWWaves = 4;  // 8 waves x 32 dims measured slower (36.8 vs 33.6 ms per 512 tokens at 8k, occupancy 10 vs 7)
constexpr int kDW = kD / kWWaves;  // head dims per wave
constexpr int kEPW = 8 / kWWaves;  // softmax elements (of a lane's 8 S rows) per wave
static_assert(kDW % 32 == 0 && 8 % kWWaves == 0, "wave split: whole 32-dim steps, whole S elements per wave");
// Row stride (BF16 elements) of the transposed V tile [kDW][16 keys] and of P [16][16] in LDS:
// - kTLd = 24 (12 dwords = 48 B, 16-byte aligned, 0 bank conflicts on ds_load_b128 / wmma_load_rows_a16)
// - kTLdDefer = 20 (10 dwords = 40 B, used only with kDeferK where sp[4][8][32] doubles as kparams scratch)
constexpr int kTLd = 24;
constexpr int kTLdDefer = 20;
constexpr int kKeyChunk = 128;  // keys per position-table fill (a multiple of the 16-key tile)
// The 8-bit K's deferred path (kDeferK) up to this many tokens a call: unstaged, gathered at 96k it is -4 .. -8% at
// M = 16-48, flat at 64, +1% from 96 (where staging usually takes over anyway: kv8_stage_pays).
constexpr int64_t kDeferKMaxTokens = 64;
// A workgroup barrier that orders LDS only. __syncthreads' workgroup fence also waits for every global load the
// wave has in flight (s_waitcnt vmcnt(0): in WGP mode a workgroup spans two CUs' L0 caches), so in the tile loop it
// drained the next tile's K / V prefetch at every tile. The loop's waves share only LDS, so LDS ordering suffices.
__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
// x from lane ^ M of the same 16-lane row (M < 16): a DPP row_xmask move, one VALU op. __shfl_xor compiles to
// ds_bpermute, an LDS-crossbar trip - 16 of them a tile in the softmax's row reductions. The same values in the
// same order, so the reductions are bit-identical.
template <int M>
__device__ __forceinline__ float row_xor(float x) {
    static_assert(M > 0 && M < 16, "row_xor: a lane mask within one 16-lane row");
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x160 + M, 0xf, 0xf, false));
}
__device__ __forceinline__ uint16_t bf16_to_f16_rtz(uint16_t bf) {
    const uint32_t p = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(__uint_as_float((uint32_t)bf << 16), 0.0f));
    return (uint16_t)(p & 0xffffu);
}
template <typename R>
struct IsBf16zReader : std::false_type {};
template <>
struct IsBf16zReader<Bf16zReader> : std::true_type {};
template <typename R>
constexpr bool kIsBf16z = IsBf16zReader<std::decay_t<R>>::value;

// A lane's K / V loads of the 16-key tile at t0 from the BF16 / bf16z cache. row(j): key j's resolved row
// (kv8_math::PlainReader::resolve / Bf16zReader::resolve), looked up before the tile, so no load here waits for a page
// id. Past the last key K reads key t0 (its S is masked) and V is zero.
template <int NK, int NV, typename R, typename Row>
__device__ __forceinline__ void load_tile_resolved(const R &kv, Row &&row, int32_t t0, int32_t end, int col, int kp2,
                                                   int grp, int64_t c0, uint4 (&k)[NK], uint4 (&va)[NV],
                                                   uint4 (&vb)[NV]) {
    const int32_t j = t0 + col, ja = t0 + 2 * kp2, jb = ja + 1;
    const uint32_t ck = (uint32_t)c0, cv = ck + 8 * (uint32_t)grp;
    if constexpr (kIsBf16z<R>) {
        kv.template load_k_resolved<NK>(row(j < end ? j : t0), ck, k);
        kv.template load_v_resolved<NV>(row(ja < end ? ja : t0), cv, ja < end, va);
        kv.template load_v_resolved<NV>(row(jb < end ? jb : t0), cv, jb < end, vb);
        return;
    } else {
        const uint4 *pk = kv.k_at(row(j < end ? j : t0), ck);
#pragma unroll
        for (int i = 0; i < NK; ++i) k[i] = pk[i];
        const uint4 *pa = kv.v_at(row(ja < end ? ja : t0), cv), *pb = kv.v_at(row(jb < end ? jb : t0), cv);
#pragma unroll
        for (int i = 0; i < NV; ++i) {
            va[i] = ja < end ? pa[4 * i] : make_uint4(0, 0, 0, 0);
            vb[i] = jb < end ? pb[4 * i] : make_uint4(0, 0, 0, 0);
        }
    }
}
// Exact BF16x2 prefill/decode attention body (P as BF16 hi + lo; shortcut One=true mode retired).
// Defer: kDeferK below (wmma_attention_launch picks it by the call's size).
template <bool GATHER, bool Defer, bool SingleSplit, typename R>
__device__ __forceinline__ void
    attention_partial_wmma_body(const uint16_t *q, int64_t q_ts, int64_t q_hs, R kv, int64_t Hq, int64_t Hk,
                                int64_t pos0, int64_t kps, float scale, float *ws, int64_t splits,
                                const int32_t *sel, const int32_t *nsel, int64_t sel_ld, uint32_t *err,
                                const uint16_t *gate, uint16_t *out, int64_t sp_i, int64_t kh, int64_t t,
                                int64_t out_t_pad = 0) {
    constexpr bool kDeferK = Defer && R::kKF16 && !R::kStaged;
    constexpr int kLd = kDeferK ? kTLdDefer : kTLd;
    // When !kDeferK, keep kLd=24 (16B-aligned ds_load_b128) while staying <= 16,384 B LDS (4 WG/WGP on gfx1151):
    // self-partial retention sends only the 3 cross-wave slices (sp_xfer: 3,072 B) unioned with {ps[2], s_alpha} (1,600 B).
    // Total LDS (!kDeferK, GATHER): 12,288 (vt) + 3,072 (union) + 512 (kpos) = 15,872 B <= 16,384 B.
    struct SpUnion {
        union {
            float sp_xfer[kWWaves][kWWaves - 1][kEPW][32];
            struct {
                __attribute__((aligned(16))) uint16_t ps[2][16 * kLd];
                float s_alpha[16];
            } p;
        } u;
    };
    struct SpDefer {
        float sp[kWWaves][8][32];
        __attribute__((aligned(16))) uint16_t ps[2][16 * kLd];
        float s_alpha[16];
    };
    __shared__ __attribute__((aligned(16))) std::conditional_t<kDeferK, SpDefer, SpUnion> scratch;
    __shared__ __attribute__((aligned(16))) uint16_t vt[kWWaves][kDW * kLd];
    __shared__ int32_t kpos[GATHER ? kKeyChunk : 1];  // positions of the current chunk's keys (GATHER), resolved once
    uint16_t *ph = nullptr, *pl = nullptr;
    float *s_alpha = nullptr;
    if constexpr (kDeferK) {
        ph = scratch.ps[0];
        pl = scratch.ps[1];
        s_alpha = scratch.s_alpha;
        static_assert(sizeof(scratch.sp[0]) == 4 * kDW * sizeof(uint32_t), "kDeferK: the params' slot is one wave's sp row");
    } else {
        ph = scratch.u.p.ps[0];
        pl = scratch.u.p.ps[1];
        s_alpha = scratch.u.p.s_alpha;
    }
    const int G = (int)(Hq / Hk), lane = (int)threadIdx.x % 32, w = (int)threadIdx.x / 32, col = lane % 16,
              half = lane / 16, d_w = w * kDW;
    const int64_t pos = pos0 + t;
    const int64_t tail_n = (pos + 1) % kQsaTokens, tail0 = pos + 1 - tail_n, complete = (pos + 1) / kQsaTokens;
    const int64_t g0q = kv8_math::exact_from(pos);  // 8-bit K/V: the rows this query sees exact (kernels/kv8.hpp)
    auto flag = [&](int64_t value) {
        if (atomicCAS(err, 0u, 1u) == 0u) err[1] = (uint32_t)t, err[2] = (uint32_t)value;
    };
    int64_t ns = GATHER ? nsel[t] : 0;
    if (GATHER && (ns < 0 || ns > sel_ld || ns > complete)) {
        if (threadIdx.x == 0 && sp_i == 0 && kh == 0) flag(ns);
        ns = ns < 0 ? 0 : min(ns, min(sel_ld, complete));
    }
    const int64_t n_sel_keys = ns * kQsaTokens, n_keys = GATHER ? n_sel_keys + tail_n : pos + 1;
    const int32_t *sel_row = GATHER ? sel + t * sel_ld : nullptr;
    auto key_pos = [&](int64_t j) -> int64_t {
        if (!GATHER) return j;
        if (j >= n_sel_keys) return tail0 + (j - n_sel_keys);
        const int64_t b = sel_row[j / kQsaTokens];
        if (b < 0 || b >= complete) {
            flag(b);
            return pos;
        }
        return b * kQsaTokens + j % kQsaTokens;
    };
    // This wave's Q fragments (its kDW dims; row col = query head kh G + col, zero past G), kept in registers. Over
    // the 8-bit cache (R::kKF16) the scores run in F16 - q converted here once, K read as F16 (kv8_math::f16x2).
    using QFrag = std::conditional_t<R::kKF16, wmma_f16x16, wmma_bf16x16>;
    QFrag qf[kDW / 16];
#pragma unroll
    for (int i = 0; i < kDW / 16; ++i) {
        uint4 a0 = make_uint4(0, 0, 0, 0), a1 = a0;
        if (col < G) {
            const uint16_t *qr = q + t * q_ts + (kh * G + col) * q_hs + d_w + 16 * i;
            a0 = *reinterpret_cast<const uint4 *>(qr), a1 = *reinterpret_cast<const uint4 *>(qr + 8);
        }
        if constexpr (R::kKF16) a0 = kv8_math::bf16_to_f16x8(a0), a1 = kv8_math::bf16_to_f16x8(a1);
        const wmma_u32x8 u = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        qf[i] = __builtin_bit_cast(QFrag, u);
    }
    const int64_t kb = sp_i * kps, ke = min(n_keys, kb + kps);
    // The softmax is split by rows: wave w owns elements v = kEPW w + e (rows 2v, 2v + 1) - their m, l and P.
    float m[kEPW], l[kEPW];
    wmma_f32x8 o[kDW / 16];
#pragma unroll
    for (int e = 0; e < kEPW; ++e) m[e] = -INFINITY, l[e] = 0.f;
#pragma unroll
    for (int j = 0; j < kDW / 16; ++j) o[j] = wmma_f32x8{};
    uint16_t *vtw = vt[w];
    // The tile loop's key indices and positions in 32 bits (positions < kMaxPos = 2^24, check_shape): 64-bit
    // compares and adds were ~20 of a tile's ~217 non-WMMA VALU instructions.
    const int32_t kb32 = (int32_t)kb, ke32 = (int32_t)ke, pos32 = (int32_t)pos, g032 = (int32_t)g0q;
    // A key's position: through the chunk table (GATHER) or the key index itself. j >= kb, so the unsigned slot is
    // the same one - a mask, where the signed 64-bit modulo took ~8 instructions.
    auto kpos_of = [&](int32_t j) -> int32_t { return GATHER ? kpos[(uint32_t)(j - kb32) % kKeyChunk] : j; };
    // Positions (BF16 cache: resolved rows) of keys [j0, j0 + kKeyChunk) - all threads, caller syncs.
    auto fill_table = [&](int64_t j0) {
        for (int64_t j = j0 + threadIdx.x; j < min(ke, j0 + kKeyChunk); j += kWWaves * 32)
            if constexpr (R::kKF16) kpos[(uint32_t)(j - kb) % kKeyChunk] = (int32_t)key_pos(j);
            else kpos[(uint32_t)(j - kb) % kKeyChunk] = kv.resolve((int32_t)key_pos(j));
    };
    // Software-pipelined: tile k0 + 16's K rows (this lane's key column, the wave's dims) and V chunks (keys 2 kp2,
    // 2 kp2 + 1 of the lane's dim group) are loaded into registers while tile k0 computes.
    const int kp2 = lane % 8, grp = lane / 8;
    constexpr int kKLoads = kDW / 8, kVLoads = kDW / 32;  // 16-byte loads per lane per tile
    const int64_t c0 = kh * kD + d_w;
    uint4 kr[kKLoads], va_r[kVLoads], vb_r[kVLoads];
    int32_t dense_off = 0;  // !GATHER, BF16 cache: resolved row - position, for the page of the tile being loaded
    auto load_tile = [&](int32_t t0) {
        if constexpr (!R::kKF16) {
            // Tiles start at multiples of 16 (kps is one), so a dense tile lies in one page.
            if (!GATHER && (t0 == kb32 || (t0 & 255) == 0)) dense_off = kv.resolve(t0) - t0;
            return load_tile_resolved(kv, [&](int32_t j) { return kpos_of(j) + dense_off; }, t0, ke32, col, kp2, grp, c0,
                                      kr, va_r, vb_r);
        }
        const int32_t krow = t0 + col < ke32 ? kpos_of(t0 + col) : pos32;
        const int32_t ka = t0 + 2 * kp2, kb2 = ka + 1;
        const int64_t c0 = kh * kD + d_w;
        // A staged reader's split of the keys: a tile whose 16 keys all exist and lie below g0q (the dequantized
        // range - every tile but the last one or two with ascending selections) loads them straight from the staged
        // copy, one test per tile instead of one per load. The ballot covers the V keys too: the K lanes' columns
        // are the tile's 16 keys, which ka, kb2 also range over. Bit-identical to the per-load reader.
        if constexpr (R::kStaged) {
            if (__builtin_amdgcn_ballot_w32(t0 + col >= ke32 || krow >= g032) == 0u) {
                // 32-bit byte offsets (StagedReader::ks_at): rows < staged_rows, the copy under 4 GiB (check_kv).
                const uint32_t rb = kv.row_bytes(), cb = (uint32_t)c0 * 2u;
                const uint32_t ko = (uint32_t)krow * rb + cb;
#pragma unroll
                for (int i = 0; i < kKLoads; ++i) kr[i] = kv.ks_at(ko + 16u * (uint32_t)i);
                const uint32_t vao = (uint32_t)kpos_of(ka) * rb + cb + (uint32_t)grp * 16u,
                               vbo = (uint32_t)kpos_of(kb2) * rb + cb + (uint32_t)grp * 16u;
#pragma unroll
                for (int i = 0; i < kVLoads; ++i) va_r[i] = kv.vs_at(vao + 64u * (uint32_t)i), vb_r[i] = kv.vs_at(vbo + 64u * (uint32_t)i);
                return;
            }
        }
        if constexpr (kDeferK) {
            // Codes raw, or the exact BF16 row (a key past ke reads the call's own row, exact; its S is masked).
            const bool kx_load = t0 + col >= ke32 || krow >= g032;
            if (kx_load) {
#pragma unroll
                for (int i = 0; i < kKLoads; ++i) kr[i] = kv.kexact(krow, c0 + 8 * i);
            } else {
                const auto h = kv.krow(krow);  // the row's page and bases once, not per chunk
#pragma unroll
                for (int i = 0; i < kKLoads; ++i) {
                    const uint2 u = kv.kcodes_at(h, c0 + 8 * i);
                    kr[i] = make_uint4(u.x, u.y, 0u, 0u);
                }
            }
        } else if constexpr (R::kRows && R::kKF16) {
            // k16 per chunk, with the row's addressing hoisted: krow >= g0q is k16's own exact test (a key past ke
            // reads the call's row, pos >= g0q).
            if (krow >= g032) {
#pragma unroll
                for (int i = 0; i < kKLoads; ++i) kr[i] = kv8_math::bf16_to_f16x8(kv.kexact(krow, c0 + 8 * i));
            } else {
                const auto h = kv.krow(krow);
#pragma unroll
                for (int i = 0; i < kKLoads; ++i) kr[i] = kv.k16_at(h, c0 + 8 * i);
            }
        } else {
#pragma unroll
            for (int i = 0; i < kKLoads; ++i) {
                if constexpr (R::kKF16) kr[i] = kv.k16(krow, c0 + 8 * i, g0q);
            }
        }
        const int32_t ra = ka < ke32 ? kpos_of(ka) : -1, rb2 = kb2 < ke32 ? kpos_of(kb2) : -1;
        if constexpr (R::kRows) {
            // v per chunk with each key's addressing hoisted (v's exact test: row >= g0q).
            const bool qa = ra >= 0 && ra < g032, qb = rb2 >= 0 && rb2 < g032;
            const auto ha = qa ? kv.vrow(ra) : typename R::Row{}, hb = qb ? kv.vrow(rb2) : typename R::Row{};
#pragma unroll
            for (int i = 0; i < kVLoads; ++i) {
                const int c = grp * 8 + 32 * i;
                va_r[i] = ra < 0 ? make_uint4(0, 0, 0, 0) : qa ? kv.v_at(ha, c0 + c) : kv.vexact(ra, c0 + c);
                vb_r[i] = rb2 < 0 ? make_uint4(0, 0, 0, 0) : qb ? kv.v_at(hb, c0 + c) : kv.vexact(rb2, c0 + c);
            }
        } else {
#pragma unroll
            for (int i = 0; i < kVLoads; ++i) {
                const int c = grp * 8 + 32 * i;
                va_r[i] = ra >= 0 ? kv.v(ra, c0 + c, g0q) : make_uint4(0, 0, 0, 0);
                vb_r[i] = rb2 >= 0 ? kv.v(rb2, c0 + c, g0q) : make_uint4(0, 0, 0, 0);
            }
        }
    };
    if (GATHER && kb < ke) fill_table(kb);
    __syncthreads();  // the first key table staged
    if (kb < ke) load_tile(kb32);
    for (int32_t k0 = kb32; k0 < ke32; k0 += 16) {
        const bool valid = k0 + col < ke32;
        if constexpr (kDeferK) {
            // Load this tile's params directly into sp[w] (1 KB = 4 quads x kDW words) without keeping them in VGPR across tiles
            const int32_t jq = k0 + 4 * (lane / 8), prow = jq < ke32 ? kpos_of(jq) : g032;
            uint4 p0 = make_uint4(0, 0, 0, 0), p1 = p0;
            if (prow < g032) {
                const uint4 *pp = reinterpret_cast<const uint4 *>(kv.kparams(prow, c0 + 8 * (lane % 8)));
                p0 = pp[0], p1 = pp[1];
            }
            uint32_t *kpl = reinterpret_cast<uint32_t *>(&scratch.sp[w][0][0]);
            uint4 *dst = reinterpret_cast<uint4 *>(kpl + (lane / 8) * kDW + 8 * (lane % 8));
            dst[0] = p0, dst[1] = p1;
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
            const uint32_t *pq = kpl + (col / 4) * kDW;
            const int32_t krow_k0 = k0 + col < ke32 ? kpos_of(k0 + col) : pos32;
            const bool kx_k0 = k0 + col >= ke32 || krow_k0 >= g032;
#pragma unroll
            for (int i = 0; i < kKLoads; ++i)
                kr[i] = kx_k0 ? kv8_math::bf16_to_f16x8(kr[i]) : R::k16_from(make_uint2(kr[i].x, kr[i].y), pq + 8 * i);
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
        }
        // This wave's part of S from the loaded K rows: its kDW dims, as two independent accumulation chains.
        wmma_f32x8 s0 = {}, s1 = {};
#pragma unroll
        for (int d0 = 0; d0 < kDW; d0 += 32) {
            const int i0 = d0 / 8;
            const wmma_u32x8 bu0 = {kr[i0].x, kr[i0].y, kr[i0].z, kr[i0].w, kr[i0 + 1].x, kr[i0 + 1].y, kr[i0 + 1].z, kr[i0 + 1].w};
            const wmma_u32x8 bu1 = {kr[i0 + 2].x, kr[i0 + 2].y, kr[i0 + 2].z, kr[i0 + 2].w,
                                    kr[i0 + 3].x, kr[i0 + 3].y, kr[i0 + 3].z, kr[i0 + 3].w};
            if constexpr (R::kKF16) {
                s0 = wmma_f16(qf[d0 / 16], __builtin_bit_cast(wmma_f16x16, bu0), s0);
                s1 = wmma_f16(qf[d0 / 16 + 1], __builtin_bit_cast(wmma_f16x16, bu1), s1);
            } else {
                s0 = wmma_bf16(qf[d0 / 16], __builtin_bit_cast(wmma_bf16x16, bu0), s0);
                s1 = wmma_bf16(qf[d0 / 16 + 1], __builtin_bit_cast(wmma_bf16x16, bu1), s1);
            }
        }
        float s_own[kEPW];
        if constexpr (kDeferK) {
#pragma unroll
            for (int v = 0; v < 8; ++v) scratch.sp[w][v][lane] = s0[v] + s1[v];
        } else {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const float val = s0[v] + s1[v];
                const int dst_w = v / kEPW, ev = v % kEPW;
                if (dst_w == w) s_own[ev] = val;
                else scratch.u.sp_xfer[dst_w][(w < dst_w) ? w : (w - 1)][ev][lane] = val;
            }
        }
        // V transposed, the wave's dims: each dim's pair of keys (2 kp2, 2 kp2 + 1) as one 32-bit word via v_perm_b32.
        {
            uint32_t *vt32 = reinterpret_cast<uint32_t *>(vtw);
#pragma unroll
            for (int ci = 0; ci < kVLoads; ++ci) {
                const int c = grp * 8 + 32 * ci;
                const uint32_t aw[4] = {va_r[ci].x, va_r[ci].y, va_r[ci].z, va_r[ci].w};
                const uint32_t bw[4] = {vb_r[ci].x, vb_r[ci].y, vb_r[ci].z, vb_r[ci].w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    vt32[((c + 2 * i) * kLd + 2 * kp2) / 2] = __builtin_amdgcn_perm(bw[i], aw[i], 0x05040100u);
                    vt32[((c + 2 * i + 1) * kLd + 2 * kp2) / 2] = __builtin_amdgcn_perm(bw[i], aw[i], 0x07060302u);
                }
            }
        }
        // The next tile's rows into the same registers: in flight during this tile's softmax and P * V.
        const int32_t k1 = k0 + 16;
        if (k1 < ke32) {
            if (GATHER && (uint32_t)(k1 - kb32) % kKeyChunk == 0) {
                if constexpr (kDeferK) lds_barrier();
                fill_table(k1);
                lds_barrier();
            }
            load_tile(k1);
        }
        lds_barrier();  // all S partials written; every wave done with the previous tile's P
        // Gather full S partials in exact wave order 0..3 before writing ps/s_alpha (union in !kDeferK).
        float sfull_r[kEPW];
#pragma unroll
        for (int e = 0; e < kEPW; ++e) {
            if constexpr (kDeferK) {
                const int v = kEPW * w + e;
                float sf = scratch.sp[0][v][lane];
#pragma unroll
                for (int u = 1; u < kWWaves; ++u) sf += scratch.sp[u][v][lane];
                sfull_r[e] = sf;
            } else {
                float sf = 0.f;
#pragma unroll
                for (int u = 0; u < kWWaves; ++u) {
                    const float term = (u == w) ? s_own[e] : scratch.u.sp_xfer[w][(u < w) ? u : (u - 1)][e][lane];
                    sf = (u == 0) ? term : (sf + term);
                }
                sfull_r[e] = sf;
            }
        }
        if constexpr (!kDeferK) lds_barrier();  // all waves read sp_xfer before ps/s_alpha overwrite the union
        // This wave's rows: online softmax, P hi / lo and the rescale factors into LDS for every wave.
#pragma unroll
        for (int e = 0; e < kEPW; ++e) {
            const int v = kEPW * w + e, r = 2 * v + half;
            const float sv = valid ? sfull_r[e] * scale : -INFINITY;
            float mx = sv;
            mx = fmaxf(mx, row_xor<1>(mx)), mx = fmaxf(mx, row_xor<2>(mx)), mx = fmaxf(mx, row_xor<4>(mx)),
            mx = fmaxf(mx, row_xor<8>(mx));
            const float m_new = fmaxf(m[e], mx);
            float alpha = 1.f;
            if (m_new != m[e]) alpha = expf(m[e] - m_new);
            const float p = valid ? expf(sv - m_new) : 0.f;
            float sum = p;
            sum += row_xor<1>(sum), sum += row_xor<2>(sum), sum += row_xor<4>(sum), sum += row_xor<8>(sum);
            l[e] = l[e] * alpha + sum;
            m[e] = m_new;
            const uint32_t hb = __float_as_uint(p);
            const uint16_t hi = (uint16_t)((hb + 0x7fffu + ((hb >> 16) & 1u)) >> 16);  // p >= 0, finite: RNE
            const uint32_t lb = __float_as_uint(p - __uint_as_float((uint32_t)hi << 16));
            ph[r * kLd + col] = hi;
            pl[r * kLd + col] = (uint16_t)((lb + 0x7fffu + ((lb >> 16) & 1u)) >> 16);
            if (col == 0) s_alpha[r] = alpha;
        }
        lds_barrier();  // P and the rescale factors complete
        float alpha[8];
        bool moved = false;
#pragma unroll
        for (int v = 0; v < 8; ++v) alpha[v] = s_alpha[2 * v + half], moved |= alpha[v] != 1.f;
        if (__builtin_amdgcn_ballot_w32(moved) != 0u) {
#pragma unroll
            for (int v = 0; v < 8; ++v)
#pragma unroll
                for (int j = 0; j < kDW / 16; ++j) o[j][v] *= alpha[v];
        }
        const wmma_bf16x16 a_hi = kDeferK ? wmma_load_rows(ph, kLd) : wmma_load_rows_a16(ph, kLd);
        const wmma_bf16x16 a_lo = kDeferK ? wmma_load_rows(pl, kLd) : wmma_load_rows_a16(pl, kLd);
#pragma unroll
        for (int j = 0; j < kDW / 16; j += 2) {
            const wmma_bf16x16 b0 = kDeferK ? wmma_load_rows(vtw + (j + 0) * 16 * kLd, kLd)
                                            : wmma_load_rows_a16(vtw + (j + 0) * 16 * kLd, kLd);
            const wmma_bf16x16 b1 = kDeferK ? wmma_load_rows(vtw + (j + 1) * 16 * kLd, kLd)
                                            : wmma_load_rows_a16(vtw + (j + 1) * 16 * kLd, kLd);
            o[j + 0] = wmma_bf16(a_hi, b0, o[j + 0]);
            o[j + 1] = wmma_bf16(a_hi, b1, o[j + 1]);
            o[j + 0] = wmma_bf16(a_lo, b0, o[j + 0]);
            o[j + 1] = wmma_bf16(a_lo, b1, o[j + 1]);
        }
        if constexpr (kDeferK) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");  // V reads done before this wave's next V writes
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
        } else {
            lds_barrier();  // all waves done reading ps/s_alpha before next tile writes sp_xfer in the union
        }
    }
    // The block's partial for rows < G: m, l from the wave owning the row, O from each wave's dims.
    if constexpr (SingleSplit) {
        (void)ws;
        lds_barrier();  // all waves done reading the last tile's s_alpha
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int r = 2 * v + half;
            if (r < G && v / kEPW == w && col == 0) {
                s_alpha[r] = l[v % kEPW];
            }
        }
        lds_barrier();
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int r = 2 * v + half;
            if (r >= G) continue;
            const float L = s_alpha[r];
#pragma unroll
            for (int j = 0; j < kDW / 16; ++j) {
                const int d = d_w + j * 16 + col;
                const float g = bf16_bits_to_f32(gate[t * q_ts + (kh * G + r) * q_hs + d]);
                const float val = (o[j][v] / L) * (1.0f / (1.0f + expf(-g)));
                const uint16_t bf = f32_to_bf16_bits(val);
                if (out_t_pad > 0) {
                    const int col_all = (int)(kh * G + r) * kD + d;
                    out[((int64_t)(col_all >> 4) * out_t_pad + t) * 16 + (col_all & 15)] = bf16_to_f16_rtz(bf);
                } else {
                    out[t * Hq * kD + (kh * G + r) * kD + d] = bf;
                }
            }
        }
    } else {
        (void)gate;
        (void)out;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int r = 2 * v + half;
            if (r >= G) continue;
            float *out_ptr = ws + ((t * Hq + kh * G + r) * splits + sp_i) * (kD + 2);
            if (v / kEPW == w && col == 0) out_ptr[0] = m[v % kEPW], out_ptr[1] = l[v % kEPW];
#pragma unroll
            for (int j = 0; j < kDW / 16; ++j) out_ptr[2 + d_w + j * 16 + col] = o[j][v];
        }
    }
}

template <bool GATHER, bool Defer, bool SingleSplit, typename R>
__global__ void __launch_bounds__(kWWaves * 32) __attribute__((amdgpu_waves_per_eu(4, 6)))
    attention_partial_wmma_kernel(const uint16_t *q, int64_t q_ts, int64_t q_hs, R kv, int64_t Hq, int64_t Hk,
                                  int64_t pos0, int64_t kps, float scale, float *ws, int64_t splits,
                                  const int32_t *sel, const int32_t *nsel, int64_t sel_ld, uint32_t *err,
                                  const uint16_t *gate = nullptr, uint16_t *out = nullptr, int64_t out_t_pad = 0) {
    attention_partial_wmma_body<GATHER, Defer, SingleSplit, R>(q, q_ts, q_hs, kv, Hq, Hk, pos0, kps, scale, ws,
                                                               splits, sel, nsel, sel_ld, err, gate, out,
                                                               blockIdx.x, blockIdx.y, blockIdx.z, out_t_pad);
}

// Keys per split. Measured on gfx1151: 80 blocks - 2 per
// CU of its 40 - is best; fewer, longer contiguous key ranges beat more splits (0.8B at 32K context: 92%
// of read peak at 80 blocks, 65% at 160, 52% at 320, 78% at 40); at least 2 tiles per split.
// HIP's multiprocessor count is in WGPs on this device (20 = 40 CUs / 2), hence 4 per reported unit.
int64_t keys_per_split(const AttentionShape &s, int64_t n) {
    if (s.T <= 16) {
        int64_t kps = 8 * kTile;  // 128 keys (8 tiles): constant across all dense (< 2048) and QSA (<= 2051) depths
        while (n > kps * 32 && (n + kps * 2 - 1) / (kps * 2) <= kMaxSplits) kps *= 2;
        if ((n + kps - 1) / kps > kMaxSplits) kps = ((n + kMaxSplits - 1) / kMaxSplits + kTile - 1) / kTile * kTile;
        return kps;
    }
    const int64_t want_blocks = 4 * (int64_t)device_mps();
    int64_t splits = want_blocks / (s.Hk * s.T);
    if (splits < 1) splits = 1;
    int64_t kps = (n + splits - 1) / splits;
    kps = (kps + kTile - 1) / kTile * kTile;
    if (kps < 2 * kTile) kps = 2 * kTile;
    if ((n + kps - 1) / kps > kMaxSplits) kps = ((n + kMaxSplits - 1) / kMaxSplits + kTile - 1) / kTile * kTile;
    return kps;
}

void check_shape(const AttentionShape &s) {
    FAF_CHECK(s.T >= 1 && s.T <= 65535, "attention: T = ", s.T, ", expected 1..65535");
    FAF_CHECK(s.pos0 >= 0 && s.pos0 + s.T <= kMaxPos, "attention: positions [", s.pos0, ", ", s.pos0 + s.T,
                ") outside [0, ", kMaxPos, ")");
    FAF_CHECK(s.D == kD, "attention: head dim D = ", s.D, ", this kernel is built for ", kD);
    FAF_CHECK(s.Hk >= 1 && s.Hq >= s.Hk && s.Hq % s.Hk == 0 && s.Hq / s.Hk <= kMaxGroup, "attention: Hq = ", s.Hq,
                ", Hk = ", s.Hk, " - need Hq a multiple of Hk with Hq/Hk <= ", kMaxGroup);
    FAF_CHECK(s.q_hs >= s.D && s.q_ts >= (s.Hq - 1) * s.q_hs + s.D, "attention: q strides (token ", s.q_ts,
                ", head ", s.q_hs, ") overlap for ", s.Hq, " heads of ", s.D);
}

}  // namespace

struct NormRopeBatchArg {
    NormRopeBatchRun r[kMaxAttnBatch];
    uint8_t row_run[kMaxAttnBatchRows];
    uint8_t row_t[kMaxAttnBatchRows];
};

__global__ void __launch_bounds__(kNormThreads)
    qk_norm_rope_batch_kernel(NormRopeBatchArg a, NormRopeBatchShape s, int64_t max_d, int64_t half) {
    extern __shared__ float row[];
    const int64_t g_t = (int64_t)blockIdx.y;
    const NormRopeBatchRun &rn = a.r[a.row_run[g_t]];
    const int64_t t = (int64_t)a.row_t[g_t];
    const int64_t bh = (int64_t)blockIdx.x;
    const uint16_t *proj_t = static_cast<const uint16_t *>(rn.proj) + t * s.astride;
    uint16_t *proj_to = static_cast<uint16_t *>(rn.proj) + t * s.astride;
    if (bh < s.hq) {
        uint16_t *qp = proj_to + bh * 2 * s.hd;
        norm_rope_head<uint16_t>(qp, qp, s.hd, s.q_norm, s.eps, half, (int64_t)rn.rope0 + t, nullptr, s.inv_freq,
                                 s.cos_sin_scale, row, row + max_d);
    } else if (bh < s.hq + s.hkv) {
        const int64_t h = bh - s.hq;
        const uint16_t *kp = proj_t + s.hq * 2 * s.hd + h * s.hd;
        uint16_t *ko = static_cast<uint16_t *>(rn.k_out) + t * rn.kv_ts + h * s.hd;
        norm_rope_head<uint16_t>(kp, ko, s.hd, s.k_norm, s.eps, half, (int64_t)rn.rope0 + t, nullptr, s.inv_freq,
                                 s.cos_sin_scale, row, row + max_d);
    } else if (bh < s.hq + 2 * s.hkv) {
        const int64_t h = bh - s.hq - s.hkv;
        const uint16_t *vp = proj_t + s.hq * 2 * s.hd + s.hkv * s.hd + h * s.hd;
        uint16_t *vo = static_cast<uint16_t *>(rn.v_out) + t * rn.kv_ts + h * s.hd;
        for (int64_t j = threadIdx.x; j < s.hd; j += blockDim.x) vo[j] = vp[j];
    } else if (bh < s.hq + 2 * s.hkv + s.idx_h) {
        if (!rn.qsa_layer) return;
        const int64_t h = bh - s.hq - 2 * s.hkv;
        uint16_t *iq = proj_to + s.idx_col + h * s.idx_d;
        norm_rope_head<uint16_t>(iq, iq, s.idx_d, s.idx_q_norm, s.eps, half, (int64_t)rn.rope0 + t, nullptr,
                                 s.inv_freq, s.cos_sin_scale, row, row + max_d);
    } else {
        if (rn.verify_idx_k == nullptr) return;
        const uint16_t *ik = proj_t + s.idx_col + s.idx_h * s.idx_d;
        uint16_t *iko = static_cast<uint16_t *>(rn.verify_idx_k) + t * s.idx_d;
        for (int64_t j = threadIdx.x; j < s.idx_d; j += blockDim.x) iko[j] = ik[j];
    }
}

void qk_norm_rope_jobs(const NormRopeJob *jobs, int n, int64_t T, float eps, int64_t rot_dim, int64_t pos0,
                       const float *inv_freq, Act act, hipStream_t stream, float cos_sin_scale, const MropePos &pos3) {
    const char *fn = "qk_norm_rope_jobs";
    FAF_CHECK(jobs != nullptr && n >= 1 && n <= kMaxNormRopeJobs, fn, ": ", n, " jobs (", (const void *)jobs,
                "), expected 1..", kMaxNormRopeJobs);
    FAF_CHECK(inv_freq != nullptr, fn, ": null inv_freq");
    FAF_CHECK(T >= 1 && pos0 >= 0 && pos0 + T <= kMaxPos, fn, ": T = ", T, ", positions [", pos0, ", ", pos0 + T,
                ") outside [0, ", kMaxPos, ")");
    FAF_CHECK(std::isfinite(eps) && eps > 0, fn, ": eps = ", eps);
    FAF_CHECK(std::isfinite(cos_sin_scale) && cos_sin_scale >= 1.0f && cos_sin_scale <= 2.0f, fn,
                ": cos_sin_scale = ", cos_sin_scale, ", expected finite, 1..2 (YaRN's attention factor)");
    FAF_CHECK(act == Act::F32 || act == Act::BF16, fn, ": unsupported activation dtype ", (int)act);
    if (pos3.pos3 != nullptr)
        FAF_CHECK(pos3.rows >= T && pos3.base == pos0 && reinterpret_cast<uintptr_t>(pos3.pos3) % 8 == 0, fn,
                    ": mRoPE positions cover rows [", pos3.base, ", ", pos3.base + pos3.rows, "), expected to start at ",
                    pos0, " and cover ", T, " (aligned to ", 8, " B)");
    const int64_t es = act == Act::F32 ? 4 : 2;
    NormRopeJobsArg a{};
    a.n = n;
    int64_t blocks = 0;
    // A side of a job: T rows of `width` bytes, `ts` bytes apart, from `b`.
    struct Side {
        uintptr_t b;
        int64_t ts, width;
    };
    std::vector<Side> ins, outs;
    for (int k = 0; k < n; ++k) {
        const NormRopeJob &j = jobs[k];
        FAF_CHECK(j.in != nullptr && j.out != nullptr, fn, ": job ", k, ": null pointer (in=", j.in, ", out=", j.out, ")");
        FAF_CHECK(j.heads >= 1 && j.D >= 2 && j.D <= 4096, fn, ": job ", k, ": heads = ", j.heads, ", D = ", j.D,
                    " (expected heads >= 1, D 2..4096)");
        FAF_CHECK(j.w == nullptr || (rot_dim >= 2 && rot_dim % 2 == 0 && rot_dim <= j.D), fn, ": job ", k,
                    ": rot_dim = ", rot_dim, ", expected even, 2..D = ", j.D);
        for (auto [ts, hs, what] : {std::tuple{j.in_ts, j.in_hs, "in"}, std::tuple{j.out_ts, j.out_hs, "out"}})
            FAF_CHECK((j.heads == 1 || hs >= j.D) && hs >= 0 && ts >= (j.heads - 1) * hs + j.D, fn, ": job ", k, " ",
                        what, " strides (token ", ts, ", head ", hs, ") overlap for ", j.heads, " heads of ", j.D);
        ins.push_back({reinterpret_cast<uintptr_t>(j.in), j.in_ts * es, ((j.heads - 1) * j.in_hs + j.D) * es});
        outs.push_back({reinterpret_cast<uintptr_t>(j.out), j.out_ts * es, ((j.heads - 1) * j.out_hs + j.D) * es});
        a.j[k] = j;
        a.max_d = std::max(a.max_d, j.D);
        blocks += T * j.heads;
    }
    // Disjoint if the bounding ranges are; else (jobs interleaved in the same token rows) if the token strides are
    // equal and the column ranges, taken modulo the stride, don't meet. Anything else is refused as unprovable.
    auto disjoint = [&](const Side &x, const Side &y) {
        const uintptr_t xe = x.b + (uintptr_t)((T - 1) * x.ts + x.width), ye = y.b + (uintptr_t)((T - 1) * y.ts + y.width);
        if (xe <= y.b || ye <= x.b) return true;
        if (x.ts != y.ts || x.ts <= 0) return false;
        const int64_t d = (int64_t)(x.b - y.b), c = ((d % x.ts) + x.ts) % x.ts;  // x's columns start at c in y's rows
        return c >= y.width && c + x.width <= x.ts;
    };
    for (int k = 0; k < n; ++k)
        for (int m = 0; m < n; ++m) {
            if (jobs[k].out_block_table || jobs[m].out_block_table) {
                FAF_CHECK(k == m || jobs[k].out != jobs[m].out, fn, ": paged jobs ", k, " and ", m,
                            " share the same base pointer");
                continue;
            }
            const bool self_in_place = k == m && jobs[k].in == jobs[k].out && jobs[k].in_ts == jobs[k].out_ts &&
                                       jobs[k].in_hs == jobs[k].out_hs;
            FAF_CHECK(self_in_place || disjoint(outs[k], ins[m]), fn, ": job ", k, "'s out overlaps job ", m, "'s in");
            FAF_CHECK(k == m || disjoint(outs[k], outs[m]), fn, ": jobs ", k, " and ", m, " write overlapping outputs");
        }
    FAF_CHECK(blocks <= 0x7fffffff, fn, ": ", blocks, " blocks");
    a.pos3 = pos3.pos3;  // validated above; the rows start at pos0, as the kernel indexes them
    const size_t lds = (size_t)(a.max_d + kNormThreads) * 4;
    if (act == Act::F32)
        qk_norm_rope_jobs_kernel<float><<<(unsigned)blocks, kNormThreads, lds, stream>>>(a, T, eps, rot_dim / 2, pos0,
                                                                                          inv_freq, cos_sin_scale);
    else
        qk_norm_rope_jobs_kernel<uint16_t><<<(unsigned)blocks, kNormThreads, lds, stream>>>(a, T, eps, rot_dim / 2,
                                                                                             pos0, inv_freq, cos_sin_scale);
    FAF_HIP_CHECK_LAUNCH(fn, " ", act_name(act), " T=", T, " jobs=", n);
}

void qk_norm_rope_batch(const NormRopeBatchRun *runs, int n_runs, const NormRopeBatchShape &s, Act act,
                        hipStream_t stream) {
    const char *fn = "qk_norm_rope_batch";
    FAF_CHECK(runs && n_runs >= 1 && n_runs <= kMaxAttnBatch && act == Act::BF16 && s.q_norm && s.k_norm && s.inv_freq,
              fn, ": invalid batch args");
    NormRopeBatchArg arg{};
    int64_t total_t = 0;
    bool any_qsa = false, any_ver = false;
    for (int i = 0; i < n_runs; ++i) {
        const NormRopeBatchRun &rn = runs[i];
        FAF_CHECK(rn.proj && rn.k_out && rn.v_out && rn.T >= 1 && total_t + rn.T <= kMaxAttnBatchRows, fn,
                  ": invalid run ", i);
        arg.r[i] = rn;
        any_qsa |= (rn.qsa_layer != 0);
        any_ver |= (rn.verify_idx_k != nullptr);
        for (int32_t t = 0; t < rn.T; ++t) {
            arg.row_run[total_t] = (uint8_t)i;
            arg.row_t[total_t] = (uint8_t)t;
            ++total_t;
        }
    }
    const int64_t max_d = std::max(s.hd, any_qsa ? s.idx_d : int64_t(0));
    const int64_t heads_per_tok = s.hq + 2 * s.hkv + (any_qsa || any_ver ? s.idx_h : 0) + (any_ver ? 1 : 0);
    const size_t lds = (size_t)(max_d + kNormThreads) * 4;
    qk_norm_rope_batch_kernel<<<dim3((unsigned)heads_per_tok, (unsigned)total_t), kNormThreads, lds, stream>>>(
        arg, s, max_d, s.rot_dim / 2);
    FAF_HIP_CHECK_LAUNCH(fn, " bf16 n_runs=", n_runs, " T=", total_t);
}

void qk_norm_rope_batch_paged(const NormRopeBatchRun *runs, const int32_t *const *host_tables, int n_runs,
                              int64_t page_stride, const NormRopeBatchShape &s, Act act, hipStream_t stream) {
    const char *fn = "qk_norm_rope_batch_paged";
    FAF_CHECK(runs && host_tables && n_runs >= 1 && page_stride > 0 && page_stride % 2 == 0, fn,
              ": invalid batch args");
    int64_t total_t = 0;
    for (int i = 0; i < n_runs; ++i) {  // all of them before the first launch
        const NormRopeBatchRun &rn = runs[i];
        FAF_CHECK(rn.proj && rn.k_out && rn.v_out && host_tables[i] && rn.T >= 1 && rn.pos0 >= 0 &&
                      (int64_t)rn.pos0 + rn.T <= kMaxPos && total_t + rn.T <= kMaxAttnBatchRows,
                  fn, ": invalid run ", i, ": T = ", rn.T, ", pos0 = ", rn.pos0, ", ", total_t, " rows before it");
        total_t += rn.T;
    }
    NormRopeBatchRun part[kMaxAttnBatch];
    int n = 0;
    for (int i = 0; i < n_runs; ++i)
        for (int32_t t = 0; t < runs[i].T;) {
            const int32_t p = runs[i].pos0 + t, row = p % 256;
            const int64_t page = (int64_t)host_tables[i][p / 256] * page_stride;
            const int64_t out = page / 2 + (int64_t)row * runs[i].kv_ts;
            NormRopeBatchRun &r = part[n++] = runs[i];
            r.proj = static_cast<uint16_t *>(r.proj) + t * s.astride;
            r.k_out = static_cast<uint16_t *>(r.k_out) + out;
            r.v_out = static_cast<uint16_t *>(r.v_out) + out;
            if (r.verify_idx_k) r.verify_idx_k = static_cast<uint16_t *>(r.verify_idx_k) + t * s.idx_d;
            r.T = std::min(runs[i].T - t, 256 - row);
            r.pos0 += t;
            r.rope0 += t;
            t += r.T;
            if (n == kMaxAttnBatch) qk_norm_rope_batch(part, std::exchange(n, 0), s, act, stream);
        }
    if (n) qk_norm_rope_batch(part, n, s, act, stream);
}

size_t attention_workspace_bytes(const AttentionShape &s) {
    check_shape(s);
    const int64_t kps = keys_per_split(s, s.pos0 + s.T), splits = (s.pos0 + s.T + kps - 1) / kps;
    return (size_t)(s.T * s.Hq * splits * (kD + 2)) * 4;
}

namespace {

// The K/V a call reads: the BF16 / FP32 cache (k, v: [capacity, Hk, D]) or the 8-bit one (q8).
struct KvArg {
    const void *k = nullptr, *v = nullptr;
    const Kv8View *q8 = nullptr;
    const int32_t *block_table = nullptr;
    int64_t page_stride = 0;
    const Bf16zView *bf16z = nullptr;
};

// Pointers, alignment and - for the 8-bit view - that it holds every row [0, pos0 + T): storage below g0, the tail
// from g0 on (at most kKv8Group rows).
void check_kv(const char *fn, const KvArg &kv, int64_t capacity, const AttentionShape &s) {
    if (kv.bf16z != nullptr) {
        const auto a16 = [](const void *p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; };
        FAF_CHECK(kv.bf16z->k_base && kv.bf16z->v_base, fn, ": null bf16z base pointers");
        FAF_CHECK(a16(kv.bf16z->k_base) && a16(kv.bf16z->v_base) && (kv.bf16z->page_stride % 16) == 0,
                    fn, ": bf16z base pointers and page_stride must be 16-byte aligned");
        FAF_CHECK(kv.bf16z->W >= 32 && kv.bf16z->W <= 1024 && (kv.bf16z->W % 32) == 0 && kv.bf16z->W == s.Hk * kD &&
                      kv.bf16z->page_stride >= (int64_t)bf16z_plane_bytes(kv.bf16z->W),
                  fn, ": bad bf16z geometry W=", kv.bf16z->W, " page_stride=", kv.bf16z->page_stride);
        if (!kv.bf16z->block_table) {
            FAF_CHECK(s.pos0 + s.T <= kBf16zPageRows, fn, ": unpaged bf16z pos0 + T = ", s.pos0 + s.T,
                      " > ", kBf16zPageRows);
        }
        return;
    }
    if (kv.q8 == nullptr) {
        FAF_CHECK(kv.k != nullptr && kv.v != nullptr, fn, ": null K/V cache (k=", kv.k, ", v=", kv.v, ")");
        FAF_CHECK(reinterpret_cast<uintptr_t>(kv.k) % 16 == 0 && reinterpret_cast<uintptr_t>(kv.v) % 16 == 0, fn,
                    ": K/V caches (", kv.k, ", ", kv.v, ") must be 16-byte aligned for vector loads");
        if (kv.block_table) {
            FAF_CHECK(capacity == 256 && kv.page_stride > 0 && kv.page_stride <= (int64_t)UINT32_MAX, fn,
                        ": paged KV requires page size 256 and page_stride in 1..2^32 - 1, got ", capacity, " and ",
                        kv.page_stride);
        } else {
            FAF_CHECK(capacity >= s.pos0 + s.T, fn, ": KV cache capacity ", capacity, " < pos0 + T = ", s.pos0 + s.T);
        }
        return;
    }
    const Kv8View &x = *kv.q8;
    const bool need_tail = s.pos0 % kKv8Group != 0;
    FAF_CHECK(x.store != nullptr && x.k_new != nullptr && x.v_new != nullptr && (x.tail_in != nullptr || !need_tail),
                fn, ": 8-bit K/V view with a null pointer (store=", (const void *)x.store, ", tail_in=", x.tail_in,
                ", k_new=", x.k_new, ", v_new=", x.v_new, ")");
    const auto a16 = [](const void *p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; };
    FAF_CHECK(a16(x.store) && a16(x.tail_in) && a16(x.k_new) && a16(x.v_new), fn,
                ": 8-bit K/V store / tail / new rows must be 16-byte aligned (", (const void *)x.store, ", ", x.tail_in,
                ", ", x.k_new, ", ", x.v_new, ")");
    FAF_CHECK(x.W == s.Hk * s.D, fn, ": 8-bit K/V view has rows of ", x.W, " values, the shape Hk * D = ", s.Hk * s.D);
    if (x.block_table) {
        FAF_CHECK(x.capacity == 256 && x.page_stride > 0, fn, ": paged 8-bit K/V requires capacity 256 and page_stride > 0");
    } else {
        FAF_CHECK(x.capacity % kKv8Group == 0 && x.capacity >= s.pos0 + s.T, fn, ": 8-bit K/V capacity ", x.capacity,
                    ", expected a multiple of ", kKv8Group, " >= pos0 + T = ", s.pos0 + s.T);
    }
    FAF_CHECK(x.pos0 == s.pos0, fn, ": 8-bit K/V view is for a call at ", x.pos0, ", the shape's pos0 is ", s.pos0);
    FAF_CHECK(x.capacity * x.W <= (int64_t)UINT32_MAX, fn, ": 8-bit K/V capacity ", x.capacity, " rows of ", x.W,
                " values - over 2^32 codes, past the readers' 32-bit offsets (kv8_math::Kv8Reader)");
    FAF_CHECK(x.new_ts >= x.W && x.new_ts % 8 == 0, fn, ": 8-bit K/V new-row stride ", x.new_ts,
                ", expected >= W = ", x.W, " and a multiple of 8 (16-byte rows)");
    if (x.staged_k || x.staged_v || x.staged_rows) {
        const int64_t need = kv8_math::exact_from(s.pos0 + s.T - 1);
        FAF_CHECK(x.staged_k != nullptr && x.staged_v != nullptr, fn, ": 8-bit K/V view staged with a null pointer "
                    "(staged_k=", x.staged_k, ", staged_v=", x.staged_v, ")");
        FAF_CHECK(a16(x.staged_k) && a16(x.staged_v), fn, ": staged K/V (", x.staged_k, ", ", x.staged_v,
                    ") must be 16-byte aligned");
        FAF_CHECK(x.staged_rows >= need && (x.block_table || x.staged_rows <= x.capacity), fn,
                    ": 8-bit K/V view stages ", x.staged_rows, " rows, the call's last query needs ", need,
                    " (capacity ", x.capacity, ")");
        // The WMMA kernel's staged loads take 32-bit byte offsets (StagedReader::ks_at); FP32 is the widest dtype.
        FAF_CHECK(x.staged_rows * x.W * 4 <= (int64_t)UINT32_MAX, fn, ": 8-bit K/V view stages ", x.staged_rows,
                    " rows of ", x.W, " values - over 4 GiB a copy, past the kernels' 32-bit offsets");
    }
}

// Calls f(reader) with the reader type for kv and the element type T. Staged: the WMMA kernel's staged view (F16 K,
// kv8_math::StagedReader); the vector kernels refuse one (refuse_staged), so they never instantiate it.
template <typename T, bool Staged, typename F>
void with_reader(const KvArg &kv, int64_t W, F &&f) {
    if constexpr (sizeof(T) == 2) {
        if (kv.bf16z) return f(Bf16zReader(*kv.bf16z));
    }
    if constexpr (Staged) {
        if (kv.q8 && kv.q8->staged_k) return f(kv8_math::StagedReader<T>(*kv.q8));
    }
    if (kv.q8) f(kv8_math::Kv8Reader<T>(*kv.q8));
    else f(kv8_math::PlainReader<T>{static_cast<const T *>(kv.k), static_cast<const T *>(kv.v), W, kv.block_table,
                                   kv.page_stride});
}

// The staged copy holds K in F16 for the WMMA kernel's F16 scores (kv8_dequant k_f16); the vector kernels read BF16.
void refuse_staged(const char *fn, const KvArg &kv) {
    FAF_CHECK(!(kv.q8 && (kv.q8->staged_k || kv.q8->staged_v || kv.q8->staged_rows)), fn,
                ": an 8-bit K/V view with a staged copy (staged_rows ", kv.q8 ? kv.q8->staged_rows : 0,
                ") - staging is the WMMA attention's (F16 K); the vector kernel reads the 8-bit rows itself");
}

int wave_size(const char *fn) {
    const int warp = device_warp_size(32);
    FAF_CHECK(warp == 32, fn, ": built for wave32 (2 halves of D per key), device wave size ", warp);
    return warp;
}

int64_t gathered_max_keys(const AttentionShape &s, int64_t sel_ld) {
    const int64_t budget = sel_ld * kQsaTokens + (kQsaTokens - 1);  // selected blocks + a tail
    return s.pos0 + s.T < budget ? s.pos0 + s.T : budget;
}

template <bool GATHER>
void attention_dispatch(const void *q, const void *gate, const KvArg &kv, int64_t capacity, const AttentionShape &s,
                        const int32_t *sel, const int32_t *nsel, int64_t sel_ld, float scale, void *out,
                        float *workspace, size_t workspace_bytes, uint32_t *err, Act act, hipStream_t stream) {
    const char *fn = GATHER ? "attention_gathered" : "attention";
    if constexpr (GATHER) {
        FAF_CHECK(q != nullptr && gate != nullptr && out != nullptr && workspace != nullptr && sel != nullptr &&
                        nsel != nullptr && err != nullptr,
                    fn, ": null pointer (q=", q, ", gate=", gate, ", out=", out, ", ws=", (const void *)workspace,
                    ", sel=", (const void *)sel, ", nsel=", (const void *)nsel, ", err=", (const void *)err, ")");
    } else {
        FAF_CHECK(q != nullptr && gate != nullptr && out != nullptr && workspace != nullptr, fn, ": null pointer (q=",
                    q, ", gate=", gate, ", out=", out, ", ws=", (const void *)workspace, ")");
    }
    check_shape(s);
    check_kv(fn, kv, capacity, s);
    refuse_staged(fn, kv);
    FAF_CHECK(std::isfinite(scale) && scale > 0, fn, ": scale = ", scale);
    FAF_CHECK(act == Act::F32 || act == Act::BF16, fn, ": unsupported activation dtype ", (int)act);
    const size_t need = GATHER ? attention_gathered_workspace_bytes(s, sel_ld) : attention_workspace_bytes(s);
    FAF_CHECK(workspace_bytes >= need, fn, ": workspace ", workspace_bytes, " bytes, need ", need);
    const int warp = wave_size(fn);
    const int64_t n = GATHER ? gathered_max_keys(s, sel_ld) : (s.pos0 + s.T);
    const int64_t kps = keys_per_split(s, n), splits = (n + kps - 1) / kps;
    dim3 grid((unsigned)splits, (unsigned)s.Hk, (unsigned)s.T), block((unsigned)(warp * (s.Hq / s.Hk)));
    dim3 cgrid((unsigned)s.Hq, (unsigned)s.T), cblock(kD);
    const size_t q_lds = (size_t)(s.Hq / s.Hk) * kD * 4;
    if (act == Act::F32) {
        with_reader<float, false>(kv, s.Hk * kD, [&](auto rd) {
            attention_partial_kernel<float, GATHER><<<grid, block, q_lds, stream>>>(
                static_cast<const float *>(q), s.q_ts, s.q_hs, rd, s.Hq, s.Hk, s.pos0, kps, scale, workspace, splits,
                sel, nsel, sel_ld, err);
        });
        attention_combine_kernel<float><<<cgrid, cblock, 0, stream>>>(workspace, splits, static_cast<const float *>(gate),
                                                                      s.q_ts, s.q_hs, s.Hq, static_cast<float *>(out));
    } else {
        with_reader<uint16_t, false>(kv, s.Hk * kD, [&](auto rd) {
            attention_partial_kernel<uint16_t, GATHER><<<grid, block, q_lds, stream>>>(
                static_cast<const uint16_t *>(q), s.q_ts, s.q_hs, rd, s.Hq, s.Hk, s.pos0, kps, scale, workspace,
                splits, sel, nsel, sel_ld, err);
        });
        attention_combine_kernel<uint16_t><<<cgrid, cblock, 0, stream>>>(workspace, splits,
                                                                         static_cast<const uint16_t *>(gate), s.q_ts,
                                                                         s.q_hs, s.Hq, static_cast<uint16_t *>(out));
    }
    FAF_HIP_CHECK_LAUNCH(fn, " ", act_name(act), kv.q8 ? " kv8" : "", " T=", s.T, " pos0=", s.pos0, " Hq=", s.Hq,
                           " Hk=", s.Hk, " splits=", splits);
}

}  // namespace

void attention(const void *q, const void *gate, const void *k_cache, const void *v_cache, int64_t capacity,
               const AttentionShape &s, float scale, void *out, float *workspace, size_t workspace_bytes, Act act,
               hipStream_t stream, const int32_t *block_table, int64_t page_stride) {
    attention_dispatch<false>(q, gate, KvArg{k_cache, v_cache, nullptr, block_table, page_stride}, capacity, s, nullptr,
                              nullptr, 0, scale, out, workspace, workspace_bytes, nullptr, act, stream);
}

void attention(const void *q, const void *gate, const Kv8View &kv, const AttentionShape &s, float scale, void *out,
               float *workspace, size_t workspace_bytes, Act act, hipStream_t stream) {
    attention_dispatch<false>(q, gate, KvArg{nullptr, nullptr, &kv}, kv.capacity, s, nullptr, nullptr, 0, scale, out,
                              workspace, workspace_bytes, nullptr, act, stream);
}

void attention(const void *q, const void *gate, const Bf16zView &kv, const AttentionShape &s, float scale, void *out,
               float *workspace, size_t workspace_bytes, Act act, hipStream_t stream) {
    FAF_CHECK(act == Act::BF16, "attention(bf16z): requires BF16 activations");
    KvArg arg{nullptr, nullptr, nullptr, kv.block_table, kv.page_stride, &kv};
    attention_dispatch<false>(q, gate, arg, kBf16zPageRows, s, nullptr, nullptr, 0, scale, out, workspace,
                              workspace_bytes, nullptr, act, stream);
}

size_t attention_gathered_workspace_bytes(const AttentionShape &s, int64_t sel_ld) {
    check_shape(s);
    FAF_CHECK(sel_ld >= 1 && sel_ld <= 65536, "attention_gathered_workspace_bytes: sel_ld = ", sel_ld,
                ", expected 1..65536");
    const int64_t n = gathered_max_keys(s, sel_ld), kps = keys_per_split(s, n), splits = (n + kps - 1) / kps;
    return (size_t)(s.T * s.Hq * splits * (kD + 2)) * 4;
}

void attention_gathered(const void *q, const void *gate, const void *k_cache, const void *v_cache, int64_t capacity,
                        const AttentionShape &s, const int32_t *sel, const int32_t *nsel, int64_t sel_ld, float scale,
                        void *out, float *workspace, size_t workspace_bytes, uint32_t *err, Act act,
                        hipStream_t stream, const int32_t *block_table, int64_t page_stride) {
    attention_dispatch<true>(q, gate, KvArg{k_cache, v_cache, nullptr, block_table, page_stride}, capacity, s, sel,
                             nsel, sel_ld, scale, out, workspace, workspace_bytes, err, act, stream);
}

void attention_gathered(const void *q, const void *gate, const Kv8View &kv, const AttentionShape &s,
                        const int32_t *sel, const int32_t *nsel, int64_t sel_ld, float scale, void *out,
                        float *workspace, size_t workspace_bytes, uint32_t *err, Act act, hipStream_t stream) {
    attention_dispatch<true>(q, gate, KvArg{nullptr, nullptr, &kv}, kv.capacity, s, sel, nsel, sel_ld, scale, out,
                             workspace, workspace_bytes, err, act, stream);
}

void attention_gathered(const void *q, const void *gate, const Bf16zView &kv, const AttentionShape &s,
                        const int32_t *sel, const int32_t *nsel, int64_t sel_ld, float scale, void *out,
                        float *workspace, size_t workspace_bytes, uint32_t *err, Act act, hipStream_t stream) {
    FAF_CHECK(act == Act::BF16, "attention_gathered(bf16z): requires BF16 activations");
    KvArg arg{nullptr, nullptr, nullptr, kv.block_table, kv.page_stride, &kv};
    attention_dispatch<true>(q, gate, arg, kBf16zPageRows, s, sel, nsel, sel_ld, scale, out, workspace,
                             workspace_bytes, err, act, stream);
}

void report_attention_error(const uint32_t e[3], const char *what) {
    FAF_CHECK(e[0] == 0, what, ": QSA selection out of range for token ", e[1], " (value ", (int32_t)e[2],
                " - a block id outside the query's complete blocks, or a count above them); outputs are wrong");
}


namespace {
// Exact BF16x2 2-token cooperative Attention for G = Hq/Hk == 8 (Qwen 4 prefill, staged KV8 or plain BF16).
// Packs token t0 (heads 0..7) into WMMA rows 0..7 and token t1 (heads 0..7) into rows 8..15, eliminating the 50%
// zero-padded rows of 1-token G=8 WMMA. Uses kTLd=24 (ds_load_b128) + sp_xfer/ps union (16,016 B <= 16,384 B, 4 WG/WGP)
// and paired o[0]/o[1] interleaving (0-ULP vs Exact 1-token). GATHER=false handles dense (<=2K) with zero merge overhead.
template <bool GATHER, typename R>
__global__ void __launch_bounds__(kWWaves * 32) __attribute__((amdgpu_waves_per_eu(4, 6)))
attention_wmma_2tok_g8_kernel(const uint16_t *__restrict__ q, const uint16_t *__restrict__ gate,
                              int64_t q_ts, int64_t q_hs, R kv,
                              int64_t Hq, int64_t Hk, int64_t T, int64_t pos0, float scale,
                              const int32_t *__restrict__ sel, const int32_t *__restrict__ nsel,
                              int64_t sel_ld, uint32_t *__restrict__ err, uint16_t *__restrict__ out,
                              int64_t out_t_pad = 0) {
    union Scratch {
        float sp_xfer[kWWaves][kWWaves - 1][kEPW][32];
        struct {
            __attribute__((aligned(16))) uint16_t ps[2][16 * kTLd];
            float s_alpha[16];
        } p;
    };
    __shared__ __attribute__((aligned(16))) Scratch scratch;
    __shared__ __attribute__((aligned(16))) uint16_t vt[kWWaves][kDW * kTLd];
    __shared__ int32_t kpos[GATHER ? kKeyChunk : 1];
    __shared__ uint8_t kmask[GATHER ? kKeyChunk : 1];  // bit 0 = t0, bit 1 = t1
    __shared__ int32_t s_chunk_n, s_i0, s_i1, s_tail_done;
    uint16_t *ph = scratch.p.ps[0], *pl = scratch.p.ps[1];
    float *s_alpha = scratch.p.s_alpha;

    const int64_t kh = blockIdx.y;
    const int64_t t0 = static_cast<int64_t>(blockIdx.z) * 2;
    const int64_t t1 = t0 + 1;
    const bool has_t1 = (t1 < T);
    const int lane = (int)threadIdx.x & 31, w = (int)threadIdx.x >> 5, col = lane & 15, half = lane >> 4,
              d_w = w * kDW;

    const int tk_row = col >> 3;  // 0 for t0, 1 for t1
    const int h_in_tk = col & 7;  // 0..7
    const int64_t t_row = t0 + tk_row;
    const bool row_live = (tk_row == 0) || has_t1;

    using QFrag = std::conditional_t<R::kKF16, wmma_f16x16, wmma_bf16x16>;
    QFrag qf[kDW / 16];
#pragma unroll
    for (int i = 0; i < kDW / 16; ++i) {
        uint4 a0 = make_uint4(0, 0, 0, 0), a1 = a0;
        if (row_live) {
            const uint16_t *qr = q + t_row * q_ts + (kh * 8 + h_in_tk) * q_hs + d_w + 16 * i;
            a0 = *reinterpret_cast<const uint4 *>(qr);
            a1 = *reinterpret_cast<const uint4 *>(qr + 8);
        }
        if constexpr (R::kKF16) {
            a0 = kv8_math::bf16_to_f16x8(a0);
            a1 = kv8_math::bf16_to_f16x8(a1);
        }
        const wmma_u32x8 u = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        qf[i] = __builtin_bit_cast(QFrag, u);
    }

    auto flag = [&](int64_t tok, int64_t value) {
        if (atomicCAS(err, 0u, 1u) == 0u) err[1] = (uint32_t)tok, err[2] = (uint32_t)value;
    };
    const int64_t pos_0 = pos0 + t0, pos_1 = pos0 + (has_t1 ? t1 : t0);
    const int64_t tail_n0 = (pos_0 + 1) % kQsaTokens, tail0_0 = pos_0 + 1 - tail_n0, comp0 = (pos_0 + 1) / kQsaTokens;
    const int64_t tail_n1 = has_t1 ? ((pos_1 + 1) % kQsaTokens) : 0, tail0_1 = pos_1 + 1 - tail_n1;
    const int64_t comp1 = has_t1 ? ((pos_1 + 1) / kQsaTokens) : 0;
    int64_t ns0 = GATHER ? nsel[t0] : 0;
    if constexpr (GATHER) {
        if (ns0 < 0 || ns0 > sel_ld || ns0 > comp0) {
            if (threadIdx.x == 0 && kh == 0) flag(t0, ns0);
            ns0 = ns0 < 0 ? 0 : min(ns0, min(sel_ld, comp0));
        }
    }
    int64_t ns1 = (GATHER && has_t1) ? nsel[t1] : 0;
    if constexpr (GATHER) {
        if (has_t1 && (ns1 < 0 || ns1 > sel_ld || ns1 > comp1)) {
            if (threadIdx.x == 0 && kh == 0) flag(t1, ns1);
            ns1 = ns1 < 0 ? 0 : min(ns1, min(sel_ld, comp1));
        }
    }
    const int32_t *sel0 = GATHER ? (sel + t0 * sel_ld) : nullptr;
    const int32_t *sel1 = (GATHER && has_t1) ? (sel + t1 * sel_ld) : nullptr;
    const int32_t g032 = (int32_t)kv8_math::exact_from(pos_0);
    const int32_t pos32 = (int32_t)pos_1;
    const int32_t pos0_32 = (int32_t)pos_0;
    const int64_t c0 = kh * kD + d_w;

    float m[kEPW], l[kEPW];
    wmma_f32x8 o[kDW / 16];
#pragma unroll
    for (int e = 0; e < kEPW; ++e) m[e] = -INFINITY, l[e] = 0.f;
#pragma unroll
    for (int j = 0; j < kDW / 16; ++j) o[j] = wmma_f32x8{};
    uint16_t *vtw = vt[w];

    if constexpr (GATHER) {
        if (threadIdx.x == 0) {
            s_i0 = 0;
            s_i1 = 0;
            s_tail_done = 0;
        }
        lds_barrier();
    }

    auto fill_merge = [&]() -> int {
        if constexpr (GATHER) {
            if (threadIdx.x == 0) {
                int i0 = s_i0, i1 = s_i1, cnt = 0;
                while (cnt + 4 <= kKeyChunk && (i0 < (int)ns0 || i1 < (int)ns1)) {
                    int32_t b0 = (i0 < (int)ns0) ? sel0[i0] : 0x7fffffff;
                    int32_t b1 = (i1 < (int)ns1) ? sel1[i1] : 0x7fffffff;
                    int32_t b;
                    uint8_t msk;
                    if (b0 == b1) {
                        b = b0; msk = 3u; ++i0; ++i1;
                    } else if (b0 < b1) {
                        b = b0; msk = 1u; ++i0;
                    } else {
                        b = b1; msk = 2u; ++i1;
                    }
                    if (b < 0 || ((msk & 1u) && b >= (int32_t)comp0) || ((msk & 2u) && b >= (int32_t)comp1)) {
                        if (kh == 0) flag((msk & 1u) ? t0 : t1, b);
                        b = (int32_t)(pos_0 / kQsaTokens);
                    }
                    const int32_t base = b * (int32_t)kQsaTokens;
                    kpos[cnt + 0] = base + 0; kmask[cnt + 0] = msk;
                    kpos[cnt + 1] = base + 1; kmask[cnt + 1] = msk;
                    kpos[cnt + 2] = base + 2; kmask[cnt + 2] = msk;
                    kpos[cnt + 3] = base + 3; kmask[cnt + 3] = msk;
                    cnt += 4;
                }
                if (i0 >= (int)ns0 && i1 >= (int)ns1 && !s_tail_done && cnt + 8 <= kKeyChunk) {
                    const int32_t t_min = (int32_t)(tail_n0 ? tail0_0 : tail0_1);
                    const int32_t t_max = (int32_t)(has_t1 ? pos_1 : pos_0);
                    for (int32_t p = t_min; p <= t_max && cnt < kKeyChunk; ++p) {
                        uint8_t msk = 0u;
                        if (tail_n0 && p >= (int32_t)tail0_0 && p <= (int32_t)pos_0) msk |= 1u;
                        if (has_t1 && tail_n1 && p >= (int32_t)tail0_1 && p <= (int32_t)pos_1) msk |= 2u;
                        if (msk) {
                            kpos[cnt] = p;
                            kmask[cnt] = msk;
                            ++cnt;
                        }
                    }
                    s_tail_done = 1;
                }
                s_i0 = i0; s_i1 = i1; s_chunk_n = cnt;
            }
            lds_barrier();
            if constexpr (!R::kKF16) {
                const int n = s_chunk_n;
                if (kv.block_table) {
                    if ((int)threadIdx.x < n) kpos[threadIdx.x] = kv.resolve(kpos[threadIdx.x]);
                    lds_barrier();
                }
                return n;
            }
            return s_chunk_n;
        } else {
            return 0;
        }
    };

    const int kp2 = lane % 8, grp = lane / 8;
    constexpr int kKLoads = kDW / 8, kVLoads = kDW / 32;
    uint4 kr[kKLoads], va_r[kVLoads], vb_r[kVLoads];

    auto kpos_at = [&](int32_t idx) -> int32_t { return GATHER ? kpos[idx] : idx; };
    int32_t dense_off = 0;  // as in attention_partial_wmma_body
    auto load_tile = [&](int32_t t0k, int32_t cn) {
        if constexpr (!R::kKF16) {
            if (!GATHER && (t0k & 255) == 0) dense_off = kv.resolve(t0k) - t0k;
            return load_tile_resolved(kv, [&](int32_t j) { return kpos_at(j) + dense_off; }, t0k, cn, col, kp2, grp, c0,
                                      kr, va_r, vb_r);
        }
        const int32_t krow = (t0k + col < cn) ? kpos_at(t0k + col) : pos32;
        const int32_t ka = t0k + 2 * kp2, kb2 = ka + 1;
        if constexpr (R::kStaged) {
            if (__builtin_amdgcn_ballot_w32(t0k + col >= cn || krow >= g032) == 0u) {
                const uint32_t rb = kv.row_bytes(), cb = (uint32_t)c0 * 2u;
                const uint32_t ko = (uint32_t)krow * rb + cb;
#pragma unroll
                for (int i = 0; i < kKLoads; ++i) kr[i] = kv.ks_at(ko + 16u * (uint32_t)i);
                const uint32_t vao = (uint32_t)kpos_at(ka < cn ? ka : (cn - 1)) * rb + cb + (uint32_t)grp * 16u;
                const uint32_t vbo = (uint32_t)kpos_at(kb2 < cn ? kb2 : (cn - 1)) * rb + cb + (uint32_t)grp * 16u;
#pragma unroll
                for (int i = 0; i < kVLoads; ++i) {
                    va_r[i] = kv.vs_at(vao + 64u * (uint32_t)i);
                    vb_r[i] = kv.vs_at(vbo + 64u * (uint32_t)i);
                }
                return;
            }
        }
#pragma unroll
        for (int i = 0; i < kKLoads; ++i) {
            if constexpr (R::kKF16) kr[i] = kv.k16(krow, c0 + 8 * i, g032);
        }
        const int32_t ra = ka < cn ? kpos_at(ka) : -1, rb2 = kb2 < cn ? kpos_at(kb2) : -1;
#pragma unroll
        for (int i = 0; i < kVLoads; ++i) {
            const int c = grp * 8 + 32 * i;
            va_r[i] = ra >= 0 ? kv.v(ra, c0 + c, g032) : make_uint4(0, 0, 0, 0);
            vb_r[i] = rb2 >= 0 ? kv.v(rb2, c0 + c, g032) : make_uint4(0, 0, 0, 0);
        }
    };

    const int32_t dense_n = pos32 + 1;
    int cn = GATHER ? fill_merge() : dense_n;
    while (cn > 0) {
        load_tile(0, cn);
        int next_cn = 0;
        for (int32_t k0 = 0; k0 < cn; k0 += 16) {
            const bool in_c = (k0 + col < cn);
            const uint8_t m_key = GATHER ? (in_c ? kmask[k0 + col] : 0u)
                                         : (in_c ? (uint8_t)((k0 + col <= pos0_32 ? 1u : 0u) | (has_t1 ? 2u : 0u)) : 0u);
            wmma_f32x8 s0 = {}, s1 = {};
#pragma unroll
            for (int d0 = 0; d0 < kDW; d0 += 32) {
                const int i0 = d0 / 8;
                const wmma_u32x8 bu0 = {kr[i0].x,     kr[i0].y,     kr[i0].z,     kr[i0].w,
                                        kr[i0 + 1].x, kr[i0 + 1].y, kr[i0 + 1].z, kr[i0 + 1].w};
                const wmma_u32x8 bu1 = {kr[i0 + 2].x, kr[i0 + 2].y, kr[i0 + 2].z, kr[i0 + 2].w,
                                        kr[i0 + 3].x, kr[i0 + 3].y, kr[i0 + 3].z, kr[i0 + 3].w};
                if constexpr (R::kKF16) {
                    s0 = wmma_f16(qf[d0 / 16], __builtin_bit_cast(wmma_f16x16, bu0), s0);
                    s1 = wmma_f16(qf[d0 / 16 + 1], __builtin_bit_cast(wmma_f16x16, bu1), s1);
                } else {
                    s0 = wmma_bf16(qf[d0 / 16], __builtin_bit_cast(wmma_bf16x16, bu0), s0);
                    s1 = wmma_bf16(qf[d0 / 16 + 1], __builtin_bit_cast(wmma_bf16x16, bu1), s1);
                }
            }
            float s_own[kEPW];
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const float val = s0[v] + s1[v];
                const int dst_w = v / kEPW, ev = v % kEPW;
                if (dst_w == w) s_own[ev] = val;
                else scratch.sp_xfer[dst_w][(w < dst_w) ? w : (w - 1)][ev][lane] = val;
            }
            {
                uint32_t *vt32 = reinterpret_cast<uint32_t *>(vtw);
#pragma unroll
                for (int ci = 0; ci < kVLoads; ++ci) {
                    const int c = grp * 8 + 32 * ci;
                    const uint32_t aw[4] = {va_r[ci].x, va_r[ci].y, va_r[ci].z, va_r[ci].w};
                    const uint32_t bw[4] = {vb_r[ci].x, vb_r[ci].y, vb_r[ci].z, vb_r[ci].w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        vt32[((c + 2 * i) * kTLd + 2 * kp2) / 2] = __builtin_amdgcn_perm(bw[i], aw[i], 0x05040100u);
                        vt32[((c + 2 * i + 1) * kTLd + 2 * kp2) / 2] = __builtin_amdgcn_perm(bw[i], aw[i], 0x07060302u);
                    }
                }
            }
            const int32_t k1 = k0 + 16;
            const bool last_in_chunk = (k1 >= cn);
            if (!last_in_chunk) load_tile(k1, cn);
            lds_barrier();
            float sfull_r[kEPW];
#pragma unroll
            for (int e = 0; e < kEPW; ++e) {
                float sf = 0.f;
#pragma unroll
                for (int u = 0; u < kWWaves; ++u) {
                    const float term = (u == w) ? s_own[e] : scratch.sp_xfer[w][(u < w) ? u : (u - 1)][e][lane];
                    sf = (u == 0) ? term : (sf + term);
                }
                sfull_r[e] = sf;
            }
            lds_barrier();
#pragma unroll
            for (int e = 0; e < kEPW; ++e) {
                const int v = kEPW * w + e, r = 2 * v + half;
                const bool valid = (r < 8) ? ((m_key & 1u) != 0u) : ((m_key & 2u) != 0u);
                const float sv = valid ? sfull_r[e] * scale : -INFINITY;
                float mx = sv;
                mx = fmaxf(mx, row_xor<1>(mx)), mx = fmaxf(mx, row_xor<2>(mx)), mx = fmaxf(mx, row_xor<4>(mx)),
                mx = fmaxf(mx, row_xor<8>(mx));
                const float m_new = fmaxf(m[e], mx);
                float alpha = 1.f;
                if (m_new != m[e]) alpha = (m[e] == -INFINITY) ? 0.f : expf(m[e] - m_new);
                const float p = valid ? expf(sv - m_new) : 0.f;
                float sum = p;
                sum += row_xor<1>(sum), sum += row_xor<2>(sum), sum += row_xor<4>(sum), sum += row_xor<8>(sum);
                l[e] = l[e] * alpha + sum;
                m[e] = m_new;
                const uint32_t hb = __float_as_uint(p);
                const uint16_t hi = (uint16_t)((hb + 0x7fffu + ((hb >> 16) & 1u)) >> 16);
                const uint32_t lb = __float_as_uint(p - __uint_as_float((uint32_t)hi << 16));
                ph[r * kTLd + col] = hi;
                pl[r * kTLd + col] = (uint16_t)((lb + 0x7fffu + ((lb >> 16) & 1u)) >> 16);
                if (col == 0) s_alpha[r] = alpha;
            }
            lds_barrier();
            float alpha[8];
            bool moved = false;
#pragma unroll
            for (int v = 0; v < 8; ++v) alpha[v] = s_alpha[2 * v + half], moved |= alpha[v] != 1.f;
            if (__builtin_amdgcn_ballot_w32(moved) != 0u) {
#pragma unroll
                for (int v = 0; v < 8; ++v)
#pragma unroll
                    for (int j = 0; j < kDW / 16; ++j) o[j][v] *= alpha[v];
            }
            const wmma_bf16x16 a_hi = wmma_load_rows_a16(ph, kTLd);
            const wmma_bf16x16 a_lo = wmma_load_rows_a16(pl, kTLd);
#pragma unroll
            for (int j = 0; j < kDW / 16; j += 2) {
                const wmma_bf16x16 b0 = wmma_load_rows_a16(vtw + (j + 0) * 16 * kTLd, kTLd);
                const wmma_bf16x16 b1 = wmma_load_rows_a16(vtw + (j + 1) * 16 * kTLd, kTLd);
                o[j + 0] = wmma_bf16(a_hi, b0, o[j + 0]);
                o[j + 1] = wmma_bf16(a_hi, b1, o[j + 1]);
                o[j + 0] = wmma_bf16(a_lo, b0, o[j + 0]);
                o[j + 1] = wmma_bf16(a_lo, b1, o[j + 1]);
            }
            lds_barrier();
            if constexpr (GATHER) {
                if (last_in_chunk) next_cn = fill_merge();
            }
        }
        cn = next_cn;
    }

    lds_barrier();
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const int r = 2 * v + half;
        if (v / kEPW == w && col == 0) s_alpha[r] = l[v % kEPW];
    }
    lds_barrier();
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const int r = 2 * v + half;
        const int tk = r >> 3, hh = r & 7;
        if (tk == 1 && !has_t1) continue;
        const int64_t tr = t0 + tk;
        const float L = s_alpha[r];
#pragma unroll
        for (int j = 0; j < kDW / 16; ++j) {
            const int d = d_w + j * 16 + col;
            const float g = bf16_bits_to_f32(gate[tr * q_ts + (kh * 8 + hh) * q_hs + d]);
            const float val = (o[j][v] / L) * (1.0f / (1.0f + expf(-g)));
            const uint16_t bf = f32_to_bf16_bits(val);
            if (out_t_pad > 0) {
                const int col_all = (int)(kh * 8 + hh) * kD + d;
                out[((int64_t)(col_all >> 4) * out_t_pad + tr) * 16 + (col_all & 15)] = bf16_to_f16_rtz(bf);
            } else {
                out[tr * Hq * kD + (kh * 8 + hh) * kD + d] = bf;
            }
        }
    }
}

// Exact BF16x2 4-token cooperative Attention for G = Hq/Hk == 12 (Qwen 3.8 prefill, staged KV8 or plain BF16).
// Packs 4 tokens x 12 heads = 48 rows into exactly 3 x 16 WMMA tiles (0% wasted rows vs 25% waste in 1-token G=12),
// sharing every K/V load, dequant, and V transpose across 4 tokens via a 4-way sorted block merge.
// k4W = 8 waves (256 threads, k4DW = 32 dims/wave), double-buffered sp_xfer[2] + separate ps[3][2] = 32,096 B LDS
// (<= 32,768 B -> 2 WG/WGP = 16 waves/WGP), 5 barriers per 16 keys for all 4 tokens (1.25/tok vs 4.0/tok).
template <bool GATHER, typename R>
__global__ void __launch_bounds__(8 * 32)
attention_wmma_4tok_g12_kernel(const uint16_t *__restrict__ q, const uint16_t *__restrict__ gate,
                               int64_t q_ts, int64_t q_hs, R kv,
                               int64_t Hq, int64_t Hk, int64_t T, int64_t pos0, float scale,
                               const int32_t *__restrict__ sel, const int32_t *__restrict__ nsel,
                               int64_t sel_ld, uint32_t *__restrict__ err, uint16_t *__restrict__ out,
                              int64_t out_t_pad = 0) {
    constexpr int k4W = 8;
    constexpr int k4DW = kD / k4W;       // 32 dims per wave
    constexpr int k4Steps = k4DW / 16;   // 2 WMMA tiles across D per wave
    constexpr int k4NT = 3;              // 3 x 16 = 48 rows = 4 tokens x 12 heads (0% padding!)
    constexpr int k4KLoads = k4DW / 8;   // 4 uint4 loads = 32 BF16
    constexpr int k4VLoads = k4DW / 32;  // 1 uint4 load = 8 BF16 per lane, 4 groups = 32 BF16

    __shared__ __attribute__((aligned(16))) float sp_xfer[2][k4W][k4W - 1][32];  // 14,336 B
    __shared__ __attribute__((aligned(16))) uint16_t vt[k4W][k4DW * kTLd];        // 12,288 B
    __shared__ __attribute__((aligned(16))) uint16_t ps[k4NT][2][16 * kTLd];      //  4,608 B
    __shared__ float s_alpha[48];                                                 //    192 B
    __shared__ int32_t kpos[GATHER ? kKeyChunk : 1];                              //    512 B
    __shared__ uint8_t kmask[GATHER ? kKeyChunk : 1];                             //    128 B
    __shared__ int32_t s_chunk_n, s_i[4], s_tail_p, s_tail_done;                  //     28 B
    __shared__ int32_t s_ns[GATHER ? 4 : 1], s_comp[GATHER ? 4 : 1],
                       s_tail0[GATHER ? 4 : 1], s_tail_n[GATHER ? 4 : 1];         //     64 B
    __shared__ const int32_t *s_selp[GATHER ? 4 : 1];                             //     32 B

    const int64_t kh = blockIdx.y;
    const int64_t t0 = static_cast<int64_t>(blockIdx.z) * 4;
    const int lane = (int)threadIdx.x & 31, w = (int)threadIdx.x >> 5, col = lane & 15, half = lane >> 4,
              d_w = w * k4DW;

    auto flag = [&](int64_t tok, int64_t value) {
        if (atomicCAS(err, 0u, 1u) == 0u) err[1] = (uint32_t)tok, err[2] = (uint32_t)value;
    };

    const bool has0 = true, has1 = (t0 + 1 < T), has2 = (t0 + 2 < T), has3 = (t0 + 3 < T);
    const bool has_t[4] = {has0, has1, has2, has3};
    const int32_t p32[4] = {
        (int32_t)(pos0 + t0),
        (int32_t)(pos0 + (has1 ? t0 + 1 : t0)),
        (int32_t)(pos0 + (has2 ? t0 + 2 : t0)),
        (int32_t)(pos0 + (has3 ? t0 + 3 : t0)),
    };
    const int32_t pos_max32 = max(max(p32[0], p32[1]), max(p32[2], p32[3]));
    const int32_t g032 = (int32_t)kv8_math::exact_from(p32[0]);

    if constexpr (GATHER) {
        if (threadIdx.x == 0) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int64_t tk = t0 + k;
                const int32_t pk = p32[k];
                const int32_t tn = has_t[k] ? ((pk + 1) % (int32_t)kQsaTokens) : 0;
                const int32_t cp = has_t[k] ? ((pk + 1) / (int32_t)kQsaTokens) : 0;
                int32_t nsk = has_t[k] ? nsel[tk] : 0;
                if (has_t[k] && (nsk < 0 || nsk > (int32_t)sel_ld || nsk > cp)) {
                    if (kh == 0) flag(tk, nsk);
                    nsk = nsk < 0 ? 0 : min(nsk, min((int32_t)sel_ld, cp));
                }
                s_tail_n[k] = tn;
                s_tail0[k] = pk + 1 - tn;
                s_comp[k] = cp;
                s_ns[k] = nsk;
                s_selp[k] = has_t[k] ? (sel + tk * sel_ld) : nullptr;
                s_i[k] = 0;
            }
            s_tail_p = -1;
            s_tail_done = 0;
        }
        lds_barrier();
    }

    using QFrag = std::conditional_t<R::kKF16, wmma_f16x16, wmma_bf16x16>;
    QFrag qf[k4NT][k4Steps];
#pragma unroll
    for (int mt = 0; mt < k4NT; ++mt) {
        const int row = mt * 16 + col;
        const int tk_r = row / 12, hh_r = row - tk_r * 12;
        const int64_t tr = t0 + tk_r;
        const bool live = has_t[tk_r];
#pragma unroll
        for (int i = 0; i < k4Steps; ++i) {
            uint4 a0 = make_uint4(0, 0, 0, 0), a1 = a0;
            if (live) {
                const uint16_t *qr = q + tr * q_ts + (kh * 12 + hh_r) * q_hs + d_w + 16 * i;
                a0 = *reinterpret_cast<const uint4 *>(qr);
                a1 = *reinterpret_cast<const uint4 *>(qr + 8);
            }
            if constexpr (R::kKF16) {
                a0 = kv8_math::bf16_to_f16x8(a0);
                a1 = kv8_math::bf16_to_f16x8(a1);
            }
            const wmma_u32x8 u = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            qf[mt][i] = __builtin_bit_cast(QFrag, u);
        }
    }

    const int64_t c0 = kh * kD + d_w;

    float m[k4NT], l[k4NT];
    wmma_f32x8 o[k4NT][k4Steps];
#pragma unroll
    for (int mt = 0; mt < k4NT; ++mt) {
        m[mt] = -INFINITY;
        l[mt] = 0.f;
#pragma unroll
        for (int j = 0; j < k4Steps; ++j) o[mt][j] = wmma_f32x8{};
    }
    uint16_t *vtw = vt[w];

    auto fill_merge = [&]() -> int {
        if constexpr (GATHER) {
            if (threadIdx.x == 0) {
                int i0 = s_i[0], i1 = s_i[1], i2 = s_i[2], i3 = s_i[3];
                const int n0 = s_ns[0], n1 = s_ns[1], n2 = s_ns[2], n3 = s_ns[3];
                const int32_t *sp0 = s_selp[0], *sp1 = s_selp[1], *sp2 = s_selp[2], *sp3 = s_selp[3];
                int cnt = 0;
                while (cnt + 4 <= kKeyChunk) {
                    const int32_t b0 = (i0 < n0) ? sp0[i0] : 0x7fffffff;
                    const int32_t b1 = (i1 < n1) ? sp1[i1] : 0x7fffffff;
                    const int32_t b2 = (i2 < n2) ? sp2[i2] : 0x7fffffff;
                    const int32_t b3 = (i3 < n3) ? sp3[i3] : 0x7fffffff;
                    int32_t b = min(min(b0, b1), min(b2, b3));
                    if (b == 0x7fffffff) break;
                    uint8_t msk = 0u;
                    if (b0 == b) { msk |= 1u; ++i0; }
                    if (b1 == b) { msk |= 2u; ++i1; }
                    if (b2 == b) { msk |= 4u; ++i2; }
                    if (b3 == b) { msk |= 8u; ++i3; }
                    if (b < 0 ||
                        ((msk & 1u) && b >= s_comp[0]) || ((msk & 2u) && b >= s_comp[1]) ||
                        ((msk & 4u) && b >= s_comp[2]) || ((msk & 8u) && b >= s_comp[3])) {
                        if (kh == 0) {
                            int64_t bad_t = t0;
                            if ((msk & 2u) && (b < 0 || b >= s_comp[1])) bad_t = t0 + 1;
                            else if ((msk & 4u) && (b < 0 || b >= s_comp[2])) bad_t = t0 + 2;
                            else if ((msk & 8u) && (b < 0 || b >= s_comp[3])) bad_t = t0 + 3;
                            flag(bad_t, b);
                        }
                        b = p32[0] / (int32_t)kQsaTokens;
                    }
                    const int32_t base = b * (int32_t)kQsaTokens;
                    kpos[cnt + 0] = base + 0; kmask[cnt + 0] = msk;
                    kpos[cnt + 1] = base + 1; kmask[cnt + 1] = msk;
                    kpos[cnt + 2] = base + 2; kmask[cnt + 2] = msk;
                    kpos[cnt + 3] = base + 3; kmask[cnt + 3] = msk;
                    cnt += 4;
                }
                if (i0 >= n0 && i1 >= n1 && i2 >= n2 && i3 >= n3 && !s_tail_done) {
                    int32_t tp = s_tail_p;
                    if (tp < 0) {
                        tp = pos_max32 + 1;
#pragma unroll
                        for (int k = 0; k < 4; ++k)
                            if (s_tail_n[k] && s_tail0[k] < tp) tp = s_tail0[k];
                    }
                    while (tp <= pos_max32 && cnt < kKeyChunk) {
                        uint8_t msk = 0u;
#pragma unroll
                        for (int k = 0; k < 4; ++k)
                            if (s_tail_n[k] && tp >= s_tail0[k] && tp <= p32[k]) msk |= (uint8_t)(1u << k);
                        if (msk) {
                            kpos[cnt] = tp;
                            kmask[cnt] = msk;
                            ++cnt;
                        }
                        ++tp;
                    }
                    s_tail_p = tp;
                    if (tp > pos_max32) s_tail_done = 1;
                }
                s_i[0] = i0; s_i[1] = i1; s_i[2] = i2; s_i[3] = i3;
                s_chunk_n = cnt;
            }
            lds_barrier();
            if constexpr (!R::kKF16) {
                const int n = s_chunk_n;
                if (kv.block_table) {
                    if ((int)threadIdx.x < n) kpos[threadIdx.x] = kv.resolve(kpos[threadIdx.x]);
                    lds_barrier();
                }
                return n;
            }
            return s_chunk_n;
        } else {
            return 0;
        }
    };

    const int kp2 = lane & 7, grp = lane >> 3;
    uint4 kr[k4KLoads], va_r[k4VLoads], vb_r[k4VLoads];

    auto kpos_at = [&](int32_t idx) -> int32_t { return GATHER ? kpos[idx] : idx; };
    int32_t dense_off = 0;  // as in attention_partial_wmma_body
    auto load_tile = [&](int32_t t0k, int32_t cn) {
        if constexpr (!R::kKF16) {
            if (!GATHER && (t0k & 255) == 0) dense_off = kv.resolve(t0k) - t0k;
            return load_tile_resolved(kv, [&](int32_t j) { return kpos_at(j) + dense_off; }, t0k, cn, col, kp2, grp, c0,
                                      kr, va_r, vb_r);
        }
        const int32_t krow = (t0k + col < cn) ? kpos_at(t0k + col) : pos_max32;
        const int32_t ka = t0k + 2 * kp2, kb2 = ka + 1;
        if constexpr (R::kStaged) {
            if (__builtin_amdgcn_ballot_w32(t0k + col >= cn || krow >= g032) == 0u) {
                const uint32_t rb = kv.row_bytes(), cb = (uint32_t)c0 * 2u;
                const uint32_t ko = (uint32_t)krow * rb + cb;
#pragma unroll
                for (int i = 0; i < k4KLoads; ++i) kr[i] = kv.ks_at(ko + 16u * (uint32_t)i);
                const uint32_t vao = (uint32_t)kpos_at(ka < cn ? ka : (cn - 1)) * rb + cb + (uint32_t)grp * 16u;
                const uint32_t vbo = (uint32_t)kpos_at(kb2 < cn ? kb2 : (cn - 1)) * rb + cb + (uint32_t)grp * 16u;
#pragma unroll
                for (int i = 0; i < k4VLoads; ++i) {
                    va_r[i] = kv.vs_at(vao + 64u * (uint32_t)i);
                    vb_r[i] = kv.vs_at(vbo + 64u * (uint32_t)i);
                }
                return;
            }
        }
#pragma unroll
        for (int i = 0; i < k4KLoads; ++i) {
            if constexpr (R::kKF16) kr[i] = kv.k16(krow, c0 + 8 * i, g032);
        }
        const int32_t ra = ka < cn ? kpos_at(ka) : -1, rb2 = kb2 < cn ? kpos_at(kb2) : -1;
#pragma unroll
        for (int i = 0; i < k4VLoads; ++i) {
            const int c = grp * 8 + 32 * i;
            va_r[i] = ra >= 0 ? kv.v(ra, c0 + c, g032) : make_uint4(0, 0, 0, 0);
            vb_r[i] = rb2 >= 0 ? kv.v(rb2, c0 + c, g032) : make_uint4(0, 0, 0, 0);
        }
    };

    // Wave w owns row r_own[mt] = mt*16 + 2*w + half in tile mt -> precompute its token index once.
    int tk_own[k4NT];
#pragma unroll
    for (int mt = 0; mt < k4NT; ++mt) tk_own[mt] = (mt * 16 + 2 * w + half) / 12;

    const int32_t dense_n = pos_max32 + 1;
    int cn = GATHER ? fill_merge() : dense_n;
    while (cn > 0) {
        load_tile(0, cn);
        int next_cn = 0;
        for (int32_t k0 = 0; k0 < cn; k0 += 16) {
            const bool in_c = (k0 + col < cn);
            uint8_t m_key = 0u;
            if constexpr (GATHER) {
                m_key = in_c ? kmask[k0 + col] : 0u;
            } else if (in_c) {
                const int32_t ki = k0 + col;
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    if (has_t[k] && ki <= p32[k]) m_key |= (uint8_t)(1u << k);
            }

            // Compute S_0 and scatter partials into sp_xfer[0], while transposing V into vt.
            auto emit_s = [&](int mt) {
                wmma_f32x8 s0 = {}, s1 = {};
                const wmma_u32x8 bu0 = {kr[0].x, kr[0].y, kr[0].z, kr[0].w, kr[1].x, kr[1].y, kr[1].z, kr[1].w};
                const wmma_u32x8 bu1 = {kr[2].x, kr[2].y, kr[2].z, kr[2].w, kr[3].x, kr[3].y, kr[3].z, kr[3].w};
                if constexpr (R::kKF16) {
                    s0 = wmma_f16(qf[mt][0], __builtin_bit_cast(wmma_f16x16, bu0), s0);
                    s1 = wmma_f16(qf[mt][1], __builtin_bit_cast(wmma_f16x16, bu1), s1);
                } else {
                    s0 = wmma_bf16(qf[mt][0], __builtin_bit_cast(wmma_bf16x16, bu0), s0);
                    s1 = wmma_bf16(qf[mt][1], __builtin_bit_cast(wmma_bf16x16, bu1), s1);
                }
                float s_own = 0.f;
                const int buf = mt & 1;
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const float val = s0[v] + s1[v];
                    if (v == w) s_own = val;
                    else sp_xfer[buf][v][(w < v) ? w : (w - 1)][lane] = val;
                }
                return s_own;
            };
            auto finish_softmax = [&](int mt, float s_own) {
                const int buf = mt & 1;
                float sf = 0.f;
#pragma unroll
                for (int u = 0; u < k4W; ++u) {
                    const float term = (u == w) ? s_own : sp_xfer[buf][w][(u < w) ? u : (u - 1)][lane];
                    sf = (u == 0) ? term : (sf + term);
                }
                const int r = 2 * w + half;
                const int tk = tk_own[mt];
                const bool valid = ((m_key >> tk) & 1u) != 0u;
                const float sv = valid ? sf * scale : -INFINITY;
                float mx = sv;
                mx = fmaxf(mx, row_xor<1>(mx)), mx = fmaxf(mx, row_xor<2>(mx)), mx = fmaxf(mx, row_xor<4>(mx)),
                mx = fmaxf(mx, row_xor<8>(mx));
                const float m_new = fmaxf(m[mt], mx);
                float alpha = 1.f;
                if (m_new != m[mt]) alpha = (m[mt] == -INFINITY) ? 0.f : expf(m[mt] - m_new);
                const float p = valid ? expf(sv - m_new) : 0.f;
                float sum = p;
                sum += row_xor<1>(sum), sum += row_xor<2>(sum), sum += row_xor<4>(sum), sum += row_xor<8>(sum);
                l[mt] = l[mt] * alpha + sum;
                m[mt] = m_new;
                const uint32_t hb = __float_as_uint(p);
                const uint16_t hi = (uint16_t)((hb + 0x7fffu + ((hb >> 16) & 1u)) >> 16);
                const uint32_t lb = __float_as_uint(p - __uint_as_float((uint32_t)hi << 16));
                ps[mt][0][r * kTLd + col] = hi;
                ps[mt][1][r * kTLd + col] = (uint16_t)((lb + 0x7fffu + ((lb >> 16) & 1u)) >> 16);
                if (col == 0) s_alpha[mt * 16 + r] = alpha;
            };

            const float so0 = emit_s(0);
            const float so1 = emit_s(1);
            {
                uint32_t *vt32 = reinterpret_cast<uint32_t *>(vtw);
                const int c = grp * 8;
                const uint32_t aw[4] = {va_r[0].x, va_r[0].y, va_r[0].z, va_r[0].w};
                const uint32_t bw[4] = {vb_r[0].x, vb_r[0].y, vb_r[0].z, vb_r[0].w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    vt32[((c + 2 * i) * kTLd + 2 * kp2) / 2] = __builtin_amdgcn_perm(bw[i], aw[i], 0x05040100u);
                    vt32[((c + 2 * i + 1) * kTLd + 2 * kp2) / 2] = __builtin_amdgcn_perm(bw[i], aw[i], 0x07060302u);
                }
            }
            lds_barrier();  // B1: vt + sp_xfer[0] + sp_xfer[1] visible

            finish_softmax(0, so0);
            finish_softmax(1, so1);
            lds_barrier();  // B2: everyone done reading sp_xfer[0]; safe to reuse for tile 2

            const float so2 = emit_s(2);
            const int32_t k1 = k0 + 16;
            const bool last_in_chunk = (k1 >= cn);
            if (!last_in_chunk) load_tile(k1, cn);
            lds_barrier();  // B3: sp_xfer[0] visible for tile 2

            finish_softmax(2, so2);
            lds_barrier();  // B4: ps[0..2] and s_alpha[0..47] visible

            // Load V^T once into registers and run all 3 tiles (12 WMMAs) back-to-back.
            const wmma_bf16x16 b0 = wmma_load_rows_a16(vtw + 0 * 16 * kTLd, kTLd);
            const wmma_bf16x16 b1 = wmma_load_rows_a16(vtw + 1 * 16 * kTLd, kTLd);
#pragma unroll
            for (int mt = 0; mt < k4NT; ++mt) {
                float alpha[8];
                bool moved = false;
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    alpha[v] = s_alpha[mt * 16 + 2 * v + half];
                    moved |= (alpha[v] != 1.f);
                }
                if (__builtin_amdgcn_ballot_w32(moved) != 0u) {
#pragma unroll
                    for (int v = 0; v < 8; ++v) {
                        o[mt][0][v] *= alpha[v];
                        o[mt][1][v] *= alpha[v];
                    }
                }
                const wmma_bf16x16 a_hi = wmma_load_rows_a16(ps[mt][0], kTLd);
                const wmma_bf16x16 a_lo = wmma_load_rows_a16(ps[mt][1], kTLd);
                o[mt][0] = wmma_bf16(a_hi, b0, o[mt][0]);
                o[mt][1] = wmma_bf16(a_hi, b1, o[mt][1]);
                o[mt][0] = wmma_bf16(a_lo, b0, o[mt][0]);
                o[mt][1] = wmma_bf16(a_lo, b1, o[mt][1]);
            }
            lds_barrier();  // B5: done reading vt, ps, s_alpha, sp_xfer[0..1]
            if constexpr (GATHER) {
                if (last_in_chunk) next_cn = fill_merge();
            }
        }
        cn = next_cn;
    }

    lds_barrier();
#pragma unroll
    for (int mt = 0; mt < k4NT; ++mt) {
        if (col == 0) s_alpha[mt * 16 + 2 * w + half] = l[mt];
    }
    lds_barrier();
#pragma unroll
    for (int mt = 0; mt < k4NT; ++mt) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int row = mt * 16 + 2 * v + half;
            const int tk = row / 12, hh = row - tk * 12;
            if (!has_t[tk]) continue;
            const int64_t tr = t0 + tk;
            const float L = s_alpha[row];
#pragma unroll
            for (int j = 0; j < k4Steps; ++j) {
                const int d = d_w + j * 16 + col;
                const float g = bf16_bits_to_f32(gate[tr * q_ts + (kh * 12 + hh) * q_hs + d]);
                const float val = (o[mt][j][v] / L) * (1.0f / (1.0f + expf(-g)));
                const uint16_t bf = f32_to_bf16_bits(val);
                if (out_t_pad > 0) {
                    const int col_all = (int)(kh * 12 + hh) * kD + d;
                    out[((int64_t)(col_all >> 4) * out_t_pad + tr) * 16 + (col_all & 15)] = bf16_to_f16_rtz(bf);
                } else {
                    out[tr * Hq * kD + (kh * 12 + hh) * kD + d] = bf;
                }
            }
        }
    }
}

void wmma_attention_launch(bool gather, const void *q, const void *gate, const KvArg &kv, const AttentionShape &s,
                           int64_t n, const int32_t *sel, const int32_t *nsel, int64_t sel_ld, float scale, void *out,
                           float *workspace, uint32_t *err, hipStream_t stream, AttnPrecision precision,
                           int64_t out_t_pad = 0) {
    const int64_t kps = keys_per_split(s, n), splits = (n + kps - 1) / kps;
    FAF_CHECK(out_t_pad == 0 || (splits == 1 && out_t_pad == s.T && (s.T & 15) == 0),
              "wmma_attention_launch: out_t_pad=", out_t_pad, " requires splits==1 (got ", splits, ") and T=", s.T, " %16==0");
    dim3 grid((unsigned)splits, (unsigned)s.Hk, (unsigned)s.T), block(kWWaves * 32);
    dim3 cgrid((unsigned)s.Hq, (unsigned)s.T), cblock(kD);
    const auto *qb = static_cast<const uint16_t *>(q);
    const auto *gb = static_cast<const uint16_t *>(gate);
    auto *ob = static_cast<uint16_t *>(out);
    // Single exact BF16x2 path; shortcut One=true (bf16 one-term P*V) retired.
    (void)precision;
    const bool defer = s.T <= kDeferKMaxTokens;
    with_reader<uint16_t, true>(kv, s.Hk * kD, [&](auto rd) {
        using R = decltype(rd);
        // 2-token cooperative packing for G=8 (Qwen 4) and 4-token packing for G=12 (Qwen 3.8)
        // on staged KV8, plain BF16, and inline bf16z (all share kv.resolve() + load_tile_resolved()),
        // preserving exact kernel-for-kernel 0-ULP parity with BF16 at all context lengths!
        if constexpr (R::kStaged || !R::kKF16) {
            if (splits == 1 && s.T >= 32 && (s.Hq / s.Hk) == 8) {
                const dim3 g2(1u, (unsigned)s.Hk, (unsigned)((s.T + 1) / 2));
                if (gather) {
                    attention_wmma_2tok_g8_kernel<true, R><<<g2, block, 0, stream>>>(
                        qb, gb, s.q_ts, s.q_hs, rd, s.Hq, s.Hk, s.T, s.pos0, scale, sel, nsel, sel_ld, err, ob, out_t_pad);
                } else {
                    attention_wmma_2tok_g8_kernel<false, R><<<g2, block, 0, stream>>>(
                        qb, gb, s.q_ts, s.q_hs, rd, s.Hq, s.Hk, s.T, s.pos0, scale, nullptr, nullptr, 0, nullptr, ob, out_t_pad);
                }
                return;
            }
            // 4tok_g12 helps BF16 KV (pos0+T <= 32768) but regressed staged KV8 by -45..-71 tok/s at 16K-32K
            // (qwen38_q8 postopt vs final). Restrict 4tok_g12 to plain BF16 KV; KV8 uses partial (+ out_t_pad).
            if constexpr (!R::kKF16) {
                if (splits == 1 && s.T >= 32 && (s.Hq / s.Hk) == 12 && (!gather || s.pos0 + s.T <= 32768)) {
                    const dim3 g4(1u, (unsigned)s.Hk, (unsigned)((s.T + 3) / 4));
                    const dim3 b4(8u * 32u);
                    if (gather) {
                        attention_wmma_4tok_g12_kernel<true, R><<<g4, b4, 0, stream>>>(
                            qb, gb, s.q_ts, s.q_hs, rd, s.Hq, s.Hk, s.T, s.pos0, scale, sel, nsel, sel_ld, err, ob, out_t_pad);
                    } else {
                        attention_wmma_4tok_g12_kernel<false, R><<<g4, b4, 0, stream>>>(
                            qb, gb, s.q_ts, s.q_hs, rd, s.Hq, s.Hk, s.T, s.pos0, scale, nullptr, nullptr, 0, nullptr, ob, out_t_pad);
                    }
                    return;
                }
            }
        }
        auto partial = [&](auto def) {
            constexpr bool Defer = decltype(def)::value;
            if (splits == 1) {
                if (gather)
                    attention_partial_wmma_kernel<true, Defer, true, R><<<grid, block, 0, stream>>>(
                        qb, s.q_ts, s.q_hs, rd, s.Hq, s.Hk, s.pos0, kps, scale, workspace, splits, sel, nsel, sel_ld, err, gb, ob, out_t_pad);
                else
                    attention_partial_wmma_kernel<false, Defer, true, R><<<grid, block, 0, stream>>>(
                        qb, s.q_ts, s.q_hs, rd, s.Hq, s.Hk, s.pos0, kps, scale, workspace, splits, nullptr, nullptr, 0,
                        nullptr, gb, ob, out_t_pad);
            } else {
                if (gather)
                    attention_partial_wmma_kernel<true, Defer, false, R><<<grid, block, 0, stream>>>(
                        qb, s.q_ts, s.q_hs, rd, s.Hq, s.Hk, s.pos0, kps, scale, workspace, splits, sel, nsel, sel_ld, err, nullptr, nullptr);
                else
                    attention_partial_wmma_kernel<false, Defer, false, R><<<grid, block, 0, stream>>>(
                        qb, s.q_ts, s.q_hs, rd, s.Hq, s.Hk, s.pos0, kps, scale, workspace, splits, nullptr, nullptr, 0,
                        nullptr, nullptr, nullptr);
            }
        };
        if constexpr (R::kKF16 && !R::kStaged) {
            if (defer) return partial(std::true_type{});
        }
        partial(std::false_type{});
    });
    if (splits > 1) {
        attention_combine_kernel<uint16_t><<<cgrid, cblock, 0, stream>>>(workspace, splits,
                                                                         static_cast<const uint16_t *>(gate), s.q_ts,
                                                                         s.q_hs, s.Hq, static_cast<uint16_t *>(out));
    }
}
void wmma_attention_checks(const char *fn, const void *q, const void *gate, const KvArg &kv, const void *out,
                           const float *workspace, int64_t capacity, const AttentionShape &s, float scale, Act act) {
    FAF_CHECK(q != nullptr && gate != nullptr && out != nullptr && workspace != nullptr, fn, ": null pointer (q=", q,
                ", gate=", gate, ", out=", out, ", ws=", (const void *)workspace, ")");
    check_shape(s);
    FAF_CHECK(act == Act::BF16, fn, ": BF16 activations only (got ", act_name(act), ")");
    check_kv(fn, kv, capacity, s);
    FAF_CHECK(std::isfinite(scale) && scale > 0, fn, ": scale = ", scale);
    FAF_CHECK(reinterpret_cast<uintptr_t>(q) % 16 == 0 && s.q_ts % 8 == 0 && s.q_hs % 8 == 0, fn, ": q ", q,
                " and its strides (token ", s.q_ts, ", head ", s.q_hs, ") must be 16-byte aligned");
    const int warp = device_warp_size(256);
    FAF_CHECK(warp == 32, fn, ": needs wave32 (gfx11 WMMA), device wave size ", warp);
}
size_t wmma_workspace(const AttentionShape &s, int64_t n) {
    const int64_t kps = keys_per_split(s, n), splits = (n + kps - 1) / kps;
    return (size_t)(s.T * s.Hq * splits * (kD + 2)) * 4;
}

template <bool GATHER>
void attention_wmma_dispatch(const char *fn, const void *q, const void *gate, const KvArg &kv, int64_t capacity,
                             const AttentionShape &s, const int32_t *sel, const int32_t *nsel, int64_t sel_ld,
                             float scale, void *out, float *workspace, size_t workspace_bytes, uint32_t *err, Act act,
                             hipStream_t stream, AttnPrecision precision, int64_t out_t_pad = 0) {
    wmma_attention_checks(fn, q, gate, kv, out, workspace, capacity, s, scale, act);
    if constexpr (GATHER)
        FAF_CHECK(sel != nullptr && nsel != nullptr && err != nullptr, fn, ": null pointer (sel=", (const void *)sel,
                    ", nsel=", (const void *)nsel, ", err=", (const void *)err, ")");
    const size_t need = GATHER ? attention_gathered_wmma_workspace_bytes(s, sel_ld) : attention_wmma_workspace_bytes(s);
    FAF_CHECK(workspace_bytes >= need, fn, ": workspace ", workspace_bytes, " bytes, need ", need);
    const int64_t max_keys = GATHER ? gathered_max_keys(s, sel_ld) : s.pos0 + s.T;
    wmma_attention_launch(GATHER, q, gate, kv, s, max_keys, sel, nsel, sel_ld, scale, out, workspace, err, stream,
                          precision, out_t_pad);
    FAF_HIP_CHECK_LAUNCH(fn, kv.q8 ? " kv8" : "", " T=", s.T, " pos0=", s.pos0, " Hq=", s.Hq, " Hk=", s.Hk);
}
}  // namespace

size_t attention_wmma_workspace_bytes(const AttentionShape &s) {
    check_shape(s);
    return wmma_workspace(s, s.pos0 + s.T);
}

void attention_wmma(const void *q, const void *gate, const void *k_cache, const void *v_cache, int64_t capacity,
                    const AttentionShape &s, float scale, void *out, float *workspace, size_t workspace_bytes, Act act,
                    hipStream_t stream, AttnPrecision precision, const int32_t *block_table, int64_t page_stride) {
    attention_wmma_dispatch<false>("attention_wmma", q, gate, KvArg{k_cache, v_cache, nullptr, block_table, page_stride},
                                   capacity, s, nullptr, nullptr, 0, scale, out, workspace, workspace_bytes, nullptr,
                                   act, stream, precision);
}

void attention_wmma(const void *q, const void *gate, const Kv8View &kv, const AttentionShape &s, float scale,
                    void *out, float *workspace, size_t workspace_bytes, Act act, hipStream_t stream,
                    AttnPrecision precision) {
    attention_wmma_dispatch<false>("attention_wmma", q, gate, KvArg{nullptr, nullptr, &kv}, kv.capacity, s, nullptr,
                                   nullptr, 0, scale, out, workspace, workspace_bytes, nullptr, act, stream, precision);
}

void attention_wmma(const void *q, const void *gate, const Bf16zView &kv, const AttentionShape &s, float scale,
                    void *out, float *workspace, size_t workspace_bytes, Act act, hipStream_t stream,
                    AttnPrecision precision) {
    FAF_CHECK(act == Act::BF16, "attention_wmma(bf16z): requires BF16 activations");
    KvArg arg{nullptr, nullptr, nullptr, kv.block_table, kv.page_stride, &kv};
    attention_wmma_dispatch<false>("attention_wmma", q, gate, arg, kBf16zPageRows, s, nullptr, nullptr, 0, scale, out,
                                   workspace, workspace_bytes, nullptr, act, stream, precision);
}

size_t attention_gathered_wmma_workspace_bytes(const AttentionShape &s, int64_t sel_ld) {
    check_shape(s);
    FAF_CHECK(sel_ld >= 1 && sel_ld <= 65536, "attention_gathered_wmma_workspace_bytes: sel_ld = ", sel_ld,
                ", expected 1..65536");
    return wmma_workspace(s, gathered_max_keys(s, sel_ld));
}

struct AttnKv8BatchItem {
    const void *q;
    const void *gate;
    const void *tail_in;
    const void *k_new;
    const void *v_new;
    const int32_t *block_table;
    void *out;
    const int32_t *sel;
    const int32_t *nsel;
    int32_t pos0;
    int32_t kv_ts;
    int32_t kps;
    int32_t splits;
    int32_t ws_off;
    int32_t wg_off = 0;  // the run's first workgroup (attention_bf16_wmma_batch)
};

struct AttnKv8BatchArg {
    AttnKv8BatchItem r[kMaxAttnBatch];
    uint8_t row_run[kMaxAttnBatchRows];
    uint8_t row_t[kMaxAttnBatchRows];
};

template <bool GATHER>
__global__ void
#if defined(__HIP_DEVICE_COMPILE__)
    __attribute__((target("cumode")))
#endif
    attention_kv8_partial_batch_kernel(AttnKv8BatchArg arg, const uint8_t *store, int64_t cap, int64_t page_stride,
                                       int64_t Hq, int64_t Hk, int64_t q_ts, int64_t q_hs, float scale, float *ws,
                                       int64_t sel_ld, uint32_t *err) {
    const int64_t sp = blockIdx.x, kh = blockIdx.y, g_t = blockIdx.z;
    const AttnKv8BatchItem &rn = arg.r[arg.row_run[g_t]];
    if (sp >= (int64_t)rn.splits) return;
    const int64_t t = (int64_t)arg.row_t[g_t];
    const int64_t W = Hk * kD;
    Kv8View view{store, cap, W, rn.tail_in, rn.k_new, rn.v_new, (int64_t)rn.kv_ts, (int64_t)rn.pos0, nullptr, nullptr,
                 0, rn.block_table, page_stride};
    kv8_math::Kv8Reader<uint16_t> kv(view);
    const uint16_t *q = static_cast<const uint16_t *>(rn.q);
    constexpr int kVec = 8;
    constexpr int kChunks = kD / kVec;
    __shared__ uint4 ks[kTile][kChunks], vs[kTile][kChunks];
    extern __shared__ float qs_flat[];
    float(*qs)[kD] = reinterpret_cast<float(*)[kD]>(qs_flat);
    const int G = (int)(Hq / Hk);
    const int lane = threadIdx.x % warpSize;
#if defined(__HIP_DEVICE_COMPILE__)
    const int wv = __builtin_amdgcn_readfirstlane((int)(threadIdx.x / warpSize));
#else
    const int wv = (int)(threadIdx.x / warpSize);
#endif
    const int64_t h = kh * G + wv;
    const int64_t pos = (int64_t)rn.pos0 + t;
    const int64_t tail_n = (pos + 1) % kQsaTokens, tail0 = pos + 1 - tail_n;
    const int64_t g0q = kv8_math::exact_from(pos);
    const int64_t complete = (pos + 1) / kQsaTokens;
    auto flag = [&](int64_t value) {
        if (atomicCAS(err, 0u, 1u) == 0u) err[1] = (uint32_t)t, err[2] = (uint32_t)value;
    };
    int64_t ns = GATHER ? rn.nsel[t] : 0;
    if (GATHER && (ns < 0 || ns > sel_ld || ns > complete)) {
        if (threadIdx.x == 0 && sp == 0 && kh == 0) flag(ns);
        ns = ns < 0 ? 0 : min(ns, min(sel_ld, complete));
    }
    const int64_t n_sel_keys = ns * kQsaTokens;
    const int64_t n_keys = GATHER ? n_sel_keys + tail_n : pos + 1;
    const int32_t *sel_row = GATHER ? rn.sel + t * sel_ld : nullptr;
    auto key_pos = [&](int64_t j) -> int64_t {
        if (!GATHER) return j;
        if (j >= n_sel_keys) return tail0 + (j - n_sel_keys);
        const int64_t b = sel_row[j / kQsaTokens];
        if (b < 0 || b >= complete) {
            flag(b);
            return pos;
        }
        return b * kQsaTokens + j % kQsaTokens;
    };
    const int64_t kps = (int64_t)rn.kps;
    const int64_t k_begin = sp * kps, k_end = min(n_keys, k_begin + kps);
    constexpr int kPerLane = kD / 32;
    constexpr int kLaneChunks = kPerLane / kVec;
    for (int i = threadIdx.x; i < G * kD; i += blockDim.x)
        qs[i / kD][i % kD] = bf16_bits_to_f32(q[t * q_ts + (kh * G + i / kD) * q_hs + i % kD]);
    float m = -INFINITY, l = 0.f, acc[kPerLane];
#pragma unroll
    for (int e = 0; e < kPerLane; ++e) acc[e] = 0.f;
    const int key_lane = lane % kTile, half_sel = lane / kTile;
    for (int64_t k0 = k_begin; k0 < k_end; k0 += kTile) {
        __syncthreads();
        const int64_t nk = min((int64_t)kTile, k_end - k0);
        for (int i = threadIdx.x; i < kTile * kChunks; i += blockDim.x) {
            const int j = i / kChunks, c = i % kChunks;
            uint4 kv4 = {0, 0, 0, 0}, vv4 = {0, 0, 0, 0};
            if (j < nk) {
                const int64_t row = key_pos(k0 + j), col = kh * kD + (int64_t)c * kVec;
                kv4 = kv.k(row, col, g0q);
                vv4 = kv.v(row, col, g0q);
            }
            ks[j][c ^ (j % 16)] = kv4;
            vs[j][c ^ (j % 16)] = vv4;
        }
        __syncthreads();
        float dot = 0.f;
#pragma unroll 4
        for (int c = half_sel * (kChunks / 2); c < (half_sel + 1) * (kChunks / 2); ++c) {
            float kf[kVec];
            unpack<uint16_t>(ks[key_lane][c ^ (key_lane % 16)], kf);
            const float *qr = &qs[wv][c * kVec];
#pragma unroll
            for (int e = 0; e < kVec; ++e) dot = fmaf(qr[e], kf[e], dot);
        }
        for (int off = kTile; off < warpSize; off <<= 1) dot += __shfl_xor(dot, off);
        const float s = key_lane < nk ? dot * scale : -INFINITY;
        float tile_max = s;
        for (int off = warpSize / 2; off > 0; off >>= 1) tile_max = fmaxf(tile_max, __shfl_xor(tile_max, off));
        const float m_new = fmaxf(m, tile_max);
        const float alpha = expf(m - m_new);
        const float p = key_lane < nk ? expf(s - m_new) : 0.f;
        float psum = lane < kTile ? p : 0.f;
        for (int off = warpSize / 2; off > 0; off >>= 1) psum += __shfl_xor(psum, off);
        l = l * alpha + psum;
#pragma unroll
        for (int e = 0; e < kPerLane; ++e) acc[e] *= alpha;
        for (int j = 0; j < nk; ++j) {
            const float pj = __shfl(p, j);
#pragma unroll
            for (int cc = 0; cc < kLaneChunks; ++cc) {
                float vf[kVec];
                unpack<uint16_t>(vs[j][(lane * kLaneChunks + cc) ^ (j % 16)], vf);
#pragma unroll
                for (int e = 0; e < kVec; ++e) acc[cc * kVec + e] = fmaf(pj, vf[e], acc[cc * kVec + e]);
            }
        }
        m = m_new;
    }
    float *o = ws + (int64_t)rn.ws_off + ((t * Hq + h) * rn.splits + sp) * (kD + 2);
    if (lane == 0) o[0] = m, o[1] = l;
#pragma unroll
    for (int e = 0; e < kPerLane; ++e) o[2 + lane * kPerLane + e] = acc[e];
}

__global__ void __launch_bounds__(kD)
    attention_kv8_combine_batch_kernel(AttnKv8BatchArg arg, const float *ws, int64_t q_ts, int64_t q_hs, int64_t Hq) {
    __shared__ float wgt[kMaxSplits], red[kD];
    const int64_t h = blockIdx.x, g_t = blockIdx.y;
    const AttnKv8BatchItem &rn = arg.r[arg.row_run[g_t]];
    const int64_t t = (int64_t)arg.row_t[g_t];
    const int64_t splits = (int64_t)rn.splits;
    const float *p = ws + (int64_t)rn.ws_off + (t * Hq + h) * splits * (kD + 2);
    const int d = threadIdx.x;
    float mx = -INFINITY;
    for (int64_t i = d; i < splits; i += kD) mx = fmaxf(mx, p[i * (kD + 2)]);
    red[d] = mx;
    __syncthreads();
    for (int s = kD / 2; s > 0; s >>= 1) {
        if (d < s) red[d] = fmaxf(red[d], red[d + s]);
        __syncthreads();
    }
    const float M = red[0];
    __syncthreads();
    float lsum = 0.f;
    for (int64_t i = d; i < splits; i += kD) {
        const float mi = p[i * (kD + 2)];
        const float f = mi == -INFINITY ? 0.f : expf(mi - M);
        wgt[i] = f;
        lsum = fmaf(p[i * (kD + 2) + 1], f, lsum);
    }
    red[d] = lsum;
    __syncthreads();
    for (int s = kD / 2; s > 0; s >>= 1) {
        if (d < s) red[d] += red[d + s];
        __syncthreads();
    }
    const float L = red[0];
    float a = 0.f;
#pragma unroll 8
    for (int64_t i = 0; i < splits; ++i) {
        const float wi = wgt[i];
        if (wi != 0.f) a = fmaf(p[i * (kD + 2) + 2 + d], wi, a);
    }
    const uint16_t *gate = static_cast<const uint16_t *>(rn.gate);
    uint16_t *out = static_cast<uint16_t *>(rn.out);
    const float g = bf16_bits_to_f32(gate[t * q_ts + h * q_hs + d]);
    out[t * Hq * kD + h * kD + d] = f32_to_bf16_bits((a / L) * (1.0f / (1.0f + expf(-g))));
}

bool try_attention_kv8_batch(const AttentionKv8BatchRun *runs, int n_runs, const uint8_t *store, int64_t capacity,
                             int64_t page_stride, int64_t Hq, int64_t Hk, int64_t D, int64_t q_ts, int64_t q_hs,
                             bool gather, int64_t sel_ld, float scale, float *workspace, size_t workspace_bytes,
                             uint32_t *err, Act act, hipStream_t stream) {
    const char *fn = "try_attention_kv8_batch";
    if (!runs || n_runs < 1 || n_runs > kMaxAttnBatch || act != Act::BF16 || D != kD || capacity != 256 ||
        page_stride <= 0 || !store || !workspace)
        return false;
    const int warp = wave_size(fn);
    AttnKv8BatchArg arg{};
    int64_t total_t = 0, max_splits = 0, ws_off = 0;
    for (int i = 0; i < n_runs; ++i) {
        const AttentionKv8BatchRun &rn = runs[i];
        if (rn.T < 1 || total_t + rn.T > kMaxAttnBatchRows) return false;
        const AttentionShape s{rn.T, rn.pos0, Hq, Hk, D, q_ts, q_hs};
        const int64_t n = gather ? gathered_max_keys(s, sel_ld) : (s.pos0 + s.T);
        const int64_t kps = keys_per_split(s, n);
        const int64_t splits = (n + kps - 1) / kps;
        const int64_t need_floats = s.T * Hq * splits * (kD + 2);
        if ((size_t)(ws_off + need_floats) * 4 > workspace_bytes) return false;
        if (splits > max_splits) max_splits = splits;
        arg.r[i] = {rn.q, rn.gate, rn.tail_in, rn.k_new, rn.v_new, rn.block_table, rn.out, rn.sel, rn.nsel,
                    rn.pos0, rn.kv_ts, (int32_t)kps, (int32_t)splits, (int32_t)ws_off};
        for (int32_t t = 0; t < rn.T; ++t) {
            arg.row_run[total_t] = (uint8_t)i;
            arg.row_t[total_t] = (uint8_t)t;
            ++total_t;
        }
        ws_off += need_floats;
    }
    const dim3 grid((unsigned)max_splits, (unsigned)Hk, (unsigned)total_t);
    const dim3 block((unsigned)(warp * (Hq / Hk)));
    const dim3 cgrid((unsigned)Hq, (unsigned)total_t);
    const size_t q_lds = (size_t)(Hq / Hk) * kD * 4;
    if (gather)
        attention_kv8_partial_batch_kernel<true><<<grid, block, q_lds, stream>>>(
            arg, store, capacity, page_stride, Hq, Hk, q_ts, q_hs, scale, workspace, sel_ld, err);
    else
        attention_kv8_partial_batch_kernel<false><<<grid, block, q_lds, stream>>>(
            arg, store, capacity, page_stride, Hq, Hk, q_ts, q_hs, scale, workspace, sel_ld, err);
    attention_kv8_combine_batch_kernel<<<cgrid, kD, 0, stream>>>(arg, workspace, q_ts, q_hs, Hq);
    FAF_HIP_CHECK_LAUNCH(fn, gather ? " gather" : " dense", " n_runs=", n_runs, " T=", total_t,
                         " max_splits=", max_splits);
    return true;
}

template <bool GATHER, bool Defer>
__global__ void __launch_bounds__(kWWaves * 32) __attribute__((amdgpu_waves_per_eu(4, 6)))
    attention_kv8_partial_wmma_batch_kernel(AttnKv8BatchArg arg, const uint8_t *store, int64_t cap,
                                            int64_t page_stride, int64_t Hq, int64_t Hk, int64_t q_ts, int64_t q_hs,
                                            float scale, float *ws, int64_t sel_ld, uint32_t *err) {
    const int64_t sp = blockIdx.x, kh = blockIdx.y, g_t = blockIdx.z;
    const AttnKv8BatchItem &rn = arg.r[arg.row_run[g_t]];
    if (sp >= (int64_t)rn.splits) return;
    const int64_t t = (int64_t)arg.row_t[g_t];
    Kv8View view{store, cap, Hk * kD, rn.tail_in, rn.k_new, rn.v_new, (int64_t)rn.kv_ts, (int64_t)rn.pos0, nullptr,
                 nullptr, 0, rn.block_table, page_stride};
    kv8_math::Kv8Reader<uint16_t> kv(view);
    attention_partial_wmma_body<GATHER, Defer, false, kv8_math::Kv8Reader<uint16_t>>(
        static_cast<const uint16_t *>(rn.q), q_ts, q_hs, kv, Hq, Hk, (int64_t)rn.pos0, (int64_t)rn.kps, scale,
        ws + (int64_t)rn.ws_off, (int64_t)rn.splits, rn.sel, rn.nsel, sel_ld, err, nullptr, nullptr, sp, kh, t);
}

bool try_attention_kv8_wmma_batch(const AttentionKv8BatchRun *runs, int n_runs, const uint8_t *store, int64_t capacity,
                                  int64_t page_stride, int64_t Hq, int64_t Hk, int64_t D, int64_t q_ts, int64_t q_hs,
                                  bool gather, int64_t sel_ld, float scale, float *workspace, size_t workspace_bytes,
                                  uint32_t *err, Act act, hipStream_t stream, AttnPrecision precision) {
    const char *fn = "try_attention_kv8_wmma_batch";
    if (!runs || n_runs < 1 || n_runs > kMaxAttnBatch || act != Act::BF16 || D != kD || capacity != 256 ||
        page_stride <= 0 || !store || !workspace)
        return false;
    (void)wave_size(fn);
    AttnKv8BatchArg arg{};
    int64_t total_t = 0, max_splits = 0, ws_off = 0;
    bool all_defer = true;
    for (int i = 0; i < n_runs; ++i) {
        const AttentionKv8BatchRun &rn = runs[i];
        if (rn.T < 1 || total_t + rn.T > kMaxAttnBatchRows) return false;
        const AttentionShape s{rn.T, rn.pos0, Hq, Hk, D, q_ts, q_hs};
        const int64_t n = gather ? gathered_max_keys(s, sel_ld) : (s.pos0 + s.T);
        const int64_t kps = keys_per_split(s, n);
        const int64_t splits = (n + kps - 1) / kps;
        const int64_t need_floats = s.T * Hq * splits * (kD + 2);
        if ((size_t)(ws_off + need_floats) * 4 > workspace_bytes) return false;
        if (splits > max_splits) max_splits = splits;
        all_defer &= (rn.T <= kDeferKMaxTokens);
        arg.r[i] = {rn.q, rn.gate, rn.tail_in, rn.k_new, rn.v_new, rn.block_table, rn.out, rn.sel, rn.nsel,
                    rn.pos0, rn.kv_ts, (int32_t)kps, (int32_t)splits, (int32_t)ws_off};
        for (int32_t t = 0; t < rn.T; ++t) {
            arg.row_run[total_t] = (uint8_t)i;
            arg.row_t[total_t] = (uint8_t)t;
            ++total_t;
        }
        ws_off += need_floats;
    }
    const dim3 grid((unsigned)max_splits, (unsigned)Hk, (unsigned)total_t);
    const dim3 block(kWWaves * 32);
    const dim3 cgrid((unsigned)Hq, (unsigned)total_t);
    (void)precision;
    auto launch = [&](auto g_c, auto d_c) {
        constexpr bool G = decltype(g_c)::value, DF = decltype(d_c)::value;
        attention_kv8_partial_wmma_batch_kernel<G, DF><<<grid, block, 0, stream>>>(
            arg, store, capacity, page_stride, Hq, Hk, q_ts, q_hs, scale, workspace, sel_ld, err);
    };
    auto with_d = [&](auto g_c) {
        if (all_defer) launch(g_c, std::true_type{});
        else launch(g_c, std::false_type{});
    };
    if (gather) with_d(std::true_type{});
    else with_d(std::false_type{});
    attention_kv8_combine_batch_kernel<<<cgrid, kD, 0, stream>>>(arg, workspace, q_ts, q_hs, Hq);
    FAF_HIP_CHECK_LAUNCH(fn, gather ? " gather" : " dense", " n_runs=", n_runs, " T=", total_t,
                         " max_splits=", max_splits);
    return true;
}

// The runs' own workgroups end to end in one 1-D grid, each run's in its own launch's order (split, KV head, token).
template <bool GATHER>
__global__ void __launch_bounds__(kWWaves * 32) __attribute__((amdgpu_waves_per_eu(4, 6)))
    attention_bf16_partial_wmma_batch_kernel(AttnKv8BatchArg arg, int n_runs, const uint16_t *k_base,
                                             const uint16_t *v_base, int64_t page_stride, int64_t Hq, int64_t Hk,
                                             int64_t q_ts, int64_t q_hs, float scale, float *ws, int64_t sel_ld,
                                             uint32_t *err) {
    const int32_t wg = (int32_t)blockIdx.x;
    int i = 0;
    while (i + 1 < n_runs && wg >= arg.r[i + 1].wg_off) ++i;
    const AttnKv8BatchItem &rn = arg.r[i];
    const uint32_t u = (uint32_t)(wg - rn.wg_off), splits = (uint32_t)rn.splits, heads = u / splits;
    const uint32_t sp = u - heads * splits, t = heads / (uint32_t)Hk, kh = heads - t * (uint32_t)Hk;
    const kv8_math::PlainReader<uint16_t> kv{k_base, v_base, Hk * kD, rn.block_table, page_stride};
    attention_partial_wmma_body<GATHER, false, false, kv8_math::PlainReader<uint16_t>>(
        static_cast<const uint16_t *>(rn.q), q_ts, q_hs, kv, Hq, Hk, (int64_t)rn.pos0, (int64_t)rn.kps, scale,
        ws + (int64_t)rn.ws_off, (int64_t)rn.splits, rn.sel, rn.nsel, sel_ld, err, nullptr, nullptr, sp, kh, t);
}

void attention_bf16_wmma_batch(const AttentionKv8BatchRun *runs, int n_runs, const void *k_base, const void *v_base,
                               int64_t page_stride, int64_t Hq, int64_t Hk, int64_t D, int64_t q_ts, int64_t q_hs,
                               int64_t sel_ld, float scale, float *workspace, size_t workspace_bytes, uint32_t *err,
                               Act act, hipStream_t stream) {
    const char *fn = "attention_bf16_wmma_batch";
    FAF_CHECK(runs && n_runs >= 1 && n_runs <= kMaxAttnBatch, fn, ": ", n_runs, " runs, expected 1..", kMaxAttnBatch);
    for (int i = 0; i < n_runs; ++i) {  // all of them before the first launch
        const AttentionKv8BatchRun &rn = runs[i];
        const AttentionShape s{rn.T, rn.pos0, Hq, Hk, D, q_ts, q_hs};
        wmma_attention_checks(fn, rn.q, rn.gate, KvArg{k_base, v_base, nullptr, rn.block_table, page_stride}, rn.out,
                              workspace, 256, s, scale, act);
        FAF_CHECK(rn.block_table && (!rn.sel || (rn.nsel && err)), fn, ": null pointer in run ", i);
        const size_t need = rn.sel ? attention_gathered_wmma_workspace_bytes(s, sel_ld) : attention_wmma_workspace_bytes(s);
        FAF_CHECK(rn.T <= kMaxAttnBatchRows && need <= workspace_bytes, fn, ": a run of ", rn.T, " rows, workspace ",
                  workspace_bytes, " bytes, need ", need);
    }
    const auto *kb = static_cast<const uint16_t *>(k_base), *vb = static_cast<const uint16_t *>(v_base);
    for (const bool gather : {false, true}) {
        AttnKv8BatchArg arg{};
        int n = 0;
        int64_t rows = 0, wgs = 0, ws_off = 0;
        auto launch = [&] {
            if (n == 0) return;
            const dim3 block(kWWaves * 32), cgrid((unsigned)Hq, (unsigned)rows);
            if (gather)
                attention_bf16_partial_wmma_batch_kernel<true><<<(unsigned)wgs, block, 0, stream>>>(
                    arg, n, kb, vb, page_stride, Hq, Hk, q_ts, q_hs, scale, workspace, sel_ld, err);
            else
                attention_bf16_partial_wmma_batch_kernel<false><<<(unsigned)wgs, block, 0, stream>>>(
                    arg, n, kb, vb, page_stride, Hq, Hk, q_ts, q_hs, scale, workspace, 0, nullptr);
            attention_kv8_combine_batch_kernel<<<cgrid, kD, 0, stream>>>(arg, workspace, q_ts, q_hs, Hq);
            FAF_HIP_CHECK_LAUNCH(fn, gather ? " gather" : " dense", " n_runs=", n, " T=", rows, " workgroups=", wgs);
            n = 0;
            rows = wgs = ws_off = 0;
        };
        for (int i = 0; i < n_runs; ++i) {
            const AttentionKv8BatchRun &rn = runs[i];
            if ((rn.sel != nullptr) != gather) continue;
            const AttentionShape s{rn.T, rn.pos0, Hq, Hk, D, q_ts, q_hs};
            const int64_t keys = gather ? gathered_max_keys(s, sel_ld) : s.pos0 + s.T;
            const int64_t kps = keys_per_split(s, keys), splits = (keys + kps - 1) / kps;
            if (splits == 1) {
                if (gather)
                    attention_gathered_wmma(rn.q, rn.gate, k_base, v_base, 256, s, rn.sel, rn.nsel, sel_ld, scale, rn.out,
                                            workspace, workspace_bytes, err, act, stream, AttnPrecision::Exact,
                                            rn.block_table, page_stride);
                else
                    attention_wmma(rn.q, rn.gate, k_base, v_base, 256, s, scale, rn.out, workspace, workspace_bytes, act,
                                   stream, AttnPrecision::Exact, rn.block_table, page_stride);
                continue;
            }
            const int64_t need = rn.T * Hq * splits * (kD + 2);
            if (rows + rn.T > kMaxAttnBatchRows || (size_t)(ws_off + need) * 4 > workspace_bytes) launch();
            arg.r[n] = {rn.q, rn.gate, nullptr, nullptr, nullptr, rn.block_table, rn.out, rn.sel, rn.nsel, rn.pos0, 0,
                        (int32_t)kps, (int32_t)splits, (int32_t)ws_off, (int32_t)wgs};
            for (int32_t t = 0; t < rn.T; ++t, ++rows) arg.row_run[rows] = (uint8_t)n, arg.row_t[rows] = (uint8_t)t;
            ++n;
            wgs += rn.T * Hk * splits;
            ws_off += need;
        }
        launch();
    }
}

template <bool GATHER>
__global__ void __launch_bounds__(kWWaves * 32) __attribute__((amdgpu_waves_per_eu(4, 6)))
    attention_bf16z_partial_wmma_batch_kernel(AttnKv8BatchArg arg, int n_runs, const uint8_t *k_base,
                                              const uint8_t *v_base, int64_t page_stride, Bf16zOverflow ovf,
                                              int64_t Hq, int64_t Hk, int64_t q_ts, int64_t q_hs, float scale,
                                              float *ws, int64_t sel_ld, uint32_t *err) {
    const int32_t wg = (int32_t)blockIdx.x;
    int i = 0;
    while (i + 1 < n_runs && wg >= arg.r[i + 1].wg_off) ++i;
    const AttnKv8BatchItem &rn = arg.r[i];
    const uint32_t u = (uint32_t)(wg - rn.wg_off), splits = (uint32_t)rn.splits, heads = u / splits;
    const uint32_t sp = u - heads * splits, t = heads / (uint32_t)Hk, kh = heads - t * (uint32_t)Hk;
    const Bf16zView view{k_base, v_base, rn.block_table, page_stride, Hk * kD, ovf};
    const Bf16zReader kv(view);
    attention_partial_wmma_body<GATHER, false, false, Bf16zReader>(
        static_cast<const uint16_t *>(rn.q), q_ts, q_hs, kv, Hq, Hk, (int64_t)rn.pos0, (int64_t)rn.kps, scale,
        ws + (int64_t)rn.ws_off, (int64_t)rn.splits, rn.sel, rn.nsel, sel_ld, err, nullptr, nullptr, sp, kh, t);
}

void attention_bf16z_wmma_batch(const AttentionKv8BatchRun *runs, int n_runs, const void *k_base, const void *v_base,
                                int64_t page_stride, const Bf16zOverflow &ovf, int64_t Hq, int64_t Hk, int64_t D,
                                int64_t q_ts, int64_t q_hs, int64_t sel_ld, float scale, float *workspace,
                                size_t workspace_bytes, uint32_t *err, Act act, hipStream_t stream) {
    const char *fn = "attention_bf16z_wmma_batch";
    FAF_CHECK(runs && n_runs >= 1 && n_runs <= kMaxAttnBatch, fn, ": ", n_runs, " runs, expected 1..", kMaxAttnBatch);
    FAF_CHECK(k_base && v_base && act == Act::BF16 && D == kD && page_stride >= (int64_t)bf16z_plane_bytes(Hk * kD),
              fn, ": invalid bf16z geometry");
    const auto *kb = static_cast<const uint8_t *>(k_base), *vb = static_cast<const uint8_t *>(v_base);
    for (int i = 0; i < n_runs; ++i) {
        const AttentionKv8BatchRun &rn = runs[i];
        const AttentionShape s{rn.T, rn.pos0, Hq, Hk, D, q_ts, q_hs};
        const Bf16zView zv{kb, vb, rn.block_table, page_stride, Hk * kD, ovf};
        wmma_attention_checks(fn, rn.q, rn.gate, KvArg{nullptr, nullptr, nullptr, rn.block_table, page_stride, &zv},
                              rn.out, workspace, kBf16zPageRows, s, scale, act);
        FAF_CHECK(rn.block_table && (!rn.sel || (rn.nsel && err)), fn, ": null pointer in run ", i);
        const size_t need = rn.sel ? attention_gathered_wmma_workspace_bytes(s, sel_ld) : attention_wmma_workspace_bytes(s);
        FAF_CHECK(rn.T <= kMaxAttnBatchRows && need <= workspace_bytes, fn, ": a run of ", rn.T, " rows, workspace ",
                  workspace_bytes, " bytes, need ", need);
    }
    for (const bool gather : {false, true}) {
        AttnKv8BatchArg arg{};
        int n = 0;
        int64_t rows = 0, wgs = 0, ws_off = 0;
        auto launch = [&] {
            if (n == 0) return;
            const dim3 block(kWWaves * 32), cgrid((unsigned)Hq, (unsigned)rows);
            if (gather)
                attention_bf16z_partial_wmma_batch_kernel<true><<<(unsigned)wgs, block, 0, stream>>>(
                    arg, n, kb, vb, page_stride, ovf, Hq, Hk, q_ts, q_hs, scale, workspace, sel_ld, err);
            else
                attention_bf16z_partial_wmma_batch_kernel<false><<<(unsigned)wgs, block, 0, stream>>>(
                    arg, n, kb, vb, page_stride, ovf, Hq, Hk, q_ts, q_hs, scale, workspace, 0, nullptr);
            attention_kv8_combine_batch_kernel<<<cgrid, kD, 0, stream>>>(arg, workspace, q_ts, q_hs, Hq);
            FAF_HIP_CHECK_LAUNCH(fn, gather ? " gather" : " dense", " n_runs=", n, " T=", rows, " workgroups=", wgs);
            n = 0;
            rows = wgs = ws_off = 0;
        };
        for (int i = 0; i < n_runs; ++i) {
            const AttentionKv8BatchRun &rn = runs[i];
            if ((rn.sel != nullptr) != gather) continue;
            const AttentionShape s{rn.T, rn.pos0, Hq, Hk, D, q_ts, q_hs};
            const int64_t keys = gather ? gathered_max_keys(s, sel_ld) : s.pos0 + s.T;
            const int64_t kps = keys_per_split(s, keys), splits = (keys + kps - 1) / kps;
            if (splits == 1) {
                const Bf16zView zv{kb, vb, rn.block_table, page_stride, Hk * kD, ovf};
                if (gather)
                    attention_gathered_wmma(rn.q, rn.gate, zv, s, rn.sel, rn.nsel, sel_ld, scale, rn.out, workspace,
                                            workspace_bytes, err, act, stream, AttnPrecision::Exact);
                else
                    attention_wmma(rn.q, rn.gate, zv, s, scale, rn.out, workspace, workspace_bytes, act, stream,
                                   AttnPrecision::Exact);
                continue;
            }
            const int64_t need = rn.T * Hq * splits * (kD + 2);
            if (rows + rn.T > kMaxAttnBatchRows || (size_t)(ws_off + need) * 4 > workspace_bytes) launch();
            arg.r[n] = {rn.q, rn.gate, nullptr, nullptr, nullptr, rn.block_table, rn.out, rn.sel, rn.nsel, rn.pos0, 0,
                        (int32_t)kps, (int32_t)splits, (int32_t)ws_off, (int32_t)wgs};
            for (int32_t t = 0; t < rn.T; ++t, ++rows) arg.row_run[rows] = (uint8_t)n, arg.row_t[rows] = (uint8_t)t;
            ++n;
            wgs += rn.T * Hk * splits;
            ws_off += need;
        }
        launch();
    }
}

void attention_gathered_wmma(const void *q, const void *gate, const void *k_cache, const void *v_cache,
                             int64_t capacity, const AttentionShape &s, const int32_t *sel, const int32_t *nsel,
                             int64_t sel_ld, float scale, void *out, float *workspace, size_t workspace_bytes,
                             uint32_t *err, Act act, hipStream_t stream, AttnPrecision precision,
                             const int32_t *block_table, int64_t page_stride, int64_t out_t_pad) {
    attention_wmma_dispatch<true>("attention_gathered_wmma", q, gate,
                                  KvArg{k_cache, v_cache, nullptr, block_table, page_stride}, capacity, s, sel, nsel,
                                  sel_ld, scale, out, workspace, workspace_bytes, err, act, stream, precision, out_t_pad);
}

void attention_gathered_wmma(const void *q, const void *gate, const Kv8View &kv, const AttentionShape &s,
                             const int32_t *sel, const int32_t *nsel, int64_t sel_ld, float scale, void *out,
                             float *workspace, size_t workspace_bytes, uint32_t *err, Act act, hipStream_t stream,
                             AttnPrecision precision, int64_t out_t_pad) {
    attention_wmma_dispatch<true>("attention_gathered_wmma", q, gate, KvArg{nullptr, nullptr, &kv}, kv.capacity, s, sel,
                                  nsel, sel_ld, scale, out, workspace, workspace_bytes, err, act, stream, precision, out_t_pad);
}

void attention_gathered_wmma(const void *q, const void *gate, const Bf16zView &kv, const AttentionShape &s,
                             const int32_t *sel, const int32_t *nsel, int64_t sel_ld, float scale, void *out,
                             float *workspace, size_t workspace_bytes, uint32_t *err, Act act, hipStream_t stream,
                             AttnPrecision precision, int64_t out_t_pad) {
    FAF_CHECK(act == Act::BF16, "attention_gathered_wmma(bf16z): requires BF16 activations");
    KvArg arg{nullptr, nullptr, nullptr, kv.block_table, kv.page_stride, &kv};
    attention_wmma_dispatch<true>("attention_gathered_wmma", q, gate, arg, kBf16zPageRows, s, sel, nsel, sel_ld, scale,
                                  out, workspace, workspace_bytes, err, act, stream, precision, out_t_pad);
}

}  // namespace faf::kernels
