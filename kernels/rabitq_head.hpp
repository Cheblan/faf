#pragma once

// Clean-room Split-RaBitQ 1->2-bit rotated output-head screening with exact Q8 rescore.
//
// Mathematical basis:
//   - RaBitQ (arXiv:2405.12497): random orthogonal rotation + 1-bit sign code with orthogonal error e = f*c - v
//     (e . v = 0), yielding a sub-Gaussian rotation error bound with deviation |e|*|x| / sqrt(K - 1).
//   - Extended RaBitQ (arXiv:2409.09913): nested 2nd magnitude bit c2 in {-3,-1,+1,+3} (c2 = c1 + 2*(2*s-1)*m)
//     that cuts |e|^2 by ~3x while reusing Stage 1's dot product.
//   - Split-RaBitQ (arXiv:2610.02652): prefix-only 1-bit Stage 0 over P <= K dims (default P == K on gfx1151
//     for M5=3072 / Q4=2048 / Q3.8=2560) with optional orthonormal Act-PCA subspace deflation (sub_R int8 dims).
//
// Implemented natively for faf's Q8DeviceView, LogitCand, MtpPick, shortlist, and LogitsLora contracts.
//
// Exactness & Fail-Closed Guarantee:
//   - Stateless deterministic rotation and randomized rounding (depends only on seed and dim index k, never on
//     slot index t). Note: x_bits defaults to 6 (optional FAF_RABITQ_XB4_MIN_T env override enables XB=4;
//     greedy T=0 returns exact 0-ULP Q8 argmax -> solo == multi-slot bit-identical).
//   - Stage 3 and seed exact threshold kernels compute exact Q8 dot products using the same K-loop and ascending
//     split-K reduction as linear_q_dense_kernel<8> (0-ULP parity with full Q8 head, including KS=2 on K=3072).
//   - Per-row failure probability <= exp(-z^2 / 2) (default z = 8.5 -> ~2^-52 per row-input pair).
//   - On NaN, overflow, or survivor cap exhaustion, out_u_miss[t] = +INFINITY forces exact full-Q8 fallback.

#include "kernels/embedding.hpp"
#include "kernels/logits_lora.hpp"
#include "kernels/logits_topk.hpp"
#include "kernels/mtp_pick.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/q8_device.hpp"

#include "common/hip_runtime.hpp"

#include <cstddef>
#include <cstdint>

namespace faf::kernels {

constexpr int32_t kRabitqDefaultSurv0Cap = 262144;
constexpr int32_t kRabitqDefaultSurv1Cap = 16384;
constexpr int32_t kRabitqDefaultSurv2Cap = 65536;
constexpr int32_t kRabitqMaxBatchT = 64;
constexpr float kRabitqDefaultZ = 8.5f;  // exp(-8.5^2 / 2) ~= 2.0e-16 (~2^-52.1) per (row, input)
constexpr uint64_t kRabitqSeed = 0x5241424954513132ull;

struct RabitqHeadConfig {
    int64_t prefix_dim = 0;  // 0 = auto (multiple of 512 targeting <= 32 MiB MALL); else explicit multiple of 512
    int x_bits = 6;          // randomized-rounding input bit-planes (4, 5, 6, or 8; optional FAF_RABITQ_XB4_MIN_T)
    float z = kRabitqDefaultZ;
    float mag_tau = 1.0f;    // 2-bit threshold in units of row RMS (|v_k| >= mag_tau * rms_v)
    bool use_mean = true;    // subtract projection onto unit mean row before rotation
    float mean_scale = 0.0f; // 0.0 = full subtract + alpha*xm term; >0 (e.g. 0.3) = fold partial mean into w' & x'
    bool use_col_scale = false;  // scale columns by 1 / sqrt(col_rms) of W (or SmoothQuant when x_rms_hint is set)
    const float *x_rms_hint = nullptr;  // optional [K] F32 rms(x_i) for SmoothQuant col[i]=clamp(sqrt(rms(x_i)/rms(w_i)),1/32,32)
    bool use_dot8_k5 = false;  // true = Stage 0 signed 5-bit k=2*h+l using v_dot8_i32_iu4 + v_bcnt_u32_b32
    uint64_t seed = kRabitqSeed;
    // Optional exact orthonormal subspace deflation (w.x = c_hat.(Ex) + w_perp.x_perp + (c-c_hat).(Ex)):
    // slashes ||x_perp|| by 2-3x on real LLM hidden states with 17-36x sink outlier channels, while keeping
    // the exact 2^-52 Split-RaBitQ bound on the orthogonal residual (zero p98 / 6.2-sigma heuristic!).
    const uint16_t *sub_e_bf16 = nullptr;  // [sub_R, K] row-major orthonormal BF16 basis (host pointer at build time)
    int64_t sub_R = 0;                     // 0 = pure Split-RaBitQ; else multiple of 32 (e.g. 64, 128, 256, 512, 1024)
    int64_t sub_hi = 0;                    // 0 = all sub_R in int8; else [0..sub_hi) in int8, [sub_hi..sub_R) in rot-Q4 (FWHT-64)
    // Upload mag_bits with P == K too, where prefix_mag_rm already holds the same bits. The forward never reads them
    // there; the tail audit does.
    bool keep_mag_bits = false;
};

struct RabitqHead {
    int64_t N = 0;       // actual vocab rows
    int64_t N_pad = 0;   // padded to multiple of 256
    int64_t K = 0;       // hidden dim (multiple of 512)
    int64_t P = 0;       // prefix dim (multiple of 512, 512 <= P <= K)
    int x_bits = 4;
    float z = kRabitqDefaultZ;
    bool use_mean = true;
    float mean_scale = 0.0f;
    bool use_col_scale = false;
    bool use_dot8_k5 = false;
    uint64_t seed = kRabitqSeed;
    size_t bytes = 0;

    // Coalesced Stage-0 prefix signs: [N_pad / 256][P / 128][256] uint4 (16 B = 128 bits per row).
    DeviceBuffer<uint4> prefix_bits;
    // Stage-1 tail signs (only read for Stage-0 survivors): [N_pad][(K - P) / 32] uint32.
    DeviceBuffer<uint32_t> tail_bits;
    // Stage-2 magnitude bits (only read for Stage-1 survivors): [N_pad][K / 32] uint32. Empty with P == K unless
    // RabitqHeadConfig::keep_mag_bits.
    DeviceBuffer<uint32_t> mag_bits;
    // Coalesced RowMajor interleaved (prefix, mag) pairs for P == K Stage-2: [N_pad][P / 128][2] uint4.
    DeviceBuffer<uint4> prefix_mag_rm;

    // Stage-0 packed metadata (16 B/row): (f0, e0_norm, alpha, float(c0_sum)).
    DeviceBuffer<float4> meta0;
    // Stage-2 packed metadata (16 B/row, only read for survivors): (f2, e2_norm, c2_norm2, float(c2_sum)).
    DeviceBuffer<float4> meta2;
    // Stage-1 metadata (only allocated when P < K): (f1, e1_norm) + c1_sum.
    DeviceBuffer<float2> meta1;
    DeviceBuffer<int32_t> c1_sum;

    // Mean unit vector and optional inverse column scale ([K] F32).
    DeviceBuffer<float> mean_vec;
    DeviceBuffer<float> inv_col_scale;
    // Exact 3-round orthogonal rotation signs ([3][K] float: +-1.0f).
    DeviceBuffer<float> rot_signs;

    // Optional subspace deflation buffers (active when sub_R > 0).
    int64_t sub_R = 0;
    int64_t sub_hi = 0;  // == sub_R when pure int8; < sub_R when mixed int8 + rot-Q4
    int64_t sub_lo = 0;  // == sub_R - sub_hi (multiple of 64)
    DeviceBuffer<uint16_t> sub_e_bf16;   // [sub_R, K] BF16 orthonormal basis
    // Coalesced int8 subspace weights: [N_pad / 256][sub_hi / 16][256] int8x16 (packed as uint4, 1 B/dim).
    DeviceBuffer<uint4> sub_q8;
    // Per-row (scale, err_norm = ||c_hi - c_hi_hat||_2) for exact Cauchy-Schwarz guard on int8 subspace error.
    DeviceBuffer<float2> sub_meta;
    // Optional rotated 4-bit (16-level mid-rise RaBitQ) subspace tail [sub_hi..sub_R):
    // Coalesced [N_pad / 256][sub_lo / 32][256] uint4 (32 unsigned nibbles u in 0..15, q = u - 7.5f, 0.5 B/dim).
    DeviceBuffer<uint4> sub_q4;
    // Per-row (f_lo, e_lo_norm) orthogonal scaling & error norm for exact z=8.5 sub-Gaussian bound on rot-Q4 tail.
    DeviceBuffer<float2> sub_lo_meta;
    // Exact 3-round orthogonal FWHT-64 rotation signs for rot-Q4 tail ([3][sub_lo] float).
    DeviceBuffer<float> sub_lo_signs;

    bool valid() const { return N > 0 && K > 0 && P >= 512 && P <= K; }
};

struct RabitqHeadStats {
    const int32_t *surv0_cnt = nullptr;  // [T]
    const int32_t *surv1_cnt = nullptr;  // [T]
    const int32_t *surv2_cnt = nullptr;  // [T]
    const int32_t *overflow = nullptr;   // [T]
};

struct RabitqShortlist {
    const float *vals = nullptr;     // [T * surv2_cap] exact Q8 logits (unsorted)
    const int32_t *ids = nullptr;    // [T * surv2_cap] vocab IDs
    const int32_t *cnt = nullptr;    // [T] valid entries per row (capped at surv2_cap)
    const float *u_miss = nullptr;   // [T] proved upper bound on every skipped row (-inf: all scanned, +inf: fallback)
    const uint32_t *nan = nullptr;   // [T] non-zero if row had NaN
};

// Build Split-RaBitQ head from an existing device Q8 LM head. Requires K % 512 == 0 and K >= 512.
RabitqHead build_rabitq_head(const Q8DeviceView &w_q8, const RabitqHeadConfig &cfg = {}, int threads = 16);

// Device bytes of the head build_rabitq_head makes from an [N, K] Q8 head (RabitqHead::bytes). Needs no basis pointer.
size_t rabitq_head_bytes(int64_t N, int64_t K, const RabitqHeadConfig &cfg);

// Throws, naming `who`, unless the head can split a rank-sub_R subspace at sub_hi (as in RabitqHeadConfig).
void check_rabitq_subspace(const char *who, int64_t sub_R, int64_t sub_hi);

// Throws, naming `who`, on a prefix_dim, x_bits, z, mag_tau or mean_scale that a head of width K can't be built with.
void check_rabitq_config(const char *who, int64_t K, const RabitqHeadConfig &cfg);

size_t rabitq_workspace_bytes(int64_t max_T, int64_t N_pad, int64_t K, int x_bits,
                              int32_t surv0_cap = kRabitqDefaultSurv0Cap,
                              int32_t surv1_cap = kRabitqDefaultSurv1Cap,
                              int32_t surv2_cap = kRabitqDefaultSurv2Cap, int64_t sub_R = 0, int64_t sub_lo = 0);

// Forward pass over T hidden rows x_bf16 [T, K] BF16.
//   n_valid: valid vocab rows [1..N] (rows >= n_valid are masked out).
//   k_thr:   number of top exact logits guaranteed to survive (1 = greedy/min_p, up to 20 for top_k<=20).
//   margin:  <= 0.0f. Rows that can come within |margin| of the k_thr-th exact logit survive.
//            (0.0f for greedy or pure top-k; T*(log(min_p) - 1e-3) for min_p.)
//   seed_clamp_k: optional (>0). When >0 (e.g. top_k + n_may_ban on top_k in 2..20, top_p < 1.0), exact seed
//                 pass raises thr_key[t] to max(best_seed + margin, seed_val[seed_clamp_k - 1]) while keeping
//                 UPDATE_LB = true in Stage 0 (deterministically prevents surv2 overflow on flat rows!).
//   out_u_miss: optional [T] device buffer receiving proved upper bound on skipped rows (also available via shortlist).
//   out_picks:  note p_top1 is normalized over Stage-2 survivors only (not full vocab) and requires k_thr >= 2 for second_v.
//   lora:    optional LM-head LoRA (currently fail-closed fallback if non-null; handle at caller or pass null).
void rabitq_head_forward(const void *x_bf16, const RabitqHead &h, const Q8DeviceView &w_q8, int64_t T,
                         int64_t n_valid, int32_t k_thr, float margin, const float *inv_T_dev,
                         const uint32_t *router_err, const uint32_t *expert_err, const uint32_t *attn_err,
                         const EmbeddingError *emb_err, LogitCand *out_cands, uint32_t *out_cands_nan,
                         MtpPick *out_picks, void *ws, size_t ws_bytes, hipStream_t stream,
                         float *out_u_miss = nullptr, const LogitsLora *lora = nullptr,
                         int32_t surv0_cap = kRabitqDefaultSurv0Cap, int32_t surv1_cap = kRabitqDefaultSurv1Cap,
                         int32_t surv2_cap = kRabitqDefaultSurv2Cap, int32_t seed_clamp_k = 0);

RabitqShortlist rabitq_shortlist(const void *ws, int64_t T, int64_t N_pad, int64_t K, int x_bits,
                                 int32_t surv0_cap = kRabitqDefaultSurv0Cap,
                                 int32_t surv1_cap = kRabitqDefaultSurv1Cap,
                                 int32_t surv2_cap = kRabitqDefaultSurv2Cap, int64_t sub_R = 0, int64_t sub_lo = 0);

RabitqHeadStats rabitq_stats(const void *ws, int64_t T, int64_t N_pad, int64_t K, int x_bits,
                             int32_t surv0_cap = kRabitqDefaultSurv0Cap,
                             int32_t surv1_cap = kRabitqDefaultSurv1Cap,
                             int32_t surv2_cap = kRabitqDefaultSurv2Cap, int64_t sub_R = 0, int64_t sub_lo = 0);

// Exact reference host/device rotation helper exposed for unit testing.
void rabitq_rotate_host(float *v, int64_t K, const float *signs);

}  // namespace faf::kernels
