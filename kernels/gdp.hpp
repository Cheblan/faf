#pragma once

// Mistral 5 Gated DeltaProduct (GDP, Householder rank-3) linear-attention kernels.

#include "kernels/types.hpp"

#include "common/hip_runtime.hpp"

#include <cstdint>

namespace faf::kernels {

constexpr int64_t kGdpConvWidth = 4;

struct GdpFrontShape {
    int64_t T = 0;
    int64_t Hk = 24, Dk = 128, Hv = 24, Dv = 64, nh = 3;
    int64_t in_ts = 0;  // row stride of in_proj (elements); q|k|v at column 0
    int64_t db_ts = 0;  // row stride of decay_beta (elements); decay[Hv] | beta_logits[Hv*nh]
    int64_t channels() const { return Hk * Dk + Hk * nh * Dk + Hv * nh * Dv; }
};

// Causal depthwise conv1d + silu on q|k|v and decay/beta gate computation.
void gdp_front(const void *in_proj, const void *decay_beta, const GdpFrontShape &s, const float *conv_w,
               const void *conv_state_in, void *conv_state_out, bool reset_state, const float *A_log,
               const float *dt_bias, void *qkv_out, float *beta, float *g, Act act, hipStream_t stream);

// Fused fwht128_out(y_rot, sv) + gdp_front for T <= 16: writes qkv_out[T, C] and z_out[T, in_ts] (cols C..in_ts).
void gdp_front_from_ht4(const float *y_rot, const float *sv, void *z_out, const void *decay_beta,
                        const GdpFrontShape &s, const float *conv_w, const void *conv_state_in, void *conv_state_out,
                        bool reset_state, const float *A_log, const float *dt_bias, void *qkv_out, float *beta,
                        float *g, Act act, hipStream_t stream, bool write_all_proj = false);

enum class GdpPath { Auto, PerToken, Chunked };

// Prefill precision for Mistral 5 GDP layers (config gdp-precision):
//   Exact - sequential FP32 Householder-3 scan (gdp_fused_scan).
//   HalfU - chunked WY/UT WMMA (BT=10 -> 32 steps, 8 waves, 0 spills) with F16 hi+lo on U / PU / K~^T U.
//   Half  - same WY/UT WMMA with single F16 products (faster, ~1.83x vs sequential scan).
enum class GdpPrecision { Exact, HalfU, Half };

// Strip length (multiple of BT=10 and 16) so gdp_front -> gdp_wy_wmma_prefill -> norm_rot stays resident in 32 MiB MALL.
constexpr int64_t kGdpWyStripTokens = 480;
// A remainder of up to this many tokens joins the strip before it. The 10-token blocks keep their borders.
constexpr int64_t kGdpWyStripTail = 32;

// Householder-3 Gated DeltaProduct chunked WY/UT WMMA prefill (BF16 qkv [T, C], beta [T, Hv, 3] F32, g [T, Hv] F32).
// Outputs pre-norm y_out [T, Hv, Dv] BF16 and updates state_in/state_out [Hv, Dv, Dk] F32 (in-place supported).
void gdp_wy_wmma_prefill(const void *qkv, int64_t qkv_ts, const float *beta, const float *g,
                         const float *state_in, float *state_out, void *out_raw, int64_t T, int64_t Hk, int64_t Hv,
                         bool reset_state, bool half_u, hipStream_t stream);

// Householder-3 Gated DeltaProduct recurrence:
//   qkv [T, C] (q[Hk,Dk] | k[Hk,nh,Dk] | v[Hv,nh,Dv]), beta [T, Hv, nh] F32, g [T, Hv] F32
//   state_in / state_out [Hv, Dv, Dk] F32 -> out [T, Hv, Dv]
void gdp_delta_rule(const void *qkv, const float *beta, const float *g, int64_t T, int64_t Hk, int64_t Dk, int64_t Hv,
                    int64_t Dv, int64_t nh, const float *state_in, float *state_out, bool reset_state, void *out,
                    Act act, hipStream_t stream, GdpPath path = GdpPath::Auto);

constexpr int kMaxGdpBatch = 16;

struct GdpFrontHt4Run {
    const float *y_rot = nullptr;
    void *z_out = nullptr;
    const void *decay_beta = nullptr;
    const void *conv_state_in = nullptr;
    void *conv_state_out = nullptr;
    void *qkv_out = nullptr;
    float *beta = nullptr;
    float *g = nullptr;
    int64_t T = 0;
    bool reset_state = false;
    bool write_all_proj = false;
};

void gdp_front_from_ht4_batch(const GdpFrontHt4Run *runs, int n_runs, const float *sv, const GdpFrontShape &shape,
                              const float *conv_w, const float *A_log, const float *dt_bias, Act act,
                              hipStream_t stream);

struct GdpDeltaRun {
    const void *qkv = nullptr;
    const float *beta = nullptr;
    const float *g = nullptr;
    const float *state_in = nullptr;
    float *state_out = nullptr;
    void *out = nullptr;
    int64_t T = 0;
    bool reset_state = false;
};

void gdp_delta_rule_batch(const GdpDeltaRun *runs, int n_runs, int64_t Hk, int64_t Dk, int64_t Hv, int64_t Dv,
                          int64_t nh, Act act, hipStream_t stream);

// Single-launch register-resident prefill GDP: conv1d+silu + decay/beta + L2-norm + Householder-3 scan + gated RMSNorm.
// Supports in-place conv_state_in == conv_state_out and state_in == state_out; state layout is [Hv, Dv, Dk].
void gdp_fused_scan(const void *in_proj, const void *decay_beta, const GdpFrontShape &s, const float *conv_w,
                    const void *conv_state_in, void *conv_state_out, bool reset_state, const float *A_log,
                    const float *dt_bias, const float *state_in, float *state_out, const float *o_norm_w,
                    void *y_out, float eps, Act act, hipStream_t stream);

// Fast two-pass MALL-resident exact FP32 Householder-3 prefill scan for one strip [t_off, t_off + nt) of T_total.
// Requires Act::BF16, Hk == Hv, Dk == 128, Dv == 64, nh == 3.
// Workspace sizes: qkv_ws >= Hv * strip_cap * 704 floats, db_ws >= Hv * strip_cap * 4 floats.
// Writes pre-norm BF16 output rows [0..nt) to out_raw; reads conv_state_in on t_off == 0, writes conv_state_out on
// t_off + nt == T_total, and updates state_in -> state_out (in-place safe).
void gdp_exact_strip_scan(const void *in_proj, const void *decay_beta, const GdpFrontShape &s, const float *conv_w,
                          const void *conv_state_in, void *conv_state_out, bool reset_state, const float *A_log,
                          const float *dt_bias, const float *state_in, float *state_out, void *out_raw, float *qkv_ws,
                          float *db_ws, int64_t t_off, int64_t nt, int64_t strip_cap, int64_t T_total,
                          hipStream_t stream);

// RMSNormGated(norm_before_gate=False, group_size=Dv, activation="silu", eps=1e-5):
//   z = out * silu(gate); y = (z * rsqrt(mean_d(z^2) + eps)) * o_norm_w
void gdp_gated_rmsnorm(const void *out_in, const void *gate, int64_t gate_ts, int64_t gate_col, const float *o_norm_w,
                       void *y_out, int64_t T, int64_t Hv, int64_t Dv, float eps, Act act, hipStream_t stream);

// Fused gdp_gated_rmsnorm + fwht128_in_f16 (requires Dv == 64, Hv % 2 == 0).
// When pack_out is true (requires T, t_off, T_total multiples of 16), emits [Hv*64/16, T_total, 16] FP16 at row t_off.
void gdp_gated_rmsnorm_fwht128_in_f16(const void *out_in, const void *gate, int64_t gate_ts, int64_t gate_col,
                                      const float *o_norm_w, const float *wo_su, uint16_t *out_rot_f16, int64_t T,
                                      int64_t Hv, int64_t Dv, float eps, Act act, hipStream_t stream,
                                      bool pack_out = false, int64_t t_off = 0, int64_t T_total = 0);

}  // namespace faf::kernels
