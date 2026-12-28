#pragma once

// Native HT3 (3.00 bpw 16x16 tail-biting Hadamard trellis) MoE kernels for Mistral 5
// (clamped squared-ReLU activation, no gate matrix w3, optional fused moe_expert_norm + y_packed_f16).
//
// Mirrors kernels/moe_mxfp4.hpp so runtime/mistral5.cpp dispatches MXFP4 or HT3 experts per block:
//   - Decode / small-batch verify (M = 1 and M = 2..32 dedup): 0-ULP bit-identical across M <= 16
//     (exact same K-tile order and wave reduction), fused W1 epilogue (FWHT-128 * w1.sv -> clamped_relu2
//     -> * w2.su -> FWHT-128 -> F16), and fused W2 register-FWHT + weighted combine + RMSNorm.
//   - Prefill / multi-token grouped WMMA (M >= 33): shares moe_group_routes ws, 4-tile 3x128B coalesced
//     loads, BM=64 BN=128 BK=32 (15,360 B LDS, 50% occupancy), fused W1/W2 FWHT epilogues, and optional
//     y_packed_f16 emission for downstream moe_up_proj.

#include "kernels/moe_grouped.hpp"
#include "kernels/types.hpp"

#include "common/hip_runtime.hpp"

#include <cstddef>
#include <cstdint>

namespace faf::kernels {

struct Ht3ExpertsView {
    const uint8_t *q = nullptr;   // [E, N/16, K/16, 96] bytes (24 u32/tile), 16-byte aligned
    const float *su = nullptr;    // [E, K] FP32 (or [K] if !su_per_expert), 16-byte aligned
    const float *sv = nullptr;    // [E, N] FP32, 16-byte aligned
    int64_t E = 0;                // number of stacked experts (> 0)
    int64_t N = 0;                // per-expert output rows (multiple of 128)
    int64_t K = 0;                // per-expert input cols (multiple of 128)
    bool su_per_expert = true;    // false when all E rows of su are identical (1 FWHT/token on W1 input)
};

// Grow-only scratch owned by Mistral5Session (separate from Ht4Scratch so LaunchLanes overlap never aliases).
struct Ht3MoeScratch {
    uint16_t *x_f16 = nullptr;
    float *y_f32 = nullptr;
    int64_t x_cap = 0, y_cap = 0;
    void ensure_x(int64_t n);
    void ensure_y(int64_t n);
    Ht3MoeScratch() = default;
    Ht3MoeScratch(const Ht3MoeScratch &) = delete;
    Ht3MoeScratch &operator=(const Ht3MoeScratch &) = delete;
    ~Ht3MoeScratch() { free_all(); }
    void free_all();
};

// ============================================================================
// Decode & small-batch (M = 1 and M = 2..32 dedup, 0-ULP bit-identical)
// ============================================================================

// Gather + clamped squared-ReLU (+ optional fused downstream W2 su FWHT-128 -> F16 when w2_su != nullptr
// or force_h_rot_f16 is true). When h is written rotated F16, h holds uint16_t [M, A, I].
void linear_ht3_experts_gather_clamped_relu2(const void *x, const Ht3ExpertsView &w1, const int32_t *ids, int64_t M,
                                             int64_t A, void *h, float clamp_scale, Act act, Ht3MoeScratch &sc,
                                             uint32_t *err, hipStream_t stream, const float *w2_su = nullptr,
                                             bool w2_su_per_expert = true, bool force_h_rot_f16 = false);

void linear_ht3_experts_gather_clamped_relu2_dedup(const void *x, const Ht3ExpertsView &w1, const int32_t *ids,
                                                   const void *ws, size_t ws_bytes, int64_t M, int64_t A, void *h,
                                                   float clamp_scale, Act act, Ht3MoeScratch &sc, uint32_t *err,
                                                   hipStream_t stream, const float *w2_su = nullptr,
                                                   bool w2_su_per_expert = true, bool force_h_rot_f16 = false);

// Weighted second projection & combine (partial holds at least M * A * K_out floats).
// When h_is_rot_f16 is true, h already holds F16 H_128(h_raw * w2.su) written by gather_clamped_relu2.
void linear_ht3_experts_combine(const void *h, const Ht3ExpertsView &w2, const int32_t *ids, const float *coef,
                                int64_t M, int64_t A, void *y, Act act, Ht3MoeScratch &sc, float *partial,
                                uint32_t *err, hipStream_t stream, const float *norm_w = nullptr,
                                float norm_eps = 1e-6f, bool h_is_rot_f16 = false);

void linear_ht3_experts_combine_dedup(const void *h, const Ht3ExpertsView &w2, const int32_t *ids, const float *coef,
                                      const void *ws, size_t ws_bytes, float *partial, int64_t M, int64_t A, void *y,
                                      Act act, Ht3MoeScratch &sc, uint32_t *err, hipStream_t stream,
                                      const float *norm_w = nullptr, float norm_eps = 1e-6f,
                                      bool h_is_rot_f16 = false);

// ============================================================================
// Grouped WMMA prefill / multi-token (reuses moe_group_routes ws)
// ============================================================================

// Writes h in grouped slot order (s_idx = tile_s0 + r, row stride h_ld >= I).
// When w2_su != nullptr || force_h_rot_f16, fuses * w2_su -> FWHT-128 -> F16 directly into h.
void linear_ht3_experts_gather_clamped_relu2_grouped(const void *x, const Ht3ExpertsView &w1, const void *ws,
                                                     size_t ws_bytes, int64_t M, int64_t A, void *h, float clamp_scale,
                                                     Act act, Ht3MoeScratch &sc, hipStream_t stream, int64_t h_ld = 0,
                                                     const float *w2_su = nullptr, bool w2_su_per_expert = true,
                                                     bool force_h_rot_f16 = false);

// Reads h in grouped slot order (stride h_ld >= K). When y_packed_f16 != nullptr (requires act == BF16,
// norm_w != nullptr, K_out <= 2048), emits BF16->FP16 RTZ packed [K_out/16, R_pad, 16]; y may be nullptr.
void linear_ht3_experts_combine_grouped(const void *h, const Ht3ExpertsView &w2, const int32_t *ids, const float *coef,
                                        const void *ws, size_t ws_bytes, float *partial, int64_t M, int64_t A, void *y,
                                        Act act, Ht3MoeScratch &sc, hipStream_t stream, const float *norm_w = nullptr,
                                        float norm_eps = 1e-6f, int64_t h_ld = 0, bool bf16_partial = false,
                                        uint16_t *y_packed_f16 = nullptr, bool h_is_rot_f16 = false);

}  // namespace faf::kernels
