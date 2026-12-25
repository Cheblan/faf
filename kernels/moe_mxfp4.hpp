#pragma once

// Native OCP MXFP4 MoE kernels for Mistral 5 (clamped squared-ReLU, no gate matrix w3).

#include "kernels/types.hpp"
#include "runtime/mxfp4_device.hpp"

#include "common/hip_runtime.hpp"

#include <cstddef>
#include <cstdint>

namespace faf::kernels {

// Decode / small-batch gathered first projection + clamped squared-ReLU:
//   x [M, K], w1 [E * I, K] MXFP4 (group_size=32), ids [M, A] -> h [M, A, I]
//   h[m, a, n] = relu(clamp_scale * tanh((x[m] . w1[ids[m,a], n]) / clamp_scale))^2
void linear_mxfp4_experts_gather_clamped_relu2(const void *x, const Mxfp4DeviceView &w1, int64_t E,
                                               const int32_t *ids, int64_t M, int64_t A, void *h,
                                               float clamp_scale, Act act, hipStream_t stream);

// Small-T (M <= 8) deduplicated gather + clamped squared-ReLU (uses moe_dedup_small workspace):
void linear_mxfp4_experts_gather_clamped_relu2_dedup(const void *x, const Mxfp4DeviceView &w1, int64_t E,
                                                     const void *ws, size_t ws_bytes, int64_t M, int64_t A, void *h,
                                                     float clamp_scale, Act act, hipStream_t stream);

// Decode / small-batch weighted second projection & combine:
//   h [M, A, I], w2 [E * K_out, I] MXFP4 (group_size=32), ids [M, A], coef [M, A] F32 -> y [M, K_out]
//   If partial != nullptr (at least M * A * K_out floats), runs a 2-stage parallel combine across M*A slots.
void linear_mxfp4_experts_combine(const void *h, const Mxfp4DeviceView &w2, int64_t E, const int32_t *ids,
                                  const float *coef, int64_t M, int64_t A, void *y, Act act, hipStream_t stream,
                                  float *partial = nullptr, const float *norm_w = nullptr, float norm_eps = 1e-6f);

// Small-T (M <= 8) deduplicated weighted second projection & combine (uses moe_dedup_small workspace + partial):
void linear_mxfp4_experts_combine_dedup(const void *h, const Mxfp4DeviceView &w2, int64_t E, const int32_t *ids,
                                        const float *coef, const void *ws, size_t ws_bytes, float *partial, int64_t M,
                                        int64_t A, void *y, Act act, hipStream_t stream,
                                        const float *norm_w = nullptr, float norm_eps = 1e-6f);

// Prefill / multi-token grouped WMMA first projection + clamped squared-ReLU (uses moe_group_routes workspace).
// Writes h in grouped slot order (s_idx = tile_s0 + r) for linear consumption by combine_grouped.
// If x_grouped != nullptr (at least M * A * K elements), pre-gathers x once linearly before w1.
void linear_mxfp4_experts_gather_clamped_relu2_grouped(const void *x, const Mxfp4DeviceView &w1, int64_t E,
                                                       const void *ws, size_t ws_bytes, int64_t M, int64_t A,
                                                       void *h, float clamp_scale, Act act, hipStream_t stream,
                                                       void *x_grouped = nullptr, int64_t h_ld = 0);

// Prefill / multi-token grouped WMMA second projection & combine (partial must hold at least M * A * K_out floats).
// Reads h in grouped slot order written by gather_clamped_relu2_grouped.
// When y_packed_f16 != nullptr (requires act == BF16, norm_w != nullptr, K_out <= 2048), also emits exact
// BF16->FP16 RTZ packed [K_out/16, R_pad, 16] (R_pad = (M+15)&~15); y may be nullptr to skip BF16 DRAM write.
void linear_mxfp4_experts_combine_grouped(const void *h, const Mxfp4DeviceView &w2, int64_t E, const int32_t *ids,
                                          const float *coef, const void *ws, size_t ws_bytes, float *partial,
                                          int64_t M, int64_t A, void *y, Act act, hipStream_t stream,
                                          const float *norm_w = nullptr, float norm_eps = 1e-6f, int64_t h_ld = 0,
                                          bool bf16_partial = false, uint16_t *y_packed_f16 = nullptr);

// Tile-channel sparse-K workspace for prefill BF16 MXFP4 MoE (S / E >= 128, I % 128 == 0, N % 128 == 0).
struct Mxfp4SparseTcView {
    uint16_t *h_tc = nullptr;      // [max_tiles, I, 128] BF16 (only live channels written by W1)
    uint32_t *live_mask = nullptr; // [max_tiles, I / 32] bitmask emitted by W1 epilogue (MALL-resident)
    uint16_t *live_k = nullptr;    // [max_tiles, I] strictly ascending live channel indices
    int32_t *n_live = nullptr;     // [max_tiles] live channel count per tile
    int64_t max_tiles = 0;         // S / 128 + E + 2
    int64_t I = 0;
    int32_t dense_thr = 0;         // 0 = always sparse; >0 = use dense k index when n_live >= dense_thr
};

void linear_mxfp4_experts_gather_clamped_relu2_grouped_sparse_tc(const void *x, const Mxfp4DeviceView &w1, int64_t E,
                                                                 const void *ws, size_t ws_bytes, int64_t M, int64_t A,
                                                                 const Mxfp4SparseTcView &tc, float clamp_scale,
                                                                 Act act, hipStream_t stream,
                                                                 void *x_grouped = nullptr);

void linear_mxfp4_experts_combine_grouped_sparse_tc(const Mxfp4SparseTcView &tc, const Mxfp4DeviceView &w2, int64_t E,
                                                    const int32_t *ids, const float *coef, const void *ws,
                                                    size_t ws_bytes, float *partial, int64_t M, int64_t A, void *y,
                                                    Act act, hipStream_t stream, const float *norm_w = nullptr,
                                                    float norm_eps = 1e-6f, uint16_t *y_packed_f16 = nullptr);

// Transpose row-major MXFP4 expert tensor [E, K_out, I] into column-major layout by single input neuron k:
//   q_out[(eid * I + k) * (K_out/2) + j]  (low nibble = 2*j, high nibble = 2*j+1)
//   sc_out[(eid * (I/32) + b) * K_out + n] = sc_in[(eid * K_out + n) * (I/32) + b]
// Requires K_out % 2 == 0 and I % 32 == 0. Buffers q_out/sc_out must not alias q_in/sc_in.
void repack_mxfp4_to_col_major(const uint8_t *q_in, const uint8_t *sc_in, uint8_t *q_out, uint8_t *sc_out,
                               int64_t E, int64_t K_out, int64_t I, hipStream_t stream);

}  // namespace faf::kernels
