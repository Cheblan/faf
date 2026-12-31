#pragma once

// Multi-token (prefill) Q4 / Q5 / Q6 / Q8 linear on the gfx11 matrix units: y[M, N] = x[M, K] * deq(W)^T, W row-major in
// formats/q4 / q5 / q6 / q8. A lower-precision path (kernels/wmma_gemm.hpp for the exact
// numerics): x rounded to BF16, the weights exact (raw codes on the matrix units, each group's scale and
// min applied in FP32), FP32 accumulation, y rounded once to its dtype - the prefill default (PrefillMath).
// Tiles of 64 rows of x x 128 rows of W, K in steps of 64 (so K % 64 == 0: every K of the target is).

#include "kernels/types.hpp"
#include "runtime/q4_device.hpp"
#include "runtime/q5_device.hpp"
#include "runtime/q6_device.hpp"
#include "runtime/q8_device.hpp"

#include "common/hip_runtime.hpp"

#include <cstdint>

namespace faf::kernels {

// Pack x[M, K] (BF16 or F32, 16-byte aligned) into [K / 16][R_pad][16] F16 (uint16_t),
// R_pad = (M + 15) & ~15, zero-padding tail rows [M, R_pad).
void linear_pack_x_f16(const void *x, uint16_t *x_packed, int64_t M, int64_t K, Act act, hipStream_t stream);

// Packed-activation WMMA linear (reads x_packed produced by linear_pack_x_f16).
// Optional expand_ws (e.g. 24 MiB MALL-resident scratch) enables strip-expand-to-FP16 + 4x4 reg WMMA for M >= 512.
void linear_q4_wmma_packed(const uint16_t *x_packed, const Q4DeviceView &w, void *y, int64_t M, Act out_act,
                           hipStream_t stream, uint16_t *expand_ws = nullptr, size_t expand_ws_bytes = 0);
void linear_q5_wmma_packed(const uint16_t *x_packed, const Q5DeviceView &w, void *y, int64_t M, Act out_act,
                           hipStream_t stream, uint16_t *expand_ws = nullptr, size_t expand_ws_bytes = 0);
void linear_q6_wmma_packed(const uint16_t *x_packed, const Q6DeviceView &w, void *y, int64_t M, Act out_act,
                           hipStream_t stream, uint16_t *expand_ws = nullptr, size_t expand_ws_bytes = 0);
void linear_q8_wmma_packed(const uint16_t *x_packed, const Q8DeviceView &w, void *y, int64_t M, Act out_act,
                           hipStream_t stream, uint16_t *expand_ws = nullptr, size_t expand_ws_bytes = 0);
// Fused Q8 Panel16 G64 packed-activation WMMA -> BF16 clamped_relu2 -> F16 x_packed [N/16][R_pad][16].
// Eliminates separate clamped_relu2 and linear_pack_x_f16 passes between dense/shared w1 and w2.
void linear_q8_wmma_packed_relu2_pack_f16(const uint16_t *x_packed_in, const Q8DeviceView &w, uint16_t *x_packed_out,
                                          int64_t M, float clamp_scale, hipStream_t stream,
                                          uint16_t *expand_ws = nullptr, size_t expand_ws_bytes = 0);

// x 16-byte aligned; y must not overlap x. out_act == act, or BF16 x -> F32 y.
void linear_q4_wmma(const void *x, const Q4DeviceView &w, void *y, int64_t M, Act act, Act out_act, hipStream_t stream);
void linear_q5_wmma(const void *x, const Q5DeviceView &w, void *y, int64_t M, Act act, Act out_act, hipStream_t stream);
void linear_q6_wmma(const void *x, const Q6DeviceView &w, void *y, int64_t M, Act act, Act out_act, hipStream_t stream);
void linear_q8_wmma(const void *x, const Q8DeviceView &w, void *y, int64_t M, Act act, Act out_act, hipStream_t stream);

// Fused GDN in_proj epilogue (BF16 -> BF16, BMT = BN = 128, 0-ULP):
// For column blocks with n0 < conv_c (conv_c % 128 == 0), runs causal depthwise conv4 + SiLU on
// rows r = 3..rows_x-1 directly out of tiles_lds with coalesced uint4 writes to qkv_out, and saves
// first-3 / last-3 raw rows of each 128-token tile to halo[tile * 6 + slot] for gdn_front_halo().
// Blocks with n0 >= conv_c write raw z/b/a rows to gp_out at stride N.
// Returns true if launched, false if fallback to standard linear + gdn_front is required (e.g. G=32 on Q5/Q6).
struct GdnPrepEpi {
    const float *conv_w = nullptr;   // [conv_c, 4] FP32
    uint16_t *qkv_out = nullptr;     // [M, conv_c] BF16
    uint16_t *halo = nullptr;        // [ceil(M/128) * 6, conv_c] BF16
    int64_t conv_c = 0;              // multiple of 128
    uint16_t *x_packed = nullptr;    // optional [K/16][R_pad][16] F16 scratch for strip-expand fast path
    uint16_t *expand_ws = nullptr;   // optional MALL-resident F16 weight strip scratch
    size_t expand_ws_bytes = 0;
    bool x_packed_ready = false;     // true when x_packed already holds packed F16 x (skips linear_pack_x_f16)
};
bool try_linear_q4_wmma_gdn_prep(const void *x, const Q4DeviceView &w, void *gp_out, int64_t M, const GdnPrepEpi &epi, hipStream_t stream);
bool try_linear_q5_wmma_gdn_prep(const void *x, const Q5DeviceView &w, void *gp_out, int64_t M, const GdnPrepEpi &epi, hipStream_t stream);
bool try_linear_q6_wmma_gdn_prep(const void *x, const Q6DeviceView &w, void *gp_out, int64_t M, const GdnPrepEpi &epi, hipStream_t stream);
bool try_linear_q8_wmma_gdn_prep(const void *x, const Q8DeviceView &w, void *gp_out, int64_t M, const GdnPrepEpi &epi, hipStream_t stream);
// BF16 weights W [N, K] (row-major, 16-byte aligned rows: K % 64 == 0): y = bf16(x) * W^T, FP32 accumulation - the
// products are exact, only the summation order differs from linear_bf16w (the router: logits FP32).
void linear_bf16w_wmma(const void *x, const uint16_t *w, void *y, int64_t M, int64_t N, int64_t K, Act act, Act out_act,
                       hipStream_t stream, bool gelu = false);

}  // namespace faf::kernels
