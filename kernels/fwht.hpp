#pragma once

// Block-128 Fast Walsh-Hadamard Transform (FWHT-128) and fused QTIP epilogue transforms.
// Normalized orthogonal transform: H_128 / sqrt(128) (so H * H = I).
// Register + Wave32 shuffle only (0 bytes LDS, 0 register spills).

#include "kernels/types.hpp"

#include "common/hip_runtime.hpp"

#include <cstdint>

namespace strix::kernels {

// Input rotation + FP16 conversion:
//   x_rot_f16[m, :] = f16( (1/sqrt(128)) * H_128 * (x[m, :] * su[:]) )
// Requires: K % 128 == 0; x [M, K] in Act::BF16 or Act::F32 (16-byte aligned); su [K] FP32 (or nullptr for 1.0);
// x_rot_f16 [M, K] IEEE FP16 bits (16-byte aligned).
void fwht128_in_f16(const void *x, const float *su, uint16_t *x_rot_f16, int64_t M, int64_t K, Act act,
                    hipStream_t stream);

// Output inverse rotation + scale + activation conversion:
//   y[m, :] = sv[:] * ( (1/sqrt(128)) * H_128 * y_rot[m, :] )
// Requires: N % 128 == 0; y_rot [M, N] FP32; sv [N] FP32 (or nullptr for 1.0);
// y [M, N] in Act::BF16 or Act::F32 (16-byte aligned).
void fwht128_out(const float *y_rot, const float *sv, void *y, int64_t M, int64_t N, Act out_act, hipStream_t stream);

}  // namespace strix::kernels
