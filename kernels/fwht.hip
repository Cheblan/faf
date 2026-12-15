#include "kernels/fwht.hpp"
#include "kernels/fwht_device.hpp"
#include "kernels/ht4_device.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"

#include <cstdint>

namespace strix::kernels {

namespace {

constexpr int kFwhtWaves = 4;
constexpr int kFwhtThreads = kFwhtWaves * 32;
constexpr int64_t kMaxGridY = 65535;

template <typename InT>
__device__ __forceinline__ void fwht_load4_scale_rot_f16(const InT *xp, const float *su_row, int64_t col0, int lane,
                                                         uint16_t *dst) {
    float v0, v1, v2, v3;
    if constexpr (sizeof(InT) == 2) {
        const uint2 raw = *reinterpret_cast<const uint2 *>(xp + col0);
        v0 = fwht_bf16_to_f32((uint16_t)(raw.x & 0xFFFFu));
        v1 = fwht_bf16_to_f32((uint16_t)(raw.x >> 16));
        v2 = fwht_bf16_to_f32((uint16_t)(raw.y & 0xFFFFu));
        v3 = fwht_bf16_to_f32((uint16_t)(raw.y >> 16));
    } else {
        const float4 raw = *reinterpret_cast<const float4 *>(xp + col0);
        v0 = raw.x;
        v1 = raw.y;
        v2 = raw.z;
        v3 = raw.w;
    }

    if (su_row != nullptr) {
        const float4 s = *reinterpret_cast<const float4 *>(su_row + col0);
        v0 *= s.x;
        v1 *= s.y;
        v2 *= s.z;
        v3 *= s.w;
    }

    fwht128_wave(v0, v1, v2, v3, lane);

    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;

    uint2 out;
    out.x = (uint32_t)fwht_f32_to_f16(v0) | ((uint32_t)fwht_f32_to_f16(v1) << 16);
    out.y = (uint32_t)fwht_f32_to_f16(v2) | ((uint32_t)fwht_f32_to_f16(v3) << 16);
    *reinterpret_cast<uint2 *>(dst + col0) = out;
}

template <typename OutT>
__device__ __forceinline__ void fwht_store4(OutT *yp, float v0, float v1, float v2, float v3) {
    if constexpr (sizeof(OutT) == 2) {
        uint2 out;
        out.x = (uint32_t)fwht_f32_to_bf16(v0) | ((uint32_t)fwht_f32_to_bf16(v1) << 16);
        out.y = (uint32_t)fwht_f32_to_bf16(v2) | ((uint32_t)fwht_f32_to_bf16(v3) << 16);
        *reinterpret_cast<uint2 *>(yp) = out;
    } else {
        *reinterpret_cast<float4 *>(yp) = make_float4(v0, v1, v2, v3);
    }
}

template <typename InT>
__global__ void __launch_bounds__(kFwhtThreads, 4)
    fwht128_in_f16_kernel(const InT *__restrict__ x, const float *__restrict__ su, uint16_t *__restrict__ x_rot_f16,
                          int64_t M, int64_t K) {
    const int64_t blk = (int64_t)blockIdx.x * kFwhtWaves + (int64_t)(threadIdx.x >> 5);
    if (blk * kFwhtBlockElems >= K) return;
    const int lane = (int)(threadIdx.x & 31);
    const int64_t col0 = blk * kFwhtBlockElems + (int64_t)lane * 4;
    for (int64_t m = (int64_t)blockIdx.y; m < M; m += (int64_t)gridDim.y) {
        fwht_load4_scale_rot_f16(x + m * K, su, col0, lane, x_rot_f16 + m * K);
    }
}

template <typename OutT>
__global__ void __launch_bounds__(kFwhtThreads, 4)
    fwht128_out_kernel(const float *__restrict__ y_rot, const float *__restrict__ sv, OutT *__restrict__ y, int64_t M,
                       int64_t N) {
    const int64_t blk = (int64_t)blockIdx.x * kFwhtWaves + (int64_t)(threadIdx.x >> 5);
    if (blk * kFwhtBlockElems >= N) return;
    const int lane = (int)(threadIdx.x & 31);
    const int64_t col0 = blk * kFwhtBlockElems + (int64_t)lane * 4;
    for (int64_t m = (int64_t)blockIdx.y; m < M; m += (int64_t)gridDim.y) {
        const float4 raw = *reinterpret_cast<const float4 *>(y_rot + m * N + col0);
        float v0 = raw.x, v1 = raw.y, v2 = raw.z, v3 = raw.w;
        fwht128_wave(v0, v1, v2, v3, lane);
        v0 *= kInvSqrt128;
        v1 *= kInvSqrt128;
        v2 *= kInvSqrt128;
        v3 *= kInvSqrt128;
        if (sv != nullptr) {
            const float4 s = *reinterpret_cast<const float4 *>(sv + col0);
            v0 *= s.x;
            v1 *= s.y;
            v2 *= s.z;
            v3 *= s.w;
        }
        fwht_store4(y + m * N + col0, v0, v1, v2, v3);
    }
}

}  // namespace

void fwht128_in_f16(const void *x, const float *su, uint16_t *x_rot_f16, int64_t M, int64_t K, Act act,
                    hipStream_t stream) {
    STRIX_CHECK(K > 0 && (K % 128) == 0, "fwht128_in_f16: K must be positive and a multiple of 128");
    STRIX_CHECK(act == Act::BF16 || act == Act::F32, "fwht128_in_f16: unsupported act ", (int)act);
    if (M <= 0) return;
    ht4_check_aligned16("fwht128_in_f16", "x", x);
    ht4_check_aligned16("fwht128_in_f16", "x_rot_f16", x_rot_f16);
    if (su != nullptr) ht4_check_aligned16("fwht128_in_f16", "su", su);
    const int64_t es = act == Act::BF16 ? 2 : 4;
    ht4_check_no_overlap("fwht128_in_f16", "x_rot_f16", x_rot_f16, M * K * 2, "x", x, M * K * es);

    const int64_t blocks = K / kFwhtBlockElems;
    const dim3 grid((unsigned int)((blocks + kFwhtWaves - 1) / kFwhtWaves),
                    (unsigned int)(M < kMaxGridY ? M : kMaxGridY));
    const dim3 block(kFwhtThreads);
    if (act == Act::BF16) {
        hipLaunchKernelGGL(fwht128_in_f16_kernel<uint16_t>, grid, block, 0, stream,
                           static_cast<const uint16_t *>(x), su, x_rot_f16, M, K);
    } else {
        hipLaunchKernelGGL(fwht128_in_f16_kernel<float>, grid, block, 0, stream, static_cast<const float *>(x), su,
                           x_rot_f16, M, K);
    }
    STRIX_HIP_CHECK_LAUNCH("fwht128_in_f16 ", act_name(act), " M=", M, " K=", K);
}

void fwht128_out(const float *y_rot, const float *sv, void *y, int64_t M, int64_t N, Act out_act, hipStream_t stream) {
    STRIX_CHECK(N > 0 && (N % 128) == 0, "fwht128_out: N must be positive and a multiple of 128");
    STRIX_CHECK(out_act == Act::BF16 || out_act == Act::F32, "fwht128_out: unsupported out_act ", (int)out_act);
    if (M <= 0) return;
    ht4_check_aligned16("fwht128_out", "y_rot", y_rot);
    ht4_check_aligned16("fwht128_out", "y", y);
    if (sv != nullptr) ht4_check_aligned16("fwht128_out", "sv", sv);
    const int64_t es = out_act == Act::BF16 ? 2 : 4;
    ht4_check_no_overlap("fwht128_out", "y", y, M * N * es, "y_rot", y_rot, M * N * 4);

    const int64_t blocks = N / kFwhtBlockElems;
    const dim3 grid((unsigned int)((blocks + kFwhtWaves - 1) / kFwhtWaves),
                    (unsigned int)(M < kMaxGridY ? M : kMaxGridY));
    const dim3 block(kFwhtThreads);
    if (out_act == Act::BF16) {
        hipLaunchKernelGGL(fwht128_out_kernel<uint16_t>, grid, block, 0, stream, y_rot, sv,
                           static_cast<uint16_t *>(y), M, N);
    } else {
        hipLaunchKernelGGL(fwht128_out_kernel<float>, grid, block, 0, stream, y_rot, sv, static_cast<float *>(y), M,
                           N);
    }
    STRIX_HIP_CHECK_LAUNCH("fwht128_out ", act_name(out_act), " M=", M, " N=", N);
}

}  // namespace strix::kernels
