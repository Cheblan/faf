// Bench-only variant of the two routed-expert GEMMs for bench_prefill_ideas: the hidden tensor h lives in a ring
// of `ring_tiles` tiles (tile t uses slot t % ring_tiles). The kernel bodies are not copied: this file compiles
// kernels/moe_mxfp4.hip itself, once as it is (for the reduce launch after W2) and once with
// its kernels turned into inline device functions, which the two kernels below call with a shifted h pointer.
// ring_tiles = 0 leaves the pointer alone, so that form is the production kernel.

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/linear_q4.hpp"
#include "kernels/math_utils.hpp"
#include "kernels/moe_grouped.hpp"
#include "kernels/moe_mxfp4.hpp"
#include "kernels/wmma.hpp"

#include <algorithm>

// clang-format off
namespace faf::bench_launch { using namespace faf::kernels; }
#define kernels bench_launch
#include "kernels/moe_mxfp4.hip"
#undef kernels

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"
#pragma push_macro("__global__")
#pragma push_macro("__launch_bounds__")
#pragma push_macro("FAF_CUMODE")
#pragma push_macro("hipLaunchKernelGGL")
#undef __global__
#undef __launch_bounds__
#undef FAF_CUMODE
#undef hipLaunchKernelGGL
#define __global__ __device__ __forceinline__
#define __launch_bounds__(...)
#define FAF_CUMODE
#define hipLaunchKernelGGL(...) ((void)0)  // the launchers of this copy are never called
namespace faf::bench_body { using namespace faf::kernels; }
#define kernels bench_body
#include "kernels/moe_mxfp4.hip"
#undef kernels
#pragma pop_macro("hipLaunchKernelGGL")
#pragma pop_macro("FAF_CUMODE")
#pragma pop_macro("__launch_bounds__")
#pragma pop_macro("__global__")
#pragma clang diagnostic pop
// clang-format on

namespace faf::bench {

using namespace faf::kernels;

namespace {

// Rows between the h address the production kernel computes for this tile (tile_s0) and its ring slot.
__device__ __forceinline__ int64_t ring_shift(const int32_t *ws, int64_t S, int64_t E, int ring_tiles) {
    if (ring_tiles == 0) return 0;
    const int64_t wt = static_cast<int64_t>(blockIdx.y);
    int32_t n_tiles = 0, eid = 0, tile_s0 = 0, rows = 0;
    bench_body::read_grouped_tile<128>(ws, S, E, wt, n_tiles, eid, tile_s0, rows);
    if (wt >= n_tiles) return 0;
    return static_cast<int64_t>(static_cast<int>(wt) % ring_tiles) * 128 - tile_s0;
}

__launch_bounds__(256) FAF_CUMODE __global__
void ring_w1_kernel(const uint16_t *__restrict__ x, const uint8_t *__restrict__ w_q, const uint8_t *__restrict__ w_sc,
                    int64_t E, const int32_t *__restrict__ ws, int64_t M, int64_t A, int64_t N, int64_t K,
                    int64_t x_ld, int64_t o_ld, uint16_t *__restrict__ h, float clamp_scale, int ring_tiles) {
    bench_body::mxfp4_swz_128x128_bk64_kernel<true, float, true>(
        x, w_q, w_sc, E, ws, M, A, N, K, x_ld, o_ld, h + ring_shift(ws, M * A, E, ring_tiles) * o_ld, clamp_scale);
}

__launch_bounds__(256) FAF_CUMODE __global__
void ring_w2_kernel(const uint16_t *__restrict__ h, const uint8_t *__restrict__ w_q, const uint8_t *__restrict__ w_sc,
                    int64_t E, const int32_t *__restrict__ ws, int64_t M, int64_t A, int64_t N, int64_t K,
                    int64_t x_ld, uint16_t *__restrict__ out, int ring_tiles) {
    bench_body::mxfp4_swz_col_128x128_u4_kernel<uint16_t>(h + ring_shift(ws, M * A, E, ring_tiles) * x_ld, w_q, w_sc, E,
                                                          ws, M, A, N, K, x_ld, out);
}

unsigned wide_tiles(int64_t S, int64_t E) {
    return static_cast<unsigned>(std::min<int64_t>(S, S / kMoeWmmaWideRows + E + 2));
}

}  // namespace

// linear_mxfp4_experts_gather_clamped_relu2_grouped for BF16 and S / E >= 64.
void ring_w1(const uint16_t *x, const Mxfp4DeviceView &w1, int64_t E, const int32_t *ws, int64_t M, int64_t A,
             uint16_t *h, float clamp_scale, int64_t h_ld, int ring_tiles, hipStream_t stream) {
    const int64_t I = w1.N / E, K = w1.K, S = M * A;
    FAF_CHECK(S / E >= 64 && K % 64 == 0 && I % 128 == 0 && h_ld % 8 == 0, "ring_w1: not the production W1 path");
    hipLaunchKernelGGL(ring_w1_kernel, dim3(static_cast<unsigned>(I / 128), wide_tiles(S, E)), dim3(256), 0, stream,
                       x, w1.q, w1.scale, E, ws, M, A, I, K, K, h_ld, h, clamp_scale, ring_tiles);
    FAF_HIP_CHECK(hipGetLastError(), "ring_w1 launch");
}

// linear_mxfp4_experts_combine_grouped for a ColMajor W2, BF16 partials and S / E >= 128.
void ring_w2(const uint16_t *h, const Mxfp4DeviceView &w2, int64_t E, const int32_t *ids, const float *coef,
             const int32_t *ws, uint16_t *partial, int64_t M, int64_t A, uint16_t *y, const float *norm_w, float eps,
             int64_t h_ld, int ring_tiles, hipStream_t stream) {
    const int64_t K_out = w2.N / E, I = w2.K, S = M * A;
    FAF_CHECK(w2.layout == WeightLayout::ColMajor && S / E >= 128 && K_out % 128 == 0 && I % 64 == 0 && h_ld % 8 == 0,
              "ring_w2: not the production W2 path");
    hipLaunchKernelGGL(ring_w2_kernel, dim3(static_cast<unsigned>(K_out / 128), wide_tiles(S, E)), dim3(256), 0, stream,
                       h, w2.q, w2.scale, E, ws, M, A, K_out, I, h_ld, partial, ring_tiles);
    bench_launch::launch_mxfp4_combine_reduce_t<uint16_t, uint16_t>(partial, ids, coef, E, M, A, K_out, y, norm_w, eps,
                                                                    stream);
    FAF_HIP_CHECK(hipGetLastError(), "ring_w2 launch");
}

}  // namespace faf::bench
