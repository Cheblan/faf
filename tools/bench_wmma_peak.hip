// WMMA issue-rate ceiling probe: pure register-operand v_wmma_f32_16x16x16_bf16 loop, no LDS or
// memory in the hot path. Tells whether the GEMM kernels' ~31.5 TFLOPS is near the hardware
// ceiling or leaves headroom. Usage: bench_wmma_peak [iters_per_thread]
#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "kernels/wmma.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strix::kernels;

__global__ void __launch_bounds__(256) peak_kernel(int iters, float *sink) {
    wmma_bf16x16 a[4], b[4];
    wmma_f32x8 acc[4] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        wmma_u32x8 v = {(uint32_t)i, 0x3f803f80u, (uint32_t)i, 0x3f803f80u, (uint32_t)i, 0x3f803f80u, (uint32_t)i,
                        0x3f803f80u};
        a[i] = __builtin_bit_cast(wmma_bf16x16, v);
        b[i] = __builtin_bit_cast(wmma_bf16x16, v);
    }
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = wmma_bf16(a[i], b[i], acc[i]);
    }
    float s = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        for (int v = 0; v < 8; ++v) s += acc[i][v];
    if (s == 1234.5f) *sink = s;
}

int main(int argc, char **argv) {
    const int iters = (argc > 1) ? std::atoi(argv[1]) : 20000;
    hipDeviceProp_t prop {};
    STRIX_HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    const int ncu = prop.multiProcessorCount;
    float *sink;
    STRIX_HIP_CHECK(hipMalloc(&sink, 4));
    hipStream_t stream;
    STRIX_HIP_CHECK(hipStreamCreate(&stream));
    for (int i = 0; i < 3; ++i) peak_kernel<<<ncu, 256, 0, stream>>>(iters, sink);
    STRIX_HIP_CHECK(hipStreamSynchronize(stream));
    hipEvent_t e0, e1;
    STRIX_HIP_CHECK(hipEventCreate(&e0));
    STRIX_HIP_CHECK(hipEventCreate(&e1));
    STRIX_HIP_CHECK(hipEventRecord(e0, stream));
    peak_kernel<<<ncu, 256, 0, stream>>>(iters, sink);
    STRIX_HIP_CHECK(hipEventRecord(e1, stream));
    STRIX_HIP_CHECK(hipEventSynchronize(e1));
    float ms = 0;
    STRIX_HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
    const double flops = (double)ncu * 8 * iters * 4 * 8192.0;  // 8 waves/CU x 4 wmma x 2*16^3
    std::printf("CUs=%d clock=%.0f MHz iters=%d: %.3f ms -> %.1f TFLOPS bf16 wmma (issue-rate ceiling)\n", ncu,
                prop.clockRate / 1000.0, iters, ms, flops / (ms * 1e-3) / 1e12);
    return 0;
}
