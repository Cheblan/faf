#include "kernels/linear_wmma.hpp"

#include "common/hip_check.hpp"
#include "kernels/device_info.hpp"
#include "kernels/wmma_gemm.hpp"
#include "kernels/math_utils.hpp"

#include <cstdint>
#include <type_traits>

namespace strix::kernels {

namespace {

constexpr int BN = 128;  // W rows per block tile (fixed); the row tile BM + wave count NT are template params
constexpr int64_t kMaxM = 65535ll * 64;

__device__ inline void store(float *p, int64_t i, float v) { p[i] = v; }
__device__ inline void store(uint16_t *p, int64_t i, float v) { p[i] = wmma_f32_to_bf16(v); }

// Tanh-form GELU, identical expression to kernels/vision.hip gelu_one(Tanh) so the fused epilogue is bit-identical
// to the separate vision_gelu kernel it replaces.
__device__ inline float gelu_tanh_f(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}


// Block tile BM x BN over NT threads as (BM/32) x (BN/32) waves of 32 x 32 (2 x 2 WMMA tiles each). BM=64/NT=256
// is the 2-blocks-per-CU occupancy pick for small N*K; BM=128/NT=512 halves the weight re-read (w traffic = M/BM * w)
// for the large-N*K ffn shapes whose weights exceed L2 - bench_dit_gemm on the LTX2 ff (11776x16384x4096):
// 128-row 16.9 vs 64-row 9.5 TFLOPS (1.78x). Same K-reduction order, so the output is bit-identical.
template <int BM, int NT, typename TX, typename TY, bool GELU = false>
__global__ void __launch_bounds__(NT)
    linear_bf16w_wmma_kernel(const TX *x, const uint16_t *w, TY *y, int64_t M, int64_t N, int64_t K) {
    static_assert(!GELU || std::is_same_v<TY, uint16_t>, "GELU epilogue requires BF16 output");
    __shared__ __attribute__((aligned(16))) uint16_t xs[BM * kWmmaLd], ws[BN * kWmmaLd];
    __shared__ int64_t xoff[BM];
    const int64_t m0 = (int64_t)blockIdx.y * BM, n0 = (int64_t)blockIdx.x * BN;
    const int rows_x = (int)(M - m0 < BM ? M - m0 : BM), rows_w = (int)(N - n0 < BN ? N - n0 : BN);
    if (threadIdx.x < BM) xoff[threadIdx.x] = (m0 + threadIdx.x) * K;
    const int wave = threadIdx.x / 32, wm = wave / 4, wn = wave % 4;
    wmma_f32x8 acc[2][2] = {};
    __syncthreads();
    // Software-pipelined as linear_wmma_kernel.
    WmmaXTile<TX, BM, 64, false, NT> xt;
    WmmaWBf16<BN, NT> wt;
    xt.fetch(x, xoff, rows_x, 0);
    wt.fetch(w, n0, rows_w, K, 0);
    for (int64_t k0 = 0; k0 < K; k0 += kWmmaKC) {
        xt.stage(xs, nullptr);
        wt.stage(ws);
        lds_barrier();
        if (k0 + kWmmaKC < K) {
            xt.fetch(x, xoff, rows_x, k0 + kWmmaKC);
            wt.fetch(w, n0, rows_w, K, k0 + kWmmaKC);
        }
        wmma_step<2, 2>(xs, ws, wm * 32, wn * 32, acc);
        lds_barrier();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int64_t m = m0 + wm * 32 + i * 16 + wmma_c_row(v), n = n0 + wn * 32 + j * 16 + threadIdx.x % 16;
                if (m < M && n < N) {
                    float val = acc[i][j][v];
                    // Fused tanh-GELU: round the accumulator to BF16 first (the separate vision_gelu kernel reads the
                    // BF16 ffv), then apply GELU - bit-identical to GEMM -> vision_gelu.
                    if (GELU) val = gelu_tanh_f(bf16_bits_to_f32(wmma_f32_to_bf16(val)));
                    store(y, m * N + n, val);
                }
            }
}


}  // namespace

void linear_bf16w_wmma(const void *x, const uint16_t *w, void *y, int64_t M, int64_t N, int64_t K, Act act, Act out_act,
                       hipStream_t stream, bool gelu) {
    const char *fn = "linear_bf16w_wmma";
    STRIX_CHECK(x != nullptr && w != nullptr && y != nullptr, fn, ": null pointer (x=", x, ", w=", (const void *)w,
                ", y=", y, ")");
    STRIX_CHECK(M >= 1 && M <= kMaxM, fn, ": M (rows of x) = ", M, ", expected 1..", kMaxM);
    STRIX_CHECK(N >= 1 && N <= 0x7fffffff, fn, ": N = ", N, ", expected 1..2^31-1");
    STRIX_CHECK(K >= kWmmaKC && K % kWmmaKC == 0 && K <= (1 << 24), fn, ": K = ", K, ", expected a multiple of ",
                kWmmaKC, " (the K step), <= 2^24");
    STRIX_CHECK(reinterpret_cast<uintptr_t>(w) % 16 == 0 && reinterpret_cast<uintptr_t>(x) % 16 == 0, fn,
                ": weights ", (const void *)w, " and x ", x, " must be 16-byte aligned");
    const size_t es = act_elem_size(fn, act), oes = act_elem_size(fn, out_act);
    STRIX_CHECK(out_act == act || (act == Act::BF16 && out_act == Act::F32), fn, ": output dtype ", act_name(out_act),
                " with input ", act_name(act), " unsupported (same dtype, or BF16 -> F32)");
    STRIX_CHECK(device_warp_size(kWmmaThreads) == 32, fn, ": needs wave32 (gfx11 WMMA)");
    STRIX_CHECK(!buffers_overlap(x, (size_t)(M * K) * es, y, (size_t)(M * N) * oes), fn, ": output y [", y,
                ", +", M * N * (int64_t)oes, " B) overlaps input x [", x, ", +", M * K * (int64_t)es, " B)");
    STRIX_CHECK(!gelu || (act == Act::BF16 && out_act == Act::BF16), fn, ": gelu epilogue requires BF16 -> BF16");
    // 128-row tile for the large-N*K ffn shapes (weights exceed L2, weight re-read dominates); 64-row otherwise
    // (2-blocks-per-CU occupancy wins at small N*K). Same threshold the vision_linear_bias dispatch uses.
    const bool wide = N * K >= (1 << 24);
    const int bm = wide ? 128 : 64, nt = wide ? 512 : kWmmaThreads;
    const dim3 grid((unsigned)((N + BN - 1) / BN), (unsigned)((M + bm - 1) / bm)), block(nt);
    if (act == Act::F32)
        wide ? linear_bf16w_wmma_kernel<128, 512, float, float>
                      <<<grid, block, 0, stream>>>(static_cast<const float *>(x), w, static_cast<float *>(y), M, N, K)
              : linear_bf16w_wmma_kernel<64, kWmmaThreads, float, float>
                        <<<grid, block, 0, stream>>>(static_cast<const float *>(x), w, static_cast<float *>(y), M, N, K);
    else if (out_act == Act::F32)
        wide ? linear_bf16w_wmma_kernel<128, 512, uint16_t, float>
                      <<<grid, block, 0, stream>>>(static_cast<const uint16_t *>(x), w, static_cast<float *>(y), M, N, K)
              : linear_bf16w_wmma_kernel<64, kWmmaThreads, uint16_t, float>
                        <<<grid, block, 0, stream>>>(static_cast<const uint16_t *>(x), w, static_cast<float *>(y), M, N, K);
    else if (gelu)
        wide ? linear_bf16w_wmma_kernel<128, 512, uint16_t, uint16_t, true>
                      <<<grid, block, 0, stream>>>(static_cast<const uint16_t *>(x), w, static_cast<uint16_t *>(y), M, N, K)
              : linear_bf16w_wmma_kernel<64, kWmmaThreads, uint16_t, uint16_t, true>
                        <<<grid, block, 0, stream>>>(static_cast<const uint16_t *>(x), w, static_cast<uint16_t *>(y), M, N, K);
    else
        wide ? linear_bf16w_wmma_kernel<128, 512, uint16_t, uint16_t>
                      <<<grid, block, 0, stream>>>(static_cast<const uint16_t *>(x), w, static_cast<uint16_t *>(y), M, N, K)
              : linear_bf16w_wmma_kernel<64, kWmmaThreads, uint16_t, uint16_t>
                        <<<grid, block, 0, stream>>>(static_cast<const uint16_t *>(x), w, static_cast<uint16_t *>(y), M, N, K);
    STRIX_HIP_CHECK_LAUNCH(fn, " ", act_name(act), "->", act_name(out_act), " M=", M, " N=", N, " K=", K);
}

}  // namespace strix::kernels
