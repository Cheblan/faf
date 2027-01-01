#include "kernels/linear_wmma.hpp"

#include "common/hip_check.hpp"
#include "kernels/device_info.hpp"
#include "kernels/wmma_gemm.hpp"
#include "kernels/math_utils.hpp"

#include <cstdint>
#include <type_traits>

namespace faf::kernels {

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
#if defined(__gfx1151__)
        if constexpr (sizeof(TX) == 2) {
            const int col = static_cast<int>(threadIdx.x & 15);
            const uint32_t oa = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(
                (const __attribute__((address_space(3))) void *)(xs + (wm * 32 + col) * kWmmaLd)));
            const uint32_t ob = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(
                (const __attribute__((address_space(3))) void *)(ws + (wn * 32 + col) * kWmmaLd)));
            // 3-bank A0/A1 ping-pong for BF16 WMMA 2x2 (kWmmaKC=64, kWmmaLd=72, row tile stride=2304 B):
            // C=v[4:35] (bank 0), B0/B1=v[38:53] (bank 2), A0/A1=v[57:72] (bank 1), exact kk=0,16,32,48 order (0-ULP).
            asm volatile(
                "ds_load_b128 v[57:60], %4 offset:0\n"
                "ds_load_b128 v[61:64], %4 offset:16\n"
                "ds_load_b128 v[38:41], %5 offset:0\n"
                "ds_load_b128 v[42:45], %5 offset:16\n"
                "ds_load_b128 v[46:49], %5 offset:2304\n"
                "ds_load_b128 v[50:53], %5 offset:2320\n"
                "ds_load_b128 v[65:68], %4 offset:2304\n"
                "ds_load_b128 v[69:72], %4 offset:2320\n"
                "s_waitcnt lgkmcnt(2)\n"
                "v_wmma_f32_16x16x16_bf16 v[4:11],  v[57:64], v[38:45], v[4:11]\n"
                "v_wmma_f32_16x16x16_bf16 v[12:19], v[57:64], v[46:53], v[12:19]\n"
                "s_waitcnt lgkmcnt(0)\n"
                "ds_load_b128 v[57:60], %4 offset:32\n"
                "ds_load_b128 v[61:64], %4 offset:48\n"
                "v_wmma_f32_16x16x16_bf16 v[20:27], v[65:72], v[38:45], v[20:27]\n"
                "v_wmma_f32_16x16x16_bf16 v[28:35], v[65:72], v[46:53], v[28:35]\n"
                "ds_load_b128 v[38:41], %5 offset:32\n"
                "ds_load_b128 v[42:45], %5 offset:48\n"
                "ds_load_b128 v[46:49], %5 offset:2336\n"
                "ds_load_b128 v[50:53], %5 offset:2352\n"
                "ds_load_b128 v[65:68], %4 offset:2336\n"
                "ds_load_b128 v[69:72], %4 offset:2352\n"
                "s_waitcnt lgkmcnt(2)\n"
                "v_wmma_f32_16x16x16_bf16 v[4:11],  v[57:64], v[38:45], v[4:11]\n"
                "v_wmma_f32_16x16x16_bf16 v[12:19], v[57:64], v[46:53], v[12:19]\n"
                "s_waitcnt lgkmcnt(0)\n"
                "ds_load_b128 v[57:60], %4 offset:64\n"
                "ds_load_b128 v[61:64], %4 offset:80\n"
                "v_wmma_f32_16x16x16_bf16 v[20:27], v[65:72], v[38:45], v[20:27]\n"
                "v_wmma_f32_16x16x16_bf16 v[28:35], v[65:72], v[46:53], v[28:35]\n"
                "ds_load_b128 v[38:41], %5 offset:64\n"
                "ds_load_b128 v[42:45], %5 offset:80\n"
                "ds_load_b128 v[46:49], %5 offset:2368\n"
                "ds_load_b128 v[50:53], %5 offset:2384\n"
                "ds_load_b128 v[65:68], %4 offset:2368\n"
                "ds_load_b128 v[69:72], %4 offset:2384\n"
                "s_waitcnt lgkmcnt(2)\n"
                "v_wmma_f32_16x16x16_bf16 v[4:11],  v[57:64], v[38:45], v[4:11]\n"
                "v_wmma_f32_16x16x16_bf16 v[12:19], v[57:64], v[46:53], v[12:19]\n"
                "s_waitcnt lgkmcnt(0)\n"
                "ds_load_b128 v[57:60], %4 offset:96\n"
                "ds_load_b128 v[61:64], %4 offset:112\n"
                "v_wmma_f32_16x16x16_bf16 v[20:27], v[65:72], v[38:45], v[20:27]\n"
                "v_wmma_f32_16x16x16_bf16 v[28:35], v[65:72], v[46:53], v[28:35]\n"
                "ds_load_b128 v[38:41], %5 offset:96\n"
                "ds_load_b128 v[42:45], %5 offset:112\n"
                "ds_load_b128 v[46:49], %5 offset:2400\n"
                "ds_load_b128 v[50:53], %5 offset:2416\n"
                "ds_load_b128 v[65:68], %4 offset:2400\n"
                "ds_load_b128 v[69:72], %4 offset:2416\n"
                "s_waitcnt lgkmcnt(2)\n"
                "v_wmma_f32_16x16x16_bf16 v[4:11],  v[57:64], v[38:45], v[4:11]\n"
                "v_wmma_f32_16x16x16_bf16 v[12:19], v[57:64], v[46:53], v[12:19]\n"
                "s_waitcnt lgkmcnt(0)\n"
                "v_wmma_f32_16x16x16_bf16 v[20:27], v[65:72], v[38:45], v[20:27]\n"
                "v_wmma_f32_16x16x16_bf16 v[28:35], v[65:72], v[46:53], v[28:35]\n"
                : "+{v[4:11]}"(acc[0][0]), "+{v[12:19]}"(acc[0][1]),
                  "+{v[20:27]}"(acc[1][0]), "+{v[28:35]}"(acc[1][1])
                : "v"(oa), "v"(ob)
                : "memory",
                  "v38","v39","v40","v41","v42","v43","v44","v45",
                  "v46","v47","v48","v49","v50","v51","v52","v53",
                  "v57","v58","v59","v60","v61","v62","v63","v64",
                  "v65","v66","v67","v68","v69","v70","v71","v72");
        } else
#endif
        {
            wmma_step<2, 2>(xs, ws, wm * 32, wn * 32, acc);
        }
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


template <typename TX>
__device__ inline uint32_t pack_pair_to_f16x2(uint32_t bf16_pair) {
    return __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(__uint_as_float(bf16_pair << 16),
                                                                   __uint_as_float(bf16_pair & 0xffff0000u)));
}

template <typename TX>
__global__ void __launch_bounds__(128)
    linear_pack_x_f16_kernel(const TX *__restrict__ x, uint16_t *__restrict__ x_packed, int64_t M, int64_t R_pad,
                             int64_t KB) {
    // Tile: 16 rows along M x 8 kb-blocks (128 cols) along K.
    // 128 threads: read 8 threads/row (coalesced 256B/row), transpose via 4 KiB LDS, write 16 threads/kb (coalesced 512B/kb).
    __shared__ __attribute__((aligned(16))) uint4 lds[8][16][2];
    const int64_t rb = (int64_t)blockIdx.y * 16;
    const int64_t kb0 = (int64_t)blockIdx.x * 8;
    const int tid = (int)threadIdx.x;

    const int r_in = tid >> 3;       // 0..15
    const int kb_in = tid & 7;       // 0..7
    const int64_t gr = rb + r_in;
    const int64_t gkb = kb0 + kb_in;
    if (gkb < KB) {
        if (gr < M) {
            const TX *src_row = x + gr * (KB * 16) + gkb * 16;
            if constexpr (sizeof(TX) == 2) {
                const uint4 *s = reinterpret_cast<const uint4 *>(src_row);
                const uint4 u0 = s[0], u1 = s[1];
                lds[kb_in][r_in][0] = make_uint4(pack_pair_to_f16x2<TX>(u0.x), pack_pair_to_f16x2<TX>(u0.y),
                                                 pack_pair_to_f16x2<TX>(u0.z), pack_pair_to_f16x2<TX>(u0.w));
                lds[kb_in][r_in][1] = make_uint4(pack_pair_to_f16x2<TX>(u1.x), pack_pair_to_f16x2<TX>(u1.y),
                                                 pack_pair_to_f16x2<TX>(u1.z), pack_pair_to_f16x2<TX>(u1.w));
            } else {
                const float4 *s = reinterpret_cast<const float4 *>(src_row);
                const float4 f0 = s[0], f1 = s[1], f2 = s[2], f3 = s[3];
                auto f2p = [](float a, float b) {
                    const uint32_t pair = (uint32_t)wmma_f32_to_bf16(a) | ((uint32_t)wmma_f32_to_bf16(b) << 16);
                    return pack_pair_to_f16x2<TX>(pair);
                };
                lds[kb_in][r_in][0] = make_uint4(f2p(f0.x, f0.y), f2p(f0.z, f0.w), f2p(f1.x, f1.y), f2p(f1.z, f1.w));
                lds[kb_in][r_in][1] = make_uint4(f2p(f2.x, f2.y), f2p(f2.z, f2.w), f2p(f3.x, f3.y), f2p(f3.z, f3.w));
            }
        } else {
            lds[kb_in][r_in][0] = make_uint4(0, 0, 0, 0);
            lds[kb_in][r_in][1] = make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    const int kb_out = tid >> 4;     // 0..7
    const int r_out = tid & 15;      // 0..15
    const int64_t out_kb = kb0 + kb_out;
    const int64_t out_r = rb + r_out;
    if (out_kb < KB && out_r < R_pad) {
        uint4 *dst = reinterpret_cast<uint4 *>(x_packed + (out_kb * R_pad + out_r) * 16);
        dst[0] = lds[kb_out][r_out][0];
        dst[1] = lds[kb_out][r_out][1];
    }
}

}  // namespace

void linear_pack_x_f16(const void *x, uint16_t *x_packed, int64_t M, int64_t K, Act act, hipStream_t stream) {
    const char *fn = "linear_pack_x_f16";
    FAF_CHECK(x != nullptr && x_packed != nullptr, fn, ": null pointer");
    FAF_CHECK(M >= 1 && M <= kMaxM, fn, ": M=", M);
    FAF_CHECK(K >= 16 && K % 16 == 0, fn, ": K=", K, " must be a multiple of 16");
    FAF_CHECK(reinterpret_cast<uintptr_t>(x) % 16 == 0 && reinterpret_cast<uintptr_t>(x_packed) % 16 == 0, fn,
                ": x and x_packed must be 16-byte aligned");
    const int64_t R_pad = (M + 15) & ~int64_t(15);
    const int64_t KB = K / 16;
    const dim3 grid((unsigned)((KB + 7) / 8), (unsigned)(R_pad / 16)), block(128);
    if (act == Act::F32) {
        linear_pack_x_f16_kernel<float><<<grid, block, 0, stream>>>(static_cast<const float *>(x), x_packed, M, R_pad, KB);
    } else {
        FAF_CHECK(act == Act::BF16, fn, ": unsupported act ", act_name(act));
        linear_pack_x_f16_kernel<uint16_t><<<grid, block, 0, stream>>>(static_cast<const uint16_t *>(x), x_packed, M, R_pad, KB);
    }
    FAF_HIP_CHECK_LAUNCH(fn, " ", act_name(act), " M=", M, " K=", K);
}

void linear_bf16w_wmma(const void *x, const uint16_t *w, void *y, int64_t M, int64_t N, int64_t K, Act act, Act out_act,
                       hipStream_t stream, bool gelu) {
    const char *fn = "linear_bf16w_wmma";
    FAF_CHECK(x != nullptr && w != nullptr && y != nullptr, fn, ": null pointer (x=", x, ", w=", (const void *)w,
                ", y=", y, ")");
    FAF_CHECK(M >= 1 && M <= kMaxM, fn, ": M (rows of x) = ", M, ", expected 1..", kMaxM);
    FAF_CHECK(N >= 1 && N <= 0x7fffffff, fn, ": N = ", N, ", expected 1..2^31-1");
    FAF_CHECK(K >= kWmmaKC && K % kWmmaKC == 0 && K <= (1 << 24), fn, ": K = ", K, ", expected a multiple of ",
                kWmmaKC, " (the K step), <= 2^24");
    FAF_CHECK(reinterpret_cast<uintptr_t>(w) % 16 == 0 && reinterpret_cast<uintptr_t>(x) % 16 == 0, fn,
                ": weights ", (const void *)w, " and x ", x, " must be 16-byte aligned");
    const size_t es = act_elem_size(fn, act), oes = act_elem_size(fn, out_act);
    FAF_CHECK(out_act == act || (act == Act::BF16 && out_act == Act::F32), fn, ": output dtype ", act_name(out_act),
                " with input ", act_name(act), " unsupported (same dtype, or BF16 -> F32)");
    FAF_CHECK(device_warp_size(kWmmaThreads) == 32, fn, ": needs wave32 (gfx11 WMMA)");
    FAF_CHECK(!buffers_overlap(x, (size_t)(M * K) * es, y, (size_t)(M * N) * oes), fn, ": output y [", y,
                ", +", M * N * (int64_t)oes, " B) overlaps input x [", x, ", +", M * K * (int64_t)es, " B)");
    FAF_CHECK(!gelu || (act == Act::BF16 && out_act == Act::BF16), fn, ": gelu epilogue requires BF16 -> BF16");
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
    FAF_HIP_CHECK_LAUNCH(fn, " ", act_name(act), "->", act_name(out_act), " M=", M, " N=", N, " K=", K);
}

}  // namespace faf::kernels
