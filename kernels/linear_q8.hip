#include "kernels/linear_q8.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/device_info.hpp"
#include "kernels/linear_q4.hpp"
#include "kernels/linear_q_common.hpp"

#include <cstdint>
#include <type_traits>

namespace faf::kernels {

namespace {

constexpr int kThreads = kDenseQThreads;
constexpr int kChunk = 16;  // codes per lane per load (16 bytes)
constexpr int64_t kMaxN = kDenseQMaxN;
constexpr int64_t kMaxK = kDenseQMaxK;

__device__ inline uint32_t code_pair(const uint32_t (&words)[4], int p) {
    return QuantTraits<8>::code_pair(words, {}, p);
}

// ---- Routed MoE expert kernels for Q8 weights ----

__device__ inline float as_stored(float v, const float *) { return v; }
__device__ inline float as_stored(float v, const uint16_t *) { return rb(v); }

template <int G, bool P16>
__device__ __forceinline__ void load_q8_chunk(const uint8_t *q, const uint16_t *scale, const uint16_t *minv,
                                              int64_t K, int64_t chunks, int64_t groups, int64_t row, int64_t c,
                                              uint4 &packed, float &s, float &mn) {
    if constexpr (P16) {
        const int64_t p = row / 16, rr = row & 15, g = (c * kChunk) / G;
        packed = reinterpret_cast<const uint4 *>(q + (p * chunks + c) * 256)[rr];
        s = bf16_bits_to_f32(scale[(p * groups + g) * 16 + rr]);
        mn = bf16_bits_to_f32(minv[(p * groups + g) * 16 + rr]);
    } else {
        const uint4 *qrow = reinterpret_cast<const uint4 *>(q + row * K);
        const int64_t g = (c * kChunk) / G;
        packed = qrow[c];
        s = bf16_bits_to_f32(scale[row * groups + g]);
        mn = bf16_bits_to_f32(minv[row * groups + g]);
    }
}

__device__ __forceinline__ float q8_dot_chunk(const uint16_t *xptr, const uint4 &packed, float s, float mn) {
    const uint4 *xp = reinterpret_cast<const uint4 *>(xptr);
    const uint4 u0 = xp[0], u1 = xp[1];
    const uint32_t xw[kChunk / 2] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    float dot = 0.f, xsum = 0.f;
#pragma unroll
    for (int p = 0; p < kChunk / 2; ++p) {
        dot = dot2(xw[p], code_pair(words, p), dot);
        xsum = dot2(xw[p], kOnePair, xsum);
    }
    return fmaf(s, dot, mn * xsum);
}

__device__ __forceinline__ float q8_dot_chunk(const float *xptr, const uint4 &packed, float s, float mn) {
    float xv[kChunk];
    load_x16(xptr, 0, xv);
    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    float dot = 0.f, xsum = 0.f;
#pragma unroll
    for (int i = 0; i < kChunk; ++i) {
        dot = fmaf(xv[i], (float)((words[i / 4] >> (8 * (i % 4))) & 0xFFu), dot);
        xsum += xv[i];
    }
    return fmaf(s, dot, mn * xsum);
}

__device__ __forceinline__ void q8_dot_pair(const uint16_t *xptr, const uint4 &pg, const uint4 &pu, float sg,
                                            float mng, float su, float mnu, float &vg, float &vu) {
    const uint4 *xp = reinterpret_cast<const uint4 *>(xptr);
    const uint4 u0 = xp[0], u1 = xp[1];
    const uint32_t xw[kChunk / 2] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
    const uint32_t wg[4] = {pg.x, pg.y, pg.z, pg.w}, wu[4] = {pu.x, pu.y, pu.z, pu.w};
    float dg = 0.f, du = 0.f, xsum = 0.f;
#pragma unroll
    for (int p = 0; p < kChunk / 2; ++p) {
        dg = dot2(xw[p], code_pair(wg, p), dg);
        du = dot2(xw[p], code_pair(wu, p), du);
        xsum = dot2(xw[p], kOnePair, xsum);
    }
    vg = fmaf(sg, dg, fmaf(mng, xsum, vg));
    vu = fmaf(su, du, fmaf(mnu, xsum, vu));
}

__device__ __forceinline__ void q8_dot_pair(const float *xptr, const uint4 &pg, const uint4 &pu, float sg, float mng,
                                            float su, float mnu, float &vg, float &vu) {
    float xv[kChunk];
    load_x16(xptr, 0, xv);
    const uint32_t wg[4] = {pg.x, pg.y, pg.z, pg.w}, wu[4] = {pu.x, pu.y, pu.z, pu.w};
    float dg = 0.f, du = 0.f, xsum = 0.f;
#pragma unroll
    for (int i = 0; i < kChunk; ++i) {
        const float xval = xv[i];
        const int wi = i / 4, sh = 8 * (i % 4);
        dg = fmaf(xval, (float)((wg[wi] >> sh) & 0xFFu), dg);
        du = fmaf(xval, (float)((wu[wi] >> sh) & 0xFFu), du);
        xsum += xval;
    }
    vg = fmaf(sg, dg, fmaf(mng, xsum, vg));
    vu = fmaf(su, du, fmaf(mnu, xsum, vu));
}

template <typename T, int G, bool P16 = false>
__global__ void __launch_bounds__(kThreads) FAF_CUMODE
    linear_q8_experts_gather_kernel(const T *x, const uint8_t *q, const uint16_t *scale, const uint16_t *minv,
                                    const int32_t *ids, int64_t E, int64_t A, T *y, int64_t N, int64_t K, int KS,
                                    uint32_t *err) {
    __shared__ float part[kThreads / 32];
    const int lane = threadIdx.x % warpSize, wave = faf_uniform_i32(threadIdx.x / warpSize), ks = wave % KS;
    const int64_t n = (int64_t)blockIdx.x * (blockDim.x / warpSize / KS) + wave / KS;
    const int64_t slot = (int64_t)blockIdx.z * A + blockIdx.y;
    const int32_t id = ids[slot];
    const bool ok = id >= 0 && id < E;
    float v = 0.f;
    if (ok && n < N) {
        const T *xr = x + (int64_t)blockIdx.z * K;
        const int64_t row = (int64_t)id * N + n;
        const int64_t chunks = K / kChunk, groups = K / G;
        for (int64_t c = (int64_t)ks * warpSize + lane; c < chunks; c += (int64_t)KS * warpSize) {
            uint4 packed;
            float s, mn;
            load_q8_chunk<G, P16>(q, scale, minv, K, chunks, groups, row, c, packed, s, mn);
            v += q8_dot_chunk(xr + c * kChunk, packed, s, mn);
        }
    }
    v = reduce_row(v, part, wave, ks, KS);
    if (lane == 0 && ks == 0 && n < N) {
        if (!ok && n == 0) expert_id_ok(id, E, err, slot);
        store(y, slot * N + n, ok ? v : __int_as_float(0x7fc00000));
    }
}

template <typename T, int G, bool P16 = false>
__global__ void __launch_bounds__(kThreads) FAF_CUMODE
    linear_q8_experts_gather_swiglu_kernel(const T *x, const uint8_t *q, const uint16_t *scale, const uint16_t *minv,
                                           const int32_t *ids, int64_t E, int64_t A, T *y, int64_t N, int64_t K,
                                           int KS, uint32_t *err) {
    __shared__ float part_g[kThreads / 32], part_u[kThreads / 32];
    const int lane = threadIdx.x % warpSize, wave = faf_uniform_i32(threadIdx.x / warpSize), ks = wave % KS;
    const int64_t I = N / 2, j = (int64_t)blockIdx.x * (blockDim.x / warpSize / KS) + wave / KS;
    const int64_t slot = (int64_t)blockIdx.z * A + blockIdx.y;
    const int32_t id = ids[slot];
    const bool ok = id >= 0 && id < E;
    float vg = 0.f, vu = 0.f;
    if (ok && j < I) {
        const T *xr = x + (int64_t)blockIdx.z * K;
        const int64_t rg = (int64_t)id * N + j, ru = rg + I;
        const int64_t chunks = K / kChunk, groups = K / G;
        for (int64_t c = (int64_t)ks * warpSize + lane; c < chunks; c += (int64_t)KS * warpSize) {
            uint4 pg, pu;
            float sg, mng, su, mnu;
            load_q8_chunk<G, P16>(q, scale, minv, K, chunks, groups, rg, c, pg, sg, mng);
            load_q8_chunk<G, P16>(q, scale, minv, K, chunks, groups, ru, c, pu, su, mnu);
            q8_dot_pair(xr + c * kChunk, pg, pu, sg, mng, su, mnu, vg, vu);
        }
    }
    vg = reduce_row(vg, part_g, wave, ks, KS);
    vu = reduce_row(vu, part_u, wave, ks, KS);
    if (lane == 0 && ks == 0 && j < I) {
        if (!ok && j == 0) expert_id_ok(id, E, err, slot);
        const float g = as_stored(vg, y), u = as_stored(vu, y);
        const float hv = as_stored(silu(g), y) * u;
        store(y, slot * I + j, ok ? hv : __int_as_float(0x7fc00000));
    }
}

template <typename T, int G, bool P16 = false>
__global__ void __launch_bounds__(kThreads) FAF_CUMODE
    linear_q8_experts_combine_kernel(const T *h, const uint8_t *q, const uint16_t *scale, const uint16_t *minv,
                                     const int32_t *ids, const float *coef, int64_t E, int64_t A, T *y, int64_t N,
                                     int64_t K, int KS, uint32_t *err) {
    __shared__ float part[kThreads / 32];
    __shared__ int32_t s_ids[64];
    __shared__ float s_coef[64];
    __shared__ int s_bad;
    const int lane = threadIdx.x % warpSize, wave = faf_uniform_i32(threadIdx.x / warpSize), ks = wave % KS;
    const int64_t m = blockIdx.x;
    const int64_t n = (int64_t)blockIdx.y * (blockDim.x / warpSize / KS) + wave / KS;
    const uint32_t kc = (uint32_t)(K / kChunk);
    const int64_t groups = K / G;
    if (threadIdx.x == 0) s_bad = 0;
    __syncthreads();
    if (threadIdx.x < A) {
        const int32_t id = ids[m * A + threadIdx.x];
        s_ids[threadIdx.x] = id;
        s_coef[threadIdx.x] = coef[m * A + threadIdx.x];
        if (id < 0 || id >= E) atomicExch(&s_bad, 1);
    }
    __syncthreads();
    const bool ok = (s_bad == 0);
    float acc = 0.f;
    if (ok && n < N) {
        const uint32_t c0 = (uint32_t)(ks * warpSize + lane);
        const uint32_t step = (uint32_t)(KS * warpSize);
        const uint32_t total_c = (uint32_t)A * kc;
        uint32_t a = c0 / kc, cc = c0 % kc;
        const uint32_t step_a = step / kc, step_cc = step % kc;
        for (uint32_t c = c0; c < total_c; c += step) {
            const int64_t row = (int64_t)s_ids[a] * N + n;
            uint4 packed;
            float s, mn;
            load_q8_chunk<G, P16>(q, scale, minv, K, kc, groups, row, cc, packed, s, mn);
            const int64_t hoff = (m * A + a) * K + (int64_t)cc * kChunk;
            acc = fmaf(s_coef[a], q8_dot_chunk(h + hoff, packed, s, mn), acc);
            a += step_a;
            cc += step_cc;
            if (cc >= kc) {
                cc -= kc;
                ++a;
            }
        }
    }
    acc = reduce_row(acc, part, wave, ks, KS);
    if (lane == 0 && ks == 0 && n < N) {
        if (!ok && n == 0)
            for (int64_t a = 0; a < A; ++a)
                if (!expert_id_ok(s_ids[a], E, err, m * A + a)) break;
        store(y, m * N + n, ok ? acc : __int_as_float(0x7fc00000));
    }
}

template <typename T, bool P16>
void launch_q8_experts(const T *x, const Q8DeviceView &w, int64_t E, const int32_t *ids, const float *coef, int64_t M,
                       int64_t A, T *y, uint32_t *err, hipStream_t stream, bool swiglu) {
    const int64_t N = w.N / E;
    const bool combine = coef != nullptr;
    const int KS = linear_q_split_k<8>(w.K);
    const int waves = kThreads / device_warp_size(kThreads);
    FAF_CHECK(waves % KS == 0, "linear_q8 experts: split-K factor ", KS, " must divide the ", waves, " waves");
    const int64_t rows_per_block = waves / KS;
    FAF_CHECK(!combine || A <= 64, "linear_q8 experts combine: A = ", A, " exceeds LDS cache 64");
    FAF_CHECK(!combine || A * (w.K / kChunk) <= (int64_t)UINT32_MAX, "linear_q8 experts combine: A = ", A,
                " x K / ", kChunk, " = ", A * (w.K / kChunk), " chunks, expected < 2^32 (a 32-bit index)");
    const int64_t out_rows = swiglu ? N / 2 : N;
    const unsigned bx = (unsigned)((out_rows + rows_per_block - 1) / rows_per_block);
    const dim3 block(kThreads);
    auto go = [&](auto g_c) {
        constexpr int G = decltype(g_c)::value;
        if (swiglu)
            linear_q8_experts_gather_swiglu_kernel<T, G, P16><<<dim3(bx, (unsigned)A, (unsigned)M), block, 0, stream>>>(
                x, w.q, w.scale, w.minv, ids, E, A, y, N, w.K, KS, err);
        else if (combine)
            linear_q8_experts_combine_kernel<T, G, P16><<<dim3((unsigned)M, bx), block, 0, stream>>>(
                x, w.q, w.scale, w.minv, ids, coef, E, A, y, N, w.K, KS, err);
        else
            linear_q8_experts_gather_kernel<T, G, P16><<<dim3(bx, (unsigned)A, (unsigned)M), block, 0, stream>>>(
                x, w.q, w.scale, w.minv, ids, E, A, y, N, w.K, KS, err);
    };
    switch (w.G) {
        case 32: go(std::integral_constant<int, 32>{}); break;
        case 64: go(std::integral_constant<int, 64>{}); break;
        case 128: go(std::integral_constant<int, 128>{}); break;
        default: FAF_FAIL("linear_q8 experts: group size ", w.G, " unsupported (32, 64 or 128)");
    }
}

void linear_q8_experts_impl(const char *fn, const void *x, const Q8DeviceView &w, int64_t E, const int32_t *ids,
                            const float *coef, int64_t M, int64_t A, void *y, Act act, uint32_t *err,
                            hipStream_t stream, bool swiglu) {
    FAF_CHECK(x != nullptr && y != nullptr && ids != nullptr && err != nullptr, fn, ": null pointer (x=", x,
                ", y=", y, ", ids=", (const void *)ids, ", err=", (const void *)err, ")");
    FAF_CHECK(w.q != nullptr && w.scale != nullptr && w.minv != nullptr, fn, ": null weight pointer (q=",
                (const void *)w.q, ", scale=", w.scale, ", min=", w.minv, ")");
    FAF_CHECK(w.G == 32 || w.G == 64 || w.G == 128, fn, ": group size ", w.G, " unsupported (32, 64 or 128)");
    FAF_CHECK(w.N >= 1 && w.N <= kMaxN, fn, ": N = ", w.N, ", expected 1..", kMaxN);
    FAF_CHECK(w.K >= w.G && w.K <= kMaxK && w.K % w.G == 0, fn, ": K = ", w.K,
                " must be a positive multiple of group size ", w.G, " and <= ", kMaxK);
    FAF_CHECK(reinterpret_cast<uintptr_t>(w.q) % 16 == 0 && reinterpret_cast<uintptr_t>(x) % 16 == 0, fn,
                ": code array ", (const void *)w.q, " and input ", x, " must be 16-byte aligned");
    FAF_CHECK(E >= 1 && w.N % E == 0, fn, ": weight has ", w.N, " rows, not a multiple of E = ", E, " experts");
    const bool p16 = w.layout == WeightLayout::Panel16;
    FAF_CHECK(!p16 || ((w.N / E) % 16 == 0 && w.K % 64 == 0), fn,
                ": Panel16 requires (N/E) % 16 == 0 and K % 64 == 0");
    FAF_CHECK(M >= 1 && M <= 65535, fn, ": M (tokens) = ", M, ", expected 1..65535");
    FAF_CHECK(A >= 1 && A <= 64 && A <= E, fn, ": A (active experts per token) = ", A, ", expected 1..min(64, E=",
                E, ")");
    FAF_CHECK(act == Act::F32 || act == Act::BF16, fn, ": unsupported activation dtype ", (int)act);
    const int64_t es = act == Act::F32 ? 4 : 2, N = w.N / E;
    const bool combine = coef != nullptr;
    FAF_CHECK(!(swiglu && combine), fn, ": the SwiGLU epilogue is for gathers only");
    FAF_CHECK(!swiglu || N % 2 == 0, fn, ": SwiGLU gather needs an even row count per expert ([gate | up]), got ",
                N);
    const auto xb = reinterpret_cast<uintptr_t>(x), yb = reinterpret_cast<uintptr_t>(y);
    const uintptr_t in_b = (uintptr_t)((combine ? M * A : M) * w.K) * (uintptr_t)es;
    const uintptr_t out_b = (uintptr_t)((combine ? M : M * A) * (swiglu ? N / 2 : N)) * (uintptr_t)es;
    FAF_CHECK(yb + out_b <= xb || xb + in_b <= yb, fn, ": output [", y, ", +", out_b, " B) overlaps input [", x,
                ", +", in_b, " B)");
    auto go = [&](auto p16_c) {
        constexpr bool P16 = decltype(p16_c)::value;
        if (act == Act::F32)
            launch_q8_experts<float, P16>(static_cast<const float *>(x), w, E, ids, coef, M, A,
                                          static_cast<float *>(y), err, stream, swiglu);
        else
            launch_q8_experts<uint16_t, P16>(static_cast<const uint16_t *>(x), w, E, ids, coef, M, A,
                                             static_cast<uint16_t *>(y), err, stream, swiglu);
    };
    if (p16) go(std::true_type{});
    else go(std::false_type{});
    FAF_HIP_CHECK_LAUNCH(fn, " ", act_name(act), " M=", M, " A=", A, " E=", E, " N=", N, " K=", w.K, " G=", w.G,
                           swiglu ? " swiglu" : "");
}

}  // namespace

void linear_q8_experts_gather(const void *x, const Q8DeviceView &w, int64_t E, const int32_t *ids, int64_t M,
                              int64_t A, void *y, Act act, uint32_t *err, hipStream_t stream) {
    linear_q8_experts_impl("linear_q8_experts_gather", x, w, E, ids, nullptr, M, A, y, act, err, stream, false);
}

void linear_q8_experts_gather_swiglu(const void *x, const Q8DeviceView &w, int64_t E, const int32_t *ids, int64_t M,
                                     int64_t A, void *h, Act act, uint32_t *err, hipStream_t stream) {
    linear_q8_experts_impl("linear_q8_experts_gather_swiglu", x, w, E, ids, nullptr, M, A, h, act, err, stream, true);
}

void linear_q8_experts_combine(const void *h, const Q8DeviceView &w, int64_t E, const int32_t *ids,
                               const float *coef, int64_t M, int64_t A, void *y, Act act, uint32_t *err,
                               hipStream_t stream) {
    FAF_CHECK(coef != nullptr, "linear_q8_experts_combine: null coef");
    linear_q8_experts_impl("linear_q8_experts_combine", h, w, E, ids, coef, M, A, y, act, err, stream, false);
}

template <typename T, int G, bool P16, int MAX_R>
__global__ void __launch_bounds__(kThreads) FAF_CUMODE
    linear_q8_experts_gather_swiglu_dedup_kernel(const T *x, const uint8_t *q, const uint16_t *scale,
                                                 const uint16_t *minv, const int32_t *ws, int64_t S, int64_t E,
                                                 int64_t A, T *y, int64_t N, int64_t K, int KS) {
    const int32_t n_unique = ws[0];
    const int32_t u_idx = (int32_t)blockIdx.y;
    if (u_idx >= n_unique) return;

    __shared__ float part_g[kThreads / 32], part_u[kThreads / 32];
    __shared__ int32_t s_m[kSmallDedupMaxM];
    __shared__ int32_t s_slot[kSmallDedupMaxM];
    const int32_t *u_expert = ws + 1;
    const int32_t *u_count = u_expert + S;
    const int32_t *u_slots = u_count + S;

    const int32_t id = u_expert[u_idx];
    const int total_rows = min(kSmallDedupMaxM, (int)u_count[u_idx]);
    if ((int)threadIdx.x < total_rows) {
        const int32_t slot = u_slots[u_idx * kSmallDedupMaxM + threadIdx.x];
        s_slot[threadIdx.x] = slot;
        s_m[threadIdx.x] = slot / (int32_t)A;
    }
    __syncthreads();

    const int lane = threadIdx.x % warpSize, wave = faf_uniform_i32(threadIdx.x / warpSize), ks = wave % KS;
    const int64_t I = N / 2, j = (int64_t)blockIdx.x * (blockDim.x / warpSize / KS) + wave / KS;
    const bool ok = id >= 0 && id < E;
    const int64_t chunks = K / kChunk, groups = K / G;

    for (int r0 = 0; r0 < total_rows; r0 += MAX_R) {
        const int rows = min(MAX_R, total_rows - r0);
        float vg[MAX_R], vu[MAX_R];
#pragma unroll
        for (int r = 0; r < MAX_R; ++r) vg[r] = 0.f, vu[r] = 0.f;

        if (ok && j < I) {
            const int64_t rg = (int64_t)id * N + j, ru = rg + I;
            for (int64_t c = (int64_t)ks * warpSize + lane; c < chunks; c += (int64_t)KS * warpSize) {
                uint4 pg, pu;
                float sg, mng, su, mnu;
                load_q8_chunk<G, P16>(q, scale, minv, K, chunks, groups, rg, c, pg, sg, mng);
                load_q8_chunk<G, P16>(q, scale, minv, K, chunks, groups, ru, c, pu, su, mnu);
                for (int r = 0; r < rows; ++r) {
                    const T *xr = x + (int64_t)s_m[r0 + r] * K + c * kChunk;
                    q8_dot_pair(xr, pg, pu, sg, mng, su, mnu, vg[r], vu[r]);
                }
            }
        }
        for (int r = 0; r < rows; ++r) {
            const float rg_v = reduce_row(vg[r], part_g, wave, ks, KS);
            const float ru_v = reduce_row(vu[r], part_u, wave, ks, KS);
            if (lane == 0 && ks == 0 && j < I) {
                const float g = as_stored(rg_v, y), u = as_stored(ru_v, y);
                const float hv = as_stored(silu(g), y) * u;
                store(y, (int64_t)s_slot[r0 + r] * I + j, ok ? hv : __int_as_float(0x7fc00000));
            }
            if (KS > 1 && r + 1 < rows) __syncthreads();
        }
        if (KS > 1 && r0 + MAX_R < total_rows) __syncthreads();
    }
}

template <int G>
__global__ void __launch_bounds__(kThreads) FAF_CUMODE
    q8_p16_combine_dedup_k512_kernel(const uint16_t *h, const uint8_t *q, const uint16_t *scale,
                                     const uint16_t *minv, const int32_t *ws, const float *coef, int64_t E,
                                     int64_t S, float *partial, int64_t N) {
    static_assert(G == 32 || G == 64, "q8_p16_combine_dedup_k512 supports G=32 or G=64");
    constexpr int64_t K = 512, chunks = 32, groups = K / G;
    const int32_t n_unique = ws[0];
    const int32_t u_idx = (int32_t)blockIdx.y;
    if (u_idx >= n_unique) return;
    const int32_t *u_expert = ws + 1;
    const int32_t *u_count = u_expert + S;
    const int32_t *u_slots = u_count + S;
    const int32_t id = u_expert[u_idx];
    const int rows = min(kSmallDedupMaxM, (int)u_count[u_idx]);
    __shared__ int32_t s_slot[kSmallDedupMaxM];
    __shared__ float s_coef[kSmallDedupMaxM];
    if ((int)threadIdx.x < rows) {
        const int32_t sl = u_slots[u_idx * kSmallDedupMaxM + threadIdx.x];
        s_slot[threadIdx.x] = sl;
        s_coef[threadIdx.x] = coef[sl];
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int c = lane & 15;
    const int rr = (int)(threadIdx.x >> 4);
    const int64_t n = (int64_t)blockIdx.x * 16 + rr;
    if (n >= N) return;
    if (id < 0 || id >= E) {
        if (c == 0) {
            const float qnan = __int_as_float(0x7fc00000);
            for (int r = 0; r < rows; ++r) partial[(int64_t)s_slot[r] * N + n] = qnan;
        }
        return;
    }
    const int64_t p = ((int64_t)id * N + n) >> 4;
    const int64_t g = (G == 32) ? c : (c >> 1);
    const uint4 q0 = reinterpret_cast<const uint4 *>(q + (p * chunks + (c * 2)) * 256)[rr];
    const uint4 q1 = reinterpret_cast<const uint4 *>(q + (p * chunks + (c * 2 + 1)) * 256)[rr];
    const float s = bf16_bits_to_f32(scale[(p * groups + g) * 16 + rr]);
    const float mn = bf16_bits_to_f32(minv[(p * groups + g) * 16 + rr]);
    const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w};
    const uint32_t w1[4] = {q1.x, q1.y, q1.z, q1.w};
    uint32_t cp[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        cp[i] = code_pair(w0, i);
        cp[8 + i] = code_pair(w1, i);
    }

    for (int r = 0; r < rows; ++r) {
        const uint4 *hp = reinterpret_cast<const uint4 *>(h + (int64_t)s_slot[r] * K + c * 32);
        float dot = 0.f, xsum = 0.f;
#pragma unroll
        for (int g8 = 0; g8 < 4; ++g8) {
            const uint4 xu = hp[g8];
            const uint32_t xw[4] = {xu.x, xu.y, xu.z, xu.w};
#pragma unroll
            for (int p2 = 0; p2 < 4; ++p2) {
                dot = dot2(xw[p2], cp[g8 * 4 + p2], dot);
                xsum = dot2(xw[p2], kOnePair, xsum);
            }
        }
        float val = fmaf(s, dot, mn * xsum);
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) val += __shfl_xor(val, off, 16);
        if (c == 0) partial[(int64_t)s_slot[r] * N + n] = __fmul_rn(s_coef[r], val);
    }
}

template <typename T, bool P16>
void launch_q8_experts_dedup(const T *x, const Q8DeviceView &w, int64_t E, const int32_t *ws, int64_t M, int64_t A,
                             T *y, hipStream_t stream) {
    const int64_t N = w.N / E, I = N / 2, S = M * A;
    const int KS = linear_q_split_k<8>(w.K);
    const int waves = kThreads / device_warp_size(kThreads);
    const int64_t rows_per_block = waves / KS;
    const unsigned bx = (unsigned)((I + rows_per_block - 1) / rows_per_block);
    const unsigned by = (unsigned)(S < E ? S : E);
    dim3 grid(bx, by), block(kThreads);
    auto go = [&](auto g_c) {
        constexpr int G = decltype(g_c)::value;
        if (M <= 5) {
            linear_q8_experts_gather_swiglu_dedup_kernel<T, G, P16, 5><<<grid, block, 0, stream>>>(
                x, w.q, w.scale, w.minv, ws, S, E, A, y, N, w.K, KS);
        } else if (M <= 8) {
            linear_q8_experts_gather_swiglu_dedup_kernel<T, G, P16, 8><<<grid, block, 0, stream>>>(
                x, w.q, w.scale, w.minv, ws, S, E, A, y, N, w.K, KS);
        } else if (M <= 12) {
            linear_q8_experts_gather_swiglu_dedup_kernel<T, G, P16, 12><<<grid, block, 0, stream>>>(
                x, w.q, w.scale, w.minv, ws, S, E, A, y, N, w.K, KS);
        } else {
            linear_q8_experts_gather_swiglu_dedup_kernel<T, G, P16, 16><<<grid, block, 0, stream>>>(
                x, w.q, w.scale, w.minv, ws, S, E, A, y, N, w.K, KS);
        }
    };
    switch (w.G) {
        case 32: go(std::integral_constant<int, 32>{}); break;
        case 64: go(std::integral_constant<int, 64>{}); break;
        case 128: go(std::integral_constant<int, 128>{}); break;
        default: FAF_FAIL("linear_q8 experts dedup: group size ", w.G, " unsupported");
    }
    FAF_HIP_CHECK_LAUNCH("linear_q8_experts_gather_swiglu_dedup M=", M, " A=", A, " E=", E);
}

void linear_q8_experts_gather_swiglu_dedup(const void *x, const Q8DeviceView &w, int64_t E, const void *ws,
                                           size_t ws_bytes, int64_t M, int64_t A, void *h, Act act, uint32_t *err,
                                           hipStream_t stream) {
    (void)err;
    FAF_CHECK(x != nullptr && h != nullptr && ws != nullptr, "linear_q8_experts_gather_swiglu_dedup: null pointer");
    FAF_CHECK(w.q != nullptr && w.scale != nullptr && w.minv != nullptr,
              "linear_q8_experts_gather_swiglu_dedup: null weight pointer");
    FAF_CHECK(w.G == 32 || w.G == 64 || w.G == 128, "linear_q8_experts_gather_swiglu_dedup: bad G=", w.G);
    FAF_CHECK(E >= 1 && w.N % E == 0 && ((w.N / E) % 2) == 0 && w.K % w.G == 0,
              "linear_q8_experts_gather_swiglu_dedup: invalid shape");
    FAF_CHECK(reinterpret_cast<uintptr_t>(w.q) % 16 == 0 && reinterpret_cast<uintptr_t>(x) % 16 == 0,
              "linear_q8_experts_gather_swiglu_dedup: unaligned pointer");
    FAF_CHECK(ws_bytes >= moe_dedup_small_bytes(M, A), "linear_q8_experts_gather_swiglu_dedup: ws_bytes too small");
    const bool p16 = w.layout == WeightLayout::Panel16;
    FAF_CHECK(!p16 || ((w.N / E) % 16 == 0 && w.K % 64 == 0),
              "linear_q8_experts_gather_swiglu_dedup: Panel16 requires (N/E)%16==0 and K%64==0");
    const auto *wsi = static_cast<const int32_t *>(ws);
    if (act == Act::BF16) {
        if (p16)
            launch_q8_experts_dedup<uint16_t, true>(static_cast<const uint16_t *>(x), w, E, wsi, M, A,
                                                    static_cast<uint16_t *>(h), stream);
        else
            launch_q8_experts_dedup<uint16_t, false>(static_cast<const uint16_t *>(x), w, E, wsi, M, A,
                                                     static_cast<uint16_t *>(h), stream);
    } else if (act == Act::F32) {
        if (p16)
            launch_q8_experts_dedup<float, true>(static_cast<const float *>(x), w, E, wsi, M, A,
                                                 static_cast<float *>(h), stream);
        else
            launch_q8_experts_dedup<float, false>(static_cast<const float *>(x), w, E, wsi, M, A,
                                                  static_cast<float *>(h), stream);
    } else {
        FAF_FAIL("linear_q8_experts_gather_swiglu_dedup: unsupported activation dtype ", (int)act);
    }
}

bool try_q8_p16_combine_dedup_k512(const void *h, const Q8DeviceView &w, int64_t E, const float *coef,
                                   const void *ws, size_t ws_bytes, float *partial, int64_t M, int64_t A, void *y,
                                   Act act, hipStream_t stream) {
    if (M < 1 || M > 24 || M * A > 256 || E < 1 || E > kSmallDedupMaxE || A < 1 || A > 64 ||
        w.K != 512 || (w.G != 32 && w.G != 64) || w.layout != WeightLayout::Panel16 || w.N % E != 0 ||
        ((w.N / E) % 16) != 0 || act != Act::BF16 || ws == nullptr || partial == nullptr ||
        ws_bytes < moe_dedup_small_bytes(M, A) || device_warp_size(kThreads) != 32)
        return false;
    const int64_t N = w.N / E;
    const int64_t S = M * A;
    FAF_CHECK(h && coef && y && (uintptr_t)h % 16 == 0, "try_q8_p16_combine_dedup_k512: bad pointer/align");
    const auto ib = reinterpret_cast<uintptr_t>(h), ob = reinterpret_cast<uintptr_t>(y);
    FAF_CHECK(ob + (uintptr_t)(M * N * 2) <= ib || ib + (uintptr_t)(S * w.K * 2) <= ob,
              "try_q8_p16_combine_dedup_k512: output overlaps input");
    const dim3 grid((unsigned)(N / 16), (unsigned)(S < E ? S : E));
    if (w.G == 32) {
        q8_p16_combine_dedup_k512_kernel<32><<<grid, kThreads, 0, stream>>>(
            static_cast<const uint16_t *>(h), w.q, w.scale, w.minv, static_cast<const int32_t *>(ws), coef, E, S,
            partial, N);
    } else {
        q8_p16_combine_dedup_k512_kernel<64><<<grid, kThreads, 0, stream>>>(
            static_cast<const uint16_t *>(h), w.q, w.scale, w.minv, static_cast<const int32_t *>(ws), coef, E, S,
            partial, N);
    }
    FAF_HIP_CHECK_LAUNCH("q8_p16_combine_dedup_k512 M=", M, " A=", A, " G=", w.G);
    launch_moe_combine_dedup_reduce(partial, static_cast<uint16_t *>(y), M, A, N, stream);
    return true;
}

void linear_q8(const void *x, const Q8DeviceView &w, void *y, int64_t M, Act act, Act out_act, hipStream_t stream) {
    linear_q_dense<8>("linear_q8", x, w, y, M, act, out_act, stream);
}

}  // namespace faf::kernels
