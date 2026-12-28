#include "kernels/moe_ht3.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/fwht.hpp"
#include "kernels/fwht_device.hpp"
#include "kernels/ht3_device.hpp"
#include "kernels/linear_q4.hpp"
#include "kernels/math_utils.hpp"
#include "kernels/wmma.hpp"

#include <cstdint>
#include <type_traits>

namespace faf::kernels {

void Ht3MoeScratch::ensure_x(int64_t n) {
    if (n <= x_cap) return;
    if (x_f16 != nullptr) (void)hipFree(x_f16);
    x_f16 = nullptr;
    x_cap = 0;
    FAF_HIP_CHECK(hipMalloc(&x_f16, static_cast<size_t>(n) * sizeof(uint16_t)), "Ht3MoeScratch::ensure_x");
    x_cap = n;
}

void Ht3MoeScratch::ensure_y(int64_t n) {
    if (n <= y_cap) return;
    if (y_f32 != nullptr) (void)hipFree(y_f32);
    y_f32 = nullptr;
    y_cap = 0;
    FAF_HIP_CHECK(hipMalloc(&y_f32, static_cast<size_t>(n) * sizeof(float)), "Ht3MoeScratch::ensure_y");
    y_cap = n;
}

void Ht3MoeScratch::free_all() {
    if (x_f16 != nullptr) (void)hipFree(x_f16);
    if (y_f32 != nullptr) (void)hipFree(y_f32);
    x_f16 = nullptr;
    y_f32 = nullptr;
    x_cap = 0;
    y_cap = 0;
}

namespace {

constexpr int kRouteR = kMoeTileRows;
constexpr int kRouteRW = kMoeWmmaTileRows;
constexpr int kRouteRX = kMoeWmmaWideRows;

struct Ht3RouteLayout {
    int64_t S, E, Tmax, WTmax, XTmax;
    __host__ __device__ int64_t offsets() const { return 4; }
    __host__ __device__ int64_t slots() const { return offsets() + E + 2; }
    __host__ __device__ int64_t tile_bucket() const { return slots() + S; }
    __host__ __device__ int64_t tile_start() const { return tile_bucket() + Tmax; }
    __host__ __device__ int64_t wtile_bucket() const { return tile_start() + Tmax; }
    __host__ __device__ int64_t wtile_start() const { return wtile_bucket() + WTmax; }
    __host__ __device__ int64_t xtile_bucket() const { return wtile_start() + WTmax; }
    __host__ __device__ int64_t xtile_start() const { return xtile_bucket() + XTmax; }
    __host__ __device__ int64_t n_xtiles() const { return xtile_start() + XTmax; }
    __host__ __device__ int64_t ints() const { return n_xtiles() + 1; }
};

__host__ __device__ inline Ht3RouteLayout ht3_route_layout(int64_t S, int64_t E) {
    const int64_t Tmax = S <= 0 ? 0 : (S < S / kRouteR + E + 2 ? S : S / kRouteR + E + 2);
    const int64_t WTmax = S <= 0 ? 0 : (S < S / kRouteRW + E + 2 ? S : S / kRouteRW + E + 2);
    const int64_t XTmax = S <= 0 ? 0 : (S < S / kRouteRX + E + 2 ? S : S / kRouteRX + E + 2);
    return {S, E, Tmax, WTmax, XTmax};
}

void check_ht3_experts_view(const char *fn, const Ht3ExpertsView &w) {
    FAF_CHECK(w.E > 0, fn, ": E (", w.E, ") must be > 0");
    FAF_CHECK(w.N > 0 && (w.N % 128) == 0, fn, ": N (", w.N, ") must be a positive multiple of 128");
    FAF_CHECK(w.K > 0 && (w.K % 128) == 0, fn, ": K (", w.K, ") must be a positive multiple of 128");
    ht4_check_aligned16(fn, "w.q", w.q);
    if (w.su != nullptr) ht4_check_aligned16(fn, "w.su", w.su);
    if (w.sv != nullptr) ht4_check_aligned16(fn, "w.sv", w.sv);
}

void check_route_ws(const char *fn, const void *ws, size_t ws_bytes, int64_t M, int64_t A, int64_t E) {
    FAF_CHECK(ws != nullptr, fn, ": null ws");
    FAF_CHECK(E <= kMoeMaxExperts, fn, ": E (", E, ") exceeds kMoeMaxExperts (", kMoeMaxExperts, ")");
    FAF_CHECK(M * A <= kMoeMaxSlots, fn, ": M * A (", M * A, ") exceeds kMoeMaxSlots (", kMoeMaxSlots, ")");
    const size_t need = static_cast<size_t>(ht3_route_layout(M * A, E).ints()) * sizeof(int32_t);
    FAF_CHECK(ws_bytes >= need, fn, ": ws_bytes (", ws_bytes, ") < required (", need, ")");
}

void check_dedup_ws(const char *fn, const void *ws, size_t ws_bytes, int64_t M, int64_t A) {
    FAF_CHECK(ws != nullptr, fn, ": null ws");
    FAF_CHECK(M >= 1 && M <= kSmallDedupMaxM, fn, ": M (", M, ") out of range 1..", kSmallDedupMaxM);
    const size_t need = moe_dedup_small_bytes(M, A);
    FAF_CHECK(ws_bytes >= need, fn, ": ws_bytes (", ws_bytes, ") < required (", need, ")");
}

__device__ __forceinline__ float ht3_wave32_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
    return v;
}

template <typename ActT>
__device__ __forceinline__ float ht3_clamped_relu2_as_stored(float x, float clamp_scale) {
    x = as_stored<ActT>(x);
    if (x <= 0.0f) return 0.0f;
    const float c = clamp_scale * tanhf(x / clamp_scale);
    const float r = fmaxf(0.0f, c);
    return as_stored<ActT>(r * r);
}

__device__ __forceinline__ uint16_t ht3_bf16_bits_to_f16_rtz(uint16_t b) {
    const uint32_t pair = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(bf16_bits_to_f32(b), 0.0f));
    return static_cast<uint16_t>(pair & 0xFFFFu);
}

template <typename PartialT>
__device__ __forceinline__ float ht3_load_partial_f32(const PartialT *p, int64_t idx) {
    if constexpr (sizeof(PartialT) == 2) return bf16_bits_to_f32(p[idx]);
    else return p[idx];
}

// ============================================================================
// Per-expert input FWHT-128 -> F16 helpers (per-slot via ids or grouped via ws)
// ============================================================================

template <typename InT, bool XStrideSlot>
__global__ void __launch_bounds__(128, 4)
    ht3_fwht128_in_f16_experts_kernel(const InT *__restrict__ x, const float *__restrict__ su,
                                      const int32_t *__restrict__ ids, int64_t E, int64_t M, int64_t A, int64_t K,
                                      int64_t x_ld, uint16_t *__restrict__ x_rot_f16, uint32_t *__restrict__ err) {
    const int64_t S = M * A;
    const int64_t blk = static_cast<int64_t>(blockIdx.x) * 4 + static_cast<int64_t>(threadIdx.x >> 5);
    if (blk * kFwhtBlockElems >= K) return;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t col0 = blk * kFwhtBlockElems + static_cast<int64_t>(lane) * 4;

    for (int64_t slot = static_cast<int64_t>(blockIdx.y); slot < S; slot += static_cast<int64_t>(gridDim.y)) {
        const int32_t id = ids[slot];
        if (id < 0 || id >= E) {
            if (blk == 0 && lane == 0) ht4_record_bad_expert(err, id, slot);
            const uint32_t nan16 = 0x7e007e00u;
            *reinterpret_cast<uint2 *>(x_rot_f16 + slot * K + col0) = make_uint2(nan16, nan16);
            continue;
        }
        const int64_t x_row = XStrideSlot ? slot : (slot / A);
        const InT *xp = x + x_row * x_ld + col0;
        float v0, v1, v2, v3;
        if constexpr (sizeof(InT) == 2) {
            const uint2 raw = *reinterpret_cast<const uint2 *>(xp);
            v0 = fwht_bf16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
            v1 = fwht_bf16_to_f32(static_cast<uint16_t>(raw.x >> 16));
            v2 = fwht_bf16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
            v3 = fwht_bf16_to_f32(static_cast<uint16_t>(raw.y >> 16));
        } else {
            const float4 raw = *reinterpret_cast<const float4 *>(xp);
            v0 = raw.x;
            v1 = raw.y;
            v2 = raw.z;
            v3 = raw.w;
        }
        if (su != nullptr) {
            const float4 s = *reinterpret_cast<const float4 *>(su + static_cast<int64_t>(id) * K + col0);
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
        out.x = static_cast<uint32_t>(fwht_f32_to_f16(v0)) | (static_cast<uint32_t>(fwht_f32_to_f16(v1)) << 16);
        out.y = static_cast<uint32_t>(fwht_f32_to_f16(v2)) | (static_cast<uint32_t>(fwht_f32_to_f16(v3)) << 16);
        *reinterpret_cast<uint2 *>(x_rot_f16 + slot * K + col0) = out;
    }
}

template <typename InT, bool LinearIn>
__global__ void __launch_bounds__(128, 4)
    ht3_fwht128_in_f16_ws_kernel(const InT *__restrict__ x, const float *__restrict__ su, bool su_per_expert,
                                 const int32_t *__restrict__ ws, int64_t A, int64_t K, int64_t x_ld,
                                 uint16_t *__restrict__ x_rot_f16) {
    const int32_t S = ws[1], E = ws[2];
    const Ht3RouteLayout L = ht3_route_layout(S, E);
    const int32_t *offsets = ws + 4, *slots = offsets + E + 2;
    const int32_t *xtile_bucket = slots + S + 2 * L.Tmax + 2 * L.WTmax;
    const int32_t *xtile_start = xtile_bucket + L.XTmax;

    const int64_t tile = static_cast<int64_t>(blockIdx.y);
    if (tile >= xtile_start[L.XTmax]) return;
    const int64_t blk = static_cast<int64_t>(blockIdx.x) * 4 + static_cast<int64_t>(threadIdx.x >> 5);
    if (blk * kFwhtBlockElems >= K) return;

    const int32_t bucket = xtile_bucket[tile], st = xtile_start[tile];
    const int rows = min(kRouteRX, offsets[bucket + 1] - st);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t col0 = blk * kFwhtBlockElems + static_cast<int64_t>(lane) * 4;

    if (bucket == E) {
        const uint32_t nan16 = 0x7e007e00u;
        for (int r = 0; r < rows; ++r) {
            const int64_t out_row = LinearIn ? static_cast<int64_t>(st + r) : static_cast<int64_t>(slots[st + r]);
            *reinterpret_cast<uint2 *>(x_rot_f16 + out_row * K + col0) = make_uint2(nan16, nan16);
        }
        return;
    }

    const float4 s = (su != nullptr)
                         ? *reinterpret_cast<const float4 *>(su + (su_per_expert ? static_cast<int64_t>(bucket) * K : 0) + col0)
                         : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    for (int r = 0; r < rows; ++r) {
        const int64_t s_idx = static_cast<int64_t>(st + r);
        const int64_t in_row = LinearIn ? s_idx : static_cast<int64_t>(slots[s_idx] / A);
        const int64_t out_row = LinearIn ? s_idx : static_cast<int64_t>(slots[s_idx]);
        const InT *xp = x + in_row * x_ld + col0;
        float v0, v1, v2, v3;
        if constexpr (sizeof(InT) == 2) {
            const uint2 raw = *reinterpret_cast<const uint2 *>(xp);
            v0 = fwht_bf16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
            v1 = fwht_bf16_to_f32(static_cast<uint16_t>(raw.x >> 16));
            v2 = fwht_bf16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
            v3 = fwht_bf16_to_f32(static_cast<uint16_t>(raw.y >> 16));
        } else {
            const float4 raw = *reinterpret_cast<const float4 *>(xp);
            v0 = raw.x;
            v1 = raw.y;
            v2 = raw.z;
            v3 = raw.w;
        }
        v0 *= s.x;
        v1 *= s.y;
        v2 *= s.z;
        v3 *= s.w;
        fwht128_wave(v0, v1, v2, v3, lane);
        v0 *= kInvSqrt128;
        v1 *= kInvSqrt128;
        v2 *= kInvSqrt128;
        v3 *= kInvSqrt128;
        uint2 out;
        out.x = static_cast<uint32_t>(fwht_f32_to_f16(v0)) | (static_cast<uint32_t>(fwht_f32_to_f16(v1)) << 16);
        out.y = static_cast<uint32_t>(fwht_f32_to_f16(v2)) | (static_cast<uint32_t>(fwht_f32_to_f16(v3)) << 16);
        *reinterpret_cast<uint2 *>(x_rot_f16 + out_row * K + col0) = out;
    }
}

void launch_ht3_in_rot_ids(const void *x, const Ht3ExpertsView &w, const int32_t *ids, int64_t M, int64_t A,
                           int64_t x_ld, bool x_stride_slot, Act act, uint16_t *x_rot_f16, uint32_t *err,
                           hipStream_t stream) {
    if (!w.su_per_expert && !x_stride_slot && x_ld == w.K) {
        fwht128_in_f16(x, w.su, x_rot_f16, M, w.K, act, stream);
        return;
    }
    const int64_t S = M * A;
    const dim3 grid(static_cast<unsigned>(((w.K / kFwhtBlockElems) + 3) / 4),
                    static_cast<unsigned>(S < 65535 ? S : 65535));
    if (act == Act::BF16) {
        if (x_stride_slot) {
            hipLaunchKernelGGL((ht3_fwht128_in_f16_experts_kernel<uint16_t, true>), grid, dim3(128), 0, stream,
                               static_cast<const uint16_t *>(x), w.su, ids, w.E, M, A, w.K, x_ld, x_rot_f16, err);
        } else {
            hipLaunchKernelGGL((ht3_fwht128_in_f16_experts_kernel<uint16_t, false>), grid, dim3(128), 0, stream,
                               static_cast<const uint16_t *>(x), w.su, ids, w.E, M, A, w.K, x_ld, x_rot_f16, err);
        }
    } else {
        if (x_stride_slot) {
            hipLaunchKernelGGL((ht3_fwht128_in_f16_experts_kernel<float, true>), grid, dim3(128), 0, stream,
                               static_cast<const float *>(x), w.su, ids, w.E, M, A, w.K, x_ld, x_rot_f16, err);
        } else {
            hipLaunchKernelGGL((ht3_fwht128_in_f16_experts_kernel<float, false>), grid, dim3(128), 0, stream,
                               static_cast<const float *>(x), w.su, ids, w.E, M, A, w.K, x_ld, x_rot_f16, err);
        }
    }
    FAF_HIP_CHECK(hipGetLastError(), "ht3_fwht128_in_f16_experts_kernel launch");
}

// ============================================================================
// Path 1: Per-slot raw decode (M = 1) & deduplicated raw decode (M = 2..32)
// Identical 4-tile (64 K-col, 3x128B coalesced) loop and LDS reduction order -> 0-ULP bit-identical!
// ============================================================================

__device__ __forceinline__ uint32_t ht3_load_u32_nt_saddr(const uint32_t *uniform_base, uint32_t lane_byte_off) {
#if defined(__HIP_DEVICE_COMPILE__)
    const auto *p = reinterpret_cast<const uint8_t *>(uniform_base);
    return __builtin_nontemporal_load(reinterpret_cast<const uint32_t *>(p + static_cast<uint64_t>(lane_byte_off)));
#else
    return ht4_load_u32_saddr(uniform_base, lane_byte_off);
#endif
}

template <int KS, bool XStrideSlot>
__global__ void __launch_bounds__(KS * 32, (KS >= 16) ? 2 : 4) HT4_CUMODE
    ht3_experts_raw_decode_kernel(const uint16_t *__restrict__ x_rot_f16, const uint32_t *__restrict__ q_u32,
                                  const int32_t *__restrict__ ids, float *__restrict__ y_rot, int64_t E, int64_t A,
                                  int64_t N, int64_t K, uint32_t *__restrict__ err) {
    const int64_t n_tile = static_cast<int64_t>(blockIdx.x);
    const int64_t slot = static_cast<int64_t>(blockIdx.z) * A + static_cast<int64_t>(blockIdx.y);
    const int wave_id = ht4_uniform_i32(static_cast<int>(threadIdx.x >> 5));
    const int lane = static_cast<int>(threadIdx.x & 31);

    const int32_t id = ids[slot];
    if (id < 0 || id >= E) {
        if (n_tile == 0 && wave_id == 0 && lane == 0) ht4_record_bad_expert(err, id, slot);
        if (wave_id == 0 && lane < 16) y_rot[slot * N + n_tile * 16 + lane] = __int_as_float(0x7fc00000);
        return;
    }

    const int64_t k_groups = K >> 6;  // K / 64 (each group = 4 K-tiles = 96 u32 words = 3 x 128B)
    const int64_t x_row = XStrideSlot ? slot : static_cast<int64_t>(blockIdx.z);
    const uint32_t w_lane_off = ht4_saddr_off(static_cast<uint32_t>(lane) * 4u);
    const uint32_t x_lane_off = ht4_saddr_off((lane >= 16) ? 16u : 0u);
    const uint16_t *x_ptr = ht4_uniform_ptr(x_rot_f16 + x_row * K + (static_cast<int64_t>(wave_id) << 6));
    const uint32_t *w_ptr =
        ht4_uniform_ptr(q_u32 + ((static_cast<int64_t>(id) * (N >> 4) + n_tile) * k_groups + wave_id) * 96);

    float acc = 0.0f;

    auto step_4tiles = [&](uint32_t u0, uint32_t u1, uint32_t u2, const uint16_t *xp) {
        uint32_t cur[4];
        ht3_4tiles_to_cur24(u0, u1, u2, lane, cur[0], cur[1], cur[2], cur[3]);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint4 xv = ht4_load_u4_saddr(xp + t * 16, x_lane_off);
            const uint32_t prev = __shfl(cur[t], (lane - 1) & 31, 32);
            uint32_t p01, p23, p45, p67;
            ht3_decode_cur24_to_f16x2_4<true>(prev, cur[t], p01, p23, p45, p67);
            acc = ht4_fdot2_u32(p01, xv.x, acc);
            acc = ht4_fdot2_u32(p23, xv.y, acc);
            acc = ht4_fdot2_u32(p45, xv.z, acc);
            acc = ht4_fdot2_u32(p67, xv.w, acc);
        }
    };

    int64_t kg = wave_id;
    if (kg < k_groups) {
        uint32_t u0 = ht4_load_u32_saddr(w_ptr, w_lane_off);
        uint32_t u1 = ht4_load_u32_saddr(w_ptr + 32, w_lane_off);
        uint32_t u2 = ht4_load_u32_saddr(w_ptr + 64, w_lane_off);
        for (; kg + KS < k_groups; kg += KS) {
            w_ptr += KS * 96;
            const uint32_t nu0 = ht4_load_u32_saddr(w_ptr, w_lane_off);
            const uint32_t nu1 = ht4_load_u32_saddr(w_ptr + 32, w_lane_off);
            const uint32_t nu2 = ht4_load_u32_saddr(w_ptr + 64, w_lane_off);
            step_4tiles(u0, u1, u2, x_ptr);
            u0 = nu0;
            u1 = nu1;
            u2 = nu2;
            x_ptr += KS * 64;
        }
        step_4tiles(u0, u1, u2, x_ptr);
    }

    acc += __shfl_xor(acc, 16, 32);

    __shared__ float lds[KS][16];
    if (lane < 16) lds[wave_id][lane] = acc;
    __syncthreads();
    if (wave_id == 0 && lane < 16) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < KS; ++w) sum += lds[w][lane];
        y_rot[slot * N + n_tile * 16 + lane] = sum;
    }
}

template <int KS, bool XStrideSlot, int SlotBatch = 4>
__global__ void __launch_bounds__(KS * 32, (KS >= 16) ? 2 : 4) HT4_CUMODE
    ht3_experts_raw_decode_dedup_kernel(const uint16_t *__restrict__ x_rot_f16, const uint32_t *__restrict__ q_u32,
                                        const int32_t *__restrict__ ws, float *__restrict__ y_rot, int64_t E,
                                        int64_t M, int64_t A, int64_t N, int64_t K) {
    const int32_t n_unique = ht4_uniform_i32(ws[0]);
    const int u = static_cast<int>(blockIdx.y);
    if (u >= n_unique) return;

    const int64_t n_tile = static_cast<int64_t>(blockIdx.x);
    const int wave_id = ht4_uniform_i32(static_cast<int>(threadIdx.x >> 5));
    const int lane = static_cast<int>(threadIdx.x & 31);

    const int64_t S = M * A;
    const int32_t *u_expert = ws + 1;
    const int32_t *u_count = u_expert + S;
    const int32_t *u_slots = u_count + S;

    const int32_t id = ht4_uniform_i32(u_expert[u]);
    const int cnt = ht4_uniform_i32(u_count[u]);
    const int32_t *slots = u_slots + u * kSmallDedupMaxM;

    if (id < 0 || id >= E) {
        if (wave_id == 0 && lane < 16) {
            const float qnan = __int_as_float(0x7fc00000);
            for (int r = 0; r < cnt; ++r) y_rot[static_cast<int64_t>(slots[r]) * N + n_tile * 16 + lane] = qnan;
        }
        return;
    }

    const int64_t k_groups = K >> 6;
    const uint32_t w_lane_off = ht4_saddr_off(static_cast<uint32_t>(lane) * 4u);
    const uint32_t x_lane_off = ht4_saddr_off((lane >= 16) ? 16u : 0u);
    const uint32_t *w_base =
        ht4_uniform_ptr(q_u32 + ((static_cast<int64_t>(id) * (N >> 4) + n_tile) * k_groups + wave_id) * 96);

    __shared__ float lds[SlotBatch][KS][16];

    for (int r0 = 0; r0 < cnt; r0 += SlotBatch) {
        const int batch = (cnt - r0 < SlotBatch) ? (cnt - r0) : SlotBatch;
        const uint16_t *x_ptrs[SlotBatch];
        float acc[SlotBatch];
#pragma unroll
        for (int r = 0; r < SlotBatch; ++r) {
            acc[r] = 0.0f;
            if (r < batch) {
                const int64_t slot = static_cast<int64_t>(slots[r0 + r]);
                const int64_t x_row = XStrideSlot ? slot : (slot / A);
                x_ptrs[r] = ht4_uniform_ptr(x_rot_f16 + x_row * K + (static_cast<int64_t>(wave_id) << 6));
            } else {
                x_ptrs[r] = nullptr;
            }
        }

        auto step_4tiles = [&](uint32_t u0, uint32_t u1, uint32_t u2, int64_t x_off) {
            uint32_t cur[4];
            ht3_4tiles_to_cur24(u0, u1, u2, lane, cur[0], cur[1], cur[2], cur[3]);
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const uint32_t prev = __shfl(cur[t], (lane - 1) & 31, 32);
                uint32_t p01, p23, p45, p67;
                ht3_decode_cur24_to_f16x2_4<true>(prev, cur[t], p01, p23, p45, p67);
#pragma unroll
                for (int r = 0; r < SlotBatch; ++r) {
                    if (r < batch) {
                        const uint4 xv = ht4_load_u4_saddr(x_ptrs[r] + x_off + t * 16, x_lane_off);
                        acc[r] = ht4_fdot2_u32(p01, xv.x, acc[r]);
                        acc[r] = ht4_fdot2_u32(p23, xv.y, acc[r]);
                        acc[r] = ht4_fdot2_u32(p45, xv.z, acc[r]);
                        acc[r] = ht4_fdot2_u32(p67, xv.w, acc[r]);
                    }
                }
            }
        };

        const uint32_t *w_ptr = w_base;
        int64_t kg = wave_id;
        int64_t x_off = 0;
        if (kg < k_groups) {
            uint32_t u0 = ht3_load_u32_nt_saddr(w_ptr, w_lane_off);
            uint32_t u1 = ht3_load_u32_nt_saddr(w_ptr + 32, w_lane_off);
            uint32_t u2 = ht3_load_u32_nt_saddr(w_ptr + 64, w_lane_off);
            for (; kg + KS < k_groups; kg += KS) {
                w_ptr += KS * 96;
                const uint32_t nu0 = ht3_load_u32_nt_saddr(w_ptr, w_lane_off);
                const uint32_t nu1 = ht3_load_u32_nt_saddr(w_ptr + 32, w_lane_off);
                const uint32_t nu2 = ht3_load_u32_nt_saddr(w_ptr + 64, w_lane_off);
                step_4tiles(u0, u1, u2, x_off);
                u0 = nu0;
                u1 = nu1;
                u2 = nu2;
                x_off += KS * 64;
            }
            step_4tiles(u0, u1, u2, x_off);
        }

#pragma unroll
        for (int r = 0; r < SlotBatch; ++r) {
            if (r < batch) {
                acc[r] += __shfl_xor(acc[r], 16, 32);
                if (lane < 16) lds[r][wave_id][lane] = acc[r];
            }
        }
        __syncthreads();
        if (wave_id == 0 && lane < 16) {
            for (int r = 0; r < batch; ++r) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < KS; ++w) sum += lds[r][w][lane];
                y_rot[static_cast<int64_t>(slots[r0 + r]) * N + n_tile * 16 + lane] = sum;
            }
        }
        if (r0 + SlotBatch < cnt) __syncthreads();
    }
}

// ============================================================================
// Decode epilogue for W1: FWHT-128 * w1.sv -> clamped_relu2 -> optional (* w2_su -> FWHT-128 -> F16)
// ============================================================================

template <typename ActT, bool OutRotF16>
__global__ void __launch_bounds__(128, 4) FAF_CUMODE
    ht3_fwht128_out_clamped_relu2_experts_kernel(const float *__restrict__ y_rot, const float *__restrict__ sv,
                                                 const float *__restrict__ w2_su, bool w2_su_per_expert,
                                                 const int32_t *__restrict__ ids, int64_t E, int64_t S, int64_t N,
                                                 float clamp_scale, void *__restrict__ h_out) {
    const int64_t blk = static_cast<int64_t>(blockIdx.x) * 4 + static_cast<int64_t>(threadIdx.x >> 5);
    if (blk * kFwhtBlockElems >= N) return;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t col0 = blk * kFwhtBlockElems + static_cast<int64_t>(lane) * 4;

    for (int64_t slot = static_cast<int64_t>(blockIdx.y); slot < S; slot += static_cast<int64_t>(gridDim.y)) {
        const int32_t id = ids[slot];
        if (id < 0 || id >= E) {
            if constexpr (OutRotF16) {
                const uint32_t nan16 = 0x7e007e00u;
                *reinterpret_cast<uint2 *>(static_cast<uint16_t *>(h_out) + slot * N + col0) = make_uint2(nan16, nan16);
            } else if constexpr (sizeof(ActT) == 2) {
                const uint32_t nan16 = 0x7fc07fc0u;
                *reinterpret_cast<uint2 *>(static_cast<uint16_t *>(h_out) + slot * N + col0) = make_uint2(nan16, nan16);
            } else {
                const float qnan = __int_as_float(0x7fc00000);
                *reinterpret_cast<float4 *>(static_cast<float *>(h_out) + slot * N + col0) =
                    make_float4(qnan, qnan, qnan, qnan);
            }
            continue;
        }
        const float4 raw = *reinterpret_cast<const float4 *>(y_rot + slot * N + col0);
        float v0 = raw.x, v1 = raw.y, v2 = raw.z, v3 = raw.w;
        fwht128_wave(v0, v1, v2, v3, lane);
        v0 *= kInvSqrt128;
        v1 *= kInvSqrt128;
        v2 *= kInvSqrt128;
        v3 *= kInvSqrt128;
        if (sv != nullptr) {
            const float4 sv4 = *reinterpret_cast<const float4 *>(sv + static_cast<int64_t>(id) * N + col0);
            v0 *= sv4.x;
            v1 *= sv4.y;
            v2 *= sv4.z;
            v3 *= sv4.w;
        }
        v0 = ht3_clamped_relu2_as_stored<ActT>(v0, clamp_scale);
        v1 = ht3_clamped_relu2_as_stored<ActT>(v1, clamp_scale);
        v2 = ht3_clamped_relu2_as_stored<ActT>(v2, clamp_scale);
        v3 = ht3_clamped_relu2_as_stored<ActT>(v3, clamp_scale);

        if constexpr (OutRotF16) {
            if (w2_su != nullptr) {
                const float *su_row = w2_su_per_expert ? (w2_su + static_cast<int64_t>(id) * N) : w2_su;
                const float4 su4 = *reinterpret_cast<const float4 *>(su_row + col0);
                v0 *= su4.x;
                v1 *= su4.y;
                v2 *= su4.z;
                v3 *= su4.w;
            }
            fwht128_wave(v0, v1, v2, v3, lane);
            uint2 out;
            out.x = static_cast<uint32_t>(fwht_f32_to_f16(v0 * kInvSqrt128)) |
                    (static_cast<uint32_t>(fwht_f32_to_f16(v1 * kInvSqrt128)) << 16);
            out.y = static_cast<uint32_t>(fwht_f32_to_f16(v2 * kInvSqrt128)) |
                    (static_cast<uint32_t>(fwht_f32_to_f16(v3 * kInvSqrt128)) << 16);
            *reinterpret_cast<uint2 *>(static_cast<uint16_t *>(h_out) + slot * N + col0) = out;
        } else if constexpr (sizeof(ActT) == 2) {
            uint2 out;
            out.x = static_cast<uint32_t>(f32_to_bf16_bits(v0)) | (static_cast<uint32_t>(f32_to_bf16_bits(v1)) << 16);
            out.y = static_cast<uint32_t>(f32_to_bf16_bits(v2)) | (static_cast<uint32_t>(f32_to_bf16_bits(v3)) << 16);
            *reinterpret_cast<uint2 *>(static_cast<uint16_t *>(h_out) + slot * N + col0) = out;
        } else {
            *reinterpret_cast<float4 *>(static_cast<float *>(h_out) + slot * N + col0) = make_float4(v0, v1, v2, v3);
        }
    }
}

// ============================================================================
// Decode epilogue for W2: fused per-slot register FWHT-128 * w2.sv + weighted combine + optional RMSNorm.
// 8 waves (256 threads) per token m: each wave handles 128-element FWHT blocks (768 = 6 waves, 1 pass!).
// Preserves exact a = 0..A-1 reduction order -> 100% 0-ULP bit-identical across M = 1..16.
// ============================================================================

template <typename T>
__launch_bounds__(256) __global__
void ht3_combine_fwht_reduce_rmsnorm_kernel(const float *__restrict__ y_rot, const float *__restrict__ w2_sv,
                                            const int32_t *__restrict__ ids, const float *__restrict__ coef,
                                            int64_t E, int64_t M, int64_t A, int64_t K_out,
                                            const float *__restrict__ norm_w, float eps, T *__restrict__ y) {
    __shared__ float s_red[8];
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int64_t n_blocks = K_out >> 7;  // K_out / 128

    // Fast 1-pass path for K_out <= 1024 (n_blocks <= 8, e.g. Mistral 5 K_out = 768 -> 6 blocks).
    if (n_blocks <= 8) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        const bool active = (wave < n_blocks);
        const int64_t col0 = static_cast<int64_t>(wave) * 128 + static_cast<int64_t>(lane) * 4;
        if (active) {
            for (int64_t a = 0; a < A; ++a) {
                const int64_t ma = m * A + a;
                const int32_t eid = ids[ma];
                const float c = coef[ma];
                if (eid >= 0 && eid < E && c != 0.0f) {
                    const float4 raw = *reinterpret_cast<const float4 *>(y_rot + ma * K_out + col0);
                    float v0 = raw.x, v1 = raw.y, v2 = raw.z, v3 = raw.w;
                    fwht128_wave(v0, v1, v2, v3, lane);
                    v0 *= kInvSqrt128;
                    v1 *= kInvSqrt128;
                    v2 *= kInvSqrt128;
                    v3 *= kInvSqrt128;
                    if (w2_sv != nullptr) {
                        const float4 sv4 =
                            *reinterpret_cast<const float4 *>(w2_sv + static_cast<int64_t>(eid) * K_out + col0);
                        v0 *= sv4.x;
                        v1 *= sv4.y;
                        v2 *= sv4.z;
                        v3 *= sv4.w;
                    }
                    a0 += c * v0;
                    a1 += c * v1;
                    a2 += c * v2;
                    a3 += c * v3;
                }
            }
        }
        if (norm_w != nullptr) {
            float ss = 0.0f;
            if (active) {
                a0 = as_stored<T>(a0);
                a1 = as_stored<T>(a1);
                a2 = as_stored<T>(a2);
                a3 = as_stored<T>(a3);
                ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
            }
            ss = ht3_wave32_sum(ss);
            if (lane == 0) s_red[wave] = ss;
            __syncthreads();
            if (wave == 0) {
                float s = (lane < 8) ? s_red[lane] : 0.0f;
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) s += __shfl_down(s, off, 32);
                if (lane == 0) s_red[0] = rsqrtf(s / static_cast<float>(K_out) + eps);
            }
            __syncthreads();
            if (active) {
                const float inv = s_red[0];
                const float4 nw = *reinterpret_cast<const float4 *>(norm_w + col0);
                a0 = a0 * inv * nw.x;
                a1 = a1 * inv * nw.y;
                a2 = a2 * inv * nw.z;
                a3 = a3 * inv * nw.w;
            }
        }
        if (active) {
            if constexpr (sizeof(T) == 2) {
                uint2 out;
                out.x = static_cast<uint32_t>(f32_to_bf16_bits(a0)) | (static_cast<uint32_t>(f32_to_bf16_bits(a1)) << 16);
                out.y = static_cast<uint32_t>(f32_to_bf16_bits(a2)) | (static_cast<uint32_t>(f32_to_bf16_bits(a3)) << 16);
                *reinterpret_cast<uint2 *>(y + m * K_out + col0) = out;
            } else {
                *reinterpret_cast<float4 *>(y + m * K_out + col0) = make_float4(a0, a1, a2, a3);
            }
        }
        return;
    }

    // General path for K_out > 1024 (loops over 8-block stripes).
    float ss_local = 0.0f;
    for (int64_t blk = wave; blk < n_blocks; blk += 8) {
        const int64_t col0 = blk * 128 + static_cast<int64_t>(lane) * 4;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int64_t a = 0; a < A; ++a) {
            const int64_t ma = m * A + a;
            const int32_t eid = ids[ma];
            const float c = coef[ma];
            if (eid >= 0 && eid < E && c != 0.0f) {
                const float4 raw = *reinterpret_cast<const float4 *>(y_rot + ma * K_out + col0);
                float v0 = raw.x, v1 = raw.y, v2 = raw.z, v3 = raw.w;
                fwht128_wave(v0, v1, v2, v3, lane);
                v0 *= kInvSqrt128;
                v1 *= kInvSqrt128;
                v2 *= kInvSqrt128;
                v3 *= kInvSqrt128;
                if (w2_sv != nullptr) {
                    const float4 sv4 =
                        *reinterpret_cast<const float4 *>(w2_sv + static_cast<int64_t>(eid) * K_out + col0);
                    v0 *= sv4.x;
                    v1 *= sv4.y;
                    v2 *= sv4.z;
                    v3 *= sv4.w;
                }
                a0 += c * v0;
                a1 += c * v1;
                a2 += c * v2;
                a3 += c * v3;
            }
        }
        if (norm_w != nullptr) {
            a0 = as_stored<T>(a0);
            a1 = as_stored<T>(a1);
            a2 = as_stored<T>(a2);
            a3 = as_stored<T>(a3);
            ss_local += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
        }
        if constexpr (sizeof(T) == 2) {
            uint2 out;
            out.x = static_cast<uint32_t>(f32_to_bf16_bits(a0)) | (static_cast<uint32_t>(f32_to_bf16_bits(a1)) << 16);
            out.y = static_cast<uint32_t>(f32_to_bf16_bits(a2)) | (static_cast<uint32_t>(f32_to_bf16_bits(a3)) << 16);
            *reinterpret_cast<uint2 *>(y + m * K_out + col0) = out;
        } else {
            *reinterpret_cast<float4 *>(y + m * K_out + col0) = make_float4(a0, a1, a2, a3);
        }
    }
    if (norm_w == nullptr) return;
    ss_local = ht3_wave32_sum(ss_local);
    if (lane == 0) s_red[wave] = ss_local;
    __syncthreads();
    if (wave == 0) {
        float s = (lane < 8) ? s_red[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) s += __shfl_down(s, off, 32);
        if (lane == 0) s_red[0] = rsqrtf(s / static_cast<float>(K_out) + eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    for (int64_t blk = wave; blk < n_blocks; blk += 8) {
        const int64_t col0 = blk * 128 + static_cast<int64_t>(lane) * 4;
        const float4 nw = *reinterpret_cast<const float4 *>(norm_w + col0);
        if constexpr (sizeof(T) == 2) {
            const uint2 raw = *reinterpret_cast<const uint2 *>(y + m * K_out + col0);
            float a0 = bf16_bits_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu)) * inv * nw.x;
            float a1 = bf16_bits_to_f32(static_cast<uint16_t>(raw.x >> 16)) * inv * nw.y;
            float a2 = bf16_bits_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu)) * inv * nw.z;
            float a3 = bf16_bits_to_f32(static_cast<uint16_t>(raw.y >> 16)) * inv * nw.w;
            uint2 out;
            out.x = static_cast<uint32_t>(f32_to_bf16_bits(a0)) | (static_cast<uint32_t>(f32_to_bf16_bits(a1)) << 16);
            out.y = static_cast<uint32_t>(f32_to_bf16_bits(a2)) | (static_cast<uint32_t>(f32_to_bf16_bits(a3)) << 16);
            *reinterpret_cast<uint2 *>(y + m * K_out + col0) = out;
        } else {
            const float4 raw = *reinterpret_cast<const float4 *>(y + m * K_out + col0);
            *reinterpret_cast<float4 *>(y + m * K_out + col0) =
                make_float4(raw.x * inv * nw.x, raw.y * inv * nw.y, raw.z * inv * nw.z, raw.w * inv * nw.w);
        }
    }
}

// ============================================================================
// Path 2: Grouped WMMA gather (clamped_relu2 + optional W2 FWHT->F16) & combine
// Uses wtile (BM = 64), BN = 128, BK = 32 (15,360 B LDS, 50% occupancy) with
// 4-tile 3x128B coalesced weight fetches amortized across 2 BK=32 sub-steps (64 K-cols).
// ============================================================================

__device__ __forceinline__ wmma_f16x16 ht3_decode_wmma_b(uint32_t cur24, int lane) {
    const uint32_t prev24 = __shfl(cur24, (lane - 1) & 31, 32);
    uint32_t a0, a1, a2, a3;
    ht3_decode_cur24_to_f16x2_4<false>(prev24, cur24, a0, a1, a2, a3);
    const uint32_t b0 = __shfl_xor(a0, 16, 32);
    const uint32_t b1 = __shfl_xor(a1, 16, 32);
    const uint32_t b2 = __shfl_xor(a2, 16, 32);
    const uint32_t b3 = __shfl_xor(a3, 16, 32);
    const bool upper = (lane >= 16);
    const wmma_u32x8 bv = {
        upper ? b0 : a0, upper ? b1 : a1, upper ? b2 : a2, upper ? b3 : a3,
        upper ? a0 : b0, upper ? a1 : b1, upper ? a2 : b2, upper ? a3 : b3,
    };
    return __builtin_bit_cast(wmma_f16x16, bv);
}

// Mode 0 (Gather): reads x via slots (or slot if XStrideSlot), writes linear grouped h[st+r, 0..N) with h_ld;
//   applies FWHT-128 * w1.sv -> clamped_relu2 -> optional (* w2_su -> FWHT-128 -> F16).
// Mode 1 (Combine): reads linear grouped h_rot_f16[st+r, 0..K) with h_ld, writes unrotated partial[slots[st+r], 0..N)
//   (FP32 or BF16) after FWHT-128 * w2.sv.
template <bool IsCombine, bool XStrideSlot, typename ActT, typename OutT, bool OutRotF16>
__global__ void __launch_bounds__(256, 2)
    grouped_ht3_wmma_kernel(const uint16_t *__restrict__ x_rot_f16, const uint32_t *__restrict__ q_u32,
                            const float *__restrict__ sv, const float *__restrict__ w2_su, bool w2_su_per_expert,
                            const int32_t *__restrict__ ws, int64_t A, int64_t N, int64_t K, int64_t x_ld,
                            int64_t out_ld, float clamp_scale, OutT *__restrict__ out) {
    constexpr int BM = kRouteRW;  // 64
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int kLd = BK + 8;   // 40
    constexpr int kFwLd = BN + 4; // 132

    __shared__ union {
        struct {
            __attribute__((aligned(16))) uint16_t xs[BM * kLd];
            __attribute__((aligned(16))) uint16_t ws[BN * kLd];
        };
        __attribute__((aligned(16))) uint16_t xs_pp[2][32 * kLd];
        float fw[16 * kFwLd];
    } smem;
    __shared__ int64_t xoff[BM], ooff[BM];

    const int32_t S = ws[1], E = ws[2];
    const Ht3RouteLayout L = ht3_route_layout(S, E);
    const int32_t *offsets = ws + 4, *slots = offsets + E + 2;
    const int32_t *wtile_bucket = slots + S + 2 * L.Tmax;
    const int32_t *wtile_start = wtile_bucket + L.WTmax;

    const int64_t tile = static_cast<int64_t>(blockIdx.y);
    if (tile >= ws[3]) return;  // n_wtiles
    const int32_t bucket = wtile_bucket[tile], st = wtile_start[tile];
    const int rows = min(BM, offsets[bucket + 1] - st);
    const int64_t bn_base = static_cast<int64_t>(blockIdx.x) * BN;
    const int tid = static_cast<int>(threadIdx.x);

    if (tid < rows) {
        const int64_t s_idx = static_cast<int64_t>(st + tid);
        const int64_t slot = static_cast<int64_t>(slots[s_idx]);
        if constexpr (IsCombine) {
            xoff[tid] = s_idx * x_ld;
            ooff[tid] = slot * out_ld;
        } else {
            xoff[tid] = (XStrideSlot ? slot : (slot / A)) * x_ld;
            ooff[tid] = s_idx * out_ld;
        }
    }
    lds_barrier();

    if (bucket == E) {
        for (int i = tid; i < rows * BN; i += 256) {
            const int r = i >> 7, c = i & 127;
            OutT *p = out + ooff[r] + bn_base + c;
            if constexpr (sizeof(OutT) == 2) *reinterpret_cast<uint16_t *>(p) = OutRotF16 ? 0x7e00u : 0x7fc0u;
            else *p = __int_as_float(0x7fc00000);
        }
        return;
    }

    const int wave = ht4_uniform_i32(tid >> 5), lane = tid & 31;
    const int64_t k_groups = K >> 6;  // K / 64 (4 tiles = 96 u32 words)
    const int64_t my_n_tile = static_cast<int64_t>(bucket) * (N >> 4) + (bn_base >> 4) + wave;
    const uint32_t w_lane_off = ht4_saddr_off(static_cast<uint32_t>(lane) * 4u);
    const uint32_t *w_ptr = ht4_uniform_ptr(q_u32 + my_n_tile * k_groups * 96);

    const auto load_sv4 = [&]() -> float4 {
        if (sv == nullptr) return make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        return *reinterpret_cast<const float4 *>(sv + static_cast<int64_t>(bucket) * N + bn_base +
                                                 static_cast<int64_t>(lane) * 4);
    };
    const auto load_w2_su4 = [&]() -> float4 {
        if (w2_su == nullptr) return make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        const float *row = w2_su_per_expert ? (w2_su + static_cast<int64_t>(bucket) * N) : w2_su;
        return *reinterpret_cast<const float4 *>(row + bn_base + static_cast<int64_t>(lane) * 4);
    };

    const auto emit_strip = [&](int r, int lr, const float4 &sv4, const float4 &su4) {
        if (r >= rows) return;
        const int64_t fw_col0 = bn_base + static_cast<int64_t>(lane) * 4;
        const float4 raw = *reinterpret_cast<const float4 *>(smem.fw + lr * kFwLd + lane * 4);
        float v0 = raw.x, v1 = raw.y, v2 = raw.z, v3 = raw.w;
        fwht128_wave(v0, v1, v2, v3, lane);
        v0 *= kInvSqrt128 * sv4.x;
        v1 *= kInvSqrt128 * sv4.y;
        v2 *= kInvSqrt128 * sv4.z;
        v3 *= kInvSqrt128 * sv4.w;
        if constexpr (!IsCombine) {
            v0 = ht3_clamped_relu2_as_stored<ActT>(v0, clamp_scale);
            v1 = ht3_clamped_relu2_as_stored<ActT>(v1, clamp_scale);
            v2 = ht3_clamped_relu2_as_stored<ActT>(v2, clamp_scale);
            v3 = ht3_clamped_relu2_as_stored<ActT>(v3, clamp_scale);
            if constexpr (OutRotF16) {
                v0 *= su4.x;
                v1 *= su4.y;
                v2 *= su4.z;
                v3 *= su4.w;
                fwht128_wave(v0, v1, v2, v3, lane);
                uint2 p;
                p.x = static_cast<uint32_t>(fwht_f32_to_f16(v0 * kInvSqrt128)) |
                      (static_cast<uint32_t>(fwht_f32_to_f16(v1 * kInvSqrt128)) << 16);
                p.y = static_cast<uint32_t>(fwht_f32_to_f16(v2 * kInvSqrt128)) |
                      (static_cast<uint32_t>(fwht_f32_to_f16(v3 * kInvSqrt128)) << 16);
                *reinterpret_cast<uint2 *>(out + ooff[r] + fw_col0) = p;
                return;
            }
        }
        OutT *yp = out + ooff[r] + fw_col0;
        if constexpr (sizeof(OutT) == 2) {
            uint2 p;
            p.x = static_cast<uint32_t>(f32_to_bf16_bits(v0)) | (static_cast<uint32_t>(f32_to_bf16_bits(v1)) << 16);
            p.y = static_cast<uint32_t>(f32_to_bf16_bits(v2)) | (static_cast<uint32_t>(f32_to_bf16_bits(v3)) << 16);
            *reinterpret_cast<uint2 *>(yp) = p;
        } else {
            *reinterpret_cast<float4 *>(yp) = make_float4(v0, v1, v2, v3);
        }
    };

    // Fast path for rows <= 32 (tm = 1 or 2): 8 waves own 1x16 cols in registers, double-buffered xs_pp.
    auto run_fast = [&](auto tma_c) {
        constexpr int TMA = decltype(tma_c)::value;
        wmma_f32x8 acc[TMA];
#pragma unroll
        for (int i = 0; i < TMA; ++i) acc[i] = wmma_f32x8{0, 0, 0, 0, 0, 0, 0, 0};

        const int x_r = tid >> 2, x_c8 = (tid & 3) * 8;
        const uint16_t *x_ptr = (tid < TMA * 64 && x_r < rows) ? (x_rot_f16 + xoff[x_r] + x_c8) : nullptr;
        uint32_t u0 = ht4_load_u32_saddr(w_ptr, w_lane_off);
        uint32_t u1 = ht4_load_u32_saddr(w_ptr + 32, w_lane_off);
        uint32_t u2 = ht4_load_u32_saddr(w_ptr + 64, w_lane_off);
        uint4 x_pf = x_ptr ? *reinterpret_cast<const uint4 *>(x_ptr) : make_uint4(0, 0, 0, 0);

        int buf = 0;
        for (int64_t k0 = 0; k0 < K; k0 += 64) {
            uint32_t cur[4];
            ht3_4tiles_to_cur24(u0, u1, u2, lane, cur[0], cur[1], cur[2], cur[3]);
            const bool has_next_grp = (k0 + 64 < K);
            if (has_next_grp) {
                w_ptr += 96;
                u0 = ht4_load_u32_saddr(w_ptr, w_lane_off);
                u1 = ht4_load_u32_saddr(w_ptr + 32, w_lane_off);
                u2 = ht4_load_u32_saddr(w_ptr + 64, w_lane_off);
            }

#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                if (tid < TMA * 64) {
                    *reinterpret_cast<uint4 *>(smem.xs_pp[buf] + x_r * kLd + x_c8) = x_pf;
                }
                lds_barrier();

                const int64_t next_k = k0 + sub * 32 + 32;
                if (next_k < K && x_ptr) {
                    x_pf = *reinterpret_cast<const uint4 *>(x_ptr + next_k);
                }

#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    const wmma_f16x16 b = ht3_decode_wmma_b(cur[sub * 2 + kk], lane);
#pragma unroll
                    for (int i = 0; i < TMA; ++i) {
                        const wmma_f16x16 a = wmma_load_rows_a16_f16(smem.xs_pp[buf] + (16 * i) * kLd + kk * 16, kLd);
                        acc[i] = wmma_f16(a, b, acc[i]);
                    }
                }
                buf ^= 1;
            }
        }

        lds_barrier();
        const float4 sv4 = load_sv4();
        const float4 su4 = (!IsCombine && OutRotF16) ? load_w2_su4() : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        const int lc = wave * 16 + (lane & 15);
#pragma unroll
        for (int cm = 0; cm < TMA; ++cm) {
            if (cm * 16 >= rows) break;
#pragma unroll
            for (int v = 0; v < 8; ++v) smem.fw[wmma_c_row(v) * kFwLd + lc] = acc[cm][v];
            lds_barrier();
#pragma unroll
            for (int sr = 0; sr < 2; ++sr) {
                const int lr = wave * 2 + sr;
                emit_strip(cm * 16 + lr, lr, sv4, su4);
            }
            if (cm + 1 < TMA && (cm + 1) * 16 < rows) lds_barrier();
        }
    };

    // Full 64-row tile (33..64 rows): 2x4 waves share smem.ws (15,360 B LDS, 50% occupancy), TM=2 TN=2.
    auto run_full = [&]() {
        constexpr int TM = 2;
        constexpr int TN = 2;
        const int w_row = wave >> 2, w_col = wave & 3;
        const int wr0 = w_row * (TM * 16), wc0 = w_col * 32;

        wmma_f32x8 acc[TM][TN];
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j) acc[i][j] = wmma_f32x8{0, 0, 0, 0, 0, 0, 0, 0};

        const int x_r = tid >> 2, x_c8 = (tid & 3) * 8;
        const uint16_t *x_ptr = (x_r < rows) ? (x_rot_f16 + xoff[x_r] + x_c8) : nullptr;
        const int ws_row = wave * 16 + (lane & 15);
        const int w_k_half = (lane >= 16) ? 8 : 0;

        auto decode_2tiles = [&](uint32_t c_a, uint32_t c_b, uint4 (&wp)[2]) {
            const uint32_t pa = __shfl(c_a, (lane - 1) & 31, 32);
            const uint32_t pb = __shfl(c_b, (lane - 1) & 31, 32);
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            ht3_decode_cur24_to_f16x2_4<false>(pa, c_a, a0, a1, a2, a3);
            ht3_decode_cur24_to_f16x2_4<false>(pb, c_b, b0, b1, b2, b3);
            wp[0] = make_uint4(a0, a1, a2, a3);
            wp[1] = make_uint4(b0, b1, b2, b3);
        };

        uint32_t u0 = ht4_load_u32_saddr(w_ptr, w_lane_off);
        uint32_t u1 = ht4_load_u32_saddr(w_ptr + 32, w_lane_off);
        uint32_t u2 = ht4_load_u32_saddr(w_ptr + 64, w_lane_off);
        uint4 x_pf = x_ptr ? *reinterpret_cast<const uint4 *>(x_ptr) : make_uint4(0, 0, 0, 0);

        uint32_t c0, c1, c2, c3;
        ht3_4tiles_to_cur24(u0, u1, u2, lane, c0, c1, c2, c3);
        uint4 w_pf[2];
        decode_2tiles(c0, c1, w_pf);

        for (int64_t k0 = 0; k0 < K; k0 += 64) {
            const bool has_next_grp = (k0 + 64 < K);
            if (has_next_grp) {
                w_ptr += 96;
                u0 = ht4_load_u32_saddr(w_ptr, w_lane_off);
                u1 = ht4_load_u32_saddr(w_ptr + 32, w_lane_off);
                u2 = ht4_load_u32_saddr(w_ptr + 64, w_lane_off);
            }

            // Sub-step 0 (k0 + 0..31)
            *reinterpret_cast<uint4 *>(smem.xs + x_r * kLd + x_c8) = x_pf;
            *reinterpret_cast<uint4 *>(smem.ws + ws_row * kLd + w_k_half) = w_pf[0];
            *reinterpret_cast<uint4 *>(smem.ws + ws_row * kLd + 16 + w_k_half) = w_pf[1];
            lds_barrier();

            if (x_ptr) x_pf = *reinterpret_cast<const uint4 *>(x_ptr + k0 + 32);

#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                wmma_f16x16 b[TN];
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    b[j] = wmma_load_rows_a16_f16(smem.ws + (wc0 + 16 * j) * kLd + kk * 16, kLd);
                }
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const wmma_f16x16 a = wmma_load_rows_a16_f16(smem.xs + (wr0 + 16 * i) * kLd + kk * 16, kLd);
#pragma unroll
                    for (int j = 0; j < TN; ++j) acc[i][j] = wmma_f16(a, b[j], acc[i][j]);
                }
                if (kk == 0) decode_2tiles(c2, c3, w_pf);
            }
            lds_barrier();

            // Sub-step 1 (k0 + 32..63)
            *reinterpret_cast<uint4 *>(smem.xs + x_r * kLd + x_c8) = x_pf;
            *reinterpret_cast<uint4 *>(smem.ws + ws_row * kLd + w_k_half) = w_pf[0];
            *reinterpret_cast<uint4 *>(smem.ws + ws_row * kLd + 16 + w_k_half) = w_pf[1];
            lds_barrier();

            if (has_next_grp && x_ptr) x_pf = *reinterpret_cast<const uint4 *>(x_ptr + k0 + 64);

#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                wmma_f16x16 b[TN];
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    b[j] = wmma_load_rows_a16_f16(smem.ws + (wc0 + 16 * j) * kLd + kk * 16, kLd);
                }
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const wmma_f16x16 a = wmma_load_rows_a16_f16(smem.xs + (wr0 + 16 * i) * kLd + kk * 16, kLd);
#pragma unroll
                    for (int j = 0; j < TN; ++j) acc[i][j] = wmma_f16(a, b[j], acc[i][j]);
                }
                if (kk == 0 && has_next_grp) {
                    ht3_4tiles_to_cur24(u0, u1, u2, lane, c0, c1, c2, c3);
                    decode_2tiles(c0, c1, w_pf);
                }
            }
            lds_barrier();
        }

        const float4 sv4 = load_sv4();
        const float4 su4 = (!IsCombine && OutRotF16) ? load_w2_su4() : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        const int col_in_tile = lane & 15;
        constexpr int kStrips = BM / 16;  // 4
#pragma unroll
        for (int cm = 0; cm < kStrips; ++cm) {
            if (cm * 16 >= rows) break;
            const int target_w_row = cm / TM;
            const int target_i = cm % TM;
            if (w_row == target_w_row) {
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const int lc = wc0 + 16 * j + col_in_tile;
#pragma unroll
                    for (int v = 0; v < 8; ++v) smem.fw[wmma_c_row(v) * kFwLd + lc] = acc[target_i][j][v];
                }
            }
            lds_barrier();
#pragma unroll
            for (int sr = 0; sr < 2; ++sr) {
                const int lr = wave * 2 + sr;
                emit_strip(cm * 16 + lr, lr, sv4, su4);
            }
            if ((cm + 1) * 16 < rows && cm + 1 < kStrips) lds_barrier();
        }
    };

    const int tm = (rows + 15) >> 4;
    if (tm <= 1) run_fast(std::integral_constant<int, 1>{});
    else if (tm == 2) run_fast(std::integral_constant<int, 2>{});
    else run_full();
}

// ============================================================================
// Grouped combine reduction + optional RMSNorm + optional y_packed_f16
// (mirrors mxfp4_combine_reduce_rmsnorm_kernel)
// ============================================================================

template <typename T, typename PartialT = float>
__launch_bounds__(256) __global__
void ht3_combine_reduce_kernel(const PartialT *__restrict__ partial, const int32_t *__restrict__ ids,
                               const float *__restrict__ coef, int64_t E, int64_t M, int64_t A, int64_t K_out,
                               T *__restrict__ y) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= M * K_out) return;
    const int64_t m = idx / K_out;
    const int64_t n = idx % K_out;
    float acc = 0.0f;
    for (int64_t a = 0; a < A; ++a) {
        const int64_t ma = m * A + a;
        const int32_t eid = ids[ma];
        const float c = coef[ma];
        if (eid >= 0 && eid < E && c != 0.0f) {
            acc += c * ht3_load_partial_f32(partial, ma * K_out + n);
        }
    }
    store(y, idx, acc);
}

template <typename T, typename PartialT = float>
__launch_bounds__(256) __global__
void ht3_combine_reduce_rmsnorm_kernel(const PartialT *__restrict__ partial, const int32_t *__restrict__ ids,
                                       const float *__restrict__ coef, int64_t E, int64_t M, int64_t A, int64_t K_out,
                                       const float *__restrict__ norm_w, float eps, T *__restrict__ y,
                                       uint16_t *__restrict__ y_packed_f16, int64_t R_pad) {
    __shared__ float s_red[8];
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    float vals[8];
    float ss = 0.0f;
    int k = 0;
    for (int64_t n = tid; n < K_out; n += 256, ++k) {
        float acc = 0.0f;
        for (int64_t a = 0; a < A; ++a) {
            const int64_t ma = m * A + a;
            const int32_t eid = ids[ma];
            const float c = coef[ma];
            if (eid >= 0 && eid < E && c != 0.0f) {
                acc += c * ht3_load_partial_f32(partial, ma * K_out + n);
            }
        }
        const float v = as_stored<T>(acc);
        vals[k] = v;
        ss += v * v;
    }
    ss = ht3_wave32_sum(ss);
    if (lane == 0) s_red[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float s = (lane < 8) ? s_red[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) s += __shfl_down(s, off, 32);
        if (lane == 0) s_red[0] = rsqrtf(s / static_cast<float>(K_out) + eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    k = 0;
    for (int64_t n = tid; n < K_out; n += 256, ++k) {
        const float out_f = vals[k] * inv * norm_w[n];
        if constexpr (sizeof(T) == 2) {
            const uint16_t b = f32_to_bf16_bits(out_f);
            if (y != nullptr) y[m * K_out + n] = b;
            if (y_packed_f16 != nullptr) {
                const int64_t kb = n >> 4;
                const int64_t col16 = n & 15;
                y_packed_f16[(kb * R_pad + m) * 16 + col16] = ht3_bf16_bits_to_f16_rtz(b);
                if (m == M - 1 && M < R_pad) {
                    for (int64_t r = M; r < R_pad; ++r) y_packed_f16[(kb * R_pad + r) * 16 + col16] = 0;
                }
            }
        } else {
            store(y, m * K_out + n, out_f);
        }
    }
}

template <typename T, typename PartialT>
void launch_ht3_combine_reduce_t(const PartialT *partial, const int32_t *ids, const float *coef, int64_t E, int64_t M,
                                 int64_t A, int64_t K_out, T *y, const float *norm_w, float norm_eps,
                                 hipStream_t stream, uint16_t *y_packed_f16) {
    if (norm_w != nullptr && K_out <= 2048) {
        const int64_t r_pad = (M + 15) & ~int64_t(15);
        hipLaunchKernelGGL((ht3_combine_reduce_rmsnorm_kernel<T, PartialT>), dim3(static_cast<unsigned>(M)), dim3(256),
                           0, stream, partial, ids, coef, E, M, A, K_out, norm_w, norm_eps, y, y_packed_f16, r_pad);
    } else {
        FAF_CHECK(y_packed_f16 == nullptr && y != nullptr,
                  "ht3_combine_reduce: y_packed_f16 requires norm_w and K_out <= 2048");
        const dim3 rgrid(static_cast<unsigned>((M * K_out + 255) / 256));
        hipLaunchKernelGGL((ht3_combine_reduce_kernel<T, PartialT>), rgrid, dim3(256), 0, stream, partial, ids, coef,
                           E, M, A, K_out, y);
    }
    FAF_HIP_CHECK(hipGetLastError(), "ht3_combine_reduce launch");
}

}  // namespace

// ============================================================================
// Public entry points
// ============================================================================

// Uniform K-split shared by per-slot and dedup combine so FP32 reduction order stays bit-identical across M=1..32.
inline int ht3_combine_ks(int64_t K) {
    if (K >= 4096) return 16;
    if (K > 1024) return 8;
    return 4;
}

void linear_ht3_experts_gather_clamped_relu2(const void *x, const Ht3ExpertsView &w1, const int32_t *ids, int64_t M,
                                             int64_t A, void *h, float clamp_scale, Act act, Ht3MoeScratch &sc,
                                             uint32_t *err, hipStream_t stream, const float *w2_su,
                                             bool w2_su_per_expert, bool force_h_rot_f16) {
    if (M <= 0 || A <= 0) return;
    check_ht3_experts_view("linear_ht3_experts_gather_clamped_relu2", w1);
    ht4_check_acts("linear_ht3_experts_gather_clamped_relu2", act, act);
    FAF_CHECK(x != nullptr && ids != nullptr && h != nullptr, "linear_ht3_experts_gather_clamped_relu2: null arg");

    const int64_t S = M * A;
    sc.ensure_x(w1.su_per_expert ? S * w1.K : M * w1.K);
    sc.ensure_y(S * w1.N);
    launch_ht3_in_rot_ids(x, w1, ids, M, A, w1.K, false, act, sc.x_f16, err, stream);

    constexpr int KS = 4;
    const dim3 grid(static_cast<unsigned>(w1.N >> 4), static_cast<unsigned>(A), static_cast<unsigned>(M));
    if (w1.su_per_expert) {
        hipLaunchKernelGGL((ht3_experts_raw_decode_kernel<KS, true>), grid, dim3(KS * 32), 0, stream, sc.x_f16,
                           reinterpret_cast<const uint32_t *>(w1.q), ids, sc.y_f32, w1.E, A, w1.N, w1.K, err);
    } else {
        hipLaunchKernelGGL((ht3_experts_raw_decode_kernel<KS, false>), grid, dim3(KS * 32), 0, stream, sc.x_f16,
                           reinterpret_cast<const uint32_t *>(w1.q), ids, sc.y_f32, w1.E, A, w1.N, w1.K, err);
    }
    FAF_HIP_CHECK(hipGetLastError(), "ht3_experts_raw_decode_kernel (W1) launch");

    const bool out_rot_f16 = (w2_su != nullptr) || force_h_rot_f16;
    const dim3 egrid(static_cast<unsigned>(((w1.N / kFwhtBlockElems) + 3) / 4),
                     static_cast<unsigned>(S < 65535 ? S : 65535));
    if (act == Act::BF16) {
        if (out_rot_f16) {
            hipLaunchKernelGGL((ht3_fwht128_out_clamped_relu2_experts_kernel<uint16_t, true>), egrid, dim3(128), 0,
                               stream, sc.y_f32, w1.sv, w2_su, w2_su_per_expert, ids, w1.E, S, w1.N, clamp_scale, h);
        } else {
            hipLaunchKernelGGL((ht3_fwht128_out_clamped_relu2_experts_kernel<uint16_t, false>), egrid, dim3(128), 0,
                               stream, sc.y_f32, w1.sv, nullptr, false, ids, w1.E, S, w1.N, clamp_scale, h);
        }
    } else {
        if (out_rot_f16) {
            hipLaunchKernelGGL((ht3_fwht128_out_clamped_relu2_experts_kernel<float, true>), egrid, dim3(128), 0,
                               stream, sc.y_f32, w1.sv, w2_su, w2_su_per_expert, ids, w1.E, S, w1.N, clamp_scale, h);
        } else {
            hipLaunchKernelGGL((ht3_fwht128_out_clamped_relu2_experts_kernel<float, false>), egrid, dim3(128), 0,
                               stream, sc.y_f32, w1.sv, nullptr, false, ids, w1.E, S, w1.N, clamp_scale, h);
        }
    }
    FAF_HIP_CHECK(hipGetLastError(), "ht3_fwht128_out_clamped_relu2_experts_kernel launch");
}

void linear_ht3_experts_gather_clamped_relu2_dedup(const void *x, const Ht3ExpertsView &w1, const int32_t *ids,
                                                   const void *ws, size_t ws_bytes, int64_t M, int64_t A, void *h,
                                                   float clamp_scale, Act act, Ht3MoeScratch &sc, uint32_t *err,
                                                   hipStream_t stream, const float *w2_su, bool w2_su_per_expert,
                                                   bool force_h_rot_f16) {
    if (M <= 0 || A <= 0) return;
    check_ht3_experts_view("linear_ht3_experts_gather_clamped_relu2_dedup", w1);
    check_dedup_ws("linear_ht3_experts_gather_clamped_relu2_dedup", ws, ws_bytes, M, A);
    ht4_check_acts("linear_ht3_experts_gather_clamped_relu2_dedup", act, act);
    FAF_CHECK(x != nullptr && ids != nullptr && h != nullptr,
              "linear_ht3_experts_gather_clamped_relu2_dedup: null arg");

    const int64_t S = M * A;
    sc.ensure_x(w1.su_per_expert ? S * w1.K : M * w1.K);
    sc.ensure_y(S * w1.N);
    launch_ht3_in_rot_ids(x, w1, ids, M, A, w1.K, false, act, sc.x_f16, err, stream);

    constexpr int KS = 4;
    const int64_t max_u = S < w1.E ? S : w1.E;
    const dim3 grid(static_cast<unsigned>(w1.N >> 4), static_cast<unsigned>(max_u));
    if (w1.su_per_expert) {
        hipLaunchKernelGGL((ht3_experts_raw_decode_dedup_kernel<KS, true, 4>), grid, dim3(KS * 32), 0, stream,
                           sc.x_f16, reinterpret_cast<const uint32_t *>(w1.q), static_cast<const int32_t *>(ws),
                           sc.y_f32, w1.E, M, A, w1.N, w1.K);
    } else {
        hipLaunchKernelGGL((ht3_experts_raw_decode_dedup_kernel<KS, false, 4>), grid, dim3(KS * 32), 0, stream,
                           sc.x_f16, reinterpret_cast<const uint32_t *>(w1.q), static_cast<const int32_t *>(ws),
                           sc.y_f32, w1.E, M, A, w1.N, w1.K);
    }
    FAF_HIP_CHECK(hipGetLastError(), "ht3_experts_raw_decode_dedup_kernel (W1) launch");

    const bool out_rot_f16 = (w2_su != nullptr) || force_h_rot_f16;
    const dim3 egrid(static_cast<unsigned>(((w1.N / kFwhtBlockElems) + 3) / 4),
                     static_cast<unsigned>(S < 65535 ? S : 65535));
    if (act == Act::BF16) {
        if (out_rot_f16) {
            hipLaunchKernelGGL((ht3_fwht128_out_clamped_relu2_experts_kernel<uint16_t, true>), egrid, dim3(128), 0,
                               stream, sc.y_f32, w1.sv, w2_su, w2_su_per_expert, ids, w1.E, S, w1.N, clamp_scale, h);
        } else {
            hipLaunchKernelGGL((ht3_fwht128_out_clamped_relu2_experts_kernel<uint16_t, false>), egrid, dim3(128), 0,
                               stream, sc.y_f32, w1.sv, nullptr, false, ids, w1.E, S, w1.N, clamp_scale, h);
        }
    } else {
        if (out_rot_f16) {
            hipLaunchKernelGGL((ht3_fwht128_out_clamped_relu2_experts_kernel<float, true>), egrid, dim3(128), 0,
                               stream, sc.y_f32, w1.sv, w2_su, w2_su_per_expert, ids, w1.E, S, w1.N, clamp_scale, h);
        } else {
            hipLaunchKernelGGL((ht3_fwht128_out_clamped_relu2_experts_kernel<float, false>), egrid, dim3(128), 0,
                               stream, sc.y_f32, w1.sv, nullptr, false, ids, w1.E, S, w1.N, clamp_scale, h);
        }
    }
    FAF_HIP_CHECK(hipGetLastError(), "ht3_fwht128_out_clamped_relu2_experts_kernel (dedup) launch");
}

void linear_ht3_experts_combine(const void *h, const Ht3ExpertsView &w2, const int32_t *ids, const float *coef,
                                int64_t M, int64_t A, void *y, Act act, Ht3MoeScratch &sc, float *partial,
                                uint32_t *err, hipStream_t stream, const float *norm_w, float norm_eps,
                                bool h_is_rot_f16) {
    if (M <= 0 || A <= 0) return;
    check_ht3_experts_view("linear_ht3_experts_combine", w2);
    ht4_check_acts("linear_ht3_experts_combine", act, act);
    FAF_CHECK(h != nullptr && ids != nullptr && coef != nullptr && y != nullptr && partial != nullptr,
              "linear_ht3_experts_combine: null arg");

    const int64_t S = M * A;
    const uint16_t *h_rot = nullptr;
    if (h_is_rot_f16) {
        h_rot = static_cast<const uint16_t *>(h);
    } else {
        sc.ensure_x(S * w2.K);
        launch_ht3_in_rot_ids(h, w2, ids, M, A, w2.K, true, act, sc.x_f16, err, stream);
        h_rot = sc.x_f16;
    }

    const int ks = ht3_combine_ks(w2.K);
    const dim3 grid(static_cast<unsigned>(w2.N >> 4), static_cast<unsigned>(A), static_cast<unsigned>(M));
    if (ks == 16) {
        hipLaunchKernelGGL((ht3_experts_raw_decode_kernel<16, true>), grid, dim3(16 * 32), 0, stream, h_rot,
                           reinterpret_cast<const uint32_t *>(w2.q), ids, partial, w2.E, A, w2.N, w2.K, err);
    } else if (ks == 8) {
        hipLaunchKernelGGL((ht3_experts_raw_decode_kernel<8, true>), grid, dim3(8 * 32), 0, stream, h_rot,
                           reinterpret_cast<const uint32_t *>(w2.q), ids, partial, w2.E, A, w2.N, w2.K, err);
    } else {
        hipLaunchKernelGGL((ht3_experts_raw_decode_kernel<4, true>), grid, dim3(4 * 32), 0, stream, h_rot,
                           reinterpret_cast<const uint32_t *>(w2.q), ids, partial, w2.E, A, w2.N, w2.K, err);
    }
    FAF_HIP_CHECK(hipGetLastError(), "ht3_experts_raw_decode_kernel (W2) launch");

    if (act == Act::BF16) {
        hipLaunchKernelGGL((ht3_combine_fwht_reduce_rmsnorm_kernel<uint16_t>), dim3(static_cast<unsigned>(M)),
                           dim3(256), 0, stream, partial, w2.sv, ids, coef, w2.E, M, A, w2.N, norm_w, norm_eps,
                           static_cast<uint16_t *>(y));
    } else {
        hipLaunchKernelGGL((ht3_combine_fwht_reduce_rmsnorm_kernel<float>), dim3(static_cast<unsigned>(M)), dim3(256),
                           0, stream, partial, w2.sv, ids, coef, w2.E, M, A, w2.N, norm_w, norm_eps,
                           static_cast<float *>(y));
    }
    FAF_HIP_CHECK(hipGetLastError(), "ht3_combine_fwht_reduce_rmsnorm_kernel launch");
}

void linear_ht3_experts_combine_dedup(const void *h, const Ht3ExpertsView &w2, const int32_t *ids, const float *coef,
                                      const void *ws, size_t ws_bytes, float *partial, int64_t M, int64_t A, void *y,
                                      Act act, Ht3MoeScratch &sc, uint32_t *err, hipStream_t stream,
                                      const float *norm_w, float norm_eps, bool h_is_rot_f16) {
    if (M <= 0 || A <= 0) return;
    check_ht3_experts_view("linear_ht3_experts_combine_dedup", w2);
    check_dedup_ws("linear_ht3_experts_combine_dedup", ws, ws_bytes, M, A);
    ht4_check_acts("linear_ht3_experts_combine_dedup", act, act);
    FAF_CHECK(h != nullptr && ids != nullptr && coef != nullptr && y != nullptr && partial != nullptr,
              "linear_ht3_experts_combine_dedup: null arg");

    const int64_t S = M * A;
    const uint16_t *h_rot = nullptr;
    if (h_is_rot_f16) {
        h_rot = static_cast<const uint16_t *>(h);
    } else {
        sc.ensure_x(S * w2.K);
        launch_ht3_in_rot_ids(h, w2, ids, M, A, w2.K, true, act, sc.x_f16, err, stream);
        h_rot = sc.x_f16;
    }

    const int ks = ht3_combine_ks(w2.K);
    const int64_t max_u = S < w2.E ? S : w2.E;
    const dim3 grid(static_cast<unsigned>(w2.N >> 4), static_cast<unsigned>(max_u));
    if (ks == 16) {
        hipLaunchKernelGGL((ht3_experts_raw_decode_dedup_kernel<16, true, 4>), grid, dim3(16 * 32), 0, stream, h_rot,
                           reinterpret_cast<const uint32_t *>(w2.q), static_cast<const int32_t *>(ws), partial, w2.E,
                           M, A, w2.N, w2.K);
    } else if (ks == 8) {
        hipLaunchKernelGGL((ht3_experts_raw_decode_dedup_kernel<8, true, 4>), grid, dim3(8 * 32), 0, stream, h_rot,
                           reinterpret_cast<const uint32_t *>(w2.q), static_cast<const int32_t *>(ws), partial, w2.E,
                           M, A, w2.N, w2.K);
    } else {
        hipLaunchKernelGGL((ht3_experts_raw_decode_dedup_kernel<4, true, 4>), grid, dim3(4 * 32), 0, stream, h_rot,
                           reinterpret_cast<const uint32_t *>(w2.q), static_cast<const int32_t *>(ws), partial, w2.E,
                           M, A, w2.N, w2.K);
    }
    FAF_HIP_CHECK(hipGetLastError(), "ht3_experts_raw_decode_dedup_kernel (W2) launch");

    if (act == Act::BF16) {
        hipLaunchKernelGGL((ht3_combine_fwht_reduce_rmsnorm_kernel<uint16_t>), dim3(static_cast<unsigned>(M)),
                           dim3(256), 0, stream, partial, w2.sv, ids, coef, w2.E, M, A, w2.N, norm_w, norm_eps,
                           static_cast<uint16_t *>(y));
    } else {
        hipLaunchKernelGGL((ht3_combine_fwht_reduce_rmsnorm_kernel<float>), dim3(static_cast<unsigned>(M)), dim3(256),
                           0, stream, partial, w2.sv, ids, coef, w2.E, M, A, w2.N, norm_w, norm_eps,
                           static_cast<float *>(y));
    }
    FAF_HIP_CHECK(hipGetLastError(), "ht3_combine_fwht_reduce_rmsnorm_kernel (dedup) launch");
}

void linear_ht3_experts_gather_clamped_relu2_grouped(const void *x, const Ht3ExpertsView &w1, const void *ws,
                                                     size_t ws_bytes, int64_t M, int64_t A, void *h, float clamp_scale,
                                                     Act act, Ht3MoeScratch &sc, hipStream_t stream, int64_t h_ld,
                                                     const float *w2_su, bool w2_su_per_expert, bool force_h_rot_f16) {
    if (M <= 0 || A <= 0) return;
    check_ht3_experts_view("linear_ht3_experts_gather_clamped_relu2_grouped", w1);
    check_route_ws("linear_ht3_experts_gather_clamped_relu2_grouped", ws, ws_bytes, M, A, w1.E);
    ht4_check_acts("linear_ht3_experts_gather_clamped_relu2_grouped", act, act);
    FAF_CHECK(x != nullptr && h != nullptr, "linear_ht3_experts_gather_clamped_relu2_grouped: null arg");

    const int64_t S = M * A;
    const int64_t out_ld = (h_ld > 0) ? h_ld : w1.N;
    FAF_CHECK(out_ld >= w1.N && (out_ld % 8) == 0, "linear_ht3_experts_gather_clamped_relu2_grouped: bad h_ld ", out_ld);
    const Ht3RouteLayout L = ht3_route_layout(S, w1.E);

    if (!w1.su_per_expert) {
        sc.ensure_x(M * w1.K);
        fwht128_in_f16(x, w1.su, sc.x_f16, M, w1.K, act, stream);
    } else {
        sc.ensure_x(S * w1.K);
        const dim3 igrid(static_cast<unsigned>(((w1.K / kFwhtBlockElems) + 3) / 4), static_cast<unsigned>(L.XTmax));
        if (act == Act::BF16) {
            hipLaunchKernelGGL((ht3_fwht128_in_f16_ws_kernel<uint16_t, false>), igrid, dim3(128), 0, stream,
                               static_cast<const uint16_t *>(x), w1.su, true, static_cast<const int32_t *>(ws), A,
                               w1.K, w1.K, sc.x_f16);
        } else {
            hipLaunchKernelGGL((ht3_fwht128_in_f16_ws_kernel<float, false>), igrid, dim3(128), 0, stream,
                               static_cast<const float *>(x), w1.su, true, static_cast<const int32_t *>(ws), A, w1.K,
                               w1.K, sc.x_f16);
        }
        FAF_HIP_CHECK(hipGetLastError(), "ht3_fwht128_in_f16_ws_kernel (W1) launch");
    }

    const bool out_rot_f16 = (w2_su != nullptr) || force_h_rot_f16;
    const dim3 wgrid(static_cast<unsigned>(w1.N / 128), static_cast<unsigned>(L.WTmax));
    const auto *q_u32 = reinterpret_cast<const uint32_t *>(w1.q);
    const auto *ws_i32 = static_cast<const int32_t *>(ws);

    auto launch_w1 = [&](auto x_stride_c) {
        constexpr bool XSlot = decltype(x_stride_c)::value;
        if (act == Act::BF16) {
            if (out_rot_f16) {
                hipLaunchKernelGGL((grouped_ht3_wmma_kernel<false, XSlot, uint16_t, uint16_t, true>), wgrid, dim3(256),
                                   0, stream, sc.x_f16, q_u32, w1.sv, w2_su, w2_su_per_expert, ws_i32, A, w1.N, w1.K,
                                   w1.K, out_ld, clamp_scale, static_cast<uint16_t *>(h));
            } else {
                hipLaunchKernelGGL((grouped_ht3_wmma_kernel<false, XSlot, uint16_t, uint16_t, false>), wgrid,
                                   dim3(256), 0, stream, sc.x_f16, q_u32, w1.sv, nullptr, false, ws_i32, A, w1.N, w1.K,
                                   w1.K, out_ld, clamp_scale, static_cast<uint16_t *>(h));
            }
        } else {
            if (out_rot_f16) {
                hipLaunchKernelGGL((grouped_ht3_wmma_kernel<false, XSlot, float, uint16_t, true>), wgrid, dim3(256), 0,
                                   stream, sc.x_f16, q_u32, w1.sv, w2_su, w2_su_per_expert, ws_i32, A, w1.N, w1.K, w1.K,
                                   out_ld, clamp_scale, static_cast<uint16_t *>(h));
            } else {
                hipLaunchKernelGGL((grouped_ht3_wmma_kernel<false, XSlot, float, float, false>), wgrid, dim3(256), 0,
                                   stream, sc.x_f16, q_u32, w1.sv, nullptr, false, ws_i32, A, w1.N, w1.K, w1.K, out_ld,
                                   clamp_scale, static_cast<float *>(h));
            }
        }
    };
    if (w1.su_per_expert) launch_w1(std::true_type{});
    else launch_w1(std::false_type{});
    FAF_HIP_CHECK(hipGetLastError(), "grouped_ht3_wmma_kernel (W1) launch");
}

void linear_ht3_experts_combine_grouped(const void *h, const Ht3ExpertsView &w2, const int32_t *ids, const float *coef,
                                        const void *ws, size_t ws_bytes, float *partial, int64_t M, int64_t A, void *y,
                                        Act act, Ht3MoeScratch &sc, hipStream_t stream, const float *norm_w,
                                        float norm_eps, int64_t h_ld, bool bf16_partial, uint16_t *y_packed_f16,
                                        bool h_is_rot_f16) {
    if (M <= 0 || A <= 0) return;
    check_ht3_experts_view("linear_ht3_experts_combine_grouped", w2);
    check_route_ws("linear_ht3_experts_combine_grouped", ws, ws_bytes, M, A, w2.E);
    ht4_check_acts("linear_ht3_experts_combine_grouped", act, act);
    FAF_CHECK(h != nullptr && ids != nullptr && coef != nullptr && partial != nullptr,
              "linear_ht3_experts_combine_grouped: null arg");
    FAF_CHECK(y != nullptr || y_packed_f16 != nullptr, "linear_ht3_experts_combine_grouped: both y and y_packed_f16 null");

    const int64_t S = M * A;
    const int64_t in_ld = (h_ld > 0) ? h_ld : w2.K;
    FAF_CHECK(in_ld >= w2.K && (in_ld % 8) == 0, "linear_ht3_experts_combine_grouped: bad h_ld ", in_ld);
    const Ht3RouteLayout L = ht3_route_layout(S, w2.E);

    const uint16_t *h_rot = nullptr;
    int64_t rot_ld = in_ld;
    if (h_is_rot_f16) {
        h_rot = static_cast<const uint16_t *>(h);
    } else {
        sc.ensure_x(S * w2.K);
        const dim3 igrid(static_cast<unsigned>(((w2.K / kFwhtBlockElems) + 3) / 4), static_cast<unsigned>(L.XTmax));
        if (act == Act::BF16) {
            hipLaunchKernelGGL((ht3_fwht128_in_f16_ws_kernel<uint16_t, true>), igrid, dim3(128), 0, stream,
                               static_cast<const uint16_t *>(h), w2.su, w2.su_per_expert,
                               static_cast<const int32_t *>(ws), A, w2.K, in_ld, sc.x_f16);
        } else {
            hipLaunchKernelGGL((ht3_fwht128_in_f16_ws_kernel<float, true>), igrid, dim3(128), 0, stream,
                               static_cast<const float *>(h), w2.su, w2.su_per_expert,
                               static_cast<const int32_t *>(ws), A, w2.K, in_ld, sc.x_f16);
        }
        FAF_HIP_CHECK(hipGetLastError(), "ht3_fwht128_in_f16_ws_kernel (W2) launch");
        h_rot = sc.x_f16;
        rot_ld = w2.K;
    }

    const dim3 wgrid(static_cast<unsigned>(w2.N / 128), static_cast<unsigned>(L.WTmax));
    const auto *q_u32 = reinterpret_cast<const uint32_t *>(w2.q);
    const auto *ws_i32 = static_cast<const int32_t *>(ws);
    const bool use_bf16_partial = bf16_partial && (act == Act::BF16);

    if (use_bf16_partial) {
        auto *p16 = reinterpret_cast<uint16_t *>(partial);
        hipLaunchKernelGGL((grouped_ht3_wmma_kernel<true, true, uint16_t, uint16_t, false>), wgrid, dim3(256), 0,
                           stream, h_rot, q_u32, w2.sv, nullptr, false, ws_i32, A, w2.N, w2.K, rot_ld, w2.N, 0.0f,
                           p16);
        FAF_HIP_CHECK(hipGetLastError(), "grouped_ht3_wmma_kernel (W2 bf16 partial) launch");
        launch_ht3_combine_reduce_t<uint16_t, uint16_t>(p16, ids, coef, w2.E, M, A, w2.N, static_cast<uint16_t *>(y),
                                                        norm_w, norm_eps, stream, y_packed_f16);
    } else {
        if (act == Act::BF16) {
            hipLaunchKernelGGL((grouped_ht3_wmma_kernel<true, true, uint16_t, float, false>), wgrid, dim3(256), 0,
                               stream, h_rot, q_u32, w2.sv, nullptr, false, ws_i32, A, w2.N, w2.K, rot_ld, w2.N, 0.0f,
                               partial);
            FAF_HIP_CHECK(hipGetLastError(), "grouped_ht3_wmma_kernel (W2 f32 partial) launch");
            launch_ht3_combine_reduce_t<uint16_t, float>(partial, ids, coef, w2.E, M, A, w2.N,
                                                         static_cast<uint16_t *>(y), norm_w, norm_eps, stream,
                                                         y_packed_f16);
        } else {
            hipLaunchKernelGGL((grouped_ht3_wmma_kernel<true, true, float, float, false>), wgrid, dim3(256), 0,
                               stream, h_rot, q_u32, w2.sv, nullptr, false, ws_i32, A, w2.N, w2.K, rot_ld, w2.N, 0.0f,
                               partial);
            FAF_HIP_CHECK(hipGetLastError(), "grouped_ht3_wmma_kernel (W2 f32) launch");
            launch_ht3_combine_reduce_t<float, float>(partial, ids, coef, w2.E, M, A, w2.N, static_cast<float *>(y),
                                                      norm_w, norm_eps, stream, nullptr);
        }
    }
}

}  // namespace faf::kernels
