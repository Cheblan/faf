#pragma once

// RDNA3 / RDNA3.5 (gfx11) matrix-core tile, wave32: D[16x16] = A[16x16] * B[16x16] + C, BF16 inputs, FP32
// accumulation (v_wmma_f32_16x16x16_bf16). Device-only helpers for the tiled GEMMs; the lane layout below is
// checked end to end (kernels::wmma_tile_product), since everything built on it depends on it:
//   A (M x K): lane l < 16 holds row l's 16 K values; lanes 16..31 hold the same (the ISA reads both halves).
//   B (K x N): lane l < 16 holds column l's 16 K values - i.e. row l of B^T, which is how a weight W [N, K]
//              is stored, so a W tile loads like an A tile; lanes 16..31 again duplicate.
//   C / D:     8 floats per lane; element v of lane l is row 2v + l / 16, column l % 16.
// The FP32 accumulation is not bit-exact IEEE: up to 2^-23 of sum|a*b| per 16x16x16 step (measured on gfx1100) -
// FP32 noise, far below the BF16 input rounding (2^-9).
// Lower-precision path: the inputs are BF16-rounded; only kernels behind
// an explicit switch use it.

#include "common/hip_runtime.hpp"

#include <cstdint>

namespace faf::kernels {

#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC__)
typedef __bf16 wmma_bf16x16 __attribute__((ext_vector_type(16)));
typedef float wmma_f32x8 __attribute__((ext_vector_type(8)));
typedef uint32_t wmma_u32x8 __attribute__((ext_vector_type(8)));

__device__ inline wmma_f32x8 wmma_bf16(wmma_bf16x16 a, wmma_bf16x16 b, wmma_f32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

// One 16-value K run of row (lane % 16) of a row-major BF16 tile (bits) with row stride ld (elements, even): an A
// fragment, or a B fragment from W [N, K] rows. p must be 4-byte aligned at every row.
__device__ inline wmma_bf16x16 wmma_load_rows(const uint16_t *p, int ld) {
    const uint32_t *r = reinterpret_cast<const uint32_t *>(p + (threadIdx.x % 16) * ld);
    wmma_u32x8 v;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = r[i];
    return __builtin_bit_cast(wmma_bf16x16, v);
}

// wmma_load_rows for 16-byte aligned rows (p and ld * 2 bytes multiples of 16): two 128-bit LDS reads per lane
// instead of eight 32-bit ones (the compiler can't prove the alignment itself).
__device__ inline wmma_bf16x16 wmma_load_rows_a16(const uint16_t *p, int ld) {
    const uint4 *r = reinterpret_cast<const uint4 *>(p + (threadIdx.x % 16) * ld);
    const uint4 lo = r[0], hi = r[1];
    const wmma_u32x8 v = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    return __builtin_bit_cast(wmma_bf16x16, v);
}

// F16 inputs: the same tile and lane layout as the BF16 instruction, F16 A / B,
// FP32 accumulation (v_wmma_f32_16x16x16_f16).
typedef _Float16 wmma_f16x16 __attribute__((ext_vector_type(16)));

__device__ inline wmma_f32x8 wmma_f16(wmma_f16x16 a, wmma_f16x16 b, wmma_f32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

// An F16 A fragment from 16-byte aligned LDS rows (as wmma_load_rows_a16, F16 bits).
__device__ inline wmma_f16x16 wmma_load_rows_a16_f16(const uint16_t *p, int ld) {
    const uint4 *r = reinterpret_cast<const uint4 *>(p + (threadIdx.x % 16) * ld);
    const uint4 lo = r[0], hi = r[1];
    const wmma_u32x8 v = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    return __builtin_bit_cast(wmma_f16x16, v);
}

// Row of accumulator element v on this lane (its column is lane % 16).
__device__ inline int wmma_c_row(int v) { return 2 * v + (int)(threadIdx.x % 32) / 16; }

__device__ inline void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

#if defined(__gfx1151__)
// 3-bank VGPR operand layout for 4x4 register-tiled v_wmma_f32_16x16x16_f16 (0-ULP).
// On gfx1151, LLVM aligns all 8-VGPR operands to reg % 4 == 0, causing 2-cycle bank-conflict
// stalls (34 clk vs 32 clk peak). Placing A % 4 == 0, B % 4 == 1, C % 4 == 2 eliminates the
// stall (+6% pure WMMA throughput, measured 47.33 -> 52.33 TF/s on real global_load_b128 K-loop).
// Requires K16 >= 1, ap/bp 16-byte aligned, caller ensures full 64 rows in [m0, m0+64).
#define FAF_WMMA_Z8(B) \
    "v_mov_b32 v[" #B "+0], 0\n" "v_mov_b32 v[" #B "+1], 0\n" \
    "v_mov_b32 v[" #B "+2], 0\n" "v_mov_b32 v[" #B "+3], 0\n" \
    "v_mov_b32 v[" #B "+4], 0\n" "v_mov_b32 v[" #B "+5], 0\n" \
    "v_mov_b32 v[" #B "+6], 0\n" "v_mov_b32 v[" #B "+7], 0\n"
#define FAF_WMMA_Z32(B) FAF_WMMA_Z8(B+0) FAF_WMMA_Z8(B+8) FAF_WMMA_Z8(B+16) FAF_WMMA_Z8(B+24)
#define FAF_WMMA_4X4_ROW(C, A, B, R) \
    "v_wmma_f32_16x16x16_f16 v[" #C "+" #R "*32+0:"  #C "+" #R "*32+7],  v[" #A "+" #R "*8:" #A "+" #R "*8+7], v[" #B "+0:"  #B "+7],  v[" #C "+" #R "*32+0:"  #C "+" #R "*32+7]\n" \
    "v_wmma_f32_16x16x16_f16 v[" #C "+" #R "*32+8:"  #C "+" #R "*32+15], v[" #A "+" #R "*8:" #A "+" #R "*8+7], v[" #B "+8:"  #B "+15], v[" #C "+" #R "*32+8:"  #C "+" #R "*32+15]\n" \
    "v_wmma_f32_16x16x16_f16 v[" #C "+" #R "*32+16:" #C "+" #R "*32+23], v[" #A "+" #R "*8:" #A "+" #R "*8+7], v[" #B "+16:" #B "+23], v[" #C "+" #R "*32+16:" #C "+" #R "*32+23]\n" \
    "v_wmma_f32_16x16x16_f16 v[" #C "+" #R "*32+24:" #C "+" #R "*32+31], v[" #A "+" #R "*8:" #A "+" #R "*8+7], v[" #B "+24:" #B "+31], v[" #C "+" #R "*32+24:" #C "+" #R "*32+31]\n"

__device__ inline void wmma_f16_4x4_packed_kloop_3bank(const uint16_t *ap, const uint16_t *bp,
                                                       uint64_t a_step_bytes, uint64_t b_step_bytes,
                                                       int64_t K16, wmma_f32x8 (&acc)[4][4]) {
    if (K16 <= 0) return;
    const uint64_t ap64 = reinterpret_cast<uint64_t>(ap);
    const uint64_t bp64 = reinterpret_cast<uint64_t>(bp);
    // Pinned register banks (mod 4): C = v[42..169] (bank 2), A = v[172..203] (bank 0), B = v[205..236] (bank 1).
    // Pointers use v[240:243]; loop counter/steps use s[40..44]. Every touched register is explicitly clobbered.
    asm volatile(
        FAF_WMMA_Z32(42 + 0)
        FAF_WMMA_Z32(42 + 32)
        FAF_WMMA_Z32(42 + 64)
        FAF_WMMA_Z32(42 + 96)
        "v_mov_b32 v240, %16\n"
        "v_mov_b32 v241, %17\n"
        "v_mov_b32 v242, %18\n"
        "v_mov_b32 v243, %19\n"
        "s_mov_b32 s40, %20\n"
        "s_mov_b32 s41, %21\n"
        "s_mov_b32 s42, %22\n"
        "s_mov_b32 s43, %23\n"
        "s_mov_b32 s44, %24\n"
        ".p2align 4\n"
        "1:\n"
        "global_load_b128 v[172:175], v[240:241], off offset:0\n"
        "global_load_b128 v[176:179], v[240:241], off offset:16\n"
        "global_load_b128 v[180:183], v[240:241], off offset:512\n"
        "global_load_b128 v[184:187], v[240:241], off offset:528\n"
        "global_load_b128 v[188:191], v[240:241], off offset:1024\n"
        "global_load_b128 v[192:195], v[240:241], off offset:1040\n"
        "global_load_b128 v[196:199], v[240:241], off offset:1536\n"
        "global_load_b128 v[200:203], v[240:241], off offset:1552\n"
        "global_load_b128 v[205:208], v[242:243], off offset:0\n"
        "global_load_b128 v[209:212], v[242:243], off offset:16\n"
        "global_load_b128 v[213:216], v[242:243], off offset:512\n"
        "global_load_b128 v[217:220], v[242:243], off offset:528\n"
        "global_load_b128 v[221:224], v[242:243], off offset:1024\n"
        "global_load_b128 v[225:228], v[242:243], off offset:1040\n"
        "global_load_b128 v[229:232], v[242:243], off offset:1536\n"
        "global_load_b128 v[233:236], v[242:243], off offset:1552\n"
        "v_add_co_u32 v240, vcc_lo, v240, s40\n"
        "v_add_co_ci_u32 v241, vcc_lo, v241, s41, vcc_lo\n"
        "v_add_co_u32 v242, vcc_lo, v242, s42\n"
        "v_add_co_ci_u32 v243, vcc_lo, v243, s43, vcc_lo\n"
        "s_waitcnt vmcnt(0)\n"
        FAF_WMMA_4X4_ROW(42, 172, 205, 0)
        FAF_WMMA_4X4_ROW(42, 172, 205, 1)
        FAF_WMMA_4X4_ROW(42, 172, 205, 2)
        FAF_WMMA_4X4_ROW(42, 172, 205, 3)
        "s_addk_i32 s44, -1\n"
        "s_cmp_gt_i32 s44, 0\n"
        "s_cbranch_scc1 1b\n"
        : "={v[42:49]}"(acc[0][0]),   "={v[50:57]}"(acc[0][1]),   "={v[58:65]}"(acc[0][2]),   "={v[66:73]}"(acc[0][3]),
          "={v[74:81]}"(acc[1][0]),   "={v[82:89]}"(acc[1][1]),   "={v[90:97]}"(acc[1][2]),   "={v[98:105]}"(acc[1][3]),
          "={v[106:113]}"(acc[2][0]), "={v[114:121]}"(acc[2][1]), "={v[122:129]}"(acc[2][2]), "={v[130:137]}"(acc[2][3]),
          "={v[138:145]}"(acc[3][0]), "={v[146:153]}"(acc[3][1]), "={v[154:161]}"(acc[3][2]), "={v[162:169]}"(acc[3][3])
        : "v"((uint32_t)ap64), "v"((uint32_t)(ap64 >> 32)),
          "v"((uint32_t)bp64), "v"((uint32_t)(bp64 >> 32)),
          "s"((uint32_t)a_step_bytes), "s"((uint32_t)(a_step_bytes >> 32)),
          "s"((uint32_t)b_step_bytes), "s"((uint32_t)(b_step_bytes >> 32)),
          "s"((int)K16)
        : "memory", "vcc", "cc",
          "s40", "s41", "s42", "s43", "s44",
          "v172","v173","v174","v175","v176","v177","v178","v179",
          "v180","v181","v182","v183","v184","v185","v186","v187",
          "v188","v189","v190","v191","v192","v193","v194","v195",
          "v196","v197","v198","v199","v200","v201","v202","v203",
          "v205","v206","v207","v208","v209","v210","v211","v212",
          "v213","v214","v215","v216","v217","v218","v219","v220",
          "v221","v222","v223","v224","v225","v226","v227","v228",
          "v229","v230","v231","v232","v233","v234","v235","v236",
          "v240","v241","v242","v243"
    );
}
#undef FAF_WMMA_4X4_ROW
#undef FAF_WMMA_Z32
#undef FAF_WMMA_Z8
#endif
#endif

}  // namespace faf::kernels
