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
#define FAF_WMMA_4X4_ROW_AB(C, A, B, R) \
    "v_wmma_f32_16x16x16_f16 v[" #C "+" #R "*32+0:"  #C "+" #R "*32+7],  v[" #A "+0:" #A "+7], v[" #B "+0:"  #B "+7],  v[" #C "+" #R "*32+0:"  #C "+" #R "*32+7]\n" \
    "v_wmma_f32_16x16x16_f16 v[" #C "+" #R "*32+8:"  #C "+" #R "*32+15], v[" #A "+0:" #A "+7], v[" #B "+8:"  #B "+15], v[" #C "+" #R "*32+8:"  #C "+" #R "*32+15]\n" \
    "v_wmma_f32_16x16x16_f16 v[" #C "+" #R "*32+16:" #C "+" #R "*32+23], v[" #A "+0:" #A "+7], v[" #B "+16:" #B "+23], v[" #C "+" #R "*32+16:" #C "+" #R "*32+23]\n" \
    "v_wmma_f32_16x16x16_f16 v[" #C "+" #R "*32+24:" #C "+" #R "*32+31], v[" #A "+0:" #A "+7], v[" #B "+24:" #B "+31], v[" #C "+" #R "*32+24:" #C "+" #R "*32+31]\n"

__device__ inline void wmma_f16_4x4_packed_kloop_3bank(const uint16_t *ap, const uint16_t *bp,
                                                       uint64_t a_step_bytes, uint64_t b_step_bytes,
                                                       int64_t K16, wmma_f32x8 (&acc)[4][4],
                                                       int live_r = 4) {
    if (K16 <= 0) return;
    const uint64_t ap64 = reinterpret_cast<uint64_t>(ap);
    const uint64_t bp64 = reinterpret_cast<uint64_t>(bp);
    // Pinned register banks (mod 4) packed strictly under 192 VGPRs (8 WG/WGP = 8 waves/SIMD on gfx1151):
    //   C  = v[4..131]   (bank 0, 128 VGPRs)
    //   B  = v[133..164] (bank 1,  32 VGPRs)
    //   A0 = v[166..173] (bank 2,   8 VGPRs, ping-pong)
    //   A1 = v[174..181] (bank 2,   8 VGPRs, ping-pong)
    //   ptrs = v[182..185], loop counter/steps = s[40..45].
    // Leaving v[0..3] and v[186..191] free lets linear_wmma_half_4x4_kernel stay <= 192 VGPRs (8 WG/WGP vs 7).
    // VMEM loads are software-pipelined in strict FIFO order using partial s_waitcnt vmcnt(2).
    // Copy inputs into pinned ptr/scalar regs BEFORE zeroing C, and mark C outputs earlyclobber (=&)
    // so the compiler cannot alias inputs inside v[4..131].
    asm volatile(
        "v_mov_b32 v182, %16\n"
        "v_mov_b32 v183, %17\n"
        "v_mov_b32 v184, %18\n"
        "v_mov_b32 v185, %19\n"
        "s_mov_b32 s40, %20\n"
        "s_mov_b32 s41, %21\n"
        "s_mov_b32 s42, %22\n"
        "s_mov_b32 s43, %23\n"
        "s_mov_b32 s44, %24\n"
        "s_mov_b32 s45, %25\n"
        FAF_WMMA_Z32(4 + 0)
        FAF_WMMA_Z32(4 + 32)
        FAF_WMMA_Z32(4 + 64)
        FAF_WMMA_Z32(4 + 96)
        // Prologue: issue k=0 A0 (2) and B (8) -> 10 loads in flight.
        "global_load_b128 v[166:169], v[182:183], off offset:0\n"
        "global_load_b128 v[170:173], v[182:183], off offset:16\n"
        "global_load_b128 v[133:136], v[184:185], off offset:0\n"
        "global_load_b128 v[137:140], v[184:185], off offset:16\n"
        "global_load_b128 v[141:144], v[184:185], off offset:512\n"
        "global_load_b128 v[145:148], v[184:185], off offset:528\n"
        "global_load_b128 v[149:152], v[184:185], off offset:1024\n"
        "global_load_b128 v[153:156], v[184:185], off offset:1040\n"
        "global_load_b128 v[157:160], v[184:185], off offset:1536\n"
        "global_load_b128 v[161:164], v[184:185], off offset:1552\n"
        // VMEM loads are software-pipelined in strict FIFO order:
        // B_next[0..3] are issued inside r=3 right after each column is consumed,
        // giving 96-128 WMMA cycles of latency hiding before r=0 waits with vmcnt(8/6/4/2).
        "s_addk_i32 s44, -1\n"
        "s_cmp_le_i32 s44, 0\n"
        "s_cbranch_scc1 2f\n"
        ".p2align 4\n"
        "1:\n"
        "global_load_b128 v[174:177], v[182:183], off offset:512\n"
        "global_load_b128 v[178:181], v[182:183], off offset:528\n"
        "s_waitcnt vmcnt(8)\n"
        "v_wmma_f32_16x16x16_f16 v[4+0*32+0:4+0*32+7],   v[166+0:166+7], v[133+0:133+7],   v[4+0*32+0:4+0*32+7]\n"
        "s_waitcnt vmcnt(6)\n"
        "v_wmma_f32_16x16x16_f16 v[4+0*32+8:4+0*32+15],  v[166+0:166+7], v[133+8:133+15],  v[4+0*32+8:4+0*32+15]\n"
        "s_waitcnt vmcnt(4)\n"
        "v_wmma_f32_16x16x16_f16 v[4+0*32+16:4+0*32+23], v[166+0:166+7], v[133+16:133+23], v[4+0*32+16:4+0*32+23]\n"
        "s_waitcnt vmcnt(2)\n"
        "v_wmma_f32_16x16x16_f16 v[4+0*32+24:4+0*32+31], v[166+0:166+7], v[133+24:133+31], v[4+0*32+24:4+0*32+31]\n"
        "global_load_b128 v[166:169], v[182:183], off offset:1024\n"
        "global_load_b128 v[170:173], v[182:183], off offset:1040\n"
        "s_waitcnt vmcnt(2)\n"
        FAF_WMMA_4X4_ROW_AB(4, 174, 133, 1)
        "global_load_b128 v[174:177], v[182:183], off offset:1536\n"
        "global_load_b128 v[178:181], v[182:183], off offset:1552\n"
        "s_waitcnt vmcnt(2)\n"
        FAF_WMMA_4X4_ROW_AB(4, 166, 133, 2)
        "v_add_co_u32 v182, vcc_lo, v182, s40\n"
        "v_add_co_ci_u32 v183, vcc_lo, v183, s41, vcc_lo\n"
        "v_add_co_u32 v184, vcc_lo, v184, s42\n"
        "v_add_co_ci_u32 v185, vcc_lo, v185, s43, vcc_lo\n"
        "global_load_b128 v[166:169], v[182:183], off offset:0\n"
        "global_load_b128 v[170:173], v[182:183], off offset:16\n"
        "s_waitcnt vmcnt(2)\n"
        "v_wmma_f32_16x16x16_f16 v[4+3*32+0:4+3*32+7],   v[174+0:174+7], v[133+0:133+7],   v[4+3*32+0:4+3*32+7]\n"
        "global_load_b128 v[133:136], v[184:185], off offset:0\n"
        "global_load_b128 v[137:140], v[184:185], off offset:16\n"
        "v_wmma_f32_16x16x16_f16 v[4+3*32+8:4+3*32+15],  v[174+0:174+7], v[133+8:133+15],  v[4+3*32+8:4+3*32+15]\n"
        "global_load_b128 v[141:144], v[184:185], off offset:512\n"
        "global_load_b128 v[145:148], v[184:185], off offset:528\n"
        "v_wmma_f32_16x16x16_f16 v[4+3*32+16:4+3*32+23], v[174+0:174+7], v[133+16:133+23], v[4+3*32+16:4+3*32+23]\n"
        "global_load_b128 v[149:152], v[184:185], off offset:1024\n"
        "global_load_b128 v[153:156], v[184:185], off offset:1040\n"
        "v_wmma_f32_16x16x16_f16 v[4+3*32+24:4+3*32+31], v[174+0:174+7], v[133+24:133+31], v[4+3*32+24:4+3*32+31]\n"
        "global_load_b128 v[157:160], v[184:185], off offset:1536\n"
        "global_load_b128 v[161:164], v[184:185], off offset:1552\n"
        "s_addk_i32 s44, -1\n"
        "s_cmp_gt_i32 s44, 0\n"
        "s_cbranch_scc1 1b\n"
        // Epilogue iteration (final k = K16 - 1; no out-of-bounds prefetch).
        "2:\n"
        "s_cmp_lt_i32 s45, 4\n"
        "s_cbranch_scc1 3f\n"
        "global_load_b128 v[174:177], v[182:183], off offset:512\n"
        "global_load_b128 v[178:181], v[182:183], off offset:528\n"
        "s_waitcnt vmcnt(8)\n"
        "v_wmma_f32_16x16x16_f16 v[4+0*32+0:4+0*32+7],   v[166+0:166+7], v[133+0:133+7],   v[4+0*32+0:4+0*32+7]\n"
        "s_waitcnt vmcnt(6)\n"
        "v_wmma_f32_16x16x16_f16 v[4+0*32+8:4+0*32+15],  v[166+0:166+7], v[133+8:133+15],  v[4+0*32+8:4+0*32+15]\n"
        "s_waitcnt vmcnt(4)\n"
        "v_wmma_f32_16x16x16_f16 v[4+0*32+16:4+0*32+23], v[166+0:166+7], v[133+16:133+23], v[4+0*32+16:4+0*32+23]\n"
        "s_waitcnt vmcnt(2)\n"
        "v_wmma_f32_16x16x16_f16 v[4+0*32+24:4+0*32+31], v[166+0:166+7], v[133+24:133+31], v[4+0*32+24:4+0*32+31]\n"
        "global_load_b128 v[166:169], v[182:183], off offset:1024\n"
        "global_load_b128 v[170:173], v[182:183], off offset:1040\n"
        "s_waitcnt vmcnt(2)\n"
        FAF_WMMA_4X4_ROW_AB(4, 174, 133, 1)
        "global_load_b128 v[174:177], v[182:183], off offset:1536\n"
        "global_load_b128 v[178:181], v[182:183], off offset:1552\n"
        "s_waitcnt vmcnt(2)\n"
        FAF_WMMA_4X4_ROW_AB(4, 166, 133, 2)
        "s_waitcnt vmcnt(0)\n"
        FAF_WMMA_4X4_ROW_AB(4, 174, 133, 3)
        "s_branch 4f\n"
        "3:\n"
        "s_waitcnt vmcnt(0)\n"
        FAF_WMMA_4X4_ROW_AB(4, 166, 133, 0)
        "s_cmp_lt_i32 s45, 2\n"
        "s_cbranch_scc1 4f\n"
        "global_load_b128 v[174:177], v[182:183], off offset:512\n"
        "global_load_b128 v[178:181], v[182:183], off offset:528\n"
        "s_waitcnt vmcnt(0)\n"
        FAF_WMMA_4X4_ROW_AB(4, 174, 133, 1)
        "s_cmp_lt_i32 s45, 3\n"
        "s_cbranch_scc1 4f\n"
        "global_load_b128 v[166:169], v[182:183], off offset:1024\n"
        "global_load_b128 v[170:173], v[182:183], off offset:1040\n"
        "s_waitcnt vmcnt(0)\n"
        FAF_WMMA_4X4_ROW_AB(4, 166, 133, 2)
        "4:\n"
        : "=&{v[4:11]}"(acc[0][0]),     "=&{v[12:19]}"(acc[0][1]),    "=&{v[20:27]}"(acc[0][2]),    "=&{v[28:35]}"(acc[0][3]),
          "=&{v[36:43]}"(acc[1][0]),    "=&{v[44:51]}"(acc[1][1]),    "=&{v[52:59]}"(acc[1][2]),    "=&{v[60:67]}"(acc[1][3]),
          "=&{v[68:75]}"(acc[2][0]),    "=&{v[76:83]}"(acc[2][1]),    "=&{v[84:91]}"(acc[2][2]),    "=&{v[92:99]}"(acc[2][3]),
          "=&{v[100:107]}"(acc[3][0]),  "=&{v[108:115]}"(acc[3][1]),  "=&{v[116:123]}"(acc[3][2]),  "=&{v[124:131]}"(acc[3][3])
        : "v"((uint32_t)ap64), "v"((uint32_t)(ap64 >> 32)),
          "v"((uint32_t)bp64), "v"((uint32_t)(bp64 >> 32)),
          "s"((uint32_t)a_step_bytes), "s"((uint32_t)(a_step_bytes >> 32)),
          "s"((uint32_t)b_step_bytes), "s"((uint32_t)(b_step_bytes >> 32)),
          "s"((int)K16), "s"((int)live_r)
        : "memory", "vcc", "cc",
          "s40", "s41", "s42", "s43", "s44", "s45",
          "v133","v134","v135","v136","v137","v138","v139","v140",
          "v141","v142","v143","v144","v145","v146","v147","v148",
          "v149","v150","v151","v152","v153","v154","v155","v156",
          "v157","v158","v159","v160","v161","v162","v163","v164",
          "v166","v167","v168","v169","v170","v171","v172","v173",
          "v174","v175","v176","v177","v178","v179","v180","v181",
          "v182","v183","v184","v185"
    );
}
#undef FAF_WMMA_4X4_ROW_AB
#undef FAF_WMMA_4X4_ROW
#undef FAF_WMMA_Z32
#undef FAF_WMMA_Z8
#endif
#endif

}  // namespace faf::kernels
