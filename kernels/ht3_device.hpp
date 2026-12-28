#pragma once

// Branch-free Wave32 helpers for 3-bit tail-biting Hadamard-trellis (HT3) weights.
// Reuses the lookup-free 16-bit codebook hash and FP16 conversion pipeline from kernels/ht4_device.hpp.
//
// Tile layout (unpadded 3.00 bpw, matching decode_row_axis<3> in tools/ht_trellis/ht_trellis_hip.hip):
//   q: [N / 16, K / 16, 96] bytes = [N / 16, K / 16, 24] uint32_t (16-byte aligned).
//   Each 16x16 weight tile holds 256 3-bit symbols c[0..255] (values 0..7):
//     c[0..127]   = left  16x8 half (row r=0..15, col c=0..7  -> v = r*8 + c)
//     c[128..255] = right 16x8 half (row r=0..15, col c=8..15 -> v = 128 + r*8 + (c - 8))
//   The 256 3-bit codes are packed MSB-first into a 768-bit circular bitstream across 24 uint32_t words
//   (word 0 bits [31:29] = c[0], ..., word 23 bits [2:0] = c[255]).
//   The 16-bit trellis state at symbol v is bits [(3*(v+1) - 16) mod 768 .. (3*(v+1) - 1) mod 768].
//   4 contiguous tiles = 96 uint32_t words = 384 bytes = 3 x 128B coalesced Wave32 cachelines.

#include "kernels/ht4_device.hpp"

#include <cstdint>

namespace faf::kernels {

// Host helper: pack 256 3-bit trellis codes (row-major [16, 16]) into 24 uint32_t words (96 bytes).
// `codes_rc[r * 16 + c]` holds the 3-bit code (0..7) for tile row r (0..15), col c (0..15).
inline void pack_ht3_tile_u32(const uint8_t *codes_rc, uint32_t *out_words24) {
    for (int i = 0; i < 24; ++i) out_words24[i] = 0u;
    for (int half = 0; half < 2; ++half) {
        const int c0 = half * 8;
        for (int r = 0; r < 16; ++r) {
            for (int j = 0; j < 8; ++j) {
                const int v = half * 128 + r * 8 + j;
                const uint32_t sym = static_cast<uint32_t>(codes_rc[r * 16 + c0 + j] & 0x7u);
                const int b0 = v * 3;
                const int w0 = b0 >> 5;
                const int off = b0 & 31;  // bit offset from MSB (0..31)
                if (off <= 29) {
                    out_words24[w0] |= sym << (29 - off);
                } else {
                    const int hi_bits = 32 - off;  // 1 or 2 bits at LSB of word w0
                    const int lo_bits = 3 - hi_bits;
                    out_words24[w0] |= sym >> lo_bits;
                    out_words24[w0 + 1] |= (sym & ((1u << lo_bits) - 1u)) << (32 - lo_bits);
                }
            }
        }
    }
}

// Host helper: independent reference 16-bit state lookup matching decode_row_axis<3>.
inline uint16_t ht3_tile_state16_host(const uint32_t *words24, int r, int c) {
    const int v = (c / 8) * 128 + r * 8 + (c % 8);
    const int start = (3 * (v + 1) + 768 - 16) % 768;
    const int word = start / 32;
    const int next = (word + 1) % 24;
    const uint64_t pair = (static_cast<uint64_t>(words24[word]) << 32) | static_cast<uint64_t>(words24[next]);
    return static_cast<uint16_t>(pair >> (48 - (start % 32)));
}

#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC__)

// Extract each Wave32 lane's 24-bit chunk B[24*lane .. 24*lane + 23] from 24 words held in lanes 0..23.
// Masking to 24 bits is omitted on device because ht3_decode_cur24_to_f16x2_4 only reads bits [23:0].
__device__ __forceinline__ uint32_t ht3_words_to_cur24(uint32_t w_lane, int lane) {
    const int idx_hi = (lane * 3) >> 2;
    const uint32_t shift = static_cast<uint32_t>(((lane + 1) & 3) << 3);
    const uint32_t whi = __shfl(w_lane, idx_hi, 32);
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t wlo = __builtin_amdgcn_mov_dpp(whi, 0xF8, 0xF, 0xF, true);  // quad_perm:[0,2,3,3]
#else
    const int idx_lo = (lane * 3 + 2) >> 2;
    const uint32_t wlo = __shfl(w_lane, idx_lo, 32);
#endif
    return __builtin_amdgcn_alignbit(whi, wlo, shift);
}

// Extract 4 contiguous tiles (96 words = 3 x 128B coalesced loads in u0, u1, u2 across Wave32)
// directly into each lane's 4 x 24-bit chunks (c0..c3). Unconditional shuffles keep EXEC full.
// Uses single-cycle quad_perm:[0,2,3,3] DPP on whi to derive wlo, cutting ds_bpermute in half.
__device__ __forceinline__ void ht3_4tiles_to_cur24(uint32_t u0, uint32_t u1, uint32_t u2, int lane,
                                                    uint32_t &c0, uint32_t &c1, uint32_t &c2, uint32_t &c3) {
    const int idx_hi = (lane * 3) >> 2;        // 0..23
    const uint32_t shift = static_cast<uint32_t>(((lane + 1) & 3) << 3);
#if defined(__HIP_DEVICE_COMPILE__)
    auto dpp_lo = [](uint32_t whi) -> uint32_t {
        return __builtin_amdgcn_mov_dpp(whi, 0xF8, 0xF, 0xF, true);  // quad_perm:[0,2,3,3]
    };
#else
    const int idx_lo = (lane * 3 + 2) >> 2;    // 0..23
#endif

    // Tile 0: words 0..23 in u0[0..23]
    {
        const uint32_t whi = __shfl(u0, idx_hi, 32);
#if defined(__HIP_DEVICE_COMPILE__)
        const uint32_t wlo = dpp_lo(whi);
#else
        const uint32_t wlo = __shfl(u0, idx_lo, 32);
#endif
        c0 = __builtin_amdgcn_alignbit(whi, wlo, shift);
    }
    // Tile 1: words 24..47 -> u0[24..31] (idx < 8) then u1[0..15] (idx >= 8)
    {
        const uint32_t hi_a = __shfl(u0, (idx_hi + 24) & 31, 32);
        const uint32_t hi_b = __shfl(u1, (idx_hi - 8) & 31, 32);
        const uint32_t whi = (idx_hi < 8) ? hi_a : hi_b;
#if defined(__HIP_DEVICE_COMPILE__)
        const uint32_t wlo = dpp_lo(whi);
#else
        const uint32_t lo_a = __shfl(u0, (idx_lo + 24) & 31, 32);
        const uint32_t lo_b = __shfl(u1, (idx_lo - 8) & 31, 32);
        const uint32_t wlo = (idx_lo < 8) ? lo_a : lo_b;
#endif
        c1 = __builtin_amdgcn_alignbit(whi, wlo, shift);
    }
    // Tile 2: words 48..71 -> u1[16..31] (idx < 16) then u2[0..7] (idx >= 16)
    {
        const uint32_t hi_a = __shfl(u1, (idx_hi + 16) & 31, 32);
        const uint32_t hi_b = __shfl(u2, (idx_hi - 16) & 31, 32);
        const uint32_t whi = (idx_hi < 16) ? hi_a : hi_b;
#if defined(__HIP_DEVICE_COMPILE__)
        const uint32_t wlo = dpp_lo(whi);
#else
        const uint32_t lo_a = __shfl(u1, (idx_lo + 16) & 31, 32);
        const uint32_t lo_b = __shfl(u2, (idx_lo - 16) & 31, 32);
        const uint32_t wlo = (idx_lo < 16) ? lo_a : lo_b;
#endif
        c2 = __builtin_amdgcn_alignbit(whi, wlo, shift);
    }
    // Tile 3: words 72..95 in u2[8..31]
    {
        const uint32_t whi = __shfl(u2, idx_hi + 8, 32);
#if defined(__HIP_DEVICE_COMPILE__)
        const uint32_t wlo = dpp_lo(whi);
#else
        const uint32_t wlo = __shfl(u2, idx_lo + 8, 32);
#endif
        c3 = __builtin_amdgcn_alignbit(whi, wlo, shift);
    }
}

// Decode 8 consecutive 3-bit weights of one lane (cur24 = B[b0..b0+23], prev24 = B[b0-24..b0-1])
// into 4 packed FP16x2 words (p01, p23, p45, p67). Branch-free; reuses ht4_pack_f16x2_u32.
template <bool UsePk16 = true>
__device__ __forceinline__ void ht3_decode_cur24_to_f16x2_4(uint32_t prev24, uint32_t cur24, uint32_t &p01,
                                                            uint32_t &p23, uint32_t &p45, uint32_t &p67) {
    const uint32_t cur_hi8 = cur24 << 8;
    const uint32_t s0 = __builtin_amdgcn_alignbit(prev24, cur_hi8, 29);
    const uint32_t s1 = __builtin_amdgcn_alignbit(prev24, cur_hi8, 26);
    const uint32_t s2 = __builtin_amdgcn_alignbit(prev24, cur_hi8, 23);
    const uint32_t s3 = __builtin_amdgcn_alignbit(prev24, cur_hi8, 20);
    const uint32_t s4 = __builtin_amdgcn_alignbit(prev24, cur_hi8, 17);
    const uint32_t s5 = cur24 >> 6;
    const uint32_t s6 = cur24 >> 3;
    const uint32_t s7 = cur24;

    p01 = ht4_pack_f16x2_u32<UsePk16, false, false>(s0, s1);
    p23 = ht4_pack_f16x2_u32<UsePk16, false, false>(s2, s3);
    p45 = ht4_pack_f16x2_u32<UsePk16, false, false>(s4, s5);
    p67 = ht4_pack_f16x2_u32<UsePk16, false, false>(s6, s7);
}

#endif

}  // namespace faf::kernels
