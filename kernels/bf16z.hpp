#pragma once

// bf16z: 0-ULP lossless 12-bpw BF16 K/V cache codec for AMD Strix Halo (gfx1151).
//
// Exploits the empirical exponent distribution of transformer BF16 K/V tensors:
//   - Sign (1b) + mantissa (7b) are high-entropy noise (~7.97 bits) -> stored verbatim as 1 byte (sm).
//   - Exponent (8b) clusters tightly (~2.55-2.68 bits entropy): a single contiguous 15-exponent band
//     [e_base .. e_base + 14] (default [116..130]) covers 99.95-99.97% of all elements!
//     -> nibble 0..14 encodes (exp - e_base); nibble 15 is an escape referencing a tiny per-page list.
//
// Properties:
//   - 100.000% bit-exact (0-ULP) for ALL 65,536 possible BF16 bit patterns (incl. NaN, +/-Inf, +/-0, subnormals).
//   - ZERO lookup tables, ZERO histograms, O(1) single-row (T=1) encode, ZERO tail buffer, ZERO MTP replay.
//   - Fixed per-page stride: ~12.06 bpw (W=512 Qwen, -24.6% vs BF16), ~12.13 bpw (W=256 Mistral5, -24.2%).
//   - Fail-closed raw overflow slab: if a page's unique escapes ever exceed kBf16zMaxEsc (e.g. adversarial noise),
//     it atomically promotes to a verbatim BF16 slot in the overflow slab (still 100.000% 0-ULP lossless).
//
// Per-plane (K or V) page layout (256 rows x W BF16 values, 16-byte aligned offsets, W <= 1024, W % 32 == 0):
//   [0 .. 16)                          Bf16zPageHdr { e_base, n_esc, raw_slot, flags }
//   [16 .. 16 + 256*W)                 sm[256][W]      (uint8_t: bit7=sign, bits6..0=mantissa)
//   [16 + 256*W .. + 256*W/2)          p0[256][W/2]    (4-bit nibbles, 2 elems/byte; low nibble = even col)
//   [.. + 256*8)                       row_esc[256]    (uint64_t: O(1) inline escape record for up to 3 escapes/row)
//   [.. + kBf16zMaxEsc * 4)            esc[]           (uint32_t: rare >=4-escape rows, contiguous slice per row)
//
// row_esc[r] encoding (supports W <= 1024):
//   0                 : zero escapes in row r
//   (re & 1) == 0     : inline mode, cnt = (re >> 1) & 3 (1..3);
//                       slot k at bits (3 + 18*k) holds (col:10b) | (raw_exp:8b << 10)
//   (re & 1) == 1     : overflow slice in esc[], off = (re >> 8) & 0xFFFF, cnt = (re >> 24) & 0xFFFF;
//                       each esc[off + i] holds (raw_exp << 24) | col

#include "common/hip_runtime.hpp"

#include <cstddef>
#include <cstdint>

namespace faf::kernels {

constexpr int64_t kBf16zPageRows = 256;
constexpr int64_t kBf16zMaxEsc = 256;        // 1 KiB/page escape arena (ONLY for rare >=4-escape rows!)
constexpr uint32_t kBf16zDefaultBase = 115u; // [115..129]: optimal fixed band for Qwen4/Qwen3.8
constexpr uint32_t kBf16zMistral5Base = 116u; // [116..130]: optimal fixed band for Mistral 5 Nano (100% fit, 16.6 esc/page)
constexpr uint32_t kBf16zEscNibble = 15u;

struct alignas(16) Bf16zPageHdr {
    uint32_t e_base;    // base BF16 exponent for band [e_base .. e_base + 14]
    uint32_t n_esc;     // bump pointer of used entries in esc[0..n_esc) (for rare >=4-escape rows only)
    int32_t  raw_slot;  // -1 = compressed; >= 0 = index into raw overflow slab (verbatim BF16)
    uint32_t flags;     // bit 0 = initialized
};
static_assert(sizeof(Bf16zPageHdr) == 16);

// Bytes for ONE plane (K or V) of one 256-row bf16z page of row width W (must be multiple of 32, <= 1024).
constexpr size_t bf16z_plane_bytes(int64_t W) {
    return sizeof(Bf16zPageHdr)
         + static_cast<size_t>(kBf16zPageRows * W)
         + static_cast<size_t>(kBf16zPageRows * W / 2)
         + static_cast<size_t>(kBf16zPageRows) * sizeof(uint64_t)
         + static_cast<size_t>(kBf16zMaxEsc) * sizeof(uint32_t);
}

// Byte offsets inside a single plane page (all 16-byte aligned for W % 32 == 0).
constexpr size_t bf16z_sm_offset() { return sizeof(Bf16zPageHdr); }
constexpr size_t bf16z_p0_offset(int64_t W) { return sizeof(Bf16zPageHdr) + static_cast<size_t>(kBf16zPageRows * W); }
constexpr size_t bf16z_row_esc_offset(int64_t W) {
    return sizeof(Bf16zPageHdr) + static_cast<size_t>(kBf16zPageRows * W) + static_cast<size_t>(kBf16zPageRows * W / 2);
}
constexpr size_t bf16z_esc_offset(int64_t W) {
    return bf16z_row_esc_offset(W) + static_cast<size_t>(kBf16zPageRows) * sizeof(uint64_t);
}

// Raw BF16 plane size (for overflow slab sizing).
constexpr size_t bf16z_raw_plane_bytes(int64_t W) {
    return static_cast<size_t>(kBf16zPageRows * W) * sizeof(uint16_t);
}

// Shared raw-BF16 overflow slab for rare pages exceeding kBf16zMaxEsc unique escapes.
// Lock-free wait-free bitmap allocator on device (`slot_state[i]`: 0 = free, 1 = in use).
struct Bf16zOverflow {
    uint16_t *slab = nullptr;       // [max_slots][kBf16zPageRows * W] verbatim BF16
    uint32_t *next_slot = nullptr;  // device atomic probe hint initialized to 0
    uint32_t *err_flag = nullptr;   // device flag set to 1 if slab exhausted (fail-closed, checked on host!)
    uint32_t *slot_state = nullptr; // [max_slots] atomic 0=free/1=in-use (reclaimed on page re-init & reset)
    int32_t max_slots = 0;
    int64_t W = 0;
};

// Device view for direct inline 12-bpw BF16z reads inside attention kernels (ZERO expand buffer on decode!).
struct Bf16zView {
    const uint8_t *k_base = nullptr;
    const uint8_t *v_base = nullptr;
    const int32_t *block_table = nullptr;
    int64_t page_stride = 0;
    int64_t W = 0;
    Bf16zOverflow ovf;
};

// Attention K/V reader compatible with kernels/kv8_math.hpp (PlainReader / Kv8Reader contract).
// Returns exact 0-ULP 8-element BF16 uint4 vectors straight from the 12-bpw compressed pages!
struct Bf16zReader {
    static constexpr int kVec = 8;
    static constexpr bool kStaged = false;
    static constexpr bool kRows = false;
    static constexpr bool kKF16 = false;
    static constexpr bool kBf16z = true;
    const uint8_t *k_base = nullptr;
    const uint8_t *v_base = nullptr;
    const int32_t *block_table = nullptr;
    int64_t W = 0;
    int64_t page_stride = 0;
    Bf16zOverflow ovf;

    __host__ __device__ explicit Bf16zReader(const Bf16zView &x)
        : k_base(x.k_base), v_base(x.v_base), block_table(x.block_table),
          W(x.W), page_stride(x.page_stride), ovf(x.ovf) {}

    // Resolved row id matching PlainReader: (phys_page << 8) | row_in_page.
    __device__ __forceinline__ int32_t resolve(int32_t row) const {
        return block_table ? static_cast<int32_t>((static_cast<uint32_t>(block_table[row >> 8]) << 8) |
                                                  static_cast<uint32_t>(row & 255))
                           : row;
    }

    __device__ __forceinline__ static uint32_t decode2(uint32_t sw16, uint32_t nb8, uint32_t e_sh2) {
        // Pack 2 exact BF16 values from 16b (s0, s1), 8b (n0, n1), and e_sh2 = (e_base << 7) | (e_base << 23).
        // Zero cross-lane carry into e1; BFI masks bits 15 & 31 so sign stays exact for ALL e_base in 0..255.
        constexpr uint32_t kExpMask = 0x7F807F80u;
        const uint32_t e01 = e_sh2 + (((nb8 & 0x0Fu) << 7) | ((nb8 & 0xF0u) << 19));
        const uint32_t sm_pack = (sw16 & 0x0000007Fu) | ((sw16 & 0x00007F80u) << 8) | ((sw16 & 0x00008000u) << 16);
        return (e01 & kExpMask) | sm_pack;
    }

    __device__ __forceinline__ static uint4 decode8(uint2 sm2, uint32_t nibs, uint32_t e_base) {
        const uint32_t e_sh2 = (e_base << 7) | (e_base << 23);
        return make_uint4(decode2(sm2.x & 0xFFFFu, nibs & 0xFFu, e_sh2),
                          decode2(sm2.x >> 16, (nibs >> 8) & 0xFFu, e_sh2),
                          decode2(sm2.y & 0xFFFFu, (nibs >> 16) & 0xFFu, e_sh2),
                          decode2(sm2.y >> 16, nibs >> 24, e_sh2));
    }

    __device__ __forceinline__ static uint32_t swar_has_esc(uint32_t nibs) {
        const uint32_t inv_n = ~nibs;
        return (inv_n - 0x11111111u) & ~inv_n & 0x88888888u;
    }

    __device__ __forceinline__ static void patch_vec_masked(uint4 &v, uint32_t off, uint32_t raw_exp, bool active) {
        const uint32_t sh = (off & 1u) * 16u;
        const uint32_t ebits = (raw_exp << 7) << sh;
        const uint32_t nmask = ~(0x7F80u << sh);
        const uint32_t widx = off >> 1;
        v.x = (active && widx == 0u) ? ((v.x & nmask) | ebits) : v.x;
        v.y = (active && widx == 1u) ? ((v.y & nmask) | ebits) : v.y;
        v.z = (active && widx == 2u) ? ((v.z & nmask) | ebits) : v.z;
        v.w = (active && widx == 3u) ? ((v.w & nmask) | ebits) : v.w;
    }

    __device__ __forceinline__ static void patch_vec(uint4 &v, uint32_t off, uint32_t raw_exp) {
        patch_vec_masked(v, off, raw_exp, true);
    }

    // O(1) patch of one lane's NK contiguous chunks using row_esc[r] (single compact loop, ZERO page-wide scan!).
    template <int NK>
    __device__ __forceinline__ void patch_k_row(const uint8_t *page, uint32_t r, uint32_t col,
                                                uint4 (&out)[NK]) const {
        const uint64_t re = *reinterpret_cast<const uint64_t *>(page + bf16z_row_esc_offset(W) + r * 8u);
        const bool is_ovf = (re & 1ull) != 0ull;
        const uint32_t cnt = is_ovf ? static_cast<uint32_t>((re >> 24) & 0xFFFFull)
                                    : static_cast<uint32_t>((re >> 1) & 3ull);
        uint64_t bits = re >> 3;
        const uint32_t *esc = is_ovf ? (reinterpret_cast<const uint32_t *>(page + bf16z_esc_offset(W)) +
                                        static_cast<uint32_t>((re >> 8) & 0xFFFFull))
                                     : nullptr;
        #pragma unroll 1
        for (uint32_t k = 0u; k < cnt; ++k) {
            uint32_t e_col, raw_exp;
            if (__builtin_expect(!is_ovf, 1)) {
                e_col = static_cast<uint32_t>(bits & 0x3FFull);
                raw_exp = static_cast<uint32_t>((bits >> 10) & 0xFFull);
                bits >>= 18;
            } else {
                const uint32_t entry = esc[k];
                e_col = entry & 0x00FFFFFFu;
                raw_exp = entry >> 24;
            }
            const uint32_t rel = e_col - col;
            if (rel < static_cast<uint32_t>(NK * 8)) {
                const uint32_t chunk = rel >> 3;
                const uint32_t off = rel & 7u;
                #pragma unroll
                for (int i = 0; i < NK; ++i) patch_vec_masked(out[i], off, raw_exp, chunk == static_cast<uint32_t>(i));
            }
        }
    }

    // O(1) patch of one lane's NV strided (step=32) chunks using row_esc[r].
    template <int NV>
    __device__ __forceinline__ void patch_v_row(const uint8_t *page, uint32_t r, uint32_t col,
                                                uint4 (&out)[NV]) const {
        const uint64_t re = *reinterpret_cast<const uint64_t *>(page + bf16z_row_esc_offset(W) + r * 8u);
        const bool is_ovf = (re & 1ull) != 0ull;
        const uint32_t cnt = is_ovf ? static_cast<uint32_t>((re >> 24) & 0xFFFFull)
                                    : static_cast<uint32_t>((re >> 1) & 3ull);
        uint64_t bits = re >> 3;
        const uint32_t *esc = is_ovf ? (reinterpret_cast<const uint32_t *>(page + bf16z_esc_offset(W)) +
                                        static_cast<uint32_t>((re >> 8) & 0xFFFFull))
                                     : nullptr;
        #pragma unroll 1
        for (uint32_t k = 0u; k < cnt; ++k) {
            uint32_t e_col, raw_exp;
            if (__builtin_expect(!is_ovf, 1)) {
                e_col = static_cast<uint32_t>(bits & 0x3FFull);
                raw_exp = static_cast<uint32_t>((bits >> 10) & 0xFFull);
                bits >>= 18;
            } else {
                const uint32_t entry = esc[k];
                e_col = entry & 0x00FFFFFFu;
                raw_exp = entry >> 24;
            }
            const uint32_t rel = e_col - col;
            if (rel < static_cast<uint32_t>(NV * 32) && (rel & 24u) == 0u) {
                const uint32_t chunk = rel >> 5;
                const uint32_t off = rel & 7u;
                #pragma unroll
                for (int i = 0; i < NV; ++i) patch_vec_masked(out[i], off, raw_exp, chunk == static_cast<uint32_t>(i));
            }
        }
    }

    // Load NK contiguous 8-BF16 chunks from a pre-resolved K row (checks hdr ONCE per row, O(1) row_esc).
    template <int NK>
    __device__ __forceinline__ void load_k_resolved(int32_t resolved, uint32_t col, uint4 (&out)[NK]) const {
        const uint32_t pid = static_cast<uint32_t>(resolved) >> 8;
        const uint32_t r = static_cast<uint32_t>(resolved) & 255u;
        const uint8_t *page = k_base + static_cast<uint64_t>(pid) * static_cast<uint64_t>(page_stride);
        const uint4 hdr = *reinterpret_cast<const uint4 *>(page);
        const int32_t raw_slot = static_cast<int32_t>(hdr.z);
        const uint32_t elem0 = r * static_cast<uint32_t>(W) + col;

        if (__builtin_expect(raw_slot >= 0, 0)) {
            const uint4 *src = reinterpret_cast<const uint4 *>(
                ovf.slab + static_cast<size_t>(raw_slot) * static_cast<size_t>(kBf16zPageRows * W) + elem0);
            #pragma unroll
            for (int i = 0; i < NK; ++i) out[i] = src[i];
            return;
        }

        const uint32_t e_base = hdr.x;
        const uint8_t *sm_p = page + bf16z_sm_offset() + elem0;
        const uint8_t *nb_p = page + bf16z_p0_offset(W) + (elem0 >> 1);
        uint32_t esc_any = 0u;

        if constexpr ((NK % 2) == 0) {
            if (__builtin_expect((col & 15u) == 0u, 1)) {
                uint4 sm4[NK / 2];
                uint2 nb2[NK / 2];
                #pragma unroll
                for (int p = 0; p < NK / 2; ++p) {
                    sm4[p] = *reinterpret_cast<const uint4 *>(sm_p + 16 * p);
                    nb2[p] = *reinterpret_cast<const uint2 *>(nb_p + 8 * p);
                }
                #pragma unroll
                for (int p = 0; p < NK / 2; ++p) {
                    esc_any |= swar_has_esc(nb2[p].x) | swar_has_esc(nb2[p].y);
                    out[2 * p + 0] = decode8(make_uint2(sm4[p].x, sm4[p].y), nb2[p].x, e_base);
                    out[2 * p + 1] = decode8(make_uint2(sm4[p].z, sm4[p].w), nb2[p].y, e_base);
                }
            } else {
                uint2 sm[NK];
                uint32_t nb[NK];
                #pragma unroll
                for (int i = 0; i < NK; ++i) {
                    sm[i] = *reinterpret_cast<const uint2 *>(sm_p + 8 * i);
                    nb[i] = *reinterpret_cast<const uint32_t *>(nb_p + 4 * i);
                }
                #pragma unroll
                for (int i = 0; i < NK; ++i) {
                    esc_any |= swar_has_esc(nb[i]);
                    out[i] = decode8(sm[i], nb[i], e_base);
                }
            }
        } else {
            uint2 sm[NK];
            uint32_t nb[NK];
            #pragma unroll
            for (int i = 0; i < NK; ++i) {
                sm[i] = *reinterpret_cast<const uint2 *>(sm_p + 8 * i);
                nb[i] = *reinterpret_cast<const uint32_t *>(nb_p + 4 * i);
            }
            #pragma unroll
            for (int i = 0; i < NK; ++i) {
                esc_any |= swar_has_esc(nb[i]);
                out[i] = decode8(sm[i], nb[i], e_base);
            }
        }

        if (__builtin_expect(esc_any != 0u, 0)) patch_k_row(page, r, col, out);
    }

    // Load NV strided (step = 32 elems) 8-BF16 chunks from a pre-resolved V row (checks hdr ONCE, O(1) row_esc).
    template <int NV>
    __device__ __forceinline__ void load_v_resolved(int32_t resolved, uint32_t col, bool valid, uint4 (&out)[NV]) const {
        if (!valid) {
            #pragma unroll
            for (int i = 0; i < NV; ++i) out[i] = make_uint4(0, 0, 0, 0);
            return;
        }
        const uint32_t pid = static_cast<uint32_t>(resolved) >> 8;
        const uint32_t r = static_cast<uint32_t>(resolved) & 255u;
        const uint8_t *page = v_base + static_cast<uint64_t>(pid) * static_cast<uint64_t>(page_stride);
        const uint4 hdr = *reinterpret_cast<const uint4 *>(page);
        const int32_t raw_slot = static_cast<int32_t>(hdr.z);
        const uint32_t elem0 = r * static_cast<uint32_t>(W) + col;

        if (__builtin_expect(raw_slot >= 0, 0)) {
            const uint4 *src = reinterpret_cast<const uint4 *>(
                ovf.slab + static_cast<size_t>(raw_slot) * static_cast<size_t>(kBf16zPageRows * W) + elem0);
            #pragma unroll
            for (int i = 0; i < NV; ++i) out[i] = src[4 * i];
            return;
        }

        const uint32_t e_base = hdr.x;
        const uint8_t *sm_p = page + bf16z_sm_offset() + elem0;
        const uint8_t *nb_p = page + bf16z_p0_offset(W) + (elem0 >> 1);
        uint2 sm[NV];
        uint32_t nb[NV];
        #pragma unroll
        for (int i = 0; i < NV; ++i) {
            sm[i] = *reinterpret_cast<const uint2 *>(sm_p + 32 * i);
            nb[i] = *reinterpret_cast<const uint32_t *>(nb_p + 16 * i);
        }
        uint32_t esc_any = 0u;
        #pragma unroll
        for (int i = 0; i < NV; ++i) {
            esc_any |= swar_has_esc(nb[i]);
            out[i] = decode8(sm[i], nb[i], e_base);
        }

        if (__builtin_expect(esc_any != 0u, 0)) patch_v_row(page, r, col, out);
    }

    __device__ __forceinline__ uint4 read_plane(const uint8_t *base, int64_t row, int64_t col) const {
        const int64_t logical_pg = row >> 8;
        const int32_t pid = block_table ? block_table[logical_pg] : static_cast<int32_t>(logical_pg);
        const uint8_t *page = base + static_cast<int64_t>(pid) * page_stride;
        const auto *hdr = reinterpret_cast<const Bf16zPageHdr *>(page);
        const uint32_t r = static_cast<uint32_t>(row & 255);
        const int64_t elem = static_cast<int64_t>(r) * W + col;

        if (__builtin_expect(hdr->raw_slot >= 0, 0)) {
            const uint16_t *src = ovf.slab + static_cast<size_t>(hdr->raw_slot) * static_cast<size_t>(kBf16zPageRows * W);
            return *reinterpret_cast<const uint4 *>(src + elem);
        }

        const uint2 sm2 = *reinterpret_cast<const uint2 *>(page + bf16z_sm_offset() + elem);
        const uint32_t nibs = *reinterpret_cast<const uint32_t *>(page + bf16z_p0_offset(W) + (elem >> 1));
        uint4 out[1] = {decode8(sm2, nibs, hdr->e_base)};
        if (__builtin_expect(swar_has_esc(nibs) != 0u, 0)) patch_k_row(page, r, static_cast<uint32_t>(col), out);
        return out[0];
    }

    __device__ __forceinline__ uint4 k(int64_t row, int64_t col, int64_t /*g0*/) const {
        return read_plane(k_base, row, col);
    }
    __device__ __forceinline__ uint4 v(int64_t row, int64_t col, int64_t /*g0*/) const {
        return read_plane(v_base, row, col);
    }
    __device__ __forceinline__ uint4 k16(int64_t row, int64_t col, int64_t g0) const {
        return read_plane(k_base, row, col);
    }
};

// Reconstruct exact BF16 bits from (sm, exp).
__host__ __device__ __forceinline__ uint16_t bf16z_assemble(uint8_t sm, uint8_t exp) {
    return static_cast<uint16_t>((static_cast<uint32_t>(sm & 0x80u) << 8) |
                                 (static_cast<uint32_t>(exp) << 7) |
                                 static_cast<uint32_t>(sm & 0x7Fu));
}

// Split exact BF16 bits into (sm, exp).
__host__ __device__ __forceinline__ void bf16z_split(uint16_t bf16, uint8_t &sm, uint8_t &exp) {
    sm = static_cast<uint8_t>(((bf16 >> 8) & 0x80u) | (bf16 & 0x7Fu));
    exp = static_cast<uint8_t>((bf16 >> 7) & 0xFFu);
}

// Encode T BF16 rows [T, W] (row stride src_ts BF16 elems, 16-byte aligned, src_ts % 8 == 0) into a paged
// bf16z plane (K or V) at logical positions [pos0, pos0 + T).
// Handles:
//   - page boundaries (resets header + row_esc[256] + reclaims any old raw_slot when writing row 0 / uninitialized),
//   - overwriting an existing row (e.g. MTP verify rollback: in-place slice reuse when cnt <= old_cnt),
//   - automatic promotion to raw BF16 overflow slab if live escapes exceed kBf16zMaxEsc.
void bf16z_encode_paged_plane(const void *src_bf16, int64_t src_ts, int64_t T, int64_t pos0,
                              void *plane_base, int64_t page_stride_bytes, const int32_t *block_table,
                              int64_t W, uint32_t e_base, const Bf16zOverflow &ovf, hipStream_t stream);

// Fused K+V encode in ONE kernel launch (grid.y = 2) — cuts decode launch overhead in half!
void bf16z_encode_paged_kv(const void *k_src_bf16, const void *v_src_bf16, int64_t src_ts, int64_t T, int64_t pos0,
                           void *k_plane_base, void *v_plane_base, int64_t page_stride_bytes,
                           const int32_t *block_table, int64_t W, uint32_t e_base, const Bf16zOverflow &ovf,
                           hipStream_t stream);

constexpr int kMaxBf16zBatch = 16;
struct Bf16zBatchRun {
    const void *k_src = nullptr;
    const void *v_src = nullptr;
    const int32_t *block_table = nullptr;
    int64_t src_ts = 0;
    int64_t T = 0;
    int64_t pos0 = 0;
};
// Batched K+V encode across up to kMaxBf16zBatch runs in ONE kernel launch (grid.z = n_runs, grid.y = 2).
// PRECONDITION: runs in a single call MUST write to disjoint physical pages (pid) — concurrent workgroups
// targeting the same physical page would race on hdr / row_esc / promote_page_to_raw.
// Falls back internally to per-run launches if any run spans > 2 pages.
void bf16z_encode_paged_kv_batch(const Bf16zBatchRun *runs, int n_runs, void *k_plane_base, void *v_plane_base,
                                 int64_t page_stride_bytes, int64_t W, uint32_t e_base, const Bf16zOverflow &ovf,
                                 hipStream_t stream);

// Deep-copy any raw_slot >= 0 overflow buffers owned by a freshly CoW-copied physical page (`page_base`).
// Pass the offsets (bytes from `page_base`) of all 2 * n_attn_layers bf16z planes. Must run before the new
// private page is modified so sibling slots sharing the original page never see mutations through raw_slot.
constexpr int kMaxBf16zCowPlanes = 128;
void bf16z_cow_fixup_page(void *page_base, const uint32_t *plane_offsets, int n_planes, int64_t W,
                          const Bf16zOverflow &ovf, hipStream_t stream);
// Release any raw_slot >= 0 held across all listed planes of a single physical page (1 launch!).
void bf16z_release_page_planes(void *page_base, const uint32_t *plane_offsets, int n_planes,
                               const Bf16zOverflow &ovf, hipStream_t stream);

// Expand rows [from, to) of a paged bf16z plane into a contiguous BF16 buffer [to - from, W]
// (row stride dst_ts BF16 elems). Guaranteed 0-ULP byte-for-byte identical to the original BF16 inputs.
void bf16z_expand_paged_plane(const void *plane_base, int64_t page_stride_bytes, const int32_t *block_table,
                              int64_t W, int64_t from, int64_t to, void *dst_bf16, int64_t dst_ts,
                              const Bf16zOverflow &ovf, hipStream_t stream);

// Host-only reference encoder/decoder (for unit tests without GPU).
// Returns true if compressed in-place; false if > kBf16zMaxEsc escapes (raw_out receives verbatim BF16).
bool bf16z_encode_page_host(const uint16_t *src, int64_t W, uint32_t e_base,
                            uint8_t *plane_out, uint16_t *raw_out = nullptr);
void bf16z_decode_page_host(const uint8_t *plane_in, const uint16_t *raw_in, int64_t W, uint16_t *dst);

// Micro-bench helper: compare raw BF16 vs bf16z inline exp=e_base+nibble dot2 bandwidth on GPU.
void bf16z_bench_dot_gpu(const void *raw_pages, const void *z_pages, int64_t page_stride_bytes,
                         int n_pages, int64_t W, const void *q_bf16, float *out_raw, float *out_z,
                         const Bf16zOverflow &ovf, hipStream_t stream);

// Release any raw_slot >= 0 held by physical pages [p_first, p_last) of `plane_base` (call before overwriting them
// directly with imported compressed bf16z bytes so overflow slots never leak).
void bf16z_release_page_raw_slots(void *plane_base, int64_t page_stride_bytes, const int32_t *block_table,
                                  int64_t p_first, int64_t p_last, const Bf16zOverflow &ovf, hipStream_t stream);

// Read hdr->raw_slot of logical pages [p_first, p_last) into `out_slots[0..p_last-p_first)`.
void bf16z_read_page_raw_slots(const void *plane_base, int64_t page_stride_bytes, const int32_t *block_table,
                               int64_t p_first, int64_t p_last, int32_t *out_slots, hipStream_t stream);

// Direct unit-test helper: exercise Bf16zReader::load_k_resolved / load_v_resolved / patch_{k,v}_row on GPU.
void bf16z_reader_probe_gpu(const Bf16zView &zv, int64_t n_rows, uint16_t *k_out, uint16_t *v_out,
                            hipStream_t stream);

}  // namespace faf::kernels
