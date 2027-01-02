#include "kernels/bf16z.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"

#include <cstring>
#include <vector>

namespace faf::kernels {

namespace {

// Assemble 2 exact BF16 values packed into uint32_t.
__device__ __forceinline__ uint32_t pack_bf16x2(uint32_t sm0, uint32_t e0, uint32_t sm1, uint32_t e1) {
    const uint32_t b0 = ((sm0 & 0x80u) << 8) | ((e0 & 0xFFu) << 7) | (sm0 & 0x7Fu);
    const uint32_t b1 = ((sm1 & 0x80u) << 8) | ((e1 & 0xFFu) << 7) | (sm1 & 0x7Fu);
    return b0 | (b1 << 16);
}

// Intra-wave execution + LDS memory fence (AMDGPU wave_barrier alone is IntrNoMem!).
__device__ __forceinline__ void bf16z_wave_lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// Lock-free wait-free overflow slot alloc/free using slot_state[max_slots] (0 = free, 1 = in use).
__device__ __forceinline__ int32_t alloc_raw_slot(const Bf16zOverflow &ovf) {
    if (!ovf.slab || !ovf.next_slot || !ovf.slot_state || ovf.max_slots <= 0) {
        if (ovf.err_flag) atomicOr(ovf.err_flag, 1u);
        return -2;
    }
    const uint32_t cap = static_cast<uint32_t>(ovf.max_slots);
    const uint32_t start = atomicAdd(ovf.next_slot, 1u) % cap;
    for (uint32_t probe = 0u; probe < cap; ++probe) {
        const uint32_t idx = (start + probe < cap) ? (start + probe) : (start + probe - cap);
        if (atomicCAS(&ovf.slot_state[idx], 0u, 1u) == 0u) return static_cast<int32_t>(idx);
    }
    if (ovf.err_flag) atomicOr(ovf.err_flag, 1u);
    return -2;
}

__device__ __forceinline__ void free_raw_slot(const Bf16zOverflow &ovf, int32_t slot) {
    if (ovf.slot_state && slot >= 0 && slot < ovf.max_slots) {
        __threadfence();
        atomicExch(&ovf.slot_state[slot], 0u);
    }
}

// Reconstruct 16 exact BF16 values (8 uint32_t bf16x2 words) from 1 uint4 sm + 1 uint2 p0 using e_base + nibble.
// ZERO LUT, ZERO v_perm, ZERO LDS, ZERO branches!
__device__ __forceinline__ void unpack_16_bf16_fast(uint4 smv, uint2 pv, uint32_t e_base, uint32_t rec[8]) {
    const uint32_t smw[4] = {smv.x, smv.y, smv.z, smv.w};
    const uint32_t pw[2] = {pv.x, pv.y};
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t sw = smw[g];
        const uint32_t nibs = pw[g >> 1] >> ((g & 1) * 16);
        const uint32_t e0 = e_base + ((nibs >>  0) & 0xFu);
        const uint32_t e1 = e_base + ((nibs >>  4) & 0xFu);
        const uint32_t e2 = e_base + ((nibs >>  8) & 0xFu);
        const uint32_t e3 = e_base + ((nibs >> 12) & 0xFu);
        rec[g * 2 + 0] = pack_bf16x2(sw & 0xFFu, e0, (sw >> 8) & 0xFFu, e1);
        rec[g * 2 + 1] = pack_bf16x2((sw >> 16) & 0xFFu, e2, (sw >> 24) & 0xFFu, e3);
    }
}

__device__ __forceinline__ void patch_row_raw_dst(uint16_t *dst_row, const uint8_t *sm_row,
                                                  const uint8_t *page, int64_t W, uint64_t re) {
    if (re == 0ull) return;
    if ((re & 1ull) == 0ull) {
        const uint32_t cnt = static_cast<uint32_t>((re >> 1) & 3ull);
        uint64_t bits = re >> 3;
        for (uint32_t k = 0u; k < cnt; ++k) {
            const uint32_t col = static_cast<uint32_t>(bits & 0x3FFull);
            const uint8_t raw_exp = static_cast<uint8_t>((bits >> 10) & 0xFFull);
            if (col < static_cast<uint32_t>(W)) dst_row[col] = bf16z_assemble(sm_row[col], raw_exp);
            bits >>= 18;
        }
    } else {
        const uint32_t off = static_cast<uint32_t>((re >> 8) & 0xFFFFull);
        const uint32_t cnt = static_cast<uint32_t>((re >> 24) & 0xFFFFull);
        const uint32_t *esc = reinterpret_cast<const uint32_t *>(page + bf16z_esc_offset(W));
        for (uint32_t k = 0u; k < cnt; ++k) {
            const uint32_t entry = esc[off + k];
            const uint32_t col = entry & 0x00FFFFFFu;
            const uint8_t raw_exp = static_cast<uint8_t>(entry >> 24);
            if (col < static_cast<uint32_t>(W)) dst_row[col] = bf16z_assemble(sm_row[col], raw_exp);
        }
    }
}

__device__ __forceinline__ int32_t promote_page_to_raw(uint8_t *page, Bf16zPageHdr *hdr, int64_t W,
                                                       Bf16zOverflow ovf) {
    // Called by all threads of the single WG owning this page. Returns assigned raw_slot (>= 0) or < 0 on failure.
    __shared__ int32_t s_slot;
    if (threadIdx.x == 0) {
        int32_t slot = hdr->raw_slot;
        if (slot < 0) {
            slot = alloc_raw_slot(ovf);
            hdr->raw_slot = slot;
        }
        s_slot = slot;
    }
    __syncthreads();
    const int32_t slot = s_slot;
    if (slot < 0) return slot;

    uint16_t *dst = ovf.slab + static_cast<size_t>(slot) * static_cast<size_t>(kBf16zPageRows * W);
    const uint8_t *sm = page + bf16z_sm_offset();
    const uint8_t *p0 = page + bf16z_p0_offset(W);
    const uint64_t *row_esc = reinterpret_cast<const uint64_t *>(page + bf16z_row_esc_offset(W));
    const uint32_t e_base = hdr->e_base;
    const int64_t total_elems = kBf16zPageRows * W;
    const uint4 *sm16 = reinterpret_cast<const uint4 *>(sm);
    const uint2 *p08 = reinterpret_cast<const uint2 *>(p0);
    uint4 *dst4 = reinterpret_cast<uint4 *>(dst);

    for (int64_t j = threadIdx.x; j < total_elems / 16; j += blockDim.x) {
        uint32_t rec[8];
        unpack_16_bf16_fast(sm16[j], p08[j], e_base, rec);
        dst4[j * 2 + 0] = make_uint4(rec[0], rec[1], rec[2], rec[3]);
        dst4[j * 2 + 1] = make_uint4(rec[4], rec[5], rec[6], rec[7]);
    }
    __syncthreads();
    for (int32_t r = threadIdx.x; r < static_cast<int32_t>(kBf16zPageRows); r += blockDim.x) {
        const uint64_t re = row_esc[r];
        if (re != 0ull) patch_row_raw_dst(dst + r * W, sm + r * W, page, W, re);
    }
    __syncthreads();
    if (threadIdx.x == 0) hdr->n_esc = 0u;
    __syncthreads();
    return slot;
}

// One workgroup per touched (logical page, plane) where blockIdx.y = 0 (K), 1 (V).
// 1 warp (32 lanes) per row -> 8 rows processed in parallel per block, 100% coalesced uint4 loads,
// uint2 sm stores, uint32 p0 stores, ZERO atomics for rows with 0..3 escapes (99.8%+ of real KV rows!).
__launch_bounds__(256) __global__
void bf16z_encode_paged_kernel(const uint16_t *__restrict__ k_src, const uint16_t *__restrict__ v_src,
                               int64_t src_ts, int64_t T, int64_t pos0,
                               uint8_t *__restrict__ k_plane_base, uint8_t *__restrict__ v_plane_base,
                               int64_t page_stride_bytes, const int32_t *__restrict__ block_table,
                               int64_t W, uint32_t e_base, Bf16zOverflow ovf, int64_t first_page_idx) {
    const bool is_v = (blockIdx.y == 1);
    const uint16_t *src = is_v ? v_src : k_src;
    uint8_t *plane_base = is_v ? v_plane_base : k_plane_base;
    const int64_t logical_pg = first_page_idx + blockIdx.x;
    const int64_t pg_start = logical_pg * kBf16zPageRows;
    const int64_t pg_end = pg_start + kBf16zPageRows;
    const int64_t r_begin = max(pos0, pg_start);
    const int64_t r_end = min(pos0 + T, pg_end);
    if (r_begin >= r_end) return;

    const int32_t pid = block_table ? block_table[logical_pg] : static_cast<int32_t>(logical_pg);
    uint8_t *page = plane_base + static_cast<size_t>(pid) * page_stride_bytes;
    auto *hdr = reinterpret_cast<Bf16zPageHdr *>(page);
    uint64_t *row_esc = reinterpret_cast<uint64_t *>(page + bf16z_row_esc_offset(W));

    const int32_t local_start = static_cast<int32_t>(r_begin - pg_start);
    const int32_t local_end = static_cast<int32_t>(r_end - pg_start);
    const bool full_page = (local_start == 0 && local_end == kBf16zPageRows);

    __shared__ uint32_t s_init_page;
    __shared__ uint32_t s_overflow;
    __shared__ uint32_t s_row_cnt[8];
    __shared__ uint32_t s_row_esc[8][kBf16zMaxEsc];
    if (threadIdx.x == 0) {
        s_overflow = 0u;
        const bool do_init = full_page || local_start == 0 || hdr->flags == 0u;
        s_init_page = do_init ? 1u : 0u;
        if (do_init) {
            // Reclaim any prior raw overflow slot ONLY if page was previously initialized (flags != 0).
            if ((hdr->flags & 1u) != 0u && hdr->raw_slot >= 0) free_raw_slot(ovf, hdr->raw_slot);
            hdr->e_base = e_base;
            hdr->n_esc = 0u;
            hdr->raw_slot = -1;
            hdr->flags = 1u;
        }
    }
    __syncthreads();
    // CRITICAL-1 fix: ALWAYS clear all 256 row_esc slots on page init so stale entries from a previous
    // conversation can never be mistakenly "reused" by later partial writes (local_start > 0).
    if (s_init_page != 0u) {
        row_esc[threadIdx.x] = 0ull;
        __syncthreads();
    }

    // Fast path if page is already in raw overflow slab: write verbatim BF16 rows!
    if (__builtin_expect(hdr->raw_slot >= 0, 0)) {
        uint16_t *dst_raw = ovf.slab + static_cast<size_t>(hdr->raw_slot) * static_cast<size_t>(kBf16zPageRows * W);
        for (int64_t p = r_begin; p < r_end; ++p) {
            const uint16_t *srow = src + (p - pos0) * src_ts;
            uint16_t *drow = dst_raw + (p - pg_start) * W;
            for (int64_t c = threadIdx.x; c < W; c += blockDim.x) drow[c] = srow[c];
        }
        return;
    }

    const uint32_t cur_base = hdr->e_base;
    uint8_t *sm = page + bf16z_sm_offset();
    uint8_t *p0 = page + bf16z_p0_offset(W);
    uint32_t *esc = reinterpret_cast<uint32_t *>(page + bf16z_esc_offset(W));

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t n_chunks = static_cast<int32_t>(W >> 3);  // 8 BF16 elems per chunk (W % 32 == 0)

    for (int32_t lrow = local_start + warp; lrow < local_end; lrow += 8) {
        if (lane == 0) s_row_cnt[warp] = 0u;
        bf16z_wave_lds_barrier();

        const int64_t p = pg_start + lrow;
        const uint16_t *srow = src + (p - pos0) * src_ts;
        uint8_t *sm_row = sm + static_cast<size_t>(lrow) * static_cast<size_t>(W);
        uint8_t *p0_row = p0 + static_cast<size_t>(lrow) * static_cast<size_t>(W >> 1);

        for (int32_t ch = lane; ch < n_chunks; ch += 32) {
            const uint32_t col = static_cast<uint32_t>(ch << 3);
            const uint4 u4 = *reinterpret_cast<const uint4 *>(srow + col);
            const uint32_t w[4] = {u4.x, u4.y, u4.z, u4.w};
            uint32_t sm_out[2] = {0u, 0u};
            uint32_t nibs = 0u;
            uint32_t emask = 0u;
            uint8_t e_raw[8];

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint16_t b0 = static_cast<uint16_t>(w[i] & 0xFFFFu);
                const uint16_t b1 = static_cast<uint16_t>(w[i] >> 16);
                uint8_t sm0, e0, sm1, e1;
                bf16z_split(b0, sm0, e0);
                bf16z_split(b1, sm1, e1);
                e_raw[2 * i + 0] = e0;
                e_raw[2 * i + 1] = e1;
                sm_out[i >> 1] |= (static_cast<uint32_t>(sm0) << ((i & 1) * 16)) |
                                  (static_cast<uint32_t>(sm1) << ((i & 1) * 16 + 8));
                const int32_t d0 = static_cast<int32_t>(e0) - static_cast<int32_t>(cur_base);
                const int32_t d1 = static_cast<int32_t>(e1) - static_cast<int32_t>(cur_base);
                const uint32_t c0 = (d0 >= 0 && d0 < 15) ? static_cast<uint32_t>(d0) : kBf16zEscNibble;
                const uint32_t c1 = (d1 >= 0 && d1 < 15) ? static_cast<uint32_t>(d1) : kBf16zEscNibble;
                nibs |= (c0 << (8 * i)) | (c1 << (8 * i + 4));
                if (c0 == kBf16zEscNibble) emask |= (1u << (2 * i));
                if (c1 == kBf16zEscNibble) emask |= (1u << (2 * i + 1));
            }
            *reinterpret_cast<uint2 *>(sm_row + col) = make_uint2(sm_out[0], sm_out[1]);
            *reinterpret_cast<uint32_t *>(p0_row + (col >> 1)) = nibs;

            if (__builtin_expect(emask != 0u, 0)) {
                const uint32_t n_me = static_cast<uint32_t>(__popc(emask));
                uint32_t slot = atomicAdd(&s_row_cnt[warp], n_me);
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    if (emask & (1u << b)) {
                        if (slot < static_cast<uint32_t>(kBf16zMaxEsc)) {
                            s_row_esc[warp][slot] = (static_cast<uint32_t>(e_raw[b]) << 24) | (col + static_cast<uint32_t>(b));
                        } else {
                            atomicOr(&s_overflow, 1u);
                        }
                        ++slot;
                    }
                }
            }
        }
        bf16z_wave_lds_barrier();

        const uint32_t cnt = s_row_cnt[warp];
        if (cnt == 0u) {
            if (lane == 0) row_esc[lrow] = 0ull;
        } else if (cnt <= 3u) {
            if (lane == 0) {
                uint64_t re = static_cast<uint64_t>(cnt) << 1;
                for (uint32_t k = 0u; k < cnt; ++k) {
                    const uint32_t e = s_row_esc[warp][k];
                    const uint64_t packed = static_cast<uint64_t>(e & 0x3FFu) |
                                            (static_cast<uint64_t>(e >> 24) << 10);
                    re |= (packed << (3u + 18u * k));
                }
                row_esc[lrow] = re;
            }
        } else if (cnt <= static_cast<uint32_t>(kBf16zMaxEsc)) {
            uint32_t off = 0u;
            bool ok = true;
            if (lane == 0) {
                // Reuse the row's existing esc[] slice in-place on MTP rollback if it fits (zero leak!).
                const uint64_t old_re = (s_init_page != 0u) ? 0ull : row_esc[lrow];
                if ((old_re & 1ull) != 0ull && cnt <= static_cast<uint32_t>((old_re >> 24) & 0xFFFFull)) {
                    off = static_cast<uint32_t>((old_re >> 8) & 0xFFFFull);
                } else {
                    off = atomicAdd(&hdr->n_esc, cnt);
                    if (off + cnt > static_cast<uint32_t>(kBf16zMaxEsc)) ok = false;
                }
            }
            off = __shfl(off, 0, 32);
            ok = __shfl(static_cast<int>(ok), 0, 32) != 0;
            if (ok) {
                for (uint32_t k = static_cast<uint32_t>(lane); k < cnt; k += 32u) {
                    esc[off + k] = s_row_esc[warp][k];
                }
                if (lane == 0) {
                    row_esc[lrow] = 1ull | (static_cast<uint64_t>(off) << 8) | (static_cast<uint64_t>(cnt) << 24);
                }
            } else {
                if (lane == 0) atomicOr(&s_overflow, 1u);
            }
        } else {
            if (lane == 0) atomicOr(&s_overflow, 1u);
        }
        bf16z_wave_lds_barrier();
    }
    __syncthreads();

    // Clamp n_esc and promote to raw overflow slab if ANY row/page escape arena overflowed!
    if (__builtin_expect(s_overflow != 0u, 0)) {
        if (threadIdx.x == 0 && hdr->n_esc > static_cast<uint32_t>(kBf16zMaxEsc))
            hdr->n_esc = static_cast<uint32_t>(kBf16zMaxEsc);
        __syncthreads();
        const int32_t raw_slot = promote_page_to_raw(page, hdr, W, ovf);
        if (raw_slot >= 0) {
            uint16_t *dst_raw = ovf.slab + static_cast<size_t>(raw_slot) * static_cast<size_t>(kBf16zPageRows * W);
            for (int64_t p = r_begin; p < r_end; ++p) {
                const uint16_t *srow = src + (p - pos0) * src_ts;
                uint16_t *drow = dst_raw + (p - pg_start) * W;
                for (int64_t c = threadIdx.x; c < W; c += blockDim.x) drow[c] = srow[c];
            }
        }
    }
}

// Expand rows [from, to) of a paged bf16z plane back into exact 0-ULP BF16 rows.
__launch_bounds__(256) __global__
void bf16z_expand_paged_kernel(const uint8_t *__restrict__ plane_base, int64_t page_stride_bytes,
                               const int32_t *__restrict__ block_table, int64_t W,
                               int64_t from, int64_t to, uint16_t *__restrict__ dst, int64_t dst_ts,
                               Bf16zOverflow ovf, int64_t first_page_idx) {
    const int64_t logical_pg = first_page_idx + blockIdx.x;
    const int64_t pg_start = logical_pg * kBf16zPageRows;
    const int64_t r_begin = max(from, pg_start);
    const int64_t r_end = min(to, pg_start + kBf16zPageRows);
    if (r_begin >= r_end) return;

    const int32_t pid = block_table ? block_table[logical_pg] : static_cast<int32_t>(logical_pg);
    const uint8_t *page = plane_base + static_cast<size_t>(pid) * page_stride_bytes;
    const auto *hdr = reinterpret_cast<const Bf16zPageHdr *>(page);

    if (hdr->raw_slot >= 0) {
        const uint16_t *src_raw = ovf.slab + static_cast<size_t>(hdr->raw_slot) * static_cast<size_t>(kBf16zPageRows * W);
        for (int64_t p = r_begin; p < r_end; ++p) {
            const uint16_t *srow = src_raw + (p - pg_start) * W;
            uint16_t *drow = dst + (p - from) * dst_ts;
            for (int64_t c = threadIdx.x; c < W; c += blockDim.x) drow[c] = srow[c];
        }
        return;
    }

    const uint8_t *sm = page + bf16z_sm_offset();
    const uint8_t *p0 = page + bf16z_p0_offset(W);
    const uint64_t *row_esc = reinterpret_cast<const uint64_t *>(page + bf16z_row_esc_offset(W));
    const uint32_t e_base = hdr->e_base;
    const int64_t chunks_per_row = W / 16;
    const int64_t total_chunks = (r_end - r_begin) * chunks_per_row;
    const uint4 *sm16 = reinterpret_cast<const uint4 *>(sm);
    const uint2 *p08 = reinterpret_cast<const uint2 *>(p0);

    for (int64_t idx = threadIdx.x; idx < total_chunks; idx += blockDim.x) {
        const int64_t dr = idx / chunks_per_row;
        const int64_t ch = idx - dr * chunks_per_row;
        const int64_t p = r_begin + dr;
        const int64_t lrow = p - pg_start;
        const int64_t src_ch = lrow * chunks_per_row + ch;

        uint32_t rec[8];
        unpack_16_bf16_fast(sm16[src_ch], p08[src_ch], e_base, rec);
        uint4 *drow4 = reinterpret_cast<uint4 *>(dst + (p - from) * dst_ts + ch * 16);
        drow4[0] = make_uint4(rec[0], rec[1], rec[2], rec[3]);
        drow4[1] = make_uint4(rec[4], rec[5], rec[6], rec[7]);
    }
    __syncthreads();

    const int32_t l_begin = static_cast<int32_t>(r_begin - pg_start);
    const int32_t l_end = static_cast<int32_t>(r_end - pg_start);
    for (int32_t lrow = l_begin + static_cast<int32_t>(threadIdx.x); lrow < l_end; lrow += blockDim.x) {
        const uint64_t re = row_esc[lrow];
        if (re != 0ull) {
            patch_row_raw_dst(dst + (pg_start + lrow - from) * dst_ts, sm + lrow * W, page, W, re);
        }
    }
}

// Micro-benchmark kernels (exact hardware fdot2_bf16 comparison: raw BF16 vs bf16z e_base+nibble).
__launch_bounds__(256) __global__
void bf16z_bench_raw_kernel(const uint4 *__restrict__ raw_pages, const uint32_t *__restrict__ q_bf16x2,
                            int64_t W, float *__restrict__ out, int n_pages) {
    const int pg = blockIdx.x;
    if (pg >= n_pages) return;
    __shared__ uint32_t q_lds[256];
    for (int i = threadIdx.x; i < W / 2; i += 256) q_lds[i] = q_bf16x2[i];
    __syncthreads();
    const int64_t row_u4 = W / 8;
    const uint4 *src = raw_pages + static_cast<size_t>(pg) * (kBf16zPageRows * row_u4);
    using bf16x2 = __attribute__((__vector_size__(4))) __bf16;
    float acc = 0.0f;
    const int64_t total_u4 = kBf16zPageRows * row_u4;
    for (int64_t j = threadIdx.x; j < total_u4; j += 256) {
        const uint4 v = src[j];
        const int qc = static_cast<int>((j % row_u4) * 4);
        acc = __builtin_amdgcn_fdot2_f32_bf16(std::bit_cast<bf16x2>(v.x), std::bit_cast<bf16x2>(q_lds[qc + 0]), acc, false);
        acc = __builtin_amdgcn_fdot2_f32_bf16(std::bit_cast<bf16x2>(v.y), std::bit_cast<bf16x2>(q_lds[qc + 1]), acc, false);
        acc = __builtin_amdgcn_fdot2_f32_bf16(std::bit_cast<bf16x2>(v.z), std::bit_cast<bf16x2>(q_lds[qc + 2]), acc, false);
        acc = __builtin_amdgcn_fdot2_f32_bf16(std::bit_cast<bf16x2>(v.w), std::bit_cast<bf16x2>(q_lds[qc + 3]), acc, false);
    }
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0) out[pg * 8 + (threadIdx.x >> 5)] = acc;
}

__launch_bounds__(256) __global__
void bf16z_bench_z_kernel(const uint8_t *__restrict__ z_pages, int64_t page_stride_bytes,
                          const uint32_t *__restrict__ q_bf16x2, int64_t W,
                          float *__restrict__ out, Bf16zOverflow ovf, int n_pages) {
    const int pg = blockIdx.x;
    if (pg >= n_pages) return;
    __shared__ uint32_t q_lds[256];
    for (int i = threadIdx.x; i < W / 2; i += 256) q_lds[i] = q_bf16x2[i];
    __syncthreads();
    const uint8_t *page = z_pages + static_cast<size_t>(pg) * page_stride_bytes;
    const auto *hdr = reinterpret_cast<const Bf16zPageHdr *>(page);
    using bf16x2 = __attribute__((__vector_size__(4))) __bf16;
    float acc = 0.0f;

    if (hdr->raw_slot >= 0) {
        const uint4 *src = reinterpret_cast<const uint4 *>(ovf.slab + static_cast<size_t>(hdr->raw_slot) * static_cast<size_t>(kBf16zPageRows * W));
        const int64_t row_u4 = W / 8;
        for (int64_t j = threadIdx.x; j < kBf16zPageRows * row_u4; j += 256) {
            const uint4 v = src[j];
            const int qc = static_cast<int>((j % row_u4) * 4);
            acc = __builtin_amdgcn_fdot2_f32_bf16(std::bit_cast<bf16x2>(v.x), std::bit_cast<bf16x2>(q_lds[qc + 0]), acc, false);
            acc = __builtin_amdgcn_fdot2_f32_bf16(std::bit_cast<bf16x2>(v.y), std::bit_cast<bf16x2>(q_lds[qc + 1]), acc, false);
            acc = __builtin_amdgcn_fdot2_f32_bf16(std::bit_cast<bf16x2>(v.z), std::bit_cast<bf16x2>(q_lds[qc + 2]), acc, false);
            acc = __builtin_amdgcn_fdot2_f32_bf16(std::bit_cast<bf16x2>(v.w), std::bit_cast<bf16x2>(q_lds[qc + 3]), acc, false);
        }
    } else {
        const uint32_t e_base = hdr->e_base;
        const uint8_t *sm = page + bf16z_sm_offset();
        const uint4 *sm16 = reinterpret_cast<const uint4 *>(sm);
        const uint2 *p08 = reinterpret_cast<const uint2 *>(page + bf16z_p0_offset(W));
        const int64_t chunks_per_row = W / 16;
        const int64_t total_chunks = kBf16zPageRows * chunks_per_row;
        for (int64_t j = threadIdx.x; j < total_chunks; j += 256) {
            uint32_t rec[8];
            unpack_16_bf16_fast(sm16[j], p08[j], e_base, rec);
            const int qc = static_cast<int>((j % chunks_per_row) * 8);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc = __builtin_amdgcn_fdot2_f32_bf16(std::bit_cast<bf16x2>(rec[k]),
                                                      std::bit_cast<bf16x2>(q_lds[qc + k]), acc, false);
            }
        }
        // Per-row exact escape patch via row_esc[r]
        const uint64_t *row_esc = reinterpret_cast<const uint64_t *>(page + bf16z_row_esc_offset(W));
        const uint32_t *esc = reinterpret_cast<const uint32_t *>(page + bf16z_esc_offset(W));
        auto fix_one = [&](uint32_t r, uint32_t col, uint8_t raw_exp) {
            const uint8_t sm_b = sm[static_cast<size_t>(r) * static_cast<size_t>(W) + col];
            const uint16_t b_true = bf16z_assemble(sm_b, raw_exp);
            const uint16_t b_fake = bf16z_assemble(sm_b, static_cast<uint8_t>(e_base + kBf16zEscNibble));
            const uint32_t qw = q_lds[col >> 1];
            const uint16_t q16 = static_cast<uint16_t>((col & 1u) ? (qw >> 16) : (qw & 0xFFFFu));
            const float fq = __uint_as_float(static_cast<uint32_t>(q16) << 16);
            const float ft = __uint_as_float(static_cast<uint32_t>(b_true) << 16);
            const float ff = __uint_as_float(static_cast<uint32_t>(b_fake) << 16);
            acc += (ft - ff) * fq;
        };
        for (uint32_t r = threadIdx.x; r < static_cast<uint32_t>(kBf16zPageRows); r += 256u) {
            const uint64_t re = row_esc[r];
            if (__builtin_expect(re == 0ull, 1)) continue;
            if ((re & 1ull) == 0ull) {
                const uint32_t cnt = static_cast<uint32_t>((re >> 1) & 3ull);
                uint64_t bits = re >> 3;
                for (uint32_t k = 0u; k < cnt; ++k) {
                    fix_one(r, static_cast<uint32_t>(bits & 0x3FFull), static_cast<uint8_t>((bits >> 10) & 0xFFull));
                    bits >>= 18;
                }
            } else {
                const uint32_t off = static_cast<uint32_t>((re >> 8) & 0xFFFFull);
                const uint32_t cnt = static_cast<uint32_t>((re >> 24) & 0xFFFFull);
                for (uint32_t k = 0u; k < cnt; ++k) {
                    const uint32_t entry = esc[off + k];
                    fix_one(r, entry & 0x00FFFFFFu, static_cast<uint8_t>(entry >> 24));
                }
            }
        }
    }
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0) out[pg * 8 + (threadIdx.x >> 5)] = acc;
}

}  // namespace

void bf16z_encode_paged_plane(const void *src_bf16, int64_t src_ts, int64_t T, int64_t pos0,
                              void *plane_base, int64_t page_stride_bytes, const int32_t *block_table,
                              int64_t W, uint32_t e_base, const Bf16zOverflow &ovf, hipStream_t stream) {
    if (T <= 0) return;
    FAF_CHECK(src_bf16 && plane_base && W > 0 && W <= 1024 && (W % 32) == 0 && src_ts >= W && (src_ts % 8) == 0 &&
                  pos0 >= 0 && reinterpret_cast<uintptr_t>(src_bf16) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(plane_base) % 16 == 0,
              "bf16z_encode_paged_plane: bad args/align W=", W, " src_ts=", src_ts, " pos0=", pos0);
    FAF_CHECK(page_stride_bytes >= static_cast<int64_t>(bf16z_plane_bytes(W)) && (page_stride_bytes % 16) == 0,
              "bf16z_encode_paged_plane: bad page_stride_bytes=", page_stride_bytes);
    const int64_t p0 = pos0 / kBf16zPageRows;
    const int64_t p1 = (pos0 + T - 1) / kBf16zPageRows;
    const unsigned n_pg = static_cast<unsigned>(p1 - p0 + 1);
    hipLaunchKernelGGL(bf16z_encode_paged_kernel, dim3(n_pg, 1), dim3(256), 0, stream,
                       static_cast<const uint16_t *>(src_bf16), nullptr, src_ts, T, pos0,
                       static_cast<uint8_t *>(plane_base), nullptr, page_stride_bytes, block_table, W, e_base, ovf, p0);
    FAF_HIP_CHECK(hipGetLastError(), "bf16z_encode_paged_plane");
}

void bf16z_encode_paged_kv(const void *k_src_bf16, const void *v_src_bf16, int64_t src_ts, int64_t T, int64_t pos0,
                           void *k_plane_base, void *v_plane_base, int64_t page_stride_bytes,
                           const int32_t *block_table, int64_t W, uint32_t e_base, const Bf16zOverflow &ovf,
                           hipStream_t stream) {
    if (T <= 0) return;
    FAF_CHECK(k_src_bf16 && v_src_bf16 && k_plane_base && v_plane_base && W > 0 && W <= 1024 && (W % 32) == 0 &&
                  src_ts >= W && (src_ts % 8) == 0 && pos0 >= 0 &&
                  reinterpret_cast<uintptr_t>(k_src_bf16) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(v_src_bf16) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(k_plane_base) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(v_plane_base) % 16 == 0,
              "bf16z_encode_paged_kv: bad args/align W=", W, " src_ts=", src_ts, " pos0=", pos0);
    FAF_CHECK(page_stride_bytes >= static_cast<int64_t>(bf16z_plane_bytes(W)) && (page_stride_bytes % 16) == 0,
              "bf16z_encode_paged_kv: bad page_stride_bytes=", page_stride_bytes);
    const int64_t p0 = pos0 / kBf16zPageRows;
    const int64_t p1 = (pos0 + T - 1) / kBf16zPageRows;
    const unsigned n_pg = static_cast<unsigned>(p1 - p0 + 1);
    hipLaunchKernelGGL(bf16z_encode_paged_kernel, dim3(n_pg, 2), dim3(256), 0, stream,
                       static_cast<const uint16_t *>(k_src_bf16), static_cast<const uint16_t *>(v_src_bf16),
                       src_ts, T, pos0, static_cast<uint8_t *>(k_plane_base), static_cast<uint8_t *>(v_plane_base),
                       page_stride_bytes, block_table, W, e_base, ovf, p0);
    FAF_HIP_CHECK(hipGetLastError(), "bf16z_encode_paged_kv");
}

namespace {
struct Bf16zBatchArg {
    Bf16zBatchRun r[kMaxBf16zBatch];
};

__launch_bounds__(256) __global__
void bf16z_encode_paged_kv_batch_kernel(Bf16zBatchArg arg, uint8_t *__restrict__ k_plane_base,
                                        uint8_t *__restrict__ v_plane_base, int64_t page_stride_bytes,
                                        int64_t W, uint32_t e_base, Bf16zOverflow ovf) {
    const int run_idx = blockIdx.z;
    const Bf16zBatchRun &rn = arg.r[run_idx];
    const int64_t p0 = rn.pos0 / kBf16zPageRows;
    const int64_t p1 = (rn.pos0 + rn.T - 1) / kBf16zPageRows;
    if (blockIdx.x > static_cast<unsigned>(p1 - p0)) return;
    const bool is_v = (blockIdx.y == 1);
    const uint16_t *src = static_cast<const uint16_t *>(is_v ? rn.v_src : rn.k_src);
    uint8_t *plane_base = is_v ? v_plane_base : k_plane_base;
    const int64_t logical_pg = p0 + blockIdx.x;
    const int64_t pg_start = logical_pg * kBf16zPageRows;
    const int64_t r_begin = max(rn.pos0, pg_start);
    const int64_t r_end = min(rn.pos0 + rn.T, pg_start + kBf16zPageRows);
    if (r_begin >= r_end) return;

    const int32_t pid = rn.block_table ? rn.block_table[logical_pg] : static_cast<int32_t>(logical_pg);
    uint8_t *page = plane_base + static_cast<size_t>(pid) * page_stride_bytes;
    auto *hdr = reinterpret_cast<Bf16zPageHdr *>(page);
    uint64_t *row_esc = reinterpret_cast<uint64_t *>(page + bf16z_row_esc_offset(W));
    const int32_t local_start = static_cast<int32_t>(r_begin - pg_start);
    const int32_t local_end = static_cast<int32_t>(r_end - pg_start);
    const bool full_page = (local_start == 0 && local_end == kBf16zPageRows);

    __shared__ uint32_t s_init_page;
    __shared__ uint32_t s_overflow;
    __shared__ uint32_t s_row_cnt[8];
    __shared__ uint32_t s_row_esc[8][kBf16zMaxEsc];
    if (threadIdx.x == 0) {
        s_overflow = 0u;
        const bool do_init = full_page || local_start == 0 || hdr->flags == 0u;
        s_init_page = do_init ? 1u : 0u;
        if (do_init) {
            if ((hdr->flags & 1u) != 0u && hdr->raw_slot >= 0) free_raw_slot(ovf, hdr->raw_slot);
            hdr->e_base = e_base;
            hdr->n_esc = 0u;
            hdr->raw_slot = -1;
            hdr->flags = 1u;
        }
    }
    __syncthreads();
    if (s_init_page != 0u) {
        row_esc[threadIdx.x] = 0ull;
        __syncthreads();
    }

    if (__builtin_expect(hdr->raw_slot >= 0, 0)) {
        uint16_t *dst_raw = ovf.slab + static_cast<size_t>(hdr->raw_slot) * static_cast<size_t>(kBf16zPageRows * W);
        for (int64_t p = r_begin; p < r_end; ++p) {
            const uint16_t *srow = src + (p - rn.pos0) * rn.src_ts;
            uint16_t *drow = dst_raw + (p - pg_start) * W;
            for (int64_t c = threadIdx.x; c < W; c += blockDim.x) drow[c] = srow[c];
        }
        return;
    }

    const uint32_t cur_base = hdr->e_base;
    uint8_t *sm = page + bf16z_sm_offset();
    uint8_t *p0_ptr = page + bf16z_p0_offset(W);
    uint32_t *esc = reinterpret_cast<uint32_t *>(page + bf16z_esc_offset(W));

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t n_chunks = static_cast<int32_t>(W >> 3);

    for (int32_t lrow = local_start + warp; lrow < local_end; lrow += 8) {
        if (lane == 0) s_row_cnt[warp] = 0u;
        bf16z_wave_lds_barrier();

        const int64_t p = pg_start + lrow;
        const uint16_t *srow = src + (p - rn.pos0) * rn.src_ts;
        uint8_t *sm_row = sm + static_cast<size_t>(lrow) * static_cast<size_t>(W);
        uint8_t *p0_row = p0_ptr + static_cast<size_t>(lrow) * static_cast<size_t>(W >> 1);

        for (int32_t ch = lane; ch < n_chunks; ch += 32) {
            const uint32_t col = static_cast<uint32_t>(ch << 3);
            const uint4 u4 = *reinterpret_cast<const uint4 *>(srow + col);
            const uint32_t w[4] = {u4.x, u4.y, u4.z, u4.w};
            uint32_t sm_out[2] = {0u, 0u};
            uint32_t nibs = 0u;
            uint32_t emask = 0u;
            uint8_t e_raw[8];

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint8_t sm0, e0, sm1, e1;
                bf16z_split(static_cast<uint16_t>(w[i] & 0xFFFFu), sm0, e0);
                bf16z_split(static_cast<uint16_t>(w[i] >> 16), sm1, e1);
                e_raw[2 * i + 0] = e0;
                e_raw[2 * i + 1] = e1;
                sm_out[i >> 1] |= (static_cast<uint32_t>(sm0) << ((i & 1) * 16)) |
                                  (static_cast<uint32_t>(sm1) << ((i & 1) * 16 + 8));
                const int32_t d0 = static_cast<int32_t>(e0) - static_cast<int32_t>(cur_base);
                const int32_t d1 = static_cast<int32_t>(e1) - static_cast<int32_t>(cur_base);
                const uint32_t c0 = (d0 >= 0 && d0 < 15) ? static_cast<uint32_t>(d0) : kBf16zEscNibble;
                const uint32_t c1 = (d1 >= 0 && d1 < 15) ? static_cast<uint32_t>(d1) : kBf16zEscNibble;
                nibs |= (c0 << (8 * i)) | (c1 << (8 * i + 4));
                if (c0 == kBf16zEscNibble) emask |= (1u << (2 * i));
                if (c1 == kBf16zEscNibble) emask |= (1u << (2 * i + 1));
            }
            *reinterpret_cast<uint2 *>(sm_row + col) = make_uint2(sm_out[0], sm_out[1]);
            *reinterpret_cast<uint32_t *>(p0_row + (col >> 1)) = nibs;

            if (__builtin_expect(emask != 0u, 0)) {
                uint32_t slot = atomicAdd(&s_row_cnt[warp], static_cast<uint32_t>(__popc(emask)));
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    if (emask & (1u << b)) {
                        if (slot < static_cast<uint32_t>(kBf16zMaxEsc))
                            s_row_esc[warp][slot] = (static_cast<uint32_t>(e_raw[b]) << 24) | (col + static_cast<uint32_t>(b));
                        else
                            atomicOr(&s_overflow, 1u);
                        ++slot;
                    }
                }
            }
        }
        bf16z_wave_lds_barrier();

        const uint32_t cnt = s_row_cnt[warp];
        if (cnt == 0u) {
            if (lane == 0) row_esc[lrow] = 0ull;
        } else if (cnt <= 3u) {
            if (lane == 0) {
                uint64_t re = static_cast<uint64_t>(cnt) << 1;
                for (uint32_t k = 0u; k < cnt; ++k) {
                    const uint32_t e = s_row_esc[warp][k];
                    re |= ((static_cast<uint64_t>(e & 0x3FFu) | (static_cast<uint64_t>(e >> 24) << 10))
                           << (3u + 18u * k));
                }
                row_esc[lrow] = re;
            }
        } else if (cnt <= static_cast<uint32_t>(kBf16zMaxEsc)) {
            uint32_t off = 0u;
            bool ok = true;
            if (lane == 0) {
                const uint64_t old_re = (s_init_page != 0u) ? 0ull : row_esc[lrow];
                if ((old_re & 1ull) != 0ull && cnt <= static_cast<uint32_t>((old_re >> 24) & 0xFFFFull))
                    off = static_cast<uint32_t>((old_re >> 8) & 0xFFFFull);
                else {
                    off = atomicAdd(&hdr->n_esc, cnt);
                    if (off + cnt > static_cast<uint32_t>(kBf16zMaxEsc)) ok = false;
                }
            }
            off = __shfl(off, 0, 32);
            ok = __shfl(static_cast<int>(ok), 0, 32) != 0;
            if (ok) {
                for (uint32_t k = static_cast<uint32_t>(lane); k < cnt; k += 32u) esc[off + k] = s_row_esc[warp][k];
                if (lane == 0)
                    row_esc[lrow] = 1ull | (static_cast<uint64_t>(off) << 8) | (static_cast<uint64_t>(cnt) << 24);
            } else if (lane == 0) atomicOr(&s_overflow, 1u);
        } else if (lane == 0) atomicOr(&s_overflow, 1u);
        bf16z_wave_lds_barrier();
    }
    __syncthreads();

    if (__builtin_expect(s_overflow != 0u, 0)) {
        if (threadIdx.x == 0 && hdr->n_esc > static_cast<uint32_t>(kBf16zMaxEsc))
            hdr->n_esc = static_cast<uint32_t>(kBf16zMaxEsc);
        __syncthreads();
        const int32_t raw_slot = promote_page_to_raw(page, hdr, W, ovf);
        if (raw_slot >= 0) {
            uint16_t *dst_raw = ovf.slab + static_cast<size_t>(raw_slot) * static_cast<size_t>(kBf16zPageRows * W);
            for (int64_t p = r_begin; p < r_end; ++p) {
                const uint16_t *srow = src + (p - rn.pos0) * rn.src_ts;
                uint16_t *drow = dst_raw + (p - pg_start) * W;
                for (int64_t c = threadIdx.x; c < W; c += blockDim.x) drow[c] = srow[c];
            }
        }
    }
}

struct Bf16zCowArg {
    uint32_t off[kMaxBf16zCowPlanes];
};

__launch_bounds__(256) __global__
void bf16z_cow_fixup_kernel(uint8_t *page_base, Bf16zCowArg arg, int64_t W, Bf16zOverflow ovf) {
    uint8_t *plane = page_base + arg.off[blockIdx.x];
    auto *hdr = reinterpret_cast<Bf16zPageHdr *>(plane);
    __shared__ int32_t s_old;
    __shared__ int32_t s_new;
    if (threadIdx.x == 0) {
        const int32_t old_slot = ((hdr->flags & 1u) != 0u) ? hdr->raw_slot : -1;
        s_old = old_slot;
        if (old_slot >= 0) {
            const int32_t new_slot = alloc_raw_slot(ovf);
            hdr->raw_slot = new_slot;
            s_new = new_slot;
        } else {
            s_new = -1;
        }
    }
    __syncthreads();
    if (s_old < 0 || s_new < 0) return;
    const size_t n_u4 = static_cast<size_t>(kBf16zPageRows * W) / 8u;
    const uint4 *src = reinterpret_cast<const uint4 *>(
        ovf.slab + static_cast<size_t>(s_old) * static_cast<size_t>(kBf16zPageRows * W));
    uint4 *dst = reinterpret_cast<uint4 *>(
        ovf.slab + static_cast<size_t>(s_new) * static_cast<size_t>(kBf16zPageRows * W));
    for (size_t i = threadIdx.x; i < n_u4; i += blockDim.x) dst[i] = src[i];
}
}  // namespace

__launch_bounds__(128) __global__
void bf16z_release_page_planes_kernel(uint8_t *page_base, Bf16zCowArg arg, int n_planes, Bf16zOverflow ovf) {
    const int i = threadIdx.x;
    if (i >= n_planes) return;
    auto *hdr = reinterpret_cast<Bf16zPageHdr *>(page_base + arg.off[i]);
    if ((hdr->flags & 1u) != 0u && hdr->raw_slot >= 0) {
        free_raw_slot(ovf, hdr->raw_slot);
        hdr->raw_slot = -1;
    }
}

void bf16z_release_page_planes(void *page_base, const uint32_t *plane_offsets, int n_planes,
                               const Bf16zOverflow &ovf, hipStream_t stream) {
    if (n_planes <= 0) return;
    FAF_CHECK(page_base && plane_offsets && reinterpret_cast<uintptr_t>(page_base) % 16 == 0,
              "bf16z_release_page_planes: bad args n_planes=", n_planes);
    for (int off = 0; off < n_planes; off += kMaxBf16zCowPlanes) {
        const int cnt = std::min(kMaxBf16zCowPlanes, n_planes - off);
        Bf16zCowArg arg{};
        for (int i = 0; i < cnt; ++i) {
            FAF_CHECK((plane_offsets[off + i] % 16u) == 0u, "bf16z_release_page_planes: unaligned plane offset");
            arg.off[i] = plane_offsets[off + i];
        }
        hipLaunchKernelGGL(bf16z_release_page_planes_kernel, dim3(1u), dim3(128u), 0, stream,
                           static_cast<uint8_t *>(page_base), arg, cnt, ovf);
        FAF_HIP_CHECK(hipGetLastError(), "bf16z_release_page_planes");
    }
}

void bf16z_cow_fixup_page(void *page_base, const uint32_t *plane_offsets, int n_planes, int64_t W,
                          const Bf16zOverflow &ovf, hipStream_t stream) {
    if (n_planes <= 0) return;
    FAF_CHECK(page_base && plane_offsets && W >= 32 && W <= 1024 && (W % 32) == 0 &&
                  reinterpret_cast<uintptr_t>(page_base) % 16 == 0,
              "bf16z_cow_fixup_page: bad args n_planes=", n_planes, " W=", W);
    for (int off = 0; off < n_planes; off += kMaxBf16zCowPlanes) {
        const int cnt = std::min(kMaxBf16zCowPlanes, n_planes - off);
        Bf16zCowArg arg{};
        for (int i = 0; i < cnt; ++i) {
            FAF_CHECK((plane_offsets[off + i] % 16u) == 0u, "bf16z_cow_fixup_page: unaligned plane offset");
            arg.off[i] = plane_offsets[off + i];
        }
        hipLaunchKernelGGL(bf16z_cow_fixup_kernel, dim3(static_cast<unsigned>(cnt)), dim3(256), 0, stream,
                           static_cast<uint8_t *>(page_base), arg, W, ovf);
        FAF_HIP_CHECK(hipGetLastError(), "bf16z_cow_fixup_page");
    }
}

void bf16z_encode_paged_kv_batch(const Bf16zBatchRun *runs, int n_runs, void *k_plane_base, void *v_plane_base,
                                 int64_t page_stride_bytes, int64_t W, uint32_t e_base, const Bf16zOverflow &ovf,
                                 hipStream_t stream) {
    if (n_runs <= 0) return;
    if (n_runs == 1) {
        bf16z_encode_paged_kv(runs[0].k_src, runs[0].v_src, runs[0].src_ts, runs[0].T, runs[0].pos0,
                              k_plane_base, v_plane_base, page_stride_bytes, runs[0].block_table, W, e_base, ovf,
                              stream);
        return;
    }
    FAF_CHECK(runs && n_runs <= kMaxBf16zBatch && k_plane_base && v_plane_base && W > 0 && W <= 1024 && (W % 32) == 0 &&
                  reinterpret_cast<uintptr_t>(k_plane_base) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(v_plane_base) % 16 == 0,
              "bf16z_encode_paged_kv_batch: bad args n_runs=", n_runs, " W=", W);
    FAF_CHECK(page_stride_bytes >= static_cast<int64_t>(bf16z_plane_bytes(W)) && (page_stride_bytes % 16) == 0,
              "bf16z_encode_paged_kv_batch: bad page_stride_bytes=", page_stride_bytes);
    Bf16zBatchArg arg{};
    unsigned max_pg = 1;
    bool all_fit = true;
    for (int i = 0; i < n_runs; ++i) {
        const auto &rn = runs[i];
        FAF_CHECK(rn.k_src && rn.v_src && rn.T >= 1 && rn.pos0 >= 0 && rn.src_ts >= W && (rn.src_ts % 8) == 0 &&
                      reinterpret_cast<uintptr_t>(rn.k_src) % 16 == 0 &&
                      reinterpret_cast<uintptr_t>(rn.v_src) % 16 == 0,
                  "bf16z_encode_paged_kv_batch: bad run ", i);
        const unsigned np = static_cast<unsigned>((rn.pos0 + rn.T - 1) / kBf16zPageRows - rn.pos0 / kBf16zPageRows + 1);
        if (np > 2) all_fit = false;
        if (np > max_pg) max_pg = np;
        arg.r[i] = rn;
    }
    if (!all_fit) {
        for (int i = 0; i < n_runs; ++i)
            bf16z_encode_paged_kv(runs[i].k_src, runs[i].v_src, runs[i].src_ts, runs[i].T, runs[i].pos0,
                                  k_plane_base, v_plane_base, page_stride_bytes, runs[i].block_table, W, e_base, ovf,
                                  stream);
        return;
    }
    hipLaunchKernelGGL(bf16z_encode_paged_kv_batch_kernel, dim3(max_pg, 2, static_cast<unsigned>(n_runs)),
                       dim3(256), 0, stream, arg, static_cast<uint8_t *>(k_plane_base),
                       static_cast<uint8_t *>(v_plane_base), page_stride_bytes, W, e_base, ovf);
    FAF_HIP_CHECK(hipGetLastError(), "bf16z_encode_paged_kv_batch");
}

void bf16z_expand_paged_plane(const void *plane_base, int64_t page_stride_bytes, const int32_t *block_table,
                              int64_t W, int64_t from, int64_t to, void *dst_bf16, int64_t dst_ts,
                              const Bf16zOverflow &ovf, hipStream_t stream) {
    if (to <= from) return;
    FAF_CHECK(plane_base && dst_bf16 && W > 0 && W <= 1024 && (W % 32) == 0 && dst_ts >= W && (dst_ts % 8) == 0 &&
                  from >= 0 && reinterpret_cast<uintptr_t>(plane_base) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(dst_bf16) % 16 == 0,
              "bf16z_expand_paged_plane: bad args/align W=", W, " dst_ts=", dst_ts, " from=", from);
    FAF_CHECK(page_stride_bytes >= static_cast<int64_t>(bf16z_plane_bytes(W)) && (page_stride_bytes % 16) == 0,
              "bf16z_expand_paged_plane: bad page_stride_bytes=", page_stride_bytes);
    const int64_t p0 = from / kBf16zPageRows;
    const int64_t p1 = (to - 1) / kBf16zPageRows;
    const unsigned n_pg = static_cast<unsigned>(p1 - p0 + 1);
    hipLaunchKernelGGL(bf16z_expand_paged_kernel, dim3(n_pg), dim3(256), 0, stream,
                       static_cast<const uint8_t *>(plane_base), page_stride_bytes, block_table, W,
                       from, to, static_cast<uint16_t *>(dst_bf16), dst_ts, ovf, p0);
    FAF_HIP_CHECK(hipGetLastError(), "bf16z_expand_paged_plane");
}

bool bf16z_encode_page_host(const uint16_t *src, int64_t W, uint32_t e_base,
                            uint8_t *plane_out, uint16_t *raw_out) {
    FAF_CHECK(src && plane_out && W > 0 && W <= 1024 && (W % 32) == 0, "bf16z_encode_page_host: bad args");
    const int64_t n = kBf16zPageRows * W;
    uint8_t *sm = plane_out + bf16z_sm_offset();
    uint8_t *p0 = plane_out + bf16z_p0_offset(W);
    uint64_t *row_esc = reinterpret_cast<uint64_t *>(plane_out + bf16z_row_esc_offset(W));
    uint32_t *esc = reinterpret_cast<uint32_t *>(plane_out + bf16z_esc_offset(W));
    uint32_t n_esc = 0u;
    bool overflow = false;
    for (int64_t r = 0; r < kBf16zPageRows; ++r) {
        std::vector<uint32_t> re_list;
        const int64_t rb = r * W;
        for (int64_t c = 0; c < W; c += 2) {
            uint8_t sm0, e0, sm1, e1;
            bf16z_split(src[rb + c], sm0, e0);
            bf16z_split(src[rb + c + 1], sm1, e1);
            sm[rb + c] = sm0;
            sm[rb + c + 1] = sm1;
            const int32_t d0 = static_cast<int32_t>(e0) - static_cast<int32_t>(e_base);
            const int32_t d1 = static_cast<int32_t>(e1) - static_cast<int32_t>(e_base);
            const uint32_t c0 = (d0 >= 0 && d0 < 15) ? static_cast<uint32_t>(d0) : kBf16zEscNibble;
            const uint32_t c1 = (d1 >= 0 && d1 < 15) ? static_cast<uint32_t>(d1) : kBf16zEscNibble;
            p0[(rb + c) >> 1] = static_cast<uint8_t>(c0 | (c1 << 4));
            if (c0 == kBf16zEscNibble) re_list.push_back((static_cast<uint32_t>(e0) << 24) | static_cast<uint32_t>(c));
            if (c1 == kBf16zEscNibble) re_list.push_back((static_cast<uint32_t>(e1) << 24) | static_cast<uint32_t>(c + 1));
        }
        if (re_list.empty()) {
            row_esc[r] = 0ull;
        } else if (re_list.size() <= 3) {
            uint64_t re = static_cast<uint64_t>(re_list.size()) << 1;
            for (size_t k = 0; k < re_list.size(); ++k) {
                const uint32_t e = re_list[k];
                const uint64_t packed = static_cast<uint64_t>(e & 0x3FFu) | (static_cast<uint64_t>(e >> 24) << 10);
                re |= (packed << (3u + 18u * k));
            }
            row_esc[r] = re;
        } else if (n_esc + re_list.size() <= static_cast<size_t>(kBf16zMaxEsc)) {
            const uint32_t off = n_esc;
            const uint32_t cnt = static_cast<uint32_t>(re_list.size());
            for (uint32_t k = 0u; k < cnt; ++k) esc[off + k] = re_list[k];
            n_esc += cnt;
            row_esc[r] = 1ull | (static_cast<uint64_t>(off) << 8) | (static_cast<uint64_t>(cnt) << 24);
        } else {
            overflow = true;
        }
    }
    Bf16zPageHdr hdr{};
    hdr.e_base = e_base;
    hdr.flags = 1u;
    if (overflow) {
        hdr.n_esc = 0u;
        hdr.raw_slot = 0;
        std::memcpy(plane_out, &hdr, sizeof(hdr));
        if (raw_out) std::memcpy(raw_out, src, static_cast<size_t>(n) * sizeof(uint16_t));
        return false;
    }
    hdr.n_esc = n_esc;
    hdr.raw_slot = -1;
    std::memcpy(plane_out, &hdr, sizeof(hdr));
    return true;
}

void bf16z_decode_page_host(const uint8_t *plane_in, const uint16_t *raw_in, int64_t W, uint16_t *dst) {
    FAF_CHECK(plane_in && dst && W > 0 && W <= 1024 && (W % 32) == 0, "bf16z_decode_page_host: bad args");
    const int64_t n = kBf16zPageRows * W;
    Bf16zPageHdr hdr{};
    std::memcpy(&hdr, plane_in, sizeof(hdr));
    if (hdr.raw_slot >= 0) {
        FAF_CHECK(raw_in != nullptr, "bf16z_decode_page_host: raw_slot set but raw_in is null");
        std::memcpy(dst, raw_in, static_cast<size_t>(n) * sizeof(uint16_t));
        return;
    }
    const uint8_t *sm = plane_in + bf16z_sm_offset();
    const uint8_t *p0 = plane_in + bf16z_p0_offset(W);
    const uint64_t *row_esc = reinterpret_cast<const uint64_t *>(plane_in + bf16z_row_esc_offset(W));
    const uint32_t *esc = reinterpret_cast<const uint32_t *>(plane_in + bf16z_esc_offset(W));
    for (int64_t i = 0; i < n; i += 2) {
        const uint8_t pb = p0[i >> 1];
        dst[i] = bf16z_assemble(sm[i], static_cast<uint8_t>(hdr.e_base + (pb & 0xFu)));
        dst[i + 1] = bf16z_assemble(sm[i + 1], static_cast<uint8_t>(hdr.e_base + (pb >> 4)));
    }
    for (int64_t r = 0; r < kBf16zPageRows; ++r) {
        const uint64_t re = row_esc[r];
        if (re == 0ull) continue;
        const int64_t rb = r * W;
        if ((re & 1ull) == 0ull) {
            const uint32_t cnt = static_cast<uint32_t>((re >> 1) & 3ull);
            uint64_t bits = re >> 3;
            for (uint32_t k = 0u; k < cnt; ++k) {
                const uint32_t col = static_cast<uint32_t>(bits & 0x3FFull);
                const uint8_t raw_exp = static_cast<uint8_t>((bits >> 10) & 0xFFull);
                if (col < static_cast<uint32_t>(W)) dst[rb + col] = bf16z_assemble(sm[rb + col], raw_exp);
                bits >>= 18;
            }
        } else {
            const uint32_t off = static_cast<uint32_t>((re >> 8) & 0xFFFFull);
            const uint32_t cnt = static_cast<uint32_t>((re >> 24) & 0xFFFFull);
            for (uint32_t k = 0u; k < cnt; ++k) {
                const uint32_t entry = esc[off + k];
                const uint32_t col = entry & 0x00FFFFFFu;
                const uint8_t raw_exp = static_cast<uint8_t>(entry >> 24);
                if (col < static_cast<uint32_t>(W)) dst[rb + col] = bf16z_assemble(sm[rb + col], raw_exp);
            }
        }
    }
}

void bf16z_bench_dot_gpu(const void *raw_pages, const void *z_pages, int64_t page_stride_bytes,
                         int n_pages, int64_t W, const void *q_bf16, float *out_raw, float *out_z,
                         const Bf16zOverflow &ovf, hipStream_t stream) {
    FAF_CHECK(W <= 512 && (W % 32) == 0, "bf16z_bench_dot_gpu: W=", W);
    if (out_raw) {
        hipLaunchKernelGGL(bf16z_bench_raw_kernel, dim3(static_cast<unsigned>(n_pages)), dim3(256), 0, stream,
                           static_cast<const uint4 *>(raw_pages), static_cast<const uint32_t *>(q_bf16),
                           W, out_raw, n_pages);
    }
    if (out_z) {
        hipLaunchKernelGGL(bf16z_bench_z_kernel, dim3(static_cast<unsigned>(n_pages)), dim3(256), 0, stream,
                           static_cast<const uint8_t *>(z_pages), page_stride_bytes,
                           static_cast<const uint32_t *>(q_bf16), W, out_z, ovf, n_pages);
    }
    FAF_HIP_CHECK(hipGetLastError(), "bf16z_bench_dot_gpu");
}

namespace {
__launch_bounds__(32) __global__
void bf16z_reader_probe_kernel(Bf16zView zv, int64_t n_rows, uint16_t *k_out, uint16_t *v_out) {
    const int64_t row = blockIdx.x;
    if (row >= n_rows) return;
    const Bf16zReader rd(zv);
    const int32_t resolved = rd.resolve(static_cast<int32_t>(row));
    const uint32_t W = static_cast<uint32_t>(zv.W);
    for (uint32_t col_k = static_cast<uint32_t>(threadIdx.x * 32); col_k + 32u <= W;
         col_k += static_cast<uint32_t>(blockDim.x * 32)) {
        uint4 kk[4];
        rd.template load_k_resolved<4>(resolved, col_k, kk);
        uint4 *dst = reinterpret_cast<uint4 *>(k_out + row * zv.W + col_k);
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = kk[i];
    }
    for (uint32_t col_v = static_cast<uint32_t>(threadIdx.x * 8); col_v + 8u <= W;
         col_v += static_cast<uint32_t>(blockDim.x * 8)) {
        uint4 vv[1];
        rd.template load_v_resolved<1>(resolved, col_v, true, vv);
        *reinterpret_cast<uint4 *>(v_out + row * zv.W + col_v) = vv[0];
    }
}
}  // namespace

void bf16z_reader_probe_gpu(const Bf16zView &zv, int64_t n_rows, uint16_t *k_out, uint16_t *v_out,
                            hipStream_t stream) {
    if (n_rows <= 0) return;
    FAF_CHECK(zv.k_base && zv.v_base && k_out && v_out && zv.W >= 32 && zv.W <= 1024 && (zv.W % 32) == 0,
              "bf16z_reader_probe_gpu: bad args");
    hipLaunchKernelGGL(bf16z_reader_probe_kernel, dim3(static_cast<unsigned>(n_rows)),
                       dim3(static_cast<unsigned>(zv.W / 32)), 0, stream, zv, n_rows, k_out, v_out);
    FAF_HIP_CHECK(hipGetLastError(), "bf16z_reader_probe_gpu");
}

namespace {
__launch_bounds__(64) __global__
void bf16z_release_raw_slots_kernel(uint8_t *plane_base, int64_t page_stride_bytes, const int32_t *block_table,
                                    int64_t p_first, int64_t n_pages, Bf16zOverflow ovf) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_pages) return;
    const int64_t lg = p_first + i;
    const int32_t pid = block_table ? block_table[lg] : static_cast<int32_t>(lg);
    auto *hdr = reinterpret_cast<Bf16zPageHdr *>(plane_base + static_cast<size_t>(pid) * static_cast<size_t>(page_stride_bytes));
    if ((hdr->flags & 1u) != 0u && hdr->raw_slot >= 0) {
        free_raw_slot(ovf, hdr->raw_slot);
        hdr->raw_slot = -1;
    }
}

__launch_bounds__(64) __global__
void bf16z_read_raw_slots_kernel(const uint8_t *plane_base, int64_t page_stride_bytes, const int32_t *block_table,
                                 int64_t p_first, int64_t n_pages, int32_t *out_slots) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_pages) return;
    const int64_t lg = p_first + i;
    const int32_t pid = block_table ? block_table[lg] : static_cast<int32_t>(lg);
    const auto *hdr = reinterpret_cast<const Bf16zPageHdr *>(
        plane_base + static_cast<size_t>(pid) * static_cast<size_t>(page_stride_bytes));
    out_slots[i] = ((hdr->flags & 1u) != 0u && hdr->raw_slot >= 0) ? hdr->raw_slot : -1;
}
}  // namespace

void bf16z_release_page_raw_slots(void *plane_base, int64_t page_stride_bytes, const int32_t *block_table,
                                  int64_t p_first, int64_t p_last, const Bf16zOverflow &ovf, hipStream_t stream) {
    const int64_t n = p_last - p_first;
    if (n <= 0) return;
    FAF_CHECK(plane_base && page_stride_bytes > 0 && p_first >= 0, "bf16z_release_page_raw_slots: bad args");
    const unsigned grid = static_cast<unsigned>((n + 63) / 64);
    hipLaunchKernelGGL(bf16z_release_raw_slots_kernel, dim3(grid), dim3(64), 0, stream,
                       static_cast<uint8_t *>(plane_base), page_stride_bytes, block_table, p_first, n, ovf);
    FAF_HIP_CHECK(hipGetLastError(), "bf16z_release_page_raw_slots");
}

void bf16z_read_page_raw_slots(const void *plane_base, int64_t page_stride_bytes, const int32_t *block_table,
                               int64_t p_first, int64_t p_last, int32_t *out_slots, hipStream_t stream) {
    const int64_t n = p_last - p_first;
    if (n <= 0) return;
    FAF_CHECK(plane_base && out_slots && page_stride_bytes > 0 && p_first >= 0, "bf16z_read_page_raw_slots: bad args");
    const unsigned grid = static_cast<unsigned>((n + 63) / 64);
    hipLaunchKernelGGL(bf16z_read_raw_slots_kernel, dim3(grid), dim3(64), 0, stream,
                       static_cast<const uint8_t *>(plane_base), page_stride_bytes, block_table, p_first, n, out_slots);
    FAF_HIP_CHECK(hipGetLastError(), "bf16z_read_page_raw_slots");
}

}  // namespace faf::kernels
