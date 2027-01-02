#include "kernels/attention_mqa_tiled.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/kv8_math.hpp"
#include "kernels/math_utils.hpp"
#include "kernels/wmma.hpp"

#include <cfloat>

namespace faf::kernels {

namespace {

constexpr int kSplits = 8;  // attention_mqa.hip's kDsaSplits: the split ranges are part of the result
constexpr int kHeads = 16, kDim = 256;
constexpr int kWaves = 8;   // of a workgroup, one query head each
constexpr int kTile = 16;   // keys staged at a time, two per wave
constexpr int kMaxKeys = 2048;  // of a row: 256 a split, 32 per wave, one lane each
constexpr int kSlot = 2 + kDim;  // split_ws, one head's part of a split: max, sum, then the 256 weighted values

__device__ __forceinline__ float bf16_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
// x from one lane, the same in the whole wave.
__device__ __forceinline__ float from_lane(float x, int lane) {
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), lane));
}
__device__ __forceinline__ uint64_t from_lane(uint64_t x, int lane) {
    const uint32_t lo = __builtin_amdgcn_readlane((int)(uint32_t)x, lane);
    const uint32_t hi = __builtin_amdgcn_readlane((int)(uint32_t)(x >> 32), lane);
    return (uint64_t)hi << 32 | lo;
}
// x from lane ^ M (M < 16) and from lane ^ 16: VALU moves, where __shfl_* takes a trip through the LDS crossbar.
template <int M>
__device__ __forceinline__ float row_xor(float x) {
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x160 + M, 0xf, 0xf, false));
}
__device__ __forceinline__ float xor16(float x) {
    const int i = __float_as_int(x);
    return __int_as_float(__builtin_amdgcn_permlanex16(i, i, 0x76543210u, 0xfedcba98u, true, false));
}
// x of lane 8 in lanes 16-31 (of lane 24 in lanes 0-15).
__device__ __forceinline__ float other_lane8(float x) {
    const int i = __float_as_int(x);
    return __int_as_float(__builtin_amdgcn_permlanex16(i, i, 0x88888888u, 0x88888888u, true, false));
}

// Four wave sums at once: key j's sum in lanes 8j .. 8j + 7. Each is added up by the tree of attention_mqa.hip's
// wave32_sum as its lane 0 sees it (lanes 16 apart, then 8, 4, 2, 1), so it has the same bits.
__device__ __forceinline__ float wave32_sum4(const float (&a)[4], int lane) {
    const bool hi = lane & 16, up = lane & 8;
    const float x = (hi ? a[2] : a[0]) + xor16(hi ? a[0] : a[2]);
    const float y = (hi ? a[3] : a[1]) + xor16(hi ? a[1] : a[3]);
    float s = (up ? y : x) + row_xor<8>(up ? x : y);
    s += row_xor<4>(s);
    s += row_xor<2>(s);
    s += row_xor<1>(s);
    return s;
}

typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
// The V at base + offset. Said to lie in global memory: for a pointer made of an integer the compiler can't tell, and
// a flat load would hold up the LDS reads.
template <typename V>
__device__ __forceinline__ V read(uint64_t base, uint32_t offset) {
    return *reinterpret_cast<const __attribute__((address_space(1))) V *>(base + offset);
}

// The cache of one layer in either format. A key takes three steps, so that several can be under way: locate() finds
// the kReads places a key is read from, load() issues the lane's reads of 8 K and 8 V values, unpack() makes BF16 of
// them. row = -1: no key; it is read from idle (512 readable bytes) and dropped later, because a branch around the
// loads makes the compiler wait for the first key's before it issues the second's.
struct Bf16Rows {
    const uint16_t *k, *v;
    const int32_t *table;
    int64_t stride;  // of a page, in elements
    static constexpr int kReads = 2;
    struct Raw {
        u32x4 k, v;
    };
    __device__ __forceinline__ void locate(int row, int page, int64_t, const uint16_t *idle,
                                           uint64_t (&at)[kReads]) const {
        const int64_t o = table ? (int64_t)page * stride + (row & 255) * kDim : (int64_t)row * kDim;
        at[0] = reinterpret_cast<uint64_t>(row < 0 ? idle : k + o);
        at[1] = reinterpret_cast<uint64_t>(row < 0 ? idle : v + o);
    }
    __device__ __forceinline__ static void load(Raw &r, const uint64_t (&at)[kReads], int, bool, int lane) {
        r.k = read<u32x4>(at[0], lane * 16);
        r.v = read<u32x4>(at[1], lane * 16);
    }
    __device__ __forceinline__ static void unpack(const Raw &r, bool, u32x4 &k4, u32x4 &v4) { k4 = r.k, v4 = r.v; }
};

struct Bf16zRows {
    const uint8_t *k_base, *v_base;
    const int32_t *table;
    int64_t page_stride;
    Bf16zOverflow ovf;
    static constexpr int kReads = 2;
    struct Raw {
        u32x2 ksm, vsm;
        uint32_t knb, vnb;
        uint32_t ke_base, ve_base;
        uint64_t kre, vre;
        u32x4 k_ovf, v_ovf;
        uint8_t k_is_ovf, v_is_ovf;
    };
    __device__ __forceinline__ void locate(int row, int page, int64_t, const uint16_t *, uint64_t (&at)[kReads]) const {
        if (row < 0) {
            at[0] = at[1] = 0;
            return;
        }
        const int64_t pid = table ? static_cast<int64_t>(page) : static_cast<int64_t>(row >> 8);
        const int64_t off = pid * page_stride;
        at[0] = reinterpret_cast<uint64_t>(k_base + off);
        at[1] = reinterpret_cast<uint64_t>(v_base + off);
    }
    __device__ __forceinline__ void load_one(uint64_t page_u, int key, int lane, u32x2 &sm, uint32_t &nb,
                                             uint32_t &e_base, uint64_t &re, u32x4 &ovf_v, uint8_t &is_ovf) const {
        const uint8_t *page = reinterpret_cast<const uint8_t *>(page_u);
        const uint32_t r = static_cast<uint32_t>(key & 255);
        const uint32_t elem = r * static_cast<uint32_t>(kDim) + static_cast<uint32_t>(lane * 8);
        // Issue hdr, sm, and nb unconditionally back-to-back to avoid a serial vmcnt stall on hdr per tile.
        const u32x4 hdr = read<u32x4>(page_u, 0);
        sm = read<u32x2>(page_u + bf16z_sm_offset(), elem);
        nb = read<uint32_t>(page_u + bf16z_p0_offset(kDim), elem >> 1);
        const int32_t raw_slot = static_cast<int32_t>(hdr.z);
        if (__builtin_expect(raw_slot >= 0, 0)) {
            is_ovf = 1u;
            const uint64_t sptr = reinterpret_cast<uint64_t>(
                ovf.slab + static_cast<size_t>(raw_slot) * static_cast<size_t>(kBf16zPageRows * kDim) + elem);
            ovf_v = read<u32x4>(sptr, 0);
            return;
        }
        is_ovf = 0u;
        e_base = hdr.x;
        re = 0ull;
        if (__builtin_expect(Bf16zReader::swar_has_esc(nb) != 0u, 0)) {
            const uint64_t rre = read<uint64_t>(page_u + bf16z_row_esc_offset(kDim), r * 8u);
            re = rre;
            // For ultra-rare >=4-escape rows, handle via page pointer directly using patch_k_row.
            if (__builtin_expect((rre & 1ull) != 0ull, 0)) {
                uint4 v[1] = {Bf16zReader::decode8(make_uint2(sm.x, sm.y), nb, e_base)};
                Bf16zReader rd(Bf16zView{k_base, v_base, table, page_stride, kDim, ovf});
                rd.template patch_k_row<1>(page, r, static_cast<uint32_t>(lane * 8), v);
                ovf_v = {v[0].x, v[0].y, v[0].z, v[0].w};
                is_ovf = 1u;
            }
        }
    }
    __device__ __forceinline__ void load(Raw &r, const uint64_t (&at)[kReads], int key, bool, int lane) const {
        if (key < 0) return;
        load_one(at[0], key, lane, r.ksm, r.knb, r.ke_base, r.kre, r.k_ovf, r.k_is_ovf);
        load_one(at[1], key, lane, r.vsm, r.vnb, r.ve_base, r.vre, r.v_ovf, r.v_is_ovf);
    }
    __device__ __forceinline__ static u32x4 unpack_one(u32x2 sm, uint32_t nb, uint32_t e_base, uint64_t re,
                                                       u32x4 ovf_v, uint8_t is_ovf, int lane) {
        if (is_ovf) return ovf_v;
        uint4 v = Bf16zReader::decode8(make_uint2(sm.x, sm.y), nb, e_base);
        if (__builtin_expect(re != 0ull, 0)) {
            const uint32_t col = static_cast<uint32_t>(lane * 8);
            const uint32_t cnt = static_cast<uint32_t>((re >> 1) & 3ull);
            uint64_t bits = re >> 3;
            #pragma unroll
            for (uint32_t k = 0u; k < 3u; ++k) {
                if (k < cnt) {
                    const uint32_t e_col = static_cast<uint32_t>(bits & 0x3FFull);
                    const uint32_t raw_exp = static_cast<uint32_t>((bits >> 10) & 0xFFull);
                    const uint32_t off = e_col - col;
                    Bf16zReader::patch_vec_masked(v, off, raw_exp, off < 8u);
                }
                bits >>= 18;
            }
        }
        return {v.x, v.y, v.z, v.w};
    }
    __device__ __forceinline__ static void unpack(const Raw &r, bool, u32x4 &k4, u32x4 &v4, int lane) {
        k4 = unpack_one(r.ksm, r.knb, r.ke_base, r.kre, r.k_ovf, r.k_is_ovf, lane);
        v4 = unpack_one(r.vsm, r.vnb, r.ve_base, r.vre, r.v_ovf, r.v_is_ovf, lane);
    }
};

struct Kv8Rows {
    Kv8View kv;
    const int32_t *table;
    static constexpr int kReads = 5;
    struct Raw {
        u32x4 a, b;  // K's 8 params; of an exact row K and V themselves
        u32x2 kc, vc;
        uint32_t vp;
    };
    __device__ __forceinline__ void locate(int row, int page, int64_t g0, const uint16_t *idle,
                                           uint64_t (&at)[kReads]) const {
        const kv8_math::Kv8Reader<uint16_t> rd(kv);
        const auto u = [](const void *x) { return reinterpret_cast<uint64_t>(x); };
        at[0] = at[1] = at[2] = at[3] = at[4] = u(idle);
        if (row >= g0) {
            at[0] = u(rd.exact_row(rd.tk, rd.nk, row));
            at[1] = u(rd.exact_row(rd.tv, rd.nv, row));
        } else if (row >= 0) {
            const uint8_t *base = table ? kv.store + (int64_t)page * kv.page_stride : kv.store;
            const uint32_t in = table ? (uint32_t)row & 255u : (uint32_t)row;
            const auto kr = rd.krow_in(base, in), vr = rd.vrow_in(base, in);
            at[0] = u(kr.p), at[1] = u(kr.p + 4), at[2] = u(kr.c), at[3] = u(vr.c), at[4] = u(vr.p);
        }
    }
    __device__ __forceinline__ static void load(Raw &r, const uint64_t (&at)[kReads], int, bool codes, int lane) {
        const uint32_t o = (uint32_t)lane << (codes ? 5 : 4);
        r.a = read<u32x4>(at[0], o);
        r.b = read<u32x4>(at[1], o);
        r.kc = read<u32x2>(at[2], lane * 8);
        r.vc = read<u32x2>(at[3], lane * 8);
        r.vp = read<uint32_t>(at[4], lane * 8 / (int)kKv8Block * 4);
    }
    __device__ __forceinline__ static u32x4 bf16x8(u32x2 c, const uint32_t (&p)[8]) {
        float f[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            f[i] = kv8_math::value((c.x >> (8 * i)) & 0xffu, p[i]);
            f[4 + i] = kv8_math::value((c.y >> (8 * i)) & 0xffu, p[4 + i]);
        }
        const uint4 w = kv8_math::pack<uint16_t>(f);
        return {w.x, w.y, w.z, w.w};
    }
    __device__ __forceinline__ static void unpack(const Raw &r, bool codes, u32x4 &k4, u32x4 &v4) {
        if (!codes) {
            k4 = r.a, v4 = r.b;
            return;
        }
        k4 = bf16x8(r.kc, {r.a.x, r.a.y, r.a.z, r.a.w, r.b.x, r.b.y, r.b.z, r.b.w});
        v4 = bf16x8(r.vc, {r.vp, r.vp, r.vp, r.vp, r.vp, r.vp, r.vp, r.vp});
    }
};

template <typename Rows>
__launch_bounds__(kWaves * 32) __global__
void dsa_mqa_tiled_kernel(const uint16_t *__restrict__ q, Rows rows, const int32_t *__restrict__ topk_idx,
                          float *__restrict__ split_ws, int64_t pos0, int64_t topk, float scale) {
    // 32 KB, so that a WGP holds four of these groups; that is why the key masks borrow the second buffer below.
    __shared__ u32x4 s_k[2][kTile][32], s_v[2][kTile][32];

    const int lane = threadIdx.x & 31, wave = faf_uniform_i32(threadIdx.x >> 5);
    const bool hi = lane & 16, up = lane & 8;
    const int h = blockIdx.x * kWaves + wave, t = blockIdx.y, sp = blockIdx.z;
    const int64_t p = pos0 + t, g0 = kv8_math::exact_from(p);
    const bool sparse = topk_idx != nullptr && p + 1 > topk;
    const int n_keys = sparse ? (int)topk : (int)(p + 1);
    const int j0 = n_keys * sp / kSplits, n = n_keys * (sp + 1) / kSplits - j0;

    float qv[8];
    const uint16_t *q_row = q + ((int64_t)t * kHeads + h) * kDim;
    const u32x4 q4 = reinterpret_cast<const u32x4 *>(q_row)[lane];
#pragma unroll
    for (int i = 0; i < 4; ++i) qv[2 * i] = bf16_lo(q4[i]), qv[2 * i + 1] = bf16_hi(q4[i]);

    // The wave's keys, one per lane: lane i has key wave + 8 i of the split - tile i / 2, slot wave + 8 (i % 2) - so
    // all their indices and pages are looked up in two rounds of loads instead of a chain for each key.
    int row = -1, page = 0;
    const int j = wave + 8 * lane;
    if (j < n) {
        const int s = sparse ? topk_idx[t * topk + j0 + j] : j0 + j;
        if (s >= 0 && s <= p) row = s;
    }
    if (rows.table != nullptr && row >= 0) page = rows.table[row >> 8];
    // Bit i: the wave's lane i has a key. In LDS up to the next barrier; tile 1 is written after the one that follows.
    const uint32_t has = __builtin_amdgcn_ballot_w32(row >= 0);
    if (lane == 0) s_v[1][0][wave].x = has;

    uint64_t key_at[Rows::kReads];
    rows.locate(row, page, g0, q_row, key_at);

    typename Rows::Raw raw[2];
    const auto load = [&](int tile) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            uint64_t at[Rows::kReads];
#pragma unroll
            for (int r = 0; r < Rows::kReads; ++r) at[r] = from_lane(key_at[r], 2 * tile + i);
            const int key = __builtin_amdgcn_readlane(row, 2 * tile + i);
            if constexpr (std::is_same_v<Rows, Bf16zRows>)
                rows.load(raw[i], at, key, key >= 0 && key < g0, lane);
            else
                Rows::load(raw[i], at, key, key >= 0 && key < g0, lane);
        }
    };
    const int tiles = (n + kTile - 1) / kTile;  // at least one: 32 keys or more are 4 or more a split
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m = -FLT_MAX, l = 0.0f;
    load(0);
    lds_barrier();
    // The masks of the waves that load the keys this lane works for below: wave lane / 8 the ones in fours 0 and 2 of a
    // tile, wave 4 + lane / 8 those in fours 1 and 3.
    const uint32_t mine[2] = {s_v[1][0][lane >> 3].x, s_v[1][0][4 + (lane >> 3)].x};
    for (int tile = 0; tile < tiles; ++tile) {
        const int b = tile & 1;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int key = __builtin_amdgcn_readlane(row, 2 * tile + i);
            // A slot without a key leaves the sums alone: weight 0 (see below) times -0.
            u32x4 k4 = {0, 0, 0, 0}, v4 = {0x80008000u, 0x80008000u, 0x80008000u, 0x80008000u};
            if (key >= 0) {
                if constexpr (std::is_same_v<Rows, Bf16zRows>)
                    Bf16zRows::unpack(raw[i], key < g0, k4, v4, lane);
                else
                    Rows::unpack(raw[i], key < g0, k4, v4);
            }
            s_k[b][wave + 8 * i][lane] = k4;
            s_v[b][wave + 8 * i][lane] = v4;
        }
        if (tile + 1 < tiles) load(tile + 1);
        lds_barrier();  // LDS only: a full barrier would wait for the loads just issued

        const int left = n - tile * kTile, fours = left >= kTile ? kTile / 4 : (left + 3) / 4;
#pragma unroll 1
        for (int f = 0; f < fours; ++f) {
            float dots[4], v[4][8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const u32x4 k4 = s_k[b][4 * f + i][lane], v4 = s_v[b][4 * f + i][lane];
                float d = 0.0f;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    d = fmaf(qv[2 * c], bf16_lo(k4[c]), d);
                    d = fmaf(qv[2 * c + 1], bf16_hi(k4[c]), d);
                    v[i][2 * c] = bf16_lo(v4[c]), v[i][2 * c + 1] = bf16_hi(v4[c]);
                }
                dots[i] = d;
            }
            // From here lanes 8 i .. 8 i + 7 work for key i.
            float dot = wave32_sum4(dots, lane) * scale;
            if ((mine[f % 2] >> (2 * tile + f / 2) & 1) == 0) dot = -INFINITY;  // no key
            // m_i: the running maximum before the lane's key (the largest of m and the dots of the keys before it).
            const float c = fmaxf(m, dot), c_xor8 = row_xor<8>(c), first2 = other_lane8(fmaxf(c, c_xor8));
            float m_i = hi ? first2 : m;
            if (up) m_i = fmaxf(m_i, c_xor8);
            const float m_new = fmaxf(m_i, dot);
            const float fade = expf(m_i - m_new), pv = expf(dot - m_new);
            const float alpha = (m_i == -FLT_MAX) ? 0.0f : fade;
            m = from_lane(m_new, 24);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float al = from_lane(alpha, 8 * i), w = from_lane(pv, 8 * i);
                l = fmaf(l, al, w);
#pragma unroll
                for (int c = 0; c < 8; ++c) acc[c] = fmaf(acc[c], al, w * v[i][c]);
            }
        }
    }

    float *o = split_ws + (((int64_t)t * kHeads + h) * kSplits + sp) * kSlot;
    if (lane == 0) {
        o[0] = m;
        o[1] = l;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) o[2 + lane * 8 + i] = acc[i];
}

// dsa_mqa_merge_kernel with the eight splits read at once instead of one after another.
__launch_bounds__(32) __global__
void dsa_mqa_tiled_merge_kernel(const float *__restrict__ split_ws, uint16_t *__restrict__ out) {
    const int lane = threadIdx.x & 31, h = blockIdx.x, t = blockIdx.y;
    const float *w = split_ws + ((int64_t)t * kHeads + h) * kSplits * kSlot;
    float m[kSplits], l[kSplits], v[kSplits][8];
#pragma unroll
    for (int sp = 0; sp < kSplits; ++sp) {
        m[sp] = w[sp * kSlot];
        l[sp] = w[sp * kSlot + 1];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[sp][i] = w[sp * kSlot + 2 + lane * 8 + i];
    }
    float m_max = -FLT_MAX;
#pragma unroll
    for (int sp = 0; sp < kSplits; ++sp)
        if (l[sp] > 0.0f) m_max = fmaxf(m_max, m[sp]);
    float l_sum = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int sp = 0; sp < kSplits; ++sp) {
        if (l[sp] <= 0.0f) continue;
        const float e = expf(m[sp] - m_max);
        l_sum = fmaf(e, l[sp], l_sum);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(e, v[sp][i], acc[i]);
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    uint16_t *o = out + ((int64_t)t * kHeads + h) * kDim + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) store(o, i, acc[i] * inv_l);
}

bool covered(int64_t T, int64_t pos0, int64_t Hq, int64_t D, const int32_t *topk_idx, int64_t topk, Act act,
             const float *split_ws) {
    return act == Act::BF16 && Hq == kHeads && D == kDim && T >= 1 && T <= 16 && pos0 + 1 >= 32 &&
           (topk_idx != nullptr ? topk : pos0 + T) <= kMaxKeys && split_ws != nullptr;
}

template <typename Rows>
void launch(const void *q, const Rows &rows, const int32_t *topk_idx, void *out, int64_t T, int64_t pos0, int64_t topk,
            float scale, hipStream_t stream, float *split_ws) {
    hipLaunchKernelGGL(dsa_mqa_tiled_kernel<Rows>, dim3(kHeads / kWaves, static_cast<unsigned>(T), kSplits),
                       dim3(kWaves * 32), 0, stream, static_cast<const uint16_t *>(q), rows, topk_idx, split_ws, pos0,
                       topk, scale);
    hipLaunchKernelGGL(dsa_mqa_tiled_merge_kernel, dim3(kHeads, static_cast<unsigned>(T)), dim3(32), 0, stream,
                       split_ws, static_cast<uint16_t *>(out));
    FAF_HIP_CHECK(hipGetLastError(), "dsa_mqa_tiled launch");
}

}  // namespace

bool dsa_mqa_attention_tiled(const void *q, const void *k_cache, const void *v_cache, const int32_t *topk_idx,
                             void *out, int64_t T, int64_t pos0, int64_t Hq, int64_t D, int64_t topk, float scale,
                             Act act, hipStream_t stream, float *split_ws, const int32_t *block_table,
                             int64_t page_stride_bytes) {
    if (!covered(T, pos0, Hq, D, topk_idx, topk, act, split_ws)) return false;
    if (block_table != nullptr)
        FAF_CHECK(page_stride_bytes > 0 && page_stride_bytes % 2 == 0,
                  "dsa_mqa_attention_tiled: invalid page_stride_bytes=", page_stride_bytes);
    launch(q,
           Bf16Rows{static_cast<const uint16_t *>(k_cache), static_cast<const uint16_t *>(v_cache), block_table,
                    page_stride_bytes / 2},
           topk_idx, out, T, pos0, topk, scale, stream, split_ws);
    return true;
}

bool dsa_mqa_attention_kv8_tiled(const void *q, const Kv8View &kv, const int32_t *topk_idx, void *out, int64_t T,
                                 int64_t pos0, int64_t Hq, int64_t D, int64_t topk, float scale, Act act,
                                 hipStream_t stream, float *split_ws) {
    if (!covered(T, pos0, Hq, D, topk_idx, topk, act, split_ws)) return false;
    FAF_CHECK(kv.W == D, "dsa_mqa_attention_kv8_tiled: expected kv.W=", D, ", got ", kv.W);
    launch(q, Kv8Rows{kv, kv.block_table}, topk_idx, out, T, pos0, topk, scale, stream, split_ws);
    return true;
}

bool dsa_mqa_attention_bf16z_tiled(const void *q, const Bf16zView &kv, const int32_t *topk_idx, void *out, int64_t T,
                                   int64_t pos0, int64_t Hq, int64_t D, int64_t topk, float scale, Act act,
                                   hipStream_t stream, float *split_ws) {
    if (!covered(T, pos0, Hq, D, topk_idx, topk, act, split_ws)) return false;
    FAF_CHECK(kv.W == D && kv.page_stride >= static_cast<int64_t>(bf16z_plane_bytes(D)),
              "dsa_mqa_attention_bf16z_tiled: bad bf16z geometry W=", kv.W, " page_stride=", kv.page_stride);
    launch(q, Bf16zRows{kv.k_base, kv.v_base, kv.block_table, kv.page_stride, kv.ovf},
           topk_idx, out, T, pos0, topk, scale, stream, split_ws);
    return true;
}

}  // namespace faf::kernels
