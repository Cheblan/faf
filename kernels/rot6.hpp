#pragma once

// rot6: a 6-bit K/V cache in which every row stands alone (docs/CONFIGURATION.md, kv-cache = rot6).
//
// A head's 256 K (after norm + RoPE) or V values are rotated by a fixed orthonormal matrix, three rounds of random
// signs and a Walsh-Hadamard transform. That spreads outliers evenly and leaves values close to a normal distribution
// with one variance, so one scale a head is enough and one fixed set of 64 levels fits every row:
//   y = rotate(x),  scale = bf16(rms(y)),  code = the level nearest to y / scale,  value = bf16(level(code) * scale).
// A rotation keeps dot products: with Q rotated too, the scores are those of the unrotated K, and the attention output
// is the rotated one, turned back once per query. kernels/rot6_math.hpp has the arithmetic, for host and device alike.
//
// Nothing depends on neighbouring rows, so there is no tail, a prefill writes the bytes a token by token decode writes,
// and a dropped or partly kept verify needs no repair: later rows overwrite the page as with BF16. A query reads every
// row, its own too, from the store: commit first, then attend.
//
// Storage of one layer (rot6_bytes), rows a multiple of 4, H K/V heads of 256 values:
//   [rows][H][192]  K codes, code i of a head in bits 6 i .. 6 i + 5 (little-endian)
//   [rows][H][192]  V codes
//   [rows][H]       words: K's scale in the low 16 bits, V's in the high 16, both BF16
// 388 bytes a row and head, 37.9% of BF16's 1024 and 67.4% of kv8's 576. In a page (rows = 256) every plane starts on
// a multiple of 256 bytes. webui/internal/memusage/memusage.go and webui/frontend/src/MemoryBar.jsx repeat the sizes.

#include "kernels/types.hpp"

#include "common/hip_runtime.hpp"

#include <cstddef>
#include <cstdint>

namespace faf::kernels {

constexpr int64_t kRot6Dim = 256;      // values a head, the rotation's size
constexpr int kRot6KBits = 6;          // bits a code, per plane (the levels in rot6_math.hpp are for 6)
constexpr int kRot6VBits = 6;
constexpr int64_t kRot6KRow = kRot6Dim * kRot6KBits / 8;  // bytes of one head's codes
constexpr int64_t kRot6VRow = kRot6Dim * kRot6VBits / 8;
constexpr int64_t kRot6ScaleGroup = 4;  // rows whose scales fill 16 bytes at H = 1, the unit of a saved state

// Offsets of the planes in a store of `rows` rows (a page: 256), and its size.
constexpr int64_t rot6_v_offset(int64_t rows, int64_t H) { return rows * H * kRot6KRow; }
constexpr int64_t rot6_scale_offset(int64_t rows, int64_t H) { return rows * H * (kRot6KRow + kRot6VRow); }
constexpr int64_t rot6_row_bytes(int64_t H) { return H * (kRot6KRow + kRot6VRow + 4); }
size_t rot6_bytes(int64_t rows, int64_t H);

// One layer's store for a reader (rot6_math::Rot6Reader). Flat: block_table null, rows [0, capacity). Paged:
// capacity = 256, row r in page block_table[r >> 8], pages page_stride bytes apart.
struct Rot6View {
    const uint8_t *store = nullptr;
    int64_t capacity = 0, H = 0;
    const int32_t *block_table = nullptr;
    int64_t page_stride = 0;
};

// Rotate and encode rows. Run r holds T rows for positions pos0 ..: row t's head h has K at k_new[t new_ts + h new_hs]
// and V at v_new[...], 256 BF16 values each. All runs share one store (paged: each with its own table; flat: n_runs is
// 1). A row's bytes depend on its values alone, not on T, pos0, the run or the other rows.
// A row that can't be stored - Inf, NaN or an RMS above 2^60 - sets err ([3] words, the first one wins: err[0] = 1,
// err[1] = the position, err[2] = 2 head + (1 for V)) and is written as zeros; report_rot6_error throws. An RMS below
// 2^-50 is stored as zero and is no error.
constexpr int kMaxRot6Batch = 16;
struct Rot6CommitRun {
    const void *k_new = nullptr;
    const void *v_new = nullptr;
    const int32_t *block_table = nullptr;
    int32_t T = 0;
    int32_t pos0 = 0;
};
void rot6_commit_batch(const Rot6CommitRun *runs, int n_runs, int64_t new_ts, int64_t new_hs, uint8_t *store,
                       int64_t capacity, int64_t H, Act act, uint32_t *err, hipStream_t stream,
                       int64_t page_stride = 0);
// The same for one run.
void rot6_commit(const void *k_new, const void *v_new, int64_t new_ts, int64_t new_hs, int64_t T, int64_t pos0,
                 uint8_t *store, int64_t capacity, int64_t H, Act act, uint32_t *err, hipStream_t stream,
                 const int32_t *block_table = nullptr, int64_t page_stride = 0);
// err's 3 words already on the host.
void report_rot6_error(const uint32_t e[3], const char *what);

// Rotate T x heads vectors of 256 values, row t's head h at t ts + h hs: Q before the attention. BF16 in and out.
// out may be in itself (same strides); otherwise the two must not overlap. Values between the heads stay as they are.
void rot6_rotate(const void *in, int64_t in_ts, int64_t in_hs, void *out, int64_t out_ts, int64_t out_hs, int64_t T,
                 int64_t heads, Act act, hipStream_t stream);
// The inverse: an attention output back to the model's basis. in_act: BF16 or F32; out is BF16, rounded once. In place
// only with BF16. An attention that holds a head's 256 FP32 sums in one wave can call rot6_math::unrotate_wave instead.
void rot6_unrotate(const void *in, Act in_act, int64_t in_ts, int64_t in_hs, void *out, int64_t out_ts, int64_t out_hs,
                   int64_t T, int64_t heads, hipStream_t stream);

// Decode rows [r0, r1) into dst_k / dst_v: [r1 - r0][H * 256] BF16 each, still rotated, bit for bit what Rot6Reader
// returns. 16-byte aligned. The BF16 attention kernels read the copy as a flat cache (block_table = null, r0 = 0).
void rot6_expand(const Rot6View &kv, int64_t r0, int64_t r1, void *dst_k, void *dst_v, hipStream_t stream);

}  // namespace faf::kernels
