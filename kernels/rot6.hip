#include "kernels/rot6.hpp"

#include "common/hip_check.hpp"
#include "kernels/rot6_math.hpp"

#include <cstdint>

namespace faf::kernels {

namespace {

struct Rot6CommitArg {
    Rot6CommitRun r[kMaxRot6Batch];
};

// One wave per (row, head, K or V), run after run. The only encoder, so a row's bytes can't depend on the path.
__launch_bounds__(32) __global__
void rot6_commit_kernel(Rot6CommitArg a, int64_t new_ts, int64_t new_hs, uint8_t *store, int64_t capacity, int64_t H,
                        int64_t page_stride, uint32_t *err) {
    int64_t b = blockIdx.x;
    int n = 0;
    while (b >= a.r[n].T * 2 * H) b -= a.r[n].T * 2 * H, ++n;
    const Rot6CommitRun &run = a.r[n];
    const int64_t t = b / (2 * H), p = run.pos0 + t;
    const int h = (int)(b % (2 * H)) >> 1, is_v = (int)b & 1, lane = threadIdx.x;
    const uint16_t *x = static_cast<const uint16_t *>(is_v ? run.v_new : run.k_new) + t * new_ts + h * new_hs;
    uint8_t *ps = run.block_table ? store + (int64_t)run.block_table[p >> 8] * page_stride : store;
    const int64_t at = (run.block_table ? (p & 255) : p) * H + h;

    float y[8];
    rot6_math::load_wave(x, lane, y);
    rot6_math::rotate_wave(y, lane);
    uint16_t s_bits;
    {
#pragma clang fp contract(off)
        float s = ((y[0] * y[0] + y[1] * y[1]) + (y[2] * y[2] + y[3] * y[3])) +
                  ((y[4] * y[4] + y[5] * y[5]) + (y[6] * y[6] + y[7] * y[7]));
#pragma unroll
        for (int d = 1; d < 32; d *= 2) s = s + __shfl_xor(s, d);
        bool ok = true;
        s_bits = rot6_math::scale_bits(s * 0x1p-8f, ok);
        if (!ok && lane == 0 && atomicCAS(err, 0u, 1u) == 0u) err[1] = (uint32_t)p, err[2] = (uint32_t)(2 * h + is_v);
    }
    const float scale = rot6_math::bf16_to_f32(s_bits);
    if (lane == 0) reinterpret_cast<uint16_t *>(ps + rot6_scale_offset(capacity, H))[2 * at + is_v] = s_bits;
    // A lane's 4 codes of a half are 3 bytes. Lanes 4 i .. 4 i + 2 write the 3 words of 4 lanes, each with the bits
    // the next lane has for it.
    uint8_t *codes = ps + (is_v ? rot6_v_offset(capacity, H) + at * kRot6VRow : at * kRot6KRow);
    const int m = lane & 3;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        uint32_t w = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) w |= rot6_math::encode(y[4 * half + j], scale) << (6 * j);
        const uint32_t next = __shfl(w, lane + 1);
        if (m < 3)
            *reinterpret_cast<uint32_t *>(codes + 96 * half + 12 * (lane >> 2) + 4 * m) =
                (w >> (8 * m)) | (next << (24 - 8 * m));
    }
}

// One wave per vector.
template <typename In, bool Inverse>
__launch_bounds__(32) __global__
void rot6_turn_kernel(const In *in, int64_t in_ts, int64_t in_hs, uint16_t *out, int64_t out_ts, int64_t out_hs,
                      int64_t heads) {
    const int64_t t = blockIdx.x / heads, h = blockIdx.x % heads;
    const int lane = threadIdx.x;
    float v[8];
    rot6_math::load_wave(in + t * in_ts + h * in_hs, lane, v);
    if constexpr (Inverse) rot6_math::unrotate_wave(v, lane);
    else rot6_math::rotate_wave(v, lane);
    rot6_math::store_wave(out + t * out_ts + h * out_hs, lane, v);
}

// One wave per (row, head), 8 values of K and of V a lane.
__launch_bounds__(256) __global__
void rot6_expand_kernel(Rot6View kv, int64_t r0, int64_t n, uint16_t *dst_k, uint16_t *dst_v) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x, W = kv.H * kRot6Dim;
    if (i * 8 >= n * W) return;
    const int64_t row = i * 8 / W, col = i * 8 - row * W;
    const rot6_math::Rot6Reader rd(kv);
    *reinterpret_cast<uint4 *>(dst_k + 8 * i) = rd.k(r0 + row, col);
    *reinterpret_cast<uint4 *>(dst_v + 8 * i) = rd.v(r0 + row, col);
}

bool aligned(const void *p, size_t a) { return reinterpret_cast<uintptr_t>(p) % a == 0; }

void check_store(const char *fn, const void *store, int64_t capacity, int64_t H, bool paged, int64_t page_stride) {
    (void)rot6_bytes(capacity, H);  // its checks
    FAF_CHECK(store && aligned(store, 16), fn, ": store ", store, ", expected a 16-byte aligned address");
    FAF_CHECK(!paged || (capacity == 256 && page_stride > 0 && page_stride % 16 == 0), fn, ": paged mode needs pages "
                "of 256 rows, got ", capacity, ", and a stride in units of 16 bytes, got ", page_stride);
    // Rot6Reader's offsets inside a store are 32-bit.
    FAF_CHECK(paged || rot6_bytes(capacity, H) < (1ull << 32), fn, ": a flat store of ", capacity,
                " rows is not below 4 GiB");
}

// T x heads vectors of 256 values.
void check_heads(const char *fn, const char *what, const void *p, size_t align, int64_t ts, int64_t hs, int64_t T,
                 int64_t heads) {
    FAF_CHECK(p && aligned(p, align), fn, ": ", what, " at ", p, ", expected a multiple of ", align);
    FAF_CHECK(T >= 1 && heads >= 1 && hs >= kRot6Dim && ts >= (heads - 1) * hs + kRot6Dim && ts % 4 == 0 && hs % 4 == 0,
                fn, ": ", what, ": T = ", T, ", heads = ", heads, ", row stride ", ts, ", head stride ", hs,
                "; expected strides in units of 4 that hold 256 values a head");
}

size_t heads_bytes(int64_t ts, int64_t hs, int64_t T, int64_t heads, size_t elem) {
    return (size_t)((T - 1) * ts + (heads - 1) * hs + kRot6Dim) * elem;
}

template <bool Inverse>
void turn(const char *fn, const void *in, Act in_act, int64_t in_ts, int64_t in_hs, void *out, int64_t out_ts,
          int64_t out_hs, int64_t T, int64_t heads, hipStream_t stream) {
    const size_t e = act_elem_size(fn, in_act);
    check_heads(fn, "in", in, in_act == Act::F32 ? 16 : 8, in_ts, in_hs, T, heads);
    check_heads(fn, "out", out, 8, out_ts, out_hs, T, heads);
    FAF_CHECK((in == out && in_act == Act::BF16 && in_ts == out_ts && in_hs == out_hs) ||
                    !buffers_overlap(in, heads_bytes(in_ts, in_hs, T, heads, e), out,
                                     heads_bytes(out_ts, out_hs, T, heads, 2)),
                fn, ": in and out overlap without being the same BF16 rows");
    const dim3 grid((unsigned)(T * heads));
    if (in_act == Act::F32) {
        if constexpr (Inverse)
            hipLaunchKernelGGL(HIP_KERNEL_NAME(rot6_turn_kernel<float, true>), grid, dim3(32), 0, stream,
                               static_cast<const float *>(in), in_ts, in_hs, static_cast<uint16_t *>(out), out_ts,
                               out_hs, heads);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(rot6_turn_kernel<uint16_t, Inverse>), grid, dim3(32), 0, stream,
                           static_cast<const uint16_t *>(in), in_ts, in_hs, static_cast<uint16_t *>(out), out_ts,
                           out_hs, heads);
    }
    FAF_HIP_CHECK(hipGetLastError(), fn, ": launch (T = ", T, ", heads = ", heads, ")");
}

}  // namespace

size_t rot6_bytes(int64_t rows, int64_t H) {
    FAF_CHECK(H >= 1 && H <= 64, "rot6_bytes: H = ", H, ", expected 1..64 K/V heads of 256 values");
    FAF_CHECK(rows >= kRot6ScaleGroup && rows % kRot6ScaleGroup == 0, "rot6_bytes: ", rows,
                " rows, expected a positive multiple of ", kRot6ScaleGroup);
    return (size_t)(rows * rot6_row_bytes(H));
}

void rot6_commit_batch(const Rot6CommitRun *runs, int n_runs, int64_t new_ts, int64_t new_hs, uint8_t *store,
                       int64_t capacity, int64_t H, Act act, uint32_t *err, hipStream_t stream, int64_t page_stride) {
    const char *fn = "rot6_commit";
    FAF_CHECK(act == Act::BF16, fn, ": rot6 needs BF16 activations, got ", act_name(act));
    FAF_CHECK(runs && n_runs >= 1 && n_runs <= kMaxRot6Batch && err, fn, ": ", n_runs, " runs, err ",
                (const void *)err);
    const bool paged = runs[0].block_table != nullptr;
    FAF_CHECK(paged || n_runs == 1, fn, ": a flat store takes one run, got ", n_runs);
    check_store(fn, store, capacity, H, paged, page_stride);
    Rot6CommitArg arg{};
    int64_t rows = 0;
    for (int i = 0; i < n_runs; ++i) {
        const Rot6CommitRun &r = runs[i];
        check_heads(fn, "K", r.k_new, 8, new_ts, new_hs, r.T, H);
        check_heads(fn, "V", r.v_new, 8, new_ts, new_hs, r.T, H);
        FAF_CHECK((r.block_table != nullptr) == paged && r.pos0 >= 0 && (paged || r.pos0 + (int64_t)r.T <= capacity),
                    fn, ": run ", i, ", rows [", r.pos0, ", ", r.pos0 + (int64_t)r.T, ") of ", capacity);
        arg.r[i] = r;
        rows += r.T;
    }
    hipLaunchKernelGGL(rot6_commit_kernel, dim3((unsigned)(rows * 2 * H)), dim3(32), 0, stream, arg, new_ts, new_hs,
                       store, capacity, H, page_stride, err);
    FAF_HIP_CHECK(hipGetLastError(), fn, ": launch (", n_runs, " runs, ", rows, " rows, H = ", H, ")");
}

void rot6_commit(const void *k_new, const void *v_new, int64_t new_ts, int64_t new_hs, int64_t T, int64_t pos0,
                 uint8_t *store, int64_t capacity, int64_t H, Act act, uint32_t *err, hipStream_t stream,
                 const int32_t *block_table, int64_t page_stride) {
    FAF_CHECK(T >= 1 && pos0 >= 0 && pos0 + T <= INT32_MAX, "rot6_commit: rows [", pos0, ", ", pos0 + T, ")");
    const Rot6CommitRun run{k_new, v_new, block_table, (int32_t)T, (int32_t)pos0};
    rot6_commit_batch(&run, 1, new_ts, new_hs, store, capacity, H, act, err, stream, page_stride);
}

void report_rot6_error(const uint32_t e[3], const char *what) {
    FAF_CHECK(e[0] == 0, what, ": rot6 K/V: ", e[2] & 1 ? "V" : "K", " of head ", e[2] / 2, " at position ", e[1],
                " is Inf, NaN or beyond the format's range (RMS 2^60); the row was stored as zeros");
}

void rot6_rotate(const void *in, int64_t in_ts, int64_t in_hs, void *out, int64_t out_ts, int64_t out_hs, int64_t T,
                 int64_t heads, Act act, hipStream_t stream) {
    FAF_CHECK(act == Act::BF16, "rot6_rotate: rot6 needs BF16 activations, got ", act_name(act));
    turn<false>("rot6_rotate", in, act, in_ts, in_hs, out, out_ts, out_hs, T, heads, stream);
}

void rot6_unrotate(const void *in, Act in_act, int64_t in_ts, int64_t in_hs, void *out, int64_t out_ts, int64_t out_hs,
                   int64_t T, int64_t heads, hipStream_t stream) {
    turn<true>("rot6_unrotate", in, in_act, in_ts, in_hs, out, out_ts, out_hs, T, heads, stream);
}

void rot6_expand(const Rot6View &kv, int64_t r0, int64_t r1, void *dst_k, void *dst_v, hipStream_t stream) {
    const char *fn = "rot6_expand";
    check_store(fn, kv.store, kv.capacity, kv.H, kv.block_table != nullptr, kv.page_stride);
    FAF_CHECK(dst_k && dst_v && aligned(dst_k, 16) && aligned(dst_v, 16), fn, ": dst_k = ", dst_k, ", dst_v = ", dst_v,
                ", expected 16-byte aligned addresses");
    FAF_CHECK(r0 >= 0 && r0 <= r1 && (kv.block_table || r1 <= kv.capacity), fn, ": rows [", r0, ", ", r1, ") of ",
                kv.capacity);
    const int64_t n = r1 - r0;
    if (n == 0) return;
    hipLaunchKernelGGL(rot6_expand_kernel, dim3((unsigned)((n * kv.H + 7) / 8)), dim3(256), 0, stream, kv, r0, n,
                       static_cast<uint16_t *>(dst_k), static_cast<uint16_t *>(dst_v));
    FAF_HIP_CHECK(hipGetLastError(), fn, ": launch (rows [", r0, ", ", r1, "), H = ", kv.H, ")");
}

}  // namespace faf::kernels
