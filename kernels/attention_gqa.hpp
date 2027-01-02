#pragma once

// Full (softmax) attention for the Qwen3.5 / qwen4_exp full-attention layers
// (the model's full-attention mixer), decode-oriented.
//
// Per layer and step, with the merged q|k|v projection output qkv [T, ...]
// (formats/merge_plan; q heads are [query D | gate D]):
//   1. qk_norm_rope on q (in place) and on k (written into the K cache at
//      rows pos0..pos0+T-1); v copied into the V cache (a strided copy).
//   2. attention: softmax(q K^T * scale) V over keys 0..pos0+t for token t
//      (causal), GQA (query head h reads KV head h / (Hq/Hk)), times
//      sigmoid(gate) -> out [T, Hq*D], the o_proj input.
//
// Precision (engine semantics, as for the norms): inputs in the activation
// dtype, all attention math in FP32 (scores, online softmax, P*V), one
// rounding at the output. That is more precise than transformers' eager BF16
// run, which rounds scores, probabilities and P*V to BF16; FP32 activations
// match an FP32 reference tightly.
//
// KV cache: [capacity, Hk, D] per layer for K and V, activation dtype.

#include "kernels/bf16z.hpp"
#include "kernels/kv8.hpp"   // Kv8View
#include "kernels/types.hpp"
#include "kernels/rope.hpp"  // MropePos (interleaved mRoPE triples)

#include "common/hip_runtime.hpp"

#include <cstdint>

namespace faf::kernels {

// Several qk_norm_rope jobs (and verbatim head copies) in one launch, for T tokens at positions pos0 + t: an
// attention layer's q (in place), k (into the K cache), v (copied into the V cache), the indexer queries and a verify's
// raw indexer-key save.
// Each job is (in, in_ts, in_hs) -> (out, out_ts, out_hs) over heads heads of D, normed with w then roped on
// rot_dim dims exactly as qk_norm_rope; w = nullptr copies the heads unchanged. Outputs may not overlap any
// input except a job's own exactly in place, nor each other. pos3: interleaved-mRoPE section positions for
// rows [pos0, pos0 + T), null = scalar pos0 + t (the text path's default).
struct NormRopeJob {
    const void *in = nullptr;
    int64_t in_ts = 0, in_hs = 0;
    void *out = nullptr;
    int64_t out_ts = 0, out_hs = 0, heads = 0, D = 0;
    const float *w = nullptr;
    const int32_t *out_block_table = nullptr;
    int64_t out_page_stride = 0;
    int64_t out_pos0 = 0;
};
constexpr int kMaxNormRopeJobs = 5;
void qk_norm_rope_jobs(const NormRopeJob *jobs, int n, int64_t T, float eps, int64_t rot_dim, int64_t pos0,
                       const float *inv_freq, Act act, hipStream_t stream, float cos_sin_scale = 1.0f,
                       const MropePos &pos3 = {});
// Batched qk_norm_rope across up to kMaxAttnBatch scalar-position BF16 runs (Q in-place, K/V -> k_out/v_out,
// optional idx_q in-place for QSA layers, optional raw idx_k copy for verify).
constexpr int kMaxAttnBatch = 16;
constexpr int kMaxAttnBatchRows = 64;
struct NormRopeBatchRun {
    void *proj = nullptr;
    void *k_out = nullptr;
    void *v_out = nullptr;
    void *verify_idx_k = nullptr;
    int32_t T = 0;
    int32_t pos0 = 0;
    int32_t rope0 = 0;
    int32_t kv_ts = 0;
    uint8_t qsa_layer = 0;
};
struct NormRopeBatchShape {
    int64_t astride = 0, hq = 0, hkv = 0, hd = 0, idx_col = 0, idx_h = 0, idx_d = 0, rot_dim = 0;
    float eps = 1e-6f, cos_sin_scale = 1.0f;
    const float *q_norm = nullptr, *k_norm = nullptr, *idx_q_norm = nullptr, *inv_freq = nullptr;
};
void qk_norm_rope_batch(const NormRopeBatchRun *runs, int n_runs, const NormRopeBatchShape &s, Act act,
                        hipStream_t stream);
// The same into a paged BF16 K/V cache: every run's k_out / v_out are the layer's K / V bases, and its rows go to the
// pages of host_tables[run] (the slot's page table on the host). The same launch and kernel; a run that crosses a page
// border counts as two, so a batch over kMaxAttnBatch takes another launch. At most kMaxAttnBatchRows rows in all; every
// run is checked before the first launch.
void qk_norm_rope_batch_paged(const NormRopeBatchRun *runs, const int32_t *const *host_tables, int n_runs,
                              int64_t page_stride, const NormRopeBatchShape &s, Act act, hipStream_t stream);

struct AttentionShape {
    int64_t T = 0;       // query tokens this step (1 for decode)
    int64_t pos0 = 0;    // position of token 0; keys 0..pos0+T-1 must be in the cache
    int64_t Hq = 0, Hk = 0, D = 0;
    int64_t q_ts = 0, q_hs = 0;  // q and gate strides: (t, h, d) at q[t*q_ts + h*q_hs + d]
};

// Bytes of FP32 workspace attention() needs for this shape.
size_t attention_workspace_bytes(const AttentionShape &s);

// out [T, Hq*D] = attention(q, K, V) * sigmoid(gate). k_cache/v_cache:
// [capacity, Hk, D]; capacity >= pos0 + T. D must be 256 (both target
// models); Hq % Hk == 0 with Hq/Hk <= 16 (0.8B: 4, target: 12).
void attention(const void *q, const void *gate, const void *k_cache, const void *v_cache, int64_t capacity,
               const AttentionShape &s, float scale, void *out, float *workspace, size_t workspace_bytes, Act act,
               hipStream_t stream, const int32_t *block_table = nullptr, int64_t page_stride = 0);
// The same over the 8-bit K/V cache (kernels/kv8.hpp): kv holds rows [0, pos0 + T) - each query at position p
// reads the groups complete at p from the 8-bit storage and rows from kv8_math::exact_from(p) on from the tail
// before the call / the call's new rows - and kv.capacity stands for the cache's. Values read are the
// dequantized ones rounded to the activation dtype, so the result equals attention() over a cache holding them.
// Likewise for the three below.
void attention(const void *q, const void *gate, const Kv8View &kv, const AttentionShape &s, float scale, void *out,
               float *workspace, size_t workspace_bytes, Act act, hipStream_t stream);
void attention(const void *q, const void *gate, const Bf16zView &kv, const AttentionShape &s, float scale, void *out,
               float *workspace, size_t workspace_bytes, Act act, hipStream_t stream);

// QSA sparse attention (full attention with the QSA indexer): as attention(), but query t
// attends only to the tokens of its selected blocks - sel [T, sel_ld] int32 block indices, nsel [T] their counts
// (kernels/qsa_indexer.hpp qsa_topk's output; each block b is tokens 4b..4b+3) - plus its (pos + 1) % 4 tail tokens: at
// most 4 sel_ld + 3 keys. With every complete block selected this is exactly attention(). sel/nsel are device data:
// a block id outside the query's complete blocks, or a count above them, sets err ([3] uint32, zeroed; err[1] = the
// token, err[2] = the value; check_attention_error throws) and is clamped, so nothing outside the cache is read.
size_t attention_gathered_workspace_bytes(const AttentionShape &s, int64_t sel_ld);
void attention_gathered(const void *q, const void *gate, const void *k_cache, const void *v_cache, int64_t capacity,
                        const AttentionShape &s, const int32_t *sel, const int32_t *nsel, int64_t sel_ld, float scale,
                        void *out, float *workspace, size_t workspace_bytes, uint32_t *err, Act act,
                        hipStream_t stream, const int32_t *block_table = nullptr, int64_t page_stride = 0);
void attention_gathered(const void *q, const void *gate, const Kv8View &kv, const AttentionShape &s,
                        const int32_t *sel, const int32_t *nsel, int64_t sel_ld, float scale, void *out,
                        float *workspace, size_t workspace_bytes, uint32_t *err, Act act, hipStream_t stream);
void attention_gathered(const void *q, const void *gate, const Bf16zView &kv, const AttentionShape &s,
                        const int32_t *sel, const int32_t *nsel, int64_t sel_ld, float scale, void *out,
                        float *workspace, size_t workspace_bytes, uint32_t *err, Act act, hipStream_t stream);
// Batched non-WMMA Kv8 attention (dense or gathered) across up to kMaxAttnBatch BF16 runs sharing store/cap/W/page_stride.
// Returns false if workspace is too small for the batch (caller falls back to per-run loop).
struct AttentionKv8BatchRun {
    const void *q = nullptr;
    const void *gate = nullptr;
    const void *tail_in = nullptr;
    const void *k_new = nullptr;
    const void *v_new = nullptr;
    const int32_t *block_table = nullptr;
    void *out = nullptr;
    const int32_t *sel = nullptr;
    const int32_t *nsel = nullptr;
    int32_t T = 0;
    int32_t pos0 = 0;
    int32_t kv_ts = 0;
};
bool try_attention_kv8_batch(const AttentionKv8BatchRun *runs, int n_runs, const uint8_t *store, int64_t capacity,
                             int64_t page_stride, int64_t Hq, int64_t Hk, int64_t D, int64_t q_ts, int64_t q_hs,
                             bool gather, int64_t sel_ld, float scale, float *workspace, size_t workspace_bytes,
                             uint32_t *err, Act act, hipStream_t stream);
// The same check on the 3 words already on the host (read back with the forward's one sync).
void report_attention_error(const uint32_t e[3], const char *what);

// The same two on the matrix units, for multi-token forwards with BF16 activations (the WMMA prefill path): per
// (token, KV head) the Hq/Hk query heads as one 16-row WMMA tile - S = q K^T over 16 keys at a time, online softmax
// in FP32 as above, P * V with P as two BF16 terms (hi + lo: ~2^-17 of P), FP32 accumulation. q, K, V are BF16 bits
// (act must be BF16); the combine and output are as above.
// AttnPrecision is retained for API compatibility and ignored: prefill kernels always use exact BF16x2 (P_hi + P_lo).
enum class AttnPrecision { Exact, Fast };
size_t attention_wmma_workspace_bytes(const AttentionShape &s);
void attention_wmma(const void *q, const void *gate, const void *k_cache, const void *v_cache, int64_t capacity,
                    const AttentionShape &s, float scale, void *out, float *workspace, size_t workspace_bytes, Act act,
                    hipStream_t stream, AttnPrecision precision = AttnPrecision::Exact,
                    const int32_t *block_table = nullptr, int64_t page_stride = 0);
void attention_wmma(const void *q, const void *gate, const Kv8View &kv, const AttentionShape &s, float scale,
                    void *out, float *workspace, size_t workspace_bytes, Act act, hipStream_t stream,
                    AttnPrecision precision = AttnPrecision::Exact);
void attention_wmma(const void *q, const void *gate, const Bf16zView &kv, const AttentionShape &s, float scale,
                    void *out, float *workspace, size_t workspace_bytes, Act act, hipStream_t stream,
                    AttnPrecision precision = AttnPrecision::Exact);
size_t attention_gathered_wmma_workspace_bytes(const AttentionShape &s, int64_t sel_ld);
void attention_gathered_wmma(const void *q, const void *gate, const void *k_cache, const void *v_cache,
                             int64_t capacity, const AttentionShape &s, const int32_t *sel, const int32_t *nsel,
                             int64_t sel_ld, float scale, void *out, float *workspace, size_t workspace_bytes,
                             uint32_t *err, Act act, hipStream_t stream,
                             AttnPrecision precision = AttnPrecision::Exact, const int32_t *block_table = nullptr,
                             int64_t page_stride = 0, int64_t out_t_pad = 0);
void attention_gathered_wmma(const void *q, const void *gate, const Kv8View &kv, const AttentionShape &s,
                             const int32_t *sel, const int32_t *nsel, int64_t sel_ld, float scale, void *out,
                             float *workspace, size_t workspace_bytes, uint32_t *err, Act act, hipStream_t stream,
                             AttnPrecision precision = AttnPrecision::Exact, int64_t out_t_pad = 0);
void attention_gathered_wmma(const void *q, const void *gate, const Bf16zView &kv, const AttentionShape &s,
                             const int32_t *sel, const int32_t *nsel, int64_t sel_ld, float scale, void *out,
                             float *workspace, size_t workspace_bytes, uint32_t *err, Act act, hipStream_t stream,
                             AttnPrecision precision = AttnPrecision::Exact, int64_t out_t_pad = 0);
bool try_attention_kv8_wmma_batch(const AttentionKv8BatchRun *runs, int n_runs, const uint8_t *store, int64_t capacity,
                                  int64_t page_stride, int64_t Hq, int64_t Hk, int64_t D, int64_t q_ts, int64_t q_hs,
                                  bool gather, int64_t sel_ld, float scale, float *workspace, size_t workspace_bytes,
                                  uint32_t *err, Act act, hipStream_t stream, AttnPrecision precision);
// attention_wmma / attention_gathered_wmma for several runs over the layer's paged BF16 K/V cache, every row with the
// bytes of its run's own call. A run with sel set is gathered (sel [T, sel_ld]), the others are dense; tail_in, k_new,
// v_new and kv_ts are unused. Each form takes one launch for its runs' splits - exactly the runs' own workgroups, none
// empty, whatever their lengths - and one to combine them, more only when the workspace is full. Runs of one split keep
// their own call: one launch that writes the output itself, without the combine's arithmetic (x * 1 + 0, not the identity
// for a -0.0), and from 32 rows with several tokens in a workgroup. At most kMaxAttnBatchRows rows a run; every run is
// checked before the first launch.
void attention_bf16_wmma_batch(const AttentionKv8BatchRun *runs, int n_runs, const void *k_base, const void *v_base,
                               int64_t page_stride, int64_t Hq, int64_t Hk, int64_t D, int64_t q_ts, int64_t q_hs,
                               int64_t sel_ld, float scale, float *workspace, size_t workspace_bytes, uint32_t *err,
                               Act act, hipStream_t stream);

// Same as attention_bf16_wmma_batch, reading 12.19-bpw paged bf16z pages directly inline (ZERO expand, 0-ULP vs bf16).
void attention_bf16z_wmma_batch(const AttentionKv8BatchRun *runs, int n_runs, const void *k_base, const void *v_base,
                                int64_t page_stride, const Bf16zOverflow &ovf, int64_t Hq, int64_t Hk, int64_t D,
                                int64_t q_ts, int64_t q_hs, int64_t sel_ld, float scale, float *workspace,
                                size_t workspace_bytes, uint32_t *err, Act act, hipStream_t stream);

}  // namespace faf::kernels
