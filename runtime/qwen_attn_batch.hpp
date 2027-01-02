#pragma once

#include "kernels/attention_gqa.hpp"
#include "kernels/qsa_indexer.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/kv_page_pool.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace faf::runtime {

// The session buffers qwen_attention_batch_bf16 works in.
struct QwenAttnBatchBuffers {
    const DeviceBuffer<uint8_t> &proj;  // [T, astride], the merged q|k|v|indexer projection
    const DeviceBuffer<uint8_t> &core;  // [T, Hq * D], the attention output
    const DeviceBuffer<float> &ws;
    size_t ws_bytes;
    // The indexer's: empty while the session's capacity stays within the dense limit.
    const DeviceBuffer<float> &scores;
    int64_t cap_blocks;
    const DeviceBuffer<int32_t> &sel, &nsel;
    const DeviceBuffer<uint8_t> &topk_ws;
    size_t topk_ws_bytes;
    uint32_t *err;  // the layer's attention error words
};

// One attention layer (li, the ai-th with attention) of a multi-run forward over the BF16 K/V cache, scalar positions
// and matrix-unit attention: norms + RoPE into the cache, block keys, the indexer's choice for the runs past the dense
// limit, attention. One launch per step for all runs instead of one per run, with every run's own bytes. Dense and
// gathered runs may mix.
template <typename Run, typename Dims, typename Layer, typename Model>
void qwen_attention_batch_bf16(const std::vector<Run> &runs, size_t li, int ai, const Dims &D, const Layer &l,
                               const Model &m, const KvPagePool &pool, const QwenAttnBatchBuffers &b,
                               hipStream_t stream) {
    using namespace kernels;
    constexpr size_t e = 2;  // BF16
    const int64_t W = D.hkv * D.hd, page_stride = (int64_t)pool.page_bytes(), qsa_k = D.qsa_budget / kQsaBlock;
    const int n = (int)runs.size();
    uint8_t *k_base = pool.attn_k_base(ai), *v_base = pool.attn_v_base(ai), *bk_base = pool.attn_bk_base(ai);
    NormRopeBatchRun nr[kMaxAttnBatch];
    const int32_t *host_tables[kMaxAttnBatch];
    QsaBlockKeysRun bk[kMaxQsaBatch];
    QsaScoresTopkRun st[kMaxQsaBatch];
    AttentionKv8BatchRun at[kMaxAttnBatch];
    int n_qsa = 0;
    for (int i = 0; i < n; ++i) {
        const Run &r = runs[(size_t)i];
        auto &sq = *r.sq;
        const int32_t *bt = sq.d_block_table.get();
        const int32_t T = (int32_t)r.Tr, p = (int32_t)r.p;
        const bool qsa = r.p + r.Tr > D.dense_key_limit();
        uint8_t *q = b.proj.get() + (size_t)(r.base * D.astride) * e;
        host_tables[i] = sq.block_table.data();
        nr[i] = {q, k_base, v_base, sq.gdn_to_spare && T > 1 ? sq.verify_in[li].get() : nullptr, T, p, (int32_t)r.rope0,
                 (int32_t)W, (uint8_t)qsa};
        bk[i] = {q + (size_t)(D.idx_col + D.idx_h * D.idx_d) * e,
                 r.p % kQsaBlock ? sq.tail[sq.tail_cur][li].get() : nullptr, sq.tail[1 - sq.tail_cur][li].get(), bt, T, p,
                 (int32_t)sq.rope_delta};
        at[i] = {q, q + (size_t)D.hd * e, nullptr, nullptr, nullptr, bt, b.core.get() + (size_t)(r.base * D.hq * D.hd) * e,
                 nullptr, nullptr, T, p, 0};
        if (qsa) {
            int32_t *sel = b.sel.get() + r.base * qsa_k, *nsel = b.nsel.get() + r.base;
            at[i].sel = sel;
            at[i].nsel = nsel;
            st[n_qsa++] = {q + (size_t)D.idx_col * e, bt, sel, nsel, T, p};
        }
    }
    qk_norm_rope_batch_paged(nr, host_tables, n, page_stride,
                             {D.astride, D.hq, D.hkv, D.hd, D.idx_col, D.idx_h, D.idx_d, D.rot, D.eps, m.rope_scale(),
                              l.q_norm, l.k_norm, l.idx_q_norm, m.inv_freq()},
                             Act::BF16, stream);
    qsa_block_keys_batch(bk, n, D.astride, D.idx_d, l.idx_k_norm, D.eps, m.inv_freq(), D.rot, bk_base, kKvPageQsaBlocks,
                         Act::BF16, stream, m.rope_scale(), page_stride);
    if (n_qsa > 0)
        qsa_scores_topk_runs(st, n_qsa, D.astride, D.idx_d, D.idx_h, D.idx_d, bk_base, kKvPageQsaBlocks, b.scores.get(),
                             b.scores.size(), b.cap_blocks, qsa_k, b.topk_ws.get(), b.topk_ws_bytes, Act::BF16,
                             stream, page_stride);
    attention_bf16_wmma_batch(at, n, k_base, v_base, page_stride, D.hq, D.hkv, D.hd, D.astride, 2 * D.hd, qsa_k,
                              1.0f / std::sqrt((float)D.hd), b.ws.get(), b.ws_bytes, b.err, Act::BF16, stream);
}

// Same as qwen_attention_batch_bf16 for the 12.19-bpw paged bf16z cache (all runs T <= 16 inline decode/verify).
template <typename Run, typename Dims, typename Layer, typename Model>
void qwen_attention_batch_bf16z(const std::vector<Run> &runs, size_t li, int ai, const Dims &D, const Layer &l,
                                const Model &m, const KvPagePool &pool, const DeviceBuffer<uint8_t> &kv_new,
                                const QwenAttnBatchBuffers &b, hipStream_t stream) {
    using namespace kernels;
    constexpr size_t e = 2;  // BF16
    const int64_t W = D.hkv * D.hd, page_stride = (int64_t)pool.page_bytes(), qsa_k = D.qsa_budget / kQsaBlock;
    const int n = (int)runs.size();
    uint8_t *k_base = pool.attn_k_base(ai), *v_base = pool.attn_v_base(ai), *bk_base = pool.attn_bk_base(ai);
    const auto ovf = pool.bf16z_overflow();
    NormRopeBatchRun nr[kMaxAttnBatch];
    QsaBlockKeysRun bk[kMaxQsaBatch];
    QsaScoresTopkRun st[kMaxQsaBatch];
    AttentionKv8BatchRun at[kMaxAttnBatch];
    int n_qsa = 0;
    for (int i = 0; i < n; ++i) {
        const Run &r = runs[(size_t)i];
        auto &sq = *r.sq;
        const int32_t *bt = sq.d_block_table.get();
        const int32_t T = (int32_t)r.Tr, p = (int32_t)r.p;
        const bool qsa = r.p + r.Tr > D.dense_key_limit();
        uint8_t *q = b.proj.get() + (size_t)(r.base * D.astride) * e;
        uint8_t *kv_rows = kv_new.get() + (size_t)(r.base * 2 * W) * e;
        uint8_t *k_out = kv_rows, *v_out = kv_rows + (size_t)W * e;
        nr[i] = {q, k_out, v_out, sq.gdn_to_spare && T > 1 ? sq.verify_in[li].get() : nullptr, T, p, (int32_t)r.rope0,
                 (int32_t)(2 * W), (uint8_t)qsa};
        bk[i] = {q + (size_t)(D.idx_col + D.idx_h * D.idx_d) * e,
                 r.p % kQsaBlock ? sq.tail[sq.tail_cur][li].get() : nullptr, sq.tail[1 - sq.tail_cur][li].get(), bt, T, p,
                 (int32_t)sq.rope_delta};
        at[i] = {q, q + (size_t)D.hd * e, nullptr, nullptr, nullptr, bt, b.core.get() + (size_t)(r.base * D.hq * D.hd) * e,
                 nullptr, nullptr, T, p, 0};
        if (qsa) {
            int32_t *sel = b.sel.get() + r.base * qsa_k, *nsel = b.nsel.get() + r.base;
            at[i].sel = sel;
            at[i].nsel = nsel;
            st[n_qsa++] = {q + (size_t)D.idx_col * e, bt, sel, nsel, T, p};
        }
    }
    qk_norm_rope_batch(nr, n,
                       {D.astride, D.hq, D.hkv, D.hd, D.idx_col, D.idx_h, D.idx_d, D.rot, D.eps, m.rope_scale(),
                        l.q_norm, l.k_norm, l.idx_q_norm, m.inv_freq()},
                       Act::BF16, stream);
    qsa_block_keys_batch(bk, n, D.astride, D.idx_d, l.idx_k_norm, D.eps, m.inv_freq(), D.rot, bk_base, kKvPageQsaBlocks,
                         Act::BF16, stream, m.rope_scale(), page_stride);
    Bf16zBatchRun bz[kMaxBf16zBatch];
    for (int i = 0; i < n; ++i) {
        const Run &r = runs[(size_t)i];
        uint8_t *kv_rows = kv_new.get() + (size_t)(r.base * 2 * W) * e;
        bz[i] = {kv_rows, kv_rows + (size_t)W * e, r.sq->d_block_table.get(), 2 * W, r.Tr, r.p};
    }
    bf16z_encode_paged_kv_batch(bz, n, k_base, v_base, page_stride, W, kBf16zDefaultBase, ovf, stream);
    if (n_qsa > 0)
        qsa_scores_topk_runs(st, n_qsa, D.astride, D.idx_d, D.idx_h, D.idx_d, bk_base, kKvPageQsaBlocks, b.scores.get(),
                             b.scores.size(), b.cap_blocks, qsa_k, b.topk_ws.get(), b.topk_ws_bytes, Act::BF16,
                             stream, page_stride);
    attention_bf16z_wmma_batch(at, n, k_base, v_base, page_stride, ovf, D.hq, D.hkv, D.hd, D.astride, 2 * D.hd, qsa_k,
                               1.0f / std::sqrt((float)D.hd), b.ws.get(), b.ws_bytes, b.err, Act::BF16, stream);
}

}  // namespace faf::runtime
