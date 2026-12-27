#pragma once

#include "kernels/attention_gqa.hpp"
#include "kernels/qsa_indexer.hpp"
#include "runtime/kv_page_pool.hpp"

#include <cmath>
#include <cstdlib>

namespace faf::runtime {

struct MtpQsaTails {
    const void *in;
    void *out;
};

template <class Seq>
MtpQsaTails mtp_qsa_tails(const Seq &sq, int64_t step) {
    const auto cur = sq.mtp_tail_cur;
    return {step == 0 ? sq.tail_mtp[cur].get()
                      : step == 1 ? sq.tail_mtp[1 - cur].get() : sq.mtp_chain_tail[step % 2].get(),
            step == 0 ? sq.tail_mtp[1 - cur].get() : sq.mtp_chain_tail[(step + 1) % 2].get()};
}

struct MtpQsaBatch {
    bool prepared = false;
    bool selected = false;
};

// One draft token per validated slot. The caller has already made write pages private, uploaded
// the page tables and ruled out pending 3D positions. Attention still runs per slot.
template <class Model, class Runs, class Seqs>
MtpQsaBatch prepare_mtp_qsa_batch(const Model &m, const Runs &runs, const Seqs &seqs, const KvPagePool &pool,
                                  uint8_t *proj, const DeviceBuffer<float> &scores, const DeviceBuffer<int32_t> &sel,
                                  const DeviceBuffer<int32_t> &nsel, hipStream_t stream) {
    if (runs.size() < 2 || runs.size() > kernels::kMaxAttnBatch || runs.size() > kernels::kMaxQsaBatch ||
        m.act() != kernels::Act::BF16) return {};
    // The existing batch score kernel reserves eight queries per block. Keep this opt-in pending
    // native measurements against the specialized one-query kernel.
    static const bool enabled = [] {
        const char *v = std::getenv("FAF_QWEN_BATCH_MTP_QSA");
        return v && v[0] == '1' && !v[1];
    }();
    if (!enabled) return {};
    const auto &D = m.dims();
    const auto &l = m.mtp().layer;
    if (D.hd != 256 || D.idx_h != 4 || D.idx_d != 128 || D.rot != 64 || kKvPageSize != 256 ||
        !std::isfinite(D.eps) || D.eps <= 0 || !(m.rope_scale() >= 1.f && m.rope_scale() <= 2.f)) return {};
    const int64_t width = D.hkv * D.hd, k = D.qsa_budget / kernels::kQsaBlock;
    const int64_t stride = (int64_t)pool.page_bytes();
    kernels::NormRopeBatchRun nr[kernels::kMaxAttnBatch]{};
    kernels::QsaBlockKeysRun bk[kernels::kMaxQsaBatch]{};
    kernels::QsaScoresTopkRun st[kernels::kMaxQsaBatch]{};
    int32_t pages[kernels::kMaxAttnBatch];
    int sparse = 0;
    for (size_t r = 0; r < runs.size(); ++r) {
        const auto &sq = *seqs[(size_t)runs[r].seq];
        const int64_t step = runs[r].step, p = sq.pos + step;
        constexpr int64_t max_pos = 1ll << 24;  // same scalar RoPE bounds as qk_norm_rope_jobs
        if (p < 0 || p >= max_pos || sq.rope_delta < -p || sq.rope_delta >= max_pos - p) return {};
        const auto page = (size_t)(p >> kKvPageShift);
        if (page >= sq.block_table.size()) return {};
        const int32_t pid = sq.block_table[page];
        if (pid < 0 || pid >= pool.total_pages()) return {};
        for (size_t j = 0; j < r; ++j)
            if (pages[j] == pid) return {};
        pages[r] = pid;
        // The single token cannot straddle pages. Resolve the same paged address that
        // qk_norm_rope_jobs would resolve on device. K and V are plain BF16 even with KV8 body rows.
        const int64_t off = pid * stride + (p & kKvPageMask) * width * 2;
        auto *row = proj + r * D.astride * 2;
        const auto *bt = sq.d_block_table.get();
        const bool qsa = p + 1 > D.dense_key_limit();
        nr[r] = {row, pool.mtp_k_base() + off, pool.mtp_v_base() + off, nullptr,
                 1, (int32_t)p, (int32_t)(p + sq.rope_delta), (int32_t)width, (uint8_t)qsa};
        const auto tail = mtp_qsa_tails(sq, step);
        bk[r] = {row + (D.idx_col + D.idx_h * D.idx_d) * 2, p % kernels::kQsaBlock ? tail.in : nullptr,
                 tail.out, bt, 1, (int32_t)p, (int32_t)sq.rope_delta};
        if (qsa)
            st[sparse++] = {row + D.idx_col * 2, bt, sel.get() + r * k, nsel.get() + r, 1, (int32_t)p};
    }
    const kernels::NormRopeBatchShape shape{D.astride, D.hq, D.hkv, D.hd, D.idx_col, D.idx_h, D.idx_d, D.rot,
                                            D.eps, m.rope_scale(), l.q_norm, l.k_norm, l.idx_q_norm, m.inv_freq()};
    kernels::qk_norm_rope_batch(nr, (int)runs.size(), shape, m.act(), stream);
    kernels::qsa_block_keys_batch(bk, (int)runs.size(), D.astride, D.idx_d, l.idx_k_norm, D.eps, m.inv_freq(),
                                  D.rot, pool.mtp_bk_base(), kKvPageQsaBlocks, m.act(), stream, m.rope_scale(), stride);
    // A failed selection preflight leaves only scores/top-k for the per-slot path. Never repeat
    // Q/K preparation here, since queries were normalized and rotated in place.
    const bool selected = sparse >= 2 && kernels::try_qsa_scores_topk_batch(
        st, sparse, D.astride, D.idx_d, D.idx_h, D.idx_d, pool.mtp_bk_base(), kKvPageQsaBlocks, scores.get(),
        scores.size(), k, m.act(), stream, stride);
    return {true, selected};
}

}  // namespace faf::runtime
