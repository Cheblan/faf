#pragma once

#include "kernels/gdn.hpp"
#include "kernels/kv8.hpp"
#include "kernels/qsa_indexer.hpp"
#include "runtime/kv_session_helpers.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace faf::runtime {

inline bool qwen_batch_replay_enabled() {
    static const bool enabled = [] {
        const char *s = std::getenv("FAF_QWEN_BATCH_REPLAY");
        return s && std::strcmp(s, "1") == 0;
    }();
    return enabled;
}

// Scalar-position BF16 partial keeps only. QSA and KV8 close groups independently, so compact
// their remaining work separately. Each flush consumes its list and reports whether it batched.
struct QwenTailReplay {
    static_assert(kernels::kMaxFusedGdnBatch <= kernels::kMaxQsaBatch &&
                  kernels::kMaxFusedGdnBatch <= kernels::kMaxKv8Batch);
    explicit QwenTailReplay(bool allow) : batch(allow) {}
    bool batch;
    kernels::QsaBlockKeysRun qsa[kernels::kMaxQsaBatch];
    kernels::Kv8CommitRun kv8[kernels::kMaxKv8Batch];
    int nq = 0, nk = 0;

    void add_qsa(int64_t verified, const kernels::QsaBlockKeysRun &r) {
        if (!kv_verify_reuse_tail(r.pos0, verified, kernels::kQsaBlock)) qsa[nq++] = r;
    }
    void add_kv8(int64_t verified, const kernels::Kv8CommitRun &r) {
        if (!kv_verify_reuse_tail(r.pos0, verified, kernels::kKv8Group)) kv8[nk++] = r;
    }
    bool flush_qsa(int64_t stride, int64_t D, const float *norm, float eps, const float *inv_freq, int64_t rot,
                   void *keys, float scale, int64_t page_stride, hipStream_t stream) {
        const int n = std::exchange(nq, 0);
        if (batch && n > 1) {
            kernels::qsa_block_keys_batch(qsa, n, stride, D, norm, eps, inv_freq, rot, keys, kKvPageQsaBlocks,
                                          kernels::Act::BF16, stream, scale, page_stride);
            return true;
        }
        for (int i = 0; i < n; ++i) {
            const auto &r = qsa[i];
            kernels::qsa_block_keys(r.raw, stride, r.T, r.pos0, r.tail_in, r.tail_out, D, norm, eps, inv_freq, rot,
                                    keys, kKvPageQsaBlocks, kernels::Act::BF16, stream, scale, {}, r.rope_delta,
                                    r.block_table, page_stride);
        }
        return false;
    }
    bool flush_kv8(int64_t W, uint8_t *store, uint32_t *err, int64_t page_stride, hipStream_t stream) {
        const int n = std::exchange(nk, 0);
        if (batch && n > 1) {
            kernels::kv8_commit_batch(kv8, n, 2 * W, store, kKvPageSize, W, kernels::Act::BF16, err, stream, page_stride);
            return true;
        }
        for (int i = 0; i < n; ++i) {
            const auto &r = kv8[i];
            kernels::kv8_commit(r.k_new, r.v_new, 2 * W, r.T, r.pos0, r.tail_in, r.tail_out, store, kKvPageSize,
                                W, kernels::Act::BF16, err, stream, r.block_table, page_stride);
        }
        return false;
    }
};

}  // namespace faf::runtime
