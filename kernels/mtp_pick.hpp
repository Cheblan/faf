#pragma once

// The MTP draft's pick on the GPU: the largest logit (lowest index on a tie), the runner-up's value (the multiset
// second - equal to the best on a tie, -inf for one logit) and whether any logit is NaN - serve/sampler.hpp top2()'s
// result for non-NaN rows - written with the forward's error words into one small struct, so a draft step ends with
// one ~64-byte copy to the host instead of five copies and the whole draft vocabulary's logits (256 KB for 65536 ids)
// scanned on the CPU. A trace of the draft loop had ~0.3 ms of each ~1.2 ms draft
// step idle around those copies and the host scan.

#include "kernels/embedding.hpp"

#include "common/hip_runtime.hpp"

#include <cstdint>
#include <vector>

namespace faf::kernels {

// Device and host layout (one copy): the pick, then the router / expert / attention error words (3 each, as
// read_back lays them out) and the embedding error slot.
struct MtpPick {
    int32_t best;
    float best_v, second_v;
    uint32_t nan;  // 1 if any logit was NaN (best / values are then meaningless)
    uint32_t err[9];
    float p_top1;  // softmax probability of `best` at temperature 1/inv_T (replaces former 4-byte pad)
    EmbeddingError emb;
};
static_assert(sizeof(MtpPick) == 64, "MtpPick is copied as one 64-byte block");

// logits [n] FP32 (1 <= n <= 2^31 - 1); inv_T scales logit differences inside expf() for p_top1 only;
// best / best_v / second_v remain untouched. One block.
void mtp_pick(const float *logits, int64_t n, float inv_T, const uint32_t *router_err, const uint32_t *expert_err,
              const uint32_t *attn_err, const EmbeddingError *emb_err, MtpPick *out, hipStream_t stream);

struct MtpInvT16 {
    static constexpr int capacity = 16;
    float v[capacity];
};
void mtp_pick_batch(const float *logits, int64_t n, int rows, MtpInvT16 inv_T, const uint32_t *router_err,
                    const uint32_t *expert_err, const uint32_t *attn_err, const EmbeddingError *emb_err,
                    MtpPick *out, hipStream_t stream);

// Both Qwen sessions keep temperatures in host draft runs. Pass them as kernel arguments, with one
// independent block per row and the same error slots as the scalar calls.
template <class Run>
void mtp_pick_rows(const float *logits, int64_t n, const std::vector<Run> &runs, const uint32_t *router_err,
                   const uint32_t *expert_err, const uint32_t *attn_err, const EmbeddingError *emb_err,
                   MtpPick *out, hipStream_t stream) {
    if (runs.size() >= 2 && runs.size() <= MtpInvT16::capacity) {
        MtpInvT16 inv_T{};
        for (std::size_t r = 0; r < runs.size(); ++r) inv_T.v[r] = runs[r].inv_T;
        mtp_pick_batch(logits, n, (int)runs.size(), inv_T, router_err, expert_err, attn_err, emb_err, out, stream);
        return;
    }
    for (std::size_t r = 0; r < runs.size(); ++r)
        mtp_pick(logits + r * n, n, runs[r].inv_T, router_err, expert_err, attn_err, emb_err, out + r, stream);
}

}  // namespace faf::kernels
