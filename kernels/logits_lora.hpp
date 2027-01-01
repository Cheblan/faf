#pragma once

// An LM-head low-rank delta (a PEFT LoRA whose only target is lm_head: runtime/lm_head_lora.hpp) added to logits rows
// on the GPU, in place, ahead of logits_bias / logits_topk and of any copy to the host:
//
//   logits[t, id] += scale * sum_j B[id, j] * z[t, j]      z[t, :] = A * h[t, :]
//
// h is the LM head's own input row. The caller makes z with linear_bf16w (A is [rank, d] BF16, the adapter's dtype;
// z stays FP32); this kernel is the [ids, rank] half. Nothing is merged into the head: the head is quantized (Q8,
// Q6 or Q4) and a merge would requantize it - with the delta added to the logits the head's rows stay as loaded
// and the adapter stays a switch.
//
// Dense cost per logits row: ids x rank multiply-adds (248,320 x 29 = 7.2 M, against 509 - 636 M for the head's own row) and
// one read of B (14.4 MB as BF16) per launch. B is read in its transposed copy b_t ([rank, ids], row j = 256
// consecutive ids), so a workgroup reads it coalesced and each id's row is fetched once for a tile of up to 8 logits
// rows - a [ids, rank] row is 58 bytes at rank 29, which no workgroup reads coalesced and which the kernel re-read per
// row. b (the [ids, rank] layout) stays for the two-stage head's gathered candidates (kernels/draft2s.hip), whose
// access is one row per id.
//
// For highly repetitive B, b_t can instead contain one column per byte-distinct row. Compute one unscaled
// FP32 dot per group and logits row, then apply the final FMA to every id in order. No ids are filtered.
//
// Arithmetic, fixed so every reader adds the same value (kernels/logits_lora_math.hpp; the host twin is
// lm_head_lora_add_reference): acc = 0; acc = fma(B[id, j], z[t, j], acc) for j ascending; logit = fma(scale, acc,
// logit). FP32 throughout, deterministic (one thread owns an id, no reduction across threads).

#include "common/hip_runtime.hpp"

#include <cstdint>

namespace faf::kernels {

constexpr int64_t kLogitsLoraMaxRank = 256;
constexpr int kLogitsLoraMaxGroups = 1024;

struct LogitsLora {
    const uint16_t *b = nullptr;    // lora_B [ids, rank] BF16 on the device, row = token id (draft2s's gather)
    const uint16_t *b_t = nullptr;  // lora_B^T [rank, ids] or [rank, groups] BF16 on the device
    int64_t b_t_ld = 0;             // ids or groups per b_t row
    const float *z = nullptr;       // [rows, rank] FP32 on the device: A * h of each logits row
    int64_t rank = 0;               // 1..kLogitsLoraMaxRank
    float scale = 0.0f;             // the adapter's lora_alpha / r times the configured strength; finite
    const uint16_t *group_ids = nullptr;  // optional [group_vocab], each entry in [0, b_t_ld)
    int64_t group_vocab = 0;
    float *group_dots = nullptr;    // private [rows, b_t_ld] FP32 scratch for the grouped path
};

// logits [rows, ld] FP32 on the device. Ids [0, n) of every row get the delta: 1 <= n <= ld.
// l.z holds `rows` rows in the logits rows' order.
void logits_lora(float *logits, int64_t rows, int64_t ld, int64_t n, const LogitsLora &l, hipStream_t stream);

}  // namespace faf::kernels
