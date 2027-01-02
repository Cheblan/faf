#pragma once

#include "common/hip_runtime.hpp"
#include "kernels/rabitq_head.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/q8_device.hpp"

#include <cstdint>
#include <vector>

namespace faf::kernels {

constexpr int kAuditHistBins = 240;
constexpr float kAuditHistMax = 12.0f;
constexpr float kAuditBinWidth = 0.05f;
constexpr int kAuditStages = 3;
constexpr int kAuditZCount = 7;
constexpr float kAuditZThrs[kAuditZCount] = {3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 8.5f};
constexpr int kAuditTopKs = 4;
constexpr int kAuditTopKVals[kAuditTopKs] = {1, 20, 40, 64};
constexpr int kAuditMaxBatchT = 32;
constexpr int kAuditMaxOutliersPerBatch = 4096;

struct AuditRowRef {
    int32_t argmax_id;
    float v_max;
    float v_topk[kAuditTopKs];
    float cutoff_minp005;
    float cutoff_minp05;
    float cutoff_topp95;
};

struct AuditOutlier {
    int32_t t;
    int32_t stage;
    int32_t token_id;
    int32_t is_argmax;
    float true_dot;
    float est;
    float sigma;
    float sub_err;
    float ub_at_8_5;
    float z_err;
    float x_norm;
    float x_perp_norm;
    float e_norm;
    uint32_t flags;
};

struct AuditBatchCounters {
    uint64_t hist_pos[kAuditStages][kAuditHistBins];
    uint64_t underflow_pos[kAuditStages];
    uint64_t overflow_pos[kAuditStages];
    uint64_t nonfinite_pos[kAuditStages];
    uint64_t hist_abs[kAuditStages][kAuditHistBins];
    uint64_t overflow_abs[kAuditStages];
    uint64_t hist_rowmax[kAuditStages][kAuditHistBins];
    uint64_t rowmax_under[kAuditStages];
    uint64_t rowmax_over[kAuditStages];
    uint64_t argmax_miss[kAuditStages][kAuditZCount];
    uint64_t topk_miss[kAuditStages][kAuditZCount][kAuditTopKs];
    uint64_t minp005_miss[kAuditStages][kAuditZCount];
    uint64_t minp05_miss[kAuditStages][kAuditZCount];
    uint64_t topp95_miss[kAuditStages][kAuditZCount];
    uint64_t sub_hi_cs_violations;
    uint64_t pairs_evaluated[kAuditStages];
    uint64_t rows_evaluated;
    uint64_t nan_inf_rows;
    uint64_t fallback_rows;
    double mom_s1[kAuditStages];
    double mom_s2[kAuditStages];
    double mom_s3[kAuditStages];
    double mom_s4[kAuditStages];
    double min_z[kAuditStages];
    double max_z[kAuditStages];
};

struct AuditKernelArgs {
    const uint4 *prefix_bits;
    const float4 *meta0;
    const uint32_t *tail_bits;
    const float2 *meta1;
    const int32_t *c1_sum;
    const uint32_t *mag_bits;
    const float4 *meta2;
    const uint4 *sub_q8;
    const float2 *sub_meta;
    const uint4 *sub_q4;
    const float2 *sub_lo_meta;
    const float *c_hi_coal;
    const float *sub_z;
    const float *sub_lo_rot;
    const float *sub_lo_sum;
    int64_t sub_R;
    int64_t sub_hi;
    int64_t sub_lo;
    const uint32_t *planes;
    const void *preps;
    const float *true_logits;
    const AuditRowRef *refs;
    int64_t N;
    int64_t K;
    int64_t P;
    int64_t n_valid;
    float z_prod;
    uint64_t *counters;
    uint32_t *row_max_bits;
    double *block_moments;
    float *block_minmax;
    AuditOutlier *outliers;
    int32_t *outlier_cnt;
};

struct AuditStageState {
    DeviceBuffer<float> c_hi_coalesced;
    DeviceBuffer<float> true_logits;
    DeviceBuffer<AuditRowRef> row_refs;
    DeviceBuffer<uint8_t> row_refs_fb;
    DeviceBuffer<uint8_t> ws;
    size_t ws_bytes = 0;
    DeviceBuffer<uint64_t> counters_dev;
    DeviceBuffer<uint32_t> row_max_bits;
    DeviceBuffer<double> block_moments;
    DeviceBuffer<float> block_minmax;
    DeviceBuffer<AuditOutlier> outliers;
    DeviceBuffer<int32_t> outlier_cnt;
    DeviceBuffer<float> repro_out;
    DeviceBuffer<int32_t> rank_out;
    DeviceBuffer<AuditKernelArgs> args_dev;
    int64_t max_T = 0;
    int64_t n_blocks_max = 0;
    int64_t N = 0;
    int64_t N_pad = 0;
    int64_t K = 0;
    int64_t sub_hi = 0;
    int ks = 1;
};

void audit_init_state(AuditStageState &st, const RabitqHead &h, const Q8DeviceView &w_q8, int64_t max_T,
                      hipStream_t stream);

void audit_compute_true_logits(AuditStageState &st, const void *x_bf16, const Q8DeviceView &w_q8, int64_t T,
                               int64_t n_valid, hipStream_t stream);

// Computes exact AuditRowRef on GPU directly from st.true_logits without copying logits D2H.
// Writes host_fb[t]=1 for any rare row that fell outside the LDS candidate window so the caller can
// copy only that single row and run compute_row_refs_host.
void audit_compute_row_refs_gpu(AuditStageState &st, int64_t T, int64_t n_valid, float T_eff,
                                uint8_t *host_fb, hipStream_t stream);

void audit_collect_batch(AuditStageState &st, const void *x_bf16, const RabitqHead &h, const Q8DeviceView &w_q8,
                         int64_t T, int64_t n_valid, const AuditRowRef *host_refs, bool refs_on_device,
                         AuditBatchCounters &out_counts, std::vector<AuditOutlier> &out_outliers, hipStream_t stream);

float audit_repro_q8_gpu(AuditStageState &st, const void *x_row_bf16, const Q8DeviceView &w_q8, int32_t token_id,
                         hipStream_t stream);

int32_t audit_rank_in_row(AuditStageState &st, int64_t t, int64_t n_valid, float target_val, hipStream_t stream);

}  // namespace faf::kernels
