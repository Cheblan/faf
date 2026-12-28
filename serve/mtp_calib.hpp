#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include "serve/json.hpp"

namespace faf {

// The batch curve shares work across runs. Position-dependent work is charged to its own run.
struct MtpStepCost {
    float draft_ms;
    float verify_ms;
    float total_ms() const { return draft_ms + verify_ms; }
};

// Request-local counters. Compare each decision on the actual path, without simulating skipped drafts.
struct MtpGateTrace {
    int64_t checks = 0, base_pass = 0, group_pass = 0, changed = 0;
    double base_ms = 0.0, group_ms = 0.0;
    bool stop(float base_value, float base_cost, float group_value, float group_cost, bool apply) {
        const bool baseline = base_value <= base_cost, proposed = group_value <= group_cost;
        ++checks;
        base_pass += !baseline;
        group_pass += !proposed;
        changed += baseline != proposed;
        base_ms += base_cost;
        group_ms += group_cost;
        return apply ? proposed : baseline;
    }
};

struct MtpHardwareProfile {
    float draft_step_ms = 1.64f;            // solo draft latency (m = 1)
    float draft_batch_step_ms = 1.64f;      // batched draft latency (m = n_slots)
    float verify_base_ms = 25.10f;
    float verify_step_ms = 2.50f;
    std::vector<float> verify_latencies = {
        0.0f, 25.10f, 30.30f, 34.96f, 39.63f, 42.66f, 45.69f, 50.65f, 55.61f,
        58.05f, 60.49f, 63.20f, 65.92f, 68.72f, 71.53f, 72.39f, 73.25f, 75.87f,
        78.85f, 81.84f, 85.46f, 89.09f, 92.70f, 96.30f, 100.0f
    };
    std::vector<float> solo_verify_latencies = {
        0.0f, 25.10f, 30.30f, 34.96f, 39.63f, 42.66f, 45.69f, 50.65f, 55.61f
    };

    float get_verify_cost(int64_t T, bool is_solo = false) const {
        if (T <= 0) return 0.0f;
        if (is_solo && !solo_verify_latencies.empty()) {
            if ((size_t)T < solo_verify_latencies.size()) {
                return solo_verify_latencies[(size_t)T];
            }
            float solo_step = (solo_verify_latencies.size() >= 2)
                ? (solo_verify_latencies.back() - solo_verify_latencies[1]) / (float)(solo_verify_latencies.size() - 2)
                : 4.3f;
            return solo_verify_latencies.back() + (float)(T - (int64_t)(solo_verify_latencies.size() - 1)) * solo_step;
        }
        if (verify_latencies.empty()) return (float)T * 4.0f;
        if ((size_t)T < verify_latencies.size()) {
            return verify_latencies[(size_t)T];
        }
        return verify_latencies.back() + (float)(T - (int64_t)(verify_latencies.size() - 1)) * verify_step_ms;
    }

    float get_draft_cost(int m, int total_slots) const {
        if (m <= 1 || total_slots <= 1 || draft_batch_step_ms <= 0.0f) {
            return draft_step_ms;
        }
        float frac = std::clamp((float)(m - 1) / (float)(total_slots - 1), 0.0f, 1.0f);
        return draft_step_ms + frac * (draft_batch_step_ms - draft_step_ms);
    }

    template <class VerifyExtra>
    MtpStepCost group_step_cost(int m, int slots, int64_t pending_rows, int64_t run_rows, float sd, float sv,
                                float draft_extra, VerifyExtra verify_extra) const {
        const int64_t rows = pending_rows + m * run_rows;
        const float shared = (get_verify_cost(rows + m) - get_verify_cost(rows)) / (float)m;
        // Other slots' position costs cancel in this slot's marginal, including already queued runs.
        const float extra = verify_extra(run_rows + 1) - verify_extra(run_rows);
        return {(get_draft_cost(m, slots) / (float)m + draft_extra) * sd, (shared + extra) * sv};
    }
};

// Only calibrate realizable packed verifies. A run has one input token and at most 15 drafts.
std::vector<int> mtp_group_nodes(int slots, int64_t max_verify_rows);
std::vector<int> mtp_group_runs(int slots, int rows);

struct MtpAcceptanceProfile {
    float alpha = 0.85f;
    float beta = -0.04f;
    float bias = 0.0f;
    int sample_count = 0;
};

struct MtpCalibratedProfile {
    std::string fingerprint;
    std::string model_id;
    std::string weights_path;
    uint64_t weights_strix_hash = 0;
    uint64_t weights_size = 0;
    int64_t weights_mtime = 0;
    int draft_head_bits = 8;
    std::string mtp_vocab_filter = "all";
    std::string gdn_precision = "half-u";
    int grouped_min_tokens = 6;

    MtpHardwareProfile hw;
    MtpAcceptanceProfile acceptance;
};

float compute_median(std::vector<float> values);

std::string compute_weights_fingerprint(
    const std::string& weights_path,
    const std::string& model_id,
    int draft_head_bits,
    const std::string& mtp_vocab_filter,
    const std::string& gdn_precision,
    uint64_t* out_strix_hash = nullptr,
    uint64_t* out_file_size = nullptr,
    int64_t* out_mtime = nullptr,
    int grouped_min_tokens = 6,
    int group_slots = 0,
    int64_t max_verify_rows = 0
);

std::optional<MtpCalibratedProfile> load_cached_profile(
    const std::string& cache_file,
    const std::string& fingerprint,
    int64_t max_verify_rows = 0
);

bool save_cached_profile(
    const std::string& cache_file,
    const MtpCalibratedProfile& profile
);

// Self-calibrating online empirical acceptance probability LUT for sampled-gate = cost.
// Indexed by temperature regime, draft step k, and confidence bin; updated with EWMA + PAVA monotonicity
// while strictly excluding censored steps (k > accepted, or unverified prefix cuts).
class OnlineMtpLut {
public:
    enum class PriorMode {
        Argmax,
        Leviathan
    };

    static constexpr int kRegimes = 4;  // 0: greedy (T<=1e-6), 1: low (<=0.4), 2: mid (<=0.8), 3: high (>0.8)
    static constexpr int kMaxK = 15;    // draft step positions 0..14 (matching --mtp-draft 1..15)
    static constexpr int kBins = 16;    // confidence bins
    static constexpr float kPriorTrials = 8.0f;
    static constexpr float kLeviathanPriorTrials = 3.5f;
    static constexpr float kGamma = 0.995f;
    static constexpr float kSeenGamma = 0.99f;
    // A (regime, step) cell needs this much seen weight before its empirical bins replace the optimistic
    // fallback. Without it, one weak observation on the first pass could pin a deep step forever: the gate breaks
    // before observe_seen runs, so a doomed step never gathers more samples.
    static constexpr float kMinSeen = 8.0f;
    static constexpr float kProbMin = 0.01f;
    static constexpr float kProbMax = 0.995f;

    struct Cell {
        float hits = 0.0f;
        float trials = 0.0f;
    };

    struct DraftObs {
        int step = 0;
        int bin = 0;
    };

    explicit OnlineMtpLut(PriorMode mode = PriorMode::Argmax);

    void reset();

    static int regime_for_temp(double temp);
    static int bin_for_prob(float p_top1);
    static int bin_for_delta_logits(float delta_logits);

    float cond_prob(int regime, int64_t step, int bin) const;
    void observe_seen(int regime, int64_t step, int bin);
    float expected_option_value(int regime, int64_t step, float p_cum, float tau_global, float delta_verify,
                                float rollback_ms = 0.0f) const;
    std::pair<float, float> paired_option_values(int regime, int64_t step, float p_cum, float tau, float delta,
                                                float group_tau, float group_delta, float rollback_ms) const;
    void update(int regime, const DraftObs* obs, size_t count, int accepted, bool ended_or_cut);

    uint64_t updates_total() const;
    Cell cell(int regime, int step, int bin) const;

private:
    float option_value_locked(int regime, int64_t step, float p_cum, float tau_global, float delta_verify,
                              float rollback_ms) const;
    void recompute_pava_locked(int regime, int step);

    PriorMode prior_mode_ = PriorMode::Argmax;
    mutable std::mutex mu_;
    std::array<std::array<std::array<Cell, kBins>, kMaxK>, kRegimes> cells_{};
    std::array<std::array<std::array<float, kBins>, kMaxK>, kRegimes> prob_mono_{};
    std::array<std::array<std::array<float, kBins>, kMaxK>, kRegimes> seen_bins_{};
    uint64_t updates_total_ = 0;
};

// Online counterfactual tuner for Leviathan draft temperature scaling T_draft = scale * T.
// Tracks expected TVD overlap sum min(p, q_scale) across a discrete scale grid bucketed by
// (temp_regime, step_group in {0, 1, >=2}), switching only after warmup and hysteresis.
class OnlineDraftTempTuner {
public:
    static constexpr int kRegimes = OnlineMtpLut::kRegimes;
    static constexpr int kStepGroups = 3;  // 0: step 0, 1: step 1, 2: step >= 2
    static constexpr int kScales = 5;
    static constexpr float kScaleGrid[kScales] = {0.55f, 0.70f, 0.85f, 1.00f, 1.15f};
    static constexpr int kWarmupObs = 28;
    static constexpr float kHysteresis = 0.005f;
    static constexpr float kEmaAlpha = 0.03f;

    OnlineDraftTempTuner();
    void reset();

    static int step_group_for(int64_t step);
    static int max_scales_for(int regime, int step_group);
    static float default_scale_for_temp(double temp);

    float scale_for(double temp, int64_t step) const;
    void update(int regime, int64_t step, const float overlaps[kScales]);

    uint64_t updates_total() const;
    int active_scale_idx(int regime, int step_group) const;
    int obs_count(int regime, int step_group) const;
    float ema_overlap(int regime, int step_group, int scale_idx) const;

private:
    struct Bucket {
        float ema[kScales]{};
        int obs = 0;
        int active_idx = -1;  // -1 while obs < kWarmupObs -> use default_scale_for_temp
    };
    mutable std::mutex mu_;
    std::array<std::array<Bucket, kStepGroups>, kRegimes> buckets_{};
    uint64_t updates_total_ = 0;
};

} // namespace faf
