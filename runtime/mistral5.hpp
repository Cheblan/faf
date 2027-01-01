#pragma once

// Mistral 5 Nano (mistral5) text model on GPU:
//   - 3-stream Wide Residual backbone (num_residuals=3, max_forget=0.1)
//   - 40 blocks: 32 Householder-3 Gated DeltaProduct (GDP) + 8 NoPE DSA Sparse MQA
//   - 4 Dense FFNs (clamped_relu2) + 28 Latent-Shortcut MXFP4 MoE (512 experts, top-10) + 1 shared expert
//   - Optional 1-layer MTP draft head

#include "common/kv_format.hpp"
#include "kernels/ablit.hpp"
#include "kernels/attention_gqa.hpp"
#include "kernels/embedding.hpp"
#include "kernels/gdp.hpp"
#include "kernels/linear_ht4.hpp"
#include "kernels/logits_bias.hpp"
#include "kernels/logits_topk.hpp"
#include "kernels/mtp_pick.hpp"
#include "kernels/rabitq_head.hpp"
#include "kernels/types.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/faf_loader.hpp"
#include "runtime/gdn_branch_cache.hpp"
#include "runtime/head_build.hpp"
#include "runtime/kv_page_pool.hpp"
#include "runtime/mxfp4_device.hpp"
#include "runtime/lm_head_lora.hpp"
#include "runtime/lora_device.hpp"
#include "runtime/prefill_profile.hpp"
#include "runtime/q4_device.hpp"
#include "runtime/q8_device.hpp"
#include "runtime/qweight.hpp"
#include "runtime/vision_tower.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace faf {

struct Mistral5BlockInfo {
    char mixer = 'M';  // 'M' = GDP, '*' = DSA
    char ffn = 0;      // '-' = Dense, 'E' = MoE, 0 = none
    int state_idx = 0; // index into GDP states (if 'M') or DSA KV caches (if '*')
};

std::string describe_precision(kernels::AttnPrecision attn);  // "attention=bf16"

struct Mistral5Dims {
    int64_t d = 3072, n_blocks = 40, head_dim = 256, n_heads = 16, n_kv_heads = 1;
    int64_t hidden_dim = 12288, vocab = 262144, max_positions = 1048576;
    float norm_eps = 1e-5f, clamp_scale = 16.0f;

    int64_t dsa_topk = 2048, idx_heads = 4, idx_dim = 128;
    float dsa_norm_eps = 1e-6f;

    int64_t experts = 512, top_k = 10, exp_hidden = 4096, exp_latent = 768;
    float routed_scale = 3.16f;

    int64_t gdp_hk = 24, gdp_hv = 24, gdp_dk = 128, gdp_dv = 64, gdp_conv = 4, gdp_nh = 3;
    int64_t num_res = 3;
    float max_forget = 0.1f;

    std::string hybrid_layer_pattern;
    std::vector<Mistral5BlockInfo> blocks;
    int n_gdp = 0, n_dsa = 0;

    int64_t gdp_conv_c() const { return gdp_hk * gdp_dk + gdp_hk * gdp_nh * gdp_dk + gdp_hv * gdp_nh * gdp_dv; }
    int64_t gdp_o_dim() const { return gdp_hv * gdp_dv; }
    int64_t q_dim() const { return n_heads * head_dim; }
    int64_t kv_dim() const { return n_kv_heads * head_dim; }
};

class Mistral5Model {
public:
    Mistral5Model(const std::string &weights_path, kernels::Act act, bool allow_truncated = false,
                  const std::string &vision_path = "");

    const Mistral5Dims &dims() const { return dims_; }
    kernels::Act act() const { return act_; }
    const FafDevice &weights() const { return *w_; }
    bool truncated() const { return truncated_; }
    bool has_mtp() const { return has_mtp_; }
    bool has_vision() const { return vision_ != nullptr; }
    const PixtralVisionTower &vision() const {
        FAF_CHECK(vision_ != nullptr, "Mistral5Model::vision: no vision.faf loaded");
        return *vision_;
    }
    int32_t image_token_id() const { return image_token_id_; }

    struct Block {
        const float *attn_read_logit = nullptr;
        const float *attn_write_logit = nullptr;
        const float *attn_ret_logit = nullptr;
        const float *attn_norm = nullptr;

        // GDP ('M')
        QWeightView gdp_in_proj;
        const uint16_t *gdp_decay_beta = nullptr;
        const float *gdp_conv1d = nullptr;
        const float *gdp_A_log = nullptr;
        const float *gdp_dt_bias = nullptr;
        const float *gdp_o_norm = nullptr;
        QWeightView gdp_wo;

        // DSA ('*')
        QWeightView attn_qkv, attn_wo;
        const float *idx_q_norm_w = nullptr, *idx_q_norm_b = nullptr;
        QWeightView idx_wq_b;
        const uint16_t *idx_wk = nullptr;
        const float *idx_k_norm_w = nullptr, *idx_k_norm_b = nullptr;
        const float *idx_weights_proj = nullptr;

        // FFN ('-' or 'E')
        const float *ffn_read_logit = nullptr;
        const float *ffn_write_logit = nullptr;
        const float *ffn_ret_logit = nullptr;
        const float *ffn_norm = nullptr;

        // Dense ('-')
        QWeightView ffn_w1, ffn_w2;

        // MoE ('E')
        const float *moe_shortcut_read_logit = nullptr;
        const float *moe_shortcut_pre_norm = nullptr;
        const uint16_t *moe_gate = nullptr;
        const float *moe_router_bias = nullptr;
        QWeightView moe_down_proj;
        const float *moe_expert_norm = nullptr;
        QWeightView moe_up_proj;
        QWeightView shared_w1, shared_w2;
        Mxfp4DeviceView experts_w1, experts_w2;
        kernels::Ht3ExpertsView experts_ht3_w1, experts_ht3_w2;
        bool experts_is_ht3 = false;
    };

    struct MtpHead {
        QWeightView mtp_linear;
        const float *mtp_norm = nullptr;
        const float *mtp_norm_e = nullptr;
        const float *mtp_norm_h = nullptr;
        Block block;  // single-stream DSA + MoE (no wide_residual logits)
    };

    struct Head2S {
        DeviceBuffer<uint16_t> E_bf16;
        Q4Device P_q4;
        DeviceBuffer<int32_t> row_map;
        int64_t R = 0, V = 0;
        int64_t V_narrow = 0;  // the first rows, those a step scores unless its run is wide; V: all of them
        int32_t M_cand = 0, cap = 0;
        runtime::Head2SGuard guard{};
        size_t bytes = 0;
    };

    const Block &block(int64_t i) const { return blocks_.at(static_cast<size_t>(i)); }
    const uint16_t *embed() const { return embed_; }
    bool embed_is_q8() const { return embed_is_q8_; }
    const Q8DeviceView &embed_q8() const { return embed_q8_; }
    const float *readout_logit() const { return readout_logit_; }
    const float *final_norm() const { return final_norm_; }
    const QWeightView &lm_head() const { return lm_head_; }
    const MtpHead &mtp() const { return mtp_; }

    void make_draft_head(const std::vector<int32_t> &selected_rows);
    // narrow: how many of selected_rows a step scores unless its MtpDraftRun is wide (0: all).
    void make_draft_head_2s(const std::vector<uint16_t> &e_bf16, int64_t R, const std::vector<int32_t> &selected_rows,
                            int32_t M_cand, int32_t cap, int threads, int64_t narrow = 0);
    void make_lm_head_rabitq(const kernels::RabitqHeadConfig &cfg = {}, int threads = 16);

    const QWeightView &draft_head() const { return draft_head_.bits ? draft_head_ : lm_head_; }
    size_t draft_head_bytes() const { return draft_q8_bytes_; }
    const std::vector<int32_t> &compact_to_vocab() const { return compact_to_vocab_; }
    bool has_draft_head_2s() const { return draft_head_2s_.V > 0; }
    bool has_lm_head_rabitq() const { return lm_head_rabitq_.valid(); }
    const Head2S &draft_head_2s() const { return draft_head_2s_; }
    const kernels::RabitqHead &lm_head_rabitq() const { return lm_head_rabitq_; }
    size_t draft_head_2s_bytes() const { return draft_head_2s_.bytes; }
    size_t lm_head_rabitq_bytes() const { return lm_head_rabitq_.bytes; }
    void set_lora(const LoraAdapter &adapter);
    bool has_lm_head_lora() const { return lm_head_lora_.rank > 0; }
    bool has_lora() const { return lora_.has_any() || has_lm_head_lora(); }
    bool has_hidden_lora() const { return lora_.has_hidden(); }
    const LmHeadLoraDev &lm_head_lora() const { return lm_head_lora_; }
    const LoraDevice &lora() const { return lora_; }
    uint64_t lora_fingerprint() const { return lora_fp_ != 0 ? lora_fp_ : lm_head_lora_.fingerprint; }
    size_t lora_bytes() const { return lora_.bytes + lm_head_lora_.bytes; }

private:
    Mistral5Dims dims_;
    kernels::Act act_;
    bool truncated_ = false;
    bool has_mtp_ = false;
    std::unique_ptr<FafDevice> w_;
    std::vector<Block> blocks_;
    bool embed_is_q8_ = false;
    const uint16_t *embed_ = nullptr;
    Q8DeviceView embed_q8_{};
    const float *readout_logit_ = nullptr;
    const float *final_norm_ = nullptr;
    QWeightView lm_head_;
    MtpHead mtp_;
    std::unique_ptr<Q8Device> draft_q8_;
    size_t draft_q8_bytes_ = 0;
    QWeightView draft_head_;
    std::vector<int32_t> compact_to_vocab_;
    Head2S draft_head_2s_;
    kernels::RabitqHead lm_head_rabitq_;
    LmHeadLoraDev lm_head_lora_;
    LoraDevice lora_;
    uint64_t lora_fp_ = 0;
    std::unique_ptr<PixtralVisionTower> vision_;
    int32_t image_token_id_ = 10;
};

struct Mistral5Snapshot {
    int64_t pos = 0;
    int64_t mtp_pos = 0;
    uint64_t reset_epoch = 0;
    std::vector<std::vector<uint8_t>> gdp_conv_states;
    std::vector<std::vector<float>> gdp_s_states;
    std::vector<std::vector<uint8_t>> kv8_tails;
    std::vector<uint8_t> last_h;
};

class Mistral5Session {
public:
    static constexpr bool kHasRot6 = true;
    Mistral5Session(const Mistral5Model &model, int64_t capacity, int64_t max_chunk, int64_t n_seqs = 1,
                    bool use_mtp = true, int64_t pool_capacity = 0, KvFormat kv = KvFormat::Act);
    ~Mistral5Session();
    Mistral5Session(const Mistral5Session &) = delete;
    Mistral5Session &operator=(const Mistral5Session &) = delete;

    int64_t capacity() const { return cap_; }
    int64_t max_tokens() const { return max_chunk_; }
    KvFormat kv_format() const { return kv_format_; }
    bool kv_q8() const { return kv_format_ == KvFormat::Q8; }
    int64_t pos(int seq = 0) const;
    void reset(int seq = 0);
    void reset_all();

    Mistral5Snapshot make_snapshot(int seq = 0) const;
    void save_snapshot(Mistral5Snapshot &snap, int seq = 0) const;
    bool can_restore_snapshot(const Mistral5Snapshot &snap, int seq = 0) const;
    void restore_snapshot(const Mistral5Snapshot &snap, int seq = 0);

    size_t state_bytes(int64_t n, int64_t from = 0) const;
    void export_state(int seq, const Mistral5Snapshot &snap, uint8_t *out, size_t bytes, int64_t from = 0) const;
    void import_state(int seq, const uint8_t *in, size_t bytes, int64_t n, int64_t from = 0);

    int64_t kv_pool_free_pages() const { return kv_pool_ ? kv_pool_->free_pages() : 0; }
    int64_t kv_pool_total_pages() const { return kv_pool_ ? kv_pool_->total_pages() : 0; }
    bool kv_tail_page_shared(int seq = 0) const;
    int64_t kv_private_pages(int seq = 0) const;
    int64_t probe_shared_prefix(const std::vector<int32_t> &tokens, int64_t max_tokens) const;
    bool publish_shared_prefix(int seq, const std::vector<int32_t> &tokens, int64_t pos);
    bool restore_shared_prefix(int seq, const std::vector<int32_t> &tokens, int64_t n_pages);

    static constexpr int64_t kMaxVerifyRows = 32;

    // The next forward pauses `pauses` times, spread evenly over its blocks, and calls hook each time (serve/engine.hpp,
    // LmBackend::pause_next_prefill). Until hook returns, the other sequences may use the session for anything but a
    // forward of more than kPauseRows rows. Only a text prefill pauses, and only in a session of several sequences.
    static constexpr int64_t kPauseChunk = 2048, kPauseRows = 1024;
    void pause_next_prefill(int64_t pauses, std::function<void()> hook) { pause_next_ = {pauses, std::move(hook)}; }
    // For tests: overwrites every buffer that a forward may use as scratch.
    void poison_scratch();

    struct Candidates {
        int64_t rows = 0;
        std::vector<kernels::LogitCand> cand;
        std::vector<uint32_t> nan;
        // The 2-stage head's exact shortlist (want_candidates(..., shortlist = true) and the head ran): per row
        // sl_cap slots, sl_cnt[r] of them real - unsorted exact logits of the gathered ids. sl_cap == 0: none (the
        // forward took the full-row head: masks, logit bias, FP32, or lm-head-2stage off).
        int64_t sl_cap = 0;
        std::vector<float> sl_v;
        std::vector<int32_t> sl_id;
        std::vector<int32_t> sl_cnt;
        std::vector<float> sl_u_miss;  // populated by Split-RaBitQ (preview_cutoff = u_miss, preview_margin = 0)
        bool sl_has_guard = false;
    };

    struct MtpTop2 {
        int32_t best = 0;
        float best_v = 0.0f, second_v = 0.0f;
        bool nan = false;
        float p_top1 = 0.0f;
    };

    struct MtpCands {
        int32_t best = 0;
        float best_v = 0.0f, second_v = 0.0f;
        bool nan = false;
        float p_top1 = 0.0f;
        int32_t id[kernels::kLogitCands]{};
        float v[kernels::kLogitCands]{};
    };

    void want_candidates(int64_t n_valid, const uint32_t *mask_bits = nullptr, int64_t mask_rows = 0,
                         int64_t mask_words = 0, const kernels::LogitBiasEntry *bias = nullptr, int64_t bias_n = 0,
                         bool shortlist = false, int32_t rq_k_thr = 1, float rq_margin = 0.0f,
                         int32_t rq_seed_clamp_k = 0);
    const Candidates &candidates() const { return cands_; }
    // The full logits rows [n_logits, vocab] of the last forward's logits rows, from the final hidden states it left
    // (nothing else may run on the session in between): the exact fallback for a candidate forward whose rows turn
    // out not to hold everything a request can draw. Unmasked, unbiased (the caller applies those, as for full rows).
    std::vector<float> last_full_logits();
    std::vector<float> last_full_logits_slice(int64_t at, int64_t rows);
    std::vector<float> last_full_logits_indices(const std::vector<int64_t> &indices);

    // Forward tokens for sequence `seq` at its current pos(), returning last `n_logits` rows [n_logits, vocab] F32
    // (or empty when `want_candidates` was called, populating `candidates()`).
    std::vector<float> forward(const std::vector<int32_t> &ids, int64_t n_logits = 1, int seq = 0);
    void set_ablit(const AblitSpec &spec);
    void clear_ablit();
    void set_ablit_enabled(bool enabled) { ablit_enabled_ = enabled && ablit_.has_value(); }
    bool has_ablit() const { return ablit_.has_value(); }
    bool ablit_active() const { return ablit_enabled_ && ablit_.has_value(); }
    void set_precision(kernels::AttnPrecision attn);
    kernels::AttnPrecision attention_precision() const { return attn_precision_; }

    // Optional calibration capture hook fired per MoE block after moe_down_proj & router top-k.
    using MoeLatHook =
        std::function<void(int64_t block_idx, const void *moe_lat, const int32_t *moe_ids, int64_t T, hipStream_t)>;
    void set_moe_lat_hook(MoeLatHook hook) { moe_lat_hook_ = std::move(hook); }

    std::vector<float> forward_image(const std::vector<int32_t> &ids, const ImageInput &image,
                                     int64_t n_logits = 1, int seq = 0);
    // Extract last-token mean-3-stream residual after each block (40 vectors of [d] F32) for refusal extraction.
    std::vector<std::vector<float>> forward_last_residuals(const std::vector<int32_t> &ids, int seq = 0);

    struct VisionStats {
        int64_t images = 0, patches = 0, merged = 0, total_ns = 0, max_ns = 0;
    };
    const void *last_hidden_buffer() const { return x_buf_.get(); }
    VisionStats vision_stats() const {
        return {vision_images_.load(), vision_patches_.load(), vision_merged_.load(), vision_ns_.load(),
                vision_max_ns_.load()};
    }

    struct BatchRun {
        int seq;
        std::span<const int32_t> ids;
    };
    struct KeepRun {
        int seq;
        int64_t rows;
        bool drop;
    };
    struct MtpDraftRun {
        int seq;
        int32_t token_id;
        int64_t step;
        float inv_T;
        int64_t n_valid;
        bool wide = false;  // score every row of the two-stage draft head, not only its first V_narrow
    };

    // Runs occupy contiguous rows in request order. Resolve each sequence before reusing it
    // for an ordinary forward, and every member before starting the next verify.
    std::vector<float> forward_batch_verify(std::span<const BatchRun> runs);
    void keep_verify_batch(std::span<const KeepRun> runs);
    std::vector<MtpTop2> forward_mtp_top2_batch(std::span<const MtpDraftRun> runs);
    std::vector<MtpCands> forward_mtp_cands_batch(std::span<const MtpDraftRun> runs);

    // Fast GPU-side verify rollback: forward_verify saves GDP states to spare buffers + GDP projections for partial keep.
    std::vector<float> forward_verify(const std::vector<int32_t> &ids, int64_t n_logits, int seq = 0);
    void keep_verify(int seq, int64_t rows);
    void drop_verify(int seq);

    // Single-step MTP draft forward using saved last_h and `token_id`, returning [vocab] F32 logits.
    std::vector<float> forward_mtp(int32_t token_id, int64_t step, int seq = 0);
    MtpTop2 forward_mtp_top2(int seq, int32_t token_id, int64_t step, float inv_T = 1.0f);
    MtpCands forward_mtp_cands(int seq, int32_t token_id, int64_t step, float inv_T = 1.0f, int64_t n_valid = 0);

    // Captures post-final_norm (and optional MTP post-mtp_norm) hidden states in BF16 for Act-PCA calibration.
    std::vector<uint16_t> capture_calibration_hidden_states(const std::vector<int32_t> &prompt_ids,
                                                          int mtp_probe_steps = 0);

private:
    struct GdpState {
        DeviceBuffer<uint8_t> conv;
        DeviceBuffer<float> s;
    };
    struct SeqState {
        int64_t pos = 0;
        int64_t mtp_pos = 0;
        std::vector<GdpState> gdp;
        std::vector<GdpState> gdp_spare;
        std::vector<DeviceBuffer<uint8_t>> kv8_tail;
        std::vector<DeviceBuffer<uint8_t>> kv8_tail_spare;
        std::vector<int32_t> block_table;
        DeviceBuffer<int32_t> dev_block_table;
        size_t synced_pages = 0;
        int64_t ensured_rows = 0;
        uint64_t reset_epoch = 1;
        int64_t imported_at = -1;
        hipStream_t copy_stream = nullptr;
        DeviceBuffer<uint8_t> last_h;
        DeviceBuffer<uint8_t> mtp_chain_h;
        DeviceBuffer<uint8_t> verify_next_h;
        bool verify_pending = false;
        int64_t verify_pos0 = 0;
        int64_t verify_row = 0;  // Base in the packed GDP, KV8 and hidden-state rollback buffers.
        int64_t verify_T = 0;
        std::vector<int32_t> verify_ids;
        int64_t mtp_step0_pos = -1;
        int32_t mtp_step0_tok = -1;
    };

    struct Segment {
        int seq;
        int64_t first, rows, pos;
    };
    using Segments = std::span<const Segment>;

    void ensure_rows_for_write(SeqState &st, int64_t write_start, int64_t write_end);
    void truncate_rows(SeqState &st, int64_t keep);
    std::vector<float> forward_impl(const std::vector<int32_t> &ids, int64_t n_logits, int seq, bool save_verify,
                                    const ImageInput *image = nullptr,
                                    std::vector<std::vector<float>> *out_block_residuals = nullptr, Segments runs = {});
    void run_block(Segments runs, int64_t b_idx, int64_t T, bool save_verify, bool mixer_x_ready = false,
                   const Mistral5Model::Block *next_block = nullptr, const Mistral5BlockInfo *next_info = nullptr);
    bool run_dsa_block(const Mistral5Model::Block &b, int dsa_layer_idx, Segments runs, const void *x_in, void *out,
                       int64_t T, bool x_rot_ready = false, bool save_verify = false);
    void run_dsa_attention(const Mistral5Model::Block &b, int dsa_layer_idx, const Segment &run, int64_t query0,
                           bool save_verify);
    void write_mtp_kv(const SeqState &st, const uint8_t *kv, int64_t T, int64_t pos0);
    void write_rot6(const SeqState &st, int dsa_layer_idx, const uint8_t *kv, int64_t ts, int64_t T, int64_t pos0);
    void pause_prefill(const std::function<void()> &hook);
    void sync_and_check(const char *what);
    void resolve_verify(SeqState &st, int64_t rows);
    void catch_up_mtp(std::span<const KeepRun> runs);
    void run_mtp_batch(std::span<const MtpDraftRun> runs);
    void pick_mtp_batch(std::span<const MtpDraftRun> runs, std::span<MtpTop2> picks, std::span<MtpCands> cands);
    class RoutedFork;
    bool moe_routed_step(const Mistral5Model::Block &b, const void *s_in, int64_t T, int step);
    void run_moe_routed(const Mistral5Model::Block &b, const void *s_in, int64_t T);
    void run_moe_ffn(const Mistral5Model::Block &b, const void *s_in, const void *f_in, void *out, int64_t T,
                     bool shared_from_rot = false, bool routed_already_run = false);
    void run_linear(const void *x, const QWeightView &w, void *y, int64_t M, kernels::Act out_act);
    void run_embedding_lookup(const int32_t *ids, int64_t n, void *out, int64_t copies = 1, int64_t out_ts = 0);
    void run_mtp_body(int seq, int32_t token_id, int64_t step);
    void ensure_draft2s_ws(int64_t max_T, int64_t max_V, int64_t max_R, int32_t max_cap);
    void ensure_cand_ws(int64_t rows, int64_t n_valid);

    const Mistral5Model &model_;
    int64_t cap_ = 0, max_chunk_ = 0, n_seqs_ = 1, elem_bytes_ = 2;
    bool use_mtp_ = false;
    KvFormat kv_format_ = KvFormat::Act;
    kernels::AttnPrecision attn_precision_ = kernels::AttnPrecision::Exact;
    bool overlap_launches_ = false;  // FAF_M5_OVERLAP=1
    bool batch_replay_ = true;  // FAF_M5_BATCH_REPLAY=0 disables
    int64_t scores_batch_ = 64, max_logits_rows_ = 16;
    std::vector<int64_t> gdp_state_to_block_;
    hipStream_t stream_ = nullptr;
    hipStream_t routed_stream_ = nullptr;  // only with FAF_M5_PREFILL_OVERLAP=1, see RoutedFork
    hipEvent_t routed_start_ev_ = nullptr, routed_done_ev_ = nullptr;
    std::unique_ptr<runtime::KvPagePool> kv_pool_;
    runtime::GdnBranchCache branch_cache_;
    std::vector<SeqState> seqs_;

    // Shared scratch buffers
    kernels::Ht4Scratch ht4_sc_;
    kernels::Ht3MoeScratch moe_ht3_sc_;
    bool ht4_x_packed_ = false;
    DeviceBuffer<uint8_t> streams_, x_buf_, mixer_out_, routed_out_, ffn_out_, s_in_buf_;
    DeviceBuffer<uint8_t> gdp_proj_, gdp_qkv_, gdp_db_, gdp_out_, gdp_normed_;
    DeviceBuffer<float> gdp_beta_, gdp_g_;
    std::vector<DeviceBuffer<uint8_t>> verify_gdp_proj_, verify_gdp_db_, verify_dsa_kv_;
    DeviceBuffer<uint8_t> verify_h_post_;
    DeviceBuffer<uint8_t> kv_stage_;  // a BF16 copy of the quantized rows for prefill kernels, K then V
    DeviceBuffer<uint32_t> kv_err_;  // of the quantized formats, 3 words a layer
    DeviceBuffer<uint8_t> dsa_qkv_, dsa_q_, dsa_ao_;
    DeviceBuffer<uint8_t> idx_q_in_, idx_q_, idx_k_;
    DeviceBuffer<float> idx_w_;
    DeviceBuffer<uint16_t> idx_scores_;
    DeviceBuffer<int32_t> idx_topk_;
    DeviceBuffer<uint8_t> idx_topk_ws_;
    DeviceBuffer<float> dsa_split_ws_;
    bool dsa_tiled_ = false;  // FAF_DSA_TILED=1
    DeviceBuffer<uint8_t> ffn_mid_;
    DeviceBuffer<float> moe_logits_, moe_weights_, moe_partial_;
    DeviceBuffer<int32_t> moe_ids_;
    DeviceBuffer<uint8_t> moe_lat_, moe_h_, moe_e_acc_, moe_ws_, shared_lora_h_;
    DeviceBuffer<uint32_t> moe_err_;
    DeviceBuffer<uint8_t> mtp_emb_batch_, mtp_h_batch_, mtp_cat_batch_;
    DeviceBuffer<uint16_t> x_packed_;
    DeviceBuffer<uint16_t> expand_ws_;
    DeviceBuffer<float> logits_buf_;
    DeviceBuffer<int32_t> ids_dev_;
    DeviceBuffer<kernels::EmbeddingError> emb_err_;
    // Take the place of streams_ and ids_dev_ while a prefill is paused. Everything else that a prefill needs after a
    // block is per sequence or is written again before it is read.
    DeviceBuffer<uint8_t> pause_streams_;
    DeviceBuffer<int32_t> pause_ids_;
    std::pair<int64_t, std::function<void()>> pause_next_;
    bool paused_ = false;

    // GPU candidate & MTP pick reduction buffers
    bool want_cands_ = false;
    bool want_shortlist_ = false;
    int32_t rq_k_thr_ = 1;
    int32_t rq_seed_clamp_k_ = 0;
    float rq_margin_ = 0.0f;
    DeviceBuffer<uint8_t> gather_lm_src_;
    PinnedHostBuffer sl_pin_;
    const uint8_t *last_lm_in_ = nullptr;  // First projected row in x_buf_ or verify_h_post_ for exact fallback.
    int64_t last_n_logits_ = 0;
    int64_t cand_n_valid_ = 0;
    const uint32_t *mask_bits_host_ = nullptr;
    int64_t mask_rows_ = 0, mask_words_ = 0;
    std::vector<kernels::LogitBiasEntry> bias_host_;
    Candidates cands_;
    DeviceBuffer<uint8_t> cand_dev_, cand_ws_, draft2s_ws_, rabitq_ws_;
    DeviceBuffer<float> rabitq_umiss_dev_;
    size_t cand_ws_bytes_ = 0, draft2s_ws_bytes_ = 0, rabitq_ws_bytes_ = 0;
    DeviceBuffer<uint32_t> mask_dev_;
    DeviceBuffer<kernels::LogitBiasEntry> bias_dev_;
    DeviceBuffer<kernels::MtpPick> mtp_pick_dev_;
    DeviceBuffer<float> inv_T_dev_;
    DeviceBuffer<uint32_t> zero_err_;
    PixtralVisionScratch pixtral_scratch_;
    std::atomic<int64_t> vision_images_{0}, vision_patches_{0}, vision_merged_{0}, vision_ns_{0}, vision_max_ns_{0};
    struct AblitState {
        int64_t rank = 1;
        bool per_layer = false;
        bool positive_only = false;
        std::vector<float> attn_w;
        std::vector<float> mlp_w;
        DeviceBuffer<float> r;
    };
    std::optional<AblitState> ablit_;
    bool ablit_enabled_ = false;
    MoeLatHook moe_lat_hook_;
    int64_t cur_block_idx_ = -1;
    DeviceBuffer<float> lora_z_, routed_lora_z_;
    std::vector<int64_t> block_mixer_sub_;
    std::vector<int64_t> block_ffn_sub_;
    void apply_lm_head_lora(const void *lm_in, float *logits_dev, int64_t rows);
    PrefillProfiler prof_;
};

}  // namespace faf
