#pragma once

// LmBackend wrapping Mistral5Model / Mistral5Session / Mistral5Snapshot.

#include "runtime/mistral5.hpp"
#include "serve/engine.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strix {

class Mistral5Backend : public LmBackend {
public:
    Mistral5Backend(const Mistral5Model &model, int64_t capacity, int64_t chunk, bool use_mtp = true,
                    int64_t n_seqs = 1);

    Mistral5Session &session() { return *session_; }
    void set_draft_vocab_filter(std::string f) { draft_vocab_filter_ = std::move(f); }

    int64_t capacity() const override { return session_->capacity(); }
    int64_t max_chunk() const override { return session_->max_tokens(); }
    int64_t logits_row() const override { return model_.dims().vocab; }
    int64_t max_positions() const override { return model_.dims().max_positions; }
    int n_seqs() const override { return static_cast<int>(n_seqs_); }

    int64_t pos() const override { return session_->pos(0); }
    int64_t pos(int seq) const override {
        check_seq(seq, "pos");
        return session_->pos(seq);
    }

    void reset() override;
    void reset(int seq) override;

    std::vector<float> forward(const std::vector<int32_t> &ids, bool want_logits) override {
        return session_->forward(ids, want_logits ? 1 : 0, 0);
    }
    std::vector<float> forward(const std::vector<int32_t> &ids, int64_t n_logits) override {
        return session_->forward(ids, n_logits, 0);
    }

    LogitRows forward_rows(const std::vector<int32_t> &ids, int64_t n_logits, bool cands, int64_t n_valid,
                           const LogitMasks *masks = nullptr) override {
        return forward_rows(0, ids, n_logits, cands, n_valid, masks);
    }
    LogitRows forward_rows(int seq, const std::vector<int32_t> &ids, int64_t n_logits, bool cands, int64_t n_valid,
                           const LogitMasks *masks = nullptr) override;

    bool has_mtp() const override { return mtp_; }
    float mtp_draft_step_ms() const override { return 2.5f; }
    std::vector<float> forward_mtp(int32_t token_id, int64_t step) override {
        return session_->forward_mtp(token_id, step, 0);
    }
    Top2 forward_mtp_top2(int32_t token_id, int64_t step, float inv_T = 1.0f) override {
        return forward_mtp_top2(0, token_id, step, inv_T);
    }
    Top2 forward_mtp_top2(int seq, int32_t token_id, int64_t step, float inv_T = 1.0f) override;
    bool supports_draft_cands() const override { return mtp_; }
    MtpDraftCands forward_mtp_cands(int32_t token_id, int64_t step, float inv_T = 1.0f,
                                    int64_t n_valid = 0) override {
        return forward_mtp_cands(0, token_id, step, inv_T, n_valid);
    }
    MtpDraftCands forward_mtp_cands(int seq, int32_t token_id, int64_t step, float inv_T = 1.0f,
                                    int64_t n_valid = 0) override;

    std::vector<LogitRows> verify_batch(const std::vector<VerifyRun> &runs, bool cands, int64_t n_valid) override;
    void keep_verify(int seq, int64_t rows, int32_t carry) override;
    void drop_verify(int seq) override;

    void save_snapshot(int slot) override { save_snapshot(0, slot); }
    void save_snapshot(int seq, int slot) override;
    int64_t snapshot_pos(int slot) const override { return snapshot_pos(0, slot); }
    int64_t snapshot_pos(int seq, int slot) const override;
    bool can_restore_snapshot(int slot) const override { return can_restore_snapshot(0, slot); }
    bool can_restore_snapshot(int seq, int slot) const override;
    void restore_snapshot(int slot) override { restore_snapshot(0, slot); }
    void restore_snapshot(int seq, int slot) override;

    void export_snapshot(int slot, HostBuffer &out, int64_t from = 0) override;
    uint64_t snapshot_bytes(int slot, int64_t from = 0) const override {
        (void)slot, (void)from;
        return 0;
    }
    void import_state(const HostBuffer &state, int64_t n, int64_t from = 0) override;
    std::string state_fingerprint() const override { return "mistral5-v2-gdp-hvd"; }

    std::string describe() const override;

private:
    LogitRows candidate_rows(int64_t rows) const;
    void prepare_candidates(int64_t n_valid, const LogitMasks *masks, int64_t n_logits);

    const Mistral5Model &model_;
    int64_t n_seqs_ = 1;
    bool mtp_ = false;
    std::string draft_vocab_filter_;
    std::unique_ptr<Mistral5Session> session_;
    std::vector<std::vector<Mistral5Snapshot>> snapshots_;
    std::vector<std::vector<bool>> snap_valid_;
    std::vector<std::vector<int32_t>> verify_ids_per_seq_;
};

}  // namespace strix
