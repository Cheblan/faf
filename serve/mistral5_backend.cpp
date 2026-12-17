#include "serve/mistral5_backend.hpp"

#include "common/check.hpp"

#include <cmath>
#include <cstdio>

namespace strix {

Mistral5Backend::Mistral5Backend(const Mistral5Model &model, int64_t capacity, int64_t chunk, bool use_mtp,
                                 int64_t n_seqs)
    : model_(model), n_seqs_(n_seqs), mtp_(use_mtp && model.has_mtp()) {
    session_ = std::make_unique<Mistral5Session>(model_, capacity, chunk, n_seqs_);
    snapshots_.resize(static_cast<size_t>(n_seqs_));
    snap_valid_.resize(static_cast<size_t>(n_seqs_));
    verify_ids_per_seq_.resize(static_cast<size_t>(n_seqs_));
    for (int64_t s = 0; s < n_seqs_; ++s) {
        snapshots_[static_cast<size_t>(s)].reserve(4);
        snap_valid_[static_cast<size_t>(s)].assign(4, false);
        for (int i = 0; i < 4; ++i) {
            snapshots_[static_cast<size_t>(s)].push_back(session_->make_snapshot(static_cast<int>(s)));
        }
    }
}

void Mistral5Backend::reset() {
    session_->reset_all();
    for (auto &sv : snap_valid_) std::fill(sv.begin(), sv.end(), false);
    for (auto &vi : verify_ids_per_seq_) vi.clear();
}

void Mistral5Backend::reset(int seq) {
    check_seq(seq, "reset");
    session_->reset(seq);
    auto &sv = snap_valid_[static_cast<size_t>(seq)];
    std::fill(sv.begin(), sv.end(), false);
    verify_ids_per_seq_[static_cast<size_t>(seq)].clear();
}

LogitRows Mistral5Backend::forward_rows(int seq, const std::vector<int32_t> &ids, int64_t n_logits, bool cands,
                                        int64_t n_valid, const LogitMasks *masks) {
    check_seq(seq, "forward_rows");
    (void)cands, (void)n_valid;
    LogitRows l = LogitRows::from_full(session_->forward(ids, n_logits, seq), logits_row());
    if (masks != nullptr) apply_masks(l, *masks);
    return l;
}

Top2 Mistral5Backend::forward_mtp_top2(int seq, int32_t token_id, int64_t step, float inv_T) {
    check_seq(seq, "forward_mtp_top2");
    const std::vector<float> ml = session_->forward_mtp(token_id, step, seq);
    Top2 t = top2(ml.data(), static_cast<int64_t>(ml.size()));
    if (!t.nan) {
        const float eff_inv_T = (inv_T > 0.0f && std::isfinite(inv_T)) ? inv_T : 1.0f;
        double sum_exp = 0.0;
        for (float v : ml) {
            const float diff = (v == t.best_v) ? 0.0f : (v - t.best_v) * eff_inv_T;
            if (std::isfinite(diff)) sum_exp += std::exp(static_cast<double>(diff));
        }
        if (sum_exp > 0.0 && std::isfinite(sum_exp)) t.p_top1 = static_cast<float>(1.0 / sum_exp);
    }
    return t;
}

std::vector<LogitRows> Mistral5Backend::verify_batch(const std::vector<VerifyRun> &runs, bool cands, int64_t n_valid) {
    std::vector<LogitRows> out;
    out.reserve(runs.size());
    for (const auto &r : runs) {
        check_seq(r.seq, "verify_batch");
        save_snapshot(r.seq, kDraftSlot);
        verify_ids_per_seq_[static_cast<size_t>(r.seq)] = r.ids;
        out.push_back(forward_rows(r.seq, r.ids, static_cast<int64_t>(r.ids.size()), cands, n_valid, r.masks));
    }
    return out;
}

void Mistral5Backend::keep_verify(int seq, int64_t rows, int32_t carry) {
    check_seq(seq, "keep_verify");
    (void)carry;
    auto &vids = verify_ids_per_seq_[static_cast<size_t>(seq)];
    STRIX_CHECK(rows >= 1 && rows <= static_cast<int64_t>(vids.size()), "Mistral5Backend::keep_verify: invalid rows=",
                rows);
    if (rows < static_cast<int64_t>(vids.size())) {
        restore_snapshot(seq, kDraftSlot);
        std::vector<int32_t> keep(vids.begin(), vids.begin() + rows);
        session_->forward(keep, 0, seq);
    }
    vids.clear();
}

void Mistral5Backend::drop_verify(int seq) {
    check_seq(seq, "drop_verify");
    restore_snapshot(seq, kDraftSlot);
    verify_ids_per_seq_[static_cast<size_t>(seq)].clear();
}

void Mistral5Backend::save_snapshot(int seq, int slot) {
    check_seq(seq, "save_snapshot");
    STRIX_CHECK(slot >= 0 && slot < 4, "Mistral5Backend: invalid snapshot slot ", slot);
    session_->save_snapshot(snapshots_[static_cast<size_t>(seq)][static_cast<size_t>(slot)], seq);
    snap_valid_[static_cast<size_t>(seq)][static_cast<size_t>(slot)] = true;
}

int64_t Mistral5Backend::snapshot_pos(int seq, int slot) const {
    check_seq(seq, "snapshot_pos");
    if (slot < 0 || slot >= 4 || !snap_valid_[static_cast<size_t>(seq)][static_cast<size_t>(slot)]) return -1;
    return snapshots_[static_cast<size_t>(seq)][static_cast<size_t>(slot)].pos;
}

bool Mistral5Backend::can_restore_snapshot(int seq, int slot) const {
    check_seq(seq, "can_restore_snapshot");
    return slot >= 0 && slot < 4 && snap_valid_[static_cast<size_t>(seq)][static_cast<size_t>(slot)];
}

void Mistral5Backend::restore_snapshot(int seq, int slot) {
    check_seq(seq, "restore_snapshot");
    STRIX_CHECK(can_restore_snapshot(seq, slot), "Mistral5Backend: cannot restore slot ", slot);
    session_->restore_snapshot(snapshots_[static_cast<size_t>(seq)][static_cast<size_t>(slot)], seq);
}

void Mistral5Backend::export_snapshot(int slot, HostBuffer &out, int64_t from) {
    (void)slot, (void)out, (void)from;
    STRIX_FAIL("Mistral5Backend: prompt cache export_snapshot not implemented yet");
}

void Mistral5Backend::import_state(const HostBuffer &state, int64_t n, int64_t from) {
    (void)state, (void)n, (void)from;
    STRIX_FAIL("Mistral5Backend: prompt cache import_state not implemented yet");
}

std::string Mistral5Backend::describe() const {
    char buf[192];
    std::snprintf(buf, sizeof buf, "Mistral5Backend (%lld blocks, %lld seqs, cap=%lld, mtp=%s)",
                  (long long)model_.dims().n_blocks, (long long)n_seqs_, (long long)capacity(), mtp_ ? "on" : "off");
    return buf;
}

}  // namespace strix
