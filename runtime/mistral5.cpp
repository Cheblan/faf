#include "runtime/mistral5.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/gdp.hpp"
#include "kernels/linear.hpp"
#include "kernels/linear_q8.hpp"
#include "kernels/linear_wmma.hpp"
#include "kernels/mistral5_ops.hpp"
#include "kernels/moe_grouped.hpp"
#include "kernels/moe_mxfp4.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace strix {

using namespace kernels;

namespace {

int64_t meta_i64(const FafFile &f, const char *key, int64_t def = -1) {
    auto it = f.meta().find(key);
    if (it == f.meta().end()) {
        STRIX_CHECK(def >= 0, "mistral5: missing metadata '", key, "'");
        return def;
    }
    return std::stoll(it->second);
}

float meta_f32(const FafFile &f, const char *key) {
    auto it = f.meta().find(key);
    STRIX_CHECK(it != f.meta().end(), "mistral5: missing metadata '", key, "'");
    return std::stof(it->second);
}

}  // namespace

Mistral5Model::Mistral5Model(const std::string &weights_path, Act act, bool allow_truncated,
                             WeightPlacement placement)
    : act_(act) {
    w_ = std::make_unique<FafDevice>(weights_path, 8, placement);
    const FafFile &f = w_->file();
    STRIX_CHECK(f.meta().count("arch") && f.meta("arch") == "mistral5", "Mistral5Model: expected arch='mistral5'");
    truncated_ = f.meta().count("truncated") && f.meta("truncated") == "1";
    STRIX_CHECK(!truncated_ || allow_truncated, "Mistral5Model: truncated weights require allow_truncated=true");

    dims_.d = meta_i64(f, "dim");
    dims_.n_blocks = meta_i64(f, "n_blocks");
    dims_.hybrid_layer_pattern = f.meta("hybrid_layer_pattern");
    dims_.head_dim = meta_i64(f, "head_dim");
    dims_.n_heads = meta_i64(f, "n_heads");
    dims_.n_kv_heads = meta_i64(f, "n_kv_heads");
    dims_.hidden_dim = meta_i64(f, "hidden_dim");
    dims_.vocab = meta_i64(f, "vocab_size");
    dims_.norm_eps = meta_f32(f, "norm_eps");
    dims_.max_positions = meta_i64(f, "max_position_embeddings");
    dims_.clamp_scale = meta_f32(f, "squared_relu_tanh_clamp_scale");

    dims_.dsa_topk = meta_i64(f, "dsa_topk");
    dims_.idx_heads = meta_i64(f, "dsa_n_heads");
    dims_.idx_dim = meta_i64(f, "dsa_head_dim");
    dims_.dsa_norm_eps = meta_f32(f, "dsa_norm_eps");

    dims_.experts = meta_i64(f, "moe_num_experts");
    dims_.top_k = meta_i64(f, "moe_top_k");
    dims_.routed_scale = meta_f32(f, "moe_routed_scale");
    dims_.exp_hidden = meta_i64(f, "moe_expert_hidden_dim");
    dims_.exp_latent = meta_i64(f, "moe_expert_latent_dim");

    dims_.gdp_hk = meta_i64(f, "gdp_n_qk_heads");
    dims_.gdp_hv = meta_i64(f, "gdp_n_v_heads");
    dims_.gdp_dk = meta_i64(f, "gdp_qk_head_dim");
    dims_.gdp_dv = meta_i64(f, "gdp_v_head_dim");
    dims_.gdp_conv = meta_i64(f, "gdp_conv_kernel_size");
    dims_.gdp_nh = meta_i64(f, "gdp_num_householder");

    dims_.num_res = meta_i64(f, "wide_residual_num_residuals");
    dims_.max_forget = meta_f32(f, "wide_residual_max_forget");

    const std::string &pat = dims_.hybrid_layer_pattern;
    for (size_t i = 0; i < pat.size() && static_cast<int64_t>(dims_.blocks.size()) < dims_.n_blocks;) {
        Mistral5BlockInfo bi;
        bi.mixer = pat[i];
        STRIX_CHECK(bi.mixer == 'M' || bi.mixer == '*', "mistral5: invalid pattern char");
        bi.state_idx = (bi.mixer == 'M') ? dims_.n_gdp++ : dims_.n_dsa++;
        if (i + 1 < pat.size() && (pat[i + 1] == '-' || pat[i + 1] == 'E')) {
            bi.ffn = pat[i + 1];
            i += 2;
        } else {
            i += 1;
        }
        dims_.blocks.push_back(bi);
    }
    STRIX_CHECK(static_cast<int64_t>(dims_.blocks.size()) == dims_.n_blocks, "mistral5: block count mismatch");

    embed_ = w_->bf16("tok_embeddings.weight", {dims_.vocab, dims_.d});
    readout_logit_ = w_->f32("wide_residual_readout.read_logit", {dims_.num_res});
    final_norm_ = w_->f32("norm.weight", {dims_.d});
    lm_head_ = w_->qw("lm_head.weight", {dims_.vocab, dims_.d});

    const int64_t q_dim = dims_.q_dim(), kv_dim = dims_.kv_dim();
    const int64_t gdp_conv_c = dims_.gdp_conv_c(), gdp_o_dim = dims_.gdp_o_dim();

    auto load_dsa = [&](Block &b, const std::string &bp) {
        b.attn_qkv = w_->qw(bp + "attn_qkv", {q_dim + 2 * kv_dim, dims_.d});
        b.attn_wo = w_->qw(bp + "attn_wo", {dims_.d, q_dim});
        b.idx_q_norm_w = w_->f32(bp + "idx_q_norm_w", {dims_.d});
        b.idx_q_norm_b = w_->f32(bp + "idx_q_norm_b", {dims_.d});
        b.idx_wq_b = w_->qw(bp + "idx_wq_b", {dims_.idx_heads * dims_.idx_dim, dims_.d});
        b.idx_wk = w_->bf16(bp + "idx_wk", {dims_.idx_dim, dims_.d});
        b.idx_k_norm_w = w_->f32(bp + "idx_k_norm_w", {dims_.idx_dim});
        b.idx_k_norm_b = w_->f32(bp + "idx_k_norm_b", {dims_.idx_dim});
        b.idx_weights_proj = w_->f32(bp + "idx_weights_proj", {dims_.idx_heads, dims_.d});
    };

    auto load_moe = [&](Block &b, const std::string &bp, bool has_shortcut_logit) {
        if (has_shortcut_logit) {
            b.moe_shortcut_read_logit = w_->f32(bp + "moe_shortcut_read_logit", {dims_.num_res});
        }
        b.moe_shortcut_pre_norm = w_->f32(bp + "moe_shortcut_pre_norm", {dims_.d});
        b.moe_gate = w_->bf16(bp + "moe_gate", {dims_.experts, dims_.d});
        b.moe_router_bias = w_->f32(bp + "moe_router_bias", {dims_.experts});
        b.moe_down_proj = w_->qw(bp + "moe_down_proj", {dims_.exp_latent, dims_.d});
        b.moe_expert_norm = w_->f32(bp + "moe_expert_norm", {dims_.exp_latent});
        b.moe_up_proj = w_->qw(bp + "moe_up_proj", {dims_.d, dims_.exp_latent});
        b.shared_w1 = w_->qw(bp + "shared_w1", {dims_.exp_hidden, dims_.d});
        b.shared_w2 = w_->qw(bp + "shared_w2", {dims_.d, dims_.exp_hidden});
        b.experts_w1 = w_->mxfp4(bp + "experts.w1", {dims_.experts * dims_.exp_hidden, dims_.exp_latent});
        b.experts_w2 = w_->mxfp4(bp + "experts.w2", {dims_.experts * dims_.exp_latent, dims_.exp_hidden});
    };

    blocks_.resize(static_cast<size_t>(dims_.n_blocks));
    for (int64_t i = 0; i < dims_.n_blocks; ++i) {
        Block &b = blocks_[static_cast<size_t>(i)];
        const Mistral5BlockInfo &bi = dims_.blocks[static_cast<size_t>(i)];
        const std::string bp = "blk." + std::to_string(i) + ".";

        b.attn_read_logit = w_->f32(bp + "attn_read_logit", {dims_.num_res});
        b.attn_write_logit = w_->f32(bp + "attn_write_logit", {dims_.num_res});
        b.attn_ret_logit = w_->f32(bp + "attn_ret_logit", {dims_.num_res});
        b.attn_norm = w_->f32(bp + "attn_norm", {dims_.d});

        if (bi.mixer == 'M') {
            b.gdp_in_proj = w_->qw(bp + "gdp_in_proj", {gdp_conv_c + gdp_o_dim, dims_.d});
            b.gdp_decay_beta = w_->bf16(bp + "gdp_decay_beta", {dims_.gdp_hv + dims_.gdp_hv * dims_.gdp_nh, dims_.d});
            b.gdp_conv1d = w_->f32(bp + "gdp_conv1d", {gdp_conv_c, dims_.gdp_conv});
            b.gdp_A_log = w_->f32(bp + "gdp_A_log", {dims_.gdp_hv});
            b.gdp_dt_bias = w_->f32(bp + "gdp_dt_bias", {dims_.gdp_hv});
            b.gdp_o_norm = w_->f32(bp + "gdp_o_norm", {gdp_o_dim});
            b.gdp_wo = w_->qw(bp + "gdp_wo", {dims_.d, gdp_o_dim});
        } else {
            load_dsa(b, bp);
        }

        if (bi.ffn == '-') {
            b.ffn_read_logit = w_->f32(bp + "ffn_read_logit", {dims_.num_res});
            b.ffn_write_logit = w_->f32(bp + "ffn_write_logit", {dims_.num_res});
            b.ffn_ret_logit = w_->f32(bp + "ffn_ret_logit", {dims_.num_res});
            b.ffn_norm = w_->f32(bp + "ffn_norm", {dims_.d});
            b.ffn_w1 = w_->qw(bp + "ffn_w1", {dims_.hidden_dim, dims_.d});
            b.ffn_w2 = w_->qw(bp + "ffn_w2", {dims_.d, dims_.hidden_dim});
        } else if (bi.ffn == 'E') {
            b.ffn_read_logit = w_->f32(bp + "ffn_read_logit", {dims_.num_res});
            b.ffn_write_logit = w_->f32(bp + "ffn_write_logit", {dims_.num_res});
            b.ffn_ret_logit = w_->f32(bp + "ffn_ret_logit", {dims_.num_res});
            b.ffn_norm = w_->f32(bp + "ffn_norm", {dims_.d});
            load_moe(b, bp, true);
        }
    }

    if (f.find("mtp.linear") != nullptr) {
        has_mtp_ = true;
        mtp_.mtp_linear = w_->qw("mtp.linear", {dims_.d, dims_.d * 2});
        mtp_.mtp_norm = w_->f32("mtp.norm", {dims_.d});
        mtp_.mtp_norm_e = w_->f32("mtp.norm_e", {dims_.d});
        mtp_.mtp_norm_h = w_->f32("mtp.norm_h", {dims_.d});
        mtp_.block.attn_norm = w_->f32("mtp.0.attn_norm", {dims_.d});
        load_dsa(mtp_.block, "mtp.0.");
        mtp_.block.ffn_norm = w_->f32("mtp.0.ffn_norm", {dims_.d});
        load_moe(mtp_.block, "mtp.0.", false);
    }
}

Mistral5Session::Mistral5Session(const Mistral5Model &model, int64_t capacity, int64_t max_chunk, int64_t n_seqs)
    : model_(model), cap_(capacity), max_chunk_(max_chunk), n_seqs_(n_seqs),
      elem_bytes_(model.act() == Act::BF16 ? 2 : 4) {
    STRIX_CHECK(cap_ > 0 && max_chunk_ > 0 && n_seqs_ >= 1, "Mistral5Session: invalid dims");
    STRIX_HIP_CHECK(hipStreamCreate(&stream_), "Mistral5Session stream");

    const auto &dm = model_.dims();
    scores_batch_ = std::min<int64_t>(max_chunk_, 64);

    auto alloc_act = [&](int64_t elems, const char *name) {
        return DeviceBuffer<uint8_t>(static_cast<size_t>(elems) * elem_bytes_, name);
    };

    seqs_.resize(static_cast<size_t>(n_seqs_));
    for (int64_t s = 0; s < n_seqs_; ++s) {
        SeqState &st = seqs_[static_cast<size_t>(s)];
        st.gdp.reserve(dm.n_gdp);
        for (int g = 0; g < dm.n_gdp; ++g) {
            GdpState gs;
            gs.conv = alloc_act((dm.gdp_conv - 1) * dm.gdp_conv_c(), "gdp_conv");
            gs.s = DeviceBuffer<float>(static_cast<size_t>(dm.gdp_hv * dm.gdp_dk * dm.gdp_dv), "gdp_s");
            st.gdp.push_back(std::move(gs));
        }
        st.dsa.reserve(dm.n_dsa);
        for (int d = 0; d < dm.n_dsa; ++d) {
            DsaState ds;
            ds.k_cache = alloc_act(cap_ * dm.kv_dim(), "dsa_k");
            ds.v_cache = alloc_act(cap_ * dm.kv_dim(), "dsa_v");
            ds.k_idx_cache = alloc_act(cap_ * dm.idx_dim, "dsa_ki");
            st.dsa.push_back(std::move(ds));
        }
        if (model_.has_mtp()) {
            st.mtp_dsa.k_cache = alloc_act(cap_ * dm.kv_dim(), "mtp_k");
            st.mtp_dsa.v_cache = alloc_act(cap_ * dm.kv_dim(), "mtp_v");
            st.mtp_dsa.k_idx_cache = alloc_act(cap_ * dm.idx_dim, "mtp_ki");
            st.last_h = alloc_act(dm.d, "mtp_last_h");
        }
    }

    streams_ = alloc_act(max_chunk_ * dm.num_res * dm.d, "streams");
    x_buf_ = alloc_act(max_chunk_ * dm.d, "x_buf");
    mixer_out_ = alloc_act(max_chunk_ * dm.d, "mixer_out");
    routed_out_ = alloc_act(max_chunk_ * dm.d, "routed_out");
    ffn_out_ = alloc_act(max_chunk_ * dm.d, "ffn_out");
    s_in_buf_ = alloc_act(max_chunk_ * dm.d, "s_in_buf");

    const int64_t gdp_c = dm.gdp_conv_c(), gdp_o = dm.gdp_o_dim();
    gdp_proj_ = alloc_act(max_chunk_ * (gdp_c + gdp_o), "gdp_proj");
    gdp_qkv_ = alloc_act(max_chunk_ * gdp_c, "gdp_qkv");
    gdp_db_ = alloc_act(max_chunk_ * (dm.gdp_hv + dm.gdp_hv * dm.gdp_nh), "gdp_db");
    gdp_beta_ = DeviceBuffer<float>(static_cast<size_t>(max_chunk_ * dm.gdp_hv * dm.gdp_nh), "gdp_beta");
    gdp_g_ = DeviceBuffer<float>(static_cast<size_t>(max_chunk_ * dm.gdp_hv), "gdp_g");
    gdp_out_ = alloc_act(max_chunk_ * gdp_o, "gdp_out");
    gdp_normed_ = alloc_act(max_chunk_ * gdp_o, "gdp_normed");

    dsa_qkv_ = alloc_act(max_chunk_ * (dm.q_dim() + 2 * dm.kv_dim()), "dsa_qkv");
    dsa_q_ = alloc_act(max_chunk_ * dm.q_dim(), "dsa_q");
    dsa_ao_ = alloc_act(max_chunk_ * dm.q_dim(), "dsa_ao");

    idx_q_in_ = alloc_act(max_chunk_ * dm.d, "idx_q_in");
    idx_q_ = alloc_act(max_chunk_ * dm.idx_heads * dm.idx_dim, "idx_q");
    idx_k_ = alloc_act(max_chunk_ * dm.idx_dim, "idx_k");
    idx_w_ = DeviceBuffer<float>(static_cast<size_t>(max_chunk_ * dm.idx_heads), "idx_w");
    idx_scores_ = DeviceBuffer<float>(static_cast<size_t>(scores_batch_ * cap_), "idx_scores");
    idx_topk_ = DeviceBuffer<int32_t>(static_cast<size_t>(max_chunk_ * dm.dsa_topk), "idx_topk");
    idx_topk_ws_ = DeviceBuffer<uint8_t>(std::max<size_t>(64, dsa_topk_workspace_bytes(16)), "idx_topk_ws");
    dsa_split_ws_ = DeviceBuffer<float>(
        std::max<size_t>(64, dsa_mqa_split_workspace_bytes(8, dm.n_heads, dm.head_dim) / sizeof(float)), "dsa_split");

    ffn_mid_ = alloc_act(max_chunk_ * dm.hidden_dim, "ffn_mid");
    moe_logits_ = DeviceBuffer<float>(static_cast<size_t>(max_chunk_ * dm.experts), "moe_logits");
    moe_weights_ = DeviceBuffer<float>(static_cast<size_t>(max_chunk_ * dm.top_k), "moe_weights");
    moe_ids_ = DeviceBuffer<int32_t>(static_cast<size_t>(max_chunk_ * dm.top_k), "moe_ids");
    moe_lat_ = alloc_act(max_chunk_ * dm.exp_latent, "moe_lat");
    moe_h_ = alloc_act(max_chunk_ * dm.top_k * dm.exp_hidden, "moe_h");
    moe_partial_ = DeviceBuffer<float>(static_cast<size_t>(max_chunk_ * dm.top_k * dm.exp_latent), "moe_partial");
    moe_e_acc_ = alloc_act(max_chunk_ * dm.exp_latent, "moe_e_acc");
    moe_ws_ = DeviceBuffer<uint8_t>(std::max<size_t>(64, moe_route_workspace_bytes(max_chunk_, dm.top_k, dm.experts)),
                                    "moe_ws");
    moe_err_ = DeviceBuffer<uint32_t>(4, "moe_err");
    STRIX_HIP_CHECK(hipMemsetAsync(moe_err_.get(), 0, 16, stream_), "moe_err zero");

    if (model_.has_mtp()) {
        mtp_emb_ = alloc_act(dm.d, "mtp_emb");
        mtp_cat_ = alloc_act(dm.d * 2, "mtp_cat");
        mtp_h_ = alloc_act(dm.d, "mtp_h");
    }

    logits_buf_ = DeviceBuffer<float>(static_cast<size_t>(max_logits_rows_ * dm.vocab), "logits_buf");
    ids_dev_ = DeviceBuffer<int32_t>(static_cast<size_t>(max_chunk_), "ids_dev");
    emb_err_ = DeviceBuffer<EmbeddingError>(1, "emb_err");
    reset_all();
}

Mistral5Session::~Mistral5Session() {
    if (stream_) (void)hipStreamDestroy(stream_);
}

int64_t Mistral5Session::pos(int seq) const { return seqs_.at(static_cast<size_t>(seq)).pos; }

void Mistral5Session::reset(int seq) {
    SeqState &st = seqs_.at(static_cast<size_t>(seq));
    st.pos = 0;
    st.mtp_pos = 0;
    for (auto &gs : st.gdp) {
        STRIX_HIP_CHECK(hipMemsetAsync(gs.conv.get(), 0, gs.conv.size(), stream_), "gdp conv zero");
        STRIX_HIP_CHECK(hipMemsetAsync(gs.s.get(), 0, gs.s.size() * sizeof(float), stream_), "gdp s zero");
    }
    STRIX_HIP_CHECK(hipStreamSynchronize(stream_), "reset sync");
}

void Mistral5Session::reset_all() {
    for (int64_t s = 0; s < n_seqs_; ++s) reset(static_cast<int>(s));
}

Mistral5Snapshot Mistral5Session::make_snapshot(int seq) const {
    const SeqState &st = seqs_.at(static_cast<size_t>(seq));
    Mistral5Snapshot snap;
    snap.gdp_conv_states.resize(st.gdp.size());
    snap.gdp_s_states.resize(st.gdp.size());
    for (size_t i = 0; i < st.gdp.size(); ++i) {
        snap.gdp_conv_states[i].resize(st.gdp[i].conv.size());
        snap.gdp_s_states[i].resize(st.gdp[i].s.size());
    }
    if (model_.has_mtp()) snap.last_h.resize(st.last_h.size());
    save_snapshot(snap, seq);
    return snap;
}

void Mistral5Session::save_snapshot(Mistral5Snapshot &snap, int seq) const {
    const SeqState &st = seqs_.at(static_cast<size_t>(seq));
    snap.pos = st.pos;
    snap.mtp_pos = st.mtp_pos;
    for (size_t i = 0; i < st.gdp.size(); ++i) {
        STRIX_HIP_CHECK(hipMemcpyAsync(snap.gdp_conv_states[i].data(), st.gdp[i].conv.get(), st.gdp[i].conv.size(),
                                       hipMemcpyDeviceToHost, stream_),
                        "snap conv d2h");
        STRIX_HIP_CHECK(hipMemcpyAsync(snap.gdp_s_states[i].data(), st.gdp[i].s.get(),
                                       st.gdp[i].s.size() * sizeof(float), hipMemcpyDeviceToHost, stream_),
                        "snap s d2h");
    }
    if (model_.has_mtp()) {
        STRIX_HIP_CHECK(
            hipMemcpyAsync(snap.last_h.data(), st.last_h.get(), st.last_h.size(), hipMemcpyDeviceToHost, stream_),
            "snap last_h d2h");
    }
    STRIX_HIP_CHECK(hipStreamSynchronize(stream_), "save_snapshot sync");
}

void Mistral5Session::restore_snapshot(const Mistral5Snapshot &snap, int seq) {
    SeqState &st = seqs_.at(static_cast<size_t>(seq));
    st.pos = snap.pos;
    st.mtp_pos = snap.mtp_pos;
    for (size_t i = 0; i < st.gdp.size(); ++i) {
        STRIX_HIP_CHECK(hipMemcpyAsync(st.gdp[i].conv.get(), snap.gdp_conv_states[i].data(), st.gdp[i].conv.size(),
                                       hipMemcpyHostToDevice, stream_),
                        "snap conv h2d");
        STRIX_HIP_CHECK(hipMemcpyAsync(st.gdp[i].s.get(), snap.gdp_s_states[i].data(),
                                       st.gdp[i].s.size() * sizeof(float), hipMemcpyHostToDevice, stream_),
                        "snap s h2d");
    }
    if (model_.has_mtp()) {
        STRIX_HIP_CHECK(
            hipMemcpyAsync(st.last_h.get(), snap.last_h.data(), st.last_h.size(), hipMemcpyHostToDevice, stream_),
            "snap last_h h2d");
    }
    STRIX_HIP_CHECK(hipStreamSynchronize(stream_), "restore_snapshot sync");
}

void Mistral5Session::run_linear(const void *x, const QWeightView &w, void *y, int64_t M, Act out_act) {
    const Act act = model_.act();
    STRIX_CHECK(w.bits == 8, "Mistral5Session: unsupported QWeightView bits=", w.bits);
    if (M >= 16 && (w.q8.K % 64) == 0) {
        linear_q8_wmma(x, w.q8, y, M, act, out_act, stream_);
    } else {
        linear_q8(x, w.q8, y, M, act, out_act, stream_);
    }
}

void Mistral5Session::run_dsa_block(const Mistral5Model::Block &b, DsaState &st, const void *x_in, void *out, int64_t T,
                                    int64_t pos0) {
    const auto &dm = model_.dims();
    const Act act = model_.act();
    const int64_t q_dim = dm.q_dim(), kv_dim = dm.kv_dim();

    // 1. QKV projection + split into dsa_q_, k_cache, v_cache
    run_linear(x_in, b.attn_qkv, dsa_qkv_.get(), T, act);
    split_dsa_qkv_and_cache(dsa_qkv_.get(), dsa_q_.get(), st.k_cache.get(), st.v_cache.get(), T, pos0, q_dim, kv_dim,
                            act, stream_);

    // 2. Always populate indexer k_idx_cache (needed if future tokens exceed dsa_topk!)
    linear_bf16w(x_in, b.idx_wk, idx_k_.get(), T, dm.idx_dim, dm.d, act, act, stream_);
    layernorm_f32(idx_k_.get(), b.idx_k_norm_w, b.idx_k_norm_b, idx_k_.get(), T, dm.idx_dim, dm.dsa_norm_eps, act, act,
                  stream_);
    copy_k_idx(idx_k_.get(), st.k_idx_cache.get(), T, pos0, dm.idx_dim, act, stream_);

    const int32_t *topk_ptr = nullptr;
    if (pos0 + T > dm.dsa_topk) {
        layernorm_f32(x_in, b.idx_q_norm_w, b.idx_q_norm_b, idx_q_in_.get(), T, dm.d, dm.dsa_norm_eps, act, act,
                      stream_);
        run_linear(idx_q_in_.get(), b.idx_wq_b, idx_q_.get(), T, act);
        const float w_scale = 1.0f / (std::sqrt(static_cast<float>(dm.idx_dim)) *
                                      std::sqrt(static_cast<float>(dm.idx_heads)));
        dsa_indexer_weights_proj(x_in, b.idx_weights_proj, idx_w_.get(), T, dm.idx_heads, dm.d, w_scale, act, stream_);

        for (int64_t q0 = 0; q0 < T; q0 += scores_batch_) {
            const int64_t qb = std::min<int64_t>(scores_batch_, T - q0);
            const size_t q_off = static_cast<size_t>(q0 * dm.idx_heads * dm.idx_dim) * elem_bytes_;
            void *tws = (qb <= 16 && (pos0 + q0 + qb) > 8192) ? idx_topk_ws_.get() : nullptr;
            dsa_indexer_scores_topk(idx_q_.get() + q_off, st.k_idx_cache.get(), idx_w_.get() + q0 * dm.idx_heads,
                                    idx_topk_.get() + q0 * dm.dsa_topk, idx_scores_.get(), cap_, qb, pos0 + q0,
                                    dm.idx_heads, dm.idx_dim, dm.dsa_topk, 1.0f, act, stream_, tws);
        }
        topk_ptr = idx_topk_.get();
    }

    // 3. Sparse / Dense MQA Attention + Wo
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(dm.head_dim));
    float *sws = (T <= 8 && (pos0 + 1) >= 256) ? dsa_split_ws_.get() : nullptr;
    dsa_mqa_attention(dsa_q_.get(), st.k_cache.get(), st.v_cache.get(), topk_ptr, dsa_ao_.get(), T, pos0, dm.n_heads,
                      dm.head_dim, dm.dsa_topk, attn_scale, act, stream_, sws);
    run_linear(dsa_ao_.get(), b.attn_wo, out, T, act);
}

void Mistral5Session::run_moe_ffn(const Mistral5Model::Block &b, const void *s_in, const void *f_in, void *out,
                                  int64_t T) {
    const auto &dm = model_.dims();
    const Act act = model_.act();

    // 1. Router
    if (T >= 16) {
        linear_bf16w_wmma(s_in, b.moe_gate, moe_logits_.get(), T, dm.experts, dm.d, act, Act::F32, stream_);
    } else {
        linear_bf16w(s_in, b.moe_gate, moe_logits_.get(), T, dm.experts, dm.d, act, Act::F32, stream_);
    }
    sigmoid_bias_router_topk(moe_logits_.get(), b.moe_router_bias, moe_ids_.get(), moe_weights_.get(), T, dm.experts,
                             dm.top_k, dm.routed_scale, stream_);

    // 2. Latent down proj -> MXFP4 routed experts -> expert_norm -> latent up proj
    run_linear(s_in, b.moe_down_proj, moe_lat_.get(), T, act);
    if (T > 8) {
        moe_group_routes(moe_ids_.get(), T, dm.top_k, dm.experts, moe_ws_.get(), moe_ws_.size(), moe_err_.get(),
                         stream_);
        linear_mxfp4_experts_gather_clamped_relu2_grouped(moe_lat_.get(), b.experts_w1, dm.experts, moe_ws_.get(),
                                                          moe_ws_.size(), T, dm.top_k, moe_h_.get(), dm.clamp_scale,
                                                          act, stream_);
        linear_mxfp4_experts_combine_grouped(moe_h_.get(), b.experts_w2, dm.experts, moe_ids_.get(), moe_weights_.get(),
                                             moe_ws_.get(), moe_ws_.size(), moe_partial_.get(), T, dm.top_k,
                                             moe_e_acc_.get(), act, stream_);
    } else {
        linear_mxfp4_experts_gather_clamped_relu2(moe_lat_.get(), b.experts_w1, dm.experts, moe_ids_.get(), T,
                                                  dm.top_k, moe_h_.get(), dm.clamp_scale, act, stream_);
        linear_mxfp4_experts_combine(moe_h_.get(), b.experts_w2, dm.experts, moe_ids_.get(), moe_weights_.get(), T,
                                     dm.top_k, moe_e_acc_.get(), act, stream_, moe_partial_.get());
    }
    rmsnorm_standard(moe_e_acc_.get(), b.moe_expert_norm, moe_e_acc_.get(), T, dm.exp_latent, dm.norm_eps, act,
                     stream_);
    run_linear(moe_e_acc_.get(), b.moe_up_proj, routed_out_.get(), T, act);

    // 3. Shared expert (out = shared(f_in))
    run_linear(f_in, b.shared_w1, moe_h_.get(), T, act);
    clamped_relu2(moe_h_.get(), moe_h_.get(), T * dm.exp_hidden, dm.clamp_scale, act, stream_);
    run_linear(moe_h_.get(), b.shared_w2, out, T, act);
}

void Mistral5Session::run_block(int seq, int64_t b_idx, int64_t T, int64_t pos0) {
    const auto &dm = model_.dims();
    const Act act = model_.act();
    const Mistral5BlockInfo &bi = dm.blocks[static_cast<size_t>(b_idx)];
    const Mistral5Model::Block &b = model_.block(b_idx);
    SeqState &st = seqs_[static_cast<size_t>(seq)];

    // 1. Mixer
    wide_residual_read_rmsnorm(streams_.get(), b.attn_read_logit, b.attn_norm, x_buf_.get(), T, dm.num_res, dm.d,
                               dm.norm_eps, act, stream_);
    if (bi.mixer == 'M') {
        GdpState &gs = st.gdp[static_cast<size_t>(bi.state_idx)];
        const int64_t gdp_c = dm.gdp_conv_c(), gdp_o = dm.gdp_o_dim();
        run_linear(x_buf_.get(), b.gdp_in_proj, gdp_proj_.get(), T, act);
        linear_bf16w(x_buf_.get(), b.gdp_decay_beta, gdp_db_.get(), T, dm.gdp_hv + dm.gdp_hv * dm.gdp_nh, dm.d, act,
                     act, stream_);

        GdpFrontShape fs;
        fs.T = T;
        fs.Hk = dm.gdp_hk;
        fs.Dk = dm.gdp_dk;
        fs.Hv = dm.gdp_hv;
        fs.Dv = dm.gdp_dv;
        fs.nh = dm.gdp_nh;
        fs.in_ts = gdp_c + gdp_o;
        fs.db_ts = dm.gdp_hv + dm.gdp_hv * dm.gdp_nh;
        gdp_front(gdp_proj_.get(), gdp_db_.get(), fs, b.gdp_conv1d, gs.conv.get(), gs.conv.get(), pos0 == 0,
                  b.gdp_A_log, b.gdp_dt_bias, gdp_qkv_.get(), gdp_beta_.get(), gdp_g_.get(), act, stream_);
        gdp_delta_rule(gdp_qkv_.get(), gdp_beta_.get(), gdp_g_.get(), T, dm.gdp_hk, dm.gdp_dk, dm.gdp_hv, dm.gdp_dv,
                       dm.gdp_nh, gs.s.get(), gs.s.get(), pos0 == 0, gdp_out_.get(), act, stream_);
        gdp_gated_rmsnorm(gdp_out_.get(), gdp_proj_.get(), fs.in_ts, gdp_c, b.gdp_o_norm, gdp_normed_.get(), T,
                          dm.gdp_hv, dm.gdp_dv, dm.norm_eps, act, stream_);
        run_linear(gdp_normed_.get(), b.gdp_wo, mixer_out_.get(), T, act);
    } else {
        run_dsa_block(b, st.dsa[static_cast<size_t>(bi.state_idx)], x_buf_.get(), mixer_out_.get(), T, pos0);
    }

    // MoE shortcut reads streams BEFORE mixer wide_residual_write!
    if (bi.ffn == 'E') {
        wide_residual_read_rmsnorm(streams_.get(), b.moe_shortcut_read_logit, b.moe_shortcut_pre_norm, s_in_buf_.get(),
                                   T, dm.num_res, dm.d, dm.norm_eps, act, stream_);
    }

    wide_residual_write(streams_.get(), mixer_out_.get(), nullptr, b.attn_write_logit, b.attn_ret_logit,
                        dm.max_forget, T, dm.num_res, dm.d, act, stream_);

    // 2. FFN
    if (bi.ffn == '-') {
        wide_residual_read_rmsnorm(streams_.get(), b.ffn_read_logit, b.ffn_norm, x_buf_.get(), T, dm.num_res, dm.d,
                                   dm.norm_eps, act, stream_);
        run_linear(x_buf_.get(), b.ffn_w1, ffn_mid_.get(), T, act);
        clamped_relu2(ffn_mid_.get(), ffn_mid_.get(), T * dm.hidden_dim, dm.clamp_scale, act, stream_);
        run_linear(ffn_mid_.get(), b.ffn_w2, ffn_out_.get(), T, act);
        wide_residual_write(streams_.get(), ffn_out_.get(), nullptr, b.ffn_write_logit, b.ffn_ret_logit, dm.max_forget,
                            T, dm.num_res, dm.d, act, stream_);
    } else if (bi.ffn == 'E') {
        wide_residual_read_rmsnorm(streams_.get(), b.ffn_read_logit, b.ffn_norm, x_buf_.get(), T, dm.num_res, dm.d,
                                   dm.norm_eps, act, stream_);
        run_moe_ffn(b, s_in_buf_.get(), x_buf_.get(), ffn_out_.get(), T);
        wide_residual_write(streams_.get(), ffn_out_.get(), routed_out_.get(), b.ffn_write_logit, b.ffn_ret_logit,
                            dm.max_forget, T, dm.num_res, dm.d, act, stream_);
    }
}

std::vector<float> Mistral5Session::forward(const std::vector<int32_t> &ids, int64_t n_logits, int seq) {
    const int64_t T = static_cast<int64_t>(ids.size());
    SeqState &st = seqs_.at(static_cast<size_t>(seq));
    STRIX_CHECK(T > 0 && T <= max_chunk_, "Mistral5Session::forward: invalid T=", T);
    STRIX_CHECK(st.pos + T <= cap_, "Mistral5Session::forward: capacity exceeded");
    STRIX_CHECK(n_logits >= 0 && n_logits <= T, "Mistral5Session::forward: invalid n_logits");

    const auto &dm = model_.dims();
    const Act act = model_.act();
    const int64_t pos0 = st.pos;

    STRIX_HIP_CHECK(hipMemcpyAsync(ids_dev_.get(), ids.data(), static_cast<size_t>(T) * 4, hipMemcpyHostToDevice,
                                   stream_),
                    "ids h2d");
    reset_embedding_error(emb_err_.get(), stream_);
    embedding_lookup(ids_dev_.get(), T, model_.embed(), dm.vocab, dm.d, streams_.get(), act, emb_err_.get(), stream_,
                     dm.num_res, dm.num_res * dm.d);

    for (int64_t i = 0; i < dm.n_blocks; ++i) {
        run_block(seq, i, T, pos0);
    }

    st.pos += T;
    std::vector<float> out_logits;
    if (n_logits > 0 || model_.has_mtp()) {
        wide_residual_read_rmsnorm(streams_.get(), model_.readout_logit(), model_.final_norm(), x_buf_.get(), T,
                                   dm.num_res, dm.d, dm.norm_eps, act, stream_);
        if (model_.has_mtp()) {
            STRIX_HIP_CHECK(hipMemcpyAsync(st.last_h.get(), x_buf_.get() + static_cast<size_t>(T - 1) * dm.d * elem_bytes_,
                                           static_cast<size_t>(dm.d) * elem_bytes_, hipMemcpyDeviceToDevice, stream_),
                            "save last_h");
            st.mtp_pos = st.pos - 1;
        }
        if (n_logits > 0) {
            if (n_logits > max_logits_rows_) {
                max_logits_rows_ = n_logits;
                logits_buf_ = DeviceBuffer<float>(static_cast<size_t>(max_logits_rows_ * dm.vocab), "logits_buf");
            }
            const void *lm_in = x_buf_.get() + static_cast<size_t>(T - n_logits) * dm.d * elem_bytes_;
            run_linear(lm_in, model_.lm_head(), logits_buf_.get(), n_logits, Act::F32);
            out_logits.resize(static_cast<size_t>(n_logits * dm.vocab));
            STRIX_HIP_CHECK(hipMemcpyAsync(out_logits.data(), logits_buf_.get(), out_logits.size() * sizeof(float),
                                           hipMemcpyDeviceToHost, stream_),
                            "logits d2h");
        }
    }

    EmbeddingError err_host{};
    STRIX_HIP_CHECK(hipMemcpyAsync(&err_host, emb_err_.get(), sizeof(err_host), hipMemcpyDeviceToHost, stream_),
                    "emb_err d2h");
    STRIX_HIP_CHECK(hipStreamSynchronize(stream_), "forward sync");
    report_embedding_error(err_host, dm.vocab);
    return out_logits;
}

std::vector<float> Mistral5Session::forward_mtp(int32_t token_id, int64_t step, int seq) {
    STRIX_CHECK(model_.has_mtp(), "Mistral5Session::forward_mtp: model has no MTP head");
    const auto &dm = model_.dims();
    const Act act = model_.act();
    const auto &mtp = model_.mtp();
    SeqState &st = seqs_.at(static_cast<size_t>(seq));
    const int64_t pos0 = st.mtp_pos + step;
    STRIX_CHECK(pos0 < cap_, "Mistral5Session::forward_mtp: capacity exceeded");

    STRIX_HIP_CHECK(hipMemcpyAsync(ids_dev_.get(), &token_id, 4, hipMemcpyHostToDevice, stream_), "mtp id h2d");
    reset_embedding_error(emb_err_.get(), stream_);
    embedding_lookup(ids_dev_.get(), 1, model_.embed(), dm.vocab, dm.d, mtp_emb_.get(), act, emb_err_.get(), stream_);

    rmsnorm_standard(mtp_emb_.get(), mtp.mtp_norm_e, mtp_emb_.get(), 1, dm.d, dm.norm_eps, act, stream_);
    rmsnorm_standard(st.last_h.get(), mtp.mtp_norm_h, mtp_h_.get(), 1, dm.d, dm.norm_eps, act, stream_);
    concat_last_dim(mtp_h_.get(), mtp_emb_.get(), mtp_cat_.get(), 1, dm.d, act, stream_);
    run_linear(mtp_cat_.get(), mtp.mtp_linear, mtp_h_.get(), 1, act);

    // Single-stream DSA + MoE
    rmsnorm_standard(mtp_h_.get(), mtp.block.attn_norm, x_buf_.get(), 1, dm.d, dm.norm_eps, act, stream_);
    run_dsa_block(mtp.block, st.mtp_dsa, x_buf_.get(), mixer_out_.get(), 1, pos0);
    residual_add(mtp_h_.get(), mixer_out_.get(), mtp_h_.get(), dm.d, act, stream_);

    rmsnorm_standard(mtp_h_.get(), mtp.block.moe_shortcut_pre_norm, s_in_buf_.get(), 1, dm.d, dm.norm_eps, act,
                     stream_);
    rmsnorm_standard(mtp_h_.get(), mtp.block.ffn_norm, x_buf_.get(), 1, dm.d, dm.norm_eps, act, stream_);
    run_moe_ffn(mtp.block, s_in_buf_.get(), x_buf_.get(), ffn_out_.get(), 1);
    residual_add(ffn_out_.get(), routed_out_.get(), ffn_out_.get(), dm.d, act, stream_);
    residual_add(mtp_h_.get(), ffn_out_.get(), st.last_h.get(), dm.d, act, stream_);

    rmsnorm_standard(st.last_h.get(), mtp.mtp_norm, x_buf_.get(), 1, dm.d, dm.norm_eps, act, stream_);
    run_linear(x_buf_.get(), model_.lm_head(), logits_buf_.get(), 1, Act::F32);

    std::vector<float> out_logits(static_cast<size_t>(dm.vocab));
    STRIX_HIP_CHECK(hipMemcpyAsync(out_logits.data(), logits_buf_.get(), out_logits.size() * sizeof(float),
                                   hipMemcpyDeviceToHost, stream_),
                    "mtp logits d2h");
    EmbeddingError err_host{};
    STRIX_HIP_CHECK(hipMemcpyAsync(&err_host, emb_err_.get(), sizeof(err_host), hipMemcpyDeviceToHost, stream_),
                    "emb_err d2h");
    STRIX_HIP_CHECK(hipStreamSynchronize(stream_), "forward_mtp sync");
    report_embedding_error(err_host, dm.vocab);
    return out_logits;
}

}  // namespace strix
