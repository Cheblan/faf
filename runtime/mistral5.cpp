#include "runtime/mistral5.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/attention_mqa.hpp"
#include "kernels/clamped_relu2.hpp"
#include "kernels/draft2s.hpp"
#include "kernels/dsa_indexer.hpp"
#include "kernels/fwht.hpp"
#include "kernels/gdp.hpp"
#include "kernels/linear.hpp"
#include "kernels/linear_ht4.hpp"
#include "kernels/linear_q4.hpp"
#include "kernels/linear_q8.hpp"
#include "kernels/linear_wmma.hpp"
#include "kernels/logits_bias.hpp"
#include "kernels/logits_topk.hpp"
#include "kernels/moe_grouped.hpp"
#include "kernels/moe_mxfp4.hpp"
#include "kernels/moe_router.hpp"
#include "kernels/mtp_pick.hpp"
#include "kernels/norm.hpp"
#include "kernels/residual.hpp"
#include "kernels/wide_residual.hpp"
#include "runtime/head_build.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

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

    const auto *emb_t = w_->file().find("tok_embeddings.weight");
    STRIX_CHECK(emb_t != nullptr, "mistral5: missing tok_embeddings.weight");
    if (emb_t->encoding == FafEncoding::Q8RowMajor) {
        embed_q8_ = w_->q8("tok_embeddings.weight", {dims_.vocab, dims_.d});
        embed_is_q8_ = true;
    } else {
        embed_ = w_->bf16("tok_embeddings.weight", {dims_.vocab, dims_.d});
        embed_is_q8_ = false;
    }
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

    // Repack Q8 body projections to Panel16 for faster decode.
    // Keep lm_head_ RowMajor (for draft2s & Act-PCA build) and mtp_.block.attn_qkv RowMajor (for slice_rows KV catch-up).
    std::vector<QWeightView *> p16_list;
    for (auto &b : blocks_) {
        p16_list.push_back(&b.gdp_in_proj);
        p16_list.push_back(&b.gdp_wo);
        p16_list.push_back(&b.attn_qkv);
        p16_list.push_back(&b.attn_wo);
        p16_list.push_back(&b.idx_wq_b);
        p16_list.push_back(&b.ffn_w1);
        p16_list.push_back(&b.ffn_w2);
        p16_list.push_back(&b.moe_down_proj);
        p16_list.push_back(&b.moe_up_proj);
        p16_list.push_back(&b.shared_w1);
        p16_list.push_back(&b.shared_w2);
    }
    if (has_mtp_) {
        p16_list.push_back(&mtp_.mtp_linear);
        p16_list.push_back(&mtp_.block.attn_wo);
        p16_list.push_back(&mtp_.block.idx_wq_b);
        p16_list.push_back(&mtp_.block.moe_down_proj);
        p16_list.push_back(&mtp_.block.moe_up_proj);
        p16_list.push_back(&mtp_.block.shared_w1);
        p16_list.push_back(&mtp_.block.shared_w2);
    }
    repack_to_panel16(p16_list, "mistral5");
}

void Mistral5Model::make_draft_head(const std::vector<int32_t> &selected_rows) {
    if (selected_rows.empty()) {
        compact_to_vocab_.clear();
        return;
    }
    const char *fn = "Mistral5Model::make_draft_head";
    STRIX_CHECK(has_mtp_, fn, ": model has no MTP head");
    STRIX_CHECK(draft_head_.bits == 0, fn, ": draft head already built");
    STRIX_CHECK(lm_head_.bits == 8, fn, ": Q8 LM head required, got bits=", lm_head_.bits);
    Q8Weight q8 = runtime::slice_q8_rows(fn, lm_head_.q8, selected_rows);
    draft_q8_ = std::make_unique<Q8Device>(Q8Device::upload(q8, "lm_head.mtp_draft_q8"));
    draft_q8_bytes_ = q8.bytes();
    draft_head_ = qweight(draft_q8_->view());
    compact_to_vocab_ = selected_rows;
}

void Mistral5Model::make_draft_head_2s(const std::vector<uint16_t> &e_bf16, int64_t R,
                                      const std::vector<int32_t> &selected_rows, int32_t M_cand, int32_t cap,
                                      int threads) {
    const char *fn = "Mistral5Model::make_draft_head_2s";
    STRIX_CHECK(has_mtp_, fn, ": model has no MTP head");
    STRIX_CHECK(!has_draft_head_2s(), fn, ": draft_head_2s already built");
    STRIX_CHECK(lm_head_.bits == 8, fn, ": Q8 LM head required, got bits=", lm_head_.bits);
    draft_head_2s_.R = R;
    draft_head_2s_.V = selected_rows.empty() ? lm_head_.q8.N : static_cast<int64_t>(selected_rows.size());
    draft_head_2s_.M_cand = M_cand;
    draft_head_2s_.cap = cap;
    runtime::build_head_2s_impl(fn, lm_head_.q8, dims_.vocab, e_bf16, R, selected_rows, M_cand, cap, threads,
                                "lm_head.draft_2s", draft_head_2s_.E_bf16, draft_head_2s_.P_q4,
                                draft_head_2s_.row_map, draft_head_2s_.bytes);
    compact_to_vocab_ = selected_rows;
}

void Mistral5Model::make_lm_head_2s(const std::vector<uint16_t> &e_bf16, int64_t R, int32_t M_cand, int32_t cap,
                                   int threads) {
    const char *fn = "Mistral5Model::make_lm_head_2s";
    STRIX_CHECK(!has_lm_head_2s(), fn, ": lm_head_2s already built");
    STRIX_CHECK(lm_head_.bits == 8, fn, ": Q8 LM head required, got bits=", lm_head_.bits);
    lm_head_2s_.R = R;
    lm_head_2s_.V = lm_head_.q8.N;
    lm_head_2s_.M_cand = M_cand;
    lm_head_2s_.cap = cap;
    runtime::build_head_2s_impl(fn, lm_head_.q8, dims_.vocab, e_bf16, R, {}, M_cand, cap, threads, "lm_head.full_2s",
                                lm_head_2s_.E_bf16, lm_head_2s_.P_q4, lm_head_2s_.row_map, lm_head_2s_.bytes);
}

Mistral5Session::Mistral5Session(const Mistral5Model &model, int64_t capacity, int64_t max_chunk, int64_t n_seqs,
                                 bool use_mtp)
    : model_(model), cap_(capacity), max_chunk_(max_chunk), n_seqs_(n_seqs),
      elem_bytes_(model.act() == Act::BF16 ? 2 : 4), use_mtp_(use_mtp && model.has_mtp()) {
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
        st.gdp_spare.reserve(dm.n_gdp);
        for (int g = 0; g < dm.n_gdp; ++g) {
            GdpState gs;
            gs.conv = alloc_act((dm.gdp_conv - 1) * dm.gdp_conv_c(), "gdp_conv");
            gs.s = DeviceBuffer<float>(static_cast<size_t>(dm.gdp_hv * dm.gdp_dk * dm.gdp_dv), "gdp_s");
            st.gdp.push_back(std::move(gs));
            GdpState gsp;
            gsp.conv = alloc_act((dm.gdp_conv - 1) * dm.gdp_conv_c(), "gdp_conv_spare");
            gsp.s = DeviceBuffer<float>(static_cast<size_t>(dm.gdp_hv * dm.gdp_dk * dm.gdp_dv), "gdp_s_spare");
            st.gdp_spare.push_back(std::move(gsp));
        }
        st.dsa.reserve(dm.n_dsa);
        for (int d = 0; d < dm.n_dsa; ++d) {
            DsaState ds;
            ds.k_cache = alloc_act(cap_ * dm.kv_dim(), "dsa_k");
            ds.v_cache = alloc_act(cap_ * dm.kv_dim(), "dsa_v");
            ds.k_idx_cache = alloc_act(cap_ * dm.idx_dim, "dsa_ki");
            st.dsa.push_back(std::move(ds));
        }
        if (use_mtp_) {
            st.mtp_dsa.k_cache = alloc_act(cap_ * dm.kv_dim(), "mtp_k");
            st.mtp_dsa.v_cache = alloc_act(cap_ * dm.kv_dim(), "mtp_v");
            st.mtp_dsa.k_idx_cache = alloc_act(cap_ * dm.idx_dim, "mtp_ki");
            st.last_h = alloc_act(dm.d, "mtp_last_h");
            st.mtp_chain_h = alloc_act(dm.d, "mtp_chain_h");
            st.verify_prev_h = alloc_act(dm.d, "mtp_verify_prev_h");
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
    gdp_wy_ws_ = DeviceBuffer<uint8_t>(
        std::max<size_t>(64, gdp_wy_workspace_bytes(max_chunk_, dm.gdp_hv, dm.gdp_dk, dm.gdp_dv)), "gdp_wy_ws");

    const int64_t v_rows = std::min(max_chunk_, kMaxVerifyRows);
    verify_gdp_proj_.reserve(dm.n_gdp);
    verify_gdp_db_.reserve(dm.n_gdp);
    for (int g = 0; g < dm.n_gdp; ++g) {
        verify_gdp_proj_.push_back(alloc_act(v_rows * (gdp_c + gdp_o), "v_gdp_proj"));
        verify_gdp_db_.push_back(alloc_act(v_rows * (dm.gdp_hv + dm.gdp_hv * dm.gdp_nh), "v_gdp_db"));
    }
    verify_h_post_ = alloc_act(v_rows * dm.d, "v_h_post");

    dsa_qkv_ = alloc_act(max_chunk_ * (dm.q_dim() + 2 * dm.kv_dim()), "dsa_qkv");
    dsa_q_ = alloc_act(max_chunk_ * dm.q_dim(), "dsa_q");
    dsa_ao_ = alloc_act(max_chunk_ * dm.q_dim(), "dsa_ao");

    idx_q_in_ = alloc_act(max_chunk_ * dm.d, "idx_q_in");
    idx_q_ = alloc_act(max_chunk_ * dm.idx_heads * dm.idx_dim, "idx_q");
    idx_k_ = alloc_act(max_chunk_ * dm.idx_dim, "idx_k");
    idx_w_ = DeviceBuffer<float>(static_cast<size_t>(max_chunk_ * dm.idx_heads), "idx_w");
    idx_scores_ = DeviceBuffer<uint16_t>(static_cast<size_t>(scores_batch_ * cap_), "idx_scores");
    idx_topk_ = DeviceBuffer<int32_t>(static_cast<size_t>(max_chunk_ * dm.dsa_topk), "idx_topk");
    idx_topk_ws_ = DeviceBuffer<uint8_t>(std::max<size_t>(64, dsa_topk_workspace_bytes(scores_batch_)), "idx_topk_ws");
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
    const size_t moe_ws_bytes = std::max<size_t>(
        64, std::max(moe_route_workspace_bytes(max_chunk_, dm.top_k, dm.experts), moe_dedup_small_bytes(16, dm.top_k)));
    moe_ws_ = DeviceBuffer<uint8_t>(moe_ws_bytes, "moe_ws");
    moe_err_ = DeviceBuffer<uint32_t>(4, "moe_err");
    STRIX_HIP_CHECK(hipMemsetAsync(moe_err_.get(), 0, 16, stream_), "moe_err zero");

    if (use_mtp_) {
        mtp_emb_ = alloc_act(dm.d, "mtp_emb");
        mtp_cat_ = alloc_act(dm.d * 2, "mtp_cat");
        mtp_h_ = alloc_act(dm.d, "mtp_h");
        const int64_t mc = std::min<int64_t>(max_chunk_, 512);
        mtp_emb_batch_ = alloc_act(mc * dm.d, "mtp_emb_b");
        mtp_h_batch_ = alloc_act(mc * dm.d, "mtp_h_b");
        mtp_cat_batch_ = alloc_act(mc * dm.d * 2, "mtp_cat_b");
    }

    logits_buf_ = DeviceBuffer<float>(static_cast<size_t>(max_logits_rows_ * dm.vocab), "logits_buf");
    ids_dev_ = DeviceBuffer<int32_t>(static_cast<size_t>(max_chunk_), "ids_dev");
    emb_err_ = DeviceBuffer<EmbeddingError>(1, "emb_err");
    mtp_pick_dev_ = DeviceBuffer<MtpPick>(1, "mtp_pick");
    inv_T_dev_ = DeviceBuffer<float>(1, "inv_T");
    zero_err_ = DeviceBuffer<uint32_t>(3, "zero_err");
    STRIX_HIP_CHECK(hipMemsetAsync(zero_err_.get(), 0, 3 * sizeof(uint32_t), stream_), "zero_err zero");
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
    st.verify_pending = false;
    st.verify_pos0 = 0;
    st.verify_T = 0;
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
    if (use_mtp_) snap.last_h.resize(st.last_h.size());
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
    if (use_mtp_) {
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
    if (use_mtp_) {
        STRIX_HIP_CHECK(
            hipMemcpyAsync(st.last_h.get(), snap.last_h.data(), st.last_h.size(), hipMemcpyHostToDevice, stream_),
            "snap last_h h2d");
    }
    STRIX_HIP_CHECK(hipStreamSynchronize(stream_), "restore_snapshot sync");
}

void Mistral5Session::run_linear(const void *x, const QWeightView &w, void *y, int64_t M, Act out_act) {
    const Act act = model_.act();
    if (w.bits == 10) {
        linear_qw(x, w, y, ht4_sc_, M, act, out_act, stream_);
        return;
    }
    STRIX_CHECK(w.bits == 8, "Mistral5Session: unsupported QWeightView bits=", w.bits);
    if (M >= 16 && (w.q8.K % 64) == 0) {
        linear_q8_wmma(x, w.q8, y, M, act, out_act, stream_);
    } else {
        linear_q8(x, w.q8, y, M, act, out_act, stream_);
    }
}

void Mistral5Session::ensure_draft2s_ws(int64_t max_T, int64_t max_V, int64_t max_R, int32_t max_cap) {
    const size_t need = draft2s_workspace_bytes(max_T, max_V, max_R, max_cap);
    if (need > draft2s_ws_bytes_) {
        if (stream_) STRIX_HIP_CHECK(hipStreamSynchronize(stream_), "ensure_draft2s_ws sync");
        draft2s_ws_ = DeviceBuffer<uint8_t>(need, "draft2s_ws");
        draft2s_ws_bytes_ = need;
    }
}

void Mistral5Session::ensure_cand_ws(int64_t rows, int64_t n_valid) {
    const size_t need_dev = static_cast<size_t>(rows) * (kLogitCands * sizeof(LogitCand) + sizeof(uint32_t));
    if (cand_dev_.size() < need_dev) cand_dev_ = DeviceBuffer<uint8_t>(need_dev, "cand_dev");
    const size_t need_ws = logits_topk_workspace_bytes(rows, n_valid);
    if (need_ws > cand_ws_bytes_) {
        cand_ws_ = DeviceBuffer<uint8_t>(need_ws, "cand_ws");
        cand_ws_bytes_ = need_ws;
    }
}

void Mistral5Session::want_candidates(int64_t n_valid, const uint32_t *mask_bits, int64_t mask_rows,
                                      int64_t mask_words, const LogitBiasEntry *bias, int64_t bias_n) {
    want_cands_ = true;
    cand_n_valid_ = n_valid;
    mask_bits_host_ = mask_bits;
    mask_rows_ = mask_rows;
    mask_words_ = mask_words;
    if (bias && bias_n > 0) {
        bias_host_.assign(bias, bias + bias_n);
    } else {
        bias_host_.clear();
    }
}

bool Mistral5Session::run_dsa_block(const Mistral5Model::Block &b, DsaState &st, const void *x_in, void *out, int64_t T,
                                    int64_t pos0, bool x_rot_ready) {
    const auto &dm = model_.dims();
    const Act act = model_.act();
    const int64_t q_dim = dm.q_dim(), kv_dim = dm.kv_dim();

    // 1. QKV projection + split into dsa_q_, k_cache, v_cache
    if (x_rot_ready && b.attn_qkv.bits == 10) {
        ht4_sc_.ensure_y(T * b.attn_qkv.ht4.N);
        linear_ht4_from_rot(ht4_sc_.x_f16, b.attn_qkv.ht4, dsa_qkv_.get(), ht4_sc_.y_f32, T, act, stream_);
    } else {
        run_linear(x_in, b.attn_qkv, dsa_qkv_.get(), T, act);
    }
    split_dsa_qkv_and_cache(dsa_qkv_.get(), dsa_q_.get(), st.k_cache.get(), st.v_cache.get(), T, pos0, q_dim, kv_dim,
                            act, stream_);

    // 2. Always populate indexer k_idx_cache (needed if future tokens exceed dsa_topk!)
    if (T >= 32 && (dm.d % 64) == 0) {
        linear_bf16w_wmma(x_in, b.idx_wk, idx_k_.get(), T, dm.idx_dim, dm.d, act, act, stream_);
    } else {
        linear_bf16w(x_in, b.idx_wk, idx_k_.get(), T, dm.idx_dim, dm.d, act, act, stream_);
    }
    layernorm_f32(idx_k_.get(), b.idx_k_norm_w, b.idx_k_norm_b, idx_k_.get(), T, dm.idx_dim, dm.dsa_norm_eps, act, act,
                  stream_);
    copy_k_idx(idx_k_.get(), st.k_idx_cache.get(), T, pos0, dm.idx_dim, act, stream_);

    const int32_t *topk_ptr = nullptr;
    if (pos0 + T > dm.dsa_topk) {
        const int64_t t_start = std::max<int64_t>(0, dm.dsa_topk - pos0);
        const int64_t t_cnt = T - t_start;
        const uint8_t *x_slice = static_cast<const uint8_t *>(x_in) + static_cast<size_t>(t_start * dm.d) * elem_bytes_;
        layernorm_f32(x_slice, b.idx_q_norm_w, b.idx_q_norm_b, idx_q_in_.get(), t_cnt, dm.d, dm.dsa_norm_eps, act, act,
                      stream_);
        run_linear(idx_q_in_.get(), b.idx_wq_b, idx_q_.get(), t_cnt, act);
        const float w_scale = 1.0f / (std::sqrt(static_cast<float>(dm.idx_dim)) *
                                      std::sqrt(static_cast<float>(dm.idx_heads)));
        dsa_indexer_weights_proj(x_slice, b.idx_weights_proj, idx_w_.get(), t_cnt, dm.idx_heads, dm.d, w_scale, act,
                                 stream_);

        for (int64_t q0 = 0; q0 < t_cnt;) {
            const int64_t P_cur = pos0 + t_start + q0 + 1;
            int64_t mall_qb = (16LL * 1024 * 1024) / std::max<int64_t>(1, P_cur * 2);
            if (mall_qb >= 16) mall_qb = (mall_qb / 16) * 16;
            else mall_qb = std::max<int64_t>(1, mall_qb);
            const int64_t qb = std::min({scores_batch_, mall_qb, t_cnt - q0});
            const size_t q_off = static_cast<size_t>(q0 * dm.idx_heads * dm.idx_dim) * elem_bytes_;
            void *tws = idx_topk_ws_.get();
            dsa_indexer_scores_topk(idx_q_.get() + q_off, st.k_idx_cache.get(), idx_w_.get() + q0 * dm.idx_heads,
                                    idx_topk_.get() + (t_start + q0) * dm.dsa_topk, idx_scores_.get(), cap_, qb,
                                    pos0 + t_start + q0, dm.idx_heads, dm.idx_dim, dm.dsa_topk, 1.0f, act, stream_,
                                    tws);
            q0 += qb;
        }
        topk_ptr = idx_topk_.get();
    }

    // 3. Sparse / Dense MQA Attention + Wo
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(dm.head_dim));
    float *sws = (T <= 8 && (pos0 + 1) >= 32) ? dsa_split_ws_.get() : nullptr;
    dsa_mqa_attention(dsa_q_.get(), st.k_cache.get(), st.v_cache.get(), topk_ptr, dsa_ao_.get(), T, pos0, dm.n_heads,
                      dm.head_dim, dm.dsa_topk, attn_scale, act, stream_, sws);
    if (b.attn_wo.bits == 10 && T <= 16) {
        ht4_sc_.ensure_x(T * b.attn_wo.ht4.K);
        ht4_sc_.ensure_y(T * b.attn_wo.ht4.N);
        fwht128_in_f16(dsa_ao_.get(), b.attn_wo.ht4.su, ht4_sc_.x_f16, T, b.attn_wo.ht4.K, act, stream_);
        linear_ht4_raw(ht4_sc_.x_f16, b.attn_wo.ht4, ht4_sc_.y_f32, T, stream_);
        return true;
    }
    run_linear(dsa_ao_.get(), b.attn_wo, out, T, act);
    return false;
}

void Mistral5Session::run_moe_ffn(const Mistral5Model::Block &b, const void *s_in, const void *f_in, void *out,
                                  int64_t T, bool shared_from_rot) {
    const auto &dm = model_.dims();
    const Act act = model_.act();

    // 1. Router
    if (T >= 32) {
        linear_bf16w_wmma(s_in, b.moe_gate, moe_logits_.get(), T, dm.experts, dm.d, act, Act::F32, stream_);
    } else {
        linear_bf16w(s_in, b.moe_gate, moe_logits_.get(), T, dm.experts, dm.d, act, Act::F32, stream_);
    }
    sigmoid_bias_router_topk(moe_logits_.get(), b.moe_router_bias, moe_ids_.get(), moe_weights_.get(), T, dm.experts,
                             dm.top_k, dm.routed_scale, stream_);

    // 2. Latent down proj -> MXFP4 routed experts -> expert_norm -> latent up proj
    run_linear(s_in, b.moe_down_proj, moe_lat_.get(), T, act);
    constexpr int64_t kMxfp4GroupedMinM = 17;
    if (T >= kMxfp4GroupedMinM) {
        moe_group_routes(moe_ids_.get(), T, dm.top_k, dm.experts, moe_ws_.get(), moe_ws_.size(), moe_err_.get(),
                         stream_);
        linear_mxfp4_experts_gather_clamped_relu2_grouped(moe_lat_.get(), b.experts_w1, dm.experts, moe_ws_.get(),
                                                          moe_ws_.size(), T, dm.top_k, moe_h_.get(), dm.clamp_scale,
                                                          act, stream_);
        linear_mxfp4_experts_combine_grouped(moe_h_.get(), b.experts_w2, dm.experts, moe_ids_.get(), moe_weights_.get(),
                                             moe_ws_.get(), moe_ws_.size(), moe_partial_.get(), T, dm.top_k,
                                             moe_e_acc_.get(), act, stream_);
    } else if (T >= 2) {
        moe_dedup_small(moe_ids_.get(), T, dm.top_k, dm.experts, moe_ws_.get(), moe_ws_.size(), moe_err_.get(),
                        stream_);
        linear_mxfp4_experts_gather_clamped_relu2_dedup(moe_lat_.get(), b.experts_w1, dm.experts, moe_ws_.get(),
                                                        moe_ws_.size(), T, dm.top_k, moe_h_.get(), dm.clamp_scale, act,
                                                        stream_);
        linear_mxfp4_experts_combine_dedup(moe_h_.get(), b.experts_w2, dm.experts, moe_ids_.get(), moe_weights_.get(),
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

    // 3. Shared expert (out = shared(f_in) or ht4_sc_.y_f32 when shared_from_rot)
    if (shared_from_rot) {
        linear_ht4_raw(ht4_sc_.x_f16, b.shared_w1.ht4, ht4_sc_.y_f32, T, stream_);
        fwht128_out_clamped_relu2_fwht128_in_f16(ht4_sc_.y_f32, b.shared_w1.ht4.sv, b.shared_w2.ht4.su, ht4_sc_.x_f16, T,
                                                 dm.exp_hidden, dm.clamp_scale, act, stream_);
        linear_ht4_raw(ht4_sc_.x_f16, b.shared_w2.ht4, ht4_sc_.y_f32, T, stream_);
    } else {
        run_linear(f_in, b.shared_w1, moe_h_.get(), T, act);
        clamped_relu2(moe_h_.get(), moe_h_.get(), T * dm.exp_hidden, dm.clamp_scale, act, stream_);
        run_linear(moe_h_.get(), b.shared_w2, out, T, act);
    }
}

void Mistral5Session::run_block(int seq, int64_t b_idx, int64_t T, int64_t pos0, bool save_verify) {
    const auto &dm = model_.dims();
    const Act act = model_.act();
    const Mistral5BlockInfo &bi = dm.blocks[static_cast<size_t>(b_idx)];
    const Mistral5Model::Block &b = model_.block(b_idx);
    SeqState &st = seqs_[static_cast<size_t>(seq)];

    // 1. Mixer
    bool mixer_y_rot_ready = false;
    const float *mixer_sv = nullptr;
    if (bi.mixer == 'M') {
        const size_t g = static_cast<size_t>(bi.state_idx);
        const GdpState &gs_in = st.gdp[g];
        GdpState &gs_out = save_verify ? st.gdp_spare[g] : st.gdp[g];
        const int64_t gdp_c = dm.gdp_conv_c(), gdp_o = dm.gdp_o_dim();
        void *proj_dst = (save_verify && T > 1) ? verify_gdp_proj_[g].get() : gdp_proj_.get();
        void *db_dst = (save_verify && T > 1) ? verify_gdp_db_[g].get() : gdp_db_.get();

        if (b.gdp_in_proj.bits == 10) {
            ht4_sc_.ensure_x(T * b.gdp_in_proj.ht4.K);
            ht4_sc_.ensure_y(T * b.gdp_in_proj.ht4.N);
            wide_residual_read_rmsnorm_fwht128_in_f16(streams_.get(), b.attn_read_logit, b.attn_norm,
                                                      b.gdp_in_proj.ht4.su, x_buf_.get(), ht4_sc_.x_f16, T, dm.num_res,
                                                      dm.d, dm.norm_eps, act, stream_);
            linear_ht4_from_rot(ht4_sc_.x_f16, b.gdp_in_proj.ht4, proj_dst, ht4_sc_.y_f32, T, act, stream_);
        } else {
            wide_residual_read_rmsnorm(streams_.get(), b.attn_read_logit, b.attn_norm, x_buf_.get(), T, dm.num_res, dm.d,
                                       dm.norm_eps, act, stream_);
            run_linear(x_buf_.get(), b.gdp_in_proj, proj_dst, T, act);
        }
        if (T >= 32 && (dm.d % 64) == 0) {
            linear_bf16w_wmma(x_buf_.get(), b.gdp_decay_beta, db_dst, T, dm.gdp_hv + dm.gdp_hv * dm.gdp_nh, dm.d, act,
                              act, stream_);
        } else {
            linear_bf16w(x_buf_.get(), b.gdp_decay_beta, db_dst, T, dm.gdp_hv + dm.gdp_hv * dm.gdp_nh, dm.d, act, act,
                         stream_);
        }

        GdpFrontShape fs;
        fs.T = T;
        fs.Hk = dm.gdp_hk;
        fs.Dk = dm.gdp_dk;
        fs.Hv = dm.gdp_hv;
        fs.Dv = dm.gdp_dv;
        fs.nh = dm.gdp_nh;
        fs.in_ts = gdp_c + gdp_o;
        fs.db_ts = dm.gdp_hv + dm.gdp_hv * dm.gdp_nh;
        gdp_front(proj_dst, db_dst, fs, b.gdp_conv1d, gs_in.conv.get(), gs_out.conv.get(), pos0 == 0, b.gdp_A_log,
                  b.gdp_dt_bias, gdp_qkv_.get(), gdp_beta_.get(), gdp_g_.get(), act, stream_);
        gdp_delta_rule(gdp_qkv_.get(), gdp_beta_.get(), gdp_g_.get(), T, dm.gdp_hk, dm.gdp_dk, dm.gdp_hv, dm.gdp_dv,
                       dm.gdp_nh, gs_in.s.get(), gs_out.s.get(), pos0 == 0, gdp_out_.get(), act, stream_,
                       GdpPath::Auto, gdp_wy_ws_.get());
        if (b.gdp_wo.bits == 10 && T <= 16 && dm.gdp_dv == 64 && (dm.gdp_hv % 2) == 0) {
            ht4_sc_.ensure_x(T * b.gdp_wo.ht4.K);
            ht4_sc_.ensure_y(T * b.gdp_wo.ht4.N);
            gdp_gated_rmsnorm_fwht128_in_f16(gdp_out_.get(), proj_dst, fs.in_ts, gdp_c, b.gdp_o_norm,
                                             b.gdp_wo.ht4.su, ht4_sc_.x_f16, T, dm.gdp_hv, dm.gdp_dv, dm.norm_eps, act,
                                             stream_);
            linear_ht4_raw(ht4_sc_.x_f16, b.gdp_wo.ht4, ht4_sc_.y_f32, T, stream_);
            mixer_y_rot_ready = true;
            mixer_sv = b.gdp_wo.ht4.sv;
        } else {
            gdp_gated_rmsnorm(gdp_out_.get(), proj_dst, fs.in_ts, gdp_c, b.gdp_o_norm, gdp_normed_.get(), T, dm.gdp_hv,
                              dm.gdp_dv, dm.norm_eps, act, stream_);
            run_linear(gdp_normed_.get(), b.gdp_wo, mixer_out_.get(), T, act);
        }
    } else {
        bool x_rot_ready = false;
        if (b.attn_qkv.bits == 10) {
            ht4_sc_.ensure_x(T * b.attn_qkv.ht4.K);
            wide_residual_read_rmsnorm_fwht128_in_f16(streams_.get(), b.attn_read_logit, b.attn_norm,
                                                      b.attn_qkv.ht4.su, x_buf_.get(), ht4_sc_.x_f16, T, dm.num_res,
                                                      dm.d, dm.norm_eps, act, stream_);
            x_rot_ready = true;
        } else {
            wide_residual_read_rmsnorm(streams_.get(), b.attn_read_logit, b.attn_norm, x_buf_.get(), T, dm.num_res, dm.d,
                                       dm.norm_eps, act, stream_);
        }
        mixer_y_rot_ready =
            run_dsa_block(b, st.dsa[static_cast<size_t>(bi.state_idx)], x_buf_.get(), mixer_out_.get(), T, pos0,
                          x_rot_ready);
        if (mixer_y_rot_ready) mixer_sv = b.attn_wo.ht4.sv;
    }

    // MoE shortcut reads streams BEFORE mixer wide_residual_write!
    if (bi.ffn == 'E') {
        wide_residual_read_rmsnorm(streams_.get(), b.moe_shortcut_read_logit, b.moe_shortcut_pre_norm, s_in_buf_.get(),
                                   T, dm.num_res, dm.d, dm.norm_eps, act, stream_);
    }

    if (mixer_y_rot_ready) {
        fwht128_out_wide_residual_write(streams_.get(), ht4_sc_.y_f32, mixer_sv, nullptr, b.attn_write_logit,
                                        b.attn_ret_logit, dm.max_forget, T, dm.num_res, dm.d, act, stream_);
    } else {
        wide_residual_write(streams_.get(), mixer_out_.get(), nullptr, b.attn_write_logit, b.attn_ret_logit,
                            dm.max_forget, T, dm.num_res, dm.d, act, stream_);
    }

    // 2. FFN
    if (bi.ffn == '-') {
        if (b.ffn_w1.bits == 10 && b.ffn_w2.bits == 10 && T <= 16) {
            ht4_sc_.ensure_x(T * std::max(b.ffn_w1.ht4.K, b.ffn_w2.ht4.K));
            ht4_sc_.ensure_y(T * std::max(b.ffn_w1.ht4.N, b.ffn_w2.ht4.N));
            wide_residual_read_rmsnorm_fwht128_in_f16(streams_.get(), b.ffn_read_logit, b.ffn_norm, b.ffn_w1.ht4.su,
                                                      nullptr, ht4_sc_.x_f16, T, dm.num_res, dm.d, dm.norm_eps, act,
                                                      stream_);
            linear_ht4_raw(ht4_sc_.x_f16, b.ffn_w1.ht4, ht4_sc_.y_f32, T, stream_);
            fwht128_out_clamped_relu2_fwht128_in_f16(ht4_sc_.y_f32, b.ffn_w1.ht4.sv, b.ffn_w2.ht4.su, ht4_sc_.x_f16,
                                                     T, dm.hidden_dim, dm.clamp_scale, act, stream_);
            linear_ht4_raw(ht4_sc_.x_f16, b.ffn_w2.ht4, ht4_sc_.y_f32, T, stream_);
            fwht128_out_wide_residual_write(streams_.get(), ht4_sc_.y_f32, b.ffn_w2.ht4.sv, nullptr, b.ffn_write_logit,
                                            b.ffn_ret_logit, dm.max_forget, T, dm.num_res, dm.d, act, stream_);
        } else {
            wide_residual_read_rmsnorm(streams_.get(), b.ffn_read_logit, b.ffn_norm, x_buf_.get(), T, dm.num_res, dm.d,
                                       dm.norm_eps, act, stream_);
            run_linear(x_buf_.get(), b.ffn_w1, ffn_mid_.get(), T, act);
            clamped_relu2(ffn_mid_.get(), ffn_mid_.get(), T * dm.hidden_dim, dm.clamp_scale, act, stream_);
            run_linear(ffn_mid_.get(), b.ffn_w2, ffn_out_.get(), T, act);
            wide_residual_write(streams_.get(), ffn_out_.get(), nullptr, b.ffn_write_logit, b.ffn_ret_logit,
                                dm.max_forget, T, dm.num_res, dm.d, act, stream_);
        }
    } else if (bi.ffn == 'E') {
        const bool shared_rot = (b.moe_down_proj.bits != 10 && b.moe_up_proj.bits != 10 &&
                                 b.shared_w1.bits == 10 && b.shared_w2.bits == 10 && T <= 16);
        if (shared_rot) {
            ht4_sc_.ensure_x(T * std::max(b.shared_w1.ht4.K, b.shared_w2.ht4.K));
            ht4_sc_.ensure_y(T * std::max(b.shared_w1.ht4.N, b.shared_w2.ht4.N));
            wide_residual_read_rmsnorm_fwht128_in_f16(streams_.get(), b.ffn_read_logit, b.ffn_norm, b.shared_w1.ht4.su,
                                                      nullptr, ht4_sc_.x_f16, T, dm.num_res, dm.d, dm.norm_eps, act,
                                                      stream_);
            run_moe_ffn(b, s_in_buf_.get(), nullptr, ffn_out_.get(), T, /*shared_from_rot=*/true);
            fwht128_out_wide_residual_write(streams_.get(), ht4_sc_.y_f32, b.shared_w2.ht4.sv, routed_out_.get(),
                                            b.ffn_write_logit, b.ffn_ret_logit, dm.max_forget, T, dm.num_res, dm.d, act,
                                            stream_);
        } else {
            wide_residual_read_rmsnorm(streams_.get(), b.ffn_read_logit, b.ffn_norm, x_buf_.get(), T, dm.num_res, dm.d,
                                       dm.norm_eps, act, stream_);
            run_moe_ffn(b, s_in_buf_.get(), x_buf_.get(), ffn_out_.get(), T, /*shared_from_rot=*/false);
            wide_residual_write(streams_.get(), ffn_out_.get(), routed_out_.get(), b.ffn_write_logit, b.ffn_ret_logit,
                                dm.max_forget, T, dm.num_res, dm.d, act, stream_);
        }
    }
}

std::vector<float> Mistral5Session::forward(const std::vector<int32_t> &ids, int64_t n_logits, int seq) {
    return forward_impl(ids, n_logits, seq, /*save_verify=*/false);
}

std::vector<float> Mistral5Session::forward_verify(const std::vector<int32_t> &ids, int64_t n_logits, int seq) {
    SeqState &st = seqs_.at(static_cast<size_t>(seq));
    STRIX_CHECK(!st.verify_pending, "Mistral5Session::forward_verify: already pending on seq ", seq);
    STRIX_CHECK(static_cast<int64_t>(ids.size()) <= kMaxVerifyRows, "Mistral5Session::forward_verify: T=", ids.size(),
                " > ", kMaxVerifyRows);
    if (use_mtp_) {
        STRIX_HIP_CHECK(hipMemcpyAsync(st.verify_prev_h.get(), st.last_h.get(), st.last_h.size(),
                                       hipMemcpyDeviceToDevice, stream_),
                        "verify save last_h");
    }
    st.verify_pos0 = st.pos;
    st.verify_T = static_cast<int64_t>(ids.size());
    st.verify_pending = true;
    return forward_impl(ids, n_logits, seq, /*save_verify=*/true);
}

void Mistral5Session::keep_verify(int seq, int64_t rows) {
    SeqState &st = seqs_.at(static_cast<size_t>(seq));
    STRIX_CHECK(st.verify_pending, "Mistral5Session::keep_verify: no verify pending on seq ", seq);
    STRIX_CHECK(rows >= 1 && rows <= st.verify_T, "Mistral5Session::keep_verify: invalid rows=", rows);
    if (rows == st.verify_T) {
        std::swap(st.gdp, st.gdp_spare);
    } else {
        const auto &dm = model_.dims();
        const Act act = model_.act();
        const int64_t gdp_c = dm.gdp_conv_c(), gdp_o = dm.gdp_o_dim();
        const int64_t in_ts = gdp_c + gdp_o, db_ts = dm.gdp_hv + dm.gdp_hv * dm.gdp_nh;
        for (size_t g = 0; g < st.gdp.size(); ++g) {
            GdpFrontShape fs;
            fs.T = rows;
            fs.Hk = dm.gdp_hk;
            fs.Dk = dm.gdp_dk;
            fs.Hv = dm.gdp_hv;
            fs.Dv = dm.gdp_dv;
            fs.nh = dm.gdp_nh;
            fs.in_ts = in_ts;
            fs.db_ts = db_ts;
            int64_t blk_i = -1;
            for (int64_t b = 0; b < dm.n_blocks; ++b) {
                if (dm.blocks[static_cast<size_t>(b)].mixer == 'M' &&
                    dm.blocks[static_cast<size_t>(b)].state_idx == static_cast<int>(g)) {
                    blk_i = b;
                    break;
                }
            }
            const Mistral5Model::Block &b = model_.block(blk_i);
            gdp_front(verify_gdp_proj_[g].get(), verify_gdp_db_[g].get(), fs, b.gdp_conv1d, st.gdp[g].conv.get(),
                      st.gdp[g].conv.get(), st.verify_pos0 == 0, b.gdp_A_log, b.gdp_dt_bias, gdp_qkv_.get(),
                      gdp_beta_.get(), gdp_g_.get(), act, stream_);
            gdp_delta_rule(gdp_qkv_.get(), gdp_beta_.get(), gdp_g_.get(), rows, dm.gdp_hk, dm.gdp_dk, dm.gdp_hv,
                           dm.gdp_dv, dm.gdp_nh, st.gdp[g].s.get(), st.gdp[g].s.get(), st.verify_pos0 == 0,
                           gdp_out_.get(), act, stream_);
        }
        if (use_mtp_) {
            STRIX_HIP_CHECK(hipMemcpyAsync(st.last_h.get(),
                                           verify_h_post_.get() + static_cast<size_t>(rows - 1) * dm.d * elem_bytes_,
                                           static_cast<size_t>(dm.d) * elem_bytes_, hipMemcpyDeviceToDevice, stream_),
                            "keep_verify restore last_h");
            st.mtp_pos = st.verify_pos0 + rows - 1;
        }
        st.pos = st.verify_pos0 + rows;
        STRIX_HIP_CHECK(hipStreamSynchronize(stream_), "keep_verify sync");
    }
    st.verify_pending = false;
}

void Mistral5Session::drop_verify(int seq) {
    SeqState &st = seqs_.at(static_cast<size_t>(seq));
    STRIX_CHECK(st.verify_pending, "Mistral5Session::drop_verify: no verify pending on seq ", seq);
    if (use_mtp_) {
        STRIX_HIP_CHECK(hipMemcpyAsync(st.last_h.get(), st.verify_prev_h.get(), st.last_h.size(),
                                       hipMemcpyDeviceToDevice, stream_),
                        "drop_verify restore last_h");
        st.mtp_pos = std::max<int64_t>(0, st.verify_pos0 - 1);
        STRIX_HIP_CHECK(hipStreamSynchronize(stream_), "drop_verify sync");
    }
    st.pos = st.verify_pos0;
    st.verify_pending = false;
}

std::vector<float> Mistral5Session::forward_impl(const std::vector<int32_t> &ids, int64_t n_logits, int seq,
                                                 bool save_verify) {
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
    run_embedding_lookup(ids_dev_.get(), T, streams_.get(), dm.num_res, dm.num_res * dm.d);

    for (int64_t i = 0; i < dm.n_blocks; ++i) {
        run_block(seq, i, T, pos0, save_verify);
    }

    st.pos += T;
    std::vector<float> out_logits;
    const bool do_cands = want_cands_ && n_logits > 0;
    const int64_t cands_n_valid = cand_n_valid_;
    const uint32_t *cands_mask_bits = mask_bits_host_;
    const int64_t cands_mask_rows = mask_rows_;
    const int64_t cands_mask_words = mask_words_;
    want_cands_ = false;

    if (n_logits > 0 || use_mtp_) {
        wide_residual_read_rmsnorm(streams_.get(), model_.readout_logit(), model_.final_norm(), x_buf_.get(), T,
                                   dm.num_res, dm.d, dm.norm_eps, act, stream_);
        if (save_verify && use_mtp_ && T > 1) {
            STRIX_HIP_CHECK(hipMemcpyAsync(verify_h_post_.get(), x_buf_.get(),
                                           static_cast<size_t>(T * dm.d) * elem_bytes_, hipMemcpyDeviceToDevice,
                                           stream_),
                            "save verify h_post");
        }

        if (use_mtp_) {
            // Populate st.mtp_dsa KV + indexer caches for all newly completed (h_post[t], emb[t+1]) pairs.
            const int64_t n_pairs = (pos0 == 0) ? (T - 1) : T;
            const int64_t mtp_pos0 = (pos0 == 0) ? 0 : (pos0 - 1);
            if (n_pairs > 0) {
                const auto &mtp = model_.mtp();
                const int64_t mc = std::min<int64_t>(max_chunk_, 512);
                const QWeightView kv_proj = slice_rows(mtp.block.attn_qkv, dm.q_dim(), 2 * dm.kv_dim());
                for (int64_t off = 0; off < n_pairs; off += mc) {
                    const int64_t cn = std::min(mc, n_pairs - off);
                    const int32_t *id_ptr = ids_dev_.get() + (pos0 == 0 ? 1 : 0) + off;
                    run_embedding_lookup(id_ptr, cn, mtp_emb_batch_.get());
                    if (pos0 > 0 && off == 0) {
                        STRIX_HIP_CHECK(hipMemcpyAsync(mtp_h_batch_.get(), st.last_h.get(),
                                                       static_cast<size_t>(dm.d) * elem_bytes_,
                                                       hipMemcpyDeviceToDevice, stream_),
                                        "mtp catchup prev last_h");
                        if (cn > 1) {
                            STRIX_HIP_CHECK(hipMemcpyAsync(mtp_h_batch_.get() + static_cast<size_t>(dm.d) * elem_bytes_,
                                                           x_buf_.get(), static_cast<size_t>((cn - 1) * dm.d) * elem_bytes_,
                                                           hipMemcpyDeviceToDevice, stream_),
                                            "mtp catchup h_post");
                        }
                    } else {
                        const int64_t h_start = (pos0 == 0) ? off : (off - 1);
                        STRIX_HIP_CHECK(hipMemcpyAsync(mtp_h_batch_.get(),
                                                       x_buf_.get() + static_cast<size_t>(h_start * dm.d) * elem_bytes_,
                                                       static_cast<size_t>(cn * dm.d) * elem_bytes_,
                                                       hipMemcpyDeviceToDevice, stream_),
                                        "mtp catchup h_post");
                    }
                    rmsnorm_standard(mtp_emb_batch_.get(), mtp.mtp_norm_e, mtp_emb_batch_.get(), cn, dm.d, dm.norm_eps,
                                     act, stream_);
                    rmsnorm_standard(mtp_h_batch_.get(), mtp.mtp_norm_h, mtp_h_batch_.get(), cn, dm.d, dm.norm_eps, act,
                                     stream_);
                    concat_last_dim(mtp_emb_batch_.get(), mtp_h_batch_.get(), mtp_cat_batch_.get(), cn, dm.d, act,
                                    stream_);
                    run_linear(mtp_cat_batch_.get(), mtp.mtp_linear, mtp_h_batch_.get(), cn, act);
                    rmsnorm_standard(mtp_h_batch_.get(), mtp.block.attn_norm, mtp_h_batch_.get(), cn, dm.d, dm.norm_eps,
                                     act, stream_);
                    run_linear(mtp_h_batch_.get(), kv_proj, dsa_qkv_.get(), cn, act);
                    split_dsa_qkv_and_cache(dsa_qkv_.get(), nullptr, st.mtp_dsa.k_cache.get(),
                                            st.mtp_dsa.v_cache.get(), cn, mtp_pos0 + off, /*q_dim=*/0, dm.kv_dim(),
                                            act, stream_);
                    if (cn >= 16 && (dm.d % 64) == 0) {
                        linear_bf16w_wmma(mtp_h_batch_.get(), mtp.block.idx_wk, idx_k_.get(), cn, dm.idx_dim, dm.d, act,
                                          act, stream_);
                    } else {
                        linear_bf16w(mtp_h_batch_.get(), mtp.block.idx_wk, idx_k_.get(), cn, dm.idx_dim, dm.d, act, act,
                                     stream_);
                    }
                    layernorm_f32(idx_k_.get(), mtp.block.idx_k_norm_w, mtp.block.idx_k_norm_b, idx_k_.get(), cn,
                                  dm.idx_dim, dm.dsa_norm_eps, act, act, stream_);
                    copy_k_idx(idx_k_.get(), st.mtp_dsa.k_idx_cache.get(), cn, mtp_pos0 + off, dm.idx_dim, act,
                               stream_);
                }
            }
            STRIX_HIP_CHECK(hipMemcpyAsync(st.last_h.get(),
                                           x_buf_.get() + static_cast<size_t>(T - 1) * dm.d * elem_bytes_,
                                           static_cast<size_t>(dm.d) * elem_bytes_, hipMemcpyDeviceToDevice, stream_),
                            "save last_h");
            st.mtp_pos = st.pos - 1;
        }

        if (n_logits > 0) {
            const void *lm_in = x_buf_.get() + static_cast<size_t>(T - n_logits) * dm.d * elem_bytes_;
            if (do_cands) {
                ensure_cand_ws(n_logits, cands_n_valid);
                auto *cd = reinterpret_cast<LogitCand *>(cand_dev_.get());
                auto *nan_ptr = reinterpret_cast<uint32_t *>(cd + n_logits * kLogitCands);
                const bool use_lm_2s = model_.has_lm_head_2s() && act == Act::BF16 && cands_mask_rows == 0 &&
                                       bias_host_.empty();
                if (use_lm_2s) {
                    const auto &h = model_.lm_head_2s();
                    ensure_draft2s_ws(std::max<int64_t>(kMaxVerifyRows, n_logits), h.V, h.R, h.cap);
                    Draft2SParams params{h.E_bf16.get(), h.P_q4.view(), model_.lm_head().q8,
                                         h.row_map.size() ? h.row_map.get() : nullptr, h.R, h.V, h.M_cand, h.cap};
                    draft2s_forward(lm_in, params, n_logits, std::min(cands_n_valid, h.V), nullptr, nullptr, nullptr,
                                    nullptr, nullptr, cd, nan_ptr, nullptr, draft2s_ws_.get(), draft2s_ws_bytes_,
                                    stream_);
                } else {
                    if (n_logits > max_logits_rows_) {
                        max_logits_rows_ = n_logits;
                        logits_buf_ = DeviceBuffer<float>(static_cast<size_t>(max_logits_rows_ * dm.vocab), "logits_buf");
                    }
                    run_linear(lm_in, model_.lm_head(), logits_buf_.get(), n_logits, Act::F32);
                    if (cands_mask_rows > 0) {
                        const size_t mw = static_cast<size_t>(cands_mask_rows * cands_mask_words);
                        if (mask_dev_.size() < mw) mask_dev_ = DeviceBuffer<uint32_t>(mw, "mask_dev");
                        STRIX_HIP_CHECK(hipMemcpyAsync(mask_dev_.get(), cands_mask_bits, mw * 4, hipMemcpyHostToDevice,
                                                       stream_),
                                        "mask h2d");
                    }
                    if (!bias_host_.empty()) {
                        if (bias_dev_.size() < bias_host_.size())
                            bias_dev_ = DeviceBuffer<LogitBiasEntry>(bias_host_.size(), "bias_dev");
                        STRIX_HIP_CHECK(hipMemcpyAsync(bias_dev_.get(), bias_host_.data(),
                                                       bias_host_.size() * sizeof(LogitBiasEntry),
                                                       hipMemcpyHostToDevice, stream_),
                                        "bias h2d");
                        logits_bias(logits_buf_.get(), n_logits, dm.vocab, bias_dev_.get(),
                                    static_cast<int64_t>(bias_host_.size()), stream_);
                    }
                    logits_topk(logits_buf_.get(), n_logits, dm.vocab, cands_n_valid, cd, nan_ptr, cand_ws_.get(),
                                cand_ws_bytes_, stream_, cands_mask_rows > 0 ? mask_dev_.get() : nullptr,
                                cands_mask_rows > 0 ? cands_mask_words : 0);
                }
                cands_.rows = n_logits;
                cands_.cand.resize(static_cast<size_t>(n_logits * kLogitCands));
                cands_.nan.resize(static_cast<size_t>(n_logits));
                STRIX_HIP_CHECK(hipMemcpyAsync(cands_.cand.data(), cd,
                                               cands_.cand.size() * sizeof(LogitCand), hipMemcpyDeviceToHost, stream_),
                                "cands d2h");
                STRIX_HIP_CHECK(hipMemcpyAsync(cands_.nan.data(), nan_ptr, cands_.nan.size() * sizeof(uint32_t),
                                               hipMemcpyDeviceToHost, stream_),
                                "cands nan d2h");
            } else {
                if (n_logits > max_logits_rows_) {
                    max_logits_rows_ = n_logits;
                    logits_buf_ = DeviceBuffer<float>(static_cast<size_t>(max_logits_rows_ * dm.vocab), "logits_buf");
                }
                run_linear(lm_in, model_.lm_head(), logits_buf_.get(), n_logits, Act::F32);
                out_logits.resize(static_cast<size_t>(n_logits * dm.vocab));
                STRIX_HIP_CHECK(hipMemcpyAsync(out_logits.data(), logits_buf_.get(), out_logits.size() * sizeof(float),
                                               hipMemcpyDeviceToHost, stream_),
                                "logits d2h");
            }
        }
    }

    EmbeddingError err_host{};
    STRIX_HIP_CHECK(hipMemcpyAsync(&err_host, emb_err_.get(), sizeof(err_host), hipMemcpyDeviceToHost, stream_),
                    "emb_err d2h");
    STRIX_HIP_CHECK(hipStreamSynchronize(stream_), "forward sync");
    report_embedding_error(err_host, dm.vocab);
    return out_logits;
}

void Mistral5Session::run_embedding_lookup(const int32_t *ids, int64_t n, void *out, int64_t copies,
                                           int64_t out_ts) {
    const auto &dm = model_.dims();
    const Act act = model_.act();
    if (model_.embed_is_q8()) {
        embedding_lookup(ids, n, model_.embed_q8(), out, act, emb_err_.get(), stream_, copies, out_ts);
    } else {
        embedding_lookup(ids, n, model_.embed(), dm.vocab, dm.d, out, act, emb_err_.get(), stream_, copies, out_ts);
    }
}

void Mistral5Session::run_mtp_body(int seq, int32_t token_id, int64_t step) {
    STRIX_CHECK(use_mtp_, "Mistral5Session::run_mtp_body: MTP is disabled or model has no MTP head");
    const auto &dm = model_.dims();
    const Act act = model_.act();
    const auto &mtp = model_.mtp();
    SeqState &st = seqs_.at(static_cast<size_t>(seq));
    const int64_t pos0 = st.mtp_pos + step;
    STRIX_CHECK(pos0 < cap_, "Mistral5Session::run_mtp_body: capacity exceeded");

    const void *h_src = (step == 0) ? st.last_h.get() : st.mtp_chain_h.get();
    STRIX_HIP_CHECK(hipMemcpyAsync(ids_dev_.get(), &token_id, 4, hipMemcpyHostToDevice, stream_), "mtp id h2d");
    reset_embedding_error(emb_err_.get(), stream_);
    run_embedding_lookup(ids_dev_.get(), 1, mtp_emb_.get());

    rmsnorm_standard(mtp_emb_.get(), mtp.mtp_norm_e, mtp_emb_.get(), 1, dm.d, dm.norm_eps, act, stream_);
    rmsnorm_standard(h_src, mtp.mtp_norm_h, mtp_h_.get(), 1, dm.d, dm.norm_eps, act, stream_);
    // Empirically verified order: [e, h]
    concat_last_dim(mtp_emb_.get(), mtp_h_.get(), mtp_cat_.get(), 1, dm.d, act, stream_);
    run_linear(mtp_cat_.get(), mtp.mtp_linear, mtp_h_.get(), 1, act);

    // Empirically verified shortcut_moe_pre_norm runs BEFORE attention residual add
    rmsnorm_standard(mtp_h_.get(), mtp.block.moe_shortcut_pre_norm, s_in_buf_.get(), 1, dm.d, dm.norm_eps, act,
                     stream_);
    rmsnorm_standard(mtp_h_.get(), mtp.block.attn_norm, x_buf_.get(), 1, dm.d, dm.norm_eps, act, stream_);
    run_dsa_block(mtp.block, st.mtp_dsa, x_buf_.get(), mixer_out_.get(), 1, pos0);
    residual_add(mtp_h_.get(), mixer_out_.get(), mtp_h_.get(), dm.d, act, stream_);

    rmsnorm_standard(mtp_h_.get(), mtp.block.ffn_norm, x_buf_.get(), 1, dm.d, dm.norm_eps, act, stream_);
    run_moe_ffn(mtp.block, s_in_buf_.get(), x_buf_.get(), ffn_out_.get(), 1);
    residual_add(ffn_out_.get(), routed_out_.get(), ffn_out_.get(), dm.d, act, stream_);
    residual_add(mtp_h_.get(), ffn_out_.get(), mtp_h_.get(), dm.d, act, stream_);

    rmsnorm_standard(mtp_h_.get(), mtp.mtp_norm, x_buf_.get(), 1, dm.d, dm.norm_eps, act, stream_);
    STRIX_HIP_CHECK(hipMemcpyAsync(st.mtp_chain_h.get(), x_buf_.get(), static_cast<size_t>(dm.d) * elem_bytes_,
                                   hipMemcpyDeviceToDevice, stream_),
                    "save mtp_chain_h");
}

std::vector<float> Mistral5Session::forward_mtp(int32_t token_id, int64_t step, int seq) {
    const auto &dm = model_.dims();
    run_mtp_body(seq, token_id, step);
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

Mistral5Session::MtpTop2 Mistral5Session::forward_mtp_top2(int seq, int32_t token_id, int64_t step, float inv_T) {
    const auto &dm = model_.dims();
    const Act act = model_.act();
    run_mtp_body(seq, token_id, step);

    const float eff_inv_T = (inv_T > 0.0f && std::isfinite(inv_T)) ? inv_T : 1.0f;
    if (model_.has_draft_head_2s() && act == Act::BF16) {
        const auto &h = model_.draft_head_2s();
        ensure_draft2s_ws(kMaxVerifyRows, h.V, h.R, h.cap);
        STRIX_HIP_CHECK(hipMemcpyAsync(inv_T_dev_.get(), &eff_inv_T, sizeof(float), hipMemcpyHostToDevice, stream_),
                        "inv_T h2d");
        Draft2SParams params{h.E_bf16.get(), h.P_q4.view(), model_.lm_head().q8,
                             h.row_map.size() ? h.row_map.get() : nullptr, h.R, h.V, h.M_cand, h.cap};
        draft2s_forward(x_buf_.get(), params, 1, h.V, inv_T_dev_.get(), zero_err_.get(), zero_err_.get(),
                        zero_err_.get(), emb_err_.get(), nullptr, nullptr, mtp_pick_dev_.get(), draft2s_ws_.get(),
                        draft2s_ws_bytes_, stream_);
    } else {
        const QWeightView &dw = model_.draft_head();
        run_linear(x_buf_.get(), dw, logits_buf_.get(), 1, Act::F32);
        mtp_pick(logits_buf_.get(), dw.N(), eff_inv_T, zero_err_.get(), zero_err_.get(), zero_err_.get(),
                 emb_err_.get(), mtp_pick_dev_.get(), stream_);
    }

    MtpPick p{};
    STRIX_HIP_CHECK(hipMemcpyAsync(&p, mtp_pick_dev_.get(), sizeof(MtpPick), hipMemcpyDeviceToHost, stream_),
                    "mtp_pick d2h");
    STRIX_HIP_CHECK(hipStreamSynchronize(stream_), "forward_mtp_top2 sync");
    report_embedding_error(p.emb, dm.vocab);
    int32_t best = p.best;
    if (!model_.has_draft_head_2s() && !model_.compact_to_vocab().empty() && !p.nan) {
        best = model_.compact_to_vocab().at(static_cast<size_t>(best));
    }
    return {best, p.best_v, p.second_v, p.nan != 0, p.p_top1};
}

Mistral5Session::MtpCands Mistral5Session::forward_mtp_cands(int seq, int32_t token_id, int64_t step, float inv_T,
                                                             int64_t n_valid) {
    const auto &dm = model_.dims();
    const Act act = model_.act();
    run_mtp_body(seq, token_id, step);

    const float eff_inv_T = (inv_T > 0.0f && std::isfinite(inv_T)) ? inv_T : 1.0f;
    bool used_2s = false;
    if (model_.has_draft_head_2s() && act == Act::BF16) {
        used_2s = true;
        const auto &h = model_.draft_head_2s();
        ensure_draft2s_ws(kMaxVerifyRows, h.V, h.R, h.cap);
        ensure_cand_ws(1, h.V);
        STRIX_HIP_CHECK(hipMemcpyAsync(inv_T_dev_.get(), &eff_inv_T, sizeof(float), hipMemcpyHostToDevice, stream_),
                        "inv_T h2d");
        Draft2SParams params{h.E_bf16.get(), h.P_q4.view(), model_.lm_head().q8,
                             h.row_map.size() ? h.row_map.get() : nullptr, h.R, h.V, h.M_cand, h.cap};
        const int64_t nv = (params.row_map != nullptr || n_valid <= 0) ? h.V : std::min(h.V, n_valid);
        auto *cd = reinterpret_cast<LogitCand *>(cand_dev_.get());
        auto *nan_ptr = reinterpret_cast<uint32_t *>(cd + kLogitCands);
        draft2s_forward(x_buf_.get(), params, 1, nv, inv_T_dev_.get(), zero_err_.get(), zero_err_.get(),
                        zero_err_.get(), emb_err_.get(), cd, nan_ptr, mtp_pick_dev_.get(), draft2s_ws_.get(),
                        draft2s_ws_bytes_, stream_);
    } else {
        const QWeightView &dw = model_.draft_head();
        const int64_t nv = (!model_.compact_to_vocab().empty() || n_valid <= 0) ? dw.N() : std::min(dw.N(), n_valid);
        ensure_cand_ws(1, nv);
        auto *cd = reinterpret_cast<LogitCand *>(cand_dev_.get());
        auto *nan_ptr = reinterpret_cast<uint32_t *>(cd + kLogitCands);
        run_linear(x_buf_.get(), dw, logits_buf_.get(), 1, Act::F32);
        mtp_pick(logits_buf_.get(), dw.N(), eff_inv_T, zero_err_.get(), zero_err_.get(), zero_err_.get(),
                 emb_err_.get(), mtp_pick_dev_.get(), stream_);
        logits_topk(logits_buf_.get(), 1, dw.N(), nv, cd, nan_ptr, cand_ws_.get(), cand_ws_bytes_, stream_);
    }

    MtpPick p{};
    LogitCand cands_host[kLogitCands]{};
    STRIX_HIP_CHECK(hipMemcpyAsync(&p, mtp_pick_dev_.get(), sizeof(MtpPick), hipMemcpyDeviceToHost, stream_),
                    "mtp_pick d2h");
    STRIX_HIP_CHECK(hipMemcpyAsync(cands_host, cand_dev_.get(), sizeof(cands_host), hipMemcpyDeviceToHost, stream_),
                    "mtp_cands d2h");
    STRIX_HIP_CHECK(hipStreamSynchronize(stream_), "forward_mtp_cands sync");
    report_embedding_error(p.emb, dm.vocab);

    MtpCands out;
    out.best = p.best;
    out.best_v = p.best_v;
    out.second_v = p.second_v;
    out.nan = (p.nan != 0);
    out.p_top1 = p.p_top1;
    const bool remap = !used_2s && !model_.compact_to_vocab().empty();
    if (remap && !out.nan) out.best = model_.compact_to_vocab().at(static_cast<size_t>(out.best));
    for (int i = 0; i < kLogitCands; ++i) {
        out.v[i] = cands_host[i].v;
        int32_t cid = cands_host[i].id;
        if (remap && cid >= 0 && cid < static_cast<int32_t>(model_.compact_to_vocab().size())) {
            cid = model_.compact_to_vocab()[static_cast<size_t>(cid)];
        }
        out.id[i] = cid;
    }
    return out;
}

std::vector<uint16_t> Mistral5Session::capture_calibration_hidden_states(const std::vector<int32_t> &prompt_ids,
                                                                       int mtp_probe_steps) {
    STRIX_CHECK(model_.act() == Act::BF16, "capture_calibration_hidden_states: BF16 required");
    STRIX_CHECK(!prompt_ids.empty(), "capture_calibration_hidden_states: empty prompt");
    reset(0);
    const auto &dm = model_.dims();
    std::vector<uint16_t> captured;
    const int64_t chunk_sz = std::min<int64_t>(512, max_chunk_);
    const size_t max_feed = static_cast<size_t>(std::max<int64_t>(1, cap_ - mtp_probe_steps - 16));
    const size_t n_feed = std::min(prompt_ids.size(), max_feed);
    std::vector<float> last_logits;
    for (size_t off = 0; off < n_feed; off += static_cast<size_t>(chunk_sz)) {
        const size_t cnt = std::min<size_t>(static_cast<size_t>(chunk_sz), n_feed - off);
        std::vector<int32_t> ch(prompt_ids.begin() + static_cast<ptrdiff_t>(off),
                                prompt_ids.begin() + static_cast<ptrdiff_t>(off + cnt));
        last_logits = forward(ch, 1, 0);
        const size_t cur = captured.size();
        captured.resize(cur + cnt * static_cast<size_t>(dm.d));
        STRIX_HIP_CHECK(hipMemcpy(captured.data() + cur, x_buf_.get(), cnt * static_cast<size_t>(dm.d) * 2,
                                  hipMemcpyDeviceToHost),
                        "calib readback x_buf");
    }
    auto argmax_tok = [&](const std::vector<float> &lg) -> int32_t {
        return static_cast<int32_t>(std::max_element(lg.begin(), lg.end()) - lg.begin());
    };
    if (use_mtp_ && mtp_probe_steps > 0 && !last_logits.empty()) {
        int32_t next_tok = argmax_tok(last_logits);
        for (int s = 0; s < mtp_probe_steps; ++s) {
            run_mtp_body(0, next_tok, /*step=*/0);
            STRIX_HIP_CHECK(hipStreamSynchronize(stream_), "calib mtp sync");
            const size_t cur = captured.size();
            captured.resize(cur + static_cast<size_t>(dm.d));
            STRIX_HIP_CHECK(hipMemcpy(captured.data() + cur, x_buf_.get(), static_cast<size_t>(dm.d) * 2,
                                      hipMemcpyDeviceToHost),
                            "calib readback mtp x_buf");
            last_logits = forward({next_tok}, 1, 0);
            next_tok = argmax_tok(last_logits);
        }
    }
    reset(0);
    return captured;
}

}  // namespace strix
