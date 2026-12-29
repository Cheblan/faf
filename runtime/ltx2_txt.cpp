#include "runtime/ltx2_txt.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/embedding.hpp"
#include "kernels/linear_wmma.hpp"
#include "kernels/ltx2_dit.hpp"  // ltx2_scale_const
#include "kernels/norm.hpp"
#include "kernels/residual.hpp"
#include "kernels/txt_attn.hpp"  // rope_apply_half, kv_repeat_heads
#include "kernels/wan_txt.hpp"   // umt5_gelu_mul (gelu_pytorch_tanh gate*up)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <vector>

namespace strix {

namespace {

// The shape of a tensor by name, or nullptr. The ltx2_txt.faf carries the checkpoint's verbatim
// names (model.language_model.*); the per-layer attention geometry varies (sliding head_dim 256 /
// full 512), so it is derived from the weight shapes rather than assumed uniform.
const std::vector<int64_t> *faf_shape(const FafFile &f, const std::string &name) {
    for (const auto &t : f.tensors())
        if (t.name == name) return &t.shape;
    return nullptr;
}

bool faf_has(const FafFile &f, const std::string &name) { return faf_shape(f, name) != nullptr; }

// Debug: copy a device bf16 buffer [count] to "<dir>/l<layer>_<tag>.bin". Used by the STRIX_LTX2_TXT_DBG
// hook in forward() to localize a parity divergence to a single sub-op (the parity tool only sees the
// packed hidden states, so a wrong q/k/v/attn/mlp stage is invisible from outside).
void dbg_dump(const char *fn, const std::string &dir, int64_t layer, const char *tag, const void *dev,
              int64_t count, hipStream_t stream) {
    std::vector<uint16_t> h((size_t)count);
    STRIX_HIP_CHECK(hipMemcpy(h.data(), dev, (size_t)count * 2, hipMemcpyDeviceToHost), fn, ": dbg dump ", tag);
    const std::string path = dir + "/l" + std::to_string(layer) + "_" + tag + ".bin";
    std::ofstream f(path, std::ios::binary);
    f.write((const char *)h.data(), (std::streamsize)h.size() * 2);
    std::fprintf(stderr, "ltx2txt: dumped %s (%zu bf16) -> %s\n", tag, (size_t)count, path.c_str());
}

// RoPE inverse frequencies [D/2]. Default RoPE (rope_proportion=1.0): inv_freq[i] = theta^(-2i/D)
// for every i. Proportional RoPE (partial_rotary_factor p<1): only the first D*p/2 frequencies
// rotate; the remaining D/2 - D*p/2 entries are zero (cos=1, sin=0 -> no rotation), matching
// transformers' _compute_proportional_rope_parameters.
DeviceBuffer<float> build_inv_freq(int64_t D, double theta, double rope_proportion) {
    const int64_t rope_angles = (int64_t)(rope_proportion * (double)D / 2.0);
    std::vector<float> f((size_t)D / 2, 0.0f);
    for (int64_t i = 0; i < rope_angles; ++i) f[(size_t)i] = (float)std::pow(theta, -2.0 * (double)i / (double)D);
    return DeviceBuffer<float>::from_host(f, "ltx2txt inv_freq");
}

}  // namespace

Ltx2Txt::Ltx2Txt(const std::string &path, kernels::Act act) : path_(path), act_(act) {
    w_ = std::make_unique<FafDevice>(path, 8);
    const FafFile &f = w_->file();
    const char *fn = "Ltx2Txt";

    // Config rides in the flattened text_encoder config.json under the "txt." meta prefix.
    const int64_t H = std::stoll(f.meta("txt.text_config.hidden_size"));
    const int64_t L = std::stoll(f.meta("txt.text_config.num_hidden_layers"));
    dims_.hidden = H;
    dims_.layers = L;
    dims_.inter = std::stoll(f.meta("txt.text_config.intermediate_size"));
    dims_.vocab = std::stoll(f.meta("txt.text_config.vocab_size"));
    dims_.heads = std::stoll(f.meta("txt.text_config.num_attention_heads"));
    dims_.eps = std::stof(f.meta("txt.text_config.rms_norm_eps"));
    dims_.embed_scale = (float)std::sqrt((double)H);

    embed_w_ = w_->bf16("model.language_model.embed_tokens.weight", {dims_.vocab, H});
    // The reference applies a final RMSNorm (model.language_model.norm) to the LAST hidden state only
    // (its weight is far from 1: mean ~20, max 600), so hidden[48] = norm(layer47_out * layer_scalar).
    final_norm_ = upload_wide("model.language_model.norm.weight", H);
    emb_err_ = DeviceBuffer<uint8_t>(sizeof(kernels::EmbeddingError), "ltx2txt emb_err");

    // Per-layer-type rope: sliding = default RoPE theta 1e4 (head_dim 256, all frequencies rotate);
    // full = proportional RoPE theta 1e6 (head_dim 512, partial_rotary_factor 0.25). Fixed for
    // gemma4-12b-ltx-v1; the per-layer head_dim is re-derived from the weights below.
    inv_freq_sliding_ = build_inv_freq(dims_.sliding_head_dim, dims_.sliding_rope_theta, 1.0);
    inv_freq_full_ = build_inv_freq(dims_.full_head_dim, dims_.full_rope_theta, dims_.full_rope_proportion);
    // v_norm is with_scale=False in the reference (no weight tensor): normalise with a unit scale.
    // Capture the device pointers BEFORE moving the buffers into widened_. upload_wide (final_norm_
    // above) also pushes into widened_, so the ones buffers are NOT at index 0/1: the old
    // widened_[0]/[1] indexing handed sliding layers the final-norm weight (mean ~20) and full layers
    // a 256-wide buffer for their 512-wide rows, corrupting v and every downstream hidden state.
    DeviceBuffer<float> ones_s = DeviceBuffer<float>::from_host(
        std::vector<float>((size_t)dims_.sliding_head_dim, 1.0f), "ltx2txt v_norm ones S");
    DeviceBuffer<float> ones_f = DeviceBuffer<float>::from_host(
        std::vector<float>((size_t)dims_.full_head_dim, 1.0f), "ltx2txt v_norm ones F");
    const float *v_norm_s = ones_s.get();
    const float *v_norm_f = ones_f.get();
    widened_.push_back(std::move(ones_s));
    widened_.push_back(std::move(ones_f));

    layers_.resize(L);
    for (int64_t i = 0; i < L; ++i) {
        const std::string P = "model.language_model.layers." + std::to_string(i) + ".";
        Ltx2TxtLayer &l = layers_[i];

        // Derive the per-layer geometry from the weight shapes.
        const std::vector<int64_t> *qn = faf_shape(f, P + "self_attn.q_norm.weight");
        const std::vector<int64_t> *kp = faf_shape(f, P + "self_attn.k_proj.weight");
        const std::vector<int64_t> *qp = faf_shape(f, P + "self_attn.q_proj.weight");
        STRIX_CHECK(qn != nullptr && kp != nullptr && qp != nullptr, fn, ": layer ", i, " attn weights missing");
        const int64_t hd = (*qn)[0];
        const int64_t kvh = (*kp)[0] / hd;
        STRIX_CHECK((*qp)[0] % hd == 0, fn, ": layer ", i, " q_proj out ", (*qp)[0], " not a multiple of head_dim ", hd);
        l.head_dim = hd;
        l.kv_heads = kvh;
        l.sliding = (hd == dims_.sliding_head_dim);
        STRIX_CHECK(l.sliding || hd == dims_.full_head_dim, fn, ": layer ", i, " unexpected head_dim ", hd);
        const int64_t kvd = kvh * hd;

        l.input_ln = upload_wide(P + "input_layernorm.weight", H);
        l.post_attention_ln = upload_wide(P + "post_attention_layernorm.weight", H);
        l.pre_ff_ln = upload_wide(P + "pre_feedforward_layernorm.weight", H);
        l.post_ff_ln = upload_wide(P + "post_feedforward_layernorm.weight", H);
        l.q_norm = upload_wide(P + "self_attn.q_norm.weight", hd);
        l.k_norm = upload_wide(P + "self_attn.k_norm.weight", hd);
        l.v_norm = l.sliding ? v_norm_s : v_norm_f;  // unit scale (with_scale=False)
        // layer_scalar is a per-layer [1] buffer; ltx2_scale_const wants the host value, so read it
        // back once here rather than dereferencing the device pointer in the forward.
        {
            const uint16_t *ls_bits = w_->bf16(P + "layer_scalar", {1});
            l.layer_scalar_val = read_back_wide(ls_bits, 1, (P + "layer_scalar").c_str())[0];
        }
        if (std::getenv("STRIX_LTX2_TXT_DUMP_SCALAR"))
            std::fprintf(stderr, "ltx2txt: layer %lld layer_scalar = %.6f\n", (long long)i, l.layer_scalar_val);

        l.q_proj = w_->bf16(P + "self_attn.q_proj.weight", {(*qp)[0], H});
        l.k_proj = w_->bf16(P + "self_attn.k_proj.weight", {kvd, H});
        // Full layers have NO v_proj (v = k, attention_k_eq_v); sliding layers do.
        if (faf_has(f, P + "self_attn.v_proj.weight"))
            l.v_proj = w_->bf16(P + "self_attn.v_proj.weight", {kvd, H});
        else
            l.v_proj = nullptr;
        STRIX_CHECK(l.sliding == (l.v_proj != nullptr), fn, ": layer ", i, " v_proj presence != sliding flag");
        const std::vector<int64_t> *op = faf_shape(f, P + "self_attn.o_proj.weight");
        STRIX_CHECK(op != nullptr, fn, ": layer ", i, " o_proj missing");
        l.o_proj = w_->bf16(P + "self_attn.o_proj.weight", {H, (*op)[1]});

        l.gate_proj = w_->bf16(P + "mlp.gate_proj.weight", {dims_.inter, H});
        l.up_proj = w_->bf16(P + "mlp.up_proj.weight", {dims_.inter, H});
        l.down_proj = w_->bf16(P + "mlp.down_proj.weight", {H, dims_.inter});
    }
}

float *Ltx2Txt::upload_wide(const std::string &name, int64_t n) {
    const uint16_t *bits = w_->bf16(name, {n});
    DeviceBuffer<float> buf = DeviceBuffer<float>::from_host(read_back_wide(bits, n, name.c_str()), name);
    float *p = buf.get();
    widened_.push_back(std::move(buf));
    return p;
}

std::vector<float> Ltx2Txt::read_back_wide(const uint16_t *dev_bits, int64_t n, const char *fn) {
    std::vector<uint16_t> bits((size_t)n);
    STRIX_HIP_CHECK(hipMemcpy(bits.data(), dev_bits, (size_t)n * 2, hipMemcpyDeviceToHost), fn, ": read back ", n);
    std::vector<float> out((size_t)n);
    for (int64_t j = 0; j < n; ++j) {
        uint32_t u = (uint32_t)bits[(size_t)j] << 16;
        std::memcpy(&out[(size_t)j], &u, 4);
    }
    return out;
}

DeviceBuffer<float> Ltx2Txt::make_inv_freq(int64_t head_dim, double theta) {
    return build_inv_freq(head_dim, theta, 1.0);
}

void Ltx2TxtScratchBuffers::ensure(const Ltx2Txt &V, int64_t rows) {
    if (rows == rows_ && x.get() != nullptr) return;
    const Ltx2TxtDims &dims = V.dims();
    const size_t es = V.act() == kernels::Act::BF16 ? 2 : 4;
    const int64_t H = dims.hidden;
    const int64_t qd_max = dims.heads * dims.full_head_dim;  // full layers: 16*512 = 8192
    const int64_t kvd = std::max<int64_t>(dims.full_kv_heads * dims.full_head_dim,  // 1*512
                                          dims.sliding_kv_heads * dims.sliding_head_dim);  // 8*256 = 2048
    const int64_t I = dims.inter;
    const auto alloc = [&](DeviceBuffer<uint8_t> &b, size_t bytes, const char *name) {
        b = DeviceBuffer<uint8_t>(bytes, name);
    };
    alloc(x, (size_t)rows * H * es, "ltx2txt x");
    alloc(ln, (size_t)rows * H * es, "ltx2txt ln");
    alloc(q, (size_t)rows * qd_max * es, "ltx2txt q");
    alloc(k, (size_t)rows * kvd * es, "ltx2txt k");
    alloc(v, (size_t)rows * kvd * es, "ltx2txt v");
    alloc(k_rep, (size_t)rows * qd_max * es, "ltx2txt k_rep");
    alloc(v_rep, (size_t)rows * qd_max * es, "ltx2txt v_rep");
    alloc(attn, (size_t)rows * qd_max * es, "ltx2txt attn");
    alloc(proj, (size_t)rows * H * es, "ltx2txt proj");
    alloc(gate, (size_t)rows * I * es, "ltx2txt gate");
    alloc(up, (size_t)rows * I * es, "ltx2txt up");
    alloc(h, (size_t)rows * I * es, "ltx2txt h");
    alloc(hs, (size_t)49 * rows * H * es, "ltx2txt hs");
    rows_ = rows;
}

void Ltx2Txt::forward(const int32_t *ids, int64_t n, const Ltx2TxtScratch &s, hipStream_t stream) const {
    const char *fn = "Ltx2Txt::forward";
    STRIX_CHECK(ids != nullptr && n >= 1, fn, ": null ids or n=", n);
    const int64_t H = dims_.hidden;
    const size_t es = act_ == kernels::Act::BF16 ? 2 : 4;

    // Embedding lookup; the error slot is reset then checked so a bad id fails before the layers.
    kernels::reset_embedding_error(reinterpret_cast<kernels::EmbeddingError *>(emb_err_.get()), stream);
    kernels::embedding_lookup(ids, n, embed_w_, dims_.vocab, H, s.x, act_,
                              reinterpret_cast<kernels::EmbeddingError *>(emb_err_.get()), stream);
    kernels::EmbeddingError err{};
    STRIX_HIP_CHECK(hipMemcpy(&err, emb_err_.get(), sizeof(err), hipMemcpyDeviceToHost), fn, ": emb err readback");
    STRIX_CHECK(err.packed == ~0ull, fn, ": token id out of range (packed=", err.packed, ")");

    // Scale the embedding by sqrt(hidden) (the reference's ScaledWordEmbedding) and capture hs[0].
    kernels::ltx2_scale_const(s.x, dims_.embed_scale, s.x, n * H, act_, stream);
    STRIX_HIP_CHECK(hipMemcpyAsync((uint8_t *)s.hs, s.x, (size_t)n * H * es, hipMemcpyDeviceToDevice, stream),
                    fn, ": hs[0] copy");

    // Debug: dump the scaled embedding [n, H] to isolate embedding-vs-downstream divergence.
    if (const char *de = std::getenv("STRIX_LTX2_TXT_DUMP_EMBED")) {
        std::vector<uint16_t> emb((size_t)n * H);
        STRIX_HIP_CHECK(hipMemcpy(emb.data(), s.x, (size_t)n * H * es, hipMemcpyDeviceToHost), fn, ": dump embed");
        std::ofstream f(de, std::ios::binary);
        f.write((const char *)emb.data(), (std::streamsize)emb.size() * 2);
        std::fprintf(stderr, "ltx2txt: dumped embedding %zu bf16 -> %s\n", emb.size(), de);
    }

    for (int64_t L = 0; L < dims_.layers; ++L) {
        const Ltx2TxtLayer &l = layers_[L];
        const int64_t hd = l.head_dim, kvh = l.kv_heads, qd = dims_.heads * hd, kvd = kvh * hd;
        const DeviceBuffer<float> &invf = l.sliding ? inv_freq_sliding_ : inv_freq_full_;

        // Debug hook: STRIX_LTX2_TXT_DBG=<layer> + STRIX_LTX2_TXT_DBG_DIR=<dir> dumps every sub-op of
        // that layer to <dir>/l<layer>_<tag>.bin (bf16) so a parity divergence can be localized to one stage.
        const char *dbg_dir = std::getenv("STRIX_LTX2_TXT_DBG_DIR");
        const char *dbg_l = std::getenv("STRIX_LTX2_TXT_DBG");
        const bool dbg_here = dbg_dir != nullptr && dbg_l != nullptr && std::atoi(dbg_l) == (int)L;
        auto DBG = [&](const char *tag, const void *dev, int64_t count) {
            if (dbg_here) dbg_dump(fn, dbg_dir, L, tag, dev, count, stream);
        };

        // ---- attention block: x = x + post_attention_ln( o_proj( causal_attn( norms+rope ) ) ) ----
        kernels::rmsnorm_standard(s.x, l.input_ln, s.ln, n, H, dims_.eps, act_, stream);
        DBG("input_ln", s.ln, n * H);
        kernels::linear_bf16w_wmma(s.ln, l.q_proj, s.q, n, qd, H, act_, act_, stream);
        kernels::linear_bf16w_wmma(s.ln, l.k_proj, s.k, n, kvd, H, act_, act_, stream);
        if (l.v_proj) {
            kernels::linear_bf16w_wmma(s.ln, l.v_proj, s.v, n, kvd, H, act_, act_, stream);
        } else {
            // Full layers: v = k. The reference takes the RAW k_proj output (before k_norm+rope), so
            // snapshot k into v before k is normalised/rotated in place.
            STRIX_HIP_CHECK(hipMemcpyAsync(s.v, s.k, (size_t)n * kvd * es, hipMemcpyDeviceToDevice, stream),
                            fn, ": v=k snapshot");
        }
        DBG("q_proj", s.q, n * qd);
        DBG("k_proj", s.k, n * kvd);
        DBG("v_proj", s.v, n * kvd);
        kernels::rmsnorm_standard(s.q, l.q_norm, s.q, n * dims_.heads, hd, dims_.eps, act_, stream);
        DBG("q_norm", s.q, n * qd);
        kernels::rope_apply_half(s.q, s.q, invf.get(), n, dims_.heads, hd, 0, act_, stream);
        DBG("q_rope", s.q, n * qd);
        kernels::rmsnorm_standard(s.k, l.k_norm, s.k, n * kvh, hd, dims_.eps, act_, stream);
        DBG("k_norm", s.k, n * kvd);
        kernels::rope_apply_half(s.k, s.k, invf.get(), n, kvh, hd, 0, act_, stream);
        DBG("k_rope", s.k, n * kvd);
        kernels::rmsnorm_standard(s.v, l.v_norm, s.v, n * kvh, hd, dims_.eps, act_, stream);
        DBG("v_norm", s.v, n * kvd);
        kernels::kv_repeat_heads(s.k, s.v, s.k_rep, s.v_rep, n, kvh, dims_.heads, hd, act_, stream);
        // hd is 256/512 - past the WMMA tiling's LDS budget - so use the wide-head causal kernel.
        // Gemma4 TE uses attention scaling 1.0 (not 1/sqrt(head_dim)).
        kernels::ltx2_attn_causal_wide(s.q, s.k_rep, s.v_rep, s.attn, n, n, dims_.heads, hd, qd, qd, qd, qd, 1.0f, stream);
        DBG("attn", s.attn, n * qd);
        kernels::linear_bf16w_wmma(s.attn, l.o_proj, s.proj, n, H, qd, act_, act_, stream);
        DBG("oproj", s.proj, n * H);
        kernels::rmsnorm_standard(s.proj, l.post_attention_ln, s.proj, n, H, dims_.eps, act_, stream);
        DBG("post_attn_ln", s.proj, n * H);
        kernels::residual_add(s.x, s.proj, n * H, act_, stream);
        DBG("res1", s.x, n * H);

        // ---- MLP block: x = x + post_ff_ln( down( gelu_tanh(gate) * up ) ( pre_ff_ln(x) ) ) ----
        kernels::rmsnorm_standard(s.x, l.pre_ff_ln, s.ln, n, H, dims_.eps, act_, stream);
        DBG("pre_ff_ln", s.ln, n * H);
        kernels::linear_bf16w_wmma(s.ln, l.gate_proj, s.gate, n, dims_.inter, H, act_, act_, stream);
        kernels::linear_bf16w_wmma(s.ln, l.up_proj, s.up, n, dims_.inter, H, act_, act_, stream);
        DBG("gate", s.gate, n * dims_.inter);
        DBG("up", s.up, n * dims_.inter);
        kernels::umt5_gelu_mul(s.gate, s.up, s.h, n * dims_.inter, stream);
        DBG("h", s.h, n * dims_.inter);
        kernels::linear_bf16w_wmma(s.h, l.down_proj, s.proj, n, H, dims_.inter, act_, act_, stream);
        DBG("down", s.proj, n * H);
        kernels::rmsnorm_standard(s.proj, l.post_ff_ln, s.proj, n, H, dims_.eps, act_, stream);
        DBG("post_ff_ln", s.proj, n * H);
        kernels::residual_add(s.x, s.proj, n * H, act_, stream);
        DBG("res2", s.x, n * H);

        // ---- layer_scalar: x *= layer_scalar[L] ----
        if (std::getenv("STRIX_LTX2_TXT_DUMP_SCALAR") && L == dims_.layers - 1) {
            std::vector<uint16_t> xb((size_t)n * H);
            STRIX_HIP_CHECK(hipMemcpy(xb.data(), s.x, (size_t)n * H * es, hipMemcpyDeviceToHost), fn, ": pre-scalar");
            double nrm = 0; for (auto v : xb) { float f; uint32_t u = (uint32_t)v << 16; std::memcpy(&f, &u, 4); nrm += (double)f * f; }
            std::fprintf(stderr, "ltx2txt: layer %lld PRE-scalar |x| = %.2f\n", (long long)L, std::sqrt(nrm));
        }
        kernels::ltx2_scale_const(s.x, l.layer_scalar_val, s.x, n * H, act_, stream);
        DBG("out", s.x, n * H);

        // Capture this layer's output as hs[L+1].
        STRIX_HIP_CHECK(hipMemcpyAsync((uint8_t *)s.hs + (size_t)(L + 1) * n * H * es, s.x, (size_t)n * H * es,
                                       hipMemcpyDeviceToDevice, stream),
                        fn, ": hs[", L + 1, "] copy");
    }

    // The reference applies a final RMSNorm (model.language_model.norm) to the LAST hidden state only
    // (hs[48]); hidden[0..47] are the pre-norm embedding + layer outputs. Its weight is far from 1
    // (mean ~20, max 600), so this is what makes hidden[48] ~200x larger than the raw layer-47 output.
    {
        void *hs48 = (uint8_t *)s.hs + (size_t)dims_.layers * n * H * es;
        if (std::getenv("STRIX_LTX2_TXT_DUMP_SCALAR")) {
            std::vector<uint16_t> hb((size_t)n * H);
            STRIX_HIP_CHECK(hipMemcpy(hb.data(), hs48, (size_t)n * H * es, hipMemcpyDeviceToHost), fn, ": pre-norm hs48");
            double nrm = 0; for (auto v : hb) { float f; uint32_t u = (uint32_t)v << 16; std::memcpy(&f, &u, 4); nrm += (double)f * f; }
            std::fprintf(stderr, "ltx2txt: hs48 offset=%zu PRE-norm |hs48| = %.2f\n", (size_t)dims_.layers * n * H * es, std::sqrt(nrm));
        }
        kernels::rmsnorm_standard(hs48, final_norm_, s.ln, n, H, dims_.eps, act_, stream);
        STRIX_HIP_CHECK(hipMemcpyAsync(hs48, s.ln, (size_t)n * H * es, hipMemcpyDeviceToDevice, stream),
                        fn, ": final norm copy");
    }
}

void Ltx2Txt::pack(const Ltx2TxtScratch &s, int64_t n, std::vector<float> &pe_out, hipStream_t stream) const {
    const int64_t H = dims_.hidden, L = dims_.layers;
    const size_t es = act_ == kernels::Act::BF16 ? 2 : 4;
    // hs is [49, n, H] on the device; bring it home then interleave to pe [n, H*49] fp32.
    std::vector<uint8_t> hs((size_t)(L + 1) * n * H * es);
    STRIX_HIP_CHECK(hipMemcpy(hs.data(), s.hs, hs.size(), hipMemcpyDeviceToHost), "Ltx2Txt::pack: hs readback");
    pe_out.assign((size_t)n * H * (L + 1), 0.0f);
    for (int64_t t = 0; t < n; ++t) {
        for (int64_t c = 0; c < H; ++c) {
            for (int64_t l = 0; l <= L; ++l) {
                const uint8_t *src = &hs[(((size_t)l * n + t) * H + c) * es];
                float v;
                if (es == 2) {
                    uint32_t u = (uint32_t)((uint16_t)src[0] | ((uint16_t)src[1] << 8)) << 16;
                    std::memcpy(&v, &u, 4);
                } else {
                    std::memcpy(&v, src, 4);
                }
                pe_out[(size_t)t * H * (L + 1) + (size_t)c * (L + 1) + l] = v;
            }
        }
    }
    (void)stream;
}

}  // namespace strix
