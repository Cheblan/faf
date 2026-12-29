#pragma once

// PEFT LoRA adapters as the runtime takes them (host-only, no HIP):
//
//   y' = W * x + scale * B * (A * x)        A = lora_A [rank, in_dim], B = lora_B [out_dim, rank]
//
// with scale = (use_rslora ? lora_alpha / sqrt(r) : lora_alpha / r) * strength.
//
// Both tensors are kept as BF16 bits: the published adapters' own dtype (so nothing is rounded), the dtype
// linear_bf16w takes for A, and half of FP32's bytes for B. Nothing is merged into quantized weights, so
// without an adapter (or at lora-scale = 0) the model is bit-identical to unmodified main.
//
// LmHeadLora is preserved unchanged for backwards compatibility with lm-head-lora / lm-head-lora-scale.
// LoraAdapter generalizes the same PEFT contract to multi-layer linear projections across Qwen4Exp,
// Qwen4Moe, and Mistral5.

#include "common/bf16.hpp"
#include "common/check.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace faf {

constexpr int64_t kLmHeadLoraMaxRank = 256;  // = kernels::kLogitsLoraMaxRank (asserted where both are seen)
constexpr int64_t kMaxLoraRank = kLmHeadLoraMaxRank;

enum class LoraTargetKind : uint8_t {
    LmHead = 0,
    // Qwen4 full attention
    QProj,
    KProj,
    VProj,
    OProj,
    IndexQkProj,
    // Qwen4 linear attention (GDN)
    InProjQkv,
    InProjZ,
    InProjB,
    InProjA,
    OutProj,
    // Qwen4 shared expert
    SharedGateProj,
    SharedUpProj,
    SharedDownProj,
    // Mistral5 mixer / indexer / FFN / MoE
    MistralWq,
    MistralWk,
    MistralWv,
    MistralGdpInProjQkv,
    MistralWoGate,
    MistralWo,
    MistralIdxWqB,
    MistralFfnW1,
    MistralFfnW2,
    MistralSharedW1,
    MistralSharedW2,
    MistralMoeDownProj,
    MistralMoeUpProj,
};

inline const char *lora_target_name(LoraTargetKind kind) {
    switch (kind) {
    case LoraTargetKind::LmHead: return "lm_head";
    case LoraTargetKind::QProj: return "q_proj";
    case LoraTargetKind::KProj: return "k_proj";
    case LoraTargetKind::VProj: return "v_proj";
    case LoraTargetKind::OProj: return "o_proj";
    case LoraTargetKind::IndexQkProj: return "index_qk_proj";
    case LoraTargetKind::InProjQkv: return "in_proj_qkv";
    case LoraTargetKind::InProjZ: return "in_proj_z";
    case LoraTargetKind::InProjB: return "in_proj_b";
    case LoraTargetKind::InProjA: return "in_proj_a";
    case LoraTargetKind::OutProj: return "out_proj";
    case LoraTargetKind::SharedGateProj: return "gate_proj";
    case LoraTargetKind::SharedUpProj: return "up_proj";
    case LoraTargetKind::SharedDownProj: return "down_proj";
    case LoraTargetKind::MistralWq: return "wq";
    case LoraTargetKind::MistralWk: return "wk";
    case LoraTargetKind::MistralWv: return "wv";
    case LoraTargetKind::MistralGdpInProjQkv: return "in_proj_qkv";
    case LoraTargetKind::MistralWoGate: return "wo_gate";
    case LoraTargetKind::MistralWo: return "wo";
    case LoraTargetKind::MistralIdxWqB: return "wq_b";
    case LoraTargetKind::MistralFfnW1: return "w1";
    case LoraTargetKind::MistralFfnW2: return "w2";
    case LoraTargetKind::MistralSharedW1: return "shared_experts.w1";
    case LoraTargetKind::MistralSharedW2: return "shared_experts.w2";
    case LoraTargetKind::MistralMoeDownProj: return "routed_expert_down_proj";
    case LoraTargetKind::MistralMoeUpProj: return "routed_expert_up_proj";
    }
    return "unknown";
}

inline bool lora_target_is_lm_head(LoraTargetKind kind) { return kind == LoraTargetKind::LmHead; }

struct LmHeadLora {
    int64_t rank = 0, d = 0, vocab = 0;
    float scale = 0.0f;            // effective: the adapter's own factor times the configured strength
    std::vector<uint16_t> a_bf16;  // lora_A [rank, d], row-major
    std::vector<uint16_t> b_bf16;  // lora_B [vocab, rank], row-major (row = token id)
    std::string source;            // the adapter directory (for messages)
    std::string base_model;        // adapter_config.json's base_model_name_or_path ("" if it has none)
    uint64_t fingerprint = 0;      // of the shape, the scale and both tensors (what cache keys carry)
    // An FP32 / FP16 adapter's values that BF16 doesn't hold were rounded to nearest: how many, and the largest
    // difference. 0 / 0 for a BF16 adapter (the published ones).
    int64_t rounded = 0;
    float max_rounding = 0.0f;

    // Throws unless this is an adapter for a model with hidden size model_d and model_vocab LM head rows - the
    // wrong model's adapter is the likely mistake, so the message names both sides.
    void check_model(int64_t model_d, int64_t model_vocab, const std::string &model_name) const {
        FAF_CHECK(rank >= 1 && rank <= kLmHeadLoraMaxRank && d >= 1 && vocab >= 1 &&
                        a_bf16.size() == (size_t)rank * (size_t)d &&
                        b_bf16.size() == (size_t)vocab * (size_t)rank && std::isfinite(scale),
                    "LM-head LoRA '", source, "': not a loaded adapter (rank ", rank, ", A ", a_bf16.size(),
                    " values, B ", b_bf16.size(), " values, scale ", scale, ")");
        const std::string made_for =
            base_model.empty() ? std::string() : " (its adapter_config.json names base model '" + base_model + "')";
        FAF_CHECK(d == model_d, "LM-head LoRA '", source, "'", made_for, ": lora_A is [", rank, ", ", d,
                    "], but ", model_name, " has hidden size ", model_d, " - this adapter is for another model");
        FAF_CHECK(vocab == model_vocab, "LM-head LoRA '", source, "'", made_for, ": lora_B is [", vocab, ", ", rank,
                    "], but ", model_name, "'s LM head has ", model_vocab, " rows - this adapter is for another model");
    }
};

struct LoraModule {
    LoraTargetKind target = LoraTargetKind::LmHead;
    int64_t layer = -1;            // -1 for lm_head, >= 0 for transformer/block layers
    std::string peft_name;         // canonical base module key without .lora_{A,B}.weight
    int64_t rank = 0;
    int64_t in_dim = 0;
    int64_t out_dim = 0;
    std::vector<uint16_t> a_bf16;  // lora_A [rank, in_dim], row-major
    std::vector<uint16_t> b_bf16;  // lora_B [out_dim, rank], row-major
    bool hf_layout = false;        // true when tensor key uses HF self_attn.*/mlp.* naming
};

struct LoraExpectedTarget {
    int64_t in_dim = 0;
    int64_t out_dim = 0;
    bool supported = true;
    std::string unsupported_reason;
};

struct LoraModelSpec {
    std::string model_name;
    std::string arch;
    int64_t d = 0;
    int64_t vocab = 0;
    int64_t n_layers = 0;
    std::function<LoraExpectedTarget(LoraTargetKind, int64_t layer)> expected_dims;
};

inline LoraModelSpec make_qwen4_lora_spec(const std::string &model_name, const std::string &arch,
                                          int64_t d, int64_t vocab, int64_t layers,
                                          const std::vector<bool> &is_attention, bool shared_separate,
                                          int64_t gk, int64_t gv, int64_t conv_c, int64_t gz,
                                          int64_t hq, int64_t hkv, int64_t hd,
                                          int64_t idx_h, int64_t idx_d, int64_t inter) {
    LoraModelSpec spec;
    spec.model_name = model_name;
    spec.arch = arch;
    spec.d = d;
    spec.vocab = vocab;
    spec.n_layers = layers;
    spec.expected_dims = [=](LoraTargetKind kind, int64_t layer) -> LoraExpectedTarget {
        if (kind == LoraTargetKind::LmHead) return {d, vocab, true, ""};
        if (layer < 0 || layer >= layers || (size_t)layer >= is_attention.size())
            return {0, 0, false, "layer index " + std::to_string(layer) + " is outside [0, " + std::to_string(layers) + ")"};
        const bool is_attn = is_attention[(size_t)layer];
        switch (kind) {
        case LoraTargetKind::QProj:
            return is_attn ? LoraExpectedTarget{d, hq * hd * 2, true, ""}
                           : LoraExpectedTarget{0, 0, false, "layer " + std::to_string(layer) + " is GDN (linear attention), not full attention"};
        case LoraTargetKind::KProj:
        case LoraTargetKind::VProj:
            return is_attn ? LoraExpectedTarget{d, hkv * hd, true, ""}
                           : LoraExpectedTarget{0, 0, false, "layer " + std::to_string(layer) + " is GDN (linear attention), not full attention"};
        case LoraTargetKind::OProj:
            return is_attn ? LoraExpectedTarget{hq * hd, d, true, ""}
                           : LoraExpectedTarget{0, 0, false, "layer " + std::to_string(layer) + " is GDN (linear attention), not full attention"};
        case LoraTargetKind::IndexQkProj:
            return is_attn ? LoraExpectedTarget{d, (idx_h + 1) * idx_d, true, ""}
                           : LoraExpectedTarget{0, 0, false, "layer " + std::to_string(layer) + " is GDN (linear attention), not full attention"};
        case LoraTargetKind::InProjQkv:
            return !is_attn ? LoraExpectedTarget{d, conv_c, true, ""}
                            : LoraExpectedTarget{0, 0, false, "layer " + std::to_string(layer) + " is full attention, not GDN"};
        case LoraTargetKind::InProjZ:
            return !is_attn ? LoraExpectedTarget{d, gz, true, ""}
                            : LoraExpectedTarget{0, 0, false, "layer " + std::to_string(layer) + " is full attention, not GDN"};
        case LoraTargetKind::InProjB:
        case LoraTargetKind::InProjA:
            return !is_attn ? LoraExpectedTarget{d, gv, true, ""}
                            : LoraExpectedTarget{0, 0, false, "layer " + std::to_string(layer) + " is full attention, not GDN"};
        case LoraTargetKind::OutProj:
            return !is_attn ? LoraExpectedTarget{gz, d, true, ""}
                            : LoraExpectedTarget{0, 0, false, "layer " + std::to_string(layer) + " is full attention, not GDN"};
        case LoraTargetKind::SharedGateProj:
        case LoraTargetKind::SharedUpProj:
            if (!shared_separate)
                return {0, 0, false, "shared expert weights are stacked into routed experts (convert with separate shared expert to apply LoRA)"};
            return {d, inter, true, ""};
        case LoraTargetKind::SharedDownProj:
            if (!shared_separate)
                return {0, 0, false, "shared expert weights are stacked into routed experts (convert with separate shared expert to apply LoRA)"};
            return {inter, d, true, ""};
        default:
            return {0, 0, false, std::string("target '") + lora_target_name(kind) + "' is not a " + arch + " module"};
        }
    };
    (void)gk;
    return spec;
}

struct Mistral5LoraBlockDesc {
    char mixer = 'M';  // 'M' = GDP, '*' = DSA
    char ffn = 0;      // '-' = dense, 'E' = MoE, 0 = none
};

inline LoraModelSpec make_mistral5_lora_spec(const std::string &model_name, int64_t d, int64_t vocab,
                                             const std::vector<Mistral5LoraBlockDesc> &blocks,
                                             int64_t q_dim, int64_t kv_dim, int64_t idx_heads, int64_t idx_dim,
                                             int64_t hidden_dim, int64_t exp_hidden, int64_t exp_latent,
                                             int64_t gdp_hk, int64_t gdp_hv, int64_t gdp_dk, int64_t gdp_dv,
                                             int64_t gdp_nh, bool hf_block_indexed = false) {
    struct SubMap {
        int64_t mixer_block = -1;
        int64_t ffn_block = -1;
    };
    std::vector<SubMap> sub_map;
    int64_t cur = 0;
    for (size_t b = 0; b < blocks.size(); ++b) {
        if ((size_t)cur >= sub_map.size()) sub_map.resize((size_t)cur + 1);
        const int64_t m_sub = cur++;
        sub_map[(size_t)m_sub].mixer_block = (int64_t)b;
        if (blocks[b].ffn == '-') {
            if ((size_t)cur >= sub_map.size()) sub_map.resize((size_t)cur + 1);
            sub_map[(size_t)cur++].ffn_block = (int64_t)b;
        } else if (blocks[b].ffn == 'E') {
            sub_map[(size_t)m_sub].ffn_block = (int64_t)b;
            cur++;
        }
    }
    const int64_t gdp_q = gdp_hk * gdp_dk;
    const int64_t gdp_k = gdp_hk * gdp_nh * gdp_dk;
    const int64_t gdp_v = gdp_hv * gdp_nh * gdp_dv;
    const int64_t gdp_o = gdp_hv * gdp_dv;

    LoraModelSpec spec;
    spec.model_name = model_name;
    spec.arch = "mistral5";
    spec.d = d;
    spec.vocab = vocab;
    spec.n_layers = hf_block_indexed ? (int64_t)blocks.size() : (int64_t)sub_map.size();
    spec.expected_dims = [=](LoraTargetKind kind, int64_t layer) -> LoraExpectedTarget {
        if (kind == LoraTargetKind::LmHead) return {d, vocab, true, ""};
        bool has_m = false, has_f = false;
        char mtype = 0, ftype = 0;
        if (hf_block_indexed) {
            if (layer < 0 || (size_t)layer >= blocks.size())
                return {0, 0, false, "block index " + std::to_string(layer) + " is outside [0, " + std::to_string(blocks.size()) + ")"};
            has_m = true;
            mtype = blocks[(size_t)layer].mixer;
            ftype = blocks[(size_t)layer].ffn;
            has_f = (ftype == '-' || ftype == 'E');
        } else {
            if (layer < 0 || (size_t)layer >= sub_map.size())
                return {0, 0, false, "sub-layer index " + std::to_string(layer) + " is outside [0, " + std::to_string(sub_map.size()) + ")"};
            const SubMap &sm = sub_map[(size_t)layer];
            has_m = sm.mixer_block >= 0;
            has_f = sm.ffn_block >= 0;
            mtype = has_m ? blocks[(size_t)sm.mixer_block].mixer : 0;
            ftype = has_f ? blocks[(size_t)sm.ffn_block].ffn : 0;
        }
        const char *lkind = hf_block_indexed ? "block " : "sub-layer ";
        switch (kind) {
        case LoraTargetKind::QProj:
            if (!hf_block_indexed || !has_m || mtype != '*')
                return {0, 0, false, std::string(lkind) + std::to_string(layer) + " is not an HF DSA attention block"};
            return {d, q_dim, true, ""};
        case LoraTargetKind::KProj:
        case LoraTargetKind::VProj:
            if (!hf_block_indexed || !has_m || mtype != '*')
                return {0, 0, false, std::string(lkind) + std::to_string(layer) + " is not an HF DSA attention block"};
            return {d, kv_dim, true, ""};
        case LoraTargetKind::OProj:
            if (!hf_block_indexed || !has_m)
                return {0, 0, false, std::string(lkind) + std::to_string(layer) + " is not an HF mixer block"};
            return {mtype == 'M' ? gdp_o : q_dim, d, true, ""};
        case LoraTargetKind::MistralGdpInProjQkv:
            if (!has_m || mtype != 'M')
                return {0, 0, false, std::string(lkind) + std::to_string(layer) + " is not a GDP mixer layer"};
            return {d, gdp_q + gdp_k + gdp_v, true, ""};
        case LoraTargetKind::MistralWq:
            if (!has_m) return {0, 0, false, std::string(lkind) + std::to_string(layer) + " is not a mixer layer"};
            return {d, mtype == 'M' ? gdp_q : q_dim, true, ""};
        case LoraTargetKind::MistralWk:
            if (!has_m) return {0, 0, false, std::string(lkind) + std::to_string(layer) + " is not a mixer layer"};
            return {d, mtype == 'M' ? gdp_k : kv_dim, true, ""};
        case LoraTargetKind::MistralWv:
            if (!has_m) return {0, 0, false, std::string(lkind) + std::to_string(layer) + " is not a mixer layer"};
            return {d, mtype == 'M' ? gdp_v : kv_dim, true, ""};
        case LoraTargetKind::MistralWoGate:
            if (!has_m || mtype != 'M') return {0, 0, false, std::string(lkind) + std::to_string(layer) + " is not a GDP mixer layer"};
            return {d, gdp_o, true, ""};
        case LoraTargetKind::MistralWo:
            if (!has_m) return {0, 0, false, std::string(lkind) + std::to_string(layer) + " is not a mixer layer"};
            return {mtype == 'M' ? gdp_o : q_dim, d, true, ""};
        case LoraTargetKind::MistralIdxWqB:
            if (!has_m || mtype != '*') return {0, 0, false, std::string(lkind) + std::to_string(layer) + " is not a DSA attention layer"};
            return {d, idx_heads * idx_dim, true, ""};
        case LoraTargetKind::MistralFfnW1:
            if (!has_f || ftype != '-') return {0, 0, false, std::string(lkind) + std::to_string(layer) + " is not a dense FFN layer"};
            return {d, hidden_dim, true, ""};
        case LoraTargetKind::MistralFfnW2:
            if (!has_f || ftype != '-') return {0, 0, false, std::string(lkind) + std::to_string(layer) + " is not a dense FFN layer"};
            return {hidden_dim, d, true, ""};
        case LoraTargetKind::MistralSharedW1:
            if (!has_f || ftype != 'E') return {0, 0, false, std::string(lkind) + std::to_string(layer) + " is not an MoE layer"};
            return {d, exp_hidden, true, ""};
        case LoraTargetKind::MistralSharedW2:
            if (!has_f || ftype != 'E') return {0, 0, false, std::string(lkind) + std::to_string(layer) + " is not an MoE layer"};
            return {exp_hidden, d, true, ""};
        case LoraTargetKind::MistralMoeDownProj:
            if (!has_f || ftype != 'E') return {0, 0, false, std::string(lkind) + std::to_string(layer) + " is not an MoE layer"};
            return {d, exp_latent, true, ""};
        case LoraTargetKind::MistralMoeUpProj:
            if (!has_f || ftype != 'E') return {0, 0, false, std::string(lkind) + std::to_string(layer) + " is not an MoE layer"};
            return {exp_latent, d, true, ""};
        default:
            return {0, 0, false, std::string("target '") + lora_target_name(kind) + "' is not a mistral5 module"};
        }
    };
    return spec;
}

struct LoraAdapter {
    int64_t rank = 0;
    float scale = 0.0f;            // effective: (alpha / r or sqrt(r)) * strength; 0.0f at strength == 0 (no-op)
    double strength = 1.0;
    std::string source;
    std::string base_model;
    std::vector<std::string> target_modules;
    std::vector<LoraModule> modules;  // sorted canonically by (layer, target)
    uint64_t fingerprint = 0;         // 0 when empty() or is_noop()
    int64_t rounded = 0;
    float max_rounding = 0.0f;

    bool empty() const { return modules.empty(); }
    bool is_noop() const { return empty() || scale == 0.0f; }

    const LoraModule *find_lm_head() const {
        for (const LoraModule &m : modules)
            if (lora_target_is_lm_head(m.target)) return &m;
        return nullptr;
    }

    bool has_lm_head() const { return find_lm_head() != nullptr; }

    bool has_hidden_layers() const {
        for (const LoraModule &m : modules)
            if (!lora_target_is_lm_head(m.target)) return true;
        return false;
    }

    bool is_hf_block_indexed() const {
        for (const LoraModule &m : modules)
            if (!lora_target_is_lm_head(m.target) && m.hf_layout) return true;
        return false;
    }

    LmHeadLora to_lm_head_lora() const {
        const LoraModule *m = find_lm_head();
        FAF_CHECK(m != nullptr, "LoRA '", source, "': does not contain an lm_head target");
        LmHeadLora out;
        out.rank = m->rank;
        out.d = m->in_dim;
        out.vocab = m->out_dim;
        out.scale = scale;
        out.a_bf16 = m->a_bf16;
        out.b_bf16 = m->b_bf16;
        out.source = source;
        out.base_model = base_model;
        out.fingerprint = fingerprint;
        out.rounded = rounded;
        out.max_rounding = max_rounding;
        return out;
    }

    uint64_t host_bytes() const {
        uint64_t total = 0;
        for (const LoraModule &m : modules) {
            total += (uint64_t)m.a_bf16.size() * 2u;
            total += (uint64_t)m.b_bf16.size() * 2u;
        }
        return total;
    }

    // Device memory estimate: A [r, in] + B^T [r, out] (+ B [out, r] on lm_head for gathered draft2s candidates).
    uint64_t estimated_device_bytes() const {
        if (is_noop()) return 0;
        uint64_t total = 0;
        for (const LoraModule &m : modules) {
            total += (uint64_t)m.a_bf16.size() * 2u;
            total += (uint64_t)m.b_bf16.size() * 2u;
            if (lora_target_is_lm_head(m.target)) total += (uint64_t)m.b_bf16.size() * 2u;
        }
        return total;
    }

    // Per-slot scratch buffer estimate: slots * max_rows * rank * sizeof(float) for z = A * x.
    uint64_t estimated_scratch_bytes(int64_t max_rows, int64_t slots) const {
        if (is_noop() || max_rows <= 0 || slots <= 0 || rank <= 0) return 0;
        const uint64_t u_rows = (uint64_t)max_rows;
        const uint64_t u_slots = (uint64_t)slots;
        const uint64_t u_rank = (uint64_t)rank;
        FAF_CHECK(u_slots <= std::numeric_limits<uint64_t>::max() / u_rows, "LoRA scratch byte calculation overflow");
        const uint64_t sr = u_slots * u_rows;
        FAF_CHECK(sr <= std::numeric_limits<uint64_t>::max() / u_rank, "LoRA scratch byte calculation overflow");
        const uint64_t elems = sr * u_rank;
        FAF_CHECK(elems <= std::numeric_limits<uint64_t>::max() / sizeof(float), "LoRA scratch byte calculation overflow");
        return elems * sizeof(float);
    }

    void check_model(const LoraModelSpec &spec) const {
        FAF_CHECK(rank >= 1 && rank <= kMaxLoraRank && !modules.empty() && std::isfinite(scale) && scale >= 0.0f,
                    "LoRA '", source, "': not a loaded adapter (rank ", rank, ", modules ", modules.size(),
                    ", scale ", scale, ")");
        FAF_CHECK((bool)spec.expected_dims, "LoRA::check_model: missing expected_dims callback for '",
                    spec.model_name, "'");
        const std::string made_for =
            base_model.empty() ? std::string() : " (its adapter_config.json names base model '" + base_model + "')";
        for (const LoraModule &m : modules) {
            FAF_CHECK(m.rank == rank && m.in_dim >= 1 && m.out_dim >= 1 &&
                            (uint64_t)m.rank <= std::numeric_limits<uint64_t>::max() / (uint64_t)m.in_dim &&
                            (uint64_t)m.out_dim <= std::numeric_limits<uint64_t>::max() / (uint64_t)m.rank &&
                            m.a_bf16.size() == (size_t)m.rank * (size_t)m.in_dim &&
                            m.b_bf16.size() == (size_t)m.out_dim * (size_t)m.rank,
                        "LoRA '", source, "'", made_for, ": module '", m.peft_name, "' has inconsistent dimensions");
            const LoraExpectedTarget exp = spec.expected_dims(m.target, m.layer);
            FAF_CHECK(exp.supported, "LoRA '", source, "'", made_for, ": module '", m.peft_name, "' (target '",
                        lora_target_name(m.target), "', layer ", m.layer, ") is not supported on ", spec.model_name,
                        " (", spec.arch, "): ", exp.unsupported_reason);
            FAF_CHECK(m.in_dim == exp.in_dim, "LoRA '", source, "'", made_for, ": '", m.peft_name,
                        ".lora_A.weight' is [", m.rank, ", ", m.in_dim, "], but ", spec.model_name,
                        " expects input dim ", exp.in_dim, " - this adapter is for another model");
            FAF_CHECK(m.out_dim == exp.out_dim, "LoRA '", source, "'", made_for, ": '", m.peft_name,
                        ".lora_B.weight' is [", m.out_dim, ", ", m.rank, "], but ", spec.model_name,
                        " expects output dim ", exp.out_dim, " - this adapter is for another model");
        }
    }
};

// Host references of the device path, for tests and offline checks.
inline void lm_head_lora_z_reference(const LmHeadLora &l, const float *h, int64_t rows, float *z) {
    for (int64_t t = 0; t < rows; ++t) {
        for (int64_t j = 0; j < l.rank; ++j) {
            const uint16_t *a = l.a_bf16.data() + j * l.d;
            const float *x = h + t * l.d;
            double acc = 0.0;
            for (int64_t k = 0; k < l.d; ++k) acc += (double)bf16_bits_to_f32(a[k]) * (double)x[k];
            z[t * l.rank + j] = (float)acc;
        }
    }
}

inline void lm_head_lora_add_reference(const LmHeadLora &l, const float *z, int64_t rows, float *logits, int64_t ld,
                                       int64_t n) {
    FAF_CHECK(n >= 0 && n <= ld && n <= l.vocab, "lm_head_lora_add_reference: n = ", n, " ids of a row of ", ld,
                " and an adapter of ", l.vocab);
    for (int64_t t = 0; t < rows; ++t) {
        const float *zt = z + t * l.rank;
        for (int64_t id = 0; id < n; ++id) {
            const uint16_t *b = l.b_bf16.data() + id * l.rank;
            float acc = 0.0f;
            for (int64_t j = 0; j < l.rank; ++j) acc = std::fma(bf16_bits_to_f32(b[j]), zt[j], acc);
            logits[t * ld + id] = std::fma(l.scale, acc, logits[t * ld + id]);
        }
    }
}

// Pure FP64 host reference for any linear projection LoRA delta:
// y[t, col_offset + o] += scale * sum_j B[o, j] * (sum_k A[j, k] * x[t, k])
inline void lora_linear_delta_reference_f64(const LoraModule &m, double scale, const float *x, int64_t rows,
                                            float *y, int64_t ld, int64_t col_offset = 0) {
    FAF_CHECK(rows >= 0 && col_offset >= 0 && col_offset + m.out_dim <= ld,
                "lora_linear_delta_reference_f64: slice [", col_offset, ", ", col_offset + m.out_dim,
                ") outside row stride ", ld);
    if (rows == 0 || scale == 0.0) return;
    std::vector<double> z((size_t)m.rank);
    for (int64_t t = 0; t < rows; ++t) {
        const float *xt = x + t * m.in_dim;
        for (int64_t j = 0; j < m.rank; ++j) {
            const uint16_t *a = m.a_bf16.data() + j * m.in_dim;
            double acc = 0.0;
            for (int64_t k = 0; k < m.in_dim; ++k) acc += (double)bf16_bits_to_f32(a[k]) * (double)xt[k];
            z[(size_t)j] = acc;
        }
        float *yt = y + t * ld + col_offset;
        for (int64_t o = 0; o < m.out_dim; ++o) {
            const uint16_t *b = m.b_bf16.data() + o * m.rank;
            double acc = 0.0;
            for (int64_t j = 0; j < m.rank; ++j) acc += (double)bf16_bits_to_f32(b[j]) * z[(size_t)j];
            yt[o] = (float)((double)yt[o] + scale * acc);
        }
    }
}

// Exact ascending FP32 FMA host reference matching GPU logits_lora / lora_proj_b_add bit-for-bit given z.
inline void lora_linear_delta_reference_f32_fma(const LoraModule &m, float scale, const float *z, int64_t rows,
                                                float *y, int64_t ld, int64_t col_offset = 0) {
    FAF_CHECK(rows >= 0 && col_offset >= 0 && col_offset + m.out_dim <= ld,
                "lora_linear_delta_reference_f32_fma: slice [", col_offset, ", ", col_offset + m.out_dim,
                ") outside row stride ", ld);
    if (rows == 0 || scale == 0.0f) return;
    for (int64_t t = 0; t < rows; ++t) {
        const float *zt = z + t * m.rank;
        float *yt = y + t * ld + col_offset;
        for (int64_t o = 0; o < m.out_dim; ++o) {
            const uint16_t *b = m.b_bf16.data() + o * m.rank;
            float acc = 0.0f;
            for (int64_t j = 0; j < m.rank; ++j) acc = std::fma(bf16_bits_to_f32(b[j]), zt[j], acc);
            yt[o] = std::fma(scale, acc, yt[o]);
        }
    }
}

}  // namespace faf
