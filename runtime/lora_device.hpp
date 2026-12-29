#pragma once

// Shared read-only device storage for general PEFT LoRA adapters across Qwen4Exp, Qwen4Moe, and Mistral5.
// Built into a local struct and moved into the model atomically on success (zero leaked buffers on failure).
// Mutable z = A * x scratch always lives per-Session, never inside LoraDevice.

#include "common/check.hpp"
#include "kernels/lora_linear.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/lm_head_lora.hpp"

#include <cstdint>
#include <functional>
#include <initializer_list>
#include <map>
#include <utility>
#include <vector>

namespace faf {

struct LmHeadLoraDev {
    int64_t rank = 0;
    int64_t vocab = 0;
    float scale = 0.0f;
    DeviceBuffer<uint16_t> a_bf16;
    DeviceBuffer<uint16_t> b_bf16;
    DeviceBuffer<uint16_t> b_t_bf16;
    size_t bytes = 0;
    uint64_t fingerprint = 0;
};

inline LmHeadLoraDev upload_lm_head_lora_dev(const LmHeadLora &lora, int64_t d, int64_t vocab) {
    lora.check_model(d, vocab, "the loaded model");
    LmHeadLoraDev dev;
    dev.rank = lora.rank;
    dev.vocab = lora.vocab;
    dev.scale = lora.scale;
    dev.fingerprint = lora.fingerprint;
    dev.a_bf16 = DeviceBuffer<uint16_t>::from_host(lora.a_bf16, "lm_head.lora_A");
    dev.b_bf16 = DeviceBuffer<uint16_t>::from_host(lora.b_bf16, "lm_head.lora_B");
    std::vector<uint16_t> b_t((size_t)(lora.rank * lora.vocab));
    for (int64_t id = 0; id < lora.vocab; ++id)
        for (int64_t j = 0; j < lora.rank; ++j)
            b_t[(size_t)(j * lora.vocab + id)] = lora.b_bf16[(size_t)(id * lora.rank + j)];
    dev.b_t_bf16 = DeviceBuffer<uint16_t>::from_host(b_t, "lm_head.lora_B^T");
    dev.bytes = (lora.a_bf16.size() + lora.b_bf16.size() + b_t.size()) * sizeof(uint16_t);
    return dev;
}

struct LoraLayerDev {
    LoraTargetKind target = LoraTargetKind::LmHead;
    int64_t layer = -1;
    int64_t rank = 0;
    int64_t in_dim = 0;
    int64_t out_dim = 0;
    DeviceBuffer<uint16_t> a_bf16;    // [rank, in_dim]
    DeviceBuffer<uint16_t> b_t_bf16;  // [rank, out_dim]
    size_t bytes = 0;
};

struct LoraDevice {
    int64_t rank = 0;
    float scale = 0.0f;
    uint64_t fingerprint = 0;
    size_t bytes = 0;
    std::vector<LoraLayerDev> modules;
    std::map<std::pair<int64_t, int>, size_t> index;  // (layer, target) -> modules[] idx
    std::vector<uint8_t> layer_has_attn;
    std::vector<uint8_t> layer_has_mlp;

    bool has_any() const { return !modules.empty() && scale != 0.0f; }
    bool has_hidden() const { return !modules.empty() && scale != 0.0f; }

    bool has_attn(int64_t layer) const {
        return has_any() && layer >= 0 && (size_t)layer < layer_has_attn.size() && layer_has_attn[(size_t)layer] != 0;
    }

    bool has_mlp(int64_t layer) const {
        return has_any() && layer >= 0 && (size_t)layer < layer_has_mlp.size() && layer_has_mlp[(size_t)layer] != 0;
    }

    const LoraLayerDev *find(int64_t layer, LoraTargetKind target) const {
        if (!has_any()) return nullptr;
        auto it = index.find({layer, (int)target});
        return it == index.end() ? nullptr : &modules[it->second];
    }

    bool has_any_of(int64_t layer, std::initializer_list<LoraTargetKind> targets) const {
        if (!has_any()) return false;
        for (LoraTargetKind k : targets)
            if (find(layer, k) != nullptr) return true;
        return false;
    }

    void apply(int64_t layer, LoraTargetKind target, const void *x, void *y, int64_t rows, int64_t ld,
               int64_t col_offset, kernels::Act in_act, kernels::Act y_act, DeviceBuffer<float> &z_scratch,
               hipStream_t stream) const {
        const LoraLayerDev *m = find(layer, target);
        if (!m || rows <= 0 || scale == 0.0f) return;
        const size_t need = (size_t)rows * (size_t)m->rank;
        if (z_scratch.size() < need) z_scratch = DeviceBuffer<float>(need, "lora_z_scratch");
        kernels::lora_proj_a(x, m->a_bf16.get(), z_scratch.get(), rows, m->rank, m->in_dim, in_act, stream);
        kernels::lora_proj_b_add(y, rows, ld, col_offset, m->out_dim, m->b_t_bf16.get(), m->out_dim, z_scratch.get(),
                                 m->rank, scale, y_act, stream);
    }
};

// Uploads all hidden-layer modules into a fresh local LoraDevice (skipping LmHead, handled separately).
inline LoraDevice upload_hidden_lora_device(
    const LoraAdapter &adapter, const LoraModelSpec &spec, int64_t num_layers,
    const std::function<void(int64_t layer, LoraTargetKind kind, bool &is_attn, bool &is_mlp)> &classify) {
    static_assert(kMaxLoraRank == kernels::kLoraLinearMaxRank, "loader rank limit must match lora_linear kernel");
    adapter.check_model(spec);
    LoraDevice dev;
    dev.rank = adapter.rank;
    dev.scale = adapter.scale;
    dev.fingerprint = adapter.fingerprint;
    if (adapter.is_noop()) return dev;
    if (num_layers > 0) {
        dev.layer_has_attn.assign((size_t)num_layers, 0);
        dev.layer_has_mlp.assign((size_t)num_layers, 0);
    }
    for (const LoraModule &m : adapter.modules) {
        if (lora_target_is_lm_head(m.target)) continue;
        LoraLayerDev d;
        d.target = m.target;
        d.layer = m.layer;
        d.rank = m.rank;
        d.in_dim = m.in_dim;
        d.out_dim = m.out_dim;
        d.a_bf16 = DeviceBuffer<uint16_t>::from_host(m.a_bf16, m.peft_name + ".lora_A");
        std::vector<uint16_t> b_t((size_t)(m.rank * m.out_dim));
        for (int64_t o = 0; o < m.out_dim; ++o)
            for (int64_t j = 0; j < m.rank; ++j)
                b_t[(size_t)(j * m.out_dim + o)] = m.b_bf16[(size_t)(o * m.rank + j)];
        d.b_t_bf16 = DeviceBuffer<uint16_t>::from_host(b_t, m.peft_name + ".lora_B^T");
        d.bytes = (m.a_bf16.size() + b_t.size()) * sizeof(uint16_t);
        dev.bytes += d.bytes;
        bool is_attn = false, is_mlp = false;
        if (classify) classify(m.layer, m.target, is_attn, is_mlp);
        if (m.layer >= 0 && (size_t)m.layer < dev.layer_has_attn.size() && is_attn)
            dev.layer_has_attn[(size_t)m.layer] = 1;
        if (m.layer >= 0 && (size_t)m.layer < dev.layer_has_mlp.size() && is_mlp)
            dev.layer_has_mlp[(size_t)m.layer] = 1;
        const size_t idx = dev.modules.size();
        dev.modules.push_back(std::move(d));
        dev.index[{m.layer, (int)m.target}] = idx;
    }
    return dev;
}

}  // namespace faf
