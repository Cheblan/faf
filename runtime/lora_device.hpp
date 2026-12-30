#pragma once

// Shared read-only device storage for general PEFT LoRA adapters across Qwen4Exp, Qwen4Moe, and Mistral5.
// Built into a local struct and moved into the model atomically on success (zero leaked buffers on failure).
// Mutable z = A * x scratch always lives per-Session, never inside LoraDevice.

#include "common/check.hpp"
#include "kernels/lora_linear.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/lm_head_lora.hpp"

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <string>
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

inline LmHeadLoraDev upload_lm_head_lora_dev(const LoraModule &m, float scale, uint64_t fingerprint, int64_t d,
                                             int64_t vocab, const std::string &source = "",
                                             const std::string &base_model = "") {
    FAF_CHECK(lora_target_is_lm_head(m.target) && m.rank >= 1 && m.rank <= kMaxLoraRank &&
                  m.in_dim >= 1 && m.out_dim >= 1 &&
                  m.a_bf16.size() == (size_t)m.rank * (size_t)m.in_dim &&
                  m.b_bf16.size() == (size_t)m.out_dim * (size_t)m.rank && std::isfinite(scale),
              "LoRA '", source, "': invalid lm_head module (rank ", m.rank, ", A ", m.a_bf16.size(),
              " values, B ", m.b_bf16.size(), " values, scale ", scale, ")");
    const std::string made_for =
        base_model.empty() ? std::string() : " (its adapter_config.json names base model '" + base_model + "')";
    FAF_CHECK(m.in_dim == d, "LoRA '", source, "'", made_for, ": lora_A is [", m.rank, ", ", m.in_dim,
              "], but the loaded model has hidden size ", d, " - this adapter is for another model");
    FAF_CHECK(m.out_dim == vocab, "LoRA '", source, "'", made_for, ": lora_B is [", m.out_dim, ", ", m.rank,
              "], but the loaded model's LM head has ", vocab, " rows - this adapter is for another model");
    LmHeadLoraDev dev;
    dev.rank = m.rank;
    dev.vocab = m.out_dim;
    dev.scale = scale;
    dev.fingerprint = fingerprint;
    dev.a_bf16 = DeviceBuffer<uint16_t>::from_host(m.a_bf16, "lm_head.lora_A");
    dev.b_bf16 = DeviceBuffer<uint16_t>::from_host(m.b_bf16, "lm_head.lora_B");
    std::vector<uint16_t> b_t((size_t)(m.rank * m.out_dim));
    for (int64_t id = 0; id < m.out_dim; ++id)
        for (int64_t j = 0; j < m.rank; ++j)
            b_t[(size_t)(j * m.out_dim + id)] = m.b_bf16[(size_t)(id * m.rank + j)];
    dev.b_t_bf16 = DeviceBuffer<uint16_t>::from_host(b_t, "lm_head.lora_B^T");
    dev.bytes = (m.a_bf16.size() + m.b_bf16.size() + b_t.size()) * sizeof(uint16_t);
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
    int64_t num_layers = 0;
    float scale = 0.0f;
    uint64_t fingerprint = 0;
    size_t bytes = 0;
    std::vector<LoraLayerDev> modules;
    std::vector<int32_t> slot_table;     // [num_layers * kNumLoraTargetKinds] -> modules[] idx or -1
    std::vector<uint8_t> target_present; // [kNumLoraTargetKinds] -> 1 if any layer carries target

    bool has_any() const { return !modules.empty() && scale != 0.0f; }
    bool has_hidden() const { return !modules.empty() && scale != 0.0f; }

    const LoraLayerDev *find(int64_t layer, LoraTargetKind target) const {
        if (!has_any() || layer < 0 || layer >= num_layers) return nullptr;
        const size_t ti = static_cast<size_t>(target);
        if (ti >= kNumLoraTargetKinds) return nullptr;
        const int32_t idx = slot_table[(size_t)layer * kNumLoraTargetKinds + ti];
        return idx < 0 ? nullptr : &modules[(size_t)idx];
    }

    bool has(int64_t layer, LoraTargetKind target) const { return find(layer, target) != nullptr; }

    bool has_any_of(int64_t layer, std::initializer_list<LoraTargetKind> targets) const {
        if (!has_any()) return false;
        for (LoraTargetKind k : targets)
            if (find(layer, k) != nullptr) return true;
        return false;
    }

    bool has_target_any_layer(LoraTargetKind target) const {
        const size_t ti = static_cast<size_t>(target);
        return has_any() && ti < target_present.size() && target_present[ti] != 0;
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
inline LoraDevice upload_hidden_lora_device(const LoraAdapter &adapter, const LoraModelSpec &spec, int64_t num_layers) {
    static_assert(kMaxLoraRank == kernels::kLoraLinearMaxRank, "loader rank limit must match lora_linear kernel");
    adapter.check_model(spec);
    LoraDevice dev;
    dev.rank = adapter.rank;
    dev.num_layers = num_layers;
    dev.scale = adapter.scale;
    dev.fingerprint = adapter.fingerprint;
    if (adapter.is_noop()) return dev;
    if (num_layers > 0) dev.slot_table.assign((size_t)num_layers * kNumLoraTargetKinds, -1);
    dev.target_present.assign(kNumLoraTargetKinds, 0);
    for (const LoraModule &m : adapter.modules) {
        if (lora_target_is_lm_head(m.target)) continue;
        const size_t ti = static_cast<size_t>(m.target);
        FAF_CHECK(m.layer >= 0 && m.layer < num_layers && ti < kNumLoraTargetKinds,
                  "upload_hidden_lora_device: target/layer out of range (", lora_target_name(m.target), ", layer ",
                  m.layer, ")");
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
        const int32_t idx = (int32_t)dev.modules.size();
        dev.modules.push_back(std::move(d));
        dev.slot_table[(size_t)m.layer * kNumLoraTargetKinds + ti] = idx;
        dev.target_present[ti] = 1;
    }
    return dev;
}

}  // namespace faf
