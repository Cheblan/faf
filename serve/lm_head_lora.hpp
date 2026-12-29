#pragma once

// Reads PEFT LoRA adapters (runtime/lm_head_lora.hpp) straight from a PEFT adapter directory - adapter_config.json +
// adapter_model.safetensors, the layout peft's save_pretrained writes - with no conversion step. Host-only.
//
// Everything unsupported is refused loudly rather than half-applied:
// peft_type LORA; bias none; fan_in_fan_out false; no DoRA, no modules_to_save, no per-module rank / alpha patterns;
// duplicate JSON keys in adapter_config.json refused; symlinks escaping the adapter directory refused; config capped
// at 4 MiB; exact {lora_A, lora_B} pairs with shapes [r, in] / [out, r] (r in 1..kMaxLoraRank) in BF16, FP16 or FP32;
// every element finite.

#include "runtime/lm_head_lora.hpp"

#include <string>

namespace faf {

// Backwards-compatible LM-head-only reader (target_modules == ["lm_head"], strength > 0, finite).
// Throws faf::Error naming the file, the field and what was expected.
LmHeadLora load_lm_head_lora(const std::string &path, double strength = 1.0);

// General PEFT LoRA reader supporting lm_head and linear layer targets across Qwen4Exp, Qwen4Moe, and Mistral5.
// strength >= 0, finite: strength == 0 yields an exact Bit-ID no-op (scale = 0.0f, fingerprint = 0) after still
// validating the adapter directory and files fail-closed.
LoraAdapter load_lora(const std::string &path, double strength = 1.0);

}  // namespace faf
