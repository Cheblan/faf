#pragma once

// The attention K/V cache formats, in one place for everything that names one: the kv-cache option, the page pool, the
// sessions, the prompt cache's fingerprints and the quality tools. Host only, no HIP.

#include "common/check.hpp"

#include <cstdint>
#include <string>

namespace faf {

// Act: the activation dtype (BF16; the config says bf16). Q8: 8 bits (kernels/kv8.hpp), the MTP layer in Act.
// Rot6: 6 bits after a rotation (kernels/rot6.hpp), the MTP layer too. The numbers are written to saved states
// (Mistral5StateHeader): never renumber them.
enum class KvFormat : uint32_t { Act = 0, Q8 = 1, Rot6 = 2 };

// The version of rot6's stored bytes: rotation signs, levels, code choice, packing and scale. Raise it whenever
// kernels/rot6_math.hpp would encode the same K/V to other bytes or decode the same bytes to other values - the sizes
// stay the same then, so only the fingerprint keeps an old .pcache entry from being read with the new codec.
#define FAF_ROT6_VERSION "1"

struct KvFormatNames {
    KvFormat format;
    const char *name;         // the kv-cache option
    const char *qwen_tag;     // in the Qwen state fingerprint (nothing for bf16: those entries stay valid)
    const char *mistral_tag;  // in the Mistral 5 state fingerprint
    const char *calib_key;    // in Mistral 5's MTP calibration key (Qwen's: rot6 only, see tools/faf-server.cpp)
};
inline constexpr KvFormatNames kKvFormats[] = {
    {KvFormat::Act, "bf16", "", "kv-bf16", ""},
    {KvFormat::Q8, "q8", " kv8", "kv-q8", "+kvq8"},
    {KvFormat::Rot6, "rot6", " rot6." FAF_ROT6_VERSION, "kv-rot6." FAF_ROT6_VERSION, "+kvrot6"},
};
inline constexpr const char *kKvFormatChoices = "bf16, q8 or rot6";

inline const KvFormatNames &kv_format_names(KvFormat f) {
    for (const KvFormatNames &n : kKvFormats)
        if (n.format == f) return n;
    FAF_FAIL("kv_format_names: unknown KvFormat ", (int)f);
}
inline const char *kv_format_name(KvFormat f) { return kv_format_names(f).name; }

inline bool is_kv_format(const std::string &v) {
    for (const KvFormatNames &n : kKvFormats)
        if (v == n.name) return true;
    return false;
}
inline KvFormat parse_kv_format(const std::string &v) {
    for (const KvFormatNames &n : kKvFormats)
        if (v == n.name) return n.format;
    FAF_FAIL("parse_kv_format: '", v, "', expected ", kKvFormatChoices);
}

// Stops a session or the server when the model has no rot6 attention path: never run another format instead.
inline void check_kv_format(const char *model, KvFormat f, bool has_rot6) {
    kv_format_names(f);  // an unknown value throws
    FAF_CHECK(f != KvFormat::Rot6 || has_rot6, "kv-cache = rot6 is not available for ", model,
              " yet; set kv-cache to bf16 or q8");
}

}  // namespace faf
