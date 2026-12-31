#pragma once

#include "formats/faf.hpp"

namespace faf {

// --mtp-from preserves source_fingerprint for the n-gram table. Its own metadata
// describes a path and file header, so use the packed payload hashes instead.
inline uint64_t qwen_state_layout_hash(const FafFile &f, bool use_mtp) {
    const std::string &layout = f.meta("layout");
    const auto src = f.meta().find("mtp_source");
    if (!use_mtp || src == f.meta().end() || src->second.empty() || src->second == "checkpoint")
        return faf_hash64(layout.data(), layout.size());

    std::string key = layout;
    for (const auto &tensor : f.tensors()) {
        if (!tensor.name.starts_with("mtp.")) continue;
        key += "|" + tensor.name;
        for (const auto &component : tensor.components) key += ":" + std::to_string(component.hash);
    }
    return faf_hash64(key.data(), key.size());
}

}  // namespace faf
