#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace faf {

struct BuiltinAblitPreset {
    const char *name;
    const char *spec_json;
    size_t spec_size;
    const uint8_t *dir_data;
    size_t dir_size;
};

// Returns the compiled-in preset for preset_name, or nullptr if unknown.
const BuiltinAblitPreset *find_builtin_ablit_preset(const std::string &preset_name);

}  // namespace faf
