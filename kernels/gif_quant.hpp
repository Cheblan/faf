#pragma once

// GPU GIF palette quantization. The CPU nearest-color search (every pixel x 256 palette colors)
// dominates the animated-GIF encode (~95% of it at 361x512x512); this kernel does the same search
// on the matrix-core GPU so the frames never need a CPU quantize pass. Deterministic and matches
// the CPU path: bf16 [-1,1] -> sRGB byte via clamp/round/clamp, then nearest of 256 palette colors
// by squared Euclidean RGB distance with strict < (first palette entry wins ties).

#include <cstdint>

#include "common/hip_runtime.hpp"

namespace strix::kernels {

// `frames_bf16`: n_pixels*3 bf16 (R,G,B interleaved, channels-last). `palette`: 256*3 u8 (R,G,B).
// `out`: n_pixels u8 palette indices. Launches on `stream`; caller synchronizes.
void gif_quantize_bf16(const void *frames_bf16, const void *palette, void *out, int64_t n_pixels,
                       hipStream_t stream);

}  // namespace strix::kernels
