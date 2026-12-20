#pragma once

// Dependency-free animated GIF89a encoder for the serving layer: turns RGB frames into a looping
// GIF file without ffmpeg or any third-party library (the engine must emit animated previews where
// ffmpeg is not available anywhere). One global palette of <= 256 colors is built by median cut over
// a bounded sample of all frames' pixels; every frame is quantized to that palette and compressed
// with GIF-specified LZW (min code size 8). Fully deterministic: identical frames + delay always
// produce byte-identical output. Empty frame list => empty output (documented on the function).

#include <cstdint>
#include <vector>

namespace strix {

struct GifFrame { int width = 0; int height = 0; std::vector<uint8_t> rgb; };  // rgb = width*height*3, 8-bit sRGB, row-major top-to-bottom
// Encodes `frames` as an animated GIF89a that loops forever. `delay_cs` is the per-frame display
// delay in centiseconds (e.g. 8 = 12.5fps, 10 = 10fps). Uses a single global palette (<=256 colors)
// built by median-cut over a sample of all frames' pixels. Returns the complete GIF file bytes.
// An empty `frames` vector returns an empty vector (no GIF is emitted).
std::vector<uint8_t> encode_animated_gif(const std::vector<GifFrame> &frames, int delay_cs);

}  // namespace strix
