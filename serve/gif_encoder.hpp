#pragma once

// Dependency-free animated GIF89a encoder for the serving layer: turns RGB frames into a looping
// GIF file without ffmpeg or any third-party library (the engine must emit animated previews where
// ffmpeg is not available anywhere). One global palette of <= 256 colors is built by median cut over
// a bounded sample of all frames' pixels; every frame is quantized to that palette and compressed
// with GIF-specified LZW (min code size 8). Fully deterministic: identical frames + delay always
// produce byte-identical output. Empty frame list => empty output (documented on the function).
//
// The encode is split into three stages so a caller can swap the (CPU-bound) per-pixel quantization
// for a GPU implementation: gif_build_palette -> quantize -> gif_assemble. encode_animated_gif is
// the all-CPU convenience path (median cut + nearest-color quantize + LZW).

#include <cstdint>
#include <vector>

namespace strix {

struct GifFrame { int width = 0; int height = 0; std::vector<uint8_t> rgb; };  // rgb = width*height*3, 8-bit sRGB, row-major top-to-bottom
struct GifColor { uint8_t r = 0, g = 0, b = 0; };
using GifPalette = std::vector<GifColor>;  // exactly 256 entries (GIF global color table)
// Per-frame palette indices (one byte per pixel, F-major row-major), produced by a quantizer.
using GifIndexed = std::vector<std::vector<uint8_t>>;

// Stage 1: build the 256-entry global palette by median cut over a bounded sample of `frames`.
GifPalette gif_build_palette(const std::vector<GifFrame> &frames);

// Stage 2 (CPU reference): quantize every frame to palette indices by nearest color. The GPU
// path (kernels::gif_quantize_bf16) replaces this; kept for the CPU encode + parity testing.
GifIndexed gif_quantize_cpu(const std::vector<GifFrame> &frames, const GifPalette &palette);

// Stage 3: assemble the GIF89a file from the frames, palette, and pre-quantized indices.
// `indexed[f]` must hold width*height bytes for frame f. Returns the complete GIF file bytes.
std::vector<uint8_t> gif_assemble(const std::vector<GifFrame> &frames, const GifPalette &palette,
                                  const GifIndexed &indexed, int delay_cs);

// Encodes `frames` as an animated GIF89a that loops forever. `delay_cs` is the per-frame display
// delay in centiseconds (e.g. 8 = 12.5fps, 10 = 10fps). Uses a single global palette (<=256 colors)
// built by median cut over a sample of all frames' pixels. Returns the complete GIF file bytes.
// An empty `frames` vector returns an empty vector (no GIF is emitted).
std::vector<uint8_t> encode_animated_gif(const std::vector<GifFrame> &frames, int delay_cs);

}  // namespace strix
