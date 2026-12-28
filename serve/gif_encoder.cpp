// Animated GIF89a encoder (see serve/gif_encoder.hpp for the contract). Self-contained: median-cut
// palette quantization + GIF LZW (min code size 8), no third-party dependencies. Deterministic by
// construction: sampling stride, box selection (largest extent*count, first index on ties), median
// splits, palette averages (integer rounding) and nearest-color mapping (strict <, first wins) all
// avoid any source of run-to-run variation.

#include "serve/gif_encoder.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "common/check.hpp"

namespace strix {
namespace {

// Median cut samples at most this many pixels across all frames (stride over the concatenated
// frame pixels); enough color statistics for a 256-entry palette, bounded work for big frames.
constexpr size_t kSampleBudget = 200000;
constexpr int kMaxPalette = 256;
constexpr int kMinCodeSize = 8;  // 256-color global color table

using Pix = GifColor;  // public palette color type (serve/gif_encoder.hpp)

// --------------------------------------------------------------------------------------------
// Median-cut quantization
// --------------------------------------------------------------------------------------------

struct Box {
    std::vector<Pix> pixels;
    uint8_t lo[3] = {255, 255, 255};
    uint8_t hi[3] = {0, 0, 0};
};

void box_recompute_bounds(Box &b) {
    for (int c = 0; c < 3; ++c) {
        b.lo[c] = 255;
        b.hi[c] = 0;
    }
    for (const Pix &p : b.pixels) {
        const uint8_t v[3] = {p.r, p.g, p.b};
        for (int c = 0; c < 3; ++c) {
            b.lo[c] = std::min(b.lo[c], v[c]);
            b.hi[c] = std::max(b.hi[c], v[c]);
        }
    }
}

// Splits `b` in place into two boxes at the median along its longest color axis. Returns false if
// the box holds a single color (nothing to split). std::sort is not stable but the comparator is a
// total order on the axis value and the split point is deterministic, so the halves are
// reproducible for identical input.
bool box_split(Box &b, Box &out_a, Box &out_b) {
    if (b.pixels.size() <= 1) return false;
    int axis = 0;
    int best_extent = b.hi[0] - b.lo[0];
    for (int c = 1; c < 3; ++c) {
        const int extent = b.hi[c] - b.lo[c];
        if (extent > best_extent) {
            best_extent = extent;
            axis = c;
        }
    }
    if (best_extent == 0) return false;  // single color: unsplittable leaf
    auto key = [axis](const Pix &p) { return axis == 0 ? p.r : (axis == 1 ? p.g : p.b); };
    std::sort(b.pixels.begin(), b.pixels.end(), [&key](const Pix &x, const Pix &y) { return key(x) < key(y); });
    const size_t mid = b.pixels.size() / 2;
    out_a.pixels.assign(b.pixels.begin(), b.pixels.begin() + mid);
    out_b.pixels.assign(b.pixels.begin() + mid, b.pixels.end());
    box_recompute_bounds(out_a);
    box_recompute_bounds(out_b);
    return true;
}

// Median cut: repeatedly split the box with the largest (longest-axis extent * pixel count) until
// kMaxPalette boxes (or no splittable box remains). Each box's palette entry is the integer-rounded
// average of its pixels.
std::vector<Pix> median_cut_palette(std::vector<Pix> samples) {
    std::vector<Box> boxes;
    if (samples.empty()) return {};
    Box root;
    root.pixels = std::move(samples);
    box_recompute_bounds(root);
    boxes.push_back(std::move(root));
    while ((int)boxes.size() < kMaxPalette) {
        int best = -1;
        int best_score = 0;
        for (int i = 0; i < (int)boxes.size(); ++i) {
            const Box &b = boxes[i];
            if (b.pixels.size() <= 1) continue;
            const int extent = std::max<int>(b.hi[0] - b.lo[0], std::max<int>(b.hi[1] - b.lo[1], b.hi[2] - b.lo[2]));
            if (extent == 0) continue;  // single color: unsplittable leaf
            const int score = extent * (int)b.pixels.size();
            if (score > best_score) {  // strict >: first index wins ties (deterministic)
                best_score = score;
                best = i;
            }
        }
        if (best < 0) break;  // nothing splittable left
        Box a, b2;
        STRIX_CHECK(box_split(boxes[best], a, b2), "median cut failed to split box ", best);
        boxes[best] = std::move(a);
        boxes.push_back(std::move(b2));
    }
    std::vector<Pix> palette;
    palette.reserve(boxes.size());
    for (const Box &b : boxes) {
        STRIX_CHECK(!b.pixels.empty(), "median cut produced an empty box");
        const size_t n = b.pixels.size();
        uint32_t sr = 0, sg = 0, sb = 0;
        for (const Pix &p : b.pixels) {
            sr += p.r;
            sg += p.g;
            sb += p.b;
        }
        // Integer rounding of the mean (deterministic; no float path).
        Pix avg;
        avg.r = (uint8_t)((sr + n / 2) / n);
        avg.g = (uint8_t)((sg + n / 2) / n);
        avg.b = (uint8_t)((sb + n / 2) / n);
        palette.push_back(avg);
    }
    // Pad to exactly 256 entries (the GIF header declares a full 256-entry global color table):
    // repeat the last color, or black if the palette is empty.
    while ((int)palette.size() < kMaxPalette) palette.push_back(palette.empty() ? Pix{0, 0, 0} : palette.back());
    return palette;
}

// --------------------------------------------------------------------------------------------
// GIF LZW (min code size 8: clear = 256, EOI = 257, codes start at 9 bits)
// --------------------------------------------------------------------------------------------

class LzwEncoder {
public:
    void run(const std::vector<uint8_t> &indices, std::vector<uint8_t> &bitstream) {
        reset_dictionary();
        emit_code(kClear, bitstream);
        if (indices.empty()) {
            emit_code(kEoi, bitstream);
            flush_bits(bitstream);
            return;
        }
        uint32_t prev = indices[0];
        for (size_t i = 1; i < indices.size(); ++i) {
            const uint32_t c = indices[i];
            const uint32_t key = pair_key(prev, c);
            const int32_t found = table_lookup(key);
            if (found >= 0) {
                prev = (uint32_t)found;
                continue;
            }
            emit_code(prev, bitstream);
            if (next_code_ == 4096u) {
                emit_code(kClear, bitstream);  // 12-bit dictionary full: clear and restart at 9 bits
                reset_dictionary();
            } else {
                table_insert(key, next_code_);
                ++next_code_;
                // GIF 'early change': the decoder widens the code one slot earlier along the
                // dictionary than the encoder does (it adds the (prev, c) entry before the
                // encoder's next match), so the encoder widens only after filling slot 2^w:
                // bump when next_code == (1 << code_size) + 1. Verified against real-world GIFs.
                if (code_size_ < 12 && next_code_ == (1u << code_size_) + 1u) {
                    ++code_size_;
                }
            }
            prev = c;
        }
        emit_code(prev, bitstream);
        emit_code(kEoi, bitstream);
        flush_bits(bitstream);
    }

private:
    static constexpr uint32_t kClear = 1u << kMinCodeSize;  // 256
    static constexpr uint32_t kEoi = kClear + 1;            // 257
    static constexpr uint32_t kFirstCode = kEoi + 1;        // 258
    static constexpr size_t kTableSize = 1u << 18;          // open-addressing table, keys < 2^20
    static constexpr uint32_t kEmpty = 0xFFFFFFFFu;

    uint32_t code_size_ = kMinCodeSize + 1;  // 9
    uint32_t next_code_ = kFirstCode;        // next free dictionary slot
    uint64_t bitbuf_ = 0;
    int bitcnt_ = 0;
    std::vector<uint32_t> table_keys_ = std::vector<uint32_t>(kTableSize, kEmpty);
    std::vector<uint16_t> table_codes_ = std::vector<uint16_t>(kTableSize, 0);

    // Key for the dictionary pair (prefix, c): prefix < 4096, c < 256 => key < 2^20.
    static uint32_t pair_key(uint32_t prefix, uint32_t c) { return (prefix << 8) | c; }

    static uint32_t hash_key(uint32_t key) { return key * 2654435761u; }

    void reset_dictionary() {
        std::fill(table_keys_.begin(), table_keys_.end(), kEmpty);
        next_code_ = kFirstCode;
        code_size_ = kMinCodeSize + 1;
    }

    int32_t table_lookup(uint32_t key) const {
        size_t i = hash_key(key) & (kTableSize - 1);
        while (table_keys_[i] != kEmpty) {
            if (table_keys_[i] == key) return (int32_t)table_codes_[i];
            i = (i + 1) & (kTableSize - 1);
        }
        return -1;
    }

    void table_insert(uint32_t key, uint32_t code) {
        size_t i = hash_key(key) & (kTableSize - 1);
        while (table_keys_[i] != kEmpty) {
            if (table_keys_[i] == key) {  // overwrite (cannot happen with a correct clear schedule)
                table_codes_[i] = (uint16_t)code;
                return;
            }
            i = (i + 1) & (kTableSize - 1);
        }
        table_keys_[i] = key;
        table_codes_[i] = (uint16_t)code;
    }

    void emit_code(uint32_t code, std::vector<uint8_t> &bitstream) {
        bitbuf_ |= (uint64_t)code << bitcnt_;
        bitcnt_ += (int)code_size_;
        while (bitcnt_ >= 8) {
            bitstream.push_back((uint8_t)(bitbuf_ & 0xFF));
            bitbuf_ >>= 8;
            bitcnt_ -= 8;
        }
    }

    void flush_bits(std::vector<uint8_t> &bitstream) {
        if (bitcnt_ > 0) {
            bitstream.push_back((uint8_t)(bitbuf_ & 0xFF));
            bitbuf_ = 0;
            bitcnt_ = 0;
        }
    }

};

// GIF LZW data block: min code size byte, then <= 255-byte sub-blocks, terminated by 0x00.
void append_lzw_data_block(const std::vector<uint8_t> &indices, std::vector<uint8_t> &out) {
    std::vector<uint8_t> bitstream;
    bitstream.reserve(indices.size());  // upper bound: one byte per index at worst
    LzwEncoder().run(indices, bitstream);
    out.push_back((uint8_t)kMinCodeSize);
    size_t pos = 0;
    while (pos < bitstream.size()) {
        const size_t n = std::min<size_t>(255, bitstream.size() - pos);
        out.push_back((uint8_t)n);
        out.insert(out.end(), bitstream.begin() + pos, bitstream.begin() + pos + n);
        pos += n;
    }
    out.push_back(0x00);
}

void put_u16_le(std::vector<uint8_t> &out, uint32_t v) {
    out.push_back((uint8_t)(v & 0xFF));
    out.push_back((uint8_t)((v >> 8) & 0xFF));
}

}  // namespace

GifPalette gif_build_palette(const std::vector<GifFrame> &frames) {
    if (frames.empty()) return {};  // documented: empty input => empty output
    for (size_t f = 0; f < frames.size(); ++f) {
        const GifFrame &fr = frames[f];
        STRIX_CHECK(fr.width > 0 && fr.height > 0, "frame ", f, " has empty dimensions ", fr.width, "x", fr.height);
        STRIX_CHECK(fr.rgb.size() == (size_t)fr.width * (size_t)fr.height * 3, "frame ", f, " rgb buffer is ",
                    fr.rgb.size(), " bytes, expected ", (size_t)fr.width * (size_t)fr.height * 3);
    }

    // ---- sample pixels across all frames for median cut (stride keeps the total <= budget) ----
    size_t total = 0;
    for (const GifFrame &fr : frames) total += (size_t)fr.width * (size_t)fr.height;
    const size_t stride = std::max<size_t>(1, (total + kSampleBudget - 1) / kSampleBudget);
    std::vector<Pix> samples;
    samples.reserve(std::min(total, kSampleBudget));
    size_t seen = 0;
    for (const GifFrame &fr : frames) {
        const size_t n = (size_t)fr.width * (size_t)fr.height;
        for (size_t i = 0; i < n; ++i) {
            if (seen % stride == 0) {
                const uint8_t *px = fr.rgb.data() + i * 3;
                samples.push_back(Pix{px[0], px[1], px[2]});
            }
            ++seen;
        }
    }
    GifPalette palette = median_cut_palette(std::move(samples));
    STRIX_CHECK(palette.size() == (size_t)kMaxPalette, "palette has ", palette.size(), " entries, expected ", kMaxPalette);
    return palette;
}

GifIndexed gif_quantize_cpu(const std::vector<GifFrame> &frames, const GifPalette &palette) {
    // ---- quantize every frame to palette indices (nearest color, Euclidean distance in RGB) ----
    GifIndexed indexed(frames.size());
    for (size_t f = 0; f < frames.size(); ++f) {
        const GifFrame &fr = frames[f];
        const size_t n = (size_t)fr.width * (size_t)fr.height;
        indexed[f].resize(n);
        for (size_t i = 0; i < n; ++i) {
            const int pr = fr.rgb[i * 3], pg = fr.rgb[i * 3 + 1], pb = fr.rgb[i * 3 + 2];
            int best = 0;
            int64_t best_d = INT64_MAX;
            for (int k = 0; k < (int)palette.size(); ++k) {
                const int dr = pr - (int)palette[k].r, dg = pg - (int)palette[k].g, db = pb - (int)palette[k].b;
                const int64_t d = (int64_t)dr * dr + (int64_t)dg * dg + (int64_t)db * db;
                if (d < best_d) {  // strict <: first palette entry wins ties (deterministic)
                    best_d = d;
                    best = k;
                }
            }
            indexed[f][i] = (uint8_t)best;
        }
    }
    return indexed;
}

std::vector<uint8_t> gif_assemble(const std::vector<GifFrame> &frames, const GifPalette &palette,
                                  const GifIndexed &indexed, int delay_cs) {
    STRIX_CHECK(delay_cs >= 0 && delay_cs <= 65535, "delay_cs ", delay_cs, " must be in [0, 65535]");
    STRIX_CHECK(indexed.size() == frames.size(), "indexed has ", indexed.size(), " frames, expected ", frames.size());
    for (size_t f = 0; f < frames.size(); ++f) {
        const size_t n = (size_t)frames[f].width * (size_t)frames[f].height;
        STRIX_CHECK(indexed[f].size() == n, "frame ", f, " has ", indexed[f].size(), " indices, expected ", n);
    }

    // ---- assemble the GIF89a file ----
    size_t total_pixels = 0;
    for (const auto &ix : indexed) total_pixels += ix.size();
    std::vector<uint8_t> out;
    out.reserve(64 + frames.size() * 64 + total_pixels + total_pixels / 2);
    out.insert(out.end(), {'G', 'I', 'F', '8', '9', 'a'});
    // Logical Screen Descriptor: canvas = first frame, global color table flag set, 8-bit color
    // resolution (0x7), GCT size field 7 => 2^(7+1) = 256 entries.
    put_u16_le(out, (uint32_t)frames[0].width);
    put_u16_le(out, (uint32_t)frames[0].height);
    out.push_back(0x80 | 0x70 | 0x07);  // GCT flag | color resolution 8 | no sort | GCT size 7
    out.push_back(0x00);                // background color index
    out.push_back(0x00);                // pixel aspect ratio
    // Global Color Table: exactly 256 RGB entries.
    for (const Pix &p : palette) {
        out.push_back(p.r);
        out.push_back(p.g);
        out.push_back(p.b);
    }
    // NETSCAPE2.0 application extension: loop forever (loop count 0).
    out.insert(out.end(), {0x21, 0xFF, 0x0B});
    out.insert(out.end(), {'N', 'E', 'T', 'S', 'C', 'A', 'P', 'E', '2', '.', '0'});
    out.insert(out.end(), {0x03, 0x01});
    put_u16_le(out, 0);  // infinite loop
    out.push_back(0x00);
    // Per frame: Graphic Control Extension + Image Descriptor + LZW data.
    for (size_t f = 0; f < frames.size(); ++f) {
        const GifFrame &fr = frames[f];
        out.insert(out.end(), {0x21, 0xF9, 0x04});
        out.push_back(0x00);  // packed: disposal = 0, user input flag = 0, no transparency
        put_u16_le(out, (uint32_t)delay_cs);
        out.push_back(0x00);  // transparent color index (unused: flag = 0)
        out.push_back(0x00);  // block terminator
        out.push_back(0x2C);  // image separator
        put_u16_le(out, 0);   // left
        put_u16_le(out, 0);   // top
        put_u16_le(out, (uint32_t)fr.width);
        put_u16_le(out, (uint32_t)fr.height);
        out.push_back(0x00);  // packed: no local color table, not interlaced, not sorted
        append_lzw_data_block(indexed[f], out);
    }
    out.push_back(0x3B);  // trailer
    return out;
}

std::vector<uint8_t> encode_animated_gif(const std::vector<GifFrame> &frames, int delay_cs) {
    if (frames.empty()) return {};  // documented: empty input => empty output
    // Optional stage timing (STRIX_GIF_TIME=1): zero cost when unset.
    const bool kTime = std::getenv("STRIX_GIF_TIME") != nullptr;
    const auto gif_t0 = std::chrono::steady_clock::now();
    const GifPalette palette = gif_build_palette(frames);
    const auto gif_t1 = std::chrono::steady_clock::now();
    const GifIndexed indexed = gif_quantize_cpu(frames, palette);
    const auto gif_t2 = std::chrono::steady_clock::now();
    std::vector<uint8_t> out = gif_assemble(frames, palette, indexed, delay_cs);
    if (kTime) {
        const auto gif_t3 = std::chrono::steady_clock::now();
        const auto ms = [](const auto &a, const auto &b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        std::fprintf(stderr,
                     "gif: frames=%zu median_cut=%.0fms quantize=%.0fms lzw+assemble=%.0fms total=%.0fms\n",
                     frames.size(), ms(gif_t0, gif_t1), ms(gif_t1, gif_t2), ms(gif_t2, gif_t3), ms(gif_t0, gif_t3));
    }
    return out;
}

}  // namespace strix
