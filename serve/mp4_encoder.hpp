#pragma once

// Self-contained MP4 muxer for the video backend: encodes a run of RGB24 frames + interleaved 16-bit
// PCM into an h264 (libx264, yuv420p) + AAC (48 kHz) MP4, entirely in-process via the FFmpeg
// libraries (libavcodec / libavformat / libavutil / libswscale) linked into the server. No ffmpeg
// binary is shelled out to, so the serving layer stays self-contained (the design constraint that
// originally forced GIF output). Only compiled when the build finds FFmpeg (STRIX_HAVE_MP4); the
// video backend degrades to GIF-only when it is absent.

#include <cstdint>
#include <vector>

namespace strix {

// One MP4 to encode. rgb holds n_frames consecutive rgb24 frames (row-major, width*height*3 bytes
// each); pcm is interleaved 16-bit signed samples at sample_rate Hz across channels. Throws
// std::runtime_error if the encode fails (bad dimensions, encoder/muxer error).
struct Mp4Input {
    int width = 0;
    int height = 0;
    double fps = 24.0;
    std::vector<uint8_t> rgb;  // n_frames * width * height * 3
    int n_frames = 0;
    std::vector<int16_t> pcm;  // interleaved, sample_rate * channels samples total
    int sample_rate = 48000;
    int channels = 2;
};

std::vector<uint8_t> encode_mp4(const Mp4Input &in);

}  // namespace strix
