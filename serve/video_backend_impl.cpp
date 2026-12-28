// The Wan2.2-TI2V-5B video-generation backend (the "video.txt2vid" role). Loads the sentencepiece
// tokenizer + the UMT5 text encoder / DiT / VAE .faf files, and for one request: tokenizes the prompt,
// encodes it with UMT5, seeds the UniPC loop with N(0,1) noise, runs the verified DiT+denorm+VAE
// pipeline (runtime/wan_gen.hpp), and GIF-encodes the frames (serve/gif_encoder.hpp). This is the
// concrete VideoGen behind make_wan_video_gen_backend(); the async job store that calls it lives in
// serve/video_backend.cpp and the HTTP routes in serve/http_server.cpp.
//
// Output is an animated GIF89a: ffmpeg is not available in this deployment, so the serving layer emits
// self-contained looping GIFs rather than MP4. The arbiter interleave hook is accepted but the render
// currently runs inline on the calling (worker) thread; per-quantum arbitration is a later slice.

#include "serve/video_backend.hpp"

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/wan_gen.hpp"
#include "runtime/wan_txt.hpp"
#include "serve/gif_encoder.hpp"
#include "serve/wan_tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <random>
#include <string>
#include <vector>

namespace strix {

namespace {

float bf16_bits_to_f32_local(uint16_t b) { return bf16_bits_to_f32(b); }

// [-1,1] bf16 frame value -> 0..255 sRGB byte (round-to-nearest, clamped).
uint8_t frame_to_u8(uint16_t bits) {
    const float v = std::clamp(bf16_bits_to_f32_local(bits), -1.0f, 1.0f);
    const int u = (int)std::lround((v + 1.0f) * 0.5f * 255.0f);
    return (uint8_t)std::clamp(u, 0, 255);
}

}  // namespace

class WanVideoGenBackend : public VideoGen {
public:
    WanVideoGenBackend(const std::string &tokenizer_path, const std::string &txt_faf, const std::string &dit_faf,
                       const std::string &vae_faf)
        : tokenizer_(std::make_unique<WanTokenizer>(tokenizer_path)),
          txt_(std::make_unique<WanTxt>(txt_faf, kernels::Act::BF16)),
          gen_(std::make_unique<WanVideoGenerator>(dit_faf, vae_faf)) {
        STRIX_HIP_CHECK(hipStreamCreate(&stream_), "video backend: hipStreamCreate");
        const WanVaeDims &vd = gen_->vae().dims();
        spatial_scale_ = vd.spatial_scale;
        temporal_scale_ = vd.temporal_scale;
        z_dim_ = vd.z_dim;
        d_model_ = txt_->dims().d_model;
    }

    ~WanVideoGenBackend() override {
        if (stream_) (void)hipStreamDestroy(stream_);  // nothing to do on failure during teardown
    }

    std::string describe() const override {
        return "Wan2.2-TI2V-5B txt2vid (UMT5 + UniPC + causal-3D-VAE, GIF output)";
    }

    void validate(const VideoGenRequest &req) const override {
        // Wan2.2-TI2V-5B is documented for 720P only (1280x704 / 704x1280); other sizes are
        // out-of-distribution (the official stack renders flat mush, ours saturates to garbage).
        STRIX_CHECK((req.width == 1280 && req.height == 704) || (req.width == 704 && req.height == 1280),
                    "unsupported resolution: Wan2.2-TI2V-5B supports 1280x704 and 704x1280 only, got ", req.width,
                    "x", req.height);
    }

    std::vector<uint8_t> generate_gif(const VideoGenRequest &req) const override {
        std::lock_guard<std::mutex> lk(mu_);
        STRIX_CHECK(!req.prompt.empty(), "video: 'prompt' is required");
        STRIX_CHECK(req.steps >= 1, "video: 'steps' must be >= 1, got ", req.steps);
        STRIX_CHECK(req.fps >= 1 && req.fps <= 60, "video: 'fps' must be in [1,60], got ", req.fps);
        STRIX_CHECK(req.width > 0 && req.height > 0, "video: width/height must be positive");
        STRIX_CHECK(std::isfinite(req.guidance_scale) && req.guidance_scale >= 1.0,
                    "video: 'guidance_scale' must be finite and >= 1, got ", req.guidance_scale);

        // Latent dims from the desired output, validated against the VAE scales + the DiT [1,2,2] patch.
        const int64_t ss = spatial_scale_, ts = temporal_scale_;
        STRIX_CHECK(req.width % ss == 0, "video: width ", req.width, " must be a multiple of the VAE spatial scale ", ss);
        STRIX_CHECK(req.height % ss == 0, "video: height ", req.height, " must be a multiple of the VAE spatial scale ", ss);
        const int64_t W_lat = req.width / ss, H_lat = req.height / ss;
        STRIX_CHECK(H_lat >= 2 && W_lat >= 2 && H_lat % 2 == 0 && W_lat % 2 == 0,
                    "video: latent H/W must be even and >= 2 (output must be a multiple of ", 2 * ss, ")");
        const int64_t num_frames = std::max(1, req.num_frames);
        const int64_t T_lat = ((num_frames - 1) + ts / 2) / ts + 1;  // nearest latent frame count
        const int64_t T_out = 1 + ts * (T_lat - 1);
        const int64_t H_out = H_lat * ss, W_out = W_lat * ss;

        // Tokenize + UMT5-encode the prompt to the [seq, d_model] embedding the DiT cross-attends to.
        const std::vector<int32_t> token_ids = tokenizer_->encode(req.prompt);
        const int64_t seq = (int64_t)token_ids.size();
        STRIX_CHECK(seq >= 1, "video: prompt tokenized to an empty sequence");
        std::vector<int32_t> mask((size_t)seq, 1);  // no padding
        if (std::getenv("WAN_VIDEO_DEBUG")) {
            std::fprintf(stderr, "DEBUG tokenized: seq=%lld first_ids=", (long long)seq);
            for (int64_t i = 0; i < std::min<int64_t>(seq, 16); ++i)
                std::fprintf(stderr, "%d%s", token_ids[(size_t)i], i + 1 < std::min<int64_t>(seq, 16) ? " " : "");
            std::fprintf(stderr, "\n");
        }

        DeviceBuffer<uint16_t> text_dev((size_t)seq * (size_t)d_model_, "video text emb");
        txt_->encode(token_ids.data(), mask.data(), seq, text_dev.get(), stream_);
        STRIX_HIP_CHECK(hipStreamSynchronize(stream_), "video: UMT5 encode sync");
        const std::vector<uint16_t> text_bits = text_dev.to_host();
        std::vector<float> text(text_bits.size());
        for (size_t i = 0; i < text_bits.size(); ++i) text[i] = bf16_bits_to_f32_local(text_bits[i]);
        if (std::getenv("WAN_VIDEO_DEBUG")) {
            float tmin = 1e30f, tmax = -1e30f, tsum = 0;
            for (float v : text) {
                tmin = std::fmin(tmin, v);
                tmax = std::fmax(tmax, v);
                tsum += v;
            }
            std::fprintf(stderr, "DEBUG text: %zu elems min=%.4f max=%.4f mean=%.4f\n", text.size(), tmin, tmax,
                         tsum / (float)text.size());
        }

        // CFG: encode the negative prompt ("" -> UMT5([eos]), matching the pipeline default) and hand
        // the pair to the generator; guidance_scale == 1 skips the negative encode entirely.
        std::vector<float> neg_text;
        int64_t neg_seq = 0;
        if (req.guidance_scale > 1.0) {
            const std::vector<int32_t> neg_ids = tokenizer_->encode(req.negative_prompt);
            STRIX_CHECK(!neg_ids.empty(), "video: negative prompt tokenized to an empty sequence");
            neg_seq = (int64_t)neg_ids.size();
            std::vector<int32_t> neg_mask((size_t)neg_seq, 1);
            DeviceBuffer<uint16_t> neg_dev((size_t)neg_seq * (size_t)d_model_, "video neg text emb");
            txt_->encode(neg_ids.data(), neg_mask.data(), neg_seq, neg_dev.get(), stream_);
            STRIX_HIP_CHECK(hipStreamSynchronize(stream_), "video: UMT5 encode sync (negative)");
            const std::vector<uint16_t> neg_bits = neg_dev.to_host();
            neg_text.resize(neg_bits.size());
            for (size_t i = 0; i < neg_bits.size(); ++i) neg_text[i] = bf16_bits_to_f32_local(neg_bits[i]);
        }

        // Seeded N(0,1) initial latent, channels-first [z_dim, T_lat, H_lat, W_lat] (the pipeline's
        // randn_tensor with no scaling).
        std::vector<float> z_init((size_t)z_dim_ * (size_t)T_lat * (size_t)H_lat * (size_t)W_lat);
        {
            std::mt19937_64 rng(req.seed);
            std::normal_distribution<float> dist(0.0f, 1.0f);
            for (float &v : z_init) v = dist(rng);
        }

        WanGenOptions opts;
        opts.guidance_scale = req.guidance_scale;
        opts.neg_text = neg_text.data();
        opts.neg_text_len = neg_seq;

        std::vector<uint16_t> frames;
        gen_->generate(text.data(), seq, z_init, T_lat, H_lat, W_lat, req.steps, frames, stream_, opts);
        STRIX_HIP_CHECK(hipStreamSynchronize(stream_), "video: generate sync");
        if (std::getenv("WAN_VIDEO_DEBUG")) {
            float fmin = 1e30f, fmax = -1e30f, fsum = 0;
            long nonfinite = 0;
            for (uint16_t b : frames) {
                const float v = bf16_bits_to_f32_local(b);
                if (!std::isfinite(v)) {
                    ++nonfinite;
                    continue;
                }
                fmin = std::fmin(fmin, v);
                fmax = std::fmax(fmax, v);
                fsum += v;
            }
            std::fprintf(stderr, "DEBUG frames: %zu elems nonfinite=%ld min=%.4f max=%.4f mean=%.4f\n",
                         frames.size(), nonfinite, fmin, fmax, fsum / (float)(frames.size() - nonfinite));
        }

        // bf16 [-1,1] channels-last [T_out*H_out*W_out, 3] -> per-frame RGB GifFrames.
        std::vector<GifFrame> gif_frames((size_t)T_out);
        const size_t px = (size_t)H_out * (size_t)W_out;
        for (int64_t t = 0; t < T_out; ++t) {
            gif_frames[(size_t)t].width = (int)W_out;
            gif_frames[(size_t)t].height = (int)H_out;
            gif_frames[(size_t)t].rgb.resize(px * 3);
            const uint16_t *src = frames.data() + (size_t)t * px * 3;
            for (size_t i = 0; i < px * 3; ++i) gif_frames[(size_t)t].rgb[i] = frame_to_u8(src[i]);
        }
        const int delay_cs = std::clamp(100 / req.fps, 1, 65535);
        return encode_animated_gif(gif_frames, delay_cs);
    }

private:
    std::unique_ptr<WanTokenizer> tokenizer_;
    std::unique_ptr<WanTxt> txt_;
    std::unique_ptr<WanVideoGenerator> gen_;
    hipStream_t stream_ = nullptr;
    int64_t spatial_scale_ = 16, temporal_scale_ = 4, z_dim_ = 48, d_model_ = 4096;
    mutable std::mutex mu_;
};

std::unique_ptr<VideoGen> make_wan_video_gen_backend(const std::string &tokenizer_path, const std::string &txt_faf,
                                                     const std::string &dit_faf, const std::string &vae_faf,
                                                     const GenQuotaSubmit &submit) {
    auto backend = std::make_unique<WanVideoGenBackend>(tokenizer_path, txt_faf, dit_faf, vae_faf);
    if (submit) backend->set_gen_submit(submit);
    return backend;
}

}  // namespace strix
