// The LTX-2.5 video-generation backend (the "video.txt2vid" role), engine-native. For one request it
// runs the verified LTX-2.5 chain on the GPU: text connectors (runtime/ltx2_conn) -> seeded packed
// noise -> the flow-match Euler denoise loop over the joint video+audio DiT (runtime/ltx2_gen) ->
// per-channel latent denormalization -> the conv-VAE decoder (runtime/ltx2_vae) -> GIF frames
// (serve/gif_encoder.hpp). This is the concrete VideoGen behind make_ltx_video_gen_backend(); the
// async job store that calls it lives in serve/video_backend.cpp and the HTTP routes in
// serve/http_server.cpp. The Wan2.2 backend (serve/video_backend_impl.cpp) is the sibling.
//
// Output is an animated GIF89a (no ffmpeg in this deployment). The joint DiT denoises a coupled audio
// stream (video<->audio through a2v/v2a); when the audio stack (ltx2_avae.faf + ltx2_voc.faf +
// ltx2_avae_norm.bin) sits next to the video VAE, generate_wav decodes that same DiT run to a 48 kHz
// stereo WAV (the denoised latents are cached, so the DiT runs once per job), served by the
// /v1/videos/{id}/audio route.
//
// TEXT ENCODER: LTX-2.5 conditions on a 12B Gemma4Unified text encoder (runtime/ltx2_txt) whose
// packed per-layer hidden states [seq, 188160] the connectors consume. text_encode() tokenizes the
// prompt with the Gemma4 SentencePiece-BPE tokenizer (serve/gemma_tokenizer) and runs the TE in
// process. For pipeline testing without the TE, set STRIX_LTX2_TEST_TOKENS=<golden dir> to load
// pre-computed connector tokens (video_tokens.bin / audio_tokens.bin / text_mask.bin) directly.
//
// Latent-space contract (validated by tools/ltx2_denoise + tools/parity_ltx2_vae): the DiT
// accumulates in the VAE's NORMALIZED latent space (initial noise ~ N(0,1)); vae.decode expects
// DENORMALIZED latents, so the final packed latents are denormalized per channel
// (x * latents_std / scaling_factor + latents_mean, scaling 1.0) before decode. The denorm stats
// ship as a 256-float fp32 sidecar (latents_mean[128] then latents_std[128]) next to ltx2_vae.faf,
// dumped by tools/dump_ltx2_vae_norm.py.

#include "serve/video_backend.hpp"

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "common/ltx2_profile.hpp"
#include "runtime/ltx2_conn.hpp"
#include "runtime/ltx2_gen.hpp"
#include "runtime/ltx2_vae.hpp"
#include "runtime/ltx2_avae.hpp"
#include "runtime/ltx2_txt.hpp"
#include "runtime/ltx2_voc.hpp"
#include "serve/gemma_tokenizer.hpp"
#include "serve/gif_encoder.hpp"
#include "kernels/gif_quant.hpp"
#ifdef STRIX_HAVE_MP4
#include "serve/mp4_encoder.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix {

namespace {

// LTX-2.5 geometry (from the VAE config + the DiT dims): spatial scale 32, temporal scale 8,
// packed latent channels 128, audio latent rate 25 frames / second of video.
constexpr int64_t kSpatialScale = 32;
constexpr int64_t kTemporalScale = 8;
constexpr int64_t kLatentCh = 128;
constexpr double kAudioLatentsPerSecond = 25.0;

float bf16_to_f32(uint16_t b) { return bf16_bits_to_f32(b); }
uint16_t f32_to_bf16(float v) { return f32_to_bf16_bits(v); }

// Teardown free: hipFree is nodiscard; a failed free during request cleanup is not actionable.
void hip_free_quiet(void *p) {
    if (p) (void)hipFree(p);
}

// [-1,1] bf16 frame value -> 0..255 sRGB byte (round-to-nearest, clamped).
uint8_t frame_to_u8(uint16_t bits) {
    const float v = std::clamp(bf16_to_f32(bits), -1.0f, 1.0f);
    const int u = (int)std::lround((v + 1.0f) * 0.5f * 255.0f);
    return (uint8_t)std::clamp(u, 0, 255);
}

std::vector<float> read_f32_file(const std::string &path) {
    std::FILE *f = std::fopen(path.c_str(), "rb");
    STRIX_CHECK(f != nullptr, "cannot open ", path);
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<float> v((size_t)sz / 4);
    const size_t rd = v.empty() ? 0 : std::fread(v.data(), 4, v.size(), f);
    std::fclose(f);
    STRIX_CHECK(rd == v.size(), "short read on ", path);
    return v;
}

bool file_exists(const std::string &p) { return std::filesystem::is_regular_file(p); }

std::vector<uint16_t> to_bf16(const std::vector<float> &in) {
    std::vector<uint16_t> out(in.size());
    for (size_t i = 0; i < in.size(); ++i) out[i] = f32_to_bf16(in[i]);
    return out;
}

std::vector<float> from_bf16(const std::vector<uint16_t> &in) {
    std::vector<float> out(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        uint32_t u = (uint32_t)in[i] << 16;
        std::memcpy(&out[i], &u, 4);
    }
    return out;
}

}  // namespace

class LtxVideoGenBackend : public VideoGen {
public:
    LtxVideoGenBackend(const std::string &tokenizer_path, const std::string &txt_faf, const std::string &conn_faf,
                       const std::string &dit_faf, const std::string &vae_faf, const std::string &vae_norm_faf)
        : tokenizer_(std::make_unique<GemmaTokenizer>(tokenizer_path)),
          txt_(std::make_unique<Ltx2Txt>(txt_faf, kernels::Act::BF16)),
          conn_(std::make_unique<Ltx2Conn>(conn_faf, kernels::Act::BF16)),
          gen_(std::make_unique<Ltx2Gen>(dit_faf, kernels::Act::BF16)),
          vae_(std::make_unique<Ltx2Vae>(vae_faf, kernels::Act::BF16)) {
        std::fprintf(stderr, "ltx video backend: te+conn+dit+vae weights loaded\n");
        STRIX_HIP_CHECK(hipStreamCreate(&stream_), "ltx video backend: hipStreamCreate");
        Ltx2Profiler::get().enable(stream_);
        // VAE denorm sidecar: latents_mean[128] then latents_std[128], fp32 (scaling_factor 1.0).
        STRIX_CHECK(file_exists(vae_norm_faf), "ltx video backend: VAE denorm stats missing: ", vae_norm_faf,
                    " (run tools/dump_ltx2_vae_norm.py)");
        const std::vector<float> stats = read_f32_file(vae_norm_faf);
        STRIX_CHECK(stats.size() >= 2 * (size_t)kLatentCh, "ltx video backend: bad denorm stats size ", stats.size());
        latents_mean_.assign(stats.begin(), stats.begin() + kLatentCh);
        latents_std_.assign(stats.begin() + kLatentCh, stats.begin() + 2 * (size_t)kLatentCh);

        // Audio decode (optional): the audio conv-VAE + vocoder live next to the video VAE. When all
        // three are present the backend also emits a 48 kHz wav (generate_wav); otherwise it degrades
        // to video-only. Stats sidecar: audio latents_mean[128] then latents_std[128], fp32.
        const std::string vdir = std::filesystem::path(vae_faf).parent_path().string();
        const std::string avae_faf = vdir + "/ltx2_avae.faf";
        const std::string voc_faf = vdir + "/ltx2_voc.faf";
        const std::string avae_norm = vdir + "/ltx2_avae_norm.bin";
        if (file_exists(avae_faf) && file_exists(voc_faf) && file_exists(avae_norm)) {
            avae_ = std::make_unique<Ltx2Avae>(avae_faf, kernels::Act::BF16);
            voc_ = std::make_unique<Ltx2Voc>(voc_faf, kernels::Act::BF16);
            const std::vector<float> anorm = read_f32_file(avae_norm);
            STRIX_CHECK(anorm.size() >= 2 * (size_t)kLatentCh, "ltx video backend: bad audio denorm stats size ",
                        anorm.size());
            audio_mean_.assign(anorm.begin(), anorm.begin() + kLatentCh);
            audio_std_.assign(anorm.begin() + kLatentCh, anorm.begin() + 2 * (size_t)kLatentCh);
            audio_ready_ = true;
        }
    }

    ~LtxVideoGenBackend() override {
        if (stream_) (void)hipStreamDestroy(stream_);
    }

    std::string describe() const override {
        return audio_ready_
                   ? "LTX-2.5 txt2vid (Gemma4 TE + connectors + flow-match DiT + conv-VAE + audio VAE/vocoder, "
                     "GIF + WAV output)"
                   : "LTX-2.5 txt2vid (Gemma4 TE + connectors + flow-match DiT + conv-VAE, GIF output)";
    }

    void validate(const VideoGenRequest &req) const override {
        // LTX-2.5's conv-VAE has a 32x spatial scale; width/height must be whole multiples of it.
        STRIX_CHECK(req.width % kSpatialScale == 0, "video: width ", req.width, " must be a multiple of ",
                    kSpatialScale);
        STRIX_CHECK(req.height % kSpatialScale == 0, "video: height ", req.height, " must be a multiple of ",
                    kSpatialScale);
    }

    std::vector<uint8_t> generate_gif(const VideoGenRequest &req) const override {
        std::lock_guard<std::mutex> lk(mu_);
        STRIX_CHECK(!req.prompt.empty(), "video: 'prompt' is required");
        STRIX_CHECK(req.steps >= 1, "video: 'steps' must be >= 1, got ", req.steps);
        STRIX_CHECK(req.fps >= 1 && req.fps <= 60, "video: 'fps' must be in [1,60], got ", req.fps);
        STRIX_CHECK(req.width % kSpatialScale == 0, "video: width ", req.width, " must be a multiple of ", kSpatialScale);
        STRIX_CHECK(req.height % kSpatialScale == 0, "video: height ", req.height, " must be a multiple of ", kSpatialScale);

        // Latent dims from the desired output. F = latent frames (T_out = (F-1)*8+1); the packed
        // video latents are [Tv, 128] with Tv = F*Hp*Wp (row = (f*Hp + h)*Wp + w). Audio latent
        // frames Ta = round(duration_s * 25).
        const int64_t Hp = req.height / kSpatialScale, Wp = req.width / kSpatialScale;
        STRIX_CHECK(Hp >= 1 && Wp >= 1, "video: output too small for the VAE spatial scale");
        const int64_t F = ((std::max(1, req.num_frames) - 1) + kTemporalScale / 2) / kTemporalScale + 1;
        const int64_t T_out = (F - 1) * kTemporalScale + 1;
        const int64_t Tv = F * Hp * Wp;
        const double duration_s = (double)T_out / (double)req.fps;
        const int64_t Ta = (int64_t)std::llround(duration_s * kAudioLatentsPerSecond);
        STRIX_CHECK(Ta >= 1, "video: audio latent frame count collapsed to ", Ta);

        if (std::getenv("LTX_VIDEO_DEBUG")) {
            std::fprintf(stderr, "DEBUG ltx dims: F=%lld Hp=%lld Wp=%lld Tv=%lld Ta=%lld T_out=%lld dur=%.3f\n",
                         (long long)F, (long long)Hp, (long long)Wp, (long long)Tv, (long long)Ta, (long long)T_out,
                         duration_s);
        }

        // ---- text conditioning: connector tokens [Nt, 4096] / [Nt, 2048] + mask [Nt].
        std::vector<float> vt, at, text_mask;
        int64_t Nt = 0;
        const char *test_tokens = std::getenv("STRIX_LTX2_TEST_TOKENS");
        if (test_tokens && *test_tokens) {
            // Pipeline-test path: load pre-computed connector output, bypassing the (unwired) TE.
            const std::string dir(test_tokens);
            vt = read_f32_file(dir + "/video_tokens.bin");
            at = read_f32_file(dir + "/audio_tokens.bin");
            Nt = (int64_t)vt.size() / conn_->dims().vdim;
            STRIX_CHECK(Nt >= 1 && (size_t)Nt * conn_->dims().vdim == vt.size(), "video: bad video_tokens size");
            STRIX_CHECK((size_t)Nt * conn_->dims().adim == at.size(), "video: bad audio_tokens size");
            const std::string mp = dir + "/text_mask.bin";
            if (file_exists(mp)) text_mask = read_f32_file(mp);
        } else {
            const TextEmbeds te = text_encode(req.prompt);  // throws: TE not wired yet
            Nt = te.seq;
            run_connector(te.pe, te.pm, Nt, vt, at, text_mask);
        }
        STRIX_CHECK(Nt >= 1, "video: empty text conditioning");

        // ---- upload tokens (+ mask) to the device once.
        const std::vector<uint16_t> dev_vt = to_bf16(vt), dev_at = to_bf16(at);
        hipStream_t stream = stream_;
        void *d_vt = nullptr, *d_at = nullptr, *d_mask = nullptr;
        STRIX_HIP_CHECK(hipMalloc(&d_vt, dev_vt.size() * 2), "alloc vt");
        STRIX_HIP_CHECK(hipMalloc(&d_at, dev_at.size() * 2), "alloc at");
        STRIX_HIP_CHECK(hipMemcpy(d_vt, dev_vt.data(), dev_vt.size() * 2, hipMemcpyHostToDevice), "up vt");
        STRIX_HIP_CHECK(hipMemcpy(d_at, dev_at.data(), dev_at.size() * 2, hipMemcpyHostToDevice), "up at");
        const bool mask_all_valid =
            text_mask.empty() ||
            std::all_of(text_mask.begin(), text_mask.end(), [](float x) { return x != 0.0f; });
        if (!text_mask.empty() && !mask_all_valid) {
            STRIX_HIP_CHECK(hipMalloc(&d_mask, text_mask.size() * 4), "alloc mask");
            STRIX_HIP_CHECK(hipMemcpy(d_mask, text_mask.data(), text_mask.size() * 4, hipMemcpyHostToDevice), "up mask");
        }

        // ---- seeded N(0,1) packed noise (the flow-match scheduler starts at sigma 1 = pure noise).
        std::vector<float> xv((size_t)Tv * kLatentCh), xa((size_t)Ta * kLatentCh);
        {
            std::mt19937_64 rng(req.seed);
            std::normal_distribution<float> dist(0.0f, 1.0f);
            for (float &v : xv) v = dist(rng);
            for (float &v : xa) v = dist(rng);
        }

        // ---- I2V (image-to-video): when a reference image is supplied, VAE-encode it in-engine and
        // pin latent frame 0 to it, denoising the remaining frames around the fixed first frame. The
        // latent is the normalized [Hp*Wp, 128] packed image encode (row = h*Wp + w), matching xv's
        // frame-0 row layout. The request image takes precedence; a pre-computed frame-0 latent can
        // still be fed via STRIX_LTX2_I2V_FRAME0 (the offline test path).
        std::vector<float> f0;
        const int64_t i2v_f0_rows = Hp * Wp;  // xv rows [0, i2v_f0_rows) are latent frame 0
        if (!req.image_f32.empty()) {
            STRIX_CHECK((int64_t)req.image_f32.size() == (int64_t)req.height * (int64_t)req.width * 3,
                        "I2V: image_f32 has ", req.image_f32.size(), " floats, expected ",
                        (int64_t)req.height * (int64_t)req.width * 3, " (H*W*3 for ", req.width, "x", req.height,
                        ")");
            f0 = vae_->encode(req.image_f32.data(), req.height, req.width, latents_mean_.data(),
                              latents_std_.data(), stream_);
        } else {
            const char *i2v_f0_path = std::getenv("STRIX_LTX2_I2V_FRAME0");
            if (i2v_f0_path && *i2v_f0_path) f0 = read_f32_file(i2v_f0_path);
        }
        const bool i2v = !f0.empty();
        if (i2v) {
            STRIX_CHECK((int64_t)f0.size() == i2v_f0_rows * kLatentCh,
                        "I2V: frame-0 latent has ", f0.size(), " floats, expected ",
                        i2v_f0_rows * kLatentCh, " (Hp*Wp*128 for ", req.width, "x", req.height, ")");
            for (int64_t r = 0; r < i2v_f0_rows; ++r)
                for (int64_t c = 0; c < kLatentCh; ++c)
                    xv[(size_t)(r * kLatentCh + c)] = f0[(size_t)(r * kLatentCh + c)];
        }

        // ---- flow-match Euler sigma schedule: sigmas = linspace(1, 0, steps+1) (shift 1.0 = no
        // shift); the DiT timestep input is sigma * 1000. Mirrors tools/ltx2_denoise.
        const int S = req.steps;
        std::vector<double> sig((size_t)S + 1, 0.0);
        for (int i = 0; i <= S; ++i) sig[(size_t)i] = 1.0 - (double)i / (double)S;

        void *d_v = nullptr, *d_a = nullptr, *d_ov = nullptr, *d_oa = nullptr, *d_tv = nullptr, *d_ta = nullptr;
        STRIX_HIP_CHECK(hipMalloc(&d_v, (size_t)Tv * kLatentCh * 2), "alloc v");
        STRIX_HIP_CHECK(hipMalloc(&d_a, (size_t)Ta * kLatentCh * 2), "alloc a");
        STRIX_HIP_CHECK(hipMalloc(&d_ov, (size_t)Tv * kLatentCh * 2), "alloc ov");
        STRIX_HIP_CHECK(hipMalloc(&d_oa, (size_t)Ta * kLatentCh * 2), "alloc oa");
        STRIX_HIP_CHECK(hipMalloc(&d_tv, (size_t)Tv * 4), "alloc tv");
        STRIX_HIP_CHECK(hipMalloc(&d_ta, (size_t)Ta * 4), "alloc ta");

        std::vector<uint16_t> host_v((size_t)Tv * kLatentCh), host_a((size_t)Ta * kLatentCh);
        std::vector<uint16_t> ov_h((size_t)Tv * kLatentCh), oa_h((size_t)Ta * kLatentCh);
        std::vector<float> vid_t((size_t)Tv), aud_t((size_t)Ta);

        for (int i = 0; i < S; ++i) {
            const double t = sig[(size_t)i] * 1000.0;  // timestep = sigma * t_mult
            // I2V: latent frame 0 is the fixed image, so its tokens get timestep 0 (clean) while the
            // rest see the current sigma. T2V gives every video token the same sigma.
            if (i2v) {
                for (int64_t k = 0; k < Tv; ++k) vid_t[(size_t)k] = (k < i2v_f0_rows) ? 0.0f : (float)t;
            } else {
                std::fill(vid_t.begin(), vid_t.end(), (float)t);
            }
            std::fill(aud_t.begin(), aud_t.end(), (float)t);
            host_v = to_bf16(xv);
            host_a = to_bf16(xa);
            STRIX_HIP_CHECK(hipMemcpy(d_v, host_v.data(), host_v.size() * 2, hipMemcpyHostToDevice), "up v");
            STRIX_HIP_CHECK(hipMemcpy(d_a, host_a.data(), host_a.size() * 2, hipMemcpyHostToDevice), "up a");
            STRIX_HIP_CHECK(hipMemcpy(d_tv, vid_t.data(), vid_t.size() * 4, hipMemcpyHostToDevice), "up tv");
            STRIX_HIP_CHECK(hipMemcpy(d_ta, aud_t.data(), aud_t.size() * 4, hipMemcpyHostToDevice), "up ta");

            Ltx2FwdInput in;
            in.vid = d_v;
            in.aud = d_a;
            in.vt = d_vt;
            in.at = d_at;
            in.vid_t = (const float *)d_tv;
            in.aud_t = (const float *)d_ta;
            in.frames = F;
            in.height = Hp;
            in.width = Wp;
            in.audio_frames = Ta;
            in.text_rows = Nt;
            in.fps = (double)req.fps;
            in.pre_projected = false;
            in.text_mask = (const float *)d_mask;
            in.out_vid = d_ov;
            in.out_aud = d_oa;
            in.stream = stream;
            std::fprintf(stderr, "ltx video: denoise step %d/%d start\n", i + 1, S);
            Ltx2Profiler::get().tick_total("dit_forward", [&] { gen_->forward(in); });
            STRIX_HIP_CHECK(hipStreamSynchronize(stream), "ltx video: denoise sync step ", i);
            std::fprintf(stderr, "ltx video: denoise step %d/%d done\n", i + 1, S);

            STRIX_HIP_CHECK(hipMemcpy(ov_h.data(), d_ov, ov_h.size() * 2, hipMemcpyDeviceToHost), "down ov");
            STRIX_HIP_CHECK(hipMemcpy(oa_h.data(), d_oa, oa_h.size() * 2, hipMemcpyDeviceToHost), "down oa");
            const std::vector<float> vv = from_bf16(ov_h), va = from_bf16(oa_h);
            if (std::getenv("STRIX_LTX2_VVSTAT")) {
                const size_t f0e = (i2v ? (size_t) (i2v_f0_rows * kLatentCh) : 0);
                const size_t n = vv.size() - f0e;  // denoised region: frames 1+ for I2V, all tokens for T2V
                double s = 0, s2 = 0, mn = 1e30, mx = -1e30;
                for (size_t j = f0e; j < vv.size(); ++j) {
                    const double v = vv[j];
                    s += v; s2 += v * v; if (v < mn) mn = v; if (v > mx) mx = v;
                }
                const double m = s / (double) n, sd = std::sqrt(s2 / (double) n - m * m);
                std::fprintf(stderr, "DBG step %d sigma=%.3f vv[denoised n=%zu]: mean=%.5f std=%.5f min=%.4f max=%.4f\n",
                             i, sig[(size_t) i], n, m, sd, mn, mx);
            }
            const double dt = sig[(size_t)i + 1] - sig[(size_t)i];
            // I2V: skip the Euler update on latent frame 0 so the pinned image frame is never moved.
            const size_t xv_skip = (i2v ? (size_t)(i2v_f0_rows * kLatentCh) : 0);
            for (size_t k = xv_skip; k < xv.size(); ++k) xv[k] += (float)(dt * vv[k]);
            for (size_t k = 0; k < xa.size(); ++k) xa[k] += (float)(dt * va[k]);
            if (std::getenv("STRIX_LTX2_VVSTAT")) {
                const size_t f0e = xv_skip;
                double s = 0, s2 = 0;
                for (size_t j = f0e; j < xv.size(); ++j) { const double v = xv[j]; s += v; s2 += v * v; }
                const double n = (double) (xv.size() - f0e), m = s / n, sd = std::sqrt(s2 / n - m * m);
                std::fprintf(stderr, "DBG step %d xv[after]: mean=%.5f std=%.5f\n", i, m, sd);
            }
        }

        // Optional offline dump of the denoised audio latents (fp32 [Ta*128]) for diffusers cross-checks.
        if (const char *dump_a = std::getenv("STRIX_LTX2_DUMP_AUDIO")) {
            if (std::FILE *f = std::fopen(dump_a, "wb")) {
                std::fwrite(xa.data(), sizeof(float), xa.size(), f);
                std::fclose(f);
                std::fprintf(stderr, "ltx video: dumped %zu audio latents -> %s\n", xa.size(), dump_a);
            }
        }

        // ---- audio decode (best-effort): the joint DiT denoised xa; the audio conv-VAE + vocoder
        // turn it into a 48 kHz wav, stored for generate_wav. A failure here must not lose the video.
        try {
            cached_wav_ = decode_audio_wav(xa, Ta);
        } catch (const std::exception &e) {
            std::fprintf(stderr, "ltx video: audio decode failed (gif unaffected): %s\n", e.what());
            cached_wav_.clear();
        }

        // ---- denormalize the video latents (DiT normalized space -> VAE raw space), per channel.
        Ltx2Profiler::get().tick("denorm", [&] {
            for (size_t r = 0; r < (size_t)Tv; ++r) {
                for (int64_t c = 0; c < kLatentCh; ++c) {
                    const size_t idx = r * (size_t)kLatentCh + (size_t)c;
                    xv[idx] = xv[idx] * latents_std_[(size_t)c] + latents_mean_[(size_t)c];
                }
            }
        });

        // ---- VAE decode: packed [Tv,128] (F-major) is already channels-last [F,Hp,Wp,128].
        const int64_t Ho = Hp * kSpatialScale, Wo = Wp * kSpatialScale;
        const std::vector<uint16_t> dev_x = to_bf16(xv);
        void *d_lat = nullptr, *d_vid = nullptr;
        STRIX_HIP_CHECK(hipMalloc(&d_lat, dev_x.size() * 2), "alloc lat");
        STRIX_HIP_CHECK(hipMalloc(&d_vid, (size_t)T_out * Ho * Wo * 3 * 2), "alloc video");
        STRIX_HIP_CHECK(hipMemcpy(d_lat, dev_x.data(), dev_x.size() * 2, hipMemcpyHostToDevice), "up lat");
        Ltx2Profiler::get().tick_total("vae_decode", [&] { vae_->decode(d_lat, F, Hp, Wp, d_vid, stream); });
        STRIX_HIP_CHECK(hipStreamSynchronize(stream), "ltx video: vae decode sync");

        std::vector<uint16_t> vid_h((size_t)T_out * Ho * Wo * 3);
        STRIX_HIP_CHECK(hipMemcpy(vid_h.data(), d_vid, vid_h.size() * 2, hipMemcpyDeviceToHost), "down video");

        // ---- bf16 [-1,1] channels-last [T*Ho*Wo, 3] -> per-frame RGB GifFrames -> GIF.
        std::vector<GifFrame> gif_frames((size_t)T_out);
        const size_t px = (size_t)Ho * (size_t)Wo;
        for (int64_t t = 0; t < T_out; ++t) {
            gif_frames[(size_t)t].width = (int)Wo;
            gif_frames[(size_t)t].height = (int)Ho;
            gif_frames[(size_t)t].rgb.resize(px * 3);
            const uint16_t *src = vid_h.data() + (size_t)t * px * 3;
            for (size_t i = 0; i < px * 3; ++i) gif_frames[(size_t)t].rgb[i] = frame_to_u8(src[i]);
        }

        // Optional offline dump of the decoded RGB frames (raw rgb24, T_out*Ho*Wo*3 bytes) for local
        // muxing into a high-quality video (the GIF path is 256-color).
        if (const char *dump_rgb = std::getenv("STRIX_LTX2_DUMP_RGB")) {
            if (std::FILE *f = std::fopen(dump_rgb, "wb")) {
                for (const auto &fr : gif_frames) std::fwrite(fr.rgb.data(), 1, fr.rgb.size(), f);
                std::fclose(f);
                std::fprintf(stderr, "ltx video: dumped %zu rgb24 frames %dx%d -> %s\n", gif_frames.size(), (int)Wo,
                             (int)Ho, dump_rgb);
            }
        }

        hip_free_quiet(d_v);
        hip_free_quiet(d_a);
        hip_free_quiet(d_ov);
        hip_free_quiet(d_oa);
        hip_free_quiet(d_tv);
        hip_free_quiet(d_ta);
        hip_free_quiet(d_vt);
        hip_free_quiet(d_at);
        hip_free_quiet(d_lat);
        hip_free_quiet(d_mask);

        const int delay_cs = std::clamp(100 / req.fps, 1, 65535);
        std::vector<uint8_t> gif;
        // d_vid stays alive here: the GPU quantizer reads the bf16 frames straight off the device.
        Ltx2Profiler::get().tick_total("gif_encode", [&] {
            // Median-cut palette on the CPU (bounded sample), per-pixel nearest-color quantization on
            // the GPU (the CPU search is ~95% of the encode), then LZW + assemble on the CPU.
            const strix::GifPalette palette = strix::gif_build_palette(gif_frames);
            const size_t n_pixels = (size_t)T_out * px;
            std::vector<uint8_t> pal_h(palette.size() * 3);
            for (size_t i = 0; i < palette.size(); ++i) {
                pal_h[i * 3 + 0] = palette[i].r;
                pal_h[i * 3 + 1] = palette[i].g;
                pal_h[i * 3 + 2] = palette[i].b;
            }
            void *d_pal = nullptr, *d_idx = nullptr;
            STRIX_HIP_CHECK(hipMalloc(&d_pal, pal_h.size()), "alloc gif palette");
            STRIX_HIP_CHECK(hipMalloc(&d_idx, n_pixels), "alloc gif indices");
            STRIX_HIP_CHECK(hipMemcpy(d_pal, pal_h.data(), pal_h.size(), hipMemcpyHostToDevice), "up gif palette");
            kernels::gif_quantize_bf16(d_vid, d_pal, d_idx, (int64_t)n_pixels, stream);
            std::vector<uint8_t> idx_h(n_pixels);
            STRIX_HIP_CHECK(hipMemcpy(idx_h.data(), d_idx, n_pixels, hipMemcpyDeviceToHost), "down gif indices");
            hip_free_quiet(d_pal);
            hip_free_quiet(d_idx);
            strix::GifIndexed indexed((size_t)T_out);
            for (int64_t t = 0; t < T_out; ++t)
                indexed[(size_t)t].assign(idx_h.begin() + (size_t)t * px, idx_h.begin() + (size_t)t * px + px);
            gif = strix::gif_assemble(gif_frames, palette, indexed, delay_cs);
        });
        hip_free_quiet(d_vid);
#ifdef STRIX_HAVE_MP4
        // Best-effort MP4: mux the decoded frames + the waveform in-process (h264+AAC, no ffmpeg
        // binary). A failure here must not lose the gif/wav. Skipped when the audio stack is absent
        // (no PCM to mux), so the route 404s rather than serving a video-only file.
        cached_mp4_.clear();
        if (!cached_pcm_.empty()) {
            try {
                strix::Mp4Input mp4_in;
                mp4_in.width = (int)Wo;
                mp4_in.height = (int)Ho;
                mp4_in.fps = (double)req.fps;
                mp4_in.n_frames = (int)T_out;
                mp4_in.rgb.resize((size_t)T_out * px * 3);
                for (int64_t t = 0; t < T_out; ++t)
                    std::memcpy(mp4_in.rgb.data() + (size_t)t * px * 3, gif_frames[(size_t)t].rgb.data(), px * 3);
                mp4_in.pcm = cached_pcm_;
                mp4_in.sample_rate = 48000;
                mp4_in.channels = 2;
                cached_mp4_ = strix::encode_mp4(mp4_in);
            } catch (const std::exception &e) {
                std::fprintf(stderr, "ltx video: mp4 encode failed (gif/wav unaffected): %s\n", e.what());
                cached_mp4_.clear();
            }
        }
#endif
        Ltx2Profiler::get().report("ltx video backend (generate_gif)");
        return gif;
    }

    std::vector<uint8_t> generate_wav(const VideoGenRequest &req) const override {
        std::lock_guard<std::mutex> lk(mu_);
        (void)req;
        return cached_wav_;  // filled by the preceding generate_gif call (same job, same DiT run)
    }

#ifdef STRIX_HAVE_MP4
    std::vector<uint8_t> generate_mp4(const VideoGenRequest &req) const override {
        std::lock_guard<std::mutex> lk(mu_);
        (void)req;
        return cached_mp4_;  // filled by the preceding generate_gif call (same job, same DiT run)
    }
#endif

private:
    // The packed TE hidden states the connectors consume. PLUG-IN POINT: the 12B Gemma4Unified text
    // encoder has no engine runtime yet, so this throws; wire it here (or via a sidecar) to finish
    // the end-to-end path.
    struct TextEmbeds {
        std::vector<float> pe;  // [seq, 188160] packed per-layer TE hidden states
        std::vector<float> pm;  // [seq] prompt mask (1 = valid)
        int64_t seq = 0;
    };
    TextEmbeds text_encode(const std::string &prompt) const {
        std::vector<int32_t> ids = tokenizer_->encode(prompt);
        STRIX_CHECK(!ids.empty(), "video: prompt tokenized to zero tokens");
        // The connector's sequence must be a multiple of its 128 learnable registers, and the
        // reference pipeline conditions on max_sequence_length=256 tokens (tools/gold_ltx2_txt.py).
        // Run the TE on the real tokens only -- causal, mask-attended attention makes the valid
        // hidden states padding-independent (pinned by parity_ltx2_txt) -- then right-pad the
        // packed states to 256 with a 1/0 prompt mask; the connector stable-sorts the valid tokens
        // to the front and fills the tail with its registers, so right- vs left-padding is equivalent.
        const int64_t max_seq = 256;
        if ((int64_t)ids.size() > max_seq) ids.resize((size_t)max_seq);
        const int64_t n = (int64_t)ids.size();
        void *d_ids = nullptr;
        STRIX_HIP_CHECK(hipMalloc(&d_ids, (size_t)n * 4), "ltx video: alloc TE ids");
        STRIX_HIP_CHECK(hipMemcpy(d_ids, ids.data(), (size_t)n * 4, hipMemcpyHostToDevice), "ltx video: up TE ids");
        Ltx2TxtScratchBuffers bufs;
        bufs.ensure(*txt_, n);
        const Ltx2TxtScratch s = bufs.scratch();
        txt_->forward((const int32_t *)d_ids, n, s, stream_);
        STRIX_HIP_CHECK(hipStreamSynchronize(stream_), "ltx video: TE forward sync");
        std::vector<float> pe_raw;
        txt_->pack(s, n, pe_raw, stream_);
        (void)hipFree(d_ids);
        const int64_t packed = conn_->dims().packed;
        STRIX_CHECK((int64_t)pe_raw.size() == n * packed, "ltx video: TE pe size ", pe_raw.size(), " != ", n, "*",
                    packed);
        TextEmbeds out;
        out.seq = max_seq;
        out.pe.assign((size_t)max_seq * (size_t)packed, 0.0f);
        std::memcpy(out.pe.data(), pe_raw.data(), (size_t)n * (size_t)packed * sizeof(float));
        out.pm.assign((size_t)max_seq, 0.0f);
        for (int64_t t = 0; t < n; ++t) out.pm[(size_t)t] = 1.0f;
        return out;
    }

    // Run the text connectors: packed TE hidden states [seq, 188160] -> video [seq,4096] / audio
    // [seq,2048] tokens + the (all-ones, register-path) mask. Reached once text_encode is wired.
    void run_connector(const std::vector<float> &pe, const std::vector<float> &pm, int64_t seq,
                       std::vector<float> &vt, std::vector<float> &at, std::vector<float> &text_mask) const {
        const Ltx2ConnDims &cd = conn_->dims();
        STRIX_CHECK((int64_t)pe.size() == seq * cd.packed, "ltx video: TE embeds size ", pe.size(), " != seq*",
                    cd.packed);
        const std::vector<uint16_t> dev_pe = to_bf16(pe);
        void *d_pe = nullptr, *d_vt = nullptr, *d_at = nullptr, *d_am = nullptr;
        STRIX_HIP_CHECK(hipMalloc(&d_pe, dev_pe.size() * 2), "alloc pe");
        STRIX_HIP_CHECK(hipMalloc(&d_vt, (size_t)seq * cd.vdim * 2), "alloc conn vt");
        STRIX_HIP_CHECK(hipMalloc(&d_at, (size_t)seq * cd.adim * 2), "alloc conn at");
        STRIX_HIP_CHECK(hipMalloc(&d_am, (size_t)seq * 4), "alloc conn am");
        STRIX_HIP_CHECK(hipMemcpy(d_pe, dev_pe.data(), dev_pe.size() * 2, hipMemcpyHostToDevice), "up pe");

        Ltx2ConnInput ci;
        ci.pe = d_pe;
        ci.mask = pm.empty() ? nullptr : pm.data();
        ci.seq = seq;
        ci.vt_out = d_vt;
        ci.at_out = d_at;
        ci.amask_out = (float *)d_am;
        ci.stream = stream_;
        conn_->forward(ci);
        STRIX_HIP_CHECK(hipStreamSynchronize(stream_), "ltx video: connector sync");

        std::vector<uint16_t> vt_h((size_t)seq * cd.vdim), at_h((size_t)seq * cd.adim);
        std::vector<float> am_h((size_t)seq);  // d_am is fp32 (4 B/elem) -- must NOT be uint16_t or the
                                               // size()*4 download overflows the buffer (heap corruption).
        STRIX_HIP_CHECK(hipMemcpy(vt_h.data(), d_vt, vt_h.size() * 2, hipMemcpyDeviceToHost), "down conn vt");
        STRIX_HIP_CHECK(hipMemcpy(at_h.data(), d_at, at_h.size() * 2, hipMemcpyDeviceToHost), "down conn at");
        STRIX_HIP_CHECK(hipMemcpy(am_h.data(), d_am, am_h.size() * 4, hipMemcpyDeviceToHost), "down conn am");
        vt = from_bf16(vt_h);
        at = from_bf16(at_h);
        text_mask.assign(am_h.begin(), am_h.end());
        hip_free_quiet(d_pe);
        hip_free_quiet(d_vt);
        hip_free_quiet(d_at);
        hip_free_quiet(d_am);
    }

    // Decode the denoised audio latents [Ta*128] (normalized DiT space) to a 48 kHz stereo WAV:
    // denorm -> unpack+transpose to channels-last [Ta,16,8] -> audio conv-VAE -> mel [Tm,64,2] ->
    // vocoder -> wav [3*Tm*160, 2] -> 16-bit PCM RIFF/WAV. Tm = 4*Ta - 3 (the causal crop).
    std::vector<uint8_t> decode_audio_wav(const std::vector<float> &xa, int64_t Ta) const {
        if (!audio_ready_) return {};
        const int64_t Tm = 4 * Ta - 3;
        const int64_t wav_n = 3 * Tm * 160;  // samples per channel
        // Denorm + unpack + transpose: packed [Ta,128] (channel c*16+m) -> channels-last [Ta,16,8].
        std::vector<uint16_t> lat_cl((size_t)Ta * kLatentCh);
        for (int64_t t = 0; t < Ta; ++t) {
            for (int64_t c = 0; c < 8; ++c) {
                for (int64_t m = 0; m < 16; ++m) {
                    const size_t pc = (size_t)(c * 16 + m);  // packed channel index
                    const float v = xa[(size_t)(t * kLatentCh) + pc] * audio_std_[pc] + audio_mean_[pc];
                    lat_cl[(size_t)(t * kLatentCh) + (size_t)(m * 8 + c)] = f32_to_bf16(v);
                }
            }
        }
        void *d_lat = nullptr, *d_mel = nullptr, *d_wav = nullptr;
        STRIX_HIP_CHECK(hipMalloc(&d_lat, lat_cl.size() * 2), "alloc audio lat");
        STRIX_HIP_CHECK(hipMalloc(&d_mel, (size_t)Tm * 64 * 2 * 2), "alloc mel");
        STRIX_HIP_CHECK(hipMalloc(&d_wav, (size_t)wav_n * 2 * 2), "alloc wav");
        STRIX_HIP_CHECK(hipMemcpy(d_lat, lat_cl.data(), lat_cl.size() * 2, hipMemcpyHostToDevice), "up audio lat");
        Ltx2Profiler::get().tick_total("avae_decode", [&] { avae_->decode(d_lat, Ta, 16, d_mel, stream_); });
        STRIX_HIP_CHECK(hipStreamSynchronize(stream_), "ltx video: avae decode sync");
        if (const char *dump_m = std::getenv("STRIX_LTX2_DUMP_MEL")) {
            std::vector<uint16_t> mel_h((size_t)Tm * 64 * 2);
            STRIX_HIP_CHECK(hipMemcpy(mel_h.data(), d_mel, mel_h.size() * 2, hipMemcpyDeviceToHost), "down mel");
            if (std::FILE *f = std::fopen(dump_m, "wb")) {
                std::fwrite(mel_h.data(), 2, mel_h.size(), f);
                std::fclose(f);
                std::fprintf(stderr, "ltx video: dumped mel [Tm=%lld,64,2] -> %s\n", (long long)Tm, dump_m);
            }
        }
        Ltx2Profiler::get().tick_total("voc_forward", [&] { voc_->forward(d_mel, Tm, d_wav, stream_); });
        STRIX_HIP_CHECK(hipStreamSynchronize(stream_), "ltx video: voc forward sync");
        std::vector<uint16_t> wav_h((size_t)wav_n * 2);
        STRIX_HIP_CHECK(hipMemcpy(wav_h.data(), d_wav, wav_h.size() * 2, hipMemcpyDeviceToHost), "down wav");
        hip_free_quiet(d_lat);
        hip_free_quiet(d_mel);
        hip_free_quiet(d_wav);
        // bf16 [-1,1] channels-last [N,2] -> 16-bit PCM interleaved RIFF/WAV (48 kHz stereo).
        const size_t data_sz = (size_t)wav_n * 2 * 2;  // N samples * 2 ch * 2 bytes
        std::vector<uint8_t> wav(44 + data_sz);
        auto put32 = [&](size_t off, uint32_t v) {
            wav[off + 0] = v & 0xff; wav[off + 1] = (v >> 8) & 0xff;
            wav[off + 2] = (v >> 16) & 0xff; wav[off + 3] = (v >> 24) & 0xff;
        };
        auto put16 = [&](size_t off, uint16_t v) { wav[off] = v & 0xff; wav[off + 1] = (v >> 8) & 0xff; };
        std::memcpy(&wav[0], "RIFF", 4); put32(4, (uint32_t)(36 + data_sz)); std::memcpy(&wav[8], "WAVE", 4);
        std::memcpy(&wav[12], "fmt ", 4); put32(16, 16); put16(20, 1); put16(22, 2);
        put32(24, 48000); put32(28, 48000 * 2 * 2); put16(32, 2 * 2); put16(34, 16);
        std::memcpy(&wav[36], "data", 4); put32(40, (uint32_t)data_sz);
#ifdef STRIX_HAVE_MP4
        cached_pcm_.resize((size_t)wav_n * 2);
#endif
        for (int64_t i = 0; i < wav_n; ++i) {
            for (int ch = 0; ch < 2; ++ch) {
                const float v = std::clamp(bf16_to_f32(wav_h[(size_t)(i * 2 + ch)]), -1.0f, 1.0f);
                const int16_t s = (int16_t)std::lround(v * 32767.0f);
                const size_t off = 44 + (size_t)(i * 2 + ch) * 2;
                wav[off] = s & 0xff; wav[off + 1] = (uint8_t)((s >> 8) & 0xff);
#ifdef STRIX_HAVE_MP4
                cached_pcm_[(size_t)(i * 2 + ch)] = s;
#endif
            }
        }
        return wav;
    }

    std::unique_ptr<GemmaTokenizer> tokenizer_;
    std::unique_ptr<Ltx2Txt> txt_;
    std::unique_ptr<Ltx2Conn> conn_;
    std::unique_ptr<Ltx2Gen> gen_;
    std::unique_ptr<Ltx2Vae> vae_;
    std::unique_ptr<Ltx2Avae> avae_;  // audio conv-VAE decoder (null when the audio stack is absent)
    std::unique_ptr<Ltx2Voc> voc_;    // vocoder + BWE (null when the audio stack is absent)
    bool audio_ready_ = false;
    std::vector<float> audio_mean_, audio_std_;  // [128] audio VAE denorm stats
    mutable std::vector<uint8_t> cached_wav_;    // generate_gif fills it; generate_wav returns it
#ifdef STRIX_HAVE_MP4
    mutable std::vector<uint8_t> cached_mp4_;    // generate_gif fills it; generate_mp4 returns it
    mutable std::vector<int16_t> cached_pcm_;    // 16-bit interleaved PCM for the MP4 audio track
#endif
    hipStream_t stream_ = nullptr;
    std::vector<float> latents_mean_, latents_std_;  // [128] VAE denorm stats
    mutable std::mutex mu_;
};

std::unique_ptr<VideoGen> make_ltx_video_gen_backend(const std::string &tokenizer_path, const std::string &txt_faf,
                                                     const std::string &conn_faf, const std::string &dit_faf,
                                                     const std::string &vae_faf, const std::string &vae_norm_faf,
                                                     const GenQuotaSubmit &submit) {
    auto backend =
        std::make_unique<LtxVideoGenBackend>(tokenizer_path, txt_faf, conn_faf, dit_faf, vae_faf, vae_norm_faf);
    if (submit) backend->set_gen_submit(submit);
    return backend;
}

}  // namespace strix
