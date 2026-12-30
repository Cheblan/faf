#pragma once

// The video-generation capability (the "video.txt2vid" role backend), keyed into the HTTP surface as
// POST /v1/videos (create an async job) + GET /v1/videos/{id} (poll) + GET /v1/videos/{id}/content
// (fetch the finished GIF). This header is the interface only (no model runtime includes) so the HTTP
// layer (strix_serve) can hold a pointer to it without depending on the video model runtime
// (strix_model); the concrete Wan2.2-TI2V-5B implementation lives in serve/video_backend_impl.cpp
// (strix_serve_model) and is produced by make_wan_video_gen_backend().
//
// Video generation is long (seconds to minutes), unlike a synchronous image render, so it is an ASYNC
// job: POST enqueues and returns an id immediately; a background worker (serialized, one render at a
// time so the GPU is not oversubscribed) runs it; GET polls for the result. The job store below owns
// that queue + worker. ServerConfig.video is null unless video weights are configured, so a server
// without them serves no video route behavior (400 on the route, "disabled" on /health).
//
// Output is an animated GIF (serve/gif_encoder.hpp): ffmpeg is not available anywhere in this
// deployment, and the engine's serving layer must be self-contained, so videos are emitted as
// looping GIF89a rather than MP4.

#include "serve/gen_backend.hpp"  // GenQuotaSubmit

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace strix {

// One txt2vid request. width/height/num_frames are the DESIRED OUTPUT (pixels / frames); the backend
// validates them against the VAE's spatial/temporal scale and the DiT patch and derives the latent
// dims. steps is the UniPC step count; seed makes the initial noise deterministic; fps sets the GIF
// frame rate (the encoder stores a per-frame delay in centiseconds).
struct VideoGenRequest {
    std::string prompt;
    std::string negative_prompt;  // CFG negative prompt ("" = the pipeline default: UMT5("") embed)
    double guidance_scale = 1.0;  // >1 enables classifier-free guidance
    int width = 1280;
    int height = 704;
    int num_frames = 17;
    int steps = 20;
    uint64_t seed = 1234;
    int fps = 8;
    // I2V reference image, preprocessed by the serving layer to [height, width, 3] channels-last fp32
    // in [-1,1] (Lanczos-resized to the output resolution). Empty = txt2vid; non-empty = image-to-video
    // (the backend VAE-encodes it and pins latent frame 0 to it).
    std::vector<float> image_f32;
};

// A video-generation backend. Implementations must be safe to call from one worker thread at a time
// (the concrete backend also serializes with a mutex). Throws std::runtime_error on a bad request or a
// runtime failure; the job store records that as a failed job.
class VideoGen {
public:
    virtual ~VideoGen() = default;
    // Renders `req` and returns the GIF-encoded bytes (an animated GIF89a).
    virtual std::vector<uint8_t> generate_gif(const VideoGenRequest &req) const = 0;
    // Renders `req` and returns the decoded 48 kHz stereo waveform as a RIFF/WAV file. Backends with no
    // audio path (Wan) leave the default, which returns an empty vector; the LTX-2.5 backend overrides
    // it (the joint DiT denoises a coupled audio stream the conv-VAE + vocoder turn into sound).
    virtual std::vector<uint8_t> generate_wav(const VideoGenRequest &req) const { (void)req; return {}; }
    // Renders `req` and returns an h264+AAC MP4 (the decoded frames muxed with the waveform in-process
    // via the FFmpeg libraries — no ffmpeg binary). Backends without an MP4 path (or builds without
    // FFmpeg) leave the default, which returns an empty vector; the LTX-2.5 backend overrides it.
    virtual std::vector<uint8_t> generate_mp4(const VideoGenRequest &req) const { (void)req; return {}; }
    // Validates a request's backend-specific constraints (resolution, etc.) BEFORE the job is queued, so
    // the HTTP layer can reject a bad request immediately (400) instead of failing it asynchronously.
    // Throws std::runtime_error on a bad request. Default: no extra constraint (generate_gif re-checks).
    virtual void validate(const VideoGenRequest &req) const { (void)req; }
    // A short human-readable description for /health.
    virtual std::string describe() const = 0;
    // Optional arbiter interleave hook (the server sets it after the Engine is built so renders submit
    // GPU quanta to the scheduler). Empty by default: the render then runs inline on the worker thread.
    virtual void set_gen_submit(const GenQuotaSubmit &submit) { (void)submit; }
};

// The current state of one job, copied out for the route to serialize.
struct VideoJobInfo {
    std::string id;
    std::string status;  // "queued" | "processing" | "completed" | "failed"
    std::vector<uint8_t> gif;  // populated when completed
    std::vector<uint8_t> wav;  // populated when completed (LTX backend; empty for audio-less backends)
    std::vector<uint8_t> mp4;  // populated when completed (LTX backend + an FFmpeg-linked build; empty otherwise)
    std::string error;         // populated when failed
    int64_t created = 0;       // ms since epoch
    int width = 0, height = 0, num_frames = 0;
};

// The async job store: a bounded FIFO of video jobs drained by one background worker (so renders are
// serialized and the GPU is not oversubscribed). Completed/failed jobs are retained for polling up to a
// small cap, then evicted oldest-first.
class VideoJobStore {
public:
    explicit VideoJobStore(const VideoGen *gen);
    ~VideoJobStore();
    VideoJobStore(const VideoJobStore &) = delete;
    VideoJobStore &operator=(const VideoJobStore &) = delete;

    // Enqueues `req` and returns the new job id. Throws if the backend is null.
    std::string submit(const VideoGenRequest &req);
    // Copies the job's current state into `out`; returns false if the id is unknown (or evicted).
    bool get(const std::string &id, VideoJobInfo &out) const;
    size_t pending() const;  // queued + processing
    size_t retained() const;

private:
    struct Job {
        VideoGenRequest req;
        std::string status = "queued";
        std::vector<uint8_t> gif;
        std::vector<uint8_t> wav;
        std::vector<uint8_t> mp4;
        std::string error;
        int64_t created = 0;
    };
    void worker_loop();
    void evict_locked();

    const VideoGen *gen_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::string> queue_;
    std::unordered_map<std::string, Job> jobs_;
    std::thread worker_;
    bool stopping_ = false;
    uint64_t seq_ = 1;
    static constexpr size_t kMaxRetained = 32;
};

// The Wan2.2-TI2V-5B backend: loads the sentencepiece tokenizer + the UMT5 text encoder / DiT / VAE
// .faf files, tokenizes the prompt, encodes it, runs the verified UniPC+DiT+VAE loop, and GIF-encodes
// the frames. Defined in serve/video_backend_impl.cpp.
std::unique_ptr<VideoGen> make_wan_video_gen_backend(const std::string &tokenizer_path, const std::string &txt_faf,
                                                     const std::string &dit_faf, const std::string &vae_faf,
                                                     const GenQuotaSubmit &submit = {});

// The LTX-2.5 backend: loads the Gemma4 text encoder / text-connector / joint video+audio DiT /
// conv-VAE .faf files plus a VAE denorm-stats sidecar and a Gemma4 tokenizer.json, runs
// tokenize -> TE -> connectors -> flow-match Euler DiT -> denorm -> VAE decode, and GIF-encodes the
// frames. STRIX_LTX2_TEST_TOKENS optionally loads pre-computed connector tokens for pipeline testing.
// Defined in serve/video_backend_ltx.cpp.
std::unique_ptr<VideoGen> make_ltx_video_gen_backend(const std::string &tokenizer_path, const std::string &txt_faf,
                                                     const std::string &conn_faf, const std::string &dit_faf,
                                                     const std::string &vae_faf, const std::string &vae_norm_faf,
                                                     const GenQuotaSubmit &submit = {});

}  // namespace strix
