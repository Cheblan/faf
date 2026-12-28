#include "serve/video_backend.hpp"

#include "common/check.hpp"

#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>

namespace strix {

namespace {
int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}
}  // namespace

VideoJobStore::VideoJobStore(const VideoGen *gen) : gen_(gen) {
    STRIX_CHECK(gen_ != nullptr, "VideoJobStore: a null video backend cannot serve jobs");
    worker_ = std::thread([this] { worker_loop(); });
}

VideoJobStore::~VideoJobStore() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stopping_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
}

void VideoJobStore::evict_locked() {
    // Retain at most kMaxRetained finished jobs; drop the oldest completed/failed first. Active (queued /
    // processing) jobs are never evicted.
    while (jobs_.size() > kMaxRetained) {
        std::string oldest;
        int64_t oldest_ts = INT64_MAX;
        for (const auto &[id, j] : jobs_) {
            if ((j.status == "completed" || j.status == "failed") && j.created < oldest_ts) {
                oldest_ts = j.created;
                oldest = id;
            }
        }
        if (oldest.empty()) break;  // everything retained is active
        jobs_.erase(oldest);
    }
}

std::string VideoJobStore::submit(const VideoGenRequest &req) {
    STRIX_CHECK(gen_ != nullptr, "video generation is not configured on this server");
    std::lock_guard<std::mutex> lk(mu_);
    evict_locked();
    std::string id = "vid-" + std::to_string(seq_++);
    Job j;
    j.req = req;
    j.created = now_ms();
    jobs_.emplace(id, std::move(j));
    queue_.push_back(id);
    cv_.notify_one();
    return id;
}

bool VideoJobStore::get(const std::string &id, VideoJobInfo &out) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = jobs_.find(id);
    if (it == jobs_.end()) return false;
    const Job &j = it->second;
    out.id = id;
    out.status = j.status;
    out.gif = j.gif;
    out.wav = j.wav;
    out.mp4 = j.mp4;
    out.error = j.error;
    out.created = j.created;
    out.width = j.req.width;
    out.height = j.req.height;
    out.num_frames = j.req.num_frames;
    return true;
}

size_t VideoJobStore::pending() const {
    std::lock_guard<std::mutex> lk(mu_);
    return queue_.size();
}

size_t VideoJobStore::retained() const {
    std::lock_guard<std::mutex> lk(mu_);
    return jobs_.size();
}

void VideoJobStore::worker_loop() {
    while (true) {
        std::string id;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [this] { return stopping_ || !queue_.empty(); });
            if (queue_.empty()) return;  // stopping, nothing left
            id = queue_.front();
            queue_.pop_front();
            auto it = jobs_.find(id);
            if (it != jobs_.end()) it->second.status = "processing";
        }
        VideoGenRequest req;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = jobs_.find(id);
            if (it == jobs_.end()) continue;  // evicted while queued
            req = it->second.req;
        }
        try {
            // generate_gif first: the LTX backend caches the denoised latents so the generate_wav call
            // that follows reuses them instead of re-running the (expensive) DiT.
            std::vector<uint8_t> gif = gen_->generate_gif(req);
            std::vector<uint8_t> wav = gen_->generate_wav(req);
            std::vector<uint8_t> mp4 = gen_->generate_mp4(req);
            std::lock_guard<std::mutex> lk(mu_);
            auto it = jobs_.find(id);
            if (it != jobs_.end()) {
                it->second.gif = std::move(gif);
                it->second.wav = std::move(wav);
                it->second.mp4 = std::move(mp4);
                it->second.status = "completed";
            }
        } catch (const std::exception &e) {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = jobs_.find(id);
            if (it != jobs_.end()) {
                it->second.status = "failed";
                it->second.error = e.what();
            }
        }
    }
}

}  // namespace strix
