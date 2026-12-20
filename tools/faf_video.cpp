// The dedicated VIDEO role server (faf-video): loads ONLY the Wan2.2-TI2V-5B stack (sentencepiece
// tokenizer + UMT5 + DiT + VAE) and serves the /v1/videos routes. No chat engine, no LLM tokenizer,
// no image stack: the chat/image routes answer 400 (unconfigured) and none of the LLM/image HIP
// kernels link into this binary (the role splits live in CMake: strix_serve_video + strix_model_video).
//
// Config: the same key = value format as the chat server; the video-gen* keys point at the Wan
// stack (video-gen = on, video-gen-dir, video-tokenizer).
//
// Usage: faf_video --config PATH [--name value ...] | --print-config

#include "serve/http_server.hpp"
#include "serve/log.hpp"
#include "serve/server_config.hpp"
#include "serve/video_backend.hpp"

#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

using namespace strix;

namespace {

std::string models_dir() {
    const char *env = std::getenv("STRIX_MODELS_DIR");
    if (env && *env) return env;
    const char *home = std::getenv("HOME");
    STRIX_CHECK(home && *home, "faf_video: neither STRIX_MODELS_DIR nor HOME is set");
    return std::string(home) + "/models/strix-infer";
}

HttpServer *g_server = nullptr;
void on_signal(int) {
    if (g_server) g_server->stop();
}

}  // namespace

int main(int argc, char **argv) {
    try {
        ServerSettings settings(fastasfuck_server_options(models_dir()));
        settings.load(std::vector<std::string>(argv + 1, argv + argc));
        if (settings.help()) {
            std::fputs(settings.usage("faf_video").c_str(), stdout);
            return 0;
        }
        if (settings.print_config()) {
            std::fputs(settings.render().c_str(), stdout);
            return 0;
        }
        STRIX_CHECK(settings.on("video-gen"), "faf_video: video-gen = on is required (this binary is the video role)");

        ServerConfig cfg;
        cfg.host = settings.text("host");
        cfg.port = (int)settings.integer("port");
        cfg.request_read_timeout_s = (int)settings.integer("request-read-timeout-s");
        cfg.model_id = settings.text("model-id");
        cfg.defaults.temperature = settings.number("temperature");
        cfg.defaults.top_k = settings.integer("top-k");
        cfg.defaults.top_p = settings.number("top-p");

        const std::string vid_dir = settings.text("video-gen-dir");
        const std::string vid_tok = settings.text("video-tokenizer");
        const std::string vid_txt = vid_dir + "/wan_txt.faf";
        const std::string vid_dit = vid_dir + "/wan_dit.faf";
        const std::string vid_vae = vid_dir + "/wan_vae.faf";
        for (const std::string &need : {vid_tok, vid_txt, vid_dit, vid_vae})
            STRIX_CHECK(std::filesystem::is_regular_file(need), "faf_video: ", need, " is missing");

        std::unique_ptr<VideoGen> video_backend = make_wan_video_gen_backend(vid_tok, vid_txt, vid_dit, vid_vae);
        cfg.video = video_backend.get();
        slog(LogLevel::Info, "startup: video role - %s (tokenizer %s)", video_backend->describe().c_str(),
             vid_tok.c_str());

        HttpServer server(nullptr, nullptr, cfg);
        const int port = server.bind();
        g_server = &server;
        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);
        slog(LogLevel::Info, "startup: serving video on 0.0.0.0:%d (log-level %s, log-format %s)", port,
             settings.text("log-level").c_str(), settings.text("log-format").c_str());
        server.serve();
        slog(LogLevel::Info, "stopped");
        return 0;
    } catch (const std::exception &e) {
        slog(LogLevel::Error, "fatal: %s", e.what());
        return 1;
    }
}
