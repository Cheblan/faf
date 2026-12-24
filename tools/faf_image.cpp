// The dedicated IMAGE role server (faf-image): loads ONE verified image stack - FLUX.2-klein-9B when
// flux2_dit.faf is present in image-gen-dir, else the Qwen-Image-2.1 trio - and serves the /v1/images
// routes. No chat engine, no LLM tokenizer, no video stack: the chat/video routes answer 400
// (unconfigured) and none of the LLM/video HIP kernels link into this binary (the role splits live
// in CMake: strix_serve_image + strix_model_image).
//
// Config: the same key = value format as the chat server; the image-gen* keys point at the
// Qwen-Image stack (image-gen = on, image-gen-dir, image-tokenizer).
//
// Usage: faf_image --config PATH [--name value ...] | --print-config

#include "serve/gen_backend.hpp"
#include "serve/http_server.hpp"
#include "serve/log.hpp"
#include "serve/server_config.hpp"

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
    STRIX_CHECK(home && *home, "faf_image: neither STRIX_MODELS_DIR nor HOME is set");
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
            std::fputs(settings.usage("faf_image").c_str(), stdout);
            return 0;
        }
        if (settings.print_config()) {
            std::fputs(settings.render().c_str(), stdout);
            return 0;
        }
        STRIX_CHECK(settings.on("image-gen"), "faf_image: image-gen = on is required (this binary is the image role)");

        ServerConfig cfg;
        cfg.host = settings.text("host");
        cfg.port = (int)settings.integer("port");
        cfg.request_read_timeout_s = (int)settings.integer("request-read-timeout-s");
        cfg.model_id = settings.text("model-id");
        cfg.defaults.temperature = settings.number("temperature");
        cfg.defaults.top_k = settings.integer("top-k");
        cfg.defaults.top_p = settings.number("top-p");

        const std::string gen_dir = settings.text("image-gen-dir");
        const std::string gen_tok = settings.text("image-tokenizer");
        // Auto-detect the stack from the directory: FLUX.2-klein when flux2_dit.faf is present,
        // otherwise the Qwen-Image-2.1 trio.
        std::unique_ptr<ImageGen> gen_backend;
        const std::string flux2_dit = gen_dir + "/flux2_dit.faf";
        if (std::filesystem::is_regular_file(flux2_dit)) {
            const std::string flux2_txt = gen_dir + "/flux2_txt.faf";
            const std::string flux2_vae = gen_dir + "/flux2_vae.faf";
            for (const std::string &need : {gen_tok, flux2_txt, flux2_dit, flux2_vae})
                STRIX_CHECK(std::filesystem::is_regular_file(need), "faf_image: ", need, " is missing");
            gen_backend = make_flux2_gen_backend(gen_tok, flux2_txt, flux2_dit, flux2_vae);
        } else {
            const std::string gen_txt = gen_dir + "/qwen_image_txt.faf";
            const std::string gen_dit = gen_dir + "/qwen_image_dit.faf";
            const std::string gen_vae = gen_dir + "/qwen_image_vae.faf";
            for (const std::string &need : {gen_tok, gen_txt, gen_dit, gen_vae})
                STRIX_CHECK(std::filesystem::is_regular_file(need), "faf_image: ", need, " is missing");
            gen_backend = make_qwen_image_gen_backend(gen_tok, gen_txt, gen_dit, gen_vae);
        }
        cfg.gen = gen_backend.get();
        slog(LogLevel::Info, "startup: image role - %s (tokenizer %s)", gen_backend->describe().c_str(),
             gen_tok.c_str());

        HttpServer server(nullptr, nullptr, cfg);
        const int port = server.bind();
        g_server = &server;
        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);
        slog(LogLevel::Info, "startup: serving image on 0.0.0.0:%d (log-level %s, log-format %s)", port,
             settings.text("log-level").c_str(), settings.text("log-format").c_str());
        server.serve();
        slog(LogLevel::Info, "stopped");
        return 0;
    } catch (const std::exception &e) {
        slog(LogLevel::Error, "fatal: %s", e.what());
        return 1;
    }
}
