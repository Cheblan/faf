#pragma once

// The image-generation capability (the "image.txt2img" role backend), keyed into the HTTP surface as
// POST /v1/images/generations. This header is the interface only (no model runtime includes) so the
// HTTP layer (strix_serve) can hold a pointer to it without depending on the image model runtime
// (strix_model); the concrete Qwen-Image-2.1 implementation lives in serve/gen_backend_impl.cpp
// (strix_serve_model, which links both) and is produced by make_qwen_image_gen_backend().
//
// ServerConfig.gen is null unless generation weights are configured, so a server without them serves
// no image route behavior change (400 on the route, "disabled" on /health).

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strix {

// The arbiter interleave hook: wraps one image GPU quantum (text-encode / denoise step / VAE decode) so the
// backend can submit it to a GPU scheduler that interleaves it with LLM decode. Empty => render runs inline.
using GenQuotaSubmit = std::function<void(const std::function<void()> &)>;

// One txt2img request. `steps`/`height`/`width`/`seed` carry the request's (or the defaults); the
// backend validates them (size a multiple of the VAE spatial scale, steps in range).
struct ImageGenRequest {
    std::string prompt;
    int steps = 28;
    int height = 1024;
    int width = 1024;
    uint64_t seed = 1234;
};

// A generation backend. Implementations must be safe to call from one HTTP worker thread at a time
// (the concrete backend serializes with a mutex). Throws std::runtime_error on a bad request or a
// runtime failure; the route maps that to a 4xx/5xx.
class ImageGen {
public:
    virtual ~ImageGen() = default;
    // Renders `req` and returns the PNG-encoded RGB bytes.
    virtual std::vector<uint8_t> generate_png(const ImageGenRequest &req) const = 0;
    // A short human-readable description for /health.
    virtual std::string describe() const = 0;
    // Optional arbiter interleave hook (the server sets it after the Engine is built so renders submit quanta
    // to the GPU scheduler). Empty by default: the render then runs inline, serialized by the backend's mutex.
    virtual void set_gen_submit(const GenQuotaSubmit &submit) { (void)submit; }
};

// The Qwen-Image-2.1 backend: loads the tokenizer + the text-encoder / DiT / VAE .faf files and runs
// the verified txt2img loop (runtime/qwen_image_gen). Defined in serve/gen_backend_impl.cpp.
std::unique_ptr<ImageGen> make_qwen_image_gen_backend(const std::string &tokenizer_path,
                                                      const std::string &txt_faf, const std::string &dit_faf,
                                                      const std::string &vae_faf,
                                                      const GenQuotaSubmit &submit = {});

// The FLUX.2-klein-9B backend: same shape over runtime/flux2_{txt,gen,vae}. Defined in
// serve/gen_backend_flux2.cpp.
std::unique_ptr<ImageGen> make_flux2_gen_backend(const std::string &tokenizer_path, const std::string &txt_faf,
                                                 const std::string &dit_faf, const std::string &vae_faf);

}  // namespace strix
