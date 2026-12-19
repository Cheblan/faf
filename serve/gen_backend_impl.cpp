// The concrete Qwen-Image-2.1 image-generation backend (serve/gen_backend.hpp's ImageGen): loads the
// Qwen BPE tokenizer + the three verified runtimes (text encoder / DiT / VAE) and runs the txt2img loop
// (runtime/qwen_image_gen), returning a PNG. Lives in strix_serve_model (links serve + model).
//
// Generation is serialized with a mutex (one render at a time; Phase 1 does not interleave renders with
// LLM decode - that is the arbiter work, a follow-up). Each render allocates its own scratch/cache and
// runs on the backend's dedicated stream; the model weights are read-only during a forward.

#include "serve/gen_backend.hpp"

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "runtime/qwen_image.hpp"
#include "runtime/qwen_image_gen.hpp"
#include "runtime/qwen_image_prompt.hpp"
#include "runtime/qwen_image_txt.hpp"
#include "runtime/qwen_image_vae.hpp"
#include "serve/tokenizer.hpp"

#include <stb_image_write.h>

#include <cmath>
#include <mutex>
#include <sstream>

namespace strix {

namespace {

// The DiT's attention cap (kernels::kMaxVisionSeq) bounds the joint sequence; at spatial scale 16 the
// largest square grid that fits is 90x90 latents = 1440 px. Sizes are validated against this.
constexpr int kMaxGenSide = 1440;
constexpr int kGenSpatialScale = 16;
constexpr int kMinGenSide = 64;
constexpr int kMaxGenSteps = 256;

// Accumulates the PNG bytes for stbi_write_png_to_func (the trimmed vendored header declares the _to_func
// writers but not stbi_write_png_to_mem, so sink into a buffer rather than a file).
struct PngSink {
    std::vector<uint8_t> buf;
};
void png_sink(void *context, void *data, int size) {
    auto *s = static_cast<PngSink *>(context);
    const uint8_t *p = static_cast<const uint8_t *>(data);
    s->buf.insert(s->buf.end(), p, p + size);
}

}  // namespace

class QwenImageGenBackend : public ImageGen {
public:
    QwenImageGenBackend(std::string tok_path, std::string txt_path, std::string dit_path, std::string vae_path,
                        GenQuotaSubmit submit)
        : tok_(tok_path), txt_(txt_path, kernels::Act::BF16), dit_(dit_path, kernels::Act::BF16),
          vae_(vae_path, kernels::Act::BF16), submit_(std::move(submit)) {
        STRIX_HIP_CHECK(hipStreamCreate(&stream_));
    }

    std::string describe() const override {
        std::ostringstream os;
        os << "qwen-image-2.1 txt2img (dit hidden=" << dit_.dims().hidden << " layers=" << dit_.dims().layers
           << ", vae scale=" << vae_.dims().spatial_scale << ")";
        return os.str();
    }

    void set_gen_submit(const GenQuotaSubmit &submit) override { submit_ = submit; }

    std::vector<uint8_t> generate_png(const ImageGenRequest &req) const override {
        std::lock_guard<std::mutex> guard(mu_);
        STRIX_CHECK(!req.prompt.empty(), "image gen: empty prompt");
        STRIX_CHECK(req.steps >= 1 && req.steps <= kMaxGenSteps, "image gen: steps ", req.steps, " out of 1..",
                    kMaxGenSteps);
        STRIX_CHECK(req.height % kGenSpatialScale == 0 && req.width % kGenSpatialScale == 0, "image gen: height/width ",
                    req.height, "/", req.width, " must be multiples of ", kGenSpatialScale);
        STRIX_CHECK(req.height >= kMinGenSide && req.height <= kMaxGenSide && req.width >= kMinGenSide &&
                           req.width <= kMaxGenSide,
                    "image gen: height/width out of ", kMinGenSide, "..", kMaxGenSide);

        const QwenImagePrompt qp = encode_qwen_image_prompt(tok_, req.prompt);

        QwenImageGenOptions opt;
        opt.num_steps = req.steps;
        opt.height = req.height;
        opt.width = req.width;
        opt.seed = req.seed;

        const QwenImageGenerator gen(txt_, dit_, vae_);
        // Route each GPU quantum through the arbiter when a submit hook is present (Phase 1 interleave);
        // otherwise run inline. The lambda only adapts the stored hook to the runtime's GenSubmit signature.
        const GenQuotaSubmit hook = submit_ ? submit_ : GenQuotaSubmit{};
        const std::vector<uint16_t> img =
            gen.generate(qp.ids, qp.drop_idx, opt, stream_, hook ? &hook : nullptr);

        const int64_t n_px = (int64_t)req.height * req.width;
        STRIX_CHECK(img.size() == (size_t)n_px * 4, "image gen: decode size ", img.size(), " != ", n_px * 4);

        // [H*W, 4] BF16 clamped [-1,1] -> RGB uint8 (first three channels; the fourth is the encoder's
        // ~opaque alpha pad), [-1,1] -> [0,255].
        std::vector<uint8_t> rgb((size_t)n_px * 3);
        for (int64_t p = 0; p < n_px; ++p) {
            for (int c = 0; c < 3; ++c) {
                const float x = bf16_bits_to_f32(img[(size_t)p * 4 + c]);
                STRIX_CHECK(std::isfinite(x), "image gen: nonfinite decode value at ", p * 4 + c);
                float u = (x * 0.5f + 0.5f) * 255.0f;
                u = u < 0.0f ? 0.0f : (u > 255.0f ? 255.0f : u);
                rgb[(size_t)p * 3 + c] = (uint8_t)(u + 0.5f);
            }
        }

        PngSink sink;
        const int ok =
            stbi_write_png_to_func(png_sink, &sink, req.width, req.height, 3, rgb.data(), (ptrdiff_t)req.width * 3);
        STRIX_CHECK(ok, "image gen: PNG encode failed");
        return std::move(sink.buf);
    }

private:
    mutable std::mutex mu_;
    Tokenizer tok_;
    QwenImageTxt txt_;
    QwenImageDiT dit_;
    QwenImageVae vae_;
    hipStream_t stream_ = nullptr;
    GenQuotaSubmit submit_;
};

std::unique_ptr<ImageGen> make_qwen_image_gen_backend(const std::string &tokenizer_path, const std::string &txt_faf,
                                                      const std::string &dit_faf, const std::string &vae_faf,
                                                      const GenQuotaSubmit &submit) {
    return std::make_unique<QwenImageGenBackend>(tokenizer_path, txt_faf, dit_faf, vae_faf, submit);
}

}  // namespace strix
