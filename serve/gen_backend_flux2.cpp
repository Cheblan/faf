// The FLUX.2-klein-9B image-generation backend (serve/gen_backend.hpp's ImageGen): loads the shared
// BPE tokenizer + the three verified FLUX.2 runtimes (Flux2Txt / Flux2Gen / Flux2Vae) and runs the
// txt2img loop (template -> tokenize -> condition -> rectified-flow denoise -> VAE decode tail),
// returning a PNG. Mirrors serve/gen_backend_impl.cpp (the Qwen-Image-2.1 backend); generation is
// serialized with a mutex and runs on the backend's dedicated stream.
//
// Sizing: the DiT's joint sequence is txt_len + (height/16)*(width/16) rows and the vision attention
// caps it at kernels::kMaxVisionSeq, so the largest square side is floor(sqrt(8192 - 512)) rounded
// down to a multiple of 16 = 1376 (86^2 + 512 = 7908 <= 8192; 88^2 + 512 would exceed it).

#include "serve/gen_backend.hpp"

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "kernels/vision.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/flux2_gen.hpp"
#include "runtime/flux2_txt.hpp"
#include "runtime/flux2_vae.hpp"
#include "serve/tokenizer.hpp"

#include <stb_image_write.h>

#include <cmath>
#include <mutex>
#include <sstream>
#include <vector>

namespace strix {

namespace {

constexpr int kFlux2GenSpatialScale = 16;  // the VAE's 8x downscale * the 2x DiT patch
constexpr int kFlux2GenMinSide = 64;
constexpr int kFlux2GenMaxSide = 1376;
constexpr int kFlux2GenMaxSteps = 256;

struct PngSink {
    std::vector<uint8_t> buf;
};
void png_sink(void *context, void *data, int size) {
    auto *s = static_cast<PngSink *>(context);
    const uint8_t *p = static_cast<const uint8_t *>(data);
    s->buf.insert(s->buf.end(), p, p + size);
}

}  // namespace

class Flux2ImageGenBackend : public ImageGen {
public:
    Flux2ImageGenBackend(std::string tok_path, std::string txt_path, std::string dit_path, std::string vae_path)
        : tok_(tok_path), txt_(txt_path, kernels::Act::BF16), dit_(dit_path, kernels::Act::BF16),
          vae_(vae_path, kernels::Act::BF16) {
        STRIX_HIP_CHECK(hipStreamCreate(&stream_));
    }

    std::string describe() const override {
        std::ostringstream os;
        os << "flux2-klein-9B txt2img (dit hidden=" << dit_.dims().hidden
           << " layers=" << (dit_.dims().double_layers + dit_.dims().single_layers) << ", vae scale="
           << (8 * vae_.dims().patch) << ")";
        return os.str();
    }

    std::vector<uint8_t> generate_png(const ImageGenRequest &req) const override {
        std::lock_guard<std::mutex> guard(mu_);
        STRIX_CHECK(!req.prompt.empty(), "image gen: empty prompt");
        STRIX_CHECK(req.steps >= 1 && req.steps <= kFlux2GenMaxSteps, "image gen: steps ", req.steps, " out of 1..",
                    kFlux2GenMaxSteps);
        STRIX_CHECK(req.height % kFlux2GenSpatialScale == 0 && req.width % kFlux2GenSpatialScale == 0,
                    "image gen: height/width ", req.height, "/", req.width, " must be multiples of ",
                    kFlux2GenSpatialScale);
        STRIX_CHECK(req.height >= kFlux2GenMinSide && req.height <= kFlux2GenMaxSide &&
                           req.width >= kFlux2GenMinSide && req.width <= kFlux2GenMaxSide,
                    "image gen: height/width out of ", kFlux2GenMinSide, "..", kFlux2GenMaxSide);

        // ---- conditioning: the FLUX.2 chat template over the BPE ids, truncated to the TE max.
        const std::string templated = flux2_txt_chat_template(req.prompt);
        std::vector<int32_t> ids = tok_.encode(templated);
        const int64_t n_full = (int64_t)ids.size();
        if (n_full > kFlux2TxtMaxSeq) ids.resize((size_t)kFlux2TxtMaxSeq);
        const int64_t txt_len = (int64_t)ids.size();
        STRIX_CHECK(txt_len >= 1, "image gen: empty conditioning");

        const int64_t grid_h = req.height / kFlux2GenSpatialScale, grid_w = req.width / kFlux2GenSpatialScale;
        STRIX_CHECK(grid_h * grid_w + txt_len <= kernels::kMaxVisionSeq, "image gen: joint sequence ", grid_h * grid_w, " + ",
                    txt_len, " exceeds the vision attention cap ", kernels::kMaxVisionSeq);

        DeviceBuffer<int32_t> ids_dev(ids.size(), "flux2 gen ids");
        ids_dev.upload(ids);
        Flux2TxtScratchBuffers tsb;
        tsb.ensure(txt_, txt_len);
        const Flux2TxtDims &TD = txt_.dims();
        DeviceBuffer<uint16_t> emb_dev((size_t)txt_len * TD.hidden * 3, "flux2 gen conditioning");
        txt_.forward(ids_dev.get(), txt_len, emb_dev.get(), tsb.scratch(), stream_);

        // ---- the rectified-flow denoise: generate() draws its own N(0,1) noise from opt.seed and
        // returns the packed latents on the host; sync happens inside.
        Flux2GenOptions opt;
        opt.num_steps = req.steps;
        opt.seed = req.seed;
        const std::vector<uint16_t> packed =
            dit_.generate(emb_dev.get(), txt_len, grid_h, grid_w, opt, stream_);
        STRIX_CHECK(packed.size() == (size_t)grid_h * grid_w * dit_.dims().in_ch, "image gen: packed size ",
                    packed.size());

        // ---- the VAE decode tail: denormalize + un-patchify + decode, on the device.
        DeviceBuffer<uint16_t> tok_dev(packed.size(), "flux2 gen latents");
        tok_dev.upload(packed);
        const int64_t px = (int64_t)(kFlux2GenSpatialScale * grid_h) * (kFlux2GenSpatialScale * grid_w);
        DeviceBuffer<uint16_t> img_dev((size_t)px * 3, "flux2 gen image");
        vae_.decode_dit(tok_dev.get(), grid_h, grid_w, img_dev.get(), stream_);
        const std::vector<uint16_t> img = img_dev.to_host();

        // ---- [px, 3] BF16 RGB in [-1,1] (unclamped) -> PNG uint8.
        std::vector<uint8_t> rgb((size_t)px * 3);
        for (int64_t p = 0; p < px; ++p) {
            for (int c = 0; c < 3; ++c) {
                const float x = bf16_bits_to_f32(img[(size_t)p * 3 + c]);
                STRIX_CHECK(std::isfinite(x), "image gen: nonfinite decode value at ", p * 3 + c);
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
    Flux2Txt txt_;
    Flux2Gen dit_;
    Flux2Vae vae_;
    hipStream_t stream_ = nullptr;
};

std::unique_ptr<ImageGen> make_flux2_gen_backend(const std::string &tokenizer_path, const std::string &txt_faf,
                                                 const std::string &dit_faf, const std::string &vae_faf) {
    return std::make_unique<Flux2ImageGenBackend>(tokenizer_path, txt_faf, dit_faf, vae_faf);
}

}  // namespace strix
