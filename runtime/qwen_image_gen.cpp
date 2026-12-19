#include "runtime/qwen_image_gen.hpp"

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "runtime/device_buffer.hpp"

#include <random>

namespace strix {

namespace {

// The order-1 Euler update of the flow-match scheduler: x <- x + dt * v, FP32 math with one rounding
// to BF16 (the scheduler upcasts the sample to FP32, adds dt * model_output, casts back to the model
// dtype). x and v are [n] BF16, channels-last; v is not modified.
void euler_update_bf16(std::vector<uint16_t> &x, const std::vector<uint16_t> &v, float dt) {
    STRIX_CHECK(x.size() == v.size(), "gen: euler size mismatch", x.size(), " vs ", v.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const float xf = bf16_bits_to_f32(x[i]);
        const float vf = bf16_bits_to_f32(v[i]);
        x[i] = f32_to_bf16_bits(xf + dt * vf);
    }
}

// Denormalization z <- z * std[c] + mean[c] per latent channel (channels-last [rows, C]: c = i % C),
// FP32 math with one rounding to BF16. std/mean have C == x.size()/rows entries.
void denorm_bf16(std::vector<uint16_t> &x, int64_t channels, const std::vector<double> &std_,
                 const std::vector<double> &mean) {
    STRIX_CHECK((int64_t)std_.size() == channels && (int64_t)mean.size() == channels, "gen: denorm stats must be ",
                channels, " channels, got ", std_.size(), " / ", mean.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const int64_t c = (int64_t)i % channels;
        const float xf = bf16_bits_to_f32(x[i]);
        x[i] = f32_to_bf16_bits(xf * (float)std_[(size_t)c] + (float)mean[(size_t)c]);
    }
}

// The initial noise: N(0, 1) over [n] BF16, seeded (the pipeline's randn_tensor). A fixed seed makes
// samples reproducible; the exact draws differ from torch's RNG (different generator), which only
// changes which sample of the prompt is rendered, not the distribution.
void init_noise_bf16(std::vector<uint16_t> &x, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (auto &v : x) v = f32_to_bf16_bits(dist(rng));
}

}  // namespace

std::vector<uint16_t> QwenImageGenerator::generate(const std::vector<int32_t> &ids, int64_t drop_idx,
                                                   const QwenImageGenOptions &opt, hipStream_t stream,
                                                   const GenSubmit *submit) const {
    const char *fn = "QwenImageGenerator::generate";
    // Each GPU quantum (text-encode / denoise step / VAE decode) goes through `submit` when the caller supplied one
    // (the arbiter interleave), so LLM decode can run between quanta; null => run inline as before.
    const auto runq = [&](const std::function<void()> &f) {
        if (submit && *submit)
            (*submit)(f);
        else
            f();
    };
    const QwenImageTxtDims &TD = txt_.dims();
    const QwenImageDims &DD = dit_.dims();
    const QwenImageVaeDims &VD = vae_.dims();

    // Output + latent geometry. The DiT grid == the VAE latent grid (patch_size 1: one token per
    // spatial_scale x spatial_scale pixel tile), and the DiT's in_ch == the VAE's latent channels.
    STRIX_CHECK(opt.num_steps >= 1, fn, ": num_steps must be >= 1");
    STRIX_CHECK(opt.height % VD.spatial_scale == 0 && opt.width % VD.spatial_scale == 0, fn,
                ": height/width must be multiples of the spatial scale ", VD.spatial_scale);
    const int64_t H_lat = (int64_t)opt.height / VD.spatial_scale;
    const int64_t W_lat = (int64_t)opt.width / VD.spatial_scale;
    const int64_t grid_h = H_lat, grid_w = W_lat;
    const int64_t l_img = grid_h * grid_w;
    const int64_t in_ch = DD.in_ch;
    STRIX_CHECK(in_ch == VD.z_dim, fn, ": DiT in_ch ", in_ch, " != VAE z_dim ", VD.z_dim);
    const int64_t full_len = (int64_t)ids.size();
    STRIX_CHECK(drop_idx >= 0 && drop_idx < full_len, fn, ": bad drop_idx ", drop_idx, " for ", full_len, " ids");
    const int64_t txt_len = full_len - drop_idx;

    // The flow-match schedule at this resolution's dynamic-shift value.
    const float mu = calculate_shift(l_img, opt.sched);
    const FlowMatchSchedule sched = compute_flow_schedule(opt.num_steps, mu, opt.sched);
    STRIX_CHECK((int64_t)sched.sigmas.size() == opt.num_steps + 1, fn, ": schedule sigma count");

    // Text encode: the full template ids -> [full_len, hidden] embeddings; the DiT conditions on the
    // slice after the system tokens (a pointer offset, no copy - the embeddings are contiguous).
    DeviceBuffer<int32_t> ids_dev(full_len, "gen ids");
    ids_dev.upload(ids);
    QwenImageTxtScratchBuffers txt_sb;
    txt_sb.ensure(txt_, full_len);
    DeviceBuffer<uint16_t> emb_dev((size_t)full_len * TD.hidden, "gen emb");
    runq([&] {
        txt_.forward(ids_dev.get(), full_len, emb_dev.get(), txt_sb.scratch(), stream);
        STRIX_HIP_CHECK(hipStreamSynchronize(stream), fn, ": text-encode sync");
    });
    const uint16_t *txt_emb = emb_dev.get() + (size_t)drop_idx * TD.hidden;

    // Initial noise + the per-step buffers.
    std::vector<uint16_t> latents_host((size_t)l_img * in_ch);
    init_noise_bf16(latents_host, opt.seed);
    DeviceBuffer<uint16_t> lat_dev(latents_host.size(), "gen latents");
    lat_dev.upload(latents_host);
    DeviceBuffer<uint16_t> np_dev((size_t)l_img * in_ch, "gen noise_pred");
    std::vector<uint16_t> np_host(np_dev.size());

    QwenImageScratchBuffers sb;
    QwenImageKVCache cache;
    sb.ensure(dit_, grid_h, grid_w, txt_len);
    cache.ensure(dit_, grid_h, grid_w, txt_len);

    // The denoise loop: step 0 extracts (joint sequence + prefix K/V), steps 1+ are cached image-only.
    for (int i = 0; i < opt.num_steps; ++i) {
        QwenImageStep st;
        st.latents = lat_dev.get();
        st.txt_emb = i == 0 ? txt_emb : nullptr;
        st.txt_len = i == 0 ? txt_len : 0;
        st.timestep = sched.sigmas[(size_t)i];  // t in [0,1]: the pipeline's timestep/1000 == sigma
        st.noise_pred = np_dev.get();
        runq([&] {
            dit_.forward(st, grid_h, grid_w, i == 0, cache, sb.scratch(), stream);
            STRIX_HIP_CHECK(hipStreamSynchronize(stream), fn, ": forward sync at step ", i);
        });
        STRIX_HIP_CHECK(hipMemcpy(np_host.data(), np_dev.get(), np_host.size() * sizeof(uint16_t),
                                  hipMemcpyDeviceToHost),
                        fn, ": noise_pred readback at step ", i);
        const float dt = sched.sigmas[(size_t)i + 1] - sched.sigmas[(size_t)i];
        euler_update_bf16(latents_host, np_host, dt);
        lat_dev.upload(latents_host);
    }

    // Denormalize (z * std + mean per channel), then decode.
    denorm_bf16(latents_host, in_ch, vae_.latents_std(), vae_.latents_mean());
    DeviceBuffer<uint16_t> denorm_dev(latents_host.size(), "gen denorm");
    denorm_dev.upload(latents_host);

    const int64_t H_img = H_lat * VD.spatial_scale, W_img = W_lat * VD.spatial_scale;
    DeviceBuffer<uint16_t> img_dev((size_t)H_img * W_img * 4, "gen image");
    runq([&] {
        vae_.decode(denorm_dev.get(), H_lat, W_lat, img_dev.get(), stream);
        STRIX_HIP_CHECK(hipStreamSynchronize(stream), fn, ": decode sync");
    });
    return img_dev.to_host();
}

}  // namespace strix
