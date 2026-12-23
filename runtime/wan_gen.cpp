#include "runtime/wan_gen.hpp"

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "runtime/device_buffer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <thread>

namespace strix {
namespace {
// Element-loop splitter for the host-side solver math: chunks are disjoint, so per-element state
// (the hist ring, the x0 vector) stays single-owner and the fp64 math per element is unchanged -
// the result is bit-identical to the serial loop, just spread over cores (unipc was ~0.8 s/step).
template <class F> void par_for(int64_t n, F &&f) {
    const unsigned hw = std::thread::hardware_concurrency();
    const int nt = (int)std::max(1u, std::min(hw, 16u));
    if (n < (1 << 16) || nt == 1) {
        for (int64_t e = 0; e < n; ++e) f(e);
        return;
    }
    const int64_t chunk = (n + nt - 1) / nt;
    std::vector<std::thread> th;
    th.reserve((size_t)nt);
    for (int t = 0; t < nt; ++t) {
        const int64_t b = (int64_t)t * chunk, e1 = std::min<int64_t>(n, b + chunk);
        if (b >= e1) break;
        th.emplace_back([&, b, e1] {
            for (int64_t e = b; e < e1; ++e) f(e);
        });
    }
    for (auto &t : th) t.join();
}
} // namespace


namespace {

// Patchify the normalized latent x [C, T, H, W] (channels-first, flat) into the DiT's [tokens, patch_in]
// bf16 patch grid. Token = (t, hb, wb) row-major; within a patch the 192 values are (c, p1, p2)
// row-major: d = c*(ph*pw) + p1*pw + p2. Matches ref_wan_dit.forward_dit's reshape/transpose and
// tools/smoke_wan_dit.cpp. ph = pw = 2, pt = 1.
void patchify(const std::vector<double> &x, std::vector<uint16_t> &z_p, int64_t C, int64_t T, int64_t H, int64_t W,
              int64_t ppf, int64_t pph, int64_t ppw) {
    const int64_t ph = 2, pw = 2;
    const int64_t pin = C * ph * pw;  // 192
    z_p.assign((size_t)ppf * pph * ppw * pin, 0);
    for (int64_t t = 0; t < ppf; ++t)
        for (int64_t hb = 0; hb < pph; ++hb)
            for (int64_t wb = 0; wb < ppw; ++wb) {
                const int64_t token = t * (pph * ppw) + hb * ppw + wb;
                for (int64_t c = 0; c < C; ++c)
                    for (int64_t p1 = 0; p1 < ph; ++p1)
                        for (int64_t p2 = 0; p2 < pw; ++p2) {
                            const int64_t h = hb * ph + p1, w = wb * pw + p2;
                            z_p[(size_t)(token * pin + c * ph * pw + p1 * pw + p2)] =
                                f32_to_bf16_bits((float)x[c * T * H * W + t * H * W + h * W + w]);
                        }
            }
}

// Unpatchify the DiT velocity [tokens, patch_in] bf16 back to [C, T, H, W] fp32 (channels-first flat).
// Within a patch the 192 values are (p1, p2, oc) row-major: d = p1*(pw*oc) + p2*oc + oc. This is the
// INVERSE pack of patchify (the output head uses a different patch layout than the input patchify).
void unpatchify(const std::vector<uint16_t> &v_p, std::vector<double> &vel, int64_t C, int64_t T, int64_t H,
                int64_t W, int64_t ppf, int64_t pph, int64_t ppw) {
    const int64_t ph = 2, pw = 2;
    const int64_t pin = C * ph * pw;  // 192
    const int64_t oc = C;             // 48
    vel.assign((size_t)C * T * H * W, 0.0);
    for (int64_t t = 0; t < ppf; ++t)
        for (int64_t hb = 0; hb < pph; ++hb)
            for (int64_t wb = 0; wb < ppw; ++wb) {
                const int64_t token = t * (pph * ppw) + hb * ppw + wb;
                for (int64_t o = 0; o < oc; ++o)
                    for (int64_t p1 = 0; p1 < ph; ++p1)
                        for (int64_t p2 = 0; p2 < pw; ++p2) {
                            const int64_t h = hb * ph + p1, w = wb * pw + p2;
                            vel[o * T * H * W + t * H * W + h * W + w] =
                                bf16_bits_to_f32(v_p[(size_t)(token * pin + p1 * (pw * oc) + p2 * oc + o)]);
                        }
            }
}

}  // namespace

WanVideoGenerator::WanVideoGenerator(const std::string &dit_path, const std::string &vae_path)
    : dit_(std::make_unique<WanDiT>(dit_path, kernels::Act::BF16)),
      vae_(std::make_unique<WanVae>(vae_path, kernels::Act::BF16)) {}

void WanVideoGenerator::generate(const float *text, int64_t text_len, const std::vector<float> &z_init, int64_t T,
                                 int64_t H, int64_t W, int64_t num_steps, std::vector<uint16_t> &out_frames,
                                 hipStream_t stream, const WanGenOptions &opts) {
    const auto &D = dit_->dims();
    const int64_t C = D.in_ch;         // 48
    const int64_t text_dim = D.text_dim;  // 4096
    const int64_t pt = 1, ph = 2, pw = 2;
    STRIX_CHECK(T % pt == 0 && H % ph == 0 && W % pw == 0, "wan_gen: latent dims must be divisible by the [1,2,2] "
                                                             "patch (T,H,W)=", T, H, W);
    const int64_t ppf = T / pt, pph = H / ph, ppw = W / pw;
    const int64_t tokens = ppf * pph * ppw;
    const int64_t n = C * T * H * W;  // latent elements

    // Initial normalized latent (channels-first flat).
    std::vector<double> x((size_t)n);
    STRIX_CHECK((int64_t)z_init.size() == n, "wan_gen: z_init has ", z_init.size(), " elements, expected ", n);
    for (int64_t e = 0; e < n; ++e) x[(size_t)e] = z_init[(size_t)e];

    // UniPC schedule + the diffusers step() bookkeeping.
    const auto sched = compute_uni_pc_schedule((int)num_steps, unipc_);
    const int SO = unipc_.solver_order;
    std::vector<std::vector<double>> hist((size_t)n);  // per-element x0 ring (newest last)
    std::vector<double> last_sample((size_t)n, 0.0);
    bool has_last = false;
    int lower_order_nums = 0, this_order = 1;

    // Device buffers: text uploaded once; z/o reused across steps.
    // diffusers' _get_t5_prompt_embeds zero-pads/truncates text embeds to max_sequence_length=512 and
    // the DiT cross-attention has NO text mask (attn2(..., None, None)), so the model expects exactly
    // 512 text positions: real embeds first, zeros after (padded positions become a constant vector
    // after text_embedder). Feeding fewer positions inflates the cross-attention output (~39x for a
    // 13-token prompt) -> out-of-distribution text signal.
    constexpr int64_t kTextMaxLen = 512;
    const int64_t text_rows = std::min(text_len, kTextMaxLen);
    std::vector<uint16_t> text_bf((size_t)kTextMaxLen * text_dim, 0);
    for (int64_t i = 0; i < text_rows * text_dim; ++i) text_bf[(size_t)i] = f32_to_bf16_bits(text[i]);
    DeviceBuffer<uint16_t> text_dev = DeviceBuffer<uint16_t>::from_host(text_bf, "wan_gen text");
    DeviceBuffer<uint16_t> z_dev((size_t)tokens * D.patch_in, "wan_gen z");
    DeviceBuffer<uint16_t> o_dev((size_t)tokens * D.patch_in, "wan_gen out");

    // Classifier-free guidance: with guidance_scale > 1 and a negative embedding, upload the negative
    // text (zero-padded to 512 like the positive one) and run a second DiT forward per step.
    std::optional<DeviceBuffer<uint16_t>> neg_dev;
    const uint16_t *neg_ptr = nullptr;
    if (opts.guidance_scale > 1.0 && opts.neg_text != nullptr && opts.neg_text_len > 0) {
        const int64_t neg_rows = std::min(opts.neg_text_len, kTextMaxLen);
        std::vector<uint16_t> text_bf_neg((size_t)kTextMaxLen * text_dim, 0);
        for (int64_t i = 0; i < neg_rows * text_dim; ++i)
            text_bf_neg[(size_t)i] = f32_to_bf16_bits(opts.neg_text[i]);
        neg_dev.emplace((size_t)kTextMaxLen * text_dim, "wan_gen neg text");
        neg_dev->upload(text_bf_neg);
        neg_ptr = neg_dev->get();
    }

    std::vector<double> vel((size_t)n);
    double dit_ms_total = 0, dit_ms_min = 1e30, dit_ms_max = 0;
    double patch_ms = 0, post_ms = 0, unipc_ms = 0, neg_ms = 0;
    for (int step = 0; step < num_steps; ++step) {
        const double sigma_t = sched.sigmas[(size_t)step];
        // Patchify the current latent and run one DiT step. The timestep is the scheduler's int64 value
        // (diffusers casts self.timesteps to int64), matching ref_wan_e2e.py's float(timesteps[step]).
        const auto t_patch0 = std::chrono::steady_clock::now();
        std::vector<uint16_t> z_p;
        patchify(x, z_p, C, T, H, W, ppf, pph, ppw);
        if (std::getenv("WAN_VIDEO_DEBUG"))
            std::fprintf(stderr, "DBG step %d: patchified %zu tokens\n", step, (size_t)tokens), fflush(stderr);
        z_dev.upload(z_p);
        patch_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_patch0).count();
        const float timestep = (float)(int64_t)sched.timesteps[(size_t)step];
        WanDiTStep s{z_dev.get(), text_dev.get(), kTextMaxLen, timestep, ppf, pph, ppw, o_dev.get()};
        const auto t_dit0 = std::chrono::steady_clock::now();
        if (std::getenv("WAN_VIDEO_DEBUG"))
            std::fprintf(stderr, "DBG step %d: cond forward\n", step), fflush(stderr);
        dit_->forward(s, stream);
        STRIX_HIP_CHECK(hipStreamSynchronize(stream), "wan_gen: DiT forward step ", step);
        if (std::getenv("WAN_VIDEO_DEBUG"))
            std::fprintf(stderr, "DBG step %d: cond forward done\n", step), fflush(stderr);
        const double dit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dit0).count();
        dit_ms_total += dit_ms;
        dit_ms_min = std::fmin(dit_ms_min, dit_ms);
        dit_ms_max = std::fmax(dit_ms_max, dit_ms);
        const auto t_post0 = std::chrono::steady_clock::now();
        std::vector<uint16_t> v_out = o_dev.to_host();
        unpatchify(v_out, vel, C, T, H, W, ppf, pph, ppw);
        post_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_post0).count();
        if (neg_ptr) {
            // Second forward on the negative text; diffusers CFG: uncond + gs*(cond-uncond). The
            // combined velocity is rounded to bf16 before the scheduler sees it (oracle to_bf16).
            const auto t_neg0 = std::chrono::steady_clock::now();
            if (std::getenv("WAN_VIDEO_DEBUG"))
                std::fprintf(stderr, "DBG step %d: uncond forward\n", step), fflush(stderr);
            WanDiTStep sn{z_dev.get(), neg_ptr, kTextMaxLen, timestep, ppf, pph, ppw, o_dev.get()};
            dit_->forward(sn, stream);
            STRIX_HIP_CHECK(hipStreamSynchronize(stream), "wan_gen: DiT forward step ", step, " (uncond)");
            std::vector<uint16_t> v_uncond = o_dev.to_host();
            std::vector<double> vel_uncond((size_t)n);
            unpatchify(v_uncond, vel_uncond, C, T, H, W, ppf, pph, ppw);
            par_for(n, [&](int64_t e) {
                const double v =
                    vel_uncond[(size_t)e] + opts.guidance_scale * (vel[(size_t)e] - vel_uncond[(size_t)e]);
                vel[(size_t)e] = bf16_bits_to_f32(f32_to_bf16_bits((float)v));
            });
            neg_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_neg0).count();
        }
        if (std::getenv("WAN_VIDEO_DEBUG")) {
            double vmin = 1e30, vmax = -1e30, vsum = 0, vsum2 = 0;
            for (double v : vel) {
                vmin = std::fmin(vmin, v);
                vmax = std::fmax(vmax, v);
                vsum += v;
                vsum2 += v * v;
            }
            const double vmean = vsum / (double)vel.size();
            const double vstd = std::sqrt(vsum2 / (double)vel.size() - vmean * vmean);
            std::fprintf(stderr, "DEBUG step%d velocity: min=%.4f max=%.4f mean=%.4f std=%.4f\n", step, vmin, vmax,
                         vmean, vstd);
        }

        // flow_prediction -> x0, then the corrector (before the predictor) + predictor.
        if (std::getenv("WAN_VIDEO_DEBUG")) {
            double xmin = 1e30, xmax = -1e30, xs = 0, xs2 = 0;
            for (double v : x) {
                xmin = std::fmin(xmin, v);
                xmax = std::fmax(xmax, v);
                xs += v;
                xs2 += v * v;
            }
            const double xm = xs / (double)x.size();
            std::fprintf(stderr, "DEBUG step%d pre-update x: min=%.4f max=%.4f mean=%.4f std=%.4f\n", step, xmin, xmax,
                         xm, std::sqrt(xs2 / (double)x.size() - xm * xm));
        }
        if (std::getenv("WAN_VIDEO_DEBUG"))
            std::fprintf(stderr, "DBG step %d: unipc\n", step), fflush(stderr);
        const auto t_unipc0 = std::chrono::steady_clock::now();
        std::vector<double> x0((size_t)n);
        par_for(n, [&](int64_t e) { x0[(size_t)e] = uni_pc_convert_model_output(vel[(size_t)e], x[(size_t)e], sigma_t); });
        if (step > 0 && has_last) {
            par_for(n, [&](int64_t e) {
                x[(size_t)e] = uni_pc_correct(hist[(size_t)e].back(), last_sample[(size_t)e], x[(size_t)e],
                                              x0[(size_t)e], sched.sigmas, step, this_order, hist[(size_t)e], unipc_);
            });
        }
        par_for(n, [&](int64_t e) {
            hist[(size_t)e].push_back(x0[(size_t)e]);
            if ((int)hist[(size_t)e].size() > SO) hist[(size_t)e].erase(hist[(size_t)e].begin());
        });
        this_order = unipc_.lower_order_final ? std::min((int)unipc_.solver_order, (int)(num_steps - step))
                                              : (int)unipc_.solver_order;
        this_order = std::min(this_order, lower_order_nums + 1);
        last_sample = x;
        has_last = true;
        par_for(n, [&](int64_t e) {
            x[(size_t)e] = uni_pc_predict(x0[(size_t)e], x[(size_t)e], sched.sigmas, step, this_order,
                                          hist[(size_t)e], unipc_);
        });
        if (lower_order_nums < SO) ++lower_order_nums;
        unipc_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_unipc0).count();
    }
    x_final_ = x;
    std::fprintf(stderr,
                 "wan_gen: %lld steps, DiT %.1f ms/step avg (min %.1f max %.1f), total %.1f s | "
                 "patch+upload %.2f s, to_host+unpatch %.2f s, neg %.2f s, unipc %.2f s | ",
                 (long long)num_steps, dit_ms_total / (double)num_steps, dit_ms_min, dit_ms_max,
                 dit_ms_total / 1000.0, patch_ms / 1000.0, post_ms / 1000.0, neg_ms / 1000.0, unipc_ms / 1000.0);
    if (std::getenv("WAN_VIDEO_DEBUG")) {
        double lmin = 1e30, lmax = -1e30, lsum = 0, lsum2 = 0;
        for (double v : x_final_) {
            lmin = std::fmin(lmin, v);
            lmax = std::fmax(lmax, v);
            lsum += v;
            lsum2 += v * v;
        }
        const double lmean = lsum / (double)x_final_.size();
        const double lstd = std::sqrt(lsum2 / (double)x_final_.size() - lmean * lmean);
        std::fprintf(stderr, "DEBUG final latent: min=%.4f max=%.4f mean=%.4f std=%.4f\n", lmin, lmax, lmean, lstd);
    }

    // Denormalize (z*std + mean) and hand the VAE its channels-last [T*H*W, C] bf16 input.
    const std::vector<double> &mean = vae_->latents_mean();
    const std::vector<double> &stdv = vae_->latents_std();
    STRIX_CHECK((int64_t)mean.size() == C && (int64_t)stdv.size() == C, "wan_gen: denorm stats must have C=", C,
                " channels (got ", mean.size(), "/", stdv.size(), ")");
    std::vector<uint16_t> z_cl((size_t)(T * H * W) * C);
    for (int64_t t = 0; t < T; ++t)
        for (int64_t h = 0; h < H; ++h)
            for (int64_t w = 0; w < W; ++w)
                for (int64_t c = 0; c < C; ++c) {
                    const double v = x[c * T * H * W + t * H * W + h * W + w] * stdv[(size_t)c] + mean[(size_t)c];
                    z_cl[(size_t)((t * H * W + h * W + w) * C + c)] = f32_to_bf16_bits((float)v);
                }

    const auto &VD = vae_->dims();
    const int64_t T_out = 1 + VD.temporal_scale * (T - 1);
    const int64_t H_out = H * VD.spatial_scale;
    const int64_t W_out = W * VD.spatial_scale;
    // decode() reads z and writes out as DEVICE pointers (it feeds them to device kernels), so stage the
    // denormalized latent up and the frames back down.
    DeviceBuffer<uint16_t> z_vae_dev = DeviceBuffer<uint16_t>::from_host(z_cl, "wan_gen vae z");
    DeviceBuffer<uint16_t> out_vae_dev((size_t)T_out * H_out * W_out * 3, "wan_gen vae out");
    const auto t_vae0 = std::chrono::steady_clock::now();
    if (std::getenv("WAN_VIDEO_DEBUG"))
        std::fprintf(stderr, "DBG: vae decode\n"), fflush(stderr);
    vae_->decode(z_vae_dev.get(), T, H, W, out_vae_dev.get(), stream);
    STRIX_HIP_CHECK(hipStreamSynchronize(stream), "wan_gen: VAE decode");
    std::fprintf(stderr, "wan_gen: VAE decode %.1f s\n",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t_vae0).count());
    out_frames = out_vae_dev.to_host();
}

}  // namespace strix
