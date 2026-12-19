#pragma once

// The Qwen-Image-2.1 flow-match timestep schedule, ported from diffusers'
// FlowMatchEulerDiscreteScheduler (scheduling_flow_match_euler_discrete.py) for the exact
// configuration Qwen-Image-2.1 ships (scheduler/scheduler_config.json):
//   use_dynamic_shifting=true, time_shift_type="exponential", shift_terminal=0.02,
//   num_train_timesteps=1000, base_image_seq_len=256, max_image_seq_len=8192,
//   base_shift=0.5, max_shift=0.9, invert/karras/exponential/beta sigmas all false.
//
// The QwenImage21Pipeline samples with sigmas = linspace(1, 1/num_steps, num_steps) (the model
// ships no sample_sigmas), then set_timesteps applies, in order:
//   1. exponential time shift  sigma <- e^mu / (e^mu + (1/sigma - 1))       [_time_shift_exponential,
//      with mu = calculate_shift(image_seq_len, ...), the resolution-dependent shift];
//   2. stretch_shift_to_terminal: sigma <- 1 - (1-sigma) * (1-shift_terminal)/(1-sigma_last),
//      which pins the final sigma to shift_terminal (0.02);
//   3. timesteps = sigma * num_train_timesteps, and a terminal sigma 0 is appended.
// The denoise step itself is the order-1 Euler update x <- x + (sigma_next - sigma) * v (fp32
// math), with the DiT consuming t = sigma (the pipeline passes timestep/1000 and t = sigma*1000).
//
// This header is host-only math (no device code); the generator owns the loop. Verified against an
// independent numpy transcription of the diffusers source (ref_qwen_image_scheduler.py).

#include <cmath>
#include <cstdint>
#include <vector>

namespace strix {

struct FlowMatchSchedulerConfig {
    int64_t num_train_timesteps = 1000;
    int64_t base_image_seq_len = 256;
    int64_t max_image_seq_len = 8192;
    float base_shift = 0.5f;
    float max_shift = 0.9f;
    float shift_terminal = 0.02f;
};

// mu = calculate_shift(image_seq_len, base_seq_len, max_seq_len, base_shift, max_shift):
//   m = (max_shift - base_shift) / (max_seq_len - base_seq_len);  b = base_shift - m * base_seq_len;
//   mu = image_seq_len * m + b.  (diffusers.pipelines.qwenimage.calculate_shift.)
inline float calculate_shift(int64_t image_seq_len, const FlowMatchSchedulerConfig &cfg) {
    const double m = (double)(cfg.max_shift - cfg.base_shift) / (double)(cfg.max_image_seq_len - cfg.base_image_seq_len);
    const double b = (double)cfg.base_shift - m * (double)cfg.base_image_seq_len;
    return (float)((double)image_seq_len * m + b);
}

struct FlowMatchSchedule {
    std::vector<float> sigmas;    // [num_steps + 1]: descending, sigmas[num_steps] == 0 (terminal)
    std::vector<float> timesteps; // [num_steps]: sigmas[i] * num_train_timesteps (the DiT sees t = sigma)
};

// The schedule for `num_steps` denoise steps at dynamic-shift value `mu`. Mirrors
// FlowMatchEulerDiscreteScheduler.set_timesteps(sigmas=linspace(1, 1/num_steps, num_steps), mu=mu)
// for the Qwen-Image-2.1 config. Computed in double (the diffusers float32 input cast moves sigmas
// by ~1e-7, far below the bf16 DiT's resolution); ref_qwen_image_scheduler.py cross-checks it.
inline FlowMatchSchedule compute_flow_schedule(int num_steps, float mu, const FlowMatchSchedulerConfig &cfg) {
    FlowMatchSchedule out;
    if (num_steps < 1) return out;
    std::vector<double> s((size_t)num_steps);
    const double start = 1.0, end = 1.0 / (double)num_steps;
    for (int i = 0; i < num_steps; ++i) {
        const double frac = (num_steps == 1) ? 0.0 : (double)i / (double)(num_steps - 1);
        s[(size_t)i] = start + frac * (end - start); // np.linspace(1, 1/num_steps, num_steps)
    }
    const double em = std::exp((double)mu); // _time_shift_exponential with sigma == 1.0
    for (double &v : s) v = em / (em + (1.0 / v - 1.0));
    // stretch_shift_to_terminal: pin the last sigma to shift_terminal.
    const double scale = (1.0 - s[(size_t)(num_steps - 1)]) / (1.0 - (double)cfg.shift_terminal);
    for (double &v : s) v = 1.0 - (1.0 - v) / scale;
    out.sigmas.resize((size_t)num_steps + 1);
    out.timesteps.resize((size_t)num_steps);
    for (int i = 0; i < num_steps; ++i) {
        out.sigmas[(size_t)i] = (float)s[(size_t)i];
        out.timesteps[(size_t)i] = (float)(s[(size_t)i] * (double)cfg.num_train_timesteps);
    }
    out.sigmas[(size_t)num_steps] = 0.0f; // the appended terminal sigma
    return out;
}

}  // namespace strix
