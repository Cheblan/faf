// Dumps the Qwen-Image-2.1 flow-match timestep schedule for cross-checking against the independent
// numpy transcription (ref_qwen_image_scheduler.py). Host-only math - no GPU, no model.
//
// Usage: dump_qwen_scheduler <num_steps> [image_seq_len]
//   image_seq_len defaults to 4096 (the 1024x1024 latent grid: 64x64). mu is derived from it via
//   calculate_shift. Prints machine-readable lines:
//     mu <value>
//     sigma <i> <value>      (i in 0..num_steps; sigma[num_steps] is the terminal 0)
//     timestep <i> <value>   (i in 0..num_steps-1)
// Values are printed with %.9g so the numpy comparison is exact to the printed precision.

#include "runtime/qwen_image_scheduler.hpp"

#include <cstdio>
#include <cstdlib>

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: dump_qwen_scheduler <num_steps> [image_seq_len]\n");
        return 1;
    }
    const int num_steps = std::atoi(argv[1]);
    const long long image_seq_len = (argc > 2) ? std::atoll(argv[2]) : 4096;
    if (num_steps < 1) {
        std::fprintf(stderr, "dump_qwen_scheduler: num_steps must be >= 1\n");
        return 1;
    }
    const strix::FlowMatchSchedulerConfig cfg; // Qwen-Image-2.1 scheduler_config.json defaults
    const float mu = strix::calculate_shift(image_seq_len, cfg);
    const strix::FlowMatchSchedule sched = strix::compute_flow_schedule(num_steps, mu, cfg);

    std::printf("num_steps %d\n", num_steps);
    std::printf("image_seq_len %lld\n", image_seq_len);
    std::printf("mu %.9g\n", (double)mu);
    for (size_t i = 0; i < sched.sigmas.size(); ++i) {
        std::printf("sigma %zu %.9g\n", i, (double)sched.sigmas[i]);
    }
    for (size_t i = 0; i < sched.timesteps.size(); ++i) {
        std::printf("timestep %zu %.9g\n", i, (double)sched.timesteps[i]);
    }
    return 0;
}
