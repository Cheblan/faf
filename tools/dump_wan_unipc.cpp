// Dumps the Wan2.2 UniPC scheduler (runtime/wan_unipc.hpp) for cross-checking against the numpy
// golden ref_wan_unipc.py. Prints the flow-sigma schedule + int64 timesteps for `num_steps`, then runs
// the predictor-only driver (synthetic linear model v = 0.3*x + 0.1) on a FIXED initial x so the
// result is deterministic and comparable to a matching numpy driver that calls the reference's
// set_timesteps / convert_model_output / multistep_uni_p directly.
//
// Usage: dump_wan_unipc [num_steps]   (default 8)

#include "runtime/wan_unipc.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char **argv) {
    const int num_steps = argc > 1 ? std::atoi(argv[1]) : 8;
    const strix::WanUniPCConfig cfg;
    const auto sched = strix::compute_uni_pc_schedule(num_steps, cfg);

    std::printf("num_steps=%d\n", num_steps);
    std::printf("sigmas:");
    for (double s : sched.sigmas) std::printf(" %.12g", s);
    std::printf("\n");
    std::printf("timesteps_i64:");
    for (double t : sched.timesteps) std::printf(" %lld", (long long)t); // numpy astype(int64) truncates
    std::printf("\n");

    // Predictor-only driver, mirroring ref_wan_unipc.py's run_predictor_only but with a FIXED initial
    // x (x[d] = 0.1*(d+1)) so both sides start identically. n=8, element-wise (the synthetic model is
    // element-wise and so is the predictor).
    const int n = 8;
    std::vector<double> x((size_t)n);
    for (int d = 0; d < n; ++d) x[(size_t)d] = 0.1 * (double)(d + 1);
    std::vector<std::vector<double>> hist((size_t)n); // per-dim model-output history (newest last)
    for (int step = 0; step < num_steps; ++step) {
        const double sigma_t = sched.sigmas[(size_t)step];
        const int order = strix::uni_pc_step_order(step, num_steps, cfg);
        for (int d = 0; d < n; ++d) {
            const double v = 0.3 * x[(size_t)d] + 0.1;
            hist[(size_t)d].push_back(v);
            const double x0 = strix::uni_pc_convert_model_output(v, x[(size_t)d], sigma_t);
            x[(size_t)d] = strix::uni_pc_predict(x0, x[(size_t)d], sched.sigmas, step, order, hist[(size_t)d], cfg);
        }
    }
    std::printf("final_x:");
    for (double v : x) std::printf(" %.10f", v);
    std::printf("\n");
    return 0;
}
