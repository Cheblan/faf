// Dumps the Wan2.2 UniPC scheduler (runtime/wan_unipc.hpp) for cross-checking against the numpy
// golden ref_wan_unipc.py. Prints the flow-sigma schedule + int64 timesteps for `num_steps`, then runs
// a synthetic linear model (v = 0.3*x + 0.1) on a FIXED initial x (x[d] = 0.1*(d+1)) so the result is
// deterministic and comparable to a matching numpy driver.
//
// Two modes:
//   pred  (default) - the predictor-only driver (mirrors ref_wan_unipc.py run_predictor_only; the
//                     model-output history stores the raw v).
//   full            - the full predictor+corrector driver (mirrors ref_wan_unipc.py run_full_loop and
//                     diffusers' step(): convert -> corrector -> shift history (stores x0) -> recompute
//                     order -> predictor, tracking last_sample / lower_order_nums / this_order).
//
// Usage: dump_wan_unipc [num_steps]      (predictor-only)
//        dump_wan_unipc full [num_steps] (predictor + corrector)

#include "runtime/wan_unipc.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    std::string mode = "pred";
    int num_steps = 8;
    if (argc > 1 && std::string(argv[1]) == "full") {
        mode = "full";
        num_steps = argc > 2 ? std::atoi(argv[2]) : 8;
    } else if (argc > 1) {
        num_steps = std::atoi(argv[1]);
    }

    const strix::WanUniPCConfig cfg;
    const auto sched = strix::compute_uni_pc_schedule(num_steps, cfg);

    std::printf("num_steps=%d mode=%s\n", num_steps, mode.c_str());
    std::printf("sigmas:");
    for (double s : sched.sigmas) std::printf(" %.12g", s);
    std::printf("\n");
    std::printf("timesteps_i64:");
    for (double t : sched.timesteps) std::printf(" %lld", (long long)t); // numpy astype(int64) truncates
    std::printf("\n");

    // FIXED initial x (x[d] = 0.1*(d+1)), n=8, element-wise (the synthetic model is element-wise).
    const int n = 8;
    std::vector<double> x((size_t)n);
    for (int d = 0; d < n; ++d) x[(size_t)d] = 0.1 * (double)(d + 1);

    if (mode == "pred") {
        // Predictor-only driver: the model-output history stores the raw v (mirrors run_predictor_only).
        std::vector<std::vector<double>> hist((size_t)n);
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

    // Full predictor+corrector driver (mirrors run_full_loop / diffusers step()). The model-output
    // history stores x0; the corrector runs before the history push and uses the previous step's
    // this_order; last_sample / lower_order_nums are tracked exactly as diffusers does.
    const int SO = (int)cfg.solver_order;
    std::vector<std::vector<double>> hist((size_t)n);   // per-dim x0 history (newest last)
    std::vector<double> last_sample((size_t)n, 0.0);
    bool has_last = false;
    int lower_order_nums = 0;
    int this_order = 1;
    for (int step = 0; step < num_steps; ++step) {
        const double sigma_t = sched.sigmas[(size_t)step];
        std::vector<double> x0((size_t)n);
        for (int d = 0; d < n; ++d) {
            const double v = 0.3 * x[(size_t)d] + 0.1;
            x0[(size_t)d] = strix::uni_pc_convert_model_output(v, x[(size_t)d], sigma_t);
        }
        // Corrector: diffusers use_corrector = (step_index > 0 and last_sample is not None).
        if (step > 0 && has_last) {
            for (int d = 0; d < n; ++d) {
                x[(size_t)d] = strix::uni_pc_correct(hist[(size_t)d].back(), last_sample[(size_t)d], x[(size_t)d],
                                                     x0[(size_t)d], sched.sigmas, step, this_order, hist[(size_t)d],
                                                     cfg);
            }
        }
        // Shift the model-output ring and store the current x0 (newest last).
        for (int d = 0; d < n; ++d) {
            hist[(size_t)d].push_back(x0[(size_t)d]);
            if ((int)hist[(size_t)d].size() > SO) hist[(size_t)d].erase(hist[(size_t)d].begin());
        }
        // Recompute this_order (lower_order_final: min(solver_order, num_steps - step)).
        this_order = cfg.lower_order_final ? std::min((int)cfg.solver_order, num_steps - step) : (int)cfg.solver_order;
        this_order = std::min(this_order, lower_order_nums + 1);
        // Predictor on the (possibly corrected) sample.
        last_sample = x;
        has_last = true;
        for (int d = 0; d < n; ++d) {
            x[(size_t)d] = strix::uni_pc_predict(x0[(size_t)d], x[(size_t)d], sched.sigmas, step, this_order,
                                                 hist[(size_t)d], cfg);
        }
        if (lower_order_nums < (int)cfg.solver_order) ++lower_order_nums;
        std::printf("step %d order %d x[0]=%.10f x[-1]=%.10f\n", step, this_order, x.front(), x.back());
    }
    std::printf("final_x:");
    for (double v : x) std::printf(" %.10f", v);
    std::printf("\n");
    return 0;
}
