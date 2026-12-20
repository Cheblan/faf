#pragma once

// The Wan2.2-TI2V-5B UniPC multistep scheduler (flow branch), ported from diffusers'
// UniPCMultistepScheduler (scheduling_unipc_multistep.py) for the exact configuration the repo ships
// (scheduler/scheduler_config.json):
//   use_flow_sigmas=True, use_dynamic_shifting=False, flow_shift=5.0, final_sigmas_type="zero",
//   timestep_spacing="linspace", prediction_type="flow_prediction", predict_x0=True, solver_order=2,
//   solver_type="bh2", lower_order_final=True, num_train_timesteps=1000, shift_terminal=None.
//
// This header is host-only math (no device code); the video generator owns the denoise loop. It mirrors
// ref_wan_unipc.py (the independent numpy golden) exactly:
//   - compute_uni_pc_schedule: the flow-sigma schedule + timesteps (linspace(1, 1/1000, n+1)[:-1],
//     flow-shift 5, terminal sigma 0 appended);
//   - uni_pc_convert_model_output: flow_prediction -> x0, x0 = sample - sigma_t * model_output;
//   - uni_pc_predict: the UniP B(h) predictor (order 1/2, lower_order_final).
//
// NOTE on the model-output history: diffusers stores the CONVERTED output (x0) in its model_outputs
// ring (model_outputs[-1] = convert_model_output(...)), so the second-order D1 term differences two
// x0 predictions. ref_wan_unipc.py's predictor-only driver instead appends the RAW model output v; the
// dump tool mirrors that driver verbatim so the port is verifiably faithful to the golden. The real
// sampling loop (runtime/wan_gen) stores x0, matching diffusers.

#include <cmath>
#include <cstdint>
#include <vector>

namespace strix {

struct WanUniPCConfig {
    int64_t num_train_timesteps = 1000;
    double flow_shift = 5.0;
    int solver_order = 2;
    bool solver_bh1 = false;      // solver_type == "bh1"; the shipped config is "bh2"
    bool lower_order_final = true;
    bool predict_x0 = true;
};

struct WanUniPCSchedule {
    std::vector<double> sigmas;    // [num_steps + 1]: descending, sigmas[num_steps] == 0 (terminal)
    std::vector<double> timesteps; // [num_steps]: sigmas[i] * num_train_timesteps
};

// The schedule for `num_steps` denoise steps. Mirrors UniPCMultistepScheduler.set_timesteps on the
// use_flow_sigmas branch (no dynamic shifting, no terminal stretch): sig = linspace(1, 1/N, n+1)[:-1],
// sig <- S*sig / (1 + (S-1)*sig), a 1e-6 nudge off sigma==1, timesteps = sig*N, terminal sigma 0.
inline WanUniPCSchedule compute_uni_pc_schedule(int num_steps, const WanUniPCConfig &cfg) {
    WanUniPCSchedule out;
    if (num_steps < 1) return out;
    const double S = cfg.flow_shift;
    const double N = (double)cfg.num_train_timesteps;
    std::vector<double> sig((size_t)num_steps);
    // np.linspace(1, 1/N, num_steps + 1)[:-1]: num_steps points, denominator num_steps.
    for (int i = 0; i < num_steps; ++i) {
        const double frac = (double)i / (double)num_steps;
        sig[(size_t)i] = 1.0 + frac * (1.0 / N - 1.0);
    }
    for (double &v : sig) v = S * v / (1.0 + (S - 1.0) * v); // flow shift
    const double eps = 1e-6;
    if (std::fabs(sig[0] - 1.0) < eps) sig[0] -= eps;
    out.timesteps.resize((size_t)num_steps);
    out.sigmas.resize((size_t)num_steps + 1);
    for (int i = 0; i < num_steps; ++i) {
        out.timesteps[(size_t)i] = sig[(size_t)i] * N;
        out.sigmas[(size_t)i] = sig[(size_t)i];
    }
    out.sigmas[(size_t)num_steps] = 0.0; // final_sigmas_type="zero"
    return out;
}

// flow_prediction + predict_x0: x0 = sample - sigma_t * model_output.
inline double uni_pc_convert_model_output(double model_output, double sample, double sigma_t) {
    return sample - sigma_t * model_output;
}

// The predictor order for step `step_index` of `num_steps`, mirroring ref_wan_unipc.py's driver:
// order = min(solver_order, step_index + 1), forced to 1 on the final step when lower_order_final.
inline int uni_pc_step_order(int step_index, int num_steps, const WanUniPCConfig &cfg) {
    int order = std::min(cfg.solver_order, step_index + 1);
    if (cfg.lower_order_final && step_index >= num_steps - 1) order = 1;
    return order;
}

// One UniP B(h) predictor step. m0 is the current x0, x the current sample, sigmas the schedule,
// step_index the current step, order 1|2, model_outputs the history (newest last; indexed as
// model_outputs[size - (i + 1)] for the i-th previous entry). Returns the sample at the next step.
// All math in double to match the golden's float64.
inline double uni_pc_predict(double m0, double x, const std::vector<double> &sigmas, int step_index, int order,
                             const std::vector<double> &model_outputs, const WanUniPCConfig &cfg) {
    const double sigma_t = sigmas[(size_t)step_index + 1];
    const double sigma_s0 = sigmas[(size_t)step_index];
    const double alpha_t = 1.0 - sigma_t, st = sigma_t;
    const double alpha_s0 = 1.0 - sigma_s0, ss0 = sigma_s0;
    // lambda = log(alpha) - log(sigma); std::log(0) == -inf mirrors torch/np log(0) under errstate.
    const double lambda_t = std::log(alpha_t) - std::log(st);
    const double lambda_s0 = std::log(alpha_s0) - std::log(ss0);
    const double h = lambda_t - lambda_s0;

    std::vector<double> rks, D1s;
    for (int i = 1; i < order; ++i) {
        const double si = sigmas[(size_t)(step_index - i)];
        const double mi = model_outputs[model_outputs.size() - (size_t)(i + 1)];
        const double a_si = 1.0 - si, s_si = si;
        const double lambda_si = std::log(a_si) - std::log(s_si);
        const double rk = (lambda_si - lambda_s0) / h;
        rks.push_back(rk);
        D1s.push_back((mi - m0) / rk);
    }
    rks.push_back(1.0);

    const double hh = cfg.predict_x0 ? -h : h;
    const double h_phi_1 = std::expm1(hh);
    const double B_h = cfg.solver_bh1 ? hh : std::expm1(hh);

    // rhos_p: order==2 uses the closed form [0.5]; higher orders solve R*rhos = b (unused here since
    // solver_order == 2, but kept for fidelity). D1s has order-1 entries.
    double pred_res = 0.0;
    if (!D1s.empty()) {
        if (order == 2) {
            pred_res = 0.5 * D1s[0];
        } else {
            // Build R[i][j] = rks[j]^i and b[i] for i in 1..order, solve the (order-1) system.
            const int m = order - 1; // number of D1s / rhos_p entries
            std::vector<std::vector<double>> R((size_t)m, std::vector<double>((size_t)m, 0.0));
            std::vector<double> b((size_t)m, 0.0);
            double h_phi_k = h_phi_1 / hh - 1.0;
            double factorial_i = 1.0;
            for (int i = 1; i <= order; ++i) {
                for (int j = 0; j < m; ++j) R[(size_t)(i - 1)][(size_t)j] = std::pow(rks[(size_t)j], (double)(i - 1));
                b[(size_t)(i - 1)] = h_phi_k * factorial_i / B_h;
                factorial_i *= (double)(i + 1);
                h_phi_k = h_phi_k / hh - 1.0 / factorial_i;
            }
            // Gaussian elimination on the leading (m x m) block R[:-1,:-1] rhos = b[:-1]. Since m==order-1
            // and R has `order` rows, the system is (order-1) equations in (order-1) unknowns using the
            // first order-1 rows/cols.
            std::vector<std::vector<double>> A((size_t)m, std::vector<double>((size_t)m, 0.0));
            std::vector<double> bb((size_t)m, 0.0);
            for (int i = 0; i < m; ++i) {
                for (int j = 0; j < m; ++j) A[(size_t)i][(size_t)j] = R[(size_t)i][(size_t)j];
                bb[(size_t)i] = b[(size_t)i];
            }
            for (int c = 0; c < m; ++c) {
                int piv = c;
                for (int r = c + 1; r < m; ++r)
                    if (std::fabs(A[(size_t)r][(size_t)c]) > std::fabs(A[(size_t)piv][(size_t)c])) piv = r;
                if (piv != c) {
                    std::swap(A[(size_t)c], A[(size_t)piv]);
                    std::swap(bb[(size_t)c], bb[(size_t)piv]);
                }
                const double d = A[(size_t)c][(size_t)c];
                if (std::fabs(d) < 1e-300) continue;
                for (int r = c + 1; r < m; ++r) {
                    const double f = A[(size_t)r][(size_t)c] / d;
                    for (int k = c; k < m; ++k) A[(size_t)r][(size_t)k] -= f * A[(size_t)c][(size_t)k];
                    bb[(size_t)r] -= f * bb[(size_t)c];
                }
            }
            std::vector<double> rhos((size_t)m, 0.0);
            for (int r = m - 1; r >= 0; --r) {
                double s = bb[(size_t)r];
                for (int k = r + 1; k < m; ++k) s -= A[(size_t)r][(size_t)k] * rhos[(size_t)k];
                rhos[(size_t)r] = (std::fabs(A[(size_t)r][(size_t)r]) < 1e-300) ? 0.0 : s / A[(size_t)r][(size_t)r];
            }
            for (int j = 0; j < m; ++j) pred_res += rhos[(size_t)j] * D1s[(size_t)j];
        }
    }

    const double x_t_ = (sigma_t / sigma_s0) * x - alpha_t * h_phi_1 * m0;
    const double x_t = x_t_ - alpha_t * B_h * pred_res;
    return x_t;
}

// Solve A * rhos = b (n x n) by Gaussian elimination with partial pivoting, mirroring numpy's
// linalg.solve (LAPACK gesv). Only ever called at n == solver_order (2) for the shipped config.
inline std::vector<double> uni_pc_solve(std::vector<std::vector<double>> A, std::vector<double> b) {
    const int n = (int)b.size();
    for (int c = 0; c < n; ++c) {
        int piv = c;
        for (int r = c + 1; r < n; ++r)
            if (std::fabs(A[(size_t)r][(size_t)c]) > std::fabs(A[(size_t)piv][(size_t)c])) piv = r;
        if (piv != c) {
            std::swap(A[(size_t)c], A[(size_t)piv]);
            std::swap(b[(size_t)c], b[(size_t)piv]);
        }
        const double d = A[(size_t)c][(size_t)c];
        if (std::fabs(d) < 1e-300) continue;
        for (int r = c + 1; r < n; ++r) {
            const double f = A[(size_t)r][(size_t)c] / d;
            for (int k = c; k < n; ++k) A[(size_t)r][(size_t)k] -= f * A[(size_t)c][(size_t)k];
            b[(size_t)r] -= f * b[(size_t)c];
        }
    }
    std::vector<double> rhos((size_t)n, 0.0);
    for (int r = n - 1; r >= 0; --r) {
        double s = b[(size_t)r];
        for (int k = r + 1; k < n; ++k) s -= A[(size_t)r][(size_t)k] * rhos[(size_t)k];
        rhos[(size_t)r] = (std::fabs(A[(size_t)r][(size_t)r]) < 1e-300) ? 0.0 : s / A[(size_t)r][(size_t)r];
    }
    return rhos;
}

// One UniC B(h) corrector step. m0 is the current x0 (model_outputs[-1]); last_sample is the
// pre-predictor sample and this_sample the current one; model_t is the current x0 prediction. The
// corrector runs BEFORE the predictor and uses sigma_t = sigmas[step_index], sigma_s0 =
// sigmas[step_index-1]; the D1 taps step_index-(i+1) (one step behind the predictor). Order 1 uses
// rhos_c = [0.5]; order >= 2 solves the full order x order R*rhos = b. Returns the corrected sample.
inline double uni_pc_correct(double m0, double last_sample, double this_sample, double model_t,
                             const std::vector<double> &sigmas, int step_index, int order,
                             const std::vector<double> &model_outputs, const WanUniPCConfig &cfg) {
    const double sigma_t = sigmas[(size_t)step_index];
    const double sigma_s0 = sigmas[(size_t)(step_index - 1)];
    const double alpha_t = 1.0 - sigma_t, st = sigma_t;
    const double alpha_s0 = 1.0 - sigma_s0, ss0 = sigma_s0;
    const double lambda_t = std::log(alpha_t) - std::log(st);
    const double lambda_s0 = std::log(alpha_s0) - std::log(ss0);
    const double h = lambda_t - lambda_s0;

    std::vector<double> rks, D1s;
    for (int i = 1; i < order; ++i) {
        const double si = sigmas[(size_t)(step_index - (i + 1))];
        const double mi = model_outputs[model_outputs.size() - (size_t)(i + 1)];
        const double a_si = 1.0 - si, s_si = si;
        const double lambda_si = std::log(a_si) - std::log(s_si);
        const double rk = (lambda_si - lambda_s0) / h;
        rks.push_back(rk);
        D1s.push_back((mi - m0) / rk);
    }
    rks.push_back(1.0);

    const double hh = cfg.predict_x0 ? -h : h;
    const double h_phi_1 = std::expm1(hh);
    const double B_h = cfg.solver_bh1 ? hh : std::expm1(hh);

    std::vector<double> rhos_c;
    if (order == 1) {
        rhos_c.push_back(0.5);
    } else {
        const int m = order;
        std::vector<std::vector<double>> R((size_t)m, std::vector<double>((size_t)m, 0.0));
        std::vector<double> b((size_t)m, 0.0);
        double h_phi_k = h_phi_1 / hh - 1.0;
        double factorial_i = 1.0;
        for (int i = 1; i <= order; ++i) {
            for (int j = 0; j < m; ++j) R[(size_t)(i - 1)][(size_t)j] = std::pow(rks[(size_t)j], (double)(i - 1));
            b[(size_t)(i - 1)] = h_phi_k * factorial_i / B_h;
            factorial_i *= (double)(i + 1);
            h_phi_k = h_phi_k / hh - 1.0 / factorial_i;
        }
        rhos_c = uni_pc_solve(R, b);
    }

    double corr_res = 0.0;
    // rhos_c[:-1] (order-1 entries) contracts D1s (order-1 entries); rhos_c.back() multiplies D1_t below.
    for (size_t k = 0; k < D1s.size(); ++k) corr_res += rhos_c[(size_t)k] * D1s[(size_t)k];
    const double D1_t = model_t - m0;
    const double x_t_ = (sigma_t / sigma_s0) * last_sample - alpha_t * h_phi_1 * m0;
    (void)this_sample;
    return x_t_ - alpha_t * B_h * (corr_res + rhos_c.back() * D1_t);
}

}  // namespace strix
