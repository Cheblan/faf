#include "runtime/act_pca.hpp"

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "common/log.hpp"
#include "runtime/act_pca_corpus.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <string_view>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace faf {

namespace {

// Classic EISPACK Householder tridiagonalization (0-based n x n symmetric matrix z, outputs d[n], e[n], eigenvectors z).
// On exit, z is transposed into row-major eigenvectors (row i holds eigenvector i) so tql2 sweeps contiguously.
void tred2(int n, std::vector<double> &z, std::vector<double> &d, std::vector<double> &e) {
    auto at = [&](int r, int c) -> double & { return z[(size_t)r * (size_t)n + (size_t)c]; };
    for (int i = n - 1; i > 0; --i) {
        const int l = i - 1;
        double h = 0.0;
        double scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; ++k) scale += std::abs(at(i, k));
            if (scale == 0.0) {
                e[(size_t)i] = at(i, l);
            } else {
                const double inv_scale = 1.0 / scale;
                for (int k = 0; k <= l; ++k) {
                    const double v = at(i, k) * inv_scale;
                    at(i, k) = v;
                    h += v * v;
                }
                const double f = at(i, l);
                double g = (f >= 0.0) ? -std::sqrt(h) : std::sqrt(h);
                e[(size_t)i] = scale * g;
                h -= f * g;
                at(i, l) = f - g;
                const double inv_h = 1.0 / h;
                double ff = 0.0;
                for (int j = 0; j <= l; ++j) {
                    at(j, i) = at(i, j) * inv_h;
                    double g2 = 0.0;
                    const double *zj = z.data() + (size_t)j * (size_t)n;
                    const double *zi = z.data() + (size_t)i * (size_t)n;
                    for (int k = 0; k <= j; ++k) g2 += zj[k] * zi[k];
                    for (int k = j + 1; k <= l; ++k) g2 += z[(size_t)k * (size_t)n + (size_t)j] * zi[k];
                    e[(size_t)j] = g2 * inv_h;
                    ff += e[(size_t)j] * zi[j];
                }
                const double hh = ff / (h + h);
                const double *zi = z.data() + (size_t)i * (size_t)n;
                for (int j = 0; j <= l; ++j) {
                    const double f2 = zi[j];
                    const double g2 = e[(size_t)j] - hh * f2;
                    e[(size_t)j] = g2;
                    double *zj = z.data() + (size_t)j * (size_t)n;
                    for (int k = 0; k <= j; ++k) {
                        zj[k] -= (f2 * e[(size_t)k] + g2 * zi[k]);
                    }
                }
            }
        } else {
            e[(size_t)i] = at(i, l);
        }
        d[(size_t)i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;
    for (int i = 0; i < n; ++i) {
        if (d[(size_t)i] != 0.0) {
            for (int j = 0; j < i; ++j) {
                double g = 0.0;
                for (int k = 0; k < i; ++k) g += at(i, k) * at(k, j);
                for (int k = 0; k < i; ++k) at(k, j) -= g * at(k, i);
            }
        }
        d[(size_t)i] = at(i, i);
        at(i, i) = 1.0;
        for (int j = 0; j < i; ++j) {
            at(j, i) = 0.0;
            at(i, j) = 0.0;
        }
    }
    // Transpose in place so row r holds eigenvector r (contiguous inner loop in tql2).
    for (int r = 0; r < n; ++r) {
        for (int c = r + 1; c < n; ++c) {
            std::swap(at(r, c), at(c, r));
        }
    }
}

// Implicit QL eigensolver on tridiagonal (d, e) from tred2; accumulates orthogonal eigenvectors stored row-wise in z.
void tql2(int n, std::vector<double> &d, std::vector<double> &e, std::vector<double> &z) {
    for (int i = 1; i < n; ++i) e[(size_t)(i - 1)] = e[(size_t)i];
    e[(size_t)(n - 1)] = 0.0;
    for (int l = 0; l < n; ++l) {
        int iter = 0;
        for (;;) {
            int m = l;
            for (; m < n - 1; ++m) {
                const double dd = std::abs(d[(size_t)m]) + std::abs(d[(size_t)(m + 1)]);
                if (std::abs(e[(size_t)m]) + dd == dd) break;
            }
            if (m == l) break;
            FAF_CHECK(++iter <= 64, "tql2: eigenvalue failed to converge after 64 iterations at row ", l);
            double g = (d[(size_t)(l + 1)] - d[(size_t)l]) / (2.0 * e[(size_t)l]);
            double r = std::hypot(g, 1.0);
            g = d[(size_t)m] - d[(size_t)l] + e[(size_t)l] / (g + std::copysign(r, g));
            double s = 1.0, c = 1.0, p = 0.0;
            int i = m - 1;
            for (; i >= l; --i) {
                double f = s * e[(size_t)i];
                double b = c * e[(size_t)i];
                r = std::hypot(f, g);
                e[(size_t)(i + 1)] = r;
                if (r == 0.0) {
                    d[(size_t)(i + 1)] -= p;
                    e[(size_t)m] = 0.0;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[(size_t)(i + 1)] - p;
                r = (d[(size_t)i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[(size_t)(i + 1)] = g + p;
                g = c * r - b;
                double *zi = z.data() + (size_t)i * (size_t)n;
                double *zi1 = z.data() + (size_t)(i + 1) * (size_t)n;
                for (int k = 0; k < n; ++k) {
                    const double t = zi1[k];
                    zi1[k] = s * zi[k] + c * t;
                    zi[k] = c * zi[k] - s * t;
                }
            }
            if (r == 0.0 && i >= l) continue;
            d[(size_t)l] -= p;
            e[(size_t)l] = g;
            e[(size_t)m] = 0.0;
        }
    }
}

struct CacheHeader {
    char magic[4];
    uint32_t version;
    int64_t R;
    int64_t K;
    uint32_t fp_len;
    uint32_t reserved;
};

void replace_all(std::string &s, std::string_view from, std::string_view to) {
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
}

}  // namespace

std::vector<uint16_t> compute_act_pca_basis_bf16(const uint16_t *u_bf16, int64_t N, int64_t K, int64_t R) {
    FAF_CHECK(u_bf16 != nullptr && N >= 1 && K >= 1 && R >= 1 && R <= K,
                "compute_act_pca_basis_bf16: invalid args N=", N, ", K=", K, ", R=", R);

    // Full-rank uncentered, unit-normalized second moment M_x = (1 / N) * sum_t (x_t * x_t^T) / ||x_t||_2^2 in FP64.
    // Per-token normalization prevents BOS/attention-sink norm spikes from hijacking the top eigenvectors, and
    // keeping alpha = 0 (no M_W shrinkage) preserves smooth eigenvalue ordering across Q4_G64 groups.
    std::vector<float> Un((size_t)(N * K), 0.0f);
    std::vector<uint8_t> valid((size_t)N, 0);
    const unsigned hw = std::max(1u, std::min<unsigned>(16u, std::thread::hardware_concurrency()));
    {
        std::vector<std::thread> workers;
        for (unsigned t = 0; t < hw; ++t) {
            workers.emplace_back([&, t]() {
                for (int64_t i = (int64_t)t; i < N; i += (int64_t)hw) {
                    const uint16_t *sp = u_bf16 + i * K;
                    float *dp = Un.data() + i * K;
                    double n2 = 0.0;
                    for (int64_t k = 0; k < K; ++k) {
                        const float v = bf16_bits_to_f32(sp[k]);
                        n2 += (double)v * (double)v;
                    }
                    if (n2 > 1e-24 && std::isfinite(n2)) {
                        const double inv = 1.0 / std::sqrt(n2);
                        for (int64_t k = 0; k < K; ++k) dp[k] = (float)((double)bf16_bits_to_f32(sp[k]) * inv);
                        valid[(size_t)i] = 1;
                    }
                }
            });
        }
        for (auto &w : workers) w.join();
    }

    int64_t n_valid = 0;
    for (uint8_t v : valid) n_valid += v;
    FAF_CHECK(n_valid >= 1, "compute_act_pca_basis_bf16: no finite nonzero hidden states");

    // Accumulate symmetric upper/lower triangle M_x [K, K] in FP64 using row-blocked outer products in chunks.
    const int n = (int)K;
    std::vector<double> M((size_t)n * (size_t)n, 0.0);
    const double inv_n = 1.0 / (double)n_valid;
    {
        std::vector<std::thread> workers;
        constexpr int kTile = 64;
        const int n_tiles = (n + kTile - 1) / kTile;
        for (unsigned t = 0; t < hw; ++t) {
            workers.emplace_back([&, t]() {
                for (int ti = (int)t; ti < n_tiles; ti += (int)hw) {
                    const int i0 = ti * kTile;
                    const int i1 = std::min(n, i0 + kTile);
                    for (int64_t s = 0; s < N; ++s) {
                        if (!valid[(size_t)s]) continue;
                        const float *us = Un.data() + s * K;
                        for (int i = i0; i < i1; ++i) {
                            const double ui = (double)us[i];
                            double *mrow = M.data() + (size_t)i * (size_t)n;
                            for (int j = 0; j <= i; ++j) mrow[j] += ui * (double)us[j];
                        }
                    }
                    for (int i = i0; i < i1; ++i) {
                        double *mrow = M.data() + (size_t)i * (size_t)n;
                        for (int j = 0; j <= i; ++j) mrow[j] *= inv_n;
                    }
                }
            });
        }
        for (auto &w : workers) w.join();
    }
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) M[(size_t)i * (size_t)n + (size_t)j] = M[(size_t)j * (size_t)n + (size_t)i];
    }

    // When K is large and we only need the top R << K eigenvectors (e.g. R=1024, K=3072), use deterministic
    // multi-threaded subspace iteration (Halko-Martinsson-Tropp, q=4) to project M_x into an L x L symmetric matrix
    // (L = R + 64) before calling tred2/tql2. This cuts eigensolver cost by ~20x with zero external dependencies.
    const int64_t L_sub = std::min<int64_t>(K, R + 64);
    const bool use_subspace = (K > 1280 && L_sub < K);

    std::vector<double> E_f64((size_t)(R * K), 0.0);
    if (use_subspace) {
        const int L = (int)L_sub;
        auto orthonorm_rows = [&](std::vector<double> &Q) {
            // Two-pass Modified Gram-Schmidt with thread-parallel projection of remaining rows.
            for (int i = 0; i < L; ++i) {
                double *qi = Q.data() + (size_t)i * (size_t)n;
                double n2 = 0.0;
                for (int k = 0; k < n; ++k) n2 += qi[k] * qi[k];
                const double inv = (n2 > 1e-24) ? (1.0 / std::sqrt(n2)) : 0.0;
                for (int k = 0; k < n; ++k) qi[k] *= inv;
                if (i + 1 >= L) continue;
                const int rem = L - (i + 1);
                const unsigned nt = std::min<unsigned>(hw, (unsigned)std::max(1, rem / 8));
                std::vector<std::thread> ws;
                ws.reserve(nt);
                for (unsigned t = 0; t < nt; ++t) {
                    ws.emplace_back([&, t]() {
                        for (int j = i + 1 + (int)t; j < L; j += (int)nt) {
                            double *qj = Q.data() + (size_t)j * (size_t)n;
                            double d = 0.0;
                            for (int k = 0; k < n; ++k) d += qj[k] * qi[k];
                            for (int k = 0; k < n; ++k) qj[k] -= d * qi[k];
                        }
                    });
                }
                for (auto &w : ws) w.join();
            }
        };

        auto mul_QM = [&](const std::vector<double> &Q, std::vector<double> &Y) {
            // Y [L, n] = Q [L, n] * M [n, n] (M is symmetric, so reading rows of M is contiguous).
            std::vector<std::thread> ws;
            ws.reserve(hw);
            for (unsigned t = 0; t < hw; ++t) {
                ws.emplace_back([&, t]() {
                    for (int i = (int)t; i < L; i += (int)hw) {
                        const double *qi = Q.data() + (size_t)i * (size_t)n;
                        double *yi = Y.data() + (size_t)i * (size_t)n;
                        std::fill(yi, yi + n, 0.0);
                        for (int p = 0; p < n; ++p) {
                            const double qip = qi[p];
                            const double *mp = M.data() + (size_t)p * (size_t)n;
                            for (int k = 0; k < n; ++k) yi[k] += qip * mp[k];
                        }
                    }
                });
            }
            for (auto &w : ws) w.join();
        };

        // Deterministic Rademacher initialization (SplitMix64).
        std::vector<double> Q((size_t)L * (size_t)n, 0.0);
        std::vector<double> Y((size_t)L * (size_t)n, 0.0);
        uint64_t seed = 0x9E3779B97F4A7C15ULL ^ ((uint64_t)K << 32) ^ (uint64_t)R;
        auto next_u64 = [&]() {
            seed += 0x9E3779B97F4A7C15ULL;
            uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };
        for (size_t i = 0; i < Q.size(); ++i) Q[i] = (next_u64() & 1u) ? 1.0 : -1.0;
        orthonorm_rows(Q);

        constexpr int kPowerIters = 4;
        for (int it = 0; it < kPowerIters; ++it) {
            mul_QM(Q, Y);
            Q.swap(Y);
            orthonorm_rows(Q);
        }
        // Final projection B [L, L] = Q * (Q * M)^T
        mul_QM(Q, Y);
        std::vector<double> B((size_t)L * (size_t)L, 0.0);
        {
            std::vector<std::thread> ws;
            ws.reserve(hw);
            for (unsigned t = 0; t < hw; ++t) {
                ws.emplace_back([&, t]() {
                    for (int i = (int)t; i < L; i += (int)hw) {
                        const double *yi = Y.data() + (size_t)i * (size_t)n;
                        for (int j = 0; j <= i; ++j) {
                            const double *qj = Q.data() + (size_t)j * (size_t)n;
                            double s = 0.0;
                            for (int k = 0; k < n; ++k) s += yi[k] * qj[k];
                            B[(size_t)i * (size_t)L + (size_t)j] = s;
                            B[(size_t)j * (size_t)L + (size_t)i] = s;
                        }
                    }
                });
            }
            for (auto &w : ws) w.join();
        }
        std::vector<double> evals((size_t)L, 0.0), e_off((size_t)L, 0.0);
        tred2(L, B, evals, e_off);
        tql2(L, evals, e_off, B);
        std::vector<int> order((size_t)L);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return evals[(size_t)a] > evals[(size_t)b]; });

        // Lift top-R eigenvectors E_f64 [R, n] = B_top [R, L] * Q [L, n] in parallel.
        {
            std::vector<std::thread> ws;
            ws.reserve(hw);
            for (unsigned t = 0; t < hw; ++t) {
                ws.emplace_back([&, t]() {
                    for (int r = (int)t; r < (int)R; r += (int)hw) {
                        const double *br = B.data() + (size_t)order[(size_t)r] * (size_t)L;
                        double *ep = E_f64.data() + (size_t)r * (size_t)n;
                        std::fill(ep, ep + n, 0.0);
                        for (int j = 0; j < L; ++j) {
                            const double w = br[j];
                            const double *qj = Q.data() + (size_t)j * (size_t)n;
                            for (int k = 0; k < n; ++k) ep[k] += w * qj[k];
                        }
                    }
                });
            }
            for (auto &w : ws) w.join();
        }
    } else {
        std::vector<double> evals((size_t)n, 0.0), e_off((size_t)n, 0.0);
        tred2(n, M, evals, e_off);
        tql2(n, evals, e_off, M);
        std::vector<int> order((size_t)n);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return evals[(size_t)a] > evals[(size_t)b]; });
        for (int r = 0; r < (int)R && r < n; ++r) {
            std::memcpy(E_f64.data() + (size_t)r * (size_t)n, M.data() + (size_t)order[(size_t)r] * (size_t)n,
                        (size_t)n * sizeof(double));
        }
    }

    // Final Modified Gram-Schmidt cleanup + rank-deficiency padding.
    int valid_rows = 0;
    for (int r = 0; r < (int)R; ++r) {
        double *vp = E_f64.data() + (size_t)valid_rows * (size_t)K;
        if (valid_rows != r) std::memcpy(vp, E_f64.data() + (size_t)r * (size_t)K, (size_t)K * sizeof(double));
        for (int p = 0; p < valid_rows; ++p) {
            const double *prev = E_f64.data() + (size_t)p * (size_t)K;
            double dot = 0.0;
            for (int64_t k = 0; k < K; ++k) dot += vp[k] * prev[k];
            for (int64_t k = 0; k < K; ++k) vp[k] -= dot * prev[k];
        }
        double n2 = 0.0;
        for (int64_t k = 0; k < K; ++k) n2 += vp[k] * vp[k];
        if (n2 > 1e-18) {
            const double inv = 1.0 / std::sqrt(n2);
            for (int64_t k = 0; k < K; ++k) vp[k] *= inv;
            ++valid_rows;
        }
    }
    int64_t pad_k = 0;
    while (valid_rows < (int)R && pad_k < K) {
        double *vp = E_f64.data() + (size_t)valid_rows * (size_t)K;
        std::fill(vp, vp + K, 0.0);
        vp[pad_k++] = 1.0;
        for (int pass = 0; pass < 2; ++pass) {
            for (int p = 0; p < valid_rows; ++p) {
                const double *prev = E_f64.data() + (size_t)p * (size_t)K;
                double dot = 0.0;
                for (int64_t k = 0; k < K; ++k) dot += vp[k] * prev[k];
                for (int64_t k = 0; k < K; ++k) vp[k] -= dot * prev[k];
            }
        }
        double n2 = 0.0;
        for (int64_t k = 0; k < K; ++k) n2 += vp[k] * vp[k];
        if (n2 > 1e-12) {
            const double inv = 1.0 / std::sqrt(n2);
            for (int64_t k = 0; k < K; ++k) vp[k] *= inv;
            ++valid_rows;
        }
    }
    FAF_CHECK(valid_rows == R, "compute_act_pca_basis_bf16: failed to complete orthonormal basis (", valid_rows,
                " < ", R, ")");

    std::vector<uint16_t> E_bf16((size_t)(R * K));
    for (size_t i = 0; i < E_bf16.size(); ++i) E_bf16[i] = f32_to_bf16_bits((float)E_f64[i]);
    return E_bf16;
}

bool has_valid_act_pca_cache(const std::string &path, const std::string &fingerprint, int64_t R) {
    FILE *fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    CacheHeader h{};
    if (std::fread(&h, sizeof(h), 1, fp) != 1 || std::memcmp(h.magic, "SPCA", 4) != 0 || h.version != 3 ||
        h.R != R || h.K <= 0 || h.fp_len != (uint32_t)fingerprint.size()) {
        std::fclose(fp);
        return false;
    }
    std::string fbuf(h.fp_len, '\0');
    if (h.fp_len > 0 && std::fread(fbuf.data(), 1, h.fp_len, fp) != h.fp_len) {
        std::fclose(fp);
        return false;
    }
    std::fclose(fp);
    if (fbuf != fingerprint) return false;
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0 || st.st_size < 0) return false;
    const uint64_t expected =
        (uint64_t)sizeof(CacheHeader) + (uint64_t)h.fp_len + (uint64_t)h.R * (uint64_t)h.K * sizeof(uint16_t);
    return (uint64_t)st.st_size == expected;
}

bool load_act_pca_cache(const std::string &path, const std::string &fingerprint, int64_t R, int64_t K,
                        std::vector<uint16_t> &out_bf16) {
    FILE *fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        if (errno != ENOENT)
            slog(LogLevel::Warning, "startup: Act-PCA cache '%s' could not be opened: %s", path.c_str(),
                 std::strerror(errno));
        return false;
    }
    CacheHeader h{};
    if (std::fread(&h, sizeof(h), 1, fp) != 1) {
        slog(LogLevel::Warning, "startup: Act-PCA cache '%s' is truncated (header); recalibrating", path.c_str());
        std::fclose(fp);
        return false;
    }
    if (std::memcmp(h.magic, "SPCA", 4) != 0 || h.version != 3 || h.R != R || h.K != K ||
        h.fp_len != (uint32_t)fingerprint.size()) {
        std::fclose(fp);
        return false;
    }
    std::string fbuf(h.fp_len, '\0');
    if (h.fp_len > 0 && std::fread(fbuf.data(), 1, h.fp_len, fp) != h.fp_len) {
        slog(LogLevel::Warning, "startup: Act-PCA cache '%s' is truncated (fingerprint); recalibrating", path.c_str());
        std::fclose(fp);
        return false;
    }
    if (fbuf != fingerprint) {
        std::fclose(fp);
        return false;
    }
    std::vector<uint16_t> tmp((size_t)(R * K));
    if (std::fread(tmp.data(), sizeof(uint16_t), tmp.size(), fp) != tmp.size()) {
        slog(LogLevel::Warning, "startup: Act-PCA cache '%s' is truncated (basis data); recalibrating", path.c_str());
        std::fclose(fp);
        return false;
    }
    std::fclose(fp);
    out_bf16 = std::move(tmp);
    return true;
}

bool save_act_pca_cache(const std::string &path, const std::string &fingerprint, int64_t R, int64_t K,
                        const std::vector<uint16_t> &e_bf16) {
    FAF_CHECK((int64_t)e_bf16.size() == R * K, "save_act_pca_cache: size mismatch");
    const std::string tmp_path = path + ".tmp";
    FILE *fp = std::fopen(tmp_path.c_str(), "wb");
    if (!fp) {
        slog(LogLevel::Warning, "startup: failed to open Act-PCA cache '%s' for writing: %s", tmp_path.c_str(),
             std::strerror(errno));
        return false;
    }
    CacheHeader h{};
    std::memcpy(h.magic, "SPCA", 4);
    h.version = 3;
    h.R = R;
    h.K = K;
    h.fp_len = (uint32_t)fingerprint.size();
    bool ok = (std::fwrite(&h, sizeof(h), 1, fp) == 1);
    if (ok && h.fp_len > 0) ok = (std::fwrite(fingerprint.data(), 1, h.fp_len, fp) == h.fp_len);
    if (ok) ok = (std::fwrite(e_bf16.data(), sizeof(uint16_t), e_bf16.size(), fp) == e_bf16.size());
    if (ok) ok = (std::fflush(fp) == 0);
    const int close_rc = std::fclose(fp);
    if (ok && close_rc != 0) ok = false;
    if (!ok) {
        const int err = errno;
        std::remove(tmp_path.c_str());
        slog(LogLevel::Warning, "startup: failed to write Act-PCA cache '%s': %s", tmp_path.c_str(),
             std::strerror(err));
        return false;
    }
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        const int err = errno;
        std::remove(tmp_path.c_str());
        slog(LogLevel::Warning, "startup: failed to commit Act-PCA cache '%s': %s", path.c_str(), std::strerror(err));
        return false;
    }
    return true;
}

static uint64_t fnv1a_64(const void *data, size_t len) {
    const auto *p = static_cast<const unsigned char *>(data);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

std::string compute_act_pca_fingerprint(const std::string &weights_path, const std::string &model_id,
                                        const std::string &cal_tag) {
    uint64_t file_size = 0;
    uint64_t header_index_hash = 0;
    struct stat st {};
    if (::stat(weights_path.c_str(), &st) == 0) file_size = static_cast<uint64_t>(st.st_size);
    const int fd = ::open(weights_path.c_str(), O_RDONLY);
    if (fd >= 0) {
        uint8_t hdr[128]{};
        const ssize_t rd = ::read(fd, hdr, sizeof(hdr));
        if (rd == 128 && (std::memcmp(hdr, "FASTASFK", 8) == 0 || std::memcmp(hdr, "STRIXWT\0", 8) == 0)) {
            std::memcpy(&header_index_hash, hdr + 48, sizeof(uint64_t));
        }
        ::close(fd);
    }
    std::ostringstream ss;
    ss << "SPCA3|" << model_id << "|0x" << std::hex << header_index_hash << "|" << std::dec << file_size << "|"
       << cal_tag;
    const std::string desc = ss.str();
    std::string rev = desc;
    std::reverse(rev.begin(), rev.end());
    std::ostringstream out;
    out << std::hex << std::setfill('0') << std::setw(16) << fnv1a_64(desc.data(), desc.size()) << std::setw(16)
        << fnv1a_64(rev.data(), rev.size());
    return out.str();
}

std::string calibration_primary_path(const std::string &weights_path, const std::string &filename) {
    const size_t slash = weights_path.rfind('/');
    const std::string dir = (slash != std::string::npos) ? weights_path.substr(0, slash) : std::string(".");
    return dir + "/calibration/" + filename;
}

std::string calibration_fallback_path(const std::string &weights_path, const std::string &filename,
                                      const std::string &fallback_dir) {
    if (fallback_dir.empty()) return {};
    char tag[32];
    std::snprintf(tag, sizeof(tag), "%016llx", (unsigned long long)fnv1a_64(weights_path.data(), weights_path.size()));
    return fallback_dir + "/" + tag + "_" + filename;
}

bool probe_calibration_file_writable(const std::string &path, std::string &err_out) {
    err_out.clear();
    const size_t slash = path.rfind('/');
    const std::string dir = (slash != std::string::npos) ? (slash == 0 ? "/" : path.substr(0, slash)) : ".";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        err_out = "mkdir '" + dir + "': " + ec.message();
        return false;
    }
    const std::string probe = path + ".write_probe." + std::to_string((long long)::getpid());
    const int fd = ::open(probe.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd < 0) {
        err_out = "create '" + probe + "': " + std::strerror(errno);
        return false;
    }
    const char byte = 1;
    const ssize_t wr = ::write(fd, &byte, 1);
    const int wr_err = errno;
    const int cl_rc = ::close(fd);
    const int cl_err = errno;
    ::unlink(probe.c_str());
    if (wr != 1) {
        err_out = "write '" + probe + "': " + std::strerror(wr_err);
        return false;
    }
    if (cl_rc != 0) {
        err_out = "close '" + probe + "': " + std::strerror(cl_err);
        return false;
    }
    return true;
}

std::string select_writable_calibration_path(const std::string &primary_path, const std::string &fallback_path,
                                             const char *label) {
    std::string primary_err;
    if (probe_calibration_file_writable(primary_path, primary_err)) return primary_path;
    if (!fallback_path.empty()) {
        std::string fb_err;
        if (probe_calibration_file_writable(fallback_path, fb_err)) {
            slog(LogLevel::Warning,
                 "startup: %s dir is not writable (%s); persisting calibration cache to fallback '%s'",
                 label, primary_err.c_str(), fallback_path.c_str());
            return fallback_path;
        }
        FAF_CHECK(false, "startup: ", label, " cache is missing or stale and no writable cache location is available. ",
                  "Checked primary '", primary_path, "' (", primary_err, ") and fallback '", fallback_path, "' (",
                  fb_err, "). Fix: make '<weights_dir>/calibration' writable, pre-populate the cache file, or point ",
                  "CACHE_DIRECTORY / XDG_CACHE_HOME to a writable directory.");
    }
    FAF_CHECK(false, "startup: ", label, " cache is missing or stale and primary location '", primary_path,
              "' is not writable (", primary_err, "). Fix: make '<weights_dir>/calibration' writable, pre-populate ",
              "the cache file, or set CACHE_DIRECTORY / XDG_CACHE_HOME to a writable directory.");
    return {};
}

namespace {

// Render `{{TC_O}}name{{TC_ARGS}}{"k": "v", ...}{{TC_C}}` into the exact XML tool_call shape emitted by Qwen 3.8
// and Qwen 4 (serve/chat_template.cpp):
//   <tool_call>\n<function=name>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>
// Handles flat JSON objects of strings/numbers/booleans (covering all calibration corpus tool calls).
std::string parse_json_str(const std::string &s, size_t &i) {
    std::string out;
    if (i >= s.size() || s[i] != '"') return out;
    ++i;
    while (i < s.size()) {
        const char c = s[i++];
        if (c == '"') break;
        if (c == '\\' && i < s.size()) {
            const char e = s[i++];
            switch (e) {
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case '\\': out.push_back('\\'); break;
                case '"': out.push_back('"'); break;
                case '/': out.push_back('/'); break;
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return out;
}

void rewrite_qwen_tool_calls_xml(std::string &s, bool qwen4) {
    constexpr std::string_view kOpen = "{{TC_O}}";
    constexpr std::string_view kArgs = "{{TC_ARGS}}";
    constexpr std::string_view kClose = "{{TC_C}}";
    size_t pos = 0;
    while ((pos = s.find(kOpen, pos)) != std::string::npos) {
        const size_t name_start = pos + kOpen.size();
        const size_t args_tag = s.find(kArgs, name_start);
        if (args_tag == std::string::npos) break;
        const size_t json_start = args_tag + kArgs.size();
        const size_t close_tag = s.find(kClose, json_start);
        if (close_tag == std::string::npos) break;

        const std::string name = s.substr(name_start, args_tag - name_start);
        const std::string json_txt = s.substr(json_start, close_tag - json_start);

        std::string xml = "<tool_call>\n<function=" + name + ">\n";
        size_t i = json_txt.find('{');
        if (i != std::string::npos) {
            ++i;
            while (i < json_txt.size()) {
                while (i < json_txt.size() && (json_txt[i] == ' ' || json_txt[i] == '\t' || json_txt[i] == '\n' ||
                                               json_txt[i] == '\r' || json_txt[i] == ',')) {
                    ++i;
                }
                if (i >= json_txt.size() || json_txt[i] == '}') break;
                if (json_txt[i] != '"') break;
                const std::string key = parse_json_str(json_txt, i);
                while (i < json_txt.size() && json_txt[i] != ':') ++i;
                if (i < json_txt.size()) ++i;
                while (i < json_txt.size() && (json_txt[i] == ' ' || json_txt[i] == '\t' || json_txt[i] == '\n' ||
                                               json_txt[i] == '\r')) {
                    ++i;
                }
                std::string val;
                if (i < json_txt.size() && json_txt[i] == '"') {
                    val = parse_json_str(json_txt, i);
                } else {
                    const size_t v0 = i;
                    while (i < json_txt.size() && json_txt[i] != ',' && json_txt[i] != '}') ++i;
                    val = json_txt.substr(v0, i - v0);
                    while (!val.empty() && (val.back() == ' ' || val.back() == '\t' || val.back() == '\n' ||
                                            val.back() == '\r')) {
                        val.pop_back();
                    }
                }
                xml += "<parameter=" + key + ">\n" + val + "\n</parameter>\n";
            }
        }
        xml += "</function>\n</tool_call>";
        // Qwen 4 concatenates tool calls directly; Qwen 3.8 separates consecutive calls with '\n'.
        const size_t after = close_tag + kClose.size();
        if (!qwen4 && s.compare(after, kOpen.size(), kOpen) == 0) xml.push_back('\n');

        s.replace(pos, after - pos, xml);
        pos += xml.size();
    }
}

}  // namespace

std::vector<std::string> default_act_pca_calibration_docs(ActPcaTemplate tmpl) {
    const bool m5 = (tmpl == ActPcaTemplate::Mistral5);
    const bool q4 = (tmpl == ActPcaTemplate::Qwen4);
    const std::string_view sys_o = m5 ? "[SYSTEM_PROMPT]" : "<|im_start|>system\n";
    const std::string_view sys_c = m5 ? "[/SYSTEM_PROMPT]" : "<|im_end|>\n";
    const std::string_view usr_o = m5 ? "[INST]" : "<|im_start|>user\n";
    const std::string_view usr_c = m5 ? "[/INST]" : "<|im_end|>\n";
    const std::string_view ast_o = m5 ? "" : "<|im_start|>assistant\n";
    const std::string_view thk_o = m5 ? "[THINK]" : "<think>\n";
    const std::string_view thk_c = m5 ? "[/THINK]" : "\n</think>\n";
    const std::string_view tc_o = m5 ? "[TOOL_CALLS]" : "<tool_call>\n<function=";
    const std::string_view tc_args = m5 ? "[ARGS]" : ">\n";
    const std::string_view tc_c = m5 ? "" : "</function>\n</tool_call>";
    const std::string_view tr_o = m5 ? "[TOOL_RESULTS]" : "<|im_start|>user\n<tool_response>\n";
    const std::string_view tr_c = m5 ? "[/TOOL_RESULTS]" : "\n</tool_response>\n<|im_end|>\n";
    const std::string_view end = m5 ? "</s>" : "<|im_end|>\n";

    std::vector<std::string> docs;
    docs.reserve(act_pca_corpus::kCalibrationDocCount);
    for (size_t i = 0; i < act_pca_corpus::kCalibrationDocCount; ++i) {
        std::string s(act_pca_corpus::kCalibrationDocs[i]);
        if (q4) {
            // Qwen 4 emits `</think><tool_call>` directly with no newline between (serve/server_config.hpp:46).
            replace_all(s, "{{THK_C}}{{TC_O}}", "\n</think>{{TC_O}}");
        }
        if (!m5) rewrite_qwen_tool_calls_xml(s, q4);
        replace_all(s, "{{SYS_O}}", sys_o);
        replace_all(s, "{{SYS_C}}", sys_c);
        replace_all(s, "{{USR_O}}", usr_o);
        replace_all(s, "{{USR_C}}", usr_c);
        replace_all(s, "{{AST_O}}", ast_o);
        replace_all(s, "{{THK_O}}", thk_o);
        replace_all(s, "{{THK_C}}", thk_c);
        replace_all(s, "{{TC_O}}", tc_o);
        replace_all(s, "{{TC_ARGS}}", tc_args);
        replace_all(s, "{{TC_C}}", tc_c);
        replace_all(s, "{{TR_O}}", tr_o);
        replace_all(s, "{{TR_C}}", tr_c);
        replace_all(s, "{{END}}", end);
        docs.push_back(std::move(s));
    }
    return docs;
}

std::string default_act_pca_calibration_text(ActPcaTemplate tmpl) {
    std::string out;
    for (const auto &d : default_act_pca_calibration_docs(tmpl)) {
        out += d;
        out += '\n';
    }
    return out;
}

}  // namespace faf
