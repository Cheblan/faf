#include "common/bf16.hpp"
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/linear_q8.hpp"
#include "kernels/logits_topk.hpp"
#include "kernels/rabitq_head.hpp"
#include "kernels/rabitq_tail_audit.hpp"
#include "runtime/act_pca.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/mistral5.hpp"
#include "runtime/qwen4exp.hpp"
#include "runtime/qwen4moe.hpp"
#include "serve/tokenizer.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace faf;
using Clock = std::chrono::steady_clock;

namespace {

volatile sig_atomic_t g_stop = 0;
void on_signal(int) { g_stop = 1; }

constexpr int kNumDomains = 7;
const char *kDomainNames[kNumDomains] = {"code", "prose", "math", "ru", "cjk", "tool_calls", "adversarial"};
constexpr int kNumCtxBuckets = 3;
const char *kCtxNames[kNumCtxBuckets] = {"ctx_lt_4k", "ctx_16k", "ctx_32k+"};
constexpr int kMaxOutlierRecords = 10000;

int ctx_bucket_of(int64_t pos) {
    if (pos < 4096) return 0;
    if (pos < 24576) return 1;
    return 2;
}

double read_mem_available_gib() {
    std::ifstream f("/proc/meminfo");
    std::string key, unit;
    uint64_t val = 0;
    while (f >> key >> val >> unit) {
        if (key == "MemAvailable:") return static_cast<double>(val) / (1024.0 * 1024.0);
    }
    return -1.0;
}

double read_gpu_temp_c() {
    std::error_code ec;
    for (const auto &ent : fs::directory_iterator("/sys/class/drm", ec)) {
        const auto name = ent.path().filename().string();
        if (name.rfind("card", 0) != 0) continue;
        fs::path hw = ent.path() / "device" / "hwmon";
        if (!fs::exists(hw, ec)) continue;
        for (const auto &h : fs::directory_iterator(hw, ec)) {
            fs::path t1 = h.path() / "temp1_input";
            if (!fs::exists(t1, ec)) continue;
            std::ifstream tf(t1);
            int64_t mc = 0;
            if (tf >> mc) return static_cast<double>(mc) / 1000.0;
        }
    }
    return -1.0;
}

struct Accum {
    uint64_t hist_pos[kernels::kAuditStages][kernels::kAuditHistBins] = {};
    uint64_t underflow_pos[kernels::kAuditStages] = {};
    uint64_t overflow_pos[kernels::kAuditStages] = {};
    uint64_t nonfinite_pos[kernels::kAuditStages] = {};
    uint64_t hist_abs[kernels::kAuditStages][kernels::kAuditHistBins] = {};
    uint64_t overflow_abs[kernels::kAuditStages] = {};
    uint64_t hist_rowmax[kernels::kAuditStages][kernels::kAuditHistBins] = {};
    uint64_t rowmax_under[kernels::kAuditStages] = {};
    uint64_t rowmax_over[kernels::kAuditStages] = {};
    uint64_t argmax_miss[kernels::kAuditStages][kernels::kAuditZCount] = {};
    uint64_t topk_miss[kernels::kAuditStages][kernels::kAuditZCount][kernels::kAuditTopKs] = {};
    uint64_t minp005_miss[kernels::kAuditStages][kernels::kAuditZCount] = {};
    uint64_t minp05_miss[kernels::kAuditStages][kernels::kAuditZCount] = {};
    uint64_t topp95_miss[kernels::kAuditStages][kernels::kAuditZCount] = {};
    uint64_t sub_hi_cs_violations = 0;
    uint64_t pairs[kernels::kAuditStages] = {};
    uint64_t rows = 0;
    uint64_t nan_inf_rows = 0;
    uint64_t fallback_rows = 0;
    double mom_s1[kernels::kAuditStages] = {};
    double mom_s2[kernels::kAuditStages] = {};
    double mom_s3[kernels::kAuditStages] = {};
    double mom_s4[kernels::kAuditStages] = {};
    double min_z[kernels::kAuditStages] = {1e30, 1e30, 1e30};
    double max_z[kernels::kAuditStages] = {-1e30, -1e30, -1e30};

    void add(const kernels::AuditBatchCounters &b) {
        for (int s = 0; s < kernels::kAuditStages; ++s) {
            for (int i = 0; i < kernels::kAuditHistBins; ++i) {
                hist_pos[s][i] += b.hist_pos[s][i];
                hist_abs[s][i] += b.hist_abs[s][i];
                hist_rowmax[s][i] += b.hist_rowmax[s][i];
            }
            underflow_pos[s] += b.underflow_pos[s];
            overflow_pos[s] += b.overflow_pos[s];
            nonfinite_pos[s] += b.nonfinite_pos[s];
            overflow_abs[s] += b.overflow_abs[s];
            rowmax_under[s] += b.rowmax_under[s];
            rowmax_over[s] += b.rowmax_over[s];
            for (int zi = 0; zi < kernels::kAuditZCount; ++zi) {
                argmax_miss[s][zi] += b.argmax_miss[s][zi];
                minp005_miss[s][zi] += b.minp005_miss[s][zi];
                minp05_miss[s][zi] += b.minp05_miss[s][zi];
                topp95_miss[s][zi] += b.topp95_miss[s][zi];
                for (int ki = 0; ki < kernels::kAuditTopKs; ++ki) topk_miss[s][zi][ki] += b.topk_miss[s][zi][ki];
            }
            pairs[s] += b.pairs_evaluated[s];
            mom_s1[s] += b.mom_s1[s];
            mom_s2[s] += b.mom_s2[s];
            mom_s3[s] += b.mom_s3[s];
            mom_s4[s] += b.mom_s4[s];
            if (b.min_z[s] < min_z[s]) min_z[s] = b.min_z[s];
            if (b.max_z[s] > max_z[s]) max_z[s] = b.max_z[s];
        }
        sub_hi_cs_violations += b.sub_hi_cs_violations;
        rows += b.rows_evaluated;
        nan_inf_rows += b.nan_inf_rows;
        fallback_rows += b.fallback_rows;
    }
};

struct StageStats {
    double mean = 0, var = 0, skew = 0, kurt = 0, min_v = 0, max_v = 0;
};

StageStats compute_stats(const Accum &a, int s) {
    StageStats st;
    if (a.pairs[s] == 0) return st;
    const double n = static_cast<double>(a.pairs[s]);
    const double m = a.mom_s1[s] / n;
    const double m2 = a.mom_s2[s] / n;
    const double m3 = a.mom_s3[s] / n;
    const double m4 = a.mom_s4[s] / n;
    const double v = std::max(0.0, m2 - m * m);
    st.mean = m;
    st.var = v;
    if (v > 1e-18) {
        const double sd = std::sqrt(v);
        const double c3 = m3 - 3.0 * m * m2 + 2.0 * m * m * m;
        const double c4 = m4 - 4.0 * m * m3 + 6.0 * m * m * m2 - 3.0 * m * m * m * m;
        st.skew = c3 / (sd * sd * sd);
        st.kurt = c4 / (v * v);
    }
    st.min_v = (a.min_z[s] < 1e29) ? a.min_z[s] : 0.0;
    st.max_v = (a.max_z[s] > -1e29) ? a.max_z[s] : 0.0;
    return st;
}

std::string resolve_act_pca_fp(const std::string &weights, const std::string &model_id, ActPcaTemplate tmpl) {
    const auto cal_docs = default_act_pca_calibration_docs(tmpl);
    uint64_t cal_hash = 14695981039346656037ULL;
    for (const auto &d : cal_docs) {
        for (unsigned char c : d) { cal_hash ^= c; cal_hash *= 1099511628211ULL; }
        cal_hash ^= 0xFFu;
        cal_hash *= 1099511628211ULL;
    }
    const char *tn = (tmpl == ActPcaTemplate::Qwen4) ? "qwen4" : (tmpl == ActPcaTemplate::Mistral5 ? "mistral5" : "qwen38");
    char tag[64];
    std::snprintf(tag, sizeof(tag), "act_pca_r1024_v3_%s_%016llx", tn, (unsigned long long)cal_hash);
    return compute_act_pca_fingerprint(weights, model_id, tag);
}

std::string json_esc(const std::string &s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if (c == '\n') o += "\\n";
        else o += c;
    }
    return o;
}

void write_atomic(const fs::path &p, const std::string &data) {
    fs::path tmp = p;
    tmp += ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        f.write(data.data(), static_cast<std::streamsize>(data.size()));
    }
    fs::rename(tmp, p);
}

void write_hist_csv(const fs::path &p, const uint64_t *pos, uint64_t under, uint64_t over, uint64_t nf,
                    const uint64_t *absh, uint64_t absover) {
    std::ostringstream ss;
    ss << "bin_lo,bin_hi,count_pos,count_abs\n";
    for (int i = 0; i < kernels::kAuditHistBins; ++i) {
        ss << std::fixed << std::setprecision(2) << (i * kernels::kAuditBinWidth) << ","
           << ((i + 1) * kernels::kAuditBinWidth) << "," << pos[i] << "," << (absh ? absh[i] : 0ull) << "\n";
    }
    ss << "underflow,0.00," << under << ",0\n";
    ss << "overflow,inf," << over << "," << absover << "\n";
    ss << "nonfinite,nan," << nf << ",0\n";
    write_atomic(p, ss.str());
}

void append_accum_json(std::ostringstream &ss, const Accum &a, int64_t P, int64_t K) {
    ss << "{\"rows\":" << a.rows << ",\"nan_inf_rows\":" << a.nan_inf_rows
       << ",\"fallback_rows\":" << a.fallback_rows
       << ",\"sub_hi_cs_violations\":" << a.sub_hi_cs_violations << ",\"stages\":{";
    bool first = true;
    for (int s = 0; s < kernels::kAuditStages; ++s) {
        if (s == 1 && P >= K) continue;
        if (!first) ss << ",";
        first = false;
        const auto st = compute_stats(a, s);
        ss << "\"s" << s << "\":{\"pairs\":" << a.pairs[s]
           << ",\"mean_z\":" << std::setprecision(8) << st.mean
           << ",\"var_z\":" << st.var << ",\"skew_z\":" << st.skew
           << ",\"kurt_z\":" << st.kurt << ",\"min_z\":" << st.min_v
           << ",\"max_z\":" << st.max_v
           << ",\"overflow_pos\":" << a.overflow_pos[s]
           << ",\"nonfinite_pos\":" << a.nonfinite_pos[s]
           << ",\"z85_argmax_miss\":" << a.argmax_miss[s][kernels::kAuditZCount - 1]
           << ",\"z85_topk1_miss\":" << a.topk_miss[s][kernels::kAuditZCount - 1][0]
           << ",\"z85_topk20_miss\":" << a.topk_miss[s][kernels::kAuditZCount - 1][1]
           << ",\"z85_topk40_miss\":" << a.topk_miss[s][kernels::kAuditZCount - 1][2]
           << ",\"z85_topk64_miss\":" << a.topk_miss[s][kernels::kAuditZCount - 1][3]
           << ",\"z85_minp005_miss\":" << a.minp005_miss[s][kernels::kAuditZCount - 1]
           << ",\"z85_minp05_miss\":" << a.minp05_miss[s][kernels::kAuditZCount - 1]
           << ",\"z85_topp95_miss\":" << a.topp95_miss[s][kernels::kAuditZCount - 1]
           << ",\"miss_by_z\":{";
        for (int zi = 0; zi < kernels::kAuditZCount; ++zi) {
            if (zi) ss << ",";
            ss << "\"" << std::fixed << std::setprecision(1) << kernels::kAuditZThrs[zi] << "\":{\"argmax\":"
               << a.argmax_miss[s][zi] << ",\"top20\":" << a.topk_miss[s][zi][1]
               << ",\"top40\":" << a.topk_miss[s][zi][2] << ",\"top64\":" << a.topk_miss[s][zi][3]
               << ",\"minp005\":" << a.minp005_miss[s][zi] << ",\"minp05\":" << a.minp05_miss[s][zi]
               << ",\"topp95\":" << a.topp95_miss[s][zi] << "}";
        }
        ss << "}}";
    }
    ss << "}}";
}

void write_quantiles(std::ostringstream &ss, const std::vector<int32_t> &v_in) {
    if (v_in.empty()) { ss << "{\"p50\":0,\"p95\":0,\"p99\":0,\"max\":0}"; return; }
    std::vector<int32_t> v = v_in;
    std::sort(v.begin(), v.end());
    auto q = [&](double p) {
        size_t i = static_cast<size_t>(p * static_cast<double>(v.size() - 1));
        return v[i];
    };
    ss << "{\"p50\":" << q(0.50) << ",\"p95\":" << q(0.95) << ",\"p99\":" << q(0.99) << ",\"max\":" << v.back() << "}";
}

void compute_row_refs_host(const float *logits, int64_t N, int64_t T, int64_t n_valid, float T_eff,
                           std::vector<kernels::AuditRowRef> &refs) {
    refs.resize(static_cast<size_t>(T));
    const float inv_T = 1.0f / std::max(T_eff, 0.01f);
    std::vector<std::thread> threads;
    const int n_th = static_cast<int>(std::min<int64_t>(T, 8));
    auto work = [&](int tid) {
        std::vector<float> tmp(static_cast<size_t>(n_valid));
        for (int64_t t = tid; t < T; t += n_th) {
            const float *row = logits + t * N;
            float vmax = -std::numeric_limits<float>::infinity();
            int32_t amid = 0;
            for (int64_t i = 0; i < n_valid; ++i) {
                const float v = row[i];
                tmp[static_cast<size_t>(i)] = v;
                if (v > vmax) { vmax = v; amid = static_cast<int32_t>(i); }
            }
            const int64_t kmax = std::min<int64_t>(64, n_valid);
            std::partial_sort(tmp.begin(), tmp.begin() + kmax, tmp.end(), std::greater<float>());
            kernels::AuditRowRef r{};
            r.argmax_id = amid;
            r.v_max = vmax;
            FAF_CHECK(row[amid] == vmax, "compute_row_refs_host argmax mismatch t=", t, " amid=", amid);
            for (int ki = 0; ki < kernels::kAuditTopKs; ++ki) {
                const int idx = std::min<int>(kernels::kAuditTopKVals[ki] - 1, static_cast<int>(n_valid) - 1);
                r.v_topk[ki] = tmp[static_cast<size_t>(idx)];
            }
            r.cutoff_minp005 = vmax + T_eff * std::log(0.005f);
            r.cutoff_minp05 = vmax + T_eff * std::log(0.05f);
            double zsum = 0.0;
            for (int64_t i = 0; i < n_valid; ++i) {
                const float v = row[i];
                if (std::isfinite(v)) zsum += std::exp(static_cast<double>(v - vmax) * static_cast<double>(inv_T));
            }
            double target = 0.95 * zsum, csum = 0.0;
            float cut_p = tmp[static_cast<size_t>(kmax - 1)];
            bool found = false;
            for (int64_t i = 0; i < kmax; ++i) {
                csum += std::exp(static_cast<double>(tmp[static_cast<size_t>(i)] - vmax) * static_cast<double>(inv_T));
                if (csum >= target) { cut_p = tmp[static_cast<size_t>(i)]; found = true; break; }
            }
            if (!found && n_valid > kmax) {
                std::sort(tmp.begin() + kmax, tmp.end(), std::greater<float>());
                for (int64_t i = kmax; i < n_valid; ++i) {
                    csum += std::exp(static_cast<double>(tmp[static_cast<size_t>(i)] - vmax) * static_cast<double>(inv_T));
                    if (csum >= target) { cut_p = tmp[static_cast<size_t>(i)]; break; }
                }
            }
            r.cutoff_topp95 = cut_p;
            refs[static_cast<size_t>(t)] = r;
        }
    };
    for (int i = 0; i < n_th; ++i) threads.emplace_back(work, i);
    for (auto &th : threads) th.join();
}

double cpu_fp64_q8_dot(const std::vector<uint8_t> &q_row, const std::vector<uint16_t> &s_row,
                       const std::vector<uint16_t> &m_row, const std::vector<uint16_t> &x_bf16,
                       int64_t K, int64_t G) {
    double acc = 0.0;
    for (int64_t k = 0; k < K; ++k) {
        const int64_t g = k / G;
        const double wv = static_cast<double>(q_row[static_cast<size_t>(k)]) * bf16_bits_to_f32(s_row[static_cast<size_t>(g)]) +
                          bf16_bits_to_f32(m_row[static_cast<size_t>(g)]);
        acc += wv * static_cast<double>(bf16_bits_to_f32(x_bf16[static_cast<size_t>(k)]));
    }
    return acc;
}


int32_t sample_next_tok(const float *logits, int64_t n_valid, float temp, int top_k, float min_p, std::mt19937_64 &rng) {
    if (temp <= 0.0f) {
        int32_t best = 0;
        for (int64_t i = 1; i < n_valid; ++i) if (logits[i] > logits[best]) best = static_cast<int32_t>(i);
        return best;
    }
    float vmax = -std::numeric_limits<float>::infinity();
    for (int64_t i = 0; i < n_valid; ++i) if (logits[i] > vmax) vmax = logits[i];
    const float min_cut = (min_p > 0.0f) ? (vmax + temp * std::log(min_p)) : -std::numeric_limits<float>::infinity();
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(256);
    for (int64_t i = 0; i < n_valid; ++i) {
        const float v = logits[i];
        if (std::isfinite(v) && v >= min_cut) cand.push_back({v, static_cast<int32_t>(i)});
    }
    if (cand.empty()) return 0;
    if (top_k > 0 && static_cast<int64_t>(cand.size()) > top_k) {
        std::partial_sort(cand.begin(), cand.begin() + top_k, cand.end(),
                          [](const auto &a, const auto &b) { return a.first > b.first; });
        cand.resize(static_cast<size_t>(top_k));
    }
    double z = 0.0;
    std::vector<double> probs(cand.size());
    for (size_t i = 0; i < cand.size(); ++i) {
        probs[i] = std::exp(static_cast<double>(cand[i].first - vmax) / static_cast<double>(temp));
        z += probs[i];
    }
    if (!(z > 0.0) || !std::isfinite(z)) return cand[0].second;
    std::uniform_real_distribution<double> uni(0.0, z);
    double r = uni(rng), acc = 0.0;
    for (size_t i = 0; i < cand.size(); ++i) {
        acc += probs[i];
        if (acc >= r) return cand[i].second;
    }
    return cand.back().second;
}

std::string make_domain_text(int domain, uint64_t seed, int target_chars) {
    static const char *kCode =
        "template <int KS> __global__ void kernel(const uint16_t *__restrict__ x, const uint8_t *q, float *out, int K) {\n"
        "  float acc = 0.0f; for (int k = threadIdx.x; k < K; k += 256) acc = fmaf(float(q[k]), float(x[k]), acc);\n"
        "  out[blockIdx.x] = acc; }\n"
        "fn solve<T: Ord + Copy>(xs: &mut [T]) -> Option<T> { xs.sort_unstable(); xs.get(xs.len()/2).copied() }\n"
        "diff --git a/src/head.cpp b/src/head.cpp\n@@ -12,4 +12,5 @@\n+  if (!std::isfinite(v)) return false;\n"
        "def verify_bound(est: float, sigma: float, z: float = 8.5) -> bool:\n"
        "    return abs(est) <= z * max(sigma, 1e-12)\n"
        "{\"op\":\"replace\",\"path\":\"/cfg/z\",\"value\":8.5,\"checks\":[0,1,2,3,42,1024]}\n";
    static const char *kProse =
        "In unified-memory architectures, output-head bandwidth dominates single-stream decode latency whenever the "
        "vocabulary exceeds two hundred thousand tokens. By rotating weights orthogonally into an isotropic frame, "
        "one-bit sign quantization and nested two-bit magnitude refinement eliminate nearly all candidate rows while "
        "preserving exact integer-quantized scoring on survivors. Long technical essays exercise rare conjunctions, "
        "named entities, numerals, punctuation boundaries, and discourse shifts across extended context windows.\n";
    static const char *kMath =
        "Theorem. Let $v \\in \\mathbb{S}^{K-1}$ and let $Q = H D_3 P_2 H D_2 P_1 H D_1$ be a 3-round randomized "
        "Walsh-Hadamard transform with Rademacher signs $D_r$. For any fixed $x \\perp \\mu$ with residual "
        "$x_\\perp = (I - E^\\top E)x$, the estimator $\\hat{y} = c_{\\mathrm{hi}} \\cdot (Ex) + f \\langle c, x_\\perp \\rangle$ "
        "satisfies $\\Pr[y - \\hat{y} > z \\sigma] \\le \\exp(-z^2/2)$ where $\\sigma = \\|e\\|_2 \\|x_\\perp\\|_2 / \\sqrt{K-1}$. "
        "Proof. Expand $\\sum_{k=1}^K e_k (Qx)_k$ and apply Hoeffding/sub-Gaussian concentration. $\\square$\n";
    static const char *kRu =
        "Архитектура объединённой памяти Strix Halo позволяет удерживать полную таблицу экспертов и квантованную "
        "головку модели в одной области LPDDR5X без копирования через шину PCIe. Проверка статистического хвоста "
        "ошибки проводится на длинных русских текстах, технических описаниях, смешанных фрагментах кода и редких "
        "морфологических формах с числами 12345, 98.76% и формулами x_⊥ = x - E^T(Ex).\n";
    static const char *kCjk =
        "統合メモリ上の大規模言語モデル推論では、出力層（LM head）の帯域幅が1トークンあたりの生成速度を支配する。"
        "中文长上下文测试：在子空间去相关与正交旋转量化框架下，必须同时验证日语、简体中文、繁體中文与韩语混合输入。"
        "한국어 혼합 입력 검증: 긴 문맥 32K~64K 구간에서 주의 싱크(attention sink)와 큰 노름 벡터의 꼬리 분포를 확인한다.\n";
    static const char *kTools =
        "<tool_call>{\"name\":\"shell_exec\",\"arguments\":{\"cmd\":\"git diff --stat HEAD~1 && cmake --build build/prod\","
        "\"timeout\":120}}</tool_call>\n"
        "<tool_call>{\"name\":\"edit_file\",\"arguments\":{\"path\":\"runtime/mistral5.cpp\",\"old\":\"!lora\",\"new\":"
        "\"!lora && act == Act::BF16\"}}</tool_call>\n"
        "Parallel abstention check: do not invoke delete_database when the user only requested read-only diagnostics. "
        "Return JSON {\"status\":\"ok\",\"matched\":true,\"items\":[{\"id\":\"E11\",\"score\":0.994}]}.\n";
    const char *base[6] = {kCode, kProse, kMath, kRu, kCjk, kTools};

    std::mt19937_64 rng(seed ^ (static_cast<uint64_t>(domain) * 0x9e3779b97f4a7c15ull));
    std::string out;
    out.reserve(static_cast<size_t>(target_chars + 256));
    if (domain == 6) {
        const char *b64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=";
        const int mode = static_cast<int>(rng() % 4);
        while (static_cast<int>(out.size()) < target_chars) {
            if (mode == 0) {
                const std::string rep = (rng() & 1) ? "AAAAAAAA" : "0xDEADBEEF ";
                for (int i = 0; i < 16; ++i) out += rep;
            } else if (mode == 1) {
                for (int i = 0; i < 76; ++i) out += b64[rng() % 65];
                out += '\n';
            } else if (mode == 2) {
                for (int i = 0; i < 64; ++i) out += static_cast<char>(33 + (rng() % 93));
                out += ' ';
            } else {
                out += std::to_string(rng()) + "." + std::to_string(rng() % 1000000) + "e" +
                       std::to_string(static_cast<int>(rng() % 40) - 20) + " ";
            }
        }
        return out;
    }
    while (static_cast<int>(out.size()) < target_chars) {
        out += "[seq=" + std::to_string(rng() % 999999) + " val=" + std::to_string((rng() % 10000) / 100.0) + "] ";
        out += base[domain];
    }
    return out;
}

struct Config {
    std::string model;
    std::string weights;
    std::string ngram;
    std::string tokenizer;
    std::string out_dir;
    double hours = 7.0;
    uint64_t min_rows = 500000;
    int batch_t = 32;
    bool skip_bitid = false;
    uint64_t max_batches = 0;
};

Config parse_args(int argc, char **argv) {
    Config c;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&]() { FAF_CHECK(i + 1 < argc, "missing value for ", a); return std::string(argv[++i]); };
        if (a == "--model") c.model = need();
        else if (a == "--weights") c.weights = need();
        else if (a == "--ngram") c.ngram = need();
        else if (a == "--tokenizer") c.tokenizer = need();
        else if (a == "--out-dir") c.out_dir = need();
        else if (a == "--hours") c.hours = std::stod(need());
        else if (a == "--min-rows") c.min_rows = std::stoull(need());
        else if (a == "--batch-t") c.batch_t = std::stoi(need());
        else if (a == "--skip-bitid-precheck") c.skip_bitid = true;
        else if (a == "--max-batches") c.max_batches = std::stoull(need());
        else FAF_FAIL("unknown arg: ", a);
    }
    FAF_CHECK(!c.model.empty() && !c.weights.empty() && !c.out_dir.empty(),
              "usage: audit_rabitq_tail --model mistral5|qwen4moe|qwen4exp --weights PATH --out-dir DIR");
    c.batch_t = std::clamp(c.batch_t, 1, kernels::kAuditMaxBatchT);
    fs::path wp(c.weights);
    if (fs::is_directory(wp)) {
        if (c.model == "mistral5") c.weights = (wp / "weights_speedy_ht4.faf").string();
        else if (c.model == "qwen4moe") c.weights = (wp / "weights_speedy.faf").string();
        else c.weights = (wp / "weights.faf").string();
        if (c.tokenizer.empty()) {
            c.tokenizer = (c.model == "mistral5") ? (wp / "tekken.json").string() : (wp / "tokenizer.json").string();
        }
        if (c.ngram.empty() && c.model != "mistral5") c.ngram = (wp / "ngram.table").string();
    } else {
        fs::path dir = wp.parent_path();
        if (c.tokenizer.empty()) {
            c.tokenizer = (c.model == "mistral5") ? (dir / "tekken.json").string() : (dir / "tokenizer.json").string();
        }
        if (c.ngram.empty() && c.model != "mistral5") c.ngram = (dir / "ngram.table").string();
    }
    return c;
}

template <typename Runner>
int run_audit(const Config &cfg, Runner &r) {
    fs::create_directories(cfg.out_dir);
    const fs::path out_dir(cfg.out_dir);
    const fs::path outliers_path = out_dir / "outliers.jsonl";
    std::ofstream outliers_f(outliers_path, std::ios::out | std::ios::trunc);
    int64_t outliers_written = 0;

    const auto &rq = r.rabitq_head();
    const auto &w_q8 = r.lm_head_q8();
    const int64_t N = rq.N, K = rq.K, P = rq.P;
    const int64_t n_valid = r.n_valid();
    hipStream_t stream = r.stream();

    std::cout << "[audit] model=" << cfg.model << " N=" << N << " n_valid=" << n_valid
              << " K=" << K << " P=" << P << " sub_R=" << rq.sub_R << " sub_hi=" << rq.sub_hi
              << " sub_lo=" << rq.sub_lo << " x_bits=" << rq.x_bits << " z=" << rq.z
              << " seed=0x" << std::hex << rq.seed << std::dec << std::endl;

    kernels::AuditStageState st;
    kernels::audit_init_state(st, rq, w_q8, cfg.batch_t, stream);

    {
        auto ids = r.encode("Theorem: verify orthogonal rotation norm preservation. int main() { return 0; }");
        if (ids.size() < 4) ids.resize(4, 1);
        r.reset();
        auto h_bf16 = r.capture_chunk_bf16(ids);
        const int64_t T0 = std::min<int64_t>(4, static_cast<int64_t>(h_bf16.size()) / K);
        DeviceBuffer<uint16_t> d_x = DeviceBuffer<uint16_t>::from_host(
            std::vector<uint16_t>(h_bf16.begin(), h_bf16.begin() + T0 * K), "selftest_x");
        DeviceBuffer<float> d_ref(static_cast<size_t>(T0 * N), "selftest_ref");
        kernels::linear_q8(d_x.get(), w_q8, d_ref.get(), T0, kernels::Act::BF16, kernels::Act::F32, stream);
        kernels::audit_compute_true_logits(st, d_x.get(), w_q8, T0, n_valid, stream);
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "selftest sync");
        std::vector<float> v_ref(static_cast<size_t>(T0 * N)), v_aud(static_cast<size_t>(T0 * N));
        FAF_HIP_CHECK(hipMemcpy(v_ref.data(), d_ref.get(), v_ref.size() * 4, hipMemcpyDeviceToHost), "selftest d2h1");
        FAF_HIP_CHECK(hipMemcpy(v_aud.data(), st.true_logits.get(), v_aud.size() * 4, hipMemcpyDeviceToHost), "selftest d2h2");
        uint64_t diff_bits = 0;
        double max_abs = 0.0;
        for (int64_t t = 0; t < T0; ++t) {
            for (int64_t i = 0; i < n_valid; ++i) {
                float a = v_ref[static_cast<size_t>(t * N + i)], b = v_aud[static_cast<size_t>(t * N + i)];
                if (std::memcmp(&a, &b, 4) != 0) ++diff_bits;
                max_abs = std::max(max_abs, std::fabs(static_cast<double>(a) - static_cast<double>(b)));
            }
        }
        std::cout << "[selftest] exact_q8 vs linear_q8: diff_bits=" << diff_bits << " max_abs=" << max_abs << std::endl;
        FAF_CHECK(max_abs <= 1e-4, "selftest exact_q8 mismatch: max_abs=", max_abs);
    }

    if (!cfg.skip_bitid) {
        std::cout << "[bitid] Running cold T=0.0 argmax Bit-ID precheck across short/CJK/14K/32K prompts..." << std::endl;
        int bitid_checked = 0, bitid_mismatch = 0;
        const std::vector<std::pair<std::string, int>> cases = {
            {"P1_prose", 256}, {"P2_code", 256}, {"P3_math", 256}, {"P4_ru", 256},
            {"P5_cjk", 256}, {"P6_tools", 256}, {"CJK_long", 4096}, {"CTX_14K", 56000}, {"CTX_32K", 128000}
        };
        for (size_t ci = 0; ci < cases.size(); ++ci) {
            const std::string text = make_domain_text(static_cast<int>(ci % 6), 777 + ci, cases[ci].second);
            auto ids = r.encode(text);
            if (ids.size() > 33000) ids.resize(33000);
            r.reset();
            std::vector<uint16_t> h_bf16;
            for (size_t boff = 0; boff < ids.size(); boff += 4096) {
                const size_t bcnt = std::min<size_t>(4096, ids.size() - boff);
                std::vector<int32_t> bchunk(ids.begin() + static_cast<ptrdiff_t>(boff),
                                            ids.begin() + static_cast<ptrdiff_t>(boff + bcnt));
                h_bf16 = r.capture_chunk_bf16(bchunk);
            }
            const int64_t nr = static_cast<int64_t>(h_bf16.size()) / K;
            if (nr == 0) continue;
            std::vector<uint16_t> last_row(h_bf16.end() - K, h_bf16.end());
            DeviceBuffer<uint16_t> d_last = DeviceBuffer<uint16_t>::from_host(last_row, "bitid_x");
            kernels::audit_compute_true_logits(st, d_last.get(), w_q8, 1, n_valid, stream);
            const size_t ws_b = kernels::rabitq_workspace_bytes(1, rq.N_pad, K, rq.x_bits,
                kernels::kRabitqDefaultSurv0Cap, kernels::kRabitqDefaultSurv1Cap,
                kernels::kRabitqDefaultSurv2Cap, rq.sub_R, rq.sub_lo);
            DeviceBuffer<uint8_t> d_ws(ws_b, "bitid_ws");
            DeviceBuffer<kernels::LogitCand> d_cd(kernels::kLogitCands, "bitid_cd");
            DeviceBuffer<uint32_t> d_nan(1, "bitid_nan");
            DeviceBuffer<float> d_um(1, "bitid_um");
            kernels::rabitq_head_forward(d_last.get(), rq, w_q8, 1, n_valid, 1, 0.0f, nullptr, nullptr, nullptr,
                                         nullptr, nullptr, d_cd.get(), d_nan.get(), nullptr, d_ws.get(), ws_b, stream,
                                         d_um.get());
            std::vector<float> full(static_cast<size_t>(n_valid));
            kernels::LogitCand c0{};
            float um = 0.0f;
            FAF_HIP_CHECK(hipMemcpyAsync(full.data(), st.true_logits.get(), full.size() * 4, hipMemcpyDeviceToHost, stream), "bitid full");
            FAF_HIP_CHECK(hipMemcpyAsync(&c0, d_cd.get(), sizeof(c0), hipMemcpyDeviceToHost, stream), "bitid c0");
            FAF_HIP_CHECK(hipMemcpyAsync(&um, d_um.get(), 4, hipMemcpyDeviceToHost, stream), "bitid um");
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "bitid sync");
            int32_t best = 0;
            for (int64_t i = 1; i < n_valid; ++i) if (full[static_cast<size_t>(i)] > full[static_cast<size_t>(best)]) best = static_cast<int32_t>(i);
            ++bitid_checked;
            if (std::isinf(um) && um > 0.0f) {
                std::cout << "[bitid] " << cases[ci].first << " fallback(u_miss=+inf) len=" << ids.size() << std::endl;
            } else if (c0.id != best) {
                ++bitid_mismatch;
                std::cerr << "[bitid] FAIL " << cases[ci].first << " rq=" << c0.id << " full=" << best << std::endl;
            }
        }
        std::cout << "[bitid] checked=" << bitid_checked << " mismatches=" << bitid_mismatch << std::endl;
        if (bitid_mismatch > 0) return 2;
    }

    Accum global_acc;
    Accum domain_acc[kNumDomains];
    Accum ctx_acc[kNumCtxBuckets];
    std::vector<int32_t> surv0_q, surv1_q, surv2_q;

    const size_t rq_ws_b = kernels::rabitq_workspace_bytes(
        cfg.batch_t, rq.N_pad, K, rq.x_bits, kernels::kRabitqDefaultSurv0Cap, kernels::kRabitqDefaultSurv1Cap,
        kernels::kRabitqDefaultSurv2Cap, rq.sub_R, rq.sub_lo);
    DeviceBuffer<uint8_t> d_rq_ws(rq_ws_b, "audit_rq_ws");
    DeviceBuffer<kernels::LogitCand> d_rq_cd(static_cast<size_t>(cfg.batch_t * kernels::kLogitCands), "audit_rq_cd");
    DeviceBuffer<uint32_t> d_rq_nan(static_cast<size_t>(cfg.batch_t), "audit_rq_nan");
    DeviceBuffer<float> d_rq_um(static_cast<size_t>(cfg.batch_t), "audit_rq_um");
    DeviceBuffer<uint16_t> d_batch_x(static_cast<size_t>(cfg.batch_t * K), "audit_batch_x");
    std::vector<float> host_logits(static_cast<size_t>(cfg.batch_t * N));

    auto read_q8_row_host = [&](int32_t row_id, std::vector<uint8_t> &qr, std::vector<uint16_t> &sr,
                                std::vector<uint16_t> &mr) {
        const int64_t n_grp = K / w_q8.G;
        qr.resize(static_cast<size_t>(K));
        sr.resize(static_cast<size_t>(n_grp));
        mr.resize(static_cast<size_t>(n_grp));
        FAF_HIP_CHECK(hipMemcpy(qr.data(), w_q8.q + static_cast<int64_t>(row_id) * K, qr.size(), hipMemcpyDeviceToHost), "q8 qr");
        FAF_HIP_CHECK(hipMemcpy(sr.data(), w_q8.scale + static_cast<int64_t>(row_id) * n_grp, sr.size() * 2, hipMemcpyDeviceToHost), "q8 sr");
        FAF_HIP_CHECK(hipMemcpy(mr.data(), w_q8.minv + static_cast<int64_t>(row_id) * n_grp, mr.size() * 2, hipMemcpyDeviceToHost), "q8 mr");
    };

    const auto t_start = Clock::now();
    auto t_last_log = t_start;
    auto t_last_ckpt = t_start;
    const double target_s = cfg.hours * 3600.0;
    const float kTemps[5] = {0.0f, 0.4f, 0.6f, 0.7f, 1.0f};
    uint64_t batch_idx = 0, round_idx = 0, decode_rows = 0;
    std::mt19937_64 decode_rng(20261229ull);
    const int kTopKs[5] = {1, 20, 40, 64, 0};
    const float kMinPs[3] = {0.0f, 0.005f, 0.05f};
    bool hard_fail = false;
    std::string fail_reason;

    auto write_checkpoint = [&](const std::string &status) {
        const double elapsed = std::chrono::duration<double>(Clock::now() - t_start).count();
        const double rps = elapsed > 0.0 ? static_cast<double>(global_acc.rows) / elapsed : 0.0;
        const double pps = elapsed > 0.0 ? static_cast<double>(global_acc.pairs[2]) / elapsed : 0.0;
        for (int s = 0; s < kernels::kAuditStages; ++s) {
            if (s == 1 && P >= K) continue;
            write_hist_csv(out_dir / ("hist_stage" + std::to_string(s) + ".csv"),
                           global_acc.hist_pos[s], global_acc.underflow_pos[s], global_acc.overflow_pos[s],
                           global_acc.nonfinite_pos[s], global_acc.hist_abs[s], global_acc.overflow_abs[s]);
        }
        {
            std::ostringstream ss;
            ss << "bin_lo,bin_hi,s0,s1,s2\n";
            for (int i = 0; i < kernels::kAuditHistBins; ++i) {
                ss << std::fixed << std::setprecision(2) << (i * kernels::kAuditBinWidth) << ","
                   << ((i + 1) * kernels::kAuditBinWidth) << ","
                   << global_acc.hist_rowmax[0][i] << "," << global_acc.hist_rowmax[1][i] << ","
                   << global_acc.hist_rowmax[2][i] << "\n";
            }
            ss << "under,0.00," << global_acc.rowmax_under[0] << "," << global_acc.rowmax_under[1] << "," << global_acc.rowmax_under[2] << "\n";
            ss << "over,inf," << global_acc.rowmax_over[0] << "," << global_acc.rowmax_over[1] << "," << global_acc.rowmax_over[2] << "\n";
            write_atomic(out_dir / "hist_rowmax.csv", ss.str());
        }
        std::ostringstream js;
        js << "{\"status\":\"" << json_esc(status) << "\",\"model\":\"" << json_esc(cfg.model)
           << "\",\"weights\":\"" << json_esc(cfg.weights) << "\",\"elapsed_s\":" << std::fixed << std::setprecision(1) << elapsed
           << ",\"rows_per_s\":" << rps << ",\"pairs_per_s\":" << pps
           << ",\"N\":" << N << ",\"n_valid\":" << n_valid << ",\"K\":" << K << ",\"P\":" << P
           << ",\"sub_R\":" << rq.sub_R << ",\"sub_hi\":" << rq.sub_hi << ",\"sub_lo\":" << rq.sub_lo
           << ",\"x_bits\":" << rq.x_bits << ",\"z\":" << rq.z
           << ",\"mem_available_gib\":" << read_mem_available_gib()
           << ",\"gpu_temp_c\":" << read_gpu_temp_c()
           << ",\"decode_rows\":" << decode_rows
           << ",\"outliers_written\":" << outliers_written
           << ",\"fail_reason\":\"" << json_esc(fail_reason) << "\""
           << ",\"surv0\":"; write_quantiles(js, surv0_q);
        js << ",\"surv1\":"; write_quantiles(js, surv1_q);
        js << ",\"surv2\":"; write_quantiles(js, surv2_q);
        js << ",\"global\":"; append_accum_json(js, global_acc, P, K);
        js << ",\"by_domain\":{";
        for (int d = 0; d < kNumDomains; ++d) {
            if (d) js << ",";
            js << "\"" << kDomainNames[d] << "\":"; append_accum_json(js, domain_acc[d], P, K);
        }
        js << "},\"by_ctx\":{";
        for (int c = 0; c < kNumCtxBuckets; ++c) {
            if (c) js << ",";
            js << "\"" << kCtxNames[c] << "\":"; append_accum_json(js, ctx_acc[c], P, K);
        }
        js << "}}\n";
        write_atomic(out_dir / "summary.json", js.str());
        outliers_f.flush();
    };

    write_checkpoint("running");

    while (!g_stop && !hard_fail) {
        const double elapsed = std::chrono::duration<double>(Clock::now() - t_start).count();
        if (elapsed >= target_s && global_acc.rows >= cfg.min_rows) break;
        if (cfg.max_batches > 0 && batch_idx >= cfg.max_batches) break;

        const int dom = static_cast<int>(round_idx % kNumDomains);
        const int ctx_sel = static_cast<int>((round_idx / kNumDomains) % 6);
        const int target_chars = (ctx_sel < 4) ? 6000 : ((ctx_sel == 4) ? 60000 : 124000);
        const float T_eff = kTemps[round_idx % 5];
        ++round_idx;

        const double mem_avail = read_mem_available_gib();
        if (mem_avail > 0.0 && mem_avail < 8.0) {
            std::cerr << "[audit] STOP: MemAvailable " << mem_avail << " GiB < 8.0 GiB margin" << std::endl;
            fail_reason = "low_memory";
            break;
        }

        const std::string text = make_domain_text(dom, round_idx * 1000003ull, target_chars);
        auto ids = r.encode(text);
        const size_t max_len = (ctx_sel == 5) ? 33000 : ((ctx_sel == 4) ? 16500 : 3500);
        if (ids.size() > max_len) ids.resize(max_len);
        if (ids.size() < static_cast<size_t>(cfg.batch_t)) continue;

        r.reset();
        const int64_t chunk_sz = 4096;
        for (size_t off = 0; off < ids.size() && !g_stop && !hard_fail; off += static_cast<size_t>(chunk_sz)) {
            const size_t cnt = std::min<size_t>(static_cast<size_t>(chunk_sz), ids.size() - off);
            std::vector<int32_t> chunk(ids.begin() + static_cast<ptrdiff_t>(off),
                                       ids.begin() + static_cast<ptrdiff_t>(off + cnt));
            auto h_bf16 = r.capture_chunk_bf16(chunk);
            const int64_t n_rows = static_cast<int64_t>(h_bf16.size()) / K;
            if (n_rows < 1) continue;
            const int64_t stride = cfg.batch_t;
            std::vector<uint8_t> host_fb(static_cast<size_t>(cfg.batch_t));
            std::vector<float> single_row_logits;
            for (int64_t r0 = 0; r0 + cfg.batch_t <= n_rows && !g_stop && !hard_fail; r0 += stride) {
                if (cfg.max_batches > 0 && batch_idx >= cfg.max_batches) break;
                const int64_t T = cfg.batch_t;
                const int64_t ctx_pos = static_cast<int64_t>(off) + r0 + T / 2;
                const int cb = ctx_bucket_of(ctx_pos);
                const float ref_T = T_eff > 0.0f ? T_eff : 0.6f;
                FAF_HIP_CHECK(hipMemcpyAsync(d_batch_x.get(), h_bf16.data() + r0 * K,
                                             static_cast<size_t>(T * K) * sizeof(uint16_t),
                                             hipMemcpyHostToDevice, stream), "upload batch_x");
                kernels::audit_compute_true_logits(st, d_batch_x.get(), w_q8, T, n_valid, stream);
                FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync true_logits");

                kernels::audit_compute_row_refs_gpu(st, T, n_valid, ref_T, host_fb.data(), stream);
                for (int64_t t = 0; t < T; ++t) {
                    if (!host_fb[static_cast<size_t>(t)]) continue;
                    single_row_logits.resize(static_cast<size_t>(N));
                    FAF_HIP_CHECK(hipMemcpy(single_row_logits.data(), st.true_logits.get() + t * N,
                                            static_cast<size_t>(n_valid) * sizeof(float), hipMemcpyDeviceToHost),
                                  "fb row logits d2h");
                    std::vector<kernels::AuditRowRef> one_ref;
                    compute_row_refs_host(single_row_logits.data(), N, 1, n_valid, ref_T, one_ref);
                    FAF_HIP_CHECK(hipMemcpy(st.row_refs.get() + t, one_ref.data(), sizeof(kernels::AuditRowRef),
                                            hipMemcpyHostToDevice), "fb row ref h2d");
                }

                kernels::AuditBatchCounters bc;
                std::vector<kernels::AuditOutlier> outs;
                kernels::audit_collect_batch(st, d_batch_x.get(), rq, w_q8, T, n_valid, nullptr, true, bc, outs, stream);

                kernels::rabitq_head_forward(d_batch_x.get(), rq, w_q8, T, n_valid, 1, 0.0f, nullptr, nullptr, nullptr,
                                             nullptr, nullptr, d_rq_cd.get(), d_rq_nan.get(), nullptr, d_rq_ws.get(),
                                             rq_ws_b, stream, d_rq_um.get());
                const auto rqs = kernels::rabitq_stats(d_rq_ws.get(), T, rq.N_pad, K, rq.x_bits,
                    kernels::kRabitqDefaultSurv0Cap, kernels::kRabitqDefaultSurv1Cap, kernels::kRabitqDefaultSurv2Cap,
                    rq.sub_R, rq.sub_lo);
                std::vector<int32_t> hs0(T), hs1(T), hs2(T), hov(T);
                FAF_HIP_CHECK(hipMemcpyAsync(hs0.data(), rqs.surv0_cnt, T * 4, hipMemcpyDeviceToHost, stream), "s0");
                FAF_HIP_CHECK(hipMemcpyAsync(hs1.data(), rqs.surv1_cnt, T * 4, hipMemcpyDeviceToHost, stream), "s1");
                FAF_HIP_CHECK(hipMemcpyAsync(hs2.data(), rqs.surv2_cnt, T * 4, hipMemcpyDeviceToHost, stream), "s2");
                FAF_HIP_CHECK(hipMemcpyAsync(hov.data(), rqs.overflow, T * 4, hipMemcpyDeviceToHost, stream), "ov");
                FAF_HIP_CHECK(hipStreamSynchronize(stream), "rqstats sync");
                for (int64_t t = 0; t < T; ++t) {
                    if (surv0_q.size() < 200000) { surv0_q.push_back(hs0[t]); surv1_q.push_back(hs1[t]); surv2_q.push_back(hs2[t]); }
                    if (hov[t]) bc.fallback_rows += 1;
                }

                for (const auto &o : outs) {
                    const bool critical = (o.flags & (1u | 2u | 4u | 8u)) != 0u;
                    float repro_gpu = o.true_dot;
                    double repro_cpu = static_cast<double>(o.true_dot);
                    bool bitflip = false;
                    int32_t rank_t = 0;
                    if (critical || outliers_written < kMaxOutlierRecords) {
                        rank_t = kernels::audit_rank_in_row(st, o.t, n_valid, o.true_dot, stream);
                    }
                    if (critical && o.stage != 3 && o.token_id >= 0 && o.token_id < n_valid) {
                        repro_gpu = kernels::audit_repro_q8_gpu(
                            st, d_batch_x.get() + static_cast<int64_t>(o.t) * K, w_q8, o.token_id, stream);
                        std::vector<uint8_t> qr;
                        std::vector<uint16_t> sr, mr;
                        read_q8_row_host(o.token_id, qr, sr, mr);
                        std::vector<uint16_t> xr(h_bf16.begin() + (r0 + o.t) * K, h_bf16.begin() + (r0 + o.t + 1) * K);
                        repro_cpu = cpu_fp64_q8_dot(qr, sr, mr, xr, K, w_q8.G);
                        const double d_gpu = std::fabs(static_cast<double>(o.true_dot) - static_cast<double>(repro_gpu));
                        const double d_cpu = std::fabs(static_cast<double>(o.true_dot) - repro_cpu);
                        if (d_gpu > 1e-4 * (1.0 + std::fabs(o.true_dot)) || d_cpu > 1e-3 * (1.0 + std::fabs(o.true_dot))) {
                            bitflip = true;
                        }
                    }
                    if (outliers_written < kMaxOutlierRecords) {
                        const char *sname = (o.stage == 0) ? "s0" : (o.stage == 1 ? "s1" : (o.stage == 2 ? "s2" : "sub_hi_cs"));
                        const double pratio = (o.x_norm > 0.0f) ? (static_cast<double>(o.x_perp_norm) / o.x_norm) : 0.0;
                        outliers_f << "{\"model\":\"" << json_esc(cfg.model) << "\",\"stage\":\"" << sname
                                   << "\",\"domain\":\"" << kDomainNames[dom] << "\",\"ctx_pos\":" << (static_cast<int64_t>(off) + r0 + o.t)
                                   << ",\"row_hash\":\"" << std::hex << ((round_idx * 1315423911ull) ^ (r0 + o.t)) << std::dec
                                   << "\",\"token_id\":" << o.token_id << ",\"is_argmax\":" << (o.is_argmax ? "true" : "false")
                                   << ",\"rank_true\":" << rank_t
                                   << ",\"true_dot\":" << o.true_dot << ",\"est\":" << o.est << ",\"sigma\":" << o.sigma
                                   << ",\"sub_err\":" << o.sub_err << ",\"ub_at_8_5\":" << o.ub_at_8_5
                                   << ",\"z_err\":" << o.z_err << ",\"x_norm\":" << o.x_norm
                                   << ",\"x_perp_norm\":" << o.x_perp_norm << ",\"x_perp_ratio\":" << pratio
                                   << ",\"e_norm\":" << o.e_norm << ",\"repro_gpu_2\":" << repro_gpu
                                   << ",\"repro_cpu_fp64\":" << repro_cpu
                                   << ",\"suspected_bitflip\":" << (bitflip ? "true" : "false") << "}\n";
                        ++outliers_written;
                    }
                    if (!bitflip && (o.flags & 1u)) {
                        hard_fail = true;
                        fail_reason = "sub_hi_cs_violation";
                    }
                    if (!bitflip && (o.flags & 4u)) {
                        kernels::AuditRowRef rr{};
                        FAF_HIP_CHECK(hipMemcpy(&rr, st.row_refs.get() + o.t, sizeof(rr), hipMemcpyDeviceToHost),
                                      "diag ref d2h");
                        float lg_tok = 0.0f, lg_am = 0.0f;
                        FAF_HIP_CHECK(hipMemcpy(&lg_tok, st.true_logits.get() + static_cast<int64_t>(o.t) * N + o.token_id,
                                                sizeof(float), hipMemcpyDeviceToHost), "diag lg_tok");
                        FAF_HIP_CHECK(hipMemcpy(&lg_am, st.true_logits.get() + static_cast<int64_t>(o.t) * N + rr.argmax_id,
                                                sizeof(float), hipMemcpyDeviceToHost), "diag lg_am");
                        std::cerr << "[z85_miss_diag] t=" << o.t << " stage=" << o.stage << " tok=" << o.token_id
                                  << " is_am=" << o.is_argmax << " rank=" << rank_t
                                  << " ref.am=" << rr.argmax_id << " ref.vmax=" << rr.v_max
                                  << " host_lg[t,tok]=" << lg_tok
                                  << " host_lg[t,ref.am]=" << lg_am
                                  << " true_dot=" << o.true_dot << " ub85=" << o.ub_at_8_5 << " z_err=" << o.z_err << std::endl;
                        hard_fail = true;
                        fail_reason = "reproducible_z85_miss";
                    }
                }

                global_acc.add(bc);
                domain_acc[dom].add(bc);
                ctx_acc[cb].add(bc);
                if (domain_acc[dom].pairs[2] >= 1000000000ULL) {
                    uint64_t gt50 = domain_acc[dom].overflow_pos[2], gt55 = domain_acc[dom].overflow_pos[2];
                    for (int bi = 100; bi < kernels::kAuditHistBins; ++bi) gt50 += domain_acc[dom].hist_pos[2][bi];
                    for (int bi = 110; bi < kernels::kAuditHistBins; ++bi) gt55 += domain_acc[dom].hist_pos[2][bi];
                    const double n_p = static_cast<double>(domain_acc[dom].pairs[2]);
                    const double p50 = static_cast<double>(gt50) / n_p;
                    const double p55 = static_cast<double>(gt55) / n_p;
                    if (p50 > 2.0 * std::exp(-12.5) || p55 > 2.0 * std::exp(-15.125)) {
                        hard_fail = true;
                        fail_reason = std::string("tail_knee_exceeds_2x_exp_") + kDomainNames[dom];
                    }
                }
                ++batch_idx;

                const auto now = Clock::now();
                if (std::chrono::duration<double>(now - t_last_log).count() >= 60.0 || batch_idx == 1) {
                    const double el = std::chrono::duration<double>(now - t_start).count();
                    const double rps = el > 0 ? global_acc.rows / el : 0;
                    const auto s0 = compute_stats(global_acc, 0);
                    const auto s2 = compute_stats(global_acc, 2);
                    const double eta_s = std::max(0.0, target_s - el);
                    std::cout << "[progress] el=" << std::fixed << std::setprecision(0) << el << "s"
                              << " eta=" << eta_s << "s rows=" << global_acc.rows
                              << " rps=" << std::setprecision(1) << rps
                              << " pairs2=" << global_acc.pairs[2]
                              << " s0(m=" << std::setprecision(4) << s0.mean << ",v=" << s0.var << ",max=" << s0.max_v << ")"
                              << " s2(m=" << s2.mean << ",v=" << s2.var << ",max=" << s2.max_v << ")"
                              << " cs_viol=" << global_acc.sub_hi_cs_violations
                              << " z85_miss=" << global_acc.argmax_miss[2][kernels::kAuditZCount - 1]
                              << " mem=" << std::setprecision(1) << read_mem_available_gib() << "G"
                              << " temp=" << read_gpu_temp_c() << "C" << std::endl;
                    t_last_log = now;
                }
                if (std::chrono::duration<double>(now - t_last_ckpt).count() >= 600.0) {
                    write_checkpoint("running");
                    t_last_ckpt = now;
                }
            }
        }

        if (!g_stop && !hard_fail && !(cfg.max_batches > 0 && batch_idx >= cfg.max_batches)) {
            const int dec_top_k = kTopKs[round_idx % 5];
            const float dec_min_p = kMinPs[round_idx % 3];
            FAF_HIP_CHECK(hipMemcpyAsync(host_logits.data(), st.true_logits.get(),
                                         static_cast<size_t>(n_valid) * sizeof(float),
                                         hipMemcpyDeviceToHost, stream), "dec seed lg");
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "dec seed sync");
            int32_t next_tok = sample_next_tok(host_logits.data(), n_valid, T_eff, dec_top_k, dec_min_p, decode_rng);
            std::vector<uint16_t> dec_h;
            dec_h.reserve(32 * static_cast<size_t>(K));
            for (int step = 0; step < 32 && !g_stop; ++step) {
                auto dh = r.capture_chunk_bf16({next_tok});
                if (static_cast<int64_t>(dh.size()) < K) break;
                dec_h.insert(dec_h.end(), dh.end() - K, dh.end());
                FAF_HIP_CHECK(hipMemcpyAsync(d_batch_x.get(), dh.data() + (dh.size() - K),
                                             static_cast<size_t>(K) * sizeof(uint16_t),
                                             hipMemcpyHostToDevice, stream), "dec upload x");
                kernels::audit_compute_true_logits(st, d_batch_x.get(), w_q8, 1, n_valid, stream);
                FAF_HIP_CHECK(hipMemcpyAsync(host_logits.data(), st.true_logits.get(),
                                             static_cast<size_t>(n_valid) * sizeof(float),
                                             hipMemcpyDeviceToHost, stream), "dec d2h lg");
                FAF_HIP_CHECK(hipStreamSynchronize(stream), "dec sync");
                next_tok = sample_next_tok(host_logits.data(), n_valid, T_eff, dec_top_k, dec_min_p, decode_rng);
            }
            const int64_t n_dec = static_cast<int64_t>(dec_h.size()) / K;
            const int dec_cb = ctx_bucket_of(static_cast<int64_t>(ids.size()) + n_dec / 2);
            std::vector<uint8_t> dec_fb(static_cast<size_t>(cfg.batch_t));
            std::vector<float> dec_row_lg;
            for (int64_t d0 = 0; d0 + cfg.batch_t <= n_dec && !g_stop && !hard_fail; d0 += cfg.batch_t) {
                if (cfg.max_batches > 0 && batch_idx >= cfg.max_batches) break;
                const int64_t T = cfg.batch_t;
                const float ref_T = T_eff > 0.0f ? T_eff : 0.6f;
                FAF_HIP_CHECK(hipMemcpyAsync(d_batch_x.get(), dec_h.data() + d0 * K,
                                             static_cast<size_t>(T * K) * sizeof(uint16_t),
                                             hipMemcpyHostToDevice, stream), "dec batch_x");
                kernels::audit_compute_true_logits(st, d_batch_x.get(), w_q8, T, n_valid, stream);
                FAF_HIP_CHECK(hipStreamSynchronize(stream), "dec batch sync");
                kernels::audit_compute_row_refs_gpu(st, T, n_valid, ref_T, dec_fb.data(), stream);
                for (int64_t t = 0; t < T; ++t) {
                    if (!dec_fb[static_cast<size_t>(t)]) continue;
                    dec_row_lg.resize(static_cast<size_t>(N));
                    FAF_HIP_CHECK(hipMemcpy(dec_row_lg.data(), st.true_logits.get() + t * N,
                                            static_cast<size_t>(n_valid) * sizeof(float), hipMemcpyDeviceToHost),
                                  "dec fb row lg");
                    std::vector<kernels::AuditRowRef> one_ref;
                    compute_row_refs_host(dec_row_lg.data(), N, 1, n_valid, ref_T, one_ref);
                    FAF_HIP_CHECK(hipMemcpy(st.row_refs.get() + t, one_ref.data(), sizeof(kernels::AuditRowRef),
                                            hipMemcpyHostToDevice), "dec fb row ref");
                }
                kernels::AuditBatchCounters dbc;
                std::vector<kernels::AuditOutlier> douts;
                kernels::audit_collect_batch(st, d_batch_x.get(), rq, w_q8, T, n_valid, nullptr, true, dbc, douts, stream);
                for (const auto &o : douts) {
                    if ((o.flags & 1u) != 0u) { hard_fail = true; fail_reason = "sub_hi_cs_violation_decode"; }
                    if ((o.flags & 4u) != 0u) {
                        const float rg = kernels::audit_repro_q8_gpu(st, d_batch_x.get() + static_cast<int64_t>(o.t) * K, w_q8, o.token_id, stream);
                        if (std::fabs(double(o.true_dot) - double(rg)) <= 1e-4 * (1.0 + std::fabs(o.true_dot))) {
                            hard_fail = true; fail_reason = "reproducible_z85_miss_decode";
                        }
                    }
                }
                global_acc.add(dbc);
                domain_acc[dom].add(dbc);
                ctx_acc[dec_cb].add(dbc);
                decode_rows += static_cast<uint64_t>(dbc.rows_evaluated);
                ++batch_idx;
            }
        }
    }

    const std::string final_status = hard_fail ? "FAIL" : (g_stop ? "STOPPED" : "COMPLETE");
    write_checkpoint(final_status);
    std::cout << "[done] status=" << final_status << " rows=" << global_acc.rows
              << " pairs_s2=" << global_acc.pairs[2]
              << " cs_viol=" << global_acc.sub_hi_cs_violations
              << " fail_reason=" << fail_reason << std::endl;
    return hard_fail ? 2 : 0;
}

template <typename ModelT, typename SessionT>
struct QwenRunner {
    ModelT model;
    SessionT sess;
    Tokenizer tok;
    int64_t valid_n = 0;

    QwenRunner(const Config &cfg, ActPcaTemplate tmpl, int64_t want_sub_r, int64_t want_sub_hi)
        : model(cfg.weights, cfg.ngram, kernels::Act::BF16, false, 8388608, 1.0f, "", false),
          sess(model, 36000, 4096, PrefillMath::WmmaBf16, true, KvFormat::Q8, 1, 0),
          tok(cfg.tokenizer) {
        valid_n = std::min<int64_t>(tok.size(), model.dims().vocab);
        std::vector<uint16_t> e_bf16;
        const std::string model_id = (tmpl == ActPcaTemplate::Qwen4) ? "thinkingcap-qwen4-35b-a3b" : "thinkingcap-qwen3.8-flash-next";
        const std::string fp = resolve_act_pca_fp(cfg.weights, model_id, tmpl);
        const std::string bn = fs::path(cfg.weights).filename().string() + ".pca_r1024.bin";
        const std::vector<std::string> cands = {
            calibration_primary_path(cfg.weights, bn),
            calibration_primary_path(cfg.weights, "draft2s_pca_r1024.bin"),
            (fs::path(cfg.out_dir) / "pca_r1024.bin").string()
        };
        bool hit = false;
        for (const auto &c : cands) {
            if (load_act_pca_cache(c, fp, 1024, model.dims().d, e_bf16)) { hit = true; std::cout << "[pca] cache hit: " << c << std::endl; break; }
        }
        if (!hit) {
            std::cout << "[pca] calibrating R=1024 Act-PCA basis..." << std::endl;
            auto docs = default_act_pca_calibration_docs(tmpl);
            std::vector<uint16_t> u_cal;
            for (size_t di = 0; di < docs.size(); ++di) {
                auto ud = sess.capture_calibration_hidden_states(tok.encode(docs[di]), (di == 0 && model.has_mtp()) ? 64 : 0);
                u_cal.insert(u_cal.end(), ud.begin(), ud.end());
            }
            const int64_t nc = static_cast<int64_t>(u_cal.size()) / model.dims().d;
            e_bf16 = compute_act_pca_basis_bf16(u_cal.data(), nc, model.dims().d, 1024);
            fs::create_directories(cfg.out_dir);
            save_act_pca_cache((fs::path(cfg.out_dir) / "pca_r1024.bin").string(), fp, 1024, model.dims().d, e_bf16);
        }
        kernels::RabitqHeadConfig rq;
        rq.prefix_dim = model.dims().d;
        rq.x_bits = 6;
        rq.z = kernels::kRabitqDefaultZ;
        rq.use_mean = true;
        rq.mean_scale = 0.0f;
        rq.sub_R = want_sub_r;
        rq.sub_hi = want_sub_hi;
        rq.sub_e_bf16 = e_bf16.data();
        rq.keep_mag_bits = true;  // the audit kernel reads them
        model.make_lm_head_rabitq(rq, 16);
    }

    std::vector<int32_t> encode(const std::string &s) { return tok.encode(s); }
    void reset() { sess.reset(); }
    const kernels::RabitqHead &rabitq_head() const { return model.lm_head_rabitq(); }
    const Q8DeviceView &lm_head_q8() const { return model.lm_head().q8; }
    int64_t n_valid() const { return valid_n; }
    hipStream_t stream() const { return nullptr; }

    std::vector<uint16_t> capture_chunk_bf16(const std::vector<int32_t> &chunk) {
        std::vector<uint16_t> out;
        const int64_t d = model.dims().d;
        auto probe = [&](const std::string &name, const void *dev, int64_t rows, int64_t cols, ProbeType type) {
            if (name != "final_mixed" || type != ProbeType::BF16 || cols != d) return;
            const size_t off = out.size();
            out.resize(off + static_cast<size_t>(rows * cols));
            FAF_HIP_CHECK(hipMemcpy(out.data() + off, dev, static_cast<size_t>(rows * cols) * 2, hipMemcpyDeviceToHost), "probe d2h");
        };
        (void)sess.forward(chunk, 1, probe);
        return out;
    }
};

struct Mistral5Runner {
    Mistral5Model model;
    Mistral5Session sess;
    Tokenizer tok;
    int64_t valid_n = 0;

    explicit Mistral5Runner(const Config &cfg)
        : model(cfg.weights, kernels::Act::BF16, false, ""),
          sess(model, 36000, 4096, 1, true, 0, true),
          tok(cfg.tokenizer) {
        valid_n = std::min<int64_t>(tok.size(), model.dims().vocab);
        std::vector<uint16_t> e_bf16;
        const std::string fp = resolve_act_pca_fp(cfg.weights, "mistral-5-nano", ActPcaTemplate::Mistral5);
        const std::string bn = fs::path(cfg.weights).filename().string() + ".pca_r1024.bin";
        const std::vector<std::string> cands = {
            calibration_primary_path(cfg.weights, bn),
            (fs::path(cfg.out_dir) / "pca_r1024.bin").string()
        };
        bool hit = false;
        for (const auto &c : cands) {
            if (load_act_pca_cache(c, fp, 1024, model.dims().d, e_bf16)) { hit = true; std::cout << "[pca] cache hit: " << c << std::endl; break; }
        }
        if (!hit) {
            std::cout << "[pca] calibrating R=1024 Act-PCA basis for Mistral 5..." << std::endl;
            auto docs = default_act_pca_calibration_docs(ActPcaTemplate::Mistral5);
            std::vector<uint16_t> u_cal;
            for (size_t di = 0; di < docs.size(); ++di) {
                auto ud = sess.capture_calibration_hidden_states(tok.encode(docs[di]), (di == 0 && model.has_mtp()) ? 64 : 0);
                u_cal.insert(u_cal.end(), ud.begin(), ud.end());
            }
            const int64_t nc = static_cast<int64_t>(u_cal.size()) / model.dims().d;
            e_bf16 = compute_act_pca_basis_bf16(u_cal.data(), nc, model.dims().d, 1024);
            fs::create_directories(cfg.out_dir);
            save_act_pca_cache((fs::path(cfg.out_dir) / "pca_r1024.bin").string(), fp, 1024, model.dims().d, e_bf16);
        }
        kernels::RabitqHeadConfig rq;
        rq.prefix_dim = model.dims().d;
        rq.x_bits = 6;
        rq.z = kernels::kRabitqDefaultZ;
        rq.use_mean = true;
        rq.mean_scale = 0.0f;
        rq.sub_R = 256;
        rq.sub_hi = 64;
        rq.sub_e_bf16 = e_bf16.data();
        rq.keep_mag_bits = true;  // the audit kernel reads them
        model.make_lm_head_rabitq(rq, 16);
    }

    std::vector<int32_t> encode(const std::string &s) { return tok.encode(s); }
    void reset() { sess.reset(0); }
    const kernels::RabitqHead &rabitq_head() const { return model.lm_head_rabitq(); }
    const Q8DeviceView &lm_head_q8() const { return model.lm_head().q8; }
    int64_t n_valid() const { return valid_n; }
    hipStream_t stream() const { return nullptr; }

    std::vector<uint16_t> capture_chunk_bf16(const std::vector<int32_t> &chunk) {
        (void)sess.forward(chunk, 1, 0);
        const int64_t d = model.dims().d;
        std::vector<uint16_t> out(chunk.size() * static_cast<size_t>(d));
        FAF_HIP_CHECK(hipMemcpy(out.data(), sess.last_hidden_buffer(), out.size() * 2, hipMemcpyDeviceToHost), "m5 h d2h");
        return out;
    }
};

}  // namespace

int main(int argc, char **argv) {
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    try {
        const Config cfg = parse_args(argc, argv);
        if (cfg.model == "qwen4moe") {
            QwenRunner<Qwen4MoeModel, Qwen4MoeSession> runner(cfg, ActPcaTemplate::Qwen4, 512, 64);
            return run_audit(cfg, runner);
        } else if (cfg.model == "qwen4exp") {
            QwenRunner<Qwen4ExpModel, Qwen4ExpSession> runner(cfg, ActPcaTemplate::Qwen38, 256, 64);
            return run_audit(cfg, runner);
        } else if (cfg.model == "mistral5") {
            Mistral5Runner runner(cfg);
            return run_audit(cfg, runner);
        }
        FAF_FAIL("unsupported --model '", cfg.model, "' (expected mistral5|qwen4moe|qwen4exp)");
    } catch (const std::exception &e) {
        std::cerr << "[audit] FATAL: " << e.what() << std::endl;
        return 1;
    }
}
