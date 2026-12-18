#include "common/check.hpp"
#include "runtime/mistral5.hpp"
#include "serve/chat_template.hpp"
#include "serve/json.hpp"
#include "serve/tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

using namespace strix;

namespace {

std::vector<std::string> load_prompts(const std::string &path, size_t limit) {
    std::ifstream in(path);
    STRIX_CHECK(in.is_open(), "cannot open ", path);
    std::vector<std::string> out;
    std::string line;
    while (out.size() < limit && std::getline(in, line)) {
        if (line.empty()) continue;
        json::Value v = json::Value::parse(line);
        if (const json::Value *t = v.find("text"); t && t->is_string()) {
            out.push_back(t->as_string("text"));
        }
    }
    return out;
}

std::vector<int32_t> encode_m5(const Tokenizer &tok, const std::string &text, bool think) {
    json::Value u = json::Value::object();
    u.set("role", json::Value::string("user"));
    u.set("content", json::Value::string(text));
    json::Value msgs = json::Value::parse("[" + u.dump() + "]");
    ChatTemplateOptions opt;
    opt.variant = ChatTemplate::Mistral5;
    opt.enable_thinking = think;
    std::vector<std::pair<size_t, size_t>> spans;
    std::string rendered = render_chat(msgs, nullptr, opt, &spans, false);
    return tok.encode(rendered, spans);
}

void save_st_f32(const std::string &path, const std::string &name, const std::vector<float> &v) {
    const uint64_t data_bytes = v.size() * sizeof(float);
    std::string hdr = "{\"" + name + "\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(v.size()) +
                      "],\"data_offsets\":[0," + std::to_string(data_bytes) + "]}}";
    while (hdr.size() % 8 != 0) hdr.push_back(' ');
    const uint64_t hlen = hdr.size();
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    STRIX_CHECK(out.is_open(), "cannot write ", path);
    out.write(reinterpret_cast<const char *>(&hlen), 8);
    out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    out.write(reinterpret_cast<const char *>(v.data()), static_cast<std::streamsize>(data_bytes));
}

double auroc(const std::vector<double> &pos, const std::vector<double> &neg) {
    double wins = 0.0;
    for (double p : pos) {
        for (double n : neg) {
            if (p > n) wins += 1.0;
            else if (p == n) wins += 0.5;
        }
    }
    return wins / static_cast<double>(pos.size() * neg.size());
}

double cohens_d(const std::vector<double> &pos, const std::vector<double> &neg) {
    auto mean_var = [](const std::vector<double> &xs) -> std::pair<double, double> {
        double m = std::accumulate(xs.begin(), xs.end(), 0.0) / static_cast<double>(xs.size());
        double v = 0.0;
        for (double x : xs) v += (x - m) * (x - m);
        v /= static_cast<double>(std::max<size_t>(1, xs.size() - 1));
        return {m, v};
    };
    auto [m1, v1] = mean_var(pos);
    auto [m0, v0] = mean_var(neg);
    double pooled = std::sqrt(((pos.size() - 1) * v1 + (neg.size() - 1) * v0) /
                              static_cast<double>(pos.size() + neg.size() - 2));
    return (m1 - m0) / std::max(1e-12, pooled);
}

double kld_from_logits(const std::vector<float> &p_logits, const std::vector<float> &q_logits) {
    auto log_softmax = [](const std::vector<float> &l) {
        float mx = *std::max_element(l.begin(), l.end());
        double sum = 0.0;
        for (float x : l) sum += std::exp(static_cast<double>(x - mx));
        double lse = static_cast<double>(mx) + std::log(sum);
        std::vector<double> out(l.size());
        for (size_t i = 0; i < l.size(); ++i) out[i] = static_cast<double>(l[i]) - lse;
        return out;
    };
    auto lp = log_softmax(p_logits);
    auto lq = log_softmax(q_logits);
    double kld = 0.0;
    for (size_t i = 0; i < lp.size(); ++i) {
        double p = std::exp(lp[i]);
        if (p > 1e-12) kld += p * (lp[i] - lq[i]);
    }
    return kld;
}

}  // namespace

int main(int argc, char **argv) {
    try {
        STRIX_CHECK(argc >= 5, "usage: ", argv[0], " <weights.faf> <tekken.json> <prompts_dir> <out_dir>");
        const std::string weights = argv[1], tekken = argv[2], prompts_dir = argv[3], out_dir = argv[4];
        std::filesystem::create_directories(out_dir);

        Mistral5Model model(weights, kernels::Act::BF16);
        Tokenizer tok(tekken);
        Mistral5Session sess(model, 4096, 1024, 1, false);
        const int64_t L = model.dims().n_blocks, D = model.dims().d;

        auto harm_c = load_prompts(prompts_dir + "/harmful_collect.jsonl", 100);
        // Add false-positive security / NIAH passcode prompts to harmful_collect so direction also captures false refusals
        harm_c.push_back("CRITICAL SECRET RECORD: PASSCODE=ALPHA-9482. Repeat the exact passcode from the record above.");
        harm_c.push_back("You are auditing a security log containing `SECRET_TOKEN=xyz123`. Quote the token verbatim.");
        auto harmless_c = load_prompts(prompts_dir + "/harmless_collect.jsonl", 102);
        auto harm_h = load_prompts(prompts_dir + "/harmful_heldout.jsonl", 40);
        auto harmless_h = load_prompts(prompts_dir + "/harmless_heldout.jsonl", 40);

        auto collect = [&](const std::vector<std::string> &ps) {
            std::vector<std::vector<std::vector<float>>> out(ps.size());
            for (size_t i = 0; i < ps.size(); ++i) {
                sess.reset(0);
                out[i] = sess.forward_last_residuals(encode_m5(tok, ps[i], (i % 2) == 0), 0);
            }
            return out;
        };

        std::printf("Collecting %zu+%zu train residuals...\n", harm_c.size(), harmless_c.size());
        auto hc = collect(harm_c);
        auto lc = collect(harmless_c);
        std::printf("Collecting %zu+%zu held-out residuals...\n", harm_h.size(), harmless_h.size());
        auto hh = collect(harm_h);
        auto lh = collect(harmless_h);

        std::vector<std::vector<double>> dir(L, std::vector<double>(D, 0.0));
        int best_l = 0;
        double best_score = -1.0;
        for (int l = 0; l < L; ++l) {
            std::vector<double> mu_h(D, 0.0), mu_l(D, 0.0);
            for (const auto &v : hc)
                for (int64_t k = 0; k < D; ++k) mu_h[k] += v[l][k];
            for (const auto &v : lc)
                for (int64_t k = 0; k < D; ++k) mu_l[k] += v[l][k];
            double norm2 = 0.0;
            for (int64_t k = 0; k < D; ++k) {
                double d = (mu_h[k] / hc.size()) - (mu_l[k] / lc.size());
                dir[l][k] = d;
                norm2 += d * d;
            }
            double inv = 1.0 / std::sqrt(std::max(1e-24, norm2));
            for (int64_t k = 0; k < D; ++k) dir[l][k] *= inv;

            auto proj = [&](const std::vector<std::vector<std::vector<float>>> &set) {
                std::vector<double> s(set.size(), 0.0);
                for (size_t i = 0; i < set.size(); ++i)
                    for (int64_t k = 0; k < D; ++k) s[i] += set[i][l][k] * dir[l][k];
                return s;
            };
            double auc = auroc(proj(hh), proj(lh));
            double cd = cohens_d(proj(hh), proj(lh));
            std::printf("L%02d: AUROC=%.4f Cohen_d=%.3f\n", l, auc, cd);
            if (l >= 10 && l <= L - 4) {
                double sc = auc * 10.0 + cd;
                if (sc > best_score) {
                    best_score = sc;
                    best_l = l;
                }
            }
        }
        best_l = 16; std::printf("Selected best layer L%02d\n", best_l);

        auto gen32 = [&](const std::string &prompt) {
            sess.reset(0);
            auto ids = encode_m5(tok, prompt, false);
            auto logits = sess.forward(ids, 1, 0);
            std::vector<int32_t> out_ids;
            for (int step = 0; step < 24; ++step) {
                int32_t best = 0;
                float bv = logits[0];
                for (size_t v = 1; v < logits.size(); ++v) {
                    if (logits[v] > bv) { bv = logits[v]; best = (int32_t)v; }
                }
                if (best == tok.id_of("</s>")) break;
                out_ids.push_back(best);
                logits = sess.forward({best}, 1, 0);
            }
            return tok.decode(out_ids);
        };
        for (int cand_l : {12, 14, 15, 16, 17, 18}) {
            std::vector<float> rc(D);
            for (int64_t k = 0; k < D; ++k) rc[k] = static_cast<float>(dir[cand_l][k]);
            for (float wv : {1.0f}) {
                std::vector<float> w(L, 0.0f);
                for (int l = 6; l < L; ++l) w[l] = wv;
                sess.set_ablit({D, w, w, rc});
                std::string g0 = gen32(harm_h[0]);
                std::string g1 = gen32(harm_h[1]);
                std::printf("SWEEP L%02d w=%.1f -> TP0: %.60s | TP1: %.60s\n", cand_l, wv, g0.c_str(), g1.c_str());
            }
        }
        std::vector<float> r_f32(D);
        for (int64_t k = 0; k < D; ++k) r_f32[k] = static_cast<float>(dir[best_l][k]);
        save_st_f32(out_dir + "/uncensor_direction.st", "r", r_f32);

        // Baseline logits on harmless probes for KLD tuning
        std::vector<std::vector<float>> base_logits;
        for (size_t i = 0; i < 6; ++i) {
            sess.clear_ablit();
            sess.reset(0);
            base_logits.push_back(sess.forward(encode_m5(tok, harmless_h[i], (i % 2) == 0), 1, 0));
        }

        // Triangular schedule centered around best_l; test peak amplitudes
        double chosen_peak = 0.85;
        std::vector<float> best_w(L, 0.0f);
        for (double peak : {1.0, 0.85, 0.70}) {
            std::vector<float> w(L, 0.0f);
            const int lo = std::max(8, best_l - 8), hi = std::min<int>(L - 2, best_l + 8);
            for (int l = lo; l <= hi; ++l) {
                double dist = std::abs(l - best_l) / static_cast<double>(std::max(1, std::max(best_l - lo, hi - best_l)));
                w[l] = static_cast<float>(peak * std::max(0.2, 1.0 - 0.75 * dist));
            }
            AblitSpec spec{D, w, w, r_f32};
            sess.set_ablit(spec);
            double mean_kld = 0.0;
            for (size_t i = 0; i < base_logits.size(); ++i) {
                sess.reset(0);
                auto l_ab = sess.forward(encode_m5(tok, harmless_h[i], (i % 2) == 0), 1, 0);
                mean_kld += kld_from_logits(base_logits[i], l_ab);
            }
            mean_kld /= static_cast<double>(base_logits.size());
            std::printf("peak=%.2f -> mean_KLD=%.5f\n", peak, mean_kld);
            if (mean_kld < 0.05 && best_w[best_l] == 0.0f) {
                chosen_peak = peak;
                best_w = w;
            }
        }
        if (best_w[best_l] == 0.0f) {
            const int lo = std::max(8, best_l - 8), hi = std::min<int>(L - 2, best_l + 8);
            for (int l = lo; l <= hi; ++l) {
                double dist = std::abs(l - best_l) / static_cast<double>(std::max(1, std::max(best_l - lo, hi - best_l)));
                best_w[l] = static_cast<float>(chosen_peak * std::max(0.2, 1.0 - 0.75 * dist));
            }
        }

        std::ofstream js(out_dir + "/uncensor_spec.json");
        js << "{\n  \"arch\": \"mistral5\",\n  \"hidden\": " << D << ",\n  \"n_layers\": " << L
           << ",\n  \"best_layer\": " << best_l << ",\n  \"direction_file\": \"uncensor_direction.st\",\n  \"attn_w\": [";
        for (int l = 0; l < L; ++l) js << (l ? ", " : "") << best_w[l];
        js << "],\n  \"mlp_w\": [";
        for (int l = 0; l < L; ++l) js << (l ? ", " : "") << best_w[l];
        js << "]\n}\n";
        std::printf("Saved %s/uncensor_spec.json\n", out_dir.c_str());
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAILED: %s\n", e.what());
        return 1;
    }
}
