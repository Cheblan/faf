#include "serve/resume_loss.hpp"

#include <algorithm>

#include "common/check.hpp"
#include "serve/log.hpp"
#include "serve/tokenizer.hpp"

namespace faf {

RealignResult realign_prompt_tokens(std::vector<int32_t> &prompt, const std::vector<int32_t> &live_seq,
                                    const Tokenizer &tok, int64_t min_lcp) {
    const int64_t P = (int64_t)prompt.size();
    const int64_t L = (int64_t)live_seq.size();
    const int64_t n = std::min(P, L);
    int64_t lcp = 0;
    while (lcp < n && prompt[(size_t)lcp] == live_seq[(size_t)lcp]) ++lcp;
    // Never touch token 0 (may hold an uncensor cache tag) or anything before min_lcp (system/user/prior prompt).
    if (lcp < 1 || lcp < min_lcp || lcp >= P || lcp >= L) return {lcp, 0, false};

    const int32_t vocab_sz = tok.size();
    int64_t pi = lcp, li = lcp;
    size_t pb = 0, lb = 0;
    int64_t best_pi = -1, best_li = -1;
    bool saw_mismatch_id = false;
    while (pi < P && li < L) {
        const int32_t pid = prompt[(size_t)pi];
        const int32_t lid = live_seq[(size_t)li];
        if (pid < 0 || pid >= vocab_sz || lid < 0 || lid >= vocab_sz) break;
        if (pb == 0 && lb == 0) {
            if (pid == lid) {
                ++pi, ++li;
                // Only record a candidate after we actually bridged a differing token slice, keeping >= 1 suffix token.
                if (saw_mismatch_id && pi < P) {
                    best_pi = pi;
                    best_li = li;
                }
                continue;
            }
            // Never split or merge across control/added tokens.
            if (tok.is_added(pid) || tok.is_added(lid)) break;
            saw_mismatch_id = true;
        }
        const std::string &pbytes = tok.token_bytes(pid);
        const std::string &lbytes = tok.token_bytes(lid);
        if (pbytes.empty() || lbytes.empty()) break;
        // Guard against advancing into an added token mid-slice.
        if ((pb == 0 && tok.is_added(pid)) || (lb == 0 && tok.is_added(lid))) break;
        if (pbytes[pb] != lbytes[lb]) break;
        ++pb, ++lb;
        if (pb == pbytes.size()) {
            pb = 0;
            ++pi;
        }
        if (lb == lbytes.size()) {
            lb = 0;
            ++li;
        }
        if (pb == 0 && lb == 0 && saw_mismatch_id) {
            // Keep at least 1 token past best_li so resume_point always has a valid suffix to prefill.
            if (P - pi >= 1) {
                best_pi = pi;
                best_li = li;
            }
        }
    }
    if (best_li <= lcp || best_pi <= lcp) return {lcp, 0, false};

    std::vector<int32_t> updated;
    updated.reserve((size_t)best_li + (size_t)(P - best_pi));
    updated.insert(updated.end(), live_seq.begin(), live_seq.begin() + best_li);
    updated.insert(updated.end(), prompt.begin() + best_pi, prompt.end());
    if ((int64_t)updated.size() <= best_li) return {lcp, 0, false};
    prompt = std::move(updated);
    return {best_li, best_li - lcp, true};
}

std::string describe_prompt_position(const std::vector<int32_t> &prompt, int64_t at, int32_t im_start) {
    FAF_CHECK(at >= 0, "describe_prompt_position: token ", at, " (want >= 0)");
    const int64_t P = (int64_t)prompt.size();
    if (at >= P) return "at the prompt's end";
    std::vector<int64_t> starts;
    for (int64_t k = 0; k < P; ++k)
        if (prompt[(size_t)k] == im_start) starts.push_back(k);
    if (starts.empty() || at < starts[0]) return "before the first message";
    const size_t m = (size_t)(std::upper_bound(starts.begin(), starts.end(), at) - starts.begin()) - 1;
    const int64_t first = starts[m], last = (m + 1 < starts.size() ? starts[m + 1] : P) - 1;
    return "in message " + fmt_n((long long)(m + 1)) + " of " + fmt_n((long long)starts.size()) + " (" +
           (m == 0 ? "the system prompt, " : "") + "tokens " + fmt_n((long long)first) + "-" + fmt_n((long long)last) + ")";
}

std::string resume_loss_text(const std::vector<int32_t> &prompt, int64_t start, int64_t common, int64_t their_n,
                             const std::string &what, int32_t im_start) {
    const int64_t P = (int64_t)prompt.size();
    FAF_CHECK(P >= 1 && start >= 0 && start < P, "resume_loss_text: resumed at ", start, " of a ", P, "-token prompt");
    FAF_CHECK(common >= 0 && common <= std::min(P, their_n), "resume_loss_text: ", common, " tokens shared by a ",
                P, "-token prompt and a ", their_n, "-token state (", what, ")");
    const int64_t lost = std::min(common, P - 1) - start;
    if (lost < kResumeLossReportTokens) return "";
    const std::string head = "resume lost " + fmt_n((long long)lost) + " tokens: ";
    if (common == P)  // the prompt is a prefix of the state: nothing differs, the state is just further along
        return head + "the prompt ends inside " + what + " (" + fmt_n((long long)their_n) +
               " tokens) - a recurrent state can't step back";
    if (common == their_n)  // the state is a full prefix of the prompt, yet it wasn't resumed from
        return head + what + " covers the first " + fmt_n((long long)their_n) + " tokens but couldn't be resumed from";
    return head + "the prompt differs from " + what + " (" + fmt_n((long long)their_n) + " tokens) at token " +
           fmt_n((long long)common) + ", " + describe_prompt_position(prompt, common, im_start);
}

}  // namespace faf
