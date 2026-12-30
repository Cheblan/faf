#pragma once

// Why a request resumed short of what an earlier state shared with it. The model's recurrent (GDN) layers resume only
// on an exact prefix: one changed token ahead of a conversation - a client rebuilding its system prompt, pruning old
// tool output - costs a prefill of everything after it. One day that was 8 cold prefills of 84k-180k tokens (an
// opencode plugin re-rendering memories into the system prompt), found only by comparing the saved system-prefix sizes
// across turns. This names the token and the message where the prompt left the nearest saved state, so the log says it
// at once.

#include <cstdint>
#include <string>
#include <vector>

namespace faf {

class Tokenizer;

// Lost tokens below this aren't reported: a new turn routinely re-renders the previous answer (thinking dropped), a
// few hundred tokens behind the resume point.
constexpr int64_t kResumeLossReportTokens = 512;
// At or above this the line is a warning (yellow in journalctl): seconds of prefill.
constexpr int64_t kResumeLossWarnTokens = 8192;

// Result of lossless byte-exact realignment of a replayed assistant reply against the slot's live token stream.
// Re-tokenizing a joined conversation across a BPE boundary can yield different token IDs for the exact same UTF-8
// bytes that the model actually sampled; replacing only the byte-identical range restores exact prefix reuse without
// changing a single byte of text or crossing any added/control token.
struct RealignResult {
    int64_t new_lcp = 0;       // longest common token prefix with live_seq after realignment
    int64_t saved_tokens = 0;  // additional matching tokens gained (0 when unchanged)
    bool changed = false;      // true iff prompt was rewritten
};

// Realigns `prompt` to match `live_seq` wherever they diverge at or after `min_lcp` (>= 1) while decoding to the
// exact same raw bytes (never crossing mismatched added tokens, always keeping at least one token past `new_lcp`
// so prefill/resume has a valid boundary). Pure and lossless: tok.decode(after) == tok.decode(before).
RealignResult realign_prompt_tokens(std::vector<int32_t> &prompt, const std::vector<int32_t> &live_seq,
                                    const Tokenizer &tok, int64_t min_lcp);

// Where token `at` of prompt sits, by message (a message starts at an <|im_start|>, id im_start): "in message 1 of
// 184 (the system prompt, tokens 0-14544)", "in message 57 of 184 (tokens 51234-51899)"; "at the prompt's end" for
// at >= prompt size; "before the first message" for tokens ahead of the first <|im_start|>.
std::string describe_prompt_position(const std::vector<int32_t> &prompt, int64_t at, int32_t im_start);

// The log text for a request that resumed at `start` although `their` - an earlier state holding `their_n` tokens,
// named by `what` ("the live session", "the prompt cache's turn entry (...)") - shared its first `common` tokens with
// the prompt. Empty when fewer than kResumeLossReportTokens were lost. A resume keeps at least the prompt's last token
// to prefill, so at most prompt size - 1 tokens can be lost. Throws on inconsistent arguments.
std::string resume_loss_text(const std::vector<int32_t> &prompt, int64_t start, int64_t common, int64_t their_n,
                             const std::string &what, int32_t im_start);

}  // namespace faf
