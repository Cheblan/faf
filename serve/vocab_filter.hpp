#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace faf {

class Tokenizer;

namespace vocab_filter {

enum Lang : uint32_t {
    Core  = 1u << 0,  // Mandatory: added special tokens, 256 raw bytes, whitespace, digits, ASCII/Unicode punct/code, single Greek math letters
    En    = 1u << 1,  // Mandatory base: English/code ASCII-Latin (Epoch 1)
    Eu    = 1u << 2,  // European Latin: Epoch-3 multilingual ASCII-Latin + European diacritics
    Ru    = 1u << 3,  // Cyrillic block (~18.6k)
    Zh    = 1u << 4,  // Han ideographs + CJK punct/fullwidth
    Ja    = 1u << 5,  // Kana (Hiragana/Katakana) + CJK punct/fullwidth (tag ja/jp also enables Zh)
    Ko    = 1u << 6,  // Hangul Syllables/Jamo + CJK punct/fullwidth
    Ar    = 1u << 7,  // Arabic & Persian (excluding U+FEFF BOM)
    Other = 1u << 8,  // Vietnamese, Thai, Indic, Greek non-math, Hebrew, rare scripts & Emoji
};

struct FilterSpec {
    bool all = false;
    uint32_t langs = 0;
    std::string canonical = "all";
    bool follow = false;  // 'auto': draft over the English rows, and over all rows while the text leaves them
};

// Parse '--mtp-vocab-filter' specification string:
//   - "auto": the 'en' rows, and all rows for a conversation whose recent tokens leave them (DraftScope)
//   - "all" (or "full"): full unfiltered vocabulary
//   - "en" or '+'-separated tags combined with 'en':
//       en, eu, ru (alias cyrillic), zh (alias cn), ja (alias jp), ko (alias kr), ar (alias fa), other
// Throws via FAF_FAIL on unknown tags, non-'+' delimiters (e.g. ','), missing mandatory 'en'/'core', or mixing with 'all'.
FilterSpec parse_filter(const std::string &spec_raw);

inline bool is_all(const FilterSpec &spec) {
    return spec.all;
}

// Retain sorted original token IDs in [0, max_vocab) matching `spec`.
// Crashes immediately (abort) if called on a non-'all' spec missing Core or En.
// If out_eu_ascii_start != nullptr, writes the auto-detected multilingual Epoch-3 ASCII-Latin start ID.
std::vector<int32_t> filter_vocabulary(const Tokenizer &tok, const FilterSpec &spec, int64_t max_vocab,
                                       int64_t *out_eu_ascii_start = nullptr);

// 'auto': the draft head's row order - the filter's rows first, then every other id below max_vocab, both ascending. A
// step over the first ids.size() rows reads exactly what a head built from `ids` alone holds.
std::vector<int32_t> rows_then_rest(const std::vector<int32_t> &ids, int64_t max_vocab);
// 1 for each id in [0, max_vocab) that is not in `ids`.
std::vector<uint8_t> outside_mask(const std::vector<int32_t> &ids, int64_t max_vocab);

// 'auto', per request: whether drafts are scored over all rows. Widens when at least kWiden of the last kWindow tokens
// are outside the filter, narrows again when at most kNarrow are. A function of the tokens alone, so greedy runs repeat.
class DraftScope {
public:
    static constexpr int kWindow = 64, kWiden = 8, kNarrow = 2;
    // The tokens so far are seq, then id. Returns whether the scope changed.
    bool update(const std::vector<uint8_t> &outside, const std::vector<int32_t> &seq, int32_t id);
    bool wide() const { return wide_; }

private:
    bool wide_ = false;
};

// Deterministic calibration cache key segment combining canonical spec, row count, and 64-bit hash of retained IDs.
std::string cache_key(const FilterSpec &spec, const std::vector<int32_t> &ids);

}  // namespace vocab_filter
}  // namespace faf
