#pragma once

// Gemma4Unified tokenizer for LTX-2.5 — the front end of the video text encoder.
//
// Reproduces HuggingFace AutoTokenizer.from_pretrained(<tokenizer dir>) for the Gemma4
// SentencePiece-BPE tokenizer.json, byte for byte (pinned against the `tokenizers` library on
// the real checkpoint: the parity prompt, whitespace/punctuation/number runs, latin accents,
// emoji and CJK all match id-for-id). The pipeline it mirrors:
//
//   normalizer   Replace " " -> U+2581 (every space, no collapsing)
//   pre-tokenizer Split on " " is a no-op after the normalizer (no U+0020 remains): the whole
//                normalized string is ONE BPE segment
//   model        BPE over Unicode code points: every code point is a single-char vocab entry
//                (the 262144 vocab covers latin, emoji, CJK, ...); repeatedly merge the
//                adjacent pair with the lowest merge rank (leftmost wins ties) until none apply
//   post         TemplateProcessing "single" adds no special tokens, so add_special_tokens is
//                a no-op and encode() returns exactly the BPE ids
//   decoder      Replace U+2581 -> " " + ByteFallback (decode side; not needed for encode)
//
// A code point missing from the vocab throws (the reference would byte-fallback it; that is a
// follow-up — prompts in any script the vocab covers work today).

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace strix {

class GemmaTokenizer {
public:
    // Loads tokenizer.json. Throws on a malformed file or a missing model/vocab/merges section.
    explicit GemmaTokenizer(const std::string &tokenizer_json_path);

    // Encodes text to token ids (no specials appended). Mirrors HF encode(text, add_special_tokens=True).
    std::vector<int32_t> encode(const std::string &text) const;

    int64_t vocab_size() const { return vocab_size_; }

    // The piece string for a token id (empty if out of range). For debugging / decode side.
    std::string id_to_token(int64_t id) const;

private:
    int64_t vocab_size_ = 0;
    std::unordered_map<std::string, int32_t> by_text_; // piece -> id
    std::vector<std::string> ids_;                     // id -> piece
    // (id_a << 32 | id_b) -> (rank, merged_id); rank = index in the merges array (0 = highest priority).
    std::unordered_map<uint64_t, std::pair<int64_t, int32_t>> merges_;
};

} // namespace strix
