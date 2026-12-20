#pragma once

// UMT5 sentencepiece tokenizer for Wan2.2 — the front end of the video text encoder.
//
// Reproduces HuggingFace AutoTokenizer.from_pretrained(<tokenizer dir>) with
// encode(text, add_special_tokens=True) and no padding, byte for byte, from the model's
// tokenizer.json. The pipeline it mirrors (pinned against the `tokenizers` library on the
// real checkpoint, 92/92 prompts incl. unicode/emoji/punctuation/whitespace):
//
//   normalizer   collapse every run of spaces to a single space  (regex " {2,}" -> " ")
//   metaspace    split on ' ', prepend U+2581 to each word, drop a leading bare U+2581
//   model        unigram: each word is segmented by a max-sum-score DP over the vocab's
//                [piece, log-prob] table; a character no piece can cover falls back to
//                <unk> (a last-resort transition, never preferred over a real piece)
//   post         append the eos token (</s>)
//
// This is the Unigram sentencepiece family (model.type == "Unigram"); the vocab is a flat
// list of [piece, score] pairs indexed by token id. Byte-level BPE (the LLM tokenizer in
// serve/tokenizer.hpp) is a different algorithm and is not used here.

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace strix {

class WanTokenizer {
public:
    // Loads tokenizer.json. Throws on a malformed file or a missing model/vocab section.
    explicit WanTokenizer(const std::string &tokenizer_json_path);

    // Encodes text to token ids with eos appended. Mirrors HF encode(text, add_special_tokens=True).
    std::vector<int32_t> encode(const std::string &text) const;

    int64_t vocab_size() const { return vocab_size_; }
    int64_t unk_id() const { return unk_id_; }
    int64_t eos_id() const { return eos_id_; }

    // The piece string for a token id (empty if out of range). For debugging / decode side.
    const std::string &piece(int64_t id) const {
        static const std::string kEmpty;
        return (id >= 0 && id < (int64_t)pieces_.size()) ? pieces_[(size_t)id] : kEmpty;
    }

private:
    // Transparent string_view hashing so the DP can probe substring views without allocating.
    struct SvHash {
        using is_transparent = void;
        size_t operator()(std::string_view s) const noexcept { return std::hash<std::string_view>{}(s); }
    };
    struct SvEq {
        using is_transparent = void;
        bool operator()(std::string_view a, std::string_view b) const noexcept { return a == b; }
    };

    // Unigram-segment one metaspace chunk (a U+2581-prefixed word) into vocab ids.
    void unigram(const std::string &chunk, std::vector<int32_t> &out) const;

    std::vector<std::string> pieces_;               // id -> piece (UTF-8)
    std::vector<double> scores_;                    // id -> unigram log-prob
    std::unordered_map<std::string, int32_t, SvHash, SvEq> piece_to_id_;
    int64_t unk_id_ = 3;
    int64_t eos_id_ = 1;
    int64_t vocab_size_ = 0;
    int max_piece_bytes_ = 1;  // longest piece in bytes; bounds the DP's inner scan
};

}  // namespace strix
