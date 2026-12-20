#include "serve/wan_tokenizer.hpp"

#include "common/check.hpp"
#include "serve/json.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>

namespace strix {

namespace {

std::string read_whole_file(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    STRIX_CHECK(f.good(), "wan_tokenizer: cannot open ", path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// Collapse every run of spaces to a single space. Equivalent to the normalizer's regex
// " {2,}" -> " " (a 1-space run is already one space; a >=2 run becomes one).
std::string normalize_spaces(const std::string &s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        if (s[i] == ' ') {
            while (i < s.size() && s[i] == ' ') ++i;
            out.push_back(' ');
        } else {
            out.push_back(s[i++]);
        }
    }
    return out;
}

// Split on a single character (Python str.split(' ') semantics: keeps empty leading/trailing
// fields, and a string with no delimiter yields one field).
std::vector<std::string> split_char(const std::string &s, char delim) {
    std::vector<std::string> out;
    size_t start = 0;
    while (true) {
        size_t pos = s.find(delim, start);
        if (pos == std::string::npos) {
            out.push_back(s.substr(start));
            break;
        }
        out.push_back(s.substr(start, pos - start));
        start = pos + 1;
    }
    return out;
}

// UTF-8 lead-byte length. Continuation/invalid bytes are treated as length 1 (defensive: valid
// input never lands here, and a stray byte then degrades to one <unk> rather than desyncing).
int utf8_len(unsigned char c) {
    if (c < 0x80) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;
}

constexpr const char *kMetaSpace = "\xe2\x96\x81";  // U+2581 SQUARE UP TO ONE (word boundary)

}  // namespace

WanTokenizer::WanTokenizer(const std::string &tokenizer_json_path) {
    std::string text = read_whole_file(tokenizer_json_path);
    json::Value root = json::Value::parse(text);

    const json::Value *model = root.find("model");
    STRIX_CHECK(model != nullptr, "wan_tokenizer: ", tokenizer_json_path, " has no 'model' section");
    const json::Value *type = model->find("type");
    STRIX_CHECK(type != nullptr && type->as_string("type") == "Unigram",
                "wan_tokenizer: expected a Unigram sentencepiece model, got ",
                type ? type->as_string("type") : std::string("<none>"));

    if (const json::Value *unk = model->find("unk_id")) unk_id_ = unk->as_int("unk_id");

    const json::Value *vocab_v = model->find("vocab");
    STRIX_CHECK(vocab_v != nullptr && vocab_v->is_array(), "wan_tokenizer: model.vocab missing or not an array");
    const std::vector<json::Value> &vocab = vocab_v->as_array("model.vocab");
    vocab_size_ = (int64_t)vocab.size();
    STRIX_CHECK(vocab_size_ > 0, "wan_tokenizer: empty vocab");
    pieces_.resize((size_t)vocab_size_);
    scores_.resize((size_t)vocab_size_);
    piece_to_id_.reserve((size_t)vocab_size_ * 2);
    int max_bytes = 1;
    for (int64_t i = 0; i < vocab_size_; ++i) {
        const std::vector<json::Value> &entry = vocab[(size_t)i].as_array("model.vocab[i]");
        STRIX_CHECK(entry.size() == 2, "wan_tokenizer: vocab entry ", i, " is not [piece, score]");
        const std::string &piece = entry[0].as_string("model.vocab[i][0]");
        scores_[(size_t)i] = entry[1].as_double("model.vocab[i][1]");
        pieces_[(size_t)i] = piece;
        max_bytes = std::max<int>(max_bytes, (int)piece.size());
        piece_to_id_.emplace(piece, (int32_t)i);
    }
    max_piece_bytes_ = max_bytes;

    // eos: the post-processor appends the </s> special token; resolve its id from
    // post_processor.special_tokens["</s>"].ids[0], falling back to the UMT5 convention (1).
    eos_id_ = 1;
    if (const json::Value *pp = root.find("post_processor")) {
        if (const json::Value *st = pp->find("special_tokens")) {
            if (const json::Value *eos = st->find("</s>")) {
                if (const json::Value *ids = eos->find("ids")) {
                    if (ids->is_array() && !ids->as_array("ids").empty())
                        eos_id_ = ids->as_array("ids")[0].as_int("ids[0]");
                }
            }
        }
    }
    STRIX_CHECK(eos_id_ >= 0 && eos_id_ < vocab_size_, "wan_tokenizer: eos id ", eos_id_, " out of range");
}

void WanTokenizer::unigram(const std::string &chunk, std::vector<int32_t> &out) const {
    const int n = (int)chunk.size();
    out.clear();
    if (n == 0) return;

    constexpr double kNeg = -1e30;     // unreachable sentinel
    constexpr double kUnk = -1e9;      // last-resort <unk>; always worse than any real piece sum
    const int unk = (int)unk_id_;

    std::vector<double> best_score((size_t)n + 1, kNeg);
    std::vector<int> best_prev((size_t)n + 1, -1);
    std::vector<int> best_piece((size_t)n + 1, -1);
    best_score[0] = 0.0;

    for (int i = 0; i < n;) {
        const int clen = utf8_len((unsigned char)chunk[(size_t)i]);
        if (best_score[(size_t)i] != kNeg) {
            const int hi = std::min(n, i + max_piece_bytes_);
            for (int j = i + 1; j <= hi; ++j) {
                std::string_view sv(chunk.data() + i, (size_t)(j - i));
                auto it = piece_to_id_.find(sv);
                if (it == piece_to_id_.end()) continue;
                const int pid = it->second;
                const double ns = best_score[(size_t)i] + scores_[(size_t)pid];
                if (ns > best_score[(size_t)j]) {
                    best_score[(size_t)j] = ns;
                    best_prev[(size_t)j] = i;
                    best_piece[(size_t)j] = pid;
                }
            }
            if (i + clen <= n) {
                const double ns = best_score[(size_t)i] + kUnk;
                if (ns > best_score[(size_t)(i + clen)]) {
                    best_score[(size_t)(i + clen)] = ns;
                    best_prev[(size_t)(i + clen)] = i;
                    best_piece[(size_t)(i + clen)] = unk;
                }
            }
        }
        i += clen;
    }

    // Backtrack from the end. <unk> is always reachable (it covers one character at a time),
    // so best_score[n] is finite; the guard is belt-and-braces.
    STRIX_CHECK(best_score[(size_t)n] != kNeg, "wan_tokenizer: unsegmentable chunk");
    out.reserve(8);
    for (int k = n; k > 0;) {
        out.push_back((int32_t)best_piece[(size_t)k]);
        k = best_prev[(size_t)k];
    }
    std::reverse(out.begin(), out.end());
}

std::vector<int32_t> WanTokenizer::encode(const std::string &text) const {
    const std::string norm = normalize_spaces(text);
    const std::vector<std::string> words = split_char(norm, ' ');

    std::vector<std::string> chunks;
    chunks.reserve(words.size());
    for (const std::string &w : words) chunks.push_back(std::string(kMetaSpace) + w);
    if (!chunks.empty() && chunks.front() == kMetaSpace) chunks.erase(chunks.begin());

    std::vector<int32_t> ids;
    for (const std::string &ch : chunks) {
        std::vector<int32_t> seg;
        unigram(ch, seg);
        ids.insert(ids.end(), seg.begin(), seg.end());
    }
    ids.push_back((int32_t)eos_id_);
    return ids;
}

}  // namespace strix
