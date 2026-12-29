#include "serve/gemma_tokenizer.hpp"

#include "common/check.hpp"
#include "serve/json.hpp"
#include "serve/unicode.hpp"

#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <utility>

namespace strix {
namespace {

std::string read_whole_file(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    STRIX_CHECK(f.good(), "gemma_tokenizer: cannot open ", path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

} // namespace

GemmaTokenizer::GemmaTokenizer(const std::string &tokenizer_json_path) {
    const std::string text = read_whole_file(tokenizer_json_path);
    const json::Value root = json::Value::parse(text);
    const std::string p = "'" + tokenizer_json_path + "'";

    const json::Value *model = root.find("model");
    STRIX_CHECK(model != nullptr && model->is_object(), "gemma_tokenizer: ", p, " has no model object");
    const json::Value *type = model->find("type");
    STRIX_CHECK(type != nullptr && type->is_string() && type->as_string("model.type") == "BPE",
                "gemma_tokenizer: expected a BPE model, got ",
                type == nullptr ? "<missing>" : type->as_string("model.type").c_str());

    const json::Value *vocab_v = model->find("vocab");
    STRIX_CHECK(vocab_v != nullptr && vocab_v->is_object(), "gemma_tokenizer: ", p, " model has no vocab object");
    const auto &vocab = vocab_v->as_object("model.vocab");
    vocab_size_ = static_cast<int64_t>(vocab.size());
    by_text_.reserve(static_cast<size_t>(vocab.size()) * 2u);
    ids_.resize(static_cast<size_t>(vocab.size()));
    for (const auto &[piece, val] : vocab) {
        const int64_t id = val.as_int("model.vocab[piece]");
        STRIX_CHECK(id >= 0 && id < vocab_size_, "gemma_tokenizer: vocab id ", id, " out of range for piece '",
                    piece, "'");
        by_text_.emplace(piece, static_cast<int32_t>(id));
        ids_[static_cast<size_t>(id)] = piece;
    }

    const json::Value *merges_v = model->find("merges");
    STRIX_CHECK(merges_v != nullptr && merges_v->is_array(), "gemma_tokenizer: ", p, " model has no merges array");
    const auto &merges = merges_v->as_array("model.merges");
    merges_.reserve(merges.size() * 2u);
    for (size_t r = 0; r < merges.size(); ++r) {
        std::string a, b;
        if (merges[r].is_string()) {
            const std::string &m = merges[r].as_string("merge");
            const size_t sp = m.find(' ');
            STRIX_CHECK(sp != std::string::npos, "gemma_tokenizer: merge ", r, " is not 'a b': '", m, "'");
            a = m.substr(0, sp);
            b = m.substr(sp + 1);
        } else {
            const auto &pair = merges[r].as_array("merge");
            STRIX_CHECK(pair.size() == 2, "gemma_tokenizer: merge ", r, " has ", pair.size(), " parts, expected 2");
            a = pair[0].as_string("merge");
            b = pair[1].as_string("merge");
        }
        const auto ia = by_text_.find(a);
        const auto ib = by_text_.find(b);
        STRIX_CHECK(ia != by_text_.end() && ib != by_text_.end(), "gemma_tokenizer: merge ", r,
                    " references a symbol missing from the vocab");
        const std::string merged = a + b;
        const auto im = by_text_.find(merged);
        STRIX_CHECK(im != by_text_.end(), "gemma_tokenizer: merge ", r, " result '", merged,
                    "' is missing from the vocab");
        merges_.emplace(((uint64_t)(uint32_t)ia->second << 32) | (uint32_t)ib->second,
                        std::make_pair(static_cast<int64_t>(r), im->second));
    }
}

std::vector<int32_t> GemmaTokenizer::encode(const std::string &text) const {
    // Normalizer: every U+0020 -> U+2581 (no collapsing, no other replacement).
    std::string norm;
    norm.reserve(text.size() + 16);
    for (const char c : text) {
        if (c == ' ') {
            norm += "\xe2\x96\x81"; // U+2581
        } else {
            norm += c;
        }
    }

    // The Split-on-" " pre-tokenizer is a no-op once no U+0020 remains: one BPE segment. Split it
    // into code points; every one must be a single-char vocab entry.
    const std::vector<uint32_t> cps = unicode::decode_utf8(norm, "GemmaTokenizer::encode");
    std::vector<int32_t> ids;
    ids.reserve(cps.size());
    std::string piece;
    for (const uint32_t cp : cps) {
        piece.clear();
        unicode::append_utf8(piece, cp);
        const auto it = by_text_.find(piece);
        if (it == by_text_.end()) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "U+%04X", cp);
            STRIX_CHECK(false, "gemma_tokenizer: code point ", buf,
                        " is not in the vocab (byte fallback is not implemented)");
        }
        ids.push_back(it->second);
    }

    // BPE: repeatedly merge the adjacent pair with the lowest rank; leftmost wins ties.
    while (ids.size() >= 2) {
        int64_t best_rank = std::numeric_limits<int64_t>::max();
        size_t best = ids.size();
        for (size_t i = 0; i + 1 < ids.size(); ++i) {
            const auto it = merges_.find(((uint64_t)(uint32_t)ids[i] << 32) | (uint32_t)ids[i + 1]);
            if (it != merges_.end() && it->second.first < best_rank) {
                best_rank = it->second.first;
                best = i;
            }
        }
        if (best == ids.size()) break;
        const auto it = merges_.find(((uint64_t)(uint32_t)ids[best] << 32) | (uint32_t)ids[best + 1]);
        ids[best] = it->second.second;
        ids.erase(ids.begin() + static_cast<ptrdiff_t>(best) + 1);
    }
    return ids;
}

std::string GemmaTokenizer::id_to_token(int64_t id) const {
    if (id < 0 || id >= vocab_size_) return {};
    return ids_[static_cast<size_t>(id)];
}

} // namespace strix
