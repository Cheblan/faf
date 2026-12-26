#include "serve/token_mask.hpp"

#include "common/check.hpp"
#include "serve/json.hpp"

#include <algorithm>
#include <bitset>
#include <limits>
#include <string_view>

namespace faf {

TokenMasker::TokenMasker(const Tokenizer &tokenizer, int32_t mask_rows) : mask_rows_(mask_rows) {
    FAF_CHECK(mask_rows >= tokenizer.size(), "TokenMasker: mask_rows ", mask_rows,
                " must cover the tokenizer's ", tokenizer.size(), " ids (the logits row width)");
    // Try to prove that every complete unescaped character loops back to the same
    // grammar state. Node 0 is a character boundary. A valid UTF-8 lead determines
    // the number of continuation bytes, so (node, byte) determines the next node.
    literal_mask_.resize(mask_words());
    std::bitset<256 * 256> seen;
    const auto index_literal = [&](std::string_view bytes, int32_t id) {
        if (!json::valid_utf8(bytes) || std::any_of(bytes.begin(), bytes.end(), [](unsigned char b) {
                return b < 0x20 || b == '"' || b == '\\';
            })) return;
        literal_mask_[static_cast<size_t>(id) >> 5] |= 1u << (id & 31);
        uint8_t from = 0;
        for (size_t i = 0; i < bytes.size(); ++i) {
            const uint8_t b = static_cast<uint8_t>(bytes[i]);
            const bool more = i + 1 < bytes.size() && (bytes[i + 1] & 0xc0) == 0x80;
            // Up to three interior nodes per lead. The largest is 3 + 3 * (0xf4 - 0xc0).
            const uint8_t to = !more ? 0 : from ? from + 1 : 1 + 3 * (b - 0xc0);
            const size_t key = from * 256 + b;
            if (!seen[key]) {
                seen.set(key);
                literal_steps_.push_back({from, b, to});
            }
            from = to;
        }
    };
    struct Token {
        std::string_view bytes;
        int32_t id;
        uint16_t shared = 0;
    };
    std::vector<Token> tokens;
    tokens.reserve(tokenizer.size());
    for (int32_t id = 0; id < tokenizer.size(); ++id) {
        if (tokenizer.is_added(id)) continue;
        const std::string &bytes = tokenizer.token_bytes(id);
        if (bytes.empty()) continue;
        FAF_CHECK(bytes.size() < std::numeric_limits<uint16_t>::max(), "TokenMasker: token ", id, " has ",
                    bytes.size(), " bytes, more than a uint16 prefix length holds");
        index_literal(bytes, id);
        tokens.push_back({bytes, id});
        longest_token_ = std::max(longest_token_, bytes.size());
    }
    FAF_CHECK(!tokens.empty(), "TokenMasker: the tokenizer has no plain (non-added, non-empty) tokens");
    std::sort(tokens.begin(), tokens.end(), [](const Token &a, const Token &b) { return a.bytes < b.bytes; });

    // Each token contributes only its suffix after the previous token's common prefix. Count first so
    // growth of the edge array cannot double the resident footprint of the engine's vocabulary index.
    size_t count = 0;
    std::string_view previous;
    for (auto &[bytes, id, shared] : tokens) {
        while (shared < previous.size() && shared < bytes.size() && previous[shared] == bytes[shared]) ++shared;
        count += bytes.size() - shared;
        previous = bytes;
    }
    FAF_CHECK(count <= std::numeric_limits<uint32_t>::max(), "TokenMasker: vocabulary trie exceeds 32-bit offsets");
    edges_.reserve(count);
    // The open path is the previous token. A shorter common prefix closes the remaining subtrees.
    std::vector<uint32_t> path;
    auto close_to = [&](size_t depth) {
        while (path.size() > depth) {
            edges_[path.back()].end = static_cast<uint32_t>(edges_.size());
            path.pop_back();
        }
    };
    for (const auto &[bytes, id, shared] : tokens) {
        close_to(shared);
        for (size_t d = shared; d < bytes.size(); ++d) {
            path.push_back(static_cast<uint32_t>(edges_.size()));
            edges_.push_back({-1, 0, static_cast<uint16_t>(d), static_cast<uint8_t>(bytes[d])});
        }
        FAF_CHECK(edges_.back().id == -1, "TokenMasker: duplicate byte string for token ", id, " and ",
                    edges_.back().id);
        edges_.back().id = id;  // Tokenizer guarantees unique byte strings, sorted prefixes come first.
        if (!allowed(literal_mask_, id)) {
            // In preorder the already indexed part of this path is exactly its
            // common prefix with the previous exceptional token.
            const auto first = other_edges_.empty() ? path.begin()
                                                    : std::upper_bound(path.begin(), path.end(), other_edges_.back());
            other_edges_.insert(other_edges_.end(), first, path.end());
        }
    }
    close_to(0);
}

std::vector<uint32_t> TokenMasker::compute(grammar::GrammarAutomaton &automaton, int32_t state) const {
    FAF_CHECK(state >= 0 && static_cast<size_t>(state) < automaton.state_count(), "TokenMasker::compute: state ",
                state, " outside the automaton's [0, ", automaton.state_count(), ")");
    // JSON strings revisit a few states for many vocabulary bytes. Cache exact transitions for this walk
    // only, avoiding a shared automaton lock per edge. A collision just replaces the entry.
    struct Transition {
        int32_t from = -1;
        int32_t to = -1;
    };
    Transition recent[16][256];
    const auto step = [&](int32_t from, uint8_t byte) {
        auto &entry = recent[from & 15][byte];
        if (entry.from != from) entry = {from, automaton.next(from, byte)};
        return entry.to;
    };
    // Steps are in first-visit order, so each source already has a state. If the
    // mapping is consistent, every literal token takes a live path from 0 to 0.
    // Bounded strings, enums and partial characters can require the full trie.
    const auto literal_loops = [&] {
        int32_t nodes[256];
        std::fill_n(nodes, 256, -1);
        nodes[0] = state;
        for (const auto [from, byte, to] : literal_steps_) {
            const int32_t next = step(nodes[from], byte);
            if (next == grammar::GrammarAutomaton::kDead || (nodes[to] != -1 && nodes[to] != next)) return false;
            nodes[to] = next;
        }
        return true;
    };
    std::vector<int32_t> states_by_depth(longest_token_ + 1);
    states_by_depth[0] = state;
    if (literal_loops()) {
        auto mask = literal_mask_;
        for (uint32_t i : other_edges_) {
            const Edge &edge = edges_[i];
            const int32_t from = states_by_depth[edge.depth];
            const int32_t next = from == grammar::GrammarAutomaton::kDead ? from : step(from, edge.byte);
            states_by_depth[edge.depth + 1] = next;
            if (next != grammar::GrammarAutomaton::kDead && edge.id >= 0)
                mask[static_cast<size_t>(edge.id) >> 5] |= 1u << (edge.id & 31);
        }
        return mask;
    }
    std::vector<uint32_t> mask(static_cast<size_t>(mask_words()), 0u);
    for (size_t i = 0; i < edges_.size();) {
        const Edge &edge = edges_[i];
        const int32_t from = states_by_depth[edge.depth];
        const int32_t next = step(from, edge.byte);
        if (next == grammar::GrammarAutomaton::kDead) {
            i = edge.end;
            continue;
        }
        states_by_depth[edge.depth + 1] = next;
        if (edge.id >= 0) mask[static_cast<size_t>(edge.id) >> 5] |= 1u << (edge.id & 31);
        ++i;
    }
    return mask;
}

std::shared_ptr<const std::vector<uint32_t>> TokenMasker::mask(grammar::GrammarAutomaton &automaton,
                                                               int32_t state) const {
    if (std::shared_ptr<const std::vector<uint32_t>> cached = automaton.cached_mask(state, this)) return cached;
    std::vector<uint32_t> fresh = compute(automaton, state);  // computed outside any automaton lock (its next()
    return automaton.store_mask(state, this, std::move(fresh));  // takes them itself; concurrent misses converge)
}

}  // namespace faf
