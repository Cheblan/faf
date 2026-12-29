// Encodes a JSON array of prompts with the Gemma4 tokenizer and writes the token ids (one line per
// prompt, space-separated) for comparison against the `tokenizers` library's reference. A JSON array
// (not one-prompt-per-line) so prompts with newlines/tabs/quotes survive.
// Usage: check_gemma_tokenizer <tokenizer.json> <prompts.json> <out_ids.txt>
#include "serve/gemma_tokenizer.hpp"

#include "common/check.hpp"
#include "serve/json.hpp"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <tokenizer.json> <prompts.json> <out_ids.txt>\n", argv[0]);
        return 2;
    }
    strix::GemmaTokenizer tok(argv[1]);
    std::fprintf(stderr, "gemma tokenizer loaded: vocab=%lld\n", (long long)tok.vocab_size());

    std::ifstream in(argv[2]);
    STRIX_CHECK(in.good(), "check_gemma_tokenizer: cannot open ", argv[2]);
    std::ostringstream ss;
    ss << in.rdbuf();
    strix::json::Value arr = strix::json::Value::parse(ss.str());
    STRIX_CHECK(arr.is_array(), "check_gemma_tokenizer: prompts file must be a JSON array of strings");
    const std::vector<strix::json::Value> &prompts = arr.as_array("");

    std::ofstream out(argv[3]);
    STRIX_CHECK(out.good(), "check_gemma_tokenizer: cannot open ", argv[3]);
    for (const strix::json::Value &p : prompts) {
        const std::string prompt = p.as_string("");
        const std::vector<int32_t> ids = tok.encode(prompt);
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i) out << ' ';
            out << ids[i];
        }
        out << '\n';
    }
    std::fprintf(stderr, "check_gemma_tokenizer: wrote %zu lines\n", prompts.size());
    return 0;
}
