// Encodes a JSON array of prompts with the UMT5 sentencepiece tokenizer and writes the token ids
// (one line per prompt, space-separated) for comparison against the `tokenizers` library's
// reference. A JSON array (not one-prompt-per-line) so prompts with newlines/tabs/quotes survive.
// Usage: check_wan_tokenizer <tokenizer.json> <prompts.json> <out_ids.txt>
#include "serve/wan_tokenizer.hpp"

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
    faf::WanTokenizer tok(argv[1]);

    std::ifstream in(argv[2]);
    FAF_CHECK(in.good(), "check_wan_tokenizer: cannot open ", argv[2]);
    std::ostringstream ss;
    ss << in.rdbuf();
    faf::json::Value arr = faf::json::Value::parse(ss.str());
    FAF_CHECK(arr.is_array(), "check_wan_tokenizer: prompts file must be a JSON array of strings");
    const std::vector<faf::json::Value> &prompts = arr.as_array("");

    std::ofstream out(argv[3]);
    FAF_CHECK(out.good(), "check_wan_tokenizer: cannot open ", argv[3]);
    for (const faf::json::Value &p : prompts) {
        const std::string prompt = p.as_string("");
        const std::vector<int32_t> ids = tok.encode(prompt);
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i) out << ' ';
            out << ids[i];
        }
        out << '\n';
    }
    std::printf("check_wan_tokenizer: encoded %zu prompts  vocab=%lld unk=%lld eos=%lld\n", prompts.size(),
                (long long)tok.vocab_size(), (long long)tok.unk_id(), (long long)tok.eos_id());
    return 0;
}
