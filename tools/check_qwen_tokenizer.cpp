// Encode-compare the engine's hand-rolled Tokenizer against an external reference (HF
// `tokenizers`) for the Qwen-Image text encoder's tokenizer.json. The text encoder consumes
// token ids, so a silent mismatch here would corrupt every prompt before the DiT ever sees it.
//
// Usage: check_qwen_tokenizer <tokenizer.json> <prompts.txt>
//   prompts.txt: one prompt per line (UTF-8). Encoded with no special-token insertion, i.e.
//   the same semantics as the reference's encode(text, add_special_tokens=False).
// Output: one line per prompt: "<idx>\t<id> <id> ..." — diff this against the reference.
#include "serve/tokenizer.hpp"

#include "common/check.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace strix;

int main(int argc, char **argv) {
    STRIX_CHECK(argc == 3, "usage: check_qwen_tokenizer <tokenizer.json> <prompts.txt>");
    const Tokenizer tok(argv[1]);
    std::fprintf(stderr, "loaded %s: vocab+added = %d (tekken=%d)\n", argv[1], tok.size(), (int)tok.is_tekken());

    std::vector<std::string> prompts;
    {
        FILE *f = std::fopen(argv[2], "rb");
        STRIX_CHECK(f != nullptr, "cannot open ", argv[2]);
        std::string line;
        int c;
        while ((c = std::fgetc(f)) != EOF) {
            if (c == '\n') {
                prompts.push_back(line);
                line.clear();
            } else {
                line.push_back(static_cast<char>(c));
            }
        }
        if (!line.empty()) prompts.push_back(line);
        std::fclose(f);
    }

    for (size_t i = 0; i < prompts.size(); ++i) {
        const auto ids = tok.encode(prompts[i]);
        std::printf("%zu\t", i);
        for (size_t k = 0; k < ids.size(); ++k) std::printf("%d%s", ids[k], k + 1 < ids.size() ? " " : "");
        std::printf("\n");
    }
    return 0;
}
