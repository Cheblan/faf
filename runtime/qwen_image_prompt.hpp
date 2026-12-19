#pragma once

// The Qwen-Image-2.1 txt2img prompt encoding, mirroring QwenImage21Pipeline.__init__ /
// _get_qwen_prompt_embeds (diffusers). The pipeline builds a fixed chat-template string, tokenizes it
// with the processor (the raw string, NOT apply_chat_template), runs the text encoder over the whole
// sequence, then drops the first _drop_idx hidden states, where _drop_idx is the token count of the
// system message as the chat template renders it. This header owns that template + the drop_idx
// derivation so the tool and (later) the serving backend share one definition.
//
//   template = "<|im_start|>system\n{sys}\n<|im_end|>\n<|im_start|>user\n{user}\n<|im_end|>\n<|im_start|>assistant\n"
//   system   = "<|im_start|>system\n{sys}\n<|im_end|>\n"        (=> drop_idx = len(tokenize(system)))
//   sys      = "Comprehend and analyze the provided prompt."
//
// The text encoder is causal, so the user/assistant tokens must be encoded WITH the system context
// present and only then sliced: the caller feeds `ids` (the full template) to the encoder and drops
// the first `drop_idx` embeddings before the DiT. Tokenizer-agnostic (templated): anything with
// `encode(string_view) -> vector<int32_t>`, e.g. strix::Tokenizer. Ground truth: ref_qwen_image_prompt.py.

#include "common/check.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strix {

inline constexpr const char *kQwenImageSysPrompt = "Comprehend and analyze the provided prompt.";

// The t2i template with the user prompt substituted. An empty prompt becomes " " (the pipeline's
// "Qwen has no bos token, so an empty string leaves the encoder with nothing to read").
inline std::string qwen_image_t2i_template(const std::string &user_prompt) {
    return std::string("<|im_start|>system\n") + kQwenImageSysPrompt + "<|im_end|>\n" + "<|im_start|>user\n" +
           (user_prompt.empty() ? std::string(" ") : user_prompt) + "<|im_end|>\n" + "<|im_start|>assistant\n";
}

// The system message exactly as apply_chat_template renders a system-only message: the leading tokens
// the pipeline drops from the text-encoder hidden states.
inline std::string qwen_image_system_part() {
    return std::string("<|im_start|>system\n") + kQwenImageSysPrompt + "<|im_end|>\n";
}

struct QwenImagePrompt {
    std::vector<int32_t> ids;  // the full template token ids (system message included)
    int64_t drop_idx = 0;      // leading system tokens to drop from the embeddings
};

template <typename Tokenizer>
QwenImagePrompt encode_qwen_image_prompt(const Tokenizer &tok, const std::string &user_prompt) {
    QwenImagePrompt out;
    out.ids = tok.encode(qwen_image_t2i_template(user_prompt));
    const std::vector<int32_t> sys_ids = tok.encode(qwen_image_system_part());
    out.drop_idx = (int64_t)sys_ids.size();
    STRIX_CHECK(out.drop_idx > 0 && out.drop_idx <= (int64_t)out.ids.size(), "qwen_image_prompt: empty system part");
    // The system message must be exactly the leading drop_idx tokens of the full sequence; a mismatch
    // means the tokenizer renders the template differently from the processor the checkpoint expects.
    for (int64_t i = 0; i < out.drop_idx; ++i) {
        STRIX_CHECK(out.ids[(size_t)i] == sys_ids[(size_t)i], "qwen_image_prompt: system prefix mismatch at token ", i,
                    " (engine ", out.ids[(size_t)i], " vs system-part ", sys_ids[(size_t)i], ")");
    }
    return out;
}

}  // namespace strix
