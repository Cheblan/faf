#!/usr/bin/env python3
"""Write the Gemma tokenizer test battery (prompts.json) and the reference ids (ref_ids.txt).

prompts.json is consumed by tools/check_gemma_tokenizer; ref_ids.txt is the `tokenizers`
library's encode(text, add_special_tokens=False) for the same prompts, one line per prompt,
space-separated ids — the ground truth the engine tokenizer is diffed against.
"""
import json
import sys

PROMPTS = [
    "A red fox walking through snow at dusk, cinematic.",  # the parity ground-truth prompt
    "A red fox",
    "a cat sitting on a mat",
    "The quick brown fox jumps over the lazy dog. ",
    "  leading and trailing   spaces  ",
    "numbers 123 and 456!",
    "punctuation: commas, semicolons; and more.",
    "unbelievable",
    "a",
    "\u2581already has a block char",
    "mixed acc\u00e9nts \u00fc\u00f1\u00ee\u00e7\u00f8d\u00e9",
    "hi \U0001F600 emoji",
    "caf\u00e9 \u4f60\u597d",
    "a\tb",
    "a\nb",
    "line1\nline2\n\nline3",
    "",
    " ",
    "a b  c   d",
    "TRAILING SPACE ",
    "  ",
    "The film opens on a wide shot of a futuristic city at night, neon reflections on wet streets.",
    "slow camera pan across a misty forest at dawn, volumetric light, 8k",
    "\u00bc fraction \u2122 trademark \u00a9 copyright \u2026 ellipsis \u2014 em dash",
    "日本語のテキスト and \ud55c\uad6d\uc5b4 mixed script",
    "!!!???...",
    "  double  spaces  everywhere  ",
]

TOK_DIR = "/home/bert/models/LTX-2.5-Diffusers/tokenizer"
OUT_JSON = sys.argv[1] if len(sys.argv) > 1 else "/home/bert/faf-work/gemma_tok_prompts.json"
OUT_IDS = sys.argv[2] if len(sys.argv) > 2 else "/home/bert/faf-work/gemma_tok_ref_ids.txt"

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(PROMPTS, f, ensure_ascii=False, indent=1)

from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(TOK_DIR)
with open(OUT_IDS, "w", encoding="utf-8") as f:
    for p in PROMPTS:
        ids = tok(p, add_special_tokens=False).input_ids
        f.write(" ".join(str(i) for i in ids) + "\n")

print(f"wrote {OUT_JSON} ({len(PROMPTS)} prompts) and {OUT_IDS}")
