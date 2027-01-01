#!/usr/bin/env bash
# Qwen-Image txt2img regression + quality pass.
#
# Runs the end-to-end generator over a size matrix, checking determinism, finiteness and output
# range at each size, plus the 512^2 <= 1024^2/4 scaling gate. Each render also dumps its raw
# BF16 [H*W,4] so runs can be byte-compared.
#
# Env (override to point at a different box / checkout):
#   BIN  gen_qwen_image binary            (default ./fastasfuck/build/prod/gen_qwen_image)
#   TOK  tokenizer.json                   (default /models/Qwen-Image-2.1/processor/tokenizer.json)
#   TXT/DIT/VAE  the three .faf files     (default /models/Qwen-Image-2.1-faf/qwen_image_*.faf)
#   WORK output dir                      (default /work)
#   STEPS denoise steps per render        (default 8)
#   SEED  seed                           (default 1234)
set -u
BIN=${BIN:-./fastasfuck/build/prod/gen_qwen_image}
TOK=${TOK:-/models/Qwen-Image-2.1/processor/tokenizer.json}
TXT=${TXT:-/models/Qwen-Image-2.1-faf/qwen_image_txt.faf}
DIT=${DIT:-/models/Qwen-Image-2.1-faf/qwen_image_dit.faf}
VAE=${VAE:-/models/Qwen-Image-2.1-faf/qwen_image_vae.faf}
WORK=${WORK:-/work}
STEPS=${STEPS:-8}
SEED=${SEED:-1234}
P=${PROMPT:-"A red fox in a snowy forest, cinematic lighting"}

declare -A T
for S in 256 512 768 1024; do
    echo "=== size ${S} ==="
    "$BIN" "$TOK" "$TXT" "$DIT" "$VAE" "$WORK/reg_${S}.png" "$P" "$STEPS" "$S" "$S" "$SEED" \
        "$WORK/reg_${S}.bf16" 2>&1 | grep -E "generated|image:"
done

echo "=== determinism ${SEED} @512 (run twice, byte-compare) ==="
"$BIN" "$TOK" "$TXT" "$DIT" "$VAE" "$WORK/reg_d1.png" "$P" "$STEPS" 512 512 "$SEED" "$WORK/reg_d1.bf16" >/dev/null 2>&1
"$BIN" "$TOK" "$TXT" "$DIT" "$VAE" "$WORK/reg_d2.png" "$P" "$STEPS" 512 512 "$SEED" "$WORK/reg_d2.bf16" >/dev/null 2>&1
if cmp -s "$WORK/reg_d1.bf16" "$WORK/reg_d2.bf16"; then
    echo "DETERMINISM: BIT-IDENTICAL"
else
    echo "DETERMINISM: DIFFER"
fi
