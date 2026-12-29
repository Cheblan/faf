#!/usr/bin/env python3
"""make_ltx2_tokens: precompute LTX-2.5 connector tokens for a prompt WITHOUT the DiT.

Runs only the two conditioning stages -- Gemma4 text encoder -> connectors -- and dumps the
exact tensors the flow-match DiT cross-attends to:

    video_tokens.bin  [Nt, 4096]  fp32   video-stream text tokens
    audio_tokens.bin  [Nt, 2048]  fp32   audio-stream text tokens
    text_mask.bin     [Nt]        fp32   attention mask (1 = valid, 0 = pad)
    meta.json                      shapes + prompt

This is the DiT-free path: the expensive part of gold_ltx2.py is the 32-step denoise, which is
irrelevant to the tokens (they are a pure function of the prompt). Use max_sequence_length=1024 to
match what pipe() feeds the transformer internally -- the encode_prompt-time 256 dump in
gold_ltx2.py is the WRONG tensor (see the tf_fwd hook comment there).

Output dirs are drop-in replacements for a golden dir under STRIX_LTX2_TEST_TOKENS.

Usage:
  python make_ltx2_tokens.py --model-dir /path/LTX-2.5-Diffusers --out /path/tok_car \
      --prompt "a red car driving through a rainy city at night"
"""
import argparse
import json
import os

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="LTX-2.5-Diffusers HF model dir")
    ap.add_argument("--out", required=True, help="output dir for the token .bin files")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--max-seq-len", type=int, default=1024,
                    help="must match pipe()'s internal encode_prompt default (1024), not 256")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from diffusers import LTX2Pipeline

    pipe = LTX2Pipeline.from_pretrained(args.model_dir, torch_dtype=torch.bfloat16).to("cpu")

    # --- conditioning only: TE hidden states -> connectors. No RNG, no DiT. ---
    with torch.no_grad():
        pe, pm, _, _ = pipe.encode_prompt(prompt=args.prompt, do_classifier_free_guidance=False,
                                          max_sequence_length=args.max_seq_len)
        vt, at, amask = pipe.connectors(pe, pm, padding_side="left")

    # The transformer consumes batch-0 slices (the tf_fwd hook dumps ehs[0]); squeeze a leading
    # batch dim if the connectors returned one so the files match the golden layout [Nt, dim].
    vt = vt[0] if vt.dim() == 3 else vt
    at = at[0] if at.dim() == 3 else at

    vt.float().contiguous().numpy().tofile(os.path.join(args.out, "video_tokens.bin"))
    at.float().contiguous().numpy().tofile(os.path.join(args.out, "audio_tokens.bin"))
    amask.reshape(-1).float().contiguous().numpy().tofile(os.path.join(args.out, "text_mask.bin"))

    meta = {"video_tokens": list(vt.shape), "audio_tokens": list(at.shape),
            "text_mask": list(amask.reshape(-1).shape), "prompt": args.prompt,
            "max_sequence_length": args.max_seq_len}
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=1)
    print("GOLD LTX2 TOKENS OK", json.dumps(meta))


if __name__ == "__main__":
    main()
