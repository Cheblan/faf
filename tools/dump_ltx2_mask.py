#!/usr/bin/env python3
# Dump the connector attention mask (valid-text-token mask) for the golden's prompt, so the
# engine/probe can mask cross-attention the same way the pipeline does. Mirrors gold_ltx2.py's
# conditioning stage only (encode_prompt + connectors, no denoising).

import argparse
import os

import torch

torch.set_num_threads(32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", default="A red fox walking through snow at dusk, cinematic.")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from diffusers import LTX2Pipeline

    pipe = LTX2Pipeline.from_pretrained(args.model_dir, torch_dtype=torch.bfloat16).to("cpu")
    with torch.no_grad():
        pe, pm, _, _ = pipe.encode_prompt(prompt=args.prompt, do_classifier_free_guidance=False,
                                          max_sequence_length=256)
        vt, at, amask = pipe.connectors(pe, pm, padding_side="left")
    amask.float().numpy().tofile(os.path.join(args.out, "text_mask.bin"))
    print("MASK OK", amask.shape, "valid:", int(amask.sum().item()), "of", amask.numel(), flush=True)


if __name__ == "__main__":
    main()
