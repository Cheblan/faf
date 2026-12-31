#!/usr/bin/env python3
# Dump the LTX-2.5 TE hidden states + connector output, for testing the engine's Ltx2Conn / Ltx2Txt
# ports in isolation (mirrors gold_ltx2.py's conditioning path, minus the denoise loop).
#
# The connector consumes the PACKED per-layer TE hidden states [B, seq, caption_channels*49]; the
# engine port must reproduce per_token_rms_norm -> per-modality proj -> registers -> 8 blocks.
#
# Usage (bert): python3 tools/gold_ltx2_txt.py --model-dir /home/bert/models/LTX-2.5-Diffusers \
#     --out DIR [--prompt ...] [--max-seq 256]

import argparse
import json
import os

import torch

torch.set_num_threads(32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", default="A red fox walking through snow at dusk, cinematic.")
    ap.add_argument("--max-seq", type=int, default=256)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from diffusers import LTX2Pipeline

    pipe = LTX2Pipeline.from_pretrained(args.model_dir, torch_dtype=torch.bfloat16).to("cpu")

    with torch.no_grad():
        pe, pm, _, _ = pipe.encode_prompt(prompt=args.prompt, do_classifier_free_guidance=False,
                                          max_sequence_length=args.max_seq)
        vt, at, amask = pipe.connectors(pe, pm, padding_side="left")

    # pe is the packed 3D tensor [B, seq, 3840*49]; dump fp32 (bf16 values are exactly representable).
    pe.float().numpy().tofile(os.path.join(args.out, "prompt_embeds.bin"))
    pm.to(torch.int32).numpy().tofile(os.path.join(args.out, "prompt_mask.bin"))
    vt.float().numpy().tofile(os.path.join(args.out, "video_tokens.bin"))
    at.float().numpy().tofile(os.path.join(args.out, "audio_tokens.bin"))
    amask.to(torch.int32).numpy().tofile(os.path.join(args.out, "audio_mask.bin"))

    meta = {
        "prompt_embeds": list(pe.shape), "prompt_mask": list(pm.shape),
        "video_tokens": list(vt.shape), "audio_tokens": list(at.shape), "audio_mask": list(amask.shape),
        "prompt": args.prompt, "max_seq": args.max_seq,
    }
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=1)
    print("GOLD LTX2 TXT OK", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
