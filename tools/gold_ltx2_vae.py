#!/usr/bin/env python3
"""LTX-2.5 video-VAE decode golden: denormalized latents -> decoded video, dumped for engine parity.

Replays the pipeline's decode path on CPU bf16:
  latents = final_video_latents (already denormalized: latents_mean=0, latents_std=1, scaling=1)
  video   = vae.decode(latents)                      # AutoencoderKLLTX2Video, decoder_causal=False

Dumps (fp32, channels-first as torch gives them):
  vae_in.bin   [1, 128, T', H', W']   decode input latents
  vae_out.bin  [1, 3, T'*8, H'*32, W'*32]  decoded video (pre postprocess_video)

Usage: ltx25venv/bin/python tools/gold_ltx2_vae.py --gold DIR --out DIR
"""
import argparse
import json
import os

import numpy as np
import torch
from diffusers import AutoencoderKLLTX2Video


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/bert/models/LTX-2.5-Diffusers")
    ap.add_argument("--gold", required=True, help="gold_ltx2.py output dir (final_video_latents.bin)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    meta = json.load(open(os.path.join(args.gold, "meta.json")))
    H, W, F = meta["height"], meta["width"], meta["num_frames"]
    Tp = (F - 1) // 8 + 1
    Hp, Wp = H // 32, W // 32

    lat = torch.from_numpy(
        np.fromfile(os.path.join(args.gold, "final_video_latents.bin"), dtype=np.float32).reshape(1, 128, Tp, Hp, Wp)
    )
    assert lat.shape == (1, 128, Tp, Hp, Wp), lat.shape
    # denormalize is the identity for this checkpoint (mean=0, std=1, scaling_factor=1)
    lat = lat.to(torch.bfloat16)

    vae = AutoencoderKLLTX2Video.from_pretrained(args.model_dir, subfolder="vae", torch_dtype=torch.bfloat16)
    vae = vae.eval()
    with torch.no_grad():
        video = vae.decode(lat, return_dict=False)[0]

    video = video.float()
    lat.float().numpy().tofile(os.path.join(args.out, "vae_in.bin"))
    video.numpy().tofile(os.path.join(args.out, "vae_out.bin"))
    json.dump(
        {"in_shape": list(lat.shape), "out_shape": list(video.shape), "height": H, "width": W, "num_frames": F},
        open(os.path.join(args.out, "meta.json"), "w"),
        indent=1,
    )
    print("GOLD LTX2 VAE OK", list(lat.shape), "->", list(video.shape), flush=True)


if __name__ == "__main__":
    main()
