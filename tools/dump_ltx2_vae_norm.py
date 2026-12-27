#!/usr/bin/env python3
# Dump the LTX-2.5 VAE's denormalization stats to the fp32 sidecar the engine's LTX video backend
# reads (serve/video_backend_ltx.cpp). The DiT accumulates in the VAE's NORMALIZED latent space;
# vae.decode expects DENORMALIZED latents:
#     raw = norm * latents_std / scaling_factor + latents_mean      (per channel)
# The sidecar is 256 fp32 values: latents_mean[128] then (latents_std / scaling_factor)[128], so the
# backend's single fused step `x * std + mean` is correct for any scaling_factor (LTX-2.5 = 1.0).
#
# Usage: dump_ltx2_vae_norm.py [model_dir] [out_path]
#   model_dir: the LTX-2.5-Diffusers dir (default /home/bert/models/LTX-2.5-Diffusers)
#   out_path:  where to write ltx2_vae_norm.bin (default: next to this script's cwd)
import os
import sys

import numpy as np
import torch

model_dir = sys.argv[1] if len(sys.argv) > 1 else "/home/bert/models/LTX-2.5-Diffusers"
out_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.getcwd(), "ltx2_vae_norm.bin")

from diffusers import AutoencoderKLLTX2Video

vae = AutoencoderKLLTX2Video.from_pretrained(os.path.join(model_dir, "vae"))
scaling = float(getattr(vae.config, "scaling_factor", 1.0))
mean = torch.as_tensor(vae.latents_mean).float().reshape(-1).numpy()
std = torch.as_tensor(vae.latents_std).float().reshape(-1).numpy() / scaling
assert mean.size == 128 and std.size == 128, f"expected 128-channel stats, got mean {mean.size} std {std.size}"

np.concatenate([mean, std]).astype(np.float32).tofile(out_path)
print(
    f"wrote {out_path} ({os.path.getsize(out_path)} bytes): "
    f"latents_mean rms {np.sqrt((mean**2).mean()):.4f}, "
    f"latents_std/scaling rms {np.sqrt((std**2).mean()):.4f}, scaling_factor {scaling}"
)
