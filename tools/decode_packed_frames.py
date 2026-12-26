#!/usr/bin/env python3
# Decode an engine denoise-loop packed-latents dump ([F*H*W, C], F-major, from ltx2_denoise) into
# PNG frames. Unpacks [F,H,W,C] -> [1,C,F,H,W] (inverse of the pipeline's _pack_latents with
# patch_size=1), then VAE-decode (timestep=None; latents_mean/std are None so no denormalization).
import os
import sys
import numpy as np
import torch
from PIL import Image

packed = sys.argv[1]
out_dir = sys.argv[2]
F = int(sys.argv[3]) if len(sys.argv) > 3 else 3
H = int(sys.argv[4]) if len(sys.argv) > 4 else 4
W = int(sys.argv[5]) if len(sys.argv) > 5 else 4
model_dir = sys.argv[6] if len(sys.argv) > 6 else "/home/bert/models/LTX-2.5-Diffusers"
os.makedirs(out_dir, exist_ok=True)

from diffusers import AutoencoderKLLTX2Video
from diffusers.video_processor import VideoProcessor

vae = AutoencoderKLLTX2Video.from_pretrained(os.path.join(model_dir, "vae"))
vae.eval()

raw = np.fromfile(packed, dtype=np.float32)
C = raw.size // (F * H * W)
assert raw.size == F * H * W * C, f"packed size {raw.size} not F*H*W*C"
x = torch.from_numpy(raw).reshape(F, H, W, C)   # [F,H,W,C] (F-major token order)
# The denoise loop accumulates in the DiT's NORMALIZED latent space; vae.decode expects
# denormalized latents (pipeline _denormalize_latents: x*std/scaling + mean, per channel).
_sf = float(getattr(vae.config, "scaling_factor", 1.0))
_lm = torch.as_tensor(vae.latents_mean).reshape(1, 1, 1, C)
_ls = torch.as_tensor(vae.latents_std).reshape(1, 1, 1, C)
x = x * _ls / _sf + _lm
x = x.permute(3, 0, 1, 2).unsqueeze(0)          # [1,C,F,H,W]
print("unpacked:", tuple(x.shape), flush=True)

vp = VideoProcessor(vae_scale_factor=32)
dev = next(vae.parameters()).device
x = x.to(device=dev, dtype=vae.dtype)
with torch.no_grad():
    vid = vae.decode(x, None, return_dict=False)[0]
print("video:", tuple(vid.shape), vid.dtype, "range", float(vid.min()), float(vid.max()), flush=True)

frames = vp.postprocess_video(vid, output_type="np")
fr = np.asarray(frames)
if fr.ndim == 5:
    fr = fr[0]
if fr.dtype != np.uint8:
    mx = float(fr.max())
    fr = (np.clip(fr, 0.0, 1.0) * 255.0 if mx <= 1.5 else np.clip(fr, 0, 255)).astype(np.uint8)
for i in range(fr.shape[0]):
    Image.fromarray(fr[i]).save(os.path.join(out_dir, f"frame_{i:02d}.png"))
print("saved", fr.shape[0], "frames ->", out_dir, flush=True)