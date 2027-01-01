#!/usr/bin/env python3
# Decode the golden's saved final_video_latents.bin into PNG frames for visual inspection.
# The golden (gold_ltx2.py, output_type="latent") saved the DENORMALIZED latents [1,128,3,4,4];
# the VAE has timestep_conditioning=False so decode takes timestep=None. Mirrors pipeline_ltx2.py's
# else-branch: vae.decode(latents, None)[0] -> VideoProcessor.postprocess_video(..., "np").
import os
import sys
import numpy as np
import torch
from PIL import Image

model_dir = sys.argv[1] if len(sys.argv) > 1 else "/home/bert/models/LTX-2.5-Diffusers"
gold_dir = sys.argv[2] if len(sys.argv) > 2 else "/home/bert/faf-work/ltx2_gold1"
out_dir = os.path.join(gold_dir, "frames_gold")
os.makedirs(out_dir, exist_ok=True)

from diffusers import AutoencoderKLLTX2Video
from diffusers.video_processor import VideoProcessor

print("loading VAE ...", flush=True)
vae = AutoencoderKLLTX2Video.from_pretrained(os.path.join(model_dir, "vae"))
vae.eval()

lat_path = os.path.join(gold_dir, "final_video_latents.bin")
raw = np.fromfile(lat_path, dtype=np.float32)
print("latent elems:", raw.size, flush=True)
# [B=1, C=128, F=3, H=4, W=4]  (128*3*4*4 = 6144)
assert raw.size == 1 * 128 * 3 * 4 * 4, f"unexpected latent size {raw.size}"
lat = torch.from_numpy(raw).reshape(1, 128, 3, 4, 4)
print("latent shape:", tuple(lat.shape), flush=True)

vp = VideoProcessor(vae_scale_factor=32)

# match pipeline: move to the VAE's execution device + dtype before decode
dev = next(vae.parameters()).device
lat = lat.to(device=dev, dtype=vae.dtype)
print("decoding on", dev, "vae dtype", vae.dtype, flush=True)

with torch.no_grad():
    vid = vae.decode(lat, None, return_dict=False)[0]
print("video:", tuple(vid.shape), vid.dtype, "range", float(vid.min()), float(vid.max()), flush=True)

frames = vp.postprocess_video(vid, output_type="np")
fr = np.asarray(frames)
print("frames:", fr.shape, fr.dtype, "range", float(fr.min()), float(fr.max()), flush=True)

# fr is [B, F, H, W, C]; take batch 0
if fr.ndim == 5:
    fr = fr[0]
if fr.dtype != np.uint8:
    mx = float(fr.max())
    fr = (np.clip(fr, 0.0, 1.0) * 255.0 if mx <= 1.5 else np.clip(fr, 0, 255)).astype(np.uint8)
# if [F, C, H, W] with C==3, transpose to [F, H, W, C]
if fr.ndim == 4 and fr.shape[1] == 3 and fr.shape[-1] != 3:
    fr = np.transpose(fr, (0, 2, 3, 1))

for i in range(fr.shape[0]):
    Image.fromarray(fr[i]).save(os.path.join(out_dir, f"frame_{i:02d}.png"))
print("saved", fr.shape[0], "frames ->", out_dir, flush=True)