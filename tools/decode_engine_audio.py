#!/usr/bin/env python3
# Decode the engine's packed audio latents ([Ta,128], normalized DiT space) -> waveform.
# Mirrors pipeline_ltx2 exactly:
#   denorm : (latents * latents_std) + latents_mean            [_denormalize_audio_latents]
#   unpack : [B,Ta,128] -> unflatten(2,(-1,16)) -> transpose(1,2) -> [B,8,Ta,16]  [_unpack_audio_latents]
#   mel    : audio_vae.decode(latents)                          [1,2,Tm,64]
#   wav    : vocoder(mel)                                       [1,2,N]
# Usage: ltx25venv/bin/python decode_engine_audio.py <packed.bin> <out_dir> [model_dir] [--gold DIR]
import json
import os
import sys

import numpy as np
import torch
from diffusers import AutoencoderKLLTX2Audio, LTX2VocoderWithBWE

packed = sys.argv[1]
out_dir = sys.argv[2]
rest = sys.argv[3:]
model_dir = "/home/bert/models/LTX-2.5-Diffusers"
gold_dir = None
if "--gold" in rest:
    i = rest.index("--gold")
    gold_dir = rest[i + 1]
    rest = rest[:i] + rest[i + 2:]
if rest:
    model_dir = rest[0]
os.makedirs(out_dir, exist_ok=True)

audio_vae = AutoencoderKLLTX2Audio.from_pretrained(os.path.join(model_dir, "audio_vae"), torch_dtype=torch.bfloat16)
audio_vae = audio_vae.eval()
vocoder = LTX2VocoderWithBWE.from_pretrained(model_dir, subfolder="vocoder", torch_dtype=torch.bfloat16)
vocoder = vocoder.eval()

raw = np.fromfile(packed, dtype=np.float32)
D = 128
Ta = raw.size // D
assert raw.size == Ta * D, f"packed audio size {raw.size} not Ta*128"
print("engine packed audio", [1, Ta, D], "rms(raw)", float(np.sqrt((raw ** 2).mean())), flush=True)
x = torch.from_numpy(raw).reshape(1, Ta, D)  # [B, Ta, 128]

# denorm: (latents * std) + mean
lm = torch.as_tensor(audio_vae.latents_mean)
ls = torch.as_tensor(audio_vae.latents_std)
x = x * ls + lm
print("rms(denormed)", float(np.sqrt((x.numpy() ** 2).mean())), flush=True)

# unpack: [B, Ta, C*M] -> [B, Ta, C, M] -> [B, C, Ta, M]
latent_mel_bins = 16
x = x.unflatten(2, (-1, latent_mel_bins)).transpose(1, 2)  # [1, 8, Ta, 16]
x = x.to(torch.bfloat16)
print("audio latents", list(x.shape), flush=True)

# sanity: correlate with the golden's decode-ready latents if provided
if gold_dir:
    g = os.path.join(gold_dir, "final_audio_latents.bin")
    if os.path.exists(g):
        gn = np.fromfile(g, dtype=np.float32)
        assert gn.size == x.numel(), f"golden {gn.size} vs engine {x.numel()}"
        a = x.float().numpy().reshape(-1).astype(np.float64)
        b = gn.reshape(-1).astype(np.float64)
        cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        print("cosine(engine, golden) =", round(cos, 4), flush=True)

with torch.no_grad():
    mel = audio_vae.decode(x, return_dict=False)[0]
    print("mel", list(mel.shape), flush=True)
    wav = vocoder(mel)
    print("wav", list(wav.shape), flush=True)

w = wav.float().numpy()
print("wav rms", float(np.sqrt((w ** 2).mean())), "range", float(w.min()), float(w.max()), flush=True)
w.tofile(os.path.join(out_dir, "wav_out.bin"))
mel.float().numpy().tofile(os.path.join(out_dir, "mel_out.bin"))  # [1,2,Tm,64] fp32, for engine-mel cross-checks
json.dump({"Ta": Ta, "mel_shape": list(mel.shape), "wav_shape": list(wav.shape)},
          open(os.path.join(out_dir, "meta.json"), "w"), indent=1)
print("ENGINE AUDIO OK", list(x.shape), "->", list(mel.shape), "->", list(wav.shape), flush=True)
