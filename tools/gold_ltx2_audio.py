#!/usr/bin/env python3
"""LTX-2.5 audio decode golden: denormalized+unpacked audio latents -> mel spectrogram -> waveform.

The static LTX2Pipeline already denormalizes + unpacks the audio latents before returning them for
output_type="latent" (pipeline_ltx2.py: _denormalize_audio_latents + _unpack_audio_latents), so
final_audio_latents.bin is the DECODE-READY latent [1, 8, Ta, 16] (8 latent channels, Ta latent
audio frames, 16 = mel_bins // mel_compression_ratio). This script replays the remaining decode:

  mel      = audio_vae.decode(audio_latents)     # AutoencoderKLLTX2Audio -> [1, 2, Tm, 64]
  waveform = vocoder(mel)                        # LTX2VocoderWithBWE    -> [1, 2, N]

Dumps (fp32):
  audio_in.bin    [1, 8, Ta, 16]   decode input latents
  mel_out.bin     [1, 2, Tm, 64]   mel spectrogram (pre-vocoder)
  wav_out.bin     [1, 2, N]        waveform (post-vocoder)
  meta.json

Usage: ltx25venv/bin/python tools/gold_ltx2_audio.py --gold DIR --out DIR [--frame-rate 24]
"""
import argparse
import json
import os

import numpy as np
import torch
from diffusers import AutoencoderKLLTX2Audio, LTX2VocoderWithBWE

LATENT_DOWNSAMPLE_FACTOR = 4  # audio VAE temporal + mel compression


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/bert/models/LTX-2.5-Diffusers")
    ap.add_argument("--gold", required=True, help="gold_ltx2.py output dir (final_audio_latents.bin)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frame-rate", type=float, default=24.0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    meta = json.load(open(os.path.join(args.gold, "meta.json")))
    F = meta["num_frames"]
    # Mirror pipeline_ltx2.py: audio_latents_per_second = sample_rate / hop / temporal_compression
    sample_rate, hop = 16000, 160
    audio_latents_per_second = sample_rate / hop / LATENT_DOWNSAMPLE_FACTOR
    Ta = round((F / args.frame_rate) * audio_latents_per_second)
    latent_mel_bins = 64 // LATENT_DOWNSAMPLE_FACTOR  # 16

    n = os.path.getsize(os.path.join(args.gold, "final_audio_latents.bin")) // 4
    assert n == 8 * Ta * latent_mel_bins, f"audio latent size {n} != 8*{Ta}*{latent_mel_bins}"
    lat = torch.from_numpy(
        np.fromfile(os.path.join(args.gold, "final_audio_latents.bin"), dtype=np.float32).reshape(1, 8, Ta, latent_mel_bins)
    ).to(torch.bfloat16)
    print("audio latents", list(lat.shape), flush=True)

    audio_vae = AutoencoderKLLTX2Audio.from_pretrained(args.model_dir, subfolder="audio_vae", torch_dtype=torch.bfloat16)
    audio_vae = audio_vae.eval()
    vocoder = LTX2VocoderWithBWE.from_pretrained(args.model_dir, subfolder="vocoder", torch_dtype=torch.bfloat16)
    vocoder = vocoder.eval()

    with torch.no_grad():
        mel = audio_vae.decode(lat, return_dict=False)[0]
        print("mel", list(mel.shape), flush=True)
        wav = vocoder(mel)
        if isinstance(wav, tuple):
            wav = wav[0]
        print("wav", list(wav.shape), flush=True)

    lat.float().numpy().tofile(os.path.join(args.out, "audio_in.bin"))
    mel.float().numpy().tofile(os.path.join(args.out, "mel_out.bin"))
    wav.float().numpy().tofile(os.path.join(args.out, "wav_out.bin"))
    json.dump(
        {"in_shape": list(lat.shape), "mel_shape": list(mel.shape), "wav_shape": list(wav.shape),
         "audio_num_frames": Ta, "latent_mel_bins": latent_mel_bins},
        open(os.path.join(args.out, "meta.json"), "w"),
        indent=1,
    )
    print("GOLD LTX2 AUDIO OK", list(lat.shape), "->", list(mel.shape), "->", list(wav.shape), flush=True)


if __name__ == "__main__":
    main()
