#!/usr/bin/env python3
"""Dump reference LTX2Vocoder intermediates stage-by-stage for vocoder parity debugging."""
import argparse, os
import numpy as np
import torch
from diffusers import LTX2VocoderWithBWE

ap = argparse.ArgumentParser()
ap.add_argument("--model-dir", default="/home/bert/models/LTX-2.5-Diffusers")
ap.add_argument("--gold", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

mel = torch.from_numpy(
    np.fromfile(os.path.join(a.gold, "mel_out.bin"), dtype=np.float32).reshape(1, 2, 69, 64)
).to(torch.bfloat16)

voc = LTX2VocoderWithBWE.from_pretrained(a.model_dir, subfolder="vocoder", torch_dtype=torch.bfloat16).eval()
v = voc.vocoder  # stage-1 LTX2Vocoder

def stat(name, t):
    t = t.float()
    print(f"  {name:14s} shape={list(t.shape)} min={t.min().item():.4f} max={t.max().item():.4f} mean|.|={t.abs().mean().item():.6f}", flush=True)
    t.numpy().tofile(os.path.join(a.out, name + ".bin"))

with torch.no_grad():
    h = mel.transpose(2, 3).flatten(1, 2)  # [1,128,Tm]
    stat("r_voc_in", h)
    h = v.conv_in(h)
    stat("r_conv_in", h)
    for i in range(v.num_upsample_layers):
        h = v.upsamplers[i](h)
        stat(f"r_up{i}", h)
        if i == 0:
            r0 = v.resnets[0](h)
            stat("r_resnet0", r0)
            stat("r_resnet0_delta", r0 - h)
            # resnet0 branch-0 intermediates (mirror ResBlock.forward)
            rb = v.resnets[0]
            xx = h
            for jj in range(len(rb.convs1)):
                xt = rb.acts1[jj](xx)
                stat(f"r_rb0_act1_{jj}", xt)
                xt = rb.convs1[jj](xt)
                stat(f"r_rb0_conv1_{jj}", xt)
                xt = rb.acts2[jj](xt)
                stat(f"r_rb0_act2_{jj}", xt)
                xt = rb.convs2[jj](xt)
                stat(f"r_rb0_conv2_{jj}", xt)
                xx = xx + xt
            stat("r_rb0_out", xx)
        if i == 5:
            # stage5 first resnet (24-channel, ld-padding path) branch-0 intermediates
            rb = v.resnets[15]
            xx = h
            for jj in range(len(rb.convs1)):
                xt = rb.acts1[jj](xx)
                stat(f"r_rb15_act1_{jj}", xt)
                xt = rb.convs1[jj](xt)
                stat(f"r_rb15_conv1_{jj}", xt)
                xt = rb.acts2[jj](xt)
                stat(f"r_rb15_act2_{jj}", xt)
                xt = rb.convs2[jj](xt)
                stat(f"r_rb15_conv2_{jj}", xt)
                xx = xx + xt
            stat("r_rb15_out", xx)
        start = i * v.resnets_per_upsample
        end = (i + 1) * v.resnets_per_upsample
        outs = torch.stack([v.resnets[j](h) for j in range(start, end)], dim=0)
        h = torch.mean(outs, dim=0)
        stat(f"r_stage{i}", h)
    h = v.act_out(h)
    stat("r_act_out", h)
    h = v.conv_out(h)
    stat("r_wav16", h)

    # ---- BWE path: residual + skip (mirror LTX2VocoderWithBWE.forward) ----
    x16 = h  # [1, 2, N] 16 kHz
    num_channels = 2
    hop = voc.config.hop_length
    rem = x16.shape[2] % hop
    if rem != 0:
        x16 = torch.nn.functional.pad(x16, (0, hop - rem))
    mel_b, _, _, _ = voc.mel_stft(x16.flatten(0, 1))
    mel_b = mel_b.unflatten(0, (-1, num_channels))
    mel_for_bwe = mel_b.transpose(2, 3)
    residual = voc.bwe_generator(mel_for_bwe)
    if isinstance(residual, tuple):
        residual = residual[0]
    stat("r_residual", residual)
    skip = voc.resampler(x16)
    stat("r_skip", skip)
    waveform = torch.clamp(residual + skip, -1, 1)
    stat("r_wav", waveform)
print("OK", flush=True)
