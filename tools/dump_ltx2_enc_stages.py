#!/usr/bin/env python3
"""Dump the diffusers LTX-2.5 VAE ENCODER intermediates stage-by-stage, in the SAME channels-last
[T, H, W, C] fp32 layout the engine's STRIX_LTX2_ENC_DUMP writes, so the two can be compared
stage-by-stage to find the first diverging stage.

Replicates LTX2VideoEncoder3d.forward exactly (patchify -> conv_in -> down_blocks -> mid_block ->
norm_out -> conv_act -> conv_out), stepping each submodule by hand. Also reproduces the packed
normalized frame-0 latent and checks it against lotus7_frame0.f32 (sanity: the oracle is right).

Usage: ltx25venv/bin/python dump_ltx2_enc_stages.py --out DIR [--dtype fp32|bf16]
"""
import argparse
import os

import numpy as np
import torch
from PIL import Image
from diffusers import AutoencoderKLLTX2Video

D = "/home/bert/models/LTX-2.5-Diffusers"
IMG = "/home/bert/faf-work/lotus7.jpg"
W, H = 640, 480


def to_cl(t):
    """[B, C, T, H, W] (B=1) -> channels-last [T, H, W, C] contiguous fp32 numpy."""
    assert t.shape[0] == 1, t.shape
    return t[0].permute(1, 2, 3, 0).contiguous().float().numpy()


def dump(outdir, name, t, dtype):
    a = to_cl(t)
    if dtype == "bf16":
        a = a.astype(np.float32)
        # round to bf16 then back to fp32 (match engine bf16 activations)
        b = a.view(np.uint32)
        # round-to-nearest-even to bf16
        rounded = ((b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000).view(np.float32)
        a = rounded
    a.tofile(os.path.join(outdir, name + ".f32"))
    np.save(os.path.join(outdir, name + ".shape.npy"), np.array(a.shape, dtype=np.int64))
    print(f"  {name:20s} {tuple(a.shape)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dt = torch.float32 if args.dtype == "fp32" else torch.bfloat16

    print("loading VAE...", flush=True)
    vae = AutoencoderKLLTX2Video.from_pretrained(D + "/vae", torch_dtype=dt)
    vae.eval()
    enc = vae.encoder

    img = Image.open(IMG).convert("RGB").resize((W, H), Image.LANCZOS)
    arr = np.asarray(img).astype(np.float32) / 127.5 - 1.0
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).unsqueeze(2).to(dt)  # [1,3,1,H,W]

    p, p_t = enc.patch_size, enc.patch_size_t
    B, C, F, HH, WW = x.shape
    Tp, Hp, Wp = F // p_t, HH // p, WW // p
    with torch.no_grad():
        h = x.reshape(B, C, Tp, p_t, Hp, p, Wp, p)
        h = h.permute(0, 1, 3, 7, 5, 2, 4, 6).flatten(1, 4)
        dump(args.out, "01_patchify", h, args.dtype)

        h = enc.conv_in(h, causal=True)
        dump(args.out, "02_conv_in", h, args.dtype)

        for b, db in enumerate(enc.down_blocks):
            for i, resnet in enumerate(db.resnets):
                h = resnet(h, causal=True)
                dump(args.out, f"03_blk{b}_res{i}", h, args.dtype)
            if db.downsamplers is not None:
                for ds in db.downsamplers:
                    h = ds(h, causal=True)
                    dump(args.out, f"04_blk{b}_ds", h, args.dtype)

        for i, resnet in enumerate(enc.mid_block.resnets):
            h = resnet(h, causal=True)
            dump(args.out, f"05_mid{i}", h, args.dtype)

        h = enc.norm_out(h)
        h = enc.conv_act(h)
        dump(args.out, "06_norm_silu", h, args.dtype)

        h = enc.conv_out(h, causal=True)
        dump(args.out, "07_conv_out", h, args.dtype)  # [1, 129, 1, Hp/8, Wp/8]

        # reproduce the packed normalized frame-0 latent (mean = first 128 conv_out channels)
        lm = vae.latents_mean.view(1, -1, 1, 1, 1).to(dt)
        ls = vae.latents_std.view(1, -1, 1, 1, 1).to(dt)
        mean = h[:, :128]
        lat = (mean.float() - lm.float()) / ls.float()
        Hp8, Wp8 = lat.shape[3], lat.shape[4]
        packed = lat[0].squeeze(1).reshape(128, Hp8 * Wp8).T.contiguous()  # [Hp8*Wp8, 128]
        packed.numpy().tofile(os.path.join(args.out, "packed.f32"))
        print(f"packed {tuple(packed.shape)}", flush=True)

        # sanity vs the reference
        ref_path = "/home/bert/faf-work/lotus7_frame0.f32"
        if os.path.exists(ref_path):
            ref = np.fromfile(ref_path, dtype=np.float32)
            mine = packed.numpy().reshape(-1)
            if ref.shape == mine.shape:
                l2 = np.sqrt(np.mean((mine - ref) ** 2)) / max(np.sqrt(np.mean(ref**2)), 1e-30)
                cos = float(np.dot(mine, ref) / (np.linalg.norm(mine) * np.linalg.norm(ref) + 1e-30))
                print(f"ORACLE CHECK vs lotus7_frame0.f32: l2_rel={l2:.6f} cos={cos:.6f}", flush=True)
            else:
                print(f"ORACLE CHECK shape mismatch {mine.shape} vs {ref.shape}", flush=True)


if __name__ == "__main__":
    main()
