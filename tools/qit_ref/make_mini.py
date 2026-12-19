#!/usr/bin/env python3
"""Patterned-but-bounded mini Qwen-Image-2.1 checkpoint (for converter/smoke/reference tests).

Weights are small bounded values rounded to bf16 so activations stay finite:
  - zero-centered norms (text_norm): stored near 0 (effective scale = stored + 1 ~ 1)
  - plain norms (norm_q/norm_k): 1 + small noise
  - everything else: uniform [-0.08, 0.08]
VAE tensors stay F32 patterns (unused by the DiT smoke).
"""
import json
import os
import random
import struct

import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/home/bert/models/qit-mini"
for d in ("transformer", "text_encoder", "vae"):
    os.makedirs(f"{ROOT}/{d}", exist_ok=True)


def f32_to_bf16_bits(f):
    u = struct.unpack("<I", struct.pack("<f", f))[0]
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFFFFFF
    return (u >> 16) & 0xFFFF


def value_for(name, i, rng):
    if "text_norm" in name:
        return rng.uniform(-0.03, 0.03)  # zero-centered: effective scale ~ 1
    if "norm" in name:
        return 1.0 + rng.uniform(-0.03, 0.03)  # plain norm weights ~ 1
    return rng.uniform(-0.08, 0.08)


def write_st(path, tensors):
    hdr, off, data = {}, 0, b""
    for name, dt, shape in tensors:
        nelem = 1
        for s in shape:
            nelem *= s
        seed = 0
        for ch in name:
            seed = (seed * 131 + ord(ch)) & 0xFFFFFFFF
        rng = random.Random(seed)
        if dt == "BF16":
            raw = b"".join(struct.pack("<H", f32_to_bf16_bits(value_for(name, i, rng))) for i in range(nelem))
        else:
            raw = bytes(((i * 31 + seed) ^ ((i >> 8) * 17)) & 0xFF for i in range(nelem * 4))
        hdr[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(raw)]}
        off += len(raw)
        data += raw
    hb = json.dumps(hdr).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(data)
    return list(hdr.keys())


t = [
    ("img_in.weight", "BF16", [256, 64]),
    ("txt_in.in_layer.weight", "BF16", [256, 256]),
    ("txt_in.out_layer.weight", "BF16", [256, 256]),
    ("txt_in.text_norm.weight", "BF16", [256]),
    ("time_text_embed.timestep_embedder.linear_1.weight", "BF16", [256, 256]),
    ("time_text_embed.timestep_embedder.linear_2.weight", "BF16", [256, 256]),
    ("modulation.1.weight", "BF16", [1024, 256]),
    ("norm_out.linear.weight", "BF16", [256, 256]),
    ("proj_out.weight", "BF16", [64, 256]),
]
for n in range(2):
    p = f"transformer_blocks.{n}."
    t += [
        (p + "attn.to_q.weight", "BF16", [256, 256]),
        (p + "attn.to_k.weight", "BF16", [256, 256]),
        (p + "attn.to_v.weight", "BF16", [256, 256]),
        (p + "attn.to_out.0.weight", "BF16", [256, 256]),
        (p + "attn.norm_q.weight", "BF16", [128]),
        (p + "attn.norm_k.weight", "BF16", [128]),
        (p + "img_mlp.gate_layer.weight", "BF16", [768, 256]),
        (p + "img_mlp.proj.weight", "BF16", [768, 256]),
        (p + "img_mlp.out.weight", "BF16", [256, 768]),
    ]
names = write_st(f"{ROOT}/transformer/diffusion_pytorch_model-00001-of-00001.safetensors", t)
json.dump(
    {
        "metadata": {},
        "weight_map": {n: "diffusion_pytorch_model-00001-of-00001.safetensors" for n in names},
    },
    open(f"{ROOT}/transformer/diffusion_pytorch_model.safetensors.index.json", "w"),
)
json.dump(
    {
        "num_attention_heads": 2,
        "attention_head_dim": 128,
        "num_layers": 2,
        "mlp_ratio": 3,
        "in_channels": 64,
        "patch_size": 1,
        "eps": 1e-6,
    },
    open(f"{ROOT}/transformer/config.json", "w"),
)

t = [("model.language_model.embed_tokens.weight", "BF16", [1000, 256])]
for n in range(2):
    p = f"model.language_model.layers.{n}."
    t += [
        (p + "input_layernorm.weight", "BF16", [256]),
        (p + "post_attention_layernorm.weight", "BF16", [256]),
        (p + "self_attn.q_norm.weight", "BF16", [128]),
        (p + "self_attn.k_norm.weight", "BF16", [128]),
        (p + "self_attn.q_proj.weight", "BF16", [256, 256]),
        (p + "self_attn.k_proj.weight", "BF16", [128, 256]),
        (p + "self_attn.v_proj.weight", "BF16", [128, 256]),
        (p + "self_attn.o_proj.weight", "BF16", [256, 256]),
        (p + "mlp.gate_proj.weight", "BF16", [768, 256]),
        (p + "mlp.up_proj.weight", "BF16", [768, 256]),
        (p + "mlp.down_proj.weight", "BF16", [256, 768]),
    ]
t.append(("model.language_model.norm.weight", "BF16", [256]))
names = write_st(f"{ROOT}/text_encoder/model-00001-of-00001.safetensors", t)
json.dump(
    {"metadata": {}, "weight_map": {n: "model-00001-of-00001.safetensors" for n in names}},
    open(f"{ROOT}/text_encoder/model.safetensors.index.json", "w"),
)
json.dump(
    {
        "text_config": {
            "num_hidden_layers": 2,
            "hidden_size": 256,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "vocab_size": 1000,
            "rope_theta": 5000000,
            "rms_norm_eps": 1e-6,
        }
    },
    open(f"{ROOT}/text_encoder/config.json", "w"),
)

t = [
    ("encoder.conv_in.weight", "F32", [8, 4, 3, 3]),
    ("encoder.conv_in.bias", "F32", [8]),
    ("encoder.conv_out.weight", "F32", [8, 8, 3, 3]),
    ("encoder.conv_out.bias", "F32", [8]),
    ("decoder.conv_in.weight", "F32", [16, 4, 3, 3]),
    ("decoder.conv_out.weight", "F32", [4, 16, 3, 3]),
    ("decoder.conv_out.bias", "F32", [4]),
]
write_st(f"{ROOT}/vae/diffusion_pytorch_model.safetensors", t)
json.dump(
    {
        "z_dim": 4,
        "scale_factor_spatial": 16,
        "scale_factor_temporal": 8,
        "latents_mean": [0.1, 0.2, 0.3, 0.4],
        "latents_std": [1.0, 1.0, 1.0, 1.0],
    },
    open(f"{ROOT}/vae/config.json", "w"),
)
print("mini at", ROOT)
