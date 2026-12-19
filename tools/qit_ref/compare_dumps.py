#!/usr/bin/env python3
"""Compare engine vs reference intermediate dumps (bf16 raw files, <prefix>_<name>.bin)."""
import sys

import numpy as np

engine_prefix, ref_prefix = sys.argv[1], sys.argv[2]
names = sys.argv[3].split(",") if len(sys.argv) > 3 else [
    "x", "qkv", "attn", "gu", "h", "proj", "ln", "mod", "no_scale", "temb2", "k0", "v0", "out",
]


def load(prefix, name):
    raw = np.fromfile(f"{prefix}_{name}.bin", dtype="<u2")
    return (raw.astype(np.uint32) << 16).view(np.float32).copy()


for name in names:
    try:
        a = load(engine_prefix, name)
        b = load(ref_prefix, name)
    except FileNotFoundError as e:
        print(f"{name:10s} MISSING: {e}")
        continue
    if a.shape != b.shape:
        # flat compare fallback (shapes may differ in view, not size)
        if a.size == b.size:
            a, b = a.ravel(), b.ravel()
        else:
            print(f"{name:10s} SHAPE MISMATCH engine={a.shape} ref={b.shape}")
            continue
    num = np.abs(a - b)
    den = np.maximum(np.abs(b), 1e-2)
    rel = num / den
    l2 = float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))
    cos = float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    pct50, pct99 = np.percentile(rel, [50, 99])
    print(f"{name:10s} n={a.size:7d} l2_rel={l2:.6f} cos={cos:.8f} max_abs={num.max():.5f} "
          f"rel50/99={pct50:.4f}/{pct99:.4f}")
