#!/usr/bin/env python3
"""Stage-by-stage comparison of the engine's STRIX_FLUX2_DBG intermediate dumps (runtime/
flux2_gen.cpp) against the diffusers golden's --dump-int dumps (tools/gold_flux2_gen.py dit).

usage: cmp_flux2_dbg.py <engine_dir> <golden_dir>

Prints l2_rel / cos / max_abs per tensor in execution order and flags the first diverging stage
(l2_rel >= 1e-2 or cos <= 0.999 = FAIL, the house bf16-parity gate). Special case: the engine
dumps silu(temb) while the golden dumps the raw temb, so the golden side is SiLU'd here.
"""

import os
import sys

import numpy as np


def read_bf16(path):
    raw = np.fromfile(path, dtype=np.uint16)
    return (raw.astype(np.uint32) << 16).view(np.float32)


def silu(x):
    return x / (1.0 + np.exp(-x))


ORDER = (
    ["temb", "mod_img", "mod_txt", "mod_single", "x_emb"]
    + [f"x_dbl{i}" for i in range(8)]
    + [f"x_sgl{i}" for i in range(24)]
    + ["ln_out"]
)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    eng_dir, gold_dir = sys.argv[1], sys.argv[2]
    first_bad = None
    for name in ORDER:
        ep = os.path.join(eng_dir, name + ".bin")
        gp = os.path.join(gold_dir, name + ".bin")
        if not os.path.exists(ep) or not os.path.exists(gp):
            print(f"{name:12s} MISSING (eng={os.path.exists(ep)} gold={os.path.exists(gp)})")
            continue
        e = read_bf16(ep).astype(np.float64)
        g = read_bf16(gp).astype(np.float64)
        note = ""
        if name == "temb":
            g = silu(g)  # the engine dumps silu(temb); the golden the raw temb
            note = "  (gold silu'd)"
        if e.shape != g.shape:
            print(f"{name:12s} SHAPE MISMATCH {e.shape} vs {g.shape}")
            continue
        e_r, g_r = e.ravel(), g.ravel()
        l2 = np.linalg.norm(e_r - g_r) / max(np.linalg.norm(g_r), 1e-30)
        cos = float(e_r @ g_r / (np.linalg.norm(e_r) * np.linalg.norm(g_r) + 1e-30))
        mx = np.abs(e_r - g_r).max()
        verdict = "PASS" if l2 < 1e-2 and cos > 0.999 else "FAIL"
        if verdict == "FAIL" and first_bad is None:
            first_bad = name
        print(f"{name:12s} n={g_r.size:9d} l2_rel={l2:.6f} cos={cos:.9f} max_abs={mx:.6f} {verdict}{note}")
    print("first divergence:", first_bad or "none")
    return 1 if first_bad else 0


if __name__ == "__main__":
    sys.exit(main())
