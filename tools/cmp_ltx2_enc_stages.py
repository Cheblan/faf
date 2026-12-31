#!/usr/bin/env python3
"""Compare the engine's STRIX_LTX2_ENC_DUMP intermediates against the diffusers oracle dumps
(dump_ltx2_enc_stages.py), stage by stage, to find the FIRST diverging stage.

Usage: cmp_ltx2_enc_stages.py <eng_dir> <oracle_dir>
"""
import os
import sys

import numpy as np


def load(p):
    return np.fromfile(p, dtype=np.float32).astype(np.float64)


def main():
    eng, oracle = sys.argv[1], sys.argv[2]
    names = sorted(f[:-4] for f in os.listdir(oracle) if f.endswith(".f32"))
    worst = 0.0
    first_fail = None
    for n in names:
        ep = os.path.join(eng, n + ".f32")
        if not os.path.exists(ep):
            print(f"{n:22s} MISSING in engine dump")
            continue
        e = load(ep)
        g = load(os.path.join(oracle, n + ".f32"))
        if e.shape != g.shape:
            print(f"{n:22s} SHAPE eng={e.shape} oracle={g.shape}  <-- STRUCTURAL")
            if first_fail is None:
                first_fail = n
            continue
        se = np.sqrt(np.mean((e - g) ** 2))
        sg = np.sqrt(np.mean(g**2))
        l2 = se / max(sg, 1e-30)
        cos = float(np.dot(e, g) / max(np.linalg.norm(e) * np.linalg.norm(g), 1e-30))
        tag = "PASS" if (l2 < 2e-2 and cos > 0.99) else "FAIL"
        if tag == "FAIL" and first_fail is None:
            first_fail = n
        worst = max(worst, l2)
        print(f"{n:22s} l2_rel={l2:.6f} cos={cos:.6f} {tag}")
    print(f"\nworst l2_rel = {worst:.6f}")
    print(f"FIRST FAILING/STRUCTURAL stage = {first_fail}")


if __name__ == "__main__":
    main()
