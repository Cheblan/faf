#!/usr/bin/env python3
# Compare the engine's bf16 block-0 stage dumps (STRIX_LTX2_DBG) against the probe's fp32 oracle
# dumps (probe_ltx2_blk0.py), stage by stage.
#
# Usage: cmp_ltx2_stages.py <eng_dir> <probe_dir>

import os
import sys

import numpy as np


def load_bf16(p):
    return (np.fromfile(p, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def main():
    eng, probe = sys.argv[1], sys.argv[2]
    pfx = sys.argv[3] if len(sys.argv) > 3 else "blk00_s_"
    names = sorted(f for f in os.listdir(probe) if f.startswith(pfx))
    worst = 0.0
    for n in names:
        ep = os.path.join(eng, n)
        if not os.path.exists(ep):
            print(f"{n:32s} MISSING in engine dump")
            continue
        e = load_bf16(ep).astype(np.float64)
        g = np.fromfile(os.path.join(probe, n), dtype=np.float32).astype(np.float64)
        if e.shape != g.shape:
            print(f"{n:32s} SHAPE eng={e.shape} probe={g.shape}")
            continue
        se = np.sqrt(np.mean((e - g) ** 2))
        sg = np.sqrt(np.mean(g ** 2))
        l2 = se / max(sg, 1e-30)
        cos = float(np.dot(e, g) / max(np.linalg.norm(e) * np.linalg.norm(g), 1e-30))
        tag = "PASS" if (l2 < 1e-2 and cos > 0.999) else "FAIL"
        worst = max(worst, l2)
        print(f"{n:32s} l2_rel={l2:.6f} cos={cos:.6f} {tag}")
    print(f"worst l2_rel = {worst:.6f}")


if __name__ == "__main__":
    main()
