#!/usr/bin/env python3
# Compare golden vs engine STEP-0 per-block video hidden states (blk{i}_step0_video_hidden.bin).
# Locates the first block where the engine departs from the golden at step 0.
# Usage: python3 tools/cmp_step0.py [GOLD_DIR] [ENG_DIR]
import numpy as np, os, sys
GOLD = sys.argv[1] if len(sys.argv) > 1 else "/home/bert/faf-work/ltx2_gold1_int"
ENG  = sys.argv[2] if len(sys.argv) > 2 else "/home/bert/faf-work/ltx2_gold1_eng_teacher_s0"

def bf16(p): return (np.fromfile(p, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
def f32(p):  return np.fromfile(p, dtype=np.float32)
def l2(a, b):  return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))
def cos(a, b): return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))

print("blk      l2_rel        cos")
prev = None
for i in range(48):
    gp = os.path.join(GOLD, "blk%02d_step0_video_hidden.bin" % i)
    ep = os.path.join(ENG,  "blk%02d_step0_video_hidden.bin" % i)
    if not (os.path.exists(gp) and os.path.exists(ep)):
        print("%02d MISSING" % i); continue
    g = f32(gp); e = bf16(ep); n = min(g.size, e.size)
    v = l2(e[:n], g[:n]); c = cos(e[:n], g[:n])
    flag = "  <== JUMP" if (prev is not None and v > prev * 1.5 + 0.01) else ""
    print("%02d  %10.6f  %10.6f%s" % (i, v, c, flag))
    prev = v