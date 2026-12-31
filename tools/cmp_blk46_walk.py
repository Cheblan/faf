#!/usr/bin/env python3
"""Walk the engine's blk46 residual stream stage-by-stage at step 0 and find where it
diverges from the golden's only blk46 residual anchor (in_v = block input).

The golden dumps in_v (block input) and video_hidden (block output) for every block.
The engine dumps full intra-block stages for the STRIX_LTX2_DBG_BLK block.

For blk46 we have:
  golden:  in_v (residual entering blk46), video_hidden (residual leaving blk46)
  engine:  s_after_self, s_after_cross, s_after_a2v, s_after_ff  (residual at each sub-stage)

We compare the engine's residual at each sub-stage against the golden in_v anchor.
Since the residual only changes by the attn/a2v/ff deltas, a stage that is CLOSE to in_v
means that sub-stage hasn't diverged yet; the first stage that JUMPS is the origin.

Usage: cmp_blk46_walk.py [GOLD_DIR] [ENG_DIR] [BLK]
"""
import sys, os
import numpy as np

GOLD = sys.argv[1] if len(sys.argv) > 1 else "/home/bert/faf-work/ltx2_gold1_int"
ENG  = sys.argv[2] if len(sys.argv) > 2 else "/home/bert/faf-work/ltx2_gold1_eng_teacher_s0"
BLK  = int(sys.argv[3]) if len(sys.argv) > 3 else 46
Tv, V = 48, 4096

def load_bf16(path):
    raw = np.fromfile(path, dtype=np.uint16)
    return (raw.astype(np.uint32) << 16).view(np.float32).reshape(Tv, V)

def load_f32(path):
    return np.fromfile(path, dtype=np.float32).reshape(Tv, V)

def l2rel(a, b):
    a = a.ravel().astype(np.float64); b = b.ravel().astype(np.float64)
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))

def cos(a, b):
    a = a.ravel().astype(np.float64); b = b.ravel().astype(np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

blk = f"blk{BLK:02d}"
gold_in  = load_f32(os.path.join(GOLD, f"{blk}_step0_in_v.bin"))
gold_out = load_f32(os.path.join(GOLD, f"{blk}_step0_video_hidden.bin"))

print(f"blk{BLK} step-0 residual-stream walk")
print(f"  golden in_v  rms={np.sqrt((gold_in**2).mean()):.4f} max={np.abs(gold_in).max():.1f}")
print(f"  golden out   rms={np.sqrt((gold_out**2).mean()):.4f} max={np.abs(gold_out).max():.1f}")
print()

# Engine residual stages (each is the residual stream after that sub-stage)
stages = ["s_after_self", "s_after_cross", "s_after_a2v", "s_after_ff"]
print("  engine residual stage vs golden in_v anchor (block input):")
prev = None
for s in stages:
    p = os.path.join(ENG, f"{blk}_step0_{s}.bin")
    if not os.path.exists(p):
        print(f"    {s:16s} : (missing)")
        continue
    e = load_bf16(p)
    lr = l2rel(e, gold_in)
    c  = cos(e, gold_in)
    rms = np.sqrt((e**2).mean())
    jump = ""
    if prev is not None:
        # compare to previous engine stage to see internal growth
        pe = load_bf16(os.path.join(ENG, f"{blk}_step0_{stages[stages.index(s)-1]}.bin"))
        jump = f"  (vs prev: l2={l2rel(e, pe):.4f})"
    print(f"    {s:16s} : l2_rel={lr:.6f} cos={c:.6f} rms={rms:.4f}{jump}")
    prev = s

print()
print("  engine s_after_ff vs golden video_hidden (block output):")
p = os.path.join(ENG, f"{blk}_step0_s_after_ff.bin")
if os.path.exists(p):
    e = load_bf16(p)
    print(f"    l2_rel={l2rel(e, gold_out):.6f} cos={cos(e, gold_out):.6f}")
