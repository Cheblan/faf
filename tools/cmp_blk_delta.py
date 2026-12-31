#!/usr/bin/env python3
"""Per-block residual-stream delta comparison at step 0.

For each block, the residual stream enters as in_v and leaves as video_hidden.
The block's effect on the residual stream is delta = video_hidden - in_v.

We compare:
  - golden delta vs engine delta  (does the block inject the same change?)
  - engine in_v vs golden in_v    (is the incoming residual already wrong?)

A block whose DELTA diverges is injecting error into the residual stream.
A block whose IN_V diverges but DELTA matches is just inheriting bad input.

Usage: cmp_blk_delta.py [GOLD_DIR] [ENG_DIR]
"""
import sys, os
import numpy as np

GOLD = sys.argv[1] if len(sys.argv) > 1 else "/home/bert/faf-work/ltx2_gold1_int"
ENG  = sys.argv[2] if len(sys.argv) > 2 else "/home/bert/faf-work/ltx2_gold1_eng_teacher_s0"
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

print(f"{'blk':>3} | {'in_v l2':>9} {'in_v cos':>9} | {'out l2':>9} {'out cos':>9} | {'delta l2':>9} {'delta cos':>9} | verdict")
print("-" * 95)
prev_out_l2 = None
for b in range(48):
    blk = f"blk{b:02d}"
    gp = os.path.join(GOLD, f"{blk}_step0_in_v.bin")
    if not os.path.exists(gp):
        continue
    g_in  = load_f32(gp)
    g_out = load_f32(os.path.join(GOLD, f"{blk}_step0_video_hidden.bin"))
    e_in  = load_bf16(os.path.join(ENG, f"{blk}_step0_in_v.bin"))
    e_out = load_bf16(os.path.join(ENG, f"{blk}_step0_video_hidden.bin"))

    g_delta = g_out - g_in
    e_delta = e_out - e_in

    in_l2  = l2rel(e_in, g_in)
    out_l2 = l2rel(e_out, g_out)
    d_l2   = l2rel(e_delta, g_delta)
    d_cos  = cos(e_delta, g_delta)

    # verdict: is this block inheriting bad input, or injecting new error?
    if in_l2 > 0.02 and d_l2 < in_l2 * 0.5:
        verdict = "inherit"
    elif d_l2 > 0.05:
        verdict = "INJECT"
    else:
        verdict = "clean"

    flag = "  <== INJECT" if verdict == "INJECT" else ""
    print(f"{b:3d} | {in_l2:9.6f} {cos(e_in,g_in):9.6f} | {out_l2:9.6f} {cos(e_out,g_out):9.6f} | {d_l2:9.6f} {d_cos:9.6f} | {verdict}{flag}")
    prev_out_l2 = out_l2
