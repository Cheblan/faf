#!/usr/bin/env python3
"""Check anchor alignment: does the engine's OWN blk00 in_v match the golden's blk00 in_v?

If the engine's in_v and the golden's in_v differ, then the golden in_v is NOT the same
tensor the engine feeds into the block, and every 'vs in_v' comparison is misaligned.

Usage: cmp_anchor.py [GOLD_DIR] [ENG_DIR] [BLK]
"""
import sys, os
import numpy as np

GOLD = sys.argv[1] if len(sys.argv) > 1 else "/home/bert/faf-work/ltx2_gold1_int"
ENG  = sys.argv[2] if len(sys.argv) > 2 else "/home/bert/faf-work/ltx2_gold1_eng_teacher_s0"
BLK  = int(sys.argv[3]) if len(sys.argv) > 3 else 0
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
g_in  = load_f32(os.path.join(GOLD, f"{blk}_step0_in_v.bin"))
e_in  = load_bf16(os.path.join(ENG, f"{blk}_step0_in_v.bin"))
g_out = load_f32(os.path.join(GOLD, f"{blk}_step0_video_hidden.bin"))
e_out = load_bf16(os.path.join(ENG, f"{blk}_step0_video_hidden.bin"))

print(f"blk{BLK} anchor alignment check")
print(f"  golden in_v  rms={np.sqrt((g_in**2).mean()):.4f} max={np.abs(g_in).max():.1f}")
print(f"  engine in_v  rms={np.sqrt((e_in**2).mean()):.4f} max={np.abs(e_in).max():.1f}")
print(f"  golden out   rms={np.sqrt((g_out**2).mean()):.4f} max={np.abs(g_out).max():.1f}")
print(f"  engine out   rms={np.sqrt((e_out**2).mean()):.4f} max={np.abs(e_out).max():.1f}")
print()
print(f"  engine in_v  vs golden in_v  : l2_rel={l2rel(e_in, g_in):.6f} cos={cos(e_in, g_in):.6f}")
print(f"  engine out   vs golden out   : l2_rel={l2rel(e_out, g_out):.6f} cos={cos(e_out, g_out):.6f}")
print(f"  engine in_v  vs engine out   : l2_rel={l2rel(e_in, e_out):.6f} cos={cos(e_in, e_out):.6f}")
