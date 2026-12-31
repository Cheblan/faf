#!/usr/bin/env python3
# Compare golden (fp32, ltx2_gold1_int) vs engine (bf16, ltx2_gold1_int_eng) stage dumps for one block.
# Residual stream (after_self/after_cross/after_a2v/video_hidden) + cross/a2v q/k/v. Shows WHERE in the
# block the engine departs from the golden. Usage: python3 tools/cmp_blk.py [BLK]
import numpy as np, os, sys
GOLD = "/home/bert/faf-work/ltx2_gold1_int"
ENG  = "/home/bert/faf-work/ltx2_gold1_int_eng"
BLK  = str(sys.argv[1] if len(sys.argv) > 1 else "26").zfill(2)

def load_bf16(p):
    return (np.fromfile(p, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
def load_f32(p):
    return np.fromfile(p, dtype=np.float32)
def l2_rel(a, b):
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))
def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))

# (golden suffix, engine suffix, label)
stages = [
    ("after_self",        "s_after_self",        "residual after self-attn"),
    ("after_cross",       "s_after_cross",       "residual after cross-attn"),
    ("after_a2v",         "s_after_a2v",         "residual after a2v"),
    ("video_hidden",      "video_hidden",        "block output (after FF)"),
    ("attnop_cross_qn",   "s_cross_qn",          "cross q post-QK-norm"),
    ("attnop_cross_kn",   "s_cross_kn",          "cross k post-QK-norm"),
    ("attnop_cross_v",    "s_cross_v",           "cross v"),
    ("attnop_a2v_qn",     "s_a2v_qn",            "a2v q post-QK-norm"),
    ("attnop_a2v_kn",     "s_a2v_kn",            "a2v k post-QK-norm"),
    ("attnop_a2v_v",      "s_a2v_v",             "a2v v"),
]
print(f"=== blk{BLK}: golden (fp32) vs engine (bf16) ===")
for gs, es, label in stages:
    gp = os.path.join(GOLD, f"blk{BLK}_{gs}.bin")
    ep = os.path.join(ENG,  f"blk{BLK}_{es}.bin")
    if not os.path.exists(gp):
        print(f"[{label:28s}] golden MISSING"); continue
    if not os.path.exists(ep):
        print(f"[{label:28s}] engine MISSING"); continue
    g = load_f32(gp); e = load_bf16(ep)
    n = min(g.size, e.size)
    print(f"[{label:28s}] n={n:7d}  l2_rel={l2_rel(e[:n], g[:n]):.6f}  cos={cos(e[:n], g[:n]):.6f}")