#!/usr/bin/env python3
"""Decisive reconstruction-free check: is the engine INTERNALLY consistent at blk46 step0?

Take the engine's own s_after_a2v (residual feeding norm3), apply affine-free RMSNorm in
Python (exactly what rmsnorm_zc with w=0 does), and compare to the engine's own s_ff_norm.

- If they MATCH  -> norm3 kernel is correct; the entire ff_in/s_ff_mod divergence (0.743) is
                    residual-stream drift, NOT a norm bug.
- If they DIVERGE -> the norm3 kernel (or its input) is itself wrong.

Also reports the golden ff_in vs engine s_ff_mod (direct, no reconstruction) for reference.
Usage: cmp_norm3_internal.py [GOLD_DIR] [ENG_DIR] [BLK]
"""
import sys, os
import numpy as np

GOLD = sys.argv[1] if len(sys.argv) > 1 else "/home/bert/faf-work/ltx2_gold1_int"
ENG  = sys.argv[2] if len(sys.argv) > 2 else "/home/bert/faf-work/ltx2_gold1_eng_teacher_s0"
BLK  = int(sys.argv[3]) if len(sys.argv) > 3 else 46
EPS  = 1e-6

def load_bf16(path):
    """Engine dumps are bf16 (uint16). Reinterpret as fp32 via <<16."""
    raw = np.fromfile(path, dtype=np.uint16)
    return (raw.astype(np.uint32) << 16).view(np.float32)

def load_f32(path):
    return np.fromfile(path, dtype=np.float32)

def l2rel(a, b):
    a = a.ravel().astype(np.float64); b = b.ravel().astype(np.float64)
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))

def cos(a, b):
    a = a.ravel().astype(np.float64); b = b.ravel().astype(np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

blk = f"blk{BLK:02d}"
# Engine stage dumps (bf16) - flat, reshape to (Tv, V)
Tv, V = 48, 4096
eng_a2v   = load_bf16(os.path.join(ENG, f"{blk}_step0_s_after_a2v.bin")).reshape(Tv, V)
eng_ffnorm= load_bf16(os.path.join(ENG, f"{blk}_step0_s_ff_norm.bin")).reshape(Tv, V)
eng_ffmod = load_bf16(os.path.join(ENG, f"{blk}_step0_s_ff_mod.bin")).reshape(Tv, V)
# Golden (fp32)
gold_ffin = load_f32(os.path.join(GOLD, f"{blk}_step0_ff_in.bin")).reshape(Tv, V)

print(f"blk{BLK} step-0 internal-consistency check")
print(f"  shapes: after_a2v={eng_a2v.shape} ff_norm={eng_ffnorm.shape} ff_mod={eng_ffmod.shape} gold_ff_in={gold_ffin.shape}")

# Apply affine-free RMSNorm to the engine's own after_a2v, per-row (Tv, V)
resid = eng_a2v.astype(np.float64)
rms = np.sqrt((resid * resid).mean(axis=1, keepdims=True) + EPS)
norm3_py = (resid / rms).astype(np.float32)

print()
print("  [internal] engine after_a2v -> python RMSNorm vs engine s_ff_norm : "
      f"l2_rel={l2rel(norm3_py, eng_ffnorm):.6f} cos={cos(norm3_py, eng_ffnorm):.6f}")
print("  [internal] engine s_ff_norm vs engine s_ff_mod (modulation delta)  : "
      f"l2_rel={l2rel(eng_ffnorm, eng_ffmod):.6f} cos={cos(eng_ffnorm, eng_ffmod):.6f}")
print("  [direct]   golden ff_in vs engine s_ff_mod                          : "
      f"l2_rel={l2rel(gold_ffin, eng_ffmod):.6f} cos={cos(gold_ffin, eng_ffmod):.6f}")
