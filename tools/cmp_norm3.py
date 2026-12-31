#!/usr/bin/env python3
# Isolate the blk46 norm3 (rmsnorm) output from the modulation.
# golden: video_hidden = residual_after_a2v + ff_out  =>  residual_after_a2v = video_hidden - ff_out
# golden norm3 is affine-free RMSNorm: out = x / sqrt(mean(x^2)+eps)
# compare that against engine s_ff_norm (bf16). Also compare modulation residual:
#   golden ff_in = norm3_out*(1+scale)+shift  =>  we can't get scale/shift directly, but we can
#   check whether ff_in matches norm3_out_engine*(1+scale)+shift by testing ff_in vs s_ff_mod.
import numpy as np, sys, os

GOLD = sys.argv[1] if len(sys.argv) > 1 else "/home/bert/faf-work/ltx2_gold1_int"
ENG  = sys.argv[2] if len(sys.argv) > 2 else "/home/bert/faf-work/ltx2_gold1_eng_teacher_s0"
BLK  = sys.argv[3] if len(sys.argv) > 3 else "46"
EPS  = 1e-6
b = BLK.zfill(2)

def load_f32(path):
    return np.fromfile(path, dtype=np.float32)

def load_bf16_as_f32(path):
    u = np.fromfile(path, dtype=np.uint16)
    return (u.astype(np.uint32) << 16).view(np.float32)

def l2rel(a, b_):
    return float(np.linalg.norm(a - b_) / (np.linalg.norm(b_) + 1e-12))

def cos(a, b_):
    a = a.ravel(); b_ = b_.ravel()
    return float(np.dot(a, b_) / (np.linalg.norm(a) * np.linalg.norm(b_) + 1e-12))

Tv, V = 48, 4096
vh = load_f32(os.path.join(GOLD, f"blk{b}_step0_video_hidden.bin")).reshape(Tv, V)
ffo = load_f32(os.path.join(GOLD, f"blk{b}_step0_ff_out.bin")).reshape(Tv, V)
ffi = load_f32(os.path.join(GOLD, f"blk{b}_step0_ff_in.bin")).reshape(Tv, V)
inv = load_f32(os.path.join(GOLD, f"blk{b}_step0_in_v.bin")).reshape(Tv, V)

resid = vh - ffo                      # golden residual feeding norm3
rms = np.sqrt((resid**2).mean(axis=1, keepdims=True) + EPS)
norm3_gold = resid / rms              # affine-free RMSNorm output

ffn = load_bf16_as_f32(os.path.join(ENG, f"blk{b}_step0_s_ff_norm.bin")).reshape(Tv, V)
ffm = load_bf16_as_f32(os.path.join(ENG, f"blk{b}_step0_s_ff_mod.bin")).reshape(Tv, V)

print(f"blk{b} step-0 norm3 isolation (Tv={Tv} V={V})")
print(f"  golden resid(after a2v) rms={resid.std():.4f} max={np.abs(resid).max():.1f}")
print(f"  norm3_gold  vs engine s_ff_norm : l2_rel={l2rel(norm3_gold, ffn):.6f} cos={cos(norm3_gold, ffn):.6f}")
print(f"  norm3_gold  vs engine s_ff_mod  : l2_rel={l2rel(norm3_gold, ffm):.6f} cos={cos(norm3_gold, ffm):.6f}")
print(f"  golden ff_in vs engine s_ff_mod : l2_rel={l2rel(ffi, ffm):.6f} cos={cos(ffi, ffm):.6f}")
print(f"  golden in_v  vs (resid)         : l2_rel={l2rel(inv, resid):.6f} cos={cos(inv, resid):.6f}")
# per-row divergence of norm3 to see if it is uniform or outlier-driven
row_l2 = np.linalg.norm(norm3_gold - ffn, axis=1) / (np.linalg.norm(norm3_gold, axis=1) + 1e-12)
print(f"  per-row norm3 l2_rel: min={row_l2.min():.4f} med={np.median(row_l2):.4f} max={row_l2.max():.4f}")