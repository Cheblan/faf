# Localize the a2v divergence (episode A) stage by stage, blk00 (clean inputs).
# Compares engine dumps (bf16, ltx2_gold1_int_eng/blkNN_s_*) vs golden dumps (fp32, ltx2_gold1_int/).
# Stages: modulated norms -> q/k/v post-QK-norm -> module output. Plus an fp64 kernel recompute from
# the engine's OWN post-rope q/k/v to test ltx2_attn_scalar at the a2v geometry (Tv=48 queries x Ta=18 keys).
# Usage: python3 tools/trace_a2v.py [BLK]
import numpy as np, os, sys
GOLD = "/home/bert/faf-work/ltx2_gold1_int"
ENG  = "/home/bert/faf-work/ltx2_gold1_int_eng"
BLK  = str(sys.argv[1] if len(sys.argv) > 1 else "0").zfill(2)
V, A = 4096, 2048
Tv, Ta = 48, 18  # golden 128x128x17
HEADS, HD = 32, 64

def load_bf16(p):
    return (np.fromfile(p, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
def load_f32(p):
    return np.fromfile(p, dtype=np.float32)
def l2_rel(a, b):
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))
def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
def rep(label, g, e):
    d = np.linalg.norm(e - g, axis=1) if g.ndim == 2 else np.array([0.0])
    print(f"[{label}] {g.shape}  l2_rel={l2_rel(e, g):.6f}  cos={cos(e.ravel(), g.ravel()):.6f}")
    if g.ndim == 2:
        print(f"    per-row l2 min/med/max = {d.min():.4f}/{np.median(d):.4f}/{d.max():.4f}   "
              f"row0 norm g/e = {np.linalg.norm(g[0]):.2f}/{np.linalg.norm(e[0]):.2f}")

# ---- stage-by-stage: (golden file, engine file, rows, dim, label)
pairs = [
    (f"blk{BLK}_a2v_modv.bin",      f"blk{BLK}_s_a2v_normv.bin", Tv, V, "a2v modulated video norm (input)"),
    (f"blk{BLK}_a2v_moda.bin",      f"blk{BLK}_s_a2v_norma.bin", Ta, A, "a2v modulated audio norm (input)"),
    (f"blk{BLK}_attnop_a2v_qn.bin", f"blk{BLK}_s_a2v_qn.bin",    Tv, A, "a2v q post-QK-norm"),
    (f"blk{BLK}_attnop_a2v_kn.bin", f"blk{BLK}_s_a2v_kn.bin",    Ta, A, "a2v k post-QK-norm"),
    (f"blk{BLK}_attnop_a2v_v.bin",  f"blk{BLK}_s_a2v_v.bin",     Ta, A, "a2v v"),
    (f"blk{BLK}_attnop_audio_to_video_attn.bin", f"blk{BLK}_s_a2v_proj.bin", Tv, V, "a2v module output (proj)"),
]
for gname, ename, rows, dim, label in pairs:
    gp, ep = os.path.join(GOLD, gname), os.path.join(ENG, ename)
    if not (os.path.exists(gp) and os.path.exists(ep)):
        print(f"[{label}] MISSING golden={os.path.exists(gp)} engine={os.path.exists(ep)}")
        continue
    n = min(load_f32(gp).size, load_bf16(ep).size)
    rep(label, load_f32(gp)[:n].reshape(-1, dim), load_bf16(ep)[:n].reshape(-1, dim))

# ---- fp64 kernel recompute: attention from the engine's OWN post-rope q/k/v (no mask, 1/sqrt(hd))
def eng(name, rows, dim):
    p = os.path.join(ENG, f"blk{BLK}_s_{name}.bin")
    return load_bf16(p)[: rows * dim].reshape(rows, dim).astype(np.float64) if os.path.exists(p) else None
qr, kr, vv, attn = eng("a2v_qr", Tv, A), eng("a2v_kr", Ta, A), eng("a2v_v", Ta, A), eng("a2v_attn", Tv, A)
if all(x is not None for x in (qr, kr, vv, attn)):
    q = qr.reshape(Tv, HEADS, HD).transpose(1, 0, 2)   # [H, Tv, hd]
    k = kr.reshape(Ta, HEADS, HD).transpose(1, 0, 2)   # [H, Ta, hd]
    v = vv.reshape(Ta, HEADS, HD).transpose(1, 0, 2)   # [H, Ta, hd]
    s = (q @ k.transpose(0, 2, 1)) / np.sqrt(HD)       # [H, Tv, Ta]
    s = s - s.max(-1, keepdims=True)
    p = np.exp(s); p /= p.sum(-1, keepdims=True)
    out = (p @ v).transpose(1, 0, 2).reshape(Tv, A)    # [Tv, A]
    rep("a2v kernel recompute (fp64) vs engine a2v_attn", out, attn)