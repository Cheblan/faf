# Recompute cross-attn from engine-dumped q/k/v and compare to engine cross_attn output.
# Isolates the attention KERNEL from the q/k/v projections. blk00 (clean input).
import numpy as np, os, sys

ENG = "/home/bert/faf-work/ltx2_gold1_int_eng"
BLK = sys.argv[1] if len(sys.argv) > 1 else "0"
BLK = str(BLK).zfill(2)
V, Tv, Nt = 4096, 48, 256
HEADS, HD = 32, 128

def load_bf16(p):
    return (np.fromfile(p, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)

def l2_rel(a, b):
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))

def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))

p = lambda n: os.path.join(ENG, f"blk{BLK}_s_{n}.bin")
qn = load_bf16(p("cross_qn")).reshape(Tv, HEADS, HD)      # q after QK-norm
kn = load_bf16(p("cross_kn")).reshape(Nt, HEADS, HD)      # k after QK-norm
vv = load_bf16(p("cross_v")).reshape(Nt, HEADS, HD)       # v
attn = load_bf16(p("cross_attn")).reshape(Tv, HEADS, HD)  # engine attention out

scale = 1.0 / np.sqrt(HD)
# recompute attention per head: softmax(q k^T * scale) v
out = np.zeros_like(attn)
for h in range(HEADS):
    q = qn[:, h, :].astype(np.float64)          # (Tv, HD)
    k = kn[:, h, :].astype(np.float64)          # (Nt, HD)
    v = vv[:, h, :].astype(np.float64)          # (Nt, HD)
    scores = (q @ k.T) * scale                  # (Tv, Nt)
    scores = scores - scores.max(axis=1, keepdims=True)
    e = np.exp(scores)
    w = e / e.sum(axis=1, keepdims=True)
    out[:, h, :] = w @ v

out = out.reshape(Tv, V).astype(np.float32)
eng = attn.reshape(Tv, V)

print(f"=== blk{BLK} cross-attn kernel check (recomputed vs engine cross_attn) ===")
print(f"  l2_rel(recomp, eng) = {l2_rel(out, eng):.6f}")
print(f"  tok44 cos            = {cos(out[44], eng[44]):.6f}")
print(f"  tok44 norm recomp/eng = {np.linalg.norm(out[44]):.3f} / {np.linalg.norm(eng[44]):.3f}")
# per-token l2 top
pt = [ (t, float(np.linalg.norm(out[t]-eng[t]))) for t in range(Tv) ]
pt.sort(key=lambda x: -x[1])
print(f"  per-token l2 top-6: {[(t, round(v,2)) for t,v in pt[:6]]}")
# also: is cross_attn itself sane vs a no-op? norm distribution
print(f"  cross_attn norm: tok44={np.linalg.norm(eng[44]):.3f} mean={np.linalg.norm(eng,axis=1).mean():.3f} max={np.linalg.norm(eng,axis=1).max():.3f}")