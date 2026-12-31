import numpy as np, os, sys
GOLD = "/home/bert/faf-work/ltx2_gold1_int"
ENG  = "/home/bert/faf-work/ltx2_gold1_int_eng"
BLK  = sys.argv[1] if len(sys.argv) > 1 else "00"
if len(BLK) == 1 or (BLK.isdigit() and len(BLK) == 2): BLK = BLK.zfill(2)
V, Tv, Nt = 4096, 48, 256

def load_bf16(p):
    return (np.fromfile(p, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
def load_f32(p):
    return np.fromfile(p, dtype=np.float32)
def l2_rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))
def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

# (golden attnop name, engine s_ name, engine rows)  q is Tv rows, k/v are Nt rows
pairs = [("cross_qn", "cross_qn", Tv), ("cross_kn", "cross_kn", Nt), ("cross_v", "cross_v", Nt)]
for gname, ename, rows in pairs:
    gp = os.path.join(GOLD, f"blk{BLK}_attnop_{gname}.bin")
    ep = os.path.join(ENG,  f"blk{BLK}_s_{ename}.bin")
    g = load_f32(gp)
    e = load_bf16(ep)
    print(f"{gname}: golden {g.size} fp32, engine {e.size} bf16")
    n = min(g.size, e.size)
    g = g[:n].reshape(-1, V)
    e = e[:n].reshape(-1, V)
    print(f"  reshaped to {g.shape} (took first {n} elems)")
    print(f"  l2_rel={l2_rel(e, g):.6f}")
    if g.shape[0] == Tv:
        print(f"  tok44 cos={cos(g[44], e[44]):.6f}  norm gold/eng={np.linalg.norm(g[44]):.3f}/{np.linalg.norm(e[44]):.3f}")
    d = np.linalg.norm(e - g, axis=1)
    top = np.argsort(d)[::-1][:6]
    print(f"  per-row l2 top-6: {[(int(t), round(float(d[t]),2)) for t in top]}")