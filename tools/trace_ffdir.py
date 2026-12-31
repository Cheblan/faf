import numpy as np, os

GOLD = "/home/bert/faf-work/ltx2_gold1_int"
ENG  = "/home/bert/faf-work/ltx2_gold1_int_eng"
# block -> engine dump dir (current eng dir accumulates blk25/36/37)
DIRS = { 0: ENG, 25: ENG, 36: ENG, 37: ENG }

def bf16(p):
    return (np.fromfile(p, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
def f32(p):
    return np.fromfile(p, dtype=np.float32)

Tv, V = 48, 4096
def cos(a,b): return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))

print("blk | ff_mod tok44 cos(gold,eng) | ff_mod l2_rel | tok44 norm gold/eng | tok44 rank gold/eng")
for blk, d in sorted(DIRS.items()):
    ep = f"{d}/blk{blk:02d}_s_ff_mod.bin"
    gp = f"{GOLD}/blk{blk:02d}_ff_in.bin"
    if not (os.path.exists(ep) and os.path.exists(gp)):
        print(f"{blk} | MISSING eng={os.path.exists(ep)} gold={os.path.exists(gp)}")
        continue
    e = bf16(ep).reshape(Tv, V)
    g = f32(gp).reshape(Tv, V)
    c = cos(g[44], e[44])
    l2 = float(np.linalg.norm(g - e) / np.linalg.norm(g))
    gn = np.linalg.norm(g, axis=1); en = np.linalg.norm(e, axis=1)
    rg = int((gn > gn[44]).sum())+1; re = int((en > en[44]).sum())+1
    print(f"{blk:3d} | {c:28.4f} | {l2:12.4f} | {gn[44]:8.1f}/{en[44]:8.1f} | {rg}/{re}")