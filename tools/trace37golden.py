import numpy as np

GOLD = "/home/bert/faf-work/ltx2_gold1_int"
BAK  = "/home/bert/faf-work/ltx2_gold1_int_bak_ff"
ENG  = "/home/bert/faf-work/ltx2_gold1_int_eng"

def bf16(p):
    return (np.fromfile(p, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
def f32(p):
    return np.fromfile(p, dtype=np.float32)

Tv, V = 48, 4096

# 1. determinism check: did the re-run reproduce the old golden blk37_in_v?
new_in = f32(f"{GOLD}/blk37_in_v.bin")
bak_in = f32(f"{BAK}/blk37_in_v.bin")
print("=== determinism: blk37_in_v new vs bak ===")
print("  max_abs_diff =", float(np.abs(new_in - bak_in).max()), " shape", new_in.shape)

# 2. golden FF (fp32 [1,48,4096] -> [48,4096]); ff_in == ff_mod, ff_out == ff_w2
g_mod = f32(f"{GOLD}/blk37_ff_in.bin").reshape(Tv, V)
g_w2  = f32(f"{GOLD}/blk37_ff_out.bin").reshape(Tv, V)

# 3. engine FF (bf16 [48,4096])
e_mod = bf16(f"{ENG}/blk37_s_ff_mod.bin").reshape(Tv, V)
e_w2  = bf16(f"{ENG}/blk37_s_ff_w2.bin").reshape(Tv, V)

print("=== tok44 / ch3999 ===")
print("  ff_mod: golden", float(g_mod[44,3999]), " engine", float(e_mod[44,3999]))
print("  ff_w2 : golden", float(g_w2[44,3999]),  " engine", float(e_w2[44,3999]))

print("=== per-token norms ===")
for name, g, e in [("ff_mod", g_mod, e_mod), ("ff_w2", g_w2, e_w2)]:
    gn = np.linalg.norm(g, axis=1); en = np.linalg.norm(e, axis=1)
    print(f"  {name}: tok44 golden={gn[44]:8.1f} engine={en[44]:8.1f} | "
          f"golden mean={gn.mean():7.1f} max={gn.max():8.1f} | engine mean={en.mean():7.1f} max={en.max():8.1f}")

print("=== tok44 rank by norm ===")
gn_mod = np.linalg.norm(g_mod, axis=1); en_mod = np.linalg.norm(e_mod, axis=1)
gn_w2  = np.linalg.norm(g_w2,  axis=1); en_w2  = np.linalg.norm(e_w2,  axis=1)
print("  ff_mod tok44 rank: golden", int((gn_mod > gn_mod[44]).sum())+1, " engine", int((en_mod > en_mod[44]).sum())+1)
print("  ff_w2  tok44 rank: golden", int((gn_w2  > gn_w2[44]).sum())+1,  " engine", int((en_w2  > en_w2[44]).sum())+1)
print("  golden ff_w2 top-6:", sorted([(i, round(float(gn_w2[i]),1)) for i in range(Tv)], key=lambda x:-x[1])[:6])
print("  engine ff_w2 top-6:", sorted([(i, round(float(en_w2[i]),1)) for i in range(Tv)], key=lambda x:-x[1])[:6])

print("=== ff_w2[:,3999] across tokens ===")
print("  golden tok44 =", float(g_w2[44,3999]), " others |max| =", float(np.abs(np.delete(g_w2[:,3999],44)).max()))
print("  engine tok44 =", float(e_w2[44,3999]), " others |max| =", float(np.abs(np.delete(e_w2[:,3999],44)).max()))

print("=== overall FF divergence (golden vs engine) ===")
print("  ff_mod l2_rel =", float(np.linalg.norm(g_mod-e_mod)/np.linalg.norm(g_mod)))
print("  ff_w2  l2_rel =", float(np.linalg.norm(g_w2-e_w2)/np.linalg.norm(g_w2)))

# cosine of tok44 ff_mod direction, golden vs engine
def cos(a,b): return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
print("=== tok44 ff_mod direction cosine (golden vs engine) ===")
print("  cos =", cos(g_mod[44], e_mod[44]))