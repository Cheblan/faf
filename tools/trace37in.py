import numpy as np

GOLD = "/home/bert/faf-work/ltx2_gold1_int"
ENG  = "/home/bert/faf-work/ltx2_gold1_int_eng"

def bf16(p):
    return (np.fromfile(p, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
def f32(p):
    return np.fromfile(p, dtype=np.float32)

Tv, V = 48, 4096

# golden blk37 input (= blk36 output), fp32 [1,48,4096]
g_in = f32(f"{GOLD}/blk37_in_v.bin").reshape(Tv, V)

# engine blk36 output, bf16 [48,4096]
e_out = bf16(f"{ENG}/blk36_video_hidden.bin").reshape(Tv, V)

l2 = np.linalg.norm(g_in - e_out) / np.linalg.norm(g_in)
print("=== blk37 INPUT divergence (engine blk36_out vs golden blk37_in_v) ===")
print("  l2_rel =", float(l2))
print("  tok44/ch3999: golden", float(g_in[44,3999]), " engine", float(e_out[44,3999]))

gn = np.linalg.norm(g_in, axis=1); en = np.linalg.norm(e_out, axis=1)
print("  tok44 norm: golden", float(gn[44]), " engine", float(en[44]))
print("  tok44 rank by norm: golden", int((gn > gn[44]).sum())+1, " engine", int((en > en[44]).sum())+1)

def cos(a,b): return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
print("  tok44 direction cosine (golden vs engine):", cos(g_in[44], e_out[44]))

per_tok = np.linalg.norm(g_in - e_out, axis=1)
print("  per-token l2 top-6:", sorted([(i, round(float(per_tok[i]),1)) for i in range(Tv)], key=lambda x:-x[1])[:6])
print("  per-token l2 tok44 =", round(float(per_tok[44]),1), " mean =", round(float(per_tok.mean()),1))

# sanity: engine blk36_video_hidden vs blk36_s_after_ff should be identical
e_ff = bf16(f"{ENG}/blk36_s_after_ff.bin").reshape(Tv, V)
print("=== sanity: engine blk36_video_hidden vs blk36_s_after_ff max_abs_diff =", float(np.abs(e_out - e_ff).max()))