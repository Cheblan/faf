import numpy as np

GOLD = "/home/bert/faf-work/ltx2_gold1_int"
ENG  = "/home/bert/faf-work/ltx2_gold1_int_eng"
BLK = 25

def bf16(p):
    return (np.fromfile(p, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
def f32(p):
    return np.fromfile(p, dtype=np.float32)

Tv, V, VFF = 48, 4096, 16384
eps = 1e-6

g_in  = f32(f"{GOLD}/blk{BLK}_in_v.bin").reshape(Tv, V)
g_out = f32(f"{GOLD}/blk{BLK}_video_hidden.bin").reshape(Tv, V)
e_out = bf16(f"{ENG}/blk{BLK}_video_hidden.bin").reshape(Tv, V)

def rmsnorm(x):
    return x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + eps)

e_norm1 = bf16(f"{ENG}/blk{BLK}_s_norm1.bin").reshape(Tv, V)
g_norm1 = rmsnorm(g_in)

print(f"=== blk{BLK} input/output divergence ===")
print("  norm1 l2_rel (golden rmsnorm(in) vs engine norm1):",
      float(np.linalg.norm(g_norm1 - e_norm1) / np.linalg.norm(g_norm1)))
print("  blk output l2_rel (engine vs golden):",
      float(np.linalg.norm(g_out - e_out) / np.linalg.norm(g_out)))

# tok44 specifically
def cos(a,b): return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
print("  tok44 norm1 cosine (golden vs engine):", cos(g_norm1[44], e_norm1[44]))
print("  tok44 out  cosine (golden vs engine):", cos(g_out[44], e_out[44]))

stages = ["norm1","norm1_mod","attn","attn_gated","proj","after_self",
          "norm2","norm2_mod","cross_proj","after_cross","a2v_proj","after_a2v",
          "ff_norm","ff_mod","ff_w1","ff_gelu","ff_w2","after_ff"]
print(f"=== engine blk{BLK} per-stage norms (tok44 / max / all_max) ===")
for s in stages:
    try:
        raw = bf16(f"{ENG}/blk{BLK}_s_{s}.bin")
        x = raw.reshape(Tv, VFF) if s in ("ff_w1","ff_gelu") else raw.reshape(Tv, V)
        norms = np.linalg.norm(x, axis=1)
        print(f"  {s:12s} tok44={norms[44]:9.1f}  max={norms.max():9.1f} (tok{int(norms.argmax())})  all_max={np.abs(x).max():9.1f}")
    except Exception as e:
        print(f"  {s:12s} ERR {e}")

# where does tok44 blow up? per-stage tok44 norm ratio vs previous
print(f"=== tok44 norm growth through blk{BLK} ===")
prev = None
for s in stages:
    try:
        raw = bf16(f"{ENG}/blk{BLK}_s_{s}.bin")
        x = raw.reshape(Tv, VFF) if s in ("ff_w1","ff_gelu") else raw.reshape(Tv, V)
        n = np.linalg.norm(x[44])
        ratio = f"  x{n/prev:6.2f}" if prev else ""
        print(f"  {s:12s} tok44_norm={n:9.1f}{ratio}")
        prev = n
    except Exception:
        pass