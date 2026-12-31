import numpy as np

GOLD = "/home/bert/faf-work/ltx2_gold1_int"
ENG  = "/home/bert/faf-work/ltx2_gold1_int_eng"
BLK = "01"

def bf16(p):
    return (np.fromfile(p, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
def f32(p):
    return np.fromfile(p, dtype=np.float32)

Tv, V = 48, 4096
eps = 1e-6
def cos(a,b): return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
def l2(a,b): return float(np.linalg.norm(a-b)/np.linalg.norm(a))
def rmsnorm(x): return x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+eps)

g_in  = f32(f"{GOLD}/blk{BLK}_in_v.bin").reshape(Tv,V)
gffin = f32(f"{GOLD}/blk{BLK}_ff_in.bin").reshape(Tv,V)
gffot = f32(f"{GOLD}/blk{BLK}_ff_out.bin").reshape(Tv,V)
g_out = f32(f"{GOLD}/blk{BLK}_video_hidden.bin").reshape(Tv,V)

e_norm1 = bf16(f"{ENG}/blk{BLK}_s_norm1.bin").reshape(Tv,V)
e_ffmod = bf16(f"{ENG}/blk{BLK}_s_ff_mod.bin").reshape(Tv,V)
e_ffw2  = bf16(f"{ENG}/blk{BLK}_s_ff_w2.bin").reshape(Tv,V)
e_out   = bf16(f"{ENG}/blk{BLK}_s_after_ff.bin").reshape(Tv,V)

# tok44 rotation at each bracket point
print(f"=== blk{BLK} tok44 rotation by stage (engine vs golden) ===")
print(f"  {'stage':16s} {'tok44 cos':>10s} {'l2_rel':>9s} {'gold_norm':>10s} {'eng_norm':>9s}")
rows = [
    ("input(norm1)", rmsnorm(g_in), e_norm1),
    ("FF_in(ff_mod)", gffin,        e_ffmod),
    ("FF_out(ff_w2)", gffot,        e_ffw2),
    ("output(after_ff)", g_out,     e_out),
]
for name, g, e in rows:
    print(f"  {name:16s} {cos(g[44],e[44]):10.4f} {l2(g,e):9.4f} {np.linalg.norm(g[44]):10.2f} {np.linalg.norm(e[44]):9.2f}")

# Where does tok44 norm GROW engine-side across blk01? (engine internal, no golden needed)
print(f"\n=== blk{BLK} engine tok44 norm through sub-ops ===")
stages = ["norm1","norm1_mod","attn","attn_gated","proj","after_self",
          "norm2","norm2_mod","cross_proj","after_cross","a2v_proj","after_a2v",
          "ff_norm","ff_mod","ff_w1","ff_gelu","ff_w2","after_ff"]
prev=None
for s in stages:
    try:
        raw = bf16(f"{ENG}/blk{BLK}_s_{s}.bin")
        x = raw.reshape(Tv,16384) if s in ("ff_w1","ff_gelu") else raw.reshape(Tv,V)
        n = np.linalg.norm(x[44])
        r = f"  x{n/prev:6.2f}" if prev else ""
        print(f"  {s:12s} tok44_norm={n:9.2f}{r}")
        prev=n
    except Exception as ex:
        pass