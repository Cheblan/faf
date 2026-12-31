import numpy as np, os, sys

GOLD = "/home/bert/faf-work/ltx2_gold1_int"
ENG  = "/home/bert/faf-work/ltx2_gold1_int_eng"
BLK  = sys.argv[1] if len(sys.argv) > 1 else "01"
if len(BLK) == 1 or (BLK.isdigit() and len(BLK) == 2):
    BLK = BLK.zfill(2)  # zero-pad to match golden dump naming
V, Tv = 4096, 48

def load_bf16(p):
    return (np.fromfile(p, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
def load_f32(p):
    return np.fromfile(p, dtype=np.float32)
def l2_rel(a, b):
    a = a.ravel(); b = b.ravel()
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))
def tok_cos(g, e, tok):
    gv = g[tok]; ev = e[tok]
    return float(np.dot(gv, ev) / (np.linalg.norm(gv) * np.linalg.norm(ev) + 1e-12))
def reshape_tv(x):
    x = x.ravel()
    assert x.size == Tv * V, f"size {x.size} != {Tv*V}"
    return x.reshape(Tv, V)

# (engine stage suffix, golden attnop name). Engine self-attn pipeline:
#   norm1 -> norm1_mod -> qn/kn -> qr/kr -> attn(raw) -> attn_gated(head-gate) -> proj(out-proj)
# golden attn1 module output == post-projection == engine "proj".
pairs = [
    ("norm1",      "norm1"),
    ("proj",       "attn1"),      # post-projection attention output
    ("norm2",      "norm2"),
    ("cross_proj", "attn2"),
    ("a2v_proj",   "audio_to_video_attn"),
    ("ff_norm",    "norm3"),
]
# engine-only intermediate self-attn stages (no golden counterpart) for reference
extra = ["attn", "attn_gated"]

print(f"=== blk{BLK} engine sub-op vs golden attnop (tok44) ===")
for eng_stage, gold_op in pairs:
    ep = os.path.join(ENG, f"blk{BLK}_s_{eng_stage}.bin")
    gp = os.path.join(GOLD, f"blk{BLK}_attnop_{gold_op}.bin")
    if not os.path.exists(ep):
        print(f"{eng_stage:12s} vs {gold_op:20s}  ENGINE MISSING {ep}"); continue
    if not os.path.exists(gp):
        print(f"{eng_stage:12s} vs {gold_op:20s}  GOLDEN MISSING {gp}"); continue
    e = reshape_tv(load_bf16(ep))
    g = reshape_tv(load_f32(gp))
    print(f"{eng_stage:12s} vs {gold_op:20s}  l2_rel={l2_rel(e,g):.4f}  tok44_cos={tok_cos(g,e,44):.4f}  "
          f"gold_norm44={np.linalg.norm(g[44]):8.2f} eng_norm44={np.linalg.norm(e[44]):8.2f}")