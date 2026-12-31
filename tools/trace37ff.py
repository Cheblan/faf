import numpy as np
E = "/home/bert/faf-work/ltx2_gold1_int_eng/"
Tv, V, VFF = 48, 4096, 16384

def bf16(n):
    return (np.fromfile(E + n, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)

def row(x, ch=3999):
    t = x[44]
    return ("(44,%d)=%9.1f  tok44_max=%9.1f  tok44_norm=%9.1f  all_max=%9.1f"
            % (ch, x[44, ch], np.abs(t).max(), np.linalg.norm(t), np.abs(x).max()))

# video-shaped FF tensors [48, 4096]
print("=== blk37 FF (video [48,4096]) ===")
for n in ["blk37_s_after_a2v.bin", "blk37_s_ff_norm.bin", "blk37_s_ff_mod.bin", "blk37_s_ff_w2.bin",
          "blk37_s_after_ff.bin"]:
    print("%-24s " % n + row(bf16(n).reshape(Tv, V)))

# ff_w1 / ff_gelu are [48, 16384] - look at tok44 distribution + which hidden units blow up
print("=== blk37 FF hidden [48,16384] (tok44) ===")
for n in ["blk37_s_ff_w1.bin", "blk37_s_ff_gelu.bin"]:
    x = bf16(n).reshape(Tv, VFF)
    t = x[44]
    j = int(np.argmax(np.abs(t)))
    print("%-24s tok44_max=%9.1f (at j=%d, val=%.1f)  tok44_norm=%9.1f  all_max=%9.1f"
          % (n, np.abs(t).max(), j, t[j], np.linalg.norm(t), np.abs(x).max()))

# Compare tok44 ff_mod ch3999 vs a normal token, and the W1 row for ch3999
mod = bf16("blk37_s_ff_mod.bin").reshape(Tv, V)
print("=== ff_mod tok44 top-5 channels ===")
t = mod[44]
for c in np.argsort(-np.abs(t))[:5]:
    print("   ch%-6d = %9.2f" % (c, t[c]))