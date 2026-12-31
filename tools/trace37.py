import numpy as np
E = "/home/bert/faf-work/ltx2_gold1_int_eng/"
G = "/home/bert/faf-work/ltx2_gold1_int/"
Tv, V = 48, 4096

def bf16(d, n):
    return (np.fromfile(d + n, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)

def row(x):
    t = x[44]
    return ("(44,3999)=%9.1f  tok44_max=%8.1f  tok44_norm=%8.1f  all_max=%8.1f"
            % (x[44, 3999], np.abs(t).max(), np.linalg.norm(t), np.abs(x).max()))

print("=== ENGINE blk37 (video [48,4096]) ===")
print("%-26s " % "blk36_out (=blk37 in)" + row(bf16(E, "blk36_video_hidden.bin").reshape(Tv, V)))
for n in ["blk37_s_norm1.bin", "blk37_s_norm1_mod.bin", "blk37_s_attn.bin", "blk37_s_attn_gated.bin",
          "blk37_s_proj.bin", "blk37_s_after_self.bin", "blk37_s_norm2.bin", "blk37_s_norm2_mod.bin",
          "blk37_s_cross_proj.bin", "blk37_s_after_cross.bin", "blk37_s_a2v_proj.bin",
          "blk37_s_after_a2v.bin", "blk37_s_after_ff.bin"]:
    print("%-26s " % n + row(bf16(E, n).reshape(Tv, V)))

print("=== GOLDEN blk37 (fp32) ===")
for n in ["blk37_in_v.bin", "blk37_video_hidden.bin"]:
    x = np.fromfile(G + n, dtype=np.float32).reshape(Tv, V)
    print("%-26s " % n + row(x))