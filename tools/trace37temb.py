import numpy as np
E = "/home/bert/faf-work/ltx2_gold1_int_eng/"
def bf16(n):
    return (np.fromfile(E + n, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)

p = bf16("blk37_s_temb_p0.bin").reshape(9, 4096)
names = ["shift_msa", "scale_msa", "gate_msa", "shift_mlp", "scale_mlp", "gate_mlp", "r6", "r7", "r8"]
print("=== blk37 temb params at ch3999 ===")
for r in range(9):
    print("  p[%d] %-10s = %9.4f" % (r, names[r], p[r][3999]))

s = p[4]  # scale_mlp
print("=== scale_mlp (p[4]) distribution ===")
print("  min=%.3f max=%.3f mean=%.3f std=%.3f  #(<-0.5)=%d  #(>0.5)=%d"
      % (s.min(), s.max(), s.mean(), s.std(), (s < -0.5).sum(), (s > 0.5).sum()))

ffn = bf16("blk37_s_ff_norm.bin").reshape(48, 4096)
ffm = bf16("blk37_s_ff_mod.bin").reshape(48, 4096)
print("=== FF mod formula check at (44,3999) ===")
print("  ff_norm=%.3f  scale_mlp=%.4f  shift_mlp=%.4f" % (ffn[44, 3999], p[4][3999], p[3][3999]))
print("  predicted norm*(1+scale)+shift = %.3f" % (ffn[44, 3999] * (1 + p[4][3999]) + p[3][3999]))
print("  actual ff_mod = %.3f" % ffm[44, 3999])

print("=== ff_mod[.,3999] across all 48 tokens ===")
col = ffm[:, 3999]
print("  min=%.3f max=%.3f mean=%.3f std=%.3f" % (col.min(), col.max(), col.mean(), col.std()))

a2a = bf16("blk37_s_after_a2v.bin").reshape(48, 4096)
ffw2 = bf16("blk37_s_ff_w2.bin").reshape(48, 4096)
aff = bf16("blk37_s_after_ff.bin").reshape(48, 4096)
print("=== gate_mlp inference at (44,3999) ===")
print("  after_a2v=%.1f ff_w2=%.1f after_ff=%.1f" % (a2a[44, 3999], ffw2[44, 3999], aff[44, 3999]))
print("  inferred gate = %.3f   temb gate_mlp[3999] = %.4f"
      % ((aff[44, 3999] - a2a[44, 3999]) / ffw2[44, 3999], p[5][3999]))