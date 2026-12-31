import numpy as np
E = "/home/bert/faf-work/ltx2_gold1_int_eng/"
def bf16(n):
    return (np.fromfile(E + n, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)

Tv, V, VFF = 48, 4096, 16384
w1 = bf16("blk37_s_ff_w1.bin").reshape(Tv, VFF)
gl = bf16("blk37_s_ff_gelu.bin").reshape(Tv, VFF)
mod = bf16("blk37_s_ff_mod.bin").reshape(Tv, V)
w2 = bf16("blk37_s_ff_w2.bin").reshape(Tv, V)

# 1) gelu consistency: gelu(x) = 0.5x(1+tanh(sqrt(2/pi)(x+0.044715 x^3)))
x = w1.astype(np.float64)
g = 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))
err = np.abs(gl.astype(np.float64) - g)
print("=== gelu consistency (engine ff_gelu vs tanh-gelu(ff_w1)) ===")
print("  max_abs_err=%.4f  mean_abs_err=%.6f  (bf16 eps ~ 0.0078 rel)" % (err.max(), err.mean()))

# 2) per-token ff_mod and ff_w2 norms - is tok44 anomalous?
mn = np.linalg.norm(mod, axis=1)
wn = np.linalg.norm(w2, axis=1)
print("=== per-token norms ===")
print("  ff_mod norm: tok44=%.2f  min=%.2f max=%.2f mean=%.2f" % (mn[44], mn.min(), mn.max(), mn.mean()))
print("  ff_w2  norm: tok44=%.2f  min=%.2f max=%.2f mean=%.2f" % (wn[44], wn.min(), wn.max(), wn.mean()))
print("  tok44 ff_mod rank by norm: %d / %d" % (int((mn > mn[44]).sum()) + 1, Tv))
print("  tok44 ff_w2  rank by norm: %d / %d" % (int((wn > wn[44]).sum()) + 1, Tv))

# 3) top tokens by ff_w2 norm
order = np.argsort(-wn)[:6]
print("  top-6 tokens by ff_w2 norm:", [(int(t), round(float(wn[t]), 1)) for t in order])

# 4) is ff_w2[44,3999] explained by ff_gelu[44] . W2[3999,:]? need W2 weights - skip.
#    Instead: correlation of ff_w2[:,3999] with ff_mod[:,3999] across tokens
print("=== ff_w2[:,3999] vs ff_mod[:,3999] across tokens ===")
print("  corr=%.3f" % np.corrcoef(mod[:, 3999], w2[:, 3999])[0, 1])
print("  ff_w2[.,3999]: tok44=%.1f  others_mean=%.1f  others_max=%.1f"
      % (w2[44, 3999], np.delete(w2[:, 3999], 44).mean(), np.abs(np.delete(w2[:, 3999], 44)).max()))