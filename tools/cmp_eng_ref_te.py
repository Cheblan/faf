#!/usr/bin/env python3
# Compare the engine's packed TE output (eng_pe_dump.bin) against the reference unpadded per-layer
# hidden states (ref_te_probe/unpadded_hs{l}.bin), layer by layer. Reveals the divergence pattern:
# per-layer l2_rel/cos, norms, and the norm ratio eng/ref.
import numpy as np

H, L49, N = 3840, 49, 11
eng = np.fromfile("/home/bert/faf-work/eng_pe_dump.bin", dtype=np.float32).reshape(N, H * L49)
print("eng pe", eng.shape)
rows = []
for l in range(L49):
    # engine hidden[l]: eng[t, c*49 + l]
    e = eng[:, l::L49][:, :H].reshape(N, H)  # gather stride-49 -> [N, H]
    r = np.fromfile(f"/home/bert/faf-work/ref_te_probe/unpadded_hs{l}.bin", dtype=np.float32).reshape(N, H)
    se = np.sum((e - r) ** 2); sg2 = np.sum(r * r); dot = np.sum(e * r); ne = np.sum(e * e)
    l2 = np.sqrt(se / max(sg2, 1e-30)); cos = dot / np.sqrt(max(ne * sg2, 1e-30))
    ne_n, nr_n = np.sqrt(ne), np.sqrt(sg2)
    rows.append((l, l2, cos, ne_n, nr_n, ne_n / max(nr_n, 1e-30)))
    print("hs[%2d] l2_rel=%.4f cos=%.4f  |eng|=%.2f |ref|=%.2f  ratio=%.3f" % (l, l2, cos, ne_n, nr_n, ne_n / max(nr_n, 1e-30)))

# Layer-1 deep dive: per-channel stats
l = 1
e = eng[:, l::L49][:, :H].reshape(N, H)
r = np.fromfile(f"/home/bert/faf-work/ref_te_probe/unpadded_hs{l}.bin", dtype=np.float32).reshape(N, H)
d = e - r
print("\n--- hidden[1] deep dive ---")
print("per-token cos:", [round(float(np.dot(e[t], r[t]) / (np.linalg.norm(e[t]) * np.linalg.norm(r[t]))), 4) for t in range(N)])
print("channel-diff: mean=%.4f std=%.4f max=%.4f" % (d.mean(), d.std(), np.abs(d).max()))
print("eng  chan-mean=%.4f std=%.4f" % (e.mean(), e.std()))
print("ref  chan-mean=%.4f std=%.4f" % (r.mean(), r.std()))
# Is the engine a scaled version? best-fit alpha
alpha = np.sum(e * r) / np.sum(r * r)
print("best-fit alpha (eng ~ alpha*ref): %.4f ; residual l2_rel after scaling: %.4f" %
      (alpha, np.linalg.norm(e - alpha * r) / np.linalg.norm(r)))
