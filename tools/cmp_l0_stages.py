#!/usr/bin/env python3
# Stage-by-stage diff of the engine's layer-0 dumps vs the reference's layer-0 dumps.
# Both are raw bf16 (l0_<tag>.bin). Prints l2_rel + cos per stage; the first stage that diverges
# is where the engine's bug lives.
import numpy as np

ENG = "/home/bert/faf-work/l0_dbg"
REF = "/home/bert/faf-work/ref_l0"
STAGES = ["input_ln", "q_proj", "k_proj", "v_proj", "q_norm", "q_rope", "k_norm", "k_rope",
          "v_norm", "attn", "oproj", "post_attn_ln", "res1", "pre_ff_ln", "gate", "up", "h",
          "down", "post_ff_ln", "res2", "out"]


def load_bf16(path):
    bits = np.fromfile(path, dtype=np.uint16)
    return (bits.astype(np.uint32) << 16).view(np.float32)


print("%-16s %10s %10s %10s %10s" % ("stage", "l2_rel", "cos", "|eng|", "|ref|"))
for tag in STAGES:
    e = load_bf16("%s/l0_%s.bin" % (ENG, tag))
    r = load_bf16("%s/l0_%s.bin" % (REF, tag))
    if e.size != r.size:
        print("%-16s SIZE MISMATCH eng=%d ref=%d" % (tag, e.size, r.size))
        continue
    se = np.sum((e - r) ** 2); sg2 = np.sum(r * r); dot = np.sum(e * r); ne = np.sum(e * e)
    l2 = np.sqrt(se / max(sg2, 1e-30)); cos = dot / np.sqrt(max(ne * sg2, 1e-30))
    flag = "" if (l2 < 1e-2 and cos > 0.999) else "   <-- DIVERGES"
    print("%-16s %10.5f %10.5f %10.2f %10.2f%s" % (tag, l2, cos, np.sqrt(ne), np.sqrt(sg2), flag))
