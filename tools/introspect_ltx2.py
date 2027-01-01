#!/usr/bin/env python3
# One-off introspection for the LTX-2.5 DiT port: loads ONLY the transformer, runs one forward on a
# tiny canvas, and prints every intermediate shape the engine port must reproduce (modulation tables,
# per-token temb, rope embeddings, attention internals, gate logits).
import sys

import torch

torch.set_num_threads(32)
MD = "/home/bert/models/LTX-2.5-Diffusers"

from diffusers.models.transformers.transformer_ltx2 import (
    LTX2AudioVideoAttnProcessor,
    LTX2AudioVideoRotaryPosEmbed,
    LTX2VideoTransformerBlock,
    LTX2VideoTransformer3DModel,
)

m = LTX2VideoTransformer3DModel.from_pretrained(MD, subfolder="transformer", torch_dtype=torch.bfloat16)
m = m.to("cpu")
print("== tables ==")
for n, p in m.named_parameters():
    if "scale_shift" in n or "keyframes" in n:
        print(" ", n, tuple(p.shape))

seen = set()


def once(tag, fn):
    def wrapped(*a, **k):
        if tag not in seen:
            seen.add(tag)
            print("==", tag, "==")
            fn(a, k)
        return orig(*a, **k)

    return wrapped


# time embeds
for name in ("time_embed", "audio_time_embed", "prompt_adaln", "av_cross_attn_video_scale_shift"):
    mod = getattr(m, name, None)
    if mod is None:
        continue
    orig = mod.forward

    def mk(nm, o):
        def f(*a, **k):
            if nm not in seen:
                seen.add(nm)
                print("==", nm, "in ==", [tuple(x.shape) for x in a if torch.is_tensor(x)],
                      {kk: (tuple(vv.shape) if torch.is_tensor(vv) else vv) for kk, vv in k.items() if torch.is_tensor(vv) or kk in ("batch_size", "hidden_dtype")})
                r = o(*a, **k)
                print("   out:", [tuple(x.shape) if torch.is_tensor(x) else x for x in (r if isinstance(r, tuple) else (r,))])
                return r
            return o(*a, **k)

        return f

    mod.forward = mk(name, orig)

# block 0 modulation + rope + attention internals
blk = m.transformer_blocks[0]
ogm = LTX2VideoTransformerBlock.get_mod_params
orig_gm = ogm.__func__ if hasattr(ogm, "__func__") else ogm


def gm(cls, table, temb, batch):
    if "gm" not in seen:
        seen.add("gm")
        print("== get_mod_params == table", tuple(table.shape), "temb", tuple(temb.shape), "batch", batch)
    r = orig_gm(cls, table, temb, batch)
    return r


LTX2VideoTransformerBlock.get_mod_params = classmethod(gm)

orp = LTX2AudioVideoAttnProcessor.__call__


def pc(self, hidden_states, **k):
    if "attn" not in seen:
        seen.add("attn")
        print("== attn1.call == hidden", tuple(hidden_states.shape))
        for kk in ("encoder_hidden_states", "query_rotary_emb", "key_rotary_emb"):
            v = k.get(kk)
            if v is not None:
                if isinstance(v, tuple):
                    print("   ", kk, [tuple(x.shape) for x in v])
                else:
                    print("   ", kk, tuple(v.shape))
    return orp(self, hidden_states, **k)


LTX2AudioVideoAttnProcessor.__call__ = pc

oro = LTX2AudioVideoRotaryPosEmbed.forward


def rope(self, coords, **k):
    if "rope" not in seen:
        seen.add("rope")
        print("== rope == coords", tuple(coords.shape))
        r = oro(self, coords, **k)
        print("   out:", [tuple(x.shape) for x in r])
        return r
    return oro(self, coords, **k)


LTX2AudioVideoRotaryPosEmbed.forward = rope

B = 1
F, H, W = 3, 4, 4
seq_v = F * H * W
hs = torch.randn(B, seq_v, 128, dtype=torch.bfloat16)
ahs = torch.randn(B, 8, 128, dtype=torch.bfloat16)
AF = 8
vt = torch.randn(B, 256, 4096, dtype=torch.bfloat16)
at = torch.randn(B, 256, 2048, dtype=torch.bfloat16)
ts = torch.full((B, seq_v), 500, dtype=torch.long)
sig = torch.tensor([0.5], dtype=torch.bfloat16)
asig = torch.tensor([0.5], dtype=torch.bfloat16)
with torch.no_grad():
    out = m(hs, ahs, vt, at, timestep=ts, sigma=sig, audio_sigma=asig, num_frames=F, height=H, width=W, audio_num_frames=AF)
print("== out ==", [tuple(x.shape) if torch.is_tensor(x) else type(x).__name__ for x in
                    (out if isinstance(out, tuple) else (out.video, out.audio))])
