#!/usr/bin/env python3
# Dump the REFERENCE Gemma4 TE layer-0 (sliding) intermediates, stage by stage, using the same
# tag names the engine's STRIX_LTX2_TXT_DBG hook writes (l0_<tag>.bin, bf16), so the two can be
# diffed stage-by-stage to localize a parity divergence.
#
# Faithfulness is self-checked: the re-implemented layer-0 output is compared against the model's
# real layer-0 output (via a forward hook); if they match, the intermediates are trustworthy.
#
# Usage (bert): /home/bert/faf-work/ltx25venv/bin/python3 tools/ref_gemma4_layer0_dump.py \
#   --model-dir /home/bert/models/LTX-2.5-Diffusers --ids /home/bert/faf-work/tok_parity_real.bin \
#   --out /home/bert/faf-work/ref_l0

import argparse
import os

import numpy as np
import torch

torch.set_num_threads(32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from transformers import Gemma4UnifiedForConditionalGeneration
    from transformers.models.gemma4_unified.modeling_gemma4_unified import apply_rotary_pos_emb, repeat_kv

    model = Gemma4UnifiedForConditionalGeneration.from_pretrained(
        os.path.join(args.model_dir, "text_encoder"), torch_dtype=torch.bfloat16)
    model.eval()
    txt = model.model.language_model
    layer = txt.layers[0]
    cfg = txt.config
    hd = cfg.per_layer_config["sliding_attention"].head_dim
    print("layer 0 head_dim", hd, "layer_type", cfg.layer_types[0])

    real_ids = np.fromfile(args.ids, dtype=np.int32)
    n = int(real_ids.size)
    ids = torch.tensor(real_ids, dtype=torch.long).unsqueeze(0)

    def dump(tag, t):
        # t: torch tensor -> raw bf16 bits to l0_<tag>.bin (matches the engine's bf16 dumps)
        a = t.detach().to(torch.bfloat16).cpu().contiguous().view(torch.uint16).numpy()
        a.tofile(os.path.join(args.out, "l0_%s.bin" % tag))
        print("dumped l0_%s" % tag, tuple(t.shape), "norm=%.3f" % float(t.float().norm()))

    with torch.no_grad():
        x = txt.embed_tokens(ids)                    # [1, n, H] scaled embedding
        dump("embed", x)
        position_ids = torch.arange(n).unsqueeze(0)
        cos, sin = txt.rotary_emb(x, position_ids, "sliding_attention")

        # ---- capture the REAL layer-0 output via a hook, for the faithfulness check ----
        real_out = {}
        def hook(mod, inp, out):
            real_out["y"] = out[0] if isinstance(out, tuple) else out
        h = layer.register_forward_hook(hook)

        # ---- re-implement layer-0 forward, dumping each stage ----
        residual = x
        hn = layer.input_layernorm(x)
        dump("input_ln", hn)

        sa = layer.self_attn
        hidden_shape = (*hn.shape[:-1], -1, hd)
        q = sa.q_proj(hn).view(hidden_shape)
        dump("q_proj", q)
        k = sa.k_proj(hn).view(hidden_shape)
        dump("k_proj", k)
        v = sa.v_proj(hn).view(hidden_shape)
        dump("v_proj", v)

        q = sa.q_norm(q)
        dump("q_norm", q)
        q = apply_rotary_pos_emb(q, cos, sin, unsqueeze_dim=2)
        dump("q_rope", q)
        q = q.transpose(1, 2)                        # [1, heads, n, hd]

        k = sa.k_norm(k)
        dump("k_norm", k)
        k = apply_rotary_pos_emb(k, cos, sin, unsqueeze_dim=2)
        dump("k_rope", k)
        k = k.transpose(1, 2)

        v = sa.v_norm(v)
        dump("v_norm", v)
        v = v.transpose(1, 2)

        # eager causal attention, scaling 1.0, sliding window 1024 >= n -> pure causal
        n_rep = sa.num_key_value_groups
        kr = repeat_kv(k, n_rep)
        vr = repeat_kv(v, n_rep)
        aw = torch.matmul(q, kr.transpose(2, 3)) * sa.scaling   # [1, heads, n, n]
        causal = torch.full((n, n), float("-inf"), dtype=aw.dtype, device=aw.device).triu(diagonal=1)
        aw = aw + causal
        aw = torch.nn.functional.softmax(aw, dim=-1, dtype=torch.float32).to(q.dtype)
        attn_output = torch.matmul(aw, vr)                      # [1, heads, n, hd]
        attn_output = attn_output.transpose(1, 2).contiguous().reshape(*hn.shape[:-1], -1)
        dump("attn", attn_output)

        attn_output = sa.o_proj(attn_output)
        dump("oproj", attn_output)

        hn = layer.post_attention_layernorm(attn_output)
        dump("post_attn_ln", hn)
        x = residual + hn
        dump("res1", x)

        residual = x
        hn = layer.pre_feedforward_layernorm(x)
        dump("pre_ff_ln", hn)
        g = layer.mlp.gate_proj(hn)
        dump("gate", g)
        u = layer.mlp.up_proj(hn)
        dump("up", u)
        h = layer.mlp.act_fn(g) * u
        dump("h", h)
        dn = layer.mlp.down_proj(h)
        dump("down", dn)
        hn = layer.post_feedforward_layernorm(dn)
        dump("post_ff_ln", hn)
        x = residual + hn
        dump("res2", x)
        x = x * layer.layer_scalar
        dump("out", x)
        h.remove()

        # ---- faithfulness check: re-implemented out vs the real layer-0 output ----
        real_y = real_out["y"]
        d = (x.float() - real_y.float())
        l2 = float(d.norm() / real_y.float().norm())
        cosv = float(torch.nn.functional.cosine_similarity(x.float().flatten(), real_y.float().flatten(), dim=0))
        print("FAITHFULNESS reimpl-vs-real layer0 out: l2_rel=%.6f cos=%.6f" % (l2, cosv))

        # also compare against the dumped reference hidden[1]
        ref1 = np.fromfile("/home/bert/faf-work/ref_te_probe/unpadded_hs1.bin", dtype=np.float32).reshape(1, n, -1)
        d2 = (x.float().cpu().numpy() - ref1)
        print("reimpl-out vs unpadded_hs1: l2_rel=%.6f" % float(np.linalg.norm(d2) / np.linalg.norm(ref1)))


if __name__ == "__main__":
    main()
