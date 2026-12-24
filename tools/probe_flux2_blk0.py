#!/usr/bin/env python3
"""FLUX.2 double-block 0 localization probe.

Feeds the engine's own x_emb dump (the joint [txt | img] stream after the embedders) through
diffusers' Flux2TransformerBlock 0 - the reference module, source weights, same bf16 - and
replicates its forward step by step, comparing every stage against the engine's STRIX_FLUX2_DBG
b0_* dumps (runtime/flux2_gen.cpp, 1-step parity run). The first stage whose IMG rows diverge
beyond the bf16 floor is the operation the engine gets wrong.

usage: probe_flux2_blk0.py <engine_dbg_dir> [--tdir <transformer dir>]
The engine dir needs: x_emb.bin, mod_img.bin, mod_txt.bin, b0_ln_msa/qkv_pre/qkv_rope/attn/
proj_msa/x_msa/ln_mlp/proj_ff.bin, x_dbl0.bin.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

TXT_LEN = 21
ROWS = 277
H = 4096
HEADS = 32
HD = 128


def rb(p):
    raw = np.fromfile(p, dtype=np.uint16)
    return (raw.astype(np.uint32) << 16).view(np.float32)


def tbf(a):  # fp32 numpy -> torch bf16
    return torch.from_numpy(np.ascontiguousarray(a)).to(torch.bfloat16)


def metrics(name, e, g):
    e = np.asarray(e, np.float64)
    g = np.asarray(g, np.float64)
    if e.shape != g.shape:
        print(f"{name:14s} SHAPE MISMATCH {e.shape} vs {g.shape}")
        return False
    ef, gf = e.ravel(), g.ravel()
    l2 = np.linalg.norm(ef - gf) / max(np.linalg.norm(gf), 1e-30)
    cos = float(ef @ gf / (np.linalg.norm(ef) * np.linalg.norm(gf) + 1e-30))
    verdict = "PASS" if l2 < 1e-2 and cos > 0.999 else "FAIL"
    print(f"{name:14s} n={gf.size:8d} l2_rel={l2:.6f} cos={cos:.9f} max_abs={np.abs(ef-gf).max():.4f} {verdict}")
    return verdict == "PASS"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine_dir")
    ap.add_argument("--tdir", default="/home/bert/models/FLUX.2-klein-9B/transformer")
    args = ap.parse_args()
    D = args.engine_dir

    torch.set_num_threads(32)
    torch.manual_seed(0)
    from diffusers.models.transformers.transformer_flux2 import Flux2PosEmbed, Flux2TransformerBlock

    # ---- the engine's inputs
    x_emb = rb(os.path.join(D, "x_emb.bin")).reshape(ROWS, H)  # [txt | img]
    mod_img = rb(os.path.join(D, "mod_img.bin"))  # [6H] linear(silu(temb)) output
    mod_txt = rb(os.path.join(D, "mod_txt.bin"))
    txt_x = tbf(x_emb[:TXT_LEN])[None]  # (1, 21, 4096)
    img_x = tbf(x_emb[TXT_LEN:])[None]  # (1, 256, 4096)
    mod_img_t = tbf(mod_img)[None]  # (1, 24576)
    mod_txt_t = tbf(mod_txt)[None]

    # ---- block 0 with the source weights
    tdir = args.tdir
    wm = json.load(open(os.path.join(tdir, "diffusion_pytorch_model.safetensors.index.json")))["weight_map"]
    from safetensors import safe_open

    blk = Flux2TransformerBlock(dim=H, num_attention_heads=HEADS, attention_head_dim=HD, mlp_ratio=3.0, eps=1e-6)
    sd = {}
    for k, v in wm.items():
        if k.startswith("transformer_blocks.0."):
            with safe_open(os.path.join(tdir, v), framework="pt") as f:
                sd[k[len("transformer_blocks.0.") :]] = f.get_tensor(k)
    missing = blk.load_state_dict(sd, strict=False)
    print("load_state_dict:", missing)
    blk = blk.to(torch.bfloat16).eval()
    attn_mod = blk.attn

    # ---- the rope tables (Flux2PosEmbed, fp64 freqs per the reference)
    pos_embed = Flux2PosEmbed(theta=2000, axes_dim=[32, 32, 32, 32])
    t0 = torch.arange(1)
    img_ids = torch.cartesian_prod(t0, torch.arange(16), torch.arange(16), torch.arange(1))
    txt_ids = torch.cartesian_prod(t0, t0, t0, torch.arange(TXT_LEN))
    img_rot = pos_embed(img_ids)
    txt_rot = pos_embed(txt_ids)
    rot = (torch.cat([txt_rot[0], img_rot[0]], dim=0), torch.cat([txt_rot[1], img_rot[1]], dim=0))

    def split_rows(a):
        """[rows, 3H] engine qkv-ish -> (txt [P, .], img [l_img, .]) row slices."""
        return a[:TXT_LEN], a[TXT_LEN:]

    ok_all = True

    def cmp(name, eng, gold):
        nonlocal ok_all
        ok_all &= metrics(name, eng, gold)

    with torch.no_grad():
        # ---- stage 1: LN + adaLN (MSA) - the engine's b0_ln_msa is post-modulate
        ln_i = blk.norm1(img_x)
        ln_t = blk.norm1_context(txt_x)
        from diffusers.models.transformers.transformer_flux2 import Flux2Modulation

        (shift_msa, scale_msa, gate_msa), (shift_mlp, scale_mlp, gate_mlp) = Flux2Modulation.split(mod_img_t, 2)
        (c_shift_msa, c_scale_msa, c_gate_msa), (c_shift_mlp, c_scale_mlp, c_gate_mlp) = Flux2Modulation.split(
            mod_txt_t, 2
        )
        n_i = (1 + scale_msa) * ln_i + shift_msa
        n_t = (1 + c_scale_msa) * ln_t + c_shift_msa
        cmp("ln_msa_txt", rb(os.path.join(D, "b0_ln_msa.bin")).reshape(ROWS, H)[:TXT_LEN], n_t[0].float().numpy())
        cmp("ln_msa_img", rb(os.path.join(D, "b0_ln_msa.bin")).reshape(ROWS, H)[TXT_LEN:], n_i[0].float().numpy())

        # ---- stage 2: qkv linears (pre-norm)
        q_i, k_i, v_i = attn_mod.to_q(n_i), attn_mod.to_k(n_i), attn_mod.to_v(n_i)
        q_t, k_t, v_t = attn_mod.add_q_proj(n_t), attn_mod.add_k_proj(n_t), attn_mod.add_v_proj(n_t)
        qkv_gold = np.concatenate(
            [
                np.concatenate([q_t[0].float().numpy(), k_t[0].float().numpy(), v_t[0].float().numpy()], 1),
                np.concatenate([q_i[0].float().numpy(), k_i[0].float().numpy(), v_i[0].float().numpy()], 1),
            ],
            0,
        )
        cmp("qkv_pre", rb(os.path.join(D, "b0_qkv_pre.bin")).reshape(ROWS, 3 * H), qkv_gold)

        # ---- stage 3: QK-norm + rope
        q_i4 = q_i.unflatten(-1, (-1, HD))
        k_i4 = k_i.unflatten(-1, (-1, HD))
        q_t4 = q_t.unflatten(-1, (-1, HD))
        k_t4 = k_t.unflatten(-1, (-1, HD))
        q_i4 = attn_mod.norm_q(q_i4)
        k_i4 = attn_mod.norm_k(k_i4)
        q_t4 = attn_mod.norm_added_q(q_t4)
        k_t4 = attn_mod.norm_added_k(k_t4)
        from diffusers.models.embeddings import apply_rotary_emb

        # per-stream rope slices: the processor hands the block the joint [txt|img] cos/sin, but
        # applying them stream-by-stream with the matching slices is identical.
        rot_t = (txt_rot[0], txt_rot[1])
        rot_i = (img_rot[0], img_rot[1])
        q_i4r = apply_rotary_emb(q_i4, rot_i, sequence_dim=1)
        k_i4r = apply_rotary_emb(k_i4, rot_i, sequence_dim=1)
        q_t4r = apply_rotary_emb(q_t4, rot_t, sequence_dim=1)
        k_t4r = apply_rotary_emb(k_t4, rot_t, sequence_dim=1)
        qkv_rope_gold = np.concatenate(
            [
                np.concatenate(
                    [
                        q_t4r[0].flatten(1).float().numpy(),
                        k_t4r[0].flatten(1).float().numpy(),
                        v_t[0].float().numpy(),
                    ],
                    1,
                ),
                np.concatenate(
                    [
                        q_i4r[0].flatten(1).float().numpy(),
                        k_i4r[0].flatten(1).float().numpy(),
                        v_i[0].float().numpy(),
                    ],
                    1,
                ),
            ],
            0,
        )
        eng_qkv_rope = rb(os.path.join(D, "b0_qkv_rope.bin")).reshape(ROWS, 3 * H)
        cmp("qkv_rope_txt", eng_qkv_rope[:TXT_LEN], qkv_rope_gold[:TXT_LEN])
        cmp("qkv_rope_img", eng_qkv_rope[TXT_LEN:], qkv_rope_gold[TXT_LEN:])
        # v is untouched by norm/rope: if it diverges the bug is upstream of norm+rope
        cmp("qkv_rope_v_t", eng_qkv_rope[:TXT_LEN, 2 * H :], qkv_rope_gold[:TXT_LEN, 2 * H :])
        cmp("qkv_rope_v_i", eng_qkv_rope[TXT_LEN:, 2 * H :], qkv_rope_gold[TXT_LEN:, 2 * H :])
        cmp("qkv_rope_q_i", eng_qkv_rope[TXT_LEN:, :H], qkv_rope_gold[TXT_LEN:, :H])
        cmp("qkv_rope_k_i", eng_qkv_rope[TXT_LEN:, H : 2 * H], qkv_rope_gold[TXT_LEN:, H : 2 * H])
        cmp("qkv_rope_q_t", eng_qkv_rope[:TXT_LEN, :H], qkv_rope_gold[:TXT_LEN, :H])
        cmp("qkv_rope_k_t", eng_qkv_rope[:TXT_LEN, H : 2 * H], qkv_rope_gold[:TXT_LEN, H : 2 * H])

        # ---- stage 4: joint attention (txt first, like the processor's cat([enc, img]))
        qq = torch.cat([q_t4r, q_i4r], dim=1)
        kk = torch.cat([k_t4r, k_i4r], dim=1)
        vv = torch.cat([v_t.unflatten(-1, (-1, HD)), v_i.unflatten(-1, (-1, HD))], dim=1)
        attn_gold = torch.nn.functional.scaled_dot_product_attention(
            qq.transpose(1, 2), kk.transpose(1, 2), vv.transpose(1, 2)
        ).transpose(1, 2)
        attn_gold = attn_gold.flatten(2, 3)[0].float().numpy()  # [277, 4096]
        cmp("attn", rb(os.path.join(D, "b0_attn.bin")).reshape(ROWS, H), attn_gold)

        # ---- attention rounding decomposition: the engine's scalar attn_kernel (n_kv=277 < 1024)
        # keeps scores and P in fp32; the golden's CPU math SDPA rounds scores to bf16 (gemm out)
        # and P to bf16. Which variant is closest to the engine dump?
        eng_attn = rb(os.path.join(D, "b0_attn.bin")).reshape(ROWS, H)

        def attn_variant(round_scores, round_p):
            q4 = qq.transpose(1, 2).float()  # [1, 32, 277, 128]
            k4 = kk.transpose(1, 2).float()
            v4 = vv.transpose(1, 2).float()
            s = (q4 @ k4.transpose(-1, -2)) * (HD**-0.5)
            if round_scores:
                s = s.to(torch.bfloat16).float()
            m = s.max(dim=-1, keepdim=True).values
            p = torch.exp(s - m)
            p = p / p.sum(dim=-1, keepdim=True)
            if round_p:
                p = p.to(torch.bfloat16).float()
            return (p @ v4).transpose(1, 2).flatten(2, 3)[0].numpy()

        for rs in (False, True):
            for rp in (False, True):
                v = attn_variant(rs, rp)
                l2 = np.linalg.norm(eng_attn - v) / np.linalg.norm(v)
                print(f"attn_variant round_scores={rs} round_p={rp}: l2_rel_vs_engine={l2:.6f}")

        # ---- stage 5: to_out / to_add_out
        p_i = attn_mod.to_out[0](attn_gold_i := torch.from_numpy(attn_gold[TXT_LEN:])[None].to(torch.bfloat16))
        p_t = attn_mod.to_add_out(torch.from_numpy(attn_gold[:TXT_LEN])[None].to(torch.bfloat16))
        proj_gold = np.concatenate([p_t[0].float().numpy(), p_i[0].float().numpy()], 0)
        cmp("proj_msa", rb(os.path.join(D, "b0_proj_msa.bin")).reshape(ROWS, H), proj_gold)

        # ---- stage 6: MSA gate residual
        x_msa_gold = np.concatenate(
            [
                (txt_x[0].float() + c_gate_msa[0, 0] * p_t[0].float()).numpy(),
                (img_x[0].float() + gate_msa[0, 0] * p_i[0].float()).numpy(),
            ],
            0,
        )
        cmp("x_msa_txt", rb(os.path.join(D, "b0_x_msa.bin")).reshape(ROWS, H)[:TXT_LEN], x_msa_gold[:TXT_LEN])
        cmp("x_msa_img", rb(os.path.join(D, "b0_x_msa.bin")).reshape(ROWS, H)[TXT_LEN:], x_msa_gold[TXT_LEN:])

        # ---- stage 7: LN + adaLN (MLP)
        x_msa_t = tbf(x_msa_gold[:TXT_LEN])[None]
        x_msa_i = tbf(x_msa_gold[TXT_LEN:])[None]
        n2_i = blk.norm2(x_msa_i) * (1 + scale_mlp) + shift_mlp
        n2_t = blk.norm2_context(x_msa_t) * (1 + c_scale_mlp) + c_shift_mlp
        cmp("ln_mlp_txt", rb(os.path.join(D, "b0_ln_mlp.bin")).reshape(ROWS, H)[:TXT_LEN], n2_t[0].float().numpy())
        cmp("ln_mlp_img", rb(os.path.join(D, "b0_ln_mlp.bin")).reshape(ROWS, H)[TXT_LEN:], n2_i[0].float().numpy())

        # ---- stage 8: FF + gate residual -> x_dbl0
        ff_i = blk.ff(n2_i)
        ff_t = blk.ff_context(n2_t)
        proj_ff_gold = np.concatenate([ff_t[0].float().numpy(), ff_i[0].float().numpy()], 0)
        cmp("proj_ff", rb(os.path.join(D, "b0_proj_ff.bin")).reshape(ROWS, H), proj_ff_gold)
        x_dbl0_gold = np.concatenate(
            [
                (x_msa_gold[:TXT_LEN] + c_gate_mlp[0, 0].float().numpy() * ff_t[0].float().numpy()),
                (x_msa_gold[TXT_LEN:] + gate_mlp[0, 0].float().numpy() * ff_i[0].float().numpy()),
            ],
            0,
        )
        cmp("x_dbl0_txt", rb(os.path.join(D, "x_dbl0.bin")).reshape(ROWS, H)[:TXT_LEN], x_dbl0_gold[:TXT_LEN])
        cmp("x_dbl0_img", rb(os.path.join(D, "x_dbl0.bin")).reshape(ROWS, H)[TXT_LEN:], x_dbl0_gold[TXT_LEN:])

    # ---- and the whole block in one call, as a cross-check of the replication
    with torch.no_grad():
        enc_out, hid_out = blk(
        hidden_states=img_x,
        encoder_hidden_states=txt_x,
        temb_mod_img=mod_img_t,
        temb_mod_txt=mod_txt_t,
        image_rotary_emb=rot,
        )
    blk_gold = torch.cat([enc_out, hid_out], dim=1)[0].float().numpy()
    cmp("x_dbl0_blk", rb(os.path.join(D, "x_dbl0.bin")).reshape(ROWS, H), blk_gold)
    # does the replication reproduce the GOLDEN run? (validates the probe's inputs/rope/mod)
    gold_dir = os.path.join(os.path.dirname(D), "f2gold_int1")
    gold_x = os.path.join(gold_dir, "x_dbl0.bin")
    if os.path.exists(gold_x):
        cmp("blk_vs_gold", blk_gold, rb(gold_x).reshape(ROWS, H))
        cmp("xdbl0_vs_gold", rb(os.path.join(D, "x_dbl0.bin")).reshape(ROWS, H), rb(gold_x).reshape(ROWS, H))

    print("replication:", "PASS" if ok_all else "FAIL (see stages above)")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
