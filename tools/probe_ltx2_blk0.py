#!/usr/bin/env python3
# Block-0 stage oracle for the LTX-2.5 DiT port: replays the golden's step-0 inputs through
# diffusers' block 0 (CPU bf16) and dumps every intermediate the engine's STRIX_LTX2_DBG stage
# dumps mirror (blk00_s_*.bin), so a divergence localises to one op.
#
# Usage (bert): python3 tools/probe_ltx2_blk0.py --model-dir ... --gold DIR --int DIR --out DIR

import argparse
import json
import os

import numpy as np
import torch

torch.set_num_threads(32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--int", dest="int_dir", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--blk", type=int, default=0, help="transformer block index to replay")
    ap.add_argument("--in-dir", default=None,
                    help="if set, read the block input from <in-dir>/blk{N-1}_video_hidden.bin "
                         "(engine trajectory) instead of <int>/blk{N}_in_v.bin (golden)")
    ap.add_argument("--step0", action="store_true",
                    help="replay step 0: sched[0] timestep + the golden's preserved blk{N}_step0_in_* "
                         "input (default replays the last step)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from diffusers.models.transformers.transformer_ltx2 import (LTX2VideoTransformer3DModel,
                                                                apply_split_rotary_emb)

    meta = json.load(open(os.path.join(args.gold, "meta.json")))
    sched = json.load(open(os.path.join(args.int_dir, "scheduler.json")))
    # the golden's plain per-block dumps are overwritten every denoise step -> they hold the LAST
    # step's call; --step0 replays step 0 (sched[0] timestep + the preserved blk{N}_step0_* dumps).
    s0 = sched[0] if args.step0 else sched[-1]

    def scalar(x):
        return x[0] if isinstance(x, list) else x

    t0 = scalar(s0["timestep"])
    audio_t = scalar(s0.get("audio_timestep", t0))
    fps = s0.get("fps", 24.0)

    model = LTX2VideoTransformer3DModel.from_pretrained(
        args.model_dir, subfolder="transformer", torch_dtype=torch.bfloat16
    ).to("cpu")
    model.eval()
    B = args.blk
    pfx = f"blk{B:02d}"
    blk = model.transformer_blocks[B]

    def rdb(path, shape):
        return torch.from_numpy(np.fromfile(path, dtype=np.float32).reshape(shape)).to(torch.bfloat16)

    def rdb_bf16(path, shape):
        # engine stage dumps are bf16 (uint16); golden dumps are fp32
        bits = (np.fromfile(path, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
        return torch.from_numpy(bits.reshape(shape)).to(torch.bfloat16)

    if args.in_dir:
        gin_v = rdb_bf16(os.path.join(args.in_dir, f"blk{B-1:02d}_video_hidden.bin"), (1, -1, 4096))
        gin_a = rdb_bf16(os.path.join(args.in_dir, f"blk{B-1:02d}_audio_hidden.bin"), (1, -1, 2048))
    else:
        ipfx = f"{pfx}_step0_" if args.step0 else f"{pfx}_"
        gin_v = rdb(os.path.join(args.int_dir, f"{ipfx}in_v.bin"), (1, -1, 4096))
        gin_a = rdb(os.path.join(args.int_dir, f"{ipfx}in_a.bin"), (1, -1, 2048))
    vt = rdb(os.path.join(args.gold, "video_tokens.bin"), (1, -1, 4096))
    at = rdb(os.path.join(args.gold, "audio_tokens.bin"), (1, -1, 2048))
    Tv, Ta, Nt = gin_v.shape[1], gin_a.shape[1], vt.shape[1]
    # optional text-validity mask (connector padding)
    tmask = None
    mp = os.path.join(args.gold, "text_mask.bin")
    if os.path.exists(mp):
        tmask = torch.from_numpy(np.fromfile(mp, dtype=np.float32))
        assert tmask.numel() == Nt, (tmask.numel(), Nt)
        print(f"text_mask: {int((tmask != 0).sum())} valid of {Nt}", flush=True)
    F_lat = Tv // 16
    print(f"inputs: Tv={Tv} Ta={Ta} Nt={Nt} t0={t0} fps={fps}", flush=True)

    def dump(name, t):
        t.float().numpy().tofile(os.path.join(args.out, name.replace("blk00", pfx)))

    def sdpa(q, k, v, heads=32, tmask=None):
        # q/k/v [B, T, D] -> attention -> [B, T, D]; tmask [n_kv] 0=pad -> -inf additive mask
        am = None
        if tmask is not None:
            am = torch.where(tmask > 0, torch.zeros_like(tmask), torch.full_like(tmask, float("-inf")))
            am = am.view(1, 1, 1, -1)
        return torch.nn.functional.scaled_dot_product_attention(
            q.unflatten(2, (heads, -1)).transpose(1, 2),
            k.unflatten(2, (heads, -1)).transpose(1, 2),
            v.unflatten(2, (heads, -1)).transpose(1, 2),
            attn_mask=am,
        ).transpose(1, 2).flatten(2)

    with torch.no_grad():
        # ---- model-level prelude (mirrors LTX2VideoTransformer3DModel.forward)
        timestep = torch.tensor([t0], dtype=torch.float32)
        audio_timestep = torch.tensor([audio_t], dtype=torch.float32)
        temb, embedded_timestep = model.time_embed(timestep.flatten(), batch_size=1,
                                                   hidden_dtype=torch.bfloat16)
        temb_audio, _ = model.audio_time_embed(audio_timestep.flatten(), batch_size=1,
                                               hidden_dtype=torch.bfloat16)
        temb = temb.view(1, -1, temb.size(-1))
        temb_audio = temb_audio.view(1, -1, temb_audio.size(-1))
        tf = model.config.cross_attn_timestep_scale_multiplier / model.config.timestep_scale_multiplier
        video_ca_ss, _ = model.av_cross_attn_video_scale_shift(timestep.flatten(), batch_size=1,
                                                               hidden_dtype=torch.bfloat16)
        video_ca_gate, _ = model.av_cross_attn_video_a2v_gate(timestep.flatten() * tf, batch_size=1,
                                                              hidden_dtype=torch.bfloat16)
        audio_ca_ss, _ = model.av_cross_attn_audio_scale_shift(audio_timestep.flatten(), batch_size=1,
                                                               hidden_dtype=torch.bfloat16)
        audio_ca_gate, _ = model.av_cross_attn_audio_v2a_gate(audio_timestep.flatten() * tf, batch_size=1,
                                                              hidden_dtype=torch.bfloat16)
        video_ca_ss = video_ca_ss.view(1, -1, video_ca_ss.shape[-1])
        video_ca_gate = video_ca_gate.view(1, -1, video_ca_gate.shape[-1])
        audio_ca_ss = audio_ca_ss.view(1, -1, audio_ca_ss.shape[-1])
        audio_ca_gate = audio_ca_gate.view(1, -1, audio_ca_gate.shape[-1])
        # prompt adaLN (sigma=timestep, as the pipeline passes it)
        temb_prompt, _ = model.prompt_adaln(timestep.flatten(), batch_size=1, hidden_dtype=torch.bfloat16)
        temb_prompt_audio, _ = model.audio_prompt_adaln(audio_timestep.flatten(), batch_size=1,
                                                        hidden_dtype=torch.bfloat16)
        temb_prompt = temb_prompt.view(1, -1, temb_prompt.size(-1))
        temb_prompt_audio = temb_prompt_audio.view(1, -1, temb_prompt_audio.size(-1))

        video_coords = model.rope.prepare_video_coords(1, F_lat, 4, 4, "cpu", fps=fps)
        audio_coords = model.audio_rope.prepare_audio_coords(1, Ta, "cpu")
        v_rope = model.rope(video_coords)
        a_rope = model.audio_rope(audio_coords)
        cv_rope = model.cross_attn_rope(video_coords[:, 0:1, :])
        ca_rope = model.cross_attn_audio_rope(audio_coords[:, 0:1, :])

        dump("blk00_s_temb.bin", temb)
        dump("blk00_s_temb_p0.bin",
             (blk.scale_shift_table[None, None] + temb[0, 0].reshape(9, -1)).reshape(-1))
        dump("blk00_s_temb_p0_a.bin",
             (blk.audio_scale_shift_table[None, None] + temb_audio[0, 0].reshape(9, -1)).reshape(-1))
        dump("blk00_s_temb_prompt.bin", temb_prompt[0, 0])
        dump("blk00_s_temb_prompt_a.bin", temb_prompt_audio[0, 0])

        h, a = gin_v, gin_a
        tp, tpa = temb_prompt[0, 0], temb_prompt_audio[0, 0]
        vt_mod = vt * (1 + blk.prompt_scale_shift_table[1] + tp[4096:]) + \
            (blk.prompt_scale_shift_table[0] + tp[:4096])
        at_mod = at * (1 + blk.audio_prompt_scale_shift_table[1] + tpa[2048:]) + \
            (blk.audio_prompt_scale_shift_table[0] + tpa[:2048])
        dump("blk00_s_cross_a_at2.bin", at_mod)

        params = (blk.scale_shift_table[None, None] + temb.reshape(1, temb.shape[1], 9, -1)).unbind(2)
        p = [x[0, 0] for x in params]
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp, sh_q, sc_q, gt_q = p
        ap_ = (blk.audio_scale_shift_table[None, None] + temb_audio.reshape(1, temb_audio.shape[1], 9, -1)).unbind(2)
        ap = [x[0, 0] for x in ap_]

        # ---- video self-attn
        nh = blk.norm1(h)
        dump("blk00_s_norm1.bin", nh)
        nh = nh * (1 + scale_msa) + shift_msa
        dump("blk00_s_norm1_mod.bin", nh)
        gl = blk.attn1.to_gate_logits(nh)
        dump("blk00_s_gate_logits.bin", gl)
        q = blk.attn1.norm_q(blk.attn1.to_q(nh))
        k = blk.attn1.norm_k(blk.attn1.to_k(nh))
        v = blk.attn1.to_v(nh)
        dump("blk00_s_qn.bin", q)
        dump("blk00_s_kn.bin", k)
        q = apply_split_rotary_emb(q, v_rope)
        k = apply_split_rotary_emb(k, v_rope)
        dump("blk00_s_qr.bin", q)
        dump("blk00_s_kr.bin", k)
        attn = sdpa(q, k, v)
        dump("blk00_s_attn.bin", attn)
        gated = (attn.unflatten(2, (32, -1)) * (2 * torch.sigmoid(gl)).unsqueeze(-1)).flatten(2)
        dump("blk00_s_attn_gated.bin", gated)
        proj = blk.attn1.to_out[0](blk.attn1.to_out[1](gated))
        dump("blk00_s_proj.bin", proj)
        h = h + proj * gate_msa
        dump("blk00_s_after_self.bin", h)

        # ---- audio self-attn
        nah = blk.audio_norm1(a)
        dump("blk00_s_norm1_a.bin", nah)
        nah = nah * (1 + ap[1]) + ap[0]
        dump("blk00_s_norm1_mod_a.bin", nah)
        aq = blk.audio_attn1.norm_q(blk.audio_attn1.to_q(nah))
        ak = blk.audio_attn1.norm_k(blk.audio_attn1.to_k(nah))
        av = blk.audio_attn1.to_v(nah)
        aq = apply_split_rotary_emb(aq, a_rope)
        ak = apply_split_rotary_emb(ak, a_rope)
        aattn = sdpa(aq, ak, av)
        agl = blk.audio_attn1.to_gate_logits(nah)
        a = a + blk.audio_attn1.to_out[0](
            blk.audio_attn1.to_out[1]((aattn.unflatten(2, (32, -1)) * (2 * torch.sigmoid(agl)).unsqueeze(-1)).flatten(2))) * ap[2]
        dump("blk00_s_after_self_a.bin", a)

        # ---- cross text (video): internal gate inside the processor, then gate_text_q after to_out
        nh2 = blk.norm2(h)
        dump("blk00_s_norm2.bin", nh2)
        nh2 = nh2 * (1 + sc_q) + sh_q
        dump("blk00_s_norm2_mod.bin", nh2)
        cq = blk.attn2.norm_q(blk.attn2.to_q(nh2))
        ck = blk.attn2.norm_k(blk.attn2.to_k(vt_mod))
        cv = blk.attn2.to_v(vt_mod)
        cattn = sdpa(cq, ck, cv, tmask=tmask)
        cgl = blk.attn2.to_gate_logits(nh2)
        cattn = blk.attn2.to_out[0](blk.attn2.to_out[1]((cattn.unflatten(2, (32, -1)) * (2 * torch.sigmoid(cgl)).unsqueeze(-1)).flatten(2)))
        dump("blk00_s_cross_proj.bin", cattn)
        h = h + cattn * gt_q
        dump("blk00_s_after_cross.bin", h)

        # ---- cross text (audio)
        nah2 = blk.audio_norm2(a)
        nah2 = nah2 * (1 + ap[7]) + ap[6]
        dump("blk00_s_norm2_mod_a.bin", nah2)
        caq = blk.audio_attn2.norm_q(blk.audio_attn2.to_q(nah2))
        cak = blk.audio_attn2.norm_k(blk.audio_attn2.to_k(at_mod))
        cav = blk.audio_attn2.to_v(at_mod)
        dump("blk00_s_cross_a_qn.bin", caq)
        dump("blk00_s_cross_a_kn.bin", cak)
        dump("blk00_s_cross_a_v.bin", cav)
        caattn = sdpa(caq, cak, cav, tmask=tmask)
        dump("blk00_s_cross_a_attn.bin", caattn)
        cagl = blk.audio_attn2.to_gate_logits(nah2)
        caattn = blk.audio_attn2.to_out[0](
            blk.audio_attn2.to_out[1]((caattn.unflatten(2, (32, -1)) * (2 * torch.sigmoid(cagl)).unsqueeze(-1)).flatten(2)))
        dump("blk00_s_cross_a_proj.bin", caattn)
        a = a + caattn * ap[8]
        dump("blk00_s_after_cross_a.bin", a)

        # ---- a2v / v2a
        anorm = blk.audio_to_video_norm(h)
        vnorm = blk.video_to_audio_norm(a)
        cp = (blk.video_a2v_cross_attn_scale_shift_table[:4][None, None]
              + video_ca_ss.reshape(1, video_ca_ss.shape[1], 4, -1)).unbind(2)
        cpp = [x[0, 0] for x in cp]
        cg = blk.video_a2v_cross_attn_scale_shift_table[4][None, :] + video_ca_gate[0]
        acp = (blk.audio_a2v_cross_attn_scale_shift_table[:4][None, None]
               + audio_ca_ss.reshape(1, audio_ca_ss.shape[1], 4, -1)).unbind(2)
        acpp = [x[0, 0] for x in acp]
        acg = blk.audio_a2v_cross_attn_scale_shift_table[4][None, :] + audio_ca_gate[0]

        mv = anorm * (1 + cpp[0]) + cpp[1]
        ma = vnorm * (1 + acpp[0]) + acpp[1]
        dump("blk00_s_a2v_normv.bin", mv)
        dump("blk00_s_a2v_norma.bin", ma)
        q2 = blk.audio_to_video_attn.norm_q(blk.audio_to_video_attn.to_q(mv))
        k2 = blk.audio_to_video_attn.norm_k(blk.audio_to_video_attn.to_k(ma))
        v2 = blk.audio_to_video_attn.to_v(ma)
        q2 = apply_split_rotary_emb(q2, cv_rope)
        k2 = apply_split_rotary_emb(k2, ca_rope)
        a2 = sdpa(q2, k2, v2)
        g2 = blk.audio_to_video_attn.to_gate_logits(mv)
        h = h + blk.audio_to_video_attn.to_out[0](
            blk.audio_to_video_attn.to_out[1]((a2.unflatten(2, (32, -1)) * (2 * torch.sigmoid(g2)).unsqueeze(-1)).flatten(2))) * cg
        dump("blk00_s_after_a2v.bin", h)

        mv = anorm * (1 + cpp[2]) + cpp[3]
        ma = vnorm * (1 + acpp[2]) + acpp[3]
        dump("blk00_s_v2a_normv.bin", mv)
        dump("blk00_s_v2a_norma.bin", ma)
        q3 = blk.video_to_audio_attn.norm_q(blk.video_to_audio_attn.to_q(ma))
        k3 = blk.video_to_audio_attn.norm_k(blk.video_to_audio_attn.to_k(mv))
        v3 = blk.video_to_audio_attn.to_v(mv)
        dump("blk00_s_v2a_qn.bin", q3)
        dump("blk00_s_v2a_kn.bin", k3)
        dump("blk00_s_v2a_v.bin", v3)
        q3 = apply_split_rotary_emb(q3, ca_rope)
        k3 = apply_split_rotary_emb(k3, cv_rope)
        dump("blk00_s_v2a_qr.bin", q3)
        dump("blk00_s_v2a_kr.bin", k3)
        a3 = sdpa(q3, k3, v3)
        dump("blk00_s_v2a_attn.bin", a3)
        g3 = blk.video_to_audio_attn.to_gate_logits(ma)
        a3g = blk.video_to_audio_attn.to_out[1]((a3.unflatten(2, (32, -1)) * (2 * torch.sigmoid(g3)).unsqueeze(-1)).flatten(2))
        a3p = blk.video_to_audio_attn.to_out[0](a3g)
        dump("blk00_s_v2a_proj.bin", a3p)
        a = a + a3p * acg
        dump("blk00_s_after_v2a.bin", a)

        # ---- ff
        nh3 = blk.norm3(h) * (1 + scale_mlp) + shift_mlp
        h = h + blk.ff(nh3) * gate_mlp
        dump("blk00_s_after_ff.bin", h)
        nah3 = blk.audio_norm3(a) * (1 + ap[4]) + ap[3]
        a = a + blk.audio_ff(nah3) * ap[5]
        dump("blk00_s_after_ff_a.bin", a)

        # ---- reference: the real block call (must match blk00_s_after_ff*.bin)
        ref = blk(gin_v, audio_hidden_states=gin_a, encoder_hidden_states=vt,
                  audio_encoder_hidden_states=at, temb=temb, temb_audio=temb_audio,
                  temb_ca_scale_shift=video_ca_ss, temb_ca_audio_scale_shift=audio_ca_ss,
                  temb_ca_gate=video_ca_gate, temb_ca_audio_gate=audio_ca_gate,
                  temb_prompt=temb_prompt,
                  temb_prompt_audio=temb_prompt_audio,
                  video_rotary_emb=v_rope, audio_rotary_emb=a_rope,
                  ca_video_rotary_emb=cv_rope, ca_audio_rotary_emb=ca_rope)
        dump("blk00_s_blockref.bin", ref[0])
        dump("blk00_s_blockref_a.bin", ref[1])
    print("PROBE OK", flush=True)


if __name__ == "__main__":
    main()
