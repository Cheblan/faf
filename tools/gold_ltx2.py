#!/usr/bin/env python3
# Golden reference for the LTX-2.5 spike: runs diffusers' LTX2 pipeline on CPU bf16 at a small
# canvas and dumps the stage tensors the engine port must reproduce (mirrors gold_flux2_gen.py).
#
# Flow: encode prompt (Gemma4 TE + LTX2TextConnectors) -> seeded packed noise latents -> the
# distilled denoise loop, with forward hooks on every transformer block dumping block input/output
# tensors -> final latents. The engine replays the dumped tokens + initial latents through its own
# DiT and compares stages (the flux2 pattern).
#
# Usage (bert): python3 tools/gold_ltx2.py --model-dir /home/bert/models/LTX-2.5-Diffusers \
#     --out DIR --height 128 --width 128 --num-frames 17 --steps 8 [--dump-int DIR] [--seed N]

import argparse
import json
import os

import torch

torch.set_num_threads(32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", default="A red fox walking through snow at dusk, cinematic.")
    ap.add_argument("--height", type=int, default=128)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--num-frames", type=int, default=17)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--dump-int", default=None)
    ap.add_argument("--attn-blk", type=int, default=-1,
                    help="if >=0, also dump attention sub-op outputs (norm/attn/residual) for this block index")
    ap.add_argument("--block-dumps", type=int, default=1,
                    help="1 = dump per-block residual/FF stages (parity debugging; huge at high res/frames); 0 = skip, keep scheduler.json + tokens only")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dump = args.dump_int
    if dump:
        os.makedirs(dump, exist_ok=True)

    from diffusers import LTX2Pipeline

    pipe = LTX2Pipeline.from_pretrained(args.model_dir, torch_dtype=torch.bfloat16).to("cpu")

    # --- conditioning: TE hidden states -> connectors -> video/audio tokens (deterministic, no RNG).
    with torch.no_grad():
        pe, pm, _, _ = pipe.encode_prompt(prompt=args.prompt, do_classifier_free_guidance=False,
                                          max_sequence_length=256)
        vt, at, amask = pipe.connectors(pe, pm, padding_side="left")
    vt.float().numpy().tofile(os.path.join(args.out, "video_tokens.bin"))
    at.float().numpy().tofile(os.path.join(args.out, "audio_tokens.bin"))
    meta = {"video_tokens": list(vt.shape), "audio_tokens": list(at.shape), "audio_mask": list(amask.shape),
            "height": args.height, "width": args.width, "num_frames": args.num_frames, "steps": args.steps,
            "seed": args.seed}
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=1)

    # --- per-block stage dumps: block input (video latents, audio latents) + outputs. The blocks
    # may be called with kwargs, so monkey-patch forward instead of register_forward_hook.
    patched = []
    sched = []
    if dump:
        def patch(blk, i):
            orig = blk.forward

            def fwd(*a, **kw):
                vi = a[0] if len(a) > 0 else kw.get("hidden_states")
                ai = a[1] if len(a) > 1 else kw.get("audio_hidden_states")
                if torch.is_tensor(vi):
                    vi.float().numpy().tofile(os.path.join(dump, f"blk{i:02d}_in_v.bin"))
                if torch.is_tensor(ai):
                    ai.float().numpy().tofile(os.path.join(dump, f"blk{i:02d}_in_a.bin"))
                out = orig(*a, **kw)
                names = ["video_hidden", "audio_hidden"]
                if isinstance(out, (tuple, list)):
                    for k, t in enumerate(out):
                        if torch.is_tensor(t):
                            t.float().numpy().tofile(os.path.join(dump, f"blk{i:02d}_{names[k]}.bin"))
                elif torch.is_tensor(out):
                    out.float().numpy().tofile(os.path.join(dump, f"blk{i:02d}_{names[0]}.bin"))
                return out

            blk.forward = fwd
            patched.append((blk, orig))
            # FF hook: dump video FF input (norm3_mod == engine ff_mod) and output (ff_out == engine ff_w2).
            if hasattr(blk, "ff"):
                orig_ff = blk.ff.forward
                def ff_fwd(x, *a, **kw):
                    out = orig_ff(x, *a, **kw)
                    if torch.is_tensor(x):
                        x.float().numpy().tofile(os.path.join(dump, f"blk{i:02d}_ff_in.bin"))
                    if torch.is_tensor(out):
                        out.float().numpy().tofile(os.path.join(dump, f"blk{i:02d}_ff_out.bin"))
                    return out
                blk.ff.forward = ff_fwd
                patched.append((blk.ff, orig_ff))
            # Attention sub-op hook: dump the three video attention outputs + their norm inputs so the
            # engine's per-op stages (attn / cross_proj / a2v_proj and the residuals) can be compared.
            if args.attn_blk == i:
                def mk_attn_hook(name, mod):
                    orig = mod.forward
                    def h(*a, **kw):
                        out = orig(*a, **kw)
                        if torch.is_tensor(out):
                            out.float().numpy().tofile(os.path.join(dump, f"blk{i:02d}_attnop_{name}.bin"))
                        return out
                    mod.forward = h
                    patched.append((mod, orig))
                for nm in ("attn1", "attn2", "audio_to_video_attn",
                           "norm1", "norm2", "audio_to_video_norm", "norm3"):
                    if hasattr(blk, nm):
                        mk_attn_hook(nm, getattr(blk, nm))
                # Residual-stream stages, matching the engine's after_self/after_cross/after_a2v dumps:
                # the INPUT to each video norm is the residual stream after the previous sub-op
                # (norm2 in = after self-attn, audio_to_video_norm in = after cross-attn, norm3 in = after a2v).
                # after_ff == blk{i}_video_hidden (block output), already dumped by the per-block hook.
                for nm, onm in (("norm2", "after_self"), ("audio_to_video_norm", "after_cross"),
                                ("norm3", "after_a2v")):
                    if hasattr(blk, nm):
                        _m = getattr(blk, nm)
                        _o = _m.forward
                        def _mk_in_hook(_onm, _orig):
                            def _h(*a, **kw):
                                _x = a[0] if len(a) > 0 else kw.get("hidden_states")
                                if torch.is_tensor(_x):
                                    _x.float().numpy().tofile(os.path.join(dump, f"blk{i:02d}_{_onm}.bin"))
                                return _orig(*a, **kw)
                            return _h
                        _m.forward = _mk_in_hook(onm, _o)
                        patched.append((_m, _o))
                # q/k/v sub-op hook for cross-attn (attn2): to_q/norm_q/to_k/norm_k/to_v outputs,
                # mirroring the engine's cross_qn/cross_kn/cross_v dumps (pre- and post-QK-norm).
                if hasattr(blk, "attn2"):
                    a2 = blk.attn2
                    for qnm, onm in (("to_q", "cross_q"), ("norm_q", "cross_qn"),
                                     ("to_k", "cross_k"), ("norm_k", "cross_kn"),
                                     ("to_v", "cross_v"), ("to_gate_logits", "cross_gate")):
                        if hasattr(a2, qnm):
                            mk_attn_hook(onm, getattr(a2, qnm))
                # a2v (audio_to_video_attn) sub-ops: the modulated-norm INPUTS (Q/K/V source norms after
                # a2v modulation -- compare vs engine a2v_normv/a2v_norma) + to_q/norm_q/to_k/norm_k/to_v
                # outputs (compare vs engine a2v q/k/v once the engine dumps them). Localizes the a2v
                # divergence (episode A) to modulation vs projection vs kernel.
                if hasattr(blk, "audio_to_video_attn"):
                    a2v = blk.audio_to_video_attn
                    orig_a2v = a2v.forward
                    def a2v_in_hook(*a, **kw):
                        hs = a[0] if len(a) > 0 else kw.get("hidden_states")
                        ehs = kw.get("encoder_hidden_states")
                        if torch.is_tensor(hs):
                            hs.float().numpy().tofile(os.path.join(dump, f"blk{i:02d}_a2v_modv.bin"))
                        if torch.is_tensor(ehs):
                            ehs.float().numpy().tofile(os.path.join(dump, f"blk{i:02d}_a2v_moda.bin"))
                        return orig_a2v(*a, **kw)
                    a2v.forward = a2v_in_hook
                    patched.append((a2v, orig_a2v))
                    for qnm, onm in (("to_q", "a2v_q"), ("norm_q", "a2v_qn"), ("to_k", "a2v_k"),
                                     ("norm_k", "a2v_kn"), ("to_v", "a2v_v")):
                        if hasattr(a2v, qnm):
                            mk_attn_hook(onm, getattr(a2v, qnm))
        if args.block_dumps:
            for i, blk in enumerate(pipe.transformer.transformer_blocks):
                patch(blk, i)

        # record the per-step sampling kwargs the transformer is called with (timestep/sigma/fps/...)
        orig_tf = pipe.transformer.forward
        consumed = {}  # shapes of the tensors the DiT ACTUALLY consumed (first call; static across steps)

        def tf_fwd(*a, **kw):
            # Dump EXACTLY what the transformer consumed (the connector tokens it received), overwriting
            # the encode_prompt-time video/audio_tokens.bin the parity tool replays. pipe()'s internal
            # encode_prompt defaults to max_sequence_length=1024, which need not match the 256 the
            # encode_prompt section above dumps -- so that dump is the WRONG tensor (root cause of the
            # blk00 cross-attn "divergence"). First call only: text tokens + mask are static.
            if not consumed:
                ehs, aehs, emask = (kw.get("encoder_hidden_states"), kw.get("audio_encoder_hidden_states"),
                                    kw.get("encoder_attention_mask"))
                if torch.is_tensor(ehs):
                    assert ehs.shape[0] == 1, f"expected batch 1 encoder_hidden_states, got {tuple(ehs.shape)}"
                    ehs[0].float().contiguous().numpy().tofile(os.path.join(args.out, "video_tokens.bin"))
                    consumed["video_tokens"] = list(ehs[0].shape)
                if torch.is_tensor(aehs):
                    assert aehs.shape[0] == 1, f"expected batch 1 audio_encoder_hidden_states, got {tuple(aehs.shape)}"
                    aehs[0].float().contiguous().numpy().tofile(os.path.join(args.out, "audio_tokens.bin"))
                    consumed["audio_tokens"] = list(aehs[0].shape)
                if torch.is_tensor(emask):
                    # [1,seq] or [seq] -> [seq] fp32; 1=valid, 0=pad (parity tool + engine ltx2_attn_masked).
                    emask.reshape(-1).float().contiguous().numpy().tofile(os.path.join(args.out, "text_mask.bin"))
                    consumed["text_mask"] = int(emask.numel())
            rec = {}
            for k, v in kw.items():
                if torch.is_tensor(v) and v.is_floating_point():
                    rec[k] = v.float().flatten().tolist()
                elif isinstance(v, (int, float, bool, str)):
                    rec[k] = v
            sched.append(rec)
            out = orig_tf(*a, **kw)
            # per-step drift isolation: dump the velocity the transformer emitted this step so the
            # engine's teacher-forced velocity can be compared step-by-step (step{N}_out.bin).
            o = out[0] if isinstance(out, (tuple, list)) else out
            if torch.is_tensor(o) and o.is_floating_point():
                o.float().contiguous().numpy().tofile(os.path.join(dump, f"step{len(sched) - 1:02d}_out.bin"))
            # step 0: preserve ALL per-block dumps (residual stages + attnop q/k/v + video_hidden)
            # before subsequent steps overwrite them. blk{NN}_{suffix}.bin -> blk{NN}_step0_{suffix}.bin
            if len(sched) == 1:
                import glob, shutil
                for f in glob.glob(os.path.join(dump, "blk*_*.bin")):
                    base = os.path.basename(f)
                    if "_step0_" in base:
                        continue
                    head, tail = base.split("_", 1)
                    shutil.copy(f, os.path.join(dump, head + "_step0_" + tail))
            return out

        pipe.transformer.forward = tf_fwd

    # --- the distilled denoise loop, unguided; final latents out.
    with torch.no_grad():
        res = pipe(prompt=args.prompt, height=args.height, width=args.width, num_frames=args.num_frames,
                   num_inference_steps=args.steps, guidance_scale=1.0, stg_scale=0.0, modality_scale=1.0,
                   audio_guidance_scale=1.0, audio_stg_scale=0.0, audio_modality_scale=1.0,
                   generator=torch.Generator().manual_seed(args.seed),
                   output_type="latent", return_dict=False)
    for blk, orig in patched:
        blk.forward = orig
    if dump:
        pipe.transformer.forward = orig_tf
        json.dump(sched, open(os.path.join(dump, "scheduler.json"), "w"), indent=1)
        # meta.json's video/audio_tokens shapes came from the encode_prompt-time dump; if tf_fwd
        # overwrote the bins with the transformer-consumed tensors, refresh the shapes so meta matches
        # the files on disk (the parity tool derives Nt from file size, not meta, but keep meta honest).
        if consumed:
            for k in ("video_tokens", "audio_tokens"):
                if k in consumed:
                    meta[k] = consumed[k]
            json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=1)
    video_lat = res[0]
    video_lat.float().numpy().tofile(os.path.join(args.out, "final_video_latents.bin"))
    if len(res) > 1 and torch.is_tensor(res[1]):
        res[1].float().numpy().tofile(os.path.join(args.out, "final_audio_latents.bin"))
    print("GOLD LTX2 OK", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
