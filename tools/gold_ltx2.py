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
        for i, blk in enumerate(pipe.transformer.transformer_blocks):
            patch(blk, i)

        # record the per-step sampling kwargs the transformer is called with (timestep/sigma/fps/...)
        orig_tf = pipe.transformer.forward

        def tf_fwd(*a, **kw):
            rec = {}
            for k, v in kw.items():
                if torch.is_tensor(v) and v.is_floating_point():
                    rec[k] = v.float().flatten().tolist()
                elif isinstance(v, (int, float, bool, str)):
                    rec[k] = v
            sched.append(rec)
            return orig_tf(*a, **kw)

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
    video_lat = res[0]
    video_lat.float().numpy().tofile(os.path.join(args.out, "final_video_latents.bin"))
    if len(res) > 1 and torch.is_tensor(res[1]):
        res[1].float().numpy().tofile(os.path.join(args.out, "final_audio_latents.bin"))
    print("GOLD LTX2 OK", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
