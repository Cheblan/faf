#!/usr/bin/env python3
"""FLUX.2-klein DiT golden + comparison for the strix parity_flux2_gen tool.

Modes
-----
dit      Run diffusers' Flux2Transformer2DModel (CPU, bf16) over the engine's own conditioning
         dump (--emb-bin, the [n, 12288] bf16 Flux2Txt output) with torch's seeded initial noise,
         replicating pipeline_flux2_klein.py's step 6-7 exactly (FlowMatchEulerDiscreteScheduler,
         dynamic shifting, timestep/1000 -> *1000 chain). Dumps per-step velocity + latents and the
         final packed latents for the comparison. This isolates the DiT math: both sides see the
         same conditioning bytes and the same starting noise.
e2e      Full Flux2KleinPipeline on CPU (text encoder included) - the end-to-end latent golden.
compare  Engine dumps vs golden dumps: max_abs / max_rel (den = max(|golden|, 1e-2), the house
         convention) / rel50 / rel99 / l2_rel / cos, per step and for the final latents.

Usage
-----
  python3 gold_flux2_gen.py dit --model-dir /home/bert/models/FLUX.2-klein-9B \
      --emb-bin /home/bert/faf-work/f2gen_emb.bin --seed 1234 --out /home/bert/faf-work/f2gen_gold \
      --height 256 --width 256 --steps 4
  python3 gold_flux2_gen.py compare --golden /home/bert/faf-work/f2gen_gold \
      --engine /home/bert/faf-work/f2gen --steps 4
  python3 gold_flux2_gen.py e2e --model-dir ... --prompt "..." --seed 1234 --out ... (slow)
"""

import argparse
import math
import os
import sys

import numpy as np
import torch


# ---------------- bin I/O (house convention: bf16 LE bins, fp32 LE for .f32) ----------------

def read_bf16(path):
    raw = np.fromfile(path, dtype=np.uint16)
    return (raw.astype(np.uint32) << 16).view(np.float32)


def write_bf16(path, arr):
    u32 = arr.astype(np.float32).view(np.uint32)
    # round-to-nearest-even to bf16 (the engine's f32_to_bf16_bits)
    lsb = (u32 >> 16) & 1
    rounded = u32 + 0x7FFF + lsb
    (rounded >> 16).astype(np.uint16).tofile(path)


def write_f32(path, arr):
    arr.astype(np.float32).tofile(path)


# ---------------- the schedule (mirror of pipeline_flux2_klein.py step 6) ----------------

def compute_empirical_mu(image_seq_len, num_steps):
    a1, b1 = 8.73809524e-05, 1.89833333
    a2, b2 = 0.00016927, 0.45666666
    if image_seq_len > 4300:
        return float(a2 * image_seq_len + b2)
    m_200 = a2 * image_seq_len + b2
    m_10 = a1 * image_seq_len + b1
    a = (m_200 - m_10) / 190.0
    b = m_200 - 200.0 * a
    return float(a * num_steps + b)


def build_scheduler(model_dir, image_seq_len, num_steps):
    from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
    sched = FlowMatchEulerDiscreteScheduler.from_pretrained(model_dir, subfolder="scheduler")
    sigmas = np.linspace(1.0, 1 / num_steps, num_steps)
    mu = compute_empirical_mu(image_seq_len, num_steps)
    sched.set_timesteps(sigmas=sigmas, mu=mu)
    return sched, mu


def pack_latents(latents):
    # (B, C, H, W) -> (B, H*W, C), row = h*W + w (the pipeline's _pack_latents)
    b, c, h, w = latents.shape
    return latents.reshape(b, c, h * w).permute(0, 2, 1).contiguous()


def unpack_denorm_unpatchify(packed, bn_mean, bn_std):
    # packed [1, N, 128] -> the pipeline's output_type='latent' tensor [1, 32, 2H, 2W]
    n, ch = packed.shape
    h2, w2 = int(math.isqrt(n)), int(math.isqrt(n))
    assert h2 * w2 == n
    x = packed.reshape(1, h2, w2, ch).transpose(0, 3, 1, 2)  # (1, 128, h2, w2)
    x = x * bn_std + bn_mean
    b, c, h, w = x.shape
    x = x.reshape(b, c // 4, 2, 2, h, w).transpose(0, 1, 4, 2, 5, 3).reshape(b, c // 4, h * 2, w * 2)
    return x


def load_bn_stats(model_dir):
    from safetensors import safe_open
    p = os.path.join(model_dir, "vae", "diffusion_pytorch_model.safetensors")
    with safe_open(p, framework="pt") as f:
        mean = f.get_tensor("bn.running_mean").to(torch.float32)
        var = f.get_tensor("bn.running_var").to(torch.float32)
    return mean, torch.sqrt(var + 1e-4)


def register_int_hooks(model, store):
    """Capture the engine-comparable intermediates (same names/shapes as the engine's
    STRIX_FLUX2_DBG dumps in runtime/flux2_gen.cpp) for tools/cmp_flux2_dbg.py."""

    def mk(name, transform=None):
        def hook(mod, inp, out):
            store[name] = transform(out) if transform else out
        return hook

    model.time_guidance_embed.register_forward_hook(mk("temb"))  # raw temb; engine dumps silu(temb)
    for nm in ("double_stream_modulation_img", "double_stream_modulation_txt", "single_stream_modulation",
               "norm_out"):
        getattr(model, nm).register_forward_hook(mk(nm))
    model.context_embedder.register_forward_hook(mk("ctx_emb"))
    model.x_embedder.register_forward_hook(mk("x_emb_raw"))

    for i, blk in enumerate(model.transformer_blocks):
        # the block returns (encoder_hidden_states, hidden_states) -> joint [txt | img] rows
        blk.register_forward_hook(mk(f"x_dbl{i}", lambda o: torch.cat([o[0], o[1]], dim=1)))
    for i, blk in enumerate(model.single_transformer_blocks):
        blk.register_forward_hook(mk(f"x_sgl{i}"))


# ---------------- dit mode: the transformer-only golden ----------------

def run_dit(args):
    from diffusers.models import Flux2Transformer2DModel

    torch.set_num_threads(32)
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)

    h2 = args.height // 16
    w2 = args.width // 16
    n_tok = h2 * w2
    os.makedirs(args.out, exist_ok=True)

    # The initial noise: torch's randn, packed row-major - dumped so the engine can inject it.
    latents = torch.randn((1, 128, h2, w2), generator=gen, dtype=torch.bfloat16)
    packed0 = pack_latents(latents)
    write_bf16(os.path.join(args.out, "lat0.bin"), packed0[0].float().numpy())
    print(f"initial latents: [{packed0.shape[1]}, {packed0.shape[2]}] packed bf16 (seed {args.seed})")

    # The conditioning: the engine's Flux2Txt dump, bit-for-bit what the engine feeds its DiT.
    emb = read_bf16(args.emb_bin)
    txt_len = emb.shape[0] // 12288
    prompt_embeds = torch.from_numpy(emb.reshape(1, txt_len, 12288).copy()).to(torch.bfloat16)
    print(f"conditioning: {args.emb_bin} -> [1, {txt_len}, 12288] bf16")

    model = Flux2Transformer2DModel.from_pretrained(args.model_dir + "/transformer", torch_dtype=torch.bfloat16)
    model.eval()

    sched, mu = build_scheduler(args.model_dir, n_tok, args.steps)
    print(f"mu={mu!r} sigmas={[float(s) for s in sched.sigmas]}")

    # ids: image (T=0, H=h, W=w, L=0); text (0, 0, 0, l) - the pipeline's cartesian_prod order.
    t0 = torch.arange(1)
    img_ids = torch.cartesian_prod(t0, torch.arange(h2), torch.arange(w2), torch.arange(1)).unsqueeze(0)
    txt_ids = torch.cartesian_prod(t0, t0, t0, torch.arange(txt_len)).unsqueeze(0)

    latents = packed0  # (1, N, 128)
    store = {}
    if args.dump_int:
        register_int_hooks(model, store)
    with torch.no_grad():
        for i, t in enumerate(sched.timesteps):
            timestep = t.expand(latents.shape[0]).to(latents.dtype)
            noise_pred = model(
                hidden_states=latents.to(model.dtype),
                timestep=timestep / 1000,
                guidance=None,
                encoder_hidden_states=prompt_embeds,
                txt_ids=txt_ids,
                img_ids=img_ids,
                return_dict=False,
            )[0]
            write_bf16(os.path.join(args.out, f"np{i}.bin"), noise_pred[0].float().numpy())
            latents = sched.step(noise_pred, t, latents, return_dict=False)[0]
            write_bf16(os.path.join(args.out, f"lat{i + 1}.bin"), latents[0].float().numpy())
            print(f"step {i}: t={float(t):.4f} np_absmax={noise_pred.abs().max().item():.4f} "
                  f"lat_absmax={latents.abs().max().item():.4f}")

    write_bf16(os.path.join(args.out, "lat_final.bin"), latents[0].float().numpy())
    write_f32(os.path.join(args.out, "lat_final.f32"), latents[0].float().numpy())

    # The pipeline's output_type='latent' form: unpack -> denorm -> unpatchify -> (1, 32, 2H, 2W).
    mean, std = load_bn_stats(args.model_dir)
    dn = unpack_denorm_unpatchify(latents[0].float().numpy(), mean.view(1, -1, 1, 1).numpy(),
                                  std.view(1, -1, 1, 1).numpy())
    write_f32(os.path.join(args.out, "lat_final_dn.f32"), dn)
    print(f"dumped lat_final(.bin/.f32) + lat_final_dn.f32 {dn.shape} -> {args.out}")

    if args.dump_int:
        os.makedirs(args.dump_int, exist_ok=True)
        # x_emb: the engine's joint stream right after the embedders = [ctx_emb | x_emb] rows.
        write_bf16(os.path.join(args.dump_int, "x_emb.bin"),
                   torch.cat([store["ctx_emb"], store["x_emb_raw"]], dim=1)[0].float().numpy())
        write_bf16(os.path.join(args.dump_int, "temb.bin"), store["temb"][0].float().numpy())
        write_bf16(os.path.join(args.dump_int, "mod_img.bin"),
                   store["double_stream_modulation_img"][0].float().numpy())
        write_bf16(os.path.join(args.dump_int, "mod_txt.bin"),
                   store["double_stream_modulation_txt"][0].float().numpy())
        write_bf16(os.path.join(args.dump_int, "mod_single.bin"),
                   store["single_stream_modulation"][0].float().numpy())
        write_bf16(os.path.join(args.dump_int, "ln_out.bin"), store["norm_out"][0].float().numpy())
        for i in range(len(model.transformer_blocks)):
            write_bf16(os.path.join(args.dump_int, f"x_dbl{i}.bin"), store[f"x_dbl{i}"][0].float().numpy())
        for i in range(len(model.single_transformer_blocks)):
            write_bf16(os.path.join(args.dump_int, f"x_sgl{i}.bin"), store[f"x_sgl{i}"][0].float().numpy())
        print(f"intermediates dumped -> {args.dump_int} ({len(os.listdir(args.dump_int))} files)")


# ---------------- compare mode ----------------

def metrics(name, eng, gold):
    e = np.asarray(eng, dtype=np.float64).ravel()
    g = np.asarray(gold, dtype=np.float64).ravel()
    assert e.shape == g.shape, f"{name}: shape mismatch {e.shape} vs {g.shape}"
    den = np.maximum(np.abs(g), 1e-2)
    rel = np.abs(e - g) / den
    l2r = np.linalg.norm(e - g) / max(np.linalg.norm(g), 1e-30)
    cos = float(e @ g / (np.linalg.norm(e) * np.linalg.norm(g) + 1e-30))
    print(f"{name:22s} n={g.size:9d} max_abs={np.abs(e - g).max():12.6f} max_rel={rel.max():12.6f} "
          f"rel50/99={np.quantile(rel, 0.5):.6f}/{np.quantile(rel, 0.99):.6f} "
          f"l2_rel={l2r:.6f} cos={cos:.9f}")
    return l2r, cos


def run_compare(args):
    steps = args.steps
    ok = True
    # --engine is the dump PREFIX (the tool writes <prefix>_np<i>.bin / <prefix>_lat_final.f32);
    # --golden is the golden script's output directory.
    for i in range(steps):
        ep, gp = args.engine + f"_np{i}.bin", os.path.join(args.golden, f"np{i}.bin")
        if os.path.exists(ep) and os.path.exists(gp):
            l2, _ = metrics(f"step {i} noise_pred", read_bf16(ep), read_bf16(gp))
            ok &= l2 < 1e-2
        ep, gp = args.engine + f"_lat{i + 1}.bin", os.path.join(args.golden, f"lat{i + 1}.bin")
        if os.path.exists(ep) and os.path.exists(gp):
            l2, _ = metrics(f"step {i} latents", read_bf16(ep), read_bf16(gp))
            ok &= l2 < 1e-2
    ep, gp = args.engine + "_lat_final.f32", os.path.join(args.golden, "lat_final.f32")
    if os.path.exists(ep) and os.path.exists(gp):
        l2, cos = metrics("FINAL packed latents", read_bf16(ep) if ep.endswith(".bin") else
                          np.fromfile(ep, dtype=np.float32), np.fromfile(gp, dtype=np.float32))
        verdict = "PASS" if l2 < 1e-2 and cos > 0.999 else "FAIL"
        print(f"aggregate bf16-parity: l2_rel={l2:.6f} (< 1e-2) cos={cos:.9f} (> 0.999): {verdict}")
        ok &= verdict == "PASS"
    print("compare:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


# ---------------- e2e mode: the full pipeline golden (slow) ----------------

def run_e2e(args):
    from diffusers import Flux2KleinPipeline
    torch.set_num_threads(32)
    os.makedirs(args.out, exist_ok=True)
    pipe = Flux2KleinPipeline.from_pretrained(args.model_dir, torch_dtype=torch.bfloat16)
    pipe.to("cpu")
    gen = torch.Generator().manual_seed(args.seed)
    out = pipe(prompt=args.prompt, height=args.height, width=args.width,
               num_inference_steps=args.steps, guidance_scale=1.0, generator=gen,
               output_type="latent")
    lat = out.images[0].float().numpy()  # (1, 32, 2H, 2W) denormalized unpatchified
    write_f32(os.path.join(args.out, "e2e_latent_dn.f32"), lat)
    print(f"e2e latent dumped {lat.shape} -> {args.out}/e2e_latent_dn.f32")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)
    d = sub.add_parser("dit")
    d.add_argument("--model-dir", required=True)
    d.add_argument("--emb-bin", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--seed", type=int, default=1234)
    d.add_argument("--height", type=int, default=256)
    d.add_argument("--width", type=int, default=256)
    d.add_argument("--steps", type=int, default=4)
    d.add_argument("--dump-int", default="", help="dir for the engine-comparable intermediate dumps")
    c = sub.add_parser("compare")
    c.add_argument("--golden", required=True)
    c.add_argument("--engine", required=True)
    c.add_argument("--steps", type=int, default=4)
    e = sub.add_parser("e2e")
    e.add_argument("--model-dir", required=True)
    e.add_argument("--prompt", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--seed", type=int, default=1234)
    e.add_argument("--height", type=int, default=256)
    e.add_argument("--width", type=int, default=256)
    e.add_argument("--steps", type=int, default=4)
    args = p.parse_args()
    if args.mode == "dit":
        run_dit(args)
    elif args.mode == "compare":
        sys.exit(run_compare(args))
    elif args.mode == "e2e":
        run_e2e(args)


if __name__ == "__main__":
    main()
