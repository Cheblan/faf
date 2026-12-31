#!/usr/bin/env python3
"""Golden + comparison driver for the FLUX.2 VAE parity (CPU-only; runs on bert).

Golden: diffusers AutoencoderKLFlux2.from_pretrained(<vae_dir>, torch_dtype=torch.float32) on CPU.
vae/config.json sets force_upcast=true: diffusers 0.43 does not consume the flag inside encode/decode
(the whole VAE simply runs in the loaded dtype), so loading fp32 IS the force_upcast semantics. The
checkpoint is BF16, so the golden's fp32 weights are the exact upcast of the same BF16 values the
.faf carries verbatim - the two sides see identical numbers, only the arithmetic order differs.

Us: tools/parity_flux2_vae (the CPU mirror of runtime/flux2_vae.cpp over the BF16 flux2_vae.faf;
FP32 math, channels-last [rows, C] raw-f32 .bin I/O - see that file's header).

Checks (fixed seed, reproducible):
  (a) decode      random latents [1,32,64,64] -> pixels;  max |ours - golden| (target < 2e-3)
  (b) encode      random RGB image [1,3,512,512] in [-1,1] -> posterior mode; max |ours - golden|
  (c) round-trip  encode -> decode; max |ours - golden|
  (d) DiT layout  ours encode_dit vs the pipeline's _encode_vae_image path (patchify + bn normalize +
                  pack, using Flux2KleinPipeline's own _patchify_latents/_pack_latents and vae.bn's
                  running stats), and ours decode_dit vs the pipeline's decode tail (denorm +
                  un-patchify + decode). This is the layout the DiT consumes, emitted and verified.

Usage:
  python3 ref_flux2_vae.py --vae-dir /home/bert/models/FLUX.2-klein-9B/vae \
      --faf /home/bert/models/FLUX.2-klein-9B-faf/flux2_vae.faf \
      --tool /home/bert/faf-work/fastasfuck/build/flux2vae/parity_flux2_vae \
      --workdir /tmp/flux2_vae_parity [--seed 0] [--img 512] [--lat 64]
"""

import argparse
import os
import struct
import subprocess
import sys
import time

import torch

torch.set_grad_enabled(False)


def write_bin(path, t):
    """Raw fp32 little-endian; t is channels-last [rows, C] (row = h*W + w)."""
    assert t.dtype == torch.float32 and t.is_contiguous()
    with open(path, "wb") as f:
        f.write(t.numpy().tobytes())


def read_bin(path, rows, cols):
    with open(path, "rb") as f:
        buf = f.read()
    assert len(buf) == rows * cols * 4, f"{path}: {len(buf)} bytes, expected {rows * cols * 4}"
    return torch.tensor(struct.unpack(f"<{rows * cols}f", buf), dtype=torch.float32).reshape(rows, cols)


def run_tool(tool, faf, args, log):
    cmd = [tool, faf] + args
    print("+ " + " ".join(cmd), flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t0
    if r.stdout.strip():
        print(r.stdout.strip(), flush=True)
    if r.returncode != 0:
        print(r.stderr.strip(), file=sys.stderr)
        raise RuntimeError(f"tool failed ({r.returncode}) after {dt:.1f}s: {' '.join(args)}")
    return dt


def max_diff(a, b):
    return (a - b).abs().max().item()


# ---- per-stage comparison (tool dump bins vs diffusers forward hooks) ----

def _stage_hook_map():
    """diffusers module path -> parity_flux2_vae dump stage name."""
    m = {"encoder.conv_in": "e_conv_in",
         "encoder.mid_block.resnets.0": "e_mid_r0",
         "encoder.mid_block.attentions.0": "e_mid_attn",
         "encoder.mid_block.resnets.1": "e_mid_r1",
         "encoder.conv_norm_out": "e_norm_out",
         "encoder.conv_out": "e_conv_out",
         "quant_conv": "e_quant",
         "post_quant_conv": "d_pqc",
         "decoder.conv_in": "d_conv_in",
         "decoder.mid_block.resnets.0": "d_mid_r0",
         "decoder.mid_block.attentions.0": "d_mid_attn",
         "decoder.mid_block.resnets.1": "d_mid_r1",
         "decoder.conv_norm_out": "d_norm_out",
         "decoder.conv_out": "d_conv_out"}
    for i in range(4):
        for j in range(2):
            m[f"encoder.down_blocks.{i}.resnets.{j}"] = f"e_db{i}_r{j}"
        if i < 3:
            m[f"encoder.down_blocks.{i}.downsamplers.0"] = f"e_db{i}_ds"
        for j in range(3):
            m[f"decoder.up_blocks.{i}.resnets.{j}"] = f"d_ub{i}_r{j}"
        if i < 3:
            m[f"decoder.up_blocks.{i}.upsamplers.0"] = f"d_ub{i}_rs"  # module output = post resample-conv
    return m


def _stage_order():
    enc = ["e_conv_in"]
    for i in range(4):
        enc += [f"e_db{i}_r0", f"e_db{i}_r1"] + ([f"e_db{i}_ds"] if i < 3 else [])
    enc += ["e_mid_r0", "e_mid_attn", "e_mid_r1", "e_norm_out", "e_conv_out", "e_quant", "e_mode"]
    dec = ["d_pqc", "d_conv_in", "d_mid_r0", "d_mid_attn", "d_mid_r1"]
    for i in range(4):
        dec += [f"d_ub{i}_r0", f"d_ub{i}_r1", f"d_ub{i}_r2"]
        if i < 3:
            dec += [f"d_ub{i}_rs"]  # d_ub{i}_up (nearest-2x alone) has no diffusers hook counterpart
    dec += ["d_norm_out", "d_conv_out"]
    return enc, dec


def stage_report(args, vae, img, z, p_img, p_z):
    """Run the SAME forward on both sides stage-by-stage and print the first diverging stage.

    Ours: parity_flux2_vae dump <dir> encode|decode (channels-last fp32 bins, one per stage).
    Golden: forward hooks on the diffusers modules named in _stage_hook_map(), re-running
    vae.encode(img) / vae.decode(z) on the same fixed-seed inputs. A stage whose max|diff| exceeds
    --stage-tol localizes the structural bug to that block/op.
    """
    to_cf = lambda x, C, H, W: x.reshape(H, W, C).permute(2, 0, 1).unsqueeze(0)
    enc_dir = os.path.join(args.workdir, "stages_enc")
    dec_dir = os.path.join(args.workdir, "stages_dec")
    d = {}
    run_tool(args.tool, args.faf, ["dump", enc_dir, "encode", p_img, str(args.img), str(args.img)], d)
    run_tool(args.tool, args.faf, ["dump", dec_dir, "decode", p_z, str(args.lat), str(args.lat)], d)

    smap = _stage_hook_map()
    captured, handles = {}, []
    for path, stage in smap.items():
        def mk(s):
            return lambda _m, _i, o: captured.__setitem__(s, o.detach())
        handles.append(vae.get_submodule(path).register_forward_hook(mk(stage)))
    golden_lat2 = vae.encode(img).latent_dist.mode()
    captured["e_mode"] = golden_lat2
    vae.decode(z)
    for h in handles:
        h.remove()

    enc_order, dec_order = _stage_order()
    print(f"\nstage comparison (ours = tool dump bins, golden = diffusers hooks; tol {args.stage_tol:.0e}):")
    print(f"  {'stage':14s} {'shape':22s} {'max|diff|':>10s}  verdict")
    first_bad = None
    for side, order, sdir in (("encode", enc_order, enc_dir), ("decode", dec_order, dec_dir)):
        for stage in order:
            g = captured.get(stage)
            if g is None:
                print(f"  {stage:14s} {'-':22s} {'-':>10s}  NO GOLDEN HOOK")
                continue
            C, H, W = g.shape[1], g.shape[2], g.shape[3]
            p = os.path.join(sdir, stage + ".bin")
            if not os.path.exists(p):
                print(f"  {stage:14s} {str(tuple(g.shape)):22s} {'-':>10s}  MISSING TOOL DUMP")
                first_bad = first_bad or (stage, float("inf"))
                continue
            ours = to_cf(read_bin(p, H * W, C), C, H, W)
            md = max_diff(ours, g)
            bad = md >= args.stage_tol
            if bad and first_bad is None:
                first_bad = (stage, md)
            print(f"  {stage:14s} {str(tuple(g.shape)):22s} {md:10.3e}  {'DIVERGES' if bad else 'ok'}")
    if first_bad is None:
        print(f"  all stages within {args.stage_tol:.0e}")
    else:
        print(f"  FIRST DIVERGING STAGE: {first_bad[0]} (max|diff| = {first_bad[1]:.3e})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae-dir", default="/home/bert/models/FLUX.2-klein-9B/vae")
    ap.add_argument("--faf", default="/home/bert/models/FLUX.2-klein-9B-faf/flux2_vae.faf")
    ap.add_argument("--tool", default="/home/bert/faf-work/fastasfuck/build/flux2vae/parity_flux2_vae")
    ap.add_argument("--workdir", default="/tmp/flux2_vae_parity")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--img", type=int, default=512, help="image side (multiple of 16)")
    ap.add_argument("--lat", type=int, default=64, help="latent side for the decode check")
    ap.add_argument("--tol", type=float, default=2e-3)
    ap.add_argument("--stages", action="store_true",
                    help="also dump the tool's per-stage activations (parity_flux2_vae dump) and compare them "
                         "stage-for-stage against diffusers forward hooks; prints the first stage whose "
                         "max|diff| exceeds --stage-tol (localizes a structural bug to one block/op)")
    ap.add_argument("--stage-tol", type=float, default=1e-2)
    args = ap.parse_args()

    os.makedirs(args.workdir, exist_ok=True)
    S = args.img // 8  # latent side of the image
    assert args.img % 16 == 0 and args.lat % 2 == 0

    # ---- deterministic inputs (fixed seed; identical tensors feed both sides) ----
    torch.manual_seed(args.seed)
    img = torch.rand(1, 3, args.img, args.img) * 2.0 - 1.0          # RGB in [-1, 1]
    z = torch.randn(1, 32, args.lat, args.lat)                       # random latents
    # channels-last fp32 .bin for the tool (row = h*W + w)
    img_cl = img[0].permute(1, 2, 0).reshape(-1, 3)
    z_cl = z[0].permute(1, 2, 0).reshape(-1, 32)
    p_img = os.path.join(args.workdir, "img.bin")
    p_z = os.path.join(args.workdir, "z.bin")
    write_bin(p_img, img_cl.contiguous())
    write_bin(p_z, z_cl.contiguous())

    # ---- golden: diffusers AutoencoderKLFlux2, fp32, CPU (force_upcast semantics) ----
    from diffusers import AutoencoderKLFlux2
    from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline

    t0 = time.time()
    vae = AutoencoderKLFlux2.from_pretrained(args.vae_dir, torch_dtype=torch.float32)
    vae.eval()
    print(f"golden loaded in {time.time() - t0:.1f}s  dtype={vae.dtype}  bn eps={vae.config.batch_norm_eps}")

    t0 = time.time()
    golden_dec = vae.decode(z).sample                                     # (a)
    golden_lat = vae.encode(img).latent_dist.mode()                       # (b)  sample_mode="argmax"
    golden_rt = vae.decode(golden_lat).sample                             # (c)
    print(f"golden decode+encode+roundtrip in {time.time() - t0:.1f}s")

    # (d) the DiT layout, through the pipeline's OWN functions (pipeline_flux2_klein.py):
    #   _encode_vae_image: mode -> _patchify_latents -> (x - mean) / sqrt(var + eps) -> _pack_latents
    #   decode tail:       tokens -> denorm (x * sd + mean) -> _unpatchify_latents -> vae.decode
    bn_mean = vae.bn.running_mean.view(1, -1, 1, 1)
    bn_sd = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps)
    tok4d = Flux2KleinPipeline._patchify_latents(golden_lat)              # [1, 128, S/2, S/2]
    tok_n = (tok4d - bn_mean) / bn_sd
    golden_tok = Flux2KleinPipeline._pack_latents(tok_n)[0]               # [N, 128], row = h2*W2 + w2
    p_tok = os.path.join(args.workdir, "tok.bin")
    write_bin(p_tok, golden_tok.contiguous())
    t0 = time.time()
    # The pipeline's decode tail (pipeline_flux2_klein.py:895-935) denorms the NORMALIZED tokens the DiT
    # emits: latents * bn_std + bn_mean -> _unpatchify_latents -> vae.decode. tok_n is exactly that
    # normalized form ((tok4d - mean) / sd), so tok_n * sd + mean == tok4d and this golden is
    # decode(unpatchify(golden_lat)). Denorming tok4d itself would apply the transform twice - the old
    # line did that and made (d2) FAIL against a correct decode_dit. _unpatchify_latents takes the 4D
    # packed form [B,128,H2,W2] (broadcasting [1,N,128] with the [1,128,1,1] stats yields [1,128,N,128]).
    golden_dit_dec = vae.decode(
        Flux2KleinPipeline._unpatchify_latents(tok_n * bn_sd + bn_mean)
    ).sample
    print(f"golden DiT layout + decode tail in {time.time() - t0:.1f}s")

    # ---- ours: the CPU mirror tool over the BF16 .faf ----
    d = {}
    d["decode"] = run_tool(args.tool, args.faf, ["decode", p_z, str(args.lat), str(args.lat),
                                                 os.path.join(args.workdir, "out_dec.bin")], d)
    d["encode"] = run_tool(args.tool, args.faf, ["encode", p_img, str(args.img), str(args.img),
                                                 os.path.join(args.workdir, "out_enc.bin")], d)
    d["dit_encode"] = run_tool(args.tool, args.faf, ["dit_encode", p_img, str(args.img), str(args.img),
                                                     os.path.join(args.workdir, "out_ditenc.bin")], d)
    d["dit_decode"] = run_tool(args.tool, args.faf, ["dit_decode", p_tok, str(args.img // 16),
                                                     str(args.img // 16),
                                                     os.path.join(args.workdir, "out_ditdec.bin")], d)
    d["roundtrip"] = run_tool(args.tool, args.faf, ["roundtrip", p_img, str(args.img), str(args.img),
                                                    os.path.join(args.workdir, "out_rt_z.bin"),
                                                    os.path.join(args.workdir, "out_rt.bin")], d)

    # ---- compare ----
    to_cf = lambda x, C, H, W: x.reshape(H, W, C).permute(2, 0, 1).unsqueeze(0)  # [rows,C] -> [1,C,H,W]
    ours_dec = to_cf(read_bin(os.path.join(args.workdir, "out_dec.bin"), 8 * args.lat * 8 * args.lat, 3),
                     3, 8 * args.lat, 8 * args.lat)
    ours_enc = to_cf(read_bin(os.path.join(args.workdir, "out_enc.bin"), S * S, 32), 32, S, S)
    ours_rt = to_cf(read_bin(os.path.join(args.workdir, "out_rt.bin"), args.img * args.img, 3),
                    3, args.img, args.img)
    ours_tok = read_bin(os.path.join(args.workdir, "out_ditenc.bin"), (args.img // 16) * (args.img // 16), 128)
    ours_dit_dec = to_cf(read_bin(os.path.join(args.workdir, "out_ditdec.bin"), args.img * args.img, 3),
                         3, args.img, args.img)
    ours_rt_z = to_cf(read_bin(os.path.join(args.workdir, "out_rt_z.bin"), S * S, 32), 32, S, S)

    print("shapes: golden_dec", tuple(golden_dec.shape), "golden_dit_dec", tuple(golden_dit_dec.shape),
          "ours_dit_dec", tuple(ours_dit_dec.shape))
    checks = [
        ("(a) decode  latents->pixels", max_diff(ours_dec, golden_dec), args.tol),
        ("(b) encode  image->latents", max_diff(ours_enc, golden_lat), args.tol),
        ("(c) round-trip image->pixels", max_diff(ours_rt, golden_rt), args.tol),
        ("(d1) DiT tokens (patchify+bn+pack)", max_diff(ours_tok, golden_tok), args.tol),
        ("(d2) DiT decode tail (denorm+unpatch)", max_diff(ours_dit_dec, golden_dit_dec), args.tol),
        ("(b') roundtrip z == encode z", max_diff(ours_rt_z, ours_enc), args.tol),
    ]
    print()
    ok = True
    for name, md, tol in checks:
        verdict = "PASS" if md < tol else "FAIL"
        ok = ok and md < tol
        print(f"  {verdict}  {name:42s} max|diff| = {md:.3e}  (tol {tol:.0e})")
    print(f"\nparity: {'PASS' if ok else 'FAIL'}  (golden fp32 diffusers 0.43.0 vs BF16 .faf CPU mirror)")
    if args.stages:
        stage_report(args, vae, img, z, p_img, p_z)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
