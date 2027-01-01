# Image Weights (`.faf`) — Qwen-Image-2.1 & FLUX.2-klein-9B

This document specifies the two txt2img weight packs served by the `faf-image` role server on AMD
Strix Halo (`gfx1151`): which files each pack contains, how to convert a HuggingFace checkpoint,
and how the server picks the stack. For the HTTP API see [CLIENTS.md](CLIENTS.md); for the role
config see [`deploy/faf-image.qwen-image-2.1.conf`](../deploy/faf-image.qwen-image-2.1.conf) / [`deploy/faf-image.flux2-klein-9b.conf`](../deploy/faf-image.flux2-klein-9b.conf).

Both packs are **BF16 pass-through** — no quantization in this pass. GPTQ/HT4 compression of the
DiT is Phase 2.

---

## 1. Packs

| Pack | Checkpoint | Files | Total |
| :--- | :--- | :--- | ---: |
| **Qwen-Image-2.1** | `Qwen-Image-2.1` (diffusers layout: `transformer/`, `text_encoder/`, `vae/`) | `qwen_image_txt.faf`, `qwen_image_dit.faf`, `qwen_image_vae.faf` | ~29.6 G |
| **FLUX.2-klein-9B** | `black-forest-labs/FLUX.2-klein-9B` (same diffusers layout) | `flux2_txt.faf`, `flux2_dit.faf`, `flux2_vae.faf` | ~32.2 G |

### File-by-file contents

| Component | File | Size | What it is |
| :--- | :--- | ---: | :--- |
| Text encoder | `qwen_image_txt.faf` | 15 G | Qwen3-VL text side only (36 layers, GQA 32:8, QK-norm). `lm_head` and `model.visual.*` are not written (no logits; vision is Phase 3). Fusions: `k+v → self_attn.kv`, `gate+up → mlp.gate_up`. |
| Denoiser | `qwen_image_dit.faf` | 14 G | MMDiT: 32 single-stream blocks, hidden 4096, SwiGLU FFN 12288, shared modulation. Fusions: `to_q/k/v → attn.qkv`, `gate+up → img_mlp.gate_up`. |
| VAE | `qwen_image_vae.faf` | 645 M | `AutoencoderKLQwenImage21`, all 237 tensors. Checkpoint FP32 → written BF16 (RTNE); `latents_mean`/`std` ride in file metadata. |
| Denoiser | `flux2_dit.faf` | 17 G | `Flux2Transformer2DModel`: 8 double + 24 single (ViT-22B-style parallel) blocks, hidden 4096, RoPE theta 2000 over 4 axes. Fuses `add_q/k/v → attn.add_qkv`; keeps the checkpoint's own fusions (`to_qkv_mlp_proj`, `to_out`, SwiGLU `linear_in`) as-is. |
| Text encoder | `flux2_txt.faf` | 15 G | Qwen3-8B text side (36 layers, GQA 32:8). `lm_head` not written. Fusions: `k+v → self_attn.kv`, `gate+up → mlp.gate_up`. The runtime feeds the DiT layers 9/18/27 concatenated (3 × 4096 = 12288). |
| VAE | `flux2_vae.faf` | 161 M | `AutoencoderKLFlux2`, all 251 tensors (250 BF16 verbatim + 1 I64 BN counter stored as `[1]`). No latents stats in this release's config. |

Everything is bit-exact from the checkpoint except two documented roundings in the Qwen-Image
pack: `txt_in.text_norm` is stored as the effective zero-centered scale (+1, RTNE) and the VAE
FP32→BF16 conversion. The FLUX.2 conversion is bit-exact throughout (checkpoint already BF16).
Dims the shapes can't express (heads, RoPE axes, eps, VAE scaling) ride in `.faf` metadata;
shapes are validated at conversion and re-checked at load.

---

## 2. Converting a checkpoint

Build the converters with the `tools` target:

```bash
cmake --preset prod && cmake --build --preset tools
```

Convert (single-threaded, NVMe-bound: ~33 GB read + ~31 GB write for Qwen-Image, ~18 + ~19 GB for
FLUX.2):

```bash
build/prod/convert_qwen_image \
  --src /models/Qwen-Image-2.1 \
  --out /models/Qwen-Image-2.1-faf \
  --git <repo-id-or-commit>

build/prod/convert_flux2 \
  --src /models/FLUX.2-klein-9B \
  --out /models/FLUX.2-klein-9B-faf \
  --git <repo-id-or-commit>
```

`--src` is the HF checkpoint root (containing `transformer/`, `text_encoder/`, `vae/` and their
`config.json`); the three `.faf` files land in `--out`. Add `--plan` to log the conversion plan
without writing anything.

### Tokenizer files

| Pack | `image-tokenizer` value |
| :--- | :--- |
| Qwen-Image-2.1 | `/models/Qwen-Image-2.1/processor/tokenizer.json` |
| FLUX.2-klein-9B | tokenizer from the `FLUX.2-klein-9B` checkpoint dir (`tokenizer.json`) |

---

## 3. Serving and stack auto-detection

`faf-image` is the dedicated image role: one stack, `POST /v1/images/generations` only — no chat
engine, no LLM tokenizer, no video kernels linked in.

```bash
faf-image --config deploy/faf-image.qwen-image-2.1.conf   # or deploy/faf-image.flux2-klein-9b.conf
```

The stack is auto-detected from `image-gen-dir`: **`flux2_dit.faf` present → FLUX.2-klein-9B,
otherwise the Qwen-Image-2.1 trio.** All three `.faf` files plus `image-tokenizer` must exist or
startup fails. Point `image-gen-dir`/`image-tokenizer` at the matching pair:

```ini
image-gen = on
image-gen-dir = /models/FLUX.2-klein-9B-faf
image-tokenizer = /models/FLUX.2-klein-9B/tokenizer.json
```

Request sizes are bounded by the joint-sequence cap (txt + (h/16)·(w/16) rows ≤ 8192): max side
1440 px (Qwen-Image) / 1376 px (FLUX.2), steps ≤ 256.

---

## 4. Memory

Pack sizes above are on-disk. At runtime the resident set is the text encoder + DiT + VAE
(txt + dit + vae), loaded lazily; generations are serialized (one render at a time). On a 128 GB
UMA host a Qwen-Image stack is ~29.6 G resident, FLUX.2 ~32.2 G, alongside whatever the chat
server holds.

---

## 5. Parity

FLUX.2 text encoder vs HF golden (diffusers 0.43.0 / transformers 5.27.1, 3 prompts incl. a 512-tok
unicode edge): aggregate bf16 parity `l2_rel = 0.0015 / 0.0018 / 0.0034`, `cos ≥ 0.999990`.
