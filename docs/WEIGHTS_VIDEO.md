# Video Generation Weights (`.faf`) — Wan2.2-TI2V-5B & LTX-2.5

This document specifies the two `.faf` weight packs served by the **`faf-video`** role server
(`POST /v1/videos`, async job + status polling, MP4 h264+aac / GIF output). Both packs are built
from HuggingFace Diffusers checkpoints by `convert_wan` / `convert_ltx2` (tools build). API usage:
[CLIENTS.md](CLIENTS.md).

Both converters store tensors **as-is** (checkpoint tensor names and shapes, no row fusions): the
video runtimes are new, so they read the checkpoint's own names. Wan checkpoints are FP32 and every
tensor is written BF16 (RTNE — the single documented rounding); the LTX-2.5 checkpoint is already
BF16 end to end, so the pass is a verbatim copy. Dims the shapes can't express (heads, rope, patch,
eps, latents stats) ride in the `.faf` metadata.

---

## 1. Wan2.2-TI2V-5B pack (`wan_{txt,dit,vae}.faf`, ~21.8 GB)

T2V + I2V with CFG. UMT5 text encoder; DiT: 30 blocks, hidden 3072 (24×128), FFN 14336, 48-ch
latents, patch [1,2,2], 3D RoPE, cross-attn to UMT5; causal 3D-conv VAE (temporal ×4 / spatial ×16).

| File | Size | Contents |
| :--- | ---: | :--- |
| `wan_txt.faf` | 11 GB | UMT5-XXL text encoder (`text_encoder/`), names as-is |
| `wan_dit.faf` | 9.4 GB | WanTransformer3DModel (`transformer/`), biases + qk-norm + per-block `scale_shift_table` as-is |
| `wan_vae.faf` | 1.4 GB | AutoencoderKLWan (`vae/`); `latents_mean`/`latents_std` (48 each) in metadata |

## 2. LTX-2.5 pack (`ltx2_*.faf`, ~66 GB full stack)

Joint video+audio DiT: 48 blocks, video 32×128 heads, audio 32×64, 128-ch latents, patch 1×1×1 (the
VAE does all compression, scale 8/32/32), 3D split RoPE, gated attention. Gemma text encoder +
connectors; audio chain = audio VAE + vocoder (BWE generator + mel STFT bases); duration head for
auto clip length. Shard selection is index-driven (the checkpoint ships stale duplicate shards;
only the index-named ones are read).

| File | Size | Contents |
| :--- | ---: | :--- |
| `ltx2_dit.faf` | 36 GB | LTX2VideoTransformer3DModel (`transformer/`) |
| `ltx2_txt.faf` | 23 GB | Gemma4 unified text encoder (`text_encoder/`) |
| `ltx2_conn.faf` | 6.0 GB | Text connectors: per-modality 1D connector transformers + 49-layer Gemma projections |
| `ltx2_vae.faf` | 1.4 GB | Causal 3D-conv video VAE (`vae/`), spatial patchify 4 |
| `ltx2_voc.faf` | 251 MB | Vocoder (`vocoder/`): BWE generator + mel STFT bases |
| `ltx2_avae.faf` | 102 MB | Audio VAE (`audio_vae/`) |
| `ltx2_dur.faf` | 3.7 MB | Duration head (`duration_head/`): auto clip length |

Sidecars (not `.faf`): `ltx2_vae_norm.bin` (128-ch VAE denorm stats) is **required** by the loader;
`ltx2_avae_norm.bin` + `ltx2_avae.faf` + `ltx2_voc.faf` together enable video-with-sound. Dump the
stats with `tools/dump_ltx2_vae_norm.py`.

## 3. Convert commands

```bash
# Wan2.2-TI2V-5B: --src = repo root containing transformer/, vae/, text_encoder/
./build/prod/convert_wan --src /models/Wan2.2-TI2V-5B-Diffusers --out /models/Wan2.2-TI2V-5B-faf
# LTX-2.5: --src = Diffusers checkpoint root (transformer/, text_encoder/, connectors/, vae/,
# audio_vae/, vocoder/, duration_head/)
./build/prod/convert_ltx2 --src /models/LTX-2.5-Diffusers --out /models/LTX-2.5-faf
```

Both accept `--plan` (log the conversion plan, write nothing). Verify output with `inspect_faf`.

## 4. Tokenizers

| Backend | `video-tokenizer` |
| :--- | :--- |
| `wan` | `Wan2.2-TI2V-5B-Diffusers/tokenizer/tokenizer.json` (sentencepiece UMT5) |
| `ltx` | Gemma `tokenizer.json` (from the LTX-2.5 checkpoint) |

## 5. `faf-video` configuration

Start with a per-model profile: `faf-video --config deploy/faf-video.wan2.2-ti2v-5b.conf` or `deploy/faf-video.ltx-2.5.conf` (`deploy/faf-video.conf` is the generic template).

```ini
video-gen = on
video-gen-model = wan
video-gen-dir = /models/Wan2.2-TI2V-5B-faf
video-tokenizer = /models/Wan2.2-TI2V-5B-Diffusers/tokenizer/tokenizer.json
```

LTX-2.5 backend (directory holds the seven `ltx2_*.faf` + norm sidecars):

```ini
video-gen = on
video-gen-model = ltx
video-gen-dir = /models/LTX-2.5-faf
video-tokenizer = /models/LTX-2.5-Diffusers/tokenizer.json
```

`faf-video` loads only the video stack — no chat engine, no LLM/image kernels; chat/image routes
answer 400.

## 6. Memory budget

Sizes above are on-disk pack sizes; the server mmaps them from `video-gen-dir`. Wan: ~21.8 GB of
packs. LTX-2.5 full stack: ~66 GB of packs — the largest single footprint on the box, so leave
headroom for frames/latents scratch (128 GB UMA hosts fit it; audio chain adds the 48 kHz waveform
buffer).

## 7. Parity vs diffusers golden (measured)

| Component | l2_rel | cos |
| :--- | ---: | ---: |
| LTX connectors | 0.0045 | — |
| LTX video VAE | 0.0054 | — |
| LTX audio VAE | 0.0026 | — |
| LTX vocoder | 0.0183 | 0.9998 |

The vocoder gap is the cumulative BF16 accumulation floor across the 6 upsample stages, not a
structural bug (the FP32 golden itself sits 0.025 from truth; engine-vs-truth 0.023). LTX DiT GEMM
runs at 95.8% of the measured matrix-core peak.

## 8. API

`POST /v1/videos` (async job) + `GET /v1/videos/{id}` (poll) + `GET /v1/videos/{id}/content` (result).
Client examples: [CLIENTS.md](CLIENTS.md).
