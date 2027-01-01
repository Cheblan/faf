#!/usr/bin/env python3
# Scoped LTX-2.5 spike download: distilled transformer + conv VAE + Gemma4 TE + tokenizer +
# scheduler + connectors (T2V path), plus audio_vae + vocoder + duration_head (sound + auto length).
# Skips transformer_full (SFT), latent_upsampler (two-stage), prompt_enhancer (not shipped).
# Resume-safe: huggingface_hub skips already-complete files. Run: setsid python3 dl_ltx25.py ...
import sys
from huggingface_hub import snapshot_download

ALLOW = [
    "model_index.json",
    "transformer/*",
    "vae/*",
    "text_encoder/*",
    "tokenizer/*",
    "scheduler/*",
    "connectors/*",
    "audio_vae/*",
    "vocoder/*",
    "duration_head/*",
]

if __name__ == "__main__":
    path = snapshot_download(
        repo_id="Lightricks/LTX-2.5-Diffusers",
        allow_patterns=ALLOW,
        local_dir="/home/bert/models/LTX-2.5-Diffusers",
        max_workers=8,
    )
    print("DOWNLOAD COMPLETE", path, flush=True)
