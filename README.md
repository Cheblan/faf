<p align="center">
  <a href="#performance-summary"><img src="docs/faf-hero.svg" alt="faf — LLM inference engine for AMD Strix Halo (gfx1151)" width="100%"></a>
</p>

**faf** runs Qwen or Mistral on **AMD Strix Halo** (`gfx1151`). The C++ and HIP engine shares one model across concurrent coding sessions on a single unified-memory APU (**Qwen4-35B-A3B** and the community **Mistral 5 Nano HT3** pack fit on 64 GB machines; 128 GB hosts run all shipped packs including 125B Qwen 3.8). Separate role servers generate media on the same engine: **`faf-image`** (Qwen-Image-2.1, FLUX.2-klein-9B txt2img) and **`faf-video`** (Wan2.2-TI2V-5B, LTX-2.5 txt2vid / image-to-video with audio).

<table>
  <tr>
    <th align="left" width="400">Install</th>
    <th align="left" width="400">Run</th>
    <th align="left" width="400">Explore</th>
  </tr>
  <tr>
    <td valign="top">
      <a href="docs/INSTALL.md">Guide</a><br>
      <a href="https://github.com/Cheblan/faf/releases/latest">Releases</a><br>
      <a href="docs/INSTALL.md#build-from-source">Source</a>
    </td>
    <td valign="top">
      <a href="#supported-models">Models</a><br>
      <a href="webui/README.md">Web UI</a><br>
      <a href="docs/CLIENTS.md">Clients</a>
    </td>
    <td valign="top">
      <a href="docs/README.md">Docs</a><br>
      <a href="docs/CONFIGURATION.md">Config</a><br>
      <a href="#performance-summary">Results</a>
    </td>
  </tr>
</table>

## Quick start

### 1. Install the packages

[Check your host](docs/INSTALL.md#host-requirements) for Linux x86-64, systemd and ROCm. Reserve at least 45 GiB on NVMe for weights, plus space for the prompt cache.

```bash
(set -o pipefail && curl -fsSL https://raw.githubusercontent.com/Cheblan/faf/main/install.sh | bash)
```

Choose a model directory and whether to install the **[Web UI](webui/README.md)**. For a first run, select **1** to download Qwen4-35B-A3B. The installer checks disk space and verifies release packages before invoking apt, dnf or pacman.

Press Enter at the model prompt to skip the download. [Add a model and select its profile](docs/INSTALL.md#add-a-model-later) before sending a request.

### 2. Start the services

The packaged services listen on all IPv4 interfaces by default. The Web UI has no password. [Limit access to trusted devices](docs/INSTALL.md#remote-access) before starting it.

```bash
sudo systemctl start faf-server
```

If you installed the Web UI, run `sudo systemctl start faf-webui`. Open the [local panel](http://localhost:5380/) on the same machine or `http://<server-ip>:5380/` from your LAN. Without the Web UI (or over SSH), run `faf` for the interactive terminal UI, or pass subcommands like `faf status`, `faf profiles list`, and `faf models remote` ([CLI & TUI docs](docs/INSTALL.md#cli--tui-faf)). For remote requests, replace `127.0.0.1` below with the server address or [use SSH](docs/INSTALL.md#remote-access).

### 3. Send a request

Wait for `/health` to report `"status": "ok"` and the expected model. If the port stays closed, run `sudo journalctl -u faf-server -n 80` to check for [startup errors](docs/INSTALL.md#troubleshooting).

```bash
curl -sS --fail-with-body http://127.0.0.1:5300/health
```

Send a short prompt.

```bash
curl -fsS http://127.0.0.1:5300/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"max_tokens":128,"messages":[{"role":"user","content":"How do I print the current Git branch?"}]}'
```

Read the answer in `choices[0].message.content`, then [connect your client](docs/CLIENTS.md).

[Unattended install](docs/INSTALL.md#installer-options) · [Podman or Docker](docs/INSTALL.md#containers) · [Troubleshooting](docs/INSTALL.md#troubleshooting)

## Supported models

With **3.0.0**, get [Hugging Face weights](https://huggingface.co/collections/Cheblan/faf-quantizations) through the installer or [download manually](docs/INSTALL.md#manual-downloads). In newer Web UI builds, use **Models → Download weights** and start the matching profile.

| Model | Disk | Context per slot |
|---|---:|---:|
| [ThinkingCap Qwen4-35B-A3B](docs/WEIGHTS_QWEN4_35B_A3B.md) *(recommended)* · [profile](deploy/faf-server.thinkingcap-qwen4-35b-a3b.conf) | 44.5 GiB (Speedy) · 56.3 GiB (Near-Native) | 1M |
| [Mistral 5 Nano](docs/WEIGHTS_MISTRAL5_NANO.md) · [profile](deploy/faf-server.mistral5-nano.conf) | 53.5 GiB (Speedy HT4) · 40.9 GiB ([HT3](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-HT3-FAF) by `@abliter8-ai`, 64 GB) | 1M |
| [ThinkingCap Qwen 3.8 Flash Next](docs/WEIGHTS_QWEN3.8_FLASH_NEXT.md) *(recommended)* · [profile](deploy/faf-server.thinkingcap-qwen3.8-flash-next.conf) | 114.7 GiB | 512K |
| [Qwen-Image-2.1](docs/WEIGHTS_IMAGE.md) · [FLUX.2-klein-9B](docs/WEIGHTS_IMAGE.md) (`faf-image`) · [profile](deploy/faf-image.qwen-image-2.1.conf) · [profile](deploy/faf-image.flux2-klein-9b.conf) | 29.6 GiB · 32.2 GiB | txt2img |
| [Wan2.2-TI2V-5B](docs/WEIGHTS_VIDEO.md) · [LTX-2.5](docs/WEIGHTS_VIDEO.md) (`faf-video`) · [profile](deploy/faf-video.wan2.2-ti2v-5b.conf) · [profile](deploy/faf-video.ltx-2.5.conf) | 21.8 GiB · 66 GiB | txt2vid + I2V |

On `main` (`.faf` v6 / `v3.1`), all three model families — ThinkingCap Qwen4-35B-A3B (`thinkingcap-qwen4-35b-a3b`), ThinkingCap Qwen 3.8 Flash Next (`thinkingcap-qwen3.8-flash-next`), and Mistral 5 Nano Speedy HT4 (`weights_speedy_ht4.faf`) — ship `v3.1` 1M-token calibrated packs; Qwen4 defaults to Speedy (`24.24 GiB` of weights, fits comfortably on 64 GB hosts) with Near-Native (`36.05 GiB`, Q8) as an option. Original non-ThinkingCap weights remain available in the Hugging Face collection and direct repo downloads. For 64 GB machines running Mistral 5 Nano, [`abliter8-ai/NemoChonk-Nano-95B-A7B-HT3-FAF`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-HT3-FAF) provides `3.00 bpw` HT3 expert packs (`37.74 GiB` weights — pick either `weights_64gb_ht3.faf` or `weights_64gb_ht3_breadchonk_v4_ht4.faf`; HT3 support is on `main` via #57). The totals above include companion files. The installer follows your profile. For a [manual download](docs/INSTALL.md#manual-downloads), match its weights filename.

Sizes include the tokenizer, vision files and any n-gram table, rounded up to 0.1 GiB. **Speedy** packs use smaller quantized experts for lower RAM use and higher decode speed than **Near-Native** (Q8). **HT3/HT4** are 3-bit / 4-bit Hadamard trellis expert quantizations. **YaRN** extends a model's native context window by scaling RoPE positions (Qwen 3.8 extends its native 262,144 tokens with 2× YaRN). The four slots in each profile share a [fixed KV pool](docs/README.md#memory-budget), so they cannot all reach their individual limit at once.

## Performance summary

Decode throughput splits single-slot greedy (`C1`) and 16-slot aggregate concurrent load (`C16`). Prefill shows warm-RAM throughput across `16k`, `32k` and `128k` context with cold `4k` noted below.

<p align="center">
  <a href="docs/BENCHMARKS.md"><img src="docs/faf-decode.svg" alt="Decode throughput (C1 solo T=0.0 EN mean vs C16 aggregate T=0.6) in faf 3.0.0" width="100%"></a><br>
  <a href="docs/BENCHMARKS.md"><img src="docs/faf-prefill.svg" alt="Warm RAM prefill throughput at 16k, 32k, and 128k context on BF16 and Q8 KV (plus cold 4k) in faf 3.0.0" width="100%"></a>
</p>

Measured on a Ryzen AI Max+ 395 with 128 GB LPDDR5X-8533 on Arch Linux, faf **3.0.0** (`de89ba5`, `exact` GDN + `bf16x2` attention, zero precision shortcuts). `C1` = solo greedy `T = 0.0` EN mean (`P1–P6`); `C16` = aggregate wall throughput across 16 concurrent slots at `T = 0.6` (`Split-RaBitQ z = 8.5`); prefill = warm RAM on default **BF16 KV** (`chunk = 8192` Qwen / `16384` Mistral 5, `prompt-cache = off`, Qwen4 Speedy n-grams in RAM, Qwen 3.8 n-grams on SSD, Mistral Speedy HT4). With optional **`kv-cache = q8`**, `16k / 32k / 128k` prefill reaches **`3,891.7 / 3,818.9 / 3,613.4`** on Qwen4 Speedy RAM, **`2,906.6 / 2,858.1 / 2,649.0`** on Mistral 5 Speedy HT4, and **`2,025.0 / 2,020.3 / 1,980.5`** on Qwen 3.8 FN. Lower-TDP chassis (e.g., 65–95 W mini-PCs) will see lower sustained prefill and multi-slot throughput due to power limits; single-slot decode is mostly memory-bandwidth bound.

[P1–P6 solo results and concurrency statistics](docs/BENCHMARKS.md) · [Raw runs](docs/benchmarks/3.0.0/) · [Run benchmarks](tools/faf_bench.py)

> **Verify-head accuracy audit (`3.0.0`):** Subspace-Deflated Split-RaBitQ (`z = 8.5`) was audited across 6.512T `(row, token)` stage evaluations with zero misses, zero NaN/bit-flips, and `0-ULP` Stage-3 parity vs. dense Full Q8. Under wide `top_p=0.95, top_k=20` Qwen sampling at `T = 0.6`, ~27% of flat rows fall back to exact Full Q8 (`~0.4%` on Mistral 5 `min_p=0.005`), accounting for the Qwen `C16` delta vs. `2.3.0`. [Architecture](docs/SPLIT_RABITQ.md) · [Audit data](docs/benchmarks/rabitq-tail-audit-20261230/README.md) · [Configuration](docs/CONFIGURATION.md#5-screened-vocabulary-heads).

## Connect an agent

Point OpenAI-compatible clients at `http://127.0.0.1:5300/v1`. Get the active model ID and context length with `curl -fsS http://127.0.0.1:5300/v1/models`.

- **[OpenAI Responses](docs/CLIENTS.md#responses)** · `/v1/responses` over HTTP, SSE or WebSocket. Continue a session with `previous_response_id`.
- **[Chat and Completions](docs/CLIENTS.md#chat-and-completions)** · `/v1/chat/completions` and `/v1/completions`. Chat accepts [images](docs/CLIENTS.md#vision-input) and tool calls.
- **Anthropic Messages** · `/v1/messages` and `/v1/messages/count_tokens`. See [Claude Code](docs/CLIENTS.md#claude-code) and [opencode](docs/CLIENTS.md#opencode) setup.
- **[Image generation](docs/CLIENTS.md#image-generation)** · `faf-image` serves `POST /v1/images/generations` (PNG, OpenAI shape).
- **[Video generation](docs/CLIENTS.md#video-generation)** · `faf-video` serves `POST /v1/videos` (async job; MP4 / GIF / WAV, image-to-video).

## How faf shares the GPU

- **Prefill and decode.** When one agent submits a large repository, the scheduler splits its prompt into smaller chunks so other agents can keep generating. The [shipped profiles](deploy/) switch from `8,192` tokens per chunk (Qwen) or `16,384` (Mistral 5 Nano) down to `512` under contention.
- **Conversation state.** Paged KV reuse and RAM or NVMe snapshots let agents return to earlier turns without reprocessing the full prompt on a cache hit.
- **Speculative decoding.** Multi-token prediction proposes continuations. Suffix drafting can reuse matching code or tool arguments from context. The verifier checks each proposal. [Configuration](docs/CONFIGURATION.md) covers the two-stage vocabulary heads, sampling options, and runtime PEFT LoRA adapters (manageable via the [Web UI LoRA browser](webui/README.md#lora-browser)).

[Documentation](docs/README.md) · [Deployment and permissions](docs/DEPLOYMENT.md) · [Contributing](CONTRIBUTING.md) · [Third-party software](THIRD_PARTY.md)

## License

faf is licensed under [AGPL-3.0](LICENSE). Each model retains its own license.

AMD, Ryzen, and Strix Halo are trademarks of Advanced Micro Devices, Inc. faf is an independent project and is not affiliated with or endorsed by AMD.
