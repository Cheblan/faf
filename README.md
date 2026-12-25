<h1 align="center"><img src="docs/faf.svg" alt="faf" width="880"></h1>

<p align="center">
  <strong>Local inference for AMD Strix Halo</strong><br>
  Run concurrent coding agents with Qwen or Mistral on a single 128 GB APU.
</p>

<p align="center">
  <a href="https://github.com/Cheblan/faf/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/Cheblan/faf?color=6750a4"></a>
  <a href="https://huggingface.co/collections/Cheblan/faf-quantizations"><img alt="Model weights on Hugging Face" src="https://img.shields.io/badge/weights-Hugging%20Face-f5bf48"></a>
  <a href="LICENSE"><img alt="License AGPL-3.0" src="https://img.shields.io/badge/license-AGPL--3.0-006a6a"></a>
</p>

<p align="center">
  <a href="#quick-start">Install</a> ·
  <a href="#supported-models">Models</a> ·
  <a href="webui/README.md">Web UI</a> ·
  <a href="docs/CLIENTS.md">Clients</a> ·
  <a href="#performance-summary">Benchmarks</a> ·
  <a href="docs/README.md">Docs</a>
</p>

## Quick start

**[Requirements](docs/INSTALL.md#host-requirements)** · Linux x86-64, systemd, ROCm for `gfx1151` and at least 45 GiB on NVMe plus space for the prompt cache.

```bash
curl -fsSL https://raw.githubusercontent.com/Cheblan/faf/main/install.sh | bash
```

Choose a model directory and whether to install the **[Web UI](webui/README.md)** for switching models, live metrics and logs. Select **1** for Qwen4-35B-A3B, the smallest download, or press Enter to skip weights.

The installer verifies the latest release against `SHA256SUMS` and runs `apt install`, `dnf install` or `pacman -U`. Start the services when ready.

```bash
sudo systemctl start faf-server
sudo systemctl start faf-webui  # only if installed
```

Open [127.0.0.1:5380](http://127.0.0.1:5380/) for the control panel. It has no password, so use an [SSH tunnel](docs/INSTALL.md#first-request) for remote access. Once a model is running, send a request to the **API on port 5300**.

```bash
curl -fsS http://127.0.0.1:5300/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"How do I print the current Git branch?"}]}'
```

[Installer options](docs/INSTALL.md#installer-options) · [Manual downloads](docs/INSTALL.md#manual-downloads) · [Podman or Docker](docs/INSTALL.md#containers) · [Build from source](docs/INSTALL.md#build-from-source)

## Supported models

In the Web UI, choose **Models → Download weights**, then start the matching profile. On 2.3.0, use the [installer or manual downloads](docs/INSTALL.md#manual-downloads) to get weights.

| Model | Disk | Context per slot |
|---|---:|---:|
| [Qwen4-35B-A3B](docs/WEIGHTS_QWEN4_35B_A3B.md) · [profile](deploy/faf-server.qwen4-35b-a3b.conf) | 44.3 GiB | 1M |
| [Mistral 5 Nano](docs/WEIGHTS_MISTRAL5_NANO.md) · [profile](deploy/faf-server.mistral5-nano.conf) | 53.5 GiB | 1M |
| [Qwen 3.8 Flash Next](docs/WEIGHTS_QWEN3.8_FLASH_NEXT.md) · [profile](deploy/faf-server.qwen3.8-flash-next.conf) | 114.7 GiB | 512K |

Sizes include the tokenizer, vision encoder and any n-gram table, rounded up to 0.1 GiB. Qwen 3.8 extends its native 262,144 tokens with 2× YaRN. The four slots in each profile share a [fixed KV pool](docs/README.md#memory-budget), so they cannot all reach their individual limit at once.

## Performance summary

Each point shows aggregate throughput across active slots. We divide generated tokens by elapsed wall time and average three runs after warmup.

[![Aggregate generation throughput from one to 16 slots in faf 2.3.0. Qwen4 rises from 137 to 395 tok/s, Mistral 5 Nano from 103 to 282, and Qwen 3.8 from 93 to 225.](docs/throughput.svg)](docs/BENCHMARKS.md)

Measured on a Ryzen AI Max+ 395 with 128 GB LPDDR5X-8533 on Arch Linux, faf **2.3.0**. English prompts P1–P3 and P5–P6, `T = 0.6`, 256 output tokens, Q8 KV, prompt cache off, Qwen n-grams on SSD and Mistral Speedy HT4.

[P1–P6 solo results and concurrency statistics](docs/BENCHMARKS.md) · [Raw runs](docs/benchmarks/2.3.0/) · [Benchmark script](tools/bench/bench_multislot_scaling.py)

## Connect an agent

Point OpenAI-compatible clients at `http://127.0.0.1:5300/v1`. Get the active model ID and context length with `curl -fsS http://127.0.0.1:5300/v1/models`.

- **[OpenAI Responses](docs/CLIENTS.md#responses)** · `/v1/responses` over HTTP, SSE or WebSocket. Continue a session with `previous_response_id`.
- **[Chat and Completions](docs/CLIENTS.md#chat-and-completions)** · `/v1/chat/completions` and `/v1/completions`. Chat accepts [images](docs/CLIENTS.md#vision-input) and tool calls.
- **Anthropic Messages** · `/v1/messages` and `/v1/messages/count_tokens`. See [Claude Code](docs/CLIENTS.md#claude-code) and [opencode](docs/CLIENTS.md#opencode) setup.

## How faf shares the GPU

- **Prefill and decode.** When one agent submits a large repository, the scheduler splits its prompt into smaller chunks so other agents can keep generating. The [shipped profiles](deploy/) switch from 8,192 tokens per chunk to 512 under contention.
- **Conversation state.** Paged KV reuse and RAM or NVMe snapshots let agents return to earlier turns without reprocessing the full prompt on a cache hit.
- **Speculative decoding.** Multi-token prediction proposes continuations. Suffix drafting can reuse matching code or tool arguments from context. The verifier checks each proposal. [Configuration](docs/CONFIGURATION.md) covers the two-stage vocabulary heads, sampling options and LM-head LoRA.

[Documentation](docs/README.md) · [Deployment and permissions](docs/DEPLOYMENT.md) · [Contributing](CONTRIBUTING.md) · [Third-party software](THIRD_PARTY.md)

## License

faf is licensed under [AGPL-3.0](LICENSE). Each model retains its own license.
