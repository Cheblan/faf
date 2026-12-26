<p align="center">
  <a href="#performance-summary"><img src="docs/faf-scaling.svg" alt="faf" width="100%"></a>
</p>

**faf** runs Qwen or Mistral on **AMD Strix Halo** (`gfx1151`). The C++ and HIP engine shares one model across concurrent coding sessions on a single 128 GB APU.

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

If you installed the Web UI, run `sudo systemctl start faf-webui`. Open the [local panel](http://localhost:5380/) on the same machine or `http://<server-ip>:5380/` from your LAN. For remote requests, replace `127.0.0.1` below with the server address or [use SSH](docs/INSTALL.md#remote-access).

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

With **2.3.0**, get [Hugging Face weights](https://huggingface.co/collections/Cheblan/faf-quantizations) through the installer or [download manually](docs/INSTALL.md#manual-downloads). In newer Web UI builds, use **Models → Download weights** and start the matching profile.

| Model | Disk | Context per slot |
|---|---:|---:|
| [Qwen4-35B-A3B](docs/WEIGHTS_QWEN4_35B_A3B.md) · [profile](deploy/faf-server.qwen4-35b-a3b.conf) | 44.3 GiB Classic · 44.5 GiB Speedy · 56.3 GiB Near-Native | 1M |
| [Mistral 5 Nano](docs/WEIGHTS_MISTRAL5_NANO.md) · [profile](deploy/faf-server.mistral5-nano.conf) | 53.5 GiB | 1M |
| [Qwen 3.8 Flash Next](docs/WEIGHTS_QWEN3.8_FLASH_NEXT.md) · [profile](deploy/faf-server.qwen3.8-flash-next.conf) | 114.7 GiB | 512K |

Version 2.3.0 uses Classic. On `main`, Qwen4 defaults to Speedy (24.22 GiB of weights) with Near-Native (36.05 GiB, Q8) as an option. The totals above include companion files. The installer follows your profile. For a [manual download](docs/INSTALL.md#manual-downloads), match its weights filename.

Sizes include the tokenizer, vision files and any n-gram table, rounded up to 0.1 GiB. Qwen 3.8 extends its native 262,144 tokens with 2× YaRN. The four slots in each profile share a [fixed KV pool](docs/README.md#memory-budget), so they cannot all reach their individual limit at once.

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
