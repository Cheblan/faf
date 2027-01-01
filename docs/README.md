# faf documentation

[Project overview](../README.md) · [Releases](https://github.com/Cheblan/faf/releases) · [Prebuilt weights](https://huggingface.co/collections/Cheblan/faf-quantizations)

## Run a server

| Task | Start here |
|---|---|
| Prepare a Strix Halo host | [GPU memory and ROCm](INSTALL.md#host-requirements) |
| Install a release | [Interactive setup](INSTALL.md#install-a-release) · [Unattended install](INSTALL.md#installer-options) · [Updates](INSTALL.md#updates) · [Removal](INSTALL.md#removal) |
| Connect to the server | [Remote access](INSTALL.md#remote-access) · [First request](INSTALL.md#first-request) |
| Use another deployment method | [Containers](INSTALL.md#containers) · [Source build](INSTALL.md#build-from-source) |
| Supply your own model files | [Download one pack](INSTALL.md#manual-downloads) · [Permissions and disk cache](DEPLOYMENT.md) |
| Switch models and monitor requests | [Add a model](INSTALL.md#add-a-model-later) · [Web UI](../webui/README.md) · [Logs](CONFIGURATION.md#221-log-lines) · [Troubleshooting](INSTALL.md#troubleshooting) |
| Connect an agent | [OpenAI-compatible clients](CLIENTS.md#responses) · [Claude Code](CLIENTS.md#claude-code) · [opencode](CLIENTS.md#opencode) · [Vision](CLIENTS.md#vision-input) |
| Generate images or video | [Image packs and converter](WEIGHTS_IMAGE.md) · [video packs and converter](WEIGHTS_VIDEO.md) · [profiles](../deploy/) · [API examples](CLIENTS.md#image-generation) · [role profiles](../deploy/) |

## Choose a model

Each link covers the model's tensor layout, quantization recipe and quality measurements. The [server profiles](../deploy/) use prebuilt `.faf` packs. The loader also accepts legacy `.strixw` packs.

| Weights guide | Backend | Total / active | Layers | Routed experts | Pack |
|---|---|---:|---:|---:|---|
| [Qwen4-35B-A3B](WEIGHTS_QWEN4_35B_A3B.md) | `qwen4moe` | 35B / 3B | 40 | 256, top 8 | Q5 experts, Q6 GDN, Q8 `attn_o` (Speedy `v3.1`) or Near-Native Q8 |
| [Mistral 5 Nano](WEIGHTS_MISTRAL5_NANO.md) | `mistral5` | 95.2B / 6.7B | 32 GDP + 8 DSA | 512, top 10 | Native MXFP4 experts + HT4 or Q8 body, or community 64 GB HT3 experts |
| [Qwen 3.8 Flash Next](WEIGHTS_QWEN3.8_FLASH_NEXT.md) | `qwen4exp` | 125B / 6B | 48 | 512, top 10 | Q4 experts, Q6 QKV/GDN/shared, Q8 `attn_o` & LM head (`.faf` v6) |
| [Qwen-Image-2.1 & FLUX.2-klein-9B](WEIGHTS_IMAGE.md) | `faf-image` | 7B / 9B DiT | — | — | BF16 txt2img packs (DiT + text encoder + VAE) |
| [Wan2.2-TI2V-5B & LTX-2.5](WEIGHTS_VIDEO.md) | `faf-video` | 5B / 18B DiT | — | — | BF16 txt2vid packs (DiT + text encoder + VAE, LTX audio chain) |

For custom checkpoints, see the FP64 ActOrder GPTQ scripts for Qwen4-35B ([`quantize_qwen4moe_pareto_gptq.py`](../tools/quantize_qwen4moe_pareto_gptq.py) / [`quantize_qwen4moe_gptq.py`](../tools/quantize_qwen4moe_gptq.py)), Qwen 3.8-125B ([`quantize_qwen_gptq.py`](../tools/quantize_qwen_gptq.py)), and Mistral 5 HT3 ([`quantize_mistral5_ht3_experts.py`](../tools/quantize_mistral5_ht3_experts.py)). The [tools build](INSTALL.md#build-from-source) provides `convert_qwen4moe`, `convert_qwen4exp`, `convert_mistral5`, `inspect_faf` and, for the media packs, `convert_qwen_image`, `convert_flux2`, `convert_wan` and `convert_ltx2`.

## Memory budget

The Zen 5 CPU and RDNA 3.5 GPU share the same physical memory. With **four slots**, **Q8 KV** and **n-gram tables on NVMe**, the following budget estimates how much space remains for hot prompt snapshots. Values are in GiB. Run with `--log-level debug` to see the actual allocation on your host.

| Allocation | Qwen4 35B | Mistral 5 Nano HT4 | Qwen 3.8 125B |
|---|---:|---:|---:|
| Weights and vision encoder | 24.9 | 53.5 | 66.4 |
| Paged KV pool | 27.9 | 15.5 | 16.3 |
| Prompt snapshots in RAM | 57.2 | 46.8 | 27.4 |
| Checkpoints and deltas | 2.2 | 2.2 | 2.2 |
| N-gram row cache | 2.5 | 0 | 3.0 |
| Scratch and per-slot state | 5.3 | 2.0 | 4.7 |
| OS headroom | 8.0 | 8.0 | 8.0 |
| **Total** | **128** | **128** | **128** |

`capacity` limits each slot. `total-capacity` limits the shared pool. For instance, the Qwen4 profile allows one slot to use 1,048,576 tokens from a 2,097,152-token pool. Raising `total-slots` from the default 4 up to 16 keeps the pool the same size. See [slot memory](CONFIGURATION.md#23-slot-memory--unified-memory-architecture-uma) and [prompt caching](CONFIGURATION.md#28-persistent-multi-tier-prompt-cache).

## Tune and verify

- [Configuration reference](CONFIGURATION.md) covers file precedence, scheduling, MTP, screened vocabulary heads, suffix drafting, sampling and LM-head LoRA.
- [Subspace-Deflated Split-RaBitQ](SPLIT_RABITQ.md) documents the verify-head math, `gfx1151` kernel pipeline, `0-ULP` Stage-3 parity and the 3-Halo `6.512T`-pair tail audit ([raw data](benchmarks/rabitq-tail-audit-20261230/README.md)).
- [Benchmarks](BENCHMARKS.md) report solo decoding, concurrent slots, tool calls and mixed prefill/decode latency. [Raw data](benchmarks/) is grouped by release and profile.
- [Contribution guidelines](../CONTRIBUTING.md) cover reproducibility, bit identity and hardware validation.
