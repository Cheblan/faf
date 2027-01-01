# Install and run faf

[Host](#host-requirements) · [Packages](#install-a-release) · [Remote access](#remote-access) · [First request](#first-request) · [Weights](#manual-downloads) · [Containers](#containers) · [Source](#build-from-source) · [Updates](#updates) · [Removal](#removal) · [Troubleshooting](#troubleshooting)

## Host requirements

- **Hardware.** AMD Strix Halo (`gfx1151`). The [benchmark host](BENCHMARKS.md) is a Ryzen AI Max+ 395 with 128 GB of unified LPDDR5X-8533.
- **Linux.** x86-64 with a working AMD GPU driver and compatible ROCm HIP runtime. The native packages use systemd and the host's shared libraries. Arch Linux with ROCm in `/opt/rocm` is the reference environment.
- **Installer.** Bash (5.1 or newer for model downloads), curl, GNU coreutils including `sha256sum`, util-linux (`runuser`, `flock`) and root access via `sudo` or a root shell. The installer uses the system package manager to install `acl`.
- **Storage.** A dedicated models directory on fast NVMe with POSIX ACL and hard link support. Set aside about **45 GiB** for Qwen4 Speedy, **57 GiB** for Near-Native, **54 GiB** for Mistral 5 Nano Speedy HT4 (**41 GiB** for the community 64 GB HT3 pack) or **115 GiB** for Qwen 3.8. Budget separately for the [disk prompt cache](DEPLOYMENT.md), capped at 128 GiB in the shipped profiles. Set `prompt-cache = ram` to keep snapshots in memory only.

The **2.3.0** native packages require `libamdhip64.so.7`, glibc 2.43 or newer and libstdc++ with `GLIBCXX_3.4.32`. On older distributions, use the [container](#containers) or [build from source](#build-from-source).

If HIP is missing, install the runtime before starting the engine. On Fedora 45 use `sudo dnf install rocm-hip`. On Arch use `sudo pacman -Syu --needed hip-runtime-amd`, which also upgrades the system. Both commands use distribution packages. Check the library versions again after upgrading ROCm.

Check the GPU device nodes, glibc version and kernel parameters before installing.

```bash
ls -l /dev/kfd /dev/dri/renderD*
getconf GNU_LIBC_VERSION
cat /proc/cmdline
```

<details>
<summary>Kernel settings on the 128 GB benchmark host</summary>

The benchmark machine uses these boot parameters to make room for GPU allocations while leaving 8 GiB for the OS.

```text
ttm.pages_limit=31457280 amdgpu.gttsize=122880 amd_iommu=off transparent_hugepage=madvise
```

The installer leaves the bootloader alone. Review these values for your hardware and isolation requirements before changing a boot entry. Reboot after editing and check `/proc/cmdline` again.

</details>

## Install a release

Run the installer from an interactive Bash terminal.

```bash
(set -o pipefail && curl -fsSL https://raw.githubusercontent.com/Cheblan/faf/main/install.sh | bash)
```

1. Choose the host directory for models. The default is `/models`. For a dedicated NVMe mount, use a path such as `/mnt/nvme/faf`.
2. Choose whether to install **faf-webui**. It lets you manage profiles, switch models and inspect service logs in the browser.
3. Select a model to download, or skip the download. For a first install, **Qwen4-35B-A3B** uses the least disk space.

Before installing, review the space available and the remaining download size. The installer verifies packages against `SHA256SUMS` from the latest stable [GitHub release](https://github.com/Cheblan/faf/releases/latest). Debian packages use `apt install`, RPMs use `dnf install`, and Arch packages use `pacman -U`.

After package installation, the script checks the engine's shared libraries with `ldd -r` when available. If a library is missing or incompatible, press Enter to skip the model download. With `--yes --model ID`, the installer still fetches the requested files so you can prepare storage before fixing the runtime.

Each model file has a pinned Hugging Face revision and SHA-256 digest. Use [download-only mode](#add-a-model-later) to resume an interrupted transfer. Start the services when you are ready.

### Installer options

To inspect the script and preview the plan before installing, download it into a new directory.

```bash
mkdir faf-setup && cd faf-setup
curl -fsSLo install.sh https://raw.githubusercontent.com/Cheblan/faf/main/install.sh
less install.sh
bash install.sh --dry-run --webui --models-dir /mnt/nvme/faf --model thinkingcap-qwen4-35b-a3b
```

For a repeatable install with a specific package version and model, run the saved script with explicit choices.

```bash
bash install.sh --yes --version 2.3.0 --webui \
  --models-dir /mnt/nvme/faf --model thinkingcap-qwen4-35b-a3b
```

| Option | Effect |
|---|---|
| `--version 2.3.0` | Pin the release packages. The default is the latest stable release. |
| `--models-dir PATH` | Set the absolute host path. Defaults to `/models` on first install and the previous directory on upgrades. |
| `--webui` / `--no-webui` | Include or skip the separate control panel package. The interactive default is yes. |
| `--model ID` | Download `thinkingcap-qwen4-35b-a3b`, `mistral5-nano` or `thinkingcap-qwen3.8-flash-next` (both ThinkingCap models are recommended defaults; short aliases `qwen4-35b-a3b` / `qwen3.8-flash-next` are also accepted). Use `none` to skip. |
| `--download-only` | Verify or resume `--model ID` on an existing installer-managed host. Repeat any custom `--models-dir`. Omit package and Web UI options. |
| `--yes` | Skip installer prompts. With no other options, install only the engine package and skip weights. |
| `--dry-run` | Preview the plan. With `--model`, check free space and estimate the remaining transfer. A full install also checks GPU device nodes. No downloads, sudo or file changes. |

### Paths and profiles

With a custom path, the installer mounts the chosen directory at `/models` inside the systemd services. Keep `/models` in the service profiles. For example, a host file at `/mnt/nvme/faf/ThinkingCap-Qwen4-35B-A3B-faf/weights_speedy.faf` appears as `/models/ThinkingCap-Qwen4-35B-A3B-faf/weights_speedy.faf` to the engine. A server launched directly from a shell sees the host paths.

On a fresh setup the installer copies three package profiles and selects the one matching the download. If you skip weights, the initial profile is `thinkingcap-qwen3.8-flash-next`. On repeat installs, `--model` downloads the requested files and leaves the active profile and saved listen addresses unchanged.

The supervisor reads `/var/lib/faf/profiles/.active.conf` and falls back to `/etc/faf/faf-server.conf`. If you installed the engine package manually, the installer adds missing templates and keeps the fallback in use until you select a profile. Adding the Web UI with no active profile imports that fallback as `imported`.

### Add a model later

To resume an interrupted download, run the [saved installer](#installer-options) with the original model and host directory. Omit `--models-dir` for the default `/models`.

```bash
bash install.sh --download-only --model thinkingcap-qwen4-35b-a3b --models-dir /mnt/nvme/faf
```

This checks existing files and downloads missing data without fetching packages or changing services, permissions or the active profile. For a new model on an engine-only host, the download account may lack write access. In that case, run the full installer with the **installed release** pinned by `--version`, the same directory and Web UI choice, and the new model. You can also [copy the files manually](#manual-downloads).

- **Web UI 2.3.0 or engine only.** For Web UI 2.3.0, run `sudo systemctl start faf-server faf-webui` so the supervisor creates `/run/faf` before the panel starts. Select the matching profile under **Models** and click **Start**. For a headless server, use the steps below.
- **Newer Web UI with downloads.** Run `sudo systemctl start faf-webui` and open the [control panel](http://127.0.0.1:5380/). You can download files before starting the supervisor. Select **Choose a model** in the setup wizard or **Models → Download weights**. **Resume** continues a partial `.part` transfer started from the installer, `faf` CLI/TUI, or the panel. **Verify files** checks a complete local bundle read-only for `.faf` compatibility (plus cached SHA-256 digests if metadata was already resolved) without contacting Hugging Face or modifying files; use `faf models verify` for live Hugging Face LFS SHA-256 / git blob SHA-1 verification. With the [supervisor running](#first-request), **Start** appears after verification when the engine is stopped and exactly one matching profile is ready.

<details>
<summary>Switch profiles without the Web UI</summary>

Use the bundled `faf` CLI (or run `faf` with no arguments for the interactive TUI):

```bash
faf profiles list
faf profiles use thinkingcap-qwen4-35b-a3b.conf
```

`faf profiles use` validates the config with `cfgcheck`, atomically updates `.active.conf` and `.active`, and restarts the engine if it is currently running (pass `--no-restart` to skip restarting).

</details>

## Remote access

The native packages listen on all IPv4 interfaces by default. Saved settings take precedence. The panel and inference API use separate addresses.

| Where you connect from | Web UI | OpenAI-compatible API |
| --- | --- | --- |
| On the server | `http://localhost:5380/` | `http://localhost:5300/v1` |
| On a trusted LAN | `http://<server-ip>:5380/` | `http://<server-ip>:5300/v1` |

> [!WARNING]
> The Web UI has no password. Anyone who can reach it can read profiles, including API keys, and control the engine. Restrict access to trusted devices before starting the services. An engine `api-key` only protects the inference API.

For SSH access, open a terminal **on your workstation**, replace `user@strix` with the SSH destination and keep this command running. The tunnel assumes both services accept connections from the server's loopback interface. It does not block direct access to the server ports.

```bash
ssh -N -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:5300:127.0.0.1:5300 \
  -L 127.0.0.1:5380:127.0.0.1:5380 user@strix
```

Use the same local URLs below from a second terminal or browser. Omit the second `-L` option for an engine-only install. If a local port is busy, change the first port in that mapping and in the client URL. Press Ctrl+C in the tunnel terminal to disconnect.

## First request

Check [network access](#remote-access) and start the supervisor on the server. Run the examples on the server, through the SSH tunnel or with the server IP in place of `127.0.0.1`.

```bash
sudo systemctl start faf-server
```

If you installed the Web UI, run `sudo systemctl start faf-webui` and open the [control panel](http://127.0.0.1:5380/). You can also follow startup with `sudo journalctl -u faf-server -f`. A running supervisor can have no model loaded. If you skipped the download, [add a model](#add-a-model-later) first.

After loading and calibration, `/health` should report `"status": "ok"` and the expected `model`. Check the [startup diagnostics](#troubleshooting) if the API remains unavailable.

```bash
curl -sS --fail-with-body http://127.0.0.1:5300/health
curl -fsS http://127.0.0.1:5300/v1/models
```

Send a short prompt.

```bash
curl -fsS http://127.0.0.1:5300/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"max_tokens":128,"messages":[{"role":"user","content":"What is 6 times 7?"}]}'
```

Read the answer in `choices[0].message.content`. Use the model ID from `/v1/models` in your [client configuration](CLIENTS.md). To start on boot, run `sudo systemctl enable faf-server` and optionally `sudo systemctl enable faf-webui`.

## CLI & TUI (`faf`)

The `faf` package and engine container image include the standalone `faf` binary (zero Web UI required). Run `faf` with no arguments in a terminal to open the interactive TUI, or pass a subcommand for scripting (`--json` for machine-readable output):

```bash
faf                                         # interactive TUI (Status, Profiles, Models, Logs)
faf status                                  # supervisor state, active profile, live metrics
faf --json status                           # JSON output for scripts / plugins
faf start | stop | restart                  # control faf-server via faf-supervisor
faf logs --tail 100 -f                      # tail / follow engine logs

faf profiles list | templates | show <name>
faf profiles new <name> [--template FILE | --from NAME | --weights PATH] [--activate]
faf profiles edit <name>                    # uses $VISUAL / $EDITOR / nano, validates with cfgcheck
faf profiles use <name> [--no-restart]
faf profiles check [name] | rm <name>

faf models list                             # catalog + local .faf dirs + linked profiles
faf models remote [--collection SLUG | --author USER]
faf models pull <id|owner/repo|hf-url> [--weights FILE] [--models-dir DIR | --dir DIR]
faf models verify <id|owner/repo|hf-url> [--weights FILE] [--models-dir DIR | --dir DIR]
faf models rm <id|dir> -y
faf autostart [status|on|off]
```

With Compose, `faf` talks directly to the containerized supervisor over `/run/faf/control.sock` (no `podman.sock` or `faf-webui` required):

```bash
podman compose exec -it faf faf
podman compose exec faf faf status
podman compose run --rm --entrypoint faf faf models pull thinkingcap-qwen4-35b-a3b
```

To run `faf` without `sudo` after a manual package install, add your user to group `faf`:

```bash
sudo usermod -aG faf "$USER" && newgrp faf
```

## Manual downloads

For a source build, container or offline transfer, you can use `faf models pull` (see [CLI & TUI](#cli--tui-faf)) or the Hugging Face `hf` CLI on a connected machine. Pick **one** command and use a writable directory. The installer and Web UI resolve revisions and digests live from the Hugging Face API.

### Stable release (`2.3.0`) vs `main` (pre-release)

| Engine version | Qwen4 weights filename | Shipped features |
| --- | --- | --- |
| **Stable `2.3.0`** | `weights.faf` (classic) | Packaged `.deb`/`.rpm`/`.pkg.tar.zst` release; `lm-head-lora` (`lm_head`-only); manual/installer downloads |
| **`main` (pre-release)** | `weights_speedy.faf` (default) · `weights_near_native.faf` (Q8) | `.faf` v6 / `v3.1` 1M-calibrated packs; standalone `faf` CLI/TUI; general PEFT LoRA (`lora` / `lora-scale`) + Web UI LoRA browser; HT3 64 GB Mistral support (#57); Web UI model downloads & verification |

**Speedy vs Near-Native & 64 GB / lower-TDP hosts:**
- **Speedy** (`weights_speedy.faf` on Qwen4, `weights_speedy_ht4.faf` on Mistral 5 Nano) uses more aggressive quantization for lower memory footprint and higher decode throughput; **Near-Native** (`weights_near_native.faf`, Q8) prioritizes accuracy at higher RAM usage and slightly lower throughput.
- **64 GB hosts:** Use ThinkingCap Qwen4 Speedy (`24.24 GiB` weights) or the community Mistral 5 Nano HT3 pack (`37.74 GiB` weights; requires `main`). Set `prompt-cache = ram` or lower `slot-capacity` / `total-slots` if host RAM headroom is tight.
- **Lower-TDP hosts (e.g. 65–95 W vs 120–140 W mini-PCs):** Expect lower sustained prefill and multi-slot throughput due to power limits; single-slot decode is mostly memory-bandwidth bound and degrades less.

**PEFT LoRA adapters (optional, `main`):**
- Enable any supported PEFT adapter directory (`adapter_config.json` + `adapter_model.safetensors`) with `lora = /models/loras/<adapter>` and `lora-scale = 1` (see [Configuration §7](CONFIGURATION.md#7-peft-lora---lora----lora-scale-deprecated-aliases---lm-head-lora----lm-head-lora-scale)).
- The Web UI LoRA browser downloads and manages adapters strictly inside `<models-dir>/loras/` (ensure `faf-webui` has write access and `faf` has read access to that folder; extra `scan_dirs` stay read-only).

For Qwen4, check the `weights` line in your saved profile or the package template. The commands below omit `--revision` for `Cheblan/ThinkingCap-Qwen4-35B-A3B-faf` so `hf download` fetches the current matching revision; keep each file under its original name.

```bash
models=/models

# ThinkingCap Qwen4-35B-A3B Speedy (default on main)
hf download Cheblan/ThinkingCap-Qwen4-35B-A3B-faf weights_speedy.faf tokenizer.json ngram.table vision.faf \
  config.json preprocessor_config.json \
  --local-dir "$models/ThinkingCap-Qwen4-35B-A3B-faf"

# ThinkingCap Qwen4-35B-A3B Near-Native (Q8, optional on main)
hf download Cheblan/ThinkingCap-Qwen4-35B-A3B-faf weights_near_native.faf tokenizer.json ngram.table vision.faf \
  config.json preprocessor_config.json \
  --local-dir "$models/ThinkingCap-Qwen4-35B-A3B-faf"

# ThinkingCap Qwen4-35B-A3B (2.3.0 legacy pack)
hf download Cheblan/ThinkingCap-Qwen4-35B-A3B-faf weights.faf tokenizer.json ngram.table vision.faf \
  config.json preprocessor_config.json \
  --local-dir "$models/ThinkingCap-Qwen4-35B-A3B-faf"

# Mistral 5 Nano, Speedy HT4 (default)
hf download Cheblan/NemoChonk-Nano-95B-A7B-Preview-faf weights_speedy_ht4.faf tekken.json vision.faf \
  --revision 8e3d5511c14459b3220b456970f7813567ef5123 \
  --local-dir "$models/NemoChonk-Nano-95B-A7B-Preview-faf"

# Qwen 3.8 Flash Next
hf download Cheblan/ThinkingCap-Qwen3.8-Flash-Next-faf weights.faf tokenizer.json ngram.table vision.faf \
  config.json preprocessor_config.json \
  --revision 2b4698e3f2087d0b46e7f3e495645e67999c7466 \
  --local-dir "$models/Thinking-Cap-Qwen-3.8-FN-faf"
```

Both Qwen profiles enable vision. Keep `vision.faf` beside the weights and `config.json` and `preprocessor_config.json` beside the tokenizer. If a previous download omitted either JSON file, rerun the same command to fetch the missing files.

The Qwen 3.8 [repository name](https://huggingface.co/Cheblan/ThinkingCap-Qwen3.8-Flash-Next-faf) differs from its [profile directory](../deploy/faf-server.thinkingcap-qwen3.8-flash-next.conf). For [Mistral's Q8 body](WEIGHTS_MISTRAL5_NANO.md), substitute `weights_near_native.faf` in the download and in the profile's `weights` path. Both Mistral packs share `tekken.json` and `vision.faf`. For 64 GB hosts, [`abliter8-ai/NemoChonk-Nano-95B-A7B-HT3-FAF`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-HT3-FAF) provides `3.00 bpw` HT3 expert packs (`37.74 GiB` weights — download either `weights_64gb_ht3.faf` or `weights_64gb_ht3_breadchonk_v4_ht4.faf` with `tekken.json` and `vision.faf`; HT3 support is on `main` via #57).

For a systemd install, check [access to the host directory](DEPLOYMENT.md) after copying files. In the Web UI, select the matching profile and check the file paths before starting it.

## Containers

Use [Compose](../compose.yaml) to run the supervisor and control panel together. The default stack publishes the inference port on all interfaces. On a shared host, restrict the port mapping to `127.0.0.1:5300:5300` before starting it.

```bash
FAF_MODELS_DIR=/models podman compose up -d
```

For the engine alone, choose a [profile](../deploy/) matching your downloaded model. The example uses Qwen4 and a writable models volume. Replace `podman` with `docker` for Docker.

```bash
podman pull ghcr.io/cheblan/faf:2.3.0
podman run -d --name faf \
  --device /dev/kfd --device /dev/dri \
  --security-opt seccomp=unconfined \
  -p 127.0.0.1:5300:5300 -v /models:/models:rw \
  ghcr.io/cheblan/faf:2.3.0 --config /opt/faf/faf-server.thinkingcap-qwen4-35b-a3b.conf
```

The server interprets paths **inside** the container. For read-only weights, replace the models mount with `-v /models:/models:ro` and mount a writable cache volume with `-e XDG_CACHE_HOME=/cache` (covers both calibration caches and prompt cache; append `--prompt-cache ram` if you only want calibration caches on disk).

```bash
mkdir -p "$HOME/faf-cache"
podman run -d --name faf \
  --device /dev/kfd --device /dev/dri \
  --security-opt seccomp=unconfined \
  -p 127.0.0.1:5300:5300 \
  -e XDG_CACHE_HOME=/cache \
  -v /models:/models:ro -v "$HOME/faf-cache:/cache:rw" \
  ghcr.io/cheblan/faf:2.3.0 --config /opt/faf/faf-server.thinkingcap-qwen4-35b-a3b.conf \
  --prompt-cache-dir /cache/prompt-cache
```

For a private overlay, mount `-v "$PWD/my.conf:/etc/faf.conf:ro"` before the image and append `--config /etc/faf.conf` after the stock config. On SELinux hosts, use the appropriate label for dedicated bind mounts (`,Z` for a private volume or `,z` for a shared volume).

## Build from source

Choose a [release tag](https://github.com/Cheblan/faf/releases) for deployment. `main` is the rolling integration branch. On Arch Linux, install the ROCm SDK, CMake and Ninja.

```bash
sudo pacman -S rocm-hip-sdk hip-runtime-amd rocm-llvm cmake ninja git
git clone --branch 2.3.0 --depth 1 https://github.com/Cheblan/faf.git
cd faf
cmake --preset prod && cmake --build --preset prod
```

[Download the files](#manual-downloads) under `/models`. Pick the matching command to run in the foreground. The examples override the profiles' default `0.0.0.0` listener and use a RAM-only prompt cache.

```bash
build/prod/faf-server --config deploy/faf-server.thinkingcap-qwen4-35b-a3b.conf --host 127.0.0.1 --prompt-cache ram
build/prod/faf-server --config deploy/faf-server.mistral5-nano.conf --host 127.0.0.1 --prompt-cache ram
build/prod/faf-server --config deploy/faf-server.thinkingcap-qwen3.8-flash-next.conf --host 127.0.0.1 --prompt-cache ram
```

Image and video generation run as separate role servers, each with its own profile and weight pack
([WEIGHTS_IMAGE.md](WEIGHTS_IMAGE.md), [WEIGHTS_VIDEO.md](WEIGHTS_VIDEO.md)):

```bash
build/prod/faf-image --config deploy/faf-image.qwen-image-2.1.conf --host 127.0.0.1
build/prod/faf-video --config deploy/faf-video.ltx-2.5.conf --host 127.0.0.1
```

To override individual settings, add a second `--config /path/to/my.conf`. Later files take precedence and CLI flags win. See the [configuration reference](CONFIGURATION.md).

| Build preset | Output |
|---|---|
| `prod` | Release server in `build/prod/` |
| `tools` | Conversion and inspection utilities in `build/prod/` after configuring `prod` (`convert_qwen4moe`, `convert_qwen4exp`, `convert_mistral5`, `convert_qwen_image`, `convert_flux2`, `convert_wan`, `convert_ltx2`, `inspect_faf`) |
| `quant` | HT4 trellis encoders after configuring `prod` (GCC 16 / libstdc++ 16) |
| `test` | Server and test suite in `build/test/` after configuring `test` |
| `profile` | Release build with ROCTX ranges in `build/profile/` after configuring `profile` |

## Updates

Rerun the [installer](#install-a-release) with the same directory and Web UI choice. Skip the model download to keep your local files. The installer preserves profiles and refuses to change an existing mount. For source builds and containers, select the new release tag explicitly.

When requests and downloads finish, run `sudo systemctl restart faf-server` and, if installed, `sudo systemctl restart faf-webui`. Check [readiness and the active model](#first-request) again.

## Removal

Back up any custom files under `/etc/faf`. Stop the services and disable automatic startup before removing packages. If you skipped the Web UI, omit `faf-webui` from both commands.

```bash
sudo systemctl disable --now faf-webui faf-server
```

- On Debian or Ubuntu, run `sudo apt remove faf-webui faf`.
- On Fedora, run `sudo dnf remove --no-autoremove faf-webui faf`.
- On Arch, run `sudo pacman -R faf-webui faf`.

The model directory, disk prompt cache, profiles under `/var/lib/faf/profiles` and installer drop-ins under `/etc/systemd/system/` remain on disk. A reinstall reuses the saved mount and profiles.

## Troubleshooting

- **Port 5300 stays closed.** Run `sudo journalctl -u faf-server -n 80` to see loading progress or startup errors. The supervisor can stay up while the engine is stopped.
- **Download interrupted.** Choose **Resume** in a Web UI with downloads or use [`--download-only`](#add-a-model-later) with the same model and directory. Keep the hidden `.part` files. Only one downloader can write a file at a time. If curl reports error 33, the server refused the range request. Move the named partial file aside and retry to start that file from the beginning.
- **Model SHA-256 mismatch.** If the reported file still exists, move it aside. Retry with the same model and directory. The downloader checks existing files before fetching missing ones.
- **Missing vision files.** [Download the full pack](#manual-downloads), including both Qwen JSON files, or set `vision = off` for text only.
- **Missing library or incompatible runtime.** Run `sudo -u faf ldd -r /usr/bin/faf-server` and look for `not found` or `undefined symbol`. Check the [runtime requirements](#host-requirements) or use the [container](#containers).
- **`hipErrorNoDevice`.** Check `ls -l /dev/kfd /dev/dri/renderD*` on the engine host. If the nodes are missing, check the AMD driver or VM device passthrough. Otherwise check `id faf` for `render` and `video`. If `rocminfo` is installed, confirm `sudo -u faf rocminfo` lists `gfx1151`, then restart `faf-server`.
- **Wrong model after a second install.** Check `model` on `/health` and [switch the active profile](#add-a-model-later).
- **No models found.** Confirm the selected profile, the host mount and [service permissions](DEPLOYMENT.md). A Qwen pack needs its n-gram table alongside the weights.
- **Read-only cache or unsupported direct I/O.** Use a writable NVMe directory supporting `O_DIRECT` or set `prompt-cache = ram`.
- **Control panel unreachable.** Check `systemctl status faf-webui`, port 5380 and your [SSH tunnel](#remote-access). If the 2.3.0 unit reports a missing `/run/faf`, run `sudo systemctl start faf-server faf-webui`.
- **HTTP 401 from a client.** Check the active profile's `api-key` and send the [matching credentials](CLIENTS.md). `/health` remains public even when inference requires a key.
- **Filing a bug report.** Run `faf diag --redact-home --out faf-diag.tar.gz` (or omit `--out` to print sanitized Markdown), or open **Settings → Export diagnostics** in the Web UI. Secrets and API keys are always redacted and no data is uploaded automatically.
