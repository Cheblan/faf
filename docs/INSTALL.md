# Install and run faf

[Host](#host-requirements) · [Packages](#install-a-release) · [First request](#first-request) · [Weights](#manual-downloads) · [Containers](#containers) · [Source](#build-from-source) · [Troubleshooting](#troubleshooting)

## Host requirements

- **Hardware.** AMD Strix Halo (`gfx1151`). The [benchmark host](BENCHMARKS.md) is a Ryzen AI Max+ 395 with 128 GB of unified LPDDR5X-8533.
- **Linux.** x86-64 with a working AMD GPU driver and compatible ROCm HIP runtime. The native packages use systemd and the host's shared libraries. Arch Linux with ROCm in `/opt/rocm` is the reference environment.
- **Installer.** Bash, curl, GNU coreutils including `sha256sum`, `runuser` and `flock` from util-linux, and root access via `sudo` or a root shell. The installer uses the system package manager to install `acl`.
- **Storage.** A dedicated models directory on fast NVMe with POSIX ACL and hard link support. Set aside about **45 GiB** for Qwen4, **54 GiB** for Mistral 5 Nano Speedy HT4 or **115 GiB** for Qwen 3.8. Budget separately for the [disk prompt cache](DEPLOYMENT.md), capped at 128 GiB in the shipped profiles. Set `prompt-cache = ram` to keep snapshots in memory only.

The **2.3.0** Debian package ships an engine binary that requires `libamdhip64.so.7`, glibc 2.43 or newer and libstdc++ with `GLIBCXX_3.4.32`. On older distributions, use the [container](#containers) or [build from source](#build-from-source).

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

Run the installer from an interactive terminal.

```bash
curl -fsSL https://raw.githubusercontent.com/Cheblan/faf/main/install.sh | bash
```

1. Choose the host directory for models. The default is `/models`. For a dedicated NVMe mount, use a path such as `/mnt/nvme/faf`.
2. Choose whether to install **faf-webui**. It lets you manage profiles, switch models and inspect service logs in the browser.
3. Select a model to download, or skip the download. For a first install, **Qwen4-35B-A3B** uses the least disk space.

Before installing, review the space available and the remaining download size. The installer verifies packages against `SHA256SUMS` from the latest stable [GitHub release](https://github.com/Cheblan/faf/releases/latest). Debian packages use `apt install`, RPMs use `dnf install`, and Arch packages use `pacman -U`.

After package installation, the script checks the engine's shared libraries with `ldd` when available. If a library is missing or incompatible, press Enter to skip the model download. With `--yes --model ID`, the installer still fetches the requested files so you can prepare storage before fixing the runtime.

Each model file has a pinned Hugging Face revision and SHA-256 digest. Rerun with the same model and directory to resume an interrupted download. The installer leaves service startup to you.

### Installer options

To inspect the script and preview the plan before installing, download it into a new directory.

```bash
mkdir faf-setup && cd faf-setup
curl -fsSLo install.sh https://raw.githubusercontent.com/Cheblan/faf/main/install.sh
less install.sh
bash install.sh --dry-run --webui --models-dir /mnt/nvme/faf --model qwen4-35b-a3b
```

For a repeatable install with a specific package version and model, run the saved script with explicit choices.

```bash
bash install.sh --yes --version 2.3.0 --webui \
  --models-dir /mnt/nvme/faf --model qwen4-35b-a3b
```

| Option | Effect |
|---|---|
| `--version 2.3.0` | Pin the release packages. The default is the latest stable release. |
| `--models-dir PATH` | Set the absolute host path. Defaults to `/models` on first install and the previous directory on upgrades. |
| `--webui` / `--no-webui` | Include or skip the separate control panel package. The interactive default is yes. |
| `--model ID` | Download `qwen4-35b-a3b`, `mistral5-nano` or `qwen3.8-flash-next`. Use `none` to skip. |
| `--yes` | Skip installer prompts. With no other options, install only the engine package and skip weights. |
| `--dry-run` | Preview the plan and check for GPU device nodes. With `--model`, check free space and estimate the remaining transfer. No downloads, sudo or file changes. |

### Paths and profiles

With a custom path, the installer mounts the chosen directory at `/models` inside the systemd services. Keep `/models` in the service profiles. For example, a host file at `/mnt/nvme/faf/Qwen4-35B-A3B-faf/weights.faf` appears as `/models/Qwen4-35B-A3B-faf/weights.faf` to the engine. A server launched directly from a shell sees the host paths.

On a fresh setup the installer creates three profiles with loopback listeners and selects the one matching the download. If you skip weights, the initial profile is `qwen3.8-flash-next`. On repeat installs, `--model` downloads the requested files and leaves the active profile and saved listen addresses unchanged.

The supervisor reads `/var/lib/faf/profiles/.active.conf` and falls back to `/etc/faf/faf-server.conf`. Adding the Web UI to an existing engine with no profiles imports that fallback as the active profile.

### Add a model later

- **Web UI 2.3.0 or engine only.** Rerun the installer, choose the same models directory and Web UI option, then select a model. Alternatively, [copy the files manually](#manual-downloads). In the Web UI, start the matching profile under **Models**. For a headless server, use the steps below.
- **Newer Web UI with downloads.** [Start both services](#first-request) to reach the control panel. Select **Choose a model** in the setup wizard or **Models → Download weights**. Review the destination and size, then download. **Resume** continues a partial transfer. **Verify files** checks existing files against the pinned SHA-256 digests without modifying them. **Start** appears after verification when the engine is stopped and exactly one matching profile is ready.

<details>
<summary>Switch profiles without the Web UI</summary>

This example selects Qwen4 on an installer-managed host. Save any custom edits to the active copy first. Restarting the supervisor interrupts active requests.

```bash
sudo -u faf-webui -g faf sh -eu -c '
  cd /var/lib/faf/profiles
  profile=qwen4-35b-a3b
  umask 027
  cp "$profile.conf" .active.conf
  echo "$profile" > .active
'
sudo systemctl restart faf-server
```

</details>

## First request

Start the supervisor. Add the second service only if you installed the Web UI.

```bash
sudo systemctl start faf-server
sudo systemctl start faf-webui  # only if installed
```

Follow startup in the [control panel](http://127.0.0.1:5380/) or with `sudo journalctl -u faf-server -f`. A running supervisor can have no model loaded. If you skipped the download, [add a model](#add-a-model-later) first.

After loading and calibration, `/health` should report `"status": "ok"` and the expected `model`. Check the [startup diagnostics](#troubleshooting) if the API remains unavailable.

```bash
curl -fsS http://127.0.0.1:5300/health
curl -fsS http://127.0.0.1:5300/v1/models
```

Send a short prompt.

```bash
curl -fsS http://127.0.0.1:5300/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is 6 times 7?"}]}'
```

The result contains a `choices` array. Use the model ID from `/v1/models` in your [client configuration](CLIENTS.md). To start on boot, run `sudo systemctl enable faf-server` and optionally `sudo systemctl enable faf-webui`.

> [!WARNING]
> The Web UI has no password. Anyone who can reach it can read profiles, including API keys, and control the engine. Keep it on loopback. An engine `api-key` does not protect the Web UI.

For a remote host, forward both ports over SSH from your workstation. Replace `user@strix` with the SSH destination, then use the same local URLs.

```bash
ssh -N -L 5300:127.0.0.1:5300 -L 5380:127.0.0.1:5380 user@strix
```

## Manual downloads

For a source build, container or offline transfer, use the Hugging Face `hf` CLI on a connected machine. Pick **one** command and use a writable directory.

```bash
models=/models

# Qwen4-35B-A3B
hf download Cheblan/Qwen4-35B-A3B-faf weights.faf tokenizer.json ngram.table vision.faf \
  --local-dir "$models/Qwen4-35B-A3B-faf"

# Mistral 5 Nano, Speedy HT4 only
hf download Cheblan/NemoChonk-Nano-95B-A7B-Preview-faf weights_speedy_ht4.faf tekken.json vision.faf \
  --local-dir "$models/NemoChonk-Nano-95B-A7B-Preview-faf"

# Qwen 3.8 Flash Next
hf download Cheblan/ThinkingCap-Qwen3.8-Flash-Next-faf weights.faf tokenizer.json ngram.table vision.faf \
  --local-dir "$models/Thinking-Cap-Qwen-3.8-FN-faf"
```

The Qwen 3.8 [repository name](https://huggingface.co/Cheblan/ThinkingCap-Qwen3.8-Flash-Next-faf) differs from its [profile directory](../deploy/faf-server.qwen3.8-flash-next.conf). For [Mistral's Q8 body](WEIGHTS_MISTRAL5_NANO.md), substitute `weights_near_native.faf` in the download and in the profile's `weights` path. Both Mistral packs share `tekken.json` and `vision.faf`.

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
  ghcr.io/cheblan/faf:2.3.0 --config /opt/faf/faf-server.qwen4-35b-a3b.conf
```

The server interprets paths **inside** the container. For read-only weights, replace the models mount with `-v /models:/models:ro` and either append `--prompt-cache ram` after the config or mount a writable NVMe cache.

```bash
mkdir -p "$HOME/faf-cache"
podman run -d --name faf \
  --device /dev/kfd --device /dev/dri \
  --security-opt seccomp=unconfined \
  -p 127.0.0.1:5300:5300 -v /models:/models:ro -v "$HOME/faf-cache:/cache:rw" \
  ghcr.io/cheblan/faf:2.3.0 --config /opt/faf/faf-server.qwen4-35b-a3b.conf \
  --prompt-cache-dir /cache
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
build/prod/faf-server --config deploy/faf-server.qwen4-35b-a3b.conf --host 127.0.0.1 --prompt-cache ram
build/prod/faf-server --config deploy/faf-server.mistral5-nano.conf --host 127.0.0.1 --prompt-cache ram
build/prod/faf-server --config deploy/faf-server.qwen3.8-flash-next.conf --host 127.0.0.1 --prompt-cache ram
```

To override individual settings, add a second `--config /path/to/my.conf`. Later files take precedence and CLI flags win. See the [configuration reference](CONFIGURATION.md).

| Build preset | Output |
|---|---|
| `prod` | Release server in `build/prod/` |
| `tools` | Conversion and inspection utilities in `build/prod/` after configuring `prod` |
| `quant` | HT4 trellis encoders after configuring `prod` (GCC 16 / libstdc++ 16) |
| `test` | Server and test suite in `build/test/` after configuring `test` |
| `profile` | Release build with ROCTX ranges in `build/profile/` after configuring `profile` |

## Updates

Rerun the installer to fetch the latest stable packages. Use the same directory and Web UI choice, and skip the model download to keep your local files. The installer refuses to change an existing model mount. Moving data and updating the unit drop-ins is a separate operation. Check the active profile and restart the services when it is safe to interrupt ongoing requests. For source builds and containers, select the new release tag explicitly.

## Troubleshooting

| Symptom | Check |
|---|---|
| Service starts but port 5300 stays closed | `sudo journalctl -u faf-server -n 80` shows model loading and startup errors. The supervisor can stay up while the engine is stopped. |
| Missing library or incompatible runtime | Run `ldd /usr/bin/faf-server` and look for `not found`. Check the [runtime requirements](#host-requirements) or use the [container](#containers). |
| GPU devices missing or inaccessible | Check `/dev/kfd`, the render nodes under `/dev/dri` and membership in `render` and `video` with `id faf`. |
| Wrong model after a second install | Check `model` on `/health` and [switch the active profile](#add-a-model-later). |
| No models found | Confirm the selected profile, the host mount and the [service permissions](DEPLOYMENT.md). A Qwen pack needs its n-gram table alongside the weights. |
| Read-only cache or unsupported direct I/O | Use a writable NVMe directory supporting `O_DIRECT` or set `prompt-cache = ram`. |
| Control panel unreachable | Check `systemctl status faf-webui`, port 5380 and your SSH tunnel. For API calls use port 5300. |
