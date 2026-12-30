# faf web UI

Configure the engine and switch models from a browser: edit profiles (one engine `.conf` each, as a form or raw
text, validated by the engine's own option table), start / stop / restart, and see health, metric charts and logs.

## Download weights

On first launch, select **Choose a model** to preview a download or **Next** to find files already
on the server. Later, use **Models → Download weights**. If a profile is missing files from a known
bundle, its **Download** or **Resume** button opens that bundle directly.
On an empty installation, setup suggests the first bundle that fits, normally Qwen4. If files
already exist, setup offers to resume an incomplete download or verify a complete bundle first.

Check the source, destination, remaining download and available disk space. **Download** in the
dialog starts the transfer. The percentage on **Models** stays visible while you use other pages.
You can close the browser. **Cancel download** keeps partial files for **Resume**, even across
Web UI restarts.

The download dialog has three tabs: **Presets** (the bundled catalog), **HF Collections**, and
**Direct repo**. To browse the [FAF collection](https://huggingface.co/collections/Cheblan/faf-quantizations),
open **HF Collections** and choose **Load collection** (you can also paste and save another public
collection link from `huggingface.co` or `hf.co`). Loading a collection fetches the list directly from
the Hub with no credentials. Each model links to its repository: **Select** opens catalog matches in
**Presets**, while **Inspect** queries the backend for available `.faf` packs so you can pick a
**Weights pack** and choose **Download pack**. To fetch a repository or file URL directly, open
**Direct repo**, enter `owner/repo` or a Hugging Face URL, choose **Inspect files**, and then
**Download pack**. Other repositories may require different files or engine support, and **Presets**
remains usable if a collection is unavailable.

Use **Verify files** to check a complete local bundle without network requests or file changes.
The server remembers successful checks until it restarts or detects a change in file identity,
size or modification time. **Verify files again** rereads the contents.
After a successful download or check, **Start** is available if the engine is stopped and exactly one
matching profile is ready. If several profiles use the same weights, choose one in **Models**.
If none matches, choose **New profile** to start from the template. Downloads never start or switch
the engine automatically.

On a fresh install, the supervisor waits for a manual start if the profile points to a missing
absolute weights path. The control socket stays available while you download the model.
Before switching a running engine, the panel checks the target files as the engine user when
the supervisor supports it. Missing or inaccessible files leave the current session running.

Each [bundle](internal/models/models.json) resolves Hugging Face metadata dynamically, including the
tokenizer, vision tower and any n-gram table. Qwen also needs `config.json` and
`preprocessor_config.json` next to the tokenizer for vision. The downloader runs one bundle at
a time (with 4-stream parallel `Range` transfers for large files and automatic retry), checks
free space and verifies each file before making it visible. Partial `.part` files are shared
with `faf` CLI/TUI and `install.sh`, so a transfer started in one can be resumed in another.
Existing files are never replaced. Move a conflicting file aside before retrying. The target
filesystem must support hard links.

Deleting a profile in **Models** lets you remove **Profile only**, **Weights only**, or
**Profile + weights**. Unlinked model folders and interrupted `.part` downloads appear under
**Unlinked & partial model folders** (`/api/models/disk`) and can be deleted directly from the
panel. Deletions are strictly confined to `--models-dir` and refuse active downloads, symlinks,
`prompt-cache`, and weights used by a running profile.

At startup the Web UI checks the saved `thinkingcap-qwen4-35b-a3b` profile, then the seed if the profile
is absent. In the bundled catalog, the default Qwen4 pack is Speedy (`weights_speedy.faf`), with
`weights_near_native.faf` (Near-Native, Q8) listed under `alternatives`. Users who need Classic (2.3.0,
`weights.faf`) can use the **Direct repo** tab or download it manually. Use a v6-compatible engine for
Speedy and Near-Native. Restart the Web UI after changing paths.

## LoRA browser

In **Settings → Quick Settings → Model & Adapter**, click **Browse** next to **LoRA adapter** (`lora`) to inspect local PEFT adapters or search Hugging Face for compatible adapters.

- Downloads and deletions are strictly confined to `<models-dir>/loras/` (using the `--models-dir` passed to `faf-webui`).
- Additional folders added under **Settings → Scan folders** (`scan_dirs`) are scanned **read-only** for existing adapters.
- Changing `lora` or `lora-scale` applies on the next engine restart; see [Configuration §7](../docs/CONFIGURATION.md#7-peft-lora---lora----lora-scale-deprecated-aliases---lm-head-lora----lm-head-lora-scale).

The destination is the server's `--models-dir` (default `/models`). **Settings → Scan folders**
controls discovery only. New profiles use this directory for their stock model and cache paths.
Older profiles keep their original paths.
With the installer or Compose, the panel sees `/models` inside the service. On the host the
same files live under the directory you selected at installation or mounted into the container.

- **Standalone** — create the directory first. The web UI needs write access and the engine needs
  read access. Pass the same absolute path to `--models-dir`.
- **Compose or up.sh** — the host model directory is mounted read-write at `/models`.
  Set `FAF_WEBUI_MODELS_MODE=ro` before creating the containers for a read-only Web UI mount.
- **Native packages** — the installer prepares the catalog folders when you include the Web UI.
  For a manual package install, create a dedicated `/models`, allow the Web UI to create folders there,
  and allow that path through the service sandbox. Keep the control panel on a trusted network.

```bash
sudo mkdir -p /models
sudo setfacl -m u:faf:rx,u:faf-webui:rwx /models
sudo mkdir -p /etc/systemd/system/faf-webui.service.d
printf '[Service]\nReadWritePaths=/models\n' | sudo tee /etc/systemd/system/faf-webui.service.d/downloads.conf
sudo systemctl daemon-reload
sudo systemctl restart faf-webui.service
```

If a catalog folder already exists, grant the Web UI write access to that specific folder too.
See [deployment](../docs/DEPLOYMENT.md) for engine and prompt-cache permissions.

Supported engine runtimes (`--runtime`):
- `auto` (default): detects supervisor socket (`/run/faf/control.sock`), Podman socket, Docker socket, or user `systemd`.
- `supervisor`: controls `faf-server` directly through `faf-supervisor` over a local Unix socket (no Docker or systemd required).
- `podman`: controls the engine container through the Podman API unix socket.
- `docker`: controls the engine container through the Docker API unix socket.
- `systemd-user` / `systemd`: controls a bare-metal `faf-server.service` unit via `systemctl` and `journalctl`.

### Launch paths at a glance

| Launch path | Engine (`5300`) default bind | Web UI (`5380`) default bind | Control mechanism | Best for |
| --- | --- | --- | --- | --- |
| `webui/up.sh --runtime podman\|docker` | `0.0.0.0:5300` (profile default, `--network host`) | `0.0.0.0:5380` (`--host 0.0.0.0`, `--network host`) | Podman / Docker API socket | Existing container users who want `up.sh` to manage containers |
| `compose.yaml` (`podman compose up -d`) | `0.0.0.0:5300` (`5300:5300`) | `127.0.0.1:5380` (`127.0.0.1:5380:5380`) | `faf-supervisor` over `/run/faf/control.sock` | Turnkey containers with no container socket exposed to Web UI |
| Standalone `faf-supervisor` + `faf-webui` | `0.0.0.0:5300` (profile default) | `0.0.0.0:5380` in example (`--host 127.0.0.1` for local/SSH) | `faf-supervisor` over Unix socket | Source builds without Docker or systemd |
| `systemd-user` (`deploy/*.service`) | `0.0.0.0:5300` (profile default) | `0.0.0.0:5380` (`--host 0.0.0.0`) | `systemctl --user` + `journalctl --user` | Native source builds managed by user systemd |

## Run with Podman (rootless)

```sh
systemctl --user enable --now podman.socket
webui/up.sh --runtime podman    # MODELS_DIR=/models  PROFILES_DIR=~/.config/faf/profiles
```

## Run with Docker

```sh
sudo systemctl enable --now docker
webui/up.sh --runtime docker    # MODELS_DIR=/models  PROFILES_DIR=~/.config/faf/profiles
```

In Docker mode, `up.sh` passes the host `video`/`render` GIDs to the engine container and runs `faf-webui`
under your UID plus the Docker socket's GID so profile files stay owned by your user.

## Run standalone with `faf-supervisor` (no Docker, no systemd)

If you run `faf-server` straight from a `git pull` checkout without containers or systemd, `faf-supervisor` wraps the server behind a local Unix socket (5 endpoints: status, start, stop, restart, logs).

Build the checker, both Go binaries, and the frontend (re-run `cfgcheck` and `npm run build` after pulling updates so the WebUI option schema stays in sync with `faf-server`):

```sh
c++ -std=c++20 -O2 -I. webui/cfgcheck.cpp serve/server_config.cpp -o webui/bin/cfgcheck
(cd webui && go build -o bin/faf-webui . && go build -o bin/faf-supervisor ./cmd/supervisor)
(cd webui/frontend && npm ci && npm run build)
```

Start both processes (e.g. in tmux or two terminals):

```sh
mkdir -p ~/.config/faf/profiles /tmp/faf-run

./webui/bin/faf-supervisor \
  --server ./build/prod/faf-server \
  --config ~/.config/faf/profiles/.active.conf \
  --socket /tmp/faf-run/control.sock
```

```sh
./webui/bin/faf-webui \
  --runtime supervisor \
  --socket /tmp/faf-run/control.sock \
  --profiles ~/.config/faf/profiles \
  --models-dir /models \
  --checker ./webui/bin/cfgcheck \
  --static ./webui/frontend/dist \
  --docs ./docs/CONFIGURATION.md \
  --seed ./deploy \
  --host 0.0.0.0 --port 5380
```

Open `http://localhost:5380/` on the host or `http://<server-ip>:5380/` on a trusted LAN.
Pass `--models-dir` to match your writable model directory (default `/models`; downloads and LoRA management write under it).
Pass `--host 127.0.0.1` for local access or SSH forwarding only. Pass `--autostart=false`
to `faf-supervisor` to keep the engine stopped until you start a profile.

## Run natively with systemd (no containers)

Build `faf-webui` (linked against the host libc unless you explicitly pass `CGO_ENABLED=0`), `cfgcheck`, and the frontend once on the inference box (`faf-supervisor` is optional and only needed for standalone/container supervisor setups):

```sh
c++ -std=c++20 -O2 -I. webui/cfgcheck.cpp serve/server_config.cpp -o webui/bin/cfgcheck
(cd webui && go build -o bin/faf-webui .)
(cd webui/frontend && npm ci && npm run build)
```

`deploy/faf-server.service` starts `faf-server` with `--config %h/.config/faf/profiles/.active.conf` (no hardcoded `--weights` override) so Web UI and `faf` profile switching apply cleanly on restart. Install and enable both user units (or use `--runtime systemd` for system-wide units):

```sh
mkdir -p ~/.config/systemd/user
cp deploy/faf-server.service deploy/faf-webui.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now faf-server.service faf-webui.service
```

## Web UI network

The native packages and user unit start with `--host 0.0.0.0 --port 5380`. The panel has no
password. Restrict access to trusted devices before starting it. A confirmed address in
`state.json` (or legacy `.webui.json`) in the profiles directory takes precedence over the startup flags.

1. Open **Settings → Web UI network**. The engine's API address belongs to its profile.
2. Enter an IP address or `localhost` and a port from 1 to 65535. Choosing an interface fills in
   one of its current IPs. The saved IP stays fixed if DHCP changes. **Use defaults** fills in
   the startup values.
3. Choose **Test address** and **Open new address**. In the new tab, choose **Keep this address**
   within 30 seconds. The test listener serves only the confirmation page. The server keeps
   the previous settings if you cancel, lose the connection or close the browser.

If the old address already covers the new IP on the same port, confirm a free port first,
then test the original port again. Each test has its own 30-second window. If the second test
expires, the first confirmed port remains active. A failed bind leaves the current panel running.

**SSH and proxies.** Forward the new port before testing. If the browser uses a different port,
append the one-time **Confirmation path** to your new forwarded URL. For example, when forwarding
local port 15381 to server port 5381, open `http://localhost:15381` followed by that path.
Keep the original tunnel open until you confirm. The panel does not change your firewall or tunnels.

**Compose and containers.** Listener controls are locked inside containers because the listed interfaces belong to the container namespace. To change the host address or published port, edit the port mapping or environment in [compose.yaml](../compose.yaml) (or your container run flags) and recreate the Web UI container.

## What is where

- Profiles are `PROFILES_DIR/<name>.conf`; an empty directory is seeded from `deploy/`. Every save keeps
  `<name>.conf.bak`.
- The engine always reads `PROFILES_DIR/.active.conf`, a copy of the profile named in `.active`, made at each
  start, restart and switch. So an edit applies on the next restart, and `podman start` / `docker start` / `systemctl start`
  runs what ran last.
- In container mode, paths in a profile are paths inside the container: weights must be under `/models` (`MODELS_DIR`).
- Chart history is the engine's `/metrics` sampled every 5 s and kept for 6 hours in memory only: it is empty after
  the web UI restarts.

## Security

**There is no password.** Anyone who can reach port 5380 can initiate large downloads, read and change the profiles (including `api-key`),
read the engine's logs, and start or stop the engine. In container mode the web UI holds the Podman/Docker API socket,
which is equivalent to host shell access for that user. Keep port 5380 on a trusted LAN and firewall it from
everything else. The default Compose mapping publishes the panel on the host's loopback interface.
The native units and `up.sh` listen on the host network.

What is checked protects against web pages open in a LAN user's browser, not against people on the network: the
`Host` header must be an IP address, `localhost`, this machine's name or `*.local` (DNS rebinding); changes need
`Content-Type: application/json` and a matching `Origin` (CSRF). Container/unit names come only from the command
line, profile names are restricted, and request bodies are limited to 1 MB.

## Develop

Go 1.27, standard library only. No GPU or container daemon needed:

```sh
cd webui
go test -race ./...          # compiles cfgcheck.cpp with the local C++ compiler (or set FAF_CFGCHECK)
```

`testdata/help.txt` is the expected `cfgcheck --help`; update it when the engine's options change.
