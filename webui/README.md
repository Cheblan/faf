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

To browse the [FAF collection](https://huggingface.co/collections/Cheblan/faf-quantizations),
open **Hugging Face collections** and choose **Load collection**. You can paste another public
collection link from `huggingface.co` or `hf.co`. Only this action contacts the Hub to list models.
The browser sends no credentials. Each model links to its repository. **Select** opens the
download preview only for exact matches in the bundled catalog. Other repositories may require
different files or engine support. You can still use the catalog if the collection is unavailable.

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

Each [bundle](models.json) pins a Hugging Face revision and SHA-256 for every file, including the
tokenizer, vision tower and any n-gram table. Qwen also needs `config.json` and
`preprocessor_config.json` next to the tokenizer for vision. The server downloads one bundle at
a time, checks free space and verifies each file before making it visible. Existing files are
never replaced. Move a conflicting file aside before retrying. The target filesystem must
support hard links.

At startup the Web UI checks the saved `qwen4-35b-a3b` profile, then the seed if the profile
is absent. In the stock Qwen4 folder, `weights.faf` selects Classic (2.3.0) and
`weights_near_native.faf` selects Near-Native (Q8). The default is Speedy (`weights_speedy.faf`).
Use a v6-compatible engine for the two newer packs. Restart the Web UI after changing paths.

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

## Model commands

These commands are newer than release `2.3.0`. They ship in the `faf-webui` image and are unavailable in the `faf` engine image. They run without a panel or GPU.

```sh
faf-webui models list
faf-webui models pull mistral5-nano --models-dir /models
faf-webui models verify thinkingcap-qwen4-35b-a3b --weights weights_near_native.faf --dir /mnt/usb/qwen4
podman run --rm -v /path/to/models:/models ghcr.io/cheblan/faf-webui models pull mistral5-nano
```

`list` shows the offline catalog, with default weights first. For `pull` and `verify`, use a catalog ID or a public Hugging Face `owner/repo`. Choose a bundle root with `--models-dir` (default `/models`) or the exact file directory with `--dir`. Both commands fetch current hashes from Hugging Face. `verify` works on read-only media. `pull` checks existing files and resumes interrupted downloads.

Results go to stdout and progress and errors to stderr. Exit codes are `0` for success, `1` for failure, missing files, mismatch or interruption, and `2` for invalid usage or an unknown model. `verify` reports `ERROR` for unreadable files and prints the reason to stderr. A file marked `no hash published` passes the size check only.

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
  --checker ./webui/bin/cfgcheck \
  --static ./webui/frontend/dist \
  --docs ./docs/CONFIGURATION.md \
  --seed ./deploy \
  --host 0.0.0.0 --port 5380
```

Open `http://localhost:5380/` on the host or `http://<server-ip>:5380/` on a trusted LAN.
Pass `--host 127.0.0.1` for local access or SSH forwarding only. Pass `--autostart=false`
to `faf-supervisor` to keep the engine stopped until you start a profile.

## Run natively with systemd (no containers)

Build the static Go binary, `cfgcheck`, and the frontend once on the inference box:

```sh
c++ -std=c++20 -O2 -I. webui/cfgcheck.cpp serve/server_config.cpp -o webui/bin/cfgcheck
(cd webui && go build -o bin/faf-webui .)
(cd webui/frontend && npm ci && npm run build)
```

Point your `faf-server.service` unit at `~/.config/faf/profiles/.active.conf`, then install and enable
`deploy/faf-webui.service` as a user unit (or use `--runtime systemd` for a system-wide unit):

```sh
mkdir -p ~/.config/systemd/user
cp deploy/faf-webui.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now faf-webui.service
```

## Web UI network

The native packages and user unit start with `--host 0.0.0.0 --port 5380`. The panel has no
password. Restrict access to trusted devices before starting it. A confirmed address in
`.webui.json` in the profiles directory takes precedence over the startup flags.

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

**Compose.** The listed interfaces belong to the container. To change only the host address or
external port, edit the host mapping in [compose.yaml](../compose.yaml) and recreate the Web UI
container. Changing the internal listener does not update the published ports.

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
