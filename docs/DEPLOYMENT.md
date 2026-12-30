# Deployment & Permissions (systemd / packages)

## Debian 13 (amd64)

Use a release built with the Debian 13 sysroot. The original **2.3.0** engine package imports `sqrtf@GLIBC_2.43` and cannot run with Debian 13's glibc 2.41. Upgrade the package, build from source or use the container. Keep the system glibc supplied by Debian.

The server and `transcode_ngram_table` need **HIP 7** (`libamdhip64.so.7`). Debian 13's `libamdhip64-5` provides a different ABI. If needed, configure [AMD's Debian 13 repository for ROCm 7.2.4](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.2.4/install/install-methods/package-manager/package-manager-debian.html) and install `hip-runtime-amd`. With a parallel or runfile installation, make sure the runtime is visible to the systemd service as well as your shell.

From a directory containing one release, install the engine and optionally the Web UI. Check for missing libraries and unresolved symbols before downloading weights.

```bash
sudo apt install ./faf_*_amd64.deb
sudo apt install ./faf-webui_*_amd64.deb  # optional
sudo -u faf ldd -r /usr/bin/faf-server
sudo -u faf faf-server --config /etc/faf/faf-server.conf --print-config
```

The configuration check needs no weights. The engine still targets Zen 5 and AMD Strix Halo (`gfx1151`). Loading a model requires the AMD GPU driver and access to `/dev/kfd` and a render node.

## Web UI access

The packaged Web UI listens on `0.0.0.0:5380` by default. A saved address in `/var/lib/faf/profiles/state.json` (or legacy `.webui.json`) takes precedence. The panel has no password. Restrict access to trusted devices before starting it. Use `http://localhost:5380/` on the host or `http://<server-ip>:5380/` on your LAN. You can start the panel before the supervisor and connect to the engine once `faf-server.service` starts.

## Service accounts

The systemd packaging runs two separate unprivileged accounts (`packaging/systemd/faf.sysusers`):

- **`faf`** (group `faf`, supplementary groups `render`, `video`) — runs `faf-supervisor` and `faf-server`.
- **`faf-webui`** (group `faf`) — runs `faf-webui`, reads model directories, writes profiles under `/var/lib/faf/profiles` (mode `0660`, dir `2770` setgid), validates edits with `cfgcheck` (the standalone C++ config-checker binary built from the engine's option table), and talks to the supervisor over `/run/faf/control.sock`.
- **Interactive / CLI users:** `install.sh` adds the invoking non-root user to group `faf` (re-login or run `newgrp faf`). For manual package installs, run `sudo usermod -aG faf "$USER" && newgrp faf` to run `faf` (CLI/TUI) without `sudo`.

## 1. Model access

### Installer-managed services

The release installer (`install.sh`) creates directories for the three supported model packs and a separate `prompt-cache` directory. It grants the engine write access to the cache. The download account (`faf-webui`) can write the selected bundle, or all three bundle directories when you install the control panel.

When you choose a custom path, a systemd drop-in binds that host directory to `/models` inside the services. Keep service profiles and the Web UI scan folder rooted at `/models`. Check the effective unit with `systemctl cat faf-server`. If you copy in private files, grant both accounts read access to those files.

### Manually installed packages

Use the bundled `faf-allow` helper to configure ACLs and systemd drop-ins. By default it grants `rX` for `faf` and `rwX` for `faf-webui` on the models directory (plus `ReadWritePaths` on `faf-webui.service` so Web UI model downloads work under `ProtectSystem=strict`, a systemd sandbox that mounts OS directories read-only except listed writable paths), and `rwX` for `faf` on `prompt-cache`. Pass `--read-only` to keep the model library read-only for `faf-webui`. For paths under `/home` or `/root`, it also sets `ProtectHome=read-only` (a systemd option that hides `/home` and `/root` by default, or exposes them read-only when set to `read-only`).

The default `faf-webui.service` unit includes `ReadWritePaths=/var/lib/faf/profiles -/models`, so `/models` is writable once ACLs are granted. For custom paths without `install.sh`, either bind-mount your directory onto `/models` (`BindPaths="/path/to/models":/models` in drop-ins for both services) or point `--models-dir` at it.

```bash
sudo faf-allow /path/to/models --cache-dir /path/to/models/prompt-cache
# without a disk prompt-cache:
sudo faf-allow /path/to/models --no-cache
# read-only model library (disables Web UI downloads):
sudo faf-allow /path/to/models --read-only
```

`daemon-reload` and `try-restart` only run when drop-in contents actually change.

## 2. Manual read-only model directories

For inference and scanning, grant both services read access without changing ownership.

```bash
sudo setfacl -R -m u:faf:rX,u:faf-webui:rX /path/to/models
```

Small per-model sidecar caches (`<weights_basename>.pca_r1024.bin`, ~6 MiB, and `<weights_basename>.mtp_calib_cache.json`) are stored under `<weights_dir>/calibration/` when writable (legacy shared `draft2s_pca_r1024.bin` and `mtp_calib_cache.json` are still checked read-only for compatibility). When the weights directory is read-only, `faf-server` automatically stores and reloads them in `$CACHE_DIRECTORY` (`/var/cache/faf` via `CacheDirectory=faf`, or `$XDG_CACHE_HOME/faf`) keyed by the weights path hash — so `.faf` directories can stay strictly read-only, and multiple models sharing a single flat directory never collide. If a required Act-PCA (activation principal component analysis basis used by the screened vocabulary heads) cache is missing/stale and neither location is writable, `faf-server` fails fast before loading model weights.

## 3. Disk `prompt-cache` options

Because `prompt-cache` can reach tens of GiB (default `prompt-cache-gib = 128`), it is **not** moved into `/var/lib/faf` (which may sit on a small system SSD). All models can share one `prompt-cache-dir` (disk files use `O_DIRECT`, unbuffered direct I/O that bypasses the Linux page cache so large snapshots do not evict live memory): each state fingerprint gets its own `<backend>-<pack>-<hash>/` subdirectory, and older files from other models (or legacy root `*.pcache` files) are evicted oldest-first only when combined usage hits `prompt-cache-gib` or `prompt-cache-disk-free-gib`. `faf-server.service` uses `ProtectSystem=full` (OS `/usr` and `/etc` read-only, while `/models` and `/mnt/...` stay writable), so standard `chown`/`setfacl` works on `/models` and `/mnt/...` without extra `ReadWritePaths=`. Pick one of:

1. **Same NVMe as models (default `<models_dir>/prompt-cache`):**
   ```bash
   sudo mkdir -p /models/prompt-cache
   sudo chown faf:faf /models/prompt-cache
   # or with ACLs:
   # sudo setfacl -R -m u:faf:rwX /models/prompt-cache
   # sudo setfacl -d -m u:faf:rwX /models/prompt-cache
   ```
2. **Separate dedicated NVMe (e.g. `/mnt/cache/faf`):**
   ```bash
   sudo mkdir -p /mnt/cache/faf
   sudo chown faf:faf /mnt/cache/faf
   ```
   and set in your profile config:
   ```ini
   prompt-cache-dir = /mnt/cache/faf
   ```
3. **No disk writes:**
   ```ini
   prompt-cache = ram   # or off
   ```

## 4. Models stored under `/home/<user>`

`faf-webui.service` enables `ProtectHome=yes`. For manually configured paths under `/home/<user>`, add a drop-in override with `ProtectHome=read-only` to **both** services (`faf-server.service` and `faf-webui.service`) and grant traverse (`+x`) on the home directory. Run the commands below as the user who owns that directory. Use a separate writable disk cache outside the home directory or specify a `ReadWritePaths` exception for the cache in the server unit.

```bash
sudo systemctl edit faf-server.service faf-webui.service
```

```ini
[Service]
ProtectHome=read-only
```

```bash
sudo setfacl -m u:faf:x,u:faf-webui:x "$HOME"
sudo systemctl daemon-reload
sudo systemctl restart faf-server.service faf-webui.service
```

## 5. Podman / Compose (`compose.yaml`)

Set `FAF_MODELS_DIR` to the host directory containing all your models.

```bash
FAF_MODELS_DIR=/path/to/your/models podman compose up -d
```

The Web UI identifies models by their `.faf` headers and skips unrelated weights such as `.gguf` files. On SELinux hosts, use a shared label (`,z`) for a dedicated models directory mounted by both containers.

