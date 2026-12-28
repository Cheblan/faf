# Deployment & Permissions (systemd / packages)

The systemd packaging runs two separate unprivileged accounts (`packaging/systemd/faf.sysusers`):

- **`faf`** (group `faf`, supplementary groups `render`, `video`) — runs `faf-supervisor` and `faf-server`.
- **`faf-webui`** (group `faf`) — runs `faf-webui`, reads model directories, writes profiles under `/var/lib/faf/profiles`, and talks to the supervisor over `/run/faf/control.sock`.

## 1. Model access

### Installer-managed services

The release installer (`install.sh`) creates directories for the three supported model packs and a separate `prompt-cache` directory. It grants the engine write access to the cache. The download account (`faf-webui`) can write the selected bundle, or all three bundle directories when you install the control panel.

When you choose a custom path, a systemd drop-in binds that host directory to `/models` inside the services. Keep service profiles and the Web UI scan folder rooted at `/models`. Check the effective unit with `systemctl cat faf-server`. If you copy in private files, grant both accounts read access to those files.

### Manually installed packages

Use the bundled `faf-allow` helper for a read-only model library. It grants `rX` on parent directories and models, plus `rwX` for the engine on `prompt-cache`. For paths under `/home`, it configures systemd drop-ins. Applying this helper to an installer-managed tree can reset the Web UI's write ACLs.

```bash
sudo faf-allow /path/to/models --cache-dir /path/to/models/prompt-cache
# or without a disk prompt-cache:
sudo faf-allow /path/to/models --no-cache
```

`daemon-reload` and `try-restart` only run when drop-in contents actually change.

## 2. Manual read-only model directories

For inference and scanning, grant both services read access without changing ownership.

```bash
sudo setfacl -R -m u:faf:rX,u:faf-webui:rX /path/to/models
```

Small per-model sidecar caches (`draft2s_pca_r1024.bin` / `<weights>.pca_r1024.bin`, ~6 MiB, and `mtp_calib_cache.json`) are read from next to `weights.faf` if present. When the weights directory is read-only, `faf-server` automatically stores and reloads them in `$CACHE_DIRECTORY` (`/var/cache/faf` via `CacheDirectory=faf`, or `$XDG_CACHE_HOME/faf`) keyed by the weights path hash — so `.faf` directories can stay strictly read-only.

## 3. Disk `prompt-cache` options

Because `prompt-cache` can reach tens of GiB (default `prompt-cache-gib = 128`), it is **not** moved into `/var/lib/faf` (which may sit on a small system SSD). `faf-server.service` uses `ProtectSystem=full`, so standard `chown`/`setfacl` works on `/models` and `/mnt/...` without extra `ReadWritePaths=`. Pick one of:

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

