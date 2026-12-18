# Deployment & Permissions (systemd / packages)

The systemd packaging runs two separate unprivileged accounts (`packaging/systemd/fastasfuck.sysusers`):

- **`fastasfuck`** (group `fastasfuck`, supplementary groups `render`, `video`) — runs `fastasfuck-supervisor` and `fastasfuck_server`.
- **`fastasfuck-webui`** (group `fastasfuck`) — runs `fastasfuck-webui`, reads model directories, writes profiles under `/var/lib/fastasfuck/profiles`, and talks to the supervisor over `/run/fastasfuck/control.sock`.

## 1. Quick setup (systemd / package installs)

Use the bundled `fastasfuck-allow` helper to grant least-privilege ACLs (traverse-only `+x` on parents, `rX` on models, `rwX` on `prompt-cache`) and auto-configure `ProtectHome=read-only` + `ReadWritePaths` drop-ins when paths live under `/home/...`:

```bash
sudo fastasfuck-allow /path/to/models --cache-dir /path/to/models/prompt-cache
# or without a disk prompt-cache:
sudo fastasfuck-allow /path/to/models --no-cache
```

`daemon-reload` and `try-restart` only run when drop-in contents actually change.

## 2. Manual read-only model directories

Model weight directories only need read access for both services:

```bash
sudo chmod -R a+rX /models
```

Or without changing ownership, using POSIX ACLs:

```bash
sudo setfacl -R -m u:fastasfuck:rX,u:fastasfuck-webui:rX /path/to/models
```

Small per-model sidecar caches (`draft2s_pca_r512.bin` / `<weights>.pca_r512.bin`, ~3 MiB, and `mtp_calib_cache.json`) are read from next to `weights.faf` if present. When the weights directory is read-only, `fastasfuck_server` automatically stores and reloads them in `$CACHE_DIRECTORY` (`/var/cache/fastasfuck` via `CacheDirectory=fastasfuck`, or `$XDG_CACHE_HOME/fastasfuck`) keyed by the weights path hash — so `.faf` directories can stay strictly read-only.

## 2. Disk `prompt-cache` options

Because `prompt-cache` can reach tens of GiB (default `prompt-cache-gib = 128`), it is **not** moved into `/var/lib/fastasfuck` (which may sit on a small system SSD). `fastasfuck-server.service` uses `ProtectSystem=full`, so standard `chown`/`setfacl` works on `/models` and `/mnt/...` without extra `ReadWritePaths=`. Pick one of:

1. **Same NVMe as models (default `<models_dir>/prompt-cache`):**
   ```bash
   sudo mkdir -p /models/prompt-cache
   sudo chown fastasfuck:fastasfuck /models/prompt-cache
   # or with ACLs:
   # sudo setfacl -R -m u:fastasfuck:rwX /models/prompt-cache
   # sudo setfacl -d -m u:fastasfuck:rwX /models/prompt-cache
   ```
2. **Separate dedicated NVMe (e.g. `/mnt/cache/faf`):**
   ```bash
   sudo mkdir -p /mnt/cache/faf
   sudo chown fastasfuck:fastasfuck /mnt/cache/faf
   ```
   and set in your profile config:
   ```ini
   prompt-cache-dir = /mnt/cache/faf
   ```
3. **No disk writes:**
   ```ini
   prompt-cache = ram   # or off
   ```

## 3. Models stored under `/home/<user>`

`fastasfuck-webui.service` enables `ProtectHome=yes`. If your models live inside `/home/<user>`, add a drop-in override with `ProtectHome=read-only` to **both** services (`fastasfuck-server.service` and `fastasfuck-webui.service`) and grant traverse (`+x`) on the home directory:

```bash
sudo systemctl edit fastasfuck-server.service fastasfuck-webui.service
```

```ini
[Service]
ProtectHome=read-only
```

```bash
sudo setfacl -m u:fastasfuck:x,u:fastasfuck-webui:x /home/<user>
sudo systemctl daemon-reload
sudo systemctl restart fastasfuck-server.service fastasfuck-webui.service
```

## 4. Podman / Compose (`compose.yaml`)

Point `FAF_MODELS_DIR` at your whole top-level models directory — you do not need to isolate `.faf` models into a separate folder or mount each model individually:

```bash
FAF_MODELS_DIR=/path/to/your/models podman compose up -d
```

The WebUI scanner ignores non-`.faf` files (including `.gguf`, safetensors, etc.) and only reads the small `.faf` header metadata block, so mounting a mixed directory adds no disk scan overhead. On SELinux hosts (Fedora/RHEL), append `:Z` to the bind mounts in `compose.yaml` if needed.

