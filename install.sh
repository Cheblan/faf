#!/usr/bin/env bash
# Keep execution inside one complete command when piped to bash.
{
set -euo pipefail
die() { printf 'faf: %s\n' "$*" >&2; exit 1; }
usage() {
    cat <<'HELP'
Install the latest stable faf release for x86-64 Linux (AMD Strix Halo).
Usage: bash install.sh [options]
  --version X.Y.Z      Pin a release
  --models-dir PATH    Dedicated model directory (default /models)
  --webui              Include the browser control panel
  --no-webui           Install only the engine
  --model ID           Download a model bundle (default none)
                       thinkingcap-qwen4-35b-a3b | thinkingcap-qwen3.8-flash-next | mistral5-nano
  --repo OWNER/REPO    Download any public Hugging Face .faf repository
  --weights FILE.faf   Select a specific .faf weights file inside the repo
  --download-only      Verify or resume --model/--repo on an existing install.
                       Repeat --models-dir for a custom directory.
  -y, --yes            Skip prompts (engine only unless --webui is set)
  --dry-run            Check GPU devices and model space without downloads or sudo
  -h, --help           Show this help
HELP
}

# Built-in Hugging Face repository mappings (no hardcoded SHA-256 pins).
# File revisions, sizes and LFS SHA-256 digests are resolved live from the HF API.
ids=(thinkingcap-qwen4-35b-a3b thinkingcap-qwen3.8-flash-next mistral5-nano)
hf_api_base=${FAF_HF_API_BASE:-https://huggingface.co}
hf_dl_base=${FAF_HF_DOWNLOAD_BASE:-https://huggingface.co}
hf_resolved=0
hf_dry_skip=0

bundle_meta() {
    case "$1" in
        thinkingcap-qwen4-35b-a3b)
            repo=Cheblan/ThinkingCap-Qwen4-35B-A3B-faf
            dir=ThinkingCap-Qwen4-35B-A3B-faf
            local w=${2:-weights_speedy.faf}
            case "$w" in
                weights.faf|weights_speedy.faf|weights_near_native.faf) ;;
                *) die "unsupported Qwen4 weights $w" ;;
            esac
            wanted_files="tokenizer.json config.json preprocessor_config.json vision.faf ngram.table $w" ;;
        thinkingcap-qwen3.8-flash-next)
            repo=Cheblan/ThinkingCap-Qwen3.8-Flash-Next-faf
            dir=Thinking-Cap-Qwen-3.8-FN-faf
            wanted_files="tokenizer.json config.json preprocessor_config.json vision.faf ngram.table ${2:-weights.faf}" ;;
        mistral5-nano)
            repo=Cheblan/NemoChonk-Nano-95B-A7B-Preview-faf
            dir=NemoChonk-Nano-95B-A7B-Preview-faf
            wanted_files="tekken.json vision.faf ${2:-weights_speedy_ht4.faf}" ;;
        custom)
            [[ $custom_repo =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$ ]] ||
                die "invalid Hugging Face repo $custom_repo"
            repo=$custom_repo
            dir=${custom_repo#*/}
            wanted_files="__auto__ ${2:-}" ;;
        *) die "unknown model $1 (see --help)" ;;
    esac
}

resolve_hf_bundle() {
    command -v python3 >/dev/null || die "python3 is required to resolve Hugging Face metadata"
    local out
    out=$(python3 - "$hf_api_base" "$hf_dl_base" "$repo" "$wanted_files" <<'PYEOF'
import json, sys, urllib.request
api_base, dl_base, repo, wanted_raw = sys.argv[1].rstrip("/"), sys.argv[2].rstrip("/"), sys.argv[3], sys.argv[4].split()
companions = ("tokenizer.json", "tekken.json", "config.json", "preprocessor_config.json", "vision.faf", "ngram.table")
url = f"{api_base}/api/models/{repo}?blobs=true"
req = urllib.request.Request(url, headers={"Accept": "application/json"})
with urllib.request.urlopen(req, timeout=20) as resp:
    data = json.load(resp)
sha = data.get("sha") or "main"
siblings = {}
for s in data.get("siblings") or []:
    name = s.get("rfilename") or ""
    if not name or "/" in name or name.startswith("."):
        continue
    siblings[name] = s
if wanted_raw and wanted_raw[0] == "__auto__":
    req_w = wanted_raw[1] if len(wanted_raw) > 1 else ""
    if req_w:
        if req_w not in siblings or not req_w.endswith(".faf") or req_w == "vision.faf":
            sys.exit(f"weights file {req_w!r} not found in {repo}")
        w = req_w
    else:
        cands = sorted(
            (n for n in siblings if n.endswith(".faf") and n != "vision.faf"),
            key=lambda n: (0 if "speedy" in n.lower() else 1, n),
        )
        if not cands:
            sys.exit(f"no .faf weights files found in {repo}")
        w = cands[0]
    names = [c for c in companions if c in siblings] + [w]
else:
    names = wanted_raw
print(f"SOURCE {dl_base}/{repo}/resolve/{sha}")
print(f"REV {sha}")
for name in names:
    s = siblings.get(name)
    if s is None:
        sys.exit(f"file {name!r} not found in {repo}")
    size = int(s.get("size") or 0)
    lfs = (s.get("lfs") or {}).get("sha256") or "-"
    print(f"FILE {name} {size} {lfs}")
PYEOF
    ) || die "failed to resolve $repo from Hugging Face API"
    source=
    revision=
    files=
    local kind a b c
    while read -r kind a b c; do
        case "$kind" in
            SOURCE) source=$a ;;
            REV) revision=$a ;;
            FILE) files+="${files:+$'\n'}$a $b $c" ;;
        esac
    done <<< "$out"
    [[ -n $source && -n $files ]] || die "empty metadata returned for $repo"
    hf_resolved=1
}

bundle() {
    bundle_meta "$1" "${2:-}"
    if (( ! hf_dry_skip )); then
        resolve_hf_bundle
    fi
}

ask() {
    printf '%s ' "$1" >&2
    IFS= read -r answer </dev/tty || die "no terminal available, use --yes for unattended installs"
}

mount_config() {
    echo '[Service]'
    if [[ $models == /home/* ]]; then echo 'ProtectHome=read-only'; fi
    # The colon must be outside the quotes so systemd sees the destination.
    if [[ $models != /models ]]; then printf 'BindPaths="%s":/models\n' "$models"; fi
    if [[ $1 == faf-webui ]]; then echo 'ReadWritePaths=/models'; fi
}

# The saved profile survives package upgrades. Accept only the catalog
# paths, never a download URL or a destination supplied by a profile.
qwen4_profile() {
    "$@" /bin/bash -seu <<'QWEN4'
profile=/var/lib/faf/profiles/thinkingcap-qwen4-35b-a3b.conf
if [[ ! -e $profile && ! -L $profile ]]; then
    [[ ! -d /var/lib/faf || -x ${profile%/*} ]] || exit 1
    profile=/etc/faf/faf-server.thinkingcap-qwen4-35b-a3b.conf
fi
[[ -f $profile && ! -L $profile && -r $profile ]] || exit 1
awk '
    /^[[:space:]]*weights[[:space:]]*=/ {
        sub(/^[^=]*=[[:space:]]*/, "")
        sub(/[[:space:]]*(#.*)?$/, "")
        path = $0
    }
    END {
        if (path == "/models/ThinkingCap-Qwen4-35B-A3B-faf/weights.faf") print "weights.faf"
        else if (path == "/models/ThinkingCap-Qwen4-35B-A3B-faf/weights_speedy.faf") print "weights_speedy.faf"
        else if (path == "/models/ThinkingCap-Qwen4-35B-A3B-faf/weights_near_native.faf") print "weights_near_native.faf"
        else exit 1
    }
' "$profile"
QWEN4
}

confirm_qwen4() {
    local actual
    actual=$(qwen4_profile root runuser -u faf-webui -g faf --) ||
        die "check the Qwen4 profile. Expected weights.faf, weights_speedy.faf or weights_near_native.faf under /models/ThinkingCap-Qwen4-35B-A3B-faf"
    if [[ $actual != "$qwen4_file" ]]; then
        qwen4_file=$actual
        echo "The installed profile uses $qwen4_file. Checking disk space again."
        bundle "$model" "$qwen4_file"
        plan_model
    fi
}

# Estimate from file sizes only. The unprivileged downloader verifies every
# digest and rechecks available space on the actual destination before writing.
plan_model() {
    local target=$models/$dir parent file size hash tag partial have free total=0
    if (( download_only )) && [[ ! -d $target ]]; then
        die "missing model directory $target. Check the mount or run the full installer first"
    fi
    [[ ! -L $target && ( ! -e $target || -d $target ) ]] || die "expected a directory at $target"
    if [[ $model == thinkingcap-qwen4-35b-a3b && -z $qwen4_file ]]; then
        if ! qwen4_file=$(qwen4_profile); then
            qwen4_file=weights_speedy.faf
            if [[ $version == 2.1.[01] || $version == 2.[23].0 ]]; then
                qwen4_file=weights.faf
            fi
        fi
        echo "Estimated for $qwen4_file. The installed profile determines the download."
        bundle "$model" "$qwen4_file"
    fi
    parent=$target
    while [[ ! -d $parent ]]; do parent=${parent%/*}; parent=${parent:-/}; done
    if [[ ! -x $parent ]]; then
        echo "Cannot inspect $parent yet. Space will be checked as the download user." >&2
        return
    fi
    needed=0
    while read -r file size hash; do
        total=$((total + size))
        if [[ $hash != - && ${#hash} -ge 12 ]]; then tag=${hash:0:12}; else tag=${revision:0:12}; fi
        partial=$target/.$file.$tag.part
        have=0
        if [[ -e $target/$file || -L $target/$file ]]; then
            [[ -f $target/$file && ! -L $target/$file && ( $size == 0 || $(stat -c %s -- "$target/$file") == "$size" ) ]] ||
                die "unexpected file at $target/$file. Move it aside before retrying"
            have=$size
        elif [[ -e $partial || -L $partial ]]; then
            [[ -f $partial && ! -L $partial && $(stat -c %h -- "$partial") == 1 ]] ||
                die "unsafe partial file at $partial"
            have=$(stat -c %s -- "$partial")
            (( size == 0 || have <= size )) || die "oversized partial file at $partial"
        fi
        needed=$((needed + size - have))
    done <<< "$files"
    free=$(df -B1 --output=avail -- "$parent" | awk 'NR == 2 {print $1}')
    [[ $free =~ ^[0-9]+$ ]] || die "could not determine free space on $parent"
    awk -v total="$total" -v need="$needed" -v free="$free" '
    function size(n) {
        if (n >= 2^30) return sprintf("%.2f GiB", n/2^30)
        if (n >= 2^20) return sprintf("%.2f MiB", n/2^20)
        if (n >= 1024) return sprintf("%.2f KiB", n/1024)
        return n " B"
    }
    BEGIN {
        printf "Model: %s total, %s to download, %s free (allow extra for the prompt cache)\n",
            size(total), size(need), size(free)
    }'
    (( needed <= free )) || die "not enough space for $model. Free space in $models or choose a smaller model"
}

download_only=0
version=latest
models=
installed=/etc/systemd/system/faf-server.service.d/50-faf-install.conf
previous=/models
if [[ -f $installed ]]; then
    # Also recognize the old drop-in that quoted the entire mapping.
    path=$(sed -nE 's#^BindPaths="([^"]+)(:/models"|":/models)$#\1#p' "$installed")
    previous=${path:-/models}
fi
webui=
model=
custom_repo=
custom_weights=
hf_dry_skip=0
yes=0
dry=0
while (($#)); do
    case "$1" in
        --version|--models-dir|--model|--repo|--weights)
            [[ -n ${2:-} && $2 != -* ]] || die "$1 needs a value"
            case "$1" in
                --version) version=$2 ;;
                --models-dir) models=$2 ;;
                --model)
                    case "$2" in
                        qwen4-35b-a3b) model=thinkingcap-qwen4-35b-a3b ;;
                        qwen3.8-flash-next) model=thinkingcap-qwen3.8-flash-next ;;
                        *) model=$2 ;;
                    esac ;;
                --repo) custom_repo=$2; model=custom ;;
                --weights) custom_weights=$2 ;;
            esac
            shift ;;
        --webui) webui=yes ;;
        --no-webui) webui=no ;;
        --yes|-y) yes=1 ;;
        --dry-run) dry=1 ;;
        --download-only) download_only=1 ;;
        --help|-h) usage; exit 0 ;;
        *) die "unknown option $1 (see --help)" ;;
    esac
    shift
done
[[ $version == latest || $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "expected a release such as 2.3.0"
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || die "requires x86-64 Linux and AMD Strix Halo (gfx1151)"
if (( download_only )); then
    [[ -n $model && $model != none ]] || die "--download-only requires --model ID"
    [[ -z $webui && $version == latest ]] || die "--download-only cannot change packages. Omit --version, --webui and --no-webui"
    [[ -f $installed && ! -L $installed && -x /usr/bin/faf-server ]] ||
        die "--download-only requires an existing installation made by this installer"
    [[ $previous == /models || -n $models ]] || die "repeat --models-dir \"$previous\" to use the installed directory"
elif command -v pacman >/dev/null; then
    manager=pacman
elif command -v dnf >/dev/null; then
    manager=dnf
elif command -v apt >/dev/null; then
    manager=apt
else
    die "supported package managers are apt, dnf and pacman"
fi

if (( !yes && !dry && !download_only )); then
    printf '\nfaf  •  %s release via %s\n\n' "$version" "$manager"
    if [[ -z $models ]]; then
        ask "Where should models and the prompt cache live? [$previous]"
        models=$answer
    fi
    if [[ -z $webui ]]; then
        ask 'Install the Web UI to manage profiles, start models and watch metrics? [Y/n]'
        case "$answer" in
            ''|[Yy]|[Yy][Ee][Ss]) webui=yes ;;
            [Nn]|[Nn][Oo]) webui=no ;;
            *) die "expected yes or no" ;;
        esac
    fi
    if [[ -z $model ]]; then
        printf '\n  1  ThinkingCap Qwen4 35B A3B (recommended)        44–57 GiB (depends on profile)\n  2  ThinkingCap Qwen 3.8 Flash Next (recommended)  114.7 GiB\n  3  Mistral 5 Nano HT4                             53.5 GiB\n'
        ask 'Download weights, tokenizer and sidecars now? [1/2/3, Enter to skip]'
        case "$answer" in
            1) model=thinkingcap-qwen4-35b-a3b ;;
            2) model=thinkingcap-qwen3.8-flash-next ;;
            3) model=mistral5-nano ;;
            '') model=none ;;
            *) die "expected 1, 2, 3 or Enter" ;;
        esac
    fi
fi
models=${models:-$previous}
webui=${webui:-no}
model=${model:-none}
if [[ $model != none ]]; then bundle "$model" "$custom_weights"; fi

# The canonical path becomes a systemd bind mount. Reject directives, specifiers
# and broad system directories before creating anything or asking for sudo.
[[ $models == /* && ! $models =~ [[:cntrl:]] ]] || die "choose an absolute model directory"
models=$(realpath -m -- "$models")
if [[ -f $installed && $models != "$previous" ]]; then
    die "already configured for $previous. Move your data and update the service mounts manually before changing paths"
fi
[[ $models =~ ^/[a-zA-Z0-9_./+\ -]+$ && $models != *' ' ]] || die "unsupported characters in model directory"
case "$models/" in
    //|/etc/*|/bin/*|/sbin/*|/usr/*|/lib*/*|/root/*|/boot/*|/proc/*|/sys/*|/dev/*|/run/*|/tmp/*|/var/|/var/lib/|/var/lib/faf/*|/home/|/mnt/|/srv/|/opt/)
        die "select a dedicated model directory, e.g. /mnt/ssd/models" ;;
esac
[[ ! $models =~ ^/home/[^/]+$ ]] || die "choose a subdirectory of your home directory"
[[ ! -e $models || -d $models ]] || die "$models is not a directory"
[[ ! -L /models ]] || die "/models is a symlink. Use a real mount point for systemd"
if (( download_only )); then
    # Accept only the installer's current or legacy binding. Never guess /models.
    [[ $(sed -E 's#^BindPaths="([^"]+):/models"$#BindPaths="\1":/models#' "$installed") == "$(mount_config faf-server)" ]] ||
        die "cannot verify the installed model directory in $installed"
    printf '\nVerify or resume %s in %s/%s\n' "$model" "$models" "$dir"
else
    upgrade=no
    if [[ -f /etc/faf/faf-server.conf ]]; then upgrade=yes; fi
    printf '\nfaf %s (%s)  •  Web UI: %s\nModels: %s  •  Download: %s\n' "$version" "$manager" "$webui" "$models" "$model"
fi
needed=0
qwen4_file=
if [[ $model != none ]]; then plan_model; fi
if (( !download_only )); then
    if [[ ! -e /dev/kfd ]] || ! compgen -G '/dev/dri/renderD*' >/dev/null; then
        echo 'Warning: missing /dev/kfd or a render device. Check the AMD driver before starting faf.' >&2
    fi
    echo 'Configure systemd and file permissions. Services will not be started or restarted.'
    echo 'Package defaults listen on all IPv4 interfaces. Saved addresses take precedence.'
    if [[ $webui == yes ]]; then echo 'The Web UI has no password. Limit access to trusted computers.'; fi
fi
if (( dry )); then exit 0; fi
if (( !yes )); then
    ask 'Proceed? [y/N]'
    case "$answer" in [Yy]|[Yy][Ee][Ss]) ;; *) echo 'Cancelled.'; exit 0 ;; esac
fi
for tool in curl sha256sum; do
    command -v "$tool" >/dev/null || die "$tool is required"
done
if (( EUID != 0 )) && ! command -v sudo >/dev/null; then
    die "sudo is required. Run from a root shell or install sudo"
fi
if [[ $model != none ]] && (( BASH_VERSINFO[0] * 100 + BASH_VERSINFO[1] < 501 )); then
    die "model downloads require Bash 5.1 or newer"
fi
root() {
    if (( EUID == 0 )); then "$@"; else sudo -- "$@"; fi
}

active=$model
# Only a full installation may change packages, profiles or permissions.
if (( !download_only )); then
command -v systemctl >/dev/null || die "systemctl is required"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
releases=https://github.com/Cheblan/faf/releases
fetch() {
    local progress=--silent
    if [[ -t 2 ]]; then progress=--progress-bar; fi
    curl -q --proto '=https' --proto-redir '=https' -fSL "$progress" --retry 3 \
        --connect-timeout 30 --speed-limit 1 --speed-time 180 -o "$2" "$1"
}
if [[ $version == latest ]]; then
    fetch "$releases/latest/download/SHA256SUMS" "$tmp/SHA256SUMS"
    # Resolve once. A release published mid-install cannot mix package versions.
    version=$(sed -nE 's/^[[:xdigit:]]{64} +faf_([0-9]+\.[0-9]+\.[0-9]+)_amd64\.deb$/\1/p' "$tmp/SHA256SUMS")
    [[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "cannot resolve latest release from SHA256SUMS"
else
    fetch "$releases/download/$version/SHA256SUMS" "$tmp/SHA256SUMS"
fi

packages=()
for name in faf faf-webui; do
    if [[ $name == faf-webui && $webui == no ]]; then break; fi
    case "$manager" in
        apt) file="${name}_${version}_amd64.deb" ;;
        dnf) file="$name-$version-1.x86_64.rpm" ;;
        pacman) file="$name-$version-1-x86_64.pkg.tar.zst" ;;
    esac
    sum=$(awk -v f="$file" '$2 == f {print $1}' "$tmp/SHA256SUMS")
    [[ $sum =~ ^[[:xdigit:]]{64}$ ]] || die "missing or ambiguous checksum for $file"
    echo "Fetching $file"
    fetch "$releases/download/$version/$file" "$tmp/$file"
    (cd "$tmp" && printf '%s  %s\n' "$sum" "$file" | sha256sum -c -)
    packages+=("$tmp/$file")
done
case "$manager" in
    apt|dnf) root "$manager" install -y acl "${packages[@]}" ;;
    pacman) root pacman -U --needed --noconfirm "${packages[@]}" ;;
esac

# Seed before filesystem setup. An ACL failure must not turn a fresh install
# into a manual fallback import on retry.
# Never create or replace files as root inside the service-writable state tree.
if [[ $active == none ]]; then active=thinkingcap-qwen3.8-flash-next; fi
root runuser -u faf-webui -g faf -- bash -seu -- "$active" "$upgrade" "$webui" <<'PROFILES'
cd /var/lib/faf/profiles
umask 027
set -C
if [[ ! -e .active && ! -e .active.conf ]]; then
    # A manual package install or interrupted setup can leave no templates.
    # Keep the fallback in use until a headless user explicitly switches.
    for file in /etc/faf/faf-server.*.conf; do
        target=${file##*/faf-server.}
        if [[ ! -e $target ]]; then
            cat "$file" > "$target"
        fi
    done
    if [[ $2 == yes ]]; then
        if [[ $3 == no || -e imported.conf ]]; then exit 0; fi
        cat /etc/faf/faf-server.conf > imported.conf
        set -- imported
    fi
    cat "$1.conf" > .active.conf
    echo "$1" > .active
fi
PROFILES

# Packages create both service accounts, including on engine-only machines.
# Keep host paths out of profiles. Only the service mount namespace sees /models.
[[ $(root realpath -m -- "$models") == "$models" && ! -L /models ]] || die "model directory changed during install"
root mkdir -p -- "$models" /models
for unit in faf-server faf-webui; do
    if [[ $unit == faf-webui && $webui == no ]]; then break; fi
    dropin="/etc/systemd/system/$unit.service.d"
    mount_config "$unit" > "$tmp/mount"
    root install -D -m 0644 "$tmp/mount" "$dropin/50-faf-install.conf"
done
root systemctl daemon-reload

# Grant access to the catalog directories only. Leave other trees alone.
root setfacl -P -m u:faf:rx,u:faf-webui:rx -- "$models"
for id in "${ids[@]}" prompt-cache; do
    if [[ $id == prompt-cache ]]; then
        dir=prompt-cache
        acl=u:faf:rwx
    else
        hf_dry_skip=1
        bundle_meta "$id"
        hf_dry_skip=0
        acl=u:faf:rx
        if [[ $webui == yes || $id == "$model" ]]; then acl=u:faf:rx,u:faf-webui:rwx; fi
    fi
    target=$models/$dir
    if root test -L "$target"; then die "refusing a symlink at $target"; fi
    root mkdir -p -- "$target"
    root setfacl -P -m "$acl" -- "$target"
done
fi

if [[ $model == thinkingcap-qwen4-35b-a3b ]]; then confirm_qwen4; fi

# Package managers cannot check all of the release binary's ROCm and libc
# requirements. Query the loader as the engine user without launching faf.
runtime_ok=yes
admin=
if (( EUID != 0 )); then admin='sudo '; fi
if (( !download_only )) && command -v ldd >/dev/null; then
    if ! libraries=$(root runuser -u faf -- env LC_ALL=C ldd -r /usr/bin/faf-server 2>&1) ||
            [[ $libraries == *"not found"* || $libraries == *"undefined symbol"* ]]; then
        runtime_ok=no
        echo "Warning: the engine's shared libraries are missing or incompatible." >&2
        if [[ $libraries == *"not found"* ]]; then
            # A missing runtime also produces dozens of secondary symbol errors.
            awk '/not found/' <<< "$libraries" >&2
        else
            printf '%s\n' "$libraries" >&2
        fi
        if [[ $libraries == *"libamdhip64.so.7 => not found"* ]]; then
            case "$manager" in
                dnf) printf '%s\n' 'On Fedora with HIP 7 available, install the runtime.' "  ${admin}dnf install rocm-hip" >&2 ;;
                pacman) printf '%s\n' 'On Arch, install HIP with a full system upgrade.' "  ${admin}pacman -Syu --needed hip-runtime-amd" >&2 ;;
                apt) echo 'Install hip-runtime-amd from the AMD ROCm 7 repository for your distribution.' >&2 ;;
            esac
        fi
        printf '%s\n' 'Check the engine libraries again after installation.' "  ${admin}runuser -u faf -- ldd -r /usr/bin/faf-server" >&2
        if (( !yes && needed > 0 )); then
            ask 'Download the model anyway? [y/N]'
            case "$answer" in [Yy]|[Yy][Ee][Ss]) ;; *) model=none ;; esac
        fi
    fi
fi

selected=no
added_faf_group=
if (( !download_only )); then
    target_user=${SUDO_USER:-}
    if [[ -z $target_user && EUID -ne 0 ]]; then
        target_user=${USER:-$(id -un 2>/dev/null || true)}
    fi
    if [[ -n $target_user && $target_user != root ]] && command -v usermod >/dev/null 2>&1 && id "$target_user" >/dev/null 2>&1; then
        if ! id -nG "$target_user" 2>/dev/null | tr ' ' '\n' | grep -qx faf; then
            if root usermod -aG faf "$target_user" 2>/dev/null; then
                added_faf_group=$target_user
            fi
        fi
    fi
fi
if [[ $model != none ]]; then
    bundle "$model" "${qwen4_file:-$custom_weights}"
    echo "Downloading $model into $models/$dir"
    printf 'To resume without changing the installed release, rerun this installer with\n  --download-only --model %s --models-dir %q\n' "$model" "$models"
    if command -v faf >/dev/null 2>&1; then
        faf_ref=$model
        if [[ $model == custom ]]; then faf_ref=$custom_repo; fi
        faf_args=(models pull "$faf_ref" --dir "$models/$dir")
        if [[ -n ${qwen4_file:-$custom_weights} ]]; then
            faf_args+=(--weights "${qwen4_file:-$custom_weights}")
        fi
        root runuser -u faf-webui -g faf -- env \
            FAF_HF_API_BASE="$hf_api_base" \
            FAF_HF_DOWNLOAD_BASE="$hf_dl_base" \
            faf "${faf_args[@]}"
    else
    # Change directory before dropping privileges so a private parent stays private.
    # shellcheck disable=SC2016
    root bash -ec 'cd -- "$1"; [[ $(pwd -P) == "$1" ]] || { echo "Model directory changed" >&2; exit 1; }
        exec runuser -u faf-webui -g faf -- bash -seu -- "$2" "$3" "$4" "$5"' \
        bash "$models/$dir" "$source" "$files" "$$" "$revision" <<'DOWNLOAD'
umask 022
# sudo and runuser can move the downloader out of the caller's systemd unit.
# Release the file lock and stop the transfer if the installer disappears.
tail -f --pid="$3" /dev/null &
watch=$!
worker=
trap 'kill "$watch" ${worker:+"$worker"} 2>/dev/null || :' EXIT
guard() {
    local finished status=0
    "$@" <&0 &
    worker=$!
    wait -n -p finished "$watch" "$worker" || status=$?
    [[ ${finished:-} == "$worker" ]] || exit 130
    worker=
    return "$status"
}
needed=0
rev=${4:-live}
check_faf_header() {
    python3 - "$1" <<'FAFCHK'
import struct, sys
with open(sys.argv[1], "rb") as f:
    hdr = f.read(128)
if len(hdr) < 128 or hdr[:8] not in (b"FASTASFK", b"STRIXWT\x00"):
    sys.exit("not a valid .faf weights file (bad magic)")
ver = struct.unpack_from("<I", hdr, 8)[0]
if hdr[:8] == b"FASTASFK" and not (1 <= ver <= 7):
    sys.exit(f"unsupported .faf format v{ver} (engine supports v1..v7); update faf")
FAFCHK
}
while read -r file size hash; do
    if [[ $hash != - && ${#hash} -ge 12 ]]; then tag=${hash:0:12}; else tag=${rev:0:12}; fi
    partial=".$file.$tag.part"
    for path in "$file" "$partial"; do
        if [[ -L $path || ( -e $path && ! -f $path ) ]]; then echo "Unsafe path: $path" >&2; exit 1; fi
    done
    if [[ -f $file ]]; then
        if [[ $hash != - && ${#hash} -eq 64 ]]; then
            echo "Checking $file against Hugging Face LFS SHA-256..."
            if ! guard sha256sum -c - <<< "$hash  $file"; then
                echo "Could not verify $file. Check permissions or move it aside before retrying." >&2
                exit 1
            fi
        fi
        if [[ $file == *.faf && $file != vision.faf ]]; then
            check_faf_header "$file" || exit 1
        fi
        continue
    fi
    have=0
    if [[ -f $partial ]]; then
        [[ $(stat -c %h "$partial") == 1 ]] || { echo "Refusing hard link: $partial" >&2; exit 1; }
        have=$(stat -c %s "$partial")
    fi
    (( size == 0 || have <= size )) || { echo "Oversized partial file: $partial" >&2; exit 1; }
    needed=$((needed + size - have))
done <<< "$2"
available=$(df -B1 --output=avail . | tail -1)
(( needed <= available )) || { echo "Not enough disk space. Need $needed bytes, have $available." >&2; exit 1; }
while read -r file size hash; do
    if [[ -f $file ]]; then continue; fi
    if [[ ! -w . ]]; then
        echo "faf-webui needs write access here. Run the full installer with this model, directory and release." >&2
        exit 1
    fi
    if [[ $hash != - && ${#hash} -ge 12 ]]; then tag=${hash:0:12}; else tag=${rev:0:12}; fi
    partial=".$file.$tag.part"
    # Share the Web UI's partial-file lock, including across a resumed transfer.
    exec 9>>"$partial"
    flock -n 9 || { echo "Download already running: $file" >&2; exit 1; }
    [[ $partial -ef /proc/self/fd/9 && ! -L $partial && ! -e $file && $(stat -c %h "$partial") == 1 ]] ||
        { echo "Download target changed: $file" >&2; exit 1; }
    if [[ $size == 0 || $(stat -c %s "$partial") != "$size" ]]; then
        guard curl -q --proto '=https' --proto-redir '=https' -fL --retry 3 \
            --connect-timeout 30 --speed-limit 1 --speed-time 180 -C - -o "$partial" "$1/$file" || {
                status=$?
                if (( status == 33 )); then
                    echo "Server rejected resume. Move $partial aside and retry to download $file from the start." >&2
                else
                    echo "Download interrupted. Keep $partial and retry with --download-only to resume $file." >&2
                fi
                exit "$status"
            }
    fi
    if [[ $size != 0 && $(stat -c %s "$partial") != "$size" ]]; then
        echo "Size mismatch for $partial. Move it aside and retry." >&2
        exit 1
    fi
    if [[ $hash != - && ${#hash} -eq 64 ]]; then
        echo "Checking $file against Hugging Face LFS SHA-256..."
        if ! guard sha256sum -c - <<< "$hash  $partial"; then
            echo "Check $partial and remove it before retrying." >&2
            exit 1
        fi
    fi
    if [[ $file == *.faf && $file != vision.faf ]]; then
        check_faf_header "$partial" || { rm -f -- "$partial"; exit 1; }
    fi
    ln -T -- "$partial" "$file"
    unlink "$partial"
    exec 9>&-
done <<< "$2"
DOWNLOAD
    fi
fi
if [[ $model != none || ( $webui == yes && $upgrade == no ) ]]; then
    # The profile can change during a long transfer. Never prompt again if sudo expired.
    check=()
    if (( EUID != 0 )); then check=(sudo -n --); fi
    selected=$("${check[@]}" runuser -u faf-webui -g faf -- /bin/bash -seu -- "$active" 2>/dev/null <<'ACTIVE'
cd /var/lib/faf/profiles
[[ -f .active && ! -L .active && -r .active ]] || exit 1
if [[ $(<.active) != "$1" ]]; then echo no; exit 0; fi
for file in .active.conf "$1.conf"; do
    [[ -f $file && ! -L $file ]] || exit 1
done
if cmp -s "$1.conf" .active.conf; then echo yes
elif [[ $? == 1 ]]; then echo changed
else exit 1
fi
ACTIVE
    ) || selected=unknown
fi

guide=https://github.com/Cheblan/faf/blob/main/docs/INSTALL.md
if (( download_only )); then
    echo "Verified $model in $models/$dir. Services and profiles are unchanged."
else
    echo "Installed faf $version. Services see $models at /models."
fi
if [[ $model == none ]]; then
    echo "No model downloaded. To add ThinkingCap Qwen4, rerun with --version $version --model thinkingcap-qwen4-35b-a3b."
    if [[ $webui == yes ]]; then echo 'In Web UI builds with downloads, open Models > Download weights.'; fi
    if [[ $selected != yes ]]; then echo 'Check the active profile before starting the supervisor.'; fi
    echo "$guide#add-a-model-later"
elif [[ $selected != yes ]]; then
    case "$selected" in
        changed) echo "The saved $model profile differs from .active.conf. Starting the service would use the old settings." ;;
        no) echo "A different profile is selected. Switch to $model before starting the engine." ;;
        *) echo "Could not verify which profile the service will load. Check it before starting." ;;
    esac
    if [[ $webui == yes || $download_only == 1 ]]; then
        echo "In a running Web UI, choose $model in Models and start, switch or restart the engine."
    fi
    echo "To apply $model from a terminal, see 'Switch profiles without the Web UI'."
    echo "$guide#add-a-model-later"
elif (( download_only )); then
    echo "The active copy matches $model. Check /health if the engine is running, or follow the startup instructions."
    echo "$guide#first-request"
fi
if (( download_only )); then exit 0; fi
if [[ $runtime_ok == no ]]; then
    echo "Resolve the library warnings before starting the engine. See $guide#troubleshooting"
fi
if [[ $webui == yes ]]; then
    echo 'The Web UI has no password. Anyone who can reach it can control faf.'
fi
start_server=no
if [[ $runtime_ok == yes && $selected == yes ]]; then start_server=yes; fi
if [[ $webui == yes ]] && grep -Eq '^ReadWritePaths=.* /run/faf( |$)' /usr/lib/systemd/system/faf-webui.service; then
    # Older units require the supervisor's RuntimeDirectory at startup.
    echo 'This Web UI build needs the supervisor. Starting both can load the active profile.'
    if [[ $start_server == yes ]]; then echo "  ${admin}systemctl start faf-server.service faf-webui.service"; fi
elif [[ $webui == yes ]]; then
    echo 'The Web UI can run on its own. Engine controls need the supervisor.'
    echo "  ${admin}systemctl start faf-webui.service"
    if [[ $start_server == yes ]]; then echo "  ${admin}systemctl start faf-server.service"; fi
elif [[ $start_server == yes ]]; then
    echo 'Start the supervisor to load the active profile.'
    echo "  ${admin}systemctl start faf-server.service"
fi
if [[ $webui == yes || $start_server == yes ]]; then
    echo 'After startup, use your saved addresses or these defaults. Replace strix with the server address.'
    tunnel='ssh -N -o ExitOnForwardFailure=yes'
    if [[ $webui == yes ]]; then
        echo '  Web UI on this computer   http://127.0.0.1:5380/'
        echo '  Web UI on a trusted LAN   http://strix:5380/'
        tunnel+=' -L 127.0.0.1:5380:127.0.0.1:5380'
    fi
    if [[ $start_server == yes && $model != none ]]; then
        echo '  API on this computer      http://127.0.0.1:5300/v1'
        echo '  API on a trusted LAN      http://strix:5300/v1'
        echo '  curl -sS --fail-with-body http://127.0.0.1:5300/health'
        tunnel+=' -L 127.0.0.1:5300:127.0.0.1:5300'
    fi
    echo 'For loopback-only listeners, run this on the other computer and use the local URLs.'
    echo "  $tunnel user@strix"
fi
if [[ $upgrade == yes ]]; then
    echo 'Existing profiles and listen addresses are preserved. Running services pick up changes on restart.'
fi
if [[ -n ${added_faf_group:-} ]]; then
    echo "Added $added_faf_group to group faf. Re-login or run 'newgrp faf' to use 'faf' without sudo."
fi
}
