#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 3 ]; then
  echo "Usage: $0 <mistral5|qwen4moe|qwen4exp> <weights_dir_or_file> <out_dir> [extra audit_rabitq_tail args...]" >&2
  exit 1
fi
MODEL="$1"
WEIGHTS="$2"
OUT_DIR="$3"
shift 3

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BIN="${SCRIPT_DIR}/audit_rabitq_tail"
mkdir -p "$OUT_DIR"

if [ -d "$WEIGHTS" ]; then
  MODEL_DIR="$WEIGHTS"
else
  MODEL_DIR="$(dirname "$WEIGHTS")"
fi

IMG=""
if podman image exists ghcr.io/cheblan/fastasfuck-ci-runner:builder 2>/dev/null; then
  IMG="ghcr.io/cheblan/fastasfuck-ci-runner:builder"
elif podman image exists 51ff6d166be6 2>/dev/null; then
  IMG="51ff6d166be6"
else
  IMG="$(podman images --format '{{.Repository}}:{{.Tag}} {{.ID}}' | awk '/fastasfuck-ci-runner/{print $2; exit}')"
fi
[ -n "$IMG" ] || { echo "No fastasfuck-ci-runner image found" >&2; exit 1; }

STOPPED_UNITS=()
mapfile -t ACTIVE_UNITS < <(systemctl --user list-units 'faf-*.service' --state=active --no-pager --no-legend 2>/dev/null | awk '{print $1}' || true)

cleanup() {
  local rc=$?
  set +e
  if [ ${#STOPPED_UNITS[@]} -gt 0 ]; then
    echo "[runner] Restoring stopped services: ${STOPPED_UNITS[*]}"
    systemctl --user start "${STOPPED_UNITS[@]}" || true
  fi
  exit $rc
}
trap cleanup EXIT INT TERM

for u in "${ACTIVE_UNITS[@]}"; do
  [ -z "$u" ] && continue
  echo "[runner] Stopping $u..."
  systemctl --user stop "$u"
  STOPPED_UNITS+=("$u")
done
sleep 2

{
  echo "date=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "host=$(hostname)"
  echo "model=$MODEL"
  echo "weights=$WEIGHTS"
  echo "image=$IMG"
  echo "uname=$(uname -a)"
  echo "cmdline=$(cat /proc/cmdline)"
  echo "--- free -h ---"
  free -h
  echo "--- df -h / ---"
  df -h /
  echo "--- rocm ---"
  podman run --rm "$IMG" bash -lc 'cat /opt/rocm/.info/version 2>/dev/null || ls -d /opt/rocm* 2>/dev/null || true'
  echo "--- model dir ---"
  ls -la "$MODEL_DIR"
} > "$OUT_DIR/env.txt" 2>&1

echo "[runner] Launching audit_rabitq_tail ($MODEL) using image $IMG -> $OUT_DIR"
podman run --rm --network host --user 0:0 \
  --device=/dev/kfd --device=/dev/dri --group-add video \
  --security-opt seccomp=unconfined --security-opt label=disable \
  -v "${SCRIPT_DIR}:/audit:ro" \
  -v "${MODEL_DIR}:/model:ro" \
  -v "${OUT_DIR}:/out:rw" \
  "$IMG" /audit/audit_rabitq_tail --model "$MODEL" --weights /model --out-dir /out "$@"
