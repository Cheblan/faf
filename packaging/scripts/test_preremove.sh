#!/bin/sh
# Exercise dpkg, RPM and pacman removal arguments without touching systemd.
set -eu
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export LOG="$tmp/log"
cat > "$tmp/systemctl" <<'EOF'
#!/bin/sh
echo "$*" >> "$LOG"
exit 1  # systemd may be offline inside a chroot
EOF
chmod +x "$tmp/systemctl"

for unit in faf-server faf-webui; do
    hook=packaging/scripts/preremove.sh
    if [ "$unit" = faf-webui ]; then hook=packaging/scripts/preremove-webui.sh; fi
    for arg in remove 0 2.3.0-1 upgrade 1 failed-upgrade; do
        : > "$LOG"
        PATH="$tmp" /bin/sh "$hook" "$arg"
        case "$arg" in
            remove|0|2.3.0-1) expected="stop $unit.service
disable $unit.service" ;;
            *) expected= ;;
        esac
        [ "$(cat "$LOG")" = "$expected" ] || { echo "$hook $arg failed" >&2; exit 1; }
    done
done
