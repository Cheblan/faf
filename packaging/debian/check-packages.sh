#!/bin/bash
# Run only in a disposable Debian 13 image with the HIP runtime installed.
set -euo pipefail
export LC_ALL=C DEBIAN_FRONTEND=noninteractive

if [[ $EUID != 0 || -d /run/systemd/system || $(dpkg --print-architecture) != amd64 ||
      $(cat /etc/debian_version) != 13.* ]]; then
    echo "Use a disposable Debian 13 amd64 build container as root" >&2
    exit 1
fi
if [[ $# != 2 || $(dpkg-deb -f "$1" Package) != faf || $(dpkg-deb -f "$2" Package) != faf-webui ]]; then
    echo "Usage: $0 faf.deb faf-webui.deb" >&2
    exit 1
fi
apt-get install -y --no-install-recommends "$(realpath "$1")" "$(realpath "$2")"

id -nG faf | grep -w render
id -nG faf | grep -w video
id -nG faf-webui | grep -E '(^| )faf( |$)'
test "$(stat -c %U:%G:%a /var/lib/faf/profiles)" = faf-webui:faf:770

# Relocate all native tools without executing the Zen 5 engine on a generic runner.
# ldd can succeed even when a versioned symbol is missing.
dpkg-query -L faf faf-webui | while IFS= read -r bin; do
    case "$bin" in
        /usr/bin/*|/usr/libexec/faf/*) ;;
        *) continue ;;
    esac
    test -x "$bin"
    echo "Checking $bin"
    case "$bin" in
        /usr/bin/faf-allow) bash -n "$bin" ;;
        /usr/bin/faf-supervisor|/usr/bin/faf-webui|/usr/bin/faf|/usr/bin/faf-tui) "$bin" --help >/dev/null ;;
        *)
            deps=$(runuser -u faf -- ldd -r "$bin" 2>&1) || { echo "$deps" >&2; exit 1; }
            if [[ $deps == *"not found"* || $deps == *"undefined symbol"* ]]; then
                echo "$deps" >&2
                exit 1
            fi
            ;;
    esac
done

for config in /etc/faf/faf-server*.conf; do
    runuser -u faf-webui -- /usr/libexec/faf/cfgcheck --config "$config" --print-config >/dev/null
done
