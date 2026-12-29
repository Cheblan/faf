#!/bin/sh
set -eu

if command -v systemd-sysusers >/dev/null 2>&1; then
    systemd-sysusers /usr/lib/sysusers.d/faf.conf || true
fi

if command -v systemd-tmpfiles >/dev/null 2>&1; then
    systemd-tmpfiles --create /usr/lib/tmpfiles.d/faf.conf || true
fi

if [ -d /var/lib/faf/profiles ]; then
    chmod 2770 /var/lib/faf/profiles || true
    find /var/lib/faf/profiles -maxdepth 1 -type f \( -name '*.conf' -o -name '.active' -o -name '.active.conf' \) -exec chmod 660 {} + || true
fi

if command -v systemctl >/dev/null 2>&1; then
    systemctl daemon-reload || true
fi
