#!/bin/sh
set -eu

# Full removal: dpkg passes "remove", RPM passes 0, pacman passes pkgver-pkgrel.
case "${1:-}" in
    remove|0|[0-9]*-[0-9]*)
        if command -v systemctl >/dev/null 2>&1; then
            systemctl stop faf-server.service >/dev/null 2>&1 || true
            systemctl disable faf-server.service >/dev/null 2>&1 || true
        fi
        ;;
esac
