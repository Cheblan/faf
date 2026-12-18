#!/bin/sh
set -eu

# Only stop/disable on full removal, not upgrade ($1 == "remove" on deb, "0" on rpm).
case "${1:-}" in
    remove|0)
        if command -v systemctl >/dev/null 2>&1; then
            systemctl stop fastasfuck-server.service >/dev/null 2>&1 || true
            systemctl disable fastasfuck-server.service >/dev/null 2>&1 || true
        fi
        ;;
esac
