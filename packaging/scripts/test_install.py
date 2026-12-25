"""Offline installer tests. Only the fixture commands below are on PATH."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


INSTALLER = Path(__file__).resolve().parents[2] / "install.sh"
RELEASES = "https://github.com/Cheblan/faf/releases"
SUFFIX = {
    "apt": "_2.3.0_amd64.deb",
    "dnf": "-2.3.0-1.x86_64.rpm",
    "pacman": "-2.3.0-1-x86_64.pkg.tar.zst",
}

STUB = r"""
case "${0##*/}" in
    uname) if [ "$1" = -s ]; then echo Linux; else echo x86_64; fi ;;
    df) echo Avail; echo "$FREE_BYTES" ;;
    mktemp) echo "$TMPDIR" ;;
    rm) : ;; # TemporaryDirectory owns cleanup.
    curl)
        while [ "$1" != -o ]; do shift; done
        echo "$3" >> "$TMPDIR/urls"
        cat "$TMPDIR/release/${3##*/}" > "$2" ;;
    sudo)
        [ "$1" = -- ]
        shift
        case "$1" in apt|dnf|pacman) exec "$@" ;; *) exit 74 ;; esac ;;
    apt|dnf|pacman)
        printf '%s\n' "${0##*/}" "$@" > "$TMPDIR/command"
        exit 73 ;; # Stop before system configuration.
    *) exit 74 ;;
esac
"""


class InstallTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dropin = self.root / "50-faf-install.conf"
        self.script = INSTALLER.read_text().replace(
            "/etc/systemd/system/faf-server.service.d/50-faf-install.conf", str(self.dropin))
        self.bin = self.root / "bin"
        self.bin.mkdir()
        for name in ("awk", "cat", "sed", "sha256sum"):
            (self.bin / name).symlink_to(shutil.which(name))
        self.stub = self.bin / "stub"
        self.stub.write_text("#!/bin/sh\nset -eu\n" + STUB)
        self.stub.chmod(0o755)
        for name in ("uname", "df", "mktemp", "rm", "curl", "sudo", "systemctl"):
            (self.bin / name).symlink_to(self.stub)
        realpath = self.bin / "realpath"
        realpath.write_text(f"#!{sys.executable}\nimport os, sys\nprint(os.path.normpath(sys.argv[-1]))\n")
        realpath.chmod(0o755)
        self.release = self.root / "release"
        self.release.mkdir()
        self.manifest = self.release / "SHA256SUMS"
        with self.manifest.open("w") as sums:
            for suffix in SUFFIX.values():
                for package in ("faf", "faf-webui"):
                    name = package + suffix
                    (self.release / name).write_bytes(name.encode())
                    print(hashlib.sha256(name.encode()).hexdigest(), name, sep="  ", file=sums)

    def install(self, *args, manager="apt", expected=1, free=128 << 30):
        (self.bin / manager).symlink_to(self.stub)
        result = subprocess.run(
            [shutil.which("bash"), "-s", "--", *args], input=self.script,
            cwd=self.root, env={"PATH": str(self.bin), "TMPDIR": str(self.root), "FREE_BYTES": str(free),
                                "LC_ALL": "C"},
            text=True, capture_output=True, start_new_session=True, timeout=10,
        )
        (self.bin / manager).unlink()
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        if expected != 73:
            self.assertFalse((self.root / "command").exists())
        return result

    def test_packages(self):
        for manager, suffix in SUFFIX.items():
            with self.subTest(manager=manager):
                webui = manager != "dnf"
                flags = ["--webui"] if webui else ["--version", "2.3.0"]
                self.install("--yes", *flags, manager=manager, expected=73)
                names = ["faf" + suffix] + (["faf-webui" + suffix] if webui else [])
                release = "latest/download" if webui else "download/2.3.0"
                urls = self.root / "urls"
                self.assertEqual(urls.read_text().splitlines(), [
                    f"{RELEASES}/{release}/SHA256SUMS",
                    *(f"{RELEASES}/download/2.3.0/{name}" for name in names),
                ])
                urls.unlink()
                options = ["-U", "--noconfirm"] if manager == "pacman" else ["install", "-y", "acl"]
                self.assertEqual((self.root / "command").read_text().splitlines(), [
                    manager, *options, *(str(self.root / name) for name in names),
                ])

    def test_corrupt_webui(self):
        (self.release / ("faf-webui" + SUFFIX["apt"])).write_bytes(b"corrupt")
        self.install("--yes", "--webui")

    def test_bundles(self):
        root = INSTALLER.parent
        script = INSTALLER.read_text()
        catalog = root / "webui/models.json"
        for profile in (root / "deploy").glob("faf-server.*.conf"):
            model = profile.name[len("faf-server."):-len(".conf")]
            self.install("--dry-run", "--model", model, expected=0)
            for line in profile.read_text().splitlines():
                if line.startswith(("weights =", "tokenizer =", "ngram =")):
                    path = Path(line.split("=", 1)[1].strip())
                    self.assertIn(f"dir={path.parent.name}\n", script)
                    self.assertIn(path.name + " ", script)
        # The piped installer must carry its own copy of the pins.
        if catalog.exists():
            for model in json.loads(catalog.read_text()):
                block = script.rsplit(f" {model['id']})\n", 1)[1].split(" ;;", 1)[0]
                self.assertIn("dir=" + model["dir"] + "\n", block)
                self.assertIn(f"/{model['repo']}/resolve/{model['revision']}\n", block)
                rows = "\n".join(f"{f['name']} {f['size']} {f['sha256']}" for f in model["files"])
                self.assertIn(f"files='{rows}'", block)

    def test_missing_or_duplicate_checksum(self):
        lines = self.manifest.read_text().splitlines(keepends=True)
        for count in (0, 2):
            self.manifest.write_text(lines[0] * count)
            result = self.install("-y", "--version", "2.3.0")
            self.assertIn("missing or ambiguous checksum", result.stderr)

    def test_dry_run(self):
        result = self.install("--dry-run", "--models-dir", "/mnt/fast disk/models",
                              "--webui", "--model", "mistral5-nano", expected=0)
        for value in ("/mnt/fast disk/models", "Web UI: yes", "mistral5-nano",
                      "53.49 GiB to download", "128.00 GiB free"):
            self.assertIn(value, result.stdout)
        self.assertFalse((self.root / "urls").exists())

    def test_space_before_any_download(self):
        for flag in ("--dry-run", "--yes"):
            result = self.install(flag, "--model", "qwen4-35b-a3b", free=40 << 30)
            self.assertIn("not enough space", result.stderr)
            self.assertIn("40.00 GiB free", result.stdout)
            self.assertFalse((self.root / "urls").exists())

    def test_reuse_model_mount(self):
        for mapping in ('"/srv/fast disk/faf":/models', '"/srv/fast disk/faf:/models"'):
            with self.subTest(mapping=mapping):
                self.dropin.write_text(f"[Service]\nBindPaths={mapping}\n")
                result = self.install("--dry-run", expected=0)
                self.assertIn("Models: /srv/fast disk/faf", result.stdout)
                result = self.install("--dry-run", "--models-dir", "/srv/other")
                self.assertIn("already configured", result.stderr)

    def test_no_terminal(self):
        self.assertIn("--yes", self.install().stderr)
        self.assertFalse((self.root / "urls").exists())

    def test_invalid_input(self):
        for args in (["--bogus"], ["--version", "../latest"], ["--model", "unknown"],
                     ["--models-dir"], ["--models-dir", "relative"], ["--models-dir", "/mnt/../etc"],
                     ["--models-dir", "/mnt/%u"], ["--models-dir", "/mnt/a\nExecStart=bad"]):
            with self.subTest(args=args):
                self.install("-y", *args)
                self.assertFalse((self.root / "urls").exists())


if __name__ == "__main__":
    unittest.main()
