"""Offline installer tests. Only the fixture commands below are on PATH."""

import hashlib
import json
import os
from pathlib import Path
import select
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
        # Installed models on the test host must not change the transfer estimate.
        self.script = self.script.replace("local target=$models/$dir", "local target=$TMPDIR$models/$dir")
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
                options = ["-U", "--needed", "--noconfirm"] if manager == "pacman" else ["install", "-y", "acl"]
                self.assertEqual((self.root / "command").read_text().splitlines(), [
                    manager, *options, *(str(self.root / name) for name in names),
                ])

    def test_corrupt_webui(self):
        (self.release / ("faf-webui" + SUFFIX["apt"])).write_bytes(b"corrupt")
        self.install("--yes", "--webui")

    @unittest.skipIf(os.geteuid() == 0, "root installs do not need sudo")
    def test_missing_sudo_before_download(self):
        (self.bin / "sudo").unlink()
        self.assertIn("sudo is required", self.install("--yes").stderr)
        self.assertFalse((self.root / "urls").exists())

    def test_start_instructions(self):
        unit = self.root / "faf-webui.service"
        (self.bin / "grep").symlink_to(shutil.which("grep"))
        summary = self.script.split("\nDOWNLOAD\nfi\n", 1)[1].replace(
            "/usr/lib/systemd/system/faf-webui.service", str(unit))

        def instructions(webui, selected, admin="sudo "):
            return subprocess.run(
                [shutil.which("bash"), "-eu", "-c", "{\n" + summary],
                env={"PATH": str(self.bin), "webui": webui, "selected": selected, "admin": admin,
                     "version": "2.3.0", "models": "/models", "model": "qwen4-35b-a3b",
                     "runtime_ok": "yes", "upgrade": "yes"},
                capture_output=True, text=True, check=True,
            ).stdout

        other = instructions("no", "no")
        self.assertIn("Switch to qwen4-35b-a3b", other)
        self.assertNotIn("systemctl start", other)
        self.assertIn("systemctl start faf-server.service", instructions("no", "yes"))
        self.assertNotIn("sudo", instructions("no", "yes", ""))
        unit.write_text("ReadWritePaths=/var/lib/faf/profiles /run/faf\n")
        self.assertIn("systemctl start faf-server.service faf-webui.service", instructions("yes", "no"))
        unit.write_text("ReadWritePaths=/var/lib/faf/profiles\n")
        self.assertIn("systemctl start faf-webui.service", instructions("yes", "yes"))

    def test_manual_install_then_headless_then_panel(self):
        profiles = self.root / "profiles"
        profiles.mkdir()
        body = self.script.split("<<'PROFILES'\n", 1)[1].split("\nPROFILES\n", 1)[0]
        body = body.replace("/var/lib/faf/profiles", ".").replace("/etc/faf", "../release")
        fallback = "host = 192.0.2.1\n"
        (self.release / "faf-server.conf").write_text(fallback)
        (self.release / "faf-server.qwen4-35b-a3b.conf").write_text("host = 0.0.0.0\n")

        def seed(webui):
            subprocess.run([shutil.which("bash"), "-euc", body, "bash", "qwen4-35b-a3b", "yes", webui],
                           cwd=profiles, env={"PATH": str(self.bin), "HOME": str(self.root)}, check=True)

        seed("no")
        stock = profiles / "qwen4-35b-a3b.conf"
        self.assertEqual(stock.read_text(), "host = 127.0.0.1\n")
        self.assertFalse((profiles / ".active.conf").exists())
        stock.write_text("port = 5321\n")
        seed("yes")
        self.assertEqual((profiles / ".active.conf").read_text(), fallback)
        self.assertEqual((profiles / ".active").read_text().strip(), "imported")
        self.assertEqual(stock.read_text(), "port = 5321\n")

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
            if model.startswith("qwen"):
                block = script.rsplit(f" {model})\n", 1)[1].split(" ;;", 1)[0]
                for name in ("config.json", "preprocessor_config.json"):
                    self.assertIn(f"\n{name} ", block)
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

    @unittest.skipUnless(sys.platform == "linux", "GNU stat")
    def test_space_after_partial_download(self):
        (self.bin / "stat").symlink_to(shutil.which("stat"))
        target = self.root / "models/Qwen4-35B-A3B-faf"
        target.mkdir(parents=True)
        digest = next(line.split()[2] for line in self.script.splitlines() if line.startswith("weights.faf "))
        part = target / f".weights.faf.{digest[:12]}.part"
        with part.open("wb") as f:
            f.truncate(4 << 30)
        result = self.install("--dry-run", "--model", "qwen4-35b-a3b", free=41 << 30, expected=0)
        self.assertIn("40.24 GiB to download", result.stdout)
        self.assertEqual(part.stat().st_size, 4 << 30)
        self.assertFalse((self.root / "urls").exists())

    @unittest.skipUnless(sys.platform == "linux", "uses the Linux downloader and flock")
    def test_cancel_and_resume(self):
        # Execute the unprivileged part, including the real lock and checksum.
        body = self.script.split("<<'DOWNLOAD'\n", 1)[1].split("\nDOWNLOAD\n", 1)[0]
        fake = self.root / "curl"
        fake.write_text("""#!/bin/sh
while [ "$1" != -o ]; do shift; done
printf x > "$2"
echo transferring
exec sleep 15
""")
        fake.chmod(0o755)
        digest = hashlib.sha256(b"x").hexdigest()
        partial = self.root / f".weights.faf.{digest[:12]}.part"
        final = self.root / "weights.faf"
        cmd = ["bash", "-euc", body, "bash", "https://example.invalid", f"weights.faf 1 {digest}"]
        opts = dict(cwd=self.root, env={"PATH": f"{self.root}:/usr/bin:/bin"}, text=True)
        with subprocess.Popen(["sleep", "15"]) as owner:
            try:
                with subprocess.Popen([*cmd, str(owner.pid)], stdout=subprocess.PIPE, **opts) as worker:
                    try:
                        self.assertTrue(select.select([worker.stdout], [], [], 5)[0])
                        self.assertEqual(worker.stdout.readline().strip(), "transferring")
                        owner.terminate()
                        owner.wait(timeout=3)
                        self.assertEqual(worker.wait(timeout=5), 130)
                    finally:
                        worker.terminate()
            finally:
                owner.terminate()
        self.assertFalse(final.exists())
        self.assertEqual(partial.read_bytes(), b"x")
        fake.write_text("#!/bin/sh\nexit 99\n")
        subprocess.run([*cmd, str(os.getpid())], **opts, check=True, capture_output=True, timeout=5)
        self.assertFalse(partial.exists())
        self.assertEqual(final.read_bytes(), b"x")
        final.write_bytes(b"y")
        failed = subprocess.run([*cmd, str(os.getpid())], **opts, capture_output=True, timeout=5)
        self.assertEqual(failed.returncode, 1)
        self.assertIn("move it aside", failed.stderr)
        self.assertEqual(final.read_bytes(), b"y")

        final.rename(partial)
        fake.write_text("#!/bin/sh\nexit 33\n")
        cmd[-1] = f"weights.faf 2 {digest}"
        failed = subprocess.run([*cmd, str(os.getpid())], **opts, capture_output=True, timeout=5)
        self.assertEqual(failed.returncode, 33)
        self.assertIn(f"Move {partial.name} aside", failed.stderr)
        self.assertEqual(partial.read_bytes(), b"y")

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
