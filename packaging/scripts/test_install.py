"""Offline installer tests. Only the fixture commands below are on PATH."""

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest


HF_FIXTURES = {
    "Cheblan/ThinkingCap-Qwen4-35B-A3B-faf": {
        "sha": "939a2658c513e18644e96b96d36a7543737dd940",
        "siblings": [
            {"rfilename": "tokenizer.json", "size": 9833554},
            {"rfilename": "config.json", "size": 3831},
            {"rfilename": "preprocessor_config.json", "size": 476},
            {"rfilename": "vision.faf", "size": 893612032, "lfs": {"sha256": "e2aecf287b7abfe2cc6525b1acef25536dffe02182396b5535845814a28df2b6"}},
            {"rfilename": "ngram.table", "size": 20800470016, "lfs": {"sha256": "6e854b21ef0c8b8fa2a8fb34e0a78380a80b7998593d54303d8bd04eb0da72c6"}},
            {"rfilename": "weights.faf", "size": 25800142848, "lfs": {"sha256": "4244a09d68f5556fe970ddedf2dc5cb124d8c58db4f1ce358152ac6d781732f1"}},
            {"rfilename": "weights_speedy.faf", "size": 26032275456, "lfs": {"sha256": "6d0fc66e28efe670000000000000000000000000000000000000000000000000"}},
            {"rfilename": "weights_near_native.faf", "size": 38709411840, "lfs": {"sha256": "9226194af96a7bec7672b8a4c44aaa9fd09249d461165090ee502cedd6839842"}},
        ],
    },
    "Cheblan/ThinkingCap-Qwen3.8-Flash-Next-faf": {
        "sha": "2a48b2d858ab30b3b209adabbdf7e4a9c3337807",
        "siblings": [
            {"rfilename": "tokenizer.json", "size": 12809320},
            {"rfilename": "config.json", "size": 4745},
            {"rfilename": "preprocessor_config.json", "size": 390},
            {"rfilename": "vision.faf", "size": 898331648, "lfs": {"sha256": "1e1b285ba95a7c5b1a69d439e5ce74aa04620969df567b0ad1440caca6586f71"}},
            {"rfilename": "ngram.table", "size": 51840252928, "lfs": {"sha256": "8546d677134e00c9fe93066ab1a317a28e05c1462aad66e9e17e6a279c7c7e07"}},
            {"rfilename": "weights.faf", "size": 70388527104, "lfs": {"sha256": "07feafb7bb860000000000000000000000000000000000000000000000000000"}},
        ],
    },
    "Cheblan/NemoChonk-Nano-95B-A7B-Preview-faf": {
        "sha": "750a95c9ac793be7e1d956b646dbb16f5fc8fc63",
        "siblings": [
            {"rfilename": "tekken.json", "size": 33528416, "lfs": {"sha256": "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"}},
            {"rfilename": "vision.faf", "size": 3339288576, "lfs": {"sha256": "e9b9429fa0fe3e106be7a73e5f3b17bcb81320fb51dc3de09d7de0d0b6fdc470"}},
            {"rfilename": "weights_speedy_ht4.faf", "size": 54056374272, "lfs": {"sha256": "5309fb2e1f7cef1c9e0531144c4dd41253a9e7d5bb66a13328ae79f65953bd9d"}},
        ],
    },
    "abliter8-ai/NemoChonk-Nano-95B-A7B-HT3-FAF": {
        "sha": "1111111122222222333333334444444455555555",
        "siblings": [
            {"rfilename": "tekken.json", "size": 33528416},
            {"rfilename": "vision.faf", "size": 3339288576},
            {"rfilename": "weights_64gb_ht3.faf", "size": 40522960896},
        ],
    },
}


class _HFHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path.startswith("/api/models/"):
            repo = path[len("/api/models/"):]
            if repo in HF_FIXTURES:
                body = json.dumps(HF_FIXTURES[repo]).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
        self.send_response(404)
        self.end_headers()

    def log_message(self, *_args):
        pass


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
        if [ "$1" = -n ]; then [ ! -e "$TMPDIR/expired" ]; shift; fi
        [ "$1" = -- ]
        shift
        case "$1" in apt|dnf|pacman|runuser|bash) exec "$@" ;; *) exit 74 ;; esac ;;
    runuser)
        [ "$1 $2 $3 $4 $5" = "-u faf-webui -g faf --" ]
        shift 5
        case "$1" in
            /bin/bash) [ "$2" = -seu ]; exec "$@" ;;
            bash) [ "$2 $3" = "-seu --" ]; printf '%s\n' "$PWD" "$4" "$5" > "$TMPDIR/download" ;;
            *) exit 74 ;;
        esac ;;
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
        self.root = Path(tmp.name).resolve()
        self.dropin = self.root / "50-faf-install.conf"
        self.script = INSTALLER.read_text().replace(
            "/etc/systemd/system/faf-server.service.d/50-faf-install.conf", str(self.dropin))
        self.saved = self.root / "thinkingcap-qwen4-35b-a3b.conf"
        self.template = self.root / "template.conf"
        self.script = self.script.replace("/var/lib/faf/profiles/thinkingcap-qwen4-35b-a3b.conf", str(self.saved))
        self.script = self.script.replace("/etc/faf/faf-server.thinkingcap-qwen4-35b-a3b.conf", str(self.template))
        # Installed models on the test host must not change the transfer estimate.
        self.script = self.script.replace("local target=$models/$dir", "local target=$TMPDIR$models/$dir")
        self.engine = self.root / "faf-server"
        self.script = self.script.replace("/usr/bin/faf-server", str(self.engine))
        self.script = self.script.replace('bash "$models/$dir"', 'bash "$TMPDIR$models/$dir"')
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.hf_server = ThreadingHTTPServer(("127.0.0.1", 0), _HFHandler)
        self.hf_thread = threading.Thread(target=self.hf_server.serve_forever, daemon=True)
        self.hf_thread.start()
        self.addCleanup(self.hf_server.server_close)
        self.addCleanup(self.hf_server.shutdown)
        self.hf_url = f"http://127.0.0.1:{self.hf_server.server_port}"
        for name in ("awk", "cat", "sed", "sha256sum", "python3"):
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
        if manager:
            (self.bin / manager).symlink_to(self.stub)
        result = subprocess.run(
            [shutil.which("bash"), "-s", "--", *args], input=self.script,
            cwd=self.root, env={"PATH": str(self.bin), "TMPDIR": str(self.root), "FREE_BYTES": str(free),
                                "FAF_HF_API_BASE": self.hf_url, "FAF_HF_DOWNLOAD_BASE": self.hf_url,
                                "LC_ALL": "C"},
            text=True, capture_output=True, start_new_session=True, timeout=10,
        )
        if manager:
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
        summary = self.script[self.script.index("guide=https://"):].replace(
            "/usr/lib/systemd/system/faf-webui.service", str(unit))

        def instructions(webui, selected, admin="sudo ", runtime="yes", model="thinkingcap-qwen4-35b-a3b", upgrade="yes"):
            return subprocess.run(
                [shutil.which("bash"), "-eu", "-c", "{\n" + summary],
                env={"PATH": str(self.bin), "webui": webui, "selected": selected, "admin": admin,
                     "version": "2.3.0", "models": "/models", "model": model,
                     "runtime_ok": runtime, "upgrade": upgrade, "download_only": "0"},
                capture_output=True, text=True, check=True,
            ).stdout

        other = instructions("no", "no")
        self.assertIn("Switch to thinkingcap-qwen4-35b-a3b", other)
        self.assertNotIn("systemctl start", other)
        headless = instructions("no", "yes")
        self.assertIn("systemctl start faf-server.service", headless)
        self.assertIn("http://strix:5300/v1", headless)
        self.assertNotIn("5380", headless)
        self.assertNotIn("sudo", instructions("no", "yes", ""))
        unit.write_text("ReadWritePaths=/var/lib/faf/profiles /run/faf\n")
        self.assertIn("systemctl start faf-server.service faf-webui.service", instructions("yes", "yes"))
        self.assertIn("systemctl start faf-server.service faf-webui.service",
                      instructions("yes", "yes", model="none", upgrade="no"))
        for state in ("changed", "unknown", "no"):
            self.assertNotIn("systemctl start faf-server", instructions("yes", state))
        unit.write_text("ReadWritePaths=/var/lib/faf/profiles\n")
        self.assertNotIn("systemctl start faf-server", instructions("yes", "changed"))
        self.assertNotIn("systemctl start faf-server", instructions("yes", "no", model="none"))
        panel = instructions("yes", "yes")
        self.assertLess(panel.index("no password"), panel.index("systemctl start faf-webui.service"))
        for port, suffix in ((5380, "/"), (5300, "/v1")):
            for host in ("127.0.0.1", "strix"):
                self.assertIn(f"http://{host}:{port}{suffix}", panel)
            self.assertIn(f"-L 127.0.0.1:{port}:127.0.0.1:{port}", panel)
        self.assertIn("ssh -N -o ExitOnForwardFailure=yes", panel)
        self.assertNotIn("5300", instructions("yes", "no", runtime="no"))

    def test_manual_install_then_headless_then_panel(self):
        profiles = self.root / "profiles"
        profiles.mkdir()
        body = self.script.split("<<'PROFILES'\n", 1)[1].split("\nPROFILES\n", 1)[0]
        body = body.replace("/var/lib/faf/profiles", ".").replace("/etc/faf", "../release")
        fallback = "host = 192.0.2.1\n"
        (self.release / "faf-server.conf").write_text(fallback)
        (self.release / "faf-server.thinkingcap-qwen4-35b-a3b.conf").write_text("host = 0.0.0.0\n")

        def seed(webui, upgrade="yes", directory=profiles):
            subprocess.run([shutil.which("bash"), "-euc", body, "bash", "thinkingcap-qwen4-35b-a3b", upgrade, webui],
                           cwd=directory, env={"PATH": str(self.bin), "HOME": str(self.root)}, check=True)

        fresh = self.root / "fresh"
        fresh.mkdir()
        seed("yes", "no", fresh)
        self.assertEqual((fresh / ".active.conf").read_text(), "host = 0.0.0.0\n")
        self.assertFalse((fresh / ".webui.json").exists())
        seed("no")
        stock = profiles / "thinkingcap-qwen4-35b-a3b.conf"
        self.assertEqual(stock.read_text(), "host = 0.0.0.0\n")
        self.assertFalse((profiles / ".active.conf").exists())
        self.assertFalse((profiles / ".webui.json").exists())
        saved = "host = 127.0.0.1\nport = 5321\n"
        stock.write_text(saved)
        panel = '{"listen_host":"127.0.0.1","listen_port":5387,"scan_dirs":["/models/local"]}'
        (profiles / ".webui.json").write_text(panel)
        seed("yes")
        seed("yes")
        self.assertEqual((profiles / ".active.conf").read_text(), fallback)
        self.assertEqual((profiles / ".active").read_text().strip(), "imported")
        self.assertEqual(stock.read_text(), saved)
        self.assertEqual((profiles / ".webui.json").read_text(), panel)

    def bundle(self, model, weights=""):
        script = self.script.split("\nversion=latest\n", 1)[0] + '''
bundle "$1" "$2"
printf '%s\\n' "$dir" "$source" "$files"
}
'''
        return subprocess.run(
            [shutil.which("bash"), "-s", "--", model, weights],
            input=script,
            env={"PATH": str(self.bin), "FAF_HF_API_BASE": self.hf_url, "FAF_HF_DOWNLOAD_BASE": self.hf_url},
            text=True, capture_output=True, check=True,
        ).stdout.splitlines()

    def test_bundles(self):
        root = INSTALLER.parent
        catalog = root / "webui/internal/models/models.json"
        for profile in (root / "deploy").glob("faf-server.*.conf"):
            model = profile.name[len("faf-server."):-len(".conf")]
            self.template.write_text(profile.read_text())
            result = self.install("--dry-run", "--model", model, expected=0)
            weights = next(Path(line.split("=", 1)[1].strip()).name for line in profile.read_text().splitlines()
                           if line.startswith("weights ="))
            if model == "thinkingcap-qwen4-35b-a3b":
                self.assertIn(f"Estimated for {weights}.", result.stdout)
            directory, _, *rows = self.bundle(model, weights)
            names = [row.split()[0] for row in rows]
            for line in profile.read_text().splitlines():
                if line.startswith(("weights =", "tokenizer =", "ngram =")):
                    path = Path(line.split("=", 1)[1].strip())
                    self.assertEqual(directory, path.parent.name)
                    self.assertIn(path.name, names)
            if model.startswith("qwen"):
                self.assertTrue({"config.json", "preprocessor_config.json"}.issubset(names))
        # The catalog and installer must stay aligned with zero hardcoded SHA-256 pins.
        if catalog.exists():
            for model in json.loads(catalog.read_text()):
                self.assertNotIn("revision", model)
                for f in model["files"]:
                    self.assertIsInstance(f, str)
                packs = [model["files"]]
                for pack in model.get("alternatives", []):
                    packs.append([*model["files"][:-1], pack["weights"]])
                for files in packs:
                    directory, source, *rows = self.bundle(model["id"], files[-1])
                    self.assertEqual(directory, model["dir"])
                    self.assertIn(f"/{model['repo']}/resolve/", source)
                    self.assertEqual([r.split()[0] for r in rows], files)

    def test_qwen4_packs(self):
        model = "thinkingcap-qwen4-35b-a3b"
        _, speedy_url, *speedy = self.bundle(model)
        _, old_url, *old = self.bundle(model, "weights.faf")
        _, near_url, *near = self.bundle(model, "weights_near_native.faf")
        self.assertTrue(speedy_url.endswith("/939a2658c513e18644e96b96d36a7543737dd940"))
        self.assertEqual(speedy_url, old_url)
        self.assertEqual(speedy_url, near_url)
        self.assertEqual(len(speedy), 6)
        self.assertEqual(speedy[:-1], old[:-1])
        self.assertEqual(speedy[:-1], near[:-1])
        self.assertTrue(speedy[-1].startswith("weights_speedy.faf 26032275456 "))
        self.assertTrue(old[-1].startswith("weights.faf 25800142848 "))
        self.assertTrue(near[-1].startswith("weights_near_native.faf 38709411840 "))
        flags = ["--dry-run", "--model", model]
        self.assertIn("44.46 GiB to download", self.install(*flags, expected=0).stdout)
        self.assertIn("44.24 GiB to download", self.install(*flags, "--version", "2.3.0", expected=0).stdout)
        self.template.write_text("weights = /models/ThinkingCap-Qwen4-35B-A3B-faf/weights_near_native.faf\n")
        self.assertIn("56.26 GiB to download", self.install(*flags, expected=0).stdout)
        self.assertIn("not enough space", self.install(*flags, free=50 << 30).stderr)
        self.template.write_text("weights = /models/ThinkingCap-Qwen4-35B-A3B-faf/weights_speedy.faf\n")
        saved = self.template.read_text() + "  weights = /models/ThinkingCap-Qwen4-35B-A3B-faf/weights.faf  # classic\n"
        self.saved.write_text(saved)
        self.assertIn("44.24 GiB to download", self.install(*flags, expected=0).stdout)
        self.assertEqual(self.saved.read_text(), saved)
        self.assertFalse((self.root / "urls").exists())

    def test_custom_repo_flag(self):
        result = self.install(
            "--dry-run", "--repo", "abliter8-ai/NemoChonk-Nano-95B-A7B-HT3-FAF",
            "--weights", "weights_64gb_ht3.faf", expected=0,
        )
        self.assertIn("40.88 GiB to download", result.stdout)
        self.assertFalse((self.root / "urls").exists())

    def test_latest_only_classic_fits(self):
        free = int(44.3 * (1 << 30))
        self.saved.write_text("weights = /models/ThinkingCap-Qwen4-35B-A3B-faf/weights.faf\n")
        result = self.install("--dry-run", "--model", "thinkingcap-qwen4-35b-a3b", free=free, expected=0)
        self.assertIn("44.24 GiB to download", result.stdout)
        self.assertFalse((self.root / "urls").exists())

    def installed_qwen4(self):
        self.script = self.script.split("\nversion=latest\n", 1)[0] + '''
root() {
    [[ "$*" == "runuser -u faf-webui -g faf -- /bin/bash -seu" ]] || exit 74
    shift 6
    "$@"
}
model=thinkingcap-qwen4-35b-a3b
models=/models
qwen4_file=weights.faf
confirm_qwen4
echo "$qwen4_file"
}
'''

    def test_installed_qwen4(self):
        self.installed_qwen4()
        self.template.write_text("weights = /models/ThinkingCap-Qwen4-35B-A3B-faf/weights_speedy.faf\n")
        self.assertIn("44.46 GiB to download", self.install(expected=0).stdout)
        self.assertIn("not enough space", self.install(free=int(44.3 * (1 << 30))).stderr)
        self.saved.write_text("weights = /models/ThinkingCap-Qwen4-35B-A3B-faf/weights.faf\n")
        self.assertEqual(self.install(expected=0).stdout.strip(), "weights.faf")
        self.saved.write_text("weights = /private/weights.faf\n")
        self.assertIn("check the Qwen4 profile", self.install().stderr)
        self.saved.write_text("weights = /models/ThinkingCap-Qwen4-35B-A3B-faf/weights_near_native.faf.bak\n")
        self.assertIn("check the Qwen4 profile", self.install().stderr)
        self.saved.unlink()
        self.saved.symlink_to(self.template)
        self.assertIn("check the Qwen4 profile", self.install().stderr)
        self.assertFalse((self.root / "urls").exists())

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
            result = self.install(flag, "--model", "thinkingcap-qwen4-35b-a3b", free=40 << 30)
            self.assertIn("not enough space", result.stderr)
            self.assertIn("40.00 GiB free", result.stdout)
            self.assertFalse((self.root / "urls").exists())

    @unittest.skipUnless(sys.platform == "linux", "GNU stat")
    def test_space_after_partial_download(self):
        (self.bin / "stat").symlink_to(shutil.which("stat"))
        target = self.root / "models/ThinkingCap-Qwen4-35B-A3B-faf"
        target.mkdir(parents=True)
        for name, remaining in (("weights.faf", "40.24"), ("weights_speedy.faf", "40.46")):
            digest = self.bundle("thinkingcap-qwen4-35b-a3b", name)[-1].split()[2]
            part = target / f".{name}.{digest[:12]}.part"
            with part.open("wb") as f:
                f.truncate(4 << 30)
            self.saved.write_text(f"weights = /models/ThinkingCap-Qwen4-35B-A3B-faf/{name}\n")
            result = self.install("--dry-run", "--model", "thinkingcap-qwen4-35b-a3b", free=41 << 30, expected=0)
            self.assertIn(f"{remaining} GiB to download", result.stdout)
            self.assertEqual(part.stat().st_size, 4 << 30)
        # Classic is complete but the installed profile needs the Speedy partial.
        classic = next(target.glob(".weights.faf.*.part")).rename(target / "weights.faf")
        with classic.open("wb") as f:
            f.truncate(25800142848)
        self.installed_qwen4()
        self.assertIn("40.46 GiB to download", self.install(free=41 << 30, expected=0).stdout)
        self.assertIn("not enough space", self.install(free=40 << 30).stderr)
        self.assertEqual(classic.stat().st_size, 25800142848)
        self.assertEqual(part.stat().st_size, 4 << 30)
        self.assertFalse((self.root / "urls").exists())

    @unittest.skipUnless(sys.platform == "linux", "GNU stat")
    def test_resume_private_near_native(self):
        (self.bin / "stat").symlink_to(shutil.which("stat"))
        name = "weights_near_native.faf"
        directory, *rows = self.bundle("thinkingcap-qwen4-35b-a3b", name)
        target = self.root / "models" / directory
        target.mkdir(parents=True)
        part = target / f".{name}.{rows[-1].split()[2][:12]}.part"
        with part.open("wb") as f:
            f.truncate(20 << 30)
        self.engine.symlink_to(self.stub)
        self.dropin.write_text("[Service]\n")
        self.saved.write_text(f"weights = /models/{directory}/{name}\n")
        flags = ["--dry-run", "--download-only", "--model", "thinkingcap-qwen4-35b-a3b"]
        result = self.install(*flags, free=37 << 30, expected=0)
        self.assertIn("36.26 GiB to download", result.stdout)
        self.saved.write_text(f"weights = /models/{directory}/weights_speedy.faf\n")
        self.assertIn("not enough space", self.install(*flags, free=37 << 30).stderr)
        self.assertEqual(part.stat().st_size, 20 << 30)
        self.assertFalse((self.root / "urls").exists())

    @unittest.skipUnless(sys.platform == "linux", "uses the Linux downloader and flock")
    def test_cancel_and_resume(self):
        # Execute the unprivileged part, including the real lock and checksum.
        body = self.script.split("<<'DOWNLOAD'\n", 1)[1].split("\nDOWNLOAD\n", 1)[0]
        payload = b"FASTASFK" + (7).to_bytes(4, "little") + b"\x00" * 116
        (self.root / "payload.bin").write_bytes(payload)
        fake = self.root / "curl"
        fake.write_text("""#!/bin/sh
while [ "$1" != -o ]; do shift; done
cat payload.bin > "$2"
echo transferring
exec sleep 15
""")
        fake.chmod(0o755)
        digest = hashlib.sha256(payload).hexdigest()
        partial = self.root / f".weights.faf.{digest[:12]}.part"
        final = self.root / "weights.faf"
        cmd = ["bash", "-euc", body, "bash", "https://example.invalid", f"weights.faf {len(payload)} {digest}"]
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
        self.assertEqual(partial.read_bytes(), payload)
        fake.write_text("#!/bin/sh\nexit 99\n")
        subprocess.run([*cmd, str(os.getpid())], **opts, check=True, capture_output=True, timeout=5)
        self.assertFalse(partial.exists())
        self.assertEqual(final.read_bytes(), payload)
        final.write_bytes(b"y")
        failed = subprocess.run([*cmd, str(os.getpid())], **opts, capture_output=True, timeout=5)
        self.assertEqual(failed.returncode, 1)
        self.assertIn("move it aside", failed.stderr)
        self.assertEqual(final.read_bytes(), b"y")

        final.rename(partial)
        fake.write_text("#!/bin/sh\nexit 33\n")
        cmd[-1] = f"weights.faf {len(payload) + 1} {digest}"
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

    def test_download_only(self):
        # No package manager, systemctl or ACL tools. Stop at the service-user
        # boundary and check the real destination and all six transfer pins.
        (self.bin / "systemctl").unlink()
        (self.bin / "runuser").symlink_to(self.stub)
        (self.bin / "bash").symlink_to(shutil.which("bash"))
        (self.bin / "cmp").symlink_to(shutil.which("cmp"))
        self.script = self.script.replace("cd /var/lib/faf/profiles", 'cd "$TMPDIR"')
        self.engine.symlink_to(self.stub)
        model = "thinkingcap-qwen4-35b-a3b"
        for path, weights in (("/models", "weights_speedy.faf"), ("/srv/fast disk", "weights.faf"),
                              ("/srv/near", "weights_near_native.faf")):
            flags = ["--yes", "--download-only", "--model", model]
            mount = "[Service]\n"
            if path != "/models":
                mount += f'BindPaths="{path}":/models\n'
                flags += ["--models-dir", path]
            self.dropin.write_text(mount)
            profile = f"weights = /models/ThinkingCap-Qwen4-35B-A3B-faf/{weights}\napi-key = example-secret\n"
            self.saved.write_text(profile)
            active = "thinkingcap-qwen3.8-flash-next" if weights == "weights.faf" else model
            copy = profile.replace("weights_near_native.faf", "weights_speedy.faf")
            (self.root / ".active").write_text(active + "\n")
            (self.root / ".active.conf").write_text(copy)
            directory, *pins = self.bundle(model, weights)
            target = self.root / path[1:] / directory
            target.mkdir(parents=True)
            transfer = self.root / "download"
            preview = self.install(*flags, "--dry-run", manager=None, expected=0)
            self.assertNotIn("systemd", preview.stdout)
            self.assertFalse(transfer.exists())
            result = self.install(*flags, manager=None, expected=0)
            self.assertIn("Verified " + model, result.stdout)
            self.assertIn(f"--download-only --model {model} --models-dir " + path.replace(" ", "\\ "), result.stdout)
            self.assertNotIn("systemctl", result.stdout)
            self.assertNotIn("AMD driver", result.stderr)
            self.assertNotIn("example-secret", result.stdout + result.stderr)
            if active != model:
                self.assertIn("Switch to " + model, result.stdout)
            elif copy != profile:
                self.assertIn("differs from .active.conf", result.stdout)
                self.assertIn("Switch profiles without the Web UI", result.stdout)
            else:
                self.assertIn("active copy matches " + model, result.stdout)
                self.assertIn("#first-request", result.stdout)
            self.assertEqual((self.root / ".active").read_text(), active + "\n")
            self.assertEqual((self.root / ".active.conf").read_text(), copy)
            self.assertEqual(transfer.read_text().splitlines(), [str(target), *pins])
            transfer.unlink()
            self.assertFalse((self.root / "urls").exists())
            self.assertEqual(self.dropin.read_text(), mount)
            self.assertEqual(self.saved.read_text(), profile)
        if os.geteuid() == 0:
            (self.bin / "cmp").unlink()
        else:
            (self.root / "expired").touch()
        result = self.install(*flags, manager=None, expected=0)
        self.assertIn("Could not verify which profile", result.stdout)
        self.assertNotIn("example-secret", result.stdout + result.stderr)

    def test_download_only_requires_existing_layout(self):
        flags = ["--download-only", "--dry-run", "--model", "mistral5-nano"]
        self.assertIn("requires --model", self.install("--download-only").stderr)
        self.assertIn("requires --model", self.install(*flags, "--model", "none").stderr)
        for option in (["--webui"], ["--no-webui"], ["--version", "2.3.0"]):
            self.assertIn("cannot change", self.install(*flags, *option).stderr)
        self.assertIn("existing installation", self.install(*flags).stderr)
        self.engine.symlink_to(self.stub)
        self.assertIn("existing installation", self.install(*flags).stderr)
        self.dropin.write_text("[Service]\nBindPaths=/other:/models\n")
        self.assertIn("cannot verify", self.install(*flags).stderr)
        self.dropin.write_text('[Service]\nBindPaths="/srv/faf":/models\nBindPaths=/other:/models\n')
        self.assertIn("cannot verify", self.install(*flags, "--models-dir", "/srv/faf").stderr)
        self.dropin.write_text('[Service]\nBindPaths="/srv/fast disk:/models"\n')
        self.assertIn("repeat --models-dir", self.install(*flags).stderr)
        self.assertIn("already configured", self.install(*flags, "--models-dir", "/srv/wrong").stderr)
        self.assertIn("missing model directory", self.install(*flags, "--models-dir", "/srv/fast disk").stderr)
        self.assertFalse((self.root / "urls").exists())

    def test_no_terminal(self):
        self.assertIn("--yes", self.install().stderr)
        self.assertFalse((self.root / "urls").exists())

    def test_auto_add_user_to_faf_group(self):
        script = INSTALLER.read_text()
        start = script.index("added_faf_group=")
        end = script.index("if [[ $model != none ]]; then\n    bundle", start)
        block = script[start:end]
        for sudo_user, groups, want_add in (
            ("alice", "alice wheel", True),
            ("bob", "bob faf wheel", False),
            ("root", "root", False),
        ):
            with self.subTest(sudo_user=sudo_user, groups=groups):
                with tempfile.TemporaryDirectory() as d:
                    log = Path(d) / "usermod.log"
                    harness = (
                        f"set -euo pipefail\ndownload_only=0\nSUDO_USER={sudo_user}\n"
                        f"id() {{ if [[ $1 == -nG ]]; then echo '{groups}'; else echo 'uid=1000'; fi; }}\n"
                        f"usermod() {{ echo \"$*\" >> '{log}'; }}\n"
                        f"root() {{ \"$@\"; }}\n"
                        + block
                        + 'printf "ADDED=%s\\n" "$added_faf_group"\n'
                    )
                    res = subprocess.run(["bash", "-c", harness], capture_output=True, text=True, check=True)
                    if want_add:
                        self.assertEqual(res.stdout.strip(), f"ADDED={sudo_user}")
                        self.assertEqual(log.read_text().strip(), f"-aG faf {sudo_user}")
                    else:
                        self.assertEqual(res.stdout.strip(), "ADDED=")
                        self.assertFalse(log.exists())

    def test_invalid_input(self):
        for args in (["--bogus"], ["--version", "../latest"], ["--model", "unknown"],
                     ["--models-dir"], ["--models-dir", "relative"], ["--models-dir", "/mnt/../etc"],
                     ["--models-dir", "/mnt/%u"], ["--models-dir", "/mnt/a\nExecStart=bad"]):
            with self.subTest(args=args):
                self.install("-y", *args)
                self.assertFalse((self.root / "urls").exists())


if __name__ == "__main__":
    unittest.main()
