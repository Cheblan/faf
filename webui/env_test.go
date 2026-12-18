package main

import (
	"os"
	"path/filepath"
	"testing"
)

func TestDetectDeployMode(t *testing.T) {
	noFile := func(string) bool { return false }
	noEnv := func(string) string { return "" }

	if got := detectDeployMode("podman", noFile, noEnv); got != "container" {
		t.Fatalf("podman runtime: got %q, want container", got)
	}
	if got := detectDeployMode("supervisor", func(p string) bool { return p == "/run/.containerenv" }, noEnv); got != "container" {
		t.Fatalf(".containerenv: got %q, want container", got)
	}
	if got := detectDeployMode("supervisor", func(p string) bool { return p == "/.dockerenv" }, noEnv); got != "container" {
		t.Fatalf(".dockerenv: got %q, want container", got)
	}
	if got := detectDeployMode("supervisor", noFile, func(k string) string {
		if k == "container" {
			return "podman"
		}
		return ""
	}); got != "container" {
		t.Fatalf("container env: got %q, want container", got)
	}
	if got := detectDeployMode("supervisor", noFile, func(k string) string {
		if k == "INVOCATION_ID" {
			return "abc123"
		}
		return ""
	}); got != "systemd" {
		t.Fatalf("INVOCATION_ID: got %q, want systemd", got)
	}
	if got := detectDeployMode("supervisor", noFile, func(k string) string {
		if k == "JOURNAL_STREAM" {
			return "8:12345"
		}
		return ""
	}); got != "systemd" {
		t.Fatalf("JOURNAL_STREAM: got %q, want systemd", got)
	}
	if got := detectDeployMode("supervisor", noFile, noEnv); got != "bare" {
		t.Fatalf("bare: got %q, want bare", got)
	}
}

func TestCheckPathAccess(t *testing.T) {
	dir := t.TempDir()
	okFile := filepath.Join(dir, "weights.faf")
	if err := os.WriteFile(okFile, []byte("ok"), 0o644); err != nil {
		t.Fatal(err)
	}
	if got := checkPathAccess(pathCheckRequest{Key: "weights", Path: okFile, Mode: "read"}, "bare"); got.Status != "ok" {
		t.Fatalf("existing readable file: got %+v", got)
	}
	missingFile := filepath.Join(dir, "missing.faf")
	if got := checkPathAccess(pathCheckRequest{Key: "weights", Path: missingFile, Mode: "read"}, "bare"); got.Status != "not_found" {
		t.Fatalf("missing file: got %+v, want not_found", got)
	}
	cacheDir := filepath.Join(dir, "prompt-cache")
	if got := checkPathAccess(pathCheckRequest{Key: "prompt-cache-dir", Path: cacheDir, Mode: "write"}, "bare"); got.Status != "ok" {
		t.Fatalf("writable parent for new cache dir: got %+v, want ok", got)
	}
	// Non-root EACCES check (skip if running as root).
	if os.Geteuid() != 0 {
		roDir := filepath.Join(dir, "ro")
		if err := os.Mkdir(roDir, 0o555); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = os.Chmod(roDir, 0o755) })
		if got := checkPathAccess(pathCheckRequest{Key: "prompt-cache-dir", Path: filepath.Join(roDir, "cache"), Mode: "write"}, "systemd"); got.Status != "permission_denied" {
			t.Fatalf("read-only cache dir: got %+v, want permission_denied", got)
		}
	}
	if got := permStatus("/home/alice/models/weights.faf", "systemd"); got != "protect_home" {
		t.Fatalf("systemd /home path: got %q, want protect_home", got)
	}
	if got := permStatus("/models/weights.faf", "systemd"); got != "permission_denied" {
		t.Fatalf("systemd /models path: got %q, want permission_denied", got)
	}
}
