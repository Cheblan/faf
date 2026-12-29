package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestModelsListAndJSON(t *testing.T) {
	var out, errBuf bytes.Buffer
	code := run(context.Background(), []string{"--json", "models", "list"}, &out, &errBuf)
	if code != 0 {
		t.Fatalf("code=%d stderr=%s", code, errBuf.String())
	}
	var cat []map[string]any
	if err := json.Unmarshal(out.Bytes(), &cat); err != nil {
		t.Fatal(err)
	}
	if len(cat) == 0 {
		t.Fatal("empty catalog")
	}
}

func TestProfilesAndAutostart(t *testing.T) {
	dir := t.TempDir()
	conf := filepath.Join(dir, "demo.conf")
	if err := os.WriteFile(conf, []byte("model-id = demo\nport = 5399\nslots = 2\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	var out, errBuf bytes.Buffer
	if code := run(context.Background(), []string{"--profiles", dir, "--checker", "/nonexistent", "profiles", "use", "demo.conf", "--no-restart"}, &out, &errBuf); code != 0 {
		t.Fatalf("profiles use failed: code=%d stderr=%s", code, errBuf.String())
	}
	out.Reset()
	if code := run(context.Background(), []string{"--profiles", dir, "profiles", "list"}, &out, &errBuf); code != 0 {
		t.Fatalf("profiles list failed: code=%d stderr=%s", code, errBuf.String())
	}
	if !strings.Contains(out.String(), "* demo.conf") {
		t.Fatalf("expected active marker, got:\n%s", out.String())
	}
	out.Reset()
	if code := run(context.Background(), []string{"--profiles", dir, "autostart", "on"}, &out, &errBuf); code != 0 {
		t.Fatalf("autostart on failed: code=%d stderr=%s", code, errBuf.String())
	}
	out.Reset()
	if code := run(context.Background(), []string{"--profiles", dir, "autostart"}, &out, &errBuf); code != 0 {
		t.Fatalf("autostart get failed: code=%d stderr=%s", code, errBuf.String())
	}
	if strings.TrimSpace(out.String()) != "on" {
		t.Fatalf("got %q, want on", out.String())
	}
}

func TestLifecycleAgainstMockSupervisor(t *testing.T) {
	sock := filepath.Join(t.TempDir(), "control.sock")
	ln, err := net.Listen("unix", sock)
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	mux := http.NewServeMux()
	mux.HandleFunc("GET /v1/status", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"status":"running","running":true,"deploy_mode":"container","engine_user":"root"}`))
	})
	mux.HandleFunc("POST /v1/restart", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusNoContent)
	})
	mux.HandleFunc("GET /v1/logs", func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte("line1\nline2\n"))
	})
	srv := &http.Server{Handler: mux}
	go srv.Serve(ln)
	defer srv.Close()

	var out, errBuf bytes.Buffer
	if code := run(context.Background(), []string{"--socket", sock, "--engine-url", "http://127.0.0.1:1", "--json", "status"}, &out, &errBuf); code != 0 {
		t.Fatalf("status failed: code=%d stderr=%s", code, errBuf.String())
	}
	if !strings.Contains(out.String(), `"running"`) {
		t.Fatalf("unexpected status json: %s", out.String())
	}
	out.Reset()
	if code := run(context.Background(), []string{"--socket", sock, "restart"}, &out, &errBuf); code != 0 {
		t.Fatalf("restart failed: code=%d stderr=%s", code, errBuf.String())
	}
	out.Reset()
	if code := run(context.Background(), []string{"--socket", sock, "logs", "--tail", "10"}, &out, &errBuf); code != 0 {
		t.Fatalf("logs failed: code=%d stderr=%s", code, errBuf.String())
	}
	if !strings.Contains(out.String(), "line2") {
		t.Fatalf("unexpected logs: %s", out.String())
	}
}

func TestDiagCommand(t *testing.T) {
	profDir := t.TempDir()
	conf := "model-id = diag-demo\napi-key = cli-secret-xyz\nweights = /home/carol/models/weights.faf\nport = 59997\n"
	if err := os.WriteFile(filepath.Join(profDir, "demo.conf"), []byte(conf), 0o660); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(profDir, ".active.conf"), []byte(conf), 0o660); err != nil {
		t.Fatal(err)
	}
	var out, errBuf bytes.Buffer
	code := run(context.Background(), []string{"--profiles", profDir, "--engine-url", "http://127.0.0.1:1", "diag", "--redact-home"}, &out, &errBuf)
	if code != 0 {
		t.Fatalf("diag failed: code=%d stderr=%s", code, errBuf.String())
	}
	md := out.String()
	if strings.Contains(md, "cli-secret-xyz") || strings.Contains(md, "/home/carol") {
		t.Fatalf("secret/home leaked:\n%s", md)
	}
	if !strings.Contains(md, "# faf diagnostic report") || !strings.Contains(md, "api-key = [REDACTED]") {
		t.Fatalf("unexpected markdown:\n%s", md)
	}
	tgzPath := filepath.Join(t.TempDir(), "report.tar.gz")
	out.Reset()
	errBuf.Reset()
	code = run(context.Background(), []string{"--profiles", profDir, "--engine-url", "http://127.0.0.1:1", "diag", "--redact-home", "--out", tgzPath}, &out, &errBuf)
	if code != 0 {
		t.Fatalf("diag --out tar.gz failed: code=%d stderr=%s", code, errBuf.String())
	}
	if fi, err := os.Stat(tgzPath); err != nil || fi.Size() == 0 {
		t.Fatalf("tar.gz missing or empty: err=%v", err)
	}
}
