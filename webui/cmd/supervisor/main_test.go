package main

import (
	"context"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func unixClient(sock string) *http.Client {
	return &http.Client{Transport: &http.Transport{
		DisableKeepAlives: true,
		DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
			var d net.Dialer
			return d.DialContext(ctx, "unix", sock)
		},
	}}
}

func TestAutostartBeforeDownload(t *testing.T) {
	dir := t.TempDir()
	cfg := filepath.Join(dir, "fallback.conf")
	weights := filepath.Join(dir, "model weights.faf")
	if err := os.WriteFile(cfg, []byte("# weights = /ignored\n weights = "+weights+" # model\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	s := newSupervisor("unused", filepath.Join(dir, ".active.conf"), cfg, nil, time.Second, 1)
	// Default (missing .webui.json): autostart disabled so weights are never touched on fresh install.
	if err := s.checkAutostart(); err == nil || !strings.Contains(err.Error(), "autostart_on_boot is disabled") {
		t.Fatalf("expected autostart disabled by default, got %v", err)
	}
	// Explicit false stays disabled even when weights exist.
	if err := os.WriteFile(weights, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, ".webui.json"), []byte(`{"autostart_on_boot":false}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := s.checkAutostart(); err == nil || !strings.Contains(err.Error(), "autostart_on_boot is disabled") {
		t.Fatalf("expected autostart disabled when false, got %v", err)
	}
	// When enabled in .webui.json, missing weights still defers startup.
	if err := os.Remove(weights); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, ".webui.json"), []byte(`{"autostart_on_boot":true}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := s.checkAutostart(); !os.IsNotExist(err) || !strings.Contains(err.Error(), weights) {
		t.Fatalf("expected to defer missing weights, got %v", err)
	}
	s.extraArgs = []string{"--weights", "/override.faf"}
	if err := s.checkAutostart(); err != nil {
		t.Fatalf("unexpected check with command-line overrides: %v", err)
	}
	s.extraArgs = nil
	if err := os.WriteFile(weights, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := s.checkAutostart(); err != nil {
		t.Fatal(err)
	}
	// state.json takes precedence over legacy .webui.json.
	if err := os.WriteFile(filepath.Join(dir, "state.json"), []byte(`{"autostart_on_boot":false}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := s.checkAutostart(); err == nil || !strings.Contains(err.Error(), "autostart_on_boot is disabled") {
		t.Fatalf("expected state.json false to override legacy .webui.json, got %v", err)
	}
}

func TestSupervisorLifecycleAndLogs(t *testing.T) {
	dir := t.TempDir()
	sock := filepath.Join(dir, "control.sock")
	cfg := filepath.Join(dir, "server.conf")
	if err := os.WriteFile(cfg, []byte("port = 5300\n"), 0o640); err != nil {
		t.Fatal(err)
	}
	script := filepath.Join(dir, "mock_server.sh")
	body := "#!/bin/sh\n" +
		"trap 'echo \"bye from $2\"; exit 0' TERM INT\n" +
		"echo \"started cfg=$2\"\n" +
		"echo \"stderr line\" >&2\n" +
		"while true; do sleep 0.05; done\n"
	if err := os.WriteFile(script, []byte(body), 0o755); err != nil {
		t.Fatal(err)
	}

	ln, err := net.Listen("unix", sock)
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()

	sup := newSupervisor(script, cfg, "", []string{"--log-level", "info"}, 3*time.Second, 100)
	srv := &http.Server{Handler: sup.handler()}
	go func() { _ = srv.Serve(ln) }()
	defer srv.Close()

	c := unixClient(sock)

	// 1. Initial status is stopped.
	resp, err := c.Get("http://sup/v1/status")
	if err != nil {
		t.Fatal(err)
	}
	var st statusPayload
	_ = json.NewDecoder(resp.Body).Decode(&st)
	resp.Body.Close()
	if st.Status != "stopped" || st.Running {
		t.Fatalf("unexpected initial status: %+v", st)
	}

	// 2. Start -> 204, second start -> 304.
	r1, err := c.Post("http://sup/v1/start", "", nil)
	if err != nil {
		t.Fatal(err)
	}
	r1.Body.Close()
	if r1.StatusCode != http.StatusNoContent {
		t.Fatalf("start status=%d, want 204", r1.StatusCode)
	}
	r2, err := c.Post("http://sup/v1/start", "", nil)
	if err != nil {
		t.Fatal(err)
	}
	r2.Body.Close()
	if r2.StatusCode != http.StatusNotModified {
		t.Fatalf("second start status=%d, want 304", r2.StatusCode)
	}

	// 3. Poll logs until child output appears.
	deadline := time.Now().Add(3 * time.Second)
	var logText string
	for time.Now().Before(deadline) {
		lr, err := c.Get("http://sup/v1/logs?tail=50")
		if err != nil {
			t.Fatal(err)
		}
		b, _ := io.ReadAll(lr.Body)
		lr.Body.Close()
		logText = string(b)
		if strings.Contains(logText, "started cfg="+cfg) && strings.Contains(logText, "stderr line") {
			break
		}
		time.Sleep(25 * time.Millisecond)
	}
	if !strings.Contains(logText, "started cfg="+cfg) {
		t.Fatalf("expected child log line, got %q", logText)
	}

	// 4. Restart -> 204, still running.
	rr, err := c.Post("http://sup/v1/restart", "", nil)
	if err != nil {
		t.Fatal(err)
	}
	rr.Body.Close()
	if rr.StatusCode != http.StatusNoContent {
		t.Fatalf("restart status=%d, want 204", rr.StatusCode)
	}
	sr, _ := c.Get("http://sup/v1/status")
	_ = json.NewDecoder(sr.Body).Decode(&st)
	sr.Body.Close()
	if st.Status != "running" || !st.Running {
		t.Fatalf("after restart status=%+v", st)
	}

	// 5. Stop -> 204, second stop -> 304.
	st1, err := c.Post("http://sup/v1/stop", "", nil)
	if err != nil {
		t.Fatal(err)
	}
	st1.Body.Close()
	if st1.StatusCode != http.StatusNoContent {
		t.Fatalf("stop status=%d, want 204", st1.StatusCode)
	}
	st2, err := c.Post("http://sup/v1/stop", "", nil)
	if err != nil {
		t.Fatal(err)
	}
	st2.Body.Close()
	if st2.StatusCode != http.StatusNotModified {
		t.Fatalf("second stop status=%d, want 304", st2.StatusCode)
	}
}

func TestStartupErrorHints(t *testing.T) {
	for line, want := range map[string]string{
		"fatal: hipErrorNoDevice (no ROCm-capable device is detected)": "/dev/kfd",
		"libamdhip64.so.7: cannot open shared object file":             "HIP 7",
		"version 'GLIBC_2.43' not found":                               "glibc",
		"unknown error in private file":                                "exit status 1",
	} {
		if got := exitMessage(1, "", line); !strings.Contains(got, want) || strings.Contains(got, line) {
			t.Fatalf("exitMessage(%q) = %q, want %q", line, got, want)
		}
	}
}

func TestSupervisorCrashReportsExited(t *testing.T) {
	dir := t.TempDir()
	cfg := filepath.Join(dir, "server.conf")
	_ = os.WriteFile(cfg, []byte("port = 5300\n"), 0o640)
	script := filepath.Join(dir, "crash.sh")
	_ = os.WriteFile(script, []byte("#!/bin/sh\necho 'boom'\nexit 7\n"), 0o755)

	sup := newSupervisor(script, cfg, "", nil, time.Second, 50)
	if _, err := sup.start(); err != nil {
		t.Fatal(err)
	}
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		st := sup.snapshot()
		if st.Status == "exited" {
			if st.ExitCode != 7 || st.Running || st.Error != "exit status 7" {
				t.Fatalf("unexpected crash state: %+v", st)
			}
			return
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for exited status, got %+v", sup.snapshot())
}
