package main

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type diagMockRuntime struct {
	state    *runtimeState
	logLines []string
}

func (m *diagMockRuntime) kind() string                  { return "supervisor" }
func (m *diagMockRuntime) target() string                { return "/tmp/mock.sock" }
func (m *diagMockRuntime) missingMsg() string            { return "" }
func (m *diagMockRuntime) unavailableHint() string       { return "" }
func (m *diagMockRuntime) missingHint() string           { return "" }
func (m *diagMockRuntime) inspect() (*runtimeState, error) { return m.state, nil }
func (m *diagMockRuntime) start() error                  { return nil }
func (m *diagMockRuntime) stop() error                   { return nil }
func (m *diagMockRuntime) logs(tail int) ([]string, error) { return m.logLines, nil }

func TestDiagEndpointRedactsSecretsAndHome(t *testing.T) {
	profDir := t.TempDir()
	conf := "model-id = test-model\napi-key = super-secret-key\nweights = /home/alice/models/weights.faf\nport = 59998\n"
	must(t, os.WriteFile(filepath.Join(profDir, "demo.conf"), []byte(conf), 0o660))
	must(t, os.WriteFile(filepath.Join(profDir, ".active"), []byte("demo.conf\n"), 0o660))
	must(t, os.WriteFile(filepath.Join(profDir, ".active.conf"), []byte(conf), 0o660))

	fake := &diagMockRuntime{
		state: &runtimeState{Status: "running", Running: true, DeployMode: "systemd", EngineUser: "faf"},
		logLines: []string{
			"2026-12-29 INF engine ready",
			"2026-12-29 WRN Authorization: Bearer bearer-secret-123",
			"2026-12-29 ERR read failed at /home/bob/cache/file",
		},
	}
	a := &app{dir: profDir, modelsDir: t.TempDir(), rt: fake}

	// Markdown
	req := httptest.NewRequest(http.MethodGet, "/api/diag?format=md&redact_home=1&tail=50", nil)
	req.Host = "127.0.0.1:5380"
	rec := httptest.NewRecorder()
	a.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("md status=%d body=%s", rec.Code, rec.Body.String())
	}
	if ct := rec.Header().Get("Content-Type"); !strings.HasPrefix(ct, "text/markdown") {
		t.Fatalf("unexpected md content-type: %q", ct)
	}
	body := rec.Body.String()
	for _, secret := range []string{"super-secret-key", "bearer-secret-123", "/home/alice", "/home/bob"} {
		if strings.Contains(body, secret) {
			t.Fatalf("leaked %q in markdown:\n%s", secret, body)
		}
	}
	if !strings.Contains(body, "demo.conf") || !strings.Contains(body, "api-key = [REDACTED]") {
		t.Fatalf("missing expected content in markdown:\n%s", body)
	}

	// tar.gz
	req = httptest.NewRequest(http.MethodGet, "/api/diag?format=tar.gz&redact_home=1", nil)
	req.Host = "127.0.0.1:5380"
	rec = httptest.NewRecorder()
	a.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("tar.gz status=%d body=%s", rec.Code, rec.Body.String())
	}
	if ct := rec.Header().Get("Content-Type"); ct != "application/gzip" {
		t.Fatalf("unexpected tar.gz content-type: %q", ct)
	}
	gr, err := gzip.NewReader(bytes.NewReader(rec.Body.Bytes()))
	must(t, err)
	defer gr.Close()
	tr := tar.NewReader(gr)
	seen := map[string]bool{}
	for {
		hdr, err := tr.Next()
		if err == io.EOF {
			break
		}
		must(t, err)
		data, err := io.ReadAll(tr)
		must(t, err)
		for _, secret := range []string{"super-secret-key", "bearer-secret-123", "/home/alice", "/home/bob"} {
			if strings.Contains(string(data), secret) {
				t.Fatalf("leaked %q in %s", secret, hdr.Name)
			}
		}
		seen[hdr.Name] = true
	}
	for _, want := range []string{"report.md", "report.json", "engine.log"} {
		if !seen[want] {
			t.Fatalf("missing %s in tar.gz (got %v)", want, seen)
		}
	}

	// Bad format
	req = httptest.NewRequest(http.MethodGet, "/api/diag?format=zip", nil)
	req.Host = "127.0.0.1:5380"
	rec = httptest.NewRecorder()
	a.ServeHTTP(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("bad format status=%d, want 400", rec.Code)
	}
}
