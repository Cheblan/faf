package diag

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"context"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestSanitizeConfAndRedact(t *testing.T) {
	conf := strings.Join([]string{
		"model-id = qwen4",
		"api-key = super-secret-12345",
		"hf_token = hf_ABCDEF",
		"weights = /home/alice/models/weights.faf",
		"slots = 4 # keep comment",
	}, "\n")
	got := SanitizeConf(conf, true)
	if strings.Contains(got, "super-secret-12345") || strings.Contains(got, "hf_ABCDEF") {
		t.Fatalf("secret leaked:\n%s", got)
	}
	if strings.Contains(got, "/home/alice") {
		t.Fatalf("home path leaked:\n%s", got)
	}
	if !strings.Contains(got, "api-key = [REDACTED]") || !strings.Contains(got, "slots = 4 # keep comment") {
		t.Fatalf("unexpected sanitized conf:\n%s", got)
	}
	logLine := "GET /v1/models Authorization: Bearer tok_xyz999 from /home/bob/work"
	rl := RedactText(logLine, true)
	if strings.Contains(rl, "tok_xyz999") || strings.Contains(rl, "/home/bob") {
		t.Fatalf("log secret/home leaked: %s", rl)
	}
}

func TestCollectRenderMarkdownAndTarGz(t *testing.T) {
	profDir := t.TempDir()
	conf := "model-id = demo\napi-key = topsecret\nport = 59999\n"
	if err := os.WriteFile(filepath.Join(profDir, "demo.conf"), []byte(conf), 0o660); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(profDir, ".active.conf"), []byte(conf), 0o660); err != nil {
		t.Fatal(err)
	}
	rep := Collect(context.Background(), Options{
		Version:    "2.3.0-test",
		Component:  "faf",
		Profiles:   profDir,
		EngineURL:  "http://127.0.0.1:1",
		RedactHome: true,
		Logs: []string{
			"2026-12-29 INF server started",
			"2026-12-29 WRN api_key=mysecret",
			"2026-12-29 ERR boom at /home/user/model.faf",
		},
	})
	md := rep.RenderMarkdown()
	if strings.Contains(md, "topsecret") || strings.Contains(md, "mysecret") || strings.Contains(md, "/home/user") {
		t.Fatalf("secret leaked in markdown:\n%s", md)
	}
	if !strings.Contains(md, "# faf diagnostic report") || !strings.Contains(md, "demo.conf") || !strings.Contains(md, "boom") {
		t.Fatalf("missing expected content in markdown:\n%s", md)
	}

	tgz, err := rep.RenderTarGz()
	if err != nil {
		t.Fatal(err)
	}
	gr, err := gzip.NewReader(bytes.NewReader(tgz))
	if err != nil {
		t.Fatal(err)
	}
	defer gr.Close()
	tr := tar.NewReader(gr)
	seen := map[string]bool{}
	for {
		hdr, err := tr.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			t.Fatal(err)
		}
		body, err := io.ReadAll(tr)
		if err != nil {
			t.Fatal(err)
		}
		if strings.Contains(string(body), "topsecret") || strings.Contains(string(body), "mysecret") {
			t.Fatalf("secret leaked in %s", hdr.Name)
		}
		seen[hdr.Name] = true
	}
	for _, want := range []string{"report.md", "report.json", "engine.log"} {
		if !seen[want] {
			t.Fatalf("missing %s in tar.gz (got %v)", want, seen)
		}
	}
}
