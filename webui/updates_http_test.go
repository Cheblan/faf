package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"faf/webui/internal/loras"
	"faf/webui/internal/models"
)

func TestCheckUpdatesEndpoints(t *testing.T) {
	const (
		loraRepo  = "org/test-lora"
		modelRepo = "org/test-model"
		oldSHA    = "1111111111111111111111111111111111111111"
		newSHA    = "2222222222222222222222222222222222222222"
	)
	cfgBytes := []byte(`{"peft_type":"LORA","base_model_name_or_path":"Qwen/Qwen4-35B-A3B","r":4,"lora_alpha":8,"target_modules":["q_proj"]}`)
	sum := sha256.Sum256([]byte("old"))
	oldW := hex.EncodeToString(sum[:])

	hf := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasPrefix(r.URL.Path, "/api/models/"+loraRepo):
			_ = json.NewEncoder(w).Encode(map[string]any{
				"sha": newSHA,
				"siblings": []map[string]any{
					{"rfilename": "adapter_config.json", "size": len(cfgBytes)},
					{"rfilename": "adapter_model.safetensors", "size": 100, "lfs": map[string]any{"sha256": "deadbeef"}},
				},
			})
		case strings.HasPrefix(r.URL.Path, "/api/models/"+modelRepo):
			_ = json.NewEncoder(w).Encode(map[string]any{
				"sha": newSHA,
				"siblings": []map[string]any{
					{"rfilename": "weights.faf", "size": 100, "lfs": map[string]any{"sha256": "cafebabe"}},
				},
			})
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer hf.Close()

	modelsDir := t.TempDir()
	profDir := t.TempDir()
	loraDir := filepath.Join(modelsDir, loras.Subdir, "org-test-lora")
	if err := os.MkdirAll(loraDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(loraDir, "adapter_config.json"), cfgBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(loraDir, "adapter_model.safetensors"), []byte("old"), 0o644); err != nil {
		t.Fatal(err)
	}
	lm, _ := json.Marshal(loras.Meta{
		Repo:          loraRepo,
		Revision:      oldSHA,
		TrackRef:      "main",
		CommitSHA:     oldSHA,
		WeightsSHA256: oldW,
		DownloadedAt:  "2026-01-01T00:00:00Z",
	})
	if err := os.WriteFile(filepath.Join(loraDir, loras.MetaFile), lm, 0o644); err != nil {
		t.Fatal(err)
	}

	mDir := filepath.Join(modelsDir, "test-model")
	if err := os.MkdirAll(mDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := models.WriteManifestPath(mDir, models.Manifest{
		Repo:      modelRepo,
		Revision:  "main",
		CommitSHA: oldSHA,
		Files:     []models.ManifestFile{{Name: "weights.faf", Size: 100, SHA256: oldW}},
	}); err != nil {
		t.Fatal(err)
	}

	a := &app{dir: profDir, modelsDir: modelsDir}
	a.loras.hfBase = hf.URL
	a.downloads.hfAPIBase = hf.URL
	a.downloads.client = *hf.Client()
	a.initLoras()

	// POST /api/loras/check-updates
	req1 := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:5388/api/loras/check-updates", bytes.NewReader([]byte("{}")))
	req1.Header.Set("Content-Type", "application/json")
	rec1 := httptest.NewRecorder()
	a.ServeHTTP(rec1, req1)
	if rec1.Code != http.StatusOK {
		t.Fatalf("loras check-updates HTTP %d: %s", rec1.Code, rec1.Body.String())
	}
	var lr loras.UpdateCheckResponse
	if err := json.Unmarshal(rec1.Body.Bytes(), &lr); err != nil {
		t.Fatal(err)
	}
	if len(lr.Items) != 1 || !lr.Items[0].UpdateAvailable {
		t.Fatalf("expected lora update available, got %+v", lr.Items)
	}

	// POST /api/models/check-updates
	req2 := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:5388/api/models/check-updates", bytes.NewReader([]byte("{}")))
	req2.Header.Set("Content-Type", "application/json")
	rec2 := httptest.NewRecorder()
	a.ServeHTTP(rec2, req2)
	if rec2.Code != http.StatusOK {
		t.Fatalf("models check-updates HTTP %d: %s", rec2.Code, rec2.Body.String())
	}
	var mr models.UpdateCheckResponse
	if err := json.Unmarshal(rec2.Body.Bytes(), &mr); err != nil {
		t.Fatal(err)
	}
	if len(mr.Models) != 1 || !mr.Models[0].UpdateAvailable {
		t.Fatalf("expected model update available, got %+v", mr.Models)
	}

	// #2: Secondary scan_dirs folder (outside defaultScanDirs()[0]) must be scanned.
	secondary := t.TempDir()
	secModelDir := filepath.Join(secondary, "sec-faf")
	if err := os.MkdirAll(secModelDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := models.WriteManifestPath(secModelDir, models.Manifest{
		Repo:      modelRepo,
		Revision:  "main",
		CommitSHA: oldSHA,
		Files:     []models.ManifestFile{{Name: "weights.faf", Size: 100, SHA256: oldW}},
	}); err != nil {
		t.Fatal(err)
	}
	cfgJSON := `{"setup_done":true,"scan_dirs":["` + modelsDir + `","` + secondary + `"]}`
	if err := os.WriteFile(filepath.Join(profDir, ".webui.json"), []byte(cfgJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	req3 := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:5388/api/models/check-updates", bytes.NewReader([]byte("{}")))
	req3.Header.Set("Content-Type", "application/json")
	rec3 := httptest.NewRecorder()
	a.ServeHTTP(rec3, req3)
	if rec3.Code != http.StatusOK {
		t.Fatalf("secondary scan_dirs check-updates HTTP %d: %s", rec3.Code, rec3.Body.String())
	}
	var mr2 models.UpdateCheckResponse
	if err := json.Unmarshal(rec3.Body.Bytes(), &mr2); err != nil {
		t.Fatal(err)
	}
	if len(mr2.Models) != 2 {
		t.Fatalf("expected 2 models (primary + secondary scan_dir), got %+v", mr2.Models)
	}
}
