package models

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

func TestCheckUpdates(t *testing.T) {
	const (
		repo   = "org/demo-faf"
		oldSHA = "1111111111111111111111111111111111111111"
		newSHA = "2222222222222222222222222222222222222222"
	)
	var mu sync.Mutex
	curSHA := oldSHA
	curHash := "aaaa"
	var status int

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		sha, h, st := curSHA, curHash, status
		mu.Unlock()
		if st != 0 {
			w.WriteHeader(st)
			return
		}
		if strings.HasPrefix(r.URL.Path, "/api/models/"+repo) {
			_ = json.NewEncoder(w).Encode(map[string]any{
				"sha": sha,
				"siblings": []map[string]any{
					{"rfilename": "weights.faf", "size": 100, "lfs": map[string]any{"sha256": h}},
				},
			})
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer srv.Close()

	root := t.TempDir()
	dir := filepath.Join(root, "demo-faf")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := WriteManifestPath(dir, Manifest{
		Repo:      repo,
		Revision:  "main",
		CommitSHA: oldSHA,
		Files:     []ManifestFile{{Name: "weights.faf", Size: 100, SHA256: "aaaa"}},
	}); err != nil {
		t.Fatal(err)
	}

	// Same hash & commit -> up to date.
	res := CheckUpdates(context.Background(), srv.Client(), srv.URL, []string{root}, nil)
	if len(res.Models) != 1 || res.Models[0].UpdateAvailable || res.Models[0].Error != "" {
		t.Fatalf("expected up to date, got %+v", res.Models)
	}

	// Unrelated README commit (new SHA, identical LFS hash) -> no false positive.
	mu.Lock()
	curSHA = newSHA
	mu.Unlock()
	res = CheckUpdates(context.Background(), srv.Client(), srv.URL, []string{root}, nil)
	if len(res.Models) != 1 || res.Models[0].UpdateAvailable {
		t.Fatalf("expected no false update, got %+v", res.Models)
	}

	// Changed LFS hash -> update available.
	mu.Lock()
	curHash = "bbbb"
	mu.Unlock()
	res = CheckUpdates(context.Background(), srv.Client(), srv.URL, []string{root}, nil)
	if len(res.Models) != 1 || !res.Models[0].UpdateAvailable || len(res.Models[0].ChangedFiles) != 1 {
		t.Fatalf("expected update available, got %+v", res.Models)
	}

	// Clean error on HTTP 403.
	mu.Lock()
	status = http.StatusForbidden
	mu.Unlock()
	res = CheckUpdates(context.Background(), srv.Client(), srv.URL, []string{root}, nil)
	if len(res.Models) != 1 || res.Models[0].Error == "" {
		t.Fatalf("expected clean error on 403, got %+v", res.Models)
	}

	// Fallback target works when dir has no .faf-model.json.
	emptyRoot := t.TempDir()
	mu.Lock()
	status = 0
	mu.Unlock()
	res = CheckUpdates(context.Background(), srv.Client(), srv.URL, []string{emptyRoot}, []UpdateTarget{{
		ID:       "cat-1",
		Dir:      "demo-faf",
		Name:     "Demo",
		Repo:     repo,
		TrackRef: "main",
		Files:    []ManifestFile{{Name: "weights.faf", Size: 100, SHA256: "aaaa"}},
	}})
	if len(res.Models) != 1 || !res.Models[0].UpdateAvailable || res.Models[0].ID != "cat-1" {
		t.Fatalf("expected fallback update available, got %+v", res.Models)
	}

	// Fallback target with empty manifest/size/SHA256 MUST NOT silently report UP TO DATE.
	res = CheckUpdates(context.Background(), srv.Client(), srv.URL, []string{emptyRoot}, []UpdateTarget{{
		ID:       "cat-1",
		Dir:      "demo-faf",
		Name:     "Demo",
		Repo:     repo,
		TrackRef: "main",
		Files:    []ManifestFile{{Name: "weights.faf"}},
	}})
	if len(res.Models) != 1 || res.Models[0].Error == "" {
		t.Fatalf("expected explicit error when nothing can be compared, got %+v", res.Models)
	}

	// Fallback target reading local file from disk detects size mismatch without .faf-model.json,
	// and marks same-size file without hash/commit as Unverified instead of silently UP TO DATE.
	noMetaRoot := t.TempDir()
	noMetaDir := filepath.Join(noMetaRoot, "demo-faf")
	if err := os.MkdirAll(noMetaDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(noMetaDir, "weights.faf"), make([]byte, 90), 0o644); err != nil {
		t.Fatal(err)
	}
	res = CheckUpdates(context.Background(), srv.Client(), srv.URL, []string{noMetaRoot}, []UpdateTarget{{
		ID:       "cat-1",
		Dir:      "demo-faf",
		LocalDir: noMetaDir,
		Name:     "Demo",
		Repo:     repo,
		TrackRef: "main",
		Files:    []ManifestFile{{Name: "weights.faf"}},
	}})
	if len(res.Models) != 1 || !res.Models[0].UpdateAvailable || len(res.Models[0].ChangedFiles) != 1 {
		t.Fatalf("expected fallback size-mismatch update via disk stat, got %+v", res.Models)
	}

	// Small file (<= 16 MiB) with same size (100 bytes) but different content is caught by inline hash.
	if err := os.WriteFile(filepath.Join(noMetaDir, "weights.faf"), make([]byte, 100), 0o644); err != nil {
		t.Fatal(err)
	}
	res = CheckUpdates(context.Background(), srv.Client(), srv.URL, []string{noMetaRoot}, []UpdateTarget{{
		ID:       "cat-1",
		Dir:      "demo-faf",
		LocalDir: noMetaDir,
		Name:     "Demo",
		Repo:     repo,
		TrackRef: "main",
		Files:    []ManifestFile{{Name: "weights.faf"}},
	}})
	if len(res.Models) != 1 || !res.Models[0].UpdateAvailable {
		t.Fatalf("expected inline hash mismatch update, got %+v", res.Models)
	}

	// Large file fallback with matching size and no hash/commit -> Unverified (not silent UP TO DATE).
	bigSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{
			"sha": newSHA,
			"siblings": []map[string]any{
				{"rfilename": "weights.faf", "size": maxInlineHashBytes + 1, "lfs": map[string]any{"sha256": "cccc"}},
			},
		})
	}))
	defer bigSrv.Close()
	if err := os.Truncate(filepath.Join(noMetaDir, "weights.faf"), maxInlineHashBytes+1); err != nil {
		t.Fatal(err)
	}
	res = CheckUpdates(context.Background(), bigSrv.Client(), bigSrv.URL, []string{noMetaRoot}, []UpdateTarget{{
		ID:       "cat-1",
		Dir:      "demo-faf",
		LocalDir: noMetaDir,
		Name:     "Demo",
		Repo:     repo,
		TrackRef: "main",
		Files:    []ManifestFile{{Name: "weights.faf"}},
	}})
	if len(res.Models) != 1 || res.Models[0].UpdateAvailable || !res.Models[0].Unverified || res.Models[0].Note == "" {
		t.Fatalf("expected Unverified for large same-size file without manifest, got %+v", res.Models)
	}
}
