package loras

import (
	"context"
	"crypto/sha1"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

func sha256Hex(b []byte) string {
	s := sha256.Sum256(b)
	return hex.EncodeToString(s[:])
}

func gitBlobSHA1Bytes(b []byte) string {
	h := sha1.New()
	_, _ = fmt.Fprintf(h, "blob %d\x00", len(b))
	_, _ = h.Write(b)
	return hex.EncodeToString(h.Sum(nil))
}

func fakeSafetensors(payload string) []byte {
	hdr := `{"lora_A.weight":{"dtype":"BF16","shape":[4,8],"data_offsets":[0,64]}}`
	buf := make([]byte, 8+len(hdr)+64)
	n := uint64(len(hdr))
	for i := 0; i < 8; i++ {
		buf[i] = byte(n >> (8 * i))
	}
	copy(buf[8:], hdr)
	copy(buf[8+len(hdr):], payload)
	return buf
}

func TestDownloadAndCheckUpdates(t *testing.T) {
	const (
		repo   = "org/demo-lora"
		oldSHA = "1111111111111111111111111111111111111111"
		newSHA = "2222222222222222222222222222222222222222"
	)
	cfgBytes := []byte(`{"peft_type":"LORA","base_model_name_or_path":"Qwen/Qwen4-35B-A3B","r":4,"lora_alpha":8,"target_modules":["q_proj"]}`)
	cfgBytesNew := []byte(`{"peft_type":"LORA","base_model_name_or_path":"Qwen/Qwen4-35B-A3B","r":4,"lora_alpha":16,"target_modules":["q_proj"]}`)
	oldW := fakeSafetensors("old-weights")
	newW := fakeSafetensors("new-weights")
	oldWSum := sha256Hex(oldW)
	newWSum := sha256Hex(newW)

	var mu sync.Mutex
	curSHA := oldSHA
	curWSum := oldWSum
	curW := oldW
	curCfg := cfgBytes
	var statusOverride int

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		sha, wsum, wb, cb, so := curSHA, curWSum, curW, curCfg, statusOverride
		mu.Unlock()
		if so != 0 {
			w.WriteHeader(so)
			return
		}
		switch {
		case strings.HasPrefix(r.URL.Path, "/api/models/"+repo+"/revision/"):
			_ = json.NewEncoder(w).Encode(map[string]any{
				"sha": sha,
				"siblings": []map[string]any{
					{"rfilename": "adapter_config.json", "size": len(cb), "blobId": gitBlobSHA1Bytes(cb)},
					{"rfilename": "adapter_model.safetensors", "size": len(wb), "lfs": map[string]any{"sha256": wsum}},
				},
			})
		case strings.HasSuffix(r.URL.Path, "/adapter_config.json"):
			_, _ = w.Write(cb)
		case strings.HasSuffix(r.URL.Path, "/adapter_model.safetensors"):
			_, _ = w.Write(wb)
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	c := NewClient()
	c.SetHFBase(srv.URL)
	managed := filepath.Join(t.TempDir(), "loras")

	entry, err := c.Download(context.Background(), managed, DownloadRequest{Repo: repo, Revision: oldSHA}, nil)
	if err != nil {
		t.Fatalf("download old commit: %v", err)
	}
	if entry.CommitSHA != oldSHA || entry.TrackRef != "main" || entry.WeightsSHA256 != oldWSum {
		t.Fatalf("unexpected local entry metadata: %+v", entry)
	}

	// Up to date when main matches downloaded weights & commit.
	res := c.CheckUpdates(context.Background(), []LocalEntry{entry})
	if len(res.Items) != 1 || res.Items[0].UpdateAvailable || res.Items[0].Error != "" {
		t.Fatalf("expected up to date, got %+v", res.Items)
	}

	// Unrelated README commit (new SHA, identical LFS weights hash & config blobId) must NOT report false update.
	mu.Lock()
	curSHA = newSHA
	mu.Unlock()
	res = c.CheckUpdates(context.Background(), []LocalEntry{entry})
	if len(res.Items) != 1 || res.Items[0].UpdateAvailable {
		t.Fatalf("expected no false update on identical weights hash, got %+v", res.Items)
	}

	// Config-only change (non-LFS git blob, unchanged weights) MUST report update available.
	mu.Lock()
	curCfg = cfgBytesNew
	mu.Unlock()
	res = c.CheckUpdates(context.Background(), []LocalEntry{entry})
	if len(res.Items) != 1 || !res.Items[0].UpdateAvailable || len(res.Items[0].ChangedFiles) != 1 || res.Items[0].ChangedFiles[0] != "adapter_config.json" {
		t.Fatalf("expected config-only update available, got %+v", res.Items)
	}

	// Restore config and test updated weights hash.
	mu.Lock()
	curCfg = cfgBytes
	curWSum = newWSum
	curW = newW
	mu.Unlock()
	res = c.CheckUpdates(context.Background(), []LocalEntry{entry})
	if len(res.Items) != 1 || !res.Items[0].UpdateAvailable || len(res.Items[0].ChangedFiles) != 1 {
		t.Fatalf("expected update available, got %+v", res.Items)
	}

	// Legacy .faf-lora.json without commit_sha/weights_sha256 still detects update via lazy file hash.
	legacyMeta, _ := json.Marshal(Meta{Repo: repo, Revision: "main", DownloadedAt: "2026-01-01T00:00:00Z"})
	if err := os.WriteFile(filepath.Join(entry.Path, MetaFile), legacyMeta, 0o644); err != nil {
		t.Fatal(err)
	}
	legacyEntries := ListLocal(nil, managed, nil)
	res = c.CheckUpdates(context.Background(), legacyEntries)
	if len(res.Items) != 1 || !res.Items[0].UpdateAvailable {
		t.Fatalf("expected legacy entry to detect update, got %+v", res.Items)
	}

	// HTTP 403 surfaces clean error without panicking.
	mu.Lock()
	statusOverride = http.StatusForbidden
	mu.Unlock()
	res = c.CheckUpdates(context.Background(), legacyEntries)
	if len(res.Items) != 1 || res.Items[0].Error == "" {
		t.Fatalf("expected clean error on 403, got %+v", res.Items)
	}
}

func TestCheckUpdatesNonLFSWeightsAndMissingFiles(t *testing.T) {
	const (
		repo   = "org/nonlfs-lora"
		oldSHA = "1111111111111111111111111111111111111111"
		newSHA = "2222222222222222222222222222222222222222"
	)
	cfgBytes := []byte(`{"peft_type":"LORA","base_model_name_or_path":"Qwen/Qwen4-35B-A3B","r":4,"lora_alpha":8,"target_modules":["q_proj"]}`)
	oldW := fakeSafetensors("weights-AAA")
	newW := fakeSafetensors("weights-BBB") // same byte length, different blobId

	var mu sync.Mutex
	curW := oldW
	curSHA := oldSHA
	emptySiblings := false
	var resolvePaths []string

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		wb, sha, empty := curW, curSHA, emptySiblings
		if strings.Contains(r.URL.Path, "/resolve/") {
			resolvePaths = append(resolvePaths, r.URL.Path)
		}
		mu.Unlock()
		switch {
		case strings.HasPrefix(r.URL.Path, "/api/models/"+repo+"/revision/"):
			sibs := []map[string]any{}
			if !empty {
				sibs = []map[string]any{
					{"rfilename": "adapter_config.json", "size": len(cfgBytes), "blobId": gitBlobSHA1Bytes(cfgBytes)},
					{"rfilename": "adapter_model.safetensors", "size": len(wb), "blobId": gitBlobSHA1Bytes(wb)},
				}
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"sha": sha, "siblings": sibs})
		case strings.HasSuffix(r.URL.Path, "/adapter_config.json"):
			_, _ = w.Write(cfgBytes)
		case strings.HasSuffix(r.URL.Path, "/adapter_model.safetensors"):
			_, _ = w.Write(wb)
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	c := NewClient()
	c.SetHFBase(srv.URL)
	managed := filepath.Join(t.TempDir(), "loras")
	entry, err := c.Download(context.Background(), managed, DownloadRequest{Repo: repo, Revision: "main"}, nil)
	if err != nil {
		t.Fatalf("download non-LFS lora: %v", err)
	}
	// #6: Download must pin both config & weights fetches to resolved commitSHA.
	mu.Lock()
	paths := append([]string(nil), resolvePaths...)
	mu.Unlock()
	if len(paths) < 2 {
		t.Fatalf("expected >=2 resolve calls, got %v", paths)
	}
	for _, p := range paths {
		if !strings.Contains(p, "/resolve/"+oldSHA+"/") {
			t.Fatalf("expected immutable commit SHA in resolve URL, got %q", p)
		}
	}

	// #5a: Same-size non-LFS weights change detected via blobId.
	mu.Lock()
	curW = newW
	curSHA = newSHA
	mu.Unlock()
	res := c.CheckUpdates(context.Background(), []LocalEntry{entry})
	if len(res.Items) != 1 || !res.Items[0].UpdateAvailable || len(res.Items[0].ChangedFiles) != 1 || res.Items[0].ChangedFiles[0] != "adapter_model.safetensors" {
		t.Fatalf("expected non-LFS weights blobId change to report update, got %+v", res.Items)
	}

	// #5b: Disappeared remote files (remW == nil && remC == nil) report explicit error.
	mu.Lock()
	emptySiblings = true
	mu.Unlock()
	res = c.CheckUpdates(context.Background(), []LocalEntry{entry})
	if len(res.Items) != 1 || res.Items[0].Error == "" {
		t.Fatalf("expected explicit error when remote files disappeared, got %+v", res.Items)
	}

	// Round-3 H4: DirMatchesStrict rejects missing metadata and symlinks.
	manualDir := filepath.Join(t.TempDir(), "manual")
	_ = os.MkdirAll(manualDir, 0o755)
	if DirMatchesStrict(manualDir, repo, "") {
		t.Fatal("expected DirMatchesStrict to reject directory without metadata")
	}
	symMetaDir := filepath.Join(t.TempDir(), "sym")
	_ = os.MkdirAll(symMetaDir, 0o755)
	_ = os.Symlink(filepath.Join(entry.Path, MetaFile), filepath.Join(symMetaDir, MetaFile))
	if DirMatchesStrict(symMetaDir, repo, "") {
		t.Fatal("expected DirMatchesStrict to reject symlinked metadata file")
	}
	symRootDir := filepath.Join(t.TempDir(), "sym-root")
	_ = os.Symlink(entry.Path, symRootDir)
	if DirMatchesStrict(symRootDir, repo, "") {
		t.Fatal("expected DirMatchesStrict to reject symlinked destination directory")
	}
}
