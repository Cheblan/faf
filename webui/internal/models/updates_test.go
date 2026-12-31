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

func TestFetchReplaceAndUpdateEdgeCases(t *testing.T) {
	const (
		sha1 = "1111111111111111111111111111111111111111"
		sha2 = "2222222222222222222222222222222222222222"
	)

	// #1: FetchFile with Replace: true atomically replaces existing file (different & same size),
	// while Replace: false still rejects overwriting.
	oldData := []byte("old-tokenizer-bytes")
	newSameSize := []byte("new-tokenizer-bytes")
	newDiffSize := []byte("newer-longer-tokenizer-payload")
	curPayload := newSameSize
	var mu sync.Mutex
	dlSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		p := curPayload
		mu.Unlock()
		_, _ = w.Write(p)
	}))
	defer dlSrv.Close()

	dirPath := t.TempDir()
	root, err := os.OpenRoot(dirPath)
	if err != nil {
		t.Fatal(err)
	}
	defer root.Close()
	if err := os.WriteFile(filepath.Join(dirPath, "tokenizer.json"), oldData, 0o644); err != nil {
		t.Fatal(err)
	}

	// Compute SHA-256 of newSameSize via hashLocalSmallFileRoot.
	tmpDir := t.TempDir()
	tmpRoot, _ := os.OpenRoot(tmpDir)
	defer tmpRoot.Close()
	_ = os.WriteFile(filepath.Join(tmpDir, "tokenizer.json"), newSameSize, 0o644)
	newSameSHA, _, _, ok := hashLocalSmallFileRoot(tmpRoot, "tokenizer.json", 1024)
	if !ok {
		t.Fatal("failed to hash newSameSize")
	}
	_ = os.WriteFile(filepath.Join(tmpDir, "tokenizer.json"), newDiffSize, 0o644)
	newDiffSHA, _, _, ok := hashLocalSmallFileRoot(tmpRoot, "tokenizer.json", 1024)
	if !ok {
		t.Fatal("failed to hash newDiffSize")
	}

	// Replace: false must fail with ErrExistingChecksum on same-size mismatch.
	fSame := File{Name: "tokenizer.json", Size: int64(len(newSameSize)), SHA256: newSameSHA}
	if _, err := FetchFile(context.Background(), root, dlSrv.URL+"/tokenizer.json", sha2, &fSame, FetchConfig{Client: dlSrv.Client()}); err == nil {
		t.Fatal("expected Replace:false to reject existing mismatched file")
	}
	// Replace: true replaces same-size file atomically.
	if _, err := FetchFile(context.Background(), root, dlSrv.URL+"/tokenizer.json", sha2, &fSame, FetchConfig{Client: dlSrv.Client(), Replace: true}); err != nil {
		t.Fatalf("expected Replace:true (same size) to succeed: %v", err)
	}
	if got, _ := os.ReadFile(filepath.Join(dirPath, "tokenizer.json")); string(got) != string(newSameSize) {
		t.Fatalf("expected updated same-size contents, got %q", got)
	}
	// Replace: true also replaces different-size file atomically.
	mu.Lock()
	curPayload = newDiffSize
	mu.Unlock()
	fDiff := File{Name: "tokenizer.json", Size: int64(len(newDiffSize)), SHA256: newDiffSHA}
	if _, err := FetchFile(context.Background(), root, dlSrv.URL+"/tokenizer.json", sha2, &fDiff, FetchConfig{Client: dlSrv.Client(), Replace: true}); err != nil {
		t.Fatalf("expected Replace:true (different size) to succeed: %v", err)
	}
	if got, _ := os.ReadFile(filepath.Join(dirPath, "tokenizer.json")); string(got) != string(newDiffSize) {
		t.Fatalf("expected updated diff-size contents, got %q", got)
	}

	// #4: Duplicate dir names across two scan roots must both appear with distinct LocalDir.
	root1, root2 := t.TempDir(), t.TempDir()
	d1, d2 := filepath.Join(root1, "demo-faf"), filepath.Join(root2, "demo-faf")
	_ = os.MkdirAll(d1, 0o755)
	_ = os.MkdirAll(d2, 0o755)
	_ = WriteManifestPath(d1, Manifest{Repo: "org/a-faf", Revision: "main", CommitSHA: sha1, Files: []ManifestFile{{Name: "w.faf", Size: 10, SHA256: "aa"}}})
	_ = WriteManifestPath(d2, Manifest{Repo: "org/b-faf", Revision: "main", CommitSHA: sha1, Files: []ManifestFile{{Name: "w.faf", Size: 10, SHA256: "aa"}}})
	apiSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{
			"sha": sha1,
			"siblings": []map[string]any{
				{"rfilename": "w.faf", "size": 10, "lfs": map[string]any{"sha256": "aa"}},
			},
		})
	}))
	defer apiSrv.Close()
	dupRes := CheckUpdates(context.Background(), apiSrv.Client(), apiSrv.URL, []string{root1, root2}, nil)
	if len(dupRes.Models) != 2 || dupRes.Models[0].LocalDir == dupRes.Models[1].LocalDir {
		t.Fatalf("expected 2 distinct models for duplicate dir names across roots, got %+v", dupRes.Models)
	}

	// #9: Path traversal in ManifestFile.Name must be ignored.
	travRoot := t.TempDir()
	travDir := filepath.Join(travRoot, "trav-faf")
	_ = os.MkdirAll(travDir, 0o755)
	_ = os.WriteFile(filepath.Join(travRoot, "secret.txt"), []byte("top-secret"), 0o644)
	_ = WriteManifestPath(travDir, Manifest{
		Repo:     "org/trav-faf",
		Revision: "main",
		Files:    []ManifestFile{{Name: "../secret.txt"}},
	})
	travSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{
			"sha": sha2,
			"siblings": []map[string]any{
				{"rfilename": "../secret.txt", "size": 10, "lfs": map[string]any{"sha256": "00"}},
			},
		})
	}))
	defer travSrv.Close()
	travRes := CheckUpdates(context.Background(), travSrv.Client(), travSrv.URL, []string{travRoot}, nil)
	if len(travRes.Models) != 1 || travRes.Models[0].UpdateAvailable || travRes.Models[0].Error == "" {
		t.Fatalf("expected traversal filename to be rejected cleanly, got %+v", travRes.Models)
	}

	// #12: HTTP 429 aborts remaining uncached requests in the same CheckUpdates batch.
	var hits int
	var hmu sync.Mutex
	rlSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hmu.Lock()
		hits++
		hmu.Unlock()
		w.Header().Set("Retry-After", "42")
		w.WriteHeader(http.StatusTooManyRequests)
	}))
	defer rlSrv.Close()
	rlRes := CheckUpdates(context.Background(), rlSrv.Client(), rlSrv.URL, []string{root1, root2}, nil)
	hmu.Lock()
	totalHits := hits
	hmu.Unlock()
	if totalHits != 1 {
		t.Fatalf("expected HTTP 429 to abort batch after 1 call, got %d hits", totalHits)
	}
	if len(rlRes.Models) != 2 || rlRes.Models[0].Error == "" || rlRes.Models[1].Error == "" {
		t.Fatalf("expected both items to report rate-limit error, got %+v", rlRes.Models)
	}

	// #8: Mixed hashed tokenizer.json + unhashed large weights.faf on new commit -> Unverified.
	mixRoot := t.TempDir()
	mixDir := filepath.Join(mixRoot, "mix-faf")
	_ = os.MkdirAll(mixDir, 0o755)
	_ = os.WriteFile(filepath.Join(mixDir, "tokenizer.json"), oldData, 0o644)
	_ = os.WriteFile(filepath.Join(mixDir, "weights.faf"), make([]byte, maxInlineHashBytes+1), 0o644)
	mixTokRoot, _ := os.OpenRoot(mixDir)
	tokSHA, _, _, _ := hashLocalSmallFileRoot(mixTokRoot, "tokenizer.json", 1024)
	_ = mixTokRoot.Close()
	_ = WriteManifestPath(mixDir, Manifest{
		Repo:      "org/mix-faf",
		Revision:  "main",
		CommitSHA: sha1,
		Files: []ManifestFile{
			{Name: "tokenizer.json", Size: int64(len(oldData)), SHA256: tokSHA},
			{Name: "weights.faf", Size: maxInlineHashBytes + 1},
		},
	})
	mixSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{
			"sha": sha2,
			"siblings": []map[string]any{
				{"rfilename": "tokenizer.json", "size": len(oldData), "lfs": map[string]any{"sha256": tokSHA}},
				{"rfilename": "weights.faf", "size": maxInlineHashBytes + 1},
			},
		})
	}))
	defer mixSrv.Close()
	mixRes := CheckUpdates(context.Background(), mixSrv.Client(), mixSrv.URL, []string{mixRoot}, nil)
	if len(mixRes.Models) != 1 || mixRes.Models[0].UpdateAvailable || !mixRes.Models[0].Unverified {
		t.Fatalf("expected Unverified for mixed hashed small + unhashed large weights, got %+v", mixRes.Models)
	}

	// Round-2 #3: Fallback target with empty LocalDir must resolve via scanRoots (NOT CWD ".").
	fbRoot := t.TempDir()
	fbDir := filepath.Join(fbRoot, "fb-empty-localdir")
	_ = os.MkdirAll(fbDir, 0o755)
	_ = os.WriteFile(filepath.Join(fbDir, "weights.faf"), make([]byte, 55), 0o644)
	fbSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{
			"sha": sha2,
			"siblings": []map[string]any{
				{"rfilename": "weights.faf", "size": 99, "lfs": map[string]any{"sha256": "deadbeef"}},
			},
		})
	}))
	defer fbSrv.Close()
	fbRes := CheckUpdates(context.Background(), fbSrv.Client(), fbSrv.URL, []string{fbRoot}, []UpdateTarget{{
		ID:       "fb-1",
		Dir:      "fb-empty-localdir",
		LocalDir: "",
		Repo:     "org/fb-faf",
		TrackRef: "main",
		Files:    []ManifestFile{{Name: "weights.faf"}},
	}})
	if len(fbRes.Models) != 1 || !fbRes.Models[0].UpdateAvailable || fbRes.Models[0].LocalDir != filepath.Clean(fbDir) {
		t.Fatalf("expected empty LocalDir fallback to resolve inside scanRoots, got %+v", fbRes.Models)
	}

	// Round-2 #9a: Replace: true with SHA256=="" truncates stale .part instead of splicing commits.
	noHashDir := t.TempDir()
	noHashRoot, _ := os.OpenRoot(noHashDir)
	defer noHashRoot.Close()
	_ = os.WriteFile(filepath.Join(noHashDir, "tokenizer.json"), []byte("old-data"), 0o644)
	fNoHash := File{Name: "tokenizer.json", Size: int64(len("fresh-new-data"))}
	_ = os.WriteFile(filepath.Join(noHashDir, fNoHash.PartialName("main")), []byte("STALE-PART"), 0o644)
	noHashSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Range") != "" {
			t.Errorf("expected Replace without SHA256 to start fresh (no Range header), got %q", r.Header.Get("Range"))
		}
		_, _ = w.Write([]byte("fresh-new-data"))
	}))
	defer noHashSrv.Close()
	if _, err := FetchFile(context.Background(), noHashRoot, noHashSrv.URL+"/tokenizer.json", "main", &fNoHash, FetchConfig{Client: noHashSrv.Client(), Replace: true}); err != nil {
		t.Fatalf("Replace without SHA256 failed: %v", err)
	}
	if got, _ := os.ReadFile(filepath.Join(noHashDir, "tokenizer.json")); string(got) != "fresh-new-data" {
		t.Fatalf("expected fresh-new-data, got %q", got)
	}

	// Round-2 #9b: Replace: true skips re-downloading when existing file already matches LFS SHA-256.
	var dlHits int
	skipSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		dlHits++
		_, _ = w.Write([]byte("should-not-download"))
	}))
	defer skipSrv.Close()
	skipDir := t.TempDir()
	skipRoot, _ := os.OpenRoot(skipDir)
	defer skipRoot.Close()
	_ = os.WriteFile(filepath.Join(skipDir, "tokenizer.json"), newSameSize, 0o644)
	fSkip := File{Name: "tokenizer.json", Size: int64(len(newSameSize)), SHA256: newSameSHA}
	if _, err := FetchFile(context.Background(), skipRoot, skipSrv.URL+"/tokenizer.json", sha2, &fSkip, FetchConfig{Client: skipSrv.Client(), Replace: true}); err != nil {
		t.Fatalf("Replace skip-unchanged failed: %v", err)
	}
	if dlHits != 0 {
		t.Fatalf("expected 0 downloads when existing file already matches LFS SHA-256, got %d", dlHits)
	}
	// Round-3 H3: Pre-cancelled ctx during skip-unchanged SHA-256 check MUST return context.Canceled.
	cctx, ccancel := context.WithCancel(context.Background())
	ccancel()
	if _, err := FetchFile(cctx, skipRoot, skipSrv.URL+"/tokenizer.json", sha2, &fSkip, FetchConfig{Client: skipSrv.Client(), Replace: true}); err == nil {
		t.Fatal("expected cancelled ctx to abort skip-unchanged SHA-256 check")
	}
}
