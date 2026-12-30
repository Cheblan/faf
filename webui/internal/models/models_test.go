package models

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestLoadCatalog(t *testing.T) {
	cat, err := LoadCatalog()
	if err != nil {
		t.Fatal(err)
	}
	if len(cat) == 0 {
		t.Fatal("empty catalog")
	}
	if _, ok, err := FindCatalog("mistral5-nano"); err != nil || !ok {
		t.Fatalf("expected mistral5-nano in catalog: ok=%v err=%v", ok, err)
	}
}

func TestFetchFileResumeWithoutHash(t *testing.T) {
	dirPath := t.TempDir()
	dir, err := os.OpenRoot(dirPath)
	if err != nil {
		t.Fatal(err)
	}
	defer dir.Close()
	f := File{Name: "config.json", Size: 2}
	if err := dir.WriteFile(f.PartialName("rev"), []byte("{"), 0o600); err != nil {
		t.Fatal(err)
	}
	client := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.Header.Get("Range") != "bytes=1-" {
			t.Fatalf("unexpected Range: %q", r.Header.Get("Range"))
		}
		return &http.Response{
			StatusCode:    http.StatusPartialContent,
			Header:        http.Header{"Content-Range": {"bytes 1-1/2"}},
			ContentLength: 1,
			Body:          io.NopCloser(strings.NewReader("}")),
		}, nil
	})}
	var counted int64
	err = func() error {
		_, e := FetchFile(t.Context(), dir, "https://example.org/config.json", "rev", &f, FetchConfig{
			Client:  client,
			OnBytes: func(d int64) { counted += d },
		})
		return e
	}()
	if err != nil {
		t.Fatal(err)
	}
	got, err := dir.ReadFile(f.Name)
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != "{}" || counted != 2 {
		t.Fatalf("got %q counted %d, want {} and 2", got, counted)
	}
}

func TestFetchFileRetryOnDropAnd503(t *testing.T) {
	dirPath := t.TempDir()
	dir, err := os.OpenRoot(dirPath)
	if err != nil {
		t.Fatal(err)
	}
	defer dir.Close()
	payload := "hello world"
	sum := sha256.Sum256([]byte(payload))
	f := File{Name: "data.bin", Size: int64(len(payload)), SHA256: hex.EncodeToString(sum[:])}

	calls := 0
	client := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		calls++
		switch calls {
		case 1:
			return &http.Response{StatusCode: http.StatusServiceUnavailable, Body: io.NopCloser(strings.NewReader("busy"))}, nil
		case 2:
			return &http.Response{
				StatusCode:    http.StatusOK,
				ContentLength: int64(len(payload)),
				Body:          &truncReader{data: []byte(payload[:5]), err: io.ErrUnexpectedEOF},
			}, nil
		default:
			if r.Header.Get("Range") != "bytes=5-" {
				t.Fatalf("expected Range bytes=5-, got %q", r.Header.Get("Range"))
			}
			return &http.Response{
				StatusCode:    http.StatusPartialContent,
				Header:        http.Header{"Content-Range": {"bytes 5-10/11"}},
				ContentLength: 6,
				Body:          io.NopCloser(strings.NewReader(payload[5:])),
			}, nil
		}
	})}
	var retries int
	_, err = FetchFile(t.Context(), dir, "https://example.org/data.bin", "abc123", &f, FetchConfig{
		Client:  client,
		Retry:   true,
		Stall:   time.Second,
		Limit:   5 * time.Second,
		OnRetry: func(string, int64, string, time.Duration) { retries++ },
	})
	if err != nil {
		t.Fatal(err)
	}
	got, err := dir.ReadFile("data.bin")
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != payload {
		t.Fatalf("got %q want %q", got, payload)
	}
	if retries < 2 {
		t.Fatalf("expected >=2 retries, got %d", retries)
	}
}

type truncReader struct {
	data []byte
	done bool
	err  error
}

func (r *truncReader) Read(p []byte) (int, error) {
	if r.done {
		return 0, r.err
	}
	r.done = true
	n := copy(p, r.data)
	return n, r.err
}
func (r *truncReader) Close() error { return nil }

func TestVerifyBundle(t *testing.T) {
	dir := t.TempDir()
	cfg := []byte(`{"ok":true}`)
	blob, err := GitBlobSHA1(bytes.NewReader(cfg), int64(len(cfg)))
	if err != nil {
		t.Fatal(err)
	}
	lfs := []byte("weight-bytes")
	sum := sha256.Sum256(lfs)
	if err := os.WriteFile(filepath.Join(dir, "config.json"), cfg, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "weights.faf"), lfs, 0o644); err != nil {
		t.Fatal(err)
	}
	b := &Bundle{
		ID:   "test",
		Repo: "owner/repo",
		Files: []File{
			{Name: "config.json", Size: int64(len(cfg)), BlobID: blob},
			{Name: "weights.faf", Size: int64(len(lfs)), SHA256: hex.EncodeToString(sum[:])},
		},
	}
	res, err := VerifyBundle(context.Background(), b, dir)
	if err != nil {
		t.Fatal(err)
	}
	if !res.OK {
		t.Fatalf("expected ok, got %+v", res)
	}
	// Corrupt config.json and ensure mismatch is caught.
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{"ok":fals}`), 0o644); err != nil {
		t.Fatal(err)
	}
	res, err = VerifyBundle(context.Background(), b, dir)
	if err != nil {
		t.Fatal(err)
	}
	if res.OK || res.Files[0].Status != "mismatch" {
		t.Fatalf("expected mismatch, got %+v", res)
	}
}

func TestFetchFileParallelAndResume(t *testing.T) {
	dirPath := t.TempDir()
	dir, err := os.OpenRoot(dirPath)
	if err != nil {
		t.Fatal(err)
	}
	defer dir.Close()
	payload := strings.Repeat("0123456789abcdef", 16) // 256 bytes
	sum := sha256.Sum256([]byte(payload))
	f := File{Name: "big.bin", Size: int64(len(payload)), SHA256: hex.EncodeToString(sum[:])}

	// Pre-populate chunk 0 (bytes 0..63) and .state so resume skips chunk 0.
	partName := f.PartialName("abc123456789")
	stateName := partName + ".state"
	buf := make([]byte, len(payload))
	copy(buf[:64], payload[:64])
	if err := dir.WriteFile(partName, buf, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := savePartState(dir, stateName, partState{Size: int64(len(payload)), ChunkSize: 64, Start: 0, Done: []int{0}}); err != nil {
		t.Fatal(err)
	}

	var gotChunk0 bool
	client := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		rg := r.Header.Get("Range")
		var s, e int
		if _, err := parseRange(rg, &s, &e); err != nil {
			t.Fatalf("bad Range %q: %v", rg, err)
		}
		if s == 0 {
			gotChunk0 = true
		}
		slice := payload[s : e+1]
		return &http.Response{
			StatusCode:    http.StatusPartialContent,
			Header:        http.Header{"Content-Range": {strings.Replace(rg, "=", " ", 1) + "/" + strconvItoa(len(payload))}},
			ContentLength: int64(len(slice)),
			Body:          io.NopCloser(strings.NewReader(slice)),
		}, nil
	})}
	_, err = FetchFile(t.Context(), dir, "https://example.org/big.bin", "abc123456789", &f, FetchConfig{
		Client:          client,
		Streams:         4,
		ChunkSize:       64,
		MinParallelSize: 128,
		Retry:           true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if gotChunk0 {
		t.Fatal("chunk 0 should have been skipped via .state")
	}
	got, err := dir.ReadFile("big.bin")
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != payload {
		t.Fatalf("payload mismatch")
	}
	if _, err := dir.Stat(stateName); err == nil {
		t.Fatal(".state sidecar should be removed on completion")
	}
}

func TestFetchParallelFallbackResetsProgressAndPullNoRace(t *testing.T) {
	dirPath := t.TempDir()
	dir, err := os.OpenRoot(dirPath)
	if err != nil {
		t.Fatal(err)
	}
	defer dir.Close()
	payload := strings.Repeat("abcdefgh", 32) // 256 bytes
	sum := sha256.Sum256([]byte(payload))
	f := File{Name: "fallback.bin", Size: int64(len(payload)), SHA256: hex.EncodeToString(sum[:])}
	partName := f.PartialName("rev123456789")
	if err := dir.WriteFile(partName, []byte(payload[:32]), 0o644); err != nil {
		t.Fatal(err)
	}

	var parCall atomic.Bool
	client := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.Header.Get("Range") != "" && !parCall.Swap(true) {
			// Parallel request gets 200 OK -> errNoRangeSupport fallback.
			return &http.Response{
				StatusCode:    http.StatusOK,
				ContentLength: int64(len(payload)),
				Body:          io.NopCloser(strings.NewReader(payload)),
			}, nil
		}
		return &http.Response{
			StatusCode:    http.StatusOK,
			ContentLength: int64(len(payload)),
			Body:          io.NopCloser(strings.NewReader(payload)),
		}, nil
	})}
	var total int64
	_, err = FetchFile(t.Context(), dir, "https://example.org/fallback.bin", "rev123456789", &f, FetchConfig{
		Client:          client,
		Streams:         4,
		ChunkSize:       64,
		MinParallelSize: 128,
		OnBytes:         func(d int64) { total += d },
	})
	if err != nil {
		t.Fatal(err)
	}
	if total != int64(len(payload)) {
		t.Fatalf("expected counted bytes %d without double-count, got %d", len(payload), total)
	}

	// Pull parallel progress race check.
	pdir := t.TempDir()
	b := &Bundle{
		ID:       "race",
		Repo:     "owner/repo",
		Revision: "rev123456789",
		Dir:      "owner-repo",
		Size:     int64(len(payload)),
		Files:    []File{{Name: "big.bin", Size: int64(len(payload)), SHA256: hex.EncodeToString(sum[:])}},
	}
	t.Setenv("HF_TOKEN", "hf_secret_tok")
	var gotAuthNonHF string
	pullClient := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.Header.Get("Authorization") != "" {
			gotAuthNonHF = r.Header.Get("Authorization")
		}
		rg := r.Header.Get("Range")
		if rg == "" {
			return &http.Response{
				StatusCode:    http.StatusOK,
				ContentLength: int64(len(payload)),
				Body:          io.NopCloser(strings.NewReader(payload)),
			}, nil
		}
		var s, e int
		if _, err := parseRange(rg, &s, &e); err != nil {
			t.Fatalf("bad Range %q: %v", rg, err)
		}
		slice := payload[s : e+1]
		return &http.Response{
			StatusCode:    http.StatusPartialContent,
			Header:        http.Header{"Content-Range": {strings.Replace(rg, "=", " ", 1) + "/" + strconvItoa(len(payload))}},
			ContentLength: int64(len(slice)),
			Body:          io.NopCloser(strings.NewReader(slice)),
		}, nil
	})}
	var lastBytes int64
	err = Pull(t.Context(), b, PullOptions{
		RootDir:  pdir,
		HFDLBase: "https://example.org",
		Client:   pullClient,
		Streams:  4,
		OnProgress: func(ev ProgressEvent) {
			lastBytes = ev.Bytes
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if gotAuthNonHF != "" {
		t.Fatalf("expected HF_TOKEN not sent to non-HF host, got %q", gotAuthNonHF)
	}
	_ = lastBytes

	// Exercise parallel OnBytes concurrency directly under -race (no external mutex).
	parDir, err := os.OpenRoot(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	defer parDir.Close()
	pf := File{Name: "par.bin", Size: int64(len(payload)), SHA256: hex.EncodeToString(sum[:])}
	var unguardedBytes int64
	_, err = FetchFile(t.Context(), parDir, "https://example.org/par.bin", "rev123456789", &pf, FetchConfig{
		Client:          pullClient,
		Streams:         4,
		ChunkSize:       64,
		MinParallelSize: 128,
		OnBytes:         func(d int64) { unguardedBytes += d },
	})
	if err != nil {
		t.Fatal(err)
	}
	if unguardedBytes != int64(len(payload)) {
		t.Fatalf("expected %d parallel bytes, got %d", len(payload), unguardedBytes)
	}

	// Confirm HF_TOKEN IS sent to huggingface.co.
	var gotAuthHF string
	hfClient := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		gotAuthHF = r.Header.Get("Authorization")
		return &http.Response{
			StatusCode: http.StatusOK,
			Body:       io.NopCloser(strings.NewReader(`{"sha":"abc","siblings":[]}`)),
		}, nil
	})}
	if _, err := ResolveRepo(t.Context(), hfClient, "https://huggingface.co", "owner/repo"); err != nil {
		t.Fatal(err)
	}
	if gotAuthHF != "Bearer hf_secret_tok" {
		t.Fatalf("expected HF_TOKEN sent to huggingface.co, got %q", gotAuthHF)
	}
}

func TestPartialTagSafeAndIsolated(t *testing.T) {
	f := File{Name: "weights.faf"}
	slashed := f.PartialTag("release/v1")
	if strings.ContainsAny(slashed, `/\`) || len(slashed) != 12 {
		t.Fatalf("expected 12-char safe hash for release/v1, got %q", slashed)
	}
	if slashed == f.PartialTag("release/v2") {
		t.Fatal("expected distinct tags for release/v1 and release/v2")
	}
	if t1, t2 := f.PartialTag("abcdefghijkl/1"), f.PartialTag("abcdefghijkl/2"); strings.Contains(t1, "/") || t1 == t2 {
		t.Fatalf("expected full slashed revision hashed distinctly, got %q and %q", t1, t2)
	}
	if v1, v2 := f.PartialTag("v1"), f.PartialTag("v2"); v1 == "live" || v2 == "live" || v1 == v2 {
		t.Fatalf("expected short pinned refs hashed and isolated, got %q and %q", v1, v2)
	}
	if got := f.PartialTag(""); got != "live" {
		t.Fatalf("expected empty revision tag 'live', got %q", got)
	}
	withSHA := File{Name: "weights.faf", SHA256: "abcdef0123456789"}
	if got := withSHA.PartialTag("release/v1"); got != "abcdef012345" {
		t.Fatalf("expected LFS SHA256 prefix preserved, got %q", got)
	}
}

func TestValidDirNameAndReservedRepos(t *testing.T) {
	if ValidDirName("prompt-cache") || ValidDirName("loras") || ValidDirName("LORAS") || ValidDirName("../x") {
		t.Fatal("expected reserved and traversal dir names rejected")
	}
	if got := DirForRepo("prompt/cache"); got != "" {
		t.Fatalf("expected reserved owner-repo dir rejected, got %q", got)
	}
	if got := DirForRepo("owner/loras"); got != "owner-loras" {
		t.Fatalf("expected owner-loras allowed, got %q", got)
	}
}

func TestParseHFURLTreeAndResolveBundleRef(t *testing.T) {
	repo, ref, file, err := ParseHFURL("https://huggingface.co/owner/repo/tree/release/v1")
	if err != nil || repo != "owner/repo" || ref != "release/v1" || file != "" {
		t.Fatalf("unexpected tree parse: repo=%q ref=%q file=%q err=%v", repo, ref, file, err)
	}
	var gotEscaped string
	client := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		gotEscaped = r.URL.EscapedPath()
		return &http.Response{
			StatusCode: http.StatusOK,
			Body:       io.NopCloser(strings.NewReader(`{"sha":"deadbeef0000","siblings":[{"rfilename":"weights.faf","size":10}]}`)),
		}, nil
	})}
	b, err := ResolveBundle(t.Context(), client, "https://huggingface.co", "https://huggingface.co/owner/repo/tree/release/v1", "")
	if err != nil {
		t.Fatalf("ResolveBundle: %v", err)
	}
	if !strings.Contains(gotEscaped, "/api/models/owner/repo/revision/release%2Fv1") {
		t.Fatalf("expected revisioned API path, got %q", gotEscaped)
	}
	if b.Revision != "deadbeef0000" {
		t.Fatalf("expected resolved commit SHA b.Revision=deadbeef0000, got %q", b.Revision)
	}
	clientNoSHA := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		return &http.Response{
			StatusCode: http.StatusOK,
			Body:       io.NopCloser(strings.NewReader(`{"sha":"","siblings":[{"rfilename":"weights.faf","size":10}]}`)),
		}, nil
	})}
	bFallback, err := ResolveBundle(t.Context(), clientNoSHA, "https://huggingface.co", "https://huggingface.co/owner/repo/tree/release/v1", "")
	if err != nil {
		t.Fatalf("ResolveBundle fallback: %v", err)
	}
	if bFallback.Revision != "release/v1" {
		t.Fatalf("expected fallback bFallback.Revision=release/v1 when sha empty, got %q", bFallback.Revision)
	}
}

func TestHFHostHTTPSAndDefaultClientRedirect(t *testing.T) {
	if isHFHost("http://huggingface.co/owner/repo") {
		t.Fatal("expected http://huggingface.co rejected")
	}
	if !isHFHost("https://huggingface.co/owner/repo") || !isHFHost("https://www.huggingface.co/owner/repo") {
		t.Fatal("expected https huggingface hosts accepted")
	}
	c := defaultHFClient(time.Second)
	orig, _ := http.NewRequest(http.MethodGet, "https://huggingface.co/org/repo/resolve/main/a.faf", nil)
	orig.Header.Set("Authorization", "Bearer secret")
	cross, _ := http.NewRequest(http.MethodGet, "https://cdn.example.com/a.faf", nil)
	cross.Header.Set("Authorization", "Bearer secret")
	if err := c.CheckRedirect(cross, []*http.Request{orig}); err != nil {
		t.Fatalf("unexpected error on https cross-host redirect: %v", err)
	}
	if got := cross.Header.Get("Authorization"); got != "" {
		t.Fatalf("expected Authorization stripped on cross-host redirect, got %q", got)
	}
	downgrade, _ := http.NewRequest(http.MethodGet, "http://huggingface.co/org/repo", nil)
	if err := c.CheckRedirect(downgrade, []*http.Request{orig}); err == nil {
		t.Fatal("expected non-HTTPS redirect refused")
	}
}

func TestPullEscapesFilenameInURL(t *testing.T) {
	payload := "ok"
	sum := sha256.Sum256([]byte(payload))
	var gotEscaped string
	client := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		gotEscaped = r.URL.EscapedPath()
		return &http.Response{
			StatusCode:    http.StatusOK,
			ContentLength: int64(len(payload)),
			Body:          io.NopCloser(strings.NewReader(payload)),
		}, nil
	})}
	b := &Bundle{
		ID:       "esc",
		Repo:     "owner/repo",
		Revision: "main",
		Dir:      "owner-repo",
		Size:     int64(len(payload)),
		Files:    []File{{Name: "my weights#1.bin", Size: int64(len(payload)), SHA256: hex.EncodeToString(sum[:])}},
	}
	if err := Pull(t.Context(), b, PullOptions{RootDir: t.TempDir(), HFDLBase: "https://example.org", Client: client, Streams: 1}); err != nil {
		t.Fatalf("Pull: %v", err)
	}
	if !strings.HasSuffix(gotEscaped, "/my%20weights%231.bin") {
		t.Fatalf("expected escaped filename in URL, got %q", gotEscaped)
	}
}

func parseRange(rg string, s, e *int) (int, error) {
	_, err := io.Copy(io.Discard, strings.NewReader(""))
	_ = err
	if !strings.HasPrefix(rg, "bytes=") {
		return 0, os.ErrInvalid
	}
	a, b, ok := strings.Cut(strings.TrimPrefix(rg, "bytes="), "-")
	if !ok {
		return 0, os.ErrInvalid
	}
	*s = mustAtoi(a)
	*e = mustAtoi(b)
	return 2, nil
}

func mustAtoi(s string) int {
	n := 0
	for _, r := range s {
		n = n*10 + int(r-'0')
	}
	return n
}

func strconvItoa(n int) string {
	if n == 0 {
		return "0"
	}
	var b [20]byte
	i := len(b)
	for n > 0 {
		i--
		b[i] = byte('0' + n%10)
		n /= 10
	}
	return string(b[i:])
}
