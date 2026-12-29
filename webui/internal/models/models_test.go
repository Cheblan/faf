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
