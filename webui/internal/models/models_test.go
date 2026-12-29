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
