package main

import (
	"bytes"
	"context"
	"crypto/sha1"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"
)

func runModels(t *testing.T, c modelsCLI, ctx context.Context, want int, args ...string) (string, string) {
	t.Helper()
	var out, log bytes.Buffer
	c.out, c.log = &out, &log
	if c.wait == nil {
		c.wait = func(ctx context.Context, _ time.Duration) error { return ctx.Err() }
	}
	if code := c.run(ctx, args); code != want {
		t.Fatalf("%v: exit %d, want %d\n%s%s", args, code, want, out.String(), log.String())
	}
	return out.String(), log.String()
}

func TestModelsUsage(t *testing.T) {
	c := modelsCLI{base: "invalid"}
	out, log := runModels(t, c, t.Context(), 0, "list")
	if log != "" || strings.Count(out, "\n") != 3 || !strings.Contains(out, "weights_near_native.faf") || !strings.Contains(out, "mistral5-nano") {
		t.Fatal(out, log)
	}
	runModels(t, c, t.Context(), 0, "pull", "--help")
	for _, args := range []string{"", "list bad", "bad", "pull", "pull unknown", "verify owner/../repo", "pull mistral5-nano --weights bad.faf", "verify --dir a owner/repo --models-dir b", "pull owner/repo --weights ../bad.faf", "pull --dir", "verify owner/repo --other"} {
		runModels(t, c, t.Context(), 2, strings.Fields(args)...)
	}
}

func modelServer(t *testing.T, weights []byte, extra string, download http.HandlerFunc) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/models/owner/model" && r.URL.RawQuery == "blobs=true" {
			fmt.Fprintf(w, `{"sha":"testrevision","siblings":[%s{"rfilename":"weights.faf","size":%d,"blobId":"pointer","lfs":{"sha256":"%s"}}]}`, extra, len(weights), digest(weights))
			return
		}
		download(w, r)
	}))
	t.Cleanup(srv.Close)
	return srv
}

func TestModelsPullVerify(t *testing.T) {
	data := makeTestFafBytes("mistral5", 7, 12)
	config := []byte("{}")
	extra := fmt.Sprintf(`{"rfilename":"config.json","size":2,"blobId":"%x"},{"rfilename":"tekken.json","size":2,"lfs":{},"blobId":"pointer"},`, sha1.Sum([]byte("blob 2\x00{}")))
	var requests atomic.Int32
	srv := modelServer(t, data, extra, func(w http.ResponseWriter, r *http.Request) {
		requests.Add(1)
		if strings.HasSuffix(r.URL.Path, ".json") {
			w.Write(config)
		} else {
			w.Write(data)
		}
	})
	c := modelsCLI{base: srv.URL}
	root := t.TempDir()
	dir := filepath.Join(root, "model")
	out, log := runModels(t, c, t.Context(), 0, "pull", "--models-dir", root, "owner/model", "--weights=weights.faf")
	if !strings.Contains(out, "tekken.json no hash published") || !strings.Contains(log, "finished weights.faf") || strings.ContainsAny(log, "\r\x1b") {
		t.Fatal(out, log)
	}
	runModels(t, c, t.Context(), 0, "pull", "owner/model", "--dir", dir)
	verify := func(code int) string {
		out, _ := runModels(t, c, t.Context(), code, "verify", "--dir", dir, "owner/model")
		return out
	}
	if out := verify(0); !strings.Contains(out, "config.json ok") || !strings.Contains(out, "weights.faf ok") || !strings.HasSuffix(out, "owner/model testrevision\n") {
		t.Fatal(out)
	}
	file := filepath.Join(dir, "weights.faf")
	bad := bytes.Repeat([]byte("x"), len(data))
	must(t, os.WriteFile(file, bad, 0600))
	_, log = runModels(t, c, t.Context(), 1, "pull", "owner/model", "--dir", dir)
	got, err := os.ReadFile(file)
	must(t, err)
	if !bytes.Equal(got, bad) || !strings.Contains(strings.ToLower(log), "move it aside") {
		t.Fatal(log)
	}
	must(t, os.Remove(filepath.Join(dir, "config.json")))
	if out := verify(1); !strings.Contains(out, "config.json MISSING") || !strings.Contains(out, "weights.faf MISMATCH") {
		t.Fatal(out)
	}
	must(t, os.Symlink("tekken.json", filepath.Join(dir, "config.json")))
	if out := verify(1); !strings.Contains(out, "config.json MISMATCH") {
		t.Fatal(out)
	}
	if requests.Load() != 3 {
		t.Fatal(requests.Load())
	}
	srv.Close()
	_, log = runModels(t, c, t.Context(), 1, "verify", "owner/model", "--dir", dir)
	if !strings.Contains(log, "cannot reach") {
		t.Fatal(log)
	}
}

func TestModelsCatalogAlternative(t *testing.T) {
	dir := t.TempDir()
	name := "weights_near_native.faf"
	files := map[string][]byte{
		"config.json": []byte("{}"), "tokenizer.json": []byte("{}"),
		"preprocessor_config.json": []byte("{}"), "ngram.table": []byte("table"),
		"vision.faf": []byte("vision"), name: makeTestFafBytes("qwen4moe", 6, 6),
	}
	api := fakeHFAPIJSON("testrevision", files, true)
	var retries atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/api/") {
			fmt.Fprint(w, api)
			return
		}
		file := filepath.Base(r.URL.Path)
		if file == "config.json" {
			if r.Header.Get("Range") != "bytes=1-" {
				t.Error("missing range")
			}
			switch retries.Add(1) {
			case 1:
				w.WriteHeader(408)
			case 2:
				w.WriteHeader(503)
			default:
				w.Header().Set("Content-Range", "bytes 1-1/2")
				w.WriteHeader(206)
				w.Write(files[file][1:])
			}
			return
		}
		w.Write(files[file])
	}))
	defer srv.Close()
	must(t, os.WriteFile(filepath.Join(dir, ".config.json.testrevision.part"), []byte("{"), 0600))
	runModels(t, modelsCLI{base: srv.URL}, t.Context(), 0, "pull", "--weights", name, "thinkingcap-qwen4-35b-a3b", "--dir", dir)
	for file, want := range files {
		got, err := os.ReadFile(filepath.Join(dir, file))
		must(t, err)
		if !bytes.Equal(got, want) {
			t.Fatal(file, got)
		}
	}
}

func TestModelsBlobMismatch(t *testing.T) {
	dir := t.TempDir()
	srv := modelServer(t, makeTestFafBytes("mistral5", 7, 12), `{"rfilename":"config.json","size":2,"blobId":"wrong"},`, func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Range") != "bytes=1-" {
			t.Error("missing range")
		}
		w.Header().Set("Content-Range", "bytes 1-1/2")
		w.WriteHeader(206)
		w.Write([]byte("}"))
	})
	c := modelsCLI{base: srv.URL}
	file := filepath.Join(dir, "config.json")
	must(t, os.WriteFile(filepath.Join(dir, ".config.json.testrevision.part"), []byte("{"), 0600))
	pull := func() string {
		_, log := runModels(t, c, t.Context(), 1, "pull", "owner/model", "--dir", dir)
		return log
	}
	if log := pull(); !strings.Contains(log, "removed download") {
		t.Fatal(log)
	}
	if _, err := os.Stat(file); !os.IsNotExist(err) {
		t.Fatal(err)
	}
	must(t, os.WriteFile(file, []byte("{}"), 0600))
	// A previous link may have succeeded before the partial was unlinked.
	must(t, os.Link(file, filepath.Join(dir, ".config.json.testrevision.part")))
	if log := pull(); !strings.Contains(log, "move it aside") {
		t.Fatal(log)
	}
	got, err := os.ReadFile(file)
	must(t, err)
	if string(got) != "{}" {
		t.Fatal(string(got))
	}
}

func TestModelsRetry(t *testing.T) {
	data := makeTestFafBytes("mistral5", 7, 12)
	for _, mode := range []string{"empty", "empty forbidden", "cut", "stall", "second run", "give up", "ignored", "bad range", "cancel", "forbidden"} {
		t.Run(mode, func(t *testing.T) {
			dir := t.TempDir()
			part := filepath.Join(dir, modelFile{Name: "weights.faf", SHA256: digest(data)}.partial("testrevision"))
			var calls atomic.Int32
			srv := modelServer(t, data, "", func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path != "/cdn" {
					calls.Add(1)
					http.Redirect(w, r, "/cdn?signature=secret", 302)
					return
				}
				n := calls.Load()
				if mode == "empty" || mode == "empty forbidden" {
					if r.Header.Get("Range") != "" {
						t.Error("unexpected range before first byte")
					}
					if mode == "empty forbidden" && n > 1 {
						w.WriteHeader(403)
						w.Write(data)
						return
					}
					w.Header().Set("Content-Length", itoa(len(data)))
					if n > 1 {
						w.Write(data)
					}
					return
				}
				if mode == "forbidden" {
					w.WriteHeader(403)
					return
				}
				if mode == "give up" && n > 1 || mode == "second run" && n == 2 {
					w.Header().Set("Retry-After", "120")
					w.WriteHeader(429)
					return
				}
				offset := 0
				if n > 1 {
					offset = 25
					if mode == "second run" && n == 4 {
						offset = 50
					}
					if r.Header.Get("Range") != fmt.Sprintf("bytes=%d-", offset) {
						t.Errorf("request %d: %v", n, r.Header)
					}
					if mode == "ignored" {
						w.Write(data)
						return
					}
					start := offset
					if mode == "bad range" {
						start++
					}
					w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", start, len(data)-1, len(data)))
				}
				w.Header().Set("Content-Length", itoa(len(data)-offset))
				if offset > 0 {
					w.WriteHeader(206)
				}
				if n == 1 || mode == "second run" && n == 3 {
					w.Write(data[offset : offset+25])
					if mode == "stall" {
						w.(http.Flusher).Flush()
						<-r.Context().Done()
					}
					return
				}
				w.Write(data[offset:])
			})
			c := modelsCLI{base: srv.URL}
			if mode == "stall" {
				c.stall = 200 * time.Millisecond
			}
			pull := func(ctx context.Context, code int) string {
				_, log := runModels(t, c, ctx, code, "pull", "--dir", dir, "owner/model")
				return log
			}
			if mode == "cancel" || mode == "second run" {
				ctx, cancel := context.WithCancel(t.Context())
				defer cancel()
				c.wait = func(ctx context.Context, d time.Duration) error {
					if mode == "second run" && calls.Load() == 1 {
						return nil
					}
					cancel()
					return waitModelRetry(ctx, d)
				}
				pull(ctx, 1)
				c.wait = nil
			}
			switch mode {
			case "empty forbidden":
				if log := pull(t.Context(), 1); calls.Load() != 2 || !strings.Contains(log, "403") {
					t.Fatal(log)
				}
				return
			case "empty", "cut", "second run", "stall":
				log := pull(t.Context(), 0)
				if mode == "stall" && !strings.Contains(log, "retry weights.faf at byte 25: stall, waiting 1s") {
					t.Fatal(log)
				}
				got, err := os.ReadFile(filepath.Join(dir, "weights.faf"))
				must(t, err)
				if !bytes.Equal(got, data) || calls.Load() < 2 {
					t.Fatal("resume failed")
				}
				return
			case "forbidden":
				pull(t.Context(), 1)
				if calls.Load() != 1 {
					t.Fatal(calls.Load())
				}
				return
			case "give up":
				c.limit = 150 * time.Millisecond
				c.wait = func(ctx context.Context, d time.Duration) error {
					if calls.Load() == 1 {
						return nil
					}
					return waitModelRetry(ctx, d)
				}
				log := pull(t.Context(), 1)
				if calls.Load() != 2 || strings.Count(log, "HTTP 429") != 2 || strings.Contains(log, "secret") {
					t.Fatal(log)
				}
			case "ignored", "bad range":
				if log := pull(t.Context(), 1); !strings.Contains(log, "cannot resume") {
					t.Fatal(log)
				}
			}
			got, err := os.ReadFile(part)
			must(t, err)
			if !bytes.Equal(got, data[:25]) {
				t.Fatal("wrong partial", got)
			}
		})
	}
}

func TestModelsPartialConfig(t *testing.T) {
	for _, valid := range []bool{false, true} {
		t.Run(fmt.Sprint(valid), func(t *testing.T) {
			dir := t.TempDir()
			part := filepath.Join(dir, ".config.json.testrevision.part")
			must(t, os.WriteFile(part, []byte("{"), 0600))
			data := makeTestFafBytes("mistral5", 7, 12)
			srv := modelServer(t, data, `{"rfilename":"config.json"},`, func(w http.ResponseWriter, r *http.Request) {
				if strings.HasSuffix(r.URL.Path, ".faf") {
					w.Write(data)
					return
				}
				if r.Header.Get("Range") != "bytes=1-" {
					t.Error("missing range")
				}
				if valid {
					w.Header().Set("Content-Range", "bytes 1-1/2")
					w.WriteHeader(206)
					w.Write([]byte("}"))
					return
				}
				w.WriteHeader(206)
				w.Write([]byte("{}"))
			})
			code := 1
			final := filepath.Join(dir, "config.json")
			path, want := part, "{"
			if valid {
				code, path, want = 0, final, "{}"
			}
			runModels(t, modelsCLI{base: srv.URL}, t.Context(), code, "pull", "owner/model", "--dir", dir)
			got, err := os.ReadFile(path)
			must(t, err)
			if string(got) != want {
				t.Fatalf("got %q, want %q", got, want)
			}
			if !valid {
				if _, err := os.Stat(final); !os.IsNotExist(err) {
					t.Fatal("invalid range published", err)
				}
			}
		})
	}
}

func TestModelsRetryWindow(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var log bytes.Buffer
		c := modelsCLI{log: &log, limit: 12 * time.Minute, stall: time.Minute, wait: waitModelRetry}
		d := &downloadManager{job: downloadJob{File: "weights.faf"}}
		tr := &modelTransport{modelsCLI: &c, manager: d, size: 2}
		start := time.Now()
		calls := 0
		tr.client.Transport = testTransport(func(r *http.Request) (*http.Response, error) {
			calls++
			if calls == 12 {
				return &http.Response{StatusCode: 200, ContentLength: 2, Body: io.NopCloser(strings.NewReader("a"))}, nil
			}
			return &http.Response{StatusCode: 503, Header: http.Header{"Retry-After": {"120"}}, Body: http.NoBody}, nil
		})
		req, err := http.NewRequestWithContext(t.Context(), "GET", "https://example.org/file", nil)
		must(t, err)
		resp, err := tr.RoundTrip(req)
		must(t, err)
		defer resp.Body.Close()
		got, err := io.ReadAll(resp.Body)
		if string(got) != "a" || err == nil || !strings.Contains(err.Error(), "HTTP 503") || time.Since(start) != 23*time.Minute {
			t.Fatal(string(got), err, time.Since(start), log.String())
		}
		if retryDelay(100, "") != time.Minute {
			t.Fatal("backoff overflow")
		}
	})
}

func TestModelsNetworkCause(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var log bytes.Buffer
		c := modelsCLI{log: &log, limit: 2 * time.Second, stall: time.Minute, wait: waitModelRetry}
		tr := &modelTransport{modelsCLI: &c, manager: &downloadManager{job: downloadJob{File: "config.json"}}}
		tr.client.Transport = testTransport(func(r *http.Request) (*http.Response, error) {
			return nil, fmt.Errorf("connection reset")
		})
		req, err := http.NewRequestWithContext(t.Context(), "GET", "https://cdn.example.org/file?signature=secret", nil)
		must(t, err)
		_, err = tr.RoundTrip(req)
		if err == nil || !strings.Contains(err.Error(), "connection reset") || !strings.Contains(log.String(), "retry config.json at byte 0: network error: connection reset, waiting 1s") || strings.ContainsAny(log.String()+err.Error(), "?") || strings.Contains(log.String()+err.Error(), "cdn.example") {
			t.Fatal(log.String(), err)
		}
	})
}

type cancelOnStart struct{ cancel context.CancelFunc }

func (w cancelOnStart) Write(p []byte) (int, error) {
	w.cancel()
	return len(p), nil
}

func TestModelsVerifyCancel(t *testing.T) {
	dir := t.TempDir()
	data := makeTestFafBytes("mistral5", 7, 12)
	must(t, os.WriteFile(filepath.Join(dir, "weights.faf"), data, 0600))
	srv := modelServer(t, data, "", nil)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	var out bytes.Buffer
	c := modelsCLI{out: &out, log: cancelOnStart{cancel}, base: srv.URL}
	if code := c.run(ctx, []string{"verify", "owner/model", "--dir", dir}); code != 1 || out.Len() != 0 {
		t.Fatal(code, out.String())
	}
}

func TestModelsVerifyUnreadable(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root can read mode 000")
	}
	dir := t.TempDir()
	data := makeTestFafBytes("mistral5", 7, 12)
	must(t, os.WriteFile(filepath.Join(dir, "config.json"), []byte("{}"), 0))
	must(t, os.WriteFile(filepath.Join(dir, "weights.faf"), data, 0600))
	srv := modelServer(t, data, `{"rfilename":"config.json","size":2},`, nil)
	out, log := runModels(t, modelsCLI{base: srv.URL}, t.Context(), 1, "verify", "owner/model", "--dir", dir)
	if !strings.Contains(out, "config.json ERROR\nweights.faf ok") || !strings.Contains(log, "permission denied") || !strings.Contains(log, "start weights.faf 0/") {
		t.Fatal(out, log)
	}
}

func TestModelsVerifyRemoteOmissions(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, `{"sha":"testrevision","siblings":[{"rfilename":"config.json","size":2}]}`)
	}))
	defer srv.Close()
	out, _ := runModels(t, modelsCLI{base: srv.URL}, t.Context(), 1, "verify", "thinkingcap-qwen4-35b-a3b", "--dir", t.TempDir())
	for _, name := range []string{"tokenizer.json", "config.json", "preprocessor_config.json", "vision.faf", "ngram.table", "weights_speedy.faf"} {
		if !strings.Contains(out, name+" MISSING") {
			t.Fatal(out)
		}
	}
}
