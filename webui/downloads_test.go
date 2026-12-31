package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
)

func makeTestFafBytes(arch string, version uint32, encoding uint8) []byte {
	var idx bytes.Buffer
	_ = binary.Write(&idx, binary.LittleEndian, uint32(1)) // 1 metadata entry
	_ = binary.Write(&idx, binary.LittleEndian, uint16(len("arch")))
	idx.WriteString("arch")
	_ = binary.Write(&idx, binary.LittleEndian, uint32(len(arch)))
	idx.WriteString(arch)
	if encoding != 0 {
		_ = binary.Write(&idx, binary.LittleEndian, uint32(1)) // 1 tensor
		_ = binary.Write(&idx, binary.LittleEndian, uint16(1))
		idx.WriteByte('w')
		idx.WriteByte(encoding)
		idx.WriteByte(1) // 1 dim
		_ = binary.Write(&idx, binary.LittleEndian, int64(16))
		_ = binary.Write(&idx, binary.LittleEndian, int64(0)) // group_size
		_ = binary.Write(&idx, binary.LittleEndian, int64(0)) // experts
		_ = binary.Write(&idx, binary.LittleEndian, uint16(0)) // parts
		idx.WriteByte(0) // components
	} else {
		_ = binary.Write(&idx, binary.LittleEndian, uint32(0)) // 0 tensors
	}

	var hdr [128]byte
	copy(hdr[:8], "FASTASFK")
	binary.LittleEndian.PutUint32(hdr[8:12], version)
	binary.LittleEndian.PutUint32(hdr[12:16], 128)
	binary.LittleEndian.PutUint64(hdr[16:24], 128)
	binary.LittleEndian.PutUint64(hdr[24:32], uint64(idx.Len()))
	out := make([]byte, 0, 128+idx.Len())
	out = append(out, hdr[:]...)
	out = append(out, idx.Bytes()...)
	return out
}

func TestDownloadCatalogMatchesProfiles(t *testing.T) {
	root := filepath.Join(t.TempDir(), "my models")
	dir := t.TempDir()
	a, err := newApp(dir, checker, "", "", "../deploy", root, newPodman("unused", "faf"))
	must(t, err)
	if len(a.downloads.models) != len(seeds) {
		t.Fatal("expected a bundle per seeded profile")
	}
	for _, m := range a.downloads.models {
		p, err := a.read(m.ID)
		must(t, err)
		v := parseConf(string(p), nil)
		if v["prompt-cache-dir"] != filepath.Join(root, "prompt-cache") || v["vision"] != filepath.Join(root, m.Dir, "vision.faf") {
			t.Fatal(m.ID, v["prompt-cache-dir"], v["vision"])
		}
		if m.Revision != "" || !strings.HasPrefix(m.Repo, "Cheblan/") || filepath.Base(m.Dir) != m.Dir {
			t.Fatalf("expected unpinned dynamic catalog entry, got %+v", m)
		}
		want := []string{v["weights"], v["tokenizer"], filepath.Join(root, m.Dir, "vision.faf")}
		if v["ngram"] != "" {
			want = append(want, v["ngram"], filepath.Join(root, m.Dir, "config.json"),
				filepath.Join(root, m.Dir, "preprocessor_config.json"))
		}
		for _, f := range m.Files {
			if f.SHA256 != "" || !slices.Contains(want, filepath.Join(root, m.Dir, f.Name)) {
				t.Fatalf("unexpected file entry %+v for %s", f, m.ID)
			}
		}
		if len(m.Files) != len(want) || filepath.Base(v["weights"]) != m.Files[len(m.Files)-1].Name {
			t.Fatal(m.ID, want)
		}
	}
}

func TestQwen4CatalogVariant(t *testing.T) {
	const id = "thinkingcap-qwen4-35b-a3b"
	const bundle = "ThinkingCap-Qwen4-35B-A3B-faf"
	root := filepath.Join(t.TempDir(), "my models")
	classic := filepath.Join(root, bundle, "weights.faf")
	speedy := filepath.Join(root, bundle, "weights_speedy.faf")
	for _, tc := range []struct {
		name, profile, seed, want, file string
	}{
		{"no template", "", "", "Speedy (Recommended)", "weights_speedy.faf"},
		{"new template", "", "weights_speedy.faf", "Speedy (Recommended)", "weights_speedy.faf"},
		{"saved speedy", speedy, "weights.faf", "Speedy (Recommended)", "weights_speedy.faf"},
		{"saved Q8", filepath.Join(root, bundle, "weights_near_native.faf"), "weights_speedy.faf", "Near-Native", "weights_near_native.faf"},
		{"custom path", "/other/" + bundle + "/weights.faf", "weights.faf", "Speedy (Recommended)", "weights_speedy.faf"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir, seed := t.TempDir(), ""
			must(t, os.WriteFile(filepath.Join(dir, "copy.conf"), []byte("weights = "+classic), 0o600))
			if tc.profile != "" {
				must(t, os.WriteFile(filepath.Join(dir, id+".conf"), []byte("weights = "+tc.profile+" # saved"), 0o600))
			}
			if tc.seed != "" {
				seed = t.TempDir()
				must(t, os.WriteFile(filepath.Join(seed, "faf-server."+id+".conf"), []byte("weights = /models/"+bundle+"/"+tc.seed), 0o600))
			}
			a, err := newApp(dir, checker, "", "", seed, root, newPodman("unused", "faf"))
			must(t, err)
			status := a.downloadStatus()
			m := status["models"].([]modelBundle)[0]
			if m.ID != id || m.Name != "ThinkingCap Qwen4 35B A3B · "+tc.want || len(m.Files) != 6 || m.Files[5].Name != tc.file {
				t.Fatal(m)
			}
			body, err := json.Marshal(status)
			must(t, err)
			if strings.Contains(string(body), `"alternatives"`) {
				t.Fatal("unexpected alternate catalog in download response")
			}
		})
	}
}

func TestInspectPrefersSpeedyPack(t *testing.T) {
	files := map[string][]byte{
		"weights_near_native.faf": makeTestFafBytes("qwen4moe", 6, 6),
		"weights_speedy.faf":      makeTestFafBytes("qwen4moe", 6, 9),
	}
	apiBody := fakeHFAPIJSON("cb37d38f7d578bb8718bf0b405ce27091176f730", files, true)
	a := &app{modelsDir: t.TempDir(), dir: t.TempDir(), rt: newPodman("unused", "faf")}
	a.downloads.repoCache = make(map[string]cachedRepo)
	a.downloads.client.Transport = testTransport(func(r *http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(apiBody))}, nil
	})
	req := httptest.NewRequest("GET", "http://localhost/api/downloads/inspect?repo=Cheblan/ThinkingCap-Qwen4-35B-A3B-faf", nil)
	w := httptest.NewRecorder()
	a.ServeHTTP(w, req)
	if w.Code != 200 {
		t.Fatalf("inspect failed: %d %s", w.Code, w.Body)
	}
	var res struct {
		Selected string `json:"selected"`
		Weights  []struct {
			Name string `json:"name"`
		} `json:"weights"`
	}
	must(t, json.Unmarshal(w.Body.Bytes(), &res))
	if res.Selected != "weights_speedy.faf" || len(res.Weights) != 2 || res.Weights[0].Name != "weights_speedy.faf" {
		t.Fatalf("expected weights_speedy.faf first and selected, got %+v", res)
	}
}

func TestFafHeaderCompatibility(t *testing.T) {
	dir := t.TempDir()
	okHT3 := filepath.Join(dir, "ok_ht3.faf")
	must(t, os.WriteFile(okHT3, makeTestFafBytes("mistral5", 7, 12), 0o644))
	info, err := checkFafCompat(okHT3)
	must(t, err)
	if info.Version != 7 || info.Arch != "mistral5" || !slices.Contains(info.Encodings, "ht3") || !strings.Contains(info.Summary(), "ht3") {
		t.Fatalf("unexpected header info: %+v", info)
	}

	futureVer := filepath.Join(dir, "future.faf")
	must(t, os.WriteFile(futureVer, makeTestFafBytes("mistral5", 9, 12), 0o644))
	if _, err := checkFafCompat(futureVer); err == nil || !strings.Contains(err.Error(), "v9") {
		t.Fatalf("expected unsupported version error, got %v", err)
	}

	badEnc := filepath.Join(dir, "bad_enc.faf")
	must(t, os.WriteFile(badEnc, makeTestFafBytes("qwen4moe", 7, 99), 0o644))
	if _, err := checkFafCompat(badEnc); err == nil || !strings.Contains(err.Error(), "encoding") {
		t.Fatalf("expected unsupported encoding error, got %v", err)
	}

	badMagic := filepath.Join(dir, "bad_magic.faf")
	must(t, os.WriteFile(badMagic, bytes.Repeat([]byte("X"), 128), 0o644))
	if _, err := checkFafCompat(badMagic); err == nil || !strings.Contains(err.Error(), "bad magic") {
		t.Fatalf("expected bad magic error, got %v", err)
	}

	badArch := filepath.Join(dir, "bad_arch.faf")
	must(t, os.WriteFile(badArch, makeTestFafBytes("unknown_llm", 6, 1), 0o644))
	if _, err := checkFafCompat(badArch); err == nil || !strings.Contains(err.Error(), "architecture") {
		t.Fatalf("expected unsupported architecture error, got %v", err)
	}
}

func TestParseHFURLValidation(t *testing.T) {
	repo, ref, file, err := parseHFURL("https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-HT3-FAF/resolve/main/weights_64gb_ht3.faf")
	must(t, err)
	if repo != "abliter8-ai/NemoChonk-Nano-95B-A7B-HT3-FAF" || ref != "main" || file != "weights_64gb_ht3.faf" {
		t.Fatalf("unexpected parse: %q %q %q", repo, ref, file)
	}
	repo, _, file, err = parseHFURL("https://hf.co/Cheblan/Qwen4-35B-A3B-faf")
	must(t, err)
	if repo != "Cheblan/Qwen4-35B-A3B-faf" || file != "" {
		t.Fatalf("unexpected repo parse: %q %q", repo, file)
	}
	for _, bad := range []string{
		"http://huggingface.co/Cheblan/Qwen4-35B-A3B-faf",
		"https://evil.example/Cheblan/Qwen4-35B-A3B-faf/resolve/main/weights.faf",
		"https://huggingface.co/owner/repo/resolve/main/../secret.faf",
		"https://huggingface.co/owner/repo/resolve/main/vision.faf",
		"https://huggingface.co/owner/repo/resolve/main/weights.bin",
	} {
		if _, _, _, err := parseHFURL(bad); err == nil {
			t.Fatalf("expected error for %q", bad)
		}
	}
}

type testTransport func(*http.Request) (*http.Response, error)

func (f testTransport) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func fakeHFAPIJSON(sha string, files map[string][]byte, withLFS bool) string {
	type lfsObj struct {
		SHA256 string `json:"sha256"`
	}
	type sib struct {
		RFilename string  `json:"rfilename"`
		Size      int64   `json:"size"`
		LFS       *lfsObj `json:"lfs,omitempty"`
	}
	resp := struct {
		SHA      string `json:"sha"`
		Siblings []sib  `json:"siblings"`
	}{SHA: sha}
	for name, data := range files {
		s := sib{RFilename: name, Size: int64(len(data))}
		if withLFS && strings.HasSuffix(name, ".faf") {
			s.LFS = &lfsObj{SHA256: digest(data)}
		}
		resp.Siblings = append(resp.Siblings, s)
	}
	b, _ := json.Marshal(resp)
	return string(b)
}

func downloadAppWithData(t *testing.T, weights []byte, transport testTransport) (*app, string) {
	t.Helper()
	root := t.TempDir()
	a := &app{modelsDir: root, dir: t.TempDir(), rt: newPodman("unused", "faf")}
	f := modelFile{Name: "weights.faf", Size: int64(len(weights)), SHA256: digest(weights)}
	a.downloads.models = []modelBundle{{ID: "test", Repo: "owner/test", Revision: "abc123456789", Dir: "test", Files: []modelFile{f}, Size: f.Size}}
	a.downloads.hfAPIBase = "https://huggingface.co"
	a.downloads.hfDownloadBase = "https://huggingface.co"
	a.downloads.repoCache = make(map[string]cachedRepo)
	apiBody := fakeHFAPIJSON("abc123456789", map[string][]byte{"weights.faf": weights}, true)
	a.downloads.client.Transport = testTransport(func(r *http.Request) (*http.Response, error) {
		if strings.HasPrefix(r.URL.Path, "/api/models/") {
			return &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": {"application/json"}},
				Body: io.NopCloser(strings.NewReader(apiBody))}, nil
		}
		return transport(r)
	})
	must(t, os.Mkdir(filepath.Join(root, "test"), 0o755))
	t.Cleanup(a.actions.Wait)
	return a, filepath.Join(root, "test", f.partial("abc123456789"))
}

func doDownloadReq(t *testing.T, a *app, path, body string, want int) *downloadJob {
	t.Helper()
	method := "GET"
	if body != "" {
		method = "POST"
	}
	r := httptest.NewRequest(method, "http://localhost/api/downloads"+path, strings.NewReader(body))
	r.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	a.ServeHTTP(w, r)
	if w.Code != want {
		t.Fatalf("%d, expected %d: %s", w.Code, want, w.Body)
	}
	var result struct{ Job *downloadJob }
	must(t, json.Unmarshal(w.Body.Bytes(), &result))
	return result.Job
}

const testDownload = `{"id":"test"}`

func TestDownloadResumeWithoutHash(t *testing.T) {
	dir, err := os.OpenRoot(t.TempDir())
	must(t, err)
	defer dir.Close()
	f := modelFile{Name: "config.json", Size: 2}
	must(t, dir.WriteFile(f.partial("rev"), []byte("{"), 0600))
	d := &downloadManager{}
	d.client.Transport = testTransport(func(r *http.Request) (*http.Response, error) {
		if r.Header.Get("Range") != "bytes=1-" {
			t.Fatal(r.Header)
		}
		return &http.Response{StatusCode: 206, Header: http.Header{"Content-Range": {"bytes 1-1/2"}},
			ContentLength: 1, Body: io.NopCloser(strings.NewReader("}"))}, nil
	})
	_, err = d.fetchFile(t.Context(), dir, "https://example.org/config.json", "rev", &f, false, false, nil)
	must(t, err)
	got, err := dir.ReadFile(f.Name)
	must(t, err)
	if string(got) != "{}" || d.job.Bytes != 2 {
		t.Fatalf("got %q, counted %d bytes", got, d.job.Bytes)
	}
}

func TestDownloadResumeAndPublish(t *testing.T) {
	weights := makeTestFafBytes("qwen4moe", 6, 9)
	split := 80
	a, part := downloadAppWithData(t, weights, func(r *http.Request) (*http.Response, error) {
		if r.URL.String() != "https://huggingface.co/owner/test/resolve/abc123456789/weights.faf" {
			t.Errorf("unexpected URL %v", r.URL)
		}
		rest := weights[split:]
		return &http.Response{StatusCode: 206,
			Header:        http.Header{"Content-Range": {"bytes " + itoa(split) + "-" + itoa(len(weights)-1) + "/" + itoa(len(weights))}},
			ContentLength: int64(len(rest)), Body: io.NopCloser(bytes.NewReader(rest))}, nil
	})
	other := []string{t.TempDir()}
	_, err := a.saveWebuiConfig(nil, &other, nil, nil, nil, nil)
	must(t, err)
	must(t, os.WriteFile(part, weights[:split], 0o644))
	doDownloadReq(t, a, "", `{"id":"../test"}`, 400)
	doDownloadReq(t, a, "", `{"url":"http://localhost/bad.faf"}`, 400)
	doDownloadReq(t, a, "", testDownload, 202)
	a.actions.Wait()
	job := doDownloadReq(t, a, "", "", 200)
	if job.State != "complete" || job.Bytes != int64(len(weights)) || job.Format != "v6 · qwen4moe" {
		t.Fatalf("unexpected job: %+v", job)
	}
	if _, err := os.Stat(part); !os.IsNotExist(err) {
		t.Fatal("partial left behind")
	}
	p := filepath.Join(a.modelsDir, "test", "weights.faf")
	if len(a.paths()["weights"].([]string)) != 0 {
		t.Fatal("download followed editable scan roots")
	}
	roots := a.defaultScanDirs()
	_, err = a.saveWebuiConfig(nil, &roots, nil, nil, nil, nil)
	must(t, err)
	if !slices.Equal(a.paths()["weights"].([]string), []string{p}) {
		t.Fatal("download not discovered")
	}
}

func TestDownloadCustomRepoInspectAndFetch(t *testing.T) {
	weights := makeTestFafBytes("mistral5", 7, 12)
	tok := []byte(`{"tokenizer":"ok"}`)
	files := map[string][]byte{
		"weights_64gb_ht3.faf": weights,
		"tekken.json":          tok,
	}
	apiBody := fakeHFAPIJSON("deadbeef00001111222233334444555566667777", files, true)
	root := t.TempDir()
	a := &app{modelsDir: root, dir: t.TempDir(), rt: newPodman("unused", "faf")}
	a.downloads.repoCache = make(map[string]cachedRepo)
	a.downloads.client.Transport = testTransport(func(r *http.Request) (*http.Response, error) {
		if strings.HasPrefix(r.URL.Path, "/api/models/abliter8-ai/NemoChonk-Nano-95B-A7B-HT3-FAF") {
			return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(apiBody))}, nil
		}
		name := filepath.Base(r.URL.Path)
		data, ok := files[name]
		if !ok {
			return &http.Response{StatusCode: 404, Body: io.NopCloser(strings.NewReader(""))}, nil
		}
		return &http.Response{StatusCode: 200, ContentLength: int64(len(data)), Body: io.NopCloser(bytes.NewReader(data))}, nil
	})
	t.Cleanup(a.actions.Wait)

	// 1. Inspect via /api/downloads/inspect
	req := httptest.NewRequest("GET", "http://localhost/api/downloads/inspect?repo=abliter8-ai/NemoChonk-Nano-95B-A7B-HT3-FAF", nil)
	w := httptest.NewRecorder()
	a.ServeHTTP(w, req)
	if w.Code != 200 || !strings.Contains(w.Body.String(), "weights_64gb_ht3.faf") || !strings.Contains(w.Body.String(), "tekken.json") {
		t.Fatalf("inspect failed: %d %s", w.Code, w.Body)
	}

	// 2. Download via direct Hugging Face URL (no catalog pin needed!)
	doDownloadReq(t, a, "", `{"url":"https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-HT3-FAF/resolve/main/weights_64gb_ht3.faf"}`, 202)
	a.actions.Wait()
	job := doDownloadReq(t, a, "", "", 200)
	if job.State != "complete" || !strings.Contains(job.Format, "ht3") {
		t.Fatalf("custom download failed: %+v", job)
	}
	if _, err := os.Stat(filepath.Join(root, "abliter8-ai-NemoChonk-Nano-95B-A7B-HT3-FAF", "weights_64gb_ht3.faf")); err != nil {
		t.Fatal("missing custom weights:", err)
	}
	if _, err := os.Stat(filepath.Join(root, "abliter8-ai-NemoChonk-Nano-95B-A7B-HT3-FAF", "tekken.json")); err != nil {
		t.Fatal("missing companion tekken.json:", err)
	}
	if got := a.downloads.dirForRepo("Cheblan/NemoChonk-Nano-95B-A7B-Preview-faf"); got != "NemoChonk-Nano-95B-A7B-Preview-faf" {
		t.Fatalf("expected catalog repo to reuse catalog dir, got %q", got)
	}
	if got := a.downloads.dirForRepo("other-owner/NemoChonk-Nano-95B-A7B-Preview-faf"); got != "other-owner-NemoChonk-Nano-95B-A7B-Preview-faf" {
		t.Fatalf("expected other owner repo to use Owner-Repo dir, got %q", got)
	}
}

func TestDownloadRejectsIncompatibleFafAfterFetch(t *testing.T) {
	bad := makeTestFafBytes("mistral5", 99, 12)
	a, part := downloadAppWithData(t, bad, func(r *http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: 200, ContentLength: int64(len(bad)), Body: io.NopCloser(bytes.NewReader(bad))}, nil
	})
	doDownloadReq(t, a, "", testDownload, 202)
	a.actions.Wait()
	job := doDownloadReq(t, a, "", "", 200)
	if job.State != "failed" || !strings.Contains(job.Error, "incompatible") || !strings.Contains(job.Error, "v99") {
		t.Fatalf("expected incompatible error, got %+v", job)
	}
	if _, err := os.Stat(part); !os.IsNotExist(err) {
		t.Fatal("incompatible partial left behind")
	}
}

func TestDownloadRangeIgnored(t *testing.T) {
	weights := makeTestFafBytes("qwen4exp", 6, 1)
	a, part := downloadAppWithData(t, weights, func(*http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: 200, ContentLength: int64(len(weights)), Body: io.NopCloser(bytes.NewReader(weights))}, nil
	})
	must(t, os.WriteFile(part, []byte("old"), 0o644))
	doDownloadReq(t, a, "", testDownload, 202)
	a.actions.Wait()
	if job := doDownloadReq(t, a, "", "", 200); job.State != "complete" || job.Bytes != int64(len(weights)) {
		t.Fatal(job)
	}
}

func TestDownloadCancelAndConflict(t *testing.T) {
	weights := makeTestFafBytes("qwen4moe", 6, 9)
	entered := make(chan struct{})
	a, part := downloadAppWithData(t, weights, func(r *http.Request) (*http.Response, error) {
		close(entered)
		<-r.Context().Done()
		return nil, r.Context().Err()
	})
	must(t, os.WriteFile(part, weights[:10], 0o644))
	doDownloadReq(t, a, "", testDownload, 202)
	select {
	case <-entered:
	case <-time.After(5 * time.Second):
		t.Fatal("request did not start")
	}
	doDownloadReq(t, a, "", testDownload, 409)
	doDownloadReq(t, a, "/cancel", `{"id":"other"}`, 409)
	doDownloadReq(t, a, "/cancel", testDownload, 202)
	a.actions.Wait()
	if job := doDownloadReq(t, a, "", "", 200); job.State != "cancelled" || job.Bytes != 10 {
		t.Fatal(job)
	}
}

func TestDownloadRejectsUnsafeTargets(t *testing.T) {
	weights := makeTestFafBytes("qwen4moe", 6, 9)
	for _, kind := range []string{"directory symlink", "partial symlink", "partial hardlink", "existing file", "destination symlink"} {
		t.Run(kind, func(t *testing.T) {
			a, part := downloadAppWithData(t, weights, func(*http.Request) (*http.Response, error) {
				t.Error("unexpected HTTP request")
				return nil, errors.New("unexpected request")
			})
			outside := filepath.Join(t.TempDir(), "keep")
			must(t, os.WriteFile(outside, []byte("secret"), 0o644))
			dest := filepath.Join(a.modelsDir, "test", "weights.faf")
			switch kind {
			case "directory symlink":
				must(t, os.Remove(filepath.Dir(dest)))
				must(t, os.Symlink(filepath.Dir(outside), filepath.Dir(dest)))
			case "partial symlink":
				must(t, os.Symlink(outside, part))
			case "partial hardlink":
				must(t, os.Link(outside, part))
			case "existing file":
				must(t, os.Link(outside, dest))
			case "destination symlink":
				must(t, os.Symlink(outside, dest))
			}
			doDownloadReq(t, a, "", testDownload, 202)
			a.actions.Wait()
			if job := doDownloadReq(t, a, "", "", 200); job.State != "failed" {
				t.Fatal(job)
			}
			data, err := os.ReadFile(outside)
			must(t, err)
			if string(data) != "secret" {
				t.Fatal("changed existing file")
			}
		})
	}
}

func TestDownloadRejectsCorruptResponse(t *testing.T) {
	weights := makeTestFafBytes("qwen4moe", 6, 9)
	corrupt := append([]byte(nil), weights...)
	corrupt[len(corrupt)-1] ^= 0xFF
	for _, code := range []int{200, 206, 403} {
		a, part := downloadAppWithData(t, weights, func(*http.Request) (*http.Response, error) {
			return &http.Response{StatusCode: code, ContentLength: int64(len(corrupt)), Body: io.NopCloser(bytes.NewReader(corrupt))}, nil
		})
		doDownloadReq(t, a, "", testDownload, 202)
		a.actions.Wait()
		job := doDownloadReq(t, a, "", "", 200)
		if job.State != "failed" || job.Error == "" || len(a.paths()["weights"].([]string)) != 0 {
			t.Fatal(job)
		}
		if _, err := os.Stat(part); code == 200 && !os.IsNotExist(err) {
			t.Fatal("checksum failure left a bad partial")
		}
	}
}

const verifyTestModel = `{"id":"test","verify_only":true}`

func TestDownloadVerifyOnlyOffline(t *testing.T) {
	weights := makeTestFafBytes("mistral5", 7, 12)
	a, part := downloadAppWithData(t, weights, func(*http.Request) (*http.Response, error) {
		t.Error("verify_only should not use the network")
		return nil, errors.New("unexpected request")
	})
	dir := filepath.Dir(part)
	file := filepath.Join(dir, "weights.faf")
	must(t, os.WriteFile(filepath.Join(a.dir, "local.conf"), []byte("weights = "+file+"\n"), 0o600))
	must(t, os.WriteFile(file, weights, 0o644))
	status := func() modelBundle { return a.downloadStatus()["models"].([]modelBundle)[0] }
	if m := status(); !m.Installed || m.Verified {
		t.Fatal(m)
	}
	doDownloadReq(t, a, "", verifyTestModel, 202)
	a.actions.Wait()
	job := doDownloadReq(t, a, "", "", 200)
	if job.State != "complete" || !job.VerifyOnly || !strings.Contains(job.Format, "ht3") {
		t.Fatalf("unexpected verify job: %+v", job)
	}
	if m := status(); !m.Verified || !strings.Contains(m.Format, "ht3") {
		t.Fatalf("expected verified ht3 bundle: %+v", m)
	}
}

func TestDownloadVerificationSnapshot(t *testing.T) {
	weights := makeTestFafBytes("qwen4moe", 6, 9)
	a, part := downloadAppWithData(t, weights, nil)
	file := filepath.Join(filepath.Dir(part), "weights.faf")
	status := func() modelBundle { return a.downloadStatus()["models"].([]modelBundle)[0] }
	for _, change := range []string{"edit", "replace", "remove"} {
		must(t, os.WriteFile(file, weights, 0o644))
		stamp := time.Unix(1700000000, 0)
		must(t, os.Chtimes(file, stamp, stamp))
		doDownloadReq(t, a, "", verifyTestModel, 202)
		a.actions.Wait()
		if !status().Verified {
			t.Fatal("verification failed before", change)
		}
		edited := append([]byte(nil), weights...)
		edited[len(edited)-1] ^= 1
		switch change {
		case "edit":
			must(t, os.WriteFile(file, edited, 0o644))
		case "replace":
			must(t, os.WriteFile(part, edited, 0o644))
			must(t, os.Chtimes(part, stamp, stamp))
			must(t, os.Rename(part, file))
		case "remove":
			must(t, os.Remove(file))
		}
		if m := status(); m.Verified || m.Installed != (change != "remove") {
			t.Fatal(change, m)
		}
	}
}

func TestDownloadDeleteBlockedDuringActiveDownload(t *testing.T) {
	root := t.TempDir()
	dir := filepath.Join(root, "m1")
	must(t, os.MkdirAll(dir, 0o755))
	a := &app{modelsDir: root, dir: t.TempDir(), rt: newPodman("unused", "faf")}
	a.downloads.models = []modelBundle{{ID: "m1", Dir: "m1"}}
	a.downloads.job = downloadJob{ID: "m1", State: "downloading"}
	err := a.deleteDiskModel("m1")
	if err == nil || !strings.Contains(err.Error(), "download is running") {
		t.Fatalf("expected 409 during active download, got %v", err)
	}
	if _, statErr := os.Stat(dir); statErr != nil {
		t.Fatalf("model dir was deleted during active download: %v", statErr)
	}
}

func TestDownloadResolveRepoAuthErrorsAndPinnedRef(t *testing.T) {
	t.Setenv("HF_TOKEN", "hf_secret_test")
	var gotAuth string
	var gotPath string
	d := &downloadManager{hfAPIBase: "https://huggingface.co", repoCache: make(map[string]cachedRepo)}
	weights := makeTestFafBytes("qwen4moe", 6, 9)
	d.client.Transport = testTransport(func(r *http.Request) (*http.Response, error) {
		gotAuth = r.Header.Get("Authorization")
		gotPath = r.URL.Path
		switch {
		case strings.Contains(r.URL.Path, "auth-fail"):
			return &http.Response{StatusCode: 401, Body: io.NopCloser(strings.NewReader(""))}, nil
		case strings.Contains(r.URL.Path, "not-found"):
			return &http.Response{StatusCode: 404, Body: io.NopCloser(strings.NewReader(""))}, nil
		case strings.Contains(r.URL.Path, "rate-limit"):
			return &http.Response{StatusCode: 429, Header: http.Header{"Retry-After": {"30"}}, Body: io.NopCloser(strings.NewReader(""))}, nil
		default:
			apiBody := fakeHFAPIJSON("deadbeef00001111222233334444555566667777", map[string][]byte{"weights.faf": weights}, true)
			return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(apiBody))}, nil
		}
	})
	if _, err := d.resolveRepo(t.Context(), "org/auth-fail"); err == nil || !strings.Contains(err.Error(), "HF_TOKEN") {
		t.Fatalf("expected HF_TOKEN hint on 401, got %v", err)
	}
	if gotAuth != "Bearer hf_secret_test" {
		t.Fatalf("expected Authorization header to huggingface.co, got %q", gotAuth)
	}
	if _, err := d.resolveRepo(t.Context(), "org/not-found"); err == nil || !strings.Contains(err.Error(), "not found") {
		t.Fatalf("expected not found message on 404, got %v", err)
	}
	if _, err := d.resolveRepo(t.Context(), "org/rate-limit"); err == nil || !strings.Contains(err.Error(), "30s") {
		t.Fatalf("expected Retry-After seconds on 429, got %v", err)
	}
	info, err := d.resolveRepoRef(t.Context(), "org/pinned", "v1.2.3")
	must(t, err)
	if !strings.Contains(gotPath, "/revision/v1.2.3") {
		t.Fatalf("expected pinned ref in API URL, got %s", gotPath)
	}
	m := modelBundle{Repo: "org/pinned", pinnedRef: "v1.2.3"}
	must(t, applyRepoFiles(&m, info, []string{"weights.faf"}))
	if m.Revision != "deadbeef00001111222233334444555566667777" {
		t.Fatalf("expected resolved commit SHA preserved over mutable ref, got %q", m.Revision)
	}
	// Fallback to pinnedRef only when the API response omits SHA.
	infoNoSHA := info
	infoNoSHA.SHA = ""
	mFallback := modelBundle{Repo: "org/pinned", pinnedRef: "v1.2.3"}
	must(t, applyRepoFiles(&mFallback, infoNoSHA, []string{"weights.faf"}))
	if mFallback.Revision != "v1.2.3" {
		t.Fatalf("expected pinned ref fallback when SHA is empty, got %q", mFallback.Revision)
	}
}

func TestDownloadClearsStaleBlockedOnFileChange(t *testing.T) {
	weights := makeTestFafBytes("qwen4moe", 6, 9)
	a, part := downloadAppWithData(t, weights, nil)
	dir := filepath.Dir(part)
	file := filepath.Join(dir, "weights.faf")
	corrupt := append([]byte(nil), weights...)
	corrupt[0] = 'X'
	must(t, os.WriteFile(file, corrupt, 0o644))
	stamp := time.Unix(1700000000, 0)
	must(t, os.Chtimes(file, stamp, stamp))

	doDownloadReq(t, a, "", verifyTestModel, 202)
	a.actions.Wait()
	status := func() modelBundle { return a.downloadStatus()["models"].([]modelBundle)[0] }
	if m := status(); m.Blocked == "" {
		t.Fatal("expected blocked status after failed verify")
	}

	// Replace the file atomically and verify stale block clears without waiting for a new download.
	must(t, os.WriteFile(part, weights, 0o644))
	must(t, os.Rename(part, file))
	if m := status(); m.Blocked != "" {
		t.Fatalf("expected stale blocked cleared after file replacement, got %q", m.Blocked)
	}
}

func TestDownloadDirForRepoRaceAndCollision(t *testing.T) {
	d := &downloadManager{
		models: []modelBundle{
			{ID: "hf:a-b/c:w.faf", Repo: "a-b/c", Dir: "a-b-c", Custom: true},
		},
	}
	if got := d.dirForRepo("a/b-c"); got == "a-b-c" || !strings.HasPrefix(got, "a-b-c-") {
		t.Fatalf("expected disambiguated dir for colliding custom repo, got %q", got)
	}
	if got := d.dirForRepo("a-b/c"); got != "a-b-c" {
		t.Fatalf("expected existing custom repo dir reused, got %q", got)
	}

	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		for i := 0; i < 200; i++ {
			_ = d.dirForRepo("other/repo")
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < 200; i++ {
			d.mu.Lock()
			d.models = append(d.models, modelBundle{ID: "x", Repo: "x/y", Dir: "x-y", Custom: true})
			d.mu.Unlock()
		}
	}()
	wg.Wait()
}

func TestInspectRejectsInvalidRefAndStatusUsesPinnedCacheKey(t *testing.T) {
	a := &app{modelsDir: t.TempDir(), dir: t.TempDir(), rt: newPodman("unused", "faf")}
	a.downloads.repoCache = make(map[string]cachedRepo)
	_, err := a.inspectHFSource(t.Context(), "", "https://huggingface.co/owner/repo/tree/bad..ref", "")
	if err == nil || !strings.Contains(err.Error(), "invalid revision") {
		t.Fatalf("expected invalid revision error, got %v", err)
	}

	a.downloads.models = []modelBundle{
		{ID: "m1", Repo: "owner/repo", pinnedRef: "v1.0", Dir: "owner-repo", Files: []modelFile{{Name: "weights.faf"}}},
	}
	a.downloads.repoCache["owner/repo@v1.0"] = cachedRepo{
		fetchedAt: time.Now(),
		info: hfRepoInfo{
			SHA:      "v1.0",
			Siblings: []hfRepoFile{{RFilename: "weights.faf", Size: 1234}},
		},
	}
	st := a.downloadStatus()
	m := st["models"].([]modelBundle)[0]
	if m.Size != 1234 {
		t.Fatalf("expected downloadStatus to match pinnedRef cache key, got size=%d", m.Size)
	}
}

func TestDownloadEscapesRevisionInURL(t *testing.T) {
	weights := makeTestFafBytes("qwen4moe", 6, 9)
	a := &app{modelsDir: t.TempDir(), dir: t.TempDir(), rt: newPodman("unused", "faf")}
	a.downloads.hfAPIBase = "https://huggingface.co"
	a.downloads.hfDownloadBase = "https://huggingface.co"
	a.downloads.repoCache = make(map[string]cachedRepo)
	var gotEscaped string
	apiBody := fakeHFAPIJSON("release/v1", map[string][]byte{"weights.faf": weights}, true)
	a.downloads.client.Transport = testTransport(func(r *http.Request) (*http.Response, error) {
		if strings.HasPrefix(r.URL.Path, "/api/models/") {
			return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(apiBody))}, nil
		}
		gotEscaped = r.URL.EscapedPath()
		return &http.Response{StatusCode: 200, ContentLength: int64(len(weights)), Body: io.NopCloser(bytes.NewReader(weights))}, nil
	})
	m := modelBundle{ID: "revtest", Repo: "owner/test", pinnedRef: "release/v1", Dir: "owner-test", Files: []modelFile{{Name: "weights.faf"}}}
	must(t, a.downloads.runJob(t.Context(), a.modelsDir, &m, false, false, nil))
	if !strings.Contains(gotEscaped, "/resolve/release%2Fv1/weights.faf") {
		t.Fatalf("expected escaped revision in download URL, got %q", gotEscaped)
	}
}

func TestDownloadFetchFileBearerAndHTTPSOnly(t *testing.T) {
	t.Setenv("HF_TOKEN", "hf_bearer_test")
	dir, err := os.OpenRoot(t.TempDir())
	must(t, err)
	defer dir.Close()
	var gotAuth string
	d := &downloadManager{}
	d.client.Transport = testTransport(func(r *http.Request) (*http.Response, error) {
		gotAuth = r.Header.Get("Authorization")
		return &http.Response{StatusCode: 200, ContentLength: 2, Body: io.NopCloser(strings.NewReader("{}"))}, nil
	})
	f := modelFile{Name: "config.json", Size: 2}
	_, err = d.fetchFile(t.Context(), dir, "https://huggingface.co/owner/repo/resolve/main/config.json", "main", &f, false, false, nil)
	must(t, err)
	if gotAuth != "Bearer hf_bearer_test" {
		t.Fatalf("expected HF_TOKEN Bearer sent to https://huggingface.co, got %q", gotAuth)
	}

	gotAuth = ""
	d.hfAPIBase = "http://huggingface.co"
	d.repoCache = make(map[string]cachedRepo)
	d.client.Transport = testTransport(func(r *http.Request) (*http.Response, error) {
		gotAuth = r.Header.Get("Authorization")
		return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(`{"sha":"abc","siblings":[]}`))}, nil
	})
	_, err = d.resolveRepoRef(t.Context(), "owner/repo", "")
	must(t, err)
	if gotAuth != "" {
		t.Fatalf("expected HF_TOKEN omitted for http://huggingface.co, got %q", gotAuth)
	}
}

func TestDownloadResolveRepoHTTPDateRetryAfterAndEscapedFilename(t *testing.T) {
	d := &downloadManager{hfAPIBase: "https://huggingface.co", repoCache: make(map[string]cachedRepo)}
	future := time.Now().Add(25 * time.Second).UTC().Format(http.TimeFormat)
	d.client.Transport = testTransport(func(r *http.Request) (*http.Response, error) {
		return &http.Response{
			StatusCode: http.StatusTooManyRequests,
			Header:     http.Header{"Retry-After": {future}},
			Body:       io.NopCloser(strings.NewReader("")),
		}, nil
	})
	_, err := d.resolveRepo(t.Context(), "org/rl")
	if err == nil || !strings.Contains(err.Error(), "try again in ") {
		t.Fatalf("expected Retry-After HTTP-date seconds in error, got %v", err)
	}

	root := t.TempDir()
	must(t, os.MkdirAll(filepath.Join(root, "esc"), 0o755))
	var gotEscaped string
	d.hfDownloadBase = "https://huggingface.co"
	d.client.Transport = testTransport(func(r *http.Request) (*http.Response, error) {
		gotEscaped = r.URL.EscapedPath()
		return &http.Response{StatusCode: 200, ContentLength: 2, Body: io.NopCloser(strings.NewReader("{}"))}, nil
	})
	m := modelBundle{Repo: "owner/repo", Revision: "main", Dir: "esc", Files: []modelFile{{Name: "a#b c.json", Size: 2}}}
	must(t, d.fetch(t.Context(), root, &m, false, false, nil))
	if !strings.HasSuffix(gotEscaped, "/a%23b%20c.json") {
		t.Fatalf("expected escaped filename in download URL, got %q", gotEscaped)
	}

	if got := d.dirForRepo("prompt/cache"); got != "" {
		t.Fatalf("expected reserved prompt-cache rejected, got %q", got)
	}
	d.models = []modelBundle{{ID: "bad", Repo: "org/bad", Dir: "loras"}}
	if got := d.dirForRepo("org/bad"); got != "org-bad" {
		t.Fatalf("expected reserved catalog dir ignored, got %q", got)
	}
}

func itoa(n int) string {
	b, _ := json.Marshal(n)
	return string(b)
}
