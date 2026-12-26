package main

import (
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
)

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
		if v["prompt-cache-dir"] != filepath.Join(root, "prompt-cache") || v["vision"] != "on" {
			t.Fatal(m.ID, v["prompt-cache-dir"], v["vision"])
		}
		if len(m.Revision) != 40 || !strings.HasPrefix(m.Repo, "Cheblan/") || filepath.Base(m.Dir) != m.Dir {
			t.Fatal(m)
		}
		want := []string{v["weights"], v["tokenizer"], filepath.Join(root, m.Dir, "vision.faf")}
		summary, err := a.summary(m.ID)
		must(t, err)
		if slices.Contains(summary.Missing, "ngram") != (v["ngram"] != "") {
			t.Fatalf("%s before download: unexpected missing files %v", m.ID, summary.Missing)
		}
		if v["ngram"] != "" {
			want = append(want, v["ngram"], filepath.Join(root, m.Dir, "config.json"),
				filepath.Join(root, m.Dir, "preprocessor_config.json"))
		}
		for _, f := range m.Files {
			hash, err := hex.DecodeString(f.SHA256)
			must(t, err)
			if len(hash) != 32 || f.Size <= 0 || !slices.Contains(want, filepath.Join(root, m.Dir, f.Name)) {
				t.Fatal(m.ID, f)
			}
		}
		if len(m.Files) != len(want) || filepath.Base(v["weights"]) != m.Files[len(m.Files)-1].Name {
			t.Fatal(m.ID, want)
		}
		// A four-file Qwen download used to look complete but fail during
		// engine startup. Check the profile against a directory missing JSON.
		must(t, os.MkdirAll(filepath.Join(root, m.Dir), 0o755))
		for _, file := range m.Files {
			if file.Name != "config.json" && file.Name != "preprocessor_config.json" {
				must(t, os.WriteFile(filepath.Join(root, m.Dir, file.Name), nil, 0o644))
			}
		}
		if v["ngram"] == "" {
			writeTestFaf(t, v["weights"], "mistral5")
		} else {
			partial, err := a.summary(m.ID)
			must(t, err)
			if !slices.Equal(partial.Missing, []string{"config.json", "preprocessor_config.json"}) {
				t.Fatal(m.ID, partial.Missing)
			}
			for _, name := range partial.Missing {
				must(t, os.WriteFile(filepath.Join(root, m.Dir, name), nil, 0o644))
			}
		}
		complete, err := a.summary(m.ID)
		must(t, err)
		if len(complete.Missing) != 0 {
			t.Fatal(m.ID, complete.Missing)
		}
		if checker != "" {
			clone, err := a.createFromTemplate("copy-"+m.ID, m.ID)
			must(t, err)
			if clone.Text != string(p) {
				t.Errorf("%s: template and seed differ", m.ID)
			}
		}
	}
}

func TestQwen4CatalogVariant(t *testing.T) {
	const id = "qwen4-35b-a3b"
	const bundle = "Qwen4-35B-A3B-faf"
	root := filepath.Join(t.TempDir(), "my models")
	classic := filepath.Join(root, bundle, "weights.faf")
	speedy := filepath.Join(root, bundle, "weights_speedy.faf")
	for _, tc := range []struct {
		name, profile, seed, want string
	}{
		{"no template", "", "", "Speedy"},
		{"old template", "", "weights.faf", "Classic"},
		{"new template", "", "weights_speedy.faf", "Speedy"},
		{"saved classic", classic, "weights_speedy.faf", "Classic"},
		{"saved speedy", speedy, "weights.faf", "Speedy"},
		{"saved Q8", filepath.Join(root, bundle, "weights_near_native.faf"), "weights_speedy.faf", "Near-Native"},
		{"custom path", "/other/" + bundle + "/weights.faf", "weights.faf", "Speedy"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir, seed := t.TempDir(), ""
			// A copy with the same weights must neither select the pack nor trigger reseeding.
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
			file, rev, size := "weights_speedy.faf", "f4165523ae8d32c5574f354b3ae9ffc6a749c7a8", int64(47713126693)
			switch tc.want {
			case "Classic":
				file, rev, size = "weights.faf", "6f747a4f1f995585f355d9f9fe4e8f8ebbdcf286", 47504062757
			case "Near-Native":
				file, size = "weights_near_native.faf", 60413331749
			}
			if m.ID != id || m.Name != "Qwen4 35B A3B · "+tc.want || m.Revision != rev || len(m.Files) != 6 ||
				m.Files[5].Name != file || m.Size != size || m.Remaining != size {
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

type testTransport func(*http.Request) (*http.Response, error)

func (f testTransport) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func downloadApp(t *testing.T, transport testTransport) (*app, string) {
	t.Helper()
	root := t.TempDir()
	a := &app{modelsDir: root, dir: t.TempDir(), rt: newPodman("unused", "faf")}
	f := modelFile{Name: "weights.faf", Size: 6, SHA256: digest([]byte("abcdef"))}
	a.downloads.models = []modelBundle{{ID: "test", Repo: "owner/test", Revision: "abc", Dir: "test", Files: []modelFile{f}, Size: f.Size}}
	a.downloads.client.Transport = transport
	must(t, os.Mkdir(filepath.Join(root, "test"), 0o755))
	t.Cleanup(a.actions.Wait)
	return a, filepath.Join(root, "test", f.partial())
}

func downloadRequest(t *testing.T, a *app, path, body string, want int) *downloadJob {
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

func TestDownloadResumeAndPublish(t *testing.T) {
	a, part := downloadApp(t, func(r *http.Request) (*http.Response, error) {
		if r.URL.String() != "https://huggingface.co/owner/test/resolve/abc/weights.faf" || r.Header.Get("Range") != "bytes=3-" {
			t.Errorf("unexpected request %v", r)
		}
		return &http.Response{StatusCode: 206, Header: http.Header{"Content-Range": {"bytes 3-5/6"}},
			ContentLength: 3, Body: io.NopCloser(strings.NewReader("def"))}, nil
	})
	other := []string{t.TempDir()}
	_, err := a.saveWebuiConfig(nil, &other, nil, nil)
	must(t, err)
	must(t, os.WriteFile(part, []byte("abc"), 0o644))
	downloadRequest(t, a, "", `{"id":"../test"}`, 400)
	downloadRequest(t, a, "", `{"id":"test","url":"http://localhost","path":"/tmp"}`, 202)
	a.actions.Wait()
	job := downloadRequest(t, a, "", "", 200)
	if job.State != "complete" || job.Bytes != 6 || job.Total != 6 || !a.downloadStatus()["models"].([]modelBundle)[0].Installed {
		t.Fatal(job)
	}
	if _, err := os.Stat(part); !os.IsNotExist(err) {
		t.Fatal("partial left behind")
	}
	path := filepath.Join(a.modelsDir, "test", "weights.faf")
	if len(a.paths()["weights"].([]string)) != 0 {
		t.Fatal("download followed editable scan roots")
	}
	roots := a.defaultScanDirs()
	_, err = a.saveWebuiConfig(nil, &roots, nil, nil)
	must(t, err)
	if !slices.Equal(a.paths()["weights"].([]string), []string{path}) {
		t.Fatal("download not discovered")
	}
	data, err := os.ReadFile(path)
	must(t, err)
	if string(data) != "abcdef" {
		t.Fatal(string(data))
	}
}

func TestDownloadRangeIgnored(t *testing.T) {
	a, part := downloadApp(t, func(*http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: 200, ContentLength: 6, Body: io.NopCloser(strings.NewReader("abcdef"))}, nil
	})
	must(t, os.WriteFile(part, []byte("old"), 0o644))
	downloadRequest(t, a, "", testDownload, 202)
	a.actions.Wait()
	if job := downloadRequest(t, a, "", "", 200); job.State != "complete" || job.Bytes != 6 {
		t.Fatal(job)
	}
}

func TestDownloadCancelAndConflict(t *testing.T) {
	entered := make(chan struct{})
	a, part := downloadApp(t, func(r *http.Request) (*http.Response, error) {
		close(entered)
		<-r.Context().Done()
		return nil, r.Context().Err()
	})
	must(t, os.WriteFile(part, []byte("abc"), 0o644))
	downloadRequest(t, a, "", testDownload, 202)
	select {
	case <-entered:
	case <-time.After(5 * time.Second):
		t.Fatal("request did not start")
	}
	downloadRequest(t, a, "", testDownload, 409)
	downloadRequest(t, a, "/cancel", `{"id":"other"}`, 409)
	downloadRequest(t, a, "/cancel", testDownload, 202)
	a.actions.Wait()
	if job := downloadRequest(t, a, "", "", 200); job.State != "cancelled" || job.Bytes != 3 {
		t.Fatal(job)
	}
	data, err := os.ReadFile(part)
	must(t, err)
	if string(data) != "abc" {
		t.Fatal(string(data))
	}
}

func TestDownloadRejectsUnsafeTargets(t *testing.T) {
	for _, kind := range []string{"directory symlink", "partial symlink", "partial hardlink", "existing file", "destination symlink"} {
		t.Run(kind, func(t *testing.T) {
			a, part := downloadApp(t, func(*http.Request) (*http.Response, error) {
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
			downloadRequest(t, a, "", testDownload, 202)
			a.actions.Wait()
			if job := downloadRequest(t, a, "", "", 200); job.State != "failed" {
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
	for _, code := range []int{200, 206, 403} {
		a, part := downloadApp(t, func(*http.Request) (*http.Response, error) {
			return &http.Response{StatusCode: code, ContentLength: 6, Body: io.NopCloser(strings.NewReader("abcde!"))}, nil
		})
		downloadRequest(t, a, "", testDownload, 202)
		a.actions.Wait()
		job := downloadRequest(t, a, "", "", 200)
		if job.State != "failed" || job.Error == "" || len(a.paths()["weights"].([]string)) != 0 {
			t.Fatal(job)
		}
		if _, err := os.Stat(part); code == 200 && !os.IsNotExist(err) {
			t.Fatal("checksum failure left a bad partial")
		}
	}
}

const verifyTestModel = `{"id":"test","verify_only":true}`

func TestDownloadPreflight(t *testing.T) {
	a, part := downloadApp(t, func(*http.Request) (*http.Response, error) {
		t.Error("unexpected HTTP request")
		return nil, errors.New("unexpected request")
	})
	status := func() modelBundle { return a.downloadStatus()["models"].([]modelBundle)[0] }
	dir := filepath.Dir(part)
	must(t, os.Remove(dir))
	if m := status(); m.Installed || m.Available == nil || m.Remaining != 6 || m.Blocked != "" {
		t.Fatal(m)
	}
	downloadRequest(t, a, "", verifyTestModel, 202)
	a.actions.Wait()
	if job := downloadRequest(t, a, "", "", 200); job.State != "failed" || !job.VerifyOnly {
		t.Fatal(job)
	}
	if _, err := os.Stat(dir); !os.IsNotExist(err) {
		t.Fatal("inspection or verification created the model folder")
	}

	// A native installation can grant access to a bundle but not its parent.
	must(t, os.Mkdir(dir, 0o755))
	must(t, os.Chmod(a.modelsDir, 0o555))
	t.Cleanup(func() { must(t, os.Chmod(a.modelsDir, 0o755)) })
	must(t, os.WriteFile(part, []byte("abc"), 0o644))
	if m := status(); m.Remaining != 3 || m.Blocked != "" || m.Installed {
		t.Fatal(m)
	}
	must(t, os.WriteFile(part, []byte("abcdef"), 0o644))
	if m := status(); m.Remaining != 0 || m.Installed || m.Blocked != "" {
		t.Fatal(m)
	}
	downloadRequest(t, a, "", verifyTestModel, 202)
	a.actions.Wait()
	if _, err := os.Stat(part); err != nil {
		t.Fatal("verification published or removed a partial")
	}
	downloadRequest(t, a, "", testDownload, 202)
	a.actions.Wait()
	if m := status(); !m.Installed || !m.Verified || m.Blocked != "" {
		t.Fatal(m)
	}
}

func TestDownloadBlocked(t *testing.T) {
	a, part := downloadApp(t, nil)
	status := func() modelBundle { return a.downloadStatus()["models"].([]modelBundle)[0] }
	a.downloads.models[0].Size = 1 << 62
	if m := status(); !strings.Contains(m.Blocked, "free space") || m.Available == nil {
		t.Fatal(m)
	}
	a.downloads.models[0].Size = 6
	must(t, os.Chmod(filepath.Dir(part), 0o555))
	if m := status(); os.Geteuid() != 0 && !strings.Contains(m.Blocked, "Cannot write") {
		t.Fatal(m)
	}
	root := a.modelsDir
	a.modelsDir = filepath.Join(t.TempDir(), "absent")
	if m := status(); m.Blocked == "" || m.Available != nil || m.Remaining != 6 {
		t.Fatal(m)
	}
	must(t, os.Symlink(root, a.modelsDir))
	if m := status(); m.Blocked == "" {
		t.Fatal("unexpected symlink access")
	}
}

func TestDownloadVerifyOnly(t *testing.T) {
	a, part := downloadApp(t, func(*http.Request) (*http.Response, error) {
		t.Error("verification used the network")
		return nil, errors.New("unexpected request")
	})
	dir := filepath.Dir(part)
	file := filepath.Join(dir, "weights.faf")
	must(t, os.WriteFile(filepath.Join(a.dir, "local.conf"), []byte("weights = "+file+"\n"), 0o600))
	must(t, os.WriteFile(file, []byte("broken"), 0o444))
	must(t, os.Chmod(dir, 0o555))
	t.Cleanup(func() { must(t, os.Chmod(dir, 0o755)) })
	status := func() modelBundle { return a.downloadStatus()["models"].([]modelBundle)[0] }
	if m := status(); !m.Installed || m.Verified || m.Blocked != "" {
		t.Fatal("size check should not hash data", m)
	}
	downloadRequest(t, a, "", verifyTestModel, 202)
	a.actions.Wait()
	if job := downloadRequest(t, a, "", "", 200); job.State != "failed" || !job.VerifyOnly || !strings.Contains(job.Error, "SHA-256") {
		t.Fatal(job)
	}
	data, err := os.ReadFile(file)
	must(t, err)
	if string(data) != "broken" {
		t.Fatal("verification changed the file")
	}
	other := a.downloads.models[0]
	other.ID, other.Dir, other.Blocked = "other", "other", ""
	a.downloads.models = append(a.downloads.models, other)
	downloadRequest(t, a, "", `{"id":"other","verify_only":true}`, 202)
	a.actions.Wait()
	if m := status(); !m.Installed || !strings.Contains(m.Blocked, "SHA-256") {
		t.Fatal(m)
	}
	profile, err := a.summary("local")
	must(t, err)
	if len(profile.PathIssues) != 1 || profile.PathIssues[0].Status != "checksum_mismatch" || profile.PathIssues[0].Path != file {
		t.Fatal(profile.PathIssues)
	}
	must(t, os.Chmod(file, 0o644))
	must(t, os.WriteFile(file, []byte("abcdef"), 0o644))
	downloadRequest(t, a, "", verifyTestModel, 202)
	a.actions.Wait()
	if job := downloadRequest(t, a, "", "", 200); job.State != "complete" || !job.VerifyOnly || job.Phase != "checking" || job.Bytes != 6 || status().Blocked != "" {
		t.Fatal(job)
	}
	profile, err = a.summary("local")
	must(t, err)
	if len(profile.PathIssues) != 0 {
		t.Fatal(profile.PathIssues)
	}
}

func TestDownloadVerificationSnapshot(t *testing.T) {
	a, part := downloadApp(t, nil)
	file := filepath.Join(filepath.Dir(part), "weights.faf")
	status := func() modelBundle { return a.downloadStatus()["models"].([]modelBundle)[0] }
	for _, change := range []string{"edit", "replace", "remove"} {
		must(t, os.WriteFile(file, []byte("abcdef"), 0o644))
		stamp := time.Unix(1700000000, 0)
		must(t, os.Chtimes(file, stamp, stamp))
		downloadRequest(t, a, "", verifyTestModel, 202)
		a.actions.Wait()
		if !status().Verified {
			t.Fatal("verification failed before", change)
		}
		switch change {
		case "edit":
			must(t, os.WriteFile(file, []byte("edited"), 0o644))
		case "replace":
			must(t, os.WriteFile(part, []byte("edited"), 0o644))
			must(t, os.Chtimes(part, stamp, stamp)) // same size and mtime, different inode
			must(t, os.Rename(part, file))
		case "remove":
			must(t, os.Remove(file))
		}
		if m := status(); m.Verified || m.Installed != (change != "remove") {
			t.Fatal(change, m)
		}
		if job := downloadRequest(t, a, "", "", 200); job.State != "complete" {
			t.Fatal("poll changed the last job", job)
		}
	}
}
