// Only the embedded catalog selects network locations, filenames and expected
// contents. Scan roots are editable over HTTP and never grant write access.
package main

import (
	"context"
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"syscall"
	"time"
)

//go:embed models.json
var catalogJSON []byte

type modelFile struct {
	Name   string `json:"name"`
	Size   int64  `json:"size"`
	SHA256 string `json:"sha256"`
}

type modelBundle struct {
	ID        string      `json:"id"`
	Name      string      `json:"name"`
	Repo      string      `json:"repo"`
	Revision  string      `json:"revision"`
	Dir       string      `json:"dir"`
	Files     []modelFile `json:"files"`
	Size      int64       `json:"size"`
	Installed bool        `json:"installed"`
}

type downloadJob struct {
	ID    string `json:"id"`
	State string `json:"state"`
	File  string `json:"file"`
	Bytes int64  `json:"bytes"`
	Total int64  `json:"total"`
	Error string `json:"error"`
}

type downloadManager struct {
	models []modelBundle
	client http.Client
	mu     sync.Mutex
	job    downloadJob
	cancel context.CancelFunc
}

func (d *downloadManager) init() error {
	if err := json.Unmarshal(catalogJSON, &d.models); err != nil {
		return err
	}
	for i, m := range d.models {
		for _, f := range m.Files {
			d.models[i].Size += f.Size
		}
	}
	d.client.CheckRedirect = func(req *http.Request, via []*http.Request) error {
		if req.URL.Scheme != "https" || len(via) >= 10 {
			return errors.New("invalid download redirect")
		}
		return nil
	}
	return nil
}

func (a *app) downloadStatus() map[string]any {
	d := &a.downloads
	d.mu.Lock()
	job := d.job
	d.mu.Unlock()
	root := a.defaultScanDirs()[0]
	models := slices.Clone(d.models)
	for i, m := range models {
		dir := filepath.Join(root, m.Dir)
		if info, err := os.Lstat(dir); err != nil || !info.IsDir() {
			continue
		}
		// Polling must not rehash tens of GiB. Verify on download/resume.
		models[i].Installed = true
		for _, f := range m.Files {
			if info, err := os.Lstat(filepath.Join(dir, f.Name)); err != nil || !info.Mode().IsRegular() || info.Size() != f.Size {
				models[i].Installed = false
				break
			}
		}
	}
	res := map[string]any{"root": root, "models": models, "job": nil}
	if job.ID != "" {
		res["job"] = job
	}
	return res
}

func (a *app) changeDownload(id string, stop bool) error {
	d := &a.downloads
	d.mu.Lock()
	defer d.mu.Unlock()
	if stop {
		if d.cancel == nil || d.job.ID != id {
			return fail(409, "no matching download in progress")
		}
		d.cancel()
		return nil
	}
	i := slices.IndexFunc(d.models, func(m modelBundle) bool { return m.ID == id })
	if i < 0 {
		return fail(400, "unknown model")
	}
	if d.cancel != nil {
		return fail(409, "another download is in progress")
	}
	m := d.models[i]
	ctx, cancel := context.WithCancel(context.Background())
	d.cancel = cancel
	d.job = downloadJob{ID: id, State: "downloading", Total: m.Size}
	a.actions.Go(func() {
		defer cancel()
		err := d.fetch(ctx, a.defaultScanDirs()[0], m)
		d.mu.Lock()
		defer d.mu.Unlock()
		d.cancel = nil
		switch {
		case err == nil:
			d.job.State = "complete"
		case ctx.Err() != nil:
			d.job.State = "cancelled"
		default:
			d.job.State, d.job.Error = "failed", err.Error()
		}
	})
	return nil
}

func (f modelFile) partial() string { return "." + f.Name + "." + f.SHA256[:12] + ".part" }

func (d *downloadManager) fetch(ctx context.Context, root string, m modelBundle) error {
	base, err := os.OpenRoot(root)
	if err != nil {
		return err
	}
	defer base.Close()
	if err := base.Mkdir(m.Dir, 0o755); err != nil && !errors.Is(err, fs.ErrExist) {
		return err
	}
	if info, err := base.Lstat(m.Dir); err != nil || !info.IsDir() {
		return fmt.Errorf("expected a directory, not a link: %s", m.Dir)
	}
	dir, err := base.OpenRoot(m.Dir)
	if err != nil {
		return err
	}
	defer dir.Close()
	needed := m.Size
	for _, f := range m.Files {
		for _, path := range []string{f.Name, f.partial()} {
			info, err := dir.Lstat(path)
			if errors.Is(err, fs.ErrNotExist) {
				continue
			}
			if err != nil {
				return err
			}
			if !info.Mode().IsRegular() || info.Size() > f.Size || (path == f.Name && info.Size() != f.Size) {
				return fmt.Errorf("refusing to overwrite %s, move it aside and retry", path)
			}
			needed -= info.Size()
			break
		}
	}
	var disk syscall.Statfs_t
	if syscall.Statfs(dir.Name(), &disk) == nil && uint64(needed) > disk.Bavail*uint64(disk.Bsize) {
		return fmt.Errorf("not enough free space in %s, need %.2f GiB", root, float64(needed)/(1<<30))
	}
	prefix := "https://huggingface.co/" + m.Repo + "/resolve/" + m.Revision + "/"
	for _, f := range m.Files {
		d.mu.Lock()
		d.job.File = f.Name
		d.mu.Unlock()
		if err := d.fetchFile(ctx, dir, prefix+f.Name, f); err != nil {
			return fmt.Errorf("%s: %w", f.Name, err)
		}
	}
	return nil
}

// Keep incomplete files out of the scanner. Rehash any previous bytes before
// resuming, and publish with link(2) so a concurrently created file always wins.
func (d *downloadManager) fetchFile(ctx context.Context, dir *os.Root, url string, f modelFile) error {
	const flags = syscall.O_NOFOLLOW | syscall.O_NONBLOCK
	file, err := dir.OpenFile(f.Name, os.O_RDONLY|flags, 0)
	existing := err == nil
	if errors.Is(err, fs.ErrNotExist) {
		file, err = dir.OpenFile(f.partial(), os.O_CREATE|os.O_RDWR|flags, 0o644)
	}
	if err != nil {
		return err
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		return err
	}
	stat := info.Sys().(*syscall.Stat_t)
	if !info.Mode().IsRegular() || info.Size() > f.Size || (!existing && (stat.Nlink != 1 || int(stat.Uid) != os.Geteuid())) {
		return errors.New("unsafe partial or destination file")
	}
	if !existing {
		if err := syscall.Flock(int(file.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
			return err
		}
	}
	// A model can take hours. Bound inactivity, not the entire transfer.
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	const idle = 3 * time.Minute
	timer := time.AfterFunc(idle, cancel)
	defer timer.Stop()
	hash := sha256.New()
	progress := func(n int64) error {
		timer.Reset(idle)
		d.mu.Lock()
		d.job.Bytes += n
		d.mu.Unlock()
		return ctx.Err()
	}
	copyBytes := func(dst io.Writer, src io.Reader, length int64) error {
		for length > 0 {
			n, err := io.CopyN(dst, src, min(length, 4<<20))
			if ctxErr := progress(n); ctxErr != nil {
				return ctxErr
			}
			if err != nil {
				return err
			}
			length -= n
		}
		return nil
	}
	offset := info.Size()
	if err := copyBytes(hash, file, offset); err != nil {
		return err
	}
	if !existing && offset < f.Size {
		resp, err := d.request(ctx, url, offset, f.Size)
		if err != nil {
			return err
		}
		defer resp.Body.Close()
		if offset > 0 && resp.StatusCode == 200 { // Host ignored Range.
			if _, err := file.Seek(0, io.SeekStart); err != nil {
				return err
			}
			hash.Reset()
			progress(-offset)
			offset = 0
		}
		if err := copyBytes(io.MultiWriter(file, hash), resp.Body, f.Size-offset); err != nil {
			return fmt.Errorf("download interrupted, retry to resume: %w", err)
		}
	}
	if hex.EncodeToString(hash.Sum(nil)) != f.SHA256 {
		if existing {
			return errors.New("existing file has a different SHA256, move it aside and retry")
		}
		if err := dir.Remove(f.partial()); err != nil {
			return err
		}
		return errors.New("SHA256 mismatch, retry to download again")
	}
	if existing {
		return nil
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := file.Sync(); err != nil {
		return err
	}
	if err := dir.Link(f.partial(), f.Name); err != nil {
		return err
	}
	return dir.Remove(f.partial())
}

func (d *downloadManager) request(ctx context.Context, url string, offset, size int64) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Accept-Encoding", "identity")
	if offset > 0 {
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-", offset))
	}
	resp, err := d.client.Do(req)
	if err != nil {
		// A redirect may contain credentials in its signed URL.
		return nil, errors.New("cannot reach Hugging Face, check network and TLS certificates")
	}
	expected := size
	switch resp.StatusCode {
	case http.StatusPartialContent:
		if resp.Header.Get("Content-Range") != fmt.Sprintf("bytes %d-%d/%d", offset, size-1, size) {
			resp.Body.Close()
			return nil, errors.New("unexpected byte range")
		}
		expected -= offset
	case http.StatusOK:
	default:
		resp.Body.Close()
		return nil, fmt.Errorf("Hugging Face returned HTTP %d", resp.StatusCode)
	}
	if resp.ContentLength >= 0 && resp.ContentLength != expected {
		resp.Body.Close()
		return nil, errors.New("unexpected response size")
	}
	return resp, nil
}
