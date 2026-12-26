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
	Name    string      `json:"name"`
	Size    int64       `json:"size"`
	SHA256  string      `json:"sha256"`
	checked fs.FileInfo // identity and mtime of the file hashed by the last successful job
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
	Verified  bool        `json:"verified"`
	Remaining int64       `json:"remaining_bytes"`
	Available *int64      `json:"available_bytes"`
	Blocked   string      `json:"blocked"`
	badFile   string      // existing file that failed verification
}

type downloadJob struct {
	ID         string `json:"id"`
	State      string `json:"state"`
	VerifyOnly bool   `json:"verify_only"`
	Phase      string `json:"phase"`
	File       string `json:"file"`
	Bytes      int64  `json:"bytes"`
	Total      int64  `json:"total"`
	Error      string `json:"error"`
}

type downloadManager struct {
	models []modelBundle
	client http.Client
	mu     sync.Mutex
	job    downloadJob
	cancel context.CancelFunc
}

func (a *app) initDownloads() error {
	var catalog []struct {
		modelBundle
		Alternatives []struct {
			Name, Revision string
			File           modelFile
		}
	}
	if err := json.Unmarshal(catalogJSON, &catalog); err != nil {
		return err
	}
	d := &a.downloads
	d.models = make([]modelBundle, len(catalog))
	for i, entry := range catalog {
		m := entry.modelBundle
		// Pin the pack at startup. A saved 2.3.0 profile wins over a newer seed.
		// The profile can only select an exact stock path, never supply a download target.
		if len(entry.Alternatives) > 0 {
			weights := a.catalogWeights(m.ID)
			for _, pack := range entry.Alternatives {
				if weights == filepath.Join(a.defaultScanDirs()[0], m.Dir, pack.File.Name) {
					m.Name, m.Revision = pack.Name, pack.Revision
					m.Files[len(m.Files)-1] = pack.File
					break
				}
			}
		}
		for _, f := range m.Files {
			m.Size += f.Size
		}
		d.models[i] = m
	}
	d.client.CheckRedirect = func(req *http.Request, via []*http.Request) error {
		if req.URL.Scheme != "https" || len(via) >= 10 {
			return errors.New("invalid download redirect")
		}
		return nil
	}
	return nil
}

func (a *app) catalogWeights(id string) string {
	path := filepath.Join(a.dir, id+".conf")
	info, err := os.Lstat(path)
	var data []byte
	if err == nil && info.Mode().IsRegular() {
		data, err = os.ReadFile(path)
	} else if errors.Is(err, fs.ErrNotExist) && a.seed != "" {
		data, err = a.templateData("faf-server." + id + ".conf")
	}
	if err != nil {
		return ""
	}
	return parseConf(string(data), nil)["weights"]
}

func (a *app) downloadStatus() map[string]any {
	d := &a.downloads
	d.mu.Lock()
	job := d.job
	models := slices.Clone(d.models)
	d.mu.Unlock()
	root := a.defaultScanDirs()[0]
	base, err := openModelRoot(root)
	if err == nil {
		defer base.Close()
	}
	for i := range models {
		m := &models[i]
		if err != nil {
			m.Remaining, m.Blocked = m.Size, err.Error()
		} else if err := m.inspect(base); err != nil {
			m.Blocked = err.Error()
		} else if !m.Installed {
			m.Blocked = ""
		}
	}
	res := map[string]any{"root": root, "models": models, "job": nil}
	if job.ID != "" {
		res["job"] = job
	}
	return res
}

func (a *app) changeDownload(id string, stop, verifyOnly bool) error {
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
	m.Files = slices.Clone(m.Files) // publish snapshots together only after the entire bundle passes
	ctx, cancel := context.WithCancel(context.Background())
	d.cancel = cancel
	d.job = downloadJob{ID: id, State: "downloading", VerifyOnly: verifyOnly, Phase: "checking", Total: m.Size}
	a.actions.Go(func() {
		defer cancel()
		err := d.fetch(ctx, a.defaultScanDirs()[0], m, verifyOnly)
		d.mu.Lock()
		defer d.mu.Unlock()
		d.cancel = nil
		switch {
		case err == nil:
			d.job.State = "complete"
			d.models[i].Files = m.Files
			d.models[i].Blocked, d.models[i].badFile = "", ""
		case ctx.Err() != nil:
			d.job.State = "cancelled"
		default:
			d.job.State, d.job.Error = "failed", err.Error()
			// Keep a known mismatch visible even after checking another model.
			if errors.Is(err, errExistingChecksum) {
				d.models[i].Blocked, d.models[i].badFile = err.Error(), d.job.File
			}
		}
	})
	return nil
}

// A failed check applies only to profiles that use that exact file. An
// unverified local bundle remains usable until a mismatch is established.
func (a *app) checksumIssue(files []pathCheckRequest) *pathCheckResult {
	d := &a.downloads
	d.mu.Lock()
	defer d.mu.Unlock()
	for _, model := range d.models {
		if model.badFile == "" {
			continue
		}
		path := filepath.Join(a.defaultScanDirs()[0], model.Dir, model.badFile)
		for _, file := range files {
			if filepath.Clean(file.Path) == path {
				return &pathCheckResult{Key: file.Key, Path: path, Mode: file.Mode,
					Status: "checksum_mismatch", Detail: model.Blocked}
			}
		}
	}
	return nil
}

func (f modelFile) partial() string { return "." + f.Name + "." + f.SHA256[:12] + ".part" }

var errExistingChecksum = errors.New("existing file has a different SHA-256. Move it aside and retry, or replace it and verify again")

func (f modelFile) safe(info fs.FileInfo, partial bool) bool {
	if !info.Mode().IsRegular() || info.Size() > f.Size {
		return false
	}
	if !partial {
		return info.Size() == f.Size
	}
	stat := info.Sys().(*syscall.Stat_t)
	return stat.Nlink == 1 && int(stat.Uid) == os.Geteuid()
}

func openModelRoot(root string) (*os.Root, error) {
	if info, err := os.Lstat(root); err == nil && !info.IsDir() {
		return nil, fmt.Errorf("expected a directory, not a link: %s", root)
	}
	base, err := os.OpenRoot(root)
	if err != nil {
		return nil, fmt.Errorf("Cannot open model directory: %w. Check --models-dir and permissions.", err)
	}
	return base, nil
}

// Polling only inspects metadata. A complete .part still needs verification
// and publication, even when no network bytes remain.
func (m *modelBundle) inspect(base *os.Root) error {
	m.Remaining = m.Size
	root := base.Name()
	target := root
	if info, err := base.Lstat(m.Dir); err == nil {
		if !info.IsDir() {
			return fmt.Errorf("expected a directory, not a link: %s", m.Dir)
		}
		target = filepath.Join(root, m.Dir)
	} else if !errors.Is(err, fs.ErrNotExist) {
		return err
	}
	var disk syscall.Statfs_t
	if syscall.Statfs(target, &disk) == nil {
		available := int64(disk.Bavail) * int64(disk.Bsize)
		m.Available = &available
	}
	finals, matches := 0, 0
	for _, f := range m.Files {
		path := filepath.Join(m.Dir, f.Name)
		info, err := base.Lstat(path)
		partial := errors.Is(err, fs.ErrNotExist)
		if partial {
			path = filepath.Join(m.Dir, f.partial())
			info, err = base.Lstat(path)
			if errors.Is(err, fs.ErrNotExist) {
				continue
			}
		}
		if err != nil {
			return err
		}
		if !f.safe(info, partial) {
			return fmt.Errorf("refusing to overwrite %s, move it aside and retry", path)
		}
		access := uint32(0x4) // R_OK
		if partial {
			access |= 0x2 // W_OK
		} else {
			finals++
			if f.checked != nil && os.SameFile(info, f.checked) && info.ModTime().Equal(f.checked.ModTime()) {
				matches++
			}
		}
		if err := syscall.Access(filepath.Join(root, path), access); err != nil {
			return fmt.Errorf("check Web UI permissions for %s: %w", path, err)
		}
		m.Remaining -= info.Size()
	}
	m.Installed = finals == len(m.Files)
	m.Verified = m.Installed && m.Blocked == "" && matches == finals
	if m.Installed {
		return nil
	}
	// Packaged installations grant write access to individual model folders,
	// while their parent can remain read-only.
	if err := syscall.Access(target, 0x2|0x1); err != nil {
		return fmt.Errorf("Cannot write to %s. Check the Web UI permissions and read-only mounts.", target)
	}
	if m.Available != nil && m.Remaining > *m.Available {
		return fmt.Errorf("Not enough free space. Need %.2f GiB, have %.2f GiB.", float64(m.Remaining)/(1<<30), float64(*m.Available)/(1<<30))
	}
	return nil
}

func (d *downloadManager) fetch(ctx context.Context, root string, m modelBundle, verifyOnly bool) error {
	base, err := openModelRoot(root)
	if err != nil {
		return err
	}
	defer base.Close()
	if err := m.inspect(base); err != nil {
		return err
	}
	if verifyOnly && !m.Installed {
		return errors.New("the bundle is incomplete. Download missing files before verifying")
	}
	info, err := base.Lstat(m.Dir)
	if !verifyOnly && errors.Is(err, fs.ErrNotExist) {
		if err := base.Mkdir(m.Dir, 0o755); err != nil {
			return err
		}
		info, err = base.Lstat(m.Dir)
	}
	if err != nil || !info.IsDir() {
		return fmt.Errorf("expected a directory, not a link: %s", m.Dir)
	}
	dir, err := base.OpenRoot(m.Dir)
	if err != nil {
		return err
	}
	defer dir.Close()
	prefix := "https://huggingface.co/" + m.Repo + "/resolve/" + m.Revision + "/"
	for i := range m.Files {
		f := &m.Files[i]
		d.mu.Lock()
		d.job.File, d.job.Phase = f.Name, "checking"
		d.mu.Unlock()
		if err := d.fetchFile(ctx, dir, prefix+f.Name, f, verifyOnly); err != nil {
			return fmt.Errorf("%s: %w", f.Name, err)
		}
	}
	return nil
}

// Keep incomplete files out of the scanner. Rehash any previous bytes before
// resuming, and publish with link(2) so a concurrently created file always wins.
func (d *downloadManager) fetchFile(ctx context.Context, dir *os.Root, url string, f *modelFile, verifyOnly bool) error {
	const flags = syscall.O_NOFOLLOW | syscall.O_NONBLOCK
	file, err := dir.OpenFile(f.Name, os.O_RDONLY|flags, 0)
	existing := err == nil
	if !verifyOnly && errors.Is(err, fs.ErrNotExist) {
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
	if !f.safe(info, !existing) {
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
		d.mu.Lock()
		d.job.Phase = "downloading"
		d.mu.Unlock()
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
			return errExistingChecksum
		}
		if err := dir.Remove(f.partial()); err != nil {
			return err
		}
		return errors.New("SHA256 mismatch, retry to download again")
	}
	if existing {
		f.checked = info
		return nil
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := file.Sync(); err != nil {
		return err
	}
	f.checked, err = file.Stat()
	if err != nil {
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
