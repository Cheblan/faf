// Resolves model metadata dynamically from the Hugging Face API (no hardcoded
// SHA-256 pins) while preserving safe resume locks, LFS SHA-256 verification
// when provided by Hugging Face, and .faf header compatibility checks.
// Scan roots are editable over HTTP and never grant write access.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"faf/webui/internal/models"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"syscall"
	"time"
)

var catalogJSON = models.CatalogJSON

const defaultHFBase = models.DefaultHFBase

var hfCompanions = models.Companions

type modelFile struct {
	Name    string      `json:"name"`
	Size    int64       `json:"size"`
	SHA256  string      `json:"sha256,omitempty"`
	checked fs.FileInfo // identity and mtime of the file checked by the last successful job
}

type modelBundle struct {
	ID        string      `json:"id"`
	Name      string      `json:"name"`
	Repo      string      `json:"repo"`
	Revision  string      `json:"revision,omitempty"`
	Dir       string      `json:"dir"`
	Files     []modelFile `json:"files"`
	Size      int64       `json:"size"`
	Installed bool        `json:"installed"`
	Verified  bool        `json:"verified"`
	Format    string      `json:"format,omitempty"`
	Remaining int64       `json:"remaining_bytes"`
	Available *int64      `json:"available_bytes"`
	Blocked   string      `json:"blocked"`
	Custom    bool        `json:"custom,omitempty"`
	badFile   string      // existing file that failed verification/compat check
}

type downloadJob struct {
	ID         string `json:"id"`
	State      string `json:"state"`
	VerifyOnly bool   `json:"verify_only"`
	Phase      string `json:"phase"`
	File       string `json:"file"`
	Bytes      int64  `json:"bytes"`
	Total      int64  `json:"total"`
	Format     string `json:"format,omitempty"`
	Error      string `json:"error"`
}

type downloadRequest struct {
	ID         string `json:"id"`
	Repo       string `json:"repo"`
	Weights    string `json:"weights"`
	URL        string `json:"url"`
	VerifyOnly bool   `json:"verify_only"`
}

type hfRepoInfo struct {
	SHA      string         `json:"sha"`
	Siblings []hfRepoFile   `json:"siblings"`
}

type hfRepoFile struct {
	RFilename string `json:"rfilename"`
	Size      int64  `json:"size"`
	LFS       *struct {
		SHA256 string `json:"sha256"`
	} `json:"lfs"`
}

type cachedRepo struct {
	info      hfRepoInfo
	fetchedAt time.Time
}

type downloadManager struct {
	models         []modelBundle
	client         http.Client
	hfAPIBase      string
	hfDownloadBase string
	mu             sync.Mutex
	job            downloadJob
	cancel         context.CancelFunc
	repoCache      map[string]cachedRepo
}

func (d *downloadManager) apiBase() string {
	if d.hfAPIBase != "" {
		return strings.TrimRight(d.hfAPIBase, "/")
	}
	return defaultHFBase
}

func (d *downloadManager) downloadBase() string {
	if d.hfDownloadBase != "" {
		return strings.TrimRight(d.hfDownloadBase, "/")
	}
	return defaultHFBase
}

func (a *app) initDownloads() error {
	var catalog []struct {
		ID           string   `json:"id"`
		Name         string   `json:"name"`
		Repo         string   `json:"repo"`
		Dir          string   `json:"dir"`
		Files        []string `json:"files"`
		Alternatives []struct {
			Name    string `json:"name"`
			Weights string `json:"weights"`
		} `json:"alternatives"`
	}
	if err := json.Unmarshal(catalogJSON, &catalog); err != nil {
		return err
	}
	d := &a.downloads
	d.models = make([]modelBundle, len(catalog))
	d.repoCache = make(map[string]cachedRepo)
	for i, entry := range catalog {
		m := modelBundle{
			ID:    entry.ID,
			Name:  entry.Name,
			Repo:  entry.Repo,
			Dir:   entry.Dir,
			Files: make([]modelFile, len(entry.Files)),
		}
		for j, name := range entry.Files {
			m.Files[j] = modelFile{Name: name}
		}
		// Keep a saved 2.3.0 Classic or Near-Native profile intact.
		if len(entry.Alternatives) > 0 {
			weights := a.catalogWeights(m.ID)
			for _, pack := range entry.Alternatives {
				if weights == filepath.Join(a.defaultScanDirs()[0], m.Dir, pack.Weights) {
					m.Name = pack.Name
					m.Files[len(m.Files)-1] = modelFile{Name: pack.Weights}
					break
				}
			}
		}
		d.models[i] = m
	}
	d.client.CheckRedirect = func(req *http.Request, via []*http.Request) error {
		if len(via) >= 10 {
			return errors.New("too many download redirects")
		}
		if d.hfDownloadBase == "" && req.URL.Scheme != "https" {
			return errors.New("invalid download redirect")
		}
		return nil
	}
	return nil
}

func validHFRepo(repo string) bool { return models.ValidHFRepo(repo) }

func validModelFilename(name string) bool { return models.ValidFilename(name) }

func parseHFURL(raw string) (repo, ref, file string, err error) { return models.ParseHFURL(raw) }

func (d *downloadManager) resolveRepo(ctx context.Context, repo string) (hfRepoInfo, error) {
	if !validHFRepo(repo) {
		return hfRepoInfo{}, fmt.Errorf("invalid Hugging Face repo %q", repo)
	}
	d.mu.Lock()
	if d.repoCache == nil {
		d.repoCache = make(map[string]cachedRepo)
	}
	if cached, ok := d.repoCache[repo]; ok && time.Since(cached.fetchedAt) < 60*time.Second {
		d.mu.Unlock()
		return cached.info, nil
	}
	d.mu.Unlock()

	apiURL := d.apiBase() + "/api/models/" + repo + "?blobs=true"
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, apiURL, nil)
	if err != nil {
		return hfRepoInfo{}, err
	}
	req.Header.Set("Accept", "application/json")
	client := d.client
	client.Timeout = 20 * time.Second
	resp, err := client.Do(req)
	if err != nil {
		return hfRepoInfo{}, errors.New("cannot reach Hugging Face API, check network and TLS certificates")
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return hfRepoInfo{}, fmt.Errorf("Hugging Face API returned HTTP %d for %s", resp.StatusCode, repo)
	}
	var info hfRepoInfo
	if err := json.NewDecoder(io.LimitReader(resp.Body, 4<<20)).Decode(&info); err != nil {
		return hfRepoInfo{}, errors.New("invalid response from Hugging Face API")
	}
	if info.SHA == "" {
		info.SHA = "main"
	}
	d.mu.Lock()
	d.repoCache[repo] = cachedRepo{info: info, fetchedAt: time.Now()}
	d.mu.Unlock()
	return info, nil
}

func applyRepoFiles(m *modelBundle, info hfRepoInfo, wantedNames []string) error {
	byName := make(map[string]hfRepoFile, len(info.Siblings))
	for _, s := range info.Siblings {
		byName[s.RFilename] = s
	}
	m.Revision = info.SHA
	m.Size = 0
	files := make([]modelFile, 0, len(wantedNames))
	for _, name := range wantedNames {
		s, ok := byName[name]
		if !ok {
			return fmt.Errorf("%s not found in %s", name, m.Repo)
		}
		mf := modelFile{Name: name, Size: s.Size}
		if s.LFS != nil {
			mf.SHA256 = s.LFS.SHA256
		}
		m.Size += mf.Size
		files = append(files, mf)
	}
	m.Files = files
	return nil
}

func (a *app) inspectHFSource(ctx context.Context, repo, rawURL, wantedWeights string) (map[string]any, error) {
	if rawURL != "" {
		r, _, f, err := parseHFURL(rawURL)
		if err != nil {
			return nil, fail(http.StatusBadRequest, "%s", err.Error())
		}
		repo = r
		if f != "" {
			wantedWeights = f
		}
	}
	if !validHFRepo(repo) {
		return nil, fail(http.StatusBadRequest, "expected owner/repo or a Hugging Face URL")
	}
	info, err := a.downloads.resolveRepo(ctx, repo)
	if err != nil {
		return nil, fail(http.StatusBadGateway, "%s", err.Error())
	}
	var weights []map[string]any
	var companions []map[string]any
	for _, s := range info.Siblings {
		if !validModelFilename(s.RFilename) {
			continue
		}
		entry := map[string]any{"name": s.RFilename, "size": s.Size}
		if s.LFS != nil && s.LFS.SHA256 != "" {
			entry["sha256"] = s.LFS.SHA256
		}
		switch {
		case strings.HasSuffix(s.RFilename, ".faf") && s.RFilename != "vision.faf":
			weights = append(weights, entry)
		case slices.Contains(hfCompanions, s.RFilename):
			companions = append(companions, entry)
		}
	}
	if len(weights) == 0 {
		return nil, fail(http.StatusNotFound, "no .faf weights files found in %s", repo)
	}
	slices.SortFunc(weights, func(a, b map[string]any) int {
		an, bn := a["name"].(string), b["name"].(string)
		as, bs := strings.Contains(strings.ToLower(an), "speedy"), strings.Contains(strings.ToLower(bn), "speedy")
		if as != bs {
			if as {
				return -1
			}
			return 1
		}
		return strings.Compare(an, bn)
	})
	selected := wantedWeights
	if selected == "" {
		selected = weights[0]["name"].(string)
	}
	return map[string]any{
		"repo":       repo,
		"revision":   info.SHA,
		"dir":        repoDirName(repo),
		"weights":    weights,
		"selected":   selected,
		"companions": companions,
	}, nil
}

func repoDirName(repo string) string { return models.RepoDirName(repo) }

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
		m.Files = slices.Clone(m.Files)
		// Best-effort cached HF metadata refresh (never blocks status polling on offline hosts).
		d.mu.Lock()
		cached, ok := d.repoCache[m.Repo]
		d.mu.Unlock()
		if ok && m.Size == 0 {
			names := make([]string, len(m.Files))
			for j, f := range m.Files {
				names[j] = f.Name
			}
			_ = applyRepoFiles(m, cached.info, names)
		}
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

func (a *app) changeDownload(req downloadRequest, stop bool) error {
	d := &a.downloads
	d.mu.Lock()
	if stop {
		if d.cancel == nil || (req.ID != "" && d.job.ID != req.ID) {
			d.mu.Unlock()
			return fail(409, "no matching download in progress")
		}
		d.cancel()
		d.mu.Unlock()
		return nil
	}
	if d.cancel != nil {
		d.mu.Unlock()
		return fail(409, "another download is in progress")
	}

	var m modelBundle
	catalogIdx := -1
	if req.URL != "" || req.Repo != "" {
		repo, weights := req.Repo, req.Weights
		if req.URL != "" {
			r, _, f, err := parseHFURL(req.URL)
			if err != nil {
				d.mu.Unlock()
				return fail(400, "%s", err.Error())
			}
			repo = r
			if f != "" {
				weights = f
			}
		}
		if !validHFRepo(repo) {
			d.mu.Unlock()
			return fail(400, "invalid Hugging Face repository")
		}
		if weights != "" && (!validModelFilename(weights) || !strings.HasSuffix(weights, ".faf") || weights == "vision.faf") {
			d.mu.Unlock()
			return fail(400, "invalid weights filename")
		}
		dirName := repoDirName(repo)
		if dirName == "" {
			d.mu.Unlock()
			return fail(400, "invalid repository directory name")
		}
		m = modelBundle{
			ID:     "hf:" + repo + ":" + weights,
			Name:   repo,
			Repo:   repo,
			Dir:    dirName,
			Custom: true,
		}
		if weights != "" {
			m.Name = repo + " · " + weights
			m.Files = []modelFile{{Name: weights}}
		}
		// Keep custom entry visible in download status while active / after finishing.
		catalogIdx = slices.IndexFunc(d.models, func(e modelBundle) bool { return e.ID == m.ID })
		if catalogIdx < 0 {
			d.models = append(d.models, m)
			catalogIdx = len(d.models) - 1
		}
	} else {
		catalogIdx = slices.IndexFunc(d.models, func(e modelBundle) bool { return e.ID == req.ID })
		if catalogIdx < 0 {
			d.mu.Unlock()
			return fail(400, "unknown model")
		}
		m = d.models[catalogIdx]
		m.Files = slices.Clone(m.Files)
	}

	ctx, cancel := context.WithCancel(context.Background())
	d.cancel = cancel
	d.job = downloadJob{ID: m.ID, State: "downloading", VerifyOnly: req.VerifyOnly, Phase: "resolving", Total: m.Size}
	d.mu.Unlock()

	a.actions.Go(func() {
		defer cancel()
		err := d.runJob(ctx, a.defaultScanDirs()[0], &m, req.VerifyOnly)
		d.mu.Lock()
		defer d.mu.Unlock()
		d.cancel = nil
		d.models[catalogIdx].Files = m.Files
		d.models[catalogIdx].Revision = m.Revision
		d.models[catalogIdx].Size = m.Size
		if m.Format != "" {
			d.models[catalogIdx].Format = m.Format
			d.job.Format = m.Format
		}
		switch {
		case err == nil:
			d.job.State = "complete"
			d.models[catalogIdx].Blocked, d.models[catalogIdx].badFile = "", ""
		case ctx.Err() != nil:
			d.job.State = "cancelled"
		default:
			d.job.State, d.job.Error = "failed", err.Error()
			if errors.Is(err, errExistingChecksum) || errors.Is(err, errIncompatibleFaf) {
				d.models[catalogIdx].Blocked, d.models[catalogIdx].badFile = err.Error(), d.job.File
			}
		}
	})
	return nil
}

func (d *downloadManager) runJob(ctx context.Context, root string, m *modelBundle, verifyOnly bool) error {
	if !verifyOnly {
		info, err := d.resolveRepo(ctx, m.Repo)
		if err != nil {
			return err
		}
		var wanted []string
		if m.Custom {
			wanted = pickCustomBundleFiles(info, firstWeightsName(m.Files))
			if len(wanted) == 0 {
				return fmt.Errorf("no .faf weights files found in %s", m.Repo)
			}
		} else {
			wanted = make([]string, len(m.Files))
			for i, f := range m.Files {
				wanted[i] = f.Name
			}
		}
		if err := applyRepoFiles(m, info, wanted); err != nil {
			return err
		}
		d.mu.Lock()
		d.job.Total = m.Size
		d.mu.Unlock()
	}
	return d.fetch(ctx, root, m, verifyOnly)
}

func firstWeightsName(files []modelFile) string {
	for _, f := range files {
		if strings.HasSuffix(f.Name, ".faf") && f.Name != "vision.faf" {
			return f.Name
		}
	}
	return ""
}

func pickCustomBundleFiles(info hfRepoInfo, wantedWeights string) []string {
	byName := make(map[string]bool, len(info.Siblings))
	var firstWeights string
	for _, s := range info.Siblings {
		if !validModelFilename(s.RFilename) {
			continue
		}
		byName[s.RFilename] = true
		if strings.HasSuffix(s.RFilename, ".faf") && s.RFilename != "vision.faf" {
			if firstWeights == "" || (strings.Contains(strings.ToLower(s.RFilename), "speedy") && !strings.Contains(strings.ToLower(firstWeights), "speedy")) {
				firstWeights = s.RFilename
			}
		}
	}
	weights := wantedWeights
	if weights == "" {
		weights = firstWeights
	}
	if weights == "" || !byName[weights] {
		return nil
	}
	var out []string
	for _, c := range hfCompanions {
		if byName[c] {
			out = append(out, c)
		}
	}
	out = append(out, weights)
	return out
}

func (a *app) checksumIssue(files []pathCheckRequest) *pathCheckResult {
	d := &a.downloads
	d.mu.Lock()
	defer d.mu.Unlock()
	for _, model := range d.models {
		if model.badFile == "" {
			continue
		}
		p := filepath.Join(a.defaultScanDirs()[0], model.Dir, model.badFile)
		for _, file := range files {
			if filepath.Clean(file.Path) == p {
				return &pathCheckResult{Key: file.Key, Path: p, Mode: file.Mode,
					Status: "checksum_mismatch", Detail: model.Blocked}
			}
		}
	}
	return nil
}

func (f modelFile) partialTag(revision string) string {
	return models.File{Name: f.Name, Size: f.Size, SHA256: f.SHA256}.PartialTag(revision)
}

func (f modelFile) partial(revision string) string {
	return models.File{Name: f.Name, Size: f.Size, SHA256: f.SHA256}.PartialName(revision)
}

var (
	errExistingChecksum = errors.New("existing file does not match Hugging Face size/SHA-256. Move it aside and retry, or replace it and verify again")
	errIncompatibleFaf  = errors.New("incompatible .faf weights file")
)

func (f modelFile) safe(info fs.FileInfo, partial bool) bool {
	return models.SafeInfo(info, f.Size, partial)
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
		p := filepath.Join(m.Dir, f.Name)
		info, err := base.Lstat(p)
		partial := errors.Is(err, fs.ErrNotExist)
		if partial {
			p = filepath.Join(m.Dir, f.partial(m.Revision))
			info, err = base.Lstat(p)
			if errors.Is(err, fs.ErrNotExist) {
				continue
			}
		}
		if err != nil {
			return err
		}
		if !f.safe(info, partial) {
			return fmt.Errorf("refusing to overwrite %s, move it aside and retry", p)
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
		if err := syscall.Access(filepath.Join(root, p), access); err != nil {
			return fmt.Errorf("check Web UI permissions for %s: %w", p, err)
		}
		if m.Size > 0 {
			m.Remaining -= info.Size()
		}
	}
	if m.Remaining < 0 {
		m.Remaining = 0
	}
	m.Installed = len(m.Files) > 0 && finals == len(m.Files)
	m.Verified = m.Installed && m.Blocked == "" && matches == finals
	if m.Installed {
		return nil
	}
	if err := syscall.Access(target, 0x2|0x1); err != nil {
		if errors.Is(err, syscall.EROFS) {
			return fmt.Errorf("Cannot write to %s (read-only filesystem or mount). On systemd, run: sudo faf-allow %s (in containers, mount without :ro).", target, root)
		}
		return fmt.Errorf("Cannot write to %s (%v). Run: sudo faf-allow %s", target, err, root)
	}
	if m.Size > 0 && m.Available != nil && m.Remaining > *m.Available {
		return fmt.Errorf("Not enough free space. Need %.2f GiB, have %.2f GiB.", float64(m.Remaining)/(1<<30), float64(*m.Available)/(1<<30))
	}
	return nil
}

func (d *downloadManager) fetch(ctx context.Context, root string, m *modelBundle, verifyOnly bool) error {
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
	prefix := d.downloadBase() + "/" + m.Repo + "/resolve/" + m.Revision + "/"
	for i := range m.Files {
		f := &m.Files[i]
		d.mu.Lock()
		d.job.File, d.job.Phase = f.Name, "checking"
		d.mu.Unlock()
		formatSummary, err := d.fetchFile(ctx, dir, prefix+f.Name, m.Revision, f, verifyOnly)
		if err != nil {
			return fmt.Errorf("%s: %w", f.Name, err)
		}
		if formatSummary != "" {
			m.Format = formatSummary
		}
	}
	return nil
}

func (d *downloadManager) fetchFile(ctx context.Context, dir *os.Root, downloadURL, revision string, f *modelFile, verifyOnly bool) (string, error) {
	mf := models.File{Name: f.Name, Size: f.Size, SHA256: f.SHA256}
	res, err := models.FetchFile(ctx, dir, downloadURL, revision, &mf, models.FetchConfig{
		Client:     &d.client,
		VerifyOnly: verifyOnly,
		Retry:      true,
		Streams:    models.ResolveStreams(0),
		OnPhase: func(phase string) {
			d.mu.Lock()
			d.job.Phase = phase
			d.mu.Unlock()
		},
		OnBytes: func(n int64) {
			d.mu.Lock()
			d.job.Bytes += n
			d.mu.Unlock()
		},
	})
	if err != nil {
		if errors.Is(err, models.ErrExistingChecksum) {
			return "", errExistingChecksum
		}
		if errors.Is(err, models.ErrIncompatibleFaf) {
			return "", fmt.Errorf("%w: %v", errIncompatibleFaf, err)
		}
		return "", err
	}
	f.checked = res.Info
	return res.Format, nil
}
