// Thin HTTP/app adapter over faf/webui/internal/loras.
//
// Design constraints:
//   - Zero automatic outbound requests on page load.
//   - Lock order: a.actionMu -> a.profileMu -> a.loras.mu.
//   - Write/delete ONLY inside <default modelsDir>/loras/ (editable scan_dirs remain read-only).
package main

import (
	"context"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"faf/webui/internal/loras"
	"faf/webui/internal/profiles"
)

const (
	loraSubdir        = loras.Subdir
	loraMetaFile      = loras.MetaFile
	loraMaxDirNameLen = loras.MaxDirNameLen
)

type hfRateLimit = loras.RateLimit
type loraSearchResponse = loras.SearchResponse
type loraInspectResult = loras.InspectResult
type localLoraEntry = loras.LocalEntry
type loraMeta = loras.Meta
type loraDownloadRequest = loras.DownloadRequest
type inflightCall struct{}

type loraDownloadJob struct {
	ID        string `json:"id,omitempty"`
	Repo      string `json:"repo,omitempty"`
	Revision  string `json:"revision,omitempty"`
	Subfolder string `json:"subfolder,omitempty"`
	Dir       string `json:"dir,omitempty"`
	Path      string `json:"path,omitempty"`
	State     string `json:"state,omitempty"` // "downloading", "complete", "failed", "cancelled"
	Phase     string `json:"phase,omitempty"` // "config", "weights", "finalizing"
	File      string `json:"file,omitempty"`
	Bytes      int64  `json:"bytes"`
	Total      int64  `json:"total"`
	FinishedAt int64  `json:"finished_at,omitempty"`
	Error      string `json:"error,omitempty"`
}

type loraManager struct {
	client   *loras.Client
	hfBase   string
	inflight map[string]*inflightCall
	mu       sync.Mutex
	job      loraDownloadJob
	cancel   context.CancelFunc
}

func mapLoraErr(err error) error {
	if err == nil {
		return nil
	}
	var se *loras.StatusError
	if errors.As(err, &se) {
		return fail(se.Status, "%s", se.Msg)
	}
	return err
}

func (a *app) initLoras() {
	a.loras.mu.Lock()
	a.loras.client = loras.NewClient()
	a.loras.client.HFBase = a.loras.hfBase
	a.loras.mu.Unlock()
	a.sweepOrphanLoraDirs()
}

func (lm *loraManager) getClient() *loras.Client {
	lm.mu.Lock()
	defer lm.mu.Unlock()
	if lm.client == nil {
		lm.client = loras.NewClient()
	}
	lm.client.SetHFBase(lm.hfBase)
	return lm.client
}

func (lm *loraManager) managedRoot(a *app) string {
	return filepath.Join(filepath.Clean(a.defaultScanDirs()[0]), loraSubdir)
}

func (lm *loraManager) recordRateLimit(resp *http.Response) hfRateLimit {
	return lm.getClient().RecordRateLimit(resp)
}

func (lm *loraManager) snapshotRateLimit() hfRateLimit {
	return lm.getClient().SnapshotRateLimit()
}

func (lm *loraManager) hardCooldownLeft() int {
	return lm.getClient().HardCooldownLeft()
}

func (lm *loraManager) newHFRequest(ctx context.Context, rawURL string, timeout time.Duration) (*http.Request, context.CancelFunc, error) {
	return lm.getClient().NewHFRequest(ctx, rawURL, timeout)
}

func (lm *loraManager) doOnce(key string, fn func() (any, error)) (any, error) {
	return lm.getClient().DoOnce(context.Background(), key, fn)
}

func cleanLoraRef(ref string) (string, error)            { return loras.CleanRef(ref) }
func shortHex8(s string) string                          { return loras.ShortHex8(s) }
func disambiguateLoraDir(b, r, s string) string          { return loras.DisambiguateDir(b, r, s) }
func loraDirName(repo, subfolder string) string          { return loras.DirName(repo, subfolder) }
func resolveLoraDir(m, r, s string) (string, string)     { return loras.ResolveDir(m, r, s) }
func normalizeLoraPath(p string) string                  { return loras.NormalizePath(p) }
func resolveHFRepoInput(raw string) (string, string, string, error) {
	return loras.ResolveHFInput(raw)
}
func parseBaseModulePath(base string) bool { return loras.ParseBaseModulePath(base) }
func parseAndCheckAdapterConfig(data []byte) (loraInspectResult, error) {
	return loras.ParseAndCheckAdapterConfig(data)
}

func (a *app) sweepOrphanLoraDirs() {
	a.actionMu.Lock()
	defer a.actionMu.Unlock()
	a.profileMu.Lock()
	defer a.profileMu.Unlock()
	a.loras.mu.Lock()
	defer a.loras.mu.Unlock()
	if a.loras.cancel != nil || a.loras.job.State == "downloading" {
		return
	}
	loras.SweepOrphanDirs(a.loras.managedRoot(a))
}

func (a *app) searchHFLoras(ctx context.Context, base, query, sortBy string, includeDeriv bool, limit int) (loraSearchResponse, error) {
	res, err := a.loras.getClient().Search(ctx, loras.SearchOpts{
		Base:         base,
		Query:        query,
		Sort:         sortBy,
		IncludeDeriv: includeDeriv,
		Limit:        limit,
	}, a.loras.managedRoot(a), nil)
	return res, mapLoraErr(err)
}

func (a *app) fetchLoraConfigBytes(ctx context.Context, repo, rev, subfolder string) ([]byte, hfRateLimit, error) {
	data, rl, err := a.loras.getClient().FetchConfigBytes(ctx, repo, rev, subfolder)
	return data, rl, mapLoraErr(err)
}

func (a *app) inspectHFLora(ctx context.Context, rawRepo, rawRev, rawSub string) (loraInspectResult, error) {
	res, err := a.loras.getClient().Inspect(ctx, rawRepo, rawRev, rawSub, a.loras.managedRoot(a), nil)
	return res, mapLoraErr(err)
}

func (a *app) loraInUseLocked(target string) string {
	resolveClean := func(p string) string {
		c := normalizeLoraPath(p)
		if rp, err := filepath.EvalSymlinks(c); err == nil {
			return filepath.Clean(rp)
		}
		return c
	}
	cleanTarget := normalizeLoraPath(target)
	realTarget := resolveClean(target)
	matches := func(p string) bool {
		c := normalizeLoraPath(p)
		rc := resolveClean(p)
		return c == cleanTarget || c == realTarget || rc == cleanTarget || rc == realTarget
	}
	for _, other := range a.names() {
		if !a.uses(other) {
			continue
		}
		data, err := a.read(other)
		if err != nil {
			continue
		}
		eff, _ := a.values(data)
		if p := strings.TrimSpace(eff["lora"]); p != "" && p != "off" && matches(p) {
			return other
		}
	}
	// Also inspect .active.conf so editing a running profile without restarting
	// cannot allow deleting or overwriting the LoRA mapped by the live process.
	if a.engineRunningLocked() {
		if data, err := os.ReadFile(filepath.Join(a.dir, profiles.ActiveFile)); err == nil {
			eff, _ := a.values(data)
			if p := strings.TrimSpace(eff["lora"]); p != "" && p != "off" && matches(p) {
				if active := profiles.Active(a.dir); active != "" {
					return active
				}
				return profiles.ActiveFile
			}
		}
	}
	return ""
}

func (a *app) engineRunningLocked() bool {
	if a.rt == nil {
		return false
	}
	if c, err := a.rt.inspect(); err == nil && c != nil && c.running() {
		return true
	}
	return false
}

func (a *app) startLoraDownload(req loraDownloadRequest) error {
	repo, urlRev, urlSub, err := loras.ResolveHFInput(req.Repo)
	if err != nil {
		return fail(http.StatusBadRequest, "%s", err.Error())
	}
	rev := urlRev
	if strings.TrimSpace(req.Revision) != "" {
		if rev, err = loras.CleanRef(req.Revision); err != nil {
			return fail(http.StatusBadRequest, "%s", err.Error())
		}
	}
	sub := urlSub
	if strings.TrimSpace(req.Subfolder) != "" {
		if sub, err = loras.CleanSubfolder(req.Subfolder); err != nil {
			return fail(http.StatusBadRequest, "%s", err.Error())
		}
	}
	managed := a.loras.managedRoot(a)

	a.actionMu.Lock()
	defer a.actionMu.Unlock()
	a.profileMu.Lock()
	defer a.profileMu.Unlock()
	var dirName, destDir string
	if reqDir := strings.TrimSpace(req.Dir); reqDir != "" {
		if reqDir == "." || reqDir == ".." || strings.HasPrefix(reqDir, ".") || strings.ContainsAny(reqDir, `/\`) {
			return fail(http.StatusBadRequest, "invalid LoRA directory name %q", reqDir)
		}
		dirName = reqDir
		destDir = filepath.Join(managed, reqDir)
		if info, serr := os.Lstat(destDir); serr != nil {
			if errors.Is(serr, os.ErrNotExist) {
				return fail(http.StatusNotFound, "LoRA directory %q not found", reqDir)
			}
			return fail(http.StatusBadRequest, "cannot inspect LoRA directory %q: %v", reqDir, serr)
		} else if !info.IsDir() {
			return fail(http.StatusBadRequest, "%s is not a directory", reqDir)
		}
		// Validate upfront without following symlinks so we never overwrite a manual LoRA or download 2 GiB for a mismatch.
		meta, merr := loras.ReadMetaNoFollow(destDir)
		if merr != nil {
			return fail(http.StatusConflict, "%s has no valid %s metadata; refusing to overwrite manual LoRA directory", reqDir, loraMetaFile)
		}
		if strings.TrimSpace(meta.Repo) == "" {
			return fail(http.StatusConflict, "%s has invalid %s metadata; refusing to overwrite", reqDir, loraMetaFile)
		}
		if !strings.EqualFold(meta.Repo, repo) || meta.Subfolder != sub {
			return fail(http.StatusConflict, "%s tracks %s (subfolder %q), not %s (subfolder %q)", reqDir, meta.Repo, meta.Subfolder, repo, sub)
		}
	} else {
		dirName, destDir = loras.ResolveDir(managed, repo, sub)
	}
	if other := a.loraInUseLocked(destDir); other != "" {
		return fail(http.StatusConflict, "%s is currently using this LoRA; stop the engine first", other)
	}

	a.loras.mu.Lock()
	if a.loras.job.State == "downloading" {
		activeRepo := a.loras.job.Repo
		a.loras.mu.Unlock()
		return fail(http.StatusConflict, "another LoRA download is already running (%s)", activeRepo)
	}
	ctx, cancel := context.WithCancel(context.Background())
	a.loras.cancel = cancel
	a.loras.job = loraDownloadJob{
		ID:        dirName,
		Repo:      repo,
		Revision:  rev,
		Subfolder: sub,
		Dir:       dirName,
		Path:      destDir,
		State:     "downloading",
		Phase:     "config",
		File:      "adapter_config.json",
	}
	a.loras.mu.Unlock()

	a.actions.Go(func() {
		defer cancel()
		err := a.runLoraDownload(ctx, managed, destDir, repo, rev, sub)
		a.loras.mu.Lock()
		a.loras.cancel = nil
		if err != nil {
			if errors.Is(err, context.Canceled) {
				a.loras.job.State = "cancelled"
				a.loras.job.Error = ""
			} else {
				a.loras.job.State = "failed"
				a.loras.job.Error = err.Error()
			}
		} else {
			a.loras.job.State = "complete"
			a.loras.job.Phase = ""
			a.loras.job.File = ""
			a.loras.job.FinishedAt = time.Now().UnixMilli()
			a.loras.job.Error = ""
		}
		a.loras.mu.Unlock()
	})
	return nil
}

func (a *app) cancelLoraDownload() {
	a.loras.mu.Lock()
	cancel := a.loras.cancel
	a.loras.mu.Unlock()
	if cancel != nil {
		cancel()
	}
}

func (a *app) runLoraDownload(ctx context.Context, managedRoot, destDir, repo, rev, sub string) error {
	_, err := a.loras.getClient().Download(ctx, managedRoot, loras.DownloadRequest{
		Repo:      repo,
		Revision:  rev,
		Subfolder: sub,
		DownloadOpts: loras.DownloadOpts{
			DestDir: destDir,
			WithLock: func(fn func() error) error {
				a.actionMu.Lock()
				defer a.actionMu.Unlock()
				a.profileMu.Lock()
				defer a.profileMu.Unlock()
				if other := a.loraInUseLocked(destDir); other != "" {
					return fail(http.StatusConflict, "%s is currently using this LoRA; stop the engine first", other)
				}
				return fn()
			},
		},
	}, func(p loras.DownloadProgress) {
		a.loras.mu.Lock()
		a.loras.job.Phase = p.Phase
		if p.File != "" {
			a.loras.job.File = p.File
		}
		if p.Phase == "weights" {
			a.loras.job.Bytes = p.Bytes
			a.loras.job.Total = p.Total
		}
		a.loras.mu.Unlock()
	})
	return mapLoraErr(err)
}

func (a *app) listLocalLoras(arch, profileName, weightsPath, modelID string) map[string]any {
	managedRoot := a.loras.managedRoot(a)

	// Map LoRA path -> profiles referencing it.
	usedBy := make(map[string][]string)
	for _, name := range a.names() {
		data, err := a.read(name)
		if err != nil {
			continue
		}
		eff, _ := a.values(data)
		p := strings.TrimSpace(eff["lora"])
		if p != "" && p != "off" {
			clean := normalizeLoraPath(p)
			usedBy[clean] = append(usedBy[clean], name)
		}
	}

	var scanDirs []string
	if p := a.paths(); p != nil {
		if raw, ok := p["lora"].([]string); ok {
			scanDirs = raw
		}
	}
	entries := loras.ListLocal(scanDirs, managedRoot, func(dir string) []string {
		return usedBy[dir]
	})

	a.loras.mu.Lock()
	job := a.loras.job
	a.loras.mu.Unlock()

	resolvedArch := loras.InferArch(arch, profileName, weightsPath, modelID)
	defs, _ := loras.DefaultsForArch(resolvedArch)
	return map[string]any{
		"items":         entries,
		"managed_root":  managedRoot,
		"resolved_arch": resolvedArch,
		"defaults":      defs,
		"arch_map":      loras.AllArchDefaults(),
		"rate_limit":    a.loras.snapshotRateLimit(),
		"job":           job,
		"hf_token_set":  strings.TrimSpace(os.Getenv("HF_TOKEN")) != "",
	}
}

func (a *app) checkLoraUpdates(ctx context.Context) loras.UpdateCheckResponse {
	if ctx.Err() != nil {
		return loras.UpdateCheckResponse{Items: []loras.UpdateItem{}, RateLimit: a.loras.snapshotRateLimit()}
	}
	val, err := a.loras.getClient().DoOnce(ctx, "check-updates", func() (any, error) {
		flightCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 2*time.Minute)
		defer cancel()
		managedRoot := a.loras.managedRoot(a)
		var scanDirs []string
		if p := a.paths(); p != nil {
			if raw, ok := p["lora"].([]string); ok {
				scanDirs = raw
			}
		}
		entries := loras.ListLocal(scanDirs, managedRoot, nil)
		return a.loras.getClient().CheckUpdates(flightCtx, entries), nil
	})
	if err != nil {
		return loras.UpdateCheckResponse{Items: []loras.UpdateItem{}, RateLimit: a.loras.snapshotRateLimit()}
	}
	return val.(loras.UpdateCheckResponse)
}

func (a *app) deleteLocalLora(dirName string) error {
	if dirName == "" || dirName == "." || dirName == ".." || strings.HasPrefix(dirName, ".") || strings.ContainsAny(dirName, `/\`) {
		return fail(http.StatusBadRequest, "invalid LoRA directory name %q", dirName)
	}
	a.actionMu.Lock()
	defer a.actionMu.Unlock()
	a.profileMu.Lock()
	defer a.profileMu.Unlock()
	a.loras.mu.Lock()
	busy := a.loras.job.State == "downloading" && a.loras.job.Dir == dirName
	a.loras.mu.Unlock()
	if busy {
		return fail(http.StatusConflict, "download in progress for %s; cancel it first", dirName)
	}
	managed := filepath.Clean(a.loras.managedRoot(a))
	err := loras.DeleteLocal(managed, dirName, func(target string) []string {
		if other := a.loraInUseLocked(target); other != "" {
			return []string{other}
		}
		return nil
	})
	if err != nil {
		return mapLoraErr(err)
	}
	a.loras.mu.Lock()
	if a.loras.job.State != "downloading" && a.loras.job.Dir == dirName {
		a.loras.job = loraDownloadJob{}
	}
	a.loras.mu.Unlock()
	return nil
}
