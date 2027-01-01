// Package loras provides the shared Hugging Face PEFT LoRA discovery,
// compatibility inspection, atomic download, and local listing engine used by
// faf CLI, faf-tui, and faf-webui.
package loras

import (
	"bytes"
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
	"unicode/utf8"

	"faf/webui/internal/models"
)

const (
	Subdir          = "loras"
	ConfigMaxBytes  = 4 << 20   // 4 MiB, matches serve/lm_head_lora.cpp
	WeightsMaxBytes = 2 << 30   // 2 GiB safety cap per adapter_model.safetensors
	HeaderMaxBytes  = 100 * 1000 * 1000 // 100 MB safetensors JSON header cap, matches formats/safetensors.cpp
	SearchCacheTTL  = 10 * time.Minute
	InspectCacheTTL = 15 * time.Minute
	MaxRank         = 256
	RateLowMark     = 20
	MetaFile        = ".faf-lora.json"
	MaxDirNameLen   = 220

	maxCooldownSecs  = 24 * 3600
	defaultJSONDepth = 64
)

var (
	refRE     = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}$`)
	subPathRE = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._/-]{0,191}$`)
	rateRemRE = regexp.MustCompile(`(?i)\br=(\d+)`)
	rateSecRE = regexp.MustCompile(`(?i)\bt=(\d+)`)
	ratePolRE = regexp.MustCompile(`(?i)\bq=(\d+)`)
)

// ArchDefaults holds the default Hugging Face base model and search query for an architecture.
type ArchDefaults struct {
	Base  string `json:"base"`
	Query string `json:"query"`
}

var defaultArchMap = map[string]ArchDefaults{
	"qwen4moe": {
		Base:  "Qwen/Qwen4-35B-A3B",
		Query: "Qwen4-35B-A3B",
	},
	"qwen4exp": {
		Base:  "Qwen/Qwen3.8-Flash-Next",
		Query: "Qwen3.8-Flash-Next",
	},
	"mistral5": {
		Base:  "mistralai/NemoChonk-Nano-95B-A7B-Preview",
		Query: "NemoChonk-Nano",
	},
}

// DefaultsForArch returns the default HF base repo and search query for arch.
func DefaultsForArch(arch string) (ArchDefaults, bool) {
	d, ok := defaultArchMap[strings.ToLower(strings.TrimSpace(arch))]
	return d, ok
}

// AllArchDefaults returns a copy of the built-in architecture defaults map.
func AllArchDefaults() map[string]ArchDefaults {
	out := make(map[string]ArchDefaults, len(defaultArchMap))
	for k, v := range defaultArchMap {
		out[k] = v
	}
	return out
}

// InferArch determines the canonical architecture identifier from explicit arch or metadata hints.
func InferArch(arch, profileName, weightsPath, modelID string) string {
	a := strings.ToLower(strings.TrimSpace(arch))
	if _, ok := defaultArchMap[a]; ok {
		return a
	}
	hint := strings.ToLower(profileName + " " + weightsPath + " " + modelID)
	switch {
	case strings.Contains(hint, "mistral5") || strings.Contains(hint, "nemochonk"):
		return "mistral5"
	case strings.Contains(hint, "qwen3.8") || strings.Contains(hint, "qwen38") || strings.Contains(hint, "flash-next") || strings.Contains(hint, "qwen4exp"):
		return "qwen4exp"
	case strings.Contains(hint, "qwen4") || strings.Contains(hint, "qwen4moe") || strings.Contains(hint, "35b-a3b"):
		return "qwen4moe"
	default:
		return a
	}
}

// StatusError carries an HTTP-style status code alongside a user-facing error message.
type StatusError struct {
	Status int
	Msg    string
}

func (e *StatusError) Error() string { return e.Msg }

func statusErr(code int, format string, args ...any) error {
	return &StatusError{Status: code, Msg: fmt.Sprintf(format, args...)}
}

// RateLimit snapshots Hugging Face RateLimit / Retry-After state.
type RateLimit struct {
	Remaining    *int  `json:"remaining,omitempty"`
	Quota        *int  `json:"quota,omitempty"`
	ResetSeconds *int  `json:"reset_seconds,omitempty"`
	Limited      bool  `json:"limited,omitempty"`
	UpdatedAt    int64 `json:"updated_at,omitempty"`
}

// SearchItem describes a single Hugging Face PEFT LoRA search hit.
type SearchItem struct {
	ID           string   `json:"id"`
	Downloads    int64    `json:"downloads"`
	Likes        int64    `json:"likes"`
	LastModified string   `json:"last_modified,omitempty"`
	BaseModel    string   `json:"base_model,omitempty"`
	Subfolder    string   `json:"subfolder,omitempty"`
	Subfolders   []string `json:"subfolders,omitempty"`
	Gated        bool     `json:"gated,omitempty"`
	Installed    bool     `json:"installed"`
	LocalPath    string   `json:"local_path,omitempty"`
	Source       string   `json:"source"` // "base" or "derivative"
}

// SearchResponse holds merged search hits and rate-limit metadata.
type SearchResponse struct {
	Items        []SearchItem `json:"items"`
	Cached       bool         `json:"cached"`
	RequestsUsed int          `json:"requests_used"`
	RateLimit    RateLimit    `json:"rate_limit"`
	Warning      string       `json:"warning,omitempty"`
}

// SearchOpts configures a Client.Search call.
type SearchOpts struct {
	Base         string
	Query        string
	Sort         string // "downloads" (default), "likes", or "lastModified"
	IncludeDeriv bool
	Limit        int
}

// InspectResult holds parsed adapter_config.json fields and compatibility verdict.
type InspectResult struct {
	Repo          string    `json:"repo"`
	Revision      string    `json:"revision"`
	Subfolder     string    `json:"subfolder,omitempty"`
	PeftType      string    `json:"peft_type,omitempty"`
	BaseModel     string    `json:"base_model,omitempty"`
	Rank          int       `json:"rank,omitempty"`
	Alpha         float64   `json:"alpha,omitempty"`
	UseRSLoRA     bool      `json:"use_rslora,omitempty"`
	Bias          string    `json:"bias,omitempty"`
	TargetModules []string  `json:"target_modules,omitempty"`
	TargetKind    string    `json:"target_kind,omitempty"` // "list", "regex", "all-linear"
	Compatible    bool      `json:"compatible"`
	Reasons       []string  `json:"reasons,omitempty"`
	Installed     bool      `json:"installed"`
	LocalPath     string    `json:"local_path,omitempty"`
	Cached        bool      `json:"cached,omitempty"`
	RateLimit     RateLimit `json:"rate_limit"`
}

// LocalEntry describes a locally installed PEFT LoRA directory.
type LocalEntry struct {
	Name          string   `json:"name"`
	Dir           string   `json:"dir"`
	Path          string   `json:"path"`
	Repo          string   `json:"repo,omitempty"`
	Revision      string   `json:"revision,omitempty"`
	TrackRef      string   `json:"track_ref,omitempty"`
	CommitSHA     string   `json:"commit_sha,omitempty"`
	WeightsSHA256 string   `json:"weights_sha256,omitempty"`
	Subfolder     string   `json:"subfolder,omitempty"`
	SizeBytes     int64    `json:"size_bytes"`
	Managed       bool     `json:"managed"`
	Deletable     bool     `json:"deletable"`
	InUse         []string `json:"in_use,omitempty"`
	PeftType      string   `json:"peft_type,omitempty"`
	BaseModel     string   `json:"base_model,omitempty"`
	Rank          int      `json:"rank,omitempty"`
	Alpha         float64  `json:"alpha,omitempty"`
	TargetModules []string `json:"target_modules,omitempty"`
	Compatible    bool     `json:"compatible"`
	Reasons       []string `json:"reasons,omitempty"`
}

// Meta is persisted as MetaFile (.faf-lora.json) inside managed LoRA directories.
type Meta struct {
	Repo          string `json:"repo"`
	Revision      string `json:"revision"`
	TrackRef      string `json:"track_ref,omitempty"`
	CommitSHA     string `json:"commit_sha,omitempty"`
	ConfigSHA256  string `json:"config_sha256,omitempty"`
	WeightsSHA256 string `json:"weights_sha256,omitempty"`
	WeightsSize   int64  `json:"weights_size,omitempty"`
	Subfolder     string `json:"subfolder,omitempty"`
	DownloadedAt  string `json:"downloaded_at"`
}

// RepoInfo holds the subset of Hugging Face /api/models/<repo> needed for update checks.
type RepoInfo struct {
	SHA      string         `json:"sha"`
	Siblings []RepoSibling  `json:"siblings"`
}

// RepoSibling describes a single file entry from Hugging Face repo metadata.
type RepoSibling struct {
	RFilename string `json:"rfilename"`
	BlobID    string `json:"blobId"`
	Size      int64  `json:"size"`
	LFS       *struct {
		SHA256 string `json:"sha256"`
	} `json:"lfs"`
}

// UpdateItem reports whether a locally installed LoRA has a newer revision on Hugging Face.
type UpdateItem struct {
	Path                string `json:"path"`
	Dir                 string `json:"dir"`
	Repo                string `json:"repo"`
	Subfolder           string `json:"subfolder,omitempty"`
	TrackRef            string `json:"track_ref"`
	CurrentSHA          string `json:"current_sha,omitempty"`
	LatestSHA           string `json:"latest_sha,omitempty"`
	CurrentWeightsSHA   string `json:"current_weights_sha256,omitempty"`
	LatestWeightsSHA    string   `json:"latest_weights_sha256,omitempty"`
	UpdateAvailable     bool     `json:"update_available"`
	Unverified          bool     `json:"unverified,omitempty"`
	Note                string   `json:"note,omitempty"`
	ChangedFiles        []string `json:"changed_files,omitempty"`
	Error               string `json:"error,omitempty"`
	CheckedAt           string `json:"checked_at"`
}

// UpdateCheckResponse wraps per-LoRA update status alongside rate-limit metadata.
type UpdateCheckResponse struct {
	Items     []UpdateItem `json:"items"`
	RateLimit RateLimit    `json:"rate_limit"`
	CheckedAt string       `json:"checked_at"`
}

// DownloadOpts carries optional hooks for Client.Download.
type DownloadOpts struct {
	DestDir    string // optional explicit target directory (must be directly inside managedRoot)
	InUseCheck func(destDir string) error
	WithLock   func(fn func() error) error // optional lock wrapper around final checks + atomic swap
}

// DownloadRequest identifies a Hugging Face PEFT LoRA to download.
type DownloadRequest struct {
	Repo         string `json:"repo"`
	Revision     string `json:"revision"`
	Subfolder    string `json:"subfolder"`
	Dir          string `json:"dir,omitempty"` // optional existing managed dir name to update in place
	DownloadOpts `json:"-"`
}

// DownloadProgress reports progress transitions during Client.Download.
type DownloadProgress struct {
	Phase string `json:"phase"` // "config", "weights", "finalizing"
	File  string `json:"file"`
	Bytes int64  `json:"bytes"`
	Total int64  `json:"total"`
}

type cachedSearch struct {
	resp      SearchResponse
	fetchedAt time.Time
}

type cachedInspect struct {
	res       InspectResult
	fetchedAt time.Time
}

type inflightCall struct {
	done     chan struct{}
	val      any
	err      error
	panicked bool
	panicVal any
}

// Client manages Hugging Face PEFT LoRA search, inspection, rate-limit tracking, and downloads.
type Client struct {
	HFBase     string
	HTTPClient *http.Client

	mu         sync.Mutex
	searchMemo map[string]cachedSearch
	inspMemo   map[string]cachedInspect
	inflight   map[string]*inflightCall
	rateLimit  RateLimit
	resetAt    time.Time
	hardUntil  time.Time
}

// NewClient constructs a Client with safe redirect handling and initialized caches.
func NewClient() *Client {
	c := &Client{
		searchMemo: make(map[string]cachedSearch),
		inspMemo:   make(map[string]cachedInspect),
		inflight:   make(map[string]*inflightCall),
	}
	c.HTTPClient = &http.Client{CheckRedirect: c.checkRedirect}
	return c
}

func (c *Client) ensureMapsLocked() {
	if c.searchMemo == nil {
		c.searchMemo = make(map[string]cachedSearch)
	}
	if c.inspMemo == nil {
		c.inspMemo = make(map[string]cachedInspect)
	}
	if c.inflight == nil {
		c.inflight = make(map[string]*inflightCall)
	}
}

// SetHFBase updates HFBase safely under c.mu.
func (c *Client) SetHFBase(base string) {
	c.mu.Lock()
	c.HFBase = base
	c.mu.Unlock()
}

func (c *Client) hfBase() string {
	c.mu.Lock()
	base := c.HFBase
	c.mu.Unlock()
	return base
}

func (c *Client) checkRedirect(req *http.Request, via []*http.Request) error {
	if len(via) >= 10 {
		return errors.New("too many redirects")
	}
	if c.hfBase() == "" && req.URL.Scheme != "https" {
		return errors.New("refusing non-HTTPS redirect")
	}
	// Never leak HF_TOKEN to third-party CDN/Xet storage hosts or across scheme downgrades.
	if len(via) > 0 && (!strings.EqualFold(req.URL.Host, via[0].URL.Host) || !strings.EqualFold(req.URL.Scheme, via[0].URL.Scheme)) {
		req.Header.Del("Authorization")
	}
	return nil
}

func (c *Client) httpClient() *http.Client {
	if c.HTTPClient != nil {
		return c.HTTPClient
	}
	return &http.Client{CheckRedirect: c.checkRedirect}
}

func (c *Client) baseURL() string {
	if base := c.hfBase(); base != "" {
		return strings.TrimRight(base, "/")
	}
	return models.DefaultHFBase
}

func clampReset(secs int) int {
	if secs < 0 {
		return 0
	}
	if secs > maxCooldownSecs {
		return maxCooldownSecs
	}
	return secs
}

// RecordRateLimit updates tracked rate-limit state from an HTTP response.
func (c *Client) RecordRateLimit(resp *http.Response) RateLimit {
	return c.recordRateLimit(resp)
}

func (c *Client) recordRateLimit(resp *http.Response) RateLimit {
	c.mu.Lock()
	defer c.mu.Unlock()
	now := time.Now()
	rl := c.rateLimit
	hasRLHeader := false
	gotReset := false
	rlResetSecs := 0
	if h := resp.Header.Get("RateLimit"); h != "" {
		hasRLHeader = true
		if m := rateRemRE.FindStringSubmatch(h); m != nil {
			if v, err := strconv.Atoi(m[1]); err == nil {
				rl.Remaining = &v
			}
		}
		if m := rateSecRE.FindStringSubmatch(h); m != nil {
			if v, err := strconv.Atoi(m[1]); err == nil {
				rlResetSecs = v
				rl.ResetSeconds = &v
				gotReset = true
			}
		}
	}
	if h := resp.Header.Get("RateLimit-Policy"); h != "" {
		if m := ratePolRE.FindStringSubmatch(h); m != nil {
			if v, err := strconv.Atoi(m[1]); err == nil {
				rl.Quota = &v
			}
		}
	}
	if resp.StatusCode == http.StatusTooManyRequests {
		rl.Limited = true
		if ra := strings.TrimSpace(resp.Header.Get("Retry-After")); ra != "" {
			if v, err := strconv.Atoi(ra); err == nil && v >= 0 {
				v = clampReset(v)
				if !gotReset || v > rlResetSecs {
					rlResetSecs = v
					rl.ResetSeconds = &v
				}
				gotReset = true
			} else if t, err := http.ParseTime(ra); err == nil {
				secs := clampReset(int(math.Ceil(t.Sub(now).Seconds())))
				if !gotReset || secs > rlResetSecs {
					rlResetSecs = secs
					rl.ResetSeconds = &secs
				}
				gotReset = true
			}
		}
		if !gotReset {
			v := 60
			rlResetSecs = v
			rl.ResetSeconds = &v
		}
		rlResetSecs = clampReset(rlResetSecs)
		rl.ResetSeconds = &rlResetSecs
		rl.UpdatedAt = now.Unix()
		if rlResetSecs <= 0 {
			// Retry-After: 0 still halts the current batch for 1s so messages and cooldown match.
			rlResetSecs = 1
			rl.ResetSeconds = &rlResetSecs
		}
		reset := now.Add(time.Duration(rlResetSecs) * time.Second)
		if reset.After(c.resetAt) {
			c.resetAt = reset
		}
		if reset.After(c.hardUntil) {
			c.hardUntil = reset
		}
	} else if hasRLHeader {
		rl.Limited = rl.Remaining != nil && *rl.Remaining <= RateLowMark
		if !gotReset {
			if rl.Limited {
				v := 60
				rlResetSecs = v
				rl.ResetSeconds = &v
				c.resetAt = now.Add(time.Duration(v) * time.Second)
			} else {
				rl.ResetSeconds = nil
				c.resetAt = time.Time{}
			}
		} else {
			rlResetSecs = clampReset(rlResetSecs)
			rl.ResetSeconds = &rlResetSecs
			c.resetAt = now.Add(time.Duration(rlResetSecs) * time.Second)
		}
		if now.Before(c.hardUntil) {
			rl.Limited = true
			if c.hardUntil.After(c.resetAt) {
				c.resetAt = c.hardUntil
			}
			hardLeft := int(math.Ceil(c.hardUntil.Sub(now).Seconds()))
			if rl.ResetSeconds == nil || hardLeft > *rl.ResetSeconds {
				rl.ResetSeconds = &hardLeft
			}
		}
		rl.UpdatedAt = now.Unix()
	}
	c.rateLimit = rl
	return rl
}

// SnapshotRateLimit returns the current rate-limit snapshot with remaining cooldown seconds updated.
func (c *Client) SnapshotRateLimit() RateLimit {
	c.mu.Lock()
	defer c.mu.Unlock()
	rl := c.rateLimit
	now := time.Now()
	if !c.resetAt.IsZero() {
		rem := c.resetAt.Sub(now)
		if rem <= 0 {
			rl.Limited = false
			rl.Remaining = nil
			rl.ResetSeconds = nil
		} else {
			left := int(math.Ceil(rem.Seconds()))
			rl.ResetSeconds = &left
		}
	}
	if now.Before(c.hardUntil) {
		rl.Limited = true
		hardLeft := int(math.Ceil(c.hardUntil.Sub(now).Seconds()))
		if rl.ResetSeconds == nil || hardLeft > *rl.ResetSeconds {
			rl.ResetSeconds = &hardLeft
		}
	}
	return rl
}

// HardCooldownLeft returns remaining seconds for an active HTTP 429 cooldown (0 if none).
func (c *Client) HardCooldownLeft() int {
	return c.hardCooldownLeft()
}

func (c *Client) hardCooldownLeft() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	rem := time.Until(c.hardUntil)
	if rem <= 0 {
		return 0
	}
	return int(math.Ceil(rem.Seconds()))
}

// NewHFRequest builds a bounded GET request that attaches HF_TOKEN only on HTTPS huggingface.co hosts.
func (c *Client) NewHFRequest(ctx context.Context, rawURL string, timeout time.Duration) (*http.Request, context.CancelFunc, error) {
	return c.newHFRequest(ctx, rawURL, timeout)
}

func (c *Client) newHFRequest(ctx context.Context, rawURL string, timeout time.Duration) (*http.Request, context.CancelFunc, error) {
	cctx, cancel := context.WithTimeout(ctx, timeout)
	req, err := http.NewRequestWithContext(cctx, http.MethodGet, rawURL, nil)
	if err != nil {
		cancel()
		return nil, nil, err
	}
	req.Header.Set("User-Agent", "faf-webui/1.0")
	if tok := strings.TrimSpace(os.Getenv("HF_TOKEN")); tok != "" {
		if u, err := url.Parse(rawURL); err == nil && strings.EqualFold(u.Scheme, "https") {
			if h := u.Hostname(); strings.EqualFold(h, "huggingface.co") || strings.EqualFold(h, "www.huggingface.co") {
				req.Header.Set("Authorization", "Bearer "+tok)
			}
		}
	}
	return req, cancel, nil
}

// DoOnce deduplicates concurrent identical outbound requests with panic-safe cleanup.
func (c *Client) DoOnce(ctx context.Context, key string, fn func() (any, error)) (any, error) {
	return c.doOnce(ctx, key, fn)
}

// doOnce deduplicates concurrent identical outbound requests with panic-safe cleanup.
// The shared flight executes in its own goroutine so the leader can bail out on ctx.Done()
// without cancelling or blocking other callers.
func (c *Client) doOnce(ctx context.Context, key string, fn func() (any, error)) (any, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	c.mu.Lock()
	c.ensureMapsLocked()
	call, ok := c.inflight[key]
	isLeader := !ok
	if isLeader {
		call = &inflightCall{done: make(chan struct{})}
		c.inflight[key] = call
	}
	c.mu.Unlock()

	if isLeader {
		go func() {
			finished := false
			defer func() {
				if !finished {
					call.panicked = true
					call.panicVal = recover()
					call.err = errors.New("request aborted unexpectedly")
				}
				c.mu.Lock()
				delete(c.inflight, key)
				close(call.done)
				c.mu.Unlock()
			}()
			call.val, call.err = fn()
			finished = true
		}()
	}

	select {
	case <-call.done:
		if isLeader && call.panicked {
			panic(call.panicVal)
		}
		return call.val, call.err
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// CleanRef validates and normalizes a Hugging Face revision name (defaulting empty to "main").
func CleanRef(ref string) (string, error) {
	ref = strings.TrimSpace(ref)
	if ref == "" {
		return "main", nil
	}
	if !refRE.MatchString(ref) || strings.Contains(ref, "..") || strings.HasPrefix(ref, "/") || strings.HasSuffix(ref, "/") || strings.Contains(ref, "//") {
		return "", fmt.Errorf("invalid revision %q", ref)
	}
	return ref, nil
}

// CleanSubfolder validates and normalizes a repository subfolder path.
func CleanSubfolder(sub string) (string, error) {
	sub = strings.Trim(strings.TrimSpace(sub), "/")
	if sub == "" {
		return "", nil
	}
	if !subPathRE.MatchString(sub) || strings.Contains(sub, "..") || strings.Contains(sub, "//") {
		return "", fmt.Errorf("invalid subfolder %q", sub)
	}
	for _, seg := range strings.Split(sub, "/") {
		if seg == "" || seg == "." || seg == ".." || strings.HasPrefix(seg, ".") {
			return "", fmt.Errorf("invalid subfolder segment %q", seg)
		}
	}
	return sub, nil
}

// ShortHex8 returns the first 8 hex characters of the SHA-256 digest of s.
func ShortHex8(s string) string {
	return shortHex8(s)
}

func shortHex8(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:4])
}

// DisambiguateDir appends a case-insensitive SHA-256 8-hex suffix while respecting MaxDirNameLen.
func DisambiguateDir(base, repo, subfolder string) string {
	suffix := "-" + shortHex8(strings.ToLower(repo)+"\x00"+subfolder)
	maxBase := MaxDirNameLen - len(suffix)
	if len(base) > maxBase {
		base = base[:maxBase]
	}
	return base + suffix
}

// DirName builds a readable Owner-Repo directory name using models.RepoDirName,
// disambiguating subfolders containing "__" or names exceeding MaxDirNameLen.
func DirName(repo, subfolder string) string {
	base := models.RepoDirName(repo)
	if base == "" {
		base = strings.ReplaceAll(repo, "/", "__")
	}
	name := base
	if subfolder != "" {
		name = base + "__" + strings.ReplaceAll(subfolder, "/", "__")
	}
	if len(name) > MaxDirNameLen || strings.Contains(subfolder, "__") {
		return DisambiguateDir(name, repo, subfolder)
	}
	return name
}

// ReadMetaNoFollow reads MetaFile inside dir without following symlinks on dir or MetaFile.
func ReadMetaNoFollow(dir string) (Meta, error) {
	di, err := os.Lstat(dir)
	if err != nil {
		return Meta{}, err
	}
	if !di.IsDir() {
		return Meta{}, errors.New("destination is not a directory")
	}
	root, err := os.OpenRoot(dir)
	if err != nil {
		return Meta{}, err
	}
	defer root.Close()
	f, err := root.OpenFile(MetaFile, os.O_RDONLY|syscall.O_NOFOLLOW|syscall.O_NONBLOCK, 0)
	if err != nil {
		return Meta{}, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil || !info.Mode().IsRegular() {
		return Meta{}, errors.New("invalid metadata file")
	}
	var m Meta
	if err := json.NewDecoder(io.LimitReader(f, 1<<20)).Decode(&m); err != nil {
		return Meta{}, err
	}
	return m, nil
}

// DirMatchesStrict reports whether an existing directory has a readable, non-empty
// MetaFile (without following symlinks) matching (repo, subfolder).
func DirMatchesStrict(dir, repo, subfolder string) bool {
	m, err := ReadMetaNoFollow(dir)
	if err != nil || strings.TrimSpace(m.Repo) == "" {
		return false
	}
	return strings.EqualFold(m.Repo, repo) && m.Subfolder == subfolder
}

// DirMatches reports whether an existing directory's MetaFile matches (repo, subfolder).
// Missing, unreadable, or empty metadata is treated as non-conflicting.
func DirMatches(dir, repo, subfolder string) bool {
	m, err := ReadMetaNoFollow(dir)
	if err != nil {
		return true
	}
	if m.Repo == "" && m.Subfolder == "" {
		return true
	}
	return strings.EqualFold(m.Repo, repo) && m.Subfolder == subfolder
}

// ResolveDir returns the target directory name and full path inside managedRoot,
// disambiguating when an existing directory belongs to a different repository or subfolder.
func ResolveDir(managedRoot, repo, subfolder string) (dirName, destDir string) {
	dirName = DirName(repo, subfolder)
	destDir = filepath.Join(managedRoot, dirName)
	if !DirMatches(destDir, repo, subfolder) {
		dirName = DisambiguateDir(dirName, repo, subfolder)
		destDir = filepath.Join(managedRoot, dirName)
	}
	return dirName, destDir
}

// NormalizePath expands a leading ~/ and maps a trailing adapter_config.json or adapter_model.safetensors path to its parent directory.
func NormalizePath(p string) string {
	p = strings.TrimSpace(p)
	if strings.HasPrefix(p, "~/") {
		if home, err := os.UserHomeDir(); err == nil && home != "" {
			p = filepath.Join(home, p[2:])
		}
	}
	clean := filepath.Clean(p)
	base := filepath.Base(clean)
	if base == "adapter_config.json" || base == "adapter_model.safetensors" {
		return filepath.Dir(clean)
	}
	return clean
}

// HasFiles reports whether dir contains both adapter_config.json and adapter_model.safetensors as non-directories.
func HasFiles(dir string) bool {
	cfgInfo, err := os.Stat(filepath.Join(dir, "adapter_config.json"))
	if err != nil || cfgInfo.IsDir() {
		return false
	}
	stInfo, err := os.Stat(filepath.Join(dir, "adapter_model.safetensors"))
	return err == nil && !stInfo.IsDir()
}

// ResolveHFInput accepts either "owner/repo" or a full huggingface.co URL.
func ResolveHFInput(raw string) (repo, rev, sub string, err error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return "", "", "", errors.New("expected owner/repo or a Hugging Face URL")
	}
	if strings.HasPrefix(raw, "https://") || strings.HasPrefix(raw, "http://") {
		u, uerr := url.Parse(raw)
		if uerr != nil {
			return "", "", "", errors.New("invalid URL")
		}
		host := strings.ToLower(u.Hostname())
		if host != "huggingface.co" && host != "www.huggingface.co" && host != "hf.co" {
			return "", "", "", errors.New("URL must point to huggingface.co")
		}
		rawSegs := strings.Split(strings.Trim(u.EscapedPath(), "/"), "/")
		if len(rawSegs) < 2 {
			return "", "", "", errors.New("Hugging Face URL must include owner/repo")
		}
		segs := make([]string, len(rawSegs))
		for i, rs := range rawSegs {
			dec, derr := url.PathUnescape(rs)
			if derr != nil {
				return "", "", "", errors.New("invalid URL encoding")
			}
			segs[i] = dec
		}
		repo = segs[0] + "/" + segs[1]
		if !models.ValidHFRepo(repo) {
			return "", "", "", fmt.Errorf("invalid Hugging Face repo %q", repo)
		}
		rev = "main"
		if len(segs) >= 4 && (segs[2] == "tree" || segs[2] == "blob" || segs[2] == "resolve") {
			rev = segs[3]
			rest := segs[4:]
			if len(rest) > 0 && (rest[len(rest)-1] == "adapter_config.json" || rest[len(rest)-1] == "adapter_model.safetensors") {
				rest = rest[:len(rest)-1]
			}
			sub = strings.Join(rest, "/")
		}
		if rev, err = CleanRef(rev); err != nil {
			return "", "", "", err
		}
		if sub, err = CleanSubfolder(sub); err != nil {
			return "", "", "", err
		}
		return repo, rev, sub, nil
	}
	if !models.ValidHFRepo(raw) {
		return "", "", "", fmt.Errorf("invalid Hugging Face repo %q (expected owner/repo)", raw)
	}
	return raw, "main", "", nil
}

func hfResolveURL(base, repo, rev, subfolder, file string) string {
	path := file
	if subfolder != "" {
		path = subfolder + "/" + file
	}
	segs := strings.Split(path, "/")
	for i, s := range segs {
		segs[i] = url.PathEscape(s)
	}
	return fmt.Sprintf("%s/%s/resolve/%s/%s", base, repo, url.PathEscape(rev), strings.Join(segs, "/"))
}

// isRoutedExpertsTarget returns true for routed MoE expert targets (e.g. mlp.experts.*),
// while allowing shared_experts / shared_expert projections supported by faf.
func isRoutedExpertsTarget(raw string) bool {
	s := strings.ToLower(strings.ReplaceAll(raw, `\`, ""))
	if strings.Contains(s, "mlp.experts") {
		return true
	}
	s = strings.ReplaceAll(s, "shared_experts.", "")
	s = strings.ReplaceAll(s, "shared_expert.", "")
	return strings.Contains(s, "experts.")
}

func isRegexTargetPattern(s string) bool {
	return s == "all-linear" || strings.ContainsAny(s, "*?()[]|^$\\+")
}

// allowedLoraTargetNames mirrors serve/lm_head_lora.cpp kAllowedTargetNames (plus mlp.down_proj).
var allowedLoraTargetNames = map[string]bool{
	"lm_head":                      true,
	"output":                       true,
	"q_proj":                       true,
	"k_proj":                       true,
	"v_proj":                       true,
	"o_proj":                       true,
	"index_qk_proj":                true,
	"in_proj_qkv":                  true,
	"in_proj_z":                    true,
	"in_proj_b":                    true,
	"in_proj_a":                    true,
	"out_proj":                     true,
	"gate_proj":                    true,
	"up_proj":                      true,
	"down_proj":                    true,
	"self_attn.q_proj":             true,
	"self_attn.k_proj":             true,
	"self_attn.v_proj":             true,
	"self_attn.o_proj":             true,
	"self_attn.in_proj_qkv":        true,
	"self_attn.in_proj_z":          true,
	"self_attn.out_proj":           true,
	"linear_attn.in_proj_qkv":      true,
	"linear_attn.in_proj_z":        true,
	"linear_attn.in_proj_b":        true,
	"linear_attn.in_proj_a":        true,
	"linear_attn.out_proj":         true,
	"shared_expert.gate_proj":      true,
	"mlp.shared_expert.gate_proj":  true,
	"shared_expert.up_proj":        true,
	"mlp.shared_expert.up_proj":    true,
	"shared_expert.down_proj":      true,
	"mlp.shared_expert.down_proj":  true,
	"wq":                           true,
	"wk":                           true,
	"wv":                           true,
	"wo_gate":                      true,
	"wo":                           true,
	"wq_b":                         true,
	"w1":                           true,
	"w2":                           true,
	"shared_experts.w1":            true,
	"shared_experts.w2":            true,
	"shared_experts.up_proj":       true,
	"shared_experts.down_proj":     true,
	"mlp.shared_experts.w1":        true,
	"mlp.shared_experts.w2":        true,
	"mlp.shared_experts.up_proj":   true,
	"mlp.shared_experts.down_proj": true,
	"routed_expert_down_proj":      true,
	"routed_expert_up_proj":        true,
	"mlp.routed_expert_down_proj":  true,
	"mlp.routed_expert_up_proj":    true,
	"mlp.w1":                       true,
	"mlp.w2":                       true,
	"mlp.up_proj":                  true,
	"mlp.down_proj":                true,
	"fc1_latent_proj":              true,
	"fc2_latent_proj":              true,
	"mlp.fc1_latent_proj":          true,
	"mlp.fc2_latent_proj":          true,
	"mixer.q_proj":                 true,
	"mixer.k_proj":                 true,
	"mixer.v_proj":                 true,
	"mixer.o_proj":                 true,
	"mixer.in_proj_qkv":            true,
	"mixer.in_proj_z":              true,
	"mixer.out_proj":               true,
}

// loraLayerSubpaths mirrors serve/lm_head_lora.cpp kLayerSubpaths.
var loraLayerSubpaths = map[string]bool{
	"self_attn.q_proj":                true,
	"self_attn.k_proj":                true,
	"self_attn.v_proj":                true,
	"self_attn.o_proj":                true,
	"self_attn.in_proj_qkv":           true,
	"self_attn.in_proj_z":             true,
	"self_attn.out_proj":              true,
	"self_attn.indexer.index_qk_proj": true,
	"linear_attn.in_proj_qkv":         true,
	"linear_attn.in_proj_z":           true,
	"linear_attn.in_proj_b":           true,
	"linear_attn.in_proj_a":           true,
	"linear_attn.out_proj":            true,
	"shared_expert.gate_proj":         true,
	"mlp.shared_expert.gate_proj":     true,
	"shared_expert.up_proj":           true,
	"mlp.shared_expert.up_proj":       true,
	"shared_expert.down_proj":         true,
	"mlp.shared_expert.down_proj":     true,
	"mlp.shared_experts.w1":           true,
	"mlp.shared_experts.w2":           true,
	"mlp.shared_experts.up_proj":      true,
	"mlp.shared_experts.down_proj":    true,
	"mlp.routed_expert_down_proj":     true,
	"mlp.routed_expert_up_proj":       true,
	"mlp.w1":                          true,
	"mlp.w2":                          true,
	"mlp.up_proj":                     true,
	"mlp.down_proj":                   true,
	"attention.wq":                    true,
	"attention.wk":                    true,
	"attention.wv":                    true,
	"attention.wo_gate":               true,
	"attention.wo":                    true,
	"attention.indexer.wq_b":          true,
	"ffn.ffn.w1":                      true,
	"ffn.ffn.w2":                      true,
	"shared_experts.w1":               true,
	"shared_experts.w2":               true,
	"routed_expert_down_proj":         true,
	"routed_expert_up_proj":           true,
	"mlp.fc1_latent_proj":             true,
	"mlp.fc2_latent_proj":             true,
	"mixer.q_proj":                    true,
	"mixer.k_proj":                    true,
	"mixer.v_proj":                    true,
	"mixer.o_proj":                    true,
	"mixer.in_proj_qkv":               true,
	"mixer.in_proj_z":                 true,
	"mixer.out_proj":                  true,
}

// ParseBaseModulePath reports whether base matches a supported LoRA module path.
func ParseBaseModulePath(base string) bool {
	return parseBaseModulePath(base)
}

func parseBaseModulePath(base string) bool {
	if base == "lm_head" || strings.HasSuffix(base, ".lm_head") || base == "output" || strings.HasSuffix(base, ".output") {
		return true
	}
	const tag = "layers."
	found := -1
	for pos := 0; ; {
		idx := strings.Index(base[pos:], tag)
		if idx < 0 {
			break
		}
		abs := pos + idx
		if abs == 0 || base[abs-1] == '.' {
			found = abs
		}
		pos = abs + 1
	}
	if found < 0 {
		return false
	}
	numStart := found + len(tag)
	dot := strings.IndexByte(base[numStart:], '.')
	if dot <= 0 {
		return false
	}
	var li int64
	for i := numStart; i < numStart+dot; i++ {
		if base[i] < '0' || base[i] > '9' {
			return false
		}
		d := int64(base[i] - '0')
		if li > (math.MaxInt64-d)/10 {
			return false
		}
		li = li*10 + d
	}
	return loraLayerSubpaths[base[numStart+dot+1:]]
}

func isAllowedTargetName(name string) bool {
	if allowedLoraTargetNames[name] || parseBaseModulePath(name) {
		return true
	}
	i := 0
	for i < len(name) && name[i] >= '0' && name[i] <= '9' {
		i++
	}
	return i > 0 && i < len(name) && name[i] == '.' && parseBaseModulePath("layers."+name)
}

func checkUniformPattern(raw json.RawMessage, expected float64, name string, isInt bool) (bool, string) {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == "null" || trimmed == "{}" {
		return true, ""
	}
	var m map[string]json.RawMessage
	if err := json.Unmarshal(raw, &m); err != nil {
		return false, fmt.Sprintf("invalid %s format", name)
	}
	for k, vRaw := range m {
		vt := strings.TrimSpace(string(vRaw))
		if vt == "" || vt == "null" {
			return false, fmt.Sprintf("invalid %s entry %q (expected a number, got null)", name, k)
		}
		if isInt {
			var iv int64
			if err := json.Unmarshal(vRaw, &iv); err != nil {
				return false, fmt.Sprintf("invalid %s entry %q (expected an integer)", name, k)
			}
			if float64(iv) != expected {
				return false, fmt.Sprintf("non-uniform %s entry %q (%v != %v) is not supported", name, k, iv, expected)
			}
		} else {
			var fv float64
			if err := json.Unmarshal(vRaw, &fv); err != nil || math.IsNaN(fv) || math.IsInf(fv, 0) {
				return false, fmt.Sprintf("invalid %s entry %q (expected a finite number)", name, k)
			}
			tol := 1e-6 * math.Max(1.0, math.Abs(expected))
			if math.Abs(fv-expected) > tol {
				return false, fmt.Sprintf("non-uniform %s entry %q (%v != %v) is not supported", name, k, fv, expected)
			}
		}
	}
	return true, ""
}

func parseHex4(data []byte, pos int) (uint32, bool) {
	if pos+4 > len(data) {
		return 0, false
	}
	var v uint32
	for k := 0; k < 4; k++ {
		c := data[pos+k]
		v <<= 4
		switch {
		case c >= '0' && c <= '9':
			v |= uint32(c - '0')
		case c >= 'a' && c <= 'f':
			v |= uint32(c - 'a' + 10)
		case c >= 'A' && c <= 'F':
			v |= uint32(c - 'A' + 10)
		default:
			return 0, false
		}
	}
	return v, true
}

func validateStrictJSONStrings(data []byte) error {
	for i := 0; i < len(data); i++ {
		if data[i] != '"' {
			continue
		}
		i++
		for i < len(data) {
			c := data[i]
			if c == '"' {
				break
			}
			if c != '\\' {
				i++
				continue
			}
			i++
			if i >= len(data) {
				return errors.New("truncated escape sequence")
			}
			if data[i] != 'u' {
				i++
				continue
			}
			cp, ok := parseHex4(data, i+1)
			if !ok {
				return errors.New("invalid \\u escape sequence")
			}
			i += 5
			if cp >= 0xD800 && cp <= 0xDBFF {
				if i+6 > len(data) || data[i] != '\\' || data[i+1] != 'u' {
					return errors.New("unpaired UTF-16 high surrogate")
				}
				lo, ok := parseHex4(data, i+2)
				if !ok || lo < 0xDC00 || lo > 0xDFFF {
					return errors.New("unpaired UTF-16 high surrogate")
				}
				i += 6
			} else if cp >= 0xDC00 && cp <= 0xDFFF {
				return errors.New("unpaired UTF-16 low surrogate")
			}
		}
	}
	return nil
}

// ValidateStrictJSON rejects invalid UTF-8, lone UTF-16 surrogates, duplicate
// (including escaped) object keys, nesting deeper than maxDepth, out-of-range
// float64 numbers, and trailing tokens.
func ValidateStrictJSON(data []byte, maxDepth int) error {
	if !utf8.Valid(data) {
		return errors.New("invalid UTF-8")
	}
	if err := validateStrictJSONStrings(data); err != nil {
		return err
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	if err := scanJSONValue(dec, 0, maxDepth); err != nil {
		return err
	}
	if tok, err := dec.Token(); err != io.EOF {
		if err != nil {
			return err
		}
		return fmt.Errorf("unexpected trailing token %v", tok)
	}
	return nil
}

func scanJSONValue(dec *json.Decoder, depth, maxDepth int) error {
	tok, err := dec.Token()
	if err != nil {
		return err
	}
	if num, ok := tok.(json.Number); ok {
		fv, err := strconv.ParseFloat(string(num), 64)
		if err != nil || math.IsNaN(fv) || math.IsInf(fv, 0) {
			return fmt.Errorf("JSON number %q is out of float64 range", string(num))
		}
		return nil
	}
	d, ok := tok.(json.Delim)
	if !ok {
		return nil
	}
	depth++
	if depth > maxDepth {
		return fmt.Errorf("JSON nesting depth exceeds %d", maxDepth)
	}
	switch d {
	case '{':
		seen := make(map[string]bool)
		for dec.More() {
			ktok, err := dec.Token()
			if err != nil {
				return err
			}
			key, ok := ktok.(string)
			if !ok {
				return errors.New("expected JSON object key")
			}
			if seen[key] {
				return fmt.Errorf("duplicate JSON key %q", key)
			}
			seen[key] = true
			if err := scanJSONValue(dec, depth, maxDepth); err != nil {
				return err
			}
		}
		if _, err := dec.Token(); err != nil {
			return err
		}
	case '[':
		for dec.More() {
			if err := scanJSONValue(dec, depth, maxDepth); err != nil {
				return err
			}
		}
		if _, err := dec.Token(); err != nil {
			return err
		}
	}
	return nil
}

// ParseAndCheckAdapterConfig validates adapter_config.json with exact serve/lm_head_lora.cpp parity.
func ParseAndCheckAdapterConfig(data []byte) (InspectResult, error) {
	if len(data) > ConfigMaxBytes {
		return InspectResult{}, errors.New("adapter_config.json exceeds 4 MiB")
	}
	if err := ValidateStrictJSON(data, defaultJSONDepth); err != nil {
		return InspectResult{}, fmt.Errorf("invalid adapter_config.json: %w", err)
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return InspectResult{}, fmt.Errorf("invalid adapter_config.json: %w", err)
	}
	if raw == nil {
		return InspectResult{}, errors.New("invalid adapter_config.json: expected a JSON object")
	}
	var res InspectResult
	res.Compatible = true
	reject := func(msg string) {
		res.Compatible = false
		res.Reasons = append(res.Reasons, msg)
	}

	getStr := func(k string) (string, bool) {
		b, ok := raw[k]
		if !ok || strings.TrimSpace(string(b)) == "null" {
			return "", false
		}
		var s string
		if err := json.Unmarshal(b, &s); err != nil {
			return "", false
		}
		return s, true
	}
	getBoolStrict := func(k string) (bool, bool) {
		b, ok := raw[k]
		if !ok || strings.TrimSpace(string(b)) == "null" {
			// Match serve/lm_head_lora.cpp field(): JSON null is treated as absent (default false).
			return false, true
		}
		var v bool
		if err := json.Unmarshal(b, &v); err != nil {
			reject(fmt.Sprintf("%s must be a boolean", k))
			return false, false
		}
		return v, true
	}

	if b, ok := raw["peft_type"]; !ok {
		reject("missing peft_type")
	} else if strings.TrimSpace(string(b)) == "null" {
		reject("peft_type must be \"LORA\" (got null)")
	} else {
		var pt string
		if err := json.Unmarshal(b, &pt); err != nil {
			reject("peft_type must be a string")
		} else {
			res.PeftType = pt
			if pt != "LORA" {
				reject(fmt.Sprintf("unsupported peft_type %q (only LORA is supported)", pt))
			}
		}
	}
	if bm, ok := getStr("base_model_name_or_path"); ok {
		res.BaseModel = bm
	}
	if b, ok := raw["r"]; ok {
		var r int
		if strings.TrimSpace(string(b)) == "null" || json.Unmarshal(b, &r) != nil || r < 1 || r > MaxRank {
			reject(fmt.Sprintf("rank r must be an integer in [1, %d]", MaxRank))
		} else {
			res.Rank = r
		}
	} else {
		reject("missing rank r")
	}
	if b, ok := raw["lora_alpha"]; ok {
		var alpha float64
		if strings.TrimSpace(string(b)) == "null" || json.Unmarshal(b, &alpha) != nil || math.IsNaN(alpha) || math.IsInf(alpha, 0) || alpha <= 0 {
			reject("lora_alpha must be > 0")
		} else {
			res.Alpha = alpha
		}
	} else {
		reject("missing lora_alpha")
	}
	if rslora, ok := getBoolStrict("use_rslora"); ok {
		res.UseRSLoRA = rslora
	}
	if res.Rank > 0 && res.Alpha > 0 {
		divisor := float64(res.Rank)
		if res.UseRSLoRA {
			divisor = math.Sqrt(divisor)
		}
		scale := float32(res.Alpha / divisor)
		if math.IsNaN(float64(scale)) || math.IsInf(float64(scale), 0) || scale <= 0 {
			reject("LoRA scaling factor (lora_alpha / divisor) must be finite and > 0 in float32")
		}
	}
	if b, ok := raw["bias"]; !ok || strings.TrimSpace(string(b)) == "null" {
		// Match serve/lm_head_lora.cpp field(): JSON null is treated as absent (default "none").
		res.Bias = "none"
	} else {
		var bias string
		if err := json.Unmarshal(b, &bias); err != nil {
			reject("bias must be a string ('none')")
		} else {
			res.Bias = bias
			if bias != "none" {
				reject(fmt.Sprintf("unsupported bias %q (must be 'none')", bias))
			}
		}
	}
	if fifo, ok := getBoolStrict("fan_in_fan_out"); ok && fifo {
		reject("fan_in_fan_out=true is not supported")
	}
	if dora, ok := getBoolStrict("use_dora"); ok && dora {
		reject("DoRA (use_dora=true) is not supported")
	}
	if b, ok := raw["modules_to_save"]; ok {
		trimmed := strings.TrimSpace(string(b))
		if trimmed != "" && trimmed != "null" {
			var mods []json.RawMessage
			if err := json.Unmarshal(b, &mods); err != nil {
				reject("modules_to_save must be an array or null")
			} else if len(mods) > 0 {
				reject("non-empty modules_to_save is not supported")
			}
		}
	}
	if b, ok := raw["rank_pattern"]; ok && res.Rank > 0 {
		if okPat, reason := checkUniformPattern(b, float64(res.Rank), "rank_pattern", true); !okPat {
			reject(reason)
		}
	}
	if b, ok := raw["alpha_pattern"]; ok && res.Alpha > 0 {
		if okPat, reason := checkUniformPattern(b, res.Alpha, "alpha_pattern", false); !okPat {
			reject(reason)
		}
	}
	if tmRaw, ok := raw["target_modules"]; ok {
		trimmed := strings.TrimSpace(string(tmRaw))
		var s string
		var arrRaw []json.RawMessage
		if trimmed == "null" {
			reject("target_modules cannot be null")
		} else if err := json.Unmarshal(tmRaw, &s); err == nil {
			if strings.TrimSpace(s) == "" {
				reject("target_modules is empty")
			} else if s == "all-linear" {
				res.TargetKind = "all-linear"
				res.TargetModules = []string{"all-linear"}
			} else if isRegexTargetPattern(s) {
				res.TargetKind = "regex"
				res.TargetModules = []string{s}
				if isRoutedExpertsTarget(s) {
					reject("targets routed MoE experts (mlp.experts), which are not supported")
				}
			} else {
				res.TargetKind = "list"
				res.TargetModules = []string{s}
				if isRoutedExpertsTarget(s) {
					reject(fmt.Sprintf("unsupported target module %q (routed MoE experts)", s))
				} else if !isAllowedTargetName(s) {
					reject(fmt.Sprintf("unsupported target module %q", s))
				}
			}
		} else if err := json.Unmarshal(tmRaw, &arrRaw); err == nil {
			res.TargetKind = "list"
			if len(arrRaw) == 0 {
				reject("target_modules is empty")
			}
			for i, item := range arrRaw {
				it := strings.TrimSpace(string(item))
				var t string
				if it == "null" || json.Unmarshal(item, &t) != nil {
					reject(fmt.Sprintf("target_modules[%d] must be a string", i))
					break
				}
				if strings.TrimSpace(t) == "" {
					reject(fmt.Sprintf("target_modules[%d] is empty", i))
					break
				}
				res.TargetModules = append(res.TargetModules, t)
				if isRoutedExpertsTarget(t) {
					reject(fmt.Sprintf("unsupported target module %q (routed MoE experts)", t))
					break
				}
				if !isAllowedTargetName(t) {
					reject(fmt.Sprintf("unsupported target module %q", t))
					break
				}
			}
		} else {
			reject("invalid target_modules format")
		}
	} else {
		reject("missing target_modules")
	}
	return res, nil
}

// CheckSafetensorsHeader verifies the file size, little-endian header length, and JSON header validity.
func CheckSafetensorsHeader(path string) error {
	info, err := os.Stat(path)
	if err != nil {
		return err
	}
	if info.Size() < 16 {
		return errors.New("downloaded adapter_model.safetensors is empty or truncated")
	}
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	var hdrLen uint64
	if err := binary.Read(f, binary.LittleEndian, &hdrLen); err != nil {
		return errors.New("invalid safetensors header")
	}
	if hdrLen < 2 || hdrLen > HeaderMaxBytes || hdrLen > uint64(info.Size()-8) {
		return errors.New("downloaded adapter_model.safetensors has an invalid header length")
	}
	hdr := make([]byte, hdrLen)
	if _, err := io.ReadFull(f, hdr); err != nil {
		return errors.New("truncated safetensors header")
	}
	trimmed := bytes.TrimSpace(hdr)
	if len(trimmed) == 0 || trimmed[0] != '{' || !json.Valid(hdr) {
		return errors.New("safetensors header is not a valid JSON object")
	}
	return nil
}

func isOrphanTempName(name string) bool {
	if strings.ContainsAny(name, `/\`) || name == "." || name == ".." {
		return false
	}
	if strings.HasPrefix(name, ".tmp-") && len(name) > len(".tmp-") {
		return true
	}
	if strings.HasPrefix(name, ".") {
		if idx := strings.Index(name[1:], ".old-"); idx >= 0 && idx+len(".old-") < len(name[1:]) {
			return true
		}
	}
	return false
}

// SweepOrphanDirs removes leftover .tmp-* and .*.old-* regular directories inside managedRoot.
// Callers must ensure no download is currently active in managedRoot.
func SweepOrphanDirs(managedRoot string) {
	managed := filepath.Clean(managedRoot)
	if managed == "" || managed == "." {
		return
	}
	entries, err := os.ReadDir(managed)
	if err != nil {
		return
	}
	for _, de := range entries {
		name := de.Name()
		if !isOrphanTempName(name) {
			continue
		}
		target := filepath.Join(managed, name)
		if filepath.Dir(target) != managed {
			continue
		}
		info, err := os.Lstat(target)
		if err != nil || !info.IsDir() {
			continue
		}
		_ = os.RemoveAll(target)
	}
}

func findPeftSubfolders(sibs []struct {
	RFilename string `json:"rfilename"`
}) []string {
	cfgs := make(map[string]bool)
	sts := make(map[string]bool)
	for _, s := range sibs {
		name := strings.TrimSpace(s.RFilename)
		switch {
		case name == "adapter_config.json":
			cfgs[""] = true
		case strings.HasSuffix(name, "/adapter_config.json"):
			if clean, err := CleanSubfolder(strings.TrimSuffix(name, "/adapter_config.json")); err == nil {
				cfgs[clean] = true
			}
		case name == "adapter_model.safetensors":
			sts[""] = true
		case strings.HasSuffix(name, "/adapter_model.safetensors"):
			if clean, err := CleanSubfolder(strings.TrimSuffix(name, "/adapter_model.safetensors")); err == nil {
				sts[clean] = true
			}
		}
	}
	var pairs []string
	for sub := range cfgs {
		if sts[sub] {
			pairs = append(pairs, sub)
		}
	}
	slices.SortFunc(pairs, func(a, b string) int {
		if a == "" {
			return -1
		}
		if b == "" {
			return 1
		}
		return strings.Compare(a, b)
	})
	return pairs
}

func addSearchExpandParams(q url.Values) {
	for _, field := range []string{"siblings", "tags", "downloads", "likes", "lastModified", "gated", "private"} {
		q.Add("expand[]", field)
	}
}

func (c *Client) fetchSearchPage(ctx context.Context, q url.Values, source string) ([]SearchItem, RateLimit, error) {
	addSearchExpandParams(q)
	reqURL := c.baseURL() + "/api/models?" + q.Encode()
	req, cancel, err := c.newHFRequest(ctx, reqURL, 15*time.Second)
	if err != nil {
		return nil, c.SnapshotRateLimit(), err
	}
	defer cancel()
	req.Header.Set("Accept", "application/json")
	resp, err := c.httpClient().Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return nil, c.SnapshotRateLimit(), ctx.Err()
		}
		return nil, c.SnapshotRateLimit(), statusErr(http.StatusBadGateway, "cannot reach Hugging Face API")
	}
	defer resp.Body.Close()
	rl := c.recordRateLimit(resp)
	if resp.StatusCode == http.StatusTooManyRequests {
		wait := 60
		if rl.ResetSeconds != nil {
			wait = *rl.ResetSeconds
		}
		return nil, rl, statusErr(http.StatusTooManyRequests, "Hugging Face API rate limit reached; try again in %ds", wait)
	}
	if resp.StatusCode != http.StatusOK {
		return nil, rl, statusErr(http.StatusBadGateway, "Hugging Face API returned HTTP %d", resp.StatusCode)
	}
	var raw []struct {
		ID           string   `json:"id"`
		Downloads    int64    `json:"downloads"`
		Likes        int64    `json:"likes"`
		LastModified string   `json:"lastModified"`
		Tags         []string `json:"tags"`
		Gated        any      `json:"gated"`
		Private      bool     `json:"private"`
		Siblings     []struct {
			RFilename string `json:"rfilename"`
		} `json:"siblings"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 8<<20)).Decode(&raw); err != nil {
		return nil, rl, statusErr(http.StatusBadGateway, "invalid response from Hugging Face API")
	}
	out := make([]SearchItem, 0, len(raw))
	for _, it := range raw {
		if it.Private || !models.ValidHFRepo(it.ID) {
			continue
		}
		pairs := findPeftSubfolders(it.Siblings)
		if len(pairs) == 0 {
			continue
		}
		baseModel := ""
		for _, tag := range it.Tags {
			if strings.HasPrefix(tag, "base_model:adapter:") {
				baseModel = strings.TrimPrefix(tag, "base_model:adapter:")
				break
			}
			if baseModel == "" && strings.HasPrefix(tag, "base_model:") {
				baseModel = strings.TrimPrefix(tag, "base_model:")
			}
		}
		gated := false
		switch g := it.Gated.(type) {
		case bool:
			gated = g
		case string:
			gated = g != "" && g != "false"
		}
		item := SearchItem{
			ID:           it.ID,
			Downloads:    it.Downloads,
			Likes:        it.Likes,
			LastModified: it.LastModified,
			BaseModel:    baseModel,
			Subfolder:    pairs[0],
			Gated:        gated,
			Source:       source,
		}
		if len(pairs) > 1 {
			item.Subfolders = pairs
		}
		out = append(out, item)
	}
	return out, rl, nil
}

func findInstalledPath(managedRoot string, scanDirs []string, repo, subfolder string) (string, bool) {
	if managedRoot != "" {
		baseName := DirName(repo, subfolder)
		_, dir := ResolveDir(managedRoot, repo, subfolder)
		if HasFiles(dir) {
			return dir, true
		}
		disDir := filepath.Join(managedRoot, DisambiguateDir(baseName, repo, subfolder))
		if disDir != dir && HasFiles(disDir) {
			if metaBytes, err := os.ReadFile(filepath.Join(disDir, MetaFile)); err == nil {
				var m Meta
				if json.Unmarshal(metaBytes, &m) == nil && strings.EqualFold(m.Repo, repo) && m.Subfolder == subfolder {
					return disDir, true
				}
			}
		}
	}
	for _, d := range scanDirs {
		if d == "" || d == "off" {
			continue
		}
		clean := filepath.Clean(d)
		if !HasFiles(clean) {
			continue
		}
		metaBytes, err := os.ReadFile(filepath.Join(clean, MetaFile))
		if err != nil {
			continue
		}
		var m Meta
		if json.Unmarshal(metaBytes, &m) == nil && strings.EqualFold(m.Repo, repo) && m.Subfolder == subfolder {
			return clean, true
		}
	}
	return "", false
}

func annotateInstalled(items []SearchItem, managedRoot string, scanDirs []string) {
	for i := range items {
		if dir, ok := findInstalledPath(managedRoot, scanDirs, items[i].ID, items[i].Subfolder); ok {
			items[i].Installed = true
			items[i].LocalPath = dir
		}
	}
}

// Search queries Hugging Face for PEFT LoRA repositories (1 API call, 2 with IncludeDeriv),
// caching results for SearchCacheTTL with singleflight deduplication and soft+hard cooldown checks.
func (c *Client) Search(ctx context.Context, opts SearchOpts, managedRoot string, scanDirs []string) (SearchResponse, error) {
	base := strings.TrimSpace(opts.Base)
	query := strings.TrimSpace(opts.Query)
	if base != "" && !models.ValidHFRepo(base) {
		return SearchResponse{}, statusErr(http.StatusBadRequest, "invalid base model repo %q (expected owner/repo)", base)
	}
	if base == "" && query == "" {
		return SearchResponse{}, statusErr(http.StatusBadRequest, "provide a base model repo or search query")
	}
	sortBy := opts.Sort
	switch sortBy {
	case "", "downloads":
		sortBy = "downloads"
	case "likes", "lastModified":
	default:
		return SearchResponse{}, statusErr(http.StatusBadRequest, "sort must be downloads, likes, or lastModified")
	}
	limit := opts.Limit
	if limit <= 0 {
		limit = 50
	}
	if limit > 100 {
		limit = 100
	}
	if err := ctx.Err(); err != nil {
		return SearchResponse{}, err
	}
	key := fmt.Sprintf("search-v2|%s|%s|%s|%t|%d", base, strings.ToLower(query), sortBy, opts.IncludeDeriv, limit)

	c.mu.Lock()
	c.ensureMapsLocked()
	if memo, ok := c.searchMemo[key]; ok && time.Since(memo.fetchedAt) < SearchCacheTTL {
		resp := memo.resp
		resp.Cached = true
		resp.RequestsUsed = 0
		items := slices.Clone(resp.Items)
		c.mu.Unlock()
		annotateInstalled(items, managedRoot, scanDirs)
		resp.Items = items
		resp.RateLimit = c.SnapshotRateLimit()
		return resp, nil
	}
	c.mu.Unlock()

	if wait := c.hardCooldownLeft(); wait > 0 {
		return SearchResponse{}, statusErr(http.StatusTooManyRequests, "Hugging Face API rate limit reached; try again in %ds", wait)
	}
	if rl := c.SnapshotRateLimit(); rl.Limited {
		wait := 60
		if rl.ResetSeconds != nil {
			wait = *rl.ResetSeconds
		}
		return SearchResponse{}, statusErr(http.StatusTooManyRequests, "Hugging Face API budget low; cooling down for %ds", wait)
	}

	val, err := c.doOnce(ctx, key, func() (any, error) {
		flightCtx := context.Background()
		seen := make(map[string]bool)
		var merged []SearchItem
		used := 0
		var lastRL RateLimit
		var warning string

		add := func(list []SearchItem) {
			for _, it := range list {
				if seen[it.ID] {
					continue
				}
				seen[it.ID] = true
				merged = append(merged, it)
			}
		}

		if base != "" {
			q := url.Values{}
			q.Set("filter", "base_model:adapter:"+base)
			q.Set("sort", sortBy)
			q.Set("direction", "-1")
			q.Set("limit", strconv.Itoa(limit))
			items, rl, err := c.fetchSearchPage(flightCtx, q, "base")
			used++
			lastRL = rl
			if err != nil {
				return nil, err
			}
			add(items)
		}

		if (opts.IncludeDeriv || base == "") && query != "" {
			if lastRL.Limited {
				warning = "Skipping derivative search because Hugging Face rate-limit budget is low."
			} else {
				q := url.Values{}
				q.Set("filter", "lora")
				q.Set("search", query)
				q.Set("sort", sortBy)
				q.Set("direction", "-1")
				q.Set("limit", strconv.Itoa(limit))
				items, rl, err := c.fetchSearchPage(flightCtx, q, "derivative")
				used++
				lastRL = rl
				if err != nil {
					if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
						return nil, err
					}
					if len(merged) == 0 {
						return nil, err
					}
					warning = err.Error()
				} else {
					add(items)
				}
			}
		}

		switch sortBy {
		case "likes":
			slices.SortFunc(merged, func(x, y SearchItem) int {
				if x.Likes != y.Likes {
					return cmp.Compare(y.Likes, x.Likes)
				}
				return cmp.Compare(y.Downloads, x.Downloads)
			})
		case "lastModified":
			slices.SortFunc(merged, func(x, y SearchItem) int {
				return strings.Compare(y.LastModified, x.LastModified)
			})
		default:
			slices.SortFunc(merged, func(x, y SearchItem) int {
				if x.Downloads != y.Downloads {
					return cmp.Compare(y.Downloads, x.Downloads)
				}
				return cmp.Compare(y.Likes, x.Likes)
			})
		}

		res := SearchResponse{
			Items:        merged,
			RequestsUsed: used,
			RateLimit:    lastRL,
			Warning:      warning,
		}
		if warning == "" {
			c.mu.Lock()
			c.ensureMapsLocked()
			c.searchMemo[key] = cachedSearch{resp: res, fetchedAt: time.Now()}
			c.mu.Unlock()
		}
		return res, nil
	})
	if err != nil {
		return SearchResponse{}, err
	}
	res := val.(SearchResponse)
	items := slices.Clone(res.Items)
	annotateInstalled(items, managedRoot, scanDirs)
	res.Items = items
	return res, nil
}

// FetchConfigBytes downloads adapter_config.json for (repo, rev, subfolder) up to ConfigMaxBytes.
func (c *Client) FetchConfigBytes(ctx context.Context, repo, rev, subfolder string) ([]byte, RateLimit, error) {
	return c.fetchConfigBytes(ctx, repo, rev, subfolder)
}

func (c *Client) fetchConfigBytes(ctx context.Context, repo, rev, subfolder string) ([]byte, RateLimit, error) {
	rawURL := hfResolveURL(c.baseURL(), repo, rev, subfolder, "adapter_config.json")
	req, cancel, err := c.newHFRequest(ctx, rawURL, 20*time.Second)
	if err != nil {
		return nil, c.SnapshotRateLimit(), err
	}
	defer cancel()
	resp, err := c.httpClient().Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return nil, c.SnapshotRateLimit(), ctx.Err()
		}
		return nil, c.SnapshotRateLimit(), statusErr(http.StatusBadGateway, "cannot reach Hugging Face to read adapter_config.json")
	}
	defer resp.Body.Close()
	rl := c.recordRateLimit(resp)
	if resp.StatusCode == http.StatusTooManyRequests {
		wait := 60
		if rl.ResetSeconds != nil {
			wait = *rl.ResetSeconds
		}
		return nil, rl, statusErr(http.StatusTooManyRequests, "Hugging Face rate limit reached; try again in %ds", wait)
	}
	if resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden {
		return nil, rl, statusErr(http.StatusForbidden, "repository requires authentication (set HF_TOKEN for gated repos)")
	}
	if resp.StatusCode == http.StatusNotFound {
		return nil, rl, statusErr(http.StatusNotFound, "adapter_config.json not found in %s (check revision or subfolder)", repo)
	}
	if resp.StatusCode != http.StatusOK {
		return nil, rl, statusErr(http.StatusBadGateway, "Hugging Face returned HTTP %d for adapter_config.json", resp.StatusCode)
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, ConfigMaxBytes+1))
	if err != nil {
		if ctx.Err() != nil {
			return nil, rl, ctx.Err()
		}
		return nil, rl, statusErr(http.StatusBadGateway, "failed reading adapter_config.json")
	}
	if len(data) > ConfigMaxBytes {
		return nil, rl, statusErr(http.StatusBadGateway, "adapter_config.json exceeds 4 MiB")
	}
	return data, rl, nil
}

// Inspect fetches and validates adapter_config.json for a Hugging Face repository.
// It honors hard HTTP 429 cooldowns (not soft low-budget warnings) and caches results for InspectCacheTTL.
func (c *Client) Inspect(ctx context.Context, rawRepo, rawRev, rawSub, managedRoot string, scanDirs []string) (InspectResult, error) {
	if err := ctx.Err(); err != nil {
		return InspectResult{}, err
	}
	repo, urlRev, urlSub, err := ResolveHFInput(rawRepo)
	if err != nil {
		return InspectResult{}, statusErr(http.StatusBadRequest, "%s", err.Error())
	}
	rev := urlRev
	if strings.TrimSpace(rawRev) != "" {
		if rev, err = CleanRef(rawRev); err != nil {
			return InspectResult{}, statusErr(http.StatusBadRequest, "%s", err.Error())
		}
	}
	sub := urlSub
	if strings.TrimSpace(rawSub) != "" {
		if sub, err = CleanSubfolder(rawSub); err != nil {
			return InspectResult{}, statusErr(http.StatusBadRequest, "%s", err.Error())
		}
	}
	key := fmt.Sprintf("inspect|%s|%s|%s", repo, rev, sub)
	c.mu.Lock()
	c.ensureMapsLocked()
	if memo, ok := c.inspMemo[key]; ok && time.Since(memo.fetchedAt) < InspectCacheTTL {
		res := memo.res
		c.mu.Unlock()
		res.Cached = true
		res.RateLimit = c.SnapshotRateLimit()
		if dir, ok := findInstalledPath(managedRoot, scanDirs, repo, sub); ok {
			res.Installed = true
			res.LocalPath = dir
		}
		return res, nil
	}
	c.mu.Unlock()

	if wait := c.hardCooldownLeft(); wait > 0 {
		return InspectResult{}, statusErr(http.StatusTooManyRequests, "Hugging Face API rate limit reached; try again in %ds", wait)
	}

	val, err := c.doOnce(ctx, key, func() (any, error) {
		data, rl, err := c.fetchConfigBytes(context.Background(), repo, rev, sub)
		if err != nil {
			return nil, err
		}
		res, err := ParseAndCheckAdapterConfig(data)
		if err != nil {
			return nil, statusErr(http.StatusUnprocessableEntity, "%s", err.Error())
		}
		res.Repo = repo
		res.Revision = rev
		res.Subfolder = sub
		res.RateLimit = rl
		c.mu.Lock()
		c.ensureMapsLocked()
		c.inspMemo[key] = cachedInspect{res: res, fetchedAt: time.Now()}
		c.mu.Unlock()
		return res, nil
	})
	if err != nil {
		return InspectResult{}, err
	}
	res := val.(InspectResult)
	if dir, ok := findInstalledPath(managedRoot, scanDirs, repo, sub); ok {
		res.Installed = true
		res.LocalPath = dir
	}
	return res, nil
}

// Download fetches, validates, and atomically installs a PEFT LoRA under managedRoot.
func (c *Client) Download(ctx context.Context, managedRoot string, req DownloadRequest, onProgress func(DownloadProgress)) (LocalEntry, error) {
	if err := ctx.Err(); err != nil {
		return LocalEntry{}, err
	}
	if strings.TrimSpace(managedRoot) == "" {
		return LocalEntry{}, statusErr(http.StatusBadRequest, "managed LoRA root directory is required")
	}
	repo, urlRev, urlSub, err := ResolveHFInput(req.Repo)
	if err != nil {
		return LocalEntry{}, statusErr(http.StatusBadRequest, "%s", err.Error())
	}
	rev := urlRev
	if strings.TrimSpace(req.Revision) != "" {
		if rev, err = CleanRef(req.Revision); err != nil {
			return LocalEntry{}, statusErr(http.StatusBadRequest, "%s", err.Error())
		}
	}
	sub := urlSub
	if strings.TrimSpace(req.Subfolder) != "" {
		if sub, err = CleanSubfolder(req.Subfolder); err != nil {
			return LocalEntry{}, statusErr(http.StatusBadRequest, "%s", err.Error())
		}
	}
	managed := filepath.Clean(managedRoot)
	var destDir string
	if req.DestDir != "" {
		destDir = filepath.Clean(req.DestDir)
		base := filepath.Base(destDir)
		if destDir == managed || filepath.Dir(destDir) != managed || base == "" || base == "." || base == ".." || base == "/" || strings.HasPrefix(base, ".") {
			return LocalEntry{}, statusErr(http.StatusBadRequest, "invalid LoRA destination directory")
		}
	} else {
		_, destDir = ResolveDir(managed, repo, sub)
	}
	if req.InUseCheck != nil {
		if err := req.InUseCheck(destDir); err != nil {
			return LocalEntry{}, err
		}
	}
	if wait := c.hardCooldownLeft(); wait > 0 {
		return LocalEntry{}, statusErr(http.StatusTooManyRequests, "Hugging Face API rate limit reached; try again in %ds", wait)
	}
	if err := os.MkdirAll(managed, 0o755); err != nil {
		return LocalEntry{}, fmt.Errorf("cannot create LoRA directory %s: %w", managed, err)
	}

	report := func(p DownloadProgress) {
		if onProgress != nil {
			onProgress(p)
		}
	}
	report(DownloadProgress{Phase: "config", File: "adapter_config.json"})

	// Resolve ref once before fetching files so CommitSHA, adapter_config.json,
	// and adapter_model.safetensors come from the same immutable commit.
	trackRef := defaultTrackRef(rev)
	fetchRev := rev
	commitSHA := ""
	if info, _, ierr := c.FetchRepoInfo(ctx, repo, rev); ierr == nil && info.SHA != "" {
		commitSHA = info.SHA
		fetchRev = info.SHA
	} else if ierr != nil {
		if ctx.Err() != nil {
			return LocalEntry{}, ctx.Err()
		}
		var se *StatusError
		if errors.As(ierr, &se) && (se.Status == http.StatusTooManyRequests || se.Status == http.StatusUnauthorized || se.Status == http.StatusForbidden) {
			return LocalEntry{}, ierr
		}
		if isHexCommitSHA(rev) {
			commitSHA = strings.ToLower(rev)
		}
	}

	cfgBytes, _, err := c.fetchConfigBytes(ctx, repo, fetchRev, sub)
	if err != nil {
		return LocalEntry{}, err
	}
	insp, err := ParseAndCheckAdapterConfig(cfgBytes)
	if err != nil {
		return LocalEntry{}, statusErr(http.StatusUnprocessableEntity, "%s", err.Error())
	}
	if !insp.Compatible {
		return LocalEntry{}, fmt.Errorf("incompatible LoRA: %s", strings.Join(insp.Reasons, "; "))
	}

	cfgSum := sha256.Sum256(cfgBytes)
	cfgSHA := hex.EncodeToString(cfgSum[:])

	tmpDir, err := os.MkdirTemp(managed, ".tmp-"+filepath.Base(destDir)+"-*")
	if err != nil {
		return LocalEntry{}, fmt.Errorf("cannot create temp directory: %w", err)
	}
	defer os.RemoveAll(tmpDir)

	if err := os.WriteFile(filepath.Join(tmpDir, "adapter_config.json"), cfgBytes, 0o644); err != nil {
		return LocalEntry{}, err
	}

	report(DownloadProgress{Phase: "weights", File: "adapter_model.safetensors"})
	weightsURL := hfResolveURL(c.baseURL(), repo, fetchRev, sub, "adapter_model.safetensors")
	hreq, cancel, err := c.newHFRequest(ctx, weightsURL, 30*time.Minute)
	if err != nil {
		return LocalEntry{}, err
	}
	defer cancel()
	resp, err := c.httpClient().Do(hreq)
	if err != nil {
		if ctx.Err() != nil {
			return LocalEntry{}, ctx.Err()
		}
		return LocalEntry{}, statusErr(http.StatusBadGateway, "failed downloading adapter_model.safetensors")
	}
	defer resp.Body.Close()
	rl := c.recordRateLimit(resp)
	if resp.StatusCode == http.StatusTooManyRequests {
		wait := 60
		if rl.ResetSeconds != nil {
			wait = *rl.ResetSeconds
		}
		return LocalEntry{}, statusErr(http.StatusTooManyRequests, "Hugging Face rate limit reached; try again in %ds", wait)
	}
	if resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden {
		return LocalEntry{}, statusErr(http.StatusForbidden, "repository requires authentication (set HF_TOKEN for gated repos)")
	}
	if resp.StatusCode == http.StatusNotFound {
		return LocalEntry{}, statusErr(http.StatusNotFound, "adapter_model.safetensors not found in %s", repo)
	}
	if resp.StatusCode != http.StatusOK {
		return LocalEntry{}, statusErr(http.StatusBadGateway, "Hugging Face returned HTTP %d for adapter_model.safetensors", resp.StatusCode)
	}
	if resp.ContentLength > WeightsMaxBytes {
		return LocalEntry{}, errors.New("adapter_model.safetensors is larger than the 2 GiB safety limit")
	}
	var total int64
	if resp.ContentLength > 0 {
		total = resp.ContentLength
	}

	partPath := filepath.Join(tmpDir, "adapter_model.safetensors")
	f, err := os.OpenFile(partPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		return LocalEntry{}, err
	}
	buf := make([]byte, 256<<10)
	hWeights := sha256.New()
	var written int64
	for {
		n, rerr := resp.Body.Read(buf)
		if n > 0 {
			written += int64(n)
			if written > WeightsMaxBytes {
				_ = f.Close()
				return LocalEntry{}, errors.New("adapter_model.safetensors exceeded 2 GiB safety limit")
			}
			if _, werr := f.Write(buf[:n]); werr != nil {
				_ = f.Close()
				return LocalEntry{}, werr
			}
			_, _ = hWeights.Write(buf[:n])
			report(DownloadProgress{Phase: "weights", File: "adapter_model.safetensors", Bytes: written, Total: total})
		}
		if rerr == io.EOF {
			break
		}
		if rerr != nil {
			_ = f.Close()
			if ctx.Err() != nil {
				return LocalEntry{}, ctx.Err()
			}
			return LocalEntry{}, fmt.Errorf("download interrupted: %w", rerr)
		}
	}
	if err := f.Close(); err != nil {
		return LocalEntry{}, err
	}
	if err := ctx.Err(); err != nil {
		return LocalEntry{}, err
	}
	if err := CheckSafetensorsHeader(partPath); err != nil {
		return LocalEntry{}, err
	}

	report(DownloadProgress{Phase: "finalizing", Bytes: written, Total: total})
	weightsSHA := hex.EncodeToString(hWeights.Sum(nil))
	metaBytes, err := json.MarshalIndent(Meta{
		Repo:          repo,
		Revision:      rev,
		TrackRef:      trackRef,
		CommitSHA:     commitSHA,
		ConfigSHA256:  cfgSHA,
		WeightsSHA256: weightsSHA,
		WeightsSize:   written,
		Subfolder:     sub,
		DownloadedAt:  time.Now().UTC().Format(time.RFC3339),
	}, "", "  ")
	if err != nil {
		return LocalEntry{}, fmt.Errorf("cannot encode LoRA metadata: %w", err)
	}
	if err := os.WriteFile(filepath.Join(tmpDir, MetaFile), metaBytes, 0o644); err != nil {
		return LocalEntry{}, fmt.Errorf("cannot write %s: %w", MetaFile, err)
	}
	if err := os.Chmod(tmpDir, 0o755); err != nil {
		return LocalEntry{}, err
	}
	backupDir := ""
	swap := func() error {
		if req.InUseCheck != nil {
			if err := req.InUseCheck(destDir); err != nil {
				return err
			}
		}
		if fi, err := os.Lstat(destDir); err == nil {
			if !fi.IsDir() {
				return statusErr(http.StatusConflict, "existing LoRA path is not a directory (refusing to follow symlink)")
			}
			if req.DestDir != "" {
				if !DirMatchesStrict(destDir, repo, sub) {
					return statusErr(http.StatusConflict, "existing LoRA directory is missing valid metadata or belongs to a different repository/subfolder")
				}
			} else if !DirMatches(destDir, repo, sub) {
				return statusErr(http.StatusConflict, "existing LoRA directory belongs to a different repository or subfolder")
			}
		} else if !errors.Is(err, os.ErrNotExist) {
			return fmt.Errorf("cannot inspect destination directory: %w", err)
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		if _, err := os.Lstat(destDir); err == nil {
			backupDir = filepath.Join(managed, "."+filepath.Base(destDir)+".old-"+strconv.FormatInt(time.Now().UnixNano(), 36))
			if err := os.Rename(destDir, backupDir); err != nil {
				backupDir = ""
				return fmt.Errorf("cannot replace existing LoRA directory: %w", err)
			}
		}
		if err := os.Rename(tmpDir, destDir); err != nil {
			if backupDir != "" {
				_ = os.Rename(backupDir, destDir)
				backupDir = ""
			}
			return err
		}
		return nil
	}
	var swapErr error
	if req.WithLock != nil {
		swapErr = req.WithLock(swap)
	} else {
		swapErr = swap()
	}
	if swapErr != nil {
		return LocalEntry{}, swapErr
	}
	if backupDir != "" {
		_ = os.RemoveAll(backupDir)
	}

	entry, ok := buildLocalEntry(destDir, managed, nil)
	if !ok {
		return LocalEntry{}, fmt.Errorf("installed LoRA missing expected files in %s", destDir)
	}
	return entry, nil
}

func dirTotalBytes(dir string) int64 {
	var total int64
	_ = filepath.WalkDir(dir, func(_ string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return nil
		}
		if fi, err := d.Info(); err == nil {
			total += fi.Size()
		}
		return nil
	})
	return total
}

func buildLocalEntry(dir, cleanManaged string, inUseFn func(dir string) []string) (LocalEntry, bool) {
	clean := filepath.Clean(dir)
	if !HasFiles(clean) {
		return LocalEntry{}, false
	}
	cfgPath := filepath.Join(clean, "adapter_config.json")
	cfgInfo, err := os.Stat(cfgPath)
	if err != nil || cfgInfo.IsDir() {
		return LocalEntry{}, false
	}
	managed := cleanManaged != "" && strings.HasPrefix(clean, cleanManaged+string(filepath.Separator))
	var inUse []string
	if inUseFn != nil {
		inUse = inUseFn(clean)
	}
	displayName := filepath.Base(clean)
	if !managed {
		switch strings.ToLower(displayName) {
		case "peft", "lora", "loras", "adapter", "adapters", "weights", "checkpoint", "checkpoints":
			parent := filepath.Base(filepath.Dir(clean))
			if parent != "" && parent != "." && parent != string(filepath.Separator) {
				displayName = parent + "/" + displayName
			}
		}
	}
	entry := LocalEntry{
		Name:      displayName,
		Dir:       filepath.Base(clean),
		Path:      clean,
		SizeBytes: dirTotalBytes(clean),
		Managed:   managed,
		Deletable: managed && filepath.Dir(clean) == cleanManaged,
		InUse:     inUse,
	}
	if metaBytes, err := os.ReadFile(filepath.Join(clean, MetaFile)); err == nil {
		var m Meta
		if json.Unmarshal(metaBytes, &m) == nil {
			entry.Repo = m.Repo
			entry.Revision = m.Revision
			entry.TrackRef = m.TrackRef
			entry.CommitSHA = m.CommitSHA
			entry.WeightsSHA256 = m.WeightsSHA256
			entry.Subfolder = m.Subfolder
			if entry.CommitSHA == "" && isHexCommitSHA(m.Revision) {
				entry.CommitSHA = strings.ToLower(m.Revision)
			}
			if entry.TrackRef == "" && m.Repo != "" {
				entry.TrackRef = defaultTrackRef(m.Revision)
			}
			if m.Repo != "" {
				if m.Subfolder != "" {
					entry.Name = m.Repo + " / " + m.Subfolder
				} else {
					entry.Name = m.Repo
				}
			}
		}
	}
	if cfgInfo.Size() <= ConfigMaxBytes {
		if cfgData, err := os.ReadFile(cfgPath); err == nil {
			if insp, err := ParseAndCheckAdapterConfig(cfgData); err == nil {
				entry.PeftType = insp.PeftType
				entry.BaseModel = insp.BaseModel
				entry.Rank = insp.Rank
				entry.Alpha = insp.Alpha
				entry.TargetModules = insp.TargetModules
				entry.Compatible = insp.Compatible
				entry.Reasons = insp.Reasons
			} else {
				entry.Reasons = []string{err.Error()}
			}
		}
	} else {
		entry.Reasons = []string{"adapter_config.json exceeds 4 MiB"}
	}
	return entry, true
}

// ListLocal scans managedRoot (direct non-hidden subdirectories) and scanDirs,
// returning deduplicated LoRA entries sorted with managed directories first.
func ListLocal(scanDirs []string, managedRoot string, inUseFn func(dir string) []string) []LocalEntry {
	cleanManaged := ""
	if strings.TrimSpace(managedRoot) != "" {
		cleanManaged = filepath.Clean(managedRoot)
	}
	seen := make(map[string]bool)
	entries := make([]LocalEntry, 0)
	addDir := func(dir string) {
		clean := filepath.Clean(dir)
		if seen[clean] {
			return
		}
		seen[clean] = true
		if entry, ok := buildLocalEntry(clean, cleanManaged, inUseFn); ok {
			entries = append(entries, entry)
		}
	}
	if cleanManaged != "" {
		if list, err := os.ReadDir(cleanManaged); err == nil {
			for _, de := range list {
				if de.IsDir() && !strings.HasPrefix(de.Name(), ".") {
					addDir(filepath.Join(cleanManaged, de.Name()))
				}
			}
		}
	}
	for _, item := range scanDirs {
		if item != "" && item != "off" {
			addDir(item)
		}
	}
	slices.SortFunc(entries, func(x, y LocalEntry) int {
		if x.Managed != y.Managed {
			if x.Managed {
				return -1
			}
			return 1
		}
		return strings.Compare(strings.ToLower(x.Name), strings.ToLower(y.Name))
	})
	return entries
}

// DeleteLocal removes a managed LoRA directory after path-safety and in-use checks.
func DeleteLocal(managedRoot, dirName string, inUseFn func(dir string) []string) error {
	if dirName == "" || dirName == "." || dirName == ".." || strings.HasPrefix(dirName, ".") || strings.ContainsAny(dirName, `/\`) {
		return statusErr(http.StatusBadRequest, "invalid LoRA directory name %q", dirName)
	}
	if strings.TrimSpace(managedRoot) == "" {
		return statusErr(http.StatusBadRequest, "managed LoRA root directory is required")
	}
	managed := filepath.Clean(managedRoot)
	target := filepath.Join(managed, dirName)
	if filepath.Dir(target) != managed {
		return statusErr(http.StatusForbidden, "refusing to delete LoRA outside %s", managed)
	}
	info, err := os.Lstat(target)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return statusErr(http.StatusNotFound, "LoRA directory not found: %s", dirName)
		}
		return err
	}
	if !info.IsDir() {
		return statusErr(http.StatusBadRequest, "LoRA path is not a directory")
	}
	if inUseFn != nil {
		if users := inUseFn(target); len(users) > 0 {
			return statusErr(http.StatusConflict, "%s is currently using this LoRA; stop the engine first", users[0])
		}
	}
	return os.RemoveAll(target)
}
