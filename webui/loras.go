// Hugging Face PEFT LoRA discovery, lazy compatibility checks, downloads, and local listing.
//
// Design constraints:
//   - Zero automatic outbound requests on page load.
//   - Search costs 1 HF API request (2 when "include derivatives" is enabled), cached 10 min with singleflight.
//   - Never fan out adapter_config.json fetches across search results; inspect happens lazily on click.
//   - Respect HF RateLimit / Retry-After headers and fail closed without retry loops on 429.
//   - Write/delete ONLY inside <default modelsDir>/loras/ (editable scan_dirs remain read-only).
package main

import (
	"bytes"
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
	"time"
	"unicode/utf8"
)

const (
	loraSubdir          = "loras"
	loraConfigMaxBytes  = 4 << 20    // 4 MiB, matches serve/lm_head_lora.cpp
	loraWeightsMaxBytes = 2 << 30    // 2 GiB safety cap per adapter_model.safetensors
	loraHeaderMaxBytes  = 128 << 20  // 128 MiB safetensors JSON header cap
	loraSearchCacheTTL  = 10 * time.Minute
	loraInspectCacheTTL = 15 * time.Minute
	loraMaxRank         = 256
	loraRateLowMark     = 20
	loraMetaFile        = ".faf-lora.json"
	loraMaxDirNameLen   = 220
)

var (
	loraRefRE     = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}$`)
	loraSubPathRE = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._/-]{0,191}$`)
	loraRateRemRE = regexp.MustCompile(`(?i)\br=(\d+)`)
	loraRateSecRE = regexp.MustCompile(`(?i)\bt=(\d+)`)
	loraRatePolRE = regexp.MustCompile(`(?i)\bq=(\d+)`)
)

type loraArchDefaults struct {
	Base  string `json:"base"`
	Query string `json:"query"`
}

var defaultLoraArchMap = map[string]loraArchDefaults{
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

type hfRateLimit struct {
	Remaining    *int  `json:"remaining,omitempty"`
	Quota        *int  `json:"quota,omitempty"`
	ResetSeconds *int  `json:"reset_seconds,omitempty"`
	Limited      bool  `json:"limited,omitempty"`
	UpdatedAt    int64 `json:"updated_at,omitempty"`
}

type loraSearchItem struct {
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

type loraSearchResponse struct {
	Items        []loraSearchItem `json:"items"`
	Cached       bool             `json:"cached"`
	RequestsUsed int              `json:"requests_used"`
	RateLimit    hfRateLimit      `json:"rate_limit"`
	Warning      string           `json:"warning,omitempty"`
}

type loraInspectResult struct {
	Repo          string      `json:"repo"`
	Revision      string      `json:"revision"`
	Subfolder     string      `json:"subfolder,omitempty"`
	PeftType      string      `json:"peft_type,omitempty"`
	BaseModel     string      `json:"base_model,omitempty"`
	Rank          int         `json:"rank,omitempty"`
	Alpha         float64     `json:"alpha,omitempty"`
	UseRSLoRA     bool        `json:"use_rslora,omitempty"`
	Bias          string      `json:"bias,omitempty"`
	TargetModules []string    `json:"target_modules,omitempty"`
	TargetKind    string      `json:"target_kind,omitempty"` // "list", "regex", "all-linear"
	Compatible    bool        `json:"compatible"`
	Reasons       []string    `json:"reasons,omitempty"`
	Installed     bool        `json:"installed"`
	LocalPath     string      `json:"local_path,omitempty"`
	Cached        bool        `json:"cached,omitempty"`
	RateLimit     hfRateLimit `json:"rate_limit"`
}

type localLoraEntry struct {
	Name          string   `json:"name"`
	Dir           string   `json:"dir"`
	Path          string   `json:"path"`
	Repo          string   `json:"repo,omitempty"`
	Revision      string   `json:"revision,omitempty"`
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

type loraMeta struct {
	Repo         string `json:"repo"`
	Revision     string `json:"revision"`
	Subfolder    string `json:"subfolder,omitempty"`
	DownloadedAt string `json:"downloaded_at"`
}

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
	Bytes     int64  `json:"bytes"`
	Total     int64  `json:"total"`
	Error     string `json:"error,omitempty"`
}

type loraDownloadRequest struct {
	Repo      string `json:"repo"`
	Revision  string `json:"revision"`
	Subfolder string `json:"subfolder"`
}

type cachedLoraSearch struct {
	resp      loraSearchResponse
	fetchedAt time.Time
}

type cachedLoraInspect struct {
	res       loraInspectResult
	fetchedAt time.Time
}

type inflightCall struct {
	done chan struct{}
	val  any
	err  error
}

type loraManager struct {
	client     http.Client
	hfBase     string
	mu         sync.Mutex
	searchMemo map[string]cachedLoraSearch
	inspMemo   map[string]cachedLoraInspect
	inflight   map[string]*inflightCall
	rateLimit  hfRateLimit
	resetAt    time.Time
	hardUntil  time.Time
	job        loraDownloadJob
	cancel     context.CancelFunc
}

func (a *app) initLoras() {
	lm := &a.loras
	lm.searchMemo = make(map[string]cachedLoraSearch)
	lm.inspMemo = make(map[string]cachedLoraInspect)
	lm.inflight = make(map[string]*inflightCall)
	lm.client = http.Client{
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			if len(via) >= 10 {
				return errors.New("too many redirects")
			}
			if lm.hfBase == "" && req.URL.Scheme != "https" {
				return errors.New("refusing non-HTTPS redirect")
			}
			// Never leak HF_TOKEN to third-party CDN/Xet storage hosts or across scheme downgrades.
			if len(via) > 0 && (!strings.EqualFold(req.URL.Host, via[0].URL.Host) || !strings.EqualFold(req.URL.Scheme, via[0].URL.Scheme)) {
				req.Header.Del("Authorization")
			}
			return nil
		},
	}
	a.sweepOrphanLoraDirs()
}

func (lm *loraManager) baseURL() string {
	if lm.hfBase != "" {
		return strings.TrimRight(lm.hfBase, "/")
	}
	return defaultHFBase
}

func (lm *loraManager) managedRoot(a *app) string {
	return filepath.Join(filepath.Clean(a.defaultScanDirs()[0]), loraSubdir)
}

func (lm *loraManager) recordRateLimit(resp *http.Response) hfRateLimit {
	lm.mu.Lock()
	defer lm.mu.Unlock()
	now := time.Now()
	rl := lm.rateLimit
	hasRLHeader := false
	gotReset := false
	rlResetSecs := 0
	if h := resp.Header.Get("RateLimit"); h != "" {
		hasRLHeader = true
		if m := loraRateRemRE.FindStringSubmatch(h); m != nil {
			if v, err := strconv.Atoi(m[1]); err == nil {
				rl.Remaining = &v
			}
		}
		if m := loraRateSecRE.FindStringSubmatch(h); m != nil {
			if v, err := strconv.Atoi(m[1]); err == nil {
				rlResetSecs = v
				rl.ResetSeconds = &v
				gotReset = true
			}
		}
	}
	if h := resp.Header.Get("RateLimit-Policy"); h != "" {
		if m := loraRatePolRE.FindStringSubmatch(h); m != nil {
			if v, err := strconv.Atoi(m[1]); err == nil {
				rl.Quota = &v
			}
		}
	}
	const maxCooldownSecs = 24 * 3600
	clampReset := func(secs int) int {
		if secs < 0 {
			return 0
		}
		if secs > maxCooldownSecs {
			return maxCooldownSecs
		}
		return secs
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
		reset := now.Add(time.Duration(rlResetSecs) * time.Second)
		if reset.After(lm.resetAt) {
			lm.resetAt = reset
		}
		if rlResetSecs > 0 {
			if reset.After(lm.hardUntil) {
				lm.hardUntil = reset
			}
		}
	} else if hasRLHeader {
		rl.Limited = rl.Remaining != nil && *rl.Remaining <= loraRateLowMark
		if !gotReset {
			if rl.Limited {
				v := 60
				rlResetSecs = v
				rl.ResetSeconds = &v
				lm.resetAt = now.Add(time.Duration(v) * time.Second)
			} else {
				rl.ResetSeconds = nil
				lm.resetAt = time.Time{}
			}
		} else {
			rlResetSecs = clampReset(rlResetSecs)
			rl.ResetSeconds = &rlResetSecs
			lm.resetAt = now.Add(time.Duration(rlResetSecs) * time.Second)
		}
		rl.UpdatedAt = now.Unix()
	}
	lm.rateLimit = rl
	return rl
}

func (lm *loraManager) snapshotRateLimit() hfRateLimit {
	lm.mu.Lock()
	defer lm.mu.Unlock()
	rl := lm.rateLimit
	if !lm.resetAt.IsZero() {
		rem := time.Until(lm.resetAt)
		if rem <= 0 {
			rl.Limited = false
			rl.Remaining = nil
			rl.ResetSeconds = nil
		} else {
			left := int(math.Ceil(rem.Seconds()))
			rl.ResetSeconds = &left
		}
	}
	return rl
}

// hardCooldownLeft returns remaining seconds for an active HTTP 429 cooldown (0 if none).
func (lm *loraManager) hardCooldownLeft() int {
	lm.mu.Lock()
	defer lm.mu.Unlock()
	rem := time.Until(lm.hardUntil)
	if rem <= 0 {
		return 0
	}
	return int(math.Ceil(rem.Seconds()))
}

func (lm *loraManager) newHFRequest(ctx context.Context, rawURL string, timeout time.Duration) (*http.Request, context.CancelFunc, error) {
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

// singleflight deduplicates concurrent identical outbound requests.
func (lm *loraManager) doOnce(key string, fn func() (any, error)) (any, error) {
	lm.mu.Lock()
	if c, ok := lm.inflight[key]; ok {
		lm.mu.Unlock()
		<-c.done
		return c.val, c.err
	}
	c := &inflightCall{done: make(chan struct{})}
	lm.inflight[key] = c
	lm.mu.Unlock()

	panicked := true
	defer func() {
		if panicked {
			c.err = errors.New("request aborted unexpectedly")
		}
		lm.mu.Lock()
		delete(lm.inflight, key)
		close(c.done)
		lm.mu.Unlock()
	}()

	c.val, c.err = fn()
	panicked = false
	return c.val, c.err
}

func cleanLoraRef(ref string) (string, error) {
	ref = strings.TrimSpace(ref)
	if ref == "" {
		return "main", nil
	}
	if !loraRefRE.MatchString(ref) || strings.Contains(ref, "..") || strings.HasPrefix(ref, "/") || strings.HasSuffix(ref, "/") || strings.Contains(ref, "//") {
		return "", fmt.Errorf("invalid revision %q", ref)
	}
	return ref, nil
}

func cleanLoraSubfolder(sub string) (string, error) {
	sub = strings.Trim(strings.TrimSpace(sub), "/")
	if sub == "" {
		return "", nil
	}
	if !loraSubPathRE.MatchString(sub) || strings.Contains(sub, "..") || strings.Contains(sub, "//") {
		return "", fmt.Errorf("invalid subfolder %q", sub)
	}
	for _, seg := range strings.Split(sub, "/") {
		if seg == "" || seg == "." || seg == ".." || strings.HasPrefix(seg, ".") {
			return "", fmt.Errorf("invalid subfolder segment %q", seg)
		}
	}
	return sub, nil
}

func shortHex8(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:4])
}

func disambiguateLoraDir(base, repo, subfolder string) string {
	suffix := "-" + shortHex8(strings.ToLower(repo)+"\x00"+subfolder)
	maxBase := loraMaxDirNameLen - len(suffix)
	if len(base) > maxBase {
		base = base[:maxBase]
	}
	return base + suffix
}

func loraDirName(repo, subfolder string) string {
	base := repoDirName(repo)
	if base == "" {
		base = strings.ReplaceAll(repo, "/", "__")
	}
	name := base
	if subfolder != "" {
		name = base + "__" + strings.ReplaceAll(subfolder, "/", "__")
	}
	if len(name) > loraMaxDirNameLen || strings.Contains(subfolder, "__") {
		return disambiguateLoraDir(name, repo, subfolder)
	}
	return name
}

func loraDirMatches(dir, repo, subfolder string) bool {
	metaBytes, err := os.ReadFile(filepath.Join(dir, loraMetaFile))
	if err != nil {
		return true
	}
	var m loraMeta
	if json.Unmarshal(metaBytes, &m) != nil {
		return true
	}
	if m.Repo == "" && m.Subfolder == "" {
		return true
	}
	return strings.EqualFold(m.Repo, repo) && m.Subfolder == subfolder
}

func resolveLoraDir(managedRoot, repo, subfolder string) (dirName, destDir string) {
	dirName = loraDirName(repo, subfolder)
	destDir = filepath.Join(managedRoot, dirName)
	if !loraDirMatches(destDir, repo, subfolder) {
		dirName = disambiguateLoraDir(dirName, repo, subfolder)
		destDir = filepath.Join(managedRoot, dirName)
	}
	return dirName, destDir
}

func normalizeLoraPath(p string) string {
	clean := filepath.Clean(p)
	base := filepath.Base(clean)
	if base == "adapter_config.json" || base == "adapter_model.safetensors" {
		return filepath.Dir(clean)
	}
	return clean
}

// resolveHFRepoInput accepts either "owner/repo" or a full huggingface.co URL.
func resolveHFRepoInput(raw string) (repo, rev, sub string, err error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return "", "", "", errors.New("expected owner/repo or a Hugging Face URL")
	}
	if strings.HasPrefix(raw, "https://") || strings.HasPrefix(raw, "http://") {
		u, uerr := url.Parse(raw)
		if uerr != nil {
			return "", "", "", errors.New("invalid URL")
		}
		host := strings.ToLower(u.Host)
		if host != "huggingface.co" && host != "www.huggingface.co" && host != "hf.co" {
			return "", "", "", errors.New("URL must point to huggingface.co")
		}
		segs := strings.Split(strings.Trim(u.Path, "/"), "/")
		if len(segs) < 2 {
			return "", "", "", errors.New("Hugging Face URL must include owner/repo")
		}
		repo = segs[0] + "/" + segs[1]
		if !validHFRepo(repo) {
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
		if rev, err = cleanLoraRef(rev); err != nil {
			return "", "", "", err
		}
		if sub, err = cleanLoraSubfolder(sub); err != nil {
			return "", "", "", err
		}
		return repo, rev, sub, nil
	}
	if !validHFRepo(raw) {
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
	// Strip shared_expert(s) occurrences before checking for bare "experts.".
	s = strings.ReplaceAll(s, "shared_experts.", "")
	s = strings.ReplaceAll(s, "shared_expert.", "")
	return strings.Contains(s, "experts.")
}

// isRegexTargetPattern mirrors serve/lm_head_lora.cpp is_regex_target_pattern().
func isRegexTargetPattern(s string) bool {
	return s == "all-linear" || strings.ContainsAny(s, "*?()[]|^$\\+")
}

// allowedLoraTargetNames mirrors serve/lm_head_lora.cpp kAllowedTargetNames (plus mlp.down_proj).
var allowedLoraTargetNames = map[string]bool{
	"lm_head":                         true,
	"output":                          true,
	"q_proj":                          true,
	"k_proj":                          true,
	"v_proj":                          true,
	"o_proj":                          true,
	"index_qk_proj":                   true,
	"in_proj_qkv":                     true,
	"in_proj_z":                       true,
	"in_proj_b":                       true,
	"in_proj_a":                       true,
	"out_proj":                        true,
	"gate_proj":                       true,
	"up_proj":                         true,
	"down_proj":                       true,
	"self_attn.q_proj":                true,
	"self_attn.k_proj":                true,
	"self_attn.v_proj":                true,
	"self_attn.o_proj":                true,
	"self_attn.in_proj_qkv":           true,
	"self_attn.in_proj_z":             true,
	"self_attn.out_proj":              true,
	"linear_attn.in_proj_qkv":         true,
	"linear_attn.in_proj_z":           true,
	"linear_attn.in_proj_b":           true,
	"linear_attn.in_proj_a":           true,
	"linear_attn.out_proj":            true,
	"mlp.shared_expert.gate_proj":     true,
	"mlp.shared_expert.up_proj":       true,
	"mlp.shared_expert.down_proj":     true,
	"wq":                              true,
	"wk":                              true,
	"wv":                              true,
	"wo_gate":                         true,
	"wo":                              true,
	"wq_b":                            true,
	"w1":                              true,
	"w2":                              true,
	"shared_experts.w1":               true,
	"shared_experts.w2":               true,
	"shared_experts.up_proj":          true,
	"shared_experts.down_proj":        true,
	"mlp.shared_experts.w1":           true,
	"mlp.shared_experts.w2":           true,
	"mlp.shared_experts.up_proj":      true,
	"mlp.shared_experts.down_proj":    true,
	"routed_expert_down_proj":         true,
	"routed_expert_up_proj":           true,
	"mlp.routed_expert_down_proj":     true,
	"mlp.routed_expert_up_proj":       true,
	"mlp.w1":                          true,
	"mlp.w2":                          true,
	"mlp.up_proj":                     true,
	"mlp.down_proj":                   true,
	"fc1_latent_proj":                 true,
	"fc2_latent_proj":                 true,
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
	"mlp.shared_expert.gate_proj":     true,
	"mlp.shared_expert.up_proj":       true,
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

func isAllowedLoraTargetName(name string) bool {
	if allowedLoraTargetNames[name] || parseBaseModulePath(name) {
		return true
	}
	i := 0
	for i < len(name) && name[i] >= '0' && name[i] <= '9' {
		i++
	}
	if i > 0 && i < len(name) && name[i] == '.' && parseBaseModulePath("layers."+name) {
		return true
	}
	return false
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

func validateStrictJSON(data []byte, maxDepth int) error {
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

// parseAndCheckAdapterConfig mirrors serve/lm_head_lora.cpp fail-closed rules for preview.
func parseAndCheckAdapterConfig(data []byte) (loraInspectResult, error) {
	if len(data) > loraConfigMaxBytes {
		return loraInspectResult{}, errors.New("adapter_config.json exceeds 4 MiB")
	}
	if err := validateStrictJSON(data, 64); err != nil {
		return loraInspectResult{}, fmt.Errorf("invalid adapter_config.json: %w", err)
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return loraInspectResult{}, fmt.Errorf("invalid adapter_config.json: %w", err)
	}
	if raw == nil {
		return loraInspectResult{}, errors.New("invalid adapter_config.json: expected a JSON object")
	}
	var res loraInspectResult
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
		if strings.TrimSpace(string(b)) == "null" || json.Unmarshal(b, &r) != nil || r < 1 || r > loraMaxRank {
			reject(fmt.Sprintf("rank r must be an integer in [1, %d]", loraMaxRank))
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
				} else if !isAllowedLoraTargetName(s) {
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
				if !isAllowedLoraTargetName(t) {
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

// findPeftSubfolders inspects HF siblings list for matching (adapter_config.json, adapter_model.safetensors) pairs.
// Empty string "" represents the repository root.
func findPeftSubfolders(sibs []struct {
	RFilename string `json:"rfilename"`
}) []string {
	cfgs := make(map[string]bool)
	sts := make(map[string]bool)
	for _, s := range sibs {
		name := strings.TrimSpace(s.RFilename)
		if name == "adapter_config.json" {
			cfgs[""] = true
		} else if strings.HasSuffix(name, "/adapter_config.json") {
			sub := strings.TrimSuffix(name, "/adapter_config.json")
			if clean, err := cleanLoraSubfolder(sub); err == nil {
				cfgs[clean] = true
			}
		} else if name == "adapter_model.safetensors" {
			sts[""] = true
		} else if strings.HasSuffix(name, "/adapter_model.safetensors") {
			sub := strings.TrimSuffix(name, "/adapter_model.safetensors")
			if clean, err := cleanLoraSubfolder(sub); err == nil {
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

func (a *app) fetchHFSearchPage(ctx context.Context, q url.Values, source string) ([]loraSearchItem, hfRateLimit, error) {
	addSearchExpandParams(q)
	reqURL := a.loras.baseURL() + "/api/models?" + q.Encode()
	req, cancel, err := a.loras.newHFRequest(ctx, reqURL, 15*time.Second)
	if err != nil {
		return nil, a.loras.snapshotRateLimit(), err
	}
	defer cancel()
	req.Header.Set("Accept", "application/json")
	resp, err := a.loras.client.Do(req)
	if err != nil {
		return nil, a.loras.snapshotRateLimit(), fail(http.StatusBadGateway, "cannot reach Hugging Face API")
	}
	defer resp.Body.Close()
	rl := a.loras.recordRateLimit(resp)
	if resp.StatusCode == http.StatusTooManyRequests {
		wait := 60
		if rl.ResetSeconds != nil {
			wait = *rl.ResetSeconds
		}
		return nil, rl, fail(http.StatusTooManyRequests, "Hugging Face API rate limit reached; try again in %ds", wait)
	}
	if resp.StatusCode != http.StatusOK {
		return nil, rl, fail(http.StatusBadGateway, "Hugging Face API returned HTTP %d", resp.StatusCode)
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
		return nil, rl, fail(http.StatusBadGateway, "invalid response from Hugging Face API")
	}
	out := make([]loraSearchItem, 0, len(raw))
	for _, it := range raw {
		if it.Private || !validHFRepo(it.ID) {
			continue
		}
		pairs := findPeftSubfolders(it.Siblings)
		if len(pairs) == 0 {
			// Drop GGUF-only, MLX-only, legacy pickle, or empty repos without spending extra API calls.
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
		item := loraSearchItem{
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

func hasLoraFiles(dir string) bool {
	cfgInfo, err := os.Stat(filepath.Join(dir, "adapter_config.json"))
	if err != nil || cfgInfo.IsDir() {
		return false
	}
	stInfo, err := os.Stat(filepath.Join(dir, "adapter_model.safetensors"))
	return err == nil && !stInfo.IsDir()
}

func isOrphanLoraTempName(name string) bool {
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
	managed := filepath.Clean(a.loras.managedRoot(a))
	entries, err := os.ReadDir(managed)
	if err != nil {
		return
	}
	for _, de := range entries {
		name := de.Name()
		if !isOrphanLoraTempName(name) {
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

func (a *app) annotateInstalled(items []loraSearchItem) {
	managed := a.loras.managedRoot(a)
	for i := range items {
		_, dir := resolveLoraDir(managed, items[i].ID, items[i].Subfolder)
		if hasLoraFiles(dir) {
			items[i].Installed = true
			items[i].LocalPath = dir
		}
	}
}

func (a *app) searchHFLoras(ctx context.Context, base, query, sortBy string, includeDeriv bool, limit int) (loraSearchResponse, error) {
	base = strings.TrimSpace(base)
	query = strings.TrimSpace(query)
	if base != "" && !validHFRepo(base) {
		return loraSearchResponse{}, fail(http.StatusBadRequest, "invalid base model repo %q (expected owner/repo)", base)
	}
	if base == "" && query == "" {
		return loraSearchResponse{}, fail(http.StatusBadRequest, "provide a base model repo or search query")
	}
	switch sortBy {
	case "", "downloads":
		sortBy = "downloads"
	case "likes", "lastModified":
	default:
		return loraSearchResponse{}, fail(http.StatusBadRequest, "sort must be downloads, likes, or lastModified")
	}
	if limit <= 0 {
		limit = 50
	}
	if limit > 100 {
		limit = 100
	}
	key := fmt.Sprintf("search-v2|%s|%s|%s|%t|%d", base, strings.ToLower(query), sortBy, includeDeriv, limit)

	a.loras.mu.Lock()
	if memo, ok := a.loras.searchMemo[key]; ok && time.Since(memo.fetchedAt) < loraSearchCacheTTL {
		resp := memo.resp
		resp.Cached = true
		resp.RequestsUsed = 0
		items := slices.Clone(resp.Items)
		a.loras.mu.Unlock()
		a.annotateInstalled(items)
		resp.Items = items
		resp.RateLimit = a.loras.snapshotRateLimit()
		return resp, nil
	}
	a.loras.mu.Unlock()

	if wait := a.loras.hardCooldownLeft(); wait > 0 {
		return loraSearchResponse{}, fail(http.StatusTooManyRequests, "Hugging Face API rate limit reached; try again in %ds", wait)
	}
	if rl := a.loras.snapshotRateLimit(); rl.Limited {
		wait := 60
		if rl.ResetSeconds != nil {
			wait = *rl.ResetSeconds
		}
		return loraSearchResponse{}, fail(http.StatusTooManyRequests, "Hugging Face API budget low; cooling down for %ds", wait)
	}

	val, err := a.loras.doOnce(key, func() (any, error) {
		seen := make(map[string]bool)
		var merged []loraSearchItem
		used := 0
		var lastRL hfRateLimit
		var warning string

		add := func(list []loraSearchItem) {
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
			items, rl, err := a.fetchHFSearchPage(context.Background(), q, "base")
			used++
			lastRL = rl
			if err != nil {
				return nil, err
			}
			add(items)
		}

		if (includeDeriv || base == "") && query != "" {
			if lastRL.Limited {
				warning = "Skipping derivative search because Hugging Face rate-limit budget is low."
			} else {
				q := url.Values{}
				q.Set("filter", "lora")
				q.Set("search", query)
				q.Set("sort", sortBy)
				q.Set("direction", "-1")
				q.Set("limit", strconv.Itoa(limit))
				items, rl, err := a.fetchHFSearchPage(context.Background(), q, "derivative")
				used++
				lastRL = rl
				if err != nil {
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
			slices.SortFunc(merged, func(x, y loraSearchItem) int {
				if x.Likes != y.Likes {
					return int(y.Likes - x.Likes)
				}
				return int(y.Downloads - x.Downloads)
			})
		case "lastModified":
			slices.SortFunc(merged, func(x, y loraSearchItem) int {
				return strings.Compare(y.LastModified, x.LastModified)
			})
		default:
			slices.SortFunc(merged, func(x, y loraSearchItem) int {
				if x.Downloads != y.Downloads {
					return int(y.Downloads - x.Downloads)
				}
				return int(y.Likes - x.Likes)
			})
		}

		res := loraSearchResponse{
			Items:        merged,
			RequestsUsed: used,
			RateLimit:    lastRL,
			Warning:      warning,
		}
		a.loras.mu.Lock()
		a.loras.searchMemo[key] = cachedLoraSearch{resp: res, fetchedAt: time.Now()}
		a.loras.mu.Unlock()
		return res, nil
	})
	if err != nil {
		return loraSearchResponse{}, err
	}
	res := val.(loraSearchResponse)
	items := slices.Clone(res.Items)
	a.annotateInstalled(items)
	res.Items = items
	return res, nil
}

func (a *app) fetchLoraConfigBytes(ctx context.Context, repo, rev, subfolder string) ([]byte, hfRateLimit, error) {
	rawURL := hfResolveURL(a.loras.baseURL(), repo, rev, subfolder, "adapter_config.json")
	req, cancel, err := a.loras.newHFRequest(ctx, rawURL, 20*time.Second)
	if err != nil {
		return nil, a.loras.snapshotRateLimit(), err
	}
	defer cancel()
	resp, err := a.loras.client.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return nil, a.loras.snapshotRateLimit(), ctx.Err()
		}
		return nil, a.loras.snapshotRateLimit(), fail(http.StatusBadGateway, "cannot reach Hugging Face to read adapter_config.json")
	}
	defer resp.Body.Close()
	rl := a.loras.recordRateLimit(resp)
	if resp.StatusCode == http.StatusTooManyRequests {
		wait := 60
		if rl.ResetSeconds != nil {
			wait = *rl.ResetSeconds
		}
		return nil, rl, fail(http.StatusTooManyRequests, "Hugging Face rate limit reached; try again in %ds", wait)
	}
	if resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden {
		return nil, rl, fail(http.StatusForbidden, "repository requires authentication (set HF_TOKEN for gated repos)")
	}
	if resp.StatusCode == http.StatusNotFound {
		return nil, rl, fail(http.StatusNotFound, "adapter_config.json not found in %s (check revision or subfolder)", repo)
	}
	if resp.StatusCode != http.StatusOK {
		return nil, rl, fail(http.StatusBadGateway, "Hugging Face returned HTTP %d for adapter_config.json", resp.StatusCode)
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, loraConfigMaxBytes+1))
	if err != nil {
		if ctx.Err() != nil {
			return nil, rl, ctx.Err()
		}
		return nil, rl, fail(http.StatusBadGateway, "failed reading adapter_config.json")
	}
	if len(data) > loraConfigMaxBytes {
		return nil, rl, fail(http.StatusBadGateway, "adapter_config.json exceeds 4 MiB")
	}
	return data, rl, nil
}

func (a *app) inspectHFLora(ctx context.Context, rawRepo, rawRev, rawSub string) (loraInspectResult, error) {
	repo, urlRev, urlSub, err := resolveHFRepoInput(rawRepo)
	if err != nil {
		return loraInspectResult{}, fail(http.StatusBadRequest, "%s", err.Error())
	}
	rev := urlRev
	if strings.TrimSpace(rawRev) != "" {
		if rev, err = cleanLoraRef(rawRev); err != nil {
			return loraInspectResult{}, fail(http.StatusBadRequest, "%s", err.Error())
		}
	}
	sub := urlSub
	if strings.TrimSpace(rawSub) != "" {
		if sub, err = cleanLoraSubfolder(rawSub); err != nil {
			return loraInspectResult{}, fail(http.StatusBadRequest, "%s", err.Error())
		}
	}
	key := fmt.Sprintf("inspect|%s|%s|%s", repo, rev, sub)
	a.loras.mu.Lock()
	if memo, ok := a.loras.inspMemo[key]; ok && time.Since(memo.fetchedAt) < loraInspectCacheTTL {
		res := memo.res
		a.loras.mu.Unlock()
		res.Cached = true
		res.RateLimit = a.loras.snapshotRateLimit()
		_, dir := resolveLoraDir(a.loras.managedRoot(a), repo, sub)
		if hasLoraFiles(dir) {
			res.Installed = true
			res.LocalPath = dir
		}
		return res, nil
	}
	a.loras.mu.Unlock()

	if wait := a.loras.hardCooldownLeft(); wait > 0 {
		return loraInspectResult{}, fail(http.StatusTooManyRequests, "Hugging Face API rate limit reached; try again in %ds", wait)
	}

	val, err := a.loras.doOnce(key, func() (any, error) {
		data, rl, err := a.fetchLoraConfigBytes(context.Background(), repo, rev, sub)
		if err != nil {
			return nil, err
		}
		res, err := parseAndCheckAdapterConfig(data)
		if err != nil {
			return nil, fail(http.StatusUnprocessableEntity, "%s", err.Error())
		}
		res.Repo = repo
		res.Revision = rev
		res.Subfolder = sub
		res.RateLimit = rl
		a.loras.mu.Lock()
		a.loras.inspMemo[key] = cachedLoraInspect{res: res, fetchedAt: time.Now()}
		a.loras.mu.Unlock()
		return res, nil
	})
	if err != nil {
		return loraInspectResult{}, err
	}
	res := val.(loraInspectResult)
	_, dir := resolveLoraDir(a.loras.managedRoot(a), repo, sub)
	if hasLoraFiles(dir) {
		res.Installed = true
		res.LocalPath = dir
	}
	return res, nil
}

func (a *app) loraInUseLocked(target string) string {
	cleanTarget := normalizeLoraPath(target)
	for _, other := range a.names() {
		if !a.uses(other) {
			continue
		}
		data, err := a.read(other)
		if err != nil {
			continue
		}
		eff, _ := a.values(data)
		if p := strings.TrimSpace(eff["lora"]); p != "" && p != "off" && normalizeLoraPath(p) == cleanTarget {
			return other
		}
	}
	return ""
}

func (a *app) startLoraDownload(req loraDownloadRequest) error {
	repo, urlRev, urlSub, err := resolveHFRepoInput(req.Repo)
	if err != nil {
		return fail(http.StatusBadRequest, "%s", err.Error())
	}
	rev := urlRev
	if strings.TrimSpace(req.Revision) != "" {
		if rev, err = cleanLoraRef(req.Revision); err != nil {
			return fail(http.StatusBadRequest, "%s", err.Error())
		}
	}
	sub := urlSub
	if strings.TrimSpace(req.Subfolder) != "" {
		if sub, err = cleanLoraSubfolder(req.Subfolder); err != nil {
			return fail(http.StatusBadRequest, "%s", err.Error())
		}
	}
	managed := a.loras.managedRoot(a)

	a.actionMu.Lock()
	defer a.actionMu.Unlock()
	a.profileMu.Lock()
	defer a.profileMu.Unlock()
	dirName, destDir := resolveLoraDir(managed, repo, sub)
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
	if wait := a.loras.hardCooldownLeft(); wait > 0 {
		return fail(http.StatusTooManyRequests, "Hugging Face API rate limit reached; try again in %ds", wait)
	}
	if err := os.MkdirAll(managedRoot, 0o755); err != nil {
		return fmt.Errorf("cannot create LoRA directory %s: %w", managedRoot, err)
	}
	cfgBytes, _, err := a.fetchLoraConfigBytes(ctx, repo, rev, sub)
	if err != nil {
		return err
	}
	insp, err := parseAndCheckAdapterConfig(cfgBytes)
	if err != nil {
		return err
	}
	if !insp.Compatible {
		return fmt.Errorf("incompatible LoRA: %s", strings.Join(insp.Reasons, "; "))
	}

	tmpDir, err := os.MkdirTemp(managedRoot, ".tmp-"+filepath.Base(destDir)+"-*")
	if err != nil {
		return fmt.Errorf("cannot create temp directory: %w", err)
	}
	defer os.RemoveAll(tmpDir)

	if err := os.WriteFile(filepath.Join(tmpDir, "adapter_config.json"), cfgBytes, 0o644); err != nil {
		return err
	}

	a.loras.mu.Lock()
	a.loras.job.Phase = "weights"
	a.loras.job.File = "adapter_model.safetensors"
	a.loras.job.Bytes = 0
	a.loras.job.Total = 0
	a.loras.mu.Unlock()

	if wait := a.loras.hardCooldownLeft(); wait > 0 {
		return fail(http.StatusTooManyRequests, "Hugging Face API rate limit reached; try again in %ds", wait)
	}
	weightsURL := hfResolveURL(a.loras.baseURL(), repo, rev, sub, "adapter_model.safetensors")
	req, cancel, err := a.loras.newHFRequest(ctx, weightsURL, 30*time.Minute)
	if err != nil {
		return err
	}
	defer cancel()
	resp, err := a.loras.client.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		return errors.New("failed downloading adapter_model.safetensors")
	}
	defer resp.Body.Close()
	rl := a.loras.recordRateLimit(resp)
	if resp.StatusCode == http.StatusTooManyRequests {
		wait := 60
		if rl.ResetSeconds != nil {
			wait = *rl.ResetSeconds
		}
		return fmt.Errorf("Hugging Face rate limit reached; try again in %ds", wait)
	}
	if resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden {
		return errors.New("repository requires authentication (set HF_TOKEN for gated repos)")
	}
	if resp.StatusCode == http.StatusNotFound {
		return fmt.Errorf("adapter_model.safetensors not found in %s", repo)
	}
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("Hugging Face returned HTTP %d for adapter_model.safetensors", resp.StatusCode)
	}
	if resp.ContentLength > loraWeightsMaxBytes {
		return fmt.Errorf("adapter_model.safetensors is larger than the 2 GiB safety limit")
	}
	a.loras.mu.Lock()
	if resp.ContentLength > 0 {
		a.loras.job.Total = resp.ContentLength
	}
	a.loras.mu.Unlock()

	partPath := filepath.Join(tmpDir, "adapter_model.safetensors")
	f, err := os.OpenFile(partPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		return err
	}
	buf := make([]byte, 256<<10)
	var written int64
	for {
		n, rerr := resp.Body.Read(buf)
		if n > 0 {
			written += int64(n)
			if written > loraWeightsMaxBytes {
				_ = f.Close()
				return errors.New("adapter_model.safetensors exceeded 2 GiB safety limit")
			}
			if _, werr := f.Write(buf[:n]); werr != nil {
				_ = f.Close()
				return werr
			}
			a.loras.mu.Lock()
			a.loras.job.Bytes = written
			a.loras.mu.Unlock()
		}
		if rerr == io.EOF {
			break
		}
		if rerr != nil {
			_ = f.Close()
			if ctx.Err() != nil {
				return ctx.Err()
			}
			return fmt.Errorf("download interrupted: %w", rerr)
		}
	}
	if err := f.Close(); err != nil {
		return err
	}
	if err := validateSafetensorsFile(partPath); err != nil {
		return err
	}

	a.loras.mu.Lock()
	a.loras.job.Phase = "finalizing"
	a.loras.mu.Unlock()

	metaBytes, err := json.MarshalIndent(loraMeta{
		Repo:         repo,
		Revision:     rev,
		Subfolder:    sub,
		DownloadedAt: time.Now().UTC().Format(time.RFC3339),
	}, "", "  ")
	if err != nil {
		return fmt.Errorf("cannot encode LoRA metadata: %w", err)
	}
	if err := os.WriteFile(filepath.Join(tmpDir, loraMetaFile), metaBytes, 0o644); err != nil {
		return fmt.Errorf("cannot write %s: %w", loraMetaFile, err)
	}

	if err := os.Chmod(tmpDir, 0o755); err != nil {
		return err
	}
	a.actionMu.Lock()
	a.profileMu.Lock()
	if other := a.loraInUseLocked(destDir); other != "" {
		a.profileMu.Unlock()
		a.actionMu.Unlock()
		return fail(http.StatusConflict, "%s is currently using this LoRA; stop the engine first", other)
	}
	if !loraDirMatches(destDir, repo, sub) {
		a.profileMu.Unlock()
		a.actionMu.Unlock()
		return fail(http.StatusConflict, "existing LoRA directory belongs to a different repository or subfolder")
	}
	// Replace any existing managed folder atomically via backup swap.
	backupDir := ""
	if _, err := os.Lstat(destDir); err == nil {
		backupDir = filepath.Join(managedRoot, "."+filepath.Base(destDir)+".old-"+strconv.FormatInt(time.Now().UnixNano(), 36))
		if err := os.Rename(destDir, backupDir); err != nil {
			a.profileMu.Unlock()
			a.actionMu.Unlock()
			return fmt.Errorf("cannot replace existing LoRA directory: %w", err)
		}
	}
	if err := os.Rename(tmpDir, destDir); err != nil {
		if backupDir != "" {
			_ = os.Rename(backupDir, destDir)
		}
		a.profileMu.Unlock()
		a.actionMu.Unlock()
		return err
	}
	a.profileMu.Unlock()
	a.actionMu.Unlock()
	if backupDir != "" {
		_ = os.RemoveAll(backupDir)
	}
	return nil
}

func validateSafetensorsFile(path string) error {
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
	if hdrLen < 2 || hdrLen > loraHeaderMaxBytes || hdrLen > uint64(info.Size()-8) {
		return errors.New("downloaded adapter_model.safetensors has an invalid header length")
	}
	hdr := make([]byte, hdrLen)
	if _, err := io.ReadFull(f, hdr); err != nil {
		return errors.New("truncated safetensors header")
	}
	if !json.Valid(hdr) {
		return errors.New("safetensors header is not valid JSON")
	}
	return nil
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

func inferLoraArch(arch, profileName, weightsPath, modelID string) string {
	a := strings.ToLower(strings.TrimSpace(arch))
	if _, ok := defaultLoraArchMap[a]; ok {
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

func (a *app) listLocalLoras(arch, profileName, weightsPath, modelID string) map[string]any {
	managedRoot := a.loras.managedRoot(a)
	managedPrefix := filepath.Clean(managedRoot) + string(filepath.Separator)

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

	seen := make(map[string]bool)
	entries := make([]localLoraEntry, 0)
	addDir := func(dir string) {
		clean := filepath.Clean(dir)
		if seen[clean] {
			return
		}
		seen[clean] = true
		if !hasLoraFiles(clean) {
			return
		}
		cfgPath := filepath.Join(clean, "adapter_config.json")
		cfgInfo, err := os.Stat(cfgPath)
		if err != nil || cfgInfo.IsDir() {
			return
		}
		managed := strings.HasPrefix(clean, managedPrefix)
		entry := localLoraEntry{
			Name:      filepath.Base(clean),
			Dir:       filepath.Base(clean),
			Path:      clean,
			SizeBytes: dirTotalBytes(clean),
			Managed:   managed,
			Deletable: managed && filepath.Dir(clean) == filepath.Clean(managedRoot),
			InUse:     usedBy[clean],
		}
		if metaBytes, err := os.ReadFile(filepath.Join(clean, loraMetaFile)); err == nil {
			var m loraMeta
			if json.Unmarshal(metaBytes, &m) == nil {
				entry.Repo = m.Repo
				entry.Revision = m.Revision
				entry.Subfolder = m.Subfolder
				if m.Repo != "" {
					entry.Name = m.Repo
				}
			}
		}
		if cfgInfo.Size() <= loraConfigMaxBytes {
			if cfgData, err := os.ReadFile(cfgPath); err == nil {
				if insp, err := parseAndCheckAdapterConfig(cfgData); err == nil {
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
		entries = append(entries, entry)
	}

	// Scan managed dir directly (no depth cap issue) plus all configured scan dirs.
	if list, err := os.ReadDir(managedRoot); err == nil {
		for _, de := range list {
			if de.IsDir() && !strings.HasPrefix(de.Name(), ".") {
				addDir(filepath.Join(managedRoot, de.Name()))
			}
		}
	}
	if p := a.paths(); p != nil {
		if raw, ok := p["lora"].([]string); ok {
			for _, item := range raw {
				if item != "" && item != "off" {
					addDir(item)
				}
			}
		}
	}
	slices.SortFunc(entries, func(x, y localLoraEntry) int {
		if x.Managed != y.Managed {
			if x.Managed {
				return -1
			}
			return 1
		}
		return strings.Compare(strings.ToLower(x.Name), strings.ToLower(y.Name))
	})

	a.loras.mu.Lock()
	job := a.loras.job
	a.loras.mu.Unlock()

	resolvedArch := inferLoraArch(arch, profileName, weightsPath, modelID)
	defs := defaultLoraArchMap[resolvedArch]
	return map[string]any{
		"items":         entries,
		"managed_root":  managedRoot,
		"resolved_arch": resolvedArch,
		"defaults":      defs,
		"arch_map":      defaultLoraArchMap,
		"rate_limit":    a.loras.snapshotRateLimit(),
		"job":           job,
		"hf_token_set":  strings.TrimSpace(os.Getenv("HF_TOKEN")) != "",
	}
}

func (a *app) deleteLocalLora(dirName string) error {
	if dirName == "" || dirName == "." || dirName == ".." || strings.HasPrefix(dirName, ".") || strings.ContainsAny(dirName, `/\`) {
		return fail(http.StatusBadRequest, "invalid LoRA directory name %q", dirName)
	}
	a.actionMu.Lock()
	defer a.actionMu.Unlock()
	a.profileMu.Lock()
	defer a.profileMu.Unlock()
	managed := filepath.Clean(a.loras.managedRoot(a))
	target := filepath.Join(managed, dirName)
	if filepath.Dir(target) != managed {
		return fail(http.StatusForbidden, "refusing to delete LoRA outside %s", managed)
	}
	info, err := os.Lstat(target)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return fail(http.StatusNotFound, "LoRA directory not found: %s", dirName)
		}
		return err
	}
	if !info.IsDir() {
		return fail(http.StatusBadRequest, "LoRA path is not a directory")
	}
	a.loras.mu.Lock()
	busy := a.loras.job.State == "downloading" && a.loras.job.Dir == dirName
	a.loras.mu.Unlock()
	if busy {
		return fail(http.StatusConflict, "download in progress for %s; cancel it first", dirName)
	}
	if other := a.loraInUseLocked(target); other != "" {
		return fail(http.StatusConflict, "%s is currently using this LoRA; stop the engine first", other)
	}
	if err := os.RemoveAll(target); err != nil {
		return err
	}
	a.loras.mu.Lock()
	if a.loras.job.State != "downloading" && a.loras.job.Dir == dirName {
		a.loras.job = loraDownloadJob{}
	}
	a.loras.mu.Unlock()
	return nil
}
