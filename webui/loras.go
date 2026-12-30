// Hugging Face PEFT LoRA discovery, lazy compatibility checks, downloads, and local listing.
//
// Design constraints:
//   - Zero automatic outbound requests on page load or dialog open.
//   - Search costs 1 HF API request (2 when "include derivatives" is enabled), cached 10 min with singleflight.
//   - Never fan out adapter_config.json fetches across search results; inspect happens lazily on click.
//   - Respect HF RateLimit / Retry-After headers and fail closed without retry loops on 429.
//   - Write/delete ONLY inside <default modelsDir>/loras/ (editable scan_dirs remain read-only).
package main

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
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
			// Never leak HF_TOKEN to third-party CDN/Xet storage hosts.
			if len(via) > 0 && !strings.EqualFold(req.URL.Host, via[0].URL.Host) {
				req.Header.Del("Authorization")
			}
			return nil
		},
	}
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
	rl := lm.rateLimit
	if h := resp.Header.Get("RateLimit"); h != "" {
		if m := loraRateRemRE.FindStringSubmatch(h); m != nil {
			if v, err := strconv.Atoi(m[1]); err == nil {
				rl.Remaining = &v
			}
		}
		if m := loraRateSecRE.FindStringSubmatch(h); m != nil {
			if v, err := strconv.Atoi(m[1]); err == nil {
				rl.ResetSeconds = &v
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
	if resp.StatusCode == http.StatusTooManyRequests {
		rl.Limited = true
		if ra := strings.TrimSpace(resp.Header.Get("Retry-After")); ra != "" {
			if v, err := strconv.Atoi(ra); err == nil && v >= 0 {
				rl.ResetSeconds = &v
			}
		}
	} else {
		rl.Limited = rl.Remaining != nil && *rl.Remaining <= loraRateLowMark
	}
	rl.UpdatedAt = time.Now().Unix()
	lm.rateLimit = rl
	return rl
}

func (lm *loraManager) snapshotRateLimit() hfRateLimit {
	lm.mu.Lock()
	defer lm.mu.Unlock()
	rl := lm.rateLimit
	if rl.UpdatedAt > 0 && rl.ResetSeconds != nil {
		elapsed := int(time.Since(time.Unix(rl.UpdatedAt, 0)).Seconds())
		left := *rl.ResetSeconds - elapsed
		if left <= 0 {
			rl.Limited = false
			rl.Remaining = nil
			rl.ResetSeconds = nil
		} else {
			rl.ResetSeconds = &left
		}
	}
	return rl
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
		if u, err := url.Parse(rawURL); err == nil && (strings.EqualFold(u.Host, "huggingface.co") || strings.EqualFold(u.Host, "www.huggingface.co")) {
			req.Header.Set("Authorization", "Bearer "+tok)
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

	c.val, c.err = fn()

	lm.mu.Lock()
	delete(lm.inflight, key)
	close(c.done)
	lm.mu.Unlock()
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

func loraDirName(repo, subfolder string) string {
	base := repoDirName(repo)
	if base == "" {
		base = strings.ReplaceAll(repo, "/", "__")
	}
	if subfolder == "" {
		return base
	}
	return base + "__" + strings.ReplaceAll(subfolder, "/", "__")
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

func checkUniformPattern(raw json.RawMessage, expected float64, name string) (bool, string) {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == "null" || trimmed == "{}" {
		return true, ""
	}
	var m map[string]float64
	if err := json.Unmarshal(raw, &m); err != nil {
		return false, fmt.Sprintf("invalid %s format", name)
	}
	for k, v := range m {
		if v != expected {
			return false, fmt.Sprintf("non-uniform %s entry %q (%v != %v) is not supported", name, k, v, expected)
		}
	}
	return true, ""
}

// parseAndCheckAdapterConfig mirrors serve/lm_head_lora.cpp fail-closed rules for preview.
func parseAndCheckAdapterConfig(data []byte) (loraInspectResult, error) {
	if len(data) > loraConfigMaxBytes {
		return loraInspectResult{}, errors.New("adapter_config.json exceeds 4 MiB")
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return loraInspectResult{}, fmt.Errorf("invalid adapter_config.json: %w", err)
	}
	var res loraInspectResult
	res.Compatible = true
	reject := func(msg string) {
		res.Compatible = false
		res.Reasons = append(res.Reasons, msg)
	}

	getStr := func(k string) (string, bool) {
		b, ok := raw[k]
		if !ok || string(b) == "null" {
			return "", false
		}
		var s string
		if err := json.Unmarshal(b, &s); err != nil {
			return "", false
		}
		return s, true
	}
	getBool := func(k string) bool {
		b, ok := raw[k]
		if !ok {
			return false
		}
		var v bool
		_ = json.Unmarshal(b, &v)
		return v
	}

	if pt, ok := getStr("peft_type"); ok {
		res.PeftType = pt
		if pt != "LORA" {
			reject(fmt.Sprintf("unsupported peft_type %q (only LORA is supported)", pt))
		}
	} else {
		reject("missing peft_type")
	}
	if bm, ok := getStr("base_model_name_or_path"); ok {
		res.BaseModel = bm
	}
	if b, ok := raw["r"]; ok {
		var r int
		if err := json.Unmarshal(b, &r); err != nil || r < 1 || r > loraMaxRank {
			reject(fmt.Sprintf("rank r must be an integer in [1, %d]", loraMaxRank))
		} else {
			res.Rank = r
		}
	} else {
		reject("missing rank r")
	}
	if b, ok := raw["lora_alpha"]; ok {
		var alpha float64
		if err := json.Unmarshal(b, &alpha); err != nil || alpha <= 0 {
			reject("lora_alpha must be > 0")
		} else {
			res.Alpha = alpha
		}
	} else {
		reject("missing lora_alpha")
	}
	res.UseRSLoRA = getBool("use_rslora")
	if bias, ok := getStr("bias"); ok {
		res.Bias = bias
		if bias != "none" {
			reject(fmt.Sprintf("unsupported bias %q (must be 'none')", bias))
		}
	} else {
		res.Bias = "none"
	}
	if getBool("fan_in_fan_out") {
		reject("fan_in_fan_out=true is not supported")
	}
	if getBool("use_dora") {
		reject("DoRA (use_dora=true) is not supported")
	}
	if b, ok := raw["modules_to_save"]; ok {
		trimmed := strings.TrimSpace(string(b))
		if trimmed != "" && trimmed != "null" && trimmed != "[]" && trimmed != "{}" {
			reject("non-empty modules_to_save is not supported")
		}
	}
	if b, ok := raw["rank_pattern"]; ok && res.Rank > 0 {
		if okPat, reason := checkUniformPattern(b, float64(res.Rank), "rank_pattern"); !okPat {
			reject(reason)
		}
	}
	if b, ok := raw["alpha_pattern"]; ok && res.Alpha > 0 {
		if okPat, reason := checkUniformPattern(b, res.Alpha, "alpha_pattern"); !okPat {
			reject(reason)
		}
	}
	if tmRaw, ok := raw["target_modules"]; ok {
		var s string
		var arr []string
		if err := json.Unmarshal(tmRaw, &s); err == nil {
			if s == "all-linear" {
				res.TargetKind = "all-linear"
				res.TargetModules = []string{"all-linear"}
			} else {
				res.TargetKind = "regex"
				res.TargetModules = []string{s}
				if isRoutedExpertsTarget(s) {
					reject("targets routed MoE experts (mlp.experts), which are not supported")
				}
			}
		} else if err := json.Unmarshal(tmRaw, &arr); err == nil {
			res.TargetKind = "list"
			res.TargetModules = arr
			if len(arr) == 0 {
				reject("target_modules is empty")
			}
			for _, t := range arr {
				if isRoutedExpertsTarget(t) {
					reject(fmt.Sprintf("unsupported target module %q (routed MoE experts)", t))
					break
				}
			}
		} else if strings.TrimSpace(string(tmRaw)) != "null" {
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

func (a *app) annotateInstalled(items []loraSearchItem) {
	managed := a.loras.managedRoot(a)
	for i := range items {
		dir := filepath.Join(managed, loraDirName(items[i].ID, items[i].Subfolder))
		if _, err := os.Stat(filepath.Join(dir, "adapter_config.json")); err == nil {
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
			items, rl, err := a.fetchHFSearchPage(ctx, q, "base")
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
				items, rl, err := a.fetchHFSearchPage(ctx, q, "derivative")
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
		return nil, a.loras.snapshotRateLimit(), fail(http.StatusBadGateway, "cannot reach Hugging Face to read adapter_config.json")
	}
	defer resp.Body.Close()
	rl := a.loras.recordRateLimit(resp)
	if resp.StatusCode == http.StatusTooManyRequests {
		return nil, rl, fail(http.StatusTooManyRequests, "Hugging Face rate limit reached")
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
		dir := filepath.Join(a.loras.managedRoot(a), loraDirName(repo, sub))
		if _, err := os.Stat(filepath.Join(dir, "adapter_config.json")); err == nil {
			res.Installed = true
			res.LocalPath = dir
		}
		return res, nil
	}
	a.loras.mu.Unlock()

	val, err := a.loras.doOnce(key, func() (any, error) {
		data, rl, err := a.fetchLoraConfigBytes(ctx, repo, rev, sub)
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
	dir := filepath.Join(a.loras.managedRoot(a), loraDirName(repo, sub))
	if _, err := os.Stat(filepath.Join(dir, "adapter_config.json")); err == nil {
		res.Installed = true
		res.LocalPath = dir
	}
	return res, nil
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
	dirName := loraDirName(repo, sub)
	managed := a.loras.managedRoot(a)
	destDir := filepath.Join(managed, dirName)

	a.loras.mu.Lock()
	if a.loras.job.State == "downloading" {
		a.loras.mu.Unlock()
		return fail(http.StatusConflict, "another LoRA download is already running (%s)", a.loras.job.Repo)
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

	go func() {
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
	}()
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
	a.loras.recordRateLimit(resp)
	if resp.StatusCode == http.StatusTooManyRequests {
		return errors.New("Hugging Face rate limit reached")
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

	metaBytes, _ := json.MarshalIndent(loraMeta{
		Repo:         repo,
		Revision:     rev,
		Subfolder:    sub,
		DownloadedAt: time.Now().UTC().Format(time.RFC3339),
	}, "", "  ")
	_ = os.WriteFile(filepath.Join(tmpDir, loraMetaFile), metaBytes, 0o644)

	if err := os.Chmod(tmpDir, 0o755); err != nil {
		return err
	}
	// Replace any existing managed folder atomically via backup swap.
	backupDir := ""
	if _, err := os.Lstat(destDir); err == nil {
		backupDir = destDir + ".old-" + strconv.FormatInt(time.Now().UnixNano(), 36)
		if err := os.Rename(destDir, backupDir); err != nil {
			return fmt.Errorf("cannot replace existing LoRA directory: %w", err)
		}
	}
	if err := os.Rename(tmpDir, destDir); err != nil {
		if backupDir != "" {
			_ = os.Rename(backupDir, destDir)
		}
		return err
	}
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
			clean := filepath.Clean(p)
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
	for _, other := range a.names() {
		if !a.uses(other) {
			continue
		}
		data, err := a.read(other)
		if err != nil {
			continue
		}
		eff, _ := a.values(data)
		if p := strings.TrimSpace(eff["lora"]); p != "" && p != "off" && filepath.Clean(p) == target {
			return fail(http.StatusConflict, "%s is currently using this LoRA; stop the engine first", other)
		}
	}
	return os.RemoveAll(target)
}
