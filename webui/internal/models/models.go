// Package models is the shared catalog, Hugging Face resolver, resumable
// downloader, and verifier used by faf CLI, faf-tui, and faf-webui.
package models

import (
	"context"
	"crypto/sha1"
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"sync"
	"syscall"
	"time"
)

//go:embed models.json
var CatalogJSON []byte

const (
	DefaultHFBase     = "https://huggingface.co"
	DefaultCollection = "Cheblan/faf-quantizations-6b04d8793ab8d264f17a09a4"
)

var (
	hfRepoRE = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$`)
	Companions = []string{
		"tokenizer.json",
		"tekken.json",
		"config.json",
		"preprocessor_config.json",
		"vision.faf",
		"ngram.table",
	}
)

type Alternative struct {
	Name    string `json:"name"`
	Weights string `json:"weights"`
}

type CatalogEntry struct {
	ID           string        `json:"id"`
	Name         string        `json:"name"`
	Repo         string        `json:"repo"`
	Dir          string        `json:"dir"`
	Files        []string      `json:"files"`
	Alternatives []Alternative `json:"alternatives,omitempty"`
}

type File struct {
	Name   string `json:"name"`
	Size   int64  `json:"size"`
	SHA256 string `json:"sha256,omitempty"`
	BlobID string `json:"blob_id,omitempty"`
}

type Bundle struct {
	ID       string `json:"id"`
	Name     string `json:"name"`
	Repo     string `json:"repo"`
	Revision string `json:"revision,omitempty"`
	TrackRef string `json:"track_ref,omitempty"` // original branch/tag ref (before SHA resolution)
	Dir      string `json:"dir"`
	Files    []File `json:"files"`
	Size     int64  `json:"size"`
	Custom   bool   `json:"custom,omitempty"`
}

type HFRepoInfo struct {
	SHA      string       `json:"sha"`
	Siblings []HFRepoFile `json:"siblings"`
}

type HFRepoFile struct {
	BlobID    string `json:"blobId"`
	RFilename string `json:"rfilename"`
	Size      int64  `json:"size"`
	LFS       *struct {
		SHA256 string `json:"sha256"`
	} `json:"lfs"`
}

type ProgressEvent struct {
	Phase string `json:"phase"`
	File  string `json:"file"`
	Bytes int64  `json:"bytes"`
	Total int64  `json:"total"`
	Speed float64 `json:"speed_bps,omitempty"`
}

type VerifyFileResult struct {
	File   string `json:"file"`
	Status string `json:"status"` // ok, ok-size, missing, mismatch, error
	Hash   string `json:"hash,omitempty"`
	Detail string `json:"detail,omitempty"`
}

type VerifyResult struct {
	ID       string             `json:"id"`
	Repo     string             `json:"repo"`
	Revision string             `json:"revision"`
	Dir      string             `json:"dir"`
	OK       bool               `json:"ok"`
	Files    []VerifyFileResult `json:"files"`
}

type PullOptions struct {
	RootDir    string // bundle root (model placed in RootDir/<bundle.Dir>)
	ExactDir   string // if set, place files directly here instead of RootDir/<bundle.Dir>
	Weights    string
	Replace    bool // atomically replace existing files after verification
	Retry      bool
	Streams    int
	Stall      time.Duration
	Limit      time.Duration
	HFAPIBase  string
	HFDLBase   string
	Client     *http.Client
	OnProgress func(ProgressEvent)
	OnRetry    func(file string, offset int64, cause string, delay time.Duration)
}

func LoadCatalog() ([]CatalogEntry, error) {
	var out []CatalogEntry
	if err := json.Unmarshal(CatalogJSON, &out); err != nil {
		return nil, err
	}
	return out, nil
}

func FindCatalog(id string) (CatalogEntry, bool, error) {
	cat, err := LoadCatalog()
	if err != nil {
		return CatalogEntry{}, false, err
	}
	for _, e := range cat {
		if e.ID == id {
			return e, true, nil
		}
	}
	return CatalogEntry{}, false, nil
}

func ValidHFRepo(repo string) bool {
	if !hfRepoRE.MatchString(repo) {
		return false
	}
	return !strings.Contains(repo, "..") && !strings.Contains(repo, "--") &&
		!strings.HasSuffix(repo, ".git") && !strings.HasSuffix(repo, ".") && !strings.HasSuffix(repo, "-")
}

func ValidFilename(name string) bool {
	if name == "" || name == "." || name == ".." || strings.ContainsAny(name, `/\`) {
		return false
	}
	return path.Base(name) == name && !strings.HasPrefix(name, ".")
}

func RepoDirName(repo string) string {
	owner, name, ok := strings.Cut(repo, "/")
	if !ok || !ValidFilename(owner) || !ValidFilename(name) {
		return ""
	}
	dir := owner + "-" + name
	if !ValidFilename(dir) {
		return ""
	}
	return dir
}

// ValidDirName reports whether name is a safe, non-reserved model directory name.
func ValidDirName(name string) bool {
	return ValidFilename(name) && !strings.EqualFold(name, "prompt-cache") && !strings.EqualFold(name, "loras")
}

// DirForRepo returns the catalog directory when repo matches an official catalog
// entry (so alternate weight packs reuse shared files), or Owner-Repo otherwise
// to prevent collisions across different Hugging Face owners.
func DirForRepo(repo string) string {
	cat, err := LoadCatalog()
	if err == nil {
		for _, e := range cat {
			if strings.EqualFold(e.Repo, repo) && ValidDirName(e.Dir) {
				return e.Dir
			}
		}
	}
	dir := RepoDirName(repo)
	if !ValidDirName(dir) {
		return ""
	}
	// Disambiguate if a non-catalog Owner-Repo collides with a catalog directory
	// or with another repo's hyphenated slug (e.g. a-b/c vs a/b-c).
	if err == nil {
		for _, e := range cat {
			if strings.EqualFold(e.Dir, dir) && !strings.EqualFold(e.Repo, repo) {
				sum := sha256.Sum256([]byte(strings.ToLower(repo)))
				suffix := "-" + hex.EncodeToString(sum[:4])
				base := dir
				if len(base) > 220-len(suffix) {
					base = base[:220-len(suffix)]
				}
				return base + suffix
			}
		}
	}
	return dir
}

// ErrInvalidRef marks invalid model IDs, repo names, URLs, or weights filenames
// so CLI callers can reliably exit with code 2.
var ErrInvalidRef = errors.New("invalid model reference")

type invalidRefError struct {
	msg string
}

func (e invalidRefError) Error() string        { return e.msg }
func (e invalidRefError) Is(target error) bool { return target == ErrInvalidRef }

func invalidRef(msg string) error { return invalidRefError{msg: msg} }

func ParseHFURL(raw string) (repo, ref, file string, err error) {
	u, err := url.Parse(strings.TrimSpace(raw))
	if err != nil {
		return "", "", "", invalidRef("invalid Hugging Face URL")
	}
	host := strings.ToLower(u.Hostname())
	if u.Scheme != "https" || (host != "huggingface.co" && host != "hf.co") {
		return "", "", "", invalidRef("only https://huggingface.co or https://hf.co URLs are allowed")
	}
	rawParts := strings.Split(strings.Trim(u.EscapedPath(), "/"), "/")
	if len(rawParts) < 2 {
		return "", "", "", invalidRef("expected https://huggingface.co/<owner>/<repo>")
	}
	parts := make([]string, len(rawParts))
	for i, rp := range rawParts {
		dec, derr := url.PathUnescape(rp)
		if derr != nil {
			return "", "", "", invalidRef("invalid URL encoding in Hugging Face path")
		}
		parts[i] = dec
	}
	repo = parts[0] + "/" + parts[1]
	if !ValidHFRepo(repo) {
		return "", "", "", invalidRef("invalid Hugging Face repository name")
	}
	switch {
	case len(parts) == 2:
		return repo, "", "", nil
	case len(parts) >= 5 && (parts[2] == "resolve" || parts[2] == "blob"):
		ref = parts[3]
		file = strings.Join(parts[4:], "/")
		if !ValidFilename(file) || !strings.HasSuffix(file, ".faf") || file == "vision.faf" {
			return "", "", "", invalidRef("direct URL must point to a root-level model weights .faf file")
		}
		return repo, ref, file, nil
	case len(parts) >= 4 && parts[2] == "tree":
		return repo, strings.Join(parts[3:], "/"), "", nil
	default:
		return "", "", "", invalidRef("unsupported Hugging Face URL format")
	}
}

func OpenRoot(root string) (*os.Root, error) {
	if err := os.MkdirAll(root, 0o755); err != nil {
		return nil, err
	}
	return os.OpenRoot(root)
}

func PartialTag(revision string) string {
	tag := revision
	if len(tag) > 12 {
		tag = tag[:12]
	}
	if tag == "" {
		tag = "main"
	}
	return tag
}

func isSafeTagChar(c byte) bool {
	return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-'
}

func isSafeRevisionTag(s string) bool {
	if s == "" || s == "." || s == ".." {
		return false
	}
	for i := 0; i < len(s); i++ {
		if !isSafeTagChar(s[i]) {
			return false
		}
	}
	return true
}

func isHexSHA40(s string) bool {
	if len(s) != 40 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')) {
			return false
		}
	}
	return true
}

func (f File) PartialTag(revision string) string {
	if len(f.SHA256) >= 12 && isSafeRevisionTag(f.SHA256[:12]) {
		return f.SHA256[:12]
	}
	if revision == "" {
		return "live"
	}
	if isHexSHA40(revision) {
		return revision[:12]
	}
	sum := sha256.Sum256([]byte(revision))
	return hex.EncodeToString(sum[:6])
}

func (f File) PartialName(revision string) string {
	return "." + f.Name + "." + f.PartialTag(revision) + ".part"
}

// SafeInfo validates that a destination or partial file is safe to read/resume.
// Partials must be regular files with nlink==1 owned by the current euid.
func SafeInfo(info fs.FileInfo, maxSize int64, partial bool) bool {
	if !info.Mode().IsRegular() {
		return false
	}
	if maxSize > 0 && info.Size() > maxSize {
		return false
	}
	if !partial {
		return maxSize == 0 || info.Size() == maxSize
	}
	stat, ok := info.Sys().(*syscall.Stat_t)
	if !ok {
		return true
	}
	return stat.Nlink == 1 && int(stat.Uid) == os.Geteuid()
}

func isHFHost(rawURL string) bool {
	u, err := url.Parse(rawURL)
	if err != nil {
		return false
	}
	if !strings.EqualFold(u.Scheme, "https") {
		return false
	}
	h := u.Hostname()
	return strings.EqualFold(h, "huggingface.co") || strings.EqualFold(h, "www.huggingface.co")
}

func defaultHFClient(timeout time.Duration) *http.Client {
	return &http.Client{
		Timeout: timeout,
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			if len(via) >= 10 {
				return errors.New("too many redirects")
			}
			// Never leak HF_TOKEN across host or scheme changes.
			if len(via) > 0 && (!strings.EqualFold(req.URL.Host, via[0].URL.Host) || !strings.EqualFold(req.URL.Scheme, via[0].URL.Scheme)) {
				req.Header.Del("Authorization")
			}
			if !strings.EqualFold(req.URL.Scheme, "https") {
				return errors.New("refusing non-HTTPS redirect")
			}
			return nil
		},
	}
}

func apiBase(custom string) string {
	if custom == "" {
		custom = os.Getenv("FAF_HF_API_BASE")
	}
	if custom == "" {
		return DefaultHFBase
	}
	return strings.TrimRight(custom, "/")
}

func dlBase(custom string) string {
	if custom == "" {
		custom = os.Getenv("FAF_HF_DOWNLOAD_BASE")
	}
	if custom == "" {
		return DefaultHFBase
	}
	return strings.TrimRight(custom, "/")
}

func ResolveRepo(ctx context.Context, client *http.Client, base, repo string) (HFRepoInfo, error) {
	return ResolveRepoRef(ctx, client, base, repo, "")
}

func ResolveRepoRef(ctx context.Context, client *http.Client, base, repo, ref string) (HFRepoInfo, error) {
	if !ValidHFRepo(repo) {
		return HFRepoInfo{}, fmt.Errorf("invalid Hugging Face repo %q", repo)
	}
	if ref != "" && (strings.Contains(ref, "..") || strings.HasPrefix(ref, "/") || strings.HasSuffix(ref, "/") || strings.Contains(ref, "//")) {
		return HFRepoInfo{}, invalidRef(fmt.Sprintf("invalid revision %q", ref))
	}
	if client == nil {
		client = defaultHFClient(30 * time.Second)
	}
	u := apiBase(base) + "/api/models/" + repo
	if ref != "" {
		u += "/revision/" + url.PathEscape(ref)
	}
	u += "?blobs=true"
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return HFRepoInfo{}, err
	}
	req.Header.Set("Accept", "application/json")
	if tok := strings.TrimSpace(os.Getenv("HF_TOKEN")); tok != "" && isHFHost(u) {
		req.Header.Set("Authorization", "Bearer "+tok)
	}
	resp, err := client.Do(req)
	if err != nil {
		return HFRepoInfo{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusTooManyRequests {
		if ra := strings.TrimSpace(resp.Header.Get("Retry-After")); ra != "" {
			return HFRepoInfo{}, fmt.Errorf("%w (retry after %ss) for %s", ErrRateLimited, ra, repo)
		}
		return HFRepoInfo{}, fmt.Errorf("%w for %s", ErrRateLimited, repo)
	}
	if resp.StatusCode != http.StatusOK {
		return HFRepoInfo{}, fmt.Errorf("Hugging Face API returned HTTP %d for %s", resp.StatusCode, repo)
	}
	var info HFRepoInfo
	if err := json.NewDecoder(io.LimitReader(resp.Body, 8<<20)).Decode(&info); err != nil {
		return HFRepoInfo{}, fmt.Errorf("failed to parse Hugging Face response for %s: %w", repo, err)
	}
	if info.SHA == "" {
		if ref != "" {
			info.SHA = ref
		} else {
			info.SHA = "main"
		}
	}
	return info, nil
}

func PickCustomFiles(info HFRepoInfo, wantedWeights string) ([]string, error) {
	byName := make(map[string]HFRepoFile, len(info.Siblings))
	var weights []string
	for _, s := range info.Siblings {
		if !ValidFilename(s.RFilename) {
			continue
		}
		byName[s.RFilename] = s
		if strings.HasSuffix(s.RFilename, ".faf") && s.RFilename != "vision.faf" {
			weights = append(weights, s.RFilename)
		}
	}
	var chosen string
	if wantedWeights != "" {
		if _, ok := byName[wantedWeights]; !ok || !strings.HasSuffix(wantedWeights, ".faf") || wantedWeights == "vision.faf" {
			return nil, fmt.Errorf("weights file %q not found in repo", wantedWeights)
		}
		chosen = wantedWeights
	} else {
		slices.SortFunc(weights, func(a, b string) int {
			as := strings.Contains(strings.ToLower(a), "speedy")
			bs := strings.Contains(strings.ToLower(b), "speedy")
			if as != bs {
				if as {
					return -1
				}
				return 1
			}
			return strings.Compare(a, b)
		})
		if len(weights) == 0 {
			return nil, errors.New("no .faf weights files found in repo")
		}
		chosen = weights[0]
	}
	var out []string
	for _, c := range Companions {
		if _, ok := byName[c]; ok {
			out = append(out, c)
		}
	}
	out = append(out, chosen)
	return out, nil
}

func ApplyRepoFiles(b *Bundle, info HFRepoInfo, wanted []string) error {
	byName := make(map[string]HFRepoFile, len(info.Siblings))
	for _, s := range info.Siblings {
		if ValidFilename(s.RFilename) {
			byName[s.RFilename] = s
		}
	}
	b.Revision = info.SHA
	b.Files = make([]File, 0, len(wanted))
	b.Size = 0
	for _, name := range wanted {
		s, ok := byName[name]
		if !ok {
			return fmt.Errorf("file %q not found in %s", name, b.Repo)
		}
		f := File{Name: name, Size: s.Size, BlobID: s.BlobID}
		if s.LFS != nil {
			f.SHA256 = strings.ToLower(strings.TrimSpace(s.LFS.SHA256))
		}
		b.Files = append(b.Files, f)
		b.Size += f.Size
	}
	return nil
}

// ListWeightFiles returns all downloadable .faf weights files in info (excluding
// vision.faf), sorted with "speedy" variants first.
func ListWeightFiles(info HFRepoInfo) []HFRepoFile {
	var out []HFRepoFile
	for _, s := range info.Siblings {
		if !ValidFilename(s.RFilename) {
			continue
		}
		if strings.HasSuffix(s.RFilename, ".faf") && s.RFilename != "vision.faf" {
			out = append(out, s)
		}
	}
	slices.SortFunc(out, func(a, b HFRepoFile) int {
		as := strings.Contains(strings.ToLower(a.RFilename), "speedy")
		bs := strings.Contains(strings.ToLower(b.RFilename), "speedy")
		if as != bs {
			if as {
				return -1
			}
			return 1
		}
		return strings.Compare(a.RFilename, b.RFilename)
	})
	return out
}

// ListCollectionRepos fetches all model repos from a Hugging Face collection
// (e.g. Cheblan/faf-quantizations-6b04d8793ab8d264f17a09a4), including community
// repositories such as abliter8-ai/*.
func ListCollectionRepos(ctx context.Context, client *http.Client, base, slug string) ([]string, error) {
	slug = strings.TrimSpace(slug)
	if slug == "" {
		slug = DefaultCollection
	}
	if client == nil {
		client = defaultHFClient(15 * time.Second)
	}
	u := apiBase(base) + "/api/collections/" + slug
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Accept", "application/json")
	if tok := strings.TrimSpace(os.Getenv("HF_TOKEN")); tok != "" && isHFHost(u) {
		req.Header.Set("Authorization", "Bearer "+tok)
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("Hugging Face collection API returned HTTP %d", resp.StatusCode)
	}
	var raw struct {
		Items []struct {
			ID   string `json:"id"`
			Type string `json:"type"`
		} `json:"items"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 4<<20)).Decode(&raw); err != nil {
		return nil, err
	}
	var out []string
	seen := make(map[string]bool)
	for _, it := range raw.Items {
		if (it.Type == "" || it.Type == "model") && ValidHFRepo(it.ID) && !seen[it.ID] {
			seen[it.ID] = true
			out = append(out, it.ID)
		}
	}
	return out, nil
}

// ListAuthorRepos queries Hugging Face for public *-faf model repositories by author.
func ListAuthorRepos(ctx context.Context, client *http.Client, base, author string) ([]string, error) {
	author = strings.TrimSpace(author)
	if author == "" {
		author = "Cheblan"
	}
	if client == nil {
		client = defaultHFClient(15 * time.Second)
	}
	u := apiBase(base) + "/api/models?author=" + url.QueryEscape(author) + "&limit=50"
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Accept", "application/json")
	if tok := strings.TrimSpace(os.Getenv("HF_TOKEN")); tok != "" && isHFHost(u) {
		req.Header.Set("Authorization", "Bearer "+tok)
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("Hugging Face API returned HTTP %d", resp.StatusCode)
	}
	var raw []struct {
		ID string `json:"id"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 4<<20)).Decode(&raw); err != nil {
		return nil, err
	}
	var out []string
	for _, r := range raw {
		if ValidHFRepo(r.ID) && strings.HasSuffix(strings.ToLower(r.ID), "-faf") {
			out = append(out, r.ID)
		}
	}
	slices.Sort(out)
	return out, nil
}

// ResolveBundle resolves a catalog ID, a public Hugging Face owner/repo, or a huggingface.co URL.
func ResolveBundle(ctx context.Context, client *http.Client, api, ref, weights string) (*Bundle, error) {
	ref = strings.TrimSpace(ref)
	if ref == "" {
		return nil, invalidRef("model ID or owner/repo is required")
	}
	gitRef := ""
	if strings.Contains(ref, "://") {
		repo, parsedRef, file, err := ParseHFURL(ref)
		if err != nil {
			return nil, err
		}
		ref = repo
		gitRef = parsedRef
		if weights == "" && file != "" && strings.HasSuffix(file, ".faf") && !strings.Contains(file, "/") {
			weights = file
		}
	}
	entry, found, err := FindCatalog(ref)
	if err != nil {
		return nil, err
	}
	if found {
		wanted := append([]string(nil), entry.Files...)
		if weights != "" {
			if !ValidFilename(weights) || !strings.HasSuffix(weights, ".faf") || weights == "vision.faf" {
				return nil, invalidRef(fmt.Sprintf("invalid weights file %q", weights))
			}
			// Replace last entry (the weights file).
			if len(wanted) > 0 {
				wanted[len(wanted)-1] = weights
			} else {
				wanted = []string{weights}
			}
		}
		info, err := ResolveRepoRef(ctx, client, api, entry.Repo, gitRef)
		if err != nil {
			return nil, err
		}
		b := &Bundle{ID: entry.ID, Name: entry.Name, Repo: entry.Repo, TrackRef: DefaultTrackRef(gitRef), Dir: entry.Dir}
		if err := ApplyRepoFiles(b, info, wanted); err != nil {
			return nil, err
		}
		if info.SHA != "" {
			b.Revision = info.SHA
		} else if gitRef != "" {
			b.Revision = gitRef
		}
		return b, nil
	}
	if !ValidHFRepo(ref) {
		return nil, invalidRef(fmt.Sprintf("unknown model %q (use a catalog ID or Hugging Face owner/repo)", ref))
	}
	info, err := ResolveRepoRef(ctx, client, api, ref, gitRef)
	if err != nil {
		return nil, err
	}
	wanted, err := PickCustomFiles(info, weights)
	if err != nil {
		return nil, err
	}
	dir := DirForRepo(ref)
	if dir == "" {
		return nil, invalidRef(fmt.Sprintf("reserved or invalid directory name for %q", ref))
	}
	b := &Bundle{ID: ref, Name: ref, Repo: ref, TrackRef: DefaultTrackRef(gitRef), Dir: dir, Custom: true}
	if err := ApplyRepoFiles(b, info, wanted); err != nil {
		return nil, err
	}
	if info.SHA != "" {
		b.Revision = info.SHA
	} else if gitRef != "" {
		b.Revision = gitRef
	}
	return b, nil
}

// GitBlobSHA1 computes the git object hash (sha1("blob <size>\0<content>")).
func GitBlobSHA1(r io.Reader, size int64) (string, error) {
	h := sha1.New()
	if _, err := fmt.Fprintf(h, "blob %d\x00", size); err != nil {
		return "", err
	}
	if _, err := io.Copy(h, r); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// VerifyBundle verifies local files read-only against Hugging Face LFS SHA-256
// or git blob SHA-1 digests. It never writes to the model directory.
func VerifyBundle(ctx context.Context, b *Bundle, dirPath string) (VerifyResult, error) {
	res := VerifyResult{ID: b.ID, Repo: b.Repo, Revision: b.Revision, Dir: dirPath, OK: true}
	root, err := os.OpenRoot(dirPath)
	if err != nil {
		return res, err
	}
	defer root.Close()
	for _, f := range b.Files {
		if err := ctx.Err(); err != nil {
			return res, err
		}
		fr := VerifyFileResult{File: f.Name}
		fh, err := root.Open(f.Name)
		if err != nil {
			if errors.Is(err, fs.ErrNotExist) {
				fr.Status = "missing"
			} else {
				fr.Status = "error"
				fr.Detail = err.Error()
			}
			res.OK = false
			res.Files = append(res.Files, fr)
			continue
		}
		info, err := fh.Stat()
		if err != nil || !info.Mode().IsRegular() {
			_ = fh.Close()
			fr.Status = "error"
			if err != nil {
				fr.Detail = err.Error()
			} else {
				fr.Detail = "not a regular file"
			}
			res.OK = false
			res.Files = append(res.Files, fr)
			continue
		}
		if f.Size > 0 && info.Size() != f.Size {
			_ = fh.Close()
			fr.Status = "mismatch"
			fr.Detail = fmt.Sprintf("size %d != expected %d", info.Size(), f.Size)
			res.OK = false
			res.Files = append(res.Files, fr)
			continue
		}
		switch {
		case f.SHA256 != "":
			h := sha256.New()
			if _, err := io.Copy(h, ctxReader{ctx, fh}); err != nil {
				_ = fh.Close()
				return res, err
			}
			got := hex.EncodeToString(h.Sum(nil))
			fr.Hash = "sha256:" + got
			if !strings.EqualFold(got, f.SHA256) {
				fr.Status = "mismatch"
				fr.Detail = fmt.Sprintf("sha256 %s != %s", got, f.SHA256)
				res.OK = false
			} else {
				fr.Status = "ok"
			}
		case f.BlobID != "":
			got, err := GitBlobSHA1(ctxReader{ctx, fh}, info.Size())
			if err != nil {
				_ = fh.Close()
				return res, err
			}
			fr.Hash = "sha1:" + got
			if !strings.EqualFold(got, f.BlobID) {
				fr.Status = "mismatch"
				fr.Detail = fmt.Sprintf("blob sha1 %s != %s", got, f.BlobID)
				res.OK = false
			} else {
				fr.Status = "ok"
			}
		default:
			fr.Status = "ok-size"
			fr.Detail = "no hash published"
		}
		_ = fh.Close()
		res.Files = append(res.Files, fr)
	}
	return res, nil
}

type ctxReader struct {
	ctx context.Context
	r   io.Reader
}

func (c ctxReader) Read(p []byte) (int, error) {
	if err := c.ctx.Err(); err != nil {
		return 0, err
	}
	return c.r.Read(p)
}

func targetDir(b *Bundle, opts PullOptions) string {
	if opts.ExactDir != "" {
		return opts.ExactDir
	}
	root := opts.RootDir
	if root == "" {
		root = "/models"
	}
	return filepath.Join(root, b.Dir)
}

// TargetDir returns the directory where b's files live under opts.
func TargetDir(b *Bundle, opts PullOptions) string {
	return targetDir(b, opts)
}

// Pull downloads or resumes every file in b into TargetDir(b, opts).
// Existing files are verified and never overwritten or deleted.
func Pull(ctx context.Context, b *Bundle, opts PullOptions) error {
	dirPath := targetDir(b, opts)
	dir, err := OpenRoot(dirPath)
	if err != nil {
		return err
	}
	defer dir.Close()

	base := dlBase(opts.HFDLBase)
	rev := b.Revision
	if rev == "" {
		rev = "main"
	}

	var (
		progressMu sync.Mutex
		doneBytes  int64
	)
	start := time.Now()
	emit := func(phase, file string, bytes int64) {
		if opts.OnProgress == nil {
			return
		}
		elapsed := time.Since(start).Seconds()
		var speed float64
		if elapsed > 0.1 && bytes > 0 {
			speed = float64(bytes) / elapsed
		}
		opts.OnProgress(ProgressEvent{Phase: phase, File: file, Bytes: bytes, Total: b.Size, Speed: speed})
	}

	for i := range b.Files {
		f := &b.Files[i]
		curPhase := "downloading"
		downloadURL := base + "/" + b.Repo + "/resolve/" + url.PathEscape(rev) + "/" + url.PathEscape(path.Clean(f.Name))
		_, err := FetchFile(ctx, dir, downloadURL, rev, f, FetchConfig{
			Client:  opts.Client,
			Replace: opts.Replace,
			Retry:   opts.Retry,
			Streams: opts.Streams,
			Stall:   opts.Stall,
			Limit:   opts.Limit,
			Bearer:  os.Getenv("HF_TOKEN"),
			OnRetry: opts.OnRetry,
			OnPhase: func(phase string) {
				progressMu.Lock()
				curPhase = phase
				emit(phase, f.Name, doneBytes)
				progressMu.Unlock()
			},
			OnBytes: func(delta int64) {
				progressMu.Lock()
				doneBytes += delta
				emit(curPhase, f.Name, doneBytes)
				progressMu.Unlock()
			},
		})
		if err != nil {
			return err
		}
	}
	progressMu.Lock()
	emit("done", "", doneBytes)
	progressMu.Unlock()
	return nil
}
