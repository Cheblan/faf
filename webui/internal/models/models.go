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
	Retry      bool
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
	_, name, ok := strings.Cut(repo, "/")
	if !ok || !ValidFilename(name) {
		return ""
	}
	return name
}

func ParseHFURL(raw string) (repo, ref, file string, err error) {
	u, err := url.Parse(strings.TrimSpace(raw))
	if err != nil {
		return "", "", "", errors.New("invalid Hugging Face URL")
	}
	host := strings.ToLower(u.Hostname())
	if u.Scheme != "https" || (host != "huggingface.co" && host != "hf.co") {
		return "", "", "", errors.New("only https://huggingface.co or https://hf.co URLs are allowed")
	}
	parts := strings.Split(strings.Trim(u.Path, "/"), "/")
	if len(parts) < 2 {
		return "", "", "", errors.New("expected https://huggingface.co/<owner>/<repo>")
	}
	repo = parts[0] + "/" + parts[1]
	if !ValidHFRepo(repo) {
		return "", "", "", errors.New("invalid Hugging Face repository name")
	}
	switch {
	case len(parts) == 2:
		return repo, "", "", nil
	case len(parts) >= 5 && (parts[2] == "resolve" || parts[2] == "blob"):
		ref = parts[3]
		file = strings.Join(parts[4:], "/")
		if !ValidFilename(file) || !strings.HasSuffix(file, ".faf") || file == "vision.faf" {
			return "", "", "", errors.New("direct URL must point to a root-level model weights .faf file")
		}
		return repo, ref, file, nil
	case len(parts) == 4 && parts[2] == "tree":
		return repo, parts[3], "", nil
	default:
		return "", "", "", errors.New("unsupported Hugging Face URL format")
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

func (f File) PartialName(revision string) string {
	return "." + f.Name + "." + PartialTag(revision) + ".part"
}

func SafeInfo(info fs.FileInfo, name string, partial bool) bool {
	if !info.Mode().IsRegular() {
		return false
	}
	if partial {
		return true
	}
	if nlink := uint64(0); info.Sys() != nil {
		if st, ok := info.Sys().(*syscall.Stat_t); ok {
			nlink = uint64(st.Nlink)
		}
		if nlink > 1 {
			return false
		}
	}
	return !strings.HasPrefix(name, ".")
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
	if !ValidHFRepo(repo) {
		return HFRepoInfo{}, fmt.Errorf("invalid Hugging Face repo %q", repo)
	}
	if client == nil {
		client = &http.Client{Timeout: 30 * time.Second}
	}
	u := apiBase(base) + "/api/models/" + repo + "?blobs=true"
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return HFRepoInfo{}, err
	}
	req.Header.Set("Accept", "application/json")
	if tok := strings.TrimSpace(os.Getenv("HF_TOKEN")); tok != "" {
		req.Header.Set("Authorization", "Bearer "+tok)
	}
	resp, err := client.Do(req)
	if err != nil {
		return HFRepoInfo{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return HFRepoInfo{}, fmt.Errorf("Hugging Face API returned HTTP %d for %s", resp.StatusCode, repo)
	}
	var info HFRepoInfo
	if err := json.NewDecoder(io.LimitReader(resp.Body, 8<<20)).Decode(&info); err != nil {
		return HFRepoInfo{}, fmt.Errorf("failed to parse Hugging Face response for %s: %w", repo, err)
	}
	if info.SHA == "" {
		info.SHA = "main"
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
		client = &http.Client{Timeout: 15 * time.Second}
	}
	u := apiBase(base) + "/api/collections/" + slug
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Accept", "application/json")
	if tok := strings.TrimSpace(os.Getenv("HF_TOKEN")); tok != "" {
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
		client = &http.Client{Timeout: 15 * time.Second}
	}
	u := apiBase(base) + "/api/models?author=" + url.QueryEscape(author) + "&limit=50"
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Accept", "application/json")
	if tok := strings.TrimSpace(os.Getenv("HF_TOKEN")); tok != "" {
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
		return nil, errors.New("model ID or owner/repo is required")
	}
	if strings.HasPrefix(ref, "https://") || strings.HasPrefix(ref, "http://") {
		repo, _, file, err := ParseHFURL(ref)
		if err != nil {
			return nil, err
		}
		ref = repo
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
				return nil, fmt.Errorf("invalid weights file %q", weights)
			}
			// Replace last entry (the weights file).
			if len(wanted) > 0 {
				wanted[len(wanted)-1] = weights
			} else {
				wanted = []string{weights}
			}
		}
		info, err := ResolveRepo(ctx, client, api, entry.Repo)
		if err != nil {
			return nil, err
		}
		b := &Bundle{ID: entry.ID, Name: entry.Name, Repo: entry.Repo, Dir: entry.Dir}
		if err := ApplyRepoFiles(b, info, wanted); err != nil {
			return nil, err
		}
		return b, nil
	}
	if !ValidHFRepo(ref) {
		return nil, fmt.Errorf("unknown model %q (use a catalog ID or Hugging Face owner/repo)", ref)
	}
	info, err := ResolveRepo(ctx, client, api, ref)
	if err != nil {
		return nil, err
	}
	wanted, err := PickCustomFiles(info, weights)
	if err != nil {
		return nil, err
	}
	b := &Bundle{ID: ref, Name: ref, Repo: ref, Dir: RepoDirName(ref), Custom: true}
	if err := ApplyRepoFiles(b, info, wanted); err != nil {
		return nil, err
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

	var doneBytes int64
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
		downloadURL := base + "/" + b.Repo + "/resolve/" + url.PathEscape(rev) + "/" + path.Clean(f.Name)
		if err := fetchFile(ctx, dir, downloadURL, rev, f, opts, func(delta int64) {
			doneBytes += delta
			emit("downloading", f.Name, doneBytes)
		}, func(phase string) {
			emit(phase, f.Name, doneBytes)
		}); err != nil {
			return err
		}
		if strings.HasSuffix(f.Name, ".faf") && f.Name != "vision.faf" {
			if _, err := CheckCompat(filepath.Join(dirPath, f.Name)); err != nil {
				return fmt.Errorf("%s: %w", f.Name, err)
			}
		}
	}
	emit("done", "", doneBytes)
	return nil
}

func fetchFile(
	ctx context.Context,
	dir *os.Root,
	downloadURL, revision string,
	f *File,
	opts PullOptions,
	addBytes func(int64),
	setPhase func(string),
) error {
	if _, err := dir.Lstat(f.Name); err == nil {
		setPhase("verifying")
		fh, err := dir.Open(f.Name)
		if err != nil {
			return err
		}
		defer fh.Close()
		info, err := fh.Stat()
		if err != nil {
			return err
		}
		if !info.Mode().IsRegular() {
			return fmt.Errorf("%s is not a regular file", f.Name)
		}
		if f.Size > 0 && info.Size() != f.Size {
			return fmt.Errorf("%s exists with unexpected size (%d != %d)", f.Name, info.Size(), f.Size)
		}
		if f.SHA256 != "" {
			h := sha256.New()
			if _, err := io.Copy(h, ctxReader{ctx, fh}); err != nil {
				return err
			}
			got := hex.EncodeToString(h.Sum(nil))
			if !strings.EqualFold(got, f.SHA256) {
				return fmt.Errorf("%s SHA-256 mismatch (got %s, want %s)", f.Name, got, f.SHA256)
			}
		}
		addBytes(info.Size())
		return nil
	} else if !errors.Is(err, fs.ErrNotExist) {
		return err
	}

	partName := f.PartialName(revision)
	fh, err := dir.OpenFile(partName, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return err
	}
	defer fh.Close()
	info, err := fh.Stat()
	if err != nil {
		return err
	}
	offset := info.Size()
	if f.Size > 0 && offset > f.Size {
		if err := fh.Truncate(0); err != nil {
			return err
		}
		offset = 0
	}

	h := sha256.New()
	needHash := f.SHA256 != ""
	if needHash && offset > 0 {
		setPhase("verifying")
		buf := make([]byte, 1<<20)
		var rem = offset
		for rem > 0 {
			n := int64(len(buf))
			if n > rem {
				n = rem
			}
			k, rerr := fh.Read(buf[:n])
			if k > 0 {
				h.Write(buf[:k])
				addBytes(int64(k))
				rem -= int64(k)
			}
			if rerr != nil {
				return rerr
			}
		}
	} else {
		// Always seek to offset so resuming a file without SHA-256 appends
		// instead of overwriting from byte 0. (Fix from PR #82 / SUNsung.)
		if _, err := fh.Seek(offset, io.SeekStart); err != nil {
			return err
		}
		if offset > 0 {
			addBytes(offset)
		}
	}

	if f.Size == 0 || offset < f.Size {
		setPhase("downloading")
		client := http.Client{}
		if opts.Client != nil {
			client = *opts.Client
		}
		var reqClient http.Client
		if opts.Retry {
			base := client
			reqClient = http.Client{
				Transport: &RetryTransport{
					Client:  base,
					File:    f.Name,
					Size:    f.Size,
					Stall:   opts.Stall,
					Limit:   opts.Limit,
					OnRetry: opts.OnRetry,
				},
			}
		} else {
			reqClient = client
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, downloadURL, nil)
		if err != nil {
			return err
		}
		if offset > 0 {
			req.Header.Set("Range", fmt.Sprintf("bytes=%d-", offset))
		}
		if tok := strings.TrimSpace(os.Getenv("HF_TOKEN")); tok != "" {
			req.Header.Set("Authorization", "Bearer "+tok)
		}
		resp, err := reqClient.Do(req)
		if err != nil {
			return err
		}
		defer resp.Body.Close()

		if offset > 0 && resp.StatusCode == http.StatusOK {
			if err := fh.Truncate(0); err != nil {
				return err
			}
			if _, err := fh.Seek(0, io.SeekStart); err != nil {
				return err
			}
			h.Reset()
			addBytes(-offset)
			offset = 0
		} else if offset > 0 && resp.StatusCode != http.StatusPartialContent {
			return fmt.Errorf("cannot resume %s at byte %d: HTTP %d", f.Name, offset, resp.StatusCode)
		} else if resp.StatusCode != http.StatusOK && resp.StatusCode != http.StatusPartialContent {
			return fmt.Errorf("download %s: HTTP %d", f.Name, resp.StatusCode)
		}

		buf := make([]byte, 1<<20)
		for {
			if err := ctx.Err(); err != nil {
				return err
			}
			n, rerr := resp.Body.Read(buf)
			if n > 0 {
				if _, werr := fh.Write(buf[:n]); werr != nil {
					return werr
				}
				if needHash {
					h.Write(buf[:n])
				}
				offset += int64(n)
				addBytes(int64(n))
			}
			if rerr == io.EOF {
				break
			}
			if rerr != nil {
				return rerr
			}
		}
	}

	if f.Size > 0 && offset != f.Size {
		return fmt.Errorf("incomplete download for %s (%d != %d bytes; .part kept)", f.Name, offset, f.Size)
	}
	if needHash {
		got := hex.EncodeToString(h.Sum(nil))
		if !strings.EqualFold(got, f.SHA256) {
			return fmt.Errorf("%s SHA-256 mismatch (got %s, want %s; .part kept)", f.Name, got, f.SHA256)
		}
	}
	if err := fh.Sync(); err != nil {
		return err
	}
	if err := fh.Close(); err != nil {
		return err
	}
	return dir.Rename(partName, f.Name)
}
