package models

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"
)

const (
	MetaFile = ".faf-model.json"
	// maxInlineHashBytes caps on-the-fly hashing during check-updates so multi-GB
	// .faf weights without .faf-model.json stay instant (size-checked instead).
	maxInlineHashBytes = 16 << 20
)

type ManifestFile struct {
	Name   string `json:"name"`
	Size   int64  `json:"size"`
	SHA256 string `json:"sha256,omitempty"`
}

type Manifest struct {
	Repo         string         `json:"repo"`
	Revision     string         `json:"revision"`
	CommitSHA    string         `json:"commit_sha,omitempty"`
	Files        []ManifestFile `json:"files"`
	DownloadedAt string         `json:"downloaded_at"`
}

type UpdateTarget struct {
	ID         string
	Dir        string
	LocalDir   string
	Name       string
	Repo       string
	TrackRef   string
	CurrentSHA string
	Files      []ManifestFile
}

type UpdateItem struct {
	ID              string   `json:"id,omitempty"`
	Dir             string   `json:"dir"`
	LocalDir        string   `json:"local_dir,omitempty"`
	Name            string   `json:"name"`
	Repo            string   `json:"repo"`
	TrackRef        string   `json:"track_ref"`
	CurrentSHA      string   `json:"current_sha,omitempty"`
	LatestSHA       string   `json:"latest_sha,omitempty"`
	UpdateAvailable bool     `json:"update_available"`
	Unverified      bool     `json:"unverified,omitempty"`
	Note            string   `json:"note,omitempty"`
	ChangedFiles    []string `json:"changed_files,omitempty"`
	Error           string   `json:"error,omitempty"`
	CheckedAt       string   `json:"checked_at"`
}

type UpdateCheckResponse struct {
	Models    []UpdateItem `json:"models"`
	CheckedAt string       `json:"checked_at"`
}

// BuildFallbackTargets constructs fallback UpdateTargets for installed catalog
// models that do not yet have a .faf-model.json manifest, populating actual local
// file sizes from disk.
func BuildFallbackTargets(local []LocalModel) []UpdateTarget {
	var fallback []UpdateTarget
	for _, lm := range local {
		if len(lm.Weights) == 0 || lm.CatalogID == "" || lm.Repo == "" {
			continue
		}
		entry, ok, _ := FindCatalog(lm.CatalogID)
		if !ok {
			continue
		}
		var root *os.Root
		if lm.Path != "" {
			root, _ = os.OpenRoot(lm.Path)
		}
		files := make([]ManifestFile, 0, len(entry.Files))
		for _, fn := range entry.Files {
			if !ValidFilename(fn) {
				continue
			}
			mf := ManifestFile{Name: fn}
			if root != nil {
				if info, err := root.Stat(fn); err == nil && info.Mode().IsRegular() {
					mf.Size = info.Size()
				}
			}
			files = append(files, mf)
		}
		if root != nil {
			_ = root.Close()
		}
		fallback = append(fallback, UpdateTarget{
			ID:       entry.ID,
			Dir:      entry.Dir,
			LocalDir: filepath.Clean(lm.Path),
			Name:     entry.Name,
			Repo:     entry.Repo,
			TrackRef: "main",
			Files:    files,
		})
	}
	return fallback
}

func hashLocalSmallFileRoot(root *os.Root, name string, maxBytes int64) (sha256Hex, blobSHA1Hex string, size int64, ok bool) {
	if root == nil || !ValidFilename(name) {
		return "", "", 0, false
	}
	info, err := root.Stat(name)
	if err != nil || !info.Mode().IsRegular() {
		return "", "", 0, false
	}
	size = info.Size()
	if size > maxBytes {
		return "", "", size, false
	}
	f, err := root.Open(name)
	if err != nil {
		return "", "", size, false
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, io.LimitReader(f, size+1)); err != nil {
		return "", "", size, false
	}
	sha256Hex = hex.EncodeToString(h.Sum(nil))
	if _, err := f.Seek(0, io.SeekStart); err == nil {
		if got, err := GitBlobSHA1(io.LimitReader(f, size+1), size); err == nil {
			blobSHA1Hex = got
		}
	}
	return sha256Hex, blobSHA1Hex, size, true
}

func DefaultTrackRef(rev string) string {
	r := strings.TrimSpace(rev)
	if r == "" || isHexSHA40(r) {
		return "main"
	}
	return r
}

func WriteManifest(dir *os.Root, m Manifest) error {
	if dir == nil || strings.TrimSpace(m.Repo) == "" {
		return nil
	}
	if m.Revision == "" {
		m.Revision = "main"
	}
	if m.DownloadedAt == "" {
		m.DownloadedAt = time.Now().UTC().Format(time.RFC3339)
	}
	data, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return err
	}
	f, err := dir.OpenFile(MetaFile, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		return err
	}
	if _, err := f.Write(data); err != nil {
		_ = f.Close()
		return err
	}
	return f.Close()
}

func WriteManifestPath(dirPath string, m Manifest) error {
	if strings.TrimSpace(dirPath) == "" || strings.TrimSpace(m.Repo) == "" {
		return nil
	}
	root, err := os.OpenRoot(dirPath)
	if err != nil {
		return err
	}
	defer root.Close()
	return WriteManifest(root, m)
}

func CheckUpdates(ctx context.Context, client *http.Client, base string, scanRoots []string, fallback []UpdateTarget) UpdateCheckResponse {
	now := time.Now().UTC().Format(time.RFC3339)
	seen := make(map[string]bool)
	var targets []UpdateTarget

	// Prefer explicit .faf-model.json manifests inside scanned model dirs.
	for _, scanRoot := range scanRoots {
		if strings.TrimSpace(scanRoot) == "" {
			continue
		}
		entries, err := os.ReadDir(scanRoot)
		if err != nil {
			continue
		}
		for _, de := range entries {
			if !de.IsDir() || strings.HasPrefix(de.Name(), ".") {
				continue
			}
			fullDir := filepath.Clean(filepath.Join(scanRoot, de.Name()))
			if seen[fullDir] {
				continue
			}
			root, err := os.OpenRoot(fullDir)
			if err != nil {
				continue
			}
			raw, err := root.ReadFile(MetaFile)
			_ = root.Close()
			if err != nil {
				continue
			}
			var mm Manifest
			if json.Unmarshal(raw, &mm) != nil || strings.TrimSpace(mm.Repo) == "" {
				continue
			}
			t := UpdateTarget{
				Dir:        de.Name(),
				LocalDir:   fullDir,
				Name:       mm.Repo,
				Repo:       mm.Repo,
				TrackRef:   DefaultTrackRef(mm.Revision),
				CurrentSHA: mm.CommitSHA,
				Files:      mm.Files,
			}
			for _, fb := range fallback {
				fbPath := filepath.Clean(fb.LocalDir)
				samePath := fb.LocalDir != "" && fbPath == fullDir
				sameFallback := fb.LocalDir == "" && fb.Dir == de.Name()
				if (samePath || sameFallback) && strings.EqualFold(fb.Repo, mm.Repo) {
					t.ID = fb.ID
					if fb.Name != "" {
						t.Name = fb.Name
					}
					break
				}
			}
			seen[fullDir] = true
			targets = append(targets, t)
		}
	}

	// Add fallback targets (installed catalog bundles without .faf-model.json yet).
	for _, fb := range fallback {
		if strings.TrimSpace(fb.Repo) == "" {
			continue
		}
		key := fb.LocalDir
		if key != "" {
			key = filepath.Clean(key)
		} else {
			key = fb.Dir
		}
		if seen[key] {
			continue
		}
		fb.LocalDir = filepath.Clean(fb.LocalDir)
		if key != fb.Dir && fb.LocalDir == "." {
			fb.LocalDir = ""
		}
		fb.TrackRef = DefaultTrackRef(fb.TrackRef)
		seen[key] = true
		targets = append(targets, fb)
	}

	items := make([]UpdateItem, 0, len(targets))
	repoCache := make(map[string]HFRepoInfo)
	repoErrs := make(map[string]error)
	var rateLimitErr error

	for _, t := range targets {
		item := UpdateItem{
			ID:         t.ID,
			Dir:        t.Dir,
			LocalDir:   t.LocalDir,
			Name:       t.Name,
			Repo:       t.Repo,
			TrackRef:   t.TrackRef,
			CurrentSHA: t.CurrentSHA,
			CheckedAt:  now,
		}
		key := strings.ToLower(t.Repo) + "@" + t.TrackRef
		info, ok := repoCache[key]
		err := repoErrs[key]
		if !ok && err == nil {
			if rateLimitErr != nil {
				err = rateLimitErr
			} else {
				info, err = ResolveRepoRef(ctx, client, base, t.Repo, t.TrackRef)
				if err != nil {
					repoErrs[key] = err
					if errors.Is(err, ErrRateLimited) {
						rateLimitErr = err
					}
				} else {
					repoCache[key] = info
				}
			}
		}
		if err != nil {
			item.Error = err.Error()
			items = append(items, item)
			continue
		}
		item.LatestSHA = info.SHA

		remoteByName := make(map[string]HFRepoFile, len(info.Siblings))
		for _, s := range info.Siblings {
			remoteByName[s.RFilename] = s
		}
		localDir := t.LocalDir
		if localDir == "" {
			for _, sr := range scanRoots {
				if strings.TrimSpace(sr) == "" || !ValidDirName(t.Dir) {
					continue
				}
				cand := filepath.Join(sr, t.Dir)
				if fi, err := os.Stat(cand); err == nil && fi.IsDir() {
					localDir = filepath.Clean(cand)
					item.LocalDir = localDir
					break
				}
			}
		}
		var localRoot *os.Root
		if localDir != "" {
			localRoot, _ = os.OpenRoot(localDir)
		}

		var changed []string
		exactCompared, sizeOnlyNoHash := 0, 0
		for _, lf := range t.Files {
			if !ValidFilename(lf.Name) {
				continue
			}
			rf, ok := remoteByName[lf.Name]
			if !ok {
				continue
			}
			remSHA := ""
			if rf.LFS != nil {
				remSHA = rf.LFS.SHA256
			}
			if lf.Size <= 0 && localRoot != nil {
				if fi, err := localRoot.Stat(lf.Name); err == nil && fi.Mode().IsRegular() {
					lf.Size = fi.Size()
				}
			}
			switch {
			case remSHA != "" && lf.SHA256 != "":
				exactCompared++
				if !strings.EqualFold(lf.SHA256, remSHA) {
					changed = append(changed, lf.Name)
				}
			case remSHA != "" && localRoot != nil && lf.Size > 0 && lf.Size <= maxInlineHashBytes:
				if gotSHA256, _, _, ok := hashLocalSmallFileRoot(localRoot, lf.Name, maxInlineHashBytes); ok {
					exactCompared++
					if !strings.EqualFold(gotSHA256, remSHA) {
						changed = append(changed, lf.Name)
					}
				} else if rf.Size > 0 {
					sizeOnlyNoHash++
					if lf.Size != rf.Size {
						changed = append(changed, lf.Name)
					}
				}
			case remSHA == "" && rf.BlobID != "" && localRoot != nil && lf.Size > 0 && lf.Size <= maxInlineHashBytes:
				if _, gotBlob, _, ok := hashLocalSmallFileRoot(localRoot, lf.Name, maxInlineHashBytes); ok && gotBlob != "" {
					exactCompared++
					if !strings.EqualFold(gotBlob, rf.BlobID) {
						changed = append(changed, lf.Name)
					}
				} else if rf.Size > 0 {
					sizeOnlyNoHash++
					if lf.Size != rf.Size {
						changed = append(changed, lf.Name)
					}
				}
			case rf.Size > 0 && lf.Size > 0:
				sizeOnlyNoHash++
				if lf.Size != rf.Size {
					changed = append(changed, lf.Name)
				}
			}
		}
		if localRoot != nil {
			_ = localRoot.Close()
		}

		sameCommit := t.CurrentSHA != "" && info.SHA != "" && strings.EqualFold(t.CurrentSHA, info.SHA)
		switch {
		case len(changed) > 0:
			item.UpdateAvailable = true
			item.ChangedFiles = changed
		case sameCommit:
			// Exact same commit SHA: guaranteed up to date.
		case sizeOnlyNoHash > 0:
			item.Unverified = true
			if t.CurrentSHA == "" || info.SHA == "" {
				item.Note = "no local manifest; file sizes match only (update/verify to track checksums)"
			} else {
				item.Note = "new commit, but file size matches (no SHA-256 published)"
			}
		case exactCompared > 0:
			// Every compared file matched exact SHA-256 or Git Blob SHA-1.
		case t.CurrentSHA != "" && info.SHA != "" && !sameCommit:
			item.UpdateAvailable = true
			if len(t.CurrentSHA) > 7 && len(info.SHA) > 7 {
				item.ChangedFiles = []string{t.CurrentSHA[:7] + " → " + info.SHA[:7]}
			} else {
				item.ChangedFiles = []string{"new revision"}
			}
		default:
			item.Error = "no local manifest or file size/checksum to compare"
		}
		items = append(items, item)
	}
	return UpdateCheckResponse{Models: items, CheckedAt: now}
}

// UniqueRoots returns cleaned deduplicated roots preserving order.
func UniqueRoots(roots ...[]string) []string {
	var out []string
	for _, grp := range roots {
		for _, r := range grp {
			r = strings.TrimSpace(r)
			if r == "" {
				continue
			}
			c := filepath.Clean(r)
			if !slices.Contains(out, c) {
				out = append(out, c)
			}
		}
	}
	return out
}
