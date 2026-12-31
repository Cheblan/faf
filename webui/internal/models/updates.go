package models

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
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
		files := make([]ManifestFile, 0, len(entry.Files))
		for _, fn := range entry.Files {
			mf := ManifestFile{Name: fn}
			if lm.Path != "" {
				if info, err := os.Stat(filepath.Join(lm.Path, fn)); err == nil && info.Mode().IsRegular() {
					mf.Size = info.Size()
				}
			}
			files = append(files, mf)
		}
		fallback = append(fallback, UpdateTarget{
			ID:       entry.ID,
			Dir:      entry.Dir,
			LocalDir: lm.Path,
			Name:     entry.Name,
			Repo:     entry.Repo,
			TrackRef: "main",
			Files:    files,
		})
	}
	return fallback
}

func hashLocalSmallFile(path string, maxBytes int64) (sha256Hex, blobSHA1Hex string, size int64, ok bool) {
	info, err := os.Stat(path)
	if err != nil || !info.Mode().IsRegular() {
		return "", "", 0, false
	}
	size = info.Size()
	if size > maxBytes {
		return "", "", size, false
	}
	f, err := os.Open(path)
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
			fullDir := filepath.Join(scanRoot, de.Name())
			raw, err := os.ReadFile(filepath.Join(fullDir, MetaFile))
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
				if fb.Dir == de.Name() && strings.EqualFold(fb.Repo, mm.Repo) {
					t.ID = fb.ID
					if fb.Name != "" {
						t.Name = fb.Name
					}
					break
				}
			}
			seen[de.Name()] = true
			targets = append(targets, t)
		}
	}

	// Add fallback targets (installed catalog bundles without .faf-model.json yet).
	for _, fb := range fallback {
		if seen[fb.Dir] || strings.TrimSpace(fb.Repo) == "" {
			continue
		}
		fb.TrackRef = DefaultTrackRef(fb.TrackRef)
		seen[fb.Dir] = true
		targets = append(targets, fb)
	}

	items := make([]UpdateItem, 0, len(targets))
	repoCache := make(map[string]HFRepoInfo)
	repoErrs := make(map[string]error)
	for _, t := range targets {
		item := UpdateItem{
			ID:         t.ID,
			Dir:        t.Dir,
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
			info, err = ResolveRepoRef(ctx, client, base, t.Repo, t.TrackRef)
			if err != nil {
				repoErrs[key] = err
			} else {
				repoCache[key] = info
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
				cand := filepath.Join(sr, t.Dir)
				if fi, err := os.Stat(cand); err == nil && fi.IsDir() {
					localDir = cand
					break
				}
			}
		}
		var changed []string
		exactCompared, sizeCompared := 0, 0
		for _, lf := range t.Files {
			rf, ok := remoteByName[lf.Name]
			if !ok {
				continue
			}
			remSHA := ""
			if rf.LFS != nil {
				remSHA = rf.LFS.SHA256
			}
			localPath := ""
			if localDir != "" {
				localPath = filepath.Join(localDir, lf.Name)
			}
			if lf.Size <= 0 && localPath != "" {
				if fi, err := os.Stat(localPath); err == nil && fi.Mode().IsRegular() {
					lf.Size = fi.Size()
				}
			}
			switch {
			case remSHA != "" && lf.SHA256 != "":
				exactCompared++
				if !strings.EqualFold(lf.SHA256, remSHA) {
					changed = append(changed, lf.Name)
				}
			case remSHA != "" && localPath != "" && lf.Size > 0 && lf.Size <= maxInlineHashBytes:
				if gotSHA256, _, _, ok := hashLocalSmallFile(localPath, maxInlineHashBytes); ok {
					exactCompared++
					if !strings.EqualFold(gotSHA256, remSHA) {
						changed = append(changed, lf.Name)
					}
				} else if rf.Size > 0 {
					sizeCompared++
					if lf.Size != rf.Size {
						changed = append(changed, lf.Name)
					}
				}
			case remSHA == "" && rf.BlobID != "" && localPath != "" && lf.Size > 0 && lf.Size <= maxInlineHashBytes:
				if _, gotBlob, _, ok := hashLocalSmallFile(localPath, maxInlineHashBytes); ok && gotBlob != "" {
					exactCompared++
					if !strings.EqualFold(gotBlob, rf.BlobID) {
						changed = append(changed, lf.Name)
					}
				} else if rf.Size > 0 {
					sizeCompared++
					if lf.Size != rf.Size {
						changed = append(changed, lf.Name)
					}
				}
			case rf.Size > 0 && lf.Size > 0:
				sizeCompared++
				if lf.Size != rf.Size {
					changed = append(changed, lf.Name)
				}
			}
		}
		switch {
		case len(changed) > 0:
			item.UpdateAvailable = true
			item.ChangedFiles = changed
		case exactCompared == 0 && t.CurrentSHA != "" && info.SHA != "" && !strings.EqualFold(t.CurrentSHA, info.SHA):
			item.UpdateAvailable = true
			if len(t.CurrentSHA) > 7 && len(info.SHA) > 7 {
				item.ChangedFiles = []string{t.CurrentSHA[:7] + " → " + info.SHA[:7]}
			} else {
				item.ChangedFiles = []string{"new revision"}
			}
		case sizeCompared > 0 && (t.CurrentSHA == "" || info.SHA == ""):
			item.Unverified = true
			item.Note = "no local manifest; file sizes match only (re-pull/update to track checksums)"
		case exactCompared == 0 && (t.CurrentSHA == "" || info.SHA == ""):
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
