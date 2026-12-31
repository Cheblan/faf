package models

import (
	"context"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"
)

const MetaFile = ".faf-model.json"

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
	ChangedFiles    []string `json:"changed_files,omitempty"`
	Error           string   `json:"error,omitempty"`
	CheckedAt       string   `json:"checked_at"`
}

type UpdateCheckResponse struct {
	Models    []UpdateItem `json:"models"`
	CheckedAt string       `json:"checked_at"`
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
		var changed []string
		compared := false
		for _, lf := range t.Files {
			rf, ok := remoteByName[lf.Name]
			if !ok {
				continue
			}
			remSHA := ""
			if rf.LFS != nil {
				remSHA = rf.LFS.SHA256
			}
			if remSHA != "" && lf.SHA256 != "" {
				compared = true
				if !strings.EqualFold(lf.SHA256, remSHA) {
					changed = append(changed, lf.Name)
				}
			} else if rf.Size > 0 && lf.Size > 0 {
				compared = true
				if lf.Size != rf.Size {
					changed = append(changed, lf.Name)
				}
			}
		}
		if compared {
			item.UpdateAvailable = len(changed) > 0
			item.ChangedFiles = changed
		} else if t.CurrentSHA != "" && info.SHA != "" && !strings.EqualFold(t.CurrentSHA, info.SHA) {
			item.UpdateAvailable = true
			if len(t.CurrentSHA) > 7 && len(info.SHA) > 7 {
				item.ChangedFiles = []string{t.CurrentSHA[:7] + " → " + info.SHA[:7]}
			} else {
				item.ChangedFiles = []string{"new revision"}
			}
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
