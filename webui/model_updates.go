package main

import (
	"context"
	"log"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"faf/webui/internal/models"
	"faf/webui/internal/profiles"
)

func writeModelManifest(dir *os.Root, m *modelBundle) error {
	if dir == nil || m == nil || m.Repo == "" {
		return nil
	}
	files := make([]models.ManifestFile, 0, len(m.Files))
	for _, f := range m.Files {
		files = append(files, models.ManifestFile{Name: f.Name, Size: f.Size, SHA256: f.SHA256})
	}
	rev := models.DefaultTrackRef(m.pinnedRef)
	return models.WriteManifest(dir, models.Manifest{
		Repo:      m.Repo,
		Revision:  rev,
		CommitSHA: m.Revision,
		Files:     files,
	})
}

func (a *app) modelDirInUseLocked(dirPath string) string {
	if !a.engineRunningLocked() {
		return ""
	}
	baseRoot := ""
	if dirs := a.defaultScanDirs(); len(dirs) > 0 {
		baseRoot = dirs[0]
	}
	cleanDir := filepath.Clean(dirPath)
	if rp, err := filepath.EvalSymlinks(cleanDir); err == nil {
		cleanDir = filepath.Clean(rp)
	}
	matchesDir := func(p string) bool {
		p = strings.TrimSpace(p)
		if p == "" || p == "off" {
			return false
		}
		if strings.HasPrefix(p, "~/") {
			if home, err := os.UserHomeDir(); err == nil && home != "" {
				p = filepath.Join(home, p[2:])
			}
		} else if !filepath.IsAbs(p) && baseRoot != "" {
			p = filepath.Join(baseRoot, p)
		}
		c := filepath.Clean(p)
		if rp, err := filepath.EvalSymlinks(c); err == nil {
			c = filepath.Clean(rp)
		}
		return c == cleanDir || strings.HasPrefix(c, cleanDir+string(filepath.Separator))
	}
	keys := []string{"weights", "tokenizer", "ngram", "vision", "lora"}
	checkConf := func(data []byte, label string) string {
		eff, _ := a.values(data)
		for _, k := range keys {
			if matchesDir(eff[k]) {
				return label
			}
		}
		return ""
	}
	if data, err := os.ReadFile(filepath.Join(a.dir, profiles.ActiveFile)); err == nil {
		label := profiles.Active(a.dir)
		if label == "" {
			label = profiles.ActiveFile
		}
		if who := checkConf(data, label); who != "" {
			return who
		}
	}
	for _, other := range a.names() {
		if !a.uses(other) {
			continue
		}
		if data, err := a.read(other); err == nil {
			if who := checkConf(data, other); who != "" {
				return who
			}
		}
	}
	return ""
}

func (a *app) checkModelUpdates(ctx context.Context) models.UpdateCheckResponse {
	if ctx.Err() != nil {
		return models.UpdateCheckResponse{Models: []models.UpdateItem{}}
	}
	d := &a.downloads
	for {
		d.mu.Lock()
		if ch := d.checkDone; ch != nil {
			d.mu.Unlock()
			select {
			case <-ch:
				d.mu.Lock()
				res := d.checkLast
				d.mu.Unlock()
				return res
			case <-ctx.Done():
				return models.UpdateCheckResponse{Models: []models.UpdateItem{}}
			}
		}
		ch := make(chan struct{})
		d.checkDone = ch
		catalog := slices.Clone(d.models)
		client := d.client
		base := d.apiBase()
		d.mu.Unlock()

		// Run the shared flight in a goroutine with a detached context so every
		// caller (including the leader) returns immediately on its own ctx.Done()
		// without cancelling other waiters or poisoning checkLast.
		flightCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 2*time.Minute)
		root := a.defaultScanDirs()[0]
		scanRoots := models.UniqueRoots([]string{root}, a.scanDirs())
		go func() {
			defer cancel()
			var fallback []models.UpdateTarget
			if b, err := openModelRoot(root); err == nil {
				defer b.Close()
				for _, m := range catalog {
					if m.Repo == "" {
						continue
					}
					mc := m
					mc.Files = slices.Clone(m.Files)
					if err := mc.inspect(b); err != nil || !mc.Installed {
						continue
					}
					allVerified := len(mc.Files) > 0
					files := make([]models.ManifestFile, 0, len(mc.Files))
					for _, f := range mc.Files {
						mf := models.ManifestFile{Name: f.Name}
						info, statErr := b.Lstat(filepath.Join(mc.Dir, f.Name))
						stillChecked := statErr == nil && f.checked != nil &&
							os.SameFile(info, f.checked) && info.ModTime().Equal(f.checked.ModTime())
						if stillChecked {
							// Only trust catalog hash/size when this exact local file still matches the verified FileInfo.
							mf.Size = f.Size
							mf.SHA256 = f.SHA256
						} else {
							allVerified = false
							if statErr == nil && info.Mode().IsRegular() {
								mf.Size = info.Size()
							}
						}
						files = append(files, mf)
					}
					curSHA := ""
					if allVerified {
						curSHA = mc.Revision
					}
					fallback = append(fallback, models.UpdateTarget{
						ID:         mc.ID,
						Dir:        mc.Dir,
						LocalDir:   filepath.Join(root, mc.Dir),
						Name:       mc.Name,
						Repo:       mc.Repo,
						TrackRef:   models.DefaultTrackRef(mc.pinnedRef),
						CurrentSHA: curSHA,
						Files:      files,
					})
				}
			}
			res := models.CheckUpdates(flightCtx, &client, base, scanRoots, fallback)
			flightErr := flightCtx.Err()
			for _, it := range res.Models {
				if it.Error != "" {
					log.Printf("model update check %s: %s", it.Dir, it.Error)
				}
			}
			d.mu.Lock()
			if flightErr == nil {
				d.checkLast = res
			}
			d.checkDone = nil
			close(ch)
			d.mu.Unlock()
		}()
		select {
		case <-ch:
			d.mu.Lock()
			res := d.checkLast
			d.mu.Unlock()
			return res
		case <-ctx.Done():
			return models.UpdateCheckResponse{Models: []models.UpdateItem{}}
		}
	}
}
