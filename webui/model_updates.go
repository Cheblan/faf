package main

import (
	"context"
	"os"
	"slices"

	"faf/webui/internal/models"
)

func writeModelManifest(dir *os.Root, m *modelBundle) error {
	if dir == nil || m == nil || m.Repo == "" {
		return nil
	}
	files := make([]models.ManifestFile, 0, len(m.Files))
	for _, f := range m.Files {
		files = append(files, models.ManifestFile{Name: f.Name, Size: f.Size, SHA256: f.SHA256})
	}
	rev := m.pinnedRef
	if rev == "" {
		rev = "main"
	}
	return models.WriteManifest(dir, models.Manifest{
		Repo:      m.Repo,
		Revision:  rev,
		CommitSHA: m.Revision,
		Files:     files,
	})
}

func (a *app) checkModelUpdates(ctx context.Context) models.UpdateCheckResponse {
	d := &a.downloads
	d.mu.Lock()
	catalog := slices.Clone(d.models)
	client := d.client
	base := d.apiBase()
	d.mu.Unlock()

	root := a.defaultScanDirs()[0]
	var extraRoots []string
	if p := a.paths(); p != nil {
		if raw, ok := p["weights"].([]string); ok {
			extraRoots = raw
		}
	}
	scanRoots := models.UniqueRoots([]string{root}, extraRoots)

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
			files := make([]models.ManifestFile, 0, len(mc.Files))
			for _, f := range mc.Files {
				files = append(files, models.ManifestFile{Name: f.Name, Size: f.Size, SHA256: f.SHA256})
			}
			fallback = append(fallback, models.UpdateTarget{
				ID:         mc.ID,
				Dir:        mc.Dir,
				Name:       mc.Name,
				Repo:       mc.Repo,
				TrackRef:   models.DefaultTrackRef(mc.pinnedRef),
				CurrentSHA: mc.Revision,
				Files:      files,
			})
		}
	}
	return models.CheckUpdates(ctx, &client, base, scanRoots, fallback)
}
