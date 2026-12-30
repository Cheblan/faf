package models

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
)

// LocalModel describes a model directory found on disk (either matching a
// catalog entry or a custom local folder containing .faf weights).
type LocalModel struct {
	CatalogID   string   `json:"catalog_id,omitempty"`
	Name        string   `json:"name"`
	Repo        string   `json:"repo,omitempty"`
	Dir         string   `json:"dir"`
	Path        string   `json:"path"`
	Weights     []string `json:"weights,omitempty"`
	DefaultW    string   `json:"default_weights,omitempty"`
	WeightsSize int64    `json:"weights_size,omitempty"`
	HasPartial  bool     `json:"has_partial,omitempty"`
	NgramPath   string   `json:"ngram_path,omitempty"`
	TokPath     string   `json:"tokenizer_path,omitempty"`
	Custom      bool     `json:"custom,omitempty"`
}

func (m LocalModel) StatusLabel() string {
	switch {
	case len(m.Weights) > 0:
		return m.DefaultW
	case m.HasPartial:
		return "partial"
	default:
		if _, err := os.Stat(m.Path); err == nil {
			return "empty"
		}
		return "not installed"
	}
}

// DirBytes returns the total byte size of regular files directly inside dirPath
// (including .part partial downloads and sidecars).
func DirBytes(dirPath string) int64 {
	entries, err := os.ReadDir(dirPath)
	if err != nil {
		return 0
	}
	var total int64
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		if info, err := e.Info(); err == nil && info.Mode().IsRegular() {
			total += info.Size()
		}
	}
	return total
}

// InspectLocalDir inspects one model folder for .faf weights, partials, and sidecars.
func InspectLocalDir(dirPath string) (weights []string, totalBytes int64, hasPartial bool, ngram, tok string) {
	entries, err := os.ReadDir(dirPath)
	if err != nil {
		return nil, 0, false, "", ""
	}
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		name := e.Name()
		if strings.HasSuffix(name, ".part") {
			hasPartial = true
			continue
		}
		switch name {
		case "ngram.table":
			ngram = filepath.Join(dirPath, name)
		case "tokenizer.json", "tekken.json":
			if tok == "" || name == "tokenizer.json" {
				tok = filepath.Join(dirPath, name)
			}
		}
		if strings.HasSuffix(name, ".faf") && name != "vision.faf" {
			weights = append(weights, name)
			if st, err := e.Info(); err == nil && st.Size() > totalBytes {
				totalBytes = st.Size()
			}
		}
	}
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
	return weights, totalBytes, hasPartial, ngram, tok
}

// ScanLocal returns all catalog entries enriched with real on-disk status, plus
// any extra non-catalog subdirectories under modelsDir containing .faf weights.
func ScanLocal(modelsDir string) []LocalModel {
	all, _ := ScanLocalE(modelsDir)
	return all
}

// ScanLocalE is like ScanLocal but also returns any os.ReadDir error encountered
// when scanning modelsDir (such as permission denied or missing directory).
func ScanLocalE(modelsDir string) ([]LocalModel, error) {
	if modelsDir == "" {
		modelsDir = "/models"
	}
	cat, _ := LoadCatalog()
	seenDirs := make(map[string]bool, len(cat))
	out := make([]LocalModel, 0, len(cat))
	for _, e := range cat {
		p := filepath.Join(modelsDir, e.Dir)
		seenDirs[e.Dir] = true
		w, sz, part, ng, tok := InspectLocalDir(p)
		defW := ""
		if len(w) > 0 {
			defW = w[0]
		}
		out = append(out, LocalModel{
			CatalogID:   e.ID,
			Name:        e.Name,
			Repo:        e.Repo,
			Dir:         e.Dir,
			Path:        p,
			Weights:     w,
			DefaultW:    defW,
			WeightsSize: sz,
			HasPartial:  part,
			NgramPath:   ng,
			TokPath:     tok,
		})
	}
	entries, err := os.ReadDir(modelsDir)
	if err != nil {
		return out, err
	}
	var extras []LocalModel
	for _, e := range entries {
		if !e.IsDir() || strings.HasPrefix(e.Name(), ".") || seenDirs[e.Name()] {
			continue
		}
		p := filepath.Join(modelsDir, e.Name())
		w, sz, part, ng, tok := InspectLocalDir(p)
		if len(w) == 0 && !part {
			continue
		}
		defW := ""
		if len(w) > 0 {
			defW = w[0]
		}
		extras = append(extras, LocalModel{
			Name:        e.Name(),
			Dir:         e.Name(),
			Path:        p,
			Weights:     w,
			DefaultW:    defW,
			WeightsSize: sz,
			HasPartial:  part,
			NgramPath:   ng,
			TokPath:     tok,
			Custom:      true,
		})
	}
	slices.SortFunc(extras, func(a, b LocalModel) int {
		return strings.Compare(a.Dir, b.Dir)
	})
	all := append(out, extras...)
	slices.SortStableFunc(all, func(a, b LocalModel) int {
		ai := len(a.Weights) > 0 || a.HasPartial
		bi := len(b.Weights) > 0 || b.HasPartial
		if ai != bi {
			if ai {
				return -1
			}
			return 1
		}
		return 0
	})
	return all, nil
}
