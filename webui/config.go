// Persistent WebUI settings (setup completion and model scan roots) stored in .webui.json.
package main

import (
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

const maxScanDirs = 16

type webuiConfig struct {
	SetupDone bool     `json:"setup_done"`
	ScanDirs  []string `json:"scan_dirs"`
}

type scanDirInfo struct {
	Path     string `json:"path"`
	Exists   bool   `json:"exists"`
	Readable bool   `json:"readable"`
	Models   int    `json:"models"`
}

type webuiConfigResponse struct {
	SetupDone       bool          `json:"setup_done"`
	ScanDirs        []string      `json:"scan_dirs"`
	ScanDirStatus   []scanDirInfo `json:"scan_dir_status"`
	DefaultScanDirs []string      `json:"default_scan_dirs"`
	Runtime         string        `json:"runtime"`
	Target          string        `json:"target"`
	ProfilesDir     string        `json:"profiles_dir"`
}

func (a *app) webuiConfigPath() string {
	return filepath.Join(a.dir, ".webui.json")
}

func (a *app) defaultScanDirs() []string {
	root := strings.TrimSpace(a.modelsDir)
	if root == "" {
		root = "/models"
	}
	return []string{filepath.Clean(root)}
}

func cleanScanDirs(dirs []string) ([]string, error) {
	if len(dirs) == 0 {
		return nil, fail(400, "at least one scan folder is required")
	}
	if len(dirs) > maxScanDirs {
		return nil, fail(400, "at most %d scan folders are allowed", maxScanDirs)
	}
	out := make([]string, 0, len(dirs))
	seen := make(map[string]bool, len(dirs))
	for _, raw := range dirs {
		p := strings.TrimSpace(raw)
		if p == "" {
			return nil, fail(400, "scan folder path cannot be empty")
		}
		if !filepath.IsAbs(p) {
			return nil, fail(400, "scan folder %q must be an absolute path", p)
		}
		cleaned := filepath.Clean(p)
		if !seen[cleaned] {
			seen[cleaned] = true
			out = append(out, cleaned)
		}
	}
	return out, nil
}

func (a *app) loadWebuiConfigLocked() webuiConfig {
	def := a.defaultScanDirs()
	data, err := os.ReadFile(a.webuiConfigPath())
	if err != nil {
		return webuiConfig{SetupDone: false, ScanDirs: def}
	}
	var cfg webuiConfig
	if err := json.Unmarshal(data, &cfg); err != nil {
		return webuiConfig{SetupDone: false, ScanDirs: def}
	}
	cleaned, err := cleanScanDirs(cfg.ScanDirs)
	if err != nil {
		cfg.ScanDirs = def
	} else {
		cfg.ScanDirs = cleaned
	}
	return cfg
}

func (a *app) loadWebuiConfig() webuiConfig {
	a.configMu.Lock()
	defer a.configMu.Unlock()
	return a.loadWebuiConfigLocked()
}

func (a *app) scanDirs() []string {
	return a.loadWebuiConfig().ScanDirs
}

func inspectScanDir(root string) scanDirInfo {
	info := scanDirInfo{Path: root}
	st, err := os.Stat(root)
	if err != nil || !st.IsDir() {
		return info
	}
	info.Exists = true
	if _, err := os.ReadDir(root); err != nil {
		return info
	}
	info.Readable = true

	visited := 0
	const maxVisited = 4096
	_ = filepath.WalkDir(root, func(p string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return nil
		}
		if visited >= maxVisited {
			return fs.SkipAll
		}
		visited++
		rel, relErr := filepath.Rel(root, p)
		if relErr != nil || rel == "." {
			return nil
		}
		depth := strings.Count(rel, string(filepath.Separator)) + 1
		name := d.Name()
		if d.IsDir() {
			if strings.HasPrefix(name, ".") || name == "prompt-cache" || depth >= 4 {
				return filepath.SkipDir
			}
			return nil
		}
		if strings.HasSuffix(name, ".faf") && name != "vision.faf" {
			info.Models++
		}
		return nil
	})
	return info
}

func (a *app) buildWebuiConfigResponse(cfg webuiConfig) webuiConfigResponse {
	statuses := make([]scanDirInfo, 0, len(cfg.ScanDirs))
	for _, d := range cfg.ScanDirs {
		statuses = append(statuses, inspectScanDir(d))
	}
	return webuiConfigResponse{
		SetupDone:       cfg.SetupDone,
		ScanDirs:        slices.Clone(cfg.ScanDirs),
		ScanDirStatus:   statuses,
		DefaultScanDirs: a.defaultScanDirs(),
		Runtime:         a.rt.kind(),
		Target:          a.rt.target(),
		ProfilesDir:     a.dir,
	}
}

func (a *app) webuiConfigResponse() webuiConfigResponse {
	return a.buildWebuiConfigResponse(a.loadWebuiConfig())
}

func (a *app) saveWebuiConfig(setupDone *bool, scanDirs *[]string) (webuiConfigResponse, error) {
	a.configMu.Lock()
	defer a.configMu.Unlock()

	cfg := a.loadWebuiConfigLocked()
	if scanDirs != nil {
		cleaned, err := cleanScanDirs(*scanDirs)
		if err != nil {
			return webuiConfigResponse{}, err
		}
		cfg.ScanDirs = cleaned
	}
	if setupDone != nil {
		cfg.SetupDone = *setupDone
	}

	data, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		return webuiConfigResponse{}, err
	}
	data = append(data, '\n')

	tmp, err := os.CreateTemp(a.dir, ".webui-*.tmp")
	if err != nil {
		return webuiConfigResponse{}, err
	}
	tmpName := tmp.Name()
	cleanup := func() {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
	}
	if _, err := tmp.Write(data); err != nil {
		cleanup()
		return webuiConfigResponse{}, err
	}
	if err := tmp.Chmod(0o644); err != nil {
		cleanup()
		return webuiConfigResponse{}, err
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpName)
		return webuiConfigResponse{}, err
	}
	if err := os.Rename(tmpName, a.webuiConfigPath()); err != nil {
		_ = os.Remove(tmpName)
		return webuiConfigResponse{}, err
	}
	if !errors.Is(err, nil) {
		return webuiConfigResponse{}, err
	}
	return a.buildWebuiConfigResponse(cfg), nil
}
