// Persistent WebUI settings (setup completion and model scan roots) stored in .webui.json.
package main

import (
	"cmp"
	"encoding/json"
	"errors"
	"io/fs"
	"net"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

const maxScanDirs = 16

type webuiConfig struct {
	SetupDone       bool     `json:"setup_done"`
	ScanDirs        []string `json:"scan_dirs"`
	ListenHost      string   `json:"listen_host,omitempty"`
	ListenPort      int      `json:"listen_port,omitempty"`
	AutostartOnBoot bool     `json:"autostart_on_boot"`
	CheckUpdates    bool     `json:"check_updates"`
}

type scanDirInfo struct {
	Path     string `json:"path"`
	Exists   bool   `json:"exists"`
	Readable bool   `json:"readable"`
	Models   int    `json:"models"`
}

type webuiConfigResponse struct {
	SetupDone        bool          `json:"setup_done"`
	ScanDirs         []string      `json:"scan_dirs"`
	ScanDirStatus    []scanDirInfo `json:"scan_dir_status"`
	DefaultScanDirs  []string      `json:"default_scan_dirs"`
	ListenHost       string        `json:"listen_host"`
	ListenPort       int           `json:"listen_port"`
	ActiveListenHost string        `json:"active_listen_host"`
	ActiveListenPort int           `json:"active_listen_port"`
	DefaultHost      string        `json:"default_listen_host"`
	DefaultPort      int           `json:"default_listen_port"`
	RestartRequired  bool          `json:"restart_required"`
	AutostartOnBoot  bool          `json:"autostart_on_boot"`
	CheckUpdates     bool          `json:"check_updates"`
	Runtime          string        `json:"runtime"`
	Target           string        `json:"target"`
	ProfilesDir      string        `json:"profiles_dir"`
}

func (a *app) stateConfigPath() string {
	return filepath.Join(a.dir, "state.json")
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

func (a *app) readWebuiConfigLocked() (webuiConfig, error) {
	def := a.defaultScanDirs()
	var data []byte
	var err error
	for _, p := range []string{a.stateConfigPath(), a.webuiConfigPath()} {
		data, err = os.ReadFile(p)
		if errors.Is(err, fs.ErrNotExist) {
			continue
		}
		break
	}
	if errors.Is(err, fs.ErrNotExist) {
		return webuiConfig{ScanDirs: def}, nil
	}
	if err != nil {
		return webuiConfig{ScanDirs: def}, err
	}
	var cfg webuiConfig
	if err := json.Unmarshal(data, &cfg); err != nil {
		return webuiConfig{ScanDirs: def}, err
	}
	cleaned, err := cleanScanDirs(cfg.ScanDirs)
	if err != nil {
		cfg.ScanDirs = def
	} else {
		cfg.ScanDirs = cleaned
	}
	return cfg, nil
}

func (a *app) loadWebuiConfig() webuiConfig {
	a.configMu.Lock()
	defer a.configMu.Unlock()
	cfg, _ := a.readWebuiConfigLocked()
	return cfg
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

func cleanListenHost(raw string) (string, error) {
	h := strings.TrimSpace(raw)
	if h == "" {
		return "", nil
	}
	if strings.ContainsAny(h, " \t\r\n/") {
		return "", fail(400, "invalid listen address %q", h)
	}
	if ip := net.ParseIP(h); ip != nil {
		return ip.String(), nil
	}
	if strings.EqualFold(h, "localhost") {
		return "localhost", nil
	}
	return "", fail(400, "listen address must be an IP address (e.g. 0.0.0.0 or 127.0.0.1) or localhost")
}

// Clearing an override restores the startup flags, even if the current process used a saved address.
func (a *app) listenAddress(cfg webuiConfig) (string, int) {
	return cmp.Or(cfg.ListenHost, a.defaultListenHost), cmp.Or(cfg.ListenPort, a.defaultListenPort)
}

func (a *app) webuiConfigResponse() webuiConfigResponse {
	a.configMu.Lock()
	cfg, _ := a.readWebuiConfigLocked()
	host, port := a.listenHost, a.listenPort
	a.configMu.Unlock()

	statuses := make([]scanDirInfo, 0, len(cfg.ScanDirs))
	for _, d := range cfg.ScanDirs {
		statuses = append(statuses, inspectScanDir(d))
	}
	effHost, effPort := a.listenAddress(cfg)
	restart := (host != "" && effHost != host) || (port > 0 && effPort != port)
	return webuiConfigResponse{
		SetupDone:        cfg.SetupDone,
		ScanDirs:         slices.Clone(cfg.ScanDirs),
		ScanDirStatus:    statuses,
		DefaultScanDirs:  a.defaultScanDirs(),
		ListenHost:       cfg.ListenHost,
		ListenPort:       cfg.ListenPort,
		ActiveListenHost: host,
		ActiveListenPort: port,
		DefaultHost:      a.defaultListenHost,
		DefaultPort:      a.defaultListenPort,
		RestartRequired:  restart,
		AutostartOnBoot:  cfg.AutostartOnBoot,
		CheckUpdates:     cfg.CheckUpdates,
		Runtime:          a.rt.kind(),
		Target:           a.rt.target(),
		ProfilesDir:      a.dir,
	}
}

func (a *app) activeWebuiConfigPath() string {
	if _, err := os.Stat(a.stateConfigPath()); err == nil {
		return a.stateConfigPath()
	}
	return a.webuiConfigPath()
}

func (a *app) writeWebuiConfigLocked(cfg webuiConfig) error {
	data, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		return err
	}
	return atomicWrite(a.activeWebuiConfigPath(), append(data, '\n'), 0o644)
}

func (a *app) saveWebuiConfig(setupDone *bool, scanDirs *[]string, listenHost *string, listenPort *int, autostartOnBoot *bool, checkUpdates *bool) (webuiConfigResponse, error) {
	// Older browser tabs must not bypass confirmation by writing restart-only overrides.
	if listenHost != nil || listenPort != nil {
		return webuiConfigResponse{}, fail(400, "reload the panel and use Settings → Web UI network to test a new address")
	}
	var dirs []string
	if scanDirs != nil {
		var err error
		if dirs, err = cleanScanDirs(*scanDirs); err != nil {
			return webuiConfigResponse{}, err
		}
	}
	a.configMu.Lock()
	cfg, err := a.readWebuiConfigLocked()
	if err == nil {
		if scanDirs != nil {
			cfg.ScanDirs = dirs
		}
		if setupDone != nil {
			cfg.SetupDone = *setupDone
		}
		if autostartOnBoot != nil {
			cfg.AutostartOnBoot = *autostartOnBoot
		}
		if checkUpdates != nil {
			cfg.CheckUpdates = *checkUpdates
		}
		err = a.writeWebuiConfigLocked(cfg)
	}
	a.configMu.Unlock()
	if err != nil {
		return webuiConfigResponse{}, err
	}
	return a.webuiConfigResponse(), nil
}
