// Package profiles provides shared, locked access to faf profile .conf files,
// .active.conf switching, cfgcheck validation, and persistent state.json
// (falling back to legacy .webui.json).
package profiles

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"syscall"
)

const (
	DefaultDir      = "/var/lib/faf/profiles"
	DefaultSeedDir  = "/etc/faf"
	DefaultChecker  = "/usr/libexec/faf/cfgcheck"
	ActiveFile      = ".active.conf"
	StateFile       = "state.json"
	LegacyStateFile = ".webui.json"
	lockFile        = ".faf.lock"
)

var (
	NameRE = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`)
	KeyRE  = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9-]*$`)
)

// State holds shared daemon/panel state persisted alongside profiles.
type State struct {
	SetupDone       bool     `json:"setup_done"`
	ScanDirs        []string `json:"scan_dirs,omitempty"`
	ListenHost      string   `json:"listen_host,omitempty"`
	ListenPort      int      `json:"listen_port,omitempty"`
	AutostartOnBoot bool     `json:"autostart_on_boot"`
	CheckUpdates    bool     `json:"check_updates"`
}

// Summary describes one profile .conf on disk.
type Summary struct {
	Name      string `json:"name"`
	Active    bool   `json:"active"`
	ModelID   string `json:"model_id,omitempty"`
	Weights   string `json:"weights,omitempty"`
	WeightsOK bool   `json:"weights_ok"`
	Slots     string `json:"slots,omitempty"`
	Capacity  string `json:"capacity,omitempty"`
	Host       string `json:"host,omitempty"`
	Port       int    `json:"port,omitempty"`
	Path       string `json:"path"`
	Unreadable bool   `json:"unreadable,omitempty"`
}

func ValidName(name string) bool {
	stem, ok := strings.CutSuffix(name, ".conf")
	return ok && NameRE.MatchString(stem) && !strings.HasPrefix(name, ".")
}

func AtomicWrite(path string, data []byte, mode fs.FileMode) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	f, err := os.CreateTemp(dir, ".*.tmp")
	if err != nil {
		return err
	}
	_, err = f.Write(data)
	err = errors.Join(err, f.Chmod(mode), f.Sync(), f.Close())
	if err != nil {
		_ = os.Remove(f.Name())
		return err
	}
	if err := os.Rename(f.Name(), path); err != nil {
		_ = os.Remove(f.Name())
		return err
	}
	return nil
}

// WithLock serializes profile/state mutations across faf CLI, faf-tui, and faf-webui.
func WithLock(dir string, fn func() error) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	lf, err := os.OpenFile(filepath.Join(dir, lockFile), os.O_CREATE|os.O_RDWR, 0o660)
	if err != nil {
		// Fall back if directory is writable only via parent ACL without create perm on lock.
		if errors.Is(err, os.ErrPermission) {
			return fn()
		}
		return err
	}
	defer lf.Close()
	if err := syscall.Flock(int(lf.Fd()), syscall.LOCK_EX); err != nil {
		return err
	}
	defer func() { _ = syscall.Flock(int(lf.Fd()), syscall.LOCK_UN) }()
	return fn()
}

func ParseQuick(data []byte) map[string]string {
	out := make(map[string]string)
	for _, line := range strings.Split(string(data), "\n") {
		if i := strings.IndexByte(line, '#'); i >= 0 {
			line = line[:i]
		}
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		k, v, ok := strings.Cut(line, "=")
		if !ok {
			continue
		}
		k = strings.TrimSpace(k)
		v = strings.TrimSpace(v)
		if KeyRE.MatchString(k) {
			out[k] = v
		}
	}
	return out
}

func Names(dir string) []string {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil
	}
	var out []string
	for _, e := range entries {
		if !e.IsDir() && ValidName(e.Name()) {
			out = append(out, e.Name())
		}
	}
	slices.Sort(out)
	return out
}

func Active(dir string) string {
	// Prefer .active (authoritative in faf-webui) so saving edits to the active
	// profile without restarting never detaches active tracking or lets an
	// identical sibling profile hijack it.
	if raw, err := os.ReadFile(filepath.Join(dir, ".active")); err == nil {
		name := strings.TrimSpace(string(raw))
		if name != "" && !strings.HasSuffix(name, ".conf") {
			name += ".conf"
		}
		if ValidName(name) {
			if info, statErr := os.Stat(filepath.Join(dir, name)); statErr == nil && info.Mode().IsRegular() {
				return name
			}
		}
	}
	activeData, err := os.ReadFile(filepath.Join(dir, ActiveFile))
	if err != nil {
		return ""
	}
	for _, name := range Names(dir) {
		data, err := os.ReadFile(filepath.Join(dir, name))
		if err == nil && bytes.Equal(data, activeData) {
			return name
		}
	}
	return ""
}

func Read(dir, name string) ([]byte, error) {
	if !ValidName(name) {
		return nil, fmt.Errorf("invalid profile name %q (must match *.conf)", name)
	}
	return os.ReadFile(filepath.Join(dir, name))
}

func List(dir string) []Summary {
	out, _ := ListE(dir)
	return out
}

// ListE returns all valid .conf profiles in dir, surfacing directory errors
// (such as permission denied) instead of pretending the directory is empty.
func ListE(dir string) ([]Summary, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	var names []string
	for _, e := range entries {
		if !e.IsDir() && ValidName(e.Name()) {
			names = append(names, e.Name())
		}
	}
	slices.Sort(names)
	active := Active(dir)
	out := make([]Summary, 0, len(names))
	for _, name := range names {
		p := filepath.Join(dir, name)
		data, err := os.ReadFile(p)
		if err != nil {
			if errors.Is(err, os.ErrPermission) {
				out = append(out, Summary{Name: name, Path: p, Unreadable: true})
			}
			continue
		}
		kv := ParseQuick(data)
		port := 5300
		if ps := kv["port"]; ps != "" {
			if n, err := strconv.Atoi(ps); err == nil && n > 0 && n <= 65535 {
				port = n
			}
		}
		w := kv["weights"]
		wOK := false
		if w != "" {
			wCheck := w
			if strings.HasPrefix(wCheck, "~/") {
				if home, herr := os.UserHomeDir(); herr == nil && home != "" {
					wCheck = filepath.Join(home, wCheck[2:])
				}
			}
			if st, err := os.Stat(wCheck); err == nil && st.Mode().IsRegular() {
				wOK = true
			}
		}
		slots := kv["total-slots"]
		if slots == "" {
			slots = kv["slots"]
		}
		capacity := kv["slot-capacity"]
		if capacity == "" {
			capacity = kv["capacity"]
		}
		out = append(out, Summary{
			Name:      name,
			Active:    name == active,
			ModelID:   kv["model-id"],
			Weights:   w,
			WeightsOK: wOK,
			Slots:     slots,
			Capacity:  capacity,
			Host:      kv["host"],
			Port:      port,
			Path:      p,
		})
	}
	return out, nil
}

// SeedDir returns FAF_SEED_DIR when set, falling back to DefaultSeedDir (/etc/faf).
func SeedDir() string {
	if v := strings.TrimSpace(os.Getenv("FAF_SEED_DIR")); v != "" {
		return v
	}
	return DefaultSeedDir
}

// Templates lists template .conf files available in seedDir (default SeedDir()).
func Templates(seedDir string) []string {
	if seedDir == "" {
		seedDir = SeedDir()
	}
	entries, err := os.ReadDir(seedDir)
	if err != nil {
		return nil
	}
	var out []string
	for _, e := range entries {
		if !e.IsDir() && strings.HasSuffix(e.Name(), ".conf") && strings.HasPrefix(e.Name(), "faf-server") {
			out = append(out, e.Name())
		}
	}
	slices.Sort(out)
	return out
}

// NormalizeName ensures a profile name ends with .conf and sanitizes characters.
func NormalizeName(raw string) (string, error) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return "", errors.New("profile name cannot be empty")
	}
	var b strings.Builder
	for _, r := range strings.ToLower(s) {
		switch {
		case (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') || r == '.' || r == '_' || r == '-':
			b.WriteRune(r)
		case r == ' ' || r == '/':
			b.WriteByte('-')
		}
	}
	name := strings.Trim(b.String(), ".-_")
	if !strings.HasSuffix(name, ".conf") {
		name += ".conf"
	}
	if !ValidName(name) {
		return "", fmt.Errorf("invalid profile name %q", raw)
	}
	return name, nil
}

// CreateFromTemplate creates a new profile from a template file in seedDir.
func CreateFromTemplate(dir, seedDir, name, tmpl string) (string, error) {
	if seedDir == "" {
		seedDir = DefaultSeedDir
	}
	name, err := NormalizeName(name)
	if err != nil {
		return "", err
	}
	data, err := os.ReadFile(filepath.Join(seedDir, filepath.Base(tmpl)))
	if err != nil {
		return "", err
	}
	if err := SaveNew(dir, name, data); err != nil {
		return "", err
	}
	return name, nil
}

// SetKey replaces or appends a `key = value` line in a .conf file body.
func SetKey(text, key, value string) string {
	lines := strings.Split(text, "\n")
	replaced := false
	for i, line := range lines {
		code, _, _ := strings.Cut(line, "#")
		k, _, ok := strings.Cut(code, "=")
		if ok && strings.TrimSpace(k) == key {
			lines[i] = key + " = " + value
			replaced = true
		}
	}
	if !replaced {
		if len(lines) > 0 && lines[len(lines)-1] != "" {
			lines = append(lines, key+" = "+value)
		} else if len(lines) > 0 {
			lines[len(lines)-1] = key + " = " + value
			lines = append(lines, "")
		} else {
			lines = append(lines, key+" = "+value, "")
		}
	}
	return strings.Join(lines, "\n")
}

// CreateForModel generates a new profile targeting the given model weights path,
// using a matching template from seedDir when available.
func CreateForModel(dir, seedDir, name, modelID, weightsPath, ngramPath, tokPath string) (string, error) {
	if seedDir == "" {
		seedDir = DefaultSeedDir
	}
	name, err := NormalizeName(name)
	if err != nil {
		return "", err
	}
	var base string
	if modelID != "" {
		if data, err := os.ReadFile(filepath.Join(seedDir, "faf-server."+modelID+".conf")); err == nil {
			base = string(data)
		}
	}
	if base == "" {
		if data, err := os.ReadFile(filepath.Join(seedDir, "faf-server.conf")); err == nil {
			base = string(data)
		} else {
			base = "host = 0.0.0.0\nport = 5300\ntotal-slots = 4\n"
		}
	}
	if modelID != "" {
		base = SetKey(base, "model-id", modelID)
	}
	if weightsPath != "" {
		base = SetKey(base, "weights", weightsPath)
	}
	if ngramPath != "" {
		base = SetKey(base, "ngram", ngramPath)
	}
	if tokPath != "" {
		base = SetKey(base, "tokenizer", tokPath)
	}
	if !strings.HasSuffix(base, "\n") {
		base += "\n"
	}
	if err := SaveNew(dir, name, []byte(base)); err != nil {
		return "", err
	}
	return name, nil
}

// SaveNew writes a new profile atomically under lock, refusing to overwrite an existing one.
func SaveNew(dir, name string, data []byte) error {
	if !ValidName(name) {
		return fmt.Errorf("invalid profile name %q (must match *.conf)", name)
	}
	return WithLock(dir, func() error {
		dst := filepath.Join(dir, name)
		if _, err := os.Stat(dst); err == nil {
			return fmt.Errorf("profile %s already exists", name)
		}
		return AtomicWrite(dst, data, 0o660)
	})
}

// Delete removes a profile .conf under lock, refusing to delete the active profile.
func Delete(dir, name string) error {
	if !ValidName(name) {
		return fmt.Errorf("invalid profile name %q", name)
	}
	return WithLock(dir, func() error {
		if Active(dir) == name {
			return fmt.Errorf("cannot delete active profile %s (switch to another profile first)", name)
		}
		return os.Remove(filepath.Join(dir, name))
	})
}

// EngineURL returns the HTTP base URL for the active profile (fallback 127.0.0.1:5300).
func EngineURL(dir string) string {
	data, err := os.ReadFile(filepath.Join(dir, ActiveFile))
	if err != nil {
		return "http://127.0.0.1:5300"
	}
	kv := ParseQuick(data)
	host := kv["host"]
	if host == "" || host == "0.0.0.0" || host == "::" || host == "[::]" {
		host = "127.0.0.1"
	}
	if strings.Contains(host, ":") && !strings.HasPrefix(host, "[") {
		host = "[" + host + "]"
	}
	port := "5300"
	if p := kv["port"]; p != "" {
		port = p
	}
	return "http://" + host + ":" + port
}

func Activate(dir, name string) error {
	if !ValidName(name) {
		return fmt.Errorf("invalid profile name %q (must match *.conf)", name)
	}
	return WithLock(dir, func() error {
		data, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			return err
		}
		if err := AtomicWrite(filepath.Join(dir, ActiveFile), data, 0o660); err != nil {
			return err
		}
		// Keep .active (without .conf) synced with faf-webui.
		return AtomicWrite(filepath.Join(dir, ".active"), []byte(strings.TrimSuffix(name, ".conf")), 0o660)
	})
}

func Check(checker, confPath string) error {
	if checker == "" {
		checker = DefaultChecker
	}
	if _, err := os.Stat(checker); err != nil {
		return fmt.Errorf("cfgcheck not found at %s", checker)
	}
	cmd := exec.Command(checker, "--config", confPath, "--print-config")
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		msg := strings.TrimSpace(stderr.String())
		if msg == "" {
			msg = strings.TrimSpace(stdout.String())
		}
		if msg == "" {
			msg = err.Error()
		}
		return errors.New(msg)
	}
	return nil
}

// ReadState reads state.json, falling back to legacy .webui.json when absent.
func ReadState(dir string) (State, error) {
	for _, name := range []string{StateFile, LegacyStateFile} {
		data, err := os.ReadFile(filepath.Join(dir, name))
		if errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err != nil {
			return State{}, err
		}
		var st State
		if err := json.Unmarshal(data, &st); err != nil {
			return State{}, err
		}
		return st, nil
	}
	return State{}, nil
}

// WriteState writes state.json atomically under lock.
func WriteState(dir string, st State) error {
	return WithLock(dir, func() error {
		data, err := json.MarshalIndent(st, "", "  ")
		if err != nil {
			return err
		}
		data = append(data, '\n')
		return AtomicWrite(filepath.Join(dir, StateFile), data, 0o660)
	})
}
