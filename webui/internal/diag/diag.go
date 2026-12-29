// Package diag collects a local, sanitized diagnostic report (.md or .tar.gz)
// for bug reports and GitHub issues. Zero outbound network calls.
package diag

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strings"
	"time"

	"faf/webui/internal/metrics"
	"faf/webui/internal/models"
	"faf/webui/internal/profiles"
	"faf/webui/internal/supclient"
)

var (
	secretKeyRE    = regexp.MustCompile(`(?i)^(api[-_]?key|.*token.*|.*secret.*|.*password.*|auth.*|bearer.*)$`)
	bearerRE       = regexp.MustCompile(`(?i)(authorization\s*:\s*bearer\s+|bearer\s+)[A-Za-z0-9._~+/=-]+`)
	apiKeyAssignRE = regexp.MustCompile(`(?i)\b(api[-_]?key|hf_token|access_token|secret)\s*([:=])\s*["']?[^\s"',;]+["']?`)
	homePathRE     = regexp.MustCompile(`/home/[^/\s"'` + "`" + `:]+`)
	rootPathRE     = regexp.MustCompile(`(^|[\s"'` + "`" + `:=])/root([/\s"'` + "`" + `:]|$)`)
	warnErrRE      = regexp.MustCompile(`(?i)\b(WRN|ERR|WARN|WARNING|ERROR|FATAL|PANIC|OOM|SEGFAULT)\b`)
)

// Options controls what gets collected and redacted.
type Options struct {
	Version    string
	Component  string // "faf" or "faf-webui"
	Socket     string
	Profiles   string
	ModelsDir  string
	EngineURL  string
	LogTail    int
	RedactHome bool
	// Optional overrides for unit tests or callers that already have data.
	Logs       []string
	Supervisor *supclient.StatusPayload
	SupErr     string
}

// SystemInfo captures local host hardware and kernel parameters.
type SystemInfo struct {
	OS         string `json:"os"`
	Arch       string `json:"arch"`
	GoVersion  string `json:"go_version"`
	CPU        string `json:"cpu,omitempty"`
	MemTotal   string `json:"mem_total,omitempty"`
	MemAvail   string `json:"mem_available,omitempty"`
	GPU        string `json:"gpu,omitempty"`
	ROCm       string `json:"rocm,omitempty"`
	Cmdline    string `json:"cmdline,omitempty"`
	THP        string `json:"transparent_hugepage,omitempty"`
	DeployMode string `json:"deploy_mode,omitempty"`
}

// Report is the full structured diagnostic snapshot.
type Report struct {
	GeneratedAt   string                   `json:"generated_at"`
	Version       string                   `json:"version"`
	Component     string                   `json:"component"`
	RedactHome    bool                     `json:"redact_home"`
	System        SystemInfo               `json:"system"`
	Supervisor    *supclient.StatusPayload `json:"supervisor,omitempty"`
	SupervisorErr string                   `json:"supervisor_error,omitempty"`
	ActiveProfile string                   `json:"active_profile,omitempty"`
	Config        string                   `json:"config_sanitized,omitempty"`
	LocalModels   []models.LocalModel      `json:"local_models,omitempty"`
	EngineURL     string                   `json:"engine_url,omitempty"`
	Metrics       metrics.Snapshot         `json:"metrics"`
	Warnings      []string                 `json:"warnings,omitempty"`
	FullLogs      []string                 `json:"-"`
}

// RedactText strips tokens, bearer headers, API key assignments, and optionally home paths.
func RedactText(s string, redactHome bool) string {
	s = bearerRE.ReplaceAllString(s, "${1}[REDACTED]")
	s = apiKeyAssignRE.ReplaceAllString(s, "${1}${2}[REDACTED]")
	if redactHome {
		s = homePathRE.ReplaceAllString(s, "/home/[REDACTED]")
		s = rootPathRE.ReplaceAllString(s, "${1}/[REDACTED]${2}")
	}
	return s
}

// SanitizeConf removes secret values from a .conf file body while preserving
// structure and non-secret tuning options.
func SanitizeConf(conf string, redactHome bool) string {
	lines := strings.Split(conf, "\n")
	for i, line := range lines {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" || strings.HasPrefix(trimmed, "#") {
			continue
		}
		code, comment, hasComment := strings.Cut(line, "#")
		k, _, ok := strings.Cut(code, "=")
		if !ok {
			lines[i] = RedactText(line, redactHome)
			continue
		}
		key := strings.TrimSpace(k)
		if secretKeyRE.MatchString(key) {
			out := key + " = [REDACTED]"
			if hasComment {
				out += " #" + comment
			}
			lines[i] = out
			continue
		}
		lines[i] = RedactText(line, redactHome)
	}
	return strings.Join(lines, "\n")
}

func readFirstMatch(path, prefix string) string {
	data, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	for _, line := range strings.Split(string(data), "\n") {
		if strings.HasPrefix(line, prefix) {
			_, v, ok := strings.Cut(line, ":")
			if ok {
				return strings.TrimSpace(v)
			}
		}
	}
	return ""
}

func readTrim(path string) string {
	data, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(data))
}

func extractCmdlineFlags(raw string) string {
	if raw == "" {
		return ""
	}
	interesting := []string{"ttm.pages_limit=", "amdgpu.gttsize=", "amd_iommu=", "iommu=", "transparent_hugepage=", "amdgpu.cwsr_enable="}
	var kept []string
	for _, tok := range strings.Fields(raw) {
		for _, p := range interesting {
			if strings.HasPrefix(tok, p) {
				kept = append(kept, tok)
				break
			}
		}
	}
	if len(kept) == 0 {
		return "(none of the standard AMD/TTM flags set)"
	}
	return strings.Join(kept, " ")
}

func detectROCm() string {
	for _, p := range []string{"/opt/rocm/.info/version", "/opt/rocm/.info/version-hip"} {
		if v := readTrim(p); v != "" {
			return v
		}
	}
	if out, err := exec.Command("sh", "-c", "command -v hipcc >/dev/null && hipcc --version | head -n1").Output(); err == nil {
		if s := strings.TrimSpace(string(out)); s != "" {
			return s
		}
	}
	return ""
}

func detectGPU() string {
	// Read gfx target name from KFD topology if present (zero subprocesses).
	matches, _ := filepath.Glob("/sys/class/kfd/kfd/topology/nodes/*/properties")
	for _, p := range matches {
		data, err := os.ReadFile(p)
		if err != nil {
			continue
		}
		var gfxVer, simd string
		for _, line := range strings.Split(string(data), "\n") {
			f := strings.Fields(line)
			if len(f) != 2 {
				continue
			}
			switch f[0] {
			case "gfx_target_version":
				if f[1] != "0" {
					gfxVer = f[1]
				}
			case "simd_count":
				simd = f[1]
			}
		}
		if gfxVer != "" {
			if simd != "" {
				return fmt.Sprintf("gfx_target_version=%s simd_count=%s", gfxVer, simd)
			}
			return fmt.Sprintf("gfx_target_version=%s", gfxVer)
		}
	}
	return ""
}

func collectSystem() SystemInfo {
	sys := SystemInfo{
		OS:        runtime.GOOS,
		Arch:      runtime.GOARCH,
		GoVersion: runtime.Version(),
		CPU:       readFirstMatch("/proc/cpuinfo", "model name"),
		MemTotal:  readFirstMatch("/proc/meminfo", "MemTotal"),
		MemAvail:  readFirstMatch("/proc/meminfo", "MemAvailable"),
		GPU:       detectGPU(),
		ROCm:      detectROCm(),
		Cmdline:   extractCmdlineFlags(readTrim("/proc/cmdline")),
		THP:       readTrim("/sys/kernel/mm/transparent_hugepage/enabled"),
	}
	if _, err := os.Stat("/run/.containerenv"); err == nil {
		sys.DeployMode = "container"
	} else if _, err := os.Stat("/.dockerenv"); err == nil {
		sys.DeployMode = "container"
	}
	if data, err := os.ReadFile("/etc/os-release"); err == nil {
		for _, line := range strings.Split(string(data), "\n") {
			if strings.HasPrefix(line, "PRETTY_NAME=") {
				if v := strings.Trim(strings.TrimSpace(strings.TrimPrefix(line, "PRETTY_NAME=")), `"`); v != "" {
					sys.OS = v
					break
				}
			}
		}
	}
	return sys
}

// Collect gathers a complete sanitized diagnostic report using only local endpoints and files.
func Collect(ctx context.Context, opts Options) Report {
	if ctx == nil {
		ctx = context.Background()
	}
	if opts.LogTail <= 0 {
		opts.LogTail = 500
	}
	if opts.Component == "" {
		opts.Component = "faf"
	}
	if opts.Version == "" {
		opts.Version = "dev"
	}
	rep := Report{
		GeneratedAt: time.Now().UTC().Format(time.RFC3339),
		Version:     opts.Version,
		Component:   opts.Component,
		RedactHome:  opts.RedactHome,
		System:      collectSystem(),
	}

	// Supervisor status & logs
	if opts.Supervisor != nil || opts.SupErr != "" {
		rep.Supervisor = opts.Supervisor
		rep.SupervisorErr = opts.SupErr
	} else if opts.Socket != "" {
		sup := supclient.New(opts.Socket)
		if st, err := sup.Status(ctx); err == nil {
			rep.Supervisor = st
		} else {
			rep.SupervisorErr = RedactText(err.Error(), opts.RedactHome)
		}
		if opts.Logs == nil {
			if l, err := sup.Logs(ctx, opts.LogTail); err == nil {
				opts.Logs = l
			}
		}
	}
	if rep.Supervisor != nil && rep.Supervisor.DeployMode != "" {
		rep.System.DeployMode = rep.Supervisor.DeployMode
	}

	// Active profile & sanitized config
	if opts.Profiles != "" {
		rep.ActiveProfile = profiles.Active(opts.Profiles)
		if rep.ActiveProfile != "" {
			if data, err := profiles.Read(opts.Profiles, rep.ActiveProfile); err == nil {
				rep.Config = SanitizeConf(string(data), opts.RedactHome)
			}
		} else if data, err := os.ReadFile(filepath.Join(opts.Profiles, profiles.ActiveFile)); err == nil {
			rep.Config = SanitizeConf(string(data), opts.RedactHome)
		}
	}

	// Local models (redacting paths if requested)
	if opts.ModelsDir != "" {
		for _, m := range models.ScanLocal(opts.ModelsDir) {
			if len(m.Weights) == 0 && !m.HasPartial {
				continue
			}
			m.Path = RedactText(m.Path, opts.RedactHome)
			m.NgramPath = RedactText(m.NgramPath, opts.RedactHome)
			m.TokPath = RedactText(m.TokPath, opts.RedactHome)
			rep.LocalModels = append(rep.LocalModels, m)
		}
	}

	// Engine /health & /metrics
	eurl := opts.EngineURL
	if eurl == "" && opts.Profiles != "" {
		eurl = profiles.EngineURL(opts.Profiles)
	}
	if eurl == "" {
		eurl = "http://127.0.0.1:5300"
	}
	rep.EngineURL = eurl
	rep.Metrics = metrics.Fetch(ctx, eurl, 2*time.Second)

	// Sanitize logs & extract recent warnings/errors
	for _, line := range opts.Logs {
		clean := RedactText(line, opts.RedactHome)
		rep.FullLogs = append(rep.FullLogs, clean)
		if warnErrRE.MatchString(clean) {
			rep.Warnings = append(rep.Warnings, clean)
		}
	}
	if len(rep.Warnings) > 50 {
		rep.Warnings = rep.Warnings[len(rep.Warnings)-50:]
	}
	return rep
}

// RenderMarkdown formats r as a GitHub-issue-ready Markdown report.
func (r Report) RenderMarkdown() string {
	var b strings.Builder
	fmt.Fprintf(&b, "# faf diagnostic report\n\n")
	fmt.Fprintf(&b, "- **Generated:** `%s`\n", r.GeneratedAt)
	fmt.Fprintf(&b, "- **Version:** `%s` (`%s`)\n", r.Version, r.Component)
	if r.System.DeployMode != "" {
		fmt.Fprintf(&b, "- **Deploy mode:** `%s`\n", r.System.DeployMode)
	}
	fmt.Fprintf(&b, "- **Home paths redacted:** `%t`\n\n", r.RedactHome)

	fmt.Fprintf(&b, "## System\n\n")
	fmt.Fprintf(&b, "| Field | Value |\n| :--- | :--- |\n")
	fmt.Fprintf(&b, "| OS | %s (%s) |\n", nonEmpty(r.System.OS, "-"), r.System.Arch)
	fmt.Fprintf(&b, "| CPU | %s |\n", nonEmpty(r.System.CPU, "-"))
	fmt.Fprintf(&b, "| Memory | total=%s, avail=%s |\n", nonEmpty(r.System.MemTotal, "-"), nonEmpty(r.System.MemAvail, "-"))
	fmt.Fprintf(&b, "| GPU | %s |\n", nonEmpty(r.System.GPU, "-"))
	fmt.Fprintf(&b, "| ROCm | %s |\n", nonEmpty(r.System.ROCm, "-"))
	fmt.Fprintf(&b, "| Kernel flags | `%s` |\n", nonEmpty(r.System.Cmdline, "-"))
	fmt.Fprintf(&b, "| THP | `%s` |\n", nonEmpty(r.System.THP, "-"))
	fmt.Fprintf(&b, "\n")

	fmt.Fprintf(&b, "## Supervisor & Engine\n\n")
	if r.Supervisor != nil {
		fmt.Fprintf(&b, "- **Supervisor:** `%s` (exit=%d, oom=%t, user=%s)\n", r.Supervisor.Status, r.Supervisor.ExitCode, r.Supervisor.OOMKilled, nonEmpty(r.Supervisor.EngineUser, "-"))
		if r.Supervisor.Error != "" {
			fmt.Fprintf(&b, "- **Supervisor error:** `%s`\n", RedactText(r.Supervisor.Error, r.RedactHome))
		}
	} else if r.SupervisorErr != "" {
		fmt.Fprintf(&b, "- **Supervisor:** unreachable (`%s`)\n", r.SupervisorErr)
	}
	fmt.Fprintf(&b, "- **Active profile:** `%s`\n", nonEmpty(r.ActiveProfile, "-"))
	if r.Metrics.Reachable {
		model := ""
		if r.Metrics.Health != nil {
			model = nonEmpty(r.Metrics.Health.ModelID, r.Metrics.Health.Model)
		}
		fmt.Fprintf(&b, "- **Engine:** reachable (`%s`, model=`%s`)\n", r.EngineURL, nonEmpty(model, "-"))
		fmt.Fprintf(&b, "- **Metrics:** decode=`%.1f tok/s`, prefill=`%.1f tok/s`, ttft=`%.0f ms`, slots=`%d/%d`, queued=`%d`, kv=`%d/%d`",
			r.Metrics.DecodeTokS, r.Metrics.PrefillTokS, r.Metrics.TTFTMs,
			r.Metrics.ActiveSlots, r.Metrics.TotalSlots, r.Metrics.QueuedRequests,
			r.Metrics.KVUsedTokens, r.Metrics.KVTotalTokens)
		if r.Metrics.HasMTP {
			fmt.Fprintf(&b, ", mtp=`%.1f%%`", r.Metrics.MTPAcceptRate*100)
		}
		if r.Metrics.PromptCacheHit > 0 {
			fmt.Fprintf(&b, ", prompt_cache_hit=`%.1f%%`", r.Metrics.PromptCacheHit*100)
		}
		fmt.Fprintln(&b)
	} else {
		fmt.Fprintf(&b, "- **Engine:** offline (`%s`)\n", r.EngineURL)
	}
	fmt.Fprintln(&b)

	if len(r.LocalModels) > 0 {
		fmt.Fprintf(&b, "## Local models\n\n")
		for _, m := range r.LocalModels {
			fmt.Fprintf(&b, "- `%s`: `%s` (%d bytes)\n", m.Dir, m.StatusLabel(), m.WeightsSize)
		}
		fmt.Fprintln(&b)
	}

	if r.Config != "" {
		fmt.Fprintf(&b, "## Active config (sanitized)\n\n```ini\n%s\n```\n\n", strings.TrimRight(r.Config, "\n"))
	}

	if len(r.Warnings) > 0 {
		fmt.Fprintf(&b, "## Recent warnings / errors (%d)\n\n```text\n%s\n```\n", len(r.Warnings), strings.Join(r.Warnings, "\n"))
	} else {
		fmt.Fprintf(&b, "## Recent warnings / errors\n\nNone found in the sampled log tail.\n")
	}
	return b.String()
}

// RenderTarGz builds a .tar.gz bundle containing report.md, report.json, and engine.log (sanitized).
func (r Report) RenderTarGz() ([]byte, error) {
	var buf bytes.Buffer
	gw := gzip.NewWriter(&buf)
	tw := tar.NewWriter(gw)
	now := time.Now().UTC()

	add := func(name string, data []byte) error {
		hdr := &tar.Header{
			Name:    name,
			Mode:    0o644,
			Size:    int64(len(data)),
			ModTime: now,
		}
		if err := tw.WriteHeader(hdr); err != nil {
			return err
		}
		_, err := tw.Write(data)
		return err
	}

	if err := add("report.md", []byte(r.RenderMarkdown())); err != nil {
		return nil, err
	}
	jb, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return nil, err
	}
	if err := add("report.json", append(jb, '\n')); err != nil {
		return nil, err
	}
	if len(r.FullLogs) > 0 {
		if err := add("engine.log", []byte(strings.Join(r.FullLogs, "\n")+"\n")); err != nil {
			return nil, err
		}
	}
	if err := tw.Close(); err != nil {
		return nil, err
	}
	if err := gw.Close(); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

func nonEmpty(s, def string) string {
	if strings.TrimSpace(s) == "" {
		return def
	}
	return s
}
