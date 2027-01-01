// CLI subcommand (`faf loras ...`) and reusable TUI state/render helpers for
// Hugging Face PEFT LoRA discovery, inspection, downloads, and local management.
package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"faf/webui/internal/loras"
	"faf/webui/internal/profiles"
	"faf/webui/internal/supclient"
)

func lorasUsage(w io.Writer) {
	fmt.Fprint(w, `Usage: faf loras <subcommand> [args]

Subcommands:
  list                          List local PEFT LoRAs across modelsDir and scan_dirs
  search [flags]                Search Hugging Face for PEFT LoRA adapters
                                Flags: --base REPO, --q QUERY, --derivatives,
                                       --sort downloads|likes|lastModified, --limit N, --arch ARCH
  inspect <repo-or-url> [flags] Fetch and check adapter_config.json compatibility
                                Flags: --revision REF, --subfolder SUB
  pull <repo-or-url> [flags]    Download and validate a LoRA into <modelsDir>/loras/
                                Flags: --revision REF, --subfolder SUB
  rm <dir>                      Delete a managed LoRA directory under <modelsDir>/loras/
  check-updates                 Check HF-tracked local LoRAs for newer revisions
  update <dir>                  Update a managed LoRA to the latest tracked revision

All subcommands support --json (silent stderr on success; JSON error on failure).
`)
}

// loraScanDirs returns the writable managed LoRA root (<modelsDir>/loras) and
// read-only LoRA directories discovered under modelsDir and state.json scan_dirs,
// matching WebUI's depth-4 walk semantics.
func loraScanDirs(o globalOpts) (managedRoot string, scanDirs []string) {
	modelsDir := filepath.Clean(o.modelsDir)
	if abs, err := filepath.Abs(modelsDir); err == nil {
		modelsDir = abs
	}
	managedRoot = filepath.Join(modelsDir, loras.Subdir)

	roots := []string{modelsDir}
	seenRoots := map[string]bool{modelsDir: true}
	if st, err := profiles.ReadState(o.profiles); err == nil {
		for _, d := range st.ScanDirs {
			d = strings.TrimSpace(d)
			if d == "" || !filepath.IsAbs(d) {
				continue
			}
			clean := filepath.Clean(d)
			if !seenRoots[clean] {
				seenRoots[clean] = true
				roots = append(roots, clean)
			}
		}
	}

	seenDirs := make(map[string]bool)
	addDir := func(d string) {
		clean := filepath.Clean(d)
		if !seenDirs[clean] {
			seenDirs[clean] = true
			scanDirs = append(scanDirs, clean)
		}
	}

	const maxVisited = 4096
	for _, root := range roots {
		if loras.HasFiles(root) {
			addDir(root)
		}
		visited := 0
		_ = filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
			if err != nil {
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
				if strings.HasPrefix(name, ".") {
					return filepath.SkipDir
				}
				if depth == 1 && name == "prompt-cache" {
					return filepath.SkipDir
				}
				if depth >= 4 {
					return filepath.SkipDir
				}
				return nil
			}
			if name == "adapter_config.json" {
				dir := filepath.Dir(p)
				if loras.HasFiles(dir) {
					addDir(dir)
				}
			}
			return nil
		})
	}
	return managedRoot, scanDirs
}

type activeLoraStatus struct {
	profile  string
	loraDir  string
	running  bool
	supKnown bool
}

var loraConfAliases = map[string]string{"lm-head-lora": "lora"}

func normalizeLoraPath(p string) string {
	p = strings.TrimSpace(p)
	if strings.HasPrefix(p, "~/") {
		if home, err := os.UserHomeDir(); err == nil && home != "" {
			p = filepath.Join(home, p[2:])
		}
	}
	norm := loras.NormalizePath(p)
	if abs, err := filepath.Abs(norm); err == nil {
		norm = abs
	}
	if rp, err := filepath.EvalSymlinks(norm); err == nil {
		return filepath.Clean(rp)
	}
	return filepath.Clean(norm)
}

func loraActiveStatus(ctx context.Context, o globalOpts) activeLoraStatus {
	var st activeLoraStatus
	st.profile = profiles.Active(o.profiles)
	if data, err := os.ReadFile(filepath.Join(o.profiles, profiles.ActiveFile)); err == nil {
		if p := strings.TrimSpace(profiles.ParseConf(string(data), loraConfAliases)["lora"]); p != "" && p != "off" {
			st.loraDir = normalizeLoraPath(p)
		}
		if st.profile == "" {
			st.profile = profiles.ActiveFile
		}
	}
	if supclient.SocketExists(o.socket) {
		sctx := ctx
		var cancel context.CancelFunc
		if sctx == nil {
			sctx = context.Background()
		}
		sctx, cancel = context.WithTimeout(sctx, 2*time.Second)
		defer cancel()
		if sp, err := supclient.New(o.socket).Status(sctx); err == nil && sp != nil {
			st.supKnown = true
			st.running = sp.IsRunning()
		}
	}
	return st
}

// loraProfileRefs maps normalized LoRA directory paths to all profile names referencing them.
func loraProfileRefs(o globalOpts) map[string][]string {
	refs := make(map[string][]string)
	for _, name := range profiles.Names(o.profiles) {
		data, err := profiles.Read(o.profiles, name)
		if err != nil {
			continue
		}
		if p := strings.TrimSpace(profiles.ParseConf(string(data), loraConfAliases)["lora"]); p != "" && p != "off" {
			clean := normalizeLoraPath(p)
			refs[clean] = append(refs[clean], name)
		}
	}
	return refs
}

// loraInUseMap returns a lookup function identifying whether a LoRA directory is
// actively in use by the active profile (and running engine when supervisor is reachable).
// When the supervisor explicitly reports the engine stopped, it returns nil so offline
// adapters can be replaced or deleted; when supervisor is unreachable, the active
// profile's LoRA remains protected as a safety guard.
func loraInUseMap(ctx context.Context, o globalOpts) func(dir string) []string {
	act := loraActiveStatus(ctx, o)
	if act.loraDir == "" || (act.supKnown && !act.running) {
		return func(string) []string { return nil }
	}
	label := act.profile
	if label == "" {
		label = profiles.ActiveFile
	}
	return func(dir string) []string {
		if normalizeLoraPath(dir) == act.loraDir {
			return []string{label}
		}
		return nil
	}
}

func loraActiveProfileArch(o globalOpts) string {
	name := profiles.Active(o.profiles)
	data, err := os.ReadFile(filepath.Join(o.profiles, profiles.ActiveFile))
	if err != nil {
		return ""
	}
	kv := profiles.ParseQuick(data)
	return inferSettingsArch(name, kv["weights"], kv["model-id"], o.modelsDir)
}

func loraStatusExitCode(err error) int {
	var se *loras.StatusError
	if errors.As(err, &se) && se.Status == http.StatusBadRequest {
		return 2
	}
	return 1
}

func fmtLoraAlpha(a float64) string {
	return strconv.FormatFloat(a, 'g', -1, 64)
}

func cmdLoras(ctx context.Context, o globalOpts, args []string) int {
	args, showHelp := stripLeadingFlags(&o, args)
	if showHelp {
		lorasUsage(o.out)
		return 0
	}
	if len(args) == 0 {
		args = []string{"list"}
	}
	switch args[0] {
	case "list", "ls":
		return cmdLorasList(ctx, o, args[1:])
	case "search":
		return cmdLorasSearch(ctx, o, args[1:])
	case "inspect":
		return cmdLorasInspect(ctx, o, args[1:])
	case "pull", "download":
		return cmdLorasPull(ctx, o, args[1:])
	case "rm", "delete":
		return cmdLorasRM(ctx, o, args[1:])
	case "check-updates", "updates":
		return cmdLorasCheckUpdates(ctx, o, args[1:])
	case "update":
		return cmdLorasUpdate(ctx, o, args[1:])
	default:
		emitErrorMsg(o, "faf loras", fmt.Sprintf("unknown subcommand %q (try: faf loras --help)", args[0]))
		return 2
	}
}

func cmdLorasList(ctx context.Context, o globalOpts, args []string) int {
	fs := newSubFlagSet(&o, "loras list")
	if ok, code := parseSubFlags(fs, &o, args, func(w io.Writer) {
		fmt.Fprintln(w, "usage: faf loras list [--json]")
	}); !ok {
		return code
	}
	if fs.NArg() > 0 {
		emitErrorMsg(o, "faf loras list", "usage: faf loras list [--json]")
		return 2
	}
	managedRoot, scanDirs := loraScanDirs(o)
	refs := loraProfileRefs(o)
	act := loraActiveStatus(ctx, o)
	entries := loras.ListLocal(scanDirs, managedRoot, func(dir string) []string {
		return refs[loras.NormalizePath(dir)]
	})
	if o.asJSON {
		return writeJSON(o.out, entries)
	}
	if len(entries) == 0 {
		fmt.Fprintf(o.out, "no LoRAs found (managed dir: %s)\n", managedRoot)
		return 0
	}
	for _, e := range entries {
		norm := loras.NormalizePath(e.Path)
		mark := " "
		if act.loraDir != "" && norm == act.loraDir {
			mark = "*"
		}
		compat := "incompat"
		if e.Compatible {
			compat = "compat"
		}
		scope := "ro"
		if e.Managed {
			scope = "managed"
		}
		spec := "-"
		if e.Rank > 0 || e.Alpha > 0 {
			spec = fmt.Sprintf("r=%d a=%s", e.Rank, fmtLoraAlpha(e.Alpha))
		}
		extra := ""
		if len(e.InUse) > 0 {
			extra = "  in_use=" + strings.Join(e.InUse, ",")
		}
		if act.loraDir != "" && norm == act.loraDir {
			if act.supKnown && act.running {
				extra += " [running]"
			} else if !act.supKnown || act.running {
				extra += " [active]"
			} else {
				extra += " [active, stopped]"
			}
		}
		fmt.Fprintf(o.out, "%s %-36s %-8s %-12s %9s %-7s%s\n",
			mark, e.Name, compat, spec, fmtBytes(e.SizeBytes), scope, extra)
		if !e.Compatible && len(e.Reasons) > 0 {
			fmt.Fprintf(o.out, "    ! %s\n", strings.Join(e.Reasons, "; "))
		}
	}
	return 0
}

func cmdLorasSearch(ctx context.Context, o globalOpts, args []string) int {
	fs := newSubFlagSet(&o, "loras search")
	base := fs.String("base", "", "base model Hugging Face repo (owner/repo)")
	query := fs.String("q", "", "search query string")
	includeDeriv := fs.Bool("derivatives", false, "also search LoRA repos by query")
	sortBy := fs.String("sort", "downloads", "sort order: downloads, likes, or lastModified")
	limit := fs.Int("limit", 50, "maximum results per query (1-100)")
	arch := fs.String("arch", "", "fill defaults for arch (qwen4exp, qwen4moe, mistral5)")
	if ok, code := parseSubFlags(fs, &o, args, func(w io.Writer) {
		fmt.Fprintln(w, "usage: faf loras search [--base REPO] [--q QUERY] [--derivatives] [--sort downloads|likes|lastModified] [--limit N] [--arch ARCH] [--json]")
	}); !ok {
		return code
	}
	if fs.NArg() > 0 {
		emitErrorMsg(o, "faf loras search", "usage: faf loras search [--base REPO] [--q QUERY] [--derivatives] [--sort downloads|likes|lastModified] [--limit N] [--arch ARCH]")
		return 2
	}

	effBase := strings.TrimSpace(*base)
	effQuery := strings.TrimSpace(*query)
	if strings.TrimSpace(*arch) != "" {
		d, ok := loras.DefaultsForArch(*arch)
		if !ok {
			all := loras.AllArchDefaults()
			names := make([]string, 0, len(all))
			for k := range all {
				names = append(names, k)
			}
			slices.Sort(names)
			emitErrorMsg(o, "faf loras search", fmt.Sprintf("unknown arch %q (expected one of: %s)", *arch, strings.Join(names, ", ")))
			return 2
		}
		if effBase == "" {
			effBase = d.Base
		}
		if effQuery == "" {
			effQuery = d.Query
		}
	} else if effBase == "" && effQuery == "" {
		if inferred := loraActiveProfileArch(o); inferred != "" {
			if d, ok := loras.DefaultsForArch(inferred); ok {
				effBase = d.Base
				effQuery = d.Query
			}
		}
	} else if *includeDeriv && effBase != "" && effQuery == "" {
		if inferred := loras.InferArch("", "", "", effBase); inferred != "" {
			if d, ok := loras.DefaultsForArch(inferred); ok {
				effQuery = d.Query
			}
		}
	}

	if effBase == "" && effQuery == "" {
		emitErrorMsg(o, "faf loras search", "provide --base REPO, --q QUERY, or --arch ARCH")
		return 2
	}

	managedRoot, scanDirs := loraScanDirs(o)
	client := loras.NewClient()
	resp, err := client.Search(ctx, loras.SearchOpts{
		Base:         effBase,
		Query:        effQuery,
		Sort:         strings.TrimSpace(*sortBy),
		IncludeDeriv: *includeDeriv,
		Limit:        *limit,
	}, managedRoot, scanDirs)
	if err != nil {
		emitError(o, "faf loras search", err)
		return loraStatusExitCode(err)
	}
	if o.asJSON {
		if resp.Items == nil {
			resp.Items = []loras.SearchItem{}
		}
		return writeJSON(o.out, resp)
	}
	if resp.Warning != "" {
		fmt.Fprintf(o.errOut, "faf loras search: warning: %s\n", resp.Warning)
	}
	if len(resp.Items) == 0 {
		fmt.Fprintln(o.out, "no matching PEFT LoRAs found")
		return 0
	}
	for _, it := range resp.Items {
		flags := ""
		if it.Installed {
			flags += " [installed]"
		}
		if it.Gated {
			flags += " [gated]"
		}
		if it.Subfolder != "" {
			flags += " sub=" + it.Subfolder
		}
		baseLabel := ""
		if it.BaseModel != "" {
			baseLabel = "  base=" + it.BaseModel
		}
		fmt.Fprintf(o.out, "%7d↓ %5d♥ %-10s %s%s%s\n",
			it.Downloads, it.Likes, it.Source, it.ID, flags, baseLabel)
	}
	if rl := formatRateLimitSummary(resp.RateLimit); rl != "" {
		fmt.Fprintf(o.out, "%s\n", rl)
	}
	return 0
}

func cmdLorasInspect(ctx context.Context, o globalOpts, args []string) int {
	fs := newSubFlagSet(&o, "loras inspect")
	revision := fs.String("revision", "", "Hugging Face revision/branch/tag")
	subfolder := fs.String("subfolder", "", "adapter subfolder inside repository")
	if ok, code := parseSubFlags(fs, &o, args, func(w io.Writer) {
		fmt.Fprintln(w, "usage: faf loras inspect <repo-or-url> [--revision REF] [--subfolder SUB] [--json]")
	}); !ok {
		return code
	}
	if fs.NArg() != 1 {
		emitErrorMsg(o, "faf loras inspect", "usage: faf loras inspect <repo-or-url> [--revision REF] [--subfolder SUB]")
		return 2
	}
	managedRoot, scanDirs := loraScanDirs(o)
	res, err := loras.NewClient().Inspect(ctx, fs.Arg(0), *revision, *subfolder, managedRoot, scanDirs)
	if err != nil {
		emitError(o, "faf loras inspect", err)
		return loraStatusExitCode(err)
	}
	if o.asJSON {
		return writeJSON(o.out, res)
	}
	compat := "no"
	if res.Compatible {
		compat = "yes"
	}
	fmt.Fprintf(o.out, "repo:           %s\n", res.Repo)
	fmt.Fprintf(o.out, "revision:       %s\n", res.Revision)
	if res.Subfolder != "" {
		fmt.Fprintf(o.out, "subfolder:      %s\n", res.Subfolder)
	}
	fmt.Fprintf(o.out, "compatible:     %s\n", compat)
	if res.PeftType != "" {
		fmt.Fprintf(o.out, "peft_type:      %s\n", res.PeftType)
	}
	if res.BaseModel != "" {
		fmt.Fprintf(o.out, "base_model:     %s\n", res.BaseModel)
	}
	if res.Rank > 0 {
		fmt.Fprintf(o.out, "r:              %d\n", res.Rank)
	}
	if res.Alpha > 0 {
		fmt.Fprintf(o.out, "alpha:          %s\n", fmtLoraAlpha(res.Alpha))
	}
	fmt.Fprintf(o.out, "rsLoRA:         %t\n", res.UseRSLoRA)
	if res.Bias != "" {
		fmt.Fprintf(o.out, "bias:           %s\n", res.Bias)
	}
	if len(res.TargetModules) > 0 {
		kind := ""
		if res.TargetKind != "" {
			kind = " (" + res.TargetKind + ")"
		}
		fmt.Fprintf(o.out, "target_modules: %s%s\n", strings.Join(res.TargetModules, ", "), kind)
	}
	if len(res.Reasons) > 0 {
		fmt.Fprintf(o.out, "reasons:        %s\n", strings.Join(res.Reasons, "; "))
	}
	if res.Installed {
		fmt.Fprintf(o.out, "local_path:     %s\n", res.LocalPath)
	}
	return 0
}

func cmdLorasPull(ctx context.Context, o globalOpts, args []string) int {
	fs := newSubFlagSet(&o, "loras pull")
	revision := fs.String("revision", "", "Hugging Face revision/branch/tag")
	subfolder := fs.String("subfolder", "", "adapter subfolder inside repository")
	if ok, code := parseSubFlags(fs, &o, args, func(w io.Writer) {
		fmt.Fprintln(w, "usage: faf loras pull <repo-or-url> [--revision REF] [--subfolder SUB] [--json]")
	}); !ok {
		return code
	}
	if fs.NArg() != 1 {
		emitErrorMsg(o, "faf loras pull", "usage: faf loras pull <repo-or-url> [--revision REF] [--subfolder SUB]")
		return 2
	}

	rawRef := fs.Arg(0)
	managedRoot, _ := loraScanDirs(o)
	req := loras.DownloadRequest{
		Repo:      rawRef,
		Revision:  *revision,
		Subfolder: *subfolder,
		DownloadOpts: loras.DownloadOpts{
			InUseCheck: func(destDir string) error {
				inUseFn := loraInUseMap(ctx, o)
				if users := inUseFn(destDir); len(users) > 0 {
					return &loras.StatusError{
						Status: http.StatusConflict,
						Msg:    fmt.Sprintf("%s is currently using this LoRA; stop the engine first", strings.Join(users, ", ")),
					}
				}
				return nil
			},
		},
	}

	var (
		errMu         sync.Mutex
		lastPrint     time.Time
		lastPhase     string
		lastFile      string
		wroteProgress bool
	)
	var onProgress func(loras.DownloadProgress)
	if !o.asJSON {
		onProgress = func(ev loras.DownloadProgress) {
			now := time.Now()
			errMu.Lock()
			defer errMu.Unlock()
			isComplete := ev.Total > 0 && ev.Bytes >= ev.Total
			if ev.Phase == lastPhase && ev.File == lastFile && !isComplete && now.Sub(lastPrint) < 250*time.Millisecond {
				return
			}
			lastPrint, lastPhase, lastFile = now, ev.Phase, ev.File
			wroteProgress = true
			if ev.Phase == "weights" {
				fmt.Fprintf(o.errOut, "\r\033[K%s", formatLoraProgress(ev, 24))
			} else if ev.File != "" {
				fmt.Fprintf(o.errOut, "\r\033[K[%s] %s", ev.Phase, ev.File)
			} else {
				fmt.Fprintf(o.errOut, "\r\033[K[%s]", ev.Phase)
			}
		}
	}

	entry, err := loras.NewClient().Download(ctx, managedRoot, req, onProgress)
	if err != nil {
		if !o.asJSON {
			errMu.Lock()
			if wroteProgress {
				fmt.Fprintln(o.errOut)
			}
			errMu.Unlock()
		}
		if ctxErr := ctx.Err(); ctxErr != nil {
			emitError(o, "faf loras pull", ctxErr)
			return 1
		}
		emitError(o, "faf loras pull", err)
		return loraStatusExitCode(err)
	}
	if !o.asJSON {
		errMu.Lock()
		fmt.Fprintf(o.errOut, "\r\033[Kdone: %s (%s)\n", nonEmpty(entry.Repo, entry.Dir), fmtBytes(entry.SizeBytes))
		errMu.Unlock()
		fmt.Fprintln(o.out, entry.Path)
		return 0
	}
	return writeJSON(o.out, struct {
		OK bool `json:"ok"`
		loras.LocalEntry
	}{OK: true, LocalEntry: entry})
}

func cmdLorasRM(ctx context.Context, o globalOpts, args []string) int {
	fs := newSubFlagSet(&o, "loras rm")
	if ok, code := parseSubFlags(fs, &o, args, func(w io.Writer) {
		fmt.Fprintln(w, "usage: faf loras rm <dir> [--json]")
	}); !ok {
		return code
	}
	if fs.NArg() != 1 {
		emitErrorMsg(o, "faf loras rm", "usage: faf loras rm <dir>")
		return 2
	}
	dirName := fs.Arg(0)
	managedRoot, _ := loraScanDirs(o)
	inUseFn := loraInUseMap(ctx, o)
	if err := loras.DeleteLocal(managedRoot, dirName, inUseFn); err != nil {
		emitError(o, "faf loras rm", err)
		return loraStatusExitCode(err)
	}
	target := filepath.Join(managedRoot, dirName)
	if o.asJSON {
		return writeJSON(o.out, map[string]any{"ok": true, "deleted": target})
	}
	fmt.Fprintf(o.out, "deleted %s\n", target)
	return 0
}

func formatLoraProgress(ev loras.DownloadProgress, barW int) string {
	if barW < 1 {
		barW = 1
	}
	pct := 0.0
	if ev.Total > 0 {
		pct = float64(ev.Bytes) * 100 / float64(ev.Total)
	}
	pct = max(0, min(100, pct))
	filled := max(0, min(barW, int(pct/100*float64(barW))))
	bar := strings.Repeat("█", filled) + strings.Repeat("░", barW-filled)
	if ev.Total > 0 {
		return fmt.Sprintf("[%s] [%s] %.1f%% (%s / %s)", ev.Phase, bar, pct, fmtBytes(ev.Bytes), fmtBytes(ev.Total))
	}
	return fmt.Sprintf("[%s] [%s] %s", ev.Phase, bar, fmtBytes(ev.Bytes))
}

func formatRateLimitSummary(rl loras.RateLimit) string {
	if rl.Limited {
		if rl.ResetSeconds != nil && *rl.ResetSeconds > 0 {
			return fmt.Sprintf("HF rate limit reached (429) — retry in %ds", *rl.ResetSeconds)
		}
		if rl.Remaining != nil && rl.Quota != nil {
			return fmt.Sprintf("HF API budget low: %d/%d remaining", *rl.Remaining, *rl.Quota)
		}
		if rl.Remaining != nil {
			return fmt.Sprintf("HF API budget low: %d remaining", *rl.Remaining)
		}
		return "HF rate limit active — try again shortly"
	}
	if rl.Remaining != nil {
		if rl.Quota != nil {
			return fmt.Sprintf("HF API: %d/%d remaining", *rl.Remaining, *rl.Quota)
		}
		return fmt.Sprintf("HF API: %d remaining", *rl.Remaining)
	}
	if rl.ResetSeconds != nil && *rl.ResetSeconds > 0 {
		return fmt.Sprintf("HF API reset in %ds", *rl.ResetSeconds)
	}
	return ""
}

func formatCompactCount(n int64) string {
	switch {
	case n >= 1_000_000:
		return fmt.Sprintf("%.1fM", float64(n)/1_000_000)
	case n >= 1_000:
		return fmt.Sprintf("%.1fk", float64(n)/1_000)
	default:
		return strconv.FormatInt(n, 10)
	}
}

func loraInspectKey(repo, subfolder string) string {
	if subfolder == "" {
		return repo
	}
	return repo + "\x00" + subfolder
}

func ansiColor(enabled bool, code, s string) string {
	if !enabled || code == "" {
		return s
	}
	return "\x1b[" + code + "m" + s + "\x1b[0m"
}

func cmdLorasCheckUpdates(ctx context.Context, o globalOpts, args []string) int {
	fs := newSubFlagSet(&o, "loras check-updates")
	if ok, code := parseSubFlags(fs, &o, args, func(w io.Writer) {
		fmt.Fprintln(w, "usage: faf loras check-updates [--json]")
	}); !ok {
		return code
	}
	if fs.NArg() != 0 {
		emitErrorMsg(o, "faf loras check-updates", "usage: faf loras check-updates [--json]")
		return 2
	}
	managedRoot, scanDirs := loraScanDirs(o)
	entries := loras.ListLocal(scanDirs, managedRoot, nil)
	resp := loras.NewClient().CheckUpdates(ctx, entries)
	if o.asJSON {
		return writeJSON(o.out, resp)
	}
	if len(resp.Items) == 0 {
		fmt.Fprintln(o.out, "No Hugging Face-tracked local LoRAs found.")
		return 0
	}
	avail := 0
	for _, it := range resp.Items {
		status := "UP TO DATE"
		extra := ""
		switch {
		case it.Error != "":
			status = "ERROR"
			extra = it.Error
		case it.UpdateAvailable:
			status = "UPDATE"
			avail++
			if len(it.ChangedFiles) > 0 {
				extra = "changed: " + strings.Join(it.ChangedFiles, ", ")
			}
			if len(it.LatestSHA) >= 7 {
				if extra != "" {
					extra += "  "
				}
				extra += "latest=" + it.LatestSHA[:7]
			}
		case it.Unverified:
			status = "UNVERIFIED"
			extra = it.Note
		default:
			if len(it.CurrentSHA) >= 7 {
				extra = "sha=" + it.CurrentSHA[:7]
			}
		}
		fmt.Fprintf(o.out, "%-10s %-42s ref=%-8s %s\n", status, it.Dir, it.TrackRef, extra)
	}
	if rl := formatRateLimitSummary(resp.RateLimit); rl != "" {
		fmt.Fprintln(o.out, rl)
	}
	if avail > 0 {
		fmt.Fprintf(o.out, "%d update(s) available. Run: faf loras update <dir>\n", avail)
	}
	return 0
}

func cmdLorasUpdate(ctx context.Context, o globalOpts, args []string) int {
	fs := newSubFlagSet(&o, "loras update")
	if ok, code := parseSubFlags(fs, &o, args, func(w io.Writer) {
		fmt.Fprintln(w, "usage: faf loras update <dir> [--json]")
	}); !ok {
		return code
	}
	if fs.NArg() != 1 {
		emitErrorMsg(o, "faf loras update", "usage: faf loras update <dir> [--json]")
		return 2
	}
	target := strings.TrimSpace(fs.Arg(0))
	cleanTarget := filepath.Clean(target)
	managedRoot, scanDirs := loraScanDirs(o)
	inUseFn := loraInUseMap(ctx, o)
	entries := loras.ListLocal(scanDirs, managedRoot, inUseFn)
	var match *loras.LocalEntry
	for i := range entries {
		e := &entries[i]
		if e.Dir == target || filepath.Clean(e.Path) == cleanTarget || e.Name == target {
			match = e
			break
		}
	}
	if match == nil {
		emitErrorMsg(o, "faf loras update", fmt.Sprintf("local LoRA %q not found", target))
		return 1
	}
	if !match.Managed {
		emitErrorMsg(o, "faf loras update", fmt.Sprintf("%s is external/read-only (outside %s)", match.Name, managedRoot))
		return 1
	}
	if match.Repo == "" {
		emitErrorMsg(o, "faf loras update", fmt.Sprintf("%s has no Hugging Face repo metadata", match.Name))
		return 1
	}
	rev := match.TrackRef
	if rev == "" {
		rev = "main"
	}
	req := loras.DownloadRequest{
		Repo:      match.Repo,
		Revision:  rev,
		Subfolder: match.Subfolder,
		DownloadOpts: loras.DownloadOpts{
			DestDir: match.Path,
			InUseCheck: func(destDir string) error {
				if users := loraInUseMap(ctx, o)(destDir); len(users) > 0 {
					return &loras.StatusError{
						Status: http.StatusConflict,
						Msg:    fmt.Sprintf("%s is currently using this LoRA; stop the engine first", strings.Join(users, ", ")),
					}
				}
				return nil
			},
		},
	}
	var wrote bool
	entry, err := loras.NewClient().Download(ctx, managedRoot, req, func(p loras.DownloadProgress) {
		if o.asJSON {
			return
		}
		if p.Phase == "weights" && p.Total > 0 {
			wrote = true
			fmt.Fprintf(o.errOut, "\r\033[K%s %s/%s", formatLoraProgress(p, 24), fmtBytes(p.Bytes), fmtBytes(p.Total))
		}
	})
	if wrote && !o.asJSON {
		fmt.Fprintln(o.errOut)
	}
	if err != nil {
		emitError(o, "faf loras update", err)
		return 1
	}
	if o.asJSON {
		return writeJSON(o.out, entry)
	}
	sha := entry.CommitSHA
	if len(sha) > 7 {
		sha = sha[:7]
	}
	fmt.Fprintf(o.out, "updated %s -> %s (%s)\n", entry.Name, entry.Path, sha)
	return 0
}

// loraTabState holds all state and rendering logic for the TUI LoRAs tab.
type loraTabState struct {
	subtab       int // 0 = Installed, 1 = Browse HF
	local        []loras.LocalEntry
	localErr     string
	localSel     int
	localOffset  int
	baseRepo     string
	query        string
	sortBy       string // "downloads", "likes", or "lastModified"
	includeDeriv bool
	showZeroDL   bool
	searchRes    *loras.SearchResponse
	searchErr    string
	searchBusy   bool
	searchDirty  bool
	searchSel    int
	searchOffset int
	inspections   map[string]loras.InspectResult
	inspectErrs   map[string]string
	inspectBusy   map[string]bool
	updates       map[string]loras.UpdateItem
	updatesBusy   bool
	rateLimit     loras.RateLimit
	activeLoraDir string
	confirmDel    string // managed directory name pending confirmation
	defaultsArch string
	dlCancel     context.CancelFunc
	dlGen        uint64
	dlBusy       bool
	delBusy      bool
	dlProg       loras.DownloadProgress
	dlActiveRepo string
	client       *loras.Client

	baseEdited  bool
	queryEdited bool
}

func newLoraTabState() loraTabState {
	return loraTabState{
		sortBy:      "downloads",
		inspections: make(map[string]loras.InspectResult),
		inspectErrs: make(map[string]string),
		inspectBusy: make(map[string]bool),
		updates:     make(map[string]loras.UpdateItem),
		client:      loras.NewClient(),
	}
}

// applyArchDefaults updates baseRepo and query from loras.DefaultsForArch only
// when the user has not edited those fields (either via flags or direct value change).
func (s *loraTabState) applyArchDefaults(arch string) {
	d, ok := loras.DefaultsForArch(arch)
	if !ok {
		return
	}
	prev, hadPrev := loras.DefaultsForArch(s.defaultsArch)
	baseUnedited := !s.baseEdited && (s.baseRepo == "" || (hadPrev && s.baseRepo == prev.Base))
	queryUnedited := !s.queryEdited && (s.query == "" || (hadPrev && s.query == prev.Query))
	if baseUnedited {
		s.baseRepo = d.Base
	}
	if queryUnedited {
		s.query = d.Query
	}
	if baseUnedited || queryUnedited || s.defaultsArch == "" {
		s.defaultsArch = strings.ToLower(strings.TrimSpace(arch))
	}
}

// filteredSearchItems returns search results honoring showZeroDL.
func (s *loraTabState) filteredSearchItems() []loras.SearchItem {
	if s.searchRes == nil || len(s.searchRes.Items) == 0 {
		return nil
	}
	if s.showZeroDL {
		return s.searchRes.Items
	}
	out := make([]loras.SearchItem, 0, len(s.searchRes.Items))
	for _, it := range s.searchRes.Items {
		if it.Downloads > 0 {
			out = append(out, it)
		}
	}
	return out
}

func (s *loraTabState) lookupInspection(repo, subfolder string) (res loras.InspectResult, hasRes bool, errMsg string, busy bool) {
	k := loraInspectKey(repo, subfolder)
	if s.inspectBusy != nil && (s.inspectBusy[k] || (subfolder != "" && s.inspectBusy[repo])) {
		busy = true
	}
	if s.inspectErrs != nil {
		if msg, ok := s.inspectErrs[k]; ok && msg != "" {
			errMsg = msg
		} else if subfolder == "" {
			errMsg = s.inspectErrs[repo]
		}
	}
	if s.inspections != nil {
		if r, ok := s.inspections[k]; ok {
			return r, true, errMsg, busy
		}
		if subfolder == "" {
			if r, ok := s.inspections[repo]; ok {
				return r, true, errMsg, busy
			}
		}
	}
	return res, false, errMsg, busy
}

func (s *loraTabState) renderLoraLines(cols, maxRows int, color bool, activeLoraPath string, managedRoot string, targetProfile ...string) []string {
	if maxRows <= 0 {
		return nil
	}
	if cols < 40 {
		cols = 80
	}
	activeNorm := ""
	if p := strings.TrimSpace(activeLoraPath); p != "" && p != "off" {
		activeNorm = normalizeLoraPath(p)
	}
	filtered := s.filteredSearchItems()

	// Header row: sub-tabs.
	instLabel := fmt.Sprintf(" Installed (%d) ", len(s.local))
	hfLabel := fmt.Sprintf(" Browse HF (%d) ", len(filtered))
	if s.subtab == 0 {
		instLabel = ansiColor(color, "30;48;2;238;119;152;1", instLabel)
		hfLabel = ansiColor(color, "37", hfLabel)
	} else {
		instLabel = ansiColor(color, "37", instLabel)
		hfLabel = ansiColor(color, "30;48;2;238;119;152;1", hfLabel)
	}
	header := "  " + instLabel + "  " + hfLabel
	if len(targetProfile) > 0 && targetProfile[0] != "" {
		header += "  " + ansiColor(color, "90", "→ "+targetProfile[0])
	}
	out := []string{truncANSI(header, cols)}

	if s.subtab == 1 && maxRows >= 4 {
		sortVal := nonEmpty(s.sortBy, "downloads")
		derivVal := "off"
		if s.includeDeriv {
			derivVal = "on"
		}
		zeroVal := "hide"
		if s.showZeroDL {
			zeroVal = "show"
		}
		filterLine := fmt.Sprintf("  base=%s  q=%s  sort=%s  deriv=%s  0dl=%s",
			orDash(s.baseRepo), orDash(s.query), sortVal, derivVal, zeroVal)
		out = append(out, ansiColor(color, "90", trunc(filterLine, cols)))
	}

	// Build footer lines in priority order so critical status stays visible even on small terminals.
	var footerLines []string
	var dlLines []string
	if s.dlBusy || s.dlActiveRepo != "" {
		barW := max(10, min(32, cols-42))
		prog := s.dlProg
		if prog.Phase == "" {
			prog.Phase = "downloading"
		}
		line := fmt.Sprintf("  %s %s", formatLoraProgress(prog, barW), s.dlActiveRepo)
		dlLines = append(dlLines, ansiColor(color, "38;2;238;119;152", trunc(line, cols)))
	}
	var confirmLines []string
	if s.confirmDel != "" {
		confirmLines = append(confirmLines,
			ansiColor(color, "38;2;245;130;140", trunc("  delete "+s.confirmDel+"? press y to confirm, any other key to cancel", cols)))
	}
	var rateLines []string
	if rlText := formatRateLimitSummary(s.rateLimit); rlText != "" {
		rlCol := "90"
		if s.rateLimit.Limited || (s.rateLimit.Remaining != nil && *s.rateLimit.Remaining == 0) {
			rlCol = "38;2;245;130;140"
		} else if s.rateLimit.Remaining != nil && *s.rateLimit.Remaining <= loras.RateLowMark {
			rlCol = "38;2;240;198;116"
		}
		rateLines = append(rateLines, ansiColor(color, rlCol, trunc("  "+rlText, cols)))
	}
	detailLines := s.renderLoraDetail(cols, color, activeNorm, filtered)
	var hintLine string
	if s.subtab == 0 {
		hintLine = "  b view · ↑/↓ sel · enter apply · u check upd · U update · 0 off · x/del rm · p url · K cancel · R rescan"
	} else {
		hintLine = "  b view · c inspect · d/enter pull/apply · f,/ query · B base · s sort · v deriv · z 0-dl · g search · p url · 0 off · K cancel · R rescan"
	}
	hintLines := []string{ansiColor(color, "90", trunc(hintLine, cols))}

	avail := max(0, maxRows-len(out))
	listItemCount := len(s.local)
	if s.subtab == 1 {
		listItemCount = len(filtered)
	}
	minList := 0
	if listItemCount > 0 && avail > 0 {
		minList = 1
	}

	// Keep the most urgent footer blocks within budget; detail panel appears above them when room permits.
	var tailBlocks []string
	tailBudget := max(0, avail-minList)
	usedTail := 0
	addTail := func(block []string) bool {
		if len(block) == 0 || usedTail+len(block) > tailBudget {
			return false
		}
		usedTail += len(block)
		tailBlocks = append(tailBlocks, block...)
		return true
	}
	addTail(confirmLines)
	addTail(dlLines)
	addTail(rateLines)
	addTail(hintLines)
	if len(detailLines) > 0 && usedTail+len(detailLines)+1 <= tailBudget {
		footerLines = append(footerLines, "")
		footerLines = append(footerLines, detailLines...)
	} else if len(detailLines) > 0 && usedTail+len(detailLines) <= tailBudget {
		footerLines = append(footerLines, detailLines...)
	}
	footerLines = append(footerLines, tailBlocks...)

	listBudget := max(0, avail-len(footerLines))

	if s.subtab == 0 {
		out = append(out, s.renderInstalledRows(cols, listBudget, color, activeNorm, managedRoot)...)
	} else {
		out = append(out, s.renderBrowseRows(cols, listBudget, color, activeNorm, filtered)...)
	}

	// Append footer after clamping body to maxRows.
	for _, ln := range footerLines {
		if len(out) >= maxRows {
			break
		}
		out = append(out, ln)
	}
	for i := range out {
		out[i] = truncANSI(out[i], cols)
	}
	if len(out) > maxRows {
		out = out[:maxRows]
	}
	return out
}

func (s *loraTabState) renderLoraDetail(cols int, color bool, activeNorm string, filtered []loras.SearchItem) []string {
	if s.subtab == 0 {
		if s.localSel < 0 || s.localSel >= len(s.local) {
			return nil
		}
		e := s.local[s.localSel]
		insp, hasInsp, _, _ := s.lookupInspection(e.Repo, e.Subfolder)
		var parts []string
		entryArch := loras.InferArch("", e.Name, e.Path, e.BaseModel)
		archMismatch := s.defaultsArch != "" && entryArch != "" && entryArch != s.defaultsArch
		if !e.Compatible {
			parts = append(parts, ansiColor(color, "38;2;245;130;140", "INCOMPAT"))
		} else if archMismatch {
			parts = append(parts, ansiColor(color, "38;2;240;198;116", "FOR "+entryArch))
		} else {
			parts = append(parts, ansiColor(color, "38;2;168;220;180", "COMPAT"))
		}
		if e.Rank > 0 {
			parts = append(parts, fmt.Sprintf("r=%d", e.Rank))
		}
		if e.Alpha > 0 {
			parts = append(parts, "alpha="+fmtLoraAlpha(e.Alpha))
		}
		if hasInsp && insp.UseRSLoRA {
			parts = append(parts, ansiColor(color, "38;2;240;198;116", "rsLoRA"))
		}
		if e.BaseModel != "" {
			parts = append(parts, "base="+e.BaseModel)
		}
		if len(e.CommitSHA) >= 7 {
			parts = append(parts, "sha="+e.CommitSHA[:7])
		}
		if u, ok := s.updates[e.Path]; ok {
			switch {
			case u.Error != "":
				parts = append(parts, ansiColor(color, "38;2;245;130;140", "CHECK ERR"))
			case u.UpdateAvailable:
				lbl := "UPDATE AVAIL"
				if len(u.LatestSHA) >= 7 {
					lbl += " (" + u.LatestSHA[:7] + ")"
				}
				parts = append(parts, ansiColor(color, "38;2;240;198;116", lbl))
			case u.Unverified:
				parts = append(parts, ansiColor(color, "90", "UNVERIFIED"))
			default:
				parts = append(parts, ansiColor(color, "38;2;168;220;180", "UP TO DATE"))
			}
		}
		if len(e.TargetModules) > 0 {
			parts = append(parts, "targets="+strings.Join(e.TargetModules, ","))
		}
		lines := []string{"  " + strings.Join(parts, "  ")}
		if !e.Compatible && len(e.Reasons) > 0 {
			lines = append(lines, "  "+ansiColor(color, "38;2;245;130;140", trunc("! "+strings.Join(e.Reasons, "; "), cols-2)))
		} else if len(e.InUse) > 0 {
			state := "in use: " + strings.Join(e.InUse, ", ")
			if activeNorm != "" && loras.NormalizePath(e.Path) == activeNorm {
				state += " (active)"
			}
			lines = append(lines, "  "+ansiColor(color, "38;2;240;198;116", trunc(state, cols-2)))
		} else if e.Path != "" {
			lines = append(lines, "  "+ansiColor(color, "90", trunc(e.Path, cols-2)))
		}
		return lines
	}

	if s.searchSel < 0 || s.searchSel >= len(filtered) {
		return nil
	}
	it := filtered[s.searchSel]
	insp, hasInsp, errMsg, busy := s.lookupInspection(it.ID, it.Subfolder)
	if busy {
		return []string{"  " + ansiColor(color, "90", "inspecting "+it.ID+"...")}
	}
	if errMsg != "" {
		return []string{"  " + ansiColor(color, "38;2;245;130;140", trunc("inspect error: "+errMsg, cols-2))}
	}
	if !hasInsp {
		msg := "press c to inspect adapter_config.json"
		if it.BaseModel != "" {
			msg = "base=" + it.BaseModel + "  ·  " + msg
		}
		return []string{"  " + ansiColor(color, "90", trunc(msg, cols-2))}
	}
	var parts []string
	if insp.Compatible {
		parts = append(parts, ansiColor(color, "38;2;168;220;180", "COMPAT"))
	} else {
		parts = append(parts, ansiColor(color, "38;2;245;130;140", "INCOMPAT"))
	}
	if insp.Rank > 0 {
		parts = append(parts, fmt.Sprintf("r=%d", insp.Rank))
	}
	if insp.Alpha > 0 {
		parts = append(parts, "alpha="+fmtLoraAlpha(insp.Alpha))
	}
	if insp.UseRSLoRA {
		parts = append(parts, ansiColor(color, "38;2;240;198;116", "rsLoRA"))
	}
	if insp.Bias != "" {
		parts = append(parts, "bias="+insp.Bias)
	}
	if insp.BaseModel != "" {
		parts = append(parts, "base="+insp.BaseModel)
	}
	if len(insp.TargetModules) > 0 {
		parts = append(parts, "targets="+strings.Join(insp.TargetModules, ","))
	}
	lines := []string{"  " + strings.Join(parts, "  ")}
	if !insp.Compatible && len(insp.Reasons) > 0 {
		lines = append(lines, "  "+ansiColor(color, "38;2;245;130;140", trunc("! "+strings.Join(insp.Reasons, "; "), cols-2)))
	} else if insp.Installed && insp.LocalPath != "" {
		lines = append(lines, "  "+ansiColor(color, "90", trunc("installed: "+insp.LocalPath, cols-2)))
	}
	return lines
}

func (s *loraTabState) renderInstalledRows(cols, listBudget int, color bool, activeNorm, managedRoot string) []string {
	var out []string
	if listBudget <= 0 {
		return nil
	}
	if s.localErr != "" {
		for _, ln := range wrapText("Error: "+s.localErr, cols-4) {
			if len(out) >= listBudget {
				break
			}
			out = append(out, "  "+ansiColor(color, "38;2;245;130;140", ln))
		}
		return out
	}
	if len(s.local) == 0 {
		root := nonEmpty(managedRoot, "loras/")
		out = append(out, "  "+ansiColor(color, "90", trunc("(no LoRAs found in "+root+")", cols-2)))
		if len(out) < listBudget {
			out = append(out, "  "+ansiColor(color, "90", "Press b to browse Hugging Face adapters."))
		}
		return out
	}

	total := len(s.local)
	showInd := total > listBudget && listBudget >= 2
	visRows := listBudget
	if showInd {
		visRows = listBudget - 1
	}
	start, end := clampScroll(s.localOffset, total, s.localSel, visRows)
	s.localOffset = start

	nameW := 0
	for _, e := range s.local[start:end] {
		if n := len([]rune(e.Name)); n > nameW {
			nameW = n
		}
	}
	nameW = min(nameW, max(16, cols-42))

	for i := start; i < end; i++ {
		e := s.local[i]
		mark := " "
		if activeNorm != "" && loras.NormalizePath(e.Path) == activeNorm {
			mark = ansiColor(color, "38;2;238;119;152;1", "*")
		}
		badge := ansiColor(color, "38;2;245;130;140", "NO")
		if e.Compatible {
			badge = ansiColor(color, "38;2;168;220;180", "OK")
		}
		spec := "-"
		if e.Rank > 0 || e.Alpha > 0 {
			spec = fmt.Sprintf("r=%d alpha=%s", e.Rank, fmtLoraAlpha(e.Alpha))
			if insp, ok, _, _ := s.lookupInspection(e.Repo, e.Subfolder); ok && insp.UseRSLoRA {
				spec += " rsLoRA"
			}
		}
		scope := ansiColor(color, "90", "ro     ")
		if e.Managed {
			scope = ansiColor(color, "90", "managed")
		}
		if u, ok := s.updates[e.Path]; ok {
			switch {
			case u.Error != "":
				scope += " " + ansiColor(color, "38;2;245;130;140", "ERR")
			case u.UpdateAvailable:
				scope += " " + ansiColor(color, "38;2;240;198;116", "UPD")
			case u.Unverified:
				scope += " " + ansiColor(color, "90", "?")
			default:
				scope += " " + ansiColor(color, "38;2;168;220;180", "CUR")
			}
		}
		name := trunc(e.Name, nameW)
		pad := strings.Repeat(" ", max(0, nameW-len([]rune(name))))
		line := fmt.Sprintf("%s %s %s%s  %-18s %9s  %s", mark, badge, name, pad, spec, fmtBytes(e.SizeBytes), scope)
		if i == s.localSel {
			line = ansiColor(color, "48;2;50;34;48;1", "▸ "+line)
		} else {
			line = "  " + line
		}
		out = append(out, line)
	}
	if showInd && len(out) < listBudget {
		out = append(out, ansiColor(color, "90", fmt.Sprintf("  (%d-%d of %d)", start+1, end, total)))
	}
	return out
}

func (s *loraTabState) renderBrowseRows(cols, listBudget int, color bool, activeNorm string, items []loras.SearchItem) []string {
	var out []string
	if listBudget <= 0 {
		return nil
	}
	if s.searchBusy {
		out = append(out, "  "+ansiColor(color, "38;2;238;119;152", "searching Hugging Face..."))
	}
	if s.searchErr != "" {
		for _, ln := range wrapText("Error: "+s.searchErr, cols-4) {
			if len(out) >= listBudget {
				break
			}
			out = append(out, "  "+ansiColor(color, "38;2;245;130;140", ln))
		}
	}
	remBudget := listBudget - len(out)
	if remBudget <= 0 {
		return out
	}
	if len(items) == 0 {
		if !s.searchBusy && s.searchErr == "" {
			if s.searchRes != nil && len(s.searchRes.Items) > 0 && !s.showZeroDL {
				hidden := len(s.searchRes.Items)
				out = append(out, "  "+ansiColor(color, "90", fmt.Sprintf("(%d zero-download result(s) hidden — press z to show)", hidden)))
			} else {
				out = append(out, "  "+ansiColor(color, "90", "(no results — press f or / to edit query, g to search HF)"))
			}
		}
		return out
	}

	total := len(items)
	showInd := total > remBudget && remBudget >= 2
	visRows := remBudget
	if showInd {
		visRows = remBudget - 1
	}
	start, end := clampScroll(s.searchOffset, total, s.searchSel, visRows)
	s.searchOffset = start

	for i := start; i < end; i++ {
		it := items[i]
		insp, hasInsp, errMsg, busy := s.lookupInspection(it.ID, it.Subfolder)
		mark := " "
		if it.Installed && activeNorm != "" && loras.NormalizePath(it.LocalPath) == activeNorm {
			mark = ansiColor(color, "38;2;238;119;152;1", "*")
		}
		badge := ansiColor(color, "90", "··")
		if busy {
			badge = ansiColor(color, "38;2;238;119;152", "… ")
		} else if hasInsp {
			if insp.Compatible {
				badge = ansiColor(color, "38;2;168;220;180", "OK")
			} else {
				badge = ansiColor(color, "38;2;245;130;140", "NO")
			}
		} else if errMsg != "" {
			badge = ansiColor(color, "38;2;245;130;140", "! ")
		}
		src := "base "
		if it.Source == "derivative" {
			src = "deriv"
		}
		label := it.ID
		if it.Subfolder != "" {
			label += "/" + it.Subfolder
		}
		tags := ""
		if it.Installed {
			tags += " " + ansiColor(color, "38;2;168;220;180", "[inst]")
		}
		if it.Gated {
			tags += " " + ansiColor(color, "38;2;240;198;116", "[gated]")
		}
		if hasInsp && insp.Rank > 0 {
			tags += fmt.Sprintf(" r=%d", insp.Rank)
			if insp.Alpha > 0 {
				tags += " alpha=" + fmtLoraAlpha(insp.Alpha)
			}
			if insp.UseRSLoRA {
				tags += " rsLoRA"
			}
		}
		line := fmt.Sprintf("%s %s %6s↓ %4s♥ %s %s%s",
			mark, badge, formatCompactCount(it.Downloads), formatCompactCount(it.Likes), src, label, tags)
		if i == s.searchSel {
			line = ansiColor(color, "48;2;50;34;48;1", "▸ "+line)
		} else {
			line = "  " + line
		}
		out = append(out, line)
	}
	if showInd && len(out) < listBudget {
		out = append(out, ansiColor(color, "90", fmt.Sprintf("  (%d-%d of %d)", start+1, end, total)))
	}
	return out
}
