// Command faf is the scriptable CLI for managing faf-server via faf-supervisor,
// profiles, and model bundles (with --json output for scripts and plugins).
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"faf/webui/internal/diag"
	"faf/webui/internal/metrics"
	"faf/webui/internal/models"
	"faf/webui/internal/profiles"
	"faf/webui/internal/supclient"
)

var buildVersion = "dev"

type globalOpts struct {
	socket    string
	profiles  string
	modelsDir string
	checker   string
	engineURL string
	asJSON    bool
	out       io.Writer
	errOut    io.Writer
}

func envOr(key, fallback string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return fallback
}

func defaultOpts() globalOpts {
	return globalOpts{
		socket:    envOr("FAF_SOCKET", supclient.DefaultSocket),
		profiles:  envOr("FAF_PROFILES_DIR", profiles.DefaultDir),
		modelsDir: envOr("FAF_MODELS_DIR", "/models"),
		checker:   envOr("FAF_CHECKER", profiles.DefaultChecker),
		engineURL: envOr("FAF_ENGINE_URL", ""),
		out:       os.Stdout,
		errOut:    os.Stderr,
	}
}

func usage(w io.Writer) {
	fmt.Fprint(w, `Usage: faf [global flags] [command] [args]

Run ` + "`faf`" + ` with no arguments in a terminal to launch the interactive TUI.

Commands:
  status                        Show supervisor state, active profile, and live metrics
  start                         Start faf-server via faf-supervisor
  stop                          Stop faf-server via faf-supervisor
  restart                       Restart faf-server via faf-supervisor
  logs [--tail N] [-f]          Print or follow engine logs from faf-supervisor
  profiles list                 List .conf profiles
  profiles show <name>          Print profile contents
  profiles new <name>           Create profile (--template FILE | --from NAME | --weights PATH)
  profiles edit <name>          Edit profile in $EDITOR and validate with cfgcheck
  profiles rm <name>            Delete a non-active profile
  profiles templates            List template configs in /etc/faf
  profiles use <name>           Validate, activate, and restart if running (--no-restart|--restart)
  profiles check [name]         Validate profile with cfgcheck (defaults to active)
  models list                   List catalog and local models with linked profiles
  models remote                 List all models in the default HF collection (--collection|--author)
  models pull <id|owner/repo>   Download/resume model bundle (auto-retry, never overwrites)
  models verify <id|owner/repo> Verify local files read-only against Hugging Face hashes
  models rm <id|dir> [--yes]    Delete local model directory (weights & .part files)
  autostart [status|on|off]     Read or toggle autostart_on_boot in state.json
  diag [--out FILE]             Export sanitized diagnostic report (.md or .tar.gz)
  tui                           Launch interactive terminal UI (default when no args in a TTY)
  version                       Print version

Global flags (also via env: FAF_SOCKET, FAF_PROFILES_DIR, FAF_MODELS_DIR, FAF_CHECKER, FAF_ENGINE_URL):
  --socket PATH       Supervisor UNIX socket (default /run/faf/control.sock)
  --profiles PATH     Profiles directory (default /var/lib/faf/profiles)
  --models-dir PATH   Default model bundle root (default /models)
  --checker PATH      Path to cfgcheck binary (default /usr/libexec/faf/cfgcheck)
  --engine-url URL    Override engine HTTP base URL for /health and /metrics
  --json              Emit machine-readable JSON on stdout
  -h, --help          Show this help
`)
}

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	os.Exit(run(ctx, os.Args[1:], os.Stdout, os.Stderr))
}

func writeJSON(w io.Writer, v any) int {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	_ = enc.Encode(v)
	return 0
}

func run(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	opts := defaultOpts()
	opts.out, opts.errOut = stdout, stderr

	fs := flag.NewFlagSet("faf", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.Usage = func() { usage(stderr) }
	fs.StringVar(&opts.socket, "socket", opts.socket, "supervisor UNIX socket")
	fs.StringVar(&opts.profiles, "profiles", opts.profiles, "profiles directory")
	fs.StringVar(&opts.modelsDir, "models-dir", opts.modelsDir, "model bundle root")
	fs.StringVar(&opts.checker, "checker", opts.checker, "cfgcheck binary path")
	fs.StringVar(&opts.engineURL, "engine-url", opts.engineURL, "engine HTTP base URL")
	fs.BoolVar(&opts.asJSON, "json", false, "machine-readable JSON output")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	rest := fs.Args()
	if len(rest) == 0 {
		if !opts.asJSON && isTTY(os.Stdin) {
			return runTUI(ctx, opts)
		}
		usage(stderr)
		return 2
	}
	cmd, sub := rest[0], rest[1:]
	switch cmd {
	case "help", "-h", "--help":
		usage(stdout)
		return 0
	case "version":
		if opts.asJSON {
			return writeJSON(stdout, map[string]string{"version": buildVersion})
		}
		fmt.Fprintln(stdout, buildVersion)
		return 0
	case "status":
		return cmdStatus(ctx, opts)
	case "start":
		return cmdLifecycle(ctx, opts, "start")
	case "stop":
		return cmdLifecycle(ctx, opts, "stop")
	case "restart":
		return cmdLifecycle(ctx, opts, "restart")
	case "logs":
		return cmdLogs(ctx, opts, sub)
	case "profiles":
		return cmdProfiles(ctx, opts, sub)
	case "models":
		return cmdModels(ctx, opts, sub)
	case "autostart":
		return cmdAutostart(opts, sub)
	case "diag":
		return cmdDiag(ctx, opts, sub)
	case "tui":
		return runTUI(ctx, opts)
	default:
		fmt.Fprintf(stderr, "faf: unknown command %q (try: faf help)\n", cmd)
		return 2
	}
}

func (o globalOpts) resolvedEngineURL() string {
	if o.engineURL != "" {
		return o.engineURL
	}
	return profiles.EngineURL(o.profiles)
}

func cmdStatus(ctx context.Context, o globalOpts) int {
	sup := supclient.New(o.socket)
	st, supErr := sup.Status(ctx)
	active := profiles.Active(o.profiles)
	snap := metrics.Fetch(ctx, o.resolvedEngineURL(), 2*time.Second)

	if o.asJSON {
		out := map[string]any{
			"active_profile": active,
			"engine_url":     o.resolvedEngineURL(),
			"metrics":        snap,
		}
		if st != nil {
			out["supervisor"] = st
		} else if supErr != nil {
			out["supervisor_error"] = supErr.Error()
		}
		writeJSON(o.out, out)
		if supErr != nil && !snap.Reachable {
			return 1
		}
		return 0
	}

	if st != nil {
		fmt.Fprintf(o.out, "supervisor: %s", st.Status)
		if st.DeployMode != "" {
			fmt.Fprintf(o.out, " (%s, user=%s)", st.DeployMode, st.EngineUser)
		}
		if st.Error != "" {
			fmt.Fprintf(o.out, " — %s", st.Error)
		}
		fmt.Fprintln(o.out)
	} else {
		fmt.Fprintf(o.out, "supervisor: unreachable (%v)\n", supErr)
	}
	if active != "" {
		fmt.Fprintf(o.out, "profile:    %s\n", active)
	}
	if snap.Reachable {
		state := "ready"
		if snap.Health != nil && !snap.Health.OK {
			state = snap.Health.Status
			if state == "" {
				state = "starting"
			}
		}
		model := ""
		if snap.Health != nil {
			model = snap.Health.ModelID
			if model == "" {
				model = snap.Health.Model
			}
		}
		fmt.Fprintf(o.out, "engine:     %s (%s)", state, o.resolvedEngineURL())
		if model != "" {
			fmt.Fprintf(o.out, " model=%s", model)
		}
		fmt.Fprintln(o.out)
		if snap.DecodeTokS > 0 || snap.PrefillTokS > 0 || snap.TotalSlots > 0 {
			fmt.Fprintf(o.out, "throughput: decode=%.1f tok/s  prefill=%.1f tok/s", snap.DecodeTokS, snap.PrefillTokS)
			if snap.TTFTMs > 0 {
				fmt.Fprintf(o.out, "  ttft=%.0f ms", snap.TTFTMs)
			}
			if snap.HasMTP {
				fmt.Fprintf(o.out, "  mtp=%.0f%%", snap.MTPAcceptRate*100)
			}
			fmt.Fprintln(o.out)
			if snap.TotalSlots > 0 || snap.KVTotalTokens > 0 {
				fmt.Fprintf(o.out, "slots:      %d/%d active  queued=%d  kv=%d/%d\n",
					snap.ActiveSlots, snap.TotalSlots, snap.QueuedRequests, snap.KVUsedTokens, snap.KVTotalTokens)
			}
		}
	} else {
		fmt.Fprintf(o.out, "engine:     offline (%s)\n", o.resolvedEngineURL())
	}
	if supErr != nil && !snap.Reachable {
		return 1
	}
	return 0
}

func cmdLifecycle(ctx context.Context, o globalOpts, action string) int {
	sup := supclient.New(o.socket)
	var (
		changed = true
		err     error
	)
	switch action {
	case "start":
		changed, err = sup.Start(ctx)
	case "stop":
		changed, err = sup.Stop(ctx)
	case "restart":
		err = sup.Restart(ctx)
	}
	if err != nil {
		if o.asJSON {
			writeJSON(o.out, map[string]any{"ok": false, "action": action, "error": err.Error()})
		} else {
			fmt.Fprintf(o.errOut, "faf %s: %v\n", action, err)
		}
		return 1
	}
	if o.asJSON {
		return writeJSON(o.out, map[string]any{"ok": true, "action": action, "changed": changed})
	}
	if !changed {
		fmt.Fprintf(o.out, "%s: no change\n", action)
	} else {
		fmt.Fprintf(o.out, "%s: ok\n", action)
	}
	return 0
}

func cmdLogs(ctx context.Context, o globalOpts, args []string) int {
	fs := flag.NewFlagSet("logs", flag.ContinueOnError)
	fs.SetOutput(o.errOut)
	tail := fs.Int("tail", 100, "number of lines")
	follow := fs.Bool("f", false, "follow log output")
	fs.BoolVar(follow, "follow", false, "follow log output")
	if err := fs.Parse(reorderFlags(args, "f", "follow")); err != nil {
		return 2
	}
	sup := supclient.New(o.socket)
	lines, err := sup.Logs(ctx, *tail)
	if err != nil {
		fmt.Fprintf(o.errOut, "faf logs: %v\n", err)
		return 1
	}
	if o.asJSON && !*follow {
		return writeJSON(o.out, map[string]any{"lines": lines})
	}
	for _, l := range lines {
		fmt.Fprintln(o.out, l)
	}
	if !*follow {
		return 0
	}
	last := append([]string(nil), lines...)
	ticker := time.NewTicker(time.Second)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return 0
		case <-ticker.C:
			cur, err := sup.Logs(ctx, max(*tail, 200))
			if err != nil {
				continue
			}
			newLines := diffTail(last, cur)
			for _, l := range newLines {
				fmt.Fprintln(o.out, l)
			}
			last = cur
		}
	}
}

func diffTail(prev, cur []string) []string {
	if len(prev) == 0 {
		return cur
	}
	maxOverlap := min(len(prev), len(cur))
	for ov := maxOverlap; ov > 0; ov-- {
		match := true
		for i := 0; i < ov; i++ {
			if prev[len(prev)-ov+i] != cur[i] {
				match = false
				break
			}
		}
		if match {
			return cur[ov:]
		}
	}
	return cur
}

func cmdProfiles(ctx context.Context, o globalOpts, args []string) int {
	if len(args) == 0 {
		args = []string{"list"}
	}
	switch args[0] {
	case "list", "ls":
		list, err := profiles.ListE(o.profiles)
		if err != nil {
			if errors.Is(err, os.ErrPermission) {
				fmt.Fprintf(o.errOut, "faf profiles list: permission denied on %s — run: sudo usermod -aG faf $USER && newgrp faf\n", o.profiles)
			} else {
				fmt.Fprintf(o.errOut, "faf profiles list: %v\n", err)
			}
			return 1
		}
		if o.asJSON {
			return writeJSON(o.out, list)
		}
		if len(list) == 0 {
			fmt.Fprintf(o.out, "no profiles in %s\n", o.profiles)
			return 0
		}
		for _, p := range list {
			if p.Unreadable {
				fmt.Fprintf(o.out, "! %-42s unreadable (run: sudo chmod 660 %s/*.conf %s/.active)\n", p.Name, o.profiles, o.profiles)
				continue
			}
			mark := " "
			if p.Active {
				mark = "*"
			}
			wState := "missing"
			if p.Weights == "" {
				wState = "unset"
			} else if p.WeightsOK {
				wState = "ok"
			}
			fmt.Fprintf(o.out, "%s %-42s model=%-24s slots=%-3s port=%d weights=%s\n",
				mark, p.Name, nonEmpty(p.ModelID, "-"), nonEmpty(p.Slots, "-"), p.Port, wState)
		}
		return 0
	case "templates":
		tmpls := profiles.Templates(profiles.SeedDir())
		if o.asJSON {
			return writeJSON(o.out, tmpls)
		}
		for _, t := range tmpls {
			fmt.Fprintln(o.out, t)
		}
		return 0
	case "new", "create":
		fs := flag.NewFlagSet("profiles new", flag.ContinueOnError)
		fs.SetOutput(o.errOut)
		tmpl := fs.String("template", "", "template file in /etc/faf")
		from := fs.String("from", "", "copy existing profile name")
		weights := fs.String("weights", "", "path to .faf weights file")
		modelID := fs.String("model-id", "", "model-id override")
		activate := fs.Bool("activate", false, "activate after creating")
		if err := fs.Parse(reorderFlags(args[1:], "activate")); err != nil {
			return 2
		}
		if fs.NArg() != 1 {
			fmt.Fprintln(o.errOut, "usage: faf profiles new <name> [--template FILE | --from NAME | --weights PATH [--model-id ID]] [--activate]")
			return 2
		}
		rawName := fs.Arg(0)
		var (
			created string
			err     error
		)
		switch {
		case *from != "":
			var data []byte
			data, err = profiles.Read(o.profiles, *from)
			if err == nil {
				created, err = profiles.NormalizeName(rawName)
			}
			if err == nil {
				err = profiles.SaveNew(o.profiles, created, data)
			}
		case *tmpl != "":
			created, err = profiles.CreateFromTemplate(o.profiles, profiles.SeedDir(), rawName, *tmpl)
		case *weights != "":
			absW, _ := filepath.Abs(*weights)
			dir := filepath.Dir(absW)
			_, _, _, ng, tok := models.InspectLocalDir(dir)
			mid := *modelID
			if mid == "" {
				mid = strings.TrimSuffix(filepath.Base(dir), "-faf")
			}
			created, err = profiles.CreateForModel(o.profiles, profiles.SeedDir(), rawName, mid, absW, ng, tok)
		default:
			created, err = profiles.CreateFromTemplate(o.profiles, profiles.SeedDir(), rawName, "faf-server.conf")
		}
		if err != nil {
			fmt.Fprintf(o.errOut, "faf profiles new: %v\n", err)
			return 1
		}
		if *activate {
			if err := profiles.Activate(o.profiles, created); err != nil {
				fmt.Fprintf(o.errOut, "faf profiles new: created %s, failed to activate: %v\n", created, err)
				return 1
			}
		}
		if o.asJSON {
			return writeJSON(o.out, map[string]any{"ok": true, "profile": created, "activated": *activate})
		}
		fmt.Fprintf(o.out, "created %s\n", created)
		return 0
	case "edit":
		if len(args) < 2 {
			fmt.Fprintln(o.errOut, "usage: faf profiles edit <name>")
			return 2
		}
		name := args[1]
		if !profiles.ValidName(name) {
			fmt.Fprintf(o.errOut, "faf profiles edit: invalid profile name %q\n", name)
			return 2
		}
		editor := resolveEditor()
		if editor == "" {
			fmt.Fprintln(o.errOut, "faf profiles edit: no editor found (install nano or set $EDITOR)")
			return 1
		}
		confPath := filepath.Join(o.profiles, name)
		cmd := exec.Command(editor, confPath)
		cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
		if err := cmd.Run(); err != nil {
			fmt.Fprintf(o.errOut, "faf profiles edit: %v\n", err)
			return 1
		}
		if _, err := os.Stat(o.checker); err == nil {
			if err := profiles.Check(o.checker, confPath); err != nil {
				fmt.Fprintf(o.errOut, "%s: INVALID\n%s\n", name, err)
				return 1
			}
			fmt.Fprintf(o.out, "%s: OK\n", name)
		}
		return 0
	case "rm", "delete":
		if len(args) < 2 {
			fmt.Fprintln(o.errOut, "usage: faf profiles rm <name>")
			return 2
		}
		if err := profiles.Delete(o.profiles, args[1]); err != nil {
			fmt.Fprintf(o.errOut, "faf profiles rm: %v\n", err)
			return 1
		}
		if o.asJSON {
			return writeJSON(o.out, map[string]any{"ok": true, "deleted": args[1]})
		}
		fmt.Fprintf(o.out, "deleted %s\n", args[1])
		return 0
	case "show", "cat":
		if len(args) < 2 {
			fmt.Fprintln(o.errOut, "usage: faf profiles show <name>")
			return 2
		}
		data, err := profiles.Read(o.profiles, args[1])
		if err != nil {
			fmt.Fprintf(o.errOut, "faf profiles show: %v\n", err)
			return 1
		}
		_, _ = o.out.Write(data)
		return 0
	case "check", "validate":
		name := ""
		if len(args) >= 2 {
			name = args[1]
		} else {
			name = profiles.Active(o.profiles)
		}
		if name == "" {
			fmt.Fprintln(o.errOut, "faf profiles check: no active profile; specify a name")
			return 2
		}
		confPath := filepath.Join(o.profiles, name)
		if !profiles.ValidName(name) {
			fmt.Fprintf(o.errOut, "faf profiles check: invalid profile name %q\n", name)
			return 2
		}
		err := profiles.Check(o.checker, confPath)
		if o.asJSON {
			if err != nil {
				writeJSON(o.out, map[string]any{"ok": false, "profile": name, "error": err.Error()})
				return 1
			}
			return writeJSON(o.out, map[string]any{"ok": true, "profile": name})
		}
		if err != nil {
			fmt.Fprintf(o.errOut, "%s: INVALID\n%s\n", name, err)
			return 1
		}
		fmt.Fprintf(o.out, "%s: OK\n", name)
		return 0
	case "use", "switch":
		fs := flag.NewFlagSet("profiles use", flag.ContinueOnError)
		fs.SetOutput(o.errOut)
		noRestart := fs.Bool("no-restart", false, "do not restart running engine")
		forceRestart := fs.Bool("restart", false, "restart even if currently stopped")
		if err := fs.Parse(reorderFlags(args[1:], "no-restart", "restart")); err != nil {
			return 2
		}
		if fs.NArg() != 1 {
			fmt.Fprintln(o.errOut, "usage: faf profiles use <name> [--no-restart|--restart]")
			return 2
		}
		name := fs.Arg(0)
		if !profiles.ValidName(name) {
			fmt.Fprintf(o.errOut, "faf profiles use: invalid profile name %q\n", name)
			return 2
		}
		confPath := filepath.Join(o.profiles, name)
		if _, err := os.Stat(confPath); err != nil {
			fmt.Fprintf(o.errOut, "faf profiles use: %v\n", err)
			return 1
		}
		if _, err := os.Stat(o.checker); err == nil {
			if err := profiles.Check(o.checker, confPath); err != nil {
				fmt.Fprintf(o.errOut, "faf profiles use: validation failed: %v\n", err)
				return 1
			}
		}
		if err := profiles.Activate(o.profiles, name); err != nil {
			fmt.Fprintf(o.errOut, "faf profiles use: %v\n", err)
			return 1
		}
		restarted := false
		if !*noRestart {
			sup := supclient.New(o.socket)
			st, serr := sup.Status(ctx)
			if serr == nil && (st.IsRunning() || *forceRestart) {
				if err := sup.Restart(ctx); err != nil {
					fmt.Fprintf(o.errOut, "faf profiles use: activated %s, but restart failed: %v\n", name, err)
					return 1
				}
				restarted = true
			}
		}
		if o.asJSON {
			return writeJSON(o.out, map[string]any{"ok": true, "active_profile": name, "restarted": restarted})
		}
		if restarted {
			fmt.Fprintf(o.out, "activated %s (engine restarted)\n", name)
		} else {
			fmt.Fprintf(o.out, "activated %s\n", name)
		}
		return 0
	default:
		fmt.Fprintf(o.errOut, "faf profiles: unknown subcommand %q\n", args[0])
		return 2
	}
}

func cmdModels(ctx context.Context, o globalOpts, args []string) int {
	if len(args) == 0 {
		args = []string{"list"}
	}
	switch args[0] {
	case "list", "ls":
		local := models.ScanLocal(o.modelsDir)
		profs := profiles.List(o.profiles)
		linked := make(map[string][]string)
		for _, p := range profs {
			if p.Weights != "" {
				d := filepath.Clean(filepath.Dir(p.Weights))
				linked[d] = append(linked[d], p.Name)
			}
		}
		if o.asJSON {
			type row struct {
				models.LocalModel
				Profiles []string `json:"profiles,omitempty"`
			}
			rows := make([]row, len(local))
			for i, m := range local {
				rows[i] = row{LocalModel: m, Profiles: linked[filepath.Clean(m.Path)]}
			}
			return writeJSON(o.out, rows)
		}
		for _, m := range local {
			id := m.CatalogID
			if id == "" {
				id = m.Dir + " (local)"
			}
			status := m.StatusLabel()
			if m.WeightsSize > 0 {
				status += " " + fmtBytes(m.WeightsSize)
			}
			ps := linked[filepath.Clean(m.Path)]
			profLabel := ""
			if len(ps) > 0 {
				profLabel = "  profiles=" + strings.Join(ps, ",")
			} else if len(m.Weights) > 0 {
				profLabel = "  profiles=none"
			}
			fmt.Fprintf(o.out, "%-32s %-32s [%s]%s\n", id, status, nonEmpty(m.Repo, "local"), profLabel)
		}
		return 0
	case "pull":
		return cmdModelsPull(ctx, o, args[1:])
	case "verify":
		return cmdModelsVerify(ctx, o, args[1:])
	case "remote", "hf":
		return cmdModelsRemote(ctx, o, args[1:])
	case "rm", "delete":
		return cmdModelsRM(o, args[1:])
	default:
		fmt.Fprintf(o.errOut, "faf models: unknown subcommand %q\n", args[0])
		return 2
	}
}

func cmdModelsRemote(ctx context.Context, o globalOpts, args []string) int {
	fs := flag.NewFlagSet("models remote", flag.ContinueOnError)
	fs.SetOutput(o.errOut)
	collection := fs.String("collection", models.DefaultCollection, "Hugging Face collection slug")
	author := fs.String("author", "", "list *-faf repos by author/org instead of collection")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	var (
		repos []string
		err   error
	)
	if strings.TrimSpace(*author) != "" {
		repos, err = models.ListAuthorRepos(ctx, nil, "", *author)
	} else {
		repos, err = models.ListCollectionRepos(ctx, nil, "", *collection)
	}
	if err != nil {
		fmt.Fprintf(o.errOut, "faf models remote: %v\n", err)
		return 1
	}
	if o.asJSON {
		return writeJSON(o.out, repos)
	}
	for _, r := range repos {
		fmt.Fprintln(o.out, r)
	}
	return 0
}

func cmdModelsRM(o globalOpts, args []string) int {
	fs := flag.NewFlagSet("models rm", flag.ContinueOnError)
	fs.SetOutput(o.errOut)
	modelsDir := fs.String("models-dir", o.modelsDir, "bundle root directory")
	yes := fs.Bool("yes", false, "skip confirmation prompt")
	fs.BoolVar(yes, "y", false, "skip confirmation prompt")
	if err := fs.Parse(reorderFlags(args, "yes", "y")); err != nil {
		return 2
	}
	if fs.NArg() != 1 {
		fmt.Fprintln(o.errOut, "usage: faf models rm <id|dir> [--models-dir DIR] [-y|--yes]")
		return 2
	}
	ref := fs.Arg(0)
	dirName := ref
	if entry, ok, err := models.FindCatalog(ref); err == nil && ok {
		dirName = entry.Dir
	}
	if dirName == "" || dirName == "." || dirName == ".." || strings.ContainsAny(dirName, `/\`) {
		fmt.Fprintf(o.errOut, "faf models rm: invalid model directory %q\n", ref)
		return 2
	}
	root := filepath.Clean(*modelsDir)
	target := filepath.Clean(filepath.Join(root, dirName))
	if target == root || !strings.HasPrefix(target, root+string(filepath.Separator)) {
		fmt.Fprintf(o.errOut, "faf models rm: refusing to delete outside %s\n", root)
		return 2
	}
	if _, err := os.Stat(target); err != nil {
		fmt.Fprintf(o.errOut, "faf models rm: %v\n", err)
		return 1
	}
	for _, p := range profiles.List(o.profiles) {
		if p.Active && p.Weights != "" && filepath.Clean(filepath.Dir(p.Weights)) == target {
			fmt.Fprintf(o.errOut, "faf models rm: %s is used by active profile %s\n", dirName, p.Name)
			return 1
		}
	}
	if !*yes {
		fmt.Fprintf(o.errOut, "refusing to delete %s without -y/--yes\n", target)
		return 2
	}
	if err := os.RemoveAll(target); err != nil {
		fmt.Fprintf(o.errOut, "faf models rm: %v\n", err)
		return 1
	}
	if o.asJSON {
		return writeJSON(o.out, map[string]any{"ok": true, "deleted": target})
	}
	fmt.Fprintf(o.out, "deleted %s\n", target)
	return 0
}

func cmdModelsPull(ctx context.Context, o globalOpts, args []string) int {
	fs := flag.NewFlagSet("models pull", flag.ContinueOnError)
	fs.SetOutput(o.errOut)
	modelsDir := fs.String("models-dir", o.modelsDir, "bundle root directory")
	exactDir := fs.String("dir", "", "exact target directory (overrides --models-dir/<dir>)")
	weights := fs.String("weights", "", "specific .faf weights file")
	noRetry := fs.Bool("no-retry", false, "disable automatic retry on network drops")
	streams := fs.Int("streams", 0, "parallel Range streams (default FAF_DL_STREAMS or 4, max 16)")
	if err := fs.Parse(reorderFlags(args, "no-retry")); err != nil {
		return 2
	}
	if fs.NArg() != 1 {
		fmt.Fprintln(o.errOut, "usage: faf models pull <id|owner/repo> [--weights FILE] [--models-dir DIR | --dir DIR] [--no-retry]")
		return 2
	}
	ref := fs.Arg(0)
	b, err := models.ResolveBundle(ctx, nil, "", ref, *weights)
	if err != nil {
		fmt.Fprintf(o.errOut, "faf models pull: %v\n", err)
		if strings.HasPrefix(err.Error(), "unknown model") || strings.HasPrefix(err.Error(), "invalid ") {
			return 2
		}
		return 1
	}
	opts := models.PullOptions{
		RootDir:  *modelsDir,
		ExactDir: *exactDir,
		Weights:  *weights,
		Retry:    !*noRetry,
		Streams:  *streams,
		OnRetry: func(file string, offset int64, cause string, delay time.Duration) {
			fmt.Fprintf(o.errOut, "retry %s at byte %d: %s, waiting %s\n", file, offset, cause, delay.Round(time.Millisecond))
		},
	}
	dest := models.TargetDir(b, opts)
	fmt.Fprintf(o.errOut, "pulling %s (%s @ %s) -> %s\n", b.ID, b.Repo, models.PartialTag(b.Revision), dest)

	var lastPrint time.Time
	var lastPhase, lastFile string
	opts.OnProgress = func(ev models.ProgressEvent) {
		now := time.Now()
		if ev.Phase == "done" {
			fmt.Fprintf(o.errOut, "\r\033[Kdone: %s (%s)\n", b.ID, fmtBytes(ev.Total))
			return
		}
		if ev.Phase == lastPhase && ev.File == lastFile && now.Sub(lastPrint) < 250*time.Millisecond {
			return
		}
		lastPrint, lastPhase, lastFile = now, ev.Phase, ev.File
		pct := 0.0
		if ev.Total > 0 {
			pct = float64(ev.Bytes) * 100 / float64(ev.Total)
		}
		fmt.Fprintf(o.errOut, "\r\033[K[%s] %s  %.1f%% (%s / %s) %.1f MB/s",
			ev.Phase, ev.File, pct, fmtBytes(ev.Bytes), fmtBytes(ev.Total), ev.Speed/(1024*1024))
	}
	if err := models.Pull(ctx, b, opts); err != nil {
		fmt.Fprintf(o.errOut, "\nfaf models pull: %v\n", err)
		return 1
	}
	if o.asJSON {
		return writeJSON(o.out, map[string]any{"ok": true, "id": b.ID, "repo": b.Repo, "revision": b.Revision, "dir": dest, "bytes": b.Size})
	}
	fmt.Fprintln(o.out, dest)
	return 0
}

func cmdModelsVerify(ctx context.Context, o globalOpts, args []string) int {
	fs := flag.NewFlagSet("models verify", flag.ContinueOnError)
	fs.SetOutput(o.errOut)
	modelsDir := fs.String("models-dir", o.modelsDir, "bundle root directory")
	exactDir := fs.String("dir", "", "exact directory to verify")
	weights := fs.String("weights", "", "specific .faf weights file")
	if err := fs.Parse(reorderFlags(args)); err != nil {
		return 2
	}
	if fs.NArg() != 1 {
		fmt.Fprintln(o.errOut, "usage: faf models verify <id|owner/repo> [--weights FILE] [--models-dir DIR | --dir DIR]")
		return 2
	}
	ref := fs.Arg(0)
	b, err := models.ResolveBundle(ctx, nil, "", ref, *weights)
	if err != nil {
		fmt.Fprintf(o.errOut, "faf models verify: %v\n", err)
		if strings.HasPrefix(err.Error(), "unknown model") || strings.HasPrefix(err.Error(), "invalid ") {
			return 2
		}
		return 1
	}
	dir := *exactDir
	if dir == "" {
		dir = filepath.Join(*modelsDir, b.Dir)
	}
	res, err := models.VerifyBundle(ctx, b, dir)
	if err != nil {
		fmt.Fprintf(o.errOut, "faf models verify: %v\n", err)
		return 1
	}
	if o.asJSON {
		writeJSON(o.out, res)
		if !res.OK {
			return 1
		}
		return 0
	}
	for _, fr := range res.Files {
		label := strings.ToUpper(fr.Status)
		if fr.Detail != "" {
			fmt.Fprintf(o.out, "%-10s %s (%s)\n", label, fr.File, fr.Detail)
		} else {
			fmt.Fprintf(o.out, "%-10s %s\n", label, fr.File)
		}
	}
	if !res.OK {
		return 1
	}
	return 0
}

func cmdAutostart(o globalOpts, args []string) int {
	st, err := profiles.ReadState(o.profiles)
	if err != nil {
		fmt.Fprintf(o.errOut, "faf autostart: %v\n", err)
		return 1
	}
	if len(args) == 0 || args[0] == "status" {
		if o.asJSON {
			return writeJSON(o.out, map[string]bool{"autostart_on_boot": st.AutostartOnBoot})
		}
		if st.AutostartOnBoot {
			fmt.Fprintln(o.out, "on")
		} else {
			fmt.Fprintln(o.out, "off")
		}
		return 0
	}
	switch strings.ToLower(args[0]) {
	case "on", "true", "1", "enable":
		st.AutostartOnBoot = true
	case "off", "false", "0", "disable":
		st.AutostartOnBoot = false
	default:
		fmt.Fprintln(o.errOut, "usage: faf autostart [status|on|off]")
		return 2
	}
	if err := profiles.WriteState(o.profiles, st); err != nil {
		fmt.Fprintf(o.errOut, "faf autostart: %v\n", err)
		return 1
	}
	if o.asJSON {
		return writeJSON(o.out, map[string]bool{"autostart_on_boot": st.AutostartOnBoot})
	}
	fmt.Fprintf(o.out, "autostart: %s\n", args[0])
	return 0
}

func cmdDiag(ctx context.Context, o globalOpts, args []string) int {
	fs := flag.NewFlagSet("diag", flag.ContinueOnError)
	fs.SetOutput(o.errOut)
	outPath := fs.String("out", "", "output file (.md or .tar.gz/.tgz); omit to print Markdown to stdout")
	redactHome := fs.Bool("redact-home", false, "redact /home/<user> and /root paths")
	tail := fs.Int("tail", 500, "number of log lines to inspect (1-3000)")
	if err := fs.Parse(reorderFlags(args, "redact-home")); err != nil {
		return 2
	}
	if fs.NArg() > 0 {
		fmt.Fprintln(o.errOut, "usage: faf diag [--out report.md|report.tar.gz] [--redact-home] [--tail N]")
		return 2
	}
	n := min(max(*tail, 1), 3000)
	rep := diag.Collect(ctx, diag.Options{
		Version:    buildVersion,
		Component:  "faf",
		Socket:     o.socket,
		Profiles:   o.profiles,
		ModelsDir:  o.modelsDir,
		EngineURL:  o.engineURL,
		LogTail:    n,
		RedactHome: *redactHome,
	})
	if *outPath == "" {
		if o.asJSON {
			return writeJSON(o.out, rep)
		}
		_, _ = io.WriteString(o.out, rep.RenderMarkdown())
		return 0
	}
	lower := strings.ToLower(*outPath)
	var (
		data []byte
		err  error
	)
	if strings.HasSuffix(lower, ".tar.gz") || strings.HasSuffix(lower, ".tgz") {
		data, err = rep.RenderTarGz()
	} else {
		data = []byte(rep.RenderMarkdown())
	}
	if err != nil {
		fmt.Fprintf(o.errOut, "faf diag: %v\n", err)
		return 1
	}
	if err := os.WriteFile(*outPath, data, 0o644); err != nil {
		fmt.Fprintf(o.errOut, "faf diag: %v\n", err)
		return 1
	}
	if o.asJSON {
		return writeJSON(o.out, map[string]any{"ok": true, "path": *outPath, "bytes": len(data), "redact_home": *redactHome})
	}
	fmt.Fprintf(o.out, "wrote %s (%s)\n", *outPath, fmtBytes(int64(len(data))))
	return 0
}

func resolveEditor() string {
	for _, env := range []string{"VISUAL", "EDITOR"} {
		if v := strings.TrimSpace(os.Getenv(env)); v != "" {
			return v
		}
	}
	for _, cand := range []string{"nano", "nvim", "vim", "vi"} {
		if p, err := exec.LookPath(cand); err == nil {
			return p
		}
	}
	return ""
}

func isTTY(f *os.File) bool {
	if f == nil {
		return false
	}
	fi, err := f.Stat()
	return err == nil && fi.Mode()&os.ModeCharDevice != 0
}

// reorderFlags allows flags before or after positional arguments.
func reorderFlags(args []string, boolFlags ...string) []string {
	isBool := func(name string) bool {
		name = strings.TrimLeft(name, "-")
		for _, b := range boolFlags {
			if name == b {
				return true
			}
		}
		return false
	}
	var flags, pos []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--" {
			pos = append(pos, args[i+1:]...)
			break
		}
		if strings.HasPrefix(a, "-") && a != "-" {
			flags = append(flags, a)
			if !strings.Contains(a, "=") && !isBool(a) && i+1 < len(args) {
				flags = append(flags, args[i+1])
				i++
			}
		} else {
			pos = append(pos, a)
		}
	}
	return append(flags, pos...)
}

func nonEmpty(s, fallback string) string {
	if s == "" {
		return fallback
	}
	return s
}

func fmtBytes(b int64) string {
	const (
		KB = 1024.0
		MB = 1024 * KB
		GB = 1024 * MB
	)
	f := float64(b)
	switch {
	case f >= GB:
		return fmt.Sprintf("%.2f GiB", f/GB)
	case f >= MB:
		return fmt.Sprintf("%.1f MiB", f/MB)
	case f >= KB:
		return fmt.Sprintf("%.1f KiB", f/KB)
	default:
		return fmt.Sprintf("%d B", b)
	}
}
