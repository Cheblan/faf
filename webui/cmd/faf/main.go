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
	"sync"
	"syscall"
	"time"

	"faf/webui/internal/diag"
	"faf/webui/internal/loras"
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

Run `+"`faf`"+` with no arguments in a terminal to launch the interactive TUI.

Commands:
  status                        Show supervisor state, active profile, and live metrics
  start                         Start faf-server via faf-supervisor
  stop                          Stop faf-server via faf-supervisor
  restart                       Restart faf-server via faf-supervisor
  logs [--tail N] [-f]          Print or follow engine logs from faf-supervisor
  profiles list                 List .conf profiles
  profiles show <name>          Print profile contents (supports --json)
  profiles new <name>           Create profile (--template FILE | --from NAME | --weights PATH [--model-id ID] [--activate])
  profiles edit <name>          Edit profile in $VISUAL/$EDITOR (flags allowed) and validate
  profiles rm <name>            Delete a non-active profile
  profiles templates            List template configs in /etc/faf
  profiles use <name>           Validate, activate, and restart if running (--no-restart|--restart)
  profiles check [name]         Validate profile with cfgcheck (defaults to active)
  models list                   List catalog and local models with linked profiles
  models remote                 List models in HF collection (--collection SLUG | --author USER)
  models pull <ref>             Download/resume model bundle (id, owner/repo, or https://huggingface.co/ URL)
                                Flags: --weights FILE, --models-dir DIR | --dir DIR, --streams N (1-16), --no-retry
  models verify <ref>           Verify local files read-only against Hugging Face hashes
                                (id, owner/repo, or https://huggingface.co/ URL; --weights, --models-dir | --dir)
  models rm <id|dir> [-y|--yes] Delete local model directory (weights & .part files)
  loras list                    List installed PEFT LoRA adapters (supports --json)
  loras search [flags]          Search HF for PEFT LoRAs (--base, --q, --derivatives, --sort, --limit, --arch)
  loras inspect <repo-or-url>   Check PEFT adapter_config.json compatibility (--revision, --subfolder)
  loras pull <repo-or-url>      Download PEFT LoRA into <models-dir>/loras/ (--revision, --subfolder)
  loras rm <dir>                Delete a managed LoRA directory
  loras check-updates           Check HF-tracked local LoRAs for newer revisions
  loras update <dir>            Update a managed LoRA to the latest tracked revision
  autostart [status|on|off]     Read or toggle autostart_on_boot in state.json (also accepts enable/disable/1/0/true/false)
  diag [--out FILE]             Export sanitized diagnostic report (.md or .tar.gz; alias: doctor)
                                Flags: --out FILE, --redact-home, --tail N (1-3000)
  tui                           Launch interactive terminal UI (default when no args in a TTY)
  version                       Print version

Global flags (also via env: FAF_SOCKET, FAF_PROFILES_DIR, FAF_MODELS_DIR, FAF_CHECKER, FAF_ENGINE_URL):
  --socket PATH       Supervisor UNIX socket (default /run/faf/control.sock)
  --profiles PATH     Profiles directory (default /var/lib/faf/profiles)
  --models-dir PATH   Default model bundle root (default /models)
  --checker PATH      Path to cfgcheck binary (default /usr/libexec/faf/cfgcheck)
  --engine-url URL    Override engine HTTP base URL for /health and /metrics
  --json              Emit machine-readable JSON on stdout (and JSON errors on stderr)
  -h, --help          Show this help
`)
}

func profilesUsage(w io.Writer) {
	fmt.Fprint(w, `Usage: faf profiles <subcommand> [args]

Subcommands:
  list                          List .conf profiles
  templates                     List template configs in /etc/faf
  show <name>                   Print profile contents (supports --json)
  new <name> [flags]            Create profile (--template FILE | --from NAME | --weights PATH [--model-id ID] [--activate])
  edit <name>                   Edit profile in $VISUAL/$EDITOR and validate with cfgcheck
  rm <name>                     Delete a non-active profile
  use <name> [flags]            Validate, activate, and restart if running (--no-restart | --restart)
  check [name]                  Validate profile with cfgcheck (defaults to active)

Missing .conf extensions are resolved automatically when <name>.conf exists.
`)
}

func modelsUsage(w io.Writer) {
	fmt.Fprint(w, `Usage: faf models <subcommand> [args]

Subcommands:
  list                          List catalog and local models with linked profiles
  remote [flags]                List HF collection repos (--collection SLUG | --author USER)
  pull <ref> [flags]            Download/resume model bundle
                                <ref>: catalog id, owner/repo, or https://huggingface.co/... URL
                                Flags: --weights FILE, --models-dir DIR | --dir DIR, --streams N (1-16), --no-retry
  verify <ref> [flags]          Verify local files read-only against Hugging Face hashes
                                Flags: --weights FILE, --models-dir DIR | --dir DIR
  check-updates                 Check HF-tracked local model packs for newer revisions
  update <ref|dir> [flags]      Update a local model pack from Hugging Face (aliases: pull flags)
  rm <id|dir> [-y|--yes]        Delete local model directory (weights & .part files; --models-dir DIR)
`)
}

func emitError(o globalOpts, prefix string, err error) {
	if o.asJSON {
		enc := json.NewEncoder(o.errOut)
		enc.SetIndent("", "  ")
		_ = enc.Encode(map[string]any{"ok": false, "error": err.Error()})
		return
	}
	fmt.Fprintf(o.errOut, "%s: %v\n", prefix, err)
}

func emitErrorMsg(o globalOpts, prefix, msg string) {
	emitError(o, prefix, errors.New(msg))
}

func newSubFlagSet(o *globalOpts, name string) *flag.FlagSet {
	fs := flag.NewFlagSet(name, flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	fs.Usage = func() {}
	fs.BoolVar(&o.asJSON, "json", o.asJSON, "emit machine-readable JSON on stdout")
	return fs
}

func preScanJSON(fs *flag.FlagSet, args []string) bool {
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--" {
			break
		}
		if a == "--json" || a == "-json" || a == "--json=true" || a == "-json=true" {
			return true
		}
		if strings.HasPrefix(a, "-") && a != "-" && !strings.Contains(a, "=") {
			name := strings.TrimLeft(a, "-")
			if name == "h" || name == "help" {
				continue
			}
			if f := fs.Lookup(name); f != nil {
				if bf, ok := f.Value.(interface{ IsBoolFlag() bool }); !ok || !bf.IsBoolFlag() {
					i++
				}
			}
		}
	}
	return false
}

func parseSubFlags(fs *flag.FlagSet, o *globalOpts, args []string, helpFn func(io.Writer)) (bool, int) {
	if preScanJSON(fs, args) {
		o.asJSON = true
	}
	reordered := reorderFlagsFor(fs, args)
	if err := fs.Parse(reordered); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			helpFn(o.out)
			return false, 0
		}
		emitError(*o, "faf "+fs.Name(), err)
		return false, 2
	}
	return true, 0
}

func resolveProfileName(dir, raw string) string {
	if raw == "" || profiles.ValidName(raw) {
		return raw
	}
	if !strings.HasSuffix(raw, ".conf") {
		cand := raw + ".conf"
		if profiles.ValidName(cand) {
			if _, err := os.Stat(filepath.Join(dir, cand)); err == nil {
				return cand
			}
		}
	}
	return raw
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
	fs.SetOutput(io.Discard)
	fs.Usage = func() {}
	fs.StringVar(&opts.socket, "socket", opts.socket, "supervisor UNIX socket")
	fs.StringVar(&opts.profiles, "profiles", opts.profiles, "profiles directory")
	fs.StringVar(&opts.modelsDir, "models-dir", opts.modelsDir, "model bundle root")
	fs.StringVar(&opts.checker, "checker", opts.checker, "cfgcheck binary path")
	fs.StringVar(&opts.engineURL, "engine-url", opts.engineURL, "engine HTTP base URL")
	fs.BoolVar(&opts.asJSON, "json", false, "machine-readable JSON output")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			usage(stdout)
			return 0
		}
		if opts.asJSON {
			emitError(opts, "faf", err)
		} else {
			fmt.Fprintf(stderr, "faf: %v\n", err)
			usage(stderr)
		}
		return 2
	}
	if opts.modelsDir != "" {
		if abs, aerr := filepath.Abs(opts.modelsDir); aerr == nil {
			opts.modelsDir = abs
		}
	}
	rest := fs.Args()
	if len(rest) == 0 {
		if !opts.asJSON && isTTY(os.Stdin) && isTTY(os.Stdout) {
			return runTUI(ctx, opts)
		}
		if opts.asJSON {
			emitErrorMsg(opts, "faf", "missing command (try: faf help)")
			return 2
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
		vfs := newSubFlagSet(&opts, "version")
		if ok, code := parseSubFlags(vfs, &opts, sub, func(w io.Writer) {
			fmt.Fprintln(w, "usage: faf version [--json]")
		}); !ok {
			return code
		}
		if opts.asJSON {
			return writeJSON(stdout, map[string]string{"version": buildVersion})
		}
		fmt.Fprintln(stdout, buildVersion)
		return 0
	case "status":
		return cmdStatus(ctx, opts, sub)
	case "start":
		return cmdLifecycle(ctx, opts, "start", sub)
	case "stop":
		return cmdLifecycle(ctx, opts, "stop", sub)
	case "restart":
		return cmdLifecycle(ctx, opts, "restart", sub)
	case "logs":
		return cmdLogs(ctx, opts, sub)
	case "profiles":
		return cmdProfiles(ctx, opts, sub)
	case "models":
		return cmdModels(ctx, opts, sub)
	case "loras":
		return cmdLoras(ctx, opts, sub)
	case "autostart":
		return cmdAutostart(opts, sub)
	case "diag", "doctor":
		return cmdDiag(ctx, opts, sub)
	case "tui":
		tfs := newSubFlagSet(&opts, "tui")
		if ok, code := parseSubFlags(tfs, &opts, sub, func(w io.Writer) {
			fmt.Fprintln(w, "usage: faf tui")
		}); !ok {
			return code
		}
		return runTUI(ctx, opts)
	default:
		emitErrorMsg(opts, "faf", fmt.Sprintf("unknown command %q (try: faf help)", cmd))
		return 2
	}
}

func (o globalOpts) resolvedEngineURL() string {
	if o.engineURL != "" {
		return o.engineURL
	}
	return profiles.EngineURL(o.profiles)
}

func cmdStatus(ctx context.Context, o globalOpts, args []string) int {
	fs := newSubFlagSet(&o, "status")
	if ok, code := parseSubFlags(fs, &o, args, func(w io.Writer) {
		fmt.Fprintln(w, "usage: faf status [--json]")
	}); !ok {
		return code
	}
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

func cmdLifecycle(ctx context.Context, o globalOpts, action string, args []string) int {
	fs := newSubFlagSet(&o, action)
	if ok, code := parseSubFlags(fs, &o, args, func(w io.Writer) {
		fmt.Fprintf(w, "usage: faf %s [--json]\n", action)
	}); !ok {
		return code
	}
	sup := supclient.New(o.socket)
	var (
		changed = true
		err     error
	)
	switch action {
	case "start":
		if err = syncActiveConfForLifecycle(ctx, sup, o.profiles, o.checker, action); err == nil {
			changed, err = sup.Start(ctx)
		}
	case "stop":
		changed, err = sup.Stop(ctx)
	case "restart":
		if err = syncActiveConfForLifecycle(ctx, sup, o.profiles, o.checker, action); err == nil {
			err = sup.Restart(ctx)
		}
	}
	if err != nil {
		if o.asJSON {
			enc := json.NewEncoder(o.errOut)
			enc.SetIndent("", "  ")
			_ = enc.Encode(map[string]any{"ok": false, "action": action, "error": err.Error()})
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
	fs := newSubFlagSet(&o, "logs")
	tail := fs.Int("tail", 100, "number of lines")
	follow := fs.Bool("f", false, "follow log output")
	fs.BoolVar(follow, "follow", false, "follow log output")
	if ok, code := parseSubFlags(fs, &o, args, func(w io.Writer) {
		fmt.Fprintln(w, "usage: faf logs [--tail N] [-f|--follow] [--json]")
	}); !ok {
		return code
	}
	sup := supclient.New(o.socket)
	if !*follow {
		lines, err := sup.Logs(ctx, *tail)
		if err != nil {
			emitError(o, "faf logs", err)
			return 1
		}
		if o.asJSON {
			return writeJSON(o.out, map[string]any{"lines": lines})
		}
		for _, l := range lines {
			fmt.Fprintln(o.out, l)
		}
		return 0
	}
	fetchTail := max(*tail, 200)
	cur, err := sup.Logs(ctx, fetchTail)
	if err != nil {
		emitError(o, "faf logs", err)
		return 1
	}
	emitLine := func(l string) {
		fmt.Fprintln(o.out, l)
	}
	if o.asJSON {
		enc := json.NewEncoder(o.out)
		emitLine = func(l string) {
			_ = enc.Encode(map[string]string{"line": l})
		}
	}
	printLines := cur
	if *tail > 0 {
		n := min(len(cur), *tail)
		printLines = cur[len(cur)-n:]
	}
	for _, l := range printLines {
		emitLine(l)
	}
	last := cur
	ticker := time.NewTicker(time.Second)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return 0
		case <-ticker.C:
			cur, err := sup.Logs(ctx, fetchTail)
			if err != nil {
				continue
			}
			newLines := diffTail(last, cur)
			for _, l := range newLines {
				emitLine(l)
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

func stripLeadingFlags(o *globalOpts, args []string) (rest []string, showHelp bool) {
	for len(args) > 0 {
		switch args[0] {
		case "-h", "--help", "help":
			return nil, true
		case "--json", "-json", "--json=true", "-json=true":
			o.asJSON = true
			args = args[1:]
		case "--json=false", "-json=false":
			o.asJSON = false
			args = args[1:]
		default:
			return args, false
		}
	}
	return args, false
}

func cmdProfiles(ctx context.Context, o globalOpts, args []string) int {
	args, showHelp := stripLeadingFlags(&o, args)
	if showHelp {
		profilesUsage(o.out)
		return 0
	}
	if len(args) == 0 {
		args = []string{"list"}
	}
	switch args[0] {
	case "list", "ls":
		fs := newSubFlagSet(&o, "profiles list")
		if ok, code := parseSubFlags(fs, &o, args[1:], func(w io.Writer) {
			fmt.Fprintln(w, "usage: faf profiles list [--json]")
		}); !ok {
			return code
		}
		list, err := profiles.ListE(o.profiles)
		if err != nil {
			if errors.Is(err, os.ErrPermission) {
				emitErrorMsg(o, "faf profiles list", fmt.Sprintf("permission denied on %s — run: sudo usermod -aG faf $USER && newgrp faf", o.profiles))
			} else {
				emitError(o, "faf profiles list", err)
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
				fmt.Fprintf(o.out, "! %-42s unreadable (run: sudo chmod 660 %s/*.conf %s/.active %s/.active.conf)\n", p.Name, o.profiles, o.profiles, o.profiles)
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
		fs := newSubFlagSet(&o, "profiles templates")
		if ok, code := parseSubFlags(fs, &o, args[1:], func(w io.Writer) {
			fmt.Fprintln(w, "usage: faf profiles templates [--json]")
		}); !ok {
			return code
		}
		tmpls := profiles.Templates(profiles.SeedDir())
		if o.asJSON {
			if tmpls == nil {
				tmpls = []string{}
			}
			return writeJSON(o.out, tmpls)
		}
		for _, t := range tmpls {
			fmt.Fprintln(o.out, t)
		}
		return 0
	case "new", "create":
		fs := newSubFlagSet(&o, "profiles new")
		tmpl := fs.String("template", "", "template file in /etc/faf")
		from := fs.String("from", "", "copy existing profile name")
		weights := fs.String("weights", "", "path to .faf weights file")
		modelID := fs.String("model-id", "", "model-id override")
		activate := fs.Bool("activate", false, "activate after creating")
		if ok, code := parseSubFlags(fs, &o, args[1:], func(w io.Writer) {
			fmt.Fprintln(w, "usage: faf profiles new <name> [--template FILE | --from NAME | --weights PATH [--model-id ID]] [--activate] [--json]")
		}); !ok {
			return code
		}
		if fs.NArg() != 1 {
			emitErrorMsg(o, "faf profiles new", "usage: faf profiles new <name> [--template FILE | --from NAME | --weights PATH [--model-id ID]] [--activate]")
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
			data, err = profiles.Read(o.profiles, resolveProfileName(o.profiles, *from))
			if err == nil {
				created, err = profiles.NormalizeName(rawName)
			}
			if err == nil {
				err = profiles.SaveNew(o.profiles, created, data)
			}
		case *tmpl != "":
			created, err = profiles.CreateFromTemplate(o.profiles, profiles.SeedDir(), rawName, *tmpl)
		case *weights != "":
			var absW string
			absW, err = filepath.Abs(*weights)
			if err == nil {
				if _, serr := os.Stat(absW); serr != nil {
					emitError(o, "faf profiles new", fmt.Errorf("weights file not found: %w", serr))
					return 1
				}
				dir := filepath.Dir(absW)
				_, _, _, ng, tok := models.InspectLocalDir(dir)
				mid := *modelID
				if mid == "" {
					mid = strings.TrimSuffix(filepath.Base(dir), "-faf")
				}
				created, err = profiles.CreateForModel(o.profiles, profiles.SeedDir(), rawName, mid, absW, ng, tok)
			}
		default:
			created, err = profiles.CreateFromTemplate(o.profiles, profiles.SeedDir(), rawName, "faf-server.conf")
		}
		if err != nil {
			emitError(o, "faf profiles new", err)
			return 1
		}
		if *activate {
			if err := profiles.Activate(o.profiles, created); err != nil {
				emitError(o, "faf profiles new", fmt.Errorf("created %s, failed to activate: %w", created, err))
				return 1
			}
		}
		if o.asJSON {
			return writeJSON(o.out, map[string]any{"ok": true, "profile": created, "activated": *activate})
		}
		fmt.Fprintf(o.out, "created %s\n", created)
		return 0
	case "edit":
		fs := newSubFlagSet(&o, "profiles edit")
		if ok, code := parseSubFlags(fs, &o, args[1:], func(w io.Writer) {
			fmt.Fprintln(w, "usage: faf profiles edit <name>")
		}); !ok {
			return code
		}
		if o.asJSON {
			emitErrorMsg(o, "faf profiles edit", "interactive editor is not supported with --json")
			return 2
		}
		if fs.NArg() != 1 {
			emitErrorMsg(o, "faf profiles edit", "usage: faf profiles edit <name>")
			return 2
		}
		name := resolveProfileName(o.profiles, fs.Arg(0))
		if !profiles.ValidName(name) {
			emitErrorMsg(o, "faf profiles edit", fmt.Sprintf("invalid profile name %q", fs.Arg(0)))
			return 2
		}
		editor := resolveEditor()
		if editor == "" {
			emitErrorMsg(o, "faf profiles edit", "no editor found (install nano or set $EDITOR)")
			return 1
		}
		confPath := filepath.Join(o.profiles, name)
		cmd, err := editorCommand(editor, confPath)
		if err != nil {
			emitError(o, "faf profiles edit", err)
			return 1
		}
		cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
		if err := cmd.Run(); err != nil {
			emitError(o, "faf profiles edit", err)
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
		fs := newSubFlagSet(&o, "profiles rm")
		if ok, code := parseSubFlags(fs, &o, args[1:], func(w io.Writer) {
			fmt.Fprintln(w, "usage: faf profiles rm <name> [--json]")
		}); !ok {
			return code
		}
		if fs.NArg() != 1 {
			emitErrorMsg(o, "faf profiles rm", "usage: faf profiles rm <name>")
			return 2
		}
		name := resolveProfileName(o.profiles, fs.Arg(0))
		if err := profiles.Delete(o.profiles, name); err != nil {
			emitError(o, "faf profiles rm", err)
			return 1
		}
		if o.asJSON {
			return writeJSON(o.out, map[string]any{"ok": true, "deleted": name})
		}
		fmt.Fprintf(o.out, "deleted %s\n", name)
		return 0
	case "show", "cat":
		fs := newSubFlagSet(&o, "profiles show")
		if ok, code := parseSubFlags(fs, &o, args[1:], func(w io.Writer) {
			fmt.Fprintln(w, "usage: faf profiles show <name> [--json]")
		}); !ok {
			return code
		}
		if fs.NArg() != 1 {
			emitErrorMsg(o, "faf profiles show", "usage: faf profiles show <name>")
			return 2
		}
		name := resolveProfileName(o.profiles, fs.Arg(0))
		data, err := profiles.Read(o.profiles, name)
		if err != nil {
			emitError(o, "faf profiles show", err)
			return 1
		}
		if o.asJSON {
			return writeJSON(o.out, map[string]any{
				"profile": name,
				"path":    filepath.Join(o.profiles, name),
				"content": string(data),
			})
		}
		_, _ = o.out.Write(data)
		return 0
	case "check", "validate":
		fs := newSubFlagSet(&o, "profiles check")
		if ok, code := parseSubFlags(fs, &o, args[1:], func(w io.Writer) {
			fmt.Fprintln(w, "usage: faf profiles check [name] [--json]")
		}); !ok {
			return code
		}
		if fs.NArg() > 1 {
			emitErrorMsg(o, "faf profiles check", "usage: faf profiles check [name]")
			return 2
		}
		name := ""
		if fs.NArg() == 1 {
			name = resolveProfileName(o.profiles, fs.Arg(0))
		} else {
			name = profiles.Active(o.profiles)
		}
		if name == "" {
			emitErrorMsg(o, "faf profiles check", "no active profile; specify a name")
			return 2
		}
		if !profiles.ValidName(name) {
			emitErrorMsg(o, "faf profiles check", fmt.Sprintf("invalid profile name %q", name))
			return 2
		}
		confPath := filepath.Join(o.profiles, name)
		if _, err := os.Stat(confPath); err != nil {
			emitError(o, "faf profiles check", err)
			return 1
		}
		if _, err := os.Stat(o.checker); err != nil {
			msg := fmt.Sprintf("checker unavailable (%s)", o.checker)
			if o.asJSON {
				enc := json.NewEncoder(o.errOut)
				enc.SetIndent("", "  ")
				_ = enc.Encode(map[string]any{"ok": false, "profile": name, "status": "error", "error": msg})
			} else {
				fmt.Fprintf(o.errOut, "%s: ERROR: %s\n", name, msg)
			}
			return 1
		}
		err := profiles.Check(o.checker, confPath)
		if o.asJSON {
			if err != nil {
				enc := json.NewEncoder(o.errOut)
				enc.SetIndent("", "  ")
				_ = enc.Encode(map[string]any{"ok": false, "profile": name, "status": "invalid", "error": err.Error()})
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
		fs := newSubFlagSet(&o, "profiles use")
		noRestart := fs.Bool("no-restart", false, "do not restart running engine")
		forceRestart := fs.Bool("restart", false, "restart even if currently stopped")
		if ok, code := parseSubFlags(fs, &o, args[1:], func(w io.Writer) {
			fmt.Fprintln(w, "usage: faf profiles use <name> [--no-restart|--restart] [--json]")
		}); !ok {
			return code
		}
		if *noRestart && *forceRestart {
			emitErrorMsg(o, "faf profiles use", "--no-restart and --restart are mutually exclusive")
			return 2
		}
		if fs.NArg() != 1 {
			emitErrorMsg(o, "faf profiles use", "usage: faf profiles use <name> [--no-restart|--restart]")
			return 2
		}
		name := resolveProfileName(o.profiles, fs.Arg(0))
		if !profiles.ValidName(name) {
			emitErrorMsg(o, "faf profiles use", fmt.Sprintf("invalid profile name %q", fs.Arg(0)))
			return 2
		}
		confPath := filepath.Join(o.profiles, name)
		if _, err := os.Stat(confPath); err != nil {
			emitError(o, "faf profiles use", err)
			return 1
		}
		if _, err := os.Stat(o.checker); err == nil {
			if err := profiles.Check(o.checker, confPath); err != nil {
				emitError(o, "faf profiles use", fmt.Errorf("validation failed: %w", err))
				return 1
			}
		}
		if err := profiles.Activate(o.profiles, name); err != nil {
			emitError(o, "faf profiles use", err)
			return 1
		}
		restarted := false
		if !*noRestart {
			sup := supclient.New(o.socket)
			st, serr := sup.Status(ctx)
			if *forceRestart && serr != nil {
				emitError(o, "faf profiles use", fmt.Errorf("activated %s, but restart failed: %w", name, serr))
				return 1
			}
			if serr == nil && (st.IsRunning() || *forceRestart) {
				if err := sup.Restart(ctx); err != nil {
					emitError(o, "faf profiles use", fmt.Errorf("activated %s, but restart failed: %w", name, err))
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
		emitErrorMsg(o, "faf profiles", fmt.Sprintf("unknown subcommand %q (try: faf profiles --help)", args[0]))
		return 2
	}
}

func cmdModels(ctx context.Context, o globalOpts, args []string) int {
	args, showHelp := stripLeadingFlags(&o, args)
	if showHelp {
		modelsUsage(o.out)
		return 0
	}
	if len(args) == 0 {
		args = []string{"list"}
	}
	switch args[0] {
	case "list", "ls":
		fs := newSubFlagSet(&o, "models list")
		if ok, code := parseSubFlags(fs, &o, args[1:], func(w io.Writer) {
			fmt.Fprintln(w, "usage: faf models list [--json]")
		}); !ok {
			return code
		}
		local, err := models.ScanLocalE(o.modelsDir)
		if err != nil {
			if errors.Is(err, os.ErrPermission) || errors.Is(err, syscall.EACCES) || errors.Is(err, syscall.EPERM) {
				emitError(o, "faf models list", fmt.Errorf("permission denied reading %s: %w", o.modelsDir, err))
				return 1
			}
			if !o.asJSON {
				if errors.Is(err, os.ErrNotExist) {
					fmt.Fprintf(o.errOut, "faf models list: warning: models directory %s does not exist\n", o.modelsDir)
				} else {
					fmt.Fprintf(o.errOut, "faf models list: warning: cannot read %s: %v\n", o.modelsDir, err)
				}
			}
		}
		profs := profiles.List(o.profiles)
		linked := make(map[string][]string)
		for _, p := range profs {
			if p.Weights != "" {
				d := filepath.Clean(filepath.Dir(resolveWeightsPath(p.Weights, o.modelsDir)))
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
	case "update":
		return cmdModelsUpdate(ctx, o, args[1:])
	case "verify":
		return cmdModelsVerify(ctx, o, args[1:])
	case "check-updates", "updates":
		return cmdModelsCheckUpdates(ctx, o, args[1:])
	case "remote", "hf":
		return cmdModelsRemote(ctx, o, args[1:])
	case "rm", "delete":
		return cmdModelsRM(o, args[1:])
	default:
		emitErrorMsg(o, "faf models", fmt.Sprintf("unknown subcommand %q (try: faf models --help)", args[0]))
		return 2
	}
}

func cmdModelsRemote(ctx context.Context, o globalOpts, args []string) int {
	fs := newSubFlagSet(&o, "models remote")
	collection := fs.String("collection", models.DefaultCollection, "Hugging Face collection slug")
	author := fs.String("author", "", "list *-faf repos by author/org instead of collection")
	if ok, code := parseSubFlags(fs, &o, args, func(w io.Writer) {
		fmt.Fprintln(w, "usage: faf models remote [--collection SLUG | --author USER] [--json]")
	}); !ok {
		return code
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
		emitError(o, "faf models remote", err)
		return 1
	}
	if o.asJSON {
		if repos == nil {
			repos = []string{}
		}
		return writeJSON(o.out, repos)
	}
	for _, r := range repos {
		fmt.Fprintln(o.out, r)
	}
	return 0
}

func cmdModelsRM(o globalOpts, args []string) int {
	fs := newSubFlagSet(&o, "models rm")
	modelsDir := fs.String("models-dir", o.modelsDir, "bundle root directory")
	yes := fs.Bool("yes", false, "skip confirmation prompt")
	fs.BoolVar(yes, "y", false, "skip confirmation prompt")
	if ok, code := parseSubFlags(fs, &o, args, func(w io.Writer) {
		fmt.Fprintln(w, "usage: faf models rm <id|dir> [--models-dir DIR] [-y|--yes] [--json]")
	}); !ok {
		return code
	}
	if fs.NArg() != 1 {
		emitErrorMsg(o, "faf models rm", "usage: faf models rm <id|dir> [--models-dir DIR] [-y|--yes]")
		return 2
	}
	ref := fs.Arg(0)
	dirName := ref
	if entry, ok, err := models.FindCatalog(ref); err == nil && ok {
		dirName = entry.Dir
	}
	if !models.ValidDirName(dirName) {
		emitErrorMsg(o, "faf models rm", fmt.Sprintf("invalid or reserved model directory %q", ref))
		return 2
	}
	root := filepath.Clean(*modelsDir)
	absRoot, rerr := filepath.Abs(root)
	if rerr != nil {
		emitError(o, "faf models rm", rerr)
		return 1
	}
	target := filepath.Clean(filepath.Join(absRoot, dirName))
	if target == absRoot || !strings.HasPrefix(target, absRoot+string(filepath.Separator)) {
		emitErrorMsg(o, "faf models rm", fmt.Sprintf("refusing to delete outside %s", root))
		return 2
	}
	if _, err := os.Lstat(target); err != nil {
		emitError(o, "faf models rm", err)
		return 1
	}
	if err := checkModelDirDeleteSafe(o.profiles, absRoot, target); err != nil {
		emitError(o, "faf models rm", err)
		return 1
	}
	if !*yes {
		emitErrorMsg(o, "faf models rm", fmt.Sprintf("refusing to delete %s without -y/--yes", target))
		return 2
	}
	if err := os.RemoveAll(target); err != nil {
		emitError(o, "faf models rm", err)
		return 1
	}
	if o.asJSON {
		return writeJSON(o.out, map[string]any{"ok": true, "deleted": target})
	}
	fmt.Fprintf(o.out, "deleted %s\n", target)
	return 0
}

func modelScanRoots(o globalOpts) []string {
	var extra []string
	if st, err := profiles.ReadState(o.profiles); err == nil {
		for _, d := range st.ScanDirs {
			d = strings.TrimSpace(d)
			if d != "" && filepath.IsAbs(d) {
				extra = append(extra, d)
			}
		}
	}
	return models.UniqueRoots([]string{o.modelsDir}, extra)
}

func cmdModelsPull(ctx context.Context, o globalOpts, args []string) int {
	fs := newSubFlagSet(&o, "models pull")
	modelsDir := fs.String("models-dir", o.modelsDir, "bundle root directory")
	exactDir := fs.String("dir", "", "exact target directory (overrides --models-dir/<dir>)")
	weights := fs.String("weights", "", "specific .faf weights file")
	replace := fs.Bool("replace", false, "atomically replace existing files after verification")
	noRetry := fs.Bool("no-retry", false, "disable automatic retry on network drops")
	streams := fs.Int("streams", 0, "parallel Range streams (default FAF_DL_STREAMS or 4, range 1-16)")
	if ok, code := parseSubFlags(fs, &o, args, func(w io.Writer) {
		fmt.Fprintln(w, "usage: faf models pull <id|owner/repo|https://huggingface.co/...> [--weights FILE] [--models-dir DIR | --dir DIR] [--replace] [--streams N] [--no-retry] [--json]")
	}); !ok {
		return code
	}
	if fs.NArg() != 1 {
		emitErrorMsg(o, "faf models pull", "usage: faf models pull <id|owner/repo|https://huggingface.co/...> [--weights FILE] [--models-dir DIR | --dir DIR] [--replace] [--streams N] [--no-retry]")
		return 2
	}
	streamsSet := false
	fs.Visit(func(f *flag.Flag) {
		if f.Name == "streams" {
			streamsSet = true
		}
	})
	var (
		effStreams int
		streamWarn string
	)
	if streamsSet && *streams == 0 {
		effStreams = 1
		streamWarn = "streams=0 is invalid; clamping to 1"
	} else {
		effStreams, streamWarn = models.ResolveStreamsChecked(*streams)
	}
	if streamWarn != "" && !o.asJSON {
		fmt.Fprintf(o.errOut, "faf models pull: warning: %s\n", streamWarn)
	}
	ref := fs.Arg(0)
	b, err := models.ResolveBundle(ctx, nil, "", ref, *weights)
	if err != nil {
		emitError(o, "faf models pull", err)
		if errors.Is(err, models.ErrInvalidRef) || strings.HasPrefix(err.Error(), "unknown model") || strings.HasPrefix(err.Error(), "invalid ") {
			return 2
		}
		return 1
	}
	var errMu sync.Mutex
	opts := models.PullOptions{
		RootDir:  *modelsDir,
		ExactDir: *exactDir,
		Weights:  *weights,
		Replace:  *replace,
		Retry:    !*noRetry,
		Streams:  effStreams,
		OnRetry: func(file string, offset int64, cause string, delay time.Duration) {
			if o.asJSON {
				return
			}
			errMu.Lock()
			fmt.Fprintf(o.errOut, "retry %s at byte %d: %s, waiting %s\n", file, offset, cause, delay.Round(time.Millisecond))
			errMu.Unlock()
		},
	}
	dest := models.TargetDir(b, opts)
	if !o.asJSON {
		errMu.Lock()
		fmt.Fprintf(o.errOut, "pulling %s (%s @ %s) -> %s\n", b.ID, b.Repo, models.PartialTag(b.Revision), dest)
		errMu.Unlock()
	}

	var lastPrint time.Time
	var lastPhase, lastFile string
	opts.OnProgress = func(ev models.ProgressEvent) {
		if o.asJSON {
			return
		}
		now := time.Now()
		errMu.Lock()
		defer errMu.Unlock()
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
	if *replace {
		oScan := o
		oScan.modelsDir = *modelsDir
		if err := checkModelDirReplaceSafe(ctx, o.profiles, *modelsDir, modelScanRoots(oScan), o.socket, dest); err != nil {
			emitError(o, "faf models pull", err)
			return 1
		}
	}
	if err := models.Pull(ctx, b, opts); err != nil {
		if !o.asJSON {
			fmt.Fprintln(o.errOut)
		}
		emitError(o, "faf models pull", err)
		return 1
	}
	mfiles := make([]models.ManifestFile, 0, len(b.Files))
	for _, f := range b.Files {
		mfiles = append(mfiles, models.ManifestFile{Name: f.Name, Size: f.Size, SHA256: f.SHA256})
	}
	trackRef := models.DefaultTrackRef(b.TrackRef)
	if err := models.WriteManifestPath(dest, models.Manifest{
		Repo:      b.Repo,
		Revision:  trackRef,
		CommitSHA: b.Revision,
		Files:     mfiles,
	}); err != nil && !o.asJSON {
		fmt.Fprintf(o.errOut, "faf models pull: warning: failed to write %s: %v\n", models.MetaFile, err)
	}
	if o.asJSON {
		return writeJSON(o.out, map[string]any{"ok": true, "id": b.ID, "repo": b.Repo, "revision": b.Revision, "dir": dest, "bytes": b.Size})
	}
	fmt.Fprintln(o.out, dest)
	return 0
}

func cmdModelsUpdate(ctx context.Context, o globalOpts, args []string) int {
	fs := newSubFlagSet(&o, "models update")
	modelsDir := fs.String("models-dir", o.modelsDir, "bundle root directory")
	weights := fs.String("weights", "", "specific .faf weights file")
	noRetry := fs.Bool("no-retry", false, "disable automatic retry on network drops")
	streams := fs.Int("streams", 0, "parallel Range streams (default FAF_DL_STREAMS or 4, range 1-16)")
	if ok, code := parseSubFlags(fs, &o, args, func(w io.Writer) {
		fmt.Fprintln(w, "usage: faf models update <id|dir|owner/repo> [--weights FILE] [--models-dir DIR] [--streams N] [--no-retry] [--json]")
	}); !ok {
		return code
	}
	if fs.NArg() != 1 {
		emitErrorMsg(o, "faf models update", "usage: faf models update <id|dir|owner/repo> [--weights FILE] [--models-dir DIR] [--streams N] [--no-retry]")
		return 2
	}
	ref := fs.Arg(0)
	exactDir := ""
	inferredWeights := *weights
	// Resolve local directory name (with .faf-model.json or catalog entry) across all scan roots,
	// preserving tracked branch/tag ref and installed weights filename.
	if models.ValidDirName(ref) {
		oScan := o
		oScan.modelsDir = *modelsDir
		roots := modelScanRoots(oScan)
		for _, r := range roots {
			candDir := filepath.Join(r, ref)
			if root, oerr := os.OpenRoot(candDir); oerr == nil {
				raw, rerr := root.ReadFile(models.MetaFile)
				_ = root.Close()
				if rerr == nil {
					var mm models.Manifest
					if json.Unmarshal(raw, &mm) == nil && strings.TrimSpace(mm.Repo) != "" {
						exactDir = candDir
						trackRef := models.DefaultTrackRef(mm.Revision)
						if trackRef != "main" {
							ref = "https://huggingface.co/" + mm.Repo + "/tree/" + trackRef
						} else {
							ref = mm.Repo
						}
						if inferredWeights == "" {
							for _, mf := range mm.Files {
								if strings.HasSuffix(mf.Name, ".faf") && mf.Name != "vision.faf" {
									inferredWeights = mf.Name
									break
								}
							}
						}
						break
					}
				}
			}
		}
		if exactDir == "" {
			for _, r := range roots {
				if local, err := models.ScanLocalE(r); err == nil {
					matched := false
					for _, lm := range local {
						if lm.Dir == fs.Arg(0) || lm.CatalogID == fs.Arg(0) {
							if lm.CatalogID != "" {
								ref = lm.CatalogID
							} else if lm.Repo != "" {
								ref = lm.Repo
							}
							if lm.Path != "" {
								exactDir = filepath.Clean(lm.Path)
							}
							if inferredWeights == "" && lm.DefaultW != "" {
								inferredWeights = lm.DefaultW
							}
							matched = true
							break
						}
					}
					if matched {
						break
					}
				}
			}
		}
	}
	pullArgs := []string{"--models-dir", *modelsDir, "--replace"}
	if exactDir != "" {
		pullArgs = append(pullArgs, "--dir", exactDir)
	}
	if inferredWeights != "" {
		pullArgs = append(pullArgs, "--weights", inferredWeights)
	}
	if *noRetry {
		pullArgs = append(pullArgs, "--no-retry")
	}
	if *streams > 0 {
		pullArgs = append(pullArgs, "--streams", fmt.Sprintf("%d", *streams))
	}
	pullArgs = append(pullArgs, ref)
	return cmdModelsPull(ctx, o, pullArgs)
}

func cmdModelsCheckUpdates(ctx context.Context, o globalOpts, args []string) int {
	fs := newSubFlagSet(&o, "models check-updates")
	if ok, code := parseSubFlags(fs, &o, args, func(w io.Writer) {
		fmt.Fprintln(w, "usage: faf models check-updates [--json]")
	}); !ok {
		return code
	}
	if fs.NArg() != 0 {
		emitErrorMsg(o, "faf models check-updates", "usage: faf models check-updates [--json]")
		return 2
	}
	roots := modelScanRoots(o)
	var local []models.LocalModel
	for _, r := range roots {
		lm, _ := models.ScanLocalE(r)
		local = append(local, lm...)
	}
	fallback := models.BuildFallbackTargets(local)
	resp := models.CheckUpdates(ctx, nil, "", roots, fallback)
	if o.asJSON {
		return writeJSON(o.out, resp)
	}
	if len(resp.Models) == 0 {
		fmt.Fprintln(o.out, "No Hugging Face-tracked local model packs found.")
		return 0
	}
	avail := 0
	for _, it := range resp.Models {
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
		fmt.Fprintf(o.out, "%-10s %-34s ref=%-8s %s\n", status, it.Dir, it.TrackRef, extra)
	}
	if avail > 0 {
		fmt.Fprintf(o.out, "%d model update(s) available. Run: faf models update <id|dir>\n", avail)
	}
	return 0
}

func cmdModelsVerify(ctx context.Context, o globalOpts, args []string) int {
	fs := newSubFlagSet(&o, "models verify")
	modelsDir := fs.String("models-dir", o.modelsDir, "bundle root directory")
	exactDir := fs.String("dir", "", "exact directory to verify")
	weights := fs.String("weights", "", "specific .faf weights file")
	if ok, code := parseSubFlags(fs, &o, args, func(w io.Writer) {
		fmt.Fprintln(w, "usage: faf models verify <id|owner/repo|https://huggingface.co/...> [--weights FILE] [--models-dir DIR | --dir DIR] [--json]")
	}); !ok {
		return code
	}
	if fs.NArg() != 1 {
		emitErrorMsg(o, "faf models verify", "usage: faf models verify <id|owner/repo|https://huggingface.co/...> [--weights FILE] [--models-dir DIR | --dir DIR]")
		return 2
	}
	ref := fs.Arg(0)
	b, err := models.ResolveBundle(ctx, nil, "", ref, *weights)
	if err != nil {
		emitError(o, "faf models verify", err)
		if errors.Is(err, models.ErrInvalidRef) || strings.HasPrefix(err.Error(), "unknown model") || strings.HasPrefix(err.Error(), "invalid ") {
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
		emitError(o, "faf models verify", err)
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
	fs := newSubFlagSet(&o, "autostart")
	if ok, code := parseSubFlags(fs, &o, args, func(w io.Writer) {
		fmt.Fprintln(w, "usage: faf autostart [status|on|off|enable|disable|1|0|true|false] [--json]")
	}); !ok {
		return code
	}
	pos := fs.Args()
	if len(pos) > 1 {
		emitErrorMsg(o, "faf autostart", "usage: faf autostart [status|on|off]")
		return 2
	}
	st, err := profiles.ReadState(o.profiles)
	if err != nil {
		emitError(o, "faf autostart", err)
		return 1
	}
	if len(pos) == 0 || pos[0] == "status" {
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
	switch strings.ToLower(pos[0]) {
	case "on", "true", "1", "enable":
		st.AutostartOnBoot = true
	case "off", "false", "0", "disable":
		st.AutostartOnBoot = false
	default:
		emitErrorMsg(o, "faf autostart", "usage: faf autostart [status|on|off]")
		return 2
	}
	if err := profiles.WriteState(o.profiles, st); err != nil {
		emitError(o, "faf autostart", err)
		return 1
	}
	if o.asJSON {
		return writeJSON(o.out, map[string]bool{"autostart_on_boot": st.AutostartOnBoot})
	}
	stateStr := "off"
	if st.AutostartOnBoot {
		stateStr = "on"
	}
	fmt.Fprintf(o.out, "autostart: %s\n", stateStr)
	return 0
}

func cmdDiag(ctx context.Context, o globalOpts, args []string) int {
	fs := newSubFlagSet(&o, "diag")
	outPath := fs.String("out", "", "output file (.md or .tar.gz/.tgz); omit to print Markdown to stdout")
	redactHome := fs.Bool("redact-home", false, "redact /home/<user> and /root paths")
	tail := fs.Int("tail", 500, "number of log lines to inspect (1-3000)")
	if ok, code := parseSubFlags(fs, &o, args, func(w io.Writer) {
		fmt.Fprintln(w, "usage: faf diag [--out report.md|report.tar.gz] [--redact-home] [--tail N] [--json]  (alias: doctor)")
	}); !ok {
		return code
	}
	if fs.NArg() > 0 {
		emitErrorMsg(o, "faf diag", "usage: faf diag [--out report.md|report.tar.gz] [--redact-home] [--tail N]")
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
		emitError(o, "faf diag", err)
		return 1
	}
	if err := os.WriteFile(*outPath, data, 0o644); err != nil {
		emitError(o, "faf diag", err)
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

// splitCommandLine parses a command string like `code --wait` or
// `"/usr/bin/my editor" -w` into argv tokens without invoking a shell.
func splitCommandLine(s string) ([]string, error) {
	var args []string
	var cur strings.Builder
	inToken := false
	quote := rune(0)
	escaped := false

	for _, r := range s {
		if escaped {
			cur.WriteRune(r)
			inToken = true
			escaped = false
			continue
		}
		if r == '\\' && quote != '\'' {
			escaped = true
			inToken = true
			continue
		}
		if quote != 0 {
			if r == quote {
				quote = 0
			} else {
				cur.WriteRune(r)
			}
			continue
		}
		switch r {
		case '\'', '"':
			quote = r
			inToken = true
		case ' ', '\t', '\r', '\n':
			if inToken {
				args = append(args, cur.String())
				cur.Reset()
				inToken = false
			}
		default:
			cur.WriteRune(r)
			inToken = true
		}
	}
	if escaped {
		cur.WriteRune('\\')
	}
	if quote != 0 {
		return nil, fmt.Errorf("unterminated quote in editor command %q", s)
	}
	if inToken {
		args = append(args, cur.String())
	}
	return args, nil
}

func editorCommand(editor, filePath string) (*exec.Cmd, error) {
	parts, err := splitCommandLine(editor)
	if err != nil {
		return nil, err
	}
	if len(parts) == 0 {
		return nil, errors.New("empty editor command")
	}
	bin, err := exec.LookPath(parts[0])
	if err != nil {
		return nil, fmt.Errorf("editor %q not found: %w", parts[0], err)
	}
	args := append(parts[1:], filePath)
	return exec.Command(bin, args...), nil
}

func isTTY(f *os.File) bool {
	if f == nil {
		return false
	}
	return isTerminalFD(int(f.Fd()))
}

// reorderFlagsFor moves recognized flags (with their values if non-bool) before
// positional arguments. -h/--help and unknown flags never consume the next arg.
func reorderFlagsFor(fs *flag.FlagSet, args []string) []string {
	var flags, pos, afterDash []string
	hasDashDash := false
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--" {
			hasDashDash = true
			afterDash = append(afterDash, args[i+1:]...)
			break
		}
		if strings.HasPrefix(a, "-") && a != "-" {
			flags = append(flags, a)
			if strings.Contains(a, "=") {
				continue
			}
			name := strings.TrimLeft(a, "-")
			if name == "h" || name == "help" {
				continue
			}
			if fs != nil {
				if f := fs.Lookup(name); f != nil {
					if bf, ok := f.Value.(interface{ IsBoolFlag() bool }); !ok || !bf.IsBoolFlag() {
						if i+1 < len(args) {
							flags = append(flags, args[i+1])
							i++
						}
					}
				}
			}
		} else {
			pos = append(pos, a)
		}
	}
	out := append(flags, pos...)
	if hasDashDash {
		out = append(out, "--")
		out = append(out, afterDash...)
	}
	return out
}

func nonEmpty(s, fallback string) string {
	if s == "" {
		return fallback
	}
	return s
}

// syncActiveConfForLifecycle validates and copies <active>.conf to .active.conf
// before starting or restarting so saved settings/LoRA edits take effect.
func syncActiveConfForLifecycle(ctx context.Context, sup *supclient.Client, profDir, checker, action string) error {
	active := profiles.Active(profDir)
	if active == "" {
		return nil
	}
	srcPath := filepath.Join(profDir, active)
	srcData, err := os.ReadFile(srcPath)
	if err != nil {
		return nil
	}
	dstData, dstErr := os.ReadFile(filepath.Join(profDir, profiles.ActiveFile))
	if dstErr == nil && string(srcData) == string(dstData) {
		return nil
	}
	st, serr := sup.Status(ctx)
	if serr != nil {
		return serr
	}
	if action == "start" && st.IsRunning() {
		return nil
	}
	if checker != "" {
		if _, cerr := os.Stat(checker); cerr == nil {
			if err := profiles.Check(checker, srcPath); err != nil {
				return err
			}
		}
	}
	return profiles.Activate(profDir, active)
}

func resolveAbsClean(p string) string {
	p = strings.TrimSpace(p)
	if strings.HasPrefix(p, "~/") {
		if home, err := os.UserHomeDir(); err == nil && home != "" {
			p = filepath.Join(home, p[2:])
		}
	}
	if abs, err := filepath.Abs(p); err == nil {
		p = abs
	}
	c := filepath.Clean(p)
	if rp, err := filepath.EvalSymlinks(c); err == nil {
		return filepath.Clean(rp)
	}
	// Walk up to the deepest existing ancestor so symlink parents of non-existent
	// targets are resolved before containment checks.
	var suffix []string
	cur := c
	for {
		parent := filepath.Dir(cur)
		if parent == cur {
			return c
		}
		suffix = append(suffix, filepath.Base(cur))
		cur = parent
		if rp, err := filepath.EvalSymlinks(cur); err == nil {
			res := filepath.Clean(rp)
			for i := len(suffix) - 1; i >= 0; i-- {
				res = filepath.Join(res, suffix[i])
			}
			return filepath.Clean(res)
		}
	}
}

// checkModelDirReplaceSafe allows replacing files inside any allowed scan root
// (including brand-new non-existent directories and stopped active profiles),
// refusing reserved dirs, symlink/path escapes, unreachable supervisor state,
// or files mapped by a running engine.
func checkModelDirReplaceSafe(ctx context.Context, profDir, primaryRoot string, allowedRoots []string, socket, target string) error {
	cleanTarget := filepath.Clean(target)
	if !models.ValidDirName(filepath.Base(cleanTarget)) {
		return fmt.Errorf("refusing to update reserved directory %q", filepath.Base(cleanTarget))
	}
	realTarget := resolveAbsClean(cleanTarget)
	info, err := os.Lstat(cleanTarget)
	exists := true
	if err != nil {
		if !errors.Is(err, os.ErrNotExist) {
			return err
		}
		exists = false
	} else {
		if !info.IsDir() {
			return fmt.Errorf("%s is not a directory", cleanTarget)
		}
		if rt, derr := filepath.EvalSymlinks(cleanTarget); derr == nil {
			realTarget = filepath.Clean(rt)
		}
	}
	sep := string(filepath.Separator)
	matchedRoot := ""
	for _, r := range allowedRoots {
		if strings.TrimSpace(r) == "" {
			continue
		}
		absRoot, aerr := filepath.Abs(r)
		if aerr != nil {
			continue
		}
		realRoot := resolveAbsClean(absRoot)
		if realTarget != realRoot && strings.HasPrefix(realTarget, realRoot+sep) {
			matchedRoot = absRoot
			break
		}
	}
	if matchedRoot == "" {
		return fmt.Errorf("refusing to update outside configured model directories")
	}
	for _, reserved := range []string{"prompt-cache", loras.Subdir} {
		rr := resolveAbsClean(filepath.Join(matchedRoot, reserved))
		if realTarget == rr || strings.HasPrefix(rr, realTarget+sep) || strings.HasPrefix(realTarget, rr+sep) {
			return fmt.Errorf("refusing to update reserved directory %s", reserved)
		}
	}
	if !exists {
		return nil
	}
	// Fail closed on supervisor status errors; only ENOENT / ECONNREFUSED mean no supervisor is running.
	if strings.TrimSpace(socket) == "" {
		return errors.New("cannot verify whether engine is running (empty supervisor socket)")
	}
	st, serr := supclient.New(socket).Status(ctx)
	if serr != nil {
		if _, statErr := os.Lstat(socket); errors.Is(statErr, os.ErrNotExist) {
			return nil
		}
		if errors.Is(serr, os.ErrNotExist) || errors.Is(serr, syscall.ENOENT) || errors.Is(serr, syscall.ECONNREFUSED) {
			return nil
		}
		return fmt.Errorf("cannot verify whether engine is running: %w", serr)
	}
	if !st.IsRunning() {
		return nil
	}
	relBase := primaryRoot
	if strings.TrimSpace(relBase) == "" {
		relBase = matchedRoot
	}
	matchesSubtree := func(raw string) bool {
		raw = strings.TrimSpace(raw)
		if raw == "" || raw == "off" {
			return false
		}
		if !strings.HasPrefix(raw, "/") && !strings.HasPrefix(raw, "~/") {
			raw = filepath.Join(relBase, raw)
		}
		if strings.HasPrefix(raw, "~/") {
			if home, herr := os.UserHomeDir(); herr == nil && home != "" {
				raw = filepath.Join(home, raw[2:])
			}
		}
		if a, aerr := filepath.Abs(raw); aerr == nil {
			raw = a
		}
		absCand := filepath.Clean(raw)
		realCand := resolveAbsClean(absCand)
		for _, c := range []string{absCand, realCand} {
			for _, d := range []string{cleanTarget, realTarget} {
				if c == d || strings.HasPrefix(c, d+sep) {
					return true
				}
			}
		}
		return false
	}
	checkConf := func(label string, data []byte) error {
		kv := profiles.ParseConf(string(data), map[string]string{"lm-head-lora": "lora"})
		for _, key := range []string{"weights", "vision", "ngram", "tokenizer", "lora"} {
			v := strings.TrimSpace(kv[key])
			if v == "" || v == "off" || (key == "vision" && v == "on") {
				continue
			}
			if matchesSubtree(v) {
				return fmt.Errorf("%s is currently running with %s in %s; stop the engine first", label, key, filepath.Base(cleanTarget))
			}
		}
		return nil
	}
	activeName := profiles.Active(profDir)
	if adata, aerr := os.ReadFile(filepath.Join(profDir, profiles.ActiveFile)); aerr == nil {
		label := activeName
		if label == "" {
			label = profiles.ActiveFile
		}
		if err := checkConf(label, adata); err != nil {
			return err
		}
	}
	for _, p := range profiles.List(profDir) {
		if p.Active || p.Name == activeName {
			if data, rerr := os.ReadFile(p.Path); rerr == nil {
				if err := checkConf(p.Name, data); err != nil {
					return err
				}
			}
		}
	}
	return nil
}

// checkModelDirDeleteSafe enforces reserved-dir, symlink, .active.conf, and
// weights/vision/ngram/tokenizer/lora guards before deleting a model directory.
func checkModelDirDeleteSafe(profDir, modelsDir, target string) error {
	cleanTarget := filepath.Clean(target)
	if !models.ValidDirName(filepath.Base(cleanTarget)) {
		return fmt.Errorf("refusing to delete reserved directory %q", filepath.Base(cleanTarget))
	}
	info, err := os.Lstat(cleanTarget)
	if err != nil {
		return err
	}
	if !info.IsDir() {
		return fmt.Errorf("%s is not a directory", cleanTarget)
	}
	absRoot, rerr := filepath.Abs(modelsDir)
	if rerr != nil {
		return rerr
	}
	realRoot := resolveAbsClean(absRoot)
	realTarget, derr := filepath.EvalSymlinks(cleanTarget)
	if derr != nil {
		return derr
	}
	realTarget = filepath.Clean(realTarget)
	sep := string(filepath.Separator)
	if realTarget == realRoot || !strings.HasPrefix(realTarget, realRoot+sep) {
		return fmt.Errorf("refusing to delete outside %s", absRoot)
	}
	for _, reserved := range []string{"prompt-cache", loras.Subdir} {
		rr := resolveAbsClean(filepath.Join(absRoot, reserved))
		if realTarget == rr || strings.HasPrefix(rr, realTarget+sep) || strings.HasPrefix(realTarget, rr+sep) {
			return fmt.Errorf("refusing to delete reserved directory %s", reserved)
		}
	}
	matchesSubtree := func(raw string) bool {
		raw = strings.TrimSpace(raw)
		if raw == "" || raw == "off" {
			return false
		}
		if !strings.HasPrefix(raw, "/") && !strings.HasPrefix(raw, "~/") {
			raw = filepath.Join(absRoot, raw)
		}
		absCand := raw
		if strings.HasPrefix(absCand, "~/") {
			if home, herr := os.UserHomeDir(); herr == nil && home != "" {
				absCand = filepath.Join(home, absCand[2:])
			}
		}
		if a, aerr := filepath.Abs(absCand); aerr == nil {
			absCand = a
		}
		absCand = filepath.Clean(absCand)
		realCand := resolveAbsClean(absCand)
		for _, c := range []string{absCand, realCand} {
			for _, d := range []string{cleanTarget, realTarget} {
				if c == d || strings.HasPrefix(c, d+sep) {
					return true
				}
			}
		}
		return false
	}
	checkConf := func(label string, data []byte, isActive bool) error {
		kv := profiles.ParseConf(string(data), map[string]string{"lm-head-lora": "lora"})
		if l := strings.TrimSpace(kv["lora"]); l != "" && l != "off" && matchesSubtree(l) {
			return fmt.Errorf("%s references a LoRA in %s", label, filepath.Base(cleanTarget))
		}
		if !isActive {
			return nil
		}
		for _, key := range []string{"weights", "vision", "ngram", "tokenizer"} {
			v := strings.TrimSpace(kv[key])
			if v == "" || v == "off" || (key == "vision" && v == "on") {
				continue
			}
			if matchesSubtree(v) {
				return fmt.Errorf("%s is using %s in %s", label, key, filepath.Base(cleanTarget))
			}
		}
		return nil
	}
	activeName := profiles.Active(profDir)
	for _, p := range profiles.List(profDir) {
		if data, rerr := os.ReadFile(p.Path); rerr == nil {
			if err := checkConf(p.Name, data, p.Active || p.Name == activeName); err != nil {
				return err
			}
		}
	}
	if adata, aerr := os.ReadFile(filepath.Join(profDir, profiles.ActiveFile)); aerr == nil {
		label := activeName
		if label == "" {
			label = profiles.ActiveFile
		}
		if err := checkConf(label, adata, true); err != nil {
			return err
		}
	}
	return nil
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
