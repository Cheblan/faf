package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"faf/webui/internal/models"
	"faf/webui/internal/profiles"
)

func TestModelsListAndJSON(t *testing.T) {
	var out, errBuf bytes.Buffer
	code := run(context.Background(), []string{"--models-dir", t.TempDir(), "--json", "models", "list"}, &out, &errBuf)
	if code != 0 {
		t.Fatalf("code=%d stderr=%s", code, errBuf.String())
	}
	var cat []map[string]any
	if err := json.Unmarshal(out.Bytes(), &cat); err != nil {
		t.Fatal(err)
	}
	if len(cat) == 0 {
		t.Fatal("empty catalog")
	}
}

func TestProfilesAndAutostart(t *testing.T) {
	dir := t.TempDir()
	conf := filepath.Join(dir, "demo.conf")
	if err := os.WriteFile(conf, []byte("model-id = demo\nport = 5399\nslots = 2\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	var out, errBuf bytes.Buffer
	if code := run(context.Background(), []string{"--profiles", dir, "--checker", "/nonexistent", "profiles", "use", "demo.conf", "--no-restart"}, &out, &errBuf); code != 0 {
		t.Fatalf("profiles use failed: code=%d stderr=%s", code, errBuf.String())
	}
	out.Reset()
	if code := run(context.Background(), []string{"--profiles", dir, "profiles", "list"}, &out, &errBuf); code != 0 {
		t.Fatalf("profiles list failed: code=%d stderr=%s", code, errBuf.String())
	}
	if !strings.Contains(out.String(), "* demo.conf") {
		t.Fatalf("expected active marker, got:\n%s", out.String())
	}
	out.Reset()
	if code := run(context.Background(), []string{"--profiles", dir, "autostart", "on"}, &out, &errBuf); code != 0 {
		t.Fatalf("autostart on failed: code=%d stderr=%s", code, errBuf.String())
	}
	out.Reset()
	if code := run(context.Background(), []string{"--profiles", dir, "autostart"}, &out, &errBuf); code != 0 {
		t.Fatalf("autostart get failed: code=%d stderr=%s", code, errBuf.String())
	}
	if strings.TrimSpace(out.String()) != "on" {
		t.Fatalf("got %q, want on", out.String())
	}
}

func TestLifecycleAgainstMockSupervisor(t *testing.T) {
	sock := filepath.Join(t.TempDir(), "control.sock")
	ln, err := net.Listen("unix", sock)
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	mux := http.NewServeMux()
	mux.HandleFunc("GET /v1/status", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"status":"running","running":true,"deploy_mode":"container","engine_user":"root"}`))
	})
	mux.HandleFunc("POST /v1/restart", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusNoContent)
	})
	mux.HandleFunc("GET /v1/logs", func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte("line1\nline2\n"))
	})
	srv := &http.Server{Handler: mux}
	go srv.Serve(ln)
	defer srv.Close()

	var out, errBuf bytes.Buffer
	if code := run(context.Background(), []string{"--socket", sock, "--engine-url", "http://127.0.0.1:1", "--json", "status"}, &out, &errBuf); code != 0 {
		t.Fatalf("status failed: code=%d stderr=%s", code, errBuf.String())
	}
	if !strings.Contains(out.String(), `"running"`) {
		t.Fatalf("unexpected status json: %s", out.String())
	}
	out.Reset()
	if code := run(context.Background(), []string{"--socket", sock, "restart"}, &out, &errBuf); code != 0 {
		t.Fatalf("restart failed: code=%d stderr=%s", code, errBuf.String())
	}
	out.Reset()
	if code := run(context.Background(), []string{"--socket", sock, "logs", "--tail", "10"}, &out, &errBuf); code != 0 {
		t.Fatalf("logs failed: code=%d stderr=%s", code, errBuf.String())
	}
	if !strings.Contains(out.String(), "line2") {
		t.Fatalf("unexpected logs: %s", out.String())
	}
}

func TestDiagCommand(t *testing.T) {
	profDir := t.TempDir()
	conf := "model-id = diag-demo\napi-key = cli-secret-xyz\nweights = /home/carol/models/weights.faf\nport = 59997\n"
	if err := os.WriteFile(filepath.Join(profDir, "demo.conf"), []byte(conf), 0o660); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(profDir, ".active.conf"), []byte(conf), 0o660); err != nil {
		t.Fatal(err)
	}
	var out, errBuf bytes.Buffer
	code := run(context.Background(), []string{"--profiles", profDir, "--engine-url", "http://127.0.0.1:1", "diag", "--redact-home"}, &out, &errBuf)
	if code != 0 {
		t.Fatalf("diag failed: code=%d stderr=%s", code, errBuf.String())
	}
	md := out.String()
	if strings.Contains(md, "cli-secret-xyz") || strings.Contains(md, "/home/carol") {
		t.Fatalf("secret/home leaked:\n%s", md)
	}
	if !strings.Contains(md, "# faf diagnostic report") || !strings.Contains(md, "api-key = [REDACTED]") {
		t.Fatalf("unexpected markdown:\n%s", md)
	}
	tgzPath := filepath.Join(t.TempDir(), "report.tar.gz")
	out.Reset()
	errBuf.Reset()
	code = run(context.Background(), []string{"--profiles", profDir, "--engine-url", "http://127.0.0.1:1", "diag", "--redact-home", "--out", tgzPath}, &out, &errBuf)
	if code != 0 {
		t.Fatalf("diag --out tar.gz failed: code=%d stderr=%s", code, errBuf.String())
	}
	if fi, err := os.Stat(tgzPath); err != nil || fi.Size() == 0 {
		t.Fatalf("tar.gz missing or empty: err=%v", err)
	}
}

func TestKeyParserStreamAndPaste(t *testing.T) {
	var p keyParser

	// Coalesced SSH burst: "jj\r" must emit all three keys.
	got := p.feed([]byte("jj\r"), false)
	want := []string{"j", "j", "enter"}
	if !slices.Equal(got, want) {
		t.Fatalf("burst: got %v, want %v", got, want)
	}

	// Bracketed paste split across two reads (including UTF-8 and closing marker split).
	url := "https://huggingface.co/owner/модель-faf/resolve/main/w.faf"
	full := "\x1b[200~" + url + "\x1b[201~x"
	mid := len(full) - 3 // split inside "\x1b[201~"
	got1 := p.feed([]byte(full[:mid]), false)
	if len(got1) != 0 {
		t.Fatalf("unexpected early keys before paste end: %v", got1)
	}
	got2 := p.feed([]byte(full[mid:]), false)
	want2 := []string{"paste:" + url, "x"}
	if !slices.Equal(got2, want2) {
		t.Fatalf("paste: got %v, want %v", got2, want2)
	}

	// Split escape sequence for arrow up.
	if keys := p.feed([]byte("\x1b["), false); len(keys) != 0 {
		t.Fatalf("expected wait on incomplete CSI, got %v", keys)
	}
	if keys := p.feed([]byte("A"), false); !slices.Equal(keys, []string{"up"}) {
		t.Fatalf("split CSI: got %v, want [up]", keys)
	}

	// Lone ESC flushed on timeout.
	if keys := p.feed([]byte("\x1b"), false); len(keys) != 0 {
		t.Fatalf("expected wait on lone ESC, got %v", keys)
	}
	if keys := p.feed(nil, true); !slices.Equal(keys, []string{"esc"}) {
		t.Fatalf("flush ESC: got %v, want [esc]", keys)
	}

	// Split multi-byte UTF-8 rune outside paste.
	ru := []byte("ж")
	if keys := p.feed(ru[:1], false); len(keys) != 0 {
		t.Fatalf("expected wait on split utf8, got %v", keys)
	}
	if keys := p.feed(ru[1:], false); !slices.Equal(keys, []string{"ж"}) {
		t.Fatalf("split utf8: got %v, want [ж]", keys)
	}

	// Unknown CSI sequence should be consumed without leaking stray bytes.
	if keys := p.feed([]byte("\x1b[1;5Cj"), false); !slices.Equal(keys, []string{"j"}) {
		t.Fatalf("unknown CSI: got %v, want [j]", keys)
	}

	// Ctrl-C maps to "ctrl-c" instead of "q".
	if keys := p.feed([]byte{0x03}, false); !slices.Equal(keys, []string{"ctrl-c"}) {
		t.Fatalf("ctrl-c: got %v, want [ctrl-c]", keys)
	}

	// Alt+key consumes the second byte so Alt+q/Alt+x don't leak as hotkeys.
	if keys := p.feed([]byte("\x1bq\x1bxj"), false); !slices.Equal(keys, []string{"j"}) {
		t.Fatalf("alt+key: got %v, want [j]", keys)
	}

	// Oversized paste (> 64 KiB) caps output, stays in paste mode until closing
	// marker arrives without leaking trailing bytes as hotkeys, then exits cleanly.
	bigPaste := append([]byte("\x1b[200~"), bytes.Repeat([]byte("a"), maxPasteBytes+1024)...)
	bigPaste = append(bigPaste, []byte("qxsr")...)
	if gotBig := p.feed(bigPaste, false); len(gotBig) != 0 {
		t.Fatalf("oversized paste before end marker: got %d events %v, want 0", len(gotBig), gotBig)
	}
	if !p.inPaste {
		t.Fatal("expected paste mode to remain active until end sequence")
	}
	if gotMid := p.feed([]byte("extra\x1b[2"), false); len(gotMid) != 0 {
		t.Fatalf("oversized paste with split end marker: got %v, want none", gotMid)
	}
	if !p.inPaste {
		t.Fatal("expected paste mode to remain active on split end sequence")
	}
	gotEnd := p.feed([]byte("01~k"), false)
	if len(gotEnd) != 2 || len(gotEnd[0]) != len("paste:")+maxPasteBytes || gotEnd[1] != "k" {
		gotLen0 := -1
		if len(gotEnd) > 0 {
			gotLen0 = len(gotEnd[0])
		}
		t.Fatalf("oversized paste end: got %d events (len0=%d), want capped paste + [k]", len(gotEnd), gotLen0)
	}
	if p.inPaste {
		t.Fatal("expected paste mode to exit after closing sequence")
	}
	// Unterminated oversized paste flushed on timeout caps output and exits paste mode.
	p.feed(append([]byte("\x1b[200~"), bytes.Repeat([]byte("b"), maxPasteBytes+10)...), false)
	if !p.inPaste {
		t.Fatal("expected paste mode active on unterminated oversized paste")
	}
	gotFlush := p.feed(nil, true)
	if len(gotFlush) != 1 || len(gotFlush[0]) != len("paste:")+maxPasteBytes || p.inPaste {
		t.Fatalf("flush unterminated oversized paste: got %d events inPaste=%v", len(gotFlush), p.inPaste)
	}
}

func TestIsTTYUsesTCGETS(t *testing.T) {
	devNull, err := os.Open(os.DevNull)
	if err != nil {
		t.Fatal(err)
	}
	defer devNull.Close()
	if isTTY(devNull) {
		t.Fatal("expected /dev/null NOT to be reported as TTY (TCGETS should fail)")
	}
	tmp, err := os.CreateTemp(t.TempDir(), "out")
	if err != nil {
		t.Fatal(err)
	}
	defer tmp.Close()
	if isTTY(tmp) {
		t.Fatal("expected regular file NOT to be reported as TTY")
	}
	var out, errBuf bytes.Buffer
	if code := runTUI(context.Background(), globalOpts{out: &out, errOut: &errBuf}); code != 1 {
		t.Fatalf("expected runTUI non-TTY exit 1, got %d", code)
	}
	if out.Len() != 0 {
		t.Fatalf("runTUI wrote to stdout on non-TTY: %q", out.String())
	}
}

func TestHelpExitZeroEverywhere(t *testing.T) {
	cases := [][]string{
		{"-h"},
		{"--help"},
		{"help"},
		{"status", "--help"},
		{"start", "-h"},
		{"stop", "--help"},
		{"restart", "-h"},
		{"logs", "--help"},
		{"profiles", "--help"},
		{"profiles", "-h"},
		{"profiles", "list", "--help"},
		{"profiles", "templates", "--help"},
		{"profiles", "show", "--help"},
		{"profiles", "new", "--help"},
		{"profiles", "edit", "--help"},
		{"profiles", "rm", "--help"},
		{"profiles", "use", "-h", "demo.conf"},
		{"profiles", "check", "--help"},
		{"models", "--help"},
		{"models", "-h"},
		{"models", "list", "--help"},
		{"models", "remote", "--help"},
		{"models", "pull", "--help"},
		{"models", "verify", "--help"},
		{"models", "rm", "--help"},
		{"autostart", "--help"},
		{"diag", "--help"},
		{"doctor", "--help"},
		{"tui", "--help"},
		{"version", "--help"},
	}
	for _, args := range cases {
		var out, errBuf bytes.Buffer
		code := run(context.Background(), args, &out, &errBuf)
		if code != 0 {
			t.Errorf("faf %v: got exit %d, want 0 (stderr=%q)", args, code, errBuf.String())
		}
		if strings.TrimSpace(out.String()) == "" {
			t.Errorf("faf %v: expected help text on stdout", args)
		}
	}
}

func TestReorderFlagsDoesNotConsumePositional(t *testing.T) {
	fs := flag.NewFlagSet("test", flag.ContinueOnError)
	fs.Bool("no-restart", false, "")
	fs.String("template", "", "")
	got := reorderFlagsFor(fs, []string{"-h", "demo.conf", "--unknown", "other.conf", "--template", "t.conf", "--no-restart"})
	want := []string{"-h", "--unknown", "--template", "t.conf", "--no-restart", "demo.conf", "other.conf"}
	if !slices.Equal(got, want) {
		t.Fatalf("reorderFlagsFor: got %v, want %v", got, want)
	}
}

func TestProfilesNormalizationCheckAndJSON(t *testing.T) {
	dir := t.TempDir()
	conf := filepath.Join(dir, "alpha.conf")
	if err := os.WriteFile(conf, []byte("model-id = alpha\nport = 5399\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	// profiles show without .conf and with trailing --json
	var out, errBuf bytes.Buffer
	code := run(context.Background(), []string{"--profiles", dir, "profiles", "show", "alpha", "--json"}, &out, &errBuf)
	if code != 0 {
		t.Fatalf("profiles show alpha --json failed: code=%d stderr=%s", code, errBuf.String())
	}
	var shown map[string]any
	if err := json.Unmarshal(out.Bytes(), &shown); err != nil {
		t.Fatalf("invalid json from profiles show: %v (%s)", err, out.String())
	}
	if shown["profile"] != "alpha.conf" {
		t.Fatalf("got profile=%v, want alpha.conf", shown["profile"])
	}

	// profiles --json list (flag between command and subcommand)
	out.Reset()
	errBuf.Reset()
	if code := run(context.Background(), []string{"--profiles", dir, "profiles", "--json", "list"}, &out, &errBuf); code != 0 {
		t.Fatalf("profiles --json list failed: code=%d stderr=%s", code, errBuf.String())
	}
	var listed []map[string]any
	if err := json.Unmarshal(out.Bytes(), &listed); err != nil {
		t.Fatalf("invalid json from profiles list: %v (%s)", err, out.String())
	}

	// profiles check on missing file returns file error, NOT INVALID
	out.Reset()
	errBuf.Reset()
	code = run(context.Background(), []string{"--profiles", dir, "--checker", "/nonexistent/cfgcheck", "profiles", "check", "nope.conf"}, &out, &errBuf)
	if code != 1 {
		t.Fatalf("expected exit 1 for missing profile, got %d", code)
	}
	if strings.Contains(errBuf.String(), "INVALID") {
		t.Fatalf("missing profile should not print INVALID: %q", errBuf.String())
	}

	// profiles check with missing cfgcheck reports ERROR: checker unavailable
	out.Reset()
	errBuf.Reset()
	code = run(context.Background(), []string{"--profiles", dir, "--checker", "/nonexistent/cfgcheck", "profiles", "check", "alpha"}, &out, &errBuf)
	if code != 1 || !strings.Contains(errBuf.String(), "ERROR: checker unavailable") {
		t.Fatalf("expected ERROR: checker unavailable, got code=%d stderr=%q", code, errBuf.String())
	}

	// JSON error on stderr for profiles check when checker missing
	out.Reset()
	errBuf.Reset()
	code = run(context.Background(), []string{"--profiles", dir, "--checker", "/nonexistent/cfgcheck", "profiles", "check", "alpha", "--json"}, &out, &errBuf)
	if code != 1 || out.Len() != 0 {
		t.Fatalf("expected JSON error on stderr only, got code=%d stdout=%q stderr=%q", code, out.String(), errBuf.String())
	}
	var errObj map[string]any
	if err := json.Unmarshal(errBuf.Bytes(), &errObj); err != nil {
		t.Fatalf("stderr error not valid JSON: %v (%s)", err, errBuf.String())
	}

	// profiles use without .conf + mutually exclusive flags
	out.Reset()
	errBuf.Reset()
	code = run(context.Background(), []string{"--profiles", dir, "--checker", "/nonexistent", "profiles", "use", "alpha", "--no-restart", "--restart", "--json"}, &out, &errBuf)
	if code != 2 {
		t.Fatalf("expected exit 2 for mutually exclusive flags, got %d", code)
	}
	if err := json.Unmarshal(errBuf.Bytes(), &errObj); err != nil {
		t.Fatalf("expected JSON error on stderr: %v (%s)", err, errBuf.String())
	}
	out.Reset()
	errBuf.Reset()
	if code := run(context.Background(), []string{"--profiles", dir, "--checker", "/nonexistent", "profiles", "use", "alpha", "--no-restart"}, &out, &errBuf); code != 0 {
		t.Fatalf("profiles use alpha failed: code=%d stderr=%s", code, errBuf.String())
	}

	// profiles rm without .conf (switch away first by creating beta)
	if err := os.WriteFile(filepath.Join(dir, "beta.conf"), []byte("model-id = beta\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	out.Reset()
	errBuf.Reset()
	if code := run(context.Background(), []string{"--profiles", dir, "profiles", "rm", "beta"}, &out, &errBuf); code != 0 {
		t.Fatalf("profiles rm beta failed: code=%d stderr=%s", code, errBuf.String())
	}

	// profiles new --weights nonexistent path fails cleanly
	out.Reset()
	errBuf.Reset()
	if code := run(context.Background(), []string{"--profiles", dir, "profiles", "new", "bad", "--weights", filepath.Join(dir, "missing.faf")}, &out, &errBuf); code != 1 {
		t.Fatalf("expected exit 1 for missing --weights, got %d (stderr=%s)", code, errBuf.String())
	}

	// autostart enable normalizes output to "on"
	out.Reset()
	errBuf.Reset()
	if code := run(context.Background(), []string{"--profiles", dir, "autostart", "enable"}, &out, &errBuf); code != 0 {
		t.Fatalf("autostart enable failed: code=%d stderr=%s", code, errBuf.String())
	}
	if strings.TrimSpace(out.String()) != "autostart: on" {
		t.Fatalf("got %q, want %q", out.String(), "autostart: on")
	}
}

func TestScanLocalEAndModelsListErrors(t *testing.T) {
	missing := filepath.Join(t.TempDir(), "does-not-exist")
	_, err := models.ScanLocalE(missing)
	if !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected ErrNotExist, got %v", err)
	}
	var out, errBuf bytes.Buffer
	code := run(context.Background(), []string{"--models-dir", missing, "models", "list"}, &out, &errBuf)
	if code != 0 {
		t.Fatalf("expected exit 0 with warning on ENOENT, got %d", code)
	}
	if !strings.Contains(errBuf.String(), "warning:") {
		t.Fatalf("expected warning on stderr for missing models dir, got %q", errBuf.String())
	}

	if os.Geteuid() != 0 {
		noAccess := filepath.Join(t.TempDir(), "chmod000")
		if err := os.Mkdir(noAccess, 0o000); err != nil {
			t.Fatal(err)
		}
		defer os.Chmod(noAccess, 0o700)
		_, err := models.ScanLocalE(noAccess)
		if !errors.Is(err, os.ErrPermission) {
			t.Fatalf("expected ErrPermission, got %v", err)
		}
		out.Reset()
		errBuf.Reset()
		code = run(context.Background(), []string{"--models-dir", noAccess, "models", "list", "--json"}, &out, &errBuf)
		if code != 1 || out.Len() != 0 {
			t.Fatalf("expected exit 1 with JSON error on stderr, got code=%d stdout=%q stderr=%q", code, out.String(), errBuf.String())
		}
		var errObj map[string]any
		if err := json.Unmarshal(errBuf.Bytes(), &errObj); err != nil {
			t.Fatalf("stderr not JSON: %v (%s)", err, errBuf.String())
		}
	}
}

func TestModelsPullInvalidRefExit2AndStreamsWarn(t *testing.T) {
	for _, bad := range []string{
		"http://huggingface.co/owner/repo",
		"https://evil.example/owner/repo",
		"https://huggingface.co/onlyone",
		"https://huggingface.co/owner/repo/resolve/main/vision.faf",
		"not-a-valid-ref",
	} {
		var out, errBuf bytes.Buffer
		code := run(context.Background(), []string{"models", "pull", bad, "--json"}, &out, &errBuf)
		if code != 2 {
			t.Errorf("models pull %q: got exit %d, want 2 (stderr=%s)", bad, code, errBuf.String())
		}
		var errObj map[string]any
		if err := json.Unmarshal(errBuf.Bytes(), &errObj); err != nil {
			t.Errorf("models pull %q: expected JSON error on stderr: %v (%s)", bad, err, errBuf.String())
		}
	}
	if n, warn := models.ResolveStreamsChecked(99); n != models.MaxParallelStreams || warn == "" {
		t.Fatalf("expected clamp+warning for 99, got %d %q", n, warn)
	}
	if n, warn := models.ResolveStreamsChecked(-3); n != 1 || warn == "" {
		t.Fatalf("expected clamp+warning for -3, got %d %q", n, warn)
	}
	if n, warn := models.ResolveStreamsChecked(4); n != 4 || warn != "" {
		t.Fatalf("expected 4 without warning, got %d %q", n, warn)
	}
}

func TestEditorCommandWithFlags(t *testing.T) {
	parts, err := splitCommandLine(`"my editor" --wait -w`)
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"my editor", "--wait", "-w"}
	if !slices.Equal(parts, want) {
		t.Fatalf("got %v, want %v", parts, want)
	}
	cmd, err := editorCommand("sh -c", "/tmp/demo.conf")
	if err != nil {
		t.Fatal(err)
	}
	if cmd.Args[1] != "-c" || cmd.Args[2] != "/tmp/demo.conf" {
		t.Fatalf("unexpected cmd.Args: %v", cmd.Args)
	}
}

func TestTUISafetyKeybindingsAndPaste(t *testing.T) {
	modelsDir := t.TempDir()
	customDir := filepath.Join(modelsDir, "custom-hf-faf")
	if err := os.MkdirAll(customDir, 0o755); err != nil {
		t.Fatal(err)
	}
	tu := &tui{
		profDir:     t.TempDir(),
		modelsDir:   modelsDir,
		tab:         tabStatus,
		dlTargetDir: filepath.Clean(customDir),
		localModels: []models.LocalModel{{Dir: "custom-hf-faf", Path: customDir}},
		profList:    []profiles.Summary{{Name: "locked.conf", Unreadable: true}},
		rows:        24,
		cols:        80,
	}

	// Lowercase 'x' on Status must NOT trigger stop or confirmation.
	tu.handleKey(context.Background(), "x")
	if tu.confirmStop {
		t.Fatal("lowercase x on Status must not trigger stop")
	}
	// Capital 'X' on Status asks confirmation.
	tu.handleKey(context.Background(), "X")
	if !tu.confirmStop {
		t.Fatal("capital X on Status should prompt confirmation")
	}
	tu.handleKey(context.Background(), "n")
	if tu.confirmStop {
		t.Fatal("non-y should cancel confirmStop")
	}

	// 'a' on Logs must be ignored.
	tu.tab = tabLogs
	tu.busy = false
	tu.handleKey(context.Background(), "a")
	if tu.busy {
		t.Fatal("a should be ignored on Logs tab")
	}

	// 'x' on Models must refuse deleting active custom HF download matched by dlTargetDir.
	tu.tab = tabModels
	tu.handleKey(context.Background(), "x")
	if tu.confirmModel != "" || !strings.Contains(tu.notice, "cancel the active download") {
		t.Fatalf("expected active download guard, confirm=%q notice=%q", tu.confirmModel, tu.notice)
	}

	// 'e' / 'enter' / 'v' on unreadable profile must show chmod hint including .active.conf.
	tu.tab = tabProfiles
	for _, k := range []string{"e", "enter", "v"} {
		tu.notice = ""
		tu.handleKey(context.Background(), k)
		if !strings.Contains(tu.notice, ".active.conf") {
			t.Fatalf("key %q on unreadable profile: expected .active.conf chmod hint, got %q", k, tu.notice)
		}
	}

	// Paste into pathInput preserves full text and ignores newlines.
	tu.pathInput = true
	tu.pathBuf = ""
	tu.handleKey(context.Background(), "paste:https://huggingface.co/a/b\r\n")
	if tu.pathBuf != "https://huggingface.co/a/b" {
		t.Fatalf("unexpected pathBuf after paste: %q", tu.pathBuf)
	}

	// Paste outside pathInput must NOT trigger quit or hotkeys.
	tu.pathInput = false
	if quit := tu.handleKey(context.Background(), "paste:qxsr"); quit {
		t.Fatal("paste outside pathInput must not quit")
	}

	// ctrl-c cancels pathInput and pickOpen without quitting, and quits on main tabs.
	tu.pathInput = true
	tu.pathBuf = "abc"
	if quit := tu.handleKey(context.Background(), "ctrl-c"); quit || tu.pathInput || tu.pathBuf != "" {
		t.Fatalf("ctrl-c in pathInput: quit=%v pathInput=%v pathBuf=%q", quit, tu.pathInput, tu.pathBuf)
	}
	tu.pickOpen = true
	if quit := tu.handleKey(context.Background(), "ctrl-c"); quit || tu.pickOpen {
		t.Fatalf("ctrl-c in pickOpen: quit=%v pickOpen=%v", quit, tu.pickOpen)
	}
	if quit := tu.handleKey(context.Background(), "ctrl-c"); !quit {
		t.Fatal("ctrl-c on main tab should quit")
	}

	// Viewport scrolling and left-truncation of long pathBuf.
	tu.tab = tabProfiles
	tu.profList = make([]profiles.Summary, 20)
	for i := range tu.profList {
		tu.profList[i] = profiles.Summary{Name: "p" + strings.Repeat("x", i%3)}
	}
	tu.profSel = 15
	lines := tu.renderBody(60, 6)
	if len(lines) > 6 {
		t.Fatalf("tabProfiles exceeded viewport: %d > 6", len(lines))
	}
	if tu.profOffset == 0 {
		t.Fatal("expected profOffset to scroll down for sel=15")
	}
	tu.pathInput = true
	tu.pathInputHF = true
	tu.pathBuf = "https://huggingface.co/" + strings.Repeat("a", 80) + "/end.faf"
	pLines := tu.renderBody(40, 10)
	if !strings.Contains(pLines[3], "…") || !strings.Contains(pLines[3], "/end.faf") {
		t.Fatalf("expected left-truncated pathBuf keeping tail visible, got %q", pLines[3])
	}
}

func TestJSONContractsAndExplicitStreamsZero(t *testing.T) {
	// faf --json with no command emits JSON error on stderr.
	var out, errBuf bytes.Buffer
	code := run(context.Background(), []string{"--json"}, &out, &errBuf)
	if code != 2 || out.Len() != 0 {
		t.Fatalf("faf --json: code=%d stdout=%q stderr=%q", code, out.String(), errBuf.String())
	}
	var errObj map[string]any
	if err := json.Unmarshal(errBuf.Bytes(), &errObj); err != nil {
		t.Fatalf("faf --json stderr not JSON: %v (%s)", err, errBuf.String())
	}

	// profiles edit --json exits 2 with JSON error instead of opening editor.
	profDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(profDir, "demo.conf"), []byte("model-id = d\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	out.Reset()
	errBuf.Reset()
	code = run(context.Background(), []string{"--profiles", profDir, "profiles", "edit", "demo", "--json"}, &out, &errBuf)
	if code != 2 || out.Len() != 0 {
		t.Fatalf("profiles edit --json: code=%d stdout=%q stderr=%q", code, out.String(), errBuf.String())
	}
	if err := json.Unmarshal(errBuf.Bytes(), &errObj); err != nil {
		t.Fatalf("profiles edit --json stderr not JSON: %v (%s)", err, errBuf.String())
	}

	// models list --json on missing models-dir suppresses stderr warning.
	missing := filepath.Join(t.TempDir(), "missing")
	out.Reset()
	errBuf.Reset()
	code = run(context.Background(), []string{"--models-dir", missing, "models", "list", "--json"}, &out, &errBuf)
	if code != 0 || errBuf.Len() != 0 {
		t.Fatalf("models list --json missing dir: code=%d stderr=%q", code, errBuf.String())
	}

	// Explicit --streams 0 warns in human mode and stays silent in --json mode.
	out.Reset()
	errBuf.Reset()
	code = run(context.Background(), []string{"models", "pull", "--streams", "0", "not-a-valid-ref"}, &out, &errBuf)
	if code != 2 || !strings.Contains(errBuf.String(), "warning:") {
		t.Fatalf("models pull --streams 0: code=%d stderr=%q", code, errBuf.String())
	}
	out.Reset()
	errBuf.Reset()
	code = run(context.Background(), []string{"models", "pull", "--streams", "0", "--json", "not-a-valid-ref"}, &out, &errBuf)
	if code != 2 {
		t.Fatalf("models pull --streams 0 --json: code=%d stderr=%q", code, errBuf.String())
	}
	if err := json.Unmarshal(errBuf.Bytes(), &errObj); err != nil {
		t.Fatalf("models pull --streams 0 --json stderr not pure JSON: %v (%s)", err, errBuf.String())
	}

	// faf logs -f --json emits NDJSON lines.
	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()
	mux := http.NewServeMux()
	mux.HandleFunc("GET /v1/logs", func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte("alpha\nbeta\n"))
	})
	sock := filepath.Join(t.TempDir(), "control.sock")
	ln, err := net.Listen("unix", sock)
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	srv := &http.Server{Handler: mux}
	go srv.Serve(ln)
	defer srv.Close()

	out.Reset()
	errBuf.Reset()
	code = run(ctx, []string{"--socket", sock, "logs", "-f", "--json"}, &out, &errBuf)
	if code != 0 {
		t.Fatalf("logs -f --json: code=%d stderr=%q", code, errBuf.String())
	}
	ndLines := strings.Split(strings.TrimSpace(out.String()), "\n")
	if len(ndLines) != 2 {
		t.Fatalf("logs -f --json: got %d lines: %q", len(ndLines), out.String())
	}
	var obj map[string]string
	if err := json.Unmarshal([]byte(ndLines[0]), &obj); err != nil || obj["line"] != "alpha" {
		t.Fatalf("unexpected ndjson line 0: %q err=%v", ndLines[0], err)
	}
}

func TestLogsFollowNoDuplication(t *testing.T) {
	all12 := make([]string, 12)
	for i := range all12 {
		all12[i] = fmt.Sprintf("L%d", i+1)
	}
	all13 := append(append([]string(nil), all12...), "L13")

	var (
		mu       sync.Mutex
		reqs     []string
		reqCount int
	)
	secondDone := make(chan struct{})
	mux := http.NewServeMux()
	mux.HandleFunc("GET /v1/logs", func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		reqCount++
		n := reqCount
		tailStr := r.URL.Query().Get("tail")
		reqs = append(reqs, tailStr)
		mu.Unlock()

		src := all12
		if n >= 2 {
			src = all13
		}
		if tailStr != "" {
			if k, err := strconv.Atoi(tailStr); err == nil && k > 0 && len(src) > k {
				src = src[len(src)-k:]
			}
		}
		_, _ = w.Write([]byte(strings.Join(src, "\n") + "\n"))
		if n == 2 {
			close(secondDone)
		}
	})
	sock := filepath.Join(t.TempDir(), "control.sock")
	ln, err := net.Listen("unix", sock)
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	srv := &http.Server{Handler: mux}
	go srv.Serve(ln)
	defer srv.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 4*time.Second)
	defer cancel()
	go func() {
		select {
		case <-secondDone:
			time.Sleep(150 * time.Millisecond)
			cancel()
		case <-ctx.Done():
		}
	}()

	var out, errBuf bytes.Buffer
	code := run(ctx, []string{"--socket", sock, "logs", "--tail", "5", "-f"}, &out, &errBuf)
	if code != 0 {
		t.Fatalf("logs --tail 5 -f failed: code=%d stderr=%q", code, errBuf.String())
	}
	got := strings.Split(strings.TrimSpace(out.String()), "\n")
	want := []string{"L8", "L9", "L10", "L11", "L12", "L13"}
	if !slices.Equal(got, want) {
		t.Fatalf("logs --tail 5 -f output: got %v, want %v", got, want)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(reqs) < 2 || reqs[0] != "200" || reqs[1] != "200" {
		t.Fatalf("expected fetchTail=200 on initial and follow requests, got %v", reqs)
	}
}

func TestReadKeysPauseAndEOFWhenChannelFull(t *testing.T) {
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()

	keys := make(chan string, 1)
	pauseReq := make(chan struct{})
	pauseAck := make(chan struct{})
	resumeReq := make(chan struct{})
	done := make(chan struct{})

	go readKeys(r, keys, pauseReq, pauseAck, resumeReq, done)

	// Send two keys so readKeys fills keys (cap 1) and blocks trying to send the second.
	if _, err := w.Write([]byte("ab")); err != nil {
		t.Fatal(err)
	}
	time.Sleep(30 * time.Millisecond)

	// Pause handshake must succeed even while keys is full.
	select {
	case pauseReq <- struct{}{}:
	case <-time.After(time.Second):
		t.Fatal("timed out sending pauseReq")
	}
	select {
	case <-pauseAck:
	case <-time.After(time.Second):
		t.Fatal("timed out waiting for pauseAck while keys channel full")
	}

	// Resume, drain both keys ("a" and the previously blocked "b"), refill keys, then close pipe (EOF).
	resumeReq <- struct{}{}
	if got := <-keys; got != "a" {
		t.Fatalf("expected key a, got %q", got)
	}
	if got := <-keys; got != "b" {
		t.Fatalf("expected key b, got %q", got)
	}
	keys <- "fill"
	_ = w.Close()

	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("timed out waiting for readKeys done on EOF while keys channel full")
	}
}

func TestTUIRegressionFixes(t *testing.T) {
	modelsDir := t.TempDir()
	dirA := filepath.Join(modelsDir, "a-faf")
	dirB := filepath.Join(modelsDir, "b-faf")
	for _, d := range []string{dirA, dirB} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}

	// P2.5: cancelDownload bumps dlGen and clears active fields; dlActiveDirs blocks deleting unwinding dir even while B runs.
	cancelled := false
	tu := &tui{
		profDir:      t.TempDir(),
		modelsDir:    modelsDir,
		tab:          tabModels,
		noColor:      true,
		dlCancel:     func() { cancelled = true },
		dlGen:        1,
		dlActiveID:   "model-a",
		dlTargetDir:  filepath.Clean(dirA),
		dlActiveDirs: map[string]int{filepath.Clean(dirA): 1},
		localModels: []models.LocalModel{
			{Dir: "a-faf", Path: dirA},
			{Dir: "b-faf", Path: dirB},
		},
		rows: 24,
		cols: 80,
	}
	tu.cancelDownload()
	if !cancelled || tu.dlGen != 2 || tu.dlCancel != nil || tu.dlActiveID != "" || tu.dlTargetDir != "" {
		t.Fatalf("cancelDownload state: cancelled=%v gen=%d activeID=%q target=%q", cancelled, tu.dlGen, tu.dlActiveID, tu.dlTargetDir)
	}
	// Download B is now active on dirB, while dirA is still unwinding (refcount 1).
	tu.dlTargetDir = filepath.Clean(dirB)
	tu.dlActiveDirs[filepath.Clean(dirB)] = 1
	tu.promptDeleteModel(tu.localModels[0])
	if tu.confirmModel != "" || !strings.Contains(tu.notice, "cancel the active download") {
		t.Fatalf("expected unwinding dirA guard in promptDeleteModel, confirm=%q notice=%q", tu.confirmModel, tu.notice)
	}
	// Even if confirmModel was already armed before unwinding started, pressing 'y' must refuse deletion.
	tu.confirmModel = dirA
	tu.notice = ""
	tu.handleKey(context.Background(), "y")
	if !strings.Contains(tu.notice, "cancel the active download") {
		t.Fatalf("expected unwinding dirA guard in confirmModel, notice=%q", tu.notice)
	}
	if _, err := os.Stat(dirA); err != nil {
		t.Fatalf("unwinding dirA must not be deleted: %v", err)
	}

	// P1.4: Progress bar clamping with negative and >100% progress.
	tu.dlActiveID = "model-b"
	for _, tc := range []struct {
		bytes, total int64
		wantPct      string
	}{
		{-50, 100, "0.0%"},
		{250, 100, "100.0%"},
	} {
		tu.dlProgress = models.ProgressEvent{Phase: "downloading", File: "w.faf", Bytes: tc.bytes, Total: tc.total}
		lines := tu.renderBody(80, 10)
		joined := strings.Join(lines, "\n")
		if !strings.Contains(joined, tc.wantPct) {
			t.Fatalf("progress bytes=%d total=%d: want %s in %q", tc.bytes, tc.total, tc.wantPct, joined)
		}
	}

	// P2.7: Short terminal prioritizes active download progress bar over optional hints.
	tu.localModels = []models.LocalModel{
		{CatalogID: "speedy-1", Dir: "a-faf", Path: dirA, DefaultW: "weights_speedy.faf"},
		{CatalogID: "speedy-2", Dir: "b-faf", Path: dirB, DefaultW: "weights_speedy.faf"},
	}
	tu.dlProgress = models.ProgressEvent{Phase: "downloading", File: "w.faf", Bytes: 50, Total: 100}
	for _, maxRows := range []int{1, 2, 3, 5, 6} {
		lines := tu.renderBody(80, maxRows)
		if len(lines) > maxRows {
			t.Fatalf("tabModels maxRows=%d overflowed: got %d lines", maxRows, len(lines))
		}
		if !strings.Contains(strings.Join(lines, "\n"), "50.0%") {
			t.Fatalf("tabModels maxRows=%d dropped active progress bar: %v", maxRows, lines)
		}
	}

	// P2.8: tabLogs caps logOffset at max(0, len(logs)-max(1, rows-6)).
	tu.tab = tabLogs
	tu.rows = 24 // logRows = 18, maxOff = 50 - 18 = 32
	tu.logs = make([]string, 50)
	for i := range tu.logs {
		tu.logs[i] = fmt.Sprintf("log-%d", i+1)
	}
	tu.logOffset = 0
	tu.followLogs = true
	for i := 0; i < 10; i++ {
		tu.handleKey(context.Background(), "pgup")
	}
	if tu.logOffset != 32 {
		t.Fatalf("pgup over-scrolled: got logOffset=%d, want 32", tu.logOffset)
	}
	tu.handleKey(context.Background(), "up")
	if tu.logOffset != 32 {
		t.Fatalf("up over-scrolled: got logOffset=%d, want 32", tu.logOffset)
	}
	logLines := tu.renderBody(80, 19)
	if !strings.Contains(logLines[0], "lines 1-18 of 50") {
		t.Fatalf("unexpected log viewport header: %q", logLines[0])
	}
}
