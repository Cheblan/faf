// Interactive terminal UI for faf (launched by running `faf` with no args in a TTY,
// or explicitly via `faf tui`).
package main

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"time"

	"faf/webui/internal/metrics"
	"faf/webui/internal/models"
	"faf/webui/internal/profiles"
	"faf/webui/internal/supclient"
)

type tabID int

const (
	tabStatus tabID = iota
	tabProfiles
	tabModels
	tabLogs
)

type tui struct {
	socket    string
	profDir   string
	modelsDir string
	checker   string
	engineURL string
	noColor   bool

	mu          sync.Mutex
	tab         tabID
	status      *supclient.StatusPayload
	statusErr   string
	snap        metrics.Snapshot
	active      string
	autostart   bool
	profList    []profiles.Summary
	profSel     int
	catalog     []models.CatalogEntry
	modelSel    int
	logs        []string
	logOffset   int
	followLogs  bool
	notice      string
	noticeErr   bool
	busy        bool
	dlCancel    context.CancelFunc
	dlProgress  models.ProgressEvent
	dlActiveID  string
	cols, rows  int
}

func runTUI(parentCtx context.Context, o globalOpts) int {
	cat, _ := models.LoadCatalog()
	t := &tui{
		socket:     o.socket,
		profDir:    o.profiles,
		modelsDir:  o.modelsDir,
		checker:    o.checker,
		engineURL:  o.engineURL,
		noColor:    os.Getenv("NO_COLOR") != "",
		catalog:    cat,
		followLogs: true,
	}
	fd := int(os.Stdin.Fd())
	ts, err := makeRaw(fd)
	if err != nil {
		fmt.Fprintf(o.errOut, "faf tui: requires an interactive terminal: %v\n", err)
		return 1
	}
	defer func() {
		fmt.Print("\x1b[?25h\x1b[?1049l")
		ts.restore()
	}()
	fmt.Print("\x1b[?1049h\x1b[?25l")
	t.cols, t.rows = termSize(fd)

	ctx, stop := signal.NotifyContext(parentCtx, syscall.SIGTERM, syscall.SIGHUP)
	defer stop()

	winch := make(chan os.Signal, 1)
	signal.Notify(winch, syscall.SIGWINCH)
	defer signal.Stop(winch)

	keys := make(chan string, 16)
	go readKeys(os.Stdin, keys)

	t.refresh(ctx)
	t.render()

	tick := time.NewTicker(2 * time.Second)
	defer tick.Stop()

	for {
		select {
		case <-ctx.Done():
			t.cancelDownload()
			return 0
		case <-winch:
			t.mu.Lock()
			t.cols, t.rows = termSize(fd)
			t.mu.Unlock()
			t.render()
		case <-tick.C:
			go func() {
				t.refresh(ctx)
				t.render()
			}()
		case k := <-keys:
			if t.handleKey(ctx, k) {
				t.cancelDownload()
				return 0
			}
			t.render()
		}
	}
}

func readKeys(f *os.File, ch chan<- string) {
	buf := make([]byte, 32)
	for {
		n, err := f.Read(buf)
		if err != nil || n == 0 {
			ch <- "q"
			return
		}
		s := string(buf[:n])
		switch s {
		case "\x1b[A":
			ch <- "up"
		case "\x1b[B":
			ch <- "down"
		case "\x1b[C", "\t":
			ch <- "tab"
		case "\x1b[D", "\x1b[Z":
			ch <- "btab"
		case "\x1b[5~":
			ch <- "pgup"
		case "\x1b[6~":
			ch <- "pgdn"
		case "\r", "\n":
			ch <- "enter"
		case "\x03":
			ch <- "q"
		default:
			if len(s) == 1 {
				ch <- s
			}
		}
	}
}

func (t *tui) url() string {
	if t.engineURL != "" {
		return t.engineURL
	}
	return profiles.EngineURL(t.profDir)
}

func (t *tui) setNotice(msg string, isErr bool) {
	t.mu.Lock()
	t.notice = msg
	t.noticeErr = isErr
	t.mu.Unlock()
}

func (t *tui) cancelDownload() {
	t.mu.Lock()
	if t.dlCancel != nil {
		t.dlCancel()
		t.dlCancel = nil
	}
	t.mu.Unlock()
}

func (t *tui) refresh(ctx context.Context) {
	sup := supclient.New(t.socket)
	st, serr := sup.Status(ctx)
	snap := metrics.Fetch(ctx, t.url(), 1500*time.Millisecond)
	list := profiles.List(t.profDir)
	active := profiles.Active(t.profDir)
	state, _ := profiles.ReadState(t.profDir)
	var logs []string
	if serr == nil {
		logs, _ = sup.Logs(ctx, 300)
	}
	t.mu.Lock()
	t.status = st
	if serr != nil {
		t.statusErr = serr.Error()
	} else {
		t.statusErr = ""
	}
	t.snap = snap
	t.profList = list
	t.active = active
	t.autostart = state.AutostartOnBoot
	if t.profSel >= len(list) && len(list) > 0 {
		t.profSel = len(list) - 1
	}
	if logs != nil {
		t.logs = logs
		if t.followLogs {
			t.logOffset = 0
		}
	}
	t.mu.Unlock()
}

func (t *tui) runAsync(ctx context.Context, label string, fn func() (string, error)) {
	t.mu.Lock()
	if t.busy {
		t.mu.Unlock()
		return
	}
	t.busy = true
	t.notice = label + "..."
	t.noticeErr = false
	t.mu.Unlock()
	t.render()
	go func() {
		msg, err := fn()
		t.mu.Lock()
		t.busy = false
		if err != nil {
			t.notice = err.Error()
			t.noticeErr = true
		} else {
			t.notice = msg
			t.noticeErr = false
		}
		t.mu.Unlock()
		t.refresh(ctx)
		t.render()
	}()
}

func (t *tui) handleKey(ctx context.Context, k string) bool {
	switch k {
	case "q", "Q":
		return true
	case "1":
		t.tab = tabStatus
	case "2":
		t.tab = tabProfiles
	case "3":
		t.tab = tabModels
	case "4":
		t.tab = tabLogs
	case "tab":
		t.tab = (t.tab + 1) % 4
	case "btab":
		t.tab = (t.tab + 3) % 4
	case "s":
		t.runAsync(ctx, "starting engine", func() (string, error) {
			_, err := supclient.New(t.socket).Start(ctx)
			return "engine start requested", err
		})
	case "x":
		t.runAsync(ctx, "stopping engine", func() (string, error) {
			_, err := supclient.New(t.socket).Stop(ctx)
			return "engine stopped", err
		})
	case "r":
		t.runAsync(ctx, "restarting engine", func() (string, error) {
			return "engine restarted", supclient.New(t.socket).Restart(ctx)
		})
	case "a":
		t.runAsync(ctx, "toggling autostart", func() (string, error) {
			st, err := profiles.ReadState(t.profDir)
			if err != nil {
				return "", err
			}
			st.AutostartOnBoot = !st.AutostartOnBoot
			if err := profiles.WriteState(t.profDir, st); err != nil {
				return "", err
			}
			if st.AutostartOnBoot {
				return "autostart enabled", nil
			}
			return "autostart disabled", nil
		})
	case "up", "k":
		t.move(-1)
	case "down", "j":
		t.move(1)
	case "pgup":
		if t.tab == tabLogs {
			t.followLogs = false
			t.logOffset += max(1, t.rows-8)
		}
	case "pgdn":
		if t.tab == tabLogs {
			t.logOffset -= max(1, t.rows-8)
			if t.logOffset <= 0 {
				t.logOffset = 0
				t.followLogs = true
			}
		}
	case "G":
		if t.tab == tabLogs {
			t.logOffset = 0
			t.followLogs = true
		}
	case "enter":
		if t.tab == tabProfiles && len(t.profList) > 0 {
			name := t.profList[t.profSel].Name
			t.runAsync(ctx, "activating "+name, func() (string, error) {
				p := filepath.Join(t.profDir, name)
				if _, err := os.Stat(t.checker); err == nil {
					if err := profiles.Check(t.checker, p); err != nil {
						return "", err
					}
				}
				if err := profiles.Activate(t.profDir, name); err != nil {
					return "", err
				}
				sup := supclient.New(t.socket)
				if st, err := sup.Status(ctx); err == nil && st.IsRunning() {
					if err := sup.Restart(ctx); err != nil {
						return "", err
					}
					return "activated " + name + " (restarted)", nil
				}
				return "activated " + name, nil
			})
		}
	case "p":
		if t.tab == tabModels && len(t.catalog) > 0 {
			t.startPull(ctx, t.catalog[t.modelSel].ID)
		}
	case "c":
		t.cancelDownload()
		t.setNotice("download cancelled", false)
	case "v":
		if t.tab == tabProfiles && len(t.profList) > 0 {
			name := t.profList[t.profSel].Name
			t.runAsync(ctx, "checking "+name, func() (string, error) {
				if err := profiles.Check(t.checker, filepath.Join(t.profDir, name)); err != nil {
					return "", err
				}
				return name + ": config OK", nil
			})
		} else if t.tab == tabModels && len(t.catalog) > 0 {
			id := t.catalog[t.modelSel].ID
			t.runAsync(ctx, "verifying "+id, func() (string, error) {
				b, err := models.ResolveBundle(ctx, nil, "", id, "")
				if err != nil {
					return "", err
				}
				res, err := models.VerifyBundle(ctx, b, filepath.Join(t.modelsDir, b.Dir))
				if err != nil {
					return "", err
				}
				if !res.OK {
					return "", fmt.Errorf("%s: verification failed (check with `faf models verify %s`)", id, id)
				}
				return id + ": all files OK", nil
			})
		}
	}
	return false
}

func (t *tui) move(delta int) {
	t.mu.Lock()
	defer t.mu.Unlock()
	switch t.tab {
	case tabProfiles:
		if len(t.profList) == 0 {
			return
		}
		t.profSel = min(max(t.profSel+delta, 0), len(t.profList)-1)
	case tabModels:
		if len(t.catalog) == 0 {
			return
		}
		t.modelSel = min(max(t.modelSel+delta, 0), len(t.catalog)-1)
	case tabLogs:
		if delta < 0 {
			t.followLogs = false
			t.logOffset = min(t.logOffset-delta, max(0, len(t.logs)-1))
		} else {
			t.logOffset = max(0, t.logOffset-delta)
			if t.logOffset == 0 {
				t.followLogs = true
			}
		}
	}
}

func (t *tui) startPull(parent context.Context, id string) {
	t.mu.Lock()
	if t.dlCancel != nil {
		t.mu.Unlock()
		t.setNotice("a download is already running (press c to cancel)", true)
		return
	}
	ctx, cancel := context.WithCancel(parent)
	t.dlCancel = cancel
	t.dlActiveID = id
	t.dlProgress = models.ProgressEvent{Phase: "resolving", File: id}
	t.notice = "pulling " + id + "..."
	t.noticeErr = false
	t.mu.Unlock()

	go func() {
		defer func() {
			cancel()
			t.mu.Lock()
			t.dlCancel = nil
			t.dlActiveID = ""
			t.mu.Unlock()
			t.render()
		}()
		b, err := models.ResolveBundle(ctx, nil, "", id, "")
		if err != nil {
			t.setNotice(err.Error(), true)
			return
		}
		var lastDraw time.Time
		err = models.Pull(ctx, b, models.PullOptions{
			RootDir: t.modelsDir,
			Retry:   true,
			OnProgress: func(ev models.ProgressEvent) {
				t.mu.Lock()
				t.dlProgress = ev
				draw := ev.Phase == "done" || time.Since(lastDraw) > 200*time.Millisecond
				if draw {
					lastDraw = time.Now()
				}
				t.mu.Unlock()
				if draw {
					t.render()
				}
			},
			OnRetry: func(file string, offset int64, cause string, delay time.Duration) {
				t.setNotice(fmt.Sprintf("retry %s: %s (wait %s)", file, cause, delay.Round(time.Millisecond)), false)
			},
		})
		if err != nil {
			t.setNotice(err.Error(), true)
			return
		}
		t.setNotice("downloaded "+id, false)
	}()
}

func (t *tui) color(code, s string) string {
	if t.noColor || code == "" {
		return s
	}
	return "\x1b[" + code + "m" + s + "\x1b[0m"
}

func (t *tui) render() {
	t.mu.Lock()
	var b strings.Builder
	cols, rows := t.cols, t.rows
	if cols < 40 {
		cols = 80
	}
	if rows < 12 {
		rows = 24
	}
	// Explicit row positioning prevents flicker and ensures long lines never
	// wrap and scroll the header off the top of the terminal.
	writeRow := func(row int, s string) {
		fmt.Fprintf(&b, "\x1b[%d;1H%s\x1b[K", row, truncANSI(s, cols))
	}

	tabs := []string{"1:Status", "2:Profiles", "3:Models", "4:Logs"}
	header := t.color("1;38;2;238;119;152", "faf") + t.color("90", " "+buildVersion+"  ")
	for i, name := range tabs {
		if tabID(i) == t.tab {
			header += t.color("30;48;2;238;119;152;1", " "+name+" ") + " "
		} else {
			header += t.color("37", " "+name+" ") + " "
		}
	}
	writeRow(1, header)
	writeRow(2, t.color("90", strings.Repeat("─", cols)))

	bodyRows := rows - 5
	lines := t.renderBody(cols, bodyRows)
	for i := 0; i < bodyRows; i++ {
		if i < len(lines) {
			writeRow(3+i, lines[i])
		} else {
			writeRow(3+i, "")
		}
	}

	writeRow(rows-2, t.color("90", strings.Repeat("─", cols)))
	if t.notice != "" {
		col := "38;2;168;220;180"
		if t.noticeErr {
			col = "38;2;245;130;140"
		}
		writeRow(rows-1, t.color(col, trunc(t.notice, cols)))
	} else {
		writeRow(rows-1, "")
	}
	footer := "tab/1-4 views · s start · x stop · r restart · a autostart · q quit"
	switch t.tab {
	case tabProfiles:
		footer = "↑/↓ select · enter activate+restart · v check cfg · tab views · q quit"
	case tabModels:
		footer = "↑/↓ select · p pull/resume · c cancel · v verify · tab views · q quit"
	case tabLogs:
		footer = "↑/↓/pgup/pgdn scroll · G follow tail · tab views · q quit"
	}
	writeRow(rows, t.color("90", trunc(footer, cols)))
	t.mu.Unlock()
	_, _ = os.Stdout.WriteString(b.String())
}

func (t *tui) renderBody(cols, maxRows int) []string {
	var out []string
	switch t.tab {
	case tabStatus:
		st := "unreachable"
		if t.status != nil {
			st = t.status.Status
			if t.status.DeployMode != "" {
				st += " (" + t.status.DeployMode + ", user=" + t.status.EngineUser + ")"
			}
		} else if t.statusErr != "" {
			st = t.color("38;2;245;130;140", t.statusErr)
		}
		out = append(out, "  "+t.color("1", "Supervisor:  ")+st)
		out = append(out, "  "+t.color("1", "Socket:      ")+t.socket)
		out = append(out, "  "+t.color("1", "Profile:     ")+orDash(t.active))
		as := "off"
		if t.autostart {
			as = "on"
		}
		out = append(out, "  "+t.color("1", "Autostart:   ")+as)
		out = append(out, "  "+t.color("1", "Models dir:  ")+t.modelsDir)
		out = append(out, "")
		if t.snap.Reachable {
			model := ""
			state := "ready"
			if t.snap.Health != nil {
				model = t.snap.Health.ModelID
				if model == "" {
					model = t.snap.Health.Model
				}
				if !t.snap.Health.OK && t.snap.Health.Status != "" {
					state = t.snap.Health.Status
				}
			}
			out = append(out, "  "+t.color("1;38;2;238;119;152", "Engine:      ")+state+"  "+model)
			out = append(out, fmt.Sprintf("  Decode:      %.1f tok/s    Prefill: %.1f tok/s", t.snap.DecodeTokS, t.snap.PrefillTokS))
			if t.snap.TTFTMs > 0 || t.snap.HasMTP {
				out = append(out, fmt.Sprintf("  TTFT:        %.0f ms       MTP acc: %.0f%%", t.snap.TTFTMs, t.snap.MTPAcceptRate*100))
			}
			if t.snap.TotalSlots > 0 || t.snap.KVTotalTokens > 0 {
				out = append(out, fmt.Sprintf("  Slots:       %d/%d active  Queued: %d", t.snap.ActiveSlots, t.snap.TotalSlots, t.snap.QueuedRequests))
				out = append(out, fmt.Sprintf("  KV tokens:   %d / %d", t.snap.KVUsedTokens, t.snap.KVTotalTokens))
			}
		} else {
			out = append(out, "  "+t.color("90", "Engine HTTP offline ("+t.url()+")"))
		}
	case tabProfiles:
		if len(t.profList) == 0 {
			if _, err := os.ReadDir(t.profDir); errors.Is(err, os.ErrPermission) {
				return []string{"  " + t.color("38;2;245;130;140", "permission denied on "+t.profDir+" (run with sudo or add user to group 'faf')")}
			}
			return []string{"  (no .conf profiles in " + t.profDir + ")"}
		}
		for i, p := range t.profList {
			mark := "  "
			if p.Active {
				mark = t.color("38;2;238;119;152", "* ")
			}
			w := "missing"
			if p.WeightsOK {
				w = "ok"
			} else if p.Weights == "" {
				w = "unset"
			}
			line := trunc(fmt.Sprintf("%s%-38s %-20s port=%d w=%s", mark, p.Name, orDash(p.ModelID), p.Port, w), cols-2)
			if i == t.profSel {
				line = t.color("48;2;50;34;48;1", "▸ "+line)
			} else {
				line = "  " + line
			}
			out = append(out, line)
		}
	case tabModels:
		for i, m := range t.catalog {
			dirPath := filepath.Join(t.modelsDir, m.Dir)
			state := "not installed"
			if st, err := os.Stat(dirPath); err == nil && st.IsDir() {
				state = "dir exists"
			}
			line := trunc(fmt.Sprintf("%-30s %-36s [%s]", m.ID, m.Repo, state), cols-2)
			if i == t.modelSel {
				line = t.color("48;2;50;34;48;1", "▸ "+line)
			} else {
				line = "  " + line
			}
			out = append(out, line)
		}
		if t.dlActiveID != "" {
			out = append(out, "")
			ev := t.dlProgress
			pct := 0.0
			if ev.Total > 0 {
				pct = float64(ev.Bytes) * 100 / float64(ev.Total)
			}
			barW := max(10, min(40, cols-30))
			filled := int(pct / 100 * float64(barW))
			bar := strings.Repeat("█", filled) + strings.Repeat("░", barW-filled)
			out = append(out, fmt.Sprintf("  %s [%s] %.1f%% (%.1f MB/s) %s",
				ev.Phase, bar, pct, ev.Speed/(1024*1024), ev.File))
		}
	case tabLogs:
		if len(t.logs) == 0 {
			return []string{"  (no logs available)"}
		}
		end := max(0, len(t.logs)-t.logOffset)
		start := max(0, end-maxRows)
		for _, l := range t.logs[start:end] {
			out = append(out, trunc(l, cols))
		}
	}
	return out
}

func truncANSI(s string, maxLen int) string {
	if maxLen <= 0 {
		return ""
	}
	// Count visible runes first so exact-fit strings (like rules) aren't ellipsized.
	visTotal := 0
	inEsc := false
	for _, r := range s {
		if inEsc {
			if (r >= 'A' && r <= 'Z') || (r >= 'a' && r <= 'z') {
				inEsc = false
			}
			continue
		}
		if r == '\x1b' {
			inEsc = true
			continue
		}
		if r != '\r' && r != '\n' {
			visTotal++
		}
	}
	if visTotal <= maxLen {
		return s
	}
	limit := maxLen - 1
	if maxLen <= 1 {
		limit = maxLen
	}
	var out strings.Builder
	vis := 0
	inEsc = false
	hasANSI := false
	for _, r := range s {
		if inEsc {
			out.WriteRune(r)
			if (r >= 'A' && r <= 'Z') || (r >= 'a' && r <= 'z') {
				inEsc = false
			}
			continue
		}
		if r == '\x1b' {
			inEsc = true
			hasANSI = true
			out.WriteRune(r)
			continue
		}
		if r == '\r' || r == '\n' {
			continue
		}
		if vis >= limit {
			if maxLen > 1 {
				out.WriteRune('…')
			}
			break
		}
		out.WriteRune(r)
		vis++
	}
	if hasANSI {
		out.WriteString("\x1b[0m")
	}
	return out.String()
}

func trunc(s string, maxLen int) string {
	if maxLen <= 0 {
		return ""
	}
	r := []rune(s)
	if len(r) <= maxLen {
		return s
	}
	if maxLen <= 1 {
		return string(r[:maxLen])
	}
	return string(r[:maxLen-1]) + "…"
}

func orDash(s string) string {
	if s == "" {
		return "—"
	}
	return s
}
