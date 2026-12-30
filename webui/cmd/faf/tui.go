// Interactive terminal UI for faf (launched by running `faf` with no args in a TTY,
// or explicitly via `faf tui`).
package main

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
	"unsafe"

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

type pickerItem struct {
	label   string
	kind    string // "model", "template", "custom", "hf-repo", "hf-custom", "hf-weight"
	model   models.LocalModel
	tmpl    string
	repo    string
	weights string
}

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
	profErr     string
	profSel     int
	localModels []models.LocalModel
	modelSel    int
	linkedProfs map[string][]string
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

	// Overlays
	pickOpen     bool
	pickTitle    string
	pickItems    []pickerItem
	pickSel      int
	pathInput    bool
	pathInputHF  bool
	pathBuf      string
	confirmDel   string
	confirmModel string // full path to delete
	fd           int
	term       *termState
	keysPaused atomic.Bool
}

func runTUI(parentCtx context.Context, o globalOpts) int {
	t := &tui{
		socket:     o.socket,
		profDir:    o.profiles,
		modelsDir:  o.modelsDir,
		checker:    o.checker,
		engineURL:  o.engineURL,
		noColor:    os.Getenv("NO_COLOR") != "",
		followLogs: true,
	}
	fd := int(os.Stdin.Fd())
	t.fd = fd
	ts, err := makeRaw(fd)
	if err != nil {
		fmt.Fprintf(o.errOut, "faf tui: requires an interactive terminal: %v\n", err)
		return 1
	}
	t.term = ts
	defer func() {
		fmt.Print("\x1b[?25h\x1b[?1049l")
		t.term.restore()
	}()
	fmt.Print("\x1b[?1049h\x1b[?25l")
	t.cols, t.rows = termSize(fd)

	ctx, stop := signal.NotifyContext(parentCtx, syscall.SIGTERM, syscall.SIGHUP)
	defer stop()

	winch := make(chan os.Signal, 1)
	signal.Notify(winch, syscall.SIGWINCH)
	defer signal.Stop(winch)

	keys := make(chan string, 16)
	go readKeys(os.Stdin, keys, &t.keysPaused)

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

type pollFD struct {
	fd      int32
	events  int16
	revents int16
}

func readKeys(f *os.File, ch chan<- string, paused *atomic.Bool) {
	buf := make([]byte, 32)
	pfd := pollFD{fd: int32(f.Fd()), events: 1 /* POLLIN */}
	for {
		if paused.Load() {
			time.Sleep(30 * time.Millisecond)
			continue
		}
		nready, _, errno := syscall.Syscall(syscall.SYS_POLL, uintptr(unsafe.Pointer(&pfd)), 1, 50)
		if errno == syscall.EINTR {
			continue
		}
		if nready == 0 {
			continue
		}
		if paused.Load() {
			continue
		}
		n, err := f.Read(buf)
		if err != nil || n == 0 {
			ch <- "q"
			return
		}
		s := string(buf[:n])
		switch s {
		case "\x1b":
			ch <- "esc"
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
		case "\x1b[3~":
			ch <- "del"
		case "\r", "\n":
			ch <- "enter"
		case "\x7f", "\x08":
			ch <- "backspace"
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
	list, perr := profiles.ListE(t.profDir)
	active := profiles.Active(t.profDir)
	state, _ := profiles.ReadState(t.profDir)
	local := models.ScanLocal(t.modelsDir)

	linked := make(map[string][]string)
	for _, p := range list {
		if p.Weights != "" {
			d := filepath.Clean(filepath.Dir(p.Weights))
			linked[d] = append(linked[d], p.Name)
		}
	}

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
	if perr != nil {
		if errors.Is(perr, os.ErrPermission) {
			t.profErr = fmt.Sprintf("permission denied on %s — run: sudo usermod -aG faf $USER && newgrp faf", t.profDir)
		} else {
			t.profErr = perr.Error()
		}
	} else {
		t.profErr = ""
	}
	t.active = active
	t.autostart = state.AutostartOnBoot
	t.localModels = local
	t.linkedProfs = linked
	if t.profSel >= len(list) && len(list) > 0 {
		t.profSel = len(list) - 1
	}
	if t.modelSel >= len(local) && len(local) > 0 {
		t.modelSel = len(local) - 1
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
			if errors.Is(err, context.Canceled) {
				t.notice = "cancelled"
				t.noticeErr = false
			} else {
				t.notice = err.Error()
				t.noticeErr = true
			}
		} else {
			t.notice = msg
			t.noticeErr = false
		}
		t.mu.Unlock()
		t.refresh(ctx)
		t.render()
	}()
}

func (t *tui) openNewProfilePicker() {
	var items []pickerItem
	for _, m := range t.localModels {
		if len(m.Weights) > 0 {
			items = append(items, pickerItem{
				label: fmt.Sprintf("model: %s (%s)", m.Dir, m.DefaultW),
				kind:  "model",
				model: m,
			})
		}
	}
	for _, tmpl := range profiles.Templates(profiles.SeedDir()) {
		items = append(items, pickerItem{
			label: "template: " + tmpl,
			kind:  "template",
			tmpl:  tmpl,
		})
	}
	items = append(items, pickerItem{
		label: "custom path (/path/to/weights.faf or /path/to/profile.conf)...",
		kind:  "custom",
	})
	t.pickTitle = "Create new profile from:"
	t.pickItems = items
	t.pickSel = 0
	t.pickOpen = true
}

func (t *tui) openHFPicker(ctx context.Context) {
	t.runAsync(ctx, "fetching Hugging Face .faf collection", func() (string, error) {
		repos, err := models.ListCollectionRepos(ctx, nil, "", models.DefaultCollection)
		items := []pickerItem{{
			label: "custom repo or URL (owner/repo or https://huggingface.co/...)...",
			kind:  "hf-custom",
		}}
		for _, r := range repos {
			items = append(items, pickerItem{label: r, kind: "hf-repo", repo: r})
		}
		t.mu.Lock()
		t.pickTitle = "Download from Hugging Face (.faf quantizations):"
		t.pickItems = items
		t.pickSel = 0
		t.pickOpen = true
		t.mu.Unlock()
		if err != nil {
			return "", fmt.Errorf("HF collection fetch failed (you can still pick custom repo): %v", err)
		}
		return fmt.Sprintf("found %d repo(s) in HF collection", len(repos)), nil
	})
}

func (t *tui) pickWeightsAndDownload(ctx context.Context, ref, preselected string) {
	t.runAsync(ctx, "inspecting "+ref, func() (string, error) {
		repo := ref
		if strings.HasPrefix(ref, "https://") || strings.HasPrefix(ref, "http://") {
			r, _, f, err := models.ParseHFURL(ref)
			if err != nil {
				return "", err
			}
			repo = r
			if preselected == "" && f != "" && strings.HasSuffix(f, ".faf") && !strings.Contains(f, "/") {
				preselected = f
			}
		} else if entry, ok, _ := models.FindCatalog(ref); ok {
			repo = entry.Repo
		}
		if preselected != "" {
			t.startPull(ctx, ref, preselected)
			return "downloading " + ref + " (" + preselected + ")", nil
		}
		info, err := models.ResolveRepo(ctx, nil, "", repo)
		if err != nil {
			return "", err
		}
		wfiles := models.ListWeightFiles(info)
		if len(wfiles) == 0 {
			return "", fmt.Errorf("no .faf weights files found in %s", repo)
		}
		if len(wfiles) == 1 {
			t.startPull(ctx, ref, wfiles[0].RFilename)
			return "downloading " + repo + " (" + wfiles[0].RFilename + ")", nil
		}
		items := make([]pickerItem, 0, len(wfiles))
		for _, wf := range wfiles {
			lbl := wf.RFilename
			if wf.Size > 0 {
				lbl += "  (" + fmtBytes(wf.Size) + ")"
			}
			items = append(items, pickerItem{
				label:   lbl,
				kind:    "hf-weight",
				repo:    ref,
				weights: wf.RFilename,
			})
		}
		t.mu.Lock()
		t.pickTitle = "Select weights for " + repo + ":"
		t.pickItems = items
		t.pickSel = 0
		t.pickOpen = true
		t.mu.Unlock()
		return fmt.Sprintf("%d weight file(s) available", len(wfiles)), nil
	})
}

func (t *tui) promptDeleteModel(m models.LocalModel) {
	if _, err := os.Stat(m.Path); err != nil {
		t.setNotice(m.Dir+" is not on disk", false)
		return
	}
	if t.dlActiveID != "" && t.dlActiveID == m.CatalogID {
		t.setNotice("cancel the active download first (press c)", true)
		return
	}
	for _, p := range t.profList {
		if p.Active && p.Weights != "" && filepath.Clean(filepath.Dir(p.Weights)) == filepath.Clean(m.Path) {
			t.setNotice("cannot delete "+m.Dir+" (used by active profile "+p.Name+")", true)
			return
		}
	}
	detail := m.StatusLabel()
	if m.WeightsSize > 0 {
		detail += " " + fmtBytes(m.WeightsSize)
	}
	t.confirmModel = m.Path
	t.setNotice(fmt.Sprintf("delete %s (%s)? press y to confirm, any other key to cancel", m.Path, detail), false)
}

func (t *tui) createProfileFromPath(ctx context.Context, rawPath string) {
	t.runAsync(ctx, "creating profile from "+rawPath, func() (string, error) {
		abs, err := filepath.Abs(rawPath)
		if err != nil {
			return "", err
		}
		if _, err := os.Stat(abs); err != nil {
			return "", err
		}
		if strings.HasSuffix(abs, ".conf") {
			data, err := os.ReadFile(abs)
			if err != nil {
				return "", err
			}
			name, err := profiles.NormalizeName(filepath.Base(abs))
			if err != nil {
				return "", err
			}
			if err := profiles.SaveNew(t.profDir, name, data); err != nil {
				return "", err
			}
			return "imported profile " + name, nil
		}
		dir := filepath.Dir(abs)
		_, _, _, ng, tok := models.InspectLocalDir(dir)
		mid := strings.TrimSuffix(filepath.Base(dir), "-faf")
		name, err := profiles.CreateForModel(t.profDir, profiles.SeedDir(), mid, mid, abs, ng, tok)
		if err != nil {
			alt := fmt.Sprintf("%s-%d", mid, time.Now().Unix()%10000)
			name, err = profiles.CreateForModel(t.profDir, profiles.SeedDir(), alt, mid, abs, ng, tok)
			if err != nil {
				return "", err
			}
		}
		return "created profile " + name + " (press e to edit, Enter to activate)", nil
	})
}

func (t *tui) createProfileFromModel(ctx context.Context, m models.LocalModel) {
	if len(m.Weights) == 0 {
		t.setNotice(m.Dir+" has no .faf weights installed yet", true)
		return
	}
	rawName := m.CatalogID
	if rawName == "" {
		rawName = strings.TrimSuffix(m.Dir, "-faf")
	}
	weightsPath := filepath.Join(m.Path, m.DefaultW)
	t.runAsync(ctx, "creating profile "+rawName, func() (string, error) {
		name, err := profiles.CreateForModel(t.profDir, profiles.SeedDir(), rawName, rawName, weightsPath, m.NgramPath, m.TokPath)
		if err != nil {
			// If base name exists, append timestamp suffix so creating another variant works.
			alt := fmt.Sprintf("%s-%d", rawName, time.Now().Unix()%10000)
			name, err = profiles.CreateForModel(t.profDir, profiles.SeedDir(), alt, rawName, weightsPath, m.NgramPath, m.TokPath)
			if err != nil {
				return "", err
			}
		}
		return "created profile " + name + " (press e to edit, Enter to activate)", nil
	})
}

func (t *tui) editSelectedProfile(ctx context.Context) {
	if len(t.profList) == 0 {
		return
	}
	name := t.profList[t.profSel].Name
	confPath := filepath.Join(t.profDir, name)
	editor := resolveEditor()
	if editor == "" {
		t.setNotice("no editor found (install nano or set $EDITOR)", true)
		return
	}

	// Pause key reader cleanly before leaving alt screen so editor gets all input.
	t.keysPaused.Store(true)
	time.Sleep(60 * time.Millisecond)
	fmt.Print("\x1b[?25h\x1b[?1049l")
	t.term.restore()

	cmd := exec.Command(editor, confPath)
	cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
	err := cmd.Run()

	// Re-enter raw alt screen.
	if ts, rerr := makeRaw(t.fd); rerr == nil {
		t.term = ts
	}
	fmt.Print("\x1b[?1049h\x1b[?25l")
	t.cols, t.rows = termSize(t.fd)
	t.keysPaused.Store(false)

	if err != nil {
		t.setNotice("editor failed: "+err.Error(), true)
	} else if _, serr := os.Stat(t.checker); serr == nil {
		if cerr := profiles.Check(t.checker, confPath); cerr != nil {
			t.setNotice(name+" invalid: "+cerr.Error(), true)
		} else {
			t.setNotice(name+": saved & valid", false)
		}
	} else {
		t.setNotice(name+": saved", false)
	}
	t.refresh(ctx)
}

func (t *tui) handleKey(ctx context.Context, k string) bool {
	if t.confirmModel != "" {
		if k == "y" || k == "Y" {
			target := t.confirmModel
			t.confirmModel = ""
			t.runAsync(ctx, "deleting "+filepath.Base(target), func() (string, error) {
				root := filepath.Clean(t.modelsDir)
				clean := filepath.Clean(target)
				if clean == root || !strings.HasPrefix(clean, root+string(filepath.Separator)) {
					return "", fmt.Errorf("refusing to delete path outside %s", root)
				}
				if err := os.RemoveAll(clean); err != nil {
					return "", err
				}
				return "deleted " + filepath.Base(clean), nil
			})
		} else {
			t.confirmModel = ""
			t.setNotice("delete cancelled", false)
		}
		return false
	}

	if t.confirmDel != "" {
		if k == "y" || k == "Y" {
			name := t.confirmDel
			t.confirmDel = ""
			t.runAsync(ctx, "deleting "+name, func() (string, error) {
				if err := profiles.Delete(t.profDir, name); err != nil {
					return "", err
				}
				return "deleted " + name, nil
			})
		} else {
			t.confirmDel = ""
			t.setNotice("delete cancelled", false)
		}
		return false
	}

	if t.pathInput {
		switch k {
		case "esc":
			t.pathInput = false
			t.pathBuf = ""
		case "backspace":
			if r := []rune(t.pathBuf); len(r) > 0 {
				t.pathBuf = string(r[:len(r)-1])
			}
		case "enter":
			raw := strings.TrimSpace(t.pathBuf)
			isHF := t.pathInputHF
			t.pathInput = false
			t.pathInputHF = false
			t.pathBuf = ""
			if raw == "" {
				return false
			}
			if isHF {
				t.pickWeightsAndDownload(ctx, raw, "")
			} else {
				t.createProfileFromPath(ctx, raw)
			}
		default:
			if len(k) == 1 && k[0] >= 32 && k[0] < 127 {
				t.pathBuf += k
			}
		}
		return false
	}

	if t.pickOpen {
		switch k {
		case "esc", "q":
			t.pickOpen = false
		case "up", "k":
			t.pickSel = max(0, t.pickSel-1)
		case "down", "j":
			t.pickSel = min(len(t.pickItems)-1, t.pickSel+1)
		case "enter":
			item := t.pickItems[t.pickSel]
			t.pickOpen = false
			switch item.kind {
			case "custom":
				t.pathInput = true
				t.pathInputHF = false
				t.pathBuf = ""
			case "hf-custom":
				t.pathInput = true
				t.pathInputHF = true
				t.pathBuf = ""
			case "hf-repo":
				t.pickWeightsAndDownload(ctx, item.repo, "")
			case "hf-weight":
				t.startPull(ctx, item.repo, item.weights)
			case "model":
				t.createProfileFromModel(ctx, item.model)
			default:
				base := strings.TrimSuffix(strings.TrimPrefix(item.tmpl, "faf-server."), ".conf")
				if base == "faf-server" || base == "" {
					base = fmt.Sprintf("custom-%d", time.Now().Unix()%10000)
				}
				t.runAsync(ctx, "creating "+base, func() (string, error) {
					name, err := profiles.CreateFromTemplate(t.profDir, profiles.SeedDir(), base, item.tmpl)
					if err != nil {
						alt := fmt.Sprintf("%s-%d", base, time.Now().Unix()%10000)
						name, err = profiles.CreateFromTemplate(t.profDir, profiles.SeedDir(), alt, item.tmpl)
						if err != nil {
							return "", err
						}
					}
					return "created profile " + name + " (press e to edit)", nil
				})
			}
		}
		return false
	}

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
		if t.tab == tabModels && len(t.localModels) > 0 {
			t.promptDeleteModel(t.localModels[t.modelSel])
		} else {
			t.runAsync(ctx, "stopping engine", func() (string, error) {
				_, err := supclient.New(t.socket).Stop(ctx)
				return "engine stopped", err
			})
		}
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
	case "n":
		if t.tab == tabProfiles {
			t.openNewProfilePicker()
		} else if t.tab == tabModels && len(t.localModels) > 0 {
			t.createProfileFromModel(ctx, t.localModels[t.modelSel])
		}
	case "e":
		if t.tab == tabProfiles && len(t.profList) > 0 {
			t.editSelectedProfile(ctx)
		}
	case "del":
		if t.tab == tabProfiles && len(t.profList) > 0 {
			p := t.profList[t.profSel]
			if p.Active {
				t.setNotice("cannot delete active profile "+p.Name, true)
			} else {
				t.confirmDel = p.Name
				t.setNotice("delete "+p.Name+"? press y to confirm, any other key to cancel", false)
			}
		} else if t.tab == tabModels && len(t.localModels) > 0 {
			t.promptDeleteModel(t.localModels[t.modelSel])
		}
	case "d", "D":
		if t.tab == tabProfiles && len(t.profList) > 0 {
			p := t.profList[t.profSel]
			if p.Active {
				t.setNotice("cannot delete active profile "+p.Name, true)
			} else {
				t.confirmDel = p.Name
				t.setNotice("delete "+p.Name+"? press y to confirm, any other key to cancel", false)
			}
		} else if t.tab == tabModels && len(t.localModels) > 0 {
			m := t.localModels[t.modelSel]
			if m.CatalogID == "" {
				t.setNotice(m.Dir+" is a local model (press f to download from Hugging Face)", true)
			} else {
				t.pickWeightsAndDownload(ctx, m.CatalogID, "")
			}
		}
	case "f", "F", "+":
		if t.tab == tabModels {
			t.openHFPicker(ctx)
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
	case "c":
		t.mu.Lock()
		active := t.dlCancel != nil
		t.mu.Unlock()
		if !active {
			t.setNotice("no active download", false)
		} else {
			t.cancelDownload()
			t.setNotice("download cancelled", false)
		}
	case "v":
		if t.tab == tabProfiles && len(t.profList) > 0 {
			name := t.profList[t.profSel].Name
			t.runAsync(ctx, "checking "+name, func() (string, error) {
				if err := profiles.Check(t.checker, filepath.Join(t.profDir, name)); err != nil {
					return "", err
				}
				return name + ": config OK", nil
			})
		} else if t.tab == tabModels && len(t.localModels) > 0 {
			m := t.localModels[t.modelSel]
			if m.CatalogID == "" {
				t.setNotice(m.Dir+" is local — no HF manifest to verify", true)
				return false
			}
			t.runAsync(ctx, "verifying "+m.CatalogID, func() (string, error) {
				b, err := models.ResolveBundle(ctx, nil, "", m.CatalogID, "")
				if err != nil {
					return "", err
				}
				res, err := models.VerifyBundle(ctx, b, m.Path)
				if err != nil {
					return "", err
				}
				if !res.OK {
					return "", fmt.Errorf("%s: verification failed (run: faf models verify %s)", m.CatalogID, m.CatalogID)
				}
				return m.CatalogID + ": all files OK", nil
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
		if len(t.localModels) == 0 {
			return
		}
		t.modelSel = min(max(t.modelSel+delta, 0), len(t.localModels)-1)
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

func (t *tui) startPull(parent context.Context, id, weights string) {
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
	t.notice = "downloading " + id + "..."
	t.noticeErr = false
	t.mu.Unlock()

	go func() {
		defer func() {
			cancel()
			t.mu.Lock()
			t.dlCancel = nil
			t.dlActiveID = ""
			t.mu.Unlock()
			t.refresh(parent)
			t.render()
		}()
		b, err := models.ResolveBundle(ctx, nil, "", id, weights)
		if err != nil {
			if errors.Is(err, context.Canceled) {
				t.setNotice("download cancelled", false)
			} else {
				t.setNotice(err.Error(), true)
			}
			return
		}
		var lastDraw time.Time
		err = models.Pull(ctx, b, models.PullOptions{
			RootDir: t.modelsDir,
			Weights: weights,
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
			if errors.Is(err, context.Canceled) {
				t.setNotice("download cancelled", false)
			} else {
				t.setNotice(err.Error(), true)
			}
			return
		}
		t.setNotice("downloaded "+id+" (press n to create a profile)", false)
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
	if t.pathInput {
		if t.pathInputHF {
			footer = "type owner/repo or huggingface.co URL · enter inspect · esc cancel"
		} else {
			footer = "type path to .faf weights or .conf profile · enter create · esc cancel"
		}
	} else if t.pickOpen {
		footer = "↑/↓ select · enter confirm · esc cancel"
	} else {
		switch t.tab {
		case tabProfiles:
			footer = "↑/↓ · enter use · n new · e edit · d/del rm · v chk · s/x/r srv · q quit"
		case tabModels:
			footer = "↑/↓ · d download · f from HF · c cancel · v verify · n prof · x/del rm · q"
		case tabLogs:
			footer = "↑/↓/pgup/pgdn scroll · G follow tail · tab views · q quit"
		}
	}
	writeRow(rows, t.color("90", trunc(footer, cols)))
	t.mu.Unlock()
	_, _ = os.Stdout.WriteString(b.String())
}

func (t *tui) renderBody(cols, maxRows int) []string {
	if t.pathInput {
		if t.pathInputHF {
			return []string{
				"  " + t.color("1;38;2;238;119;152", "Download from Hugging Face:"),
				"  " + t.color("90", "Enter owner/repo or huggingface.co model URL:"),
				"",
				"  > " + t.pathBuf + t.color("38;2;238;119;152", "▏"),
			}
		}
		return []string{
			"  " + t.color("1;38;2;238;119;152", "Create profile from path:"),
			"  " + t.color("90", "Enter path to a .faf weights file or an existing .conf file:"),
			"",
			"  > " + t.pathBuf + t.color("38;2;238;119;152", "▏"),
		}
	}
	if t.pickOpen {
		title := t.pickTitle
		if title == "" {
			title = "Select:"
		}
		out := []string{"  " + t.color("1;38;2;238;119;152", title), ""}
		for i, it := range t.pickItems {
			line := trunc(it.label, cols-4)
			if i == t.pickSel {
				line = t.color("48;2;50;34;48;1", "▸ "+line)
			} else {
				line = "  " + line
			}
			out = append(out, line)
		}
		return out
	}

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
		if t.profErr != "" {
			return []string{"  " + t.color("38;2;245;130;140", t.profErr)}
		}
		if len(t.profList) == 0 {
			installed := 0
			for _, m := range t.localModels {
				if len(m.Weights) > 0 {
					installed++
				}
			}
			lines := []string{"  (no .conf profiles in " + t.profDir + ")"}
			if installed > 0 {
				lines = append(lines, fmt.Sprintf("  Found %d installed model(s) in %s — press n to create a profile.", installed, t.modelsDir))
			} else {
				lines = append(lines, "  Press n to create a profile from a template in "+profiles.SeedDir()+".")
			}
			return lines
		}
		type profRow struct {
			mark, name, model, rest string
			unreadable              bool
		}
		rows := make([]profRow, len(t.profList))
		nameW, modelW := 0, 0
		for i, p := range t.profList {
			if p.Unreadable {
				rows[i] = profRow{
					name:       p.Name,
					unreadable: true,
					rest:       "unreadable — run: sudo chmod 660 " + t.profDir + "/*.conf " + t.profDir + "/.active",
				}
			} else {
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
				m := orDash(p.ModelID)
				rows[i] = profRow{mark: mark, name: p.Name, model: m, rest: fmt.Sprintf("port=%d w=%s", p.Port, w)}
				if n := len([]rune(m)); n > modelW {
					modelW = n
				}
			}
			if n := len([]rune(p.Name)); n > nameW {
				nameW = n
			}
		}
		for i, r := range rows {
			var line string
			if r.unreadable {
				line = fmt.Sprintf("! %-*s  %s", nameW, r.name, t.color("38;2;245;130;140", r.rest))
			} else {
				line = fmt.Sprintf("%s%-*s  %-*s  %s", r.mark, nameW, r.name, modelW, r.model, r.rest)
			}
			if i == t.profSel {
				line = t.color("48;2;50;34;48;1", "▸ "+line)
			} else {
				line = "  " + line
			}
			out = append(out, line)
		}
	case tabModels:
		// Compute dynamic column widths from actual rows so filenames like
		// weights_speedy_ht4.faf 52.03 GiB are never needlessly cropped.
		// ScanLocal already sorts installed/partial models first; suppress
		// "no profile" noise on uninstalled catalog rows.
		type modelRow struct {
			label, status, prof string
			installed           bool
		}
		rows := make([]modelRow, len(t.localModels))
		labelW, statusW := 0, 0
		for i, m := range t.localModels {
			label := m.CatalogID
			if label == "" {
				label = m.Dir + " (local)"
			}
			st := m.StatusLabel()
			installed := len(m.Weights) > 0 || m.HasPartial
			if m.WeightsSize > 0 {
				st += " " + fmtBytes(m.WeightsSize)
			}
			ps := t.linkedProfs[filepath.Clean(m.Path)]
			profInfo := ""
			if len(ps) > 0 {
				profInfo = "→ " + strings.Join(ps, ",")
			} else if len(m.Weights) > 0 {
				profInfo = "no profile"
			}
			rows[i] = modelRow{label: label, status: st, prof: profInfo, installed: installed}
			if n := len([]rune(label)); n > labelW {
				labelW = n
			}
			if n := len([]rune(st)); n > statusW {
				statusW = n
			}
		}
		for i, r := range rows {
			var line string
			if r.prof != "" {
				line = fmt.Sprintf("%-*s  %-*s  %s", labelW, r.label, statusW, r.status, r.prof)
			} else {
				line = fmt.Sprintf("%-*s  %s", labelW, r.label, r.status)
			}
			if i == t.modelSel {
				line = t.color("48;2;50;34;48;1", "▸ "+line)
			} else if !r.installed {
				line = t.color("90", "  "+line)
			} else {
				line = "  " + line
			}
			out = append(out, line)
		}
		if len(t.localModels) > 0 && t.modelSel >= 0 && t.modelSel < len(t.localModels) {
			sel := t.localModels[t.modelSel]
			joined := strings.ToLower(sel.DefaultW + " " + strings.Join(sel.Weights, " ") + " " + sel.CatalogID)
			if entry, ok, _ := models.FindCatalog(sel.CatalogID); ok {
				joined += " " + strings.ToLower(entry.Name+" "+strings.Join(entry.Files, " "))
			}
			isNearNative := strings.Contains(joined, "near_native")
			isSpeedy := strings.Contains(joined, "speedy")
			out = append(out, "")
			if isNearNative {
				out = append(out, t.color("90", "  Heavier pack: Speedy already has near-zero KLD vs baseline, so Near-Native brings little practical gain for the extra RAM and slower decode."))
			} else if isSpeedy {
				out = append(out, t.color("90", "  Recommended pack: near-zero KLD vs baseline — Near-Native brings no practical quality gain for the extra RAM and slower decode."))
			}
			out = append(out, t.color("90", "  Decode tok/s varies with MTP draft acceptance (code/math highest, prose/translation lower)."))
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
			out = append(out, l)
		}
	}
	return out
}

func truncANSI(s string, maxLen int) string {
	if maxLen <= 0 {
		return ""
	}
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
