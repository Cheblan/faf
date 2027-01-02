// Interactive terminal UI for faf (launched by running `faf` with no args in a TTY,
// or explicitly via `faf tui`).
package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
	"unicode/utf8"
	"unsafe"

	"faf/webui/internal/loras"
	"faf/webui/internal/memusage"
	"faf/webui/internal/metrics"
	"faf/webui/internal/models"
	"faf/webui/internal/profiles"
	"faf/webui/internal/supclient"
)

type tabID int

const (
	tabStatus tabID = iota
	tabProfiles
	tabSettings
	tabModels
	tabLoras
	tabLogs
	tabCount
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
	outMu       sync.Mutex
	inEditor    bool
	altScreen   bool
	fatalErr    error
	tab         tabID
	status      *supclient.StatusPayload
	statusErr   string
	snap               metrics.Snapshot
	slotSel            int
	confirmFlushArmed  bool
	confirmFlushSlot   int
	confirmFlushUntil  time.Time
	mem                memusage.Reply
	idleSysBytes uint64
	active       string
	autostart   bool
	profList         []profiles.Summary
	profErr          string
	profLoaded       bool
	profSel          int
	profOffset       int
	settings         settingsState
	loras            loraTabState
	loraInputMode    string
	loraInputBuf     string
	returnToSettings bool
	localModels   []models.LocalModel
	modelUpdates  map[string]models.UpdateItem
	modelUpdBusy  bool
	modelsErr     string
	modelSel    int
	modelOffset int
	linkedProfs map[string][]string
	logs        []string
	logOffset   int
	followLogs  bool
	notice      string
	noticeErr   bool
	busy        bool
	dlCancel     context.CancelFunc
	dlGen        uint64
	dlProgress   models.ProgressEvent
	dlActiveID   string
	dlTargetDir  string
	dlActiveDirs map[string]int
	loraDLWG     sync.WaitGroup
	cols, rows   int

	// Overlays
	pickOpen     bool
	pickTitle    string
	pickItems    []pickerItem
	pickSel      int
	pickOffset   int
	pathInput    bool
	pathInputHF  bool
	pathBuf      string
	confirmDel   string
	confirmModel string // full path to delete
	confirmStop  bool
	fd           int
	term         *termState
	pauseReq     chan struct{}
	pauseAck     chan struct{}
	resumeReq    chan struct{}
	keysDone     chan struct{}
}

func runTUI(parentCtx context.Context, o globalOpts) int {
	if !isTTY(os.Stdin) || !isTTY(os.Stdout) {
		fmt.Fprintln(o.errOut, "faf tui: requires an interactive terminal (stdin and stdout must be TTYs)")
		return 1
	}
	t := &tui{
		socket:     o.socket,
		profDir:    o.profiles,
		modelsDir:  o.modelsDir,
		checker:    o.checker,
		engineURL:  o.engineURL,
		noColor:    os.Getenv("NO_COLOR") != "",
		followLogs: true,
		pauseReq:   make(chan struct{}),
		pauseAck:   make(chan struct{}),
		resumeReq:  make(chan struct{}),
		keysDone:   make(chan struct{}),
		loras:      newLoraTabState(),
	}
	fd := int(os.Stdin.Fd())
	t.fd = fd
	ts, err := makeRaw(fd)
	if err != nil {
		fmt.Fprintf(o.errOut, "faf tui: requires an interactive terminal: %v\n", err)
		return 1
	}
	t.term = ts
	t.altScreen = true
	defer func() {
		t.outMu.Lock()
		t.mu.Lock()
		alt := t.altScreen
		t.altScreen = false
		term := t.term
		t.mu.Unlock()
		if alt {
			_, _ = os.Stdout.WriteString("\x1b[?2004l\x1b[?25h\x1b[?1049l")
		}
		t.outMu.Unlock()
		term.restore()
	}()
	t.outMu.Lock()
	_, _ = os.Stdout.WriteString("\x1b[?1049h\x1b[?25l\x1b[?2004h")
	t.outMu.Unlock()
	t.cols, t.rows = termSize(fd)

	ctx, stop := signal.NotifyContext(parentCtx, syscall.SIGTERM, syscall.SIGHUP)
	defer stop()

	winch := make(chan os.Signal, 1)
	signal.Notify(winch, syscall.SIGWINCH)
	defer signal.Stop(winch)

	keys := make(chan string, 256)
	go readKeys(os.Stdin, keys, t.pauseReq, t.pauseAck, t.resumeReq, t.keysDone)

	t.refresh(ctx)
	t.render()

	tick := time.NewTicker(2 * time.Second)
	defer tick.Stop()
	var refreshing atomic.Bool

	for {
		select {
		case <-ctx.Done():
			t.cancelDownload()
			t.cancelLoraDownload()
			t.loraDLWG.Wait()
			return 0
		case <-winch:
			t.mu.Lock()
			t.cols, t.rows = termSize(fd)
			t.mu.Unlock()
			t.render()
		case <-tick.C:
			if refreshing.CompareAndSwap(false, true) {
				go func() {
					defer refreshing.Store(false)
					t.refresh(ctx)
					t.render()
				}()
			}
		case <-t.keysDone:
			t.cancelDownload()
			t.cancelLoraDownload()
			t.loraDLWG.Wait()
			return 0
		case k := <-keys:
			if t.handleKey(ctx, k) {
				t.cancelDownload()
				t.cancelLoraDownload()
				t.loraDLWG.Wait()
				t.mu.Lock()
				ferr := t.fatalErr
				t.mu.Unlock()
				if ferr != nil {
					fmt.Fprintf(o.errOut, "faf tui: %v\n", ferr)
					return 1
				}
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

const maxPasteBytes = 64 * 1024

var (
	pasteStartSeq = []byte("\x1b[200~")
	pasteEndSeq   = []byte("\x1b[201~")
)

type keyParser struct {
	pending  []byte
	inPaste  bool
	pasteBuf []byte
}

func (p *keyParser) hasPending() bool {
	return len(p.pending) > 0 && !p.inPaste
}

// feed parses chunk as a stream of escape sequences, UTF-8 runes, and
// bracketed paste blocks (\x1b[200~...\x1b[201~). When flush is true, any
// trailing lone ESC or incomplete sequence is flushed immediately.
func (p *keyParser) feed(chunk []byte, flush bool) []string {
	if len(chunk) > 0 {
		p.pending = append(p.pending, chunk...)
	}
	var out []string
	for len(p.pending) > 0 {
		if p.inPaste {
			idx := bytes.Index(p.pending, pasteEndSeq)
			if idx >= 0 {
				chunk := p.pending[:idx]
				if rem := maxPasteBytes - len(p.pasteBuf); rem > 0 {
					if len(chunk) > rem {
						chunk = chunk[:rem]
					}
					p.pasteBuf = append(p.pasteBuf, chunk...)
				}
				out = append(out, "paste:"+string(p.pasteBuf))
				p.pasteBuf = nil
				p.inPaste = false
				p.pending = p.pending[idx+len(pasteEndSeq):]
				continue
			}
			// Keep at most len(pasteEndSeq)-1 tail bytes in pending in case the
			// closing marker splits across reads. On overflow, cap pasteBuf and
			// discard excess bytes while staying in paste mode until \x1b[201~.
			keep := len(pasteEndSeq) - 1
			if len(p.pending) > keep {
				chunk := p.pending[:len(p.pending)-keep]
				if rem := maxPasteBytes - len(p.pasteBuf); rem > 0 {
					if len(chunk) > rem {
						chunk = chunk[:rem]
					}
					p.pasteBuf = append(p.pasteBuf, chunk...)
				}
				p.pending = append([]byte(nil), p.pending[len(p.pending)-keep:]...)
			}
			if flush && len(p.pending) > 0 {
				chunk := p.pending
				if rem := maxPasteBytes - len(p.pasteBuf); rem > 0 {
					if len(chunk) > rem {
						chunk = chunk[:rem]
					}
					p.pasteBuf = append(p.pasteBuf, chunk...)
				}
				out = append(out, "paste:"+string(p.pasteBuf))
				p.pasteBuf = nil
				p.pending = nil
				p.inPaste = false
			}
			break
		}

		b := p.pending[0]
		if b == 0x1b {
			if len(p.pending) == 1 {
				if flush {
					out = append(out, "esc")
					p.pending = nil
				}
				break
			}
			next := p.pending[1]
			if next == '[' {
				if bytes.HasPrefix(p.pending, pasteStartSeq) {
					p.inPaste = true
					p.pasteBuf = nil
					p.pending = p.pending[len(pasteStartSeq):]
					continue
				}
				if len(p.pending) < len(pasteStartSeq) && bytes.HasPrefix(pasteStartSeq, p.pending) && !flush {
					break
				}
				// Find CSI final byte (0x40..0x7E).
				end := -1
				for i := 2; i < len(p.pending); i++ {
					c := p.pending[i]
					if c >= 0x40 && c <= 0x7e {
						end = i
						break
					}
					if c < 0x20 || c > 0x3f {
						// Invalid CSI byte; treat ESC separately.
						end = -2
						break
					}
				}
				if end == -1 {
					if !flush {
						break
					}
					out = append(out, "esc")
					p.pending = p.pending[1:]
					continue
				}
				if end == -2 {
					out = append(out, "esc")
					p.pending = p.pending[1:]
					continue
				}
				seq := string(p.pending[:end+1])
				p.pending = p.pending[end+1:]
				switch seq {
				case "\x1b[A":
					out = append(out, "up")
				case "\x1b[B":
					out = append(out, "down")
				case "\x1b[C":
					out = append(out, "right")
				case "\x1b[D":
					out = append(out, "left")
				case "\x1b[Z":
					out = append(out, "btab")
				case "\x1b[5~":
					out = append(out, "pgup")
				case "\x1b[6~":
					out = append(out, "pgdn")
				case "\x1b[3~":
					out = append(out, "del")
				case "\x1b[1~", "\x1b[H":
					out = append(out, "home")
				case "\x1b[4~", "\x1b[F":
					out = append(out, "end")
				}
				continue
			}
			if next == 'O' {
				if len(p.pending) < 3 {
					if !flush {
						break
					}
					out = append(out, "esc")
					p.pending = p.pending[1:]
					continue
				}
				seq := string(p.pending[:3])
				p.pending = p.pending[3:]
				switch seq {
				case "\x1bOA":
					out = append(out, "up")
				case "\x1bOB":
					out = append(out, "down")
				case "\x1bOC":
					out = append(out, "right")
				case "\x1bOD":
					out = append(out, "left")
				case "\x1bOH":
					out = append(out, "home")
				case "\x1bOF":
					out = append(out, "end")
				}
				continue
			}
			// Alt+key: consume the following byte/rune so Alt+q/Alt+x don't
			// leak as a hotkey after closing an overlay.
			if next == 0x1b {
				out = append(out, "esc")
				p.pending = p.pending[1:]
				continue
			}
			if !utf8.FullRune(p.pending[1:]) && len(p.pending[1:]) < utf8.UTFMax && !flush {
				return out
			}
			_, size := utf8.DecodeRune(p.pending[1:])
			p.pending = p.pending[1+size:]
			continue
		}

		switch b {
		case '\r':
			if len(p.pending) >= 2 && p.pending[1] == '\n' {
				p.pending = p.pending[2:]
			} else {
				p.pending = p.pending[1:]
			}
			out = append(out, "enter")
		case '\n':
			p.pending = p.pending[1:]
			out = append(out, "enter")
		case '\t':
			p.pending = p.pending[1:]
			out = append(out, "tab")
		case 0x7f, 0x08:
			p.pending = p.pending[1:]
			out = append(out, "backspace")
		case 0x03:
			p.pending = p.pending[1:]
			out = append(out, "ctrl-c")
		default:
			if !utf8.FullRune(p.pending) && len(p.pending) < utf8.UTFMax && !flush {
				// Wait for the rest of a multi-byte UTF-8 sequence.
				return out
			}
			r, size := utf8.DecodeRune(p.pending)
			p.pending = p.pending[size:]
			if r == utf8.RuneError && size == 1 {
				continue
			}
			if r >= 32 && r != 127 {
				out = append(out, string(r))
			}
		}
	}
	if len(p.pending) == 0 {
		p.pending = nil
	} else if cap(p.pending) > 4096 && len(p.pending) < 128 {
		p.pending = append([]byte(nil), p.pending...)
	}
	return out
}

func readKeys(f *os.File, ch chan<- string, pauseReq <-chan struct{}, pauseAck chan<- struct{}, resumeReq <-chan struct{}, done chan<- struct{}) {
	defer close(done)
	buf := make([]byte, 4096)
	pfd := pollFD{fd: int32(f.Fd()), events: 1 /* POLLIN */}
	var parser keyParser
	sendKey := func(k string) {
		for {
			select {
			case ch <- k:
				return
			case <-pauseReq:
				pauseAck <- struct{}{}
				<-resumeReq
			}
		}
	}
	for {
		select {
		case <-pauseReq:
			pauseAck <- struct{}{}
			<-resumeReq
			continue
		default:
		}
		timeout := int64(50)
		if parser.hasPending() {
			timeout = 25
		}
		nready, _, errno := syscall.Syscall(syscall.SYS_POLL, uintptr(unsafe.Pointer(&pfd)), 1, uintptr(timeout))
		if errno == syscall.EINTR {
			continue
		}
		select {
		case <-pauseReq:
			pauseAck <- struct{}{}
			<-resumeReq
			continue
		default:
		}
		if nready == 0 {
			if parser.hasPending() {
				for _, k := range parser.feed(nil, true) {
					sendKey(k)
				}
			}
			continue
		}
		n, err := f.Read(buf)
		if err != nil || n == 0 {
			select {
			case ch <- "q":
			default:
			}
			return
		}
		for _, k := range parser.feed(buf[:n], false) {
			sendKey(k)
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
		t.dlGen++
		t.dlActiveID = ""
		t.dlTargetDir = ""
	}
	t.mu.Unlock()
}

func (t *tui) dirBusyLocked(cleanPath string) bool {
	return (t.dlTargetDir != "" && t.dlTargetDir == cleanPath) || t.dlActiveDirs[cleanPath] > 0
}

func (t *tui) incActiveDirLocked(dir string) {
	if dir == "" {
		return
	}
	if t.dlActiveDirs == nil {
		t.dlActiveDirs = make(map[string]int)
	}
	t.dlActiveDirs[dir]++
}

func (t *tui) decActiveDirLocked(dir string) {
	if dir == "" {
		return
	}
	if t.dlActiveDirs[dir] <= 1 {
		delete(t.dlActiveDirs, dir)
	} else {
		t.dlActiveDirs[dir]--
	}
}

func (t *tui) maxLogOffsetLocked() int {
	rows := t.rows
	if rows < 12 {
		rows = 24
	}
	logRows := max(1, rows-6)
	return max(0, len(t.logs)-logRows)
}

func (t *tui) refresh(ctx context.Context) {
	sup := supclient.New(t.socket)
	st, serr := sup.Status(ctx)
	snap := metrics.Fetch(ctx, t.url(), 1500*time.Millisecond)
	list, perr := profiles.ListE(t.profDir)
	active := profiles.Active(t.profDir)
	state, _ := profiles.ReadState(t.profDir)
	local, lerr := models.ScanLocalE(t.modelsDir)

	linked := make(map[string][]string)
	for _, p := range list {
		if p.Weights != "" {
			d := filepath.Clean(filepath.Dir(resolveWeightsPath(p.Weights, t.modelsDir)))
			linked[d] = append(linked[d], p.Name)
		}
	}

	var logs []string
	if serr == nil {
		logs, _ = sup.Logs(ctx, 300)
	}
	hostMem := memusage.ReadHostMemory()
	running := st != nil && (st.Status == "running" || st.Status == "starting" || st.Running)
	var engMem *memusage.EngineMemory
	if running || snap.Reachable {
		running = true
		engMem = memusage.FetchEngine(ctx, t.url(), 1500*time.Millisecond)
	}
	snaps := memusage.LoadCache(t.profDir)
	if engMem != nil && active != "" && engMem.WeightsBytes > 0 {
		clean := memusage.CleanSnapshot(engMem)
		if !memusage.StructEqual(snaps[active], &clean) {
			snaps[active] = &clean
			_ = memusage.SaveCache(t.profDir, snaps)
		}
	}
	margin := memusage.DefaultRAMMarginGiB * memusage.GiB
	fileSizes := make(map[string]memusage.ProfileFileSizes, len(list))
	for _, p := range list {
		if p.Unreadable {
			continue
		}
		var fs memusage.ProfileFileSizes
		if data, err := os.ReadFile(filepath.Join(t.profDir, p.Name+".conf")); err == nil {
			vals := profiles.ParseConf(string(data), nil)
			if p.Name == active {
				if raw := strings.TrimSpace(vals["prompt-cache-ram-margin-gib"]); raw != "" {
					if m, err := strconv.ParseUint(raw, 10, 64); err == nil {
						margin = m * memusage.GiB
					}
				}
			}
			w := resolveWeightsPath(vals["weights"], t.modelsDir)
			fs.WeightsBytes = memusage.StatFileBytes(w)
			fs.VisionBytes = memusage.ResolveVisionBytes(vals["vision"], w)
			if ld := strings.TrimSpace(vals["lora"]); ld != "" && !strings.EqualFold(ld, "off") {
				fs.LoraBytes = memusage.LoraBF16Bytes(filepath.Join(memusage.ExpandHome(ld), "adapter_model.safetensors"))
			}
			if ng := memusage.ExpandHome(vals["ngram"]); ng != "" {
				fs.NgramBytes = memusage.StatFileBytes(ng)
			}
		}
		if fs.WeightsBytes > 0 || fs.VisionBytes > 0 || fs.LoraBytes > 0 || fs.NgramBytes > 0 {
			fileSizes[p.Name] = fs
		}
	}
	memRep := memusage.ComputeReply(hostMem, running, engMem, margin)
	memRep.Snapshots = snaps
	memRep.FileSizes = fileSizes

	t.mu.Lock()
	t.status = st
	if serr != nil {
		t.statusErr = serr.Error()
	} else {
		t.statusErr = ""
	}
	t.snap = snap
	t.mem = memRep
	if !(memRep.EngineRunning && memRep.Engine == nil) && memRep.SystemOtherBytes > 0 {
		t.idleSysBytes = memRep.SystemOtherBytes
	}
	t.profList = list
	if perr != nil {
		if errors.Is(perr, os.ErrPermission) {
			t.profErr = fmt.Sprintf("permission denied on %s — run: sudo usermod -aG faf $USER && newgrp faf", t.profDir)
		} else {
			t.profErr = perr.Error()
		}
	} else {
		t.profErr = ""
		t.profLoaded = true
	}
	t.active = active
	t.autostart = state.AutostartOnBoot
	t.localModels = local
	if lerr != nil {
		if errors.Is(lerr, os.ErrPermission) || errors.Is(lerr, syscall.EACCES) || errors.Is(lerr, syscall.EPERM) {
			t.modelsErr = fmt.Sprintf("permission denied reading %s", t.modelsDir)
		} else if errors.Is(lerr, os.ErrNotExist) {
			t.modelsErr = fmt.Sprintf("models directory %s does not exist", t.modelsDir)
		} else {
			t.modelsErr = lerr.Error()
		}
	} else {
		t.modelsErr = ""
	}
	t.linkedProfs = linked
	if len(list) == 0 {
		t.profSel = 0
	} else if t.profSel >= len(list) {
		t.profSel = len(list) - 1
	} else if t.profSel < 0 {
		t.profSel = 0
	}
	if len(local) == 0 {
		t.modelSel = 0
	} else if t.modelSel >= len(local) {
		t.modelSel = len(local) - 1
	} else if t.modelSel < 0 {
		t.modelSel = 0
	}
	if logs != nil {
		t.logs = logs
		if t.followLogs {
			t.logOffset = 0
		} else if maxOff := t.maxLogOffsetLocked(); t.logOffset > maxOff {
			t.logOffset = maxOff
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
	t.mu.Lock()
	local := append([]models.LocalModel(nil), t.localModels...)
	t.mu.Unlock()
	var items []pickerItem
	for _, m := range local {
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
	t.mu.Lock()
	t.pickTitle = "Create new profile from:"
	t.pickItems = items
	t.pickSel = 0
	t.pickOffset = 0
	t.pickOpen = true
	t.mu.Unlock()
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
		t.pickOffset = 0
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
		urlRev := ""
		if strings.HasPrefix(ref, "https://") || strings.HasPrefix(ref, "http://") {
			r, rev, f, err := models.ParseHFURL(ref)
			if err != nil {
				return "", err
			}
			repo = r
			urlRev = rev
			if preselected == "" && f != "" && strings.HasSuffix(f, ".faf") && !strings.Contains(f, "/") {
				preselected = f
			}
		} else if entry, ok, _ := models.FindCatalog(ref); ok {
			repo = entry.Repo
		}
		if preselected != "" {
			if !t.startPull(ctx, ref, preselected, false, "") {
				return "", errors.New("a download is already running (press c to cancel)")
			}
			return "downloading " + ref + " (" + preselected + ")", nil
		}
		info, err := models.ResolveRepoRef(ctx, nil, "", repo, urlRev)
		if err != nil {
			return "", err
		}
		wfiles := models.ListWeightFiles(info)
		if len(wfiles) == 0 {
			return "", fmt.Errorf("no .faf weights files found in %s", repo)
		}
		if len(wfiles) == 1 {
			if !t.startPull(ctx, ref, wfiles[0].RFilename, false, "") {
				return "", errors.New("a download is already running (press c to cancel)")
			}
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
		t.pickOffset = 0
		t.pickOpen = true
		t.mu.Unlock()
		return fmt.Sprintf("%d weight file(s) available", len(wfiles)), nil
	})
}

func (t *tui) chmodHint() string {
	return fmt.Sprintf("sudo chmod 660 %s/*.conf %s/.active %s/.active.conf", t.profDir, t.profDir, t.profDir)
}

func (t *tui) promptDeleteModel(m models.LocalModel) {
	if _, err := os.Stat(m.Path); err != nil {
		t.setNotice(m.Dir+" is not on disk", false)
		return
	}
	cleanPath := filepath.Clean(m.Path)
	t.mu.Lock()
	if (t.dlActiveID != "" && t.dlActiveID == m.CatalogID) || t.dirBusyLocked(cleanPath) {
		t.notice = "cancel the active download first (press c)"
		t.noticeErr = true
		t.mu.Unlock()
		return
	}
	if err := checkModelDirDeleteSafe(t.profDir, t.modelsDir, cleanPath); err != nil {
		t.notice = err.Error()
		t.noticeErr = true
		t.mu.Unlock()
		return
	}
	detail := m.StatusLabel()
	if m.WeightsSize > 0 {
		detail += " " + fmtBytes(m.WeightsSize)
	}
	t.confirmModel = m.Path
	t.notice = fmt.Sprintf("delete %s (%s)? press y to confirm, any other key to cancel", m.Path, detail)
	t.noticeErr = false
	t.mu.Unlock()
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
		return "created profile " + name + " (switch to 2:Profiles to edit/activate)", nil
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
	absIfSet := func(p string) string {
		if p == "" {
			return ""
		}
		if a, err := filepath.Abs(p); err == nil {
			return a
		}
		return p
	}
	weightsPath := absIfSet(filepath.Join(m.Path, m.DefaultW))
	ngramPath := absIfSet(m.NgramPath)
	tokPath := absIfSet(m.TokPath)
	t.runAsync(ctx, "creating profile "+rawName, func() (string, error) {
		name, err := profiles.CreateForModel(t.profDir, profiles.SeedDir(), rawName, rawName, weightsPath, ngramPath, tokPath)
		if err != nil {
			// If base name exists, append timestamp suffix so creating another variant works.
			alt := fmt.Sprintf("%s-%d", rawName, time.Now().Unix()%10000)
			name, err = profiles.CreateForModel(t.profDir, profiles.SeedDir(), alt, rawName, weightsPath, ngramPath, tokPath)
			if err != nil {
				return "", err
			}
		}
		return "created profile " + name + " (switch to 2:Profiles to edit/activate)", nil
	})
}

func (t *tui) editSelectedProfile(ctx context.Context) {
	t.mu.Lock()
	if len(t.profList) == 0 || t.profSel < 0 || t.profSel >= len(t.profList) {
		t.mu.Unlock()
		return
	}
	name := t.profList[t.profSel].Name
	t.mu.Unlock()
	t.editProfileByName(ctx, name)
}

func (t *tui) editProfileByName(ctx context.Context, name string) bool {
	t.mu.Lock()
	var (
		unreadable bool
		found      bool
	)
	for _, row := range t.profList {
		if row.Name == name {
			unreadable = row.Unreadable
			found = true
			break
		}
	}
	t.mu.Unlock()
	if !found {
		t.setNotice(fmt.Sprintf("profile %s not found in list", name), true)
		return false
	}
	if unreadable {
		t.setNotice(name+" unreadable — run: "+t.chmodHint(), true)
		return false
	}
	confPath := filepath.Join(t.profDir, name)
	editor := resolveEditor()
	if editor == "" {
		t.setNotice("no editor found (install nano or set $EDITOR)", true)
		return false
	}
	cmd, err := editorCommand(editor, confPath)
	if err != nil {
		t.setNotice("editor error: "+err.Error(), true)
		return false
	}

	// Pause key reader cleanly via handshake before leaving alt screen so editor gets all input.
	t.mu.Lock()
	t.inEditor = true
	t.mu.Unlock()
	paused := false
	if t.pauseReq != nil {
		select {
		case t.pauseReq <- struct{}{}:
			select {
			case <-t.pauseAck:
				paused = true
			case <-t.keysDone:
			}
		case <-t.keysDone:
		}
	}
	t.outMu.Lock()
	_, _ = os.Stdout.WriteString("\x1b[?2004l\x1b[?25h\x1b[?1049l")
	t.outMu.Unlock()
	t.mu.Lock()
	oldTerm := t.term
	t.altScreen = false
	t.mu.Unlock()
	oldTerm.restore()

	cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
	err = cmd.Run()

	// Re-enter raw alt screen only if raw mode was successfully restored.
	ts, rerr := makeRaw(t.fd)
	if rerr != nil {
		msg := "failed to restore raw terminal mode: " + rerr.Error()
		if err != nil {
			msg += " (editor error: " + err.Error() + ")"
		}
		t.mu.Lock()
		t.fatalErr = errors.New(msg)
		t.mu.Unlock()
		return false
	}
	t.outMu.Lock()
	_, _ = os.Stdout.WriteString("\x1b[?1049h\x1b[?25l\x1b[?2004h")
	t.outMu.Unlock()
	cols, rows := termSize(t.fd)
	t.mu.Lock()
	t.term = ts
	t.altScreen = true
	t.cols, t.rows = cols, rows
	t.inEditor = false
	t.mu.Unlock()
	if paused {
		select {
		case t.resumeReq <- struct{}{}:
		case <-t.keysDone:
		}
	}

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
	return true
}

func (t *tui) handleKey(ctx context.Context, k string) bool {
	t.mu.Lock()
	if t.confirmStop {
		t.confirmStop = false
		if k == "y" || k == "Y" {
			t.mu.Unlock()
			t.runAsync(ctx, "stopping engine", func() (string, error) {
				_, err := supclient.New(t.socket).Stop(ctx)
				return "engine stopped", err
			})
		} else {
			t.notice = "stop cancelled"
			t.noticeErr = false
			t.mu.Unlock()
		}
		return false
	}

	if t.confirmModel != "" {
		target := t.confirmModel
		t.confirmModel = ""
		if k == "y" || k == "Y" {
			clean := filepath.Clean(target)
			if t.dirBusyLocked(clean) {
				t.notice = "cancel the active download first (press c)"
				t.noticeErr = true
				t.mu.Unlock()
				return false
			}
			t.mu.Unlock()
			t.runAsync(ctx, "deleting "+filepath.Base(target), func() (string, error) {
				root := filepath.Clean(t.modelsDir)
				absRoot, rerr := filepath.Abs(root)
				if rerr != nil {
					return "", rerr
				}
				cleanTarget, terr := filepath.Abs(target)
				if terr != nil {
					return "", terr
				}
				if cleanTarget == absRoot || !strings.HasPrefix(cleanTarget, absRoot+string(filepath.Separator)) {
					return "", fmt.Errorf("refusing to delete path outside %s", root)
				}
				t.mu.Lock()
				downloading := t.dirBusyLocked(filepath.Clean(target))
				t.mu.Unlock()
				if downloading {
					return "", errors.New("cancel the active download first (press c)")
				}
				if err := checkModelDirDeleteSafe(t.profDir, t.modelsDir, cleanTarget); err != nil {
					return "", err
				}
				if err := os.RemoveAll(cleanTarget); err != nil {
					return "", err
				}
				return "deleted " + filepath.Base(cleanTarget), nil
			})
		} else {
			t.notice = "delete cancelled"
			t.noticeErr = false
			t.mu.Unlock()
		}
		return false
	}

	if t.confirmDel != "" {
		name := t.confirmDel
		t.confirmDel = ""
		if k == "y" || k == "Y" {
			t.mu.Unlock()
			t.runAsync(ctx, "deleting "+name, func() (string, error) {
				if err := profiles.Delete(t.profDir, name); err != nil {
					return "", err
				}
				t.mu.Lock()
				if t.settings.profileName == name {
					t.settings = settingsState{}
				}
				t.mu.Unlock()
				return "deleted " + name, nil
			})
		} else {
			t.notice = "delete cancelled"
			t.noticeErr = false
			t.mu.Unlock()
		}
		return false
	}

	if t.pathInput {
		switch {
		case k == "esc", k == "ctrl-c":
			t.pathInput = false
			t.pathInputHF = false
			t.pathBuf = ""
			t.mu.Unlock()
		case k == "backspace":
			if r := []rune(t.pathBuf); len(r) > 0 {
				t.pathBuf = string(r[:len(r)-1])
			}
			t.mu.Unlock()
		case k == "enter":
			raw := strings.TrimSpace(t.pathBuf)
			isHF := t.pathInputHF
			t.pathInput = false
			t.pathInputHF = false
			t.pathBuf = ""
			t.mu.Unlock()
			if raw == "" {
				return false
			}
			if isHF {
				t.pickWeightsAndDownload(ctx, raw, "")
			} else {
				t.createProfileFromPath(ctx, raw)
			}
		case strings.HasPrefix(k, "paste:"):
			t.pathBuf += filterPasteText(k[len("paste:"):])
			t.mu.Unlock()
		default:
			if r, size := utf8.DecodeRuneInString(k); size == len(k) && r >= 32 && r != 127 {
				t.pathBuf += k
			}
			t.mu.Unlock()
		}
		return false
	}

	if t.pickOpen {
		switch k {
		case "esc", "q", "ctrl-c":
			t.pickOpen = false
			t.mu.Unlock()
		case "up", "k":
			if len(t.pickItems) > 0 {
				t.pickSel = max(0, t.pickSel-1)
			}
			t.mu.Unlock()
		case "down", "j":
			if len(t.pickItems) > 0 {
				t.pickSel = min(len(t.pickItems)-1, t.pickSel+1)
			}
			t.mu.Unlock()
		case "enter":
			if len(t.pickItems) == 0 || t.pickSel < 0 || t.pickSel >= len(t.pickItems) {
				t.pickOpen = false
				t.mu.Unlock()
				return false
			}
			item := t.pickItems[t.pickSel]
			t.pickOpen = false
			switch item.kind {
			case "custom":
				t.pathInput = true
				t.pathInputHF = false
				t.pathBuf = ""
				t.mu.Unlock()
			case "hf-custom":
				t.pathInput = true
				t.pathInputHF = true
				t.pathBuf = ""
				t.mu.Unlock()
			case "hf-repo":
				t.mu.Unlock()
				t.pickWeightsAndDownload(ctx, item.repo, "")
			case "hf-weight":
				t.mu.Unlock()
				t.startPull(ctx, item.repo, item.weights, false, "")
			case "model":
				t.mu.Unlock()
				t.createProfileFromModel(ctx, item.model)
			default:
				t.mu.Unlock()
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
					return "created profile " + name + " (switch to 2:Profiles to edit/activate)", nil
				})
			}
		default:
			t.mu.Unlock()
		}
		return false
	}

	// Snapshot active tab, input/overlay flags, and currently selected rows under lock.
	tab := t.tab
	inTextInput := (tab == tabSettings && (t.settings.editing || t.settings.filtering)) ||
		(tab == tabLoras && t.loraInputMode != "")
	inSubInput := inTextInput || (tab == tabLoras && t.loras.confirmDel != "")
	hasOverlay := t.confirmStop || t.confirmModel != "" || t.confirmDel != "" || t.pathInput || t.pickOpen

	if t.confirmFlushArmed && (tab != tabStatus || k != "f" || time.Now().After(t.confirmFlushUntil)) {
		t.confirmFlushArmed = false
		if strings.HasPrefix(t.notice, "press f again ") {
			t.notice = ""
			t.noticeErr = false
		}
	}

	// Ignore bracketed paste outside text inputs so pasted URLs/paths never trigger hotkeys.
	if strings.HasPrefix(k, "paste:") && !inTextInput {
		t.mu.Unlock()
		return false
	}

	rows := t.rows
	var (
		selProf  profiles.Summary
		hasProf  bool
		selModel models.LocalModel
		hasModel bool
	)
	if len(t.profList) > 0 && t.profSel >= 0 && t.profSel < len(t.profList) {
		selProf = t.profList[t.profSel]
		hasProf = true
	}
	if len(t.localModels) > 0 && t.modelSel >= 0 && t.modelSel < len(t.localModels) {
		selModel = t.localModels[t.modelSel]
		hasModel = true
	}
	t.mu.Unlock()

	if hasOverlay {
		// Fall through to existing overlay handling.
	} else if !inSubInput {
		switch k {
		case "1":
			t.mu.Lock()
			t.tab = tabStatus
			t.returnToSettings = false
			t.mu.Unlock()
			return false
		case "2":
			t.mu.Lock()
			t.tab = tabProfiles
			t.returnToSettings = false
			t.mu.Unlock()
			return false
		case "3":
			t.mu.Lock()
			t.tab = tabSettings
			t.returnToSettings = false
			t.mu.Unlock()
			t.ensureSettingsLoaded("")
			return false
		case "4":
			t.mu.Lock()
			t.tab = tabModels
			t.returnToSettings = false
			t.mu.Unlock()
			return false
		case "5":
			t.mu.Lock()
			if t.tab != tabLoras {
				t.returnToSettings = false
			}
			t.tab = tabLoras
			t.mu.Unlock()
			go func() {
				t.refreshLoras(ctx)
				t.render()
			}()
			return false
		case "6":
			t.mu.Lock()
			t.tab = tabLogs
			t.returnToSettings = false
			t.mu.Unlock()
			return false
		case "tab":
			t.mu.Lock()
			next := (t.tab + 1) % tabCount
			t.tab = next
			t.returnToSettings = false
			t.mu.Unlock()
			if next == tabSettings {
				t.ensureSettingsLoaded("")
			} else if next == tabLoras {
				go func() {
					t.refreshLoras(ctx)
					t.render()
				}()
			}
			return false
		case "btab":
			t.mu.Lock()
			next := (t.tab + tabCount - 1) % tabCount
			t.tab = next
			t.returnToSettings = false
			t.mu.Unlock()
			if next == tabSettings {
				t.ensureSettingsLoaded("")
			} else if next == tabLoras {
				go func() {
					t.refreshLoras(ctx)
					t.render()
				}()
			}
			return false
		}
		if tab == tabSettings {
			return t.handleSettingsKey(ctx, k)
		}
		if tab == tabLoras {
			return t.handleLorasKey(ctx, k)
		}
		if tab == tabProfiles && k == "S" && hasProf {
			t.openSettingsForProfile(selProf.Name)
			return false
		}
	} else {
		if tab == tabSettings {
			return t.handleSettingsKey(ctx, k)
		}
		if tab == tabLoras {
			return t.handleLorasKey(ctx, k)
		}
	}

	switch k {
	case "q", "Q", "ctrl-c":
		return true
	case "s":
		if tab == tabStatus || tab == tabProfiles {
			t.runAsync(ctx, "starting engine", func() (string, error) {
				sup := supclient.New(t.socket)
				if err := syncActiveConfForLifecycle(ctx, sup, t.profDir, t.checker, "start"); err != nil {
					return "", err
				}
				_, err := sup.Start(ctx)
				return "engine start requested", err
			})
		}
	case "X":
		if tab == tabStatus || tab == tabProfiles {
			t.mu.Lock()
			t.confirmStop = true
			t.notice = "stop engine? press y to confirm, any other key to cancel"
			t.noticeErr = false
			t.mu.Unlock()
		}
	case "x":
		switch tab {
		case tabProfiles:
			if hasProf {
				if selProf.Active {
					t.setNotice("cannot delete active profile "+selProf.Name, true)
				} else {
					t.mu.Lock()
					t.confirmDel = selProf.Name
					t.notice = "delete " + selProf.Name + "? press y to confirm, any other key to cancel"
					t.noticeErr = false
					t.mu.Unlock()
				}
			}
		case tabModels:
			if hasModel {
				t.promptDeleteModel(selModel)
			}
		case tabStatus:
			t.setNotice("press X (Shift+x) to stop engine", false)
		}
	case "r":
		if tab == tabStatus || tab == tabProfiles {
			t.runAsync(ctx, "restarting engine", func() (string, error) {
				sup := supclient.New(t.socket)
				if err := syncActiveConfForLifecycle(ctx, sup, t.profDir, t.checker, "restart"); err != nil {
					return "", err
				}
				return "engine restarted", sup.Restart(ctx)
			})
		}
	case "a":
		if tab == tabStatus {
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
		}
	case "up", "k":
		t.move(-1)
	case "down", "j":
		t.move(1)
	case "pgup":
		if tab == tabLogs {
			t.mu.Lock()
			t.followLogs = false
			t.logOffset = min(t.logOffset+max(1, rows-9), t.maxLogOffsetLocked())
			t.mu.Unlock()
		}
	case "pgdn":
		if tab == tabLogs {
			t.mu.Lock()
			t.logOffset -= max(1, rows-9)
			if t.logOffset <= 0 {
				t.logOffset = 0
				t.followLogs = true
			}
			t.mu.Unlock()
		}
	case "G":
		if tab == tabLogs {
			t.mu.Lock()
			t.logOffset = 0
			t.followLogs = true
			t.mu.Unlock()
		}
	case "n":
		if tab == tabProfiles {
			t.openNewProfilePicker()
		} else if tab == tabModels && hasModel {
			t.createProfileFromModel(ctx, selModel)
		}
	case "e":
		if tab == tabProfiles && hasProf {
			t.editSelectedProfile(ctx)
			t.mu.Lock()
			fatal := t.fatalErr != nil
			t.mu.Unlock()
			if fatal {
				return true
			}
		}
	case "del":
		if tab == tabProfiles && hasProf {
			if selProf.Active {
				t.setNotice("cannot delete active profile "+selProf.Name, true)
			} else {
				t.mu.Lock()
				t.confirmDel = selProf.Name
				t.notice = "delete " + selProf.Name + "? press y to confirm, any other key to cancel"
				t.noticeErr = false
				t.mu.Unlock()
			}
		} else if tab == tabModels && hasModel {
			t.promptDeleteModel(selModel)
		}
	case "d", "D":
		if tab == tabModels && hasModel {
			if selModel.CatalogID == "" {
				t.setNotice(selModel.Dir+" is a local model (press f to download from Hugging Face)", true)
			} else {
				t.pickWeightsAndDownload(ctx, selModel.CatalogID, "")
			}
		}
	case "f", "F", "+":
		if tab == tabModels {
			t.openHFPicker(ctx)
		} else if tab == tabStatus && k == "f" {
			t.mu.Lock()
			var slots []metrics.SlotState
			if t.snap.Health != nil {
				slots = t.snap.Health.SlotStates
			}
			sel := t.slotSel
			if sel < 0 {
				sel = 0
			}
			if sel >= len(slots) && len(slots) > 0 {
				sel = len(slots) - 1
			}
			armed := t.confirmFlushArmed && t.confirmFlushSlot == sel && time.Now().Before(t.confirmFlushUntil)
			if len(slots) == 0 {
				t.confirmFlushArmed = false
				t.mu.Unlock()
				t.setNotice("no live slots reported by engine", false)
			} else if slots[sel].Busy || slots[sel].Request != 0 {
				t.confirmFlushArmed = false
				t.mu.Unlock()
				t.setNotice(fmt.Sprintf("slot %d is busy", sel), true)
			} else if slots[sel].LiveTokens <= 0 {
				t.confirmFlushArmed = false
				t.mu.Unlock()
				t.setNotice(fmt.Sprintf("slot %d is already empty", sel), false)
			} else if !armed {
				t.confirmFlushArmed = true
				t.confirmFlushSlot = sel
				t.confirmFlushUntil = time.Now().Add(4 * time.Second)
				t.notice = fmt.Sprintf("press f again within 4s to flush slot %d (any other key cancels)", sel)
				t.noticeErr = false
				t.mu.Unlock()
			} else {
				t.confirmFlushArmed = false
				t.mu.Unlock()
				idx := sel
				url := t.url()
				t.runAsync(ctx, fmt.Sprintf("flushing slot %d", idx), func() (string, error) {
					if err := metrics.FlushSlot(ctx, url, idx, 2*time.Second); err != nil {
						return "", err
					}
					return fmt.Sprintf("flushed slot %d", idx), nil
				})
			}
		}
	case "u":
		if tab == tabModels {
			t.startModelUpdateCheck(ctx)
		}
	case "U":
		if tab == tabModels && hasModel {
			key := filepath.Clean(selModel.Path)
			t.mu.Lock()
			u, ok := t.modelUpdates[key]
			t.mu.Unlock()
			if !ok || !u.UpdateAvailable {
				t.setNotice("no update detected for "+selModel.Dir+" (press u to check)", false)
			} else {
				ref := u.ID
				exactDir := ""
				if u.LocalDir != "" {
					exactDir = filepath.Clean(u.LocalDir)
				}
				if u.Repo != "" && u.TrackRef != "" && u.TrackRef != "main" {
					ref = "https://huggingface.co/" + u.Repo + "/tree/" + u.TrackRef
				} else if ref == "" {
					ref = u.Repo
				}
				targetCheck := exactDir
				if targetCheck == "" {
					targetCheck = filepath.Clean(selModel.Path)
				}
				if err := checkModelDirReplaceSafe(ctx, t.profDir, t.modelsDir, modelScanRoots(t.globalOpts()), t.socket, targetCheck); err != nil {
					t.setNotice(err.Error(), true)
					return false
				}
				w := selModel.DefaultW
				t.startPull(ctx, ref, w, true, exactDir)
			}
		}
	case "enter":
		if tab == tabProfiles && hasProf {
			if selProf.Unreadable {
				t.setNotice(selProf.Name+" unreadable — run: "+t.chmodHint(), true)
				return false
			}
			name := selProf.Name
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
		if tab == tabModels {
			t.mu.Lock()
			active := t.dlCancel != nil
			t.mu.Unlock()
			if !active {
				t.setNotice("no active download", false)
			} else {
				t.cancelDownload()
				t.setNotice("download cancelled", false)
			}
		}
	case "v":
		if tab == tabProfiles && hasProf {
			if selProf.Unreadable {
				t.setNotice(selProf.Name+" unreadable — run: "+t.chmodHint(), true)
				return false
			}
			name := selProf.Name
			t.runAsync(ctx, "checking "+name, func() (string, error) {
				if err := profiles.Check(t.checker, filepath.Join(t.profDir, name)); err != nil {
					return "", err
				}
				return name + ": config OK", nil
			})
		} else if tab == tabModels && hasModel {
			m := selModel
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
	case tabStatus:
		if t.snap.Health == nil || len(t.snap.Health.SlotStates) == 0 {
			return
		}
		t.slotSel = min(max(t.slotSel+delta, 0), len(t.snap.Health.SlotStates)-1)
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
			t.logOffset = min(t.logOffset-delta, t.maxLogOffsetLocked())
		} else {
			t.logOffset = max(0, t.logOffset-delta)
			if t.logOffset == 0 {
				t.followLogs = true
			}
		}
	}
}

func (t *tui) startModelUpdateCheck(ctx context.Context) {
	t.mu.Lock()
	if t.modelUpdBusy {
		t.mu.Unlock()
		return
	}
	t.modelUpdBusy = true
	local := append([]models.LocalModel(nil), t.localModels...)
	t.notice = "checking model updates..."
	t.noticeErr = false
	t.mu.Unlock()
	t.render()

	go func() {
		roots := modelScanRoots(t.globalOpts())
		fallback := models.BuildFallbackTargets(local)
		resp := models.CheckUpdates(ctx, nil, "", roots, fallback)
		t.mu.Lock()
		t.modelUpdBusy = false
		fresh := make(map[string]models.UpdateItem, len(resp.Models))
		avail, failed, unverified := 0, 0, 0
		for _, it := range resp.Models {
			key := it.LocalDir
			if key == "" {
				key = it.Dir
			} else {
				key = filepath.Clean(key)
			}
			fresh[key] = it
			if it.UpdateAvailable {
				avail++
			}
			if it.Error != "" {
				failed++
			}
			if it.Unverified {
				unverified++
			}
		}
		t.modelUpdates = fresh
		switch {
		case len(resp.Models) == 0:
			t.notice = "no HF-tracked model packs to check"
			t.noticeErr = false
		case avail > 0:
			t.notice = fmt.Sprintf("%d model update(s) available (press U to pull)", avail)
			t.noticeErr = false
		case failed > 0:
			t.notice = fmt.Sprintf("checked %d model(s); %d failed", len(resp.Models), failed)
			t.noticeErr = true
		case unverified > 0:
			t.notice = fmt.Sprintf("checked %d model(s); %d size-only (no .faf-model.json)", len(resp.Models), unverified)
			t.noticeErr = false
		default:
			t.notice = fmt.Sprintf("all %d tracked model pack(s) up to date", len(resp.Models))
			t.noticeErr = false
		}
		t.mu.Unlock()
		t.render()
	}()
}

func (t *tui) startPull(parent context.Context, id, weights string, replace bool, exactDir string) bool {
	initialDir := ""
	if exactDir != "" {
		initialDir = filepath.Clean(exactDir)
	} else if entry, ok, _ := models.FindCatalog(id); ok {
		initialDir = filepath.Clean(filepath.Join(t.modelsDir, entry.Dir))
	} else {
		repo := id
		if strings.Contains(id, "://") {
			if r, _, _, err := models.ParseHFURL(id); err == nil {
				repo = r
			}
		}
		if d := models.DirForRepo(repo); d != "" {
			initialDir = filepath.Clean(filepath.Join(t.modelsDir, d))
		}
	}
	t.mu.Lock()
	if t.dlCancel != nil {
		t.mu.Unlock()
		t.setNotice("a download is already running (press c to cancel)", true)
		return false
	}
	ctx, cancel := context.WithCancel(parent)
	t.dlGen++
	myGen := t.dlGen
	trackedDir := initialDir
	t.incActiveDirLocked(trackedDir)
	t.dlCancel = cancel
	t.dlActiveID = id
	t.dlTargetDir = initialDir
	t.dlProgress = models.ProgressEvent{Phase: "resolving", File: id}
	t.notice = "downloading " + id + "..."
	t.noticeErr = false
	t.mu.Unlock()

	setDlNotice := func(msg string, isErr bool) {
		t.mu.Lock()
		if t.dlGen == myGen {
			t.notice = msg
			t.noticeErr = isErr
		}
		t.mu.Unlock()
	}

	go func() {
		defer func() {
			cancel()
			t.mu.Lock()
			t.decActiveDirLocked(trackedDir)
			isCurrent := t.dlGen == myGen
			if isCurrent {
				t.dlCancel = nil
				t.dlActiveID = ""
				t.dlTargetDir = ""
			}
			t.mu.Unlock()
			if isCurrent {
				t.refresh(parent)
				t.render()
			}
		}()
		b, err := models.ResolveBundle(ctx, nil, "", id, weights)
		if err != nil {
			if errors.Is(err, context.Canceled) {
				setDlNotice("download cancelled", false)
			} else {
				setDlNotice(err.Error(), true)
			}
			return
		}
		opts := models.PullOptions{
			RootDir:  t.modelsDir,
			ExactDir: exactDir,
			Weights:  weights,
			Replace:  replace,
			Retry:    true,
		}
		dest := filepath.Clean(models.TargetDir(b, opts))
		t.mu.Lock()
		if t.dlGen != myGen {
			t.mu.Unlock()
			return
		}
		if dest != trackedDir {
			t.decActiveDirLocked(trackedDir)
			trackedDir = dest
			t.incActiveDirLocked(trackedDir)
		}
		t.dlTargetDir = dest
		t.mu.Unlock()
		var lastDraw time.Time
		opts.OnProgress = func(ev models.ProgressEvent) {
			t.mu.Lock()
			if t.dlGen != myGen {
				t.mu.Unlock()
				return
			}
			t.dlProgress = ev
			draw := ev.Phase == "done" || time.Since(lastDraw) > 200*time.Millisecond
			if draw {
				lastDraw = time.Now()
			}
			t.mu.Unlock()
			if draw {
				t.render()
			}
		}
		opts.OnRetry = func(file string, offset int64, cause string, delay time.Duration) {
			setDlNotice(fmt.Sprintf("retry %s: %s (wait %s)", file, cause, delay.Round(time.Millisecond)), false)
		}
		err = models.Pull(ctx, b, opts)
		if err != nil {
			if errors.Is(err, context.Canceled) {
				setDlNotice("download cancelled", false)
			} else {
				setDlNotice(err.Error(), true)
			}
			return
		}
		mfiles := make([]models.ManifestFile, 0, len(b.Files))
		for _, f := range b.Files {
			mfiles = append(mfiles, models.ManifestFile{Name: f.Name, Size: f.Size, SHA256: f.SHA256})
		}
		_ = models.WriteManifestPath(dest, models.Manifest{
			Repo:      b.Repo,
			Revision:  models.DefaultTrackRef(b.TrackRef),
			CommitSHA: b.Revision,
			Files:     mfiles,
		})
		t.mu.Lock()
		if t.modelUpdates != nil {
			delete(t.modelUpdates, dest)
		}
		t.mu.Unlock()
		if replace {
			setDlNotice("updated "+id, false)
		} else {
			setDlNotice("downloaded "+id+" (press n to create a profile)", false)
		}
	}()
	return true
}

func (t *tui) color(code, s string) string {
	if t.noColor || code == "" {
		return s
	}
	return "\x1b[" + code + "m" + s + "\x1b[0m"
}

func (t *tui) render() {
	t.outMu.Lock()
	defer t.outMu.Unlock()
	t.mu.Lock()
	if t.inEditor || !t.altScreen {
		t.mu.Unlock()
		return
	}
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

	tabs := []string{"1:Status", "2:Profiles", "3:Settings", "4:Models", "5:LoRAs", "6:Logs"}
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
	footer := "tab/1-6 views · s start · X stop · r restart · a autostart · q quit"
	if t.loraInputMode != "" {
		switch t.loraInputMode {
		case "query":
			footer = "type HF search filter · enter search · esc cancel"
		case "base":
			footer = "type HF base model repo · enter search · esc cancel"
		case "direct":
			footer = "type/paste HF owner/repo or URL · enter download · esc cancel"
		}
	} else if t.pathInput {
		if t.pathInputHF {
			footer = "type/paste owner/repo or HF URL · enter inspect · esc cancel"
		} else {
			footer = "type/paste .faf or .conf path · enter create · esc cancel"
		}
	} else if t.pickOpen {
		footer = "↑/↓ select · enter confirm · esc cancel"
	} else if t.tab == tabSettings && t.settings.editing {
		footer = "type value · enter apply · esc cancel"
	} else if t.tab == tabSettings && t.settings.filtering {
		footer = "type filter · enter apply · esc clear"
	} else {
		switch t.tab {
		case tabStatus:
			footer = "tab/1-6 views · ↑/↓ slot · f flush slot · s start · X stop · r restart · a auto · q"
		case tabProfiles:
			footer = "↑/↓ · enter use · S settings · n new · e edit · x/del rm · v chk · s/r/X srv · q"
		case tabSettings:
			footer = "↑/↓ · ←/→ · enter edit · a adv · / search · w save · e raw · q quit"
		case tabModels:
			footer = "↑/↓ · d dl · f HF · c stop · v ver · u/U upd · n prof · x rm · q"
		case tabLoras:
			footer = "b tab · ↑/↓ · enter use/dl · u/U upd · c insp · p url · f find · K stop · x rm"
		case tabLogs:
			footer = "↑/↓/pgup/pgdn scroll · G follow tail · tab/1-6 views · q quit"
		}
	}
	writeRow(rows, t.color("90", trunc(footer, cols)))
	t.mu.Unlock()
	_, _ = os.Stdout.WriteString(b.String())
}

func (t *tui) renderBody(cols, maxRows int) []string {
	if t.loraInputMode != "" {
		display := leftTrunc(t.loraInputBuf, max(1, cols-6))
		title, hint := "HF LoRA search:", "Enter search query or derivative filter:"
		switch t.loraInputMode {
		case "base":
			title, hint = "HF Base model repo:", "Enter base repo (e.g. Qwen/Qwen4-35B-A3B):"
		case "direct":
			title, hint = "Download LoRA from Hugging Face:", "Enter owner/repo or huggingface.co URL:"
		}
		return []string{
			"  " + t.color("1;38;2;238;119;152", title),
			"  " + t.color("90", hint),
			"",
			"  > " + display + t.color("38;2;238;119;152", "▏"),
		}
	}
	if t.pathInput {
		display := leftTrunc(t.pathBuf, max(1, cols-6))
		if t.pathInputHF {
			return []string{
				"  " + t.color("1;38;2;238;119;152", "Download from Hugging Face:"),
				"  " + t.color("90", "Enter owner/repo or huggingface.co model URL:"),
				"",
				"  > " + display + t.color("38;2;238;119;152", "▏"),
			}
		}
		return []string{
			"  " + t.color("1;38;2;238;119;152", "Create profile from path:"),
			"  " + t.color("90", "Enter path to a .faf weights file or an existing .conf file:"),
			"",
			"  > " + display + t.color("38;2;238;119;152", "▏"),
		}
	}
	if t.pickOpen {
		title := t.pickTitle
		if title == "" {
			title = "Select:"
		}
		out := []string{"  " + t.color("1;38;2;238;119;152", title), ""}
		itemBudget := max(1, maxRows-len(out))
		total := len(t.pickItems)
		showInd := total > itemBudget && itemBudget >= 2
		visRows := itemBudget
		if showInd {
			visRows = itemBudget - 1
		}
		start, end := clampScroll(t.pickOffset, total, t.pickSel, visRows)
		t.pickOffset = start
		for i := start; i < end; i++ {
			it := t.pickItems[i]
			line := trunc(it.label, cols-4)
			if i == t.pickSel {
				line = t.color("48;2;50;34;48;1", "▸ "+line)
			} else {
				line = "  " + line
			}
			out = append(out, line)
		}
		if showInd {
			out = append(out, t.color("90", fmt.Sprintf("  (%d-%d of %d)", start+1, end, total)))
		}
		return out
	}

	var out []string
	switch t.tab {
	case tabSettings:
		var memLines []string
		if t.mem.Host.TotalBytes > 0 && t.settings.loaded && maxRows >= 12 {
			eff := t.settings.effectiveMap()
			fs := t.mem.FileSizes[t.settings.profileName]
			prev := &memusage.PreviewInput{
				ProfileName:      t.settings.profileName,
				Arch:             t.settings.arch,
				WeightsBytes:     fs.WeightsBytes,
				NgramBytes:       fs.NgramBytes,
				VisionBytes:      fs.VisionBytes,
				LoraBytes:        fs.LoraBytes,
				IsRunningProfile: t.mem.EngineRunning && t.mem.Engine != nil && t.settings.profileName != "" && t.settings.profileName == t.active,
				Eff:              eff,
			}
			if m := memusage.BuildModel(t.mem, prev, t.idleSysBytes); m != nil {
				memLines = memusage.RenderBarLines(m, cols, !t.noColor)
			}
		}
		t.settings.memLines = memLines
		return t.settings.renderSettingsLines(cols, maxRows, !t.noColor)
	case tabLoras:
		target := t.targetProfileNameLocked()
		return t.loras.renderLoraLines(cols, maxRows, !t.noColor, t.activeLoraPathLocked(), filepath.Join(t.modelsDir, loras.Subdir), target)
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
		for _, ln := range wrapKV("  ", "Socket:      ", t.socket, cols) {
			if strings.HasPrefix(ln, "  Socket:") {
				out = append(out, "  "+t.color("1", "Socket:      ")+strings.TrimPrefix(ln, "  Socket:      "))
			} else {
				out = append(out, ln)
			}
		}
		out = append(out, "  "+t.color("1", "Profile:     ")+orDash(t.active))
		as := "off"
		if t.autostart {
			as = "on"
		}
		out = append(out, "  "+t.color("1", "Autostart:   ")+as)
		for _, ln := range wrapKV("  ", "Models dir:  ", t.modelsDir, cols) {
			if strings.HasPrefix(ln, "  Models dir:") {
				out = append(out, "  "+t.color("1", "Models dir:  ")+strings.TrimPrefix(ln, "  Models dir:  "))
			} else {
				out = append(out, ln)
			}
		}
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
			if t.snap.Health != nil && len(t.snap.Health.SlotStates) > 0 {
				slots := t.snap.Health.SlotStates
				sel := min(max(t.slotSel, 0), len(slots)-1)
				ctxLen := t.snap.Health.ContextLength
				out = append(out, "")
				out = append(out, "  "+t.color("1", "Slot states")+" "+t.color("90", "(↑/↓ select, f flush slot)"))
				for i, sl := range slots {
					markPlain := "  "
					mark := "  "
					if i == sel {
						markPlain = "> "
						mark = t.color("1;38;2;238;119;152", "> ")
					}
					state := fmt.Sprintf("Idle (%ds)", int(sl.IdleSeconds))
					if sl.Busy || sl.Request != 0 {
						state = fmt.Sprintf("Request %d", sl.Request)
					} else if sl.LiveTokens <= 0 {
						state = "Empty"
					}
					tokStr := fmt.Sprintf("%d tok", sl.LiveTokens)
					if ctxLen > 0 {
						pct := int(min(max((sl.LiveTokens*100)/ctxLen, 0), 100))
						tokStr = fmt.Sprintf("%d / %d tok (%d%%)", sl.LiveTokens, ctxLen, pct)
					}
					sess := ""
					if sl.HasSession {
						sess = " [sess]"
					}
					confirmPlain := ""
					confirmStyled := ""
					if t.confirmFlushArmed && t.confirmFlushSlot == i && time.Now().Before(t.confirmFlushUntil) &&
						!sl.Busy && sl.Request == 0 && sl.LiveTokens > 0 {
						confirmPlain = " [confirm?]"
						confirmStyled = " " + t.color("1;38;2;245;130;140", "[confirm?]")
					}
					body := fmt.Sprintf("Slot %-2d  %-16s  %s%s", i, state, tokStr, sess)
					plain := "  " + markPlain + body + confirmPlain
					if len([]rune(plain)) > cols && cols > 4+len([]rune(confirmPlain)) {
						body = trunc(body, max(1, cols-4-len([]rune(confirmPlain))))
					}
					out = append(out, "  "+mark+body+confirmStyled)
				}
			}
		} else {
			out = append(out, "  "+t.color("90", "Engine HTTP offline ("+t.url()+")"))
		}
		if t.mem.Host.TotalBytes > 0 {
			if m := memusage.BuildModel(t.mem, nil, t.idleSysBytes); m != nil {
				out = append(out, "")
				out = append(out, memusage.RenderBarLines(m, cols, !t.noColor)...)
			}
		}
	case tabProfiles:
		if t.profErr != "" {
			var lines []string
			for _, ln := range wrapText(t.profErr, cols-4) {
				lines = append(lines, "  "+t.color("38;2;245;130;140", ln))
			}
			return lines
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
		anyUnreadable := false
		for i, p := range t.profList {
			if p.Unreadable {
				anyUnreadable = true
				rows[i] = profRow{
					name:       p.Name,
					unreadable: true,
					rest:       "unreadable (chmod 660)",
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
		var footerLines []string
		if anyUnreadable {
			footerLines = append(footerLines, "")
			for _, ln := range wrapText("Fix unreadable profiles: "+t.chmodHint(), cols-4) {
				footerLines = append(footerLines, "  "+t.color("38;2;245;130;140", ln))
			}
		}
		listBudget := max(1, maxRows-len(footerLines))
		total := len(rows)
		showInd := total > listBudget && listBudget >= 2
		visRows := listBudget
		if showInd {
			visRows = listBudget - 1
		}
		start, end := clampScroll(t.profOffset, total, t.profSel, visRows)
		t.profOffset = start
		for i := start; i < end; i++ {
			r := rows[i]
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
		if showInd {
			out = append(out, t.color("90", fmt.Sprintf("  (%d-%d of %d)", start+1, end, total)))
		}
		out = append(out, footerLines...)
	case tabModels:
		if t.modelsErr != "" {
			for _, ln := range wrapText("Warning: "+t.modelsErr, cols-4) {
				out = append(out, "  "+t.color("38;2;245;130;140", ln))
			}
			out = append(out, "")
		}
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
			if u, ok := t.modelUpdates[filepath.Clean(m.Path)]; ok {
				switch {
				case u.Error != "":
					st += " [ERR]"
				case u.UpdateAvailable:
					st += " [UPD]"
				case u.Unverified:
					st += " [?]"
				default:
					st += " [CUR]"
				}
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
		var hintLines []string
		if len(t.localModels) > 0 && t.modelSel >= 0 && t.modelSel < len(t.localModels) {
			sel := t.localModels[t.modelSel]
			joined := strings.ToLower(sel.DefaultW + " " + strings.Join(sel.Weights, " ") + " " + sel.CatalogID)
			var packLabel string
			hasAltNearNative := false
			if entry, ok, _ := models.FindCatalog(sel.CatalogID); ok {
				joined += " " + strings.ToLower(entry.Name+" "+strings.Join(entry.Files, " "))
				if strings.Contains(strings.ToLower(entry.Name), "speedy ht4") {
					packLabel = "Speedy HT4"
				} else if strings.Contains(strings.ToLower(entry.Name), "speedy") {
					packLabel = "Speedy"
				}
				for _, alt := range entry.Alternatives {
					if strings.Contains(strings.ToLower(alt.Weights+" "+alt.Name), "near_native") || strings.Contains(strings.ToLower(alt.Name), "near-native") {
						hasAltNearNative = true
					}
				}
			}
			isNearNative := strings.Contains(joined, "near_native")
			isSpeedy := strings.Contains(joined, "speedy")
			hintLines = append(hintLines, "")
			if isNearNative {
				for _, ln := range wrapText("Heavier pack (Near-Native): Speedy has near-zero KLD with less RAM and faster decode.", cols-4) {
					hintLines = append(hintLines, "  "+t.color("90", ln))
				}
			} else if isSpeedy {
				if packLabel == "" {
					packLabel = "Speedy"
				}
				msg := packLabel + " (Recommended): near-zero KLD vs baseline."
				if hasAltNearNative {
					msg = packLabel + " (Recommended): near-zero KLD vs baseline (Near-Native uses more RAM, slower decode)."
				}
				for _, ln := range wrapText(msg, cols-4) {
					hintLines = append(hintLines, "  "+t.color("90", ln))
				}
			}
			if u, ok := t.modelUpdates[filepath.Clean(sel.Path)]; ok {
				if u.UpdateAvailable {
					msg := "Update available"
					if len(u.ChangedFiles) > 0 {
						msg += ": " + strings.Join(u.ChangedFiles, ", ")
					}
					hintLines = append(hintLines, "  "+t.color("38;2;240;198;116", trunc(msg+" (press U to pull)", cols-4)))
				} else if u.Error != "" {
					hintLines = append(hintLines, "  "+t.color("38;2;245;130;140", trunc("Update check error: "+u.Error, cols-4)))
				} else if u.Unverified && u.Note != "" {
					hintLines = append(hintLines, "  "+t.color("90", trunc(u.Note, cols-4)))
				}
			}
			for _, ln := range wrapText("MTP tok/s varies with draft acceptance (code/math high, prose/translation lower).", cols-4) {
				hintLines = append(hintLines, "  "+t.color("90", ln))
			}
		}
		avail := max(0, maxRows-len(out))
		minList := 0
		if len(rows) > 0 && avail > 0 {
			minList = 1
		}
		var dlLines []string
		if t.dlActiveID != "" && avail > 0 {
			ev := t.dlProgress
			pct := 0.0
			if ev.Total > 0 {
				pct = float64(ev.Bytes) * 100 / float64(ev.Total)
			}
			pct = max(0, min(100, pct))
			barW := max(10, min(40, cols-30))
			filled := max(0, min(barW, int(pct/100*float64(barW))))
			bar := strings.Repeat("█", filled) + strings.Repeat("░", barW-filled)
			barLine := fmt.Sprintf("  %s [%s] %.1f%% (%.1f MB/s) %s",
				ev.Phase, bar, pct, ev.Speed/(1024*1024), ev.File)
			if avail >= minList+2 {
				dlLines = []string{"", barLine}
			} else {
				dlLines = []string{barLine}
			}
		}
		var footerLines []string
		hintBudget := max(0, avail-minList-len(dlLines))
		if len(hintLines) <= hintBudget {
			footerLines = append(footerLines, hintLines...)
		}
		footerLines = append(footerLines, dlLines...)
		listBudget := max(0, avail-len(footerLines))
		total := len(rows)
		showInd := total > listBudget && listBudget >= 2
		visRows := listBudget
		if showInd {
			visRows = listBudget - 1
		}
		start, end := clampScroll(t.modelOffset, total, t.modelSel, visRows)
		t.modelOffset = start
		for i := start; i < end; i++ {
			r := rows[i]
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
		if showInd {
			out = append(out, t.color("90", fmt.Sprintf("  (%d-%d of %d)", start+1, end, total)))
		}
		out = append(out, footerLines...)
	case tabLogs:
		if len(t.logs) == 0 {
			mode := "[FOLLOW]"
			if !t.followLogs {
				mode = "[PAUSED]"
			}
			return []string{
				"  " + t.color("90", mode+"  0 lines"),
				"  (no logs available)",
			}
		}
		logRows := max(1, maxRows-1)
		if maxOff := max(0, len(t.logs)-logRows); t.logOffset > maxOff {
			t.logOffset = maxOff
		}
		end := max(0, min(len(t.logs), len(t.logs)-t.logOffset))
		start := max(0, end-logRows)
		mode := "[FOLLOW]"
		if !t.followLogs {
			mode = "[PAUSED]"
		}
		statusLine := fmt.Sprintf("  %s  lines %d-%d of %d", mode, start+1, end, len(t.logs))
		if !t.followLogs && t.logOffset > 0 {
			statusLine += fmt.Sprintf(" (offset %d)", t.logOffset)
		}
		out = append(out, t.color("90", statusLine))
		for _, l := range t.logs[start:end] {
			out = append(out, l)
		}
	}
	return out
}

func wrapText(s string, width int) []string {
	if width <= 8 {
		return []string{s}
	}
	words := strings.Fields(s)
	if len(words) == 0 {
		return nil
	}
	var lines []string
	cur := words[0]
	for _, w := range words[1:] {
		if len([]rune(cur))+1+len([]rune(w)) <= width {
			cur += " " + w
		} else {
			lines = append(lines, cur)
			cur = w
		}
	}
	lines = append(lines, cur)
	return lines
}

func wrapKV(indent, label, val string, cols int) []string {
	avail := max(10, cols-len([]rune(indent))-len([]rune(label)))
	vr := []rune(val)
	if len(vr) <= avail {
		return []string{indent + label + val}
	}
	lines := []string{indent + label + string(vr[:avail])}
	cont := indent + strings.Repeat(" ", len([]rune(label)))
	for i := avail; i < len(vr); i += avail {
		end := min(len(vr), i+avail)
		lines = append(lines, cont+string(vr[i:end]))
	}
	return lines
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

func clampScroll(offset, total, sel, visible int) (start, end int) {
	if total <= 0 || visible <= 0 {
		return 0, 0
	}
	if visible >= total {
		return 0, total
	}
	if sel < 0 {
		sel = 0
	} else if sel >= total {
		sel = total - 1
	}
	if sel < offset {
		offset = sel
	} else if sel >= offset+visible {
		offset = sel - visible + 1
	}
	if offset < 0 {
		offset = 0
	}
	if offset+visible > total {
		offset = total - visible
	}
	return offset, offset + visible
}

func leftTrunc(s string, maxLen int) string {
	if maxLen <= 0 {
		return ""
	}
	r := []rune(s)
	if len(r) <= maxLen {
		return s
	}
	if maxLen <= 1 {
		return string(r[len(r)-1:])
	}
	return "…" + string(r[len(r)-maxLen+1:])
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

func filterPasteText(raw string) string {
	var b strings.Builder
	for _, r := range raw {
		if r >= 32 && r != 127 {
			b.WriteRune(r)
		}
	}
	return b.String()
}

func orDash(s string) string {
	if s == "" {
		return "—"
	}
	return s
}
