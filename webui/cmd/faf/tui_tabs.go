package main

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"strings"
	"time"
	"unicode/utf8"

	"faf/webui/internal/loras"
	"faf/webui/internal/profiles"
	"faf/webui/internal/supclient"
)

func stringPtrEqual(a, b *string) bool {
	if a == nil || b == nil {
		return a == b
	}
	return *a == *b
}

func (t *tui) globalOpts() globalOpts {
	return globalOpts{
		socket:    t.socket,
		profiles:  t.profDir,
		modelsDir: t.modelsDir,
		checker:   t.checker,
		engineURL: t.engineURL,
	}
}

func (t *tui) targetProfileNameLocked() string {
	if t.settings.profileName != "" {
		// If profile list has been loaded cleanly and no longer contains the cached profile,
		// avoid staying stuck on a deleted profile.
		if t.profErr == "" && (t.profLoaded || len(t.profList) > 0) {
			found := false
			for _, p := range t.profList {
				if p.Name == t.settings.profileName {
					found = true
					break
				}
			}
			if !found {
				t.settings = settingsState{}
			} else {
				return t.settings.profileName
			}
		} else {
			return t.settings.profileName
		}
	}
	if t.active != "" {
		return t.active
	}
	if len(t.profList) > 0 && t.profSel >= 0 && t.profSel < len(t.profList) && t.profList[t.profSel].Name != "" {
		return t.profList[t.profSel].Name
	}
	return ""
}

func (t *tui) ensureSettingsLoaded(name string) {
	t.mu.Lock()
	if name == "" {
		name = t.targetProfileNameLocked()
	}
	already := t.settings.loaded && t.settings.profileName == name && t.settings.loadErr == ""
	profDir := t.profDir
	checker := t.checker
	modelsDir := t.modelsDir
	t.mu.Unlock()
	if name == "" || already {
		return
	}
	var st settingsState
	_ = st.load(profDir, name, checker, modelsDir)
	t.mu.Lock()
	t.settings = st
	arch := st.arch
	t.mu.Unlock()
	if arch != "" {
		t.mu.Lock()
		t.loras.applyArchDefaults(arch)
		t.mu.Unlock()
	}
}

func (t *tui) openSettingsForProfile(name string) {
	t.mu.Lock()
	t.tab = tabSettings
	if name == "" {
		name = t.targetProfileNameLocked()
	}
	profDir := t.profDir
	checker := t.checker
	modelsDir := t.modelsDir
	t.mu.Unlock()
	if name == "" {
		t.setNotice("no profile selected — create one first on Profiles tab", true)
		return
	}
	var st settingsState
	err := st.load(profDir, name, checker, modelsDir)
	t.mu.Lock()
	t.settings = st
	arch := st.arch
	t.mu.Unlock()
	if arch != "" {
		t.mu.Lock()
		t.loras.applyArchDefaults(arch)
		t.mu.Unlock()
	}
	if err != nil {
		t.setNotice(name+": "+err.Error(), true)
	}
}

func (t *tui) refreshLoras(ctx context.Context) {
	o := t.globalOpts()
	managedRoot, scanDirs := loraScanDirs(o)
	inUse := loraInUseMap(ctx, o)
	entries := loras.ListLocal(scanDirs, managedRoot, inUse)
	activeStatus := loraActiveStatus(ctx, o)
	t.mu.Lock()
	if t.loras.client == nil {
		t.loras = newLoraTabState()
	}
	t.loras.local = entries
	t.loras.localErr = ""
	targetName := t.targetProfileNameLocked()
	settingsLoaded := t.settings.loaded
	t.loras.activeLoraDir = activeStatus.loraDir
	if !settingsLoaded && targetName != "" {
		if data, rerr := profiles.Read(o.profiles, targetName); rerr == nil {
			p := strings.TrimSpace(profiles.ParseConf(string(data), loraConfAliases)["lora"])
			if p != "" && p != "off" {
				t.loras.activeLoraDir = normalizeLoraPath(p)
			} else {
				t.loras.activeLoraDir = ""
			}
		}
	}
	// Reconcile cached Browse HF and inspection entries against what is actually on disk.
	installedByPath := make(map[string]string, len(entries))
	installedByRepoSub := make(map[string]string, len(entries))
	for _, e := range entries {
		norm := normalizeLoraPath(e.Path)
		installedByPath[norm] = e.Path
		if e.Repo != "" {
			key := strings.ToLower(e.Repo) + "|" + e.Subfolder
			installedByRepoSub[key] = e.Path
		}
	}
	if t.loras.searchRes != nil {
		for i := range t.loras.searchRes.Items {
			it := &t.loras.searchRes.Items[i]
			repoSubKey := strings.ToLower(it.ID) + "|" + it.Subfolder
			if p, ok := installedByRepoSub[repoSubKey]; ok {
				it.Installed = true
				it.LocalPath = p
			} else if it.LocalPath != "" {
				if _, ok := installedByPath[normalizeLoraPath(it.LocalPath)]; !ok {
					it.Installed = false
					it.LocalPath = ""
				}
			}
		}
	}
	for k, ins := range t.loras.inspections {
		repoSubKey := strings.ToLower(ins.Repo) + "|" + ins.Subfolder
		if p, ok := installedByRepoSub[repoSubKey]; ok {
			ins.Installed = true
			ins.LocalPath = p
			t.loras.inspections[k] = ins
		} else if ins.LocalPath != "" {
			if _, ok := installedByPath[normalizeLoraPath(ins.LocalPath)]; !ok {
				ins.Installed = false
				ins.LocalPath = ""
				t.loras.inspections[k] = ins
			}
		}
	}
	if t.loras.localSel >= len(entries) {
		t.loras.localSel = max(0, len(entries)-1)
	}
	t.loras.rateLimit = t.loras.client.SnapshotRateLimit()
	arch := t.settings.arch
	t.mu.Unlock()
	if arch == "" {
		arch = loraActiveProfileArch(o)
	}
	t.mu.Lock()
	t.loras.applyArchDefaults(arch)
	t.mu.Unlock()
}

func (t *tui) activeLoraPathLocked() string {
	if t.settings.loaded {
		return strings.TrimSpace(t.settings.effectiveValue("lora"))
	}
	return strings.TrimSpace(t.loras.activeLoraDir)
}

func (t *tui) saveSettings(ctx context.Context, restart bool) {
	t.mu.Lock()
	if !t.settings.loaded || t.settings.profileName == "" {
		t.mu.Unlock()
		t.setNotice("no profile loaded in Settings", true)
		return
	}
	st := t.settings.clone()
	savedChanges := make(map[string]*string, len(st.changes))
	for k, ptr := range st.changes {
		if ptr == nil {
			savedChanges[k] = nil
		} else {
			v := *ptr
			savedChanges[k] = &v
		}
	}
	name := st.profileName
	profDir := t.profDir
	checker := t.checker
	t.mu.Unlock()

	if st.changeCount() == 0 && !restart {
		t.setNotice(name+": no unsaved changes", false)
		return
	}
	t.runAsync(ctx, "saving "+name, func() (string, error) {
		wasActive, err := st.saveWithActive(profDir, checker)
		if err != nil {
			return "", err
		}
		if len(savedChanges) > 0 {
			t.mu.Lock()
			if t.settings.loaded && t.settings.profileName == name {
				archChanged := t.settings.arch != st.arch
				t.settings.confPath = st.confPath
				t.settings.rawText = st.rawText
				t.settings.values = maps.Clone(st.values)
				t.settings.arch = st.arch
				for k, savedPtr := range savedChanges {
					curPtr, exists := t.settings.changes[k]
					if !exists {
						continue
					}
					if stringPtrEqual(curPtr, savedPtr) {
						delete(t.settings.changes, k)
					}
				}
				if archChanged {
					t.settings.move(0)
					t.loras.applyArchDefaults(st.arch)
				}
			}
			t.mu.Unlock()
		}
		isActive := wasActive || profiles.Active(profDir) == name
		if restart && isActive {
			// Sync .active.conf only when explicitly restarting so running-engine
			// stale detection, LoRA in-use guards, and EngineURL stay accurate on w.
			if err := profiles.Activate(profDir, name); err != nil {
				return "", err
			}
			sup := supclient.New(t.socket)
			status, err := sup.Status(ctx)
			if err != nil {
				return "", fmt.Errorf("%s saved and activated, but supervisor status failed: %w", name, err)
			}
			if status.IsRunning() {
				if err := sup.Restart(ctx); err != nil {
					return "", err
				}
				return name + ": saved and restarted", nil
			}
			return name + ": saved (activated; engine not running)", nil
		}
		if restart {
			return name + ": saved (activate profile to restart)", nil
		}
		return name + ": saved & validated", nil
	})
}

func (t *tui) handleSettingsKey(ctx context.Context, k string) bool {
	t.mu.Lock()
	editing := t.settings.editing
	filtering := t.settings.filtering
	t.mu.Unlock()

	if editing {
		t.mu.Lock()
		switch {
		case k == "esc", k == "ctrl-c":
			t.settings.editing = false
			t.settings.editBuf = ""
		case k == "enter":
			rows := t.settings.rows()
			opt, ok := t.settings.selectedOption(rows)
			raw := t.settings.editBuf
			t.settings.editing = false
			t.settings.editBuf = ""
			if ok {
				if opt.Secret && raw == "" {
					t.notice = opt.Name + " unchanged (use r to clear)"
					t.noticeErr = false
				} else if errMsg := t.settings.setValue(opt.Name, raw); errMsg != "" {
					t.notice = opt.Name + ": " + errMsg
					t.noticeErr = true
				} else if raw == "" {
					t.notice = opt.Name + ": reset to default (unsaved)"
					t.noticeErr = false
				} else if opt.Secret {
					t.notice = opt.Name + " updated (unsaved)"
					t.noticeErr = false
				} else {
					t.notice = opt.Name + " = " + raw + " (unsaved)"
					t.noticeErr = false
				}
			}
		case k == "backspace":
			if len(t.settings.editBuf) > 0 {
				_, size := utf8.DecodeLastRuneInString(t.settings.editBuf)
				t.settings.editBuf = t.settings.editBuf[:len(t.settings.editBuf)-size]
			}
		case strings.HasPrefix(k, "paste:"):
			t.settings.editBuf += filterPasteText(k[len("paste:"):])
		default:
			if utf8.RuneCountInString(k) == 1 && k[0] >= 32 {
				t.settings.editBuf += k
			}
		}
		t.mu.Unlock()
		return false
	}

	if filtering {
		t.mu.Lock()
		switch {
		case k == "esc", k == "ctrl-c":
			t.settings.filtering = false
			t.settings.filterBuf = ""
			t.settings.filter = ""
			t.settings.sel = 0
			t.settings.offset = 0
			t.settings.move(0)
		case k == "enter":
			t.settings.filtering = false
			t.settings.filter = strings.TrimSpace(t.settings.filterBuf)
			t.settings.sel = 0
			t.settings.offset = 0
			t.settings.move(0)
		case k == "backspace":
			if len(t.settings.filterBuf) > 0 {
				_, size := utf8.DecodeLastRuneInString(t.settings.filterBuf)
				t.settings.filterBuf = t.settings.filterBuf[:len(t.settings.filterBuf)-size]
			}
		case strings.HasPrefix(k, "paste:"):
			t.settings.filterBuf += filterPasteText(k[len("paste:"):])
		default:
			if utf8.RuneCountInString(k) == 1 && k[0] >= 32 {
				t.settings.filterBuf += k
			}
		}
		t.mu.Unlock()
		return false
	}

	switch k {
	case "q", "Q", "ctrl-c":
		return true
	case "up", "k":
		t.mu.Lock()
		t.settings.move(-1)
		t.mu.Unlock()
	case "down", "j":
		t.mu.Lock()
		t.settings.move(1)
		t.mu.Unlock()
	case "left", "h":
		t.mu.Lock()
		if handled, errMsg := t.settings.stepValue(-1); handled && errMsg != "" {
			t.notice = errMsg
			t.noticeErr = true
		}
		t.mu.Unlock()
	case "right", "l":
		t.mu.Lock()
		if handled, errMsg := t.settings.stepValue(1); handled && errMsg != "" {
			t.notice = errMsg
			t.noticeErr = true
		}
		t.mu.Unlock()
	case "enter", " ":
		t.mu.Lock()
		rows := t.settings.rows()
		opt, ok := t.settings.selectedOption(rows)
		if !ok {
			t.mu.Unlock()
			return false
		}
		if reason := disabledSettingReason(opt.Name, t.settings.effectiveMap()); reason != "" {
			t.notice = opt.Name + ": " + reason
			t.noticeErr = false
			t.mu.Unlock()
			return false
		}
		if opt.Name == "lora" {
			t.returnToSettings = true
			t.tab = tabLoras
			t.loras.subtab = 0
			arch := t.settings.arch
			t.mu.Unlock()
			if arch != "" {
				t.mu.Lock()
				t.loras.applyArchDefaults(arch)
				t.mu.Unlock()
			}
			go func() {
				t.refreshLoras(ctx)
				t.render()
			}()
			return false
		}
		if opt.Kind == "onoff" || len(opt.Choices) > 0 {
			if handled, errMsg := t.settings.stepValue(1); handled && errMsg != "" {
				t.notice = errMsg
				t.noticeErr = true
			}
			t.mu.Unlock()
			return false
		}
		cur := t.settings.effectiveValue(opt.Name)
		t.settings.editing = true
		if opt.Secret {
			t.settings.editBuf = ""
		} else {
			t.settings.editBuf = cur
		}
		t.mu.Unlock()
	case "a":
		t.mu.Lock()
		t.settings.showAdv = !t.settings.showAdv
		t.settings.sel = 0
		t.settings.offset = 0
		t.settings.move(0)
		t.mu.Unlock()
	case "/":
		t.mu.Lock()
		t.settings.filtering = true
		t.settings.filterBuf = t.settings.filter
		t.mu.Unlock()
	case "esc":
		t.mu.Lock()
		if t.settings.filter != "" {
			t.settings.filter = ""
			t.settings.filterBuf = ""
			t.settings.sel = 0
			t.settings.offset = 0
			t.settings.move(0)
		}
		t.mu.Unlock()
	case "r":
		t.mu.Lock()
		t.settings.resetSelected()
		t.notice = "marked for reset to default (press w to save)"
		t.noticeErr = false
		t.mu.Unlock()
	case "D":
		t.mu.Lock()
		t.settings.discard()
		t.notice = "unsaved changes discarded"
		t.noticeErr = false
		t.mu.Unlock()
	case "w":
		t.saveSettings(ctx, false)
	case "W":
		t.saveSettings(ctx, true)
	case "e":
		t.mu.Lock()
		name := t.settings.profileName
		if name == "" {
			t.mu.Unlock()
			return false
		}
		// Ensure editor targets the loaded profile without racing refresh().
		found := false
		for _, p := range t.profList {
			if p.Name == name {
				found = true
				break
			}
		}
		if !found {
			t.notice = fmt.Sprintf("profile %s not found in list", name)
			t.noticeErr = true
			t.mu.Unlock()
			return false
		}
		t.mu.Unlock()
		ran := t.editProfileByName(ctx, name)
		t.mu.Lock()
		fatal := t.fatalErr != nil
		t.mu.Unlock()
		if fatal {
			return true
		}
		if ran {
			t.openSettingsForProfile(name)
		}
	}
	return false
}

func (t *tui) cancelLoraDownload() {
	t.mu.Lock()
	cancel := t.loras.dlCancel
	t.loras.dlCancel = nil
	t.loras.dlGen++
	// Keep dlBusy true until the download goroutine finishes exiting/swapping.
	t.loras.dlActiveRepo = ""
	t.mu.Unlock()
	if cancel != nil {
		cancel()
	}
}

func (t *tui) startLoraSearch(ctx context.Context) {
	t.mu.Lock()
	if t.loras.client == nil {
		t.loras = newLoraTabState()
	}
	if t.loras.searchBusy {
		t.loras.searchDirty = true
		t.mu.Unlock()
		return
	}
	opts := loras.SearchOpts{
		Base:         strings.TrimSpace(t.loras.baseRepo),
		Query:        strings.TrimSpace(t.loras.query),
		Sort:         t.loras.sortBy,
		IncludeDeriv: t.loras.includeDeriv,
		Limit:        50,
	}
	if opts.Base == "" && opts.Query == "" {
		t.loras.searchErr = ""
		t.mu.Unlock()
		t.setNotice("set base repo (B) or search query (f) first", true)
		t.render()
		return
	}
	t.loras.searchBusy = true
	t.loras.searchErr = ""
	client := t.loras.client
	t.mu.Unlock()
	t.setNotice("searching Hugging Face for PEFT LoRAs...", false)
	t.render()

	go func() {
		o := t.globalOpts()
		managedRoot, scanDirs := loraScanDirs(o)
		res, err := client.Search(ctx, opts, managedRoot, scanDirs)
		t.mu.Lock()
		t.loras.searchBusy = false
		retrigger := t.loras.searchDirty
		t.loras.searchDirty = false
		t.loras.rateLimit = client.SnapshotRateLimit()
		if retrigger {
			t.loras.searchErr = ""
		} else if err != nil {
			t.loras.searchErr = err.Error()
			t.notice = err.Error()
			t.noticeErr = true
		} else {
			t.loras.searchRes = &res
			t.loras.searchSel = 0
			t.loras.searchOffset = 0
			t.notice = fmt.Sprintf("found %d PEFT LoRA(s)", len(res.Items))
			t.noticeErr = false
		}
		t.mu.Unlock()
		if retrigger {
			t.startLoraSearch(ctx)
			return
		}
		t.render()
	}()
}

func (t *tui) startLoraInspect(ctx context.Context, repo, rev, sub string) {
	key := loraInspectKey(repo, sub)
	t.mu.Lock()
	if t.loras.client == nil {
		t.loras = newLoraTabState()
	}
	if t.loras.inspectBusy[key] {
		t.mu.Unlock()
		return
	}
	t.loras.inspectBusy[key] = true
	delete(t.loras.inspectErrs, key)
	client := t.loras.client
	t.mu.Unlock()
	t.render()

	go func() {
		o := t.globalOpts()
		managedRoot, scanDirs := loraScanDirs(o)
		res, err := client.Inspect(ctx, repo, rev, sub, managedRoot, scanDirs)
		t.mu.Lock()
		delete(t.loras.inspectBusy, key)
		t.loras.rateLimit = client.SnapshotRateLimit()
		if err != nil {
			t.loras.inspectErrs[key] = err.Error()
			t.notice = "inspect failed: " + err.Error()
			t.noticeErr = true
		} else {
			t.loras.inspections[key] = res
			if res.Compatible {
				t.notice = fmt.Sprintf("%s: compatible (r=%d, alpha=%g)", res.Repo, res.Rank, res.Alpha)
				t.noticeErr = false
			} else {
				t.notice = fmt.Sprintf("%s: incompatible", res.Repo)
				t.noticeErr = true
			}
		}
		t.mu.Unlock()
		t.render()
	}()
}

func (t *tui) startLoraDownload(ctx context.Context, repo, rev, sub, destDir string) {
	t.mu.Lock()
	if t.loras.client == nil {
		t.loras = newLoraTabState()
	}
	if t.loras.dlBusy {
		t.mu.Unlock()
		t.setNotice("a LoRA download is already running (press K to cancel)", true)
		return
	}
	if t.loras.delBusy {
		t.mu.Unlock()
		t.setNotice("wait for LoRA deletion to finish", true)
		return
	}
	dlCtx, cancel := context.WithCancel(ctx)
	t.loras.dlGen++
	myGen := t.loras.dlGen
	t.loras.dlCancel = cancel
	t.loras.dlBusy = true
	t.loras.dlActiveRepo = repo
	t.loras.dlProg = loras.DownloadProgress{Phase: "config", File: "adapter_config.json"}
	client := t.loras.client
	t.mu.Unlock()
	t.setNotice("downloading LoRA "+repo+"...", false)
	t.render()

	t.loraDLWG.Add(1)
	go func() {
		defer t.loraDLWG.Done()
		defer cancel()
		o := t.globalOpts()
		managedRoot, _ := loraScanDirs(o)
		var (
			lastDraw  time.Time
			lastPhase string
		)
		entry, err := client.Download(dlCtx, managedRoot, loras.DownloadRequest{
			Repo:      repo,
			Revision:  rev,
			Subfolder: sub,
			DownloadOpts: loras.DownloadOpts{
				DestDir: destDir,
				InUseCheck: func(destDir string) error {
					if dlCtx.Err() != nil {
						return dlCtx.Err()
					}
					inUseFn := loraInUseMap(dlCtx, o)
					if dlCtx.Err() != nil {
						return dlCtx.Err()
					}
					if users := inUseFn(destDir); len(users) > 0 {
						return fmt.Errorf("LoRA in use by %s; stop engine first", strings.Join(users, ", "))
					}
					return nil
				},
			},
		}, func(ev loras.DownloadProgress) {
			t.mu.Lock()
			draw := false
			if t.loras.dlGen == myGen {
				t.loras.dlProg = ev
				isComplete := ev.Total > 0 && ev.Bytes >= ev.Total
				if ev.Phase != lastPhase || isComplete || time.Since(lastDraw) >= 200*time.Millisecond {
					draw = true
					lastDraw = time.Now()
					lastPhase = ev.Phase
				}
			}
			t.mu.Unlock()
			if draw {
				t.render()
			}
		})

		t.mu.Lock()
		isCurrent := t.loras.dlGen == myGen
		t.loras.dlBusy = false
		if isCurrent {
			t.loras.dlCancel = nil
			t.loras.dlActiveRepo = ""
			t.loras.rateLimit = client.SnapshotRateLimit()
		}
		if err != nil {
			if isCurrent {
				if errors.Is(err, context.Canceled) || dlCtx.Err() != nil {
					t.notice = "LoRA download cancelled"
					t.noticeErr = false
				} else {
					t.notice = "LoRA download failed: " + err.Error()
					t.noticeErr = true
				}
			}
			t.mu.Unlock()
			t.render()
			return
		}
		if isCurrent {
			t.notice = "downloaded LoRA: " + entry.Name
			t.noticeErr = false
		}
		if t.loras.updates != nil {
			delete(t.loras.updates, entry.Path)
			if destDir != "" {
				delete(t.loras.updates, filepath.Clean(destDir))
			}
		}
		if t.loras.searchRes != nil {
			for i := range t.loras.searchRes.Items {
				it := &t.loras.searchRes.Items[i]
				if it.ID == entry.Repo && it.Subfolder == entry.Subfolder {
					it.Installed = true
					it.LocalPath = entry.Path
				}
			}
		}
		key := loraInspectKey(entry.Repo, entry.Subfolder)
		if ins, ok := t.loras.inspections[key]; ok {
			ins.Installed = true
			ins.LocalPath = entry.Path
			t.loras.inspections[key] = ins
		}
		t.mu.Unlock()
		t.refreshLoras(ctx)
		t.render()
	}()
}

func (t *tui) applyLoraPath(ctx context.Context, path string) {
	t.mu.Lock()
	name := t.targetProfileNameLocked()
	profDir := t.profDir
	checker := t.checker
	modelsDir := t.modelsDir
	t.mu.Unlock()
	if name == "" {
		t.setNotice("no profile selected to apply LoRA", true)
		return
	}
	t.runAsync(ctx, "applying LoRA to "+name, func() (string, error) {
		val := path
		if val == "" {
			val = "off"
		}
		if val != "off" && strings.ContainsAny(val, "#\r\n") {
			return "", errors.New("LoRA path cannot contain # or line breaks")
		}
		var updated string
		if err := profiles.WithLock(profDir, func() error {
			confPath := filepath.Join(profDir, name)
			raw, err := profiles.Read(profDir, name)
			if err != nil {
				return err
			}
			changes := map[string]*string{}
			if val == "off" {
				changes["lora"] = nil
			} else {
				changes["lora"] = &val
			}
			aliasMap := map[string]string{
				"lm-head-lora":       "lora",
				"lm-head-lora-scale": "lora-scale",
				"capacity":           "slot-capacity",
			}
			updated = profiles.EditConf(string(raw), changes, aliasMap)
			tmp, err := os.CreateTemp(profDir, ".lora-*.conf")
			if err != nil {
				return err
			}
			tmpPath := tmp.Name()
			defer func() { _ = os.Remove(tmpPath) }()
			_, writeErr := tmp.WriteString(updated)
			writeErr = errors.Join(writeErr, tmp.Chmod(0o660), tmp.Sync(), tmp.Close())
			if writeErr != nil {
				return writeErr
			}
			if _, err := os.Stat(checker); err == nil {
				if err := profiles.Check(checker, tmpPath); err != nil {
					return err
				}
			}
			if err := os.Rename(tmpPath, confPath); err != nil {
				return err
			}
			return nil
		}); err != nil {
			return "", err
		}
		var st settingsState
		loadErr := st.load(profDir, name, checker, modelsDir)
		t.mu.Lock()
		fromSettings := t.returnToSettings
		t.returnToSettings = false
		if t.settings.loaded && t.settings.profileName == name {
			if loadErr == nil {
				archChanged := t.settings.arch != st.arch
				t.settings.confPath = st.confPath
				t.settings.rawText = st.rawText
				t.settings.values = st.values
				t.settings.arch = st.arch
				delete(t.settings.changes, "lora")
				if archChanged {
					t.settings.move(0)
					t.loras.applyArchDefaults(st.arch)
				}
			} else {
				t.settings.rawText = updated
				t.settings.values = profiles.ParseConf(updated, t.settings.aliases)
				delete(t.settings.changes, "lora")
			}
		} else if loadErr == nil && (!t.settings.loaded || t.settings.profileName == "" || t.settings.profileName == name) {
			t.settings = st
		}
		if fromSettings {
			t.tab = tabSettings
		}
		t.mu.Unlock()
		if val == "off" {
			return name + ": LoRA disabled", nil
		}
		return name + ": LoRA set to " + filepath.Base(val), nil
	})
}

func (t *tui) deleteLoraDir(ctx context.Context, dirName string) {
	t.runAsync(ctx, "deleting LoRA "+dirName, func() (string, error) {
		o := t.globalOpts()
		managedRoot, _ := loraScanDirs(o)
		t.mu.Lock()
		dlBusy := t.loras.dlBusy
		t.mu.Unlock()
		if dlBusy {
			return "", errors.New("cancel active LoRA download before deleting")
		}
		inUseFn := loraInUseMap(ctx, o)
		t.mu.Lock()
		if t.loras.dlBusy {
			t.mu.Unlock()
			return "", errors.New("cancel active LoRA download before deleting")
		}
		t.loras.delBusy = true
		t.mu.Unlock()
		err := loras.DeleteLocal(managedRoot, dirName, inUseFn)
		t.mu.Lock()
		t.loras.delBusy = false
		t.mu.Unlock()
		if err != nil {
			return "", err
		}
		t.refreshLoras(ctx)
		return "deleted LoRA " + dirName, nil
	})
}

func (t *tui) startLoraUpdateCheck(ctx context.Context) {
	t.mu.Lock()
	if t.loras.client == nil {
		t.loras = newLoraTabState()
	}
	if t.loras.updatesBusy {
		t.mu.Unlock()
		return
	}
	t.loras.updatesBusy = true
	entries := append([]loras.LocalEntry(nil), t.loras.local...)
	client := t.loras.client
	t.notice = "checking LoRA updates..."
	t.noticeErr = false
	t.mu.Unlock()
	t.render()

	go func() {
		resp := client.CheckUpdates(ctx, entries)
		t.mu.Lock()
		t.loras.updatesBusy = false
		t.loras.rateLimit = resp.RateLimit
		fresh := make(map[string]loras.UpdateItem, len(resp.Items))
		avail, failed := 0, 0
		for _, it := range resp.Items {
			fresh[it.Path] = it
			if it.UpdateAvailable {
				avail++
			}
			if it.Error != "" {
				failed++
			}
		}
		t.loras.updates = fresh
		switch {
		case len(resp.Items) == 0:
			t.notice = "no HF-tracked LoRAs to check"
			t.noticeErr = false
		case avail > 0:
			t.notice = fmt.Sprintf("%d LoRA update(s) available (press U to update)", avail)
			t.noticeErr = false
		case failed > 0:
			t.notice = fmt.Sprintf("checked %d LoRA(s); %d failed", len(resp.Items), failed)
			t.noticeErr = true
		default:
			t.notice = fmt.Sprintf("all %d tracked LoRA(s) up to date", len(resp.Items))
			t.noticeErr = false
		}
		t.mu.Unlock()
		t.render()
	}()
}

func (t *tui) handleLorasKey(ctx context.Context, k string) bool {
	t.mu.Lock()
	if t.loras.client == nil {
		t.loras = newLoraTabState()
	}
	if t.loras.confirmDel != "" {
		dir := t.loras.confirmDel
		t.loras.confirmDel = ""
		t.mu.Unlock()
		if k == "y" || k == "Y" {
			t.deleteLoraDir(ctx, dir)
		} else {
			t.setNotice("cancelled", false)
		}
		return false
	}
	mode := t.loraInputMode
	t.mu.Unlock()

	if mode != "" {
		t.mu.Lock()
		switch {
		case k == "esc", k == "ctrl-c":
			t.loraInputMode = ""
			t.loraInputBuf = ""
		case k == "enter":
			val := strings.TrimSpace(t.loraInputBuf)
			t.loraInputMode = ""
			t.loraInputBuf = ""
			switch mode {
			case "query":
				t.loras.query = val
				t.loras.queryEdited = true
				t.loras.subtab = 1
				t.mu.Unlock()
				t.startLoraSearch(ctx)
				return false
			case "base":
				t.loras.baseRepo = val
				t.loras.baseEdited = true
				t.loras.subtab = 1
				t.mu.Unlock()
				t.startLoraSearch(ctx)
				return false
			case "direct":
				t.mu.Unlock()
				if val == "" {
					return false
				}
				repo, rev, sub, err := loras.ResolveHFInput(val)
				if err != nil {
					t.setNotice(err.Error(), true)
					return false
				}
				t.startLoraDownload(ctx, repo, rev, sub, "")
				return false
			}
		case k == "backspace":
			if len(t.loraInputBuf) > 0 {
				_, size := utf8.DecodeLastRuneInString(t.loraInputBuf)
				t.loraInputBuf = t.loraInputBuf[:len(t.loraInputBuf)-size]
			}
		case strings.HasPrefix(k, "paste:"):
			t.loraInputBuf += filterPasteText(k[len("paste:"):])
		default:
			if utf8.RuneCountInString(k) == 1 && k[0] >= 32 {
				t.loraInputBuf += k
			}
		}
		t.mu.Unlock()
		return false
	}

	t.mu.Lock()
	subtab := t.loras.subtab
	var selLocal *loras.LocalEntry
	if subtab == 0 && len(t.loras.local) > 0 && t.loras.localSel >= 0 && t.loras.localSel < len(t.loras.local) {
		e := t.loras.local[t.loras.localSel]
		selLocal = &e
	}
	var selItem *loras.SearchItem
	filtered := t.loras.filteredSearchItems()
	if subtab == 1 && len(filtered) > 0 && t.loras.searchSel >= 0 && t.loras.searchSel < len(filtered) {
		it := filtered[t.loras.searchSel]
		selItem = &it
	}
	t.mu.Unlock()

	switch k {
	case "q", "Q", "ctrl-c":
		return true
	case "b":
		t.mu.Lock()
		t.loras.subtab = 1 - t.loras.subtab
		t.mu.Unlock()
		if subtab == 0 {
			t.mu.Lock()
			hasRes := t.loras.searchRes != nil
			t.mu.Unlock()
			if !hasRes {
				t.startLoraSearch(ctx)
			}
		}
	case "up", "k":
		t.mu.Lock()
		if subtab == 0 && len(t.loras.local) > 0 {
			t.loras.localSel = min(max(t.loras.localSel-1, 0), len(t.loras.local)-1)
		} else if subtab == 1 {
			cur := t.loras.filteredSearchItems()
			if len(cur) > 0 {
				t.loras.searchSel = min(max(t.loras.searchSel-1, 0), len(cur)-1)
			}
		}
		t.mu.Unlock()
	case "down", "j":
		t.mu.Lock()
		if subtab == 0 && len(t.loras.local) > 0 {
			t.loras.localSel = min(max(t.loras.localSel+1, 0), len(t.loras.local)-1)
		} else if subtab == 1 {
			cur := t.loras.filteredSearchItems()
			if len(cur) > 0 {
				t.loras.searchSel = min(max(t.loras.searchSel+1, 0), len(cur)-1)
			}
		}
		t.mu.Unlock()
	case "0":
		t.applyLoraPath(ctx, "off")
	case "u":
		if subtab == 0 {
			t.startLoraUpdateCheck(ctx)
		}
	case "U":
		if subtab == 0 && selLocal != nil {
			if !selLocal.Managed {
				t.setNotice(selLocal.Name+" is read-only (outside managed loras dir)", true)
			} else if selLocal.Repo == "" {
				t.setNotice(selLocal.Name+" has no HF repo metadata", true)
			} else if len(selLocal.InUse) > 0 {
				t.setNotice(selLocal.Name+" is in use by "+strings.Join(selLocal.InUse, ", ")+"; stop engine first", true)
			} else {
				rev := selLocal.TrackRef
				if rev == "" {
					rev = "main"
				}
				t.startLoraDownload(ctx, selLocal.Repo, rev, selLocal.Subfolder, selLocal.Path)
			}
		}
	case "enter":
		if subtab == 0 && selLocal != nil {
			t.applyLoraPath(ctx, selLocal.Path)
		} else if subtab == 1 && selItem != nil {
			if selItem.Installed && selItem.LocalPath != "" {
				t.applyLoraPath(ctx, selItem.LocalPath)
			} else {
				t.startLoraDownload(ctx, selItem.ID, "", selItem.Subfolder, "")
			}
		}
	case "x", "del":
		if subtab == 0 && selLocal != nil {
			if !selLocal.Deletable {
				t.setNotice(selLocal.Name+" is read-only (outside managed loras dir)", true)
			} else if len(selLocal.InUse) > 0 {
				t.setNotice(selLocal.Name+" is in use by "+strings.Join(selLocal.InUse, ", "), true)
			} else {
				t.mu.Lock()
				t.loras.confirmDel = selLocal.Dir
				t.notice = "delete LoRA " + selLocal.Name + "? press y to confirm, any other key to cancel"
				t.noticeErr = false
				t.mu.Unlock()
			}
		}
	case "c":
		if subtab == 1 && selItem != nil {
			t.startLoraInspect(ctx, selItem.ID, "", selItem.Subfolder)
		}
	case "d":
		if subtab == 1 && selItem != nil {
			t.startLoraDownload(ctx, selItem.ID, "", selItem.Subfolder, "")
		}
	case "K":
		t.mu.Lock()
		active := t.loras.dlCancel != nil
		t.mu.Unlock()
		if !active {
			t.setNotice("no active LoRA download", false)
		} else {
			t.cancelLoraDownload()
			t.setNotice("LoRA download cancelled", false)
		}
	case "g":
		t.mu.Lock()
		t.loras.subtab = 1
		t.mu.Unlock()
		t.startLoraSearch(ctx)
	case "f", "/":
		t.mu.Lock()
		t.loraInputMode = "query"
		t.loraInputBuf = t.loras.query
		t.mu.Unlock()
	case "B":
		t.mu.Lock()
		t.loraInputMode = "base"
		t.loraInputBuf = t.loras.baseRepo
		t.mu.Unlock()
	case "p":
		t.mu.Lock()
		t.loraInputMode = "direct"
		t.loraInputBuf = ""
		t.mu.Unlock()
	case "v":
		t.mu.Lock()
		t.loras.includeDeriv = !t.loras.includeDeriv
		t.loras.subtab = 1
		t.mu.Unlock()
		t.startLoraSearch(ctx)
	case "s":
		t.mu.Lock()
		switch t.loras.sortBy {
		case "downloads":
			t.loras.sortBy = "likes"
		case "likes":
			t.loras.sortBy = "lastModified"
		default:
			t.loras.sortBy = "downloads"
		}
		t.loras.subtab = 1
		t.mu.Unlock()
		t.startLoraSearch(ctx)
	case "z":
		t.mu.Lock()
		t.loras.showZeroDL = !t.loras.showZeroDL
		t.loras.subtab = 1
		t.loras.searchSel = 0
		t.loras.searchOffset = 0
		t.mu.Unlock()
	case "R":
		go func() {
			t.refreshLoras(ctx)
			t.render()
		}()
	case "esc":
		t.mu.Lock()
		back := t.returnToSettings
		t.returnToSettings = false
		if back {
			t.tab = tabSettings
		}
		t.mu.Unlock()
	}
	return false
}
