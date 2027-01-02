package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"faf/webui/internal/confschema"
	"faf/webui/internal/loras"
	"faf/webui/internal/metrics"
	"faf/webui/internal/profiles"
)

func TestSettingsTaxonomyMatchesHelpTxt(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("..", "..", "testdata", "help.txt"))
	if err != nil {
		t.Fatal(err)
	}
	opts, aliases := profiles.ParseHelp(string(raw))
	if len(opts) == 0 {
		t.Fatal("expected parsed options")
	}
	layout := confschema.Get()
	seen := map[string]string{}
	for _, g := range layout.QuickGroups {
		for _, k := range g.Keys {
			if prev, dup := seen[k]; dup {
				t.Fatalf("duplicate key %q in %s and %s", k, prev, g.ID)
			}
			if confschema.IsDeprecated(k) {
				t.Fatalf("deprecated key %q in quick group %s", k, g.ID)
			}
			seen[k] = g.ID
		}
	}
	for _, g := range layout.AdvancedGroups {
		for _, k := range g.Keys {
			if prev, dup := seen[k]; dup {
				t.Fatalf("duplicate key %q in %s and %s", k, prev, g.ID)
			}
			if confschema.IsDeprecated(k) {
				t.Fatalf("deprecated key %q in advanced group %s", k, g.ID)
			}
			seen[k] = g.ID
		}
	}
	for _, o := range opts {
		if confschema.IsDeprecated(o.Name) {
			continue
		}
		if _, ok := seen[o.Name]; !ok {
			t.Fatalf("option %q from help.txt missing from quick/advanced groups", o.Name)
		}
	}
	if aliases["lm-head-lora"] != "lora" || aliases["capacity"] != "slot-capacity" {
		t.Fatalf("unexpected aliases: %+v", aliases)
	}
}

func TestSettingsStateStepValidateAndSave(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("..", "..", "testdata", "help.txt"))
	if err != nil {
		t.Fatal(err)
	}
	opts, aliases := profiles.ParseHelp(string(raw))
	profDir := t.TempDir()
	confPath := filepath.Join(profDir, "mistral5-nano.conf")
	orig := "# header comment\nmodel-id = mistral-5-nano\nweights = /models/m5/weights.faf\nlora = /models/loras/demo\nlora-scale = 1\nprompt-cache = on\nprompt-cache-idle-s = 0\n"
	if err := os.WriteFile(confPath, []byte(orig), 0o660); err != nil {
		t.Fatal(err)
	}
	var st settingsState
	st.profileName = "mistral5-nano.conf"
	st.confPath = confPath
	st.rawText = orig
	st.values = profiles.ParseConf(orig, aliases)
	st.changes = map[string]*string{}
	st.options = opts
	st.aliases = aliases
	st.arch = "mistral5"
	st.loaded = true

	// mistral5 hides all 7 arch-specific flags.
	st.showAdv = true
	for _, r := range st.rows() {
		if !r.isHeader && confschema.IsHidden("mistral5", r.opt.Name) {
			t.Fatalf("mistral5 should hide %q", r.opt.Name)
		}
	}
	st.showAdv = false

	// Step lora-scale by +0.05×.
	for i, r := range st.rows() {
		if !r.isHeader && r.opt.Name == "lora-scale" {
			st.sel = i
			break
		}
	}
	if handled, errMsg := st.stepValue(1); !handled || errMsg != "" {
		t.Fatalf("stepValue lora-scale: handled=%v err=%q", handled, errMsg)
	}
	if got := st.effectiveValue("lora-scale"); got != "1.05" {
		t.Fatalf("expected lora-scale 1.05, got %q", got)
	}

	// Step prompt-cache-idle-s through stops.
	for i, r := range st.rows() {
		if !r.isHeader && r.opt.Name == "prompt-cache-idle-s" {
			st.sel = i
			break
		}
	}
	if handled, errMsg := st.stepValue(1); !handled || errMsg != "" {
		t.Fatalf("stepValue idle-s: handled=%v err=%q", handled, errMsg)
	}
	if got := st.effectiveValue("prompt-cache-idle-s"); got != "60" {
		t.Fatalf("expected idle-s 60, got %q", got)
	}

	// Validation: whitespace rejected, slot-capacity > total-capacity rejected.
	if opt, ok := st.optionByName("model-id"); !ok || validateSettingValue(opt, "   ", st.effectiveMap()) == "" {
		t.Fatal("expected blank whitespace validation error on model-id")
	}
	if opt, ok := st.optionByName("slot-capacity"); !ok || validateSettingValue(opt, "65536", map[string]string{"total-capacity": "32768"}) == "" {
		t.Fatal("expected slot-capacity > total-capacity validation error")
	}

	// Save preserves header comment and persists changes (fake checker).
	checker := filepath.Join(t.TempDir(), "true-checker")
	if err := os.WriteFile(checker, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := st.save(profDir, checker); err != nil {
		t.Fatalf("save failed: %v", err)
	}
	saved, err := os.ReadFile(confPath)
	if err != nil {
		t.Fatal(err)
	}
	text := string(saved)
	if !strings.Contains(text, "# header comment") || !strings.Contains(text, "lora-scale = 1.05") || !strings.Contains(text, "prompt-cache-idle-s = 60") {
		t.Fatalf("unexpected saved config:\n%s", text)
	}
}

func TestCmdLorasHelpAndLifecycle(t *testing.T) {
	hdr := []byte(`{"base_model.model.layers.0.self_attn.q_proj.lora_A.weight":{"dtype":"BF16","shape":[8,16],"data_offsets":[0,256]}}`)
	weights := make([]byte, 8+len(hdr)+256)
	binary.LittleEndian.PutUint64(weights[:8], uint64(len(hdr)))
	copy(weights[8:], hdr)
	cfg := []byte(`{"peft_type":"LORA","base_model_name_or_path":"Qwen/Qwen4-35B-A3B","r":8,"lora_alpha":16,"bias":"none","target_modules":["q_proj"]}`)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasPrefix(r.URL.Path, "/api/models"):
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode([]map[string]any{{
				"id": "org/test-lora", "downloads": 42, "likes": 3,
				"tags":     []string{"base_model:adapter:Qwen/Qwen4-35B-A3B"},
				"siblings": []map[string]string{{"rfilename": "adapter_config.json"}, {"rfilename": "adapter_model.safetensors"}},
			}})
		case r.URL.Path == "/org/test-lora/resolve/main/adapter_config.json":
			_, _ = w.Write(cfg)
		case r.URL.Path == "/org/test-lora/resolve/main/adapter_model.safetensors":
			_, _ = w.Write(weights)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	// Note: cmdLoras uses default client hitting HF; verify help/unknown/list/rm with real local dirs.
	var out, errBuf bytes.Buffer
	o := globalOpts{
		profiles:  t.TempDir(),
		modelsDir: t.TempDir(),
		socket:    filepath.Join(t.TempDir(), "missing.sock"),
		out:       &out,
		errOut:    &errBuf,
		asJSON:    true,
	}
	if code := cmdLoras(context.Background(), o, []string{"--help"}); code != 0 {
		t.Fatalf("loras --help exit %d", code)
	}
	if code := cmdLoras(context.Background(), o, []string{"bogus"}); code != 2 {
		t.Fatalf("loras bogus exit %d, want 2", code)
	}
	out.Reset()
	errBuf.Reset()
	if code := cmdLoras(context.Background(), o, []string{"list"}); code != 0 || strings.TrimSpace(out.String()) != "[]" || errBuf.Len() != 0 {
		t.Fatalf("loras list empty: code=%d out=%q err=%q", code, out.String(), errBuf.String())
	}

	// Download via internal/loras test server into managedRoot, then list & rm via CLI.
	c := loras.NewClient()
	c.HFBase = srv.URL
	managed := filepath.Join(o.modelsDir, loras.Subdir)
	entry, err := c.Download(context.Background(), managed, loras.DownloadRequest{Repo: "org/test-lora"}, nil)
	if err != nil {
		t.Fatalf("download: %v", err)
	}
	out.Reset()
	if code := cmdLoras(context.Background(), o, []string{"list"}); code != 0 {
		t.Fatalf("loras list: %d %s", code, errBuf.String())
	}
	var listed []loras.LocalEntry
	if err := json.Unmarshal(out.Bytes(), &listed); err != nil || len(listed) != 1 || listed[0].Dir != entry.Dir {
		t.Fatalf("unexpected listed: %+v err=%v", listed, err)
	}
	out.Reset()
	if code := cmdLoras(context.Background(), o, []string{"rm", entry.Dir}); code != 0 {
		t.Fatalf("loras rm: %d %s", code, errBuf.String())
	}
	if _, err := os.Stat(entry.Path); !os.IsNotExist(err) {
		t.Fatalf("expected deleted, err=%v", err)
	}
}

func TestTUIInSubInputBlocksTabSwitch(t *testing.T) {
	tu := &tui{
		tab:       tabSettings,
		profDir:   t.TempDir(),
		modelsDir: t.TempDir(),
		loras:     newLoraTabState(),
		settings:  settingsState{editing: true, editBuf: "abc"},
	}
	tu.handleKey(context.Background(), "4")
	if tu.tab != tabSettings || tu.settings.editBuf != "abc4" {
		t.Fatalf("expected '4' to append to editBuf while editing, got tab=%d buf=%q", tu.tab, tu.settings.editBuf)
	}
	tu.settings.editing = false
	tu.tab = tabLoras
	tu.loraInputMode = "query"
	tu.loraInputBuf = "qwen"
	tu.handleKey(context.Background(), "2")
	if tu.tab != tabLoras || tu.loraInputBuf != "qwen2" {
		t.Fatalf("expected '2' to append to loraInputBuf, got tab=%d buf=%q", tu.tab, tu.loraInputBuf)
	}
}

func waitTUIIdle(t *testing.T, tu *tui) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		tu.mu.Lock()
		busy := tu.busy
		tu.mu.Unlock()
		if !busy {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("timed out waiting for async TUI action to finish")
}

func TestSettingsCloneIndependence(t *testing.T) {
	lo, hi := 0.0, 2.0
	val := "0.7"
	orig := settingsState{
		profileName: "demo.conf",
		values:      map[string]string{"temperature": "0.5"},
		changes:     map[string]*string{"temperature": &val, "lora": nil},
		options: []profiles.Option{{
			Name:    "temperature",
			Kind:    "number",
			Lo:      &lo,
			Hi:      &hi,
			Choices: []string{"a", "b"},
		}},
		aliases: map[string]string{"capacity": "slot-capacity"},
	}
	cloned := orig.clone()
	// Mutate every reference field in cloned and confirm orig is untouched.
	cloned.values["temperature"] = "1.0"
	*cloned.changes["temperature"] = "1.5"
	cloned.changes["extra"] = new(string)
	*cloned.options[0].Lo = -1.0
	*cloned.options[0].Hi = 9.0
	cloned.options[0].Choices[0] = "z"
	cloned.aliases["capacity"] = "other"

	if orig.values["temperature"] != "0.5" {
		t.Fatalf("values shared: %v", orig.values)
	}
	if *orig.changes["temperature"] != "0.7" || len(orig.changes) != 2 {
		t.Fatalf("changes shared: %v", orig.changes)
	}
	if orig.changes["lora"] != nil {
		t.Fatalf("nil change pointer corrupted")
	}
	if *orig.options[0].Lo != 0.0 || *orig.options[0].Hi != 2.0 || orig.options[0].Choices[0] != "a" {
		t.Fatalf("options shared: %+v", orig.options[0])
	}
	if orig.aliases["capacity"] != "slot-capacity" {
		t.Fatalf("aliases shared: %v", orig.aliases)
	}
}

func TestValidateSettingValueAliasesAndStrictInt(t *testing.T) {
	kv := profiles.Option{Name: "kv-cache", Kind: "text", Choices: []string{"bf16", "bf16z", "q8"}}
	for _, v := range []string{"bf16", "bf16z", "q8"} {
		if msg := validateSettingValue(kv, v, nil); msg != "" {
			t.Fatalf("kv-cache=%q unexpectedly rejected: %s", v, msg)
		}
	}
	if msg := validateSettingValue(kv, "bogus", nil); msg == "" {
		t.Fatal("expected bogus kv-cache to be rejected")
	}

	lo := 0.0
	intOpt := profiles.Option{Name: "total-slots", Kind: "int", Lo: &lo}
	for _, bad := range []string{"1.0", "1_000", "1e3", "0x10"} {
		if msg := validateSettingValue(intOpt, bad, nil); msg == "" {
			t.Fatalf("int option unexpectedly accepted %q", bad)
		}
	}
	if msg := validateSettingValue(intOpt, "42", nil); msg != "" {
		t.Fatalf("int option rejected 42: %s", msg)
	}
}

func TestArrowKeysStepInSettingsAndSwitchElsewhere(t *testing.T) {
	var kp keyParser
	got := kp.feed([]byte("\x1b[C\x1b[D\x1bOC\x1bOD\t\x1b[Z"), false)
	want := []string{"right", "left", "right", "left", "tab", "btab"}
	if !slices.Equal(got, want) {
		t.Fatalf("keyParser arrows: got %v, want %v", got, want)
	}

	raw, err := os.ReadFile(filepath.Join("..", "..", "testdata", "help.txt"))
	if err != nil {
		t.Fatal(err)
	}
	opts, aliases := profiles.ParseHelp(string(raw))
	st := settingsState{
		profileName: "demo.conf",
		values:      map[string]string{"prompt-cache": "on"},
		changes:     map[string]*string{},
		options:     opts,
		aliases:     aliases,
		loaded:      true,
	}
	for i, r := range st.rows() {
		if !r.isHeader && r.opt.Name == "prompt-cache" {
			st.sel = i
			break
		}
	}
	tu := &tui{
		tab:       tabSettings,
		profDir:   t.TempDir(),
		modelsDir: t.TempDir(),
		loras:     newLoraTabState(),
		settings:  st,
	}
	tu.handleKey(context.Background(), "right")
	if tu.tab != tabSettings || tu.settings.effectiveValue("prompt-cache") != "ram" {
		t.Fatalf("expected right arrow to step prompt-cache to ram, got tab=%d val=%q", tu.tab, tu.settings.effectiveValue("prompt-cache"))
	}
	tu.handleKey(context.Background(), "left")
	if tu.tab != tabSettings || tu.settings.effectiveValue("prompt-cache") != "on" {
		t.Fatalf("expected left arrow to step prompt-cache back to on, got tab=%d val=%q", tu.tab, tu.settings.effectiveValue("prompt-cache"))
	}
	// On non-Settings tabs, left/right do NOT switch tabs (Tab / Shift-Tab / 1-6 only).
	tu.tab = tabStatus
	tu.handleKey(context.Background(), "right")
	if tu.tab != tabStatus {
		t.Fatalf("expected right arrow on Status not to switch tabs, got tab=%d", tu.tab)
	}
	tu.handleKey(context.Background(), "tab")
	if tu.tab != tabProfiles {
		t.Fatalf("expected Tab on Status to switch to Profiles, got tab=%d", tu.tab)
	}
	tu.handleKey(context.Background(), "left")
	if tu.tab != tabProfiles {
		t.Fatalf("expected left arrow on Profiles not to switch tabs, got tab=%d", tu.tab)
	}
	tu.handleKey(context.Background(), "btab")
	if tu.tab != tabStatus {
		t.Fatalf("expected Shift-Tab on Profiles to switch to Status, got tab=%d", tu.tab)
	}
}

func TestActiveConfSyncAndPreserveUnsavedEdits(t *testing.T) {
	rawHelp, err := os.ReadFile(filepath.Join("..", "..", "testdata", "help.txt"))
	if err != nil {
		t.Fatal(err)
	}
	opts, aliases := profiles.ParseHelp(string(rawHelp))
	profDir := t.TempDir()
	confName := "active-demo.conf"
	orig := "model-id = demo\nweights = /models/w.faf\ntemperature = 0.5\n"
	if err := os.WriteFile(filepath.Join(profDir, confName), []byte(orig), 0o660); err != nil {
		t.Fatal(err)
	}
	if err := profiles.Activate(profDir, confName); err != nil {
		t.Fatal(err)
	}
	checker := filepath.Join(t.TempDir(), "fake-cfgcheck")
	if err := os.WriteFile(checker, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatal(err)
	}

	tempNew := "0.7"
	loraOld := "/models/loras/old"
	st := settingsState{
		profileName: confName,
		confPath:    filepath.Join(profDir, confName),
		rawText:     orig,
		values:      profiles.ParseConf(orig, aliases),
		changes:     map[string]*string{"temperature": &tempNew},
		options:     opts,
		aliases:     aliases,
		showAdv:     true,
		filter:      "temp",
		sel:         2,
		offset:      1,
		loaded:      true,
	}
	if err := st.save(profDir, checker); err != nil {
		t.Fatalf("st.save: %v", err)
	}
	if got := profiles.Active(profDir); got != confName {
		t.Fatalf("expected .active tracking preserved after save, Active()=%q", got)
	}
	// w (save without restart) must NOT overwrite .active.conf while engine may still run old config.
	actData, err := os.ReadFile(filepath.Join(profDir, profiles.ActiveFile))
	if err != nil || !strings.Contains(string(actData), "temperature = 0.5") {
		t.Fatalf("expected .active.conf untouched until activate/restart, got %q err=%v", string(actData), err)
	}
	// An identical sibling profile must NEVER hijack .active when saved.
	siblingName := "sibling.conf"
	if err := os.WriteFile(filepath.Join(profDir, siblingName), actData, 0o660); err != nil {
		t.Fatal(err)
	}
	sibTemp := "0.8"
	sib := settingsState{
		profileName: siblingName,
		confPath:    filepath.Join(profDir, siblingName),
		rawText:     string(actData),
		values:      profiles.ParseConf(string(actData), aliases),
		changes:     map[string]*string{"temperature": &sibTemp},
		options:     opts,
		aliases:     aliases,
		loaded:      true,
	}
	if err := sib.save(profDir, checker); err != nil {
		t.Fatalf("sib.save: %v", err)
	}
	if got := profiles.Active(profDir); got != confName {
		t.Fatalf("identical sibling hijacked active profile: Active()=%q want %q", got, confName)
	}

	// Reload unsaved edits and apply a LoRA path; unsaved temperature + UI state must persist.
	tempUnsaved := "0.9"
	st.changes = map[string]*string{
		"temperature": &tempUnsaved,
		"lora":        &loraOld,
	}
	st.sel = 1    // "temperature" (option row, not header)
	st.offset = 1 // stays 1 when viewport shows 2 of 4 rows
	tu := &tui{
		profDir:          profDir,
		modelsDir:        t.TempDir(),
		socket:           filepath.Join(t.TempDir(), "missing.sock"),
		checker:          checker,
		engineURL:        "http://127.0.0.1:1",
		tab:              tabLoras,
		returnToSettings: true,
		loras:            newLoraTabState(),
		settings:         st,
		cols:             80,
		rows:             12,
	}
	// Dropping due to busy must not clear returnToSettings.
	tu.busy = true
	tu.applyLoraPath(context.Background(), "/models/loras/new")
	if !tu.returnToSettings {
		t.Fatal("expected returnToSettings preserved when applyLoraPath dropped due to busy")
	}
	tu.busy = false

	tu.applyLoraPath(context.Background(), "/models/loras/new")
	waitTUIIdle(t, tu)

	tu.mu.Lock()
	if tu.returnToSettings {
		tu.mu.Unlock()
		t.Fatal("expected returnToSettings cleared after applyLoraPath ran")
	}
	if tu.tab != tabSettings {
		tab := tu.tab
		tu.mu.Unlock()
		t.Fatalf("expected return to tabSettings, got tab=%d", tab)
	}
	if got := profiles.Active(profDir); got != confName {
		tu.mu.Unlock()
		t.Fatalf("expected active profile preserved after applyLoraPath, Active()=%q", got)
	}
	if actAfter, rerr := os.ReadFile(filepath.Join(profDir, profiles.ActiveFile)); rerr != nil || strings.Contains(string(actAfter), "/models/loras/new") {
		tu.mu.Unlock()
		t.Fatalf("expected .active.conf untouched after applyLoraPath without restart, got %q err=%v", string(actAfter), rerr)
	}
	if got := tu.settings.values["lora"]; got != "/models/loras/new" {
		tu.mu.Unlock()
		t.Fatalf("expected updated lora value, got %q", got)
	}
	if _, ok := tu.settings.changes["lora"]; ok {
		tu.mu.Unlock()
		t.Fatal("expected lora change cleared after applyLoraPath")
	}
	if ptr := tu.settings.changes["temperature"]; ptr == nil || *ptr != "0.9" {
		tu.mu.Unlock()
		t.Fatalf("expected unsaved temperature preserved, got %v", ptr)
	}
	if !tu.settings.showAdv || tu.settings.filter != "temp" || tu.settings.sel != 1 || tu.settings.offset != 1 {
		showAdv, filter, sel, offset := tu.settings.showAdv, tu.settings.filter, tu.settings.sel, tu.settings.offset
		tu.mu.Unlock()
		t.Fatalf("expected settings UI state preserved, got showAdv=%v filter=%q sel=%d offset=%d",
			showAdv, filter, sel, offset)
	}
	// Pressing '3' from another tab must not discard unsaved Settings edits.
	tu.tab = tabLoras
	tu.returnToSettings = true
	tu.mu.Unlock()
	tu.handleKey(context.Background(), "3")
	tu.mu.Lock()
	tab, ret, tempPtr := tu.tab, tu.returnToSettings, tu.settings.changes["temperature"]
	tu.mu.Unlock()
	if tab != tabSettings || ret {
		t.Fatalf("expected '3' to switch to Settings and clear returnToSettings, tab=%d ret=%v", tab, ret)
	}
	if tempPtr == nil || *tempPtr != "0.9" {
		t.Fatalf("expected '3' to preserve unsaved temperature, got %v", tempPtr)
	}
}

func TestBracketedPasteInSettingsAndLoras(t *testing.T) {
	tu := &tui{
		tab:       tabSettings,
		profDir:   t.TempDir(),
		modelsDir: t.TempDir(),
		loras:     newLoraTabState(),
		settings:  settingsState{editing: true, editBuf: "/tmp/"},
	}
	tu.handleKey(context.Background(), "paste:my\r\nmodel\x07.faf")
	if tu.settings.editBuf != "/tmp/mymodel.faf" {
		t.Fatalf("settings.editing paste: got %q, want %q", tu.settings.editBuf, "/tmp/mymodel.faf")
	}
	tu.settings.editing = false
	tu.settings.filtering = true
	tu.settings.filterBuf = ""
	tu.handleKey(context.Background(), "paste:lora\nscale")
	if tu.settings.filterBuf != "lorascale" {
		t.Fatalf("settings.filtering paste: got %q, want %q", tu.settings.filterBuf, "lorascale")
	}

	tu.settings.filtering = false
	tu.tab = tabLoras
	tu.loraInputMode = "direct"
	tu.loraInputBuf = ""
	tu.handleKey(context.Background(), "paste:https://huggingface.co/org/repo\r\n")
	if tu.loraInputBuf != "https://huggingface.co/org/repo" {
		t.Fatalf("loraInputMode direct paste: got %q", tu.loraInputBuf)
	}
}

func TestSettingsSecretAPIKeyMaskedAndNoticeRedacted(t *testing.T) {
	profDir := t.TempDir()
	conf := "weights = /models/m/w.faf\napi-key = supersecret123\n"
	confPath := filepath.Join(profDir, "test.conf")
	if err := os.WriteFile(confPath, []byte(conf), 0o600); err != nil {
		t.Fatal(err)
	}
	st := settingsState{
		profileName: "test.conf",
		confPath:    confPath,
		rawText:     conf,
		values:      map[string]string{"weights": "/models/m/w.faf", "api-key": "supersecret123"},
		changes:     map[string]*string{},
		options: []profiles.Option{
			{Name: "api-key", Kind: "text", Secret: true, Default: "off"},
		},
		filter: "api-key",
		loaded: true,
	}
	st.move(0)
	tu := &tui{
		tab:       tabSettings,
		profDir:   profDir,
		modelsDir: t.TempDir(),
		loras:     newLoraTabState(),
		settings:  st,
		cols:      100,
		rows:      20,
	}
	// Enter on secret api-key must start editBuf empty.
	tu.handleKey(context.Background(), "enter")
	if !tu.settings.editing || tu.settings.editBuf != "" {
		t.Fatalf("expected empty editBuf for secret api-key, editing=%v buf=%q", tu.settings.editing, tu.settings.editBuf)
	}
	tu.handleKey(context.Background(), "paste:newsecret999")
	rendered := strings.Join(tu.settings.renderSettingsLines(100, 15, false), "\n")
	if strings.Contains(rendered, "newsecret999") {
		t.Fatalf("expected secret masked while editing, got:\n%s", rendered)
	}
	tu.handleKey(context.Background(), "enter")
	if strings.Contains(tu.notice, "newsecret999") {
		t.Fatalf("expected secret redacted from notice bar, got %q", tu.notice)
	}
	if ptr := tu.settings.changes["api-key"]; ptr == nil || *ptr != "newsecret999" {
		t.Fatalf("expected api-key change recorded, got %v", ptr)
	}
}

func TestTargetProfileActiveAndDeletedAndTotalCapacityValidation(t *testing.T) {
	tu := &tui{
		active:   "beta.conf",
		profList: []profiles.Summary{{Name: "alpha.conf"}, {Name: "beta.conf"}},
		profSel:  0,
	}
	if got := tu.targetProfileNameLocked(); got != "beta.conf" {
		t.Fatalf("expected active profile beta.conf preferred over profList[0], got %q", got)
	}
	tu.settings = settingsState{profileName: "deleted.conf", loaded: true}
	if got := tu.targetProfileNameLocked(); got != "beta.conf" {
		t.Fatalf("expected deleted cached profile cleared to beta.conf, got %q", got)
	}
	if tu.settings.loaded || tu.settings.profileName != "" {
		t.Fatalf("expected stale settings cleared, got loaded=%v profileName=%q", tu.settings.loaded, tu.settings.profileName)
	}

	optTC := profiles.Option{Name: "total-capacity", Kind: "int"}
	eff := map[string]string{"slot-capacity": "262144"}
	if msg := validateSettingValue(optTC, "65536", eff); msg == "" {
		t.Fatal("expected total-capacity < slot-capacity rejected")
	}
	if msg := validateSettingValue(optTC, "0", eff); msg != "" {
		t.Fatalf("expected total-capacity=0 (unconstrained) accepted, got %q", msg)
	}
}

func TestModelsRMRefusesReservedDirsAndReorderFlagsPreservesDashDash(t *testing.T) {
	modelsDir := t.TempDir()
	profDir := t.TempDir()
	for _, reserved := range []string{"loras", "prompt-cache"} {
		dir := filepath.Join(modelsDir, reserved)
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		var out, errOut strings.Builder
		o := globalOpts{profiles: profDir, modelsDir: modelsDir, out: &out, errOut: &errOut}
		if code := cmdModelsRM(o, []string{reserved, "-y"}); code != 2 {
			t.Fatalf("cmdModelsRM(%q) exit=%d, want 2", reserved, code)
		}
		if _, err := os.Stat(dir); err != nil {
			t.Fatalf("expected reserved dir %q preserved, err=%v", reserved, err)
		}
	}

	got := reorderFlagsFor(nil, []string{"--", "-foo", "bar"})
	if strings.Join(got, " ") != "-- -foo bar" {
		t.Fatalf("reorderFlagsFor dropped --: got %v", got)
	}

	st := settingsState{
		values:  map[string]string{"prompt-cache-idle-s": "30000"},
		changes: map[string]*string{},
		options: []profiles.Option{{Name: "prompt-cache-idle-s", Kind: "int", Default: "0"}},
		filter:  "prompt-cache-idle-s",
		loaded:  true,
	}
	st.move(0)
	if handled, errMsg := st.stepValue(1); !handled || errMsg != "" {
		t.Fatalf("stepValue overflow: handled=%v err=%q", handled, errMsg)
	}
	if gotVal := st.effectiveValue("prompt-cache-idle-s"); gotVal != "30000" {
		t.Fatalf("expected out-of-range prompt-cache-idle-s preserved at 30000, got %q", gotVal)
	}
}

func TestSaveOnShutdownPlacementAndStatusFlushSlot(t *testing.T) {
	layout := confschema.Get()
	foundQuick := false
	for _, g := range layout.QuickGroups {
		if g.ID == "quick-cache" {
			foundQuick = true
			if len(g.Keys) < 2 || g.Keys[0] != "prompt-cache" || g.Keys[1] != "prompt-cache-save-on-shutdown" {
				t.Fatalf("expected prompt-cache-save-on-shutdown right after prompt-cache in quick-cache, got %v", g.Keys)
			}
		}
	}
	if !foundQuick {
		t.Fatal("missing quick-cache group in layout")
	}

	var (
		srvMu              sync.Mutex
		gotPath, gotMethod string
		flushHits          int
		mu                 = make(chan struct{}, 1)
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost {
			srvMu.Lock()
			gotMethod = r.Method
			gotPath = r.URL.Path
			if r.URL.Path == "/slots/0/reset" {
				flushHits++
				select {
				case mu <- struct{}{}:
				default:
				}
			}
			srvMu.Unlock()
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"status":"ok","slot":0}`))
	}))
	defer srv.Close()

	tu := &tui{
		tab:       tabStatus,
		engineURL: srv.URL,
		noColor:   true,
		snap: metrics.Snapshot{
			Reachable: true,
			Health: &metrics.Health{
				OK:            true,
				Status:        "ok",
				ModelID:       "demo",
				ContextLength: 32768,
				SlotStates: []metrics.SlotState{
					{LiveTokens: 4096, IdleSeconds: 12, HasSession: true},
					{Request: 9, Busy: true, LiveTokens: 1024},
				},
			},
		},
	}
	lines := strings.Join(tu.renderBody(100, 30), "\n")
	if !strings.Contains(lines, "Slot 0") || !strings.Contains(lines, "[sess]") || !strings.Contains(lines, "f flush slot") {
		t.Fatalf("unexpected status slot rendering:\n%s", lines)
	}
	tu.move(1)
	if tu.slotSel != 1 {
		t.Fatalf("expected slotSel=1 after down, got %d", tu.slotSel)
	}
	tu.handleKey(context.Background(), "f")
	if !tu.noticeErr || !strings.Contains(tu.notice, "slot 1 is busy") {
		t.Fatalf("expected busy slot error notice, got err=%v notice=%q", tu.noticeErr, tu.notice)
	}
	tu.move(-1)
	// First f arms inline confirmation without calling the endpoint.
	tu.handleKey(context.Background(), "f")
	if !tu.confirmFlushArmed || tu.confirmFlushSlot != 0 || gotPath != "" {
		t.Fatalf("expected first f to arm flush without calling API: armed=%v slot=%d path=%q", tu.confirmFlushArmed, tu.confirmFlushSlot, gotPath)
	}
	armedLines := strings.Join(tu.renderBody(100, 30), "\n")
	if !strings.Contains(armedLines, "[confirm?]") || !strings.Contains(tu.notice, "press f again") {
		t.Fatalf("expected inline [confirm?] prompt, notice=%q lines=\n%s", tu.notice, armedLines)
	}
	// Moving away disarms confirmation.
	tu.handleKey(context.Background(), "down")
	if tu.confirmFlushArmed {
		t.Fatal("expected navigation key to disarm flush confirmation")
	}
	tu.handleKey(context.Background(), "up")
	// Direct FlushSlot check + double-press via handleKey.
	if err := metrics.FlushSlot(context.Background(), srv.URL, tu.slotSel, 2*time.Second); err != nil {
		t.Fatalf("FlushSlot: %v", err)
	}
	if gotMethod != http.MethodPost || gotPath != "/slots/0/reset" {
		t.Fatalf("FlushSlot hit %s %s, want POST /slots/0/reset", gotMethod, gotPath)
	}
	srvMu.Lock()
	gotPath = ""
	prevHits := flushHits
	srvMu.Unlock()
	select {
	case <-mu:
	default:
	}
	tu.handleKey(context.Background(), "f")
	tu.handleKey(context.Background(), "f")
	select {
	case <-mu:
	case <-time.After(2 * time.Second):
	}
	srvMu.Lock()
	dh, dp := flushHits-prevHits, gotPath
	srvMu.Unlock()
	if dh != 1 || dp != "/slots/0/reset" {
		t.Fatalf("expected double-press f to POST /slots/0/reset, got hits=%d path=%q", dh, dp)
	}
}
