package confschema

import (
	"os"
	"testing"

	"faf/webui/internal/profiles"
)

func TestLayoutCoversHelpOptions(t *testing.T) {
	data, err := os.ReadFile("../../testdata/help.txt")
	if err != nil {
		t.Fatalf("read help.txt: %v", err)
	}
	options, aliases := profiles.ParseHelp(string(data))
	if len(options) == 0 {
		t.Fatal("ParseHelp returned no options")
	}

	layout := Get()

	// Check deprecated lists and alias parity.
	depSet := make(map[string]bool, len(layout.Deprecated))
	for _, flag := range layout.Deprecated {
		if depSet[flag] {
			t.Errorf("duplicate deprecated flag %q", flag)
		}
		depSet[flag] = true
		if !IsDeprecated(flag) {
			t.Errorf("IsDeprecated(%q) = false, want true", flag)
		}
	}
	for _, alias := range layout.DeprecatedAliases {
		if !depSet[alias] {
			t.Errorf("deprecated alias %q missing from deprecated list", alias)
		}
		if !IsDeprecatedAlias(alias) {
			t.Errorf("IsDeprecatedAlias(%q) = false, want true", alias)
		}
		if _, ok := aliases[alias]; !ok {
			t.Errorf("deprecated alias %q not reported as an alias in help.txt", alias)
		}
	}
	if len(layout.Deprecated) != 12 {
		t.Errorf("got %d deprecated flags, want 12", len(layout.Deprecated))
	}
	if len(layout.QuickGroups) != 5 {
		t.Errorf("got %d quick groups, want 5", len(layout.QuickGroups))
	}
	if len(layout.AdvancedGroups) != 6 {
		t.Errorf("got %d advanced groups, want 6", len(layout.AdvancedGroups))
	}

	// Count group placements and check duplicates / deprecated overlap / meta presence.
	seen := make(map[string]string)
	addGroups := func(kind string, groups []GroupDef) {
		for _, g := range groups {
			if g.ID == "" || g.Title == "" {
				t.Errorf("%s group missing id or title: %+v", kind, g)
			}
			for _, key := range g.Keys {
				if prev, dup := seen[key]; dup {
					t.Errorf("option %q appears in both %q and %q", key, prev, g.ID)
				}
				seen[key] = g.ID
				if IsDeprecated(key) {
					t.Errorf("deprecated option %q appears in group %q", key, g.ID)
				}
				meta, ok := layout.Meta[key]
				if !ok {
					t.Errorf("option %q missing meta entry", key)
					continue
				}
				if meta.Label == "" || meta.Desc == "" {
					t.Errorf("option %q meta missing label or desc: %+v", key, meta)
				}
			}
		}
	}
	addGroups("quick", layout.QuickGroups)
	addGroups("advanced", layout.AdvancedGroups)

	// Every non-deprecated option from help.txt must appear in exactly one group.
	helpNonDep := make(map[string]bool)
	for _, opt := range options {
		if IsDeprecated(opt.Name) {
			if _, ok := seen[opt.Name]; ok {
				t.Errorf("deprecated help option %q should not be grouped", opt.Name)
			}
			continue
		}
		helpNonDep[opt.Name] = true
		if _, ok := seen[opt.Name]; !ok {
			t.Errorf("non-deprecated option %q from help.txt is not placed in any group", opt.Name)
		}
	}
	for key, groupID := range seen {
		if !helpNonDep[key] {
			t.Errorf("grouped option %q (group %q) not found as non-deprecated option in help.txt", key, groupID)
		}
	}
}

func TestIsHidden(t *testing.T) {
	hiddenMistral := []string{
		"ngram",
		"ngram-cache-rows",
		"ngram-in-ram",
		"rope-yarn-factor",
		"literal-tags",
		"think-close-on-call",
	}
	for _, key := range hiddenMistral {
		if !IsHidden("mistral5", key) {
			t.Errorf("IsHidden(mistral5, %q) = false, want true", key)
		}
		if IsHidden("qwen4exp", key) {
			t.Errorf("IsHidden(qwen4exp, %q) = true, want false", key)
		}
		if IsHidden("", key) {
			t.Errorf("IsHidden(\"\", %q) = true, want false", key)
		}
	}
	if IsHidden("mistral5", "chunk") {
		t.Error("IsHidden(mistral5, \"chunk\") = true, want false")
	}
}

func TestEffectiveDefault(t *testing.T) {
	cases := []struct {
		name, arch, base, want string
	}{
		{"chunk", "mistral5", "8192", "16384"},
		{"temperature", "mistral5", "0.6", "0.6"},
		{"top-p", "mistral5", "0.95", "1"},
		{"top-k", "mistral5", "20", "0"},
		{"min-p", "mistral5", "0", "0.005"},
		{"model-id", "mistral5", "qwen3.8-flash-next", "mistral-5-nano"},
		{"model-id", "qwen4exp", "default", "qwen3.8-flash-next"},
		{"model-id", "qwen4moe", "default", "qwen4-35b-a3b"},
		{"chunk", "qwen4exp", "8192", "8192"},
		{"chunk", "", "8192", "8192"},
	}
	for _, tc := range cases {
		if got := EffectiveDefault(tc.name, tc.arch, tc.base); got != tc.want {
			t.Errorf("EffectiveDefault(%q, %q, %q) = %q, want %q", tc.name, tc.arch, tc.base, got, tc.want)
		}
	}
}

func TestDisabledReason(t *testing.T) {
	cases := []struct {
		desc      string
		name      string
		effective map[string]string
		want      string
	}{
		{
			desc:      "vision off disables vision-preprocess-limit",
			name:      "vision-preprocess-limit",
			effective: map[string]string{"vision": "off"},
			want:      "Set a vision tower path to enable image decoding limits.",
		},
		{
			desc:      "vision empty disables vision-preprocess-limit",
			name:      "vision-preprocess-limit",
			effective: map[string]string{"vision": "  "},
			want:      "Set a vision tower path to enable image decoding limits.",
		},
		{
			desc:      "vision unset defaults to off",
			name:      "vision-preprocess-limit",
			effective: map[string]string{},
			want:      "Set a vision tower path to enable image decoding limits.",
		},
		{
			desc:      "vision path enables vision-preprocess-limit",
			name:      "vision-preprocess-limit",
			effective: map[string]string{"vision": "/models/vision.faf"},
			want:      "",
		},
		{
			desc:      "lora off disables lora-scale",
			name:      "lora-scale",
			effective: map[string]string{"lora": "off"},
			want:      "Select a LoRA adapter to adjust strength.",
		},
		{
			desc:      "lora path enables lora-scale",
			name:      "lora-scale",
			effective: map[string]string{"lora": "/loras/my-adapter"},
			want:      "",
		},
		{
			desc:      "prompt-cache ram disables dir",
			name:      "prompt-cache-dir",
			effective: map[string]string{"prompt-cache": "ram"},
			want:      "Not used in RAM-only prompt cache mode.",
		},
		{
			desc:      "prompt-cache ram disables gib",
			name:      "prompt-cache-gib",
			effective: map[string]string{"prompt-cache": "ram"},
			want:      "Not used in RAM-only prompt cache mode.",
		},
		{
			desc:      "prompt-cache ram disables idle-s",
			name:      "prompt-cache-idle-s",
			effective: map[string]string{"prompt-cache": "ram"},
			want:      "Not used in RAM-only prompt cache mode.",
		},
		{
			desc:      "prompt-cache ram disables write budget",
			name:      "prompt-cache-write-gib-per-hour",
			effective: map[string]string{"prompt-cache": "ram"},
			want:      "Not used in RAM-only prompt cache mode.",
		},
		{
			desc:      "prompt-cache ram disables disk free",
			name:      "prompt-cache-disk-free-gib",
			effective: map[string]string{"prompt-cache": "ram"},
			want:      "Not used in RAM-only prompt cache mode.",
		},
		{
			desc:      "prompt-cache off disables dir",
			name:      "prompt-cache-dir",
			effective: map[string]string{"prompt-cache": "off"},
			want:      "Prompt cache is disabled.",
		},
		{
			desc:      "prompt-cache off disables disk free",
			name:      "prompt-cache-disk-free-gib",
			effective: map[string]string{"prompt-cache": "off"},
			want:      "Prompt cache is disabled.",
		},
		{
			desc:      "prompt-cache on enables dir",
			name:      "prompt-cache-dir",
			effective: map[string]string{"prompt-cache": "on"},
			want:      "",
		},
		{
			desc:      "prompt-cache ram disables save-on-shutdown",
			name:      "prompt-cache-save-on-shutdown",
			effective: map[string]string{"prompt-cache": "ram"},
			want:      "Not used in RAM-only prompt cache mode.",
		},
		{
			desc:      "prompt-cache off disables save-on-shutdown",
			name:      "prompt-cache-save-on-shutdown",
			effective: map[string]string{"prompt-cache": "off"},
			want:      "Prompt cache is disabled.",
		},
		{
			desc:      "prompt-cache on enables save-on-shutdown",
			name:      "prompt-cache-save-on-shutdown",
			effective: map[string]string{"prompt-cache": "on"},
			want:      "",
		},
		{
			desc:      "ngram-in-ram on disables ngram-cache-rows",
			name:      "ngram-cache-rows",
			effective: map[string]string{"ngram-in-ram": "on"},
			want:      "Ignored while the full n-gram table is pinned in RAM.",
		},
		{
			desc:      "ngram-in-ram off enables ngram-cache-rows",
			name:      "ngram-cache-rows",
			effective: map[string]string{"ngram-in-ram": "off"},
			want:      "",
		},
		{
			desc:      "thinking-cap 0 disables thinking-cap-grace",
			name:      "thinking-cap-grace",
			effective: map[string]string{"thinking-cap": "0"},
			want:      "Set a thinking cap above 0 to enable grace tokens.",
		},
		{
			desc:      "thinking-cap empty disables thinking-cap-grace",
			name:      "thinking-cap-grace",
			effective: map[string]string{"thinking-cap": ""},
			want:      "Set a thinking cap above 0 to enable grace tokens.",
		},
		{
			desc:      "thinking-cap positive enables thinking-cap-grace",
			name:      "thinking-cap-grace",
			effective: map[string]string{"thinking-cap": "4096"},
			want:      "",
		},
		{
			desc:      "mtp off does not disable mtp itself",
			name:      "mtp",
			effective: map[string]string{"mtp": "off"},
			want:      "",
		},
		{
			desc:      "mtp off disables mtp-draft",
			name:      "mtp-draft",
			effective: map[string]string{"mtp": "off"},
			want:      "Disabled while MTP drafting is off.",
		},
		{
			desc:      "mtp off disables draft-head-2stage",
			name:      "draft-head-2stage",
			effective: map[string]string{"mtp": "off"},
			want:      "Disabled while MTP drafting is off.",
		},
		{
			desc:      "mtp off takes precedence over mtp-escalating-margin off",
			name:      "mtp-margin-slope",
			effective: map[string]string{"mtp": "off", "mtp-escalating-margin": "off"},
			want:      "Disabled while MTP drafting is off.",
		},
		{
			desc:      "mtp-escalating-margin off disables mtp-margin-slope",
			name:      "mtp-margin-slope",
			effective: map[string]string{"mtp": "on", "mtp-escalating-margin": "off"},
			want:      "Disabled while escalating margin is off.",
		},
		{
			desc:      "mtp-escalating-margin on enables mtp-margin-slope",
			name:      "mtp-margin-slope",
			effective: map[string]string{"mtp": "on", "mtp-escalating-margin": "on"},
			want:      "",
		},
		{
			desc:      "suffix-draft off disables suffix-draft-max",
			name:      "suffix-draft-max",
			effective: map[string]string{"suffix-draft": "off"},
			want:      "Disabled while suffix drafting is off.",
		},
		{
			desc:      "suffix-draft off disables suffix-min-match",
			name:      "suffix-min-match",
			effective: map[string]string{"suffix-draft": "off"},
			want:      "Disabled while suffix drafting is off.",
		},
		{
			desc:      "suffix-draft on enables suffix-draft-max",
			name:      "suffix-draft-max",
			effective: map[string]string{"suffix-draft": "on"},
			want:      "",
		},
	}

	for _, tc := range cases {
		t.Run(tc.desc, func(t *testing.T) {
			if got := DisabledReason(tc.name, tc.effective); got != tc.want {
				t.Errorf("DisabledReason(%q, %v) = %q, want %q", tc.name, tc.effective, got, tc.want)
			}
		})
	}
}

func TestFormatSliderValue(t *testing.T) {
	layout := Get()
	lora, ok := layout.Sliders["lora-scale"]
	if !ok {
		t.Fatal("missing lora-scale slider")
	}
	if lora.Min == nil || *lora.Min != 0 || lora.Max == nil || *lora.Max != 2 || lora.Step == nil || *lora.Step != 0.05 || lora.HardMax == nil || *lora.HardMax != 8 {
		t.Fatalf("unexpected lora-scale bounds: %+v", lora)
	}
	for _, tc := range []struct {
		val  float64
		want string
	}{
		{0, "0×"},
		{0.05, "0.05×"},
		{1, "1×"},
		{1.5, "1.5×"},
		{2, "2×"},
	} {
		if got := FormatSliderValue(lora, tc.val); got != tc.want {
			t.Errorf("FormatSliderValue(lora-scale, %v) = %q, want %q", tc.val, got, tc.want)
		}
	}

	idle, ok := layout.Sliders["prompt-cache-idle-s"]
	if !ok {
		t.Fatal("missing prompt-cache-idle-s slider")
	}
	if len(idle.Stops) != 13 || idle.Stops[0] != 0 || idle.Stops[len(idle.Stops)-1] != 21600 {
		t.Fatalf("unexpected prompt-cache-idle-s stops: %v", idle.Stops)
	}
	for _, tc := range []struct {
		val  float64
		want string
	}{
		{0, "evict"},
		{-10, "evict"},
		{45, "45s"},
		{60, "1m"},
		{900, "15m"},
		{3600, "1h"},
		{21600, "6h"},
	} {
		if got := FormatSliderValue(idle, tc.val); got != tc.want {
			t.Errorf("FormatSliderValue(prompt-cache-idle-s, %v) = %q, want %q", tc.val, got, tc.want)
		}
	}
}

func TestGetReturnsDeepCopy(t *testing.T) {
	a := Get()
	a.QuickGroups[0].Keys[0] = "mutated"
	a.Deprecated[0] = "mutated"
	a.HiddenByArch["mistral5"][0] = "mutated"
	a.ModelDefaults["mistral5"]["chunk"] = "mutated"
	m := a.Meta["lora"]
	m.Aliases[0] = "mutated"
	a.Meta["lora"] = m
	*a.Sliders["lora-scale"].Max = 999
	a.DisabledWhen[0].Targets[0] = "mutated"

	b := Get()
	if b.QuickGroups[0].Keys[0] != "weights" {
		t.Errorf("QuickGroups mutated: %q", b.QuickGroups[0].Keys[0])
	}
	if b.Deprecated[0] != "capacity" {
		t.Errorf("Deprecated mutated: %q", b.Deprecated[0])
	}
	if b.HiddenByArch["mistral5"][0] != "ngram" {
		t.Errorf("HiddenByArch mutated: %q", b.HiddenByArch["mistral5"][0])
	}
	if b.ModelDefaults["mistral5"]["chunk"] != "16384" {
		t.Errorf("ModelDefaults mutated: %q", b.ModelDefaults["mistral5"]["chunk"])
	}
	if b.Meta["lora"].Aliases[0] != "lm-head-lora" {
		t.Errorf("Meta mutated: %q", b.Meta["lora"].Aliases[0])
	}
	if *b.Sliders["lora-scale"].Max != 2 {
		t.Errorf("Sliders mutated: %v", *b.Sliders["lora-scale"].Max)
	}
	if b.DisabledWhen[0].Targets[0] != "vision-preprocess-limit" {
		t.Errorf("DisabledWhen mutated: %q", b.DisabledWhen[0].Targets[0])
	}
}
