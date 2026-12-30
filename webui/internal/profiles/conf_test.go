package profiles

import (
	"maps"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func strPtr(s string) *string { return &s }

var testCapacityAlias = map[string]string{"capacity": "slot-capacity"}

func TestCanonical(t *testing.T) {
	if got := Canonical("capacity", testCapacityAlias); got != "slot-capacity" {
		t.Fatalf("Canonical(capacity) = %q, want slot-capacity", got)
	}
	if got := Canonical("port", testCapacityAlias); got != "port" {
		t.Fatalf("Canonical(port) = %q, want port", got)
	}
	if got := Canonical("capacity", nil); got != "capacity" {
		t.Fatalf("Canonical(capacity, nil) = %q, want capacity", got)
	}
}

func TestParseConf(t *testing.T) {
	text := "# top comment\n capacity=5 # trailing\r\nport = 5300\nnoequals\n = orphan\nexpr = a=b # eq inside value\n"
	got := ParseConf(text, testCapacityAlias)
	want := map[string]string{
		"slot-capacity": "5",
		"port":          "5300",
		"expr":          "a=b",
	}
	if !maps.Equal(got, want) {
		t.Fatalf("ParseConf got %v, want %v", got, want)
	}
}

func TestEditConfPreservesCommentsOrderAliasAndCRLF(t *testing.T) {
	text := "# top\ncapacity = 262144     # per slot\n\nchunk=4096\nmtp = on # keep\nport = 5300\n"
	got := EditConf(text, map[string]*string{
		"slot-capacity": strPtr("8192"),
		"chunk":         strPtr("1024"),
		"mtp":           nil,
		"thinking":      strPtr("off"),
		"uncensor":      nil,
		"api-key":       strPtr("k"),
	}, testCapacityAlias)
	want := "# top\ncapacity = 8192     # per slot\n\nchunk=1024\nport = 5300\napi-key = k\nthinking = off\n"
	if got != want {
		t.Fatalf("EditConf got %q, want %q", got, want)
	}

	gotCRLF := EditConf("port = 1\r\nchunk = 2", map[string]*string{
		"port": strPtr("9"),
		"mtp":  strPtr("on"),
	}, nil)
	wantCRLF := "port = 9\r\nchunk = 2\nmtp = on\n"
	if gotCRLF != wantCRLF {
		t.Fatalf("EditConf CRLF got %q, want %q", gotCRLF, wantCRLF)
	}

	gotEmpty := EditConf("port =# x", map[string]*string{"port": strPtr("9")}, nil)
	if gotEmpty != "port = 9 # x" {
		t.Fatalf("EditConf empty value got %q, want %q", gotEmpty, "port = 9 # x")
	}

	gotDelOnly := EditConf("port = 1\r\nchunk = 2\r\n", map[string]*string{"port": nil}, nil)
	if gotDelOnly != "chunk = 2\r\n" {
		t.Fatalf("EditConf delete got %q, want %q", gotDelOnly, "chunk = 2\r\n")
	}
}

func TestOptionChoicesParity(t *testing.T) {
	want := map[string][]string{
		"prompt-cache":        {"on", "ram", "off"},
		"low-memory":          {"adapt", "fail"},
		"gdn-precision":       {"exact", "half-u", "half", "fast"},
		"attention-precision": {"bf16x2", "bf16"},
		"kv-cache":            {"bf16", "q8"},
		"mtp-gate-rule":       {"cost", "margin"},
		"sampled-gate":        {"cost", "margin"},
		"mtp-lut-mode":        {"auto", "static"},
		"mtp-speculative":     {"auto", "on", "off"},
		"log-level":           {"error", "warn", "info", "debug"},
		"log-format":          {"text", "json"},
		"literal-tags":        {"auto", "on", "off"},
		"think-nudge-wording": {"commit", "decide"},
	}
	if len(OptionChoices) != len(want) {
		t.Fatalf("OptionChoices len = %d, want %d", len(OptionChoices), len(want))
	}
	for k, w := range want {
		got, ok := OptionChoices[k]
		if !ok {
			t.Errorf("missing OptionChoices[%q]", k)
			continue
		}
		if !slices.Equal(got, w) {
			t.Errorf("OptionChoices[%q] = %v, want %v", k, got, w)
		}
	}
}

func TestParseHelpFixture(t *testing.T) {
	help, err := os.ReadFile(filepath.Join("..", "..", "testdata", "help.txt"))
	if err != nil {
		t.Fatal(err)
	}
	options, aliases := ParseHelp(string(help))
	wantAliases := map[string]string{
		"capacity":           "slot-capacity",
		"lm-head-lora":       "lora",
		"lm-head-lora-scale": "lora-scale",
	}
	if !maps.Equal(aliases, wantAliases) {
		t.Fatalf("aliases = %v, want %v", aliases, wantAliases)
	}
	byName, kindsSeen := map[string]Option{}, map[string]bool{}
	for _, o := range options {
		byName[o.Name], kindsSeen[o.Kind] = o, true
		if o.Help == "" || o.Default == "" || o.Secret != (o.Name == "api-key") {
			t.Errorf("bad option %+v", o)
		}
	}
	slot := byName["slot-capacity"]
	if slot.Kind != "int" || slot.Lo == nil || *slot.Lo != 4096 || slot.Hi == nil || *slot.Hi != 1048576 ||
		slot.Default != "262144" || slot.Help != "positions per slot/session (at most 262144 x rope-yarn-factor)" {
		t.Errorf("slot-capacity = %+v", slot)
	}
	if _, ok := byName["capacity"]; ok || byName["think-nudge-rate"].Lo == nil || *byName["think-nudge-rate"].Lo != 0.01 ||
		len(kindsSeen) != 7 || byName["weights"].Lo != nil {
		t.Errorf("aliases/ranges/kinds mismatch: %v", kindsSeen)
	}
	for name, wantChoices := range OptionChoices {
		o, ok := byName[name]
		if !ok {
			t.Errorf("missing option %q", name)
			continue
		}
		if !slices.Equal(o.Choices, wantChoices) || !slices.Contains(o.Choices, o.Default) {
			t.Errorf("option %q choices = %v (default %q), want %v", name, o.Choices, o.Default, wantChoices)
		}
	}
	if lit := byName["literal-tags"]; !slices.Equal(lit.Choices, []string{"auto", "on", "off"}) {
		t.Errorf("literal-tags choices = %v", lit.Choices)
	}
}

func TestParseHelpAutoOnOffFallback(t *testing.T) {
	sample := "  --custom-mode auto|on|off  (default auto)\n      mode description\n"
	opts, aliases := ParseHelp(sample)
	if len(aliases) != 0 || len(opts) != 1 {
		t.Fatalf("got opts=%+v aliases=%v", opts, aliases)
	}
	if opts[0].Kind != "text" || !slices.Equal(opts[0].Choices, []string{"auto", "on", "off"}) || opts[0].Help != "mode description" {
		t.Fatalf("unexpected option %+v", opts[0])
	}
}

func TestLoadHelpOptions(t *testing.T) {
	helpPath, err := filepath.Abs(filepath.Join("..", "..", "testdata", "help.txt"))
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	okScript := filepath.Join(dir, "ok.sh")
	if err := os.WriteFile(okScript, []byte("#!/bin/sh\ncat '"+helpPath+"'\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	opts, aliases, err := LoadHelpOptions(okScript)
	if err != nil {
		t.Fatalf("LoadHelpOptions ok failed: %v", err)
	}
	if len(opts) == 0 || aliases["capacity"] != "slot-capacity" {
		t.Fatalf("unexpected LoadHelpOptions result: len(opts)=%d aliases=%v", len(opts), aliases)
	}

	emptyScript := filepath.Join(dir, "empty.sh")
	if err := os.WriteFile(emptyScript, []byte("#!/bin/sh\necho nothing\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if _, _, err := LoadHelpOptions(emptyScript); err == nil {
		t.Fatal("expected error for empty --help output")
	}

	failScript := filepath.Join(dir, "fail.sh")
	if err := os.WriteFile(failScript, []byte("#!/bin/sh\necho boom >&2\nexit 2\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if _, _, err := LoadHelpOptions(failScript); err == nil {
		t.Fatal("expected error for failing checker")
	}

	if _, _, err := LoadHelpOptions(filepath.Join(dir, "missing")); err == nil {
		t.Fatal("expected error for missing checker")
	}
}
