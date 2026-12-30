// Package confschema embeds the single declarative settings layout and metadata
// schema shared between the WebUI (via /api/schema) and `faf tui`.
package confschema

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"
	"sync"
)

//go:embed layout.json
var layoutJSON []byte

// Layout describes the full declarative settings schema.
type Layout struct {
	QuickGroups       []GroupDef                   `json:"quick_groups"`
	AdvancedGroups    []GroupDef                   `json:"advanced_groups"`
	Deprecated        []string                     `json:"deprecated"`
	DeprecatedAliases []string                     `json:"deprecated_aliases"`
	HiddenByArch      map[string][]string          `json:"hidden_by_arch"`
	ModelDefaults     map[string]map[string]string `json:"model_defaults"`
	Meta              map[string]OptionMeta        `json:"meta"`
	Sliders           map[string]SliderDef         `json:"sliders"`
	DisabledWhen      []DisabledRule               `json:"disabled_when"`
}

// GroupDef defines one display group of configuration options.
type GroupDef struct {
	ID       string   `json:"id"`
	Title    string   `json:"title"`
	Subtitle string   `json:"subtitle"`
	Keys     []string `json:"keys"`
}

// OptionMeta holds display copy and metadata for a single configuration option.
type OptionMeta struct {
	Label        string            `json:"label"`
	Desc         string            `json:"desc"`
	Unit         string            `json:"unit,omitempty"`
	Wide         bool              `json:"wide,omitempty"`
	Aliases      []string          `json:"aliases,omitempty"`
	ChoicesLabel map[string]string `json:"choices_label,omitempty"`
}

// SliderDef describes slider behavior for a numeric option.
type SliderDef struct {
	Mode      string    `json:"mode"`
	Min       *float64  `json:"min,omitempty"`
	Max       *float64  `json:"max,omitempty"`
	Step      *float64  `json:"step,omitempty"`
	HardMax   *float64  `json:"hard_max,omitempty"`
	Stops     []int     `json:"stops,omitempty"`
	Unit      string    `json:"unit,omitempty"`
	MinLabel  string    `json:"min_label,omitempty"`
	MaxLabel  string    `json:"max_label,omitempty"`
	ZeroLabel string    `json:"zero_label,omitempty"`
	Marks     []MarkDef `json:"marks,omitempty"`
}

// MarkDef describes one labeled tick mark on a slider.
type MarkDef struct {
	Value float64 `json:"value"`
	Label string  `json:"label"`
}

// DisabledRule declaratively specifies when one or more options are inactive.
type DisabledRule struct {
	Targets        []string `json:"targets,omitempty"`
	TargetPrefixes []string `json:"target_prefixes,omitempty"`
	Exclude        []string `json:"exclude,omitempty"`
	WhenKey        string   `json:"when_key"`
	DefaultValue   string   `json:"default_value,omitempty"`
	Op             string   `json:"op"`
	Value          string   `json:"value,omitempty"`
	Reason         string   `json:"reason"`
}

type parsedSchema struct {
	layout            Layout
	deprecated        map[string]bool
	deprecatedAliases map[string]bool
	hiddenByArch      map[string]map[string]bool
}

var (
	schemaOnce sync.Once
	schemaData parsedSchema
)

func load() *parsedSchema {
	schemaOnce.Do(func() {
		var l Layout
		if err := json.Unmarshal(layoutJSON, &l); err != nil {
			panic(fmt.Sprintf("confschema: invalid embedded layout.json: %v", err))
		}
		dep := make(map[string]bool, len(l.Deprecated))
		for _, k := range l.Deprecated {
			dep[k] = true
		}
		depAliases := make(map[string]bool, len(l.DeprecatedAliases))
		for _, k := range l.DeprecatedAliases {
			depAliases[k] = true
		}
		hidden := make(map[string]map[string]bool, len(l.HiddenByArch))
		for arch, keys := range l.HiddenByArch {
			set := make(map[string]bool, len(keys))
			for _, k := range keys {
				set[k] = true
			}
			hidden[arch] = set
		}
		schemaData = parsedSchema{
			layout:            l,
			deprecated:        dep,
			deprecatedAliases: depAliases,
			hiddenByArch:      hidden,
		}
	})
	return &schemaData
}

func cloneFloatPtr(p *float64) *float64 {
	if p == nil {
		return nil
	}
	v := *p
	return &v
}

func cloneGroups(in []GroupDef) []GroupDef {
	if in == nil {
		return nil
	}
	out := make([]GroupDef, len(in))
	for i, g := range in {
		g.Keys = slices.Clone(g.Keys)
		out[i] = g
	}
	return out
}

func cloneLayout(in Layout) Layout {
	out := Layout{
		QuickGroups:       cloneGroups(in.QuickGroups),
		AdvancedGroups:    cloneGroups(in.AdvancedGroups),
		Deprecated:        slices.Clone(in.Deprecated),
		DeprecatedAliases: slices.Clone(in.DeprecatedAliases),
	}
	if in.HiddenByArch != nil {
		out.HiddenByArch = make(map[string][]string, len(in.HiddenByArch))
		for arch, keys := range in.HiddenByArch {
			out.HiddenByArch[arch] = slices.Clone(keys)
		}
	}
	if in.ModelDefaults != nil {
		out.ModelDefaults = make(map[string]map[string]string, len(in.ModelDefaults))
		for arch, defs := range in.ModelDefaults {
			out.ModelDefaults[arch] = maps.Clone(defs)
		}
	}
	if in.Meta != nil {
		out.Meta = make(map[string]OptionMeta, len(in.Meta))
		for k, m := range in.Meta {
			m.Aliases = slices.Clone(m.Aliases)
			m.ChoicesLabel = maps.Clone(m.ChoicesLabel)
			out.Meta[k] = m
		}
	}
	if in.Sliders != nil {
		out.Sliders = make(map[string]SliderDef, len(in.Sliders))
		for k, s := range in.Sliders {
			s.Min = cloneFloatPtr(s.Min)
			s.Max = cloneFloatPtr(s.Max)
			s.Step = cloneFloatPtr(s.Step)
			s.HardMax = cloneFloatPtr(s.HardMax)
			s.Stops = slices.Clone(s.Stops)
			s.Marks = slices.Clone(s.Marks)
			out.Sliders[k] = s
		}
	}
	if in.DisabledWhen != nil {
		out.DisabledWhen = make([]DisabledRule, len(in.DisabledWhen))
		for i, r := range in.DisabledWhen {
			r.Targets = slices.Clone(r.Targets)
			r.TargetPrefixes = slices.Clone(r.TargetPrefixes)
			r.Exclude = slices.Clone(r.Exclude)
			out.DisabledWhen[i] = r
		}
	}
	return out
}

// Get returns a deep copy of the embedded settings layout schema.
func Get() Layout {
	return cloneLayout(load().layout)
}

// IsDeprecated reports whether name is a deprecated engine configuration option.
func IsDeprecated(name string) bool {
	return load().deprecated[name]
}

// IsDeprecatedAlias reports whether name is a deprecated alias option.
func IsDeprecatedAlias(name string) bool {
	return load().deprecatedAliases[name]
}

// IsHidden reports whether name should be hidden for the given model architecture.
func IsHidden(arch, name string) bool {
	if arch == "" {
		return false
	}
	return load().hiddenByArch[arch][name]
}

// EffectiveDefault returns the architecture-specific default override for name
// when defined, or baseDefault otherwise.
func EffectiveDefault(name, arch, baseDefault string) string {
	if arch != "" {
		if defs, ok := load().layout.ModelDefaults[arch]; ok {
			if v, ok := defs[name]; ok {
				return v
			}
		}
	}
	return baseDefault
}

func effOrDefault(effective map[string]string, key, fallback string) string {
	if effective != nil {
		if v, ok := effective[key]; ok {
			return v
		}
	}
	return fallback
}

func ruleTargets(rule DisabledRule, name string) bool {
	if slices.Contains(rule.Exclude, name) {
		return false
	}
	if slices.Contains(rule.Targets, name) {
		return true
	}
	for _, prefix := range rule.TargetPrefixes {
		if strings.HasPrefix(name, prefix) {
			return true
		}
	}
	return false
}

func ruleMatches(rule DisabledRule, effective map[string]string) bool {
	val := effOrDefault(effective, rule.WhenKey, rule.DefaultValue)
	switch rule.Op {
	case "empty_or_eq":
		trimmed := strings.TrimSpace(val)
		return trimmed == "" || trimmed == rule.Value
	case "eq":
		return val == rule.Value
	case "neq":
		return val != rule.Value
	case "le_zero":
		n, err := strconv.ParseFloat(strings.TrimSpace(val), 64)
		return err != nil || math.IsNaN(n) || math.IsInf(n, 0) || n <= 0
	default:
		return false
	}
}

// DisabledReason returns the human-readable reason option name is inactive
// under effective settings, or "" when it is active.
func DisabledReason(name string, effective map[string]string) string {
	for _, rule := range load().layout.DisabledWhen {
		if ruleTargets(rule, name) && ruleMatches(rule, effective) {
			return rule.Reason
		}
	}
	return ""
}

// FormatSliderValue formats a slider value according to def.
func FormatSliderValue(def SliderDef, val float64) string {
	if math.IsNaN(val) || math.IsInf(val, 0) {
		return ""
	}
	if def.Mode == "stops" {
		if val <= 0 {
			if def.ZeroLabel != "" {
				return def.ZeroLabel
			}
			return "0" + def.Unit
		}
		if def.Unit == "s" && val == math.Trunc(val) {
			s := int(val)
			if s%3600 == 0 {
				return fmt.Sprintf("%dh", s/3600)
			}
			if s%60 == 0 {
				return fmt.Sprintf("%dm", s/60)
			}
			return fmt.Sprintf("%ds", s)
		}
		return strconv.FormatFloat(val, 'f', -1, 64) + def.Unit
	}
	rounded := math.Round(val*100) / 100
	if rounded == 0 {
		rounded = 0
	}
	return strconv.FormatFloat(rounded, 'f', -1, 64) + def.Unit
}
