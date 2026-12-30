// The text formats: engine .conf files, the --help option table, the option reference and Prometheus metrics.
package main

import (
	"faf/webui/internal/profiles"
	"math"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

type option = profiles.Option

type group struct {
	Title   string   `json:"title"`
	Options []option `json:"options"`
}

type metric struct {
	Name   string            `json:"name"`
	Labels map[string]string `json:"labels"`
	Value  float64           `json:"value"`
	key    string            // the sample string as exposed: name or name{slot="0"}
}

type metricsReply struct {
	Metrics []metric          `json:"metrics"`
	Help    map[string]string `json:"help"`
	Type    map[string]string `json:"type"`
}

var (
	sectionRE  = regexp.MustCompile(`^[\d.]+\s+`)
	backtickRE = regexp.MustCompile("`([^`]+)`")
	sampleRE   = regexp.MustCompile(`^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{(.*)\})?[ \t]+(\S+)(?:[ \t]+-?\d+)?$`)
	labelRE    = regexp.MustCompile(`([a-zA-Z_]\w*)="((?:\\.|[^"\\])*)"`)
	unescape   = strings.NewReplacer(`\\`, `\`, `\"`, `"`, `\n`, "\n")
)

func canonical(key string, aliases map[string]string) string {
	return profiles.Canonical(key, aliases)
}

func parseConf(text string, aliases map[string]string) map[string]string {
	return profiles.ParseConf(text, aliases)
}

func editConf(text string, changes map[string]*string, aliases map[string]string) string {
	return profiles.EditConf(text, changes, aliases)
}

func parseHelp(text string) ([]option, map[string]string) {
	return profiles.ParseHelp(text)
}

// Low-level MTP calibration and cost-gating knobs live in a dedicated group to keep the main MTP panel concise
// without dumping them into a catch-all "Other" group.
const mtpCalibGroupTitle = "MTP Calibration & Cost Gating"

var mtpCalibrationOptions = map[string]bool{
	"mtp-margin":            true,
	"mtp-escalating-margin": true,
	"mtp-margin-slope":      true,
	"mtp-lut-mode":          true,
	"mtp-calib":             true,
	"mtp-calib-cache":       true,
	"mtp-calib-cache-file":  true,
	"mtp-verify-latencies":  true,
	"mtp-alpha":             true,
	"mtp-beta":              true,
	"mtp-bias":              true,
	"mtp-lut-step-penalty":  true,
	"mtp-ema-decay":         true,
}

var optionGroupOverrides = map[string]string{
	"lora":            "Model Files & Binary Formats",
	"lora-scale":      "Model Files & Binary Formats",
	"prefix-index":    "Persistent Multi-Tier Prompt Cache",
	"mtp-speculative": "Multi-Token Prediction (MTP) Speculative Drafting",
}

// groupOptions groups by the "### 2.x Title" tables of docs/CONFIGURATION.md; unlisted keys go to "Other".
func groupOptions(options []option, aliases map[string]string, doc string) []group {
	byName := map[string]option{}
	for _, o := range options {
		byName[o.Name] = o
	}
	var groups []group
	used := map[string]bool{}
	reference := false
	for _, line := range strings.Split(doc, "\n") {
		switch {
		case strings.HasPrefix(line, "## "):
			reference = strings.HasPrefix(line, "## 2.")
		case reference && strings.HasPrefix(line, "### "):
			groups = append(groups, group{Title: sectionRE.ReplaceAllString(strings.TrimSpace(line[4:]), "")})
		case reference && len(groups) > 0 && strings.HasPrefix(line, "|"):
			first := strings.Split(line, "|")[1]
			for _, m := range backtickRE.FindAllStringSubmatch(first, -1) {
				key := canonical(m[1], aliases)
				if mtpCalibrationOptions[key] {
					continue
				}
				if _, overridden := optionGroupOverrides[key]; overridden {
					continue
				}
				if o, ok := byName[key]; ok && !used[key] {
					used[key] = true
					last := &groups[len(groups)-1]
					last.Options = append(last.Options, o)
				}
			}
		}
	}
	placeInGroup := func(title, key string) {
		o, ok := byName[key]
		if !ok || used[key] {
			return
		}
		used[key] = true
		for i := range groups {
			if groups[i].Title == title {
				groups[i].Options = append(groups[i].Options, o)
				return
			}
		}
		groups = append(groups, group{Title: title, Options: []option{o}})
	}
	for _, key := range []string{"lora", "lora-scale", "prefix-index", "mtp-speculative"} {
		placeInGroup(optionGroupOverrides[key], key)
	}
	mtpCalib := group{Title: mtpCalibGroupTitle}
	for _, o := range options {
		if mtpCalibrationOptions[o.Name] && !used[o.Name] {
			used[o.Name] = true
			mtpCalib.Options = append(mtpCalib.Options, o)
		}
	}
	if len(mtpCalib.Options) > 0 {
		insertAt := len(groups)
		for i := range groups {
			if strings.Contains(groups[i].Title, "Multi-Token Prediction") {
				insertAt = i + 1
				break
			}
		}
		groups = slices.Insert(groups, insertAt, mtpCalib)
	}
	other := group{Title: "Other"}
	for _, o := range options {
		if !used[o.Name] {
			other.Options = append(other.Options, o)
		}
	}
	return slices.DeleteFunc(append(groups, other), func(g group) bool { return len(g.Options) == 0 })
}

// parseMetrics reads Prometheus text. Non-finite values are dropped (JSON has none).
func parseMetrics(text string) metricsReply {
	reply := metricsReply{Metrics: []metric{}, Help: map[string]string{}, Type: map[string]string{}}
	for _, line := range strings.Split(text, "\n") {
		if rest, ok := strings.CutPrefix(line, "# HELP "); ok {
			name, description, _ := strings.Cut(rest, " ")
			reply.Help[name] = description
			continue
		}
		if rest, ok := strings.CutPrefix(line, "# TYPE "); ok {
			name, kind, _ := strings.Cut(rest, " ")
			reply.Type[name] = strings.TrimSpace(kind)
			continue
		}
		m := sampleRE.FindStringSubmatch(line)
		if m == nil {
			continue
		}
		value, err := strconv.ParseFloat(m[4], 64)
		if err != nil || math.IsInf(value, 0) || math.IsNaN(value) {
			continue
		}
		labels := map[string]string{}
		for _, l := range labelRE.FindAllStringSubmatch(m[3], -1) {
			labels[l[1]] = unescape.Replace(l[2])
		}
		reply.Metrics = append(reply.Metrics, metric{m[1], labels, value, m[1] + m[2]})
	}
	return reply
}
