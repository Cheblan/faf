// Shared .conf parsing/editing and --help option schema helpers, kept in parity with webui/conf.go.
package profiles

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"maps"
	"os/exec"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"
)

const helpTimeout = 5 * time.Second

// Option describes one canonical engine configuration option parsed from --help.
type Option struct {
	Name    string   `json:"name"`
	Kind    string   `json:"kind"`
	Lo      *float64 `json:"lo"`
	Hi      *float64 `json:"hi"`
	Default string   `json:"default"`
	Help    string   `json:"help"`
	Secret  bool     `json:"secret"`
	Choices []string `json:"choices,omitempty"`
}

var (
	helpRE = regexp.MustCompile(`^  --(\S+) (N|X|auto\|on\|off|on\|off|PATH\|off|PATH|TEXT\|off|TEXT)(?: \[(\S+), (\S+)\])?` +
		`  \((?:default (.*)|alias for --(\S+))\)$`)
	optionKinds = map[string]string{"N": "int", "X": "number", "auto|on|off": "text", "on|off": "onoff", "PATH": "path",
		"PATH|off": "path_or_off", "TEXT": "text", "TEXT|off": "text_or_off"}
	// OptionChoices enumerates the valid values for text-typed enum options (exact parity with webui/conf.go).
	OptionChoices = map[string][]string{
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
)

// Canonical returns the canonical option name for key using aliases.
func Canonical(key string, aliases map[string]string) string {
	if name, ok := aliases[key]; ok {
		return name
	}
	return key
}

// ParseConf returns {canonical key: value}, split the way serve/server_config.cpp load_file does it.
func ParseConf(text string, aliases map[string]string) map[string]string {
	values := map[string]string{}
	for _, line := range strings.Split(text, "\n") {
		code, _, _ := strings.Cut(line, "#")
		key, value, eq := strings.Cut(code, "=")
		if key = strings.Trim(key, " \t\r"); eq && key != "" {
			values[Canonical(key, aliases)] = strings.Trim(value, " \t\r")
		}
	}
	return values
}

// EditConf applies {canonical key: value, or nil to remove} keeping comments, order and the spelling (alias) of
// each line. New keys go at the end.
func EditConf(text string, changes map[string]*string, aliases map[string]string) string {
	var out []string
	seen := map[string]bool{}
	for _, line := range strings.Split(text, "\n") {
		body, cr := strings.CutSuffix(line, "\r")
		code, comment, mark := strings.Cut(body, "#")
		key, rest, eq := strings.Cut(code, "=")
		name := Canonical(strings.Trim(key, " \t"), aliases)
		if value, ok := changes[name]; eq && ok {
			seen[name] = true
			if value == nil {
				continue
			}
			lead, trail := " ", ""
			if strings.Trim(rest, " \t") != "" {
				lead = rest[:len(rest)-len(strings.TrimLeft(rest, " \t"))]
				trail = rest[len(strings.TrimRight(rest, " \t")):]
			} else if mark {
				trail = " "
			}
			line = key + "=" + lead + *value + trail
			if mark {
				line += "#" + comment
			}
			if cr {
				line += "\r"
			}
		}
		out = append(out, line)
	}
	var added []string
	for _, name := range slices.Sorted(maps.Keys(changes)) {
		if value := changes[name]; value != nil && !seen[name] {
			added = append(added, name+" = "+*value)
		}
	}
	if len(added) > 0 {
		if len(out) > 0 && out[len(out)-1] == "" {
			out = out[:len(out)-1]
		}
		out = append(append(out, added...), "")
	}
	return strings.Join(out, "\n")
}

// ParseHelp reads the engine's --help option table: the options without aliases, and {alias: canonical}.
func ParseHelp(text string) ([]Option, map[string]string) {
	var options []Option
	aliases := map[string]string{}
	described := false // the lines that follow belong to the last option
	number := func(s string) *float64 {
		v, err := strconv.ParseFloat(s, 64)
		if err != nil {
			return nil
		}
		return &v
	}
	for _, line := range strings.Split(text, "\n") {
		if m := helpRE.FindStringSubmatch(line); m != nil {
			name, placeholder, aliasFor := m[1], m[2], m[6]
			described = aliasFor == ""
			if !described {
				aliases[name] = aliasFor
				continue
			}
			var choices []string
			if c, ok := OptionChoices[name]; ok {
				choices = slices.Clone(c)
			} else if strings.Contains(placeholder, "|") && placeholder != "on|off" && placeholder != "PATH|off" && placeholder != "TEXT|off" {
				choices = strings.Split(placeholder, "|")
			}
			options = append(options, Option{Name: name, Kind: optionKinds[placeholder], Lo: number(m[3]), Hi: number(m[4]),
				Default: m[5], Secret: name == "api-key", Choices: choices})
		} else if described && strings.HasPrefix(line, "      ") {
			last := &options[len(options)-1]
			last.Help = strings.TrimSpace(last.Help + " " + strings.TrimSpace(line))
		}
	}
	return options, aliases
}

// LoadHelpOptions runs checker --help with a short timeout and parses it with ParseHelp.
func LoadHelpOptions(checker string) ([]Option, map[string]string, error) {
	return LoadHelpOptionsWithModelsDir(checker, "")
}

// LoadHelpOptionsWithModelsDir runs checker [--models-dir <dir>] --help and parses it with ParseHelp.
func LoadHelpOptionsWithModelsDir(checker, modelsDir string) ([]Option, map[string]string, error) {
	if checker == "" {
		checker = DefaultChecker
	}
	ctx, cancel := context.WithTimeout(context.Background(), helpTimeout)
	defer cancel()
	args := []string{"--help"}
	if strings.TrimSpace(modelsDir) != "" {
		args = []string{"--models-dir", modelsDir, "--help"}
	}
	cmd := exec.CommandContext(ctx, checker, args...)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		if errors.Is(ctx.Err(), context.DeadlineExceeded) {
			return nil, nil, fmt.Errorf("%s --help timed out after %s", checker, helpTimeout)
		}
		msg := strings.TrimSpace(stderr.String())
		if msg == "" {
			msg = err.Error()
		}
		return nil, nil, fmt.Errorf("%s --help failed: %s", checker, msg)
	}
	options, aliases := ParseHelp(stdout.String())
	if len(options) == 0 {
		return nil, nil, fmt.Errorf("%s --help returned no options", checker)
	}
	return options, aliases, nil
}
