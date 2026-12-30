// Interactive Settings state, grouping, validation, adjustment, rendering, and
// atomic save logic for `faf tui` — mirroring webui/frontend/src/Settings.jsx.
package main

import (
	"errors"
	"fmt"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"

	"faf/webui/internal/loras"
	"faf/webui/internal/models"
	"faf/webui/internal/profiles"
)

type settingGroup struct {
	id       string
	title    string
	subtitle string
	keys     []string
}

type settingRow struct {
	isHeader bool
	header   string
	subtitle string
	advanced bool
	opt      profiles.Option
}

var quickSettingGroups = []settingGroup{
	{
		id:       "quick-model",
		title:    "Model & Adapter",
		subtitle: "Model weights, optional vision tower, and LoRA adapter.",
		keys:     []string{"weights", "vision", "lora", "lora-scale"},
	},
	{
		id:       "quick-capacity",
		title:    "Capacity & Concurrency",
		subtitle: "Concurrent request slots, context limits, and KV cache precision.",
		keys:     []string{"total-slots", "slot-capacity", "total-capacity", "kv-cache", "rope-yarn-factor"},
	},
	{
		id:       "quick-cache",
		title:    "Prompt Cache",
		subtitle: "Reuse repeated prompt prefixes in RAM and optionally on disk.",
		keys:     []string{"prompt-cache", "prompt-cache-gib", "prompt-cache-ram-margin-gib", "prompt-cache-write-gib-per-hour", "prompt-cache-idle-s", "prompt-cache-dir"},
	},
	{
		id:       "quick-server",
		title:    "Server & Behavior",
		subtitle: "Network listener, authentication, model naming, and draft vocabulary filter.",
		keys:     []string{"host", "port", "api-key", "model-id", "model-aliases", "mtp-vocab-filter"},
	},
	{
		id:       "quick-sampling",
		title:    "Sampling Defaults",
		subtitle: "Applied only when an API request omits sampling parameters.",
		keys: []string{
			"temperature",
			"top-p",
			"top-k",
			"min-p",
			"presence-penalty",
			"frequency-penalty",
			"repetition-penalty",
			"penalty-last-n",
		},
	},
}

var advancedSettingGroups = []settingGroup{
	{
		id:       "adv-model-files",
		title:    "Model Internals",
		subtitle: "Tokenizer and companion n-gram table paths (set automatically by downloads).",
		keys:     []string{"tokenizer", "ngram"},
	},
	{
		id:       "adv-memory",
		title:    "Memory & Scheduling",
		subtitle: "Cache precision, chunking, and multi-slot prefill fairness.",
		keys: []string{
			"gdn-precision",
			"attention-precision",
			"chunk",
			"chunk-shared",
			"prefill-yield",
			"share-running-prefill",
			"low-memory",
		},
	},
	{
		id:       "adv-cache-tuning",
		title:    "Prompt, N-gram & Vision Tuning",
		subtitle: "Eviction, disk budgets, checkpoints, n-gram memory, and image decoding limits.",
		keys: []string{
			"prefix-index",
			"prompt-cache-disk-free-gib",
			"prompt-cache-checkpoints",
			"prompt-cache-delta-max-tokens",
			"ngram-cache-rows",
			"ngram-in-ram",
			"vision-preprocess-limit",
		},
	},
	{
		id:       "adv-speculative",
		title:    "Speculative Decoding & Heads",
		subtitle: "MTP draft heads, suffix drafting, and screened output head settings.",
		keys: []string{
			"mtp",
			"mtp-draft",
			"mtp-gate-rule",
			"sampled-gate",
			"mtp-speculative",
			"mtp-margin",
			"mtp-escalating-margin",
			"mtp-margin-slope",
			"mtp-calib",
			"mtp-calib-cache",
			"suffix-draft",
			"suffix-draft-max",
			"suffix-min-match",
			"draft-head-2stage",
			"lm-head-2stage",
		},
	},
	{
		id:       "adv-guards",
		title:    "Reasoning & Tool Guards",
		subtitle: "Loop detection, end-of-turn protection, tag parsing, and preset specs.",
		keys: []string{
			"thinking",
			"thinking-cap",
			"thinking-cap-grace",
			"think-nudge",
			"think-nudge-rate",
			"think-nudge-min-tokens",
			"think-nudge-wording",
			"think-end-guard",
			"text-end-guard",
			"think-close-on-call",
			"think-loop-abort",
			"tool-loop-guard",
			"literal-tags",
			"uncensor-spec",
		},
	},
	{
		id:       "adv-server",
		title:    "Server & Logging",
		subtitle: "Request read timeouts and structured log output.",
		keys:     []string{"request-read-timeout-s", "log-level", "log-format"},
	},
}

var deprecatedSettingFlags = map[string]bool{
	"capacity":             true,
	"lm-head-lora":         true,
	"lm-head-lora-scale":   true,
	"mtp-lut-mode":         true,
	"mtp-calib-cache-file": true,
	"mtp-verify-latencies": true,
	"mtp-alpha":            true,
	"mtp-beta":             true,
	"mtp-bias":             true,
	"mtp-lut-step-penalty": true,
	"mtp-ema-decay":        true,
	"capture-dir":          true,
}

var deprecatedAliasFlags = map[string]bool{
	"capacity":           true,
	"lm-head-lora":       true,
	"lm-head-lora-scale": true,
}

var settingStaticAliases = map[string][]string{
	"lora":          {"lm-head-lora"},
	"lora-scale":    {"lm-head-lora-scale"},
	"slot-capacity": {"capacity"},
}

var hiddenSettingByArch = map[string]map[string]bool{
	"mistral5": {
		"ngram":               true,
		"ngram-cache-rows":    true,
		"ngram-in-ram":        true,
		"gdn-precision":       true,
		"rope-yarn-factor":    true,
		"literal-tags":        true,
		"think-close-on-call": true,
	},
}

var settingLabels = map[string]string{
	"weights":                         "Model weights",
	"tokenizer":                       "Tokenizer",
	"ngram":                           "N-gram table",
	"lora":                            "LoRA adapter",
	"lora-scale":                      "LoRA strength",
	"vision":                          "Vision tower",
	"total-slots":                     "Concurrent slots",
	"slot-capacity":                   "Context per slot",
	"total-capacity":                  "Total shared capacity",
	"rope-yarn-factor":                "Context extension (YaRN)",
	"prompt-cache":                    "Prompt cache mode",
	"prompt-cache-gib":                "Disk cache size limit",
	"prompt-cache-dir":                "Disk cache folder",
	"host":                            "Listen address",
	"port":                            "Server port",
	"api-key":                         "API key",
	"model-id":                        "Model ID",
	"model-aliases":                   "Model aliases",
	"thinking":                        "Thinking by default",
	"thinking-cap":                    "Default thinking cap",
	"mtp-vocab-filter":                "Draft vocabulary filter",
	"temperature":                     "Temperature",
	"top-p":                           "Top-p",
	"top-k":                           "Top-k",
	"min-p":                           "Min-p",
	"presence-penalty":                "Presence penalty",
	"frequency-penalty":               "Frequency penalty",
	"repetition-penalty":              "Repetition penalty",
	"penalty-last-n":                  "Penalty window",
	"kv-cache":                        "KV cache precision",
	"gdn-precision":                   "GDN prefill precision",
	"attention-precision":             "Attention prefill precision",
	"chunk":                           "Prefill chunk size",
	"chunk-shared":                    "Shared prefill chunk",
	"prefill-yield":                   "Prefill yield batches",
	"share-running-prefill":           "Share running prefill",
	"low-memory":                      "Low-memory behavior",
	"prefix-index":                    "GPU prefix index",
	"prompt-cache-ram-margin-gib":     "RAM headroom margin",
	"prompt-cache-idle-s":             "Idle flush delay",
	"prompt-cache-write-gib-per-hour": "Disk write budget",
	"prompt-cache-disk-free-gib":      "Minimum free disk space",
	"prompt-cache-checkpoints":        "Checkpoints per chain",
	"prompt-cache-delta-max-tokens":   "Delta save limit",
	"ngram-cache-rows":                "N-gram LRU cache",
	"ngram-in-ram":                    "Pin n-gram table in RAM",
	"vision-preprocess-limit":         "Vision concurrency limit",
	"mtp":                             "MTP drafting",
	"mtp-draft":                       "Max MTP drafts",
	"mtp-gate-rule":                   "Greedy gate rule",
	"sampled-gate":                    "Sampled gate rule",
	"mtp-speculative":                 "Speculative sampling",
	"mtp-margin":                      "MTP logit margin",
	"mtp-escalating-margin":           "Escalating margin",
	"mtp-margin-slope":                "Escalating margin slope",
	"mtp-calib":                       "MTP startup calibration",
	"mtp-calib-cache":                 "Cache MTP calibration",
	"suffix-draft":                    "Suffix drafting",
	"suffix-draft-max":                "Max suffix drafts",
	"suffix-min-match":                "Minimum suffix match",
	"draft-head-2stage":               "2-stage draft head",
	"lm-head-2stage":                  "2-stage verify head",
	"thinking-cap-grace":              "Thinking cap grace",
	"think-nudge":                     "Thinking loop nudge",
	"think-nudge-rate":                "Nudge repeat threshold",
	"think-nudge-min-tokens":          "Nudge minimum tokens",
	"think-nudge-wording":             "Nudge phrasing",
	"think-end-guard":                 "Thinking end guard",
	"text-end-guard":                  "Text end guard",
	"think-close-on-call":             "Close think on tool call",
	"think-loop-abort":                "Abort thinking loops",
	"tool-loop-guard":                 "Abort tool call loops",
	"literal-tags":                    "Literal inline tags",
	"uncensor-spec":                   "Uncensor spec",
	"request-read-timeout-s":          "Request read timeout",
	"log-level":                       "Log level",
	"log-format":                      "Log format",
}

var settingUnits = map[string]string{
	"lora-scale":                      "×",
	"total-slots":                     "slots",
	"slot-capacity":                   "tokens",
	"total-capacity":                  "tokens",
	"rope-yarn-factor":                "×",
	"prompt-cache-gib":                "GiB",
	"thinking-cap":                    "tokens",
	"penalty-last-n":                  "tokens",
	"chunk":                           "tokens",
	"chunk-shared":                    "tokens",
	"prompt-cache-ram-margin-gib":     "GiB",
	"prompt-cache-idle-s":             "s",
	"prompt-cache-write-gib-per-hour": "GiB/h",
	"prompt-cache-disk-free-gib":      "GiB",
	"prompt-cache-delta-max-tokens":   "tokens",
	"suffix-draft-max":                "tokens",
	"suffix-min-match":                "tokens",
	"thinking-cap-grace":              "tokens",
	"think-nudge-min-tokens":          "tokens",
	"request-read-timeout-s":          "s",
}

var settingDescs = map[string]string{
	"weights":                         "Path to the converted .faf model weights file.",
	"tokenizer":                       "Path to tokenizer.json matching this model.",
	"ngram":                           "Path to the companion n-gram lookup table file.",
	"lora":                            "Optional adapter folder to adjust model behavior (off = none).",
	"lora-scale":                      "LoRA adapter strength (1 = standard, 0 = no effect).",
	"vision":                          "Path to vision.faf / vision.strixw for image input (off = disabled).",
	"total-slots":                     "Number of requests processed concurrently.",
	"slot-capacity":                   "Max token history per conversation slot.",
	"total-capacity":                  "Global token pool ceiling across all slots (0 = unconstrained).",
	"rope-yarn-factor":                "Multiplies trained context length (1 = standard range).",
	"prompt-cache":                    "Reuse prompt states: on (RAM+disk), ram (RAM only), or off.",
	"prompt-cache-gib":                "Max disk space for saved prompt cache entries (0 = off).",
	"prompt-cache-dir":                "Directory for saved prompt cache entries.",
	"host":                            "Network interface address the API server binds to.",
	"port":                            "TCP port for the OpenAI-compatible API.",
	"api-key":                         "Optional bearer token for API requests (off = no auth).",
	"model-id":                        "Primary model name reported by /v1/models.",
	"model-aliases":                   "Comma-separated extra names accepted by the API (off = none).",
	"thinking":                        "Enable reasoning blocks when a request omits the setting.",
	"thinking-cap":                    "Max reasoning tokens per reply when unspecified (0 = no cap).",
	"mtp-vocab-filter":                "Limit draft tokens to selected languages (final output unchanged).",
	"temperature":                     "Sampling randomness when omitted (0 = greedy).",
	"top-p":                           "Nucleus sampling probability cutoff when omitted.",
	"top-k":                           "Keep only the k most likely tokens (0 = off).",
	"min-p":                           "Drop tokens below min-p × top probability (0 = off).",
	"presence-penalty":                "Discourage repeating tokens already seen in the reply.",
	"frequency-penalty":               "Penalize tokens by how often they already appeared.",
	"repetition-penalty":              "Scale logits of repeated generated tokens (1 = off).",
	"penalty-last-n":                  "Recent generated tokens checked by penalties (0 = entire reply).",
	"kv-cache":                        "KV cache precision (q8 uses ~56% of bf16 memory).",
	"gdn-precision":                   "Numeric precision for linear-attention state products.",
	"attention-precision":             "Numeric precision for prefill P × V products.",
	"chunk":                           "Max tokens per solo prefill slice.",
	"chunk-shared":                    "Smaller prefill chunk while other slots decode (0 = full chunk).",
	"prefill-yield":                   "Decode verify steps run between concurrent prefill chunks.",
	"share-running-prefill":           "Reuse an in-flight prefill prefix (>= 1,024 tokens) across slots.",
	"low-memory":                      "Adapt RAM caches down at startup or fail when headroom is short.",
	"prefix-index":                    "Share page-aligned KV prefixes across active requests.",
	"prompt-cache-ram-margin-gib":     "Minimum free host RAM kept while caching.",
	"prompt-cache-idle-s":             "Idle delay before flushing RAM cache to disk (0 = evict-only).",
	"prompt-cache-write-gib-per-hour": "Max disk cache write rate per hour (0 = unlimited).",
	"prompt-cache-disk-free-gib":      "Stop writing cache files below this free disk space.",
	"prompt-cache-checkpoints":        "Intermediate prompt checkpoints kept per conversation.",
	"prompt-cache-delta-max-tokens":   "Store incremental deltas up to this size (0 = whole entries).",
	"ngram-cache-rows":                "LRU rows cached in RAM when reading n-gram from disk (0 = none).",
	"ngram-in-ram":                    "Pin the entire n-gram table in host RAM.",
	"vision-preprocess-limit":         "Max images decoded concurrently before returning 503.",
	"mtp":                             "Enable multi-token prediction drafts for faster decode.",
	"mtp-draft":                       "Max draft tokens proposed per verification step.",
	"mtp-gate-rule":                   "Greedy decoding rule for stopping draft chains.",
	"sampled-gate":                    "Sampled decoding rule for stopping draft chains.",
	"mtp-speculative":                 "Exact lossless speculative sampling when temperature > 0.",
	"mtp-margin":                      "Min confidence margin to propose another draft token.",
	"mtp-escalating-margin":           "Raise required draft confidence at deeper draft steps.",
	"mtp-margin-slope":                "Extra margin required per additional draft step.",
	"mtp-calib":                       "Measure draft/verify timing automatically on startup.",
	"mtp-calib-cache":                 "Save measured MTP timing profiles across restarts.",
	"suffix-draft":                    "Draft continuations from repeated sequences in context.",
	"suffix-draft-max":                "Max suffix tokens proposed per verify step (1–15).",
	"suffix-min-match":                "Shortest backward match to trigger a suffix draft.",
	"draft-head-2stage":               "Fast shortlisted draft scoring (final output unchanged).",
	"lm-head-2stage":                  "Fast screened verify scoring with exact rescoring.",
	"thinking-cap-grace":              "Extra tokens allowed to finish a sentence past the cap.",
	"think-nudge":                     "Nudge the model forward when thinking turns repetitive.",
	"think-nudge-rate":                "Fraction of repeated 8-grams that triggers a nudge.",
	"think-nudge-min-tokens":          "Min thinking tokens before repeat detection triggers.",
	"think-nudge-wording":             "Instruction phrasing inserted on the first loop nudge.",
	"think-end-guard":                 "Prevent premature stop while think/tool tags are open.",
	"text-end-guard":                  "Prevent premature stop on cut-off text or code fences.",
	"think-close-on-call":             "Auto-close an open think block when a tool call starts.",
	"think-loop-abort":                "Stop generation if thinking stays stuck after nudges.",
	"tool-loop-guard":                 "Stop and drop an incomplete repeating tool call.",
	"literal-tags":                    "Treat mid-line or fenced </think>/<tool_call> tags as text.",
	"uncensor-spec":                   "Path to uncensor_spec.json, or \"builtin\" for embedded preset.",
	"request-read-timeout-s":          "Idle timeout while receiving an incoming request body.",
	"log-level":                       "Minimum severity written to server logs.",
	"log-format":                      "Human-readable text or structured JSON log output.",
}

var idleStops = []int{0, 60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 14400, 18000, 21600}

var modelDefaults = map[string]map[string]string{
	"mistral5": {
		"temperature": "0.6",
		"top-p":       "1",
		"top-k":       "0",
		"min-p":       "0.005",
		"model-id":    "mistral-5-nano",
		"chunk":       "16384",
	},
	"qwen4exp": {
		"model-id": "qwen3.8-flash-next",
	},
	"qwen4moe": {
		"model-id": "qwen4-35b-a3b",
	},
}

var knownSettingKeys = func() map[string]bool {
	m := make(map[string]bool)
	for _, g := range quickSettingGroups {
		for _, k := range g.keys {
			m[k] = true
		}
	}
	for _, g := range advancedSettingGroups {
		for _, k := range g.keys {
			m[k] = true
		}
	}
	return m
}()

var deprecatedNonAliasFlags = func() []string {
	var out []string
	for flag := range deprecatedSettingFlags {
		if !deprecatedAliasFlags[flag] {
			out = append(out, flag)
		}
	}
	slices.Sort(out)
	return out
}()

const (
	loraScaleStep     = 0.05
	loraScaleMin      = 0.0
	loraScaleMax      = 8.0
	loraScaleBarMax   = 2.0
	settingSliderWide = 9
)

func formatIdleSeconds(s int) string {
	if s <= 0 {
		return "evict"
	}
	if s%3600 == 0 {
		return fmt.Sprintf("%dh", s/3600)
	}
	if s%60 == 0 {
		return fmt.Sprintf("%dm", s/60)
	}
	return fmt.Sprintf("%ds", s)
}

func nearestIdleIndex(sec float64) int {
	if sec <= 0 {
		return 0
	}
	maxSec := float64(idleStops[len(idleStops)-1])
	if sec >= maxSec {
		return len(idleStops) - 1
	}
	best := 0
	bestDiff := math.Abs(float64(idleStops[0]) - sec)
	for i := 1; i < len(idleStops); i++ {
		d := math.Abs(float64(idleStops[i]) - sec)
		if d < bestDiff {
			bestDiff = d
			best = i
		}
	}
	return best
}

func effOrDefault(effective map[string]string, key, fallback string) string {
	if effective == nil {
		return fallback
	}
	if v, ok := effective[key]; ok {
		return v
	}
	return fallback
}

func disabledSettingReason(name string, effective map[string]string) string {
	vis := strings.TrimSpace(effOrDefault(effective, "vision", "off"))
	if name == "vision-preprocess-limit" && (vis == "" || vis == "off") {
		return "Set a vision tower path to enable image decoding limits."
	}
	lora := strings.TrimSpace(effOrDefault(effective, "lora", "off"))
	if name == "lora-scale" && (lora == "" || lora == "off") {
		return "Select a LoRA adapter to adjust strength."
	}
	pc := effOrDefault(effective, "prompt-cache", "on")
	switch name {
	case "prompt-cache-dir", "prompt-cache-gib", "prompt-cache-idle-s", "prompt-cache-write-gib-per-hour", "prompt-cache-disk-free-gib":
		if pc != "on" {
			if pc == "ram" {
				return "Not used in RAM-only prompt cache mode."
			}
			return "Prompt cache is disabled."
		}
	}
	if name == "ngram-cache-rows" && effOrDefault(effective, "ngram-in-ram", "off") == "on" {
		return "Ignored while the full n-gram table is pinned in RAM."
	}
	if name == "thinking-cap-grace" {
		capVal, err := strconv.ParseFloat(strings.TrimSpace(effOrDefault(effective, "thinking-cap", "0")), 64)
		if err != nil || math.IsNaN(capVal) || math.IsInf(capVal, 0) || capVal <= 0 {
			return "Set a thinking cap above 0 to enable grace tokens."
		}
	}
	mtpOn := effOrDefault(effective, "mtp", "on") != "off"
	if strings.HasPrefix(name, "mtp-") && name != "mtp" && !mtpOn {
		return "Disabled while MTP drafting is off."
	}
	if name == "draft-head-2stage" && !mtpOn {
		return "Disabled while MTP drafting is off."
	}
	if name == "mtp-margin-slope" && effOrDefault(effective, "mtp-escalating-margin", "on") == "off" {
		return "Disabled while escalating margin is off."
	}
	if (name == "suffix-draft-max" || name == "suffix-min-match") && effOrDefault(effective, "suffix-draft", "on") == "off" {
		return "Disabled while suffix drafting is off."
	}
	return ""
}

func isNumericKind(kind string) bool {
	return kind == "int" || kind == "number"
}

func formatSettingBound(v float64) string {
	return strconv.FormatFloat(v, 'f', -1, 64)
}

func formatSettingRange(opt profiles.Option) string {
	if opt.Lo != nil && opt.Hi != nil {
		return fmt.Sprintf("%s–%s", formatSettingBound(*opt.Lo), formatSettingBound(*opt.Hi))
	}
	if opt.Lo != nil {
		return fmt.Sprintf("≥ %s", formatSettingBound(*opt.Lo))
	}
	if opt.Hi != nil {
		return fmt.Sprintf("≤ %s", formatSettingBound(*opt.Hi))
	}
	return ""
}

func validateSettingValue(opt profiles.Option, raw string, effective map[string]string) string {
	if strings.ContainsAny(raw, "#\r\n") {
		return "Values cannot contain # or line breaks."
	}
	trimmed := strings.TrimSpace(raw)
	if raw != "" && trimmed == "" {
		return "Value cannot be blank."
	}
	if raw == "" {
		return ""
	}
	if opt.Kind == "path" || opt.Kind == "path_or_off" {
		allowedSentinel := (opt.Kind == "path_or_off" && trimmed == "off") || (opt.Name == "vision" && trimmed == "on")
		if !allowedSentinel && !strings.HasPrefix(trimmed, "/") && !strings.HasPrefix(trimmed, "~/") {
			if opt.Kind == "path_or_off" {
				if opt.Name == "vision" {
					return "Path must start with / or ~/ (or be off / legacy on)."
				}
				return "Path must start with / or ~/ (or be off)."
			}
			return "Path must start with / or ~/."
		}
	}
	if opt.Kind == "onoff" && trimmed != "on" && trimmed != "off" {
		return "Value must be on or off."
	}
	if len(opt.Choices) > 0 && !slices.Contains(opt.Choices, trimmed) {
		if !(opt.Name == "attention-precision" && (trimmed == "fast" || trimmed == "exact")) {
			return "Must be one of: " + strings.Join(opt.Choices, ", ") + "."
		}
	}
	if !isNumericKind(opt.Kind) {
		return ""
	}
	var n float64
	if opt.Kind == "int" {
		i, err := strconv.ParseInt(trimmed, 10, 64)
		if err != nil {
			return "Enter a whole number."
		}
		n = float64(i)
	} else {
		var err error
		n, err = strconv.ParseFloat(trimmed, 64)
		if err != nil || math.IsNaN(n) || math.IsInf(n, 0) {
			return "Enter a number."
		}
	}
	if (opt.Lo != nil && n < *opt.Lo) || (opt.Hi != nil && n > *opt.Hi) {
		return "Out of range " + formatSettingRange(opt) + "."
	}
	if opt.Name == "slot-capacity" && effective != nil {
		if rawTC := strings.TrimSpace(effective["total-capacity"]); rawTC != "" {
			if tc, err := strconv.ParseFloat(rawTC, 64); err == nil && !math.IsNaN(tc) && !math.IsInf(tc, 0) && tc > 0 && n > tc {
				return fmt.Sprintf("Must be ≤ total shared capacity (%s tokens).", formatSettingBound(tc))
			}
		}
	}
	return ""
}

func effectiveSettingDefault(opt profiles.Option, arch string) string {
	if overrides, ok := modelDefaults[arch]; ok {
		if def, ok := overrides[opt.Name]; ok {
			return def
		}
	}
	return opt.Default
}

func matchedDeprecatedFlags(needle string) []string {
	if len([]rune(needle)) < 3 {
		return nil
	}
	var out []string
	for _, f := range deprecatedNonAliasFlags {
		if strings.Contains(f, needle) {
			out = append(out, f)
		}
	}
	return out
}

func inferSettingsArch(profileName, weightsPath, modelID, modelsDir string) string {
	headerArch := ""
	if w := resolveWeightsPath(weightsPath, modelsDir); w != "" {
		if info, err := models.CheckCompat(w); err == nil && info.Arch != "" {
			headerArch = info.Arch
		} else if info.Arch != "" {
			headerArch = info.Arch
		}
	}
	return loras.InferArch(headerArch, profileName, weightsPath, modelID)
}

func resolveWeightsPath(weightsPath, modelsDir string) string {
	w := strings.TrimSpace(weightsPath)
	if w == "" || w == "off" {
		return ""
	}
	if strings.HasPrefix(w, "~/") {
		if home, err := os.UserHomeDir(); err == nil && home != "" {
			w = filepath.Join(home, w[2:])
		}
	} else if !filepath.IsAbs(w) && modelsDir != "" {
		w = filepath.Join(modelsDir, w)
	}
	return w
}

type settingsState struct {
	profileName string
	confPath    string
	rawText     string
	values      map[string]string
	changes     map[string]*string
	options     []profiles.Option
	aliases     map[string]string
	arch        string
	showAdv     bool
	filter      string
	sel         int
	offset      int
	editing     bool
	editBuf     string
	filtering   bool
	filterBuf   string
	loadErr     string
	loaded      bool
}

func (s settingsState) clone() settingsState {
	c := s
	if s.values != nil {
		c.values = maps.Clone(s.values)
	}
	if s.changes != nil {
		c.changes = make(map[string]*string, len(s.changes))
		for k, ptr := range s.changes {
			if ptr == nil {
				c.changes[k] = nil
			} else {
				v := *ptr
				c.changes[k] = &v
			}
		}
	}
	if s.options != nil {
		c.options = make([]profiles.Option, len(s.options))
		for i, opt := range s.options {
			optCopy := opt
			if opt.Lo != nil {
				v := *opt.Lo
				optCopy.Lo = &v
			}
			if opt.Hi != nil {
				v := *opt.Hi
				optCopy.Hi = &v
			}
			if opt.Choices != nil {
				optCopy.Choices = slices.Clone(opt.Choices)
			}
			c.options[i] = optCopy
		}
	}
	if s.aliases != nil {
		c.aliases = maps.Clone(s.aliases)
	}
	return c
}

func (s *settingsState) load(profDir, name, checker, modelsDir string) error {
	s.profileName = name
	s.confPath = filepath.Join(profDir, name)
	s.rawText = ""
	s.values = map[string]string{}
	s.changes = map[string]*string{}
	s.options = nil
	s.aliases = map[string]string{}
	s.arch = ""
	s.sel = 0
	s.offset = 0
	s.editing = false
	s.editBuf = ""
	s.filtering = false
	s.filterBuf = ""
	s.filter = ""
	s.loadErr = ""
	s.loaded = false

	data, err := profiles.Read(profDir, name)
	if err != nil {
		s.loadErr = err.Error()
		return err
	}
	s.rawText = string(data)

	opts, aliases, helpErr := profiles.LoadHelpOptions(checker)
	if helpErr != nil {
		s.values = profiles.ParseConf(s.rawText, nil)
		s.arch = inferSettingsArch(name, s.values["weights"], s.values["model-id"], modelsDir)
		s.loadErr = fmt.Sprintf("cannot load option schema: %v", helpErr)
		return helpErr
	}
	s.options = opts
	if aliases != nil {
		s.aliases = aliases
	}
	s.values = profiles.ParseConf(s.rawText, s.aliases)
	s.arch = inferSettingsArch(name, s.values["weights"], s.values["model-id"], modelsDir)
	s.loaded = true
	s.move(0)
	return nil
}

func (s *settingsState) optionByName(name string) (profiles.Option, bool) {
	for _, opt := range s.options {
		if opt.Name == name {
			return opt, true
		}
	}
	return profiles.Option{}, false
}

func (s *settingsState) effectiveValue(name string) string {
	if ptr, ok := s.changes[name]; ok {
		if ptr != nil {
			return *ptr
		}
	} else if v, ok := s.values[name]; ok {
		return v
	}
	if opt, ok := s.optionByName(name); ok {
		return effectiveSettingDefault(opt, s.arch)
	}
	if overrides, ok := modelDefaults[s.arch]; ok {
		if def, ok := overrides[name]; ok {
			return def
		}
	}
	return ""
}

func (s *settingsState) effectiveMap() map[string]string {
	eff := make(map[string]string, len(s.options)+len(s.values)+len(s.changes))
	for k, v := range s.values {
		eff[k] = v
	}
	for _, opt := range s.options {
		eff[opt.Name] = s.effectiveValue(opt.Name)
	}
	for k, ptr := range s.changes {
		if ptr != nil {
			eff[k] = *ptr
		} else {
			eff[k] = s.effectiveValue(k)
		}
	}
	return eff
}

func (s *settingsState) matchOption(opt profiles.Option, needle string) bool {
	if needle == "" {
		return true
	}
	parts := []string{
		opt.Name,
		settingLabels[opt.Name],
		settingDescs[opt.Name],
		opt.Help,
	}
	parts = append(parts, settingStaticAliases[opt.Name]...)
	for alias, canon := range s.aliases {
		if canon == opt.Name {
			parts = append(parts, alias)
		}
	}
	hay := strings.ToLower(strings.Join(parts, " "))
	return strings.Contains(hay, needle)
}

func (s *settingsState) rows() []settingRow {
	if len(s.options) == 0 {
		return nil
	}
	hidden := hiddenSettingByArch[s.arch]
	byName := make(map[string]profiles.Option, len(s.options))
	for _, opt := range s.options {
		if deprecatedSettingFlags[opt.Name] || hidden[opt.Name] {
			continue
		}
		byName[opt.Name] = opt
	}
	needle := strings.ToLower(strings.TrimSpace(s.filter))

	var out []settingRow
	appendGroups := func(groups []settingGroup, advanced bool, leftovers []profiles.Option) {
		for _, g := range groups {
			var opts []profiles.Option
			for _, k := range g.keys {
				opt, ok := byName[k]
				if !ok {
					continue
				}
				if s.matchOption(opt, needle) {
					opts = append(opts, opt)
				}
			}
			if g.id == "adv-server" && len(leftovers) > 0 {
				for _, opt := range leftovers {
					if s.matchOption(opt, needle) {
						opts = append(opts, opt)
					}
				}
			}
			if len(opts) == 0 {
				continue
			}
			out = append(out, settingRow{
				isHeader: true,
				header:   g.title,
				subtitle: g.subtitle,
				advanced: advanced,
			})
			for _, opt := range opts {
				out = append(out, settingRow{
					advanced: advanced,
					opt:      opt,
				})
			}
		}
	}

	var leftovers []profiles.Option
	for _, opt := range s.options {
		if _, ok := byName[opt.Name]; ok && !knownSettingKeys[opt.Name] {
			leftovers = append(leftovers, opt)
		}
	}

	appendGroups(quickSettingGroups, false, nil)
	if s.showAdv || needle != "" {
		appendGroups(advancedSettingGroups, true, leftovers)
	}
	return out
}

func (s *settingsState) selectedOption(rows []settingRow) (profiles.Option, bool) {
	if s.sel < 0 || s.sel >= len(rows) || rows[s.sel].isHeader {
		return profiles.Option{}, false
	}
	return rows[s.sel].opt, true
}

func (s *settingsState) move(delta int) {
	rows := s.rows()
	var optIndices []int
	for i, r := range rows {
		if !r.isHeader {
			optIndices = append(optIndices, i)
		}
	}
	if len(optIndices) == 0 {
		s.sel = 0
		s.offset = 0
		return
	}
	curPos := -1
	for i, idx := range optIndices {
		if idx == s.sel {
			curPos = i
			break
		}
	}
	if curPos == -1 {
		// Snap onto the first selectable row at or after s.sel (or the last one).
		curPos = len(optIndices) - 1
		for i, idx := range optIndices {
			if idx >= s.sel {
				curPos = i
				break
			}
		}
		if delta > 0 && optIndices[curPos] > s.sel {
			delta--
		} else if delta < 0 && optIndices[curPos] < s.sel {
			delta++
		}
	}
	nextPos := min(max(curPos+delta, 0), len(optIndices)-1)
	s.sel = optIndices[nextPos]
}

func (s *settingsState) stepValue(delta int) (handled bool, errMsg string) {
	if delta == 0 {
		return false, ""
	}
	rows := s.rows()
	opt, ok := s.selectedOption(rows)
	if !ok {
		return false, ""
	}
	eff := s.effectiveMap()
	if reason := disabledSettingReason(opt.Name, eff); reason != "" {
		return true, reason
	}
	cur := s.effectiveValue(opt.Name)

	switch {
	case opt.Kind == "onoff":
		next := "on"
		if cur == "on" {
			next = "off"
		}
		return true, s.setValue(opt.Name, next)

	case len(opt.Choices) > 0:
		idx := slices.Index(opt.Choices, cur)
		if idx < 0 {
			idx = 0
		}
		n := len(opt.Choices)
		nextIdx := (idx + (delta % n) + n) % n
		return true, s.setValue(opt.Name, opt.Choices[nextIdx])

	case opt.Name == "lora-scale":
		v := 1.0
		if parsed, err := strconv.ParseFloat(strings.TrimSpace(cur), 64); err == nil && !math.IsNaN(parsed) && !math.IsInf(parsed, 0) {
			v = parsed
		}
		next := v + float64(delta)*loraScaleStep
		next = math.Round(next*100) / 100
		if next < loraScaleMin {
			next = loraScaleMin
		} else if next > loraScaleMax {
			next = loraScaleMax
		}
		return true, s.setValue(opt.Name, strconv.FormatFloat(next, 'f', -1, 64))

	case opt.Name == "prompt-cache-idle-s":
		v := 0.0
		if parsed, err := strconv.ParseFloat(strings.TrimSpace(cur), 64); err == nil && !math.IsNaN(parsed) && !math.IsInf(parsed, 0) {
			v = parsed
		}
		idx := nearestIdleIndex(v)
		nextIdx := min(max(idx+delta, 0), len(idleStops)-1)
		return true, s.setValue(opt.Name, strconv.Itoa(idleStops[nextIdx]))
	}
	return false, ""
}

func (s *settingsState) setValue(name, raw string) string {
	opt, ok := s.optionByName(name)
	if !ok {
		return fmt.Sprintf("unknown option %q", name)
	}
	if s.changes == nil {
		s.changes = map[string]*string{}
	}
	if raw == "" {
		if _, inFile := s.values[name]; inFile {
			s.changes[name] = nil
		} else {
			delete(s.changes, name)
		}
		return ""
	}
	eff := s.effectiveMap()
	if errMsg := validateSettingValue(opt, raw, eff); errMsg != "" {
		return errMsg
	}
	if orig, inFile := s.values[name]; inFile && orig == raw {
		delete(s.changes, name)
		return ""
	}
	v := raw
	s.changes[name] = &v
	return ""
}

func (s *settingsState) resetSelected() {
	rows := s.rows()
	opt, ok := s.selectedOption(rows)
	if !ok {
		return
	}
	if s.changes == nil {
		s.changes = map[string]*string{}
	}
	if _, inFile := s.values[opt.Name]; inFile {
		s.changes[opt.Name] = nil
	} else {
		delete(s.changes, opt.Name)
	}
}

func (s *settingsState) discard() {
	s.changes = map[string]*string{}
	s.editing = false
	s.editBuf = ""
}

func (s *settingsState) changeCount() int {
	return len(s.changes)
}

func (s *settingsState) save(profDir, checker string) error {
	_, err := s.saveWithActive(profDir, checker)
	return err
}

func (s *settingsState) saveWithActive(profDir, checker string) (wasActive bool, err error) {
	if !profiles.ValidName(s.profileName) {
		return false, fmt.Errorf("invalid profile name %q", s.profileName)
	}
	if len(s.changes) == 0 {
		return false, nil
	}
	eff := s.effectiveMap()
	for name, ptr := range s.changes {
		if ptr == nil {
			continue
		}
		if opt, ok := s.optionByName(name); ok {
			if msg := validateSettingValue(opt, *ptr, eff); msg != "" {
				return false, fmt.Errorf("%s: %s", name, msg)
			}
		}
	}

	var updatedText string
	dst := filepath.Join(profDir, s.profileName)
	err = profiles.WithLock(profDir, func() error {
		curData, err := os.ReadFile(dst)
		if err != nil {
			return err
		}
		updatedText = profiles.EditConf(string(curData), s.changes, s.aliases)

		tmp, err := os.CreateTemp(profDir, ".faf-check-*.conf")
		if err != nil {
			return err
		}
		tmpName := tmp.Name()
		defer func() { _ = os.Remove(tmpName) }()

		_, writeErr := tmp.WriteString(updatedText)
		writeErr = errors.Join(writeErr, tmp.Chmod(0o660), tmp.Sync(), tmp.Close())
		if writeErr != nil {
			return writeErr
		}
		if err := profiles.Check(checker, tmpName); err != nil {
			return err
		}
		wasActive = profiles.Active(profDir) == s.profileName
		if err := os.Rename(tmpName, dst); err != nil {
			return err
		}
		return nil
	})
	if err != nil {
		return false, err
	}

	_, archAffected := s.changes["weights"]
	if _, ok := s.changes["model-id"]; ok {
		archAffected = true
	}
	s.confPath = dst
	s.rawText = updatedText
	s.values = profiles.ParseConf(updatedText, s.aliases)
	s.changes = map[string]*string{}
	if archAffected {
		s.arch = inferSettingsArch(s.profileName, s.values["weights"], s.values["model-id"], "")
		s.move(0)
	}
	return wasActive, nil
}

func settingsColor(enabled bool, code, s string) string {
	if !enabled || code == "" {
		return s
	}
	return "\x1b[" + code + "m" + s + "\x1b[0m"
}

func renderSliderBar(pos, maxPos, width int) string {
	if width < 3 {
		width = 3
	}
	if maxPos <= 0 {
		maxPos = 1
	}
	pos = min(max(pos, 0), maxPos)
	idx := int(math.Round(float64(pos) / float64(maxPos) * float64(width-1)))
	idx = min(max(idx, 0), width-1)
	return "[" + strings.Repeat("=", idx) + "o" + strings.Repeat("-", width-1-idx) + "]"
}

func (s *settingsState) formatSettingValue(opt profiles.Option, effVal string, isUnset bool) (text string, extraNote string) {
	if opt.Name == "lora-scale" {
		v := 1.0
		if parsed, err := strconv.ParseFloat(strings.TrimSpace(effVal), 64); err == nil && !math.IsNaN(parsed) && !math.IsInf(parsed, 0) {
			v = parsed
		}
		barVal := min(max(v, 0.0), loraScaleBarMax)
		bar := renderSliderBar(int(math.Round(barVal*100)), int(math.Round(loraScaleBarMax*100)), settingSliderWide)
		disp := strconv.FormatFloat(v, 'f', -1, 64)
		if v > loraScaleBarMax {
			extraNote = fmt.Sprintf("Slider spans 0–2×; value %s× will be saved.", disp)
		}
		return bar + " " + disp + "×", extraNote
	}
	if opt.Name == "prompt-cache-idle-s" {
		v := 0.0
		if parsed, err := strconv.ParseFloat(strings.TrimSpace(effVal), 64); err == nil && !math.IsNaN(parsed) && !math.IsInf(parsed, 0) {
			v = parsed
		}
		idx := nearestIdleIndex(v)
		bar := renderSliderBar(idx, len(idleStops)-1, settingSliderWide)
		label := formatIdleSeconds(int(math.Round(v)))
		maxIdle := idleStops[len(idleStops)-1]
		if v > float64(maxIdle) {
			extraNote = fmt.Sprintf("Slider tops out at 6h (%ds); value %ss will be saved.", maxIdle, formatSettingBound(v))
		}
		return bar + " " + label, extraNote
	}
	if opt.Secret {
		if effVal == "" || effVal == "off" {
			return "off", ""
		}
		return "••••••", ""
	}
	if opt.Kind == "onoff" {
		if effVal == "on" {
			if isUnset {
				return "on (default)", ""
			}
			return "on", ""
		}
		if isUnset {
			return "off (default)", ""
		}
		return "off", ""
	}
	if effVal == "" {
		return "—", ""
	}
	unit := settingUnits[opt.Name]
	if unit != "" && effVal != "off" && effVal != "builtin" {
		if unit == "×" {
			return effVal + unit, ""
		}
		return effVal + " " + unit, ""
	}
	return effVal, ""
}

func padRightRunes(s string, width int) string {
	n := utf8.RuneCountInString(s)
	if n >= width {
		return s
	}
	return s + strings.Repeat(" ", width-n)
}

func (s *settingsState) renderSettingsLines(cols, maxRows int, color bool) []string {
	if cols < 20 {
		cols = 20
	}
	if maxRows <= 0 {
		return nil
	}

	// Build header line.
	profLabel := orDash(s.profileName)
	header := "  " + settingsColor(color, "1;38;2;238;119;152", "Settings: "+profLabel)
	if s.arch != "" {
		header += " " + settingsColor(color, "90", "["+s.arch+"]")
	}
	if n := s.changeCount(); n > 0 {
		header += "  " + settingsColor(color, "38;2;240;198;116", fmt.Sprintf("* %d changed", n))
	}
	advLabel := "off"
	advCode := "90"
	if s.showAdv {
		advLabel = "on"
		advCode = "38;2;168;220;180"
	}
	header += "  " + settingsColor(color, advCode, "adv:"+advLabel)
	if s.filtering {
		header += "  " + settingsColor(color, "1;38;2;238;119;152", "/ "+s.filterBuf+"▏")
	} else if strings.TrimSpace(s.filter) != "" {
		header += "  " + settingsColor(color, "38;2;238;119;152", "/ "+strings.TrimSpace(s.filter))
	}
	out := []string{truncANSI(header, cols)}

	if !s.loaded && s.loadErr == "" {
		if maxRows >= 3 {
			out = append(out, "")
		}
		out = append(out, truncANSI("  "+settingsColor(color, "90", "No profile selected. Pick or create one on 2:Profiles (or press q to quit)."), cols))
		return out
	}
	if s.loadErr != "" && len(s.options) == 0 {
		if maxRows >= 3 {
			out = append(out, "")
		}
		for _, ln := range wrapText(s.loadErr, max(10, cols-4)) {
			if len(out) >= maxRows {
				break
			}
			out = append(out, truncANSI("  "+settingsColor(color, "38;2;245;130;140", ln), cols))
		}
		return out
	}

	rows := s.rows()
	eff := s.effectiveMap()
	needle := strings.ToLower(strings.TrimSpace(s.filter))
	matchedDep := matchedDeprecatedFlags(needle)

	// Reserve space for header blank line and bottom detail bar when tall enough.
	var detailLines []string
	if maxRows >= 7 {
		detailLines = append(detailLines, truncANSI("  "+settingsColor(color, "90", strings.Repeat("─", max(0, cols-4))), cols))
		if opt, ok := s.selectedOption(rows); ok {
			label := settingLabels[opt.Name]
			if label == "" {
				label = opt.Name
			}
			def := effectiveSettingDefault(opt, s.arch)
			meta := "--" + opt.Name + " · " + label
			if def != "" {
				meta += "  default " + def
			}
			if rng := formatSettingRange(opt); rng != "" {
				meta += "  range " + rng
			}
			detailLines = append(detailLines, truncANSI("  "+settingsColor(color, "1", meta), cols))

			// Validation / disabled / overflow / description line.
			var valToCheck string
			var hasExplicit bool
			if ptr, changed := s.changes[opt.Name]; changed {
				if ptr != nil {
					valToCheck = *ptr
					hasExplicit = true
				}
			} else if v, inFile := s.values[opt.Name]; inFile {
				valToCheck = v
				hasExplicit = true
			}
			valErr := ""
			if hasExplicit {
				valErr = validateSettingValue(opt, valToCheck, eff)
			}
			disabled := disabledSettingReason(opt.Name, eff)
			_, isSet := s.values[opt.Name]
			if chgPtr, inChg := s.changes[opt.Name]; inChg {
				isSet = chgPtr != nil
			}
			_, sliderNote := s.formatSettingValue(opt, s.effectiveValue(opt.Name), !isSet)

			infoLine := ""
			if valErr != "" {
				infoLine = settingsColor(color, "38;2;245;130;140", valErr)
			} else if disabled != "" {
				infoLine = settingsColor(color, "38;2;240;198;116", disabled)
			} else if sliderNote != "" {
				infoLine = settingsColor(color, "90", sliderNote)
			} else {
				desc := settingDescs[opt.Name]
				if desc == "" {
					desc = opt.Help
				}
				infoLine = settingsColor(color, "90", desc)
			}
			if maxRows >= 8 {
				detailLines = append(detailLines, truncANSI("  "+infoLine, cols))
			}
		} else if len(matchedDep) > 0 {
			msg := "Deprecated (raw only): " + strings.Join(matchedDep, ", ")
			detailLines = append(detailLines, truncANSI("  "+settingsColor(color, "38;2;240;198;116", msg), cols))
		}
		hints := "↑/↓ nav · ←/→ step · enter edit · r reset · a adv · / search · w/W save · e raw · q quit"
		if strings.TrimSpace(s.filter) != "" {
			hints = "↑/↓ nav · ←/→ step · enter edit · r reset · a adv · / search · w/W save · esc clear"
		}
		if s.editing {
			hints = "type value · enter apply · esc cancel"
		} else if s.filtering {
			hints = "type filter · enter apply · esc clear"
		}
		detailLines = append(detailLines, truncANSI("  "+settingsColor(color, "90", hints), cols))
	}

	if maxRows-len(out)-len(detailLines) >= 4 {
		out = append(out, "")
	}

	listBudget := max(0, maxRows-len(out)-len(detailLines))
	if listBudget == 0 {
		out = append(out, detailLines...)
		return out
	}
	if len(rows) == 0 {
		out = append(out, truncANSI("  "+settingsColor(color, "90", "No matching settings"), cols))
		if len(matchedDep) > 0 && listBudget >= 2 {
			msg := "Deprecated flags (edit in raw mode): " + strings.Join(matchedDep, ", ")
			out = append(out, truncANSI("  "+settingsColor(color, "38;2;240;198;116", msg), cols))
		}
		out = append(out, detailLines...)
		return out
	}

	// Ensure s.sel is clamped to a valid row index before computing scroll window.
	if s.sel < 0 || s.sel >= len(rows) || rows[s.sel].isHeader {
		s.move(0)
	}

	depLines := 0
	if len(matchedDep) > 0 && listBudget >= 3 {
		depLines = 1
	}
	scrollBudget := max(1, listBudget-depLines)
	showInd := len(rows) > scrollBudget && scrollBudget >= 2
	visRows := scrollBudget
	if showInd {
		visRows = scrollBudget - 1
	}
	start, end := clampScroll(s.offset, len(rows), s.sel, visRows)
	s.offset = start

	labelW := min(28, max(16, cols/3))
	for i := start; i < end; i++ {
		r := rows[i]
		if r.isHeader {
			title := r.header
			if r.advanced && needle != "" {
				title += " [adv]"
			}
			line := "  " + settingsColor(color, "1;38;2;238;119;152", title)
			if r.subtitle != "" && cols >= 78 {
				line += "  " + settingsColor(color, "90", r.subtitle)
			}
			out = append(out, truncANSI(line, cols))
			continue
		}

		opt := r.opt
		selected := i == s.sel
		chgPtr, changed := s.changes[opt.Name]
		origVal, inFile := s.values[opt.Name]
		isUnset := (!changed && !inFile) || (changed && chgPtr == nil)

		var errMsg string
		if changed && chgPtr != nil {
			errMsg = validateSettingValue(opt, *chgPtr, eff)
		} else if !changed && inFile {
			errMsg = validateSettingValue(opt, origVal, eff)
		}
		disabled := disabledSettingReason(opt.Name, eff) != ""
		effVal := s.effectiveValue(opt.Name)

		mark := " "
		markCode := ""
		if errMsg != "" {
			mark = "!"
			markCode = "38;2;245;130;140"
		} else if changed {
			mark = "*"
			markCode = "38;2;240;198;116"
		}

		label := settingLabels[opt.Name]
		if label == "" {
			label = opt.Name
		}
		if r.advanced && needle != "" {
			label += " [adv]"
		}
		labelText := padRightRunes(trunc(label, labelW), labelW)

		var valText string
		valCode := ""
		if selected && s.editing {
			valAvail := max(4, cols-4-labelW-2-1)
			valText = leftTrunc(s.editBuf, valAvail) + "▏"
		} else {
			valText, _ = s.formatSettingValue(opt, effVal, isUnset)
			switch {
			case errMsg != "":
				valCode = "38;2;245;130;140"
			case disabled:
				valCode = "90"
			case opt.Kind == "onoff" && effVal == "on" && !isUnset:
				valCode = "38;2;168;220;180"
			case isUnset:
				valCode = "90"
			}
		}

		if selected {
			plain := "▸ " + mark + " " + labelText + "  " + valText
			out = append(out, truncANSI(settingsColor(color, "48;2;50;34;48;1", plain), cols))
		} else if disabled {
			plain := "  " + mark + " " + labelText + "  " + valText
			out = append(out, truncANSI(settingsColor(color, "90", plain), cols))
		} else {
			line := "  " + settingsColor(color, markCode, mark) + " " + labelText + "  " + settingsColor(color, valCode, valText)
			out = append(out, truncANSI(line, cols))
		}
	}

	if showInd {
		out = append(out, truncANSI(settingsColor(color, "90", fmt.Sprintf("  (%d-%d of %d)", start+1, end, len(rows))), cols))
	}
	if depLines > 0 {
		msg := "  Deprecated (edit in raw mode): " + strings.Join(matchedDep, ", ")
		out = append(out, truncANSI(settingsColor(color, "38;2;240;198;116", msg), cols))
	}
	out = append(out, detailLines...)
	return out
}
