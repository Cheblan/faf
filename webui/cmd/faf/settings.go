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

	"faf/webui/internal/confschema"
	"faf/webui/internal/loras"
	"faf/webui/internal/models"
	"faf/webui/internal/profiles"
)

type settingRow struct {
	isHeader bool
	header   string
	subtitle string
	advanced bool
	opt      profiles.Option
}

const settingSliderWide = 9

func linearSliderBounds(s confschema.SliderDef) (minVal, barMax, hardMax, step float64, ok bool) {
	if s.Min == nil || s.Max == nil || *s.Max <= *s.Min {
		return 0, 0, 0, 0, false
	}
	minVal, barMax = *s.Min, *s.Max
	hardMax = barMax
	if s.HardMax != nil {
		hardMax = *s.HardMax
	}
	if s.Step != nil && *s.Step > 0 {
		step = *s.Step
	}
	return minVal, barMax, hardMax, step, true
}

func parseSliderFloat(raw, defRaw string, fallback float64) float64 {
	for _, s := range []string{raw, defRaw} {
		if parsed, err := strconv.ParseFloat(strings.TrimSpace(s), 64); err == nil && !math.IsNaN(parsed) && !math.IsInf(parsed, 0) {
			return parsed
		}
	}
	return fallback
}

func nearestStopIndex(stops []int, val float64) int {
	if len(stops) == 0 {
		return 0
	}
	if val <= float64(stops[0]) {
		return 0
	}
	if val >= float64(stops[len(stops)-1]) {
		return len(stops) - 1
	}
	best := 0
	bestDiff := math.Abs(float64(stops[0]) - val)
	for i := 1; i < len(stops); i++ {
		if d := math.Abs(float64(stops[i]) - val); d < bestDiff {
			bestDiff = d
			best = i
		}
	}
	return best
}

// disabledSettingReason delegates to confschema.DisabledReason for callers in cmd/faf.
func disabledSettingReason(name string, effective map[string]string) string {
	return confschema.DisabledReason(name, effective)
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
	if opt.Name == "total-capacity" && n > 0 && effective != nil {
		if rawSC := strings.TrimSpace(effective["slot-capacity"]); rawSC != "" {
			if sc, err := strconv.ParseFloat(rawSC, 64); err == nil && !math.IsNaN(sc) && !math.IsInf(sc, 0) && n < sc {
				return fmt.Sprintf("Must be ≥ slot context (%s tokens), or 0 for unconstrained.", formatSettingBound(sc))
			}
		}
	}
	return ""
}

func matchedDeprecatedFlags(needle string, layout confschema.Layout) []string {
	if len([]rune(needle)) < 3 {
		return nil
	}
	var out []string
	for _, f := range layout.Deprecated {
		if !confschema.IsDeprecatedAlias(f) && strings.Contains(f, needle) {
			out = append(out, f)
		}
	}
	slices.Sort(out)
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
	modelsDir   string
	showAdv     bool
	filter      string
	sel         int
	offset      int
	editing     bool
	editBuf     string
	filtering   bool
	filterBuf   string
	memLines    []string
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
	s.modelsDir = modelsDir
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
		return confschema.EffectiveDefault(opt.Name, s.arch, opt.Default)
	}
	return confschema.EffectiveDefault(name, s.arch, "")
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

func (s *settingsState) matchOption(opt profiles.Option, needle string, meta map[string]confschema.OptionMeta) bool {
	if needle == "" {
		return true
	}
	m := meta[opt.Name]
	parts := []string{
		opt.Name,
		m.Label,
		m.Desc,
		opt.Help,
	}
	parts = append(parts, m.Aliases...)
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
	layout := confschema.Get()
	known := make(map[string]bool)
	for _, g := range layout.QuickGroups {
		for _, k := range g.Keys {
			known[k] = true
		}
	}
	for _, g := range layout.AdvancedGroups {
		for _, k := range g.Keys {
			known[k] = true
		}
	}
	byName := make(map[string]profiles.Option, len(s.options))
	for _, opt := range s.options {
		if confschema.IsDeprecated(opt.Name) || confschema.IsHidden(s.arch, opt.Name) {
			continue
		}
		byName[opt.Name] = opt
	}
	needle := strings.ToLower(strings.TrimSpace(s.filter))

	var out []settingRow
	appendGroups := func(groups []confschema.GroupDef, advanced bool, leftovers []profiles.Option) {
		for _, g := range groups {
			var opts []profiles.Option
			for _, k := range g.Keys {
				opt, ok := byName[k]
				if !ok {
					continue
				}
				if s.matchOption(opt, needle, layout.Meta) {
					opts = append(opts, opt)
				}
			}
			if g.ID == "adv-server" && len(leftovers) > 0 {
				for _, opt := range leftovers {
					if s.matchOption(opt, needle, layout.Meta) {
						opts = append(opts, opt)
					}
				}
			}
			if len(opts) == 0 {
				continue
			}
			out = append(out, settingRow{
				isHeader: true,
				header:   g.Title,
				subtitle: g.Subtitle,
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
		if _, ok := byName[opt.Name]; ok && !known[opt.Name] {
			leftovers = append(leftovers, opt)
		}
	}

	appendGroups(layout.QuickGroups, false, nil)
	if s.showAdv || needle != "" {
		appendGroups(layout.AdvancedGroups, true, leftovers)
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
	if reason := confschema.DisabledReason(opt.Name, eff); reason != "" {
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
	}

	if slider, ok := confschema.Get().Sliders[opt.Name]; ok {
		switch slider.Mode {
		case "linear":
			minVal, _, hardMax, step, ok := linearSliderBounds(slider)
			if !ok || step <= 0 {
				return false, ""
			}
			v := parseSliderFloat(cur, opt.Default, minVal)
			next := math.Round((v+float64(delta)*step)*100) / 100
			if next < minVal {
				next = minVal
			} else if next > hardMax {
				next = hardMax
			}
			return true, s.setValue(opt.Name, strconv.FormatFloat(next, 'f', -1, 64))

		case "stops":
			if len(slider.Stops) == 0 {
				return false, ""
			}
			v := parseSliderFloat(cur, opt.Default, float64(slider.Stops[0]))
			if (delta > 0 && v > float64(slider.Stops[len(slider.Stops)-1])) || (delta < 0 && v < float64(slider.Stops[0])) {
				return true, ""
			}
			idx := nearestStopIndex(slider.Stops, v)
			nextIdx := min(max(idx+delta, 0), len(slider.Stops)-1)
			return true, s.setValue(opt.Name, strconv.Itoa(slider.Stops[nextIdx]))
		}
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
	trimmed := strings.TrimSpace(raw)
	if orig, inFile := s.values[name]; inFile && orig == trimmed {
		delete(s.changes, name)
		return ""
	}
	v := trimmed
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
		s.arch = inferSettingsArch(s.profileName, s.values["weights"], s.values["model-id"], s.modelsDir)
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

func (s *settingsState) formatSettingValue(opt profiles.Option, effVal string, isUnset bool, layout confschema.Layout) (text string, extraNote string) {
	if slider, ok := layout.Sliders[opt.Name]; ok {
		switch slider.Mode {
		case "linear":
			if minVal, barMax, _, _, ok := linearSliderBounds(slider); ok {
				v := parseSliderFloat(effVal, opt.Default, minVal)
				barVal := min(max(v, minVal), barMax)
				bar := renderSliderBar(int(math.Round((barVal-minVal)*100)), int(math.Round((barMax-minVal)*100)), settingSliderWide)
				disp := formatSettingBound(v) + slider.Unit
				if v > barMax {
					extraNote = fmt.Sprintf("Slider spans %s–%s; value %s will be saved.",
						formatSettingBound(minVal), confschema.FormatSliderValue(slider, barMax), disp)
				}
				return bar + " " + disp, extraNote
			}
		case "stops":
			if len(slider.Stops) > 0 {
				v := parseSliderFloat(effVal, opt.Default, float64(slider.Stops[0]))
				idx := nearestStopIndex(slider.Stops, v)
				bar := renderSliderBar(idx, len(slider.Stops)-1, settingSliderWide)
				label := confschema.FormatSliderValue(slider, math.Round(v))
				maxStop := slider.Stops[len(slider.Stops)-1]
				if v > float64(maxStop) {
					maxLabel := slider.MaxLabel
					if maxLabel == "" {
						maxLabel = confschema.FormatSliderValue(slider, float64(maxStop))
					}
					extraNote = fmt.Sprintf("Slider tops out at %s (%d%s); value %s%s will be saved.",
						maxLabel, maxStop, slider.Unit, formatSettingBound(v), slider.Unit)
				}
				return bar + " " + label, extraNote
			}
		}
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
	unit := layout.Meta[opt.Name].Unit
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
	if len(s.memLines) > 0 && maxRows >= 12 {
		out = append(out, "")
		for _, ln := range s.memLines {
			out = append(out, truncANSI(ln, cols))
		}
	}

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

	layout := confschema.Get()
	rows := s.rows()
	eff := s.effectiveMap()
	needle := strings.ToLower(strings.TrimSpace(s.filter))
	matchedDep := matchedDeprecatedFlags(needle, layout)

	// Reserve space for header blank line and bottom detail bar when tall enough.
	var detailLines []string
	if maxRows >= 7 {
		detailLines = append(detailLines, truncANSI("  "+settingsColor(color, "90", strings.Repeat("─", max(0, cols-4))), cols))
		if opt, ok := s.selectedOption(rows); ok {
			optMeta := layout.Meta[opt.Name]
			label := optMeta.Label
			if label == "" {
				label = opt.Name
			}
			def := confschema.EffectiveDefault(opt.Name, s.arch, opt.Default)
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
			disabled := confschema.DisabledReason(opt.Name, eff)
			_, isSet := s.values[opt.Name]
			if chgPtr, inChg := s.changes[opt.Name]; inChg {
				isSet = chgPtr != nil
			}
			_, sliderNote := s.formatSettingValue(opt, s.effectiveValue(opt.Name), !isSet, layout)

			infoLine := ""
			if valErr != "" {
				infoLine = settingsColor(color, "38;2;245;130;140", valErr)
			} else if disabled != "" {
				infoLine = settingsColor(color, "38;2;240;198;116", disabled)
			} else if sliderNote != "" {
				infoLine = settingsColor(color, "90", sliderNote)
			} else {
				desc := optMeta.Desc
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
		disabled := confschema.DisabledReason(opt.Name, eff) != ""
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

		label := layout.Meta[opt.Name].Label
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
			shown := s.editBuf
			if opt.Secret {
				shown = strings.Repeat("•", utf8.RuneCountInString(s.editBuf))
			}
			valText = leftTrunc(shown, valAvail) + "▏"
		} else {
			valText, _ = s.formatSettingValue(opt, effVal, isUnset, layout)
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
