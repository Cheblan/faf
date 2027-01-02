// Package metrics fetches live /health and /metrics snapshots from faf-server.
package metrics

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

type SlotState struct {
	Request     int64   `json:"request"`
	Busy        bool    `json:"busy"`
	LiveTokens  int64   `json:"live_tokens"`
	IdleSeconds float64 `json:"idle_s"`
	HasSession  bool    `json:"has_session"`
	SnapshotPos int64   `json:"snapshot_pos"`
}

type Health struct {
	OK            bool        `json:"ok"`
	Status        string      `json:"status"`
	Model         string      `json:"model"`
	ModelID       string      `json:"model_id"`
	Backend       string      `json:"backend"`
	Version       string      `json:"version"`
	ContextLength int64       `json:"context_length,omitempty"`
	SlotStates    []SlotState `json:"slot_states,omitempty"`
}

type Sample struct {
	Name   string            `json:"name"`
	Type   string            `json:"type"`
	Labels map[string]string `json:"labels,omitempty"`
	Value  float64           `json:"value"`
}

type Snapshot struct {
	Reachable      bool             `json:"reachable"`
	Health         *Health          `json:"health,omitempty"`
	DecodeTokS     float64          `json:"decode_tok_s,omitempty"`
	PrefillTokS    float64          `json:"prefill_tok_s,omitempty"`
	TTFTMs         float64          `json:"ttft_ms,omitempty"`
	MTPAcceptRate  float64          `json:"mtp_accept_rate,omitempty"`
	HasMTP         bool             `json:"has_mtp,omitempty"`
	ActiveSlots    int              `json:"active_slots,omitempty"`
	TotalSlots     int              `json:"total_slots,omitempty"`
	QueuedRequests int              `json:"queued_requests,omitempty"`
	KVUsedTokens   int64            `json:"kv_used_tokens,omitempty"`
	KVTotalTokens  int64            `json:"kv_total_tokens,omitempty"`
	PromptCacheHit float64          `json:"prompt_cache_hit_rate,omitempty"`
	Raw            map[string]any   `json:"-"`
	Samples        []Sample         `json:"-"`
	Error          string           `json:"error,omitempty"`
}

func normalizeBaseURL(addr string) string {
	addr = strings.TrimSpace(addr)
	if addr == "" {
		return "http://127.0.0.1:5300"
	}
	if !strings.HasPrefix(addr, "http://") && !strings.HasPrefix(addr, "https://") {
		addr = "http://" + addr
	}
	return strings.TrimRight(addr, "/")
}

func get(ctx context.Context, client *http.Client, url string) (int, []byte, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return 0, nil, err
	}
	resp, err := client.Do(req)
	if err != nil {
		return 0, nil, err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	return resp.StatusCode, body, err
}

func Fetch(ctx context.Context, baseURL string, timeout time.Duration) Snapshot {
	if ctx == nil {
		ctx = context.Background()
	}
	if timeout <= 0 {
		timeout = 2 * time.Second
	}
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	client := &http.Client{Timeout: timeout}
	base := normalizeBaseURL(baseURL)

	var snap Snapshot
	code, hbody, err := get(ctx, client, base+"/health")
	if err != nil {
		snap.Error = err.Error()
		return snap
	}
	if code == http.StatusOK || code == http.StatusServiceUnavailable {
		snap.Reachable = true
		var h Health
		if json.Unmarshal(hbody, &h) == nil {
			h.OK = code == http.StatusOK && (h.Status == "" || h.Status == "ok" || h.Status == "ready")
			snap.Health = &h
		}
	} else {
		snap.Error = fmt.Sprintf("health HTTP %d", code)
		return snap
	}

	mcode, mbody, merr := get(ctx, client, base+"/metrics")
	if merr != nil || mcode != http.StatusOK {
		return snap
	}
	snap.Samples = parsePrometheusOrJSON(mbody)
	applySamples(&snap)
	return snap
}

// FlushSlot resets an idle slot via POST /slots/{slot}/reset.
func FlushSlot(ctx context.Context, baseURL string, slot int, timeout time.Duration) error {
	if ctx == nil {
		ctx = context.Background()
	}
	if timeout <= 0 {
		timeout = 2 * time.Second
	}
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	client := &http.Client{Timeout: timeout}
	url := fmt.Sprintf("%s/slots/%d/reset", normalizeBaseURL(baseURL), slot)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, nil)
	if err != nil {
		return err
	}
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return err
	}
	if resp.StatusCode >= 400 {
		var msg struct {
			Error struct {
				Message string `json:"message"`
			} `json:"error"`
		}
		if json.Unmarshal(body, &msg) == nil && msg.Error.Message != "" {
			return fmt.Errorf("%s", msg.Error.Message)
		}
		return fmt.Errorf("flush slot %d failed (HTTP %d)", slot, resp.StatusCode)
	}
	return nil
}

func parsePrometheusOrJSON(body []byte) []Sample {
	trimmed := strings.TrimSpace(string(body))
	if trimmed == "" {
		return nil
	}
	if strings.HasPrefix(trimmed, "{") || strings.HasPrefix(trimmed, "[") {
		var arr []Sample
		if json.Unmarshal(body, &arr) == nil {
			return arr
		}
		var obj struct {
			Metrics []Sample `json:"metrics"`
		}
		if json.Unmarshal(body, &obj) == nil {
			return obj.Metrics
		}
		return nil
	}
	var out []Sample
	for _, line := range strings.Split(trimmed, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		name, rest, ok := parsePromLine(line)
		if !ok {
			continue
		}
		var labels map[string]string
		var valStr string
		if strings.HasPrefix(rest, "{") {
			end := strings.IndexByte(rest, '}')
			if end < 0 {
				continue
			}
			labels = parsePromLabels(rest[1:end])
			valStr = strings.TrimSpace(rest[end+1:])
		} else {
			valStr = strings.TrimSpace(rest)
		}
		fields := strings.Fields(valStr)
		if len(fields) == 0 {
			continue
		}
		var v float64
		if _, err := fmt.Sscanf(fields[0], "%f", &v); err == nil {
			out = append(out, Sample{Name: name, Labels: labels, Value: v})
		}
	}
	return out
}

func parsePromLine(line string) (name, rest string, ok bool) {
	i := 0
	for i < len(line) && line[i] != '{' && line[i] != ' ' && line[i] != '\t' {
		i++
	}
	if i == 0 || i >= len(line) {
		return "", "", false
	}
	return line[:i], strings.TrimSpace(line[i:]), true
}

func parsePromLabels(raw string) map[string]string {
	if strings.TrimSpace(raw) == "" {
		return nil
	}
	out := map[string]string{}
	for _, part := range strings.Split(raw, ",") {
		k, v, ok := strings.Cut(part, "=")
		if !ok {
			continue
		}
		k = strings.TrimSpace(k)
		v = strings.Trim(strings.TrimSpace(v), `"`)
		if k != "" {
			out[k] = v
		}
	}
	return out
}

func applySamples(s *Snapshot) {
	for _, m := range s.Samples {
		switch m.Name {
		case "faf_decode_tokens_per_second", "faf_generation_tps", "faf_gen_tps":
			s.DecodeTokS = m.Value
		case "faf_prefill_tokens_per_second", "faf_prefill_tps":
			s.PrefillTokS = m.Value
		case "faf_ttft_ms", "faf_ttft_avg_ms":
			s.TTFTMs = m.Value
		case "faf_mtp_accept_rate", "faf_spec_accept_rate":
			s.MTPAcceptRate = m.Value
			s.HasMTP = true
		case "faf_slots_active", "faf_active_slots":
			s.ActiveSlots = int(m.Value)
		case "faf_slots_total", "faf_total_slots":
			s.TotalSlots = int(m.Value)
		case "faf_queue_depth", "faf_queued_requests":
			s.QueuedRequests = int(m.Value)
		case "faf_kv_used_tokens", "faf_kv_cache_used_tokens":
			s.KVUsedTokens = int64(m.Value)
		case "faf_kv_total_tokens", "faf_kv_cache_total_tokens":
			s.KVTotalTokens = int64(m.Value)
		case "faf_prompt_cache_hit_rate":
			s.PromptCacheHit = m.Value
		}
	}
}
