package loras

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func makeValidSafetensors(t *testing.T) []byte {
	t.Helper()
	hdr := []byte(`{"base_model.model.layers.0.self_attn.q_proj.lora_A.weight":{"dtype":"BF16","shape":[8,16],"data_offsets":[0,256]}}`)
	buf := make([]byte, 8+len(hdr)+256)
	binary.LittleEndian.PutUint64(buf[:8], uint64(len(hdr)))
	copy(buf[8:], hdr)
	return buf
}

func newTestClient(srvURL string) *Client {
	c := NewClient()
	c.HFBase = srvURL
	return c
}

func TestDefaultsAndInferArch(t *testing.T) {
	for arch, wantBase := range map[string]string{
		"qwen4moe": "Qwen/Qwen4-35B-A3B",
		"qwen4exp": "Qwen/Qwen3.8-Flash-Next",
		"mistral5": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
	} {
		d, ok := DefaultsForArch(arch)
		if !ok || d.Base != wantBase {
			t.Fatalf("DefaultsForArch(%q) = (%+v, %v), want base %q", arch, d, ok, wantBase)
		}
	}
	if _, ok := DefaultsForArch("unknown"); ok {
		t.Fatal("expected unknown arch to return ok=false")
	}
	if got := InferArch("", "my-nemochonk", "", ""); got != "mistral5" {
		t.Fatalf("expected mistral5, got %q", got)
	}
	if got := InferArch("", "", "/models/Qwen3.8-Flash-Next", ""); got != "qwen4exp" {
		t.Fatalf("expected qwen4exp, got %q", got)
	}
	if got := InferArch("", "", "", "Qwen/Qwen4-35B-A3B"); got != "qwen4moe" {
		t.Fatalf("expected qwen4moe, got %q", got)
	}
}

func TestParseAndCheckAdapterConfig(t *testing.T) {
	valid := []byte(`{"peft_type":"LORA","base_model_name_or_path":"Qwen/Qwen4-35B-A3B","r":16,"lora_alpha":32,"bias":"none","target_modules":["q_proj","v_proj"]}`)
	res, err := ParseAndCheckAdapterConfig(valid)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !res.Compatible || res.Rank != 16 || res.Alpha != 32 || res.TargetKind != "list" {
		t.Fatalf("unexpected result: %+v", res)
	}

	shortQwen := []byte(`{"peft_type":"LORA","r":16,"lora_alpha":32,"target_modules":["shared_expert.gate_proj","2.shared_expert.up_proj","shared_expert.down_proj"]}`)
	if res, err := ParseAndCheckAdapterConfig(shortQwen); err != nil || !res.Compatible {
		t.Fatalf("short Qwen shared expert targets: res=%+v err=%v", res, err)
	}
	for _, proj := range []string{"gate_proj", "up_proj", "down_proj"} {
		if !ParseBaseModulePath("base_model.model.layers.2.shared_expert." + proj) {
			t.Fatalf("rejected shared expert tensor path for %s", proj)
		}
	}

	sharedExpAndUniform := []byte(`{
		"peft_type":"LORA","r":64,"lora_alpha":128,"bias":"none",
		"rank_pattern":{"21.attention.wo":64,"21.mlp.shared_experts.w2":64},
		"alpha_pattern":{"21.attention.wo":128,"21.mlp.shared_experts.w2":128},
		"target_modules":["21.attention.wo","21.mlp.shared_experts.w1","21.mlp.shared_experts.w2"]
	}`)
	if res, err := ParseAndCheckAdapterConfig(sharedExpAndUniform); err != nil || !res.Compatible {
		t.Fatalf("expected shared_experts + uniform patterns compatible, got res=%+v err=%v", res, err)
	}

	nullOptionals := map[string]string{
		"null use_dora":       `{"peft_type":"LORA","r":8,"lora_alpha":16,"use_dora":null,"target_modules":["q_proj"]}`,
		"null fan_in_fan_out": `{"peft_type":"LORA","r":8,"lora_alpha":16,"fan_in_fan_out":null,"target_modules":["q_proj"]}`,
		"null use_rslora":     `{"peft_type":"LORA","r":8,"lora_alpha":16,"use_rslora":null,"target_modules":["q_proj"]}`,
		"null bias":           `{"peft_type":"LORA","r":8,"lora_alpha":16,"bias":null,"target_modules":["q_proj"]}`,
	}
	for name, body := range nullOptionals {
		res, err := ParseAndCheckAdapterConfig([]byte(body))
		if err != nil || !res.Compatible {
			t.Fatalf("%s: expected compatible, got res=%+v err=%v", name, res, err)
		}
	}

	rejects := map[string]string{
		"dora":                 `{"peft_type":"LORA","r":16,"lora_alpha":32,"use_dora":true,"target_modules":["q_proj"]}`,
		"routed experts regex": `{"peft_type":"LORA","r":16,"lora_alpha":32,"target_modules":"model\\.layers\\..*\\.mlp\\.experts\\..*"}`,
		"routed experts bare":  `{"peft_type":"LORA","r":8,"lora_alpha":16,"target_modules":["experts.0.w1"]}`,
		"rank > MaxRank":       `{"peft_type":"LORA","r":512,"lora_alpha":32,"target_modules":["q_proj"]}`,
		"bad bias":             `{"peft_type":"LORA","r":8,"lora_alpha":16,"bias":"all","target_modules":["q_proj"]}`,
		"non-uniform rank":     `{"peft_type":"LORA","r":64,"lora_alpha":128,"rank_pattern":{"21.attention.wo":32},"target_modules":["21.attention.wo"]}`,
		"null peft_type":       `{"peft_type":null,"r":8,"lora_alpha":16,"target_modules":["q_proj"]}`,
		"null r":               `{"peft_type":"LORA","r":null,"lora_alpha":16,"target_modules":["q_proj"]}`,
		"null lora_alpha":      `{"peft_type":"LORA","r":8,"lora_alpha":null,"target_modules":["q_proj"]}`,
		"null target_modules":  `{"peft_type":"LORA","r":8,"lora_alpha":16,"target_modules":null}`,
		"modules_to_save obj":  `{"peft_type":"LORA","r":8,"lora_alpha":16,"modules_to_save":{},"target_modules":["q_proj"]}`,
		"modules_to_save list": `{"peft_type":"LORA","r":8,"lora_alpha":16,"modules_to_save":["lm_head"],"target_modules":["q_proj"]}`,
		"alpha f32 underflow":  `{"peft_type":"LORA","r":1,"lora_alpha":1e-46,"target_modules":["q_proj"]}`,
		"alpha f32 overflow":   `{"peft_type":"LORA","r":1,"lora_alpha":1e39,"target_modules":["q_proj"]}`,
		"layer idx overflow":   `{"peft_type":"LORA","r":8,"lora_alpha":16,"target_modules":["layers.99999999999999999999.self_attn.q_proj"]}`,
	}
	for name, body := range rejects {
		res, err := ParseAndCheckAdapterConfig([]byte(body))
		if err != nil {
			t.Fatalf("%s: unexpected parse error: %v", name, err)
		}
		if res.Compatible {
			t.Fatalf("%s: expected rejection, got %+v", name, res)
		}
	}

	if res, err := ParseAndCheckAdapterConfig([]byte(`{"peft_type":"LORA","r":8,"lora_alpha":16,"modules_to_save":[ ],"target_modules":["layers.47.self_attn.q_proj"]}`)); err != nil || !res.Compatible {
		t.Fatalf("expected valid empty modules_to_save and layer path, got res=%+v err=%v", res, err)
	}
	if _, err := ParseAndCheckAdapterConfig([]byte(`null`)); err == nil {
		t.Fatal("expected top-level null rejected")
	}
}

func TestValidateStrictJSON(t *testing.T) {
	bad := map[string][]byte{
		"invalid utf8":        []byte("{\"x\":\"\xff\"}"),
		"lone high surrogate": []byte(`{"x":"\uD800"}`),
		"lone low surrogate":  []byte(`{"x":"\uDC00"}`),
		"bad surrogate pair":  []byte(`{"x":"\uD800\u0041"}`),
		"dup key":             []byte(`{"r":8,"r":16}`),
		"dup escaped key":     []byte(`{"r":8,"\u0072":16}`),
		"overflow number":     []byte(`{"x":1e400}`),
		"trailing token":      []byte(`{"a":1} 2`),
		"depth > 64":          []byte(strings.Repeat(`{"a":`, 65) + `1` + strings.Repeat(`}`, 65)),
	}
	for name, body := range bad {
		if err := ValidateStrictJSON(body, 64); err == nil {
			t.Fatalf("%s: expected error, got nil", name)
		}
	}
	if err := ValidateStrictJSON([]byte(`{"note":"\uD83D\uDE00"}`), 64); err != nil {
		t.Fatalf("expected valid surrogate pair accepted, got %v", err)
	}
}

func TestDirNameResolveDirAndHFInput(t *testing.T) {
	repo, rev, sub, err := ResolveHFInput("https://huggingface.co/org/my-lora/tree/main/sub/dir")
	if err != nil || repo != "org/my-lora" || rev != "main" || sub != "sub/dir" {
		t.Fatalf("ResolveHFInput got (%q,%q,%q,%v)", repo, rev, sub, err)
	}
	if _, _, _, err := ResolveHFInput("https://evil.example.com/org/my-lora"); err == nil {
		t.Fatal("expected non-HF host rejected")
	}
	if _, _, _, err := ResolveHFInput("https://huggingface.co/org/my-lora/tree/main/../escape"); err == nil {
		t.Fatal("expected traversal rejected")
	}
	if got := DirName("owner-a/same-name", ""); got != "owner-a-same-name" {
		t.Fatalf("expected owner-a-same-name, got %q", got)
	}
	if got := DirName("owner-b/same-name", "peft"); got != "owner-b-same-name__peft" {
		t.Fatalf("expected owner-b-same-name__peft, got %q", got)
	}
	if DirName("owner/repo", "a/b") == DirName("owner/repo", "a__b") {
		t.Fatal("expected a/b and a__b to disambiguate")
	}
	if long := DirName("owner/repo", strings.Repeat("a", 240)); len(long) != MaxDirNameLen {
		t.Fatalf("expected length %d, got %d", MaxDirNameLen, len(long))
	}
	if DisambiguateDir("base", "Org/Repo", "s") != DisambiguateDir("base", "org/repo", "s") {
		t.Fatal("expected case-insensitive disambiguation hash")
	}

	managed := t.TempDir()
	firstDir, firstPath := ResolveDir(managed, "a-b/c", "")
	if err := os.MkdirAll(firstPath, 0o755); err != nil {
		t.Fatal(err)
	}
	meta, _ := json.Marshal(Meta{Repo: "a-b/c", Revision: "main"})
	if err := os.WriteFile(filepath.Join(firstPath, MetaFile), meta, 0o644); err != nil {
		t.Fatal(err)
	}
	secondDir, _ := ResolveDir(managed, "a/b-c", "")
	if secondDir == firstDir {
		t.Fatalf("expected collision between a-b/c and a/b-c disambiguated, both got %q", secondDir)
	}
}

func TestSearchCachingAnd429AndInspect(t *testing.T) {
	var hits atomic.Int32
	var mode atomic.Int32 // 0 = ok, 1 = 429
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		if mode.Load() == 1 {
			w.Header().Set("Retry-After", "120")
			w.WriteHeader(http.StatusTooManyRequests)
			return
		}
		if strings.HasSuffix(r.URL.Path, "/adapter_config.json") {
			w.Header().Set("RateLimit", `"api";r=5;t=60`)
			_, _ = w.Write([]byte(`{"peft_type":"LORA","r":8,"lora_alpha":16,"bias":"none","target_modules":["q_proj"]}`))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("RateLimit-Policy", `"fixed window";"api";q=500;w=300`)
		w.Header().Set("RateLimit", `"api";r=499;t=250`)
		if r.URL.Query().Get("search") != "" {
			_ = json.NewEncoder(w).Encode([]map[string]any{
				{
					"id": "org/deriv-peft", "downloads": 50, "likes": 2,
					"siblings": []map[string]string{{"rfilename": "peft/adapter_config.json"}, {"rfilename": "peft/adapter_model.safetensors"}},
				},
				{
					"id": "org/gguf-skip", "downloads": 999, "likes": 99,
					"siblings": []map[string]string{{"rfilename": "model.gguf"}},
				},
			})
			return
		}
		_ = json.NewEncoder(w).Encode([]map[string]any{
			{
				"id": "org/base-lora", "downloads": 100, "likes": 5,
				"tags":     []string{"base_model:adapter:Qwen/Qwen4-35B-A3B"},
				"siblings": []map[string]string{{"rfilename": "adapter_config.json"}, {"rfilename": "adapter_model.safetensors"}},
			},
		})
	}))
	defer srv.Close()

	c := newTestClient(srv.URL)
	managed := t.TempDir()
	r1, err := c.Search(context.Background(), SearchOpts{Base: "Qwen/Qwen4-35B-A3B", Query: "Qwen4", Limit: 30}, managed, nil)
	if err != nil || r1.RequestsUsed != 1 || r1.Cached || len(r1.Items) != 1 {
		t.Fatalf("unexpected r1: %+v err=%v", r1, err)
	}
	r2, err := c.Search(context.Background(), SearchOpts{Base: "Qwen/Qwen4-35B-A3B", Query: "Qwen4", Limit: 30}, managed, nil)
	if err != nil || !r2.Cached || r2.RequestsUsed != 0 || hits.Load() != 1 {
		t.Fatalf("expected cached search with 0 new hits, got hits=%d r2=%+v err=%v", hits.Load(), r2, err)
	}
	r3, err := c.Search(context.Background(), SearchOpts{Base: "Qwen/Qwen4-35B-A3B", Query: "Qwen4", IncludeDeriv: true, Limit: 30}, managed, nil)
	if err != nil || r3.RequestsUsed != 2 || len(r3.Items) != 2 || r3.Items[1].Subfolder != "peft" {
		t.Fatalf("unexpected derivative search: %+v err=%v", r3, err)
	}

	// Soft low budget (r=5) still permits Inspect.
	insp1, err := c.Inspect(context.Background(), "org/soft1", "main", "", managed, nil)
	if err != nil || !insp1.Compatible || insp1.Cached {
		t.Fatalf("unexpected insp1: %+v err=%v", insp1, err)
	}
	insp2, err := c.Inspect(context.Background(), "org/soft1", "main", "", managed, nil)
	if err != nil || !insp2.Cached {
		t.Fatalf("expected cached inspect, got %+v err=%v", insp2, err)
	}
	if _, err := c.Inspect(context.Background(), "org/soft2", "main", "", managed, nil); err != nil {
		t.Fatalf("expected inspect allowed during soft warning, got %v", err)
	}

	// Hard 429 blocks subsequent Search and Inspect without hitting the server again.
	c429 := newTestClient(srv.URL)
	mode.Store(1)
	before := hits.Load()
	if _, err := c429.Search(context.Background(), SearchOpts{Base: "Qwen/Qwen4-35B-A3B", Sort: "likes"}, managed, nil); err == nil {
		t.Fatal("expected 429 error on search")
	}
	if hits.Load() != before+1 {
		t.Fatalf("expected exactly 1 request to hit 429, got %d vs %d", hits.Load(), before+1)
	}
	if _, err := c429.Search(context.Background(), SearchOpts{Base: "Qwen/Qwen4-35B-A3B", Sort: "lastModified"}, managed, nil); err == nil {
		t.Fatal("expected cooldown error on search")
	}
	if _, err := c429.Inspect(context.Background(), "org/hard", "main", "", managed, nil); err == nil || !strings.Contains(err.Error(), "rate limit") {
		t.Fatalf("expected cooldown error on inspect, got %v", err)
	}
	if hits.Load() != before+1 {
		t.Fatalf("expected cooldown to block follow-up requests, got hits=%d want %d", hits.Load(), before+1)
	}

	// Pre-cancelled context returns ctx.Err() immediately.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := c.Inspect(ctx, "org/cancel", "main", "", managed, nil); !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}
}

func TestRateLimitDateDefaultAndNoHeader(t *testing.T) {
	c := NewClient()
	future := time.Now().Add(45 * time.Second).UTC().Format(http.TimeFormat)
	rl := c.recordRateLimit(&http.Response{
		StatusCode: http.StatusTooManyRequests,
		Header:     http.Header{"Retry-After": {future}},
	})
	if !rl.Limited || rl.ResetSeconds == nil || *rl.ResetSeconds < 40 || *rl.ResetSeconds > 50 {
		t.Fatalf("expected ~45s reset from HTTP-date, got %+v", rl)
	}
	savedUpdated := rl.UpdatedAt
	rl2 := c.recordRateLimit(&http.Response{StatusCode: http.StatusOK, Header: http.Header{}})
	if !rl2.Limited || rl2.UpdatedAt != savedUpdated {
		t.Fatalf("expected no-header 200 not to clear rate limit, got %+v", rl2)
	}

	c2 := NewClient()
	h2 := make(http.Header)
	h2.Set("RateLimit", `"api";r=0;t=120`)
	h2.Set("Retry-After", time.Now().Add(-time.Minute).UTC().Format(http.TimeFormat))
	rl3 := c2.recordRateLimit(&http.Response{
		StatusCode: http.StatusTooManyRequests,
		Header:     h2,
	})
	if !rl3.Limited || rl3.ResetSeconds == nil || *rl3.ResetSeconds != 120 {
		t.Fatalf("expected past HTTP-date not to reduce t=120, got %+v", rl3)
	}
	// Verify 24h ceiling clamp.
	c3 := NewClient()
	rl4 := c3.recordRateLimit(&http.Response{
		StatusCode: http.StatusTooManyRequests,
		Header:     http.Header{"Retry-After": {"999999"}},
	})
	if rl4.ResetSeconds == nil || *rl4.ResetSeconds != 24*3600 {
		t.Fatalf("expected 24h clamp, got %+v", rl4)
	}
}

func TestDownloadListDeleteAndCancel(t *testing.T) {
	weights := makeValidSafetensors(t)
	cfg := []byte(`{"peft_type":"LORA","base_model_name_or_path":"Qwen/Qwen4-35B-A3B","r":8,"lora_alpha":16,"bias":"none","target_modules":["q_proj"]}`)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/org/demo-lora/resolve/main/adapter_config.json", "/a/b-c/resolve/main/adapter_config.json":
			_, _ = w.Write(cfg)
		case "/org/demo-lora/resolve/main/adapter_model.safetensors", "/a/b-c/resolve/main/adapter_model.safetensors":
			_, _ = w.Write(weights)
		case "/org/slow-lora/resolve/main/adapter_config.json":
			<-r.Context().Done()
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	c := newTestClient(srv.URL)
	managed := t.TempDir()

	// Verify progress callback, atomic install, MetaFile, and ListLocal.
	var phases []string
	entry, err := c.Download(context.Background(), managed, DownloadRequest{Repo: "org/demo-lora"}, func(p DownloadProgress) {
		if len(phases) == 0 || phases[len(phases)-1] != p.Phase {
			phases = append(phases, p.Phase)
		}
	})
	if err != nil {
		t.Fatalf("Download failed: %v", err)
	}
	if !entry.Managed || !entry.Deletable || !entry.Compatible || entry.Repo != "org/demo-lora" || entry.Rank != 8 {
		t.Fatalf("unexpected entry: %+v", entry)
	}
	if strings.Join(phases, ",") != "config,weights,finalizing" {
		t.Fatalf("unexpected phases: %v", phases)
	}
	if _, err := os.Stat(filepath.Join(entry.Path, MetaFile)); err != nil {
		t.Fatalf("expected %s written: %v", MetaFile, err)
	}

	// Re-download succeeds (atomic backup swap) and honors InUseCheck hook.
	if _, err := c.Download(context.Background(), managed, DownloadRequest{
		Repo: "org/demo-lora",
		DownloadOpts: DownloadOpts{
			InUseCheck: func(string) error { return errors.New("busy") },
		},
	}, nil); err == nil || !strings.Contains(err.Error(), "busy") {
		t.Fatalf("expected InUseCheck error, got %v", err)
	}
	if _, err := c.Download(context.Background(), managed, DownloadRequest{Repo: "org/demo-lora"}, nil); err != nil {
		t.Fatalf("re-download atomic swap failed: %v", err)
	}

	// External scanDir entry + normalized inUseFn lookup.
	extDir := t.TempDir()
	_ = os.WriteFile(filepath.Join(extDir, "adapter_config.json"), cfg, 0o644)
	_ = os.WriteFile(filepath.Join(extDir, "adapter_model.safetensors"), weights, 0o644)
	list := ListLocal([]string{extDir}, managed, func(dir string) []string {
		if dir == entry.Path {
			return []string{"p1"}
		}
		return nil
	})
	if len(list) != 2 || !list[0].Managed || len(list[0].InUse) != 1 || list[0].InUse[0] != "p1" || list[1].Managed || list[1].Deletable {
		t.Fatalf("unexpected ListLocal: %+v", list)
	}

	// DeleteLocal guards traversal and in-use directories.
	if err := DeleteLocal(managed, "../escape", nil); err == nil {
		t.Fatal("expected traversal delete rejected")
	}
	if err := DeleteLocal(managed, entry.Dir, func(string) []string { return []string{"p1"} }); err == nil {
		t.Fatal("expected in-use delete rejected")
	}
	if err := DeleteLocal(managed, entry.Dir, nil); err != nil {
		t.Fatalf("DeleteLocal failed: %v", err)
	}
	if _, err := os.Stat(entry.Path); !os.IsNotExist(err) {
		t.Fatalf("expected removed, err=%v", err)
	}

	// Verify Download refuses direct collision overwrite via DirMatches.
	collDir := filepath.Join(managed, "a-b-c")
	if err := os.MkdirAll(collDir, 0o755); err != nil {
		t.Fatal(err)
	}
	collMeta, _ := json.Marshal(Meta{Repo: "a-b/c", Revision: "main"})
	if err := os.WriteFile(filepath.Join(collDir, MetaFile), collMeta, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Download(context.Background(), managed, DownloadRequest{Repo: "a/b-c"}, nil); err != nil {
		// ResolveDir disambiguates a/b-c so Download installs cleanly alongside a-b/c without overwriting it.
		t.Fatalf("expected disambiguated download for a/b-c to succeed alongside a-b/c, got %v", err)
	}
	if _, err := os.Stat(filepath.Join(collDir, MetaFile)); err != nil {
		t.Fatalf("expected existing a-b/c directory untouched: %v", err)
	}

	// Cancel returns ctx.Err() directly.
	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		time.Sleep(30 * time.Millisecond)
		cancel()
	}()
	if _, err := c.Download(ctx, managed, DownloadRequest{Repo: "org/slow-lora"}, nil); !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}
}

func TestSweepOrphanDirsAndDoOncePanicAndHFToken(t *testing.T) {
	managed := t.TempDir()
	for _, d := range []string{".tmp-demo-123", ".demo.old-abc", "keep-lora", ".tmp-", ".demo.old-"} {
		if err := os.MkdirAll(filepath.Join(managed, d), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	SweepOrphanDirs(managed)
	for _, gone := range []string{".tmp-demo-123", ".demo.old-abc"} {
		if _, err := os.Stat(filepath.Join(managed, gone)); !os.IsNotExist(err) {
			t.Fatalf("expected orphan %s removed, err=%v", gone, err)
		}
	}
	for _, keep := range []string{"keep-lora", ".tmp-", ".demo.old-"} {
		if _, err := os.Stat(filepath.Join(managed, keep)); err != nil {
			t.Fatalf("expected %s preserved, err=%v", keep, err)
		}
	}

	c := NewClient()
	started := make(chan struct{})
	release := make(chan struct{})
	leaderDone := make(chan any, 1)
	go func() {
		defer func() { leaderDone <- recover() }()
		_, _ = c.doOnce(context.Background(), "k", func() (any, error) {
			close(started)
			<-release
			panic("boom")
		})
	}()
	<-started
	waiterErr := make(chan error, 1)
	go func() {
		_, err := c.doOnce(context.Background(), "k", func() (any, error) { return "unexpected", nil })
		waiterErr <- err
	}()
	time.Sleep(15 * time.Millisecond)
	close(release)
	if r := <-leaderDone; r != "boom" {
		t.Fatalf("expected panic boom, got %v", r)
	}
	if err := <-waiterErr; err == nil {
		t.Fatal("expected waiter error after panic")
	}
	if v, err := c.doOnce(context.Background(), "k", func() (any, error) { return "ok", nil }); err != nil || v != "ok" {
		t.Fatalf("expected cleanup after panic, got v=%v err=%v", v, err)
	}

	t.Setenv("HF_TOKEN", "hf_tok")
	reqHTTP, cancelHTTP, err := c.newHFRequest(context.Background(), "http://huggingface.co/api/models", time.Second)
	if err != nil {
		t.Fatal(err)
	}
	cancelHTTP()
	if reqHTTP.Header.Get("Authorization") != "" {
		t.Fatal("expected HF_TOKEN omitted for http://huggingface.co")
	}
	reqHTTPS, cancelHTTPS, err := c.newHFRequest(context.Background(), "https://huggingface.co:443/api/models", time.Second)
	if err != nil {
		t.Fatal(err)
	}
	cancelHTTPS()
	if reqHTTPS.Header.Get("Authorization") != "Bearer hf_tok" {
		t.Fatalf("expected HF_TOKEN sent to https://huggingface.co:443, got %q", reqHTTPS.Header.Get("Authorization"))
	}
}

func TestNormalizePathTildeAndHeaderObjectAndHardCooldown(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	got := NormalizePath("~/models/loras/demo/adapter_config.json")
	want := filepath.Join(home, "models", "loras", "demo")
	if got != want {
		t.Fatalf("NormalizePath(~/...) = %q, want %q", got, want)
	}

	if HeaderMaxBytes != 100*1000*1000 {
		t.Fatalf("HeaderMaxBytes = %d, want 100000000", HeaderMaxBytes)
	}
	badST := filepath.Join(t.TempDir(), "adapter_model.safetensors")
	hdr := []byte(`["not-an-object"]`)
	buf := make([]byte, 8+len(hdr))
	buf[0] = byte(len(hdr))
	copy(buf[8:], hdr)
	if err := os.WriteFile(badST, buf, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := CheckSafetensorsHeader(badST); err == nil {
		t.Fatal("expected non-object safetensors JSON header rejected")
	}

	c := NewClient()
	h429 := make(http.Header)
	h429.Set("Retry-After", "120")
	c.RecordRateLimit(&http.Response{StatusCode: http.StatusTooManyRequests, Header: h429})
	h200 := make(http.Header)
	h200.Set("RateLimit", `"api";r=100;t=30`)
	c.RecordRateLimit(&http.Response{StatusCode: http.StatusOK, Header: h200})
	snap := c.SnapshotRateLimit()
	if !snap.Limited || snap.ResetSeconds == nil || *snap.ResetSeconds < 100 {
		t.Fatalf("expected active 429 cooldown preserved after in-flight 200 OK, got %+v", snap)
	}

	repo, rev, sub, err := ResolveHFInput("https://huggingface.co/owner/repo/tree/feature%2Ffoo/sub-dir")
	if err != nil || repo != "owner/repo" || rev != "feature/foo" || sub != "sub-dir" {
		t.Fatalf("ResolveHFInput(%%2F branch) = (%q, %q, %q, %v)", repo, rev, sub, err)
	}

	// Disambiguated <dir>-<hash8> LoRA remains discoverable after colliding directory is deleted.
	managed := t.TempDir()
	disName := DisambiguateDir(DirName("owner-foo/bar", ""), "owner-foo/bar", "")
	disDir := filepath.Join(managed, disName)
	if err := os.MkdirAll(disDir, 0o755); err != nil {
		t.Fatal(err)
	}
	_ = os.WriteFile(filepath.Join(disDir, "adapter_config.json"), []byte(`{}`), 0o644)
	_ = os.WriteFile(filepath.Join(disDir, "adapter_model.safetensors"), []byte("1234567890123456"), 0o644)
	metaBytes, _ := json.Marshal(Meta{Repo: "owner-foo/bar"})
	_ = os.WriteFile(filepath.Join(disDir, MetaFile), metaBytes, 0o644)
	if foundPath, ok := findInstalledPath(managed, nil, "owner-foo/bar", ""); !ok || foundPath != disDir {
		t.Fatalf("findInstalledPath disambiguated = (%q, %v), want (%q, true)", foundPath, ok, disDir)
	}
}
