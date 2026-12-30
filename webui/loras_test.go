package main

import (
	"context"
	"encoding/binary"
	"encoding/json"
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

func newTestLoraApp(t *testing.T, srvURL string) *app {
	t.Helper()
	a := &app{
		dir:       t.TempDir(),
		modelsDir: t.TempDir(),
		rt:        newPodman("unused", "faf"),
	}
	a.initLoras()
	a.loras.hfBase = srvURL
	return a
}

func TestParseAndCheckAdapterConfig(t *testing.T) {
	valid := []byte(`{"peft_type":"LORA","base_model_name_or_path":"Qwen/Qwen4-35B-A3B","r":16,"lora_alpha":32,"bias":"none","target_modules":["q_proj","v_proj"]}`)
	res, err := parseAndCheckAdapterConfig(valid)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !res.Compatible || res.Rank != 16 || res.Alpha != 32 || res.TargetKind != "list" {
		t.Fatalf("unexpected result: %+v", res)
	}

	dora := []byte(`{"peft_type":"LORA","r":16,"lora_alpha":32,"use_dora":true,"target_modules":["q_proj"]}`)
	if res, _ := parseAndCheckAdapterConfig(dora); res.Compatible {
		t.Fatalf("expected DoRA to be rejected: %+v", res)
	}

	experts := []byte(`{"peft_type":"LORA","r":16,"lora_alpha":32,"target_modules":"model\\.layers\\..*\\.mlp\\.experts\\..*"}`)
	if res, _ := parseAndCheckAdapterConfig(experts); res.Compatible {
		t.Fatalf("expected mlp.experts to be rejected: %+v", res)
	}

	badRank := []byte(`{"peft_type":"LORA","r":512,"lora_alpha":32,"target_modules":["q_proj"]}`)
	if res, _ := parseAndCheckAdapterConfig(badRank); res.Compatible {
		t.Fatalf("expected r=512 to be rejected: %+v", res)
	}

	badBias := []byte(`{"peft_type":"LORA","r":8,"lora_alpha":16,"bias":"all","target_modules":["q_proj"]}`)
	if res, _ := parseAndCheckAdapterConfig(badBias); res.Compatible {
		t.Fatalf("expected bias=all to be rejected: %+v", res)
	}

	sharedExpAndUniform := []byte(`{
		"peft_type":"LORA","r":64,"lora_alpha":128,"bias":"none",
		"rank_pattern":{"21.attention.wo":64,"21.mlp.shared_experts.w2":64},
		"alpha_pattern":{"21.attention.wo":128,"21.mlp.shared_experts.w2":128},
		"target_modules":["21.attention.wo","21.mlp.shared_experts.w1","21.mlp.shared_experts.w2"]
	}`)
	if res, err := parseAndCheckAdapterConfig(sharedExpAndUniform); err != nil || !res.Compatible {
		t.Fatalf("expected shared_experts + uniform patterns to be compatible, got res=%+v err=%v", res, err)
	}

	nonUniform := []byte(`{
		"peft_type":"LORA","r":64,"lora_alpha":128,"bias":"none",
		"rank_pattern":{"21.attention.wo":32},
		"target_modules":["21.attention.wo"]
	}`)
	if res, _ := parseAndCheckAdapterConfig(nonUniform); res.Compatible {
		t.Fatalf("expected non-uniform rank_pattern to be rejected: %+v", res)
	}

	nullOptionals := map[string]string{
		"null use_dora":       `{"peft_type":"LORA","r":8,"lora_alpha":16,"use_dora":null,"target_modules":["q_proj"]}`,
		"null fan_in_fan_out": `{"peft_type":"LORA","r":8,"lora_alpha":16,"fan_in_fan_out":null,"target_modules":["q_proj"]}`,
		"null use_rslora":     `{"peft_type":"LORA","r":8,"lora_alpha":16,"use_rslora":null,"target_modules":["q_proj"]}`,
		"null bias":           `{"peft_type":"LORA","r":8,"lora_alpha":16,"bias":null,"target_modules":["q_proj"]}`,
	}
	for name, body := range nullOptionals {
		res, err := parseAndCheckAdapterConfig([]byte(body))
		if err != nil {
			t.Fatalf("%s: unexpected parse error: %v", name, err)
		}
		if !res.Compatible {
			t.Fatalf("%s: expected null optional field to be treated as absent (compatible), got %+v", name, res)
		}
	}

	strictRejects := map[string]string{
		"null target_modules":   `{"peft_type":"LORA","r":8,"lora_alpha":16,"target_modules":null}`,
		"empty target string":   `{"peft_type":"LORA","r":8,"lora_alpha":16,"target_modules":""}`,
		"empty target list":     `{"peft_type":"LORA","r":8,"lora_alpha":16,"target_modules":[]}`,
		"null target element":   `{"peft_type":"LORA","r":8,"lora_alpha":16,"target_modules":[null]}`,
		"unknown target module": `{"peft_type":"LORA","r":8,"lora_alpha":16,"target_modules":["not_a_real_proj"]}`,
		"routed experts bare":   `{"peft_type":"LORA","r":8,"lora_alpha":16,"target_modules":["experts.0.w1"]}`,
		"null peft_type":        `{"peft_type":null,"r":8,"lora_alpha":16,"target_modules":["q_proj"]}`,
		"null r":                `{"peft_type":"LORA","r":null,"lora_alpha":16,"target_modules":["q_proj"]}`,
		"null lora_alpha":       `{"peft_type":"LORA","r":8,"lora_alpha":null,"target_modules":["q_proj"]}`,
		"string fan_in_fan_out": `{"peft_type":"LORA","r":8,"lora_alpha":16,"fan_in_fan_out":"false","target_modules":["q_proj"]}`,
		"number use_rslora":     `{"peft_type":"LORA","r":8,"lora_alpha":16,"use_rslora":1,"target_modules":["q_proj"]}`,
		"int bias":              `{"peft_type":"LORA","r":8,"lora_alpha":16,"bias":0,"target_modules":["q_proj"]}`,
		"null rank_pattern":     `{"peft_type":"LORA","r":8,"lora_alpha":16,"rank_pattern":{"q_proj":null},"target_modules":["q_proj"]}`,
		"string alpha_pattern":  `{"peft_type":"LORA","r":8,"lora_alpha":16,"alpha_pattern":{"q_proj":"16"},"target_modules":["q_proj"]}`,
		"float rank_pattern":    `{"peft_type":"LORA","r":8,"lora_alpha":16,"rank_pattern":{"q_proj":8.5},"target_modules":["q_proj"]}`,
		"modules_to_save obj":   `{"peft_type":"LORA","r":8,"lora_alpha":16,"modules_to_save":{},"target_modules":["q_proj"]}`,
		"modules_to_save list":  `{"peft_type":"LORA","r":8,"lora_alpha":16,"modules_to_save":["lm_head"],"target_modules":["q_proj"]}`,
		"alpha f32 underflow":   `{"peft_type":"LORA","r":1,"lora_alpha":1e-46,"target_modules":["q_proj"]}`,
		"alpha f32 overflow":    `{"peft_type":"LORA","r":1,"lora_alpha":1e39,"target_modules":["q_proj"]}`,
	}
	for name, body := range strictRejects {
		res, err := parseAndCheckAdapterConfig([]byte(body))
		if err != nil {
			t.Fatalf("%s: unexpected parse error: %v", name, err)
		}
		if res.Compatible {
			t.Fatalf("%s: expected rejection, got compatible: %+v", name, res)
		}
	}

	wsModules := []byte(`{"peft_type":"LORA","r":8,"lora_alpha":16,"modules_to_save":[ ],"target_modules":["q_proj"]}`)
	if res, err := parseAndCheckAdapterConfig(wsModules); err != nil || !res.Compatible {
		t.Fatalf("expected modules_to_save:[ ] to be compatible, got res=%+v err=%v", res, err)
	}

	dupKeys := []byte(`{"peft_type":"LORA","r":8,"r":16,"lora_alpha":16,"target_modules":["q_proj"]}`)
	if _, err := parseAndCheckAdapterConfig(dupKeys); err == nil {
		t.Fatal("expected duplicate JSON keys to return error")
	}

	dupEsc := []byte(`{"peft_type":"LORA","r":8,"\u0072":16,"lora_alpha":16,"target_modules":["q_proj"]}`)
	if _, err := parseAndCheckAdapterConfig(dupEsc); err == nil {
		t.Fatal("expected escaped duplicate JSON keys to return error")
	}

	deep := strings.Repeat(`{"a":`, 65) + `1` + strings.Repeat(`}`, 65)
	if _, err := parseAndCheckAdapterConfig([]byte(deep)); err == nil {
		t.Fatal("expected nesting depth > 64 to return error")
	}
}

func TestResolveHFRepoInput(t *testing.T) {
	repo, rev, sub, err := resolveHFRepoInput("https://huggingface.co/org/my-lora/tree/main/sub/dir")
	if err != nil || repo != "org/my-lora" || rev != "main" || sub != "sub/dir" {
		t.Fatalf("got (%q,%q,%q,%v)", repo, rev, sub, err)
	}
	if got := loraDirName("owner-a/same-name", ""); got != "owner-a-same-name" {
		t.Fatalf("expected owner-a-same-name, got %q", got)
	}
	if got := loraDirName("owner-b/same-name", "peft"); got != "owner-b-same-name__peft" {
		t.Fatalf("expected owner-b-same-name__peft, got %q", got)
	}
	if _, _, _, err := resolveHFRepoInput("https://evil.example.com/org/my-lora"); err == nil {
		t.Fatal("expected non-HF host to fail")
	}
	if _, _, _, err := resolveHFRepoInput("https://huggingface.co/org/my-lora/tree/main/../escape"); err == nil {
		t.Fatal("expected path traversal to fail")
	}
}

func TestSearchHFLorasCachingAndRateLimit(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := hits.Add(1)
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("RateLimit-Policy", `"fixed window";"api";q=500;w=300`)
		w.Header().Set("RateLimit", `"api";r=499;t=250`)
		if r.URL.Query().Get("search") != "" {
			_ = json.NewEncoder(w).Encode([]map[string]any{
				{
					"id": "org/base-lora", "downloads": 100, "likes": 5,
					"tags":     []string{"base_model:adapter:Qwen/Qwen4-35B-A3B"},
					"siblings": []map[string]string{{"rfilename": "adapter_config.json"}, {"rfilename": "adapter_model.safetensors"}},
				},
				{
					"id": "org/deriv-untagged-peft", "downloads": 50, "likes": 2,
					"tags":     []string{"base_model:adapter:fork/Qwen4"},
					"siblings": []map[string]string{{"rfilename": "peft/adapter_config.json"}, {"rfilename": "peft/adapter_model.safetensors"}},
				},
				{
					"id": "org/gguf-only-skip", "downloads": 999, "likes": 99,
					"tags":     []string{"lora", "gguf"},
					"siblings": []map[string]string{{"rfilename": "model.gguf"}, {"rfilename": "README.md"}},
				},
			})
			return
		}
		if n > 10 {
			w.WriteHeader(http.StatusTooManyRequests)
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

	a := newTestLoraApp(t, srv.URL)
	r1, err := a.searchHFLoras(context.Background(), "Qwen/Qwen4-35B-A3B", "Qwen4", "downloads", false, 30)
	if err != nil {
		t.Fatalf("search 1 failed: %v", err)
	}
	if r1.RequestsUsed != 1 || r1.Cached || len(r1.Items) != 1 || r1.RateLimit.Remaining == nil || *r1.RateLimit.Remaining != 499 {
		t.Fatalf("unexpected r1: %+v", r1)
	}
	r2, err := a.searchHFLoras(context.Background(), "Qwen/Qwen4-35B-A3B", "Qwen4", "downloads", false, 30)
	if err != nil || !r2.Cached || r2.RequestsUsed != 0 || hits.Load() != 1 {
		t.Fatalf("expected cache hit with 0 new requests, got hits=%d r2=%+v err=%v", hits.Load(), r2, err)
	}
	r3, err := a.searchHFLoras(context.Background(), "Qwen/Qwen4-35B-A3B", "Qwen4", "downloads", true, 30)
	if err != nil || r3.RequestsUsed != 2 || len(r3.Items) != 2 {
		t.Fatalf("expected deduped 2-item derivative search (gguf-only skipped), got r3=%+v err=%v", r3, err)
	}
	if r3.Items[1].ID != "org/deriv-untagged-peft" || r3.Items[1].Subfolder != "peft" {
		t.Fatalf("expected subfolder 'peft' on derivative item, got %+v", r3.Items[1])
	}
}

func TestSearchHFLorasRespects429(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.Header().Set("Retry-After", "120")
		w.WriteHeader(http.StatusTooManyRequests)
	}))
	defer srv.Close()

	a := newTestLoraApp(t, srv.URL)
	if _, err := a.searchHFLoras(context.Background(), "Qwen/Qwen4-35B-A3B", "", "downloads", false, 10); err == nil {
		t.Fatal("expected 429 error")
	}
	if _, err := a.searchHFLoras(context.Background(), "Qwen/Qwen4-35B-A3B", "", "likes", false, 10); err == nil {
		t.Fatal("expected cooldown error")
	}
	if hits.Load() != 1 {
		t.Fatalf("expected cooldown to block second request, got hits=%d", hits.Load())
	}
}

func TestLoraDownloadListAndDelete(t *testing.T) {
	weights := makeValidSafetensors(t)
	cfg := []byte(`{"peft_type":"LORA","base_model_name_or_path":"Qwen/Qwen4-35B-A3B","r":8,"lora_alpha":16,"bias":"none","target_modules":["q_proj"]}`)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/org/demo-lora/resolve/main/adapter_config.json":
			_, _ = w.Write(cfg)
		case "/org/demo-lora/resolve/main/adapter_model.safetensors":
			_, _ = w.Write(weights)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	a := newTestLoraApp(t, srv.URL)
	if err := a.startLoraDownload(loraDownloadRequest{Repo: "org/demo-lora"}); err != nil {
		t.Fatalf("startLoraDownload: %v", err)
	}
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		a.loras.mu.Lock()
		st := a.loras.job.State
		jerr := a.loras.job.Error
		a.loras.mu.Unlock()
		if st == "complete" {
			break
		}
		if st == "failed" {
			t.Fatalf("download failed: %s", jerr)
		}
		time.Sleep(20 * time.Millisecond)
	}
	list := a.listLocalLoras("qwen4moe", "", "", "")
	items := list["items"].([]localLoraEntry)
	if len(items) != 1 || !items[0].Managed || !items[0].Deletable || !items[0].Compatible || items[0].Rank != 8 {
		t.Fatalf("unexpected local list: %+v", items)
	}
	if err := a.deleteLocalLora("../escape"); err == nil {
		t.Fatal("expected traversal delete to fail")
	}
	if err := a.deleteLocalLora(items[0].Dir); err != nil {
		t.Fatalf("delete failed: %v", err)
	}
	if _, err := os.Stat(filepath.Join(a.loras.managedRoot(a), items[0].Dir)); !os.IsNotExist(err) {
		t.Fatalf("expected dir removed, got err=%v", err)
	}
}

func TestLora429IncludesResetAndDownloadPreservesQueryMeta(t *testing.T) {
	weights := makeValidSafetensors(t)
	cfg := []byte(`{"peft_type":"LORA","base_model_name_or_path":"Qwen/Qwen4-35B-A3B","r":8,"lora_alpha":16,"bias":"none","target_modules":["q_proj"]}`)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/org/rl-lora/resolve/main/adapter_config.json":
			w.Header().Set("Retry-After", "42")
			w.WriteHeader(http.StatusTooManyRequests)
		case "/org/ok-lora/resolve/main/adapter_config.json":
			_, _ = w.Write(cfg)
		case "/org/ok-lora/resolve/main/adapter_model.safetensors":
			_, _ = w.Write(weights)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	a := newTestLoraApp(t, srv.URL)
	t.Cleanup(a.actions.Wait)

	if _, _, err := a.fetchLoraConfigBytes(context.Background(), "org/rl-lora", "main", ""); err == nil || !strings.Contains(err.Error(), "try again in 42s") {
		t.Fatalf("expected retry countdown in 429 error, got %v", err)
	}

	req := httptest.NewRequest(http.MethodPost, "http://localhost/api/loras/download?arch=qwen4exp", strings.NewReader(`{"repo":"org/ok-lora"}`))
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	a.ServeHTTP(w, req)
	if w.Code != http.StatusAccepted {
		t.Fatalf("POST download -> %d: %s", w.Code, w.Body)
	}
	var resp map[string]any
	if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
		t.Fatal(err)
	}
	if resp["resolved_arch"] != "qwen4exp" {
		t.Fatalf("expected resolved_arch=qwen4exp preserved, got %v", resp["resolved_arch"])
	}
	defs, _ := resp["defaults"].(map[string]any)
	if defs["base"] != "Qwen/Qwen3.8-Flash-Next" {
		t.Fatalf("expected defaults preserved, got %v", defs)
	}
	a.actions.Wait()
}

func TestLoraRateLimitDateDefaultAndNoHeader(t *testing.T) {
	lm := &loraManager{}

	// 1. 429 with HTTP-date Retry-After
	future := time.Now().Add(45 * time.Second).UTC().Format(http.TimeFormat)
	rl := lm.recordRateLimit(&http.Response{
		StatusCode: http.StatusTooManyRequests,
		Header:     http.Header{"Retry-After": {future}},
	})
	if !rl.Limited || rl.ResetSeconds == nil || *rl.ResetSeconds < 40 || *rl.ResetSeconds > 50 {
		t.Fatalf("expected ~45s reset from HTTP-date, got %+v", rl)
	}
	savedUpdated := rl.UpdatedAt

	// 2. Non-429 without RateLimit header must not clear Limited or bump UpdatedAt.
	rl2 := lm.recordRateLimit(&http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{},
	})
	if !rl2.Limited || rl2.UpdatedAt != savedUpdated {
		t.Fatalf("expected no-header 200 to leave rate limit intact, got %+v", rl2)
	}

	// 3. 429 with no Retry-After and no RateLimit t= defaults ResetSeconds to 60.
	lm2 := &loraManager{}
	rl3 := lm2.recordRateLimit(&http.Response{
		StatusCode: http.StatusTooManyRequests,
		Header:     http.Header{},
	})
	if !rl3.Limited || rl3.ResetSeconds == nil || *rl3.ResetSeconds != 60 {
		t.Fatalf("expected default 60s reset on bare 429, got %+v", rl3)
	}
}

func TestLoraDirNameLengthCapAndCollisions(t *testing.T) {
	longSub := strings.Repeat("a", 240)
	name := loraDirName("owner/repo", longSub)
	if len(name) > loraMaxDirNameLen {
		t.Fatalf("expected len <= %d, got %d (%q)", loraMaxDirNameLen, len(name), name)
	}
	if !strings.Contains(name, "-") || len(name) != loraMaxDirNameLen {
		t.Fatalf("expected truncated name with hash suffix, got %q", name)
	}

	subSlash := loraDirName("owner/repo", "a/b")
	subDouble := loraDirName("owner/repo", "a__b")
	if subSlash == subDouble {
		t.Fatalf("expected subfolder a/b and a__b to produce distinct dir names, both got %q", subSlash)
	}

	managed := t.TempDir()
	firstDir, firstPath := resolveLoraDir(managed, "a-b/c", "")
	if firstDir != "a-b-c" {
		t.Fatalf("expected clean owner-repo name, got %q", firstDir)
	}
	if err := os.MkdirAll(firstPath, 0o755); err != nil {
		t.Fatal(err)
	}
	meta, _ := json.Marshal(loraMeta{Repo: "a-b/c", Revision: "main"})
	if err := os.WriteFile(filepath.Join(firstPath, loraMetaFile), meta, 0o644); err != nil {
		t.Fatal(err)
	}
	secondDir, _ := resolveLoraDir(managed, "a/b-c", "")
	if secondDir == firstDir {
		t.Fatalf("expected collision between a-b/c and a/b-c to be disambiguated, both got %q", secondDir)
	}
}

func TestLoraNormalizeAndMissingSafetensors(t *testing.T) {
	if got := normalizeLoraPath("/models/loras/demo/adapter_config.json"); got != "/models/loras/demo" {
		t.Fatalf("unexpected normalize for adapter_config.json: %q", got)
	}
	if got := normalizeLoraPath("/models/loras/demo/adapter_model.safetensors"); got != "/models/loras/demo" {
		t.Fatalf("unexpected normalize for adapter_model.safetensors: %q", got)
	}

	a := newTestLoraApp(t, "")
	managed := a.loras.managedRoot(a)
	complete := filepath.Join(managed, "ok-lora")
	incomplete := filepath.Join(managed, "cfg-only")
	if err := os.MkdirAll(complete, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(incomplete, 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := []byte(`{"peft_type":"LORA","r":8,"lora_alpha":16,"bias":"none","target_modules":["q_proj"]}`)
	_ = os.WriteFile(filepath.Join(complete, "adapter_config.json"), cfg, 0o644)
	_ = os.WriteFile(filepath.Join(complete, "adapter_model.safetensors"), makeValidSafetensors(t), 0o644)
	_ = os.WriteFile(filepath.Join(incomplete, "adapter_config.json"), cfg, 0o644)
	_ = os.WriteFile(filepath.Join(a.dir, "p1.conf"), []byte("lora = "+filepath.Join(complete, "adapter_model.safetensors")+"\n"), 0o644)

	res := a.listLocalLoras("", "", "", "")
	items := res["items"].([]localLoraEntry)
	if len(items) != 1 || items[0].Dir != "ok-lora" {
		t.Fatalf("expected only complete LoRA listed, got %+v", items)
	}
	if len(items[0].InUse) != 1 || items[0].InUse[0] != "p1" {
		t.Fatalf("expected p1 in InUse via normalized file path, got %+v", items[0].InUse)
	}
}

func TestLoraDownloadRefusesCollisionOverwrite(t *testing.T) {
	weights := makeValidSafetensors(t)
	cfg := []byte(`{"peft_type":"LORA","r":8,"lora_alpha":16,"bias":"none","target_modules":["q_proj"]}`)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "adapter_config.json"):
			_, _ = w.Write(cfg)
		case strings.HasSuffix(r.URL.Path, "adapter_model.safetensors"):
			_, _ = w.Write(weights)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	a := newTestLoraApp(t, srv.URL)
	managed := a.loras.managedRoot(a)
	dest := filepath.Join(managed, "a-b-c")
	if err := os.MkdirAll(dest, 0o755); err != nil {
		t.Fatal(err)
	}
	meta, _ := json.Marshal(loraMeta{Repo: "a-b/c", Revision: "main"})
	if err := os.WriteFile(filepath.Join(dest, loraMetaFile), meta, 0o644); err != nil {
		t.Fatal(err)
	}

	err := a.runLoraDownload(context.Background(), managed, dest, "a/b-c", "main", "")
	if err == nil || !strings.Contains(err.Error(), "different repository") {
		t.Fatalf("expected conflict refusing to overwrite different repo, got %v", err)
	}
}

func TestLoraRateLimitNoResetAndPastDateAndSoftVsHard(t *testing.T) {
	lm := &loraManager{}

	hdr := func(kv ...string) http.Header {
		h := make(http.Header)
		for i := 0; i < len(kv); i += 2 {
			h.Set(kv[i], kv[i+1])
		}
		return h
	}

	// r<=20 without t= must set 60s fallback reset (no permanent lockout).
	rl := lm.recordRateLimit(&http.Response{
		StatusCode: http.StatusOK,
		Header:     hdr("RateLimit", `"api";r=10`),
	})
	if !rl.Limited || rl.ResetSeconds == nil || *rl.ResetSeconds != 60 {
		t.Fatalf("expected 60s fallback on r<=20 without t=, got %+v", rl)
	}
	if lm.hardCooldownLeft() != 0 {
		t.Fatalf("expected soft r<=20 warning not to trigger hard 429 cooldown, got %ds", lm.hardCooldownLeft())
	}

	// r>20 without t= must clear stale ResetSeconds.
	rl2 := lm.recordRateLimit(&http.Response{
		StatusCode: http.StatusOK,
		Header:     hdr("RateLimit", `"api";r=200`),
	})
	if rl2.Limited || rl2.ResetSeconds != nil {
		t.Fatalf("expected ResetSeconds cleared when r>20 and no t=, got %+v", rl2)
	}

	// 429 with RateLimit t=120 and past HTTP-date Retry-After must NOT reduce t=.
	past := time.Now().Add(-5 * time.Minute).UTC().Format(http.TimeFormat)
	rl3 := lm.recordRateLimit(&http.Response{
		StatusCode: http.StatusTooManyRequests,
		Header:     hdr("RateLimit", `"api";r=0;t=120`, "Retry-After", past),
	})
	if !rl3.Limited || rl3.ResetSeconds == nil || *rl3.ResetSeconds != 120 {
		t.Fatalf("expected past HTTP-date not to reduce t=120, got %+v", rl3)
	}
	if lm.hardCooldownLeft() < 115 {
		t.Fatalf("expected hard 429 cooldown ~120s, got %ds", lm.hardCooldownLeft())
	}

	// inspectHFLora stays responsive during soft r<=20 warning, blocked during hard 429.
	cfg := []byte(`{"peft_type":"LORA","r":8,"lora_alpha":16,"bias":"none","target_modules":["q_proj"]}`)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("RateLimit", `"api";r=5;t=60`)
		_, _ = w.Write(cfg)
	}))
	defer srv.Close()
	a := newTestLoraApp(t, srv.URL)
	if _, err := a.inspectHFLora(context.Background(), "org/soft1", "main", ""); err != nil {
		t.Fatalf("first inspect failed: %v", err)
	}
	if _, err := a.inspectHFLora(context.Background(), "org/soft2", "main", ""); err != nil {
		t.Fatalf("expected inspect allowed during soft r<=20 warning, got %v", err)
	}
	a.loras.recordRateLimit(&http.Response{
		StatusCode: http.StatusTooManyRequests,
		Header:     http.Header{"Retry-After": {"60"}},
	})
	if _, err := a.inspectHFLora(context.Background(), "org/hard", "main", ""); err == nil || !strings.Contains(err.Error(), "rate limit") {
		t.Fatalf("expected inspect blocked during hard 429 cooldown, got %v", err)
	}
}

func TestStrictJSONParityAndLayerOverflow(t *testing.T) {
	badInputs := map[string][]byte{
		"invalid utf8":        []byte("{\"peft_type\":\"LORA\",\"r\":8,\"lora_alpha\":16,\"target_modules\":[\"q_proj\"],\"x\":\"\xff\"}"),
		"lone high surrogate": []byte(`{"peft_type":"LORA","r":8,"lora_alpha":16,"target_modules":["q_proj"],"x":"\uD800"}`),
		"lone low surrogate":  []byte(`{"peft_type":"LORA","r":8,"lora_alpha":16,"target_modules":["q_proj"],"x":"\uDC00"}`),
		"bad surrogate pair":  []byte(`{"peft_type":"LORA","r":8,"lora_alpha":16,"target_modules":["q_proj"],"x":"\uD800\u0041"}`),
		"unused 1e400":        []byte(`{"peft_type":"LORA","r":8,"lora_alpha":16,"target_modules":["q_proj"],"unused":1e400}`),
		"top-level null":      []byte(`null`),
	}
	for name, body := range badInputs {
		if _, err := parseAndCheckAdapterConfig(body); err == nil {
			t.Fatalf("%s: expected error, got nil", name)
		}
	}
	validPair := []byte(`{"peft_type":"LORA","r":8,"lora_alpha":16,"target_modules":["q_proj"],"note":"\uD83D\uDE00"}`)
	if res, err := parseAndCheckAdapterConfig(validPair); err != nil || !res.Compatible {
		t.Fatalf("expected valid surrogate pair accepted, got res=%+v err=%v", res, err)
	}
	if parseBaseModulePath("layers.99999999999999999999.self_attn.q_proj") {
		t.Fatal("expected int64 layer index overflow rejected")
	}
	if !parseBaseModulePath("layers.47.self_attn.q_proj") {
		t.Fatal("expected valid layer path accepted")
	}
}

func TestLoraDoOncePanicSafetyAndHTTPSAndSweep(t *testing.T) {
	lm := &loraManager{inflight: make(map[string]*inflightCall)}
	started := make(chan struct{})
	release := make(chan struct{})
	leaderDone := make(chan any, 1)
	go func() {
		defer func() { leaderDone <- recover() }()
		_, _ = lm.doOnce("k", func() (any, error) {
			close(started)
			<-release
			panic("boom")
		})
	}()
	<-started
	waiterErr := make(chan error, 1)
	go func() {
		_, err := lm.doOnce("k", func() (any, error) { return "unexpected", nil })
		waiterErr <- err
	}()
	time.Sleep(15 * time.Millisecond)
	close(release)
	if r := <-leaderDone; r != "boom" {
		t.Fatalf("expected leader panic 'boom', got %v", r)
	}
	if err := <-waiterErr; err == nil {
		t.Fatal("expected waiter to receive error after leader panic")
	}
	val, err := lm.doOnce("k", func() (any, error) { return "ok", nil })
	if err != nil || val != "ok" {
		t.Fatalf("expected inflight cleaned up after panic, got val=%v err=%v", val, err)
	}

	t.Setenv("HF_TOKEN", "hf_tok")
	reqHTTP, cancelHTTP, err := lm.newHFRequest(context.Background(), "http://huggingface.co/api/models", time.Second)
	if err != nil {
		t.Fatal(err)
	}
	cancelHTTP()
	if reqHTTP.Header.Get("Authorization") != "" {
		t.Fatal("expected HF_TOKEN omitted for http://huggingface.co")
	}
	reqPort, cancelPort, err := lm.newHFRequest(context.Background(), "https://huggingface.co:443/api/models", time.Second)
	if err != nil {
		t.Fatal(err)
	}
	cancelPort()
	if reqPort.Header.Get("Authorization") != "Bearer hf_tok" {
		t.Fatalf("expected HF_TOKEN sent to https://huggingface.co:443, got %q", reqPort.Header.Get("Authorization"))
	}

	if d1, d2 := disambiguateLoraDir("base", "Org/Repo", "s"), disambiguateLoraDir("base", "org/repo", "s"); d1 != d2 {
		t.Fatalf("expected case-insensitive disambiguation hash, got %q vs %q", d1, d2)
	}

	// Sweep orphan .tmp-* and .*.old-* dirs on startup while preserving valid entries.
	modelsRoot := t.TempDir()
	managed := filepath.Join(modelsRoot, loraSubdir)
	for _, d := range []string{".tmp-demo-123", ".demo.old-abc", "keep-lora", ".tmp-", ".demo.old-"} {
		if err := os.MkdirAll(filepath.Join(managed, d), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	a := &app{dir: t.TempDir(), modelsDir: modelsRoot, rt: newPodman("unused", "faf")}
	a.initLoras()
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
}
