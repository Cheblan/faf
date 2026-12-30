package main

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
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
}

func TestResolveHFRepoInput(t *testing.T) {
	repo, rev, sub, err := resolveHFRepoInput("https://huggingface.co/org/my-lora/tree/main/sub/dir")
	if err != nil || repo != "org/my-lora" || rev != "main" || sub != "sub/dir" {
		t.Fatalf("got (%q,%q,%q,%v)", repo, rev, sub, err)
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
