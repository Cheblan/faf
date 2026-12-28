package main

import (
	"encoding/json"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

func TestSupervisorUnavailableHint(t *testing.T) {
	for _, runtime := range []string{"docker", "podman"} {
		t.Setenv("container", runtime)
		if got := newSupervisor("/run/faf/control.sock").unavailableHint(); got != runtime+" compose up -d faf" {
			t.Fatalf("unexpected Compose hint: %s", got)
		}
	}
	custom := newSupervisor("/tmp/faf-dev.sock")
	if got := custom.unavailableHint(); got != custom.missingHint() {
		t.Fatalf("unexpected custom socket hint: %s", got)
	}
}

func TestSupervisorRuntimeAndAutoResolve(t *testing.T) {
	dir := t.TempDir()
	sock := filepath.Join(dir, "control.sock")
	ln, err := net.Listen("unix", sock)
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()

	var mu sync.Mutex
	running := true
	exitCode := 0
	mux := http.NewServeMux()
	mux.HandleFunc("GET /v1/status", func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		isRun, code := running, exitCode
		mu.Unlock()
		st := "stopped"
		if isRun {
			st = "running"
		} else if code != 0 {
			st = "exited"
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"status":     st,
			"running":    isRun,
			"exit_code":  code,
			"oom_killed": code == 137,
			"started_at": "2026-12-18T00:00:00Z",
		})
	})
	mux.HandleFunc("POST /v1/start", func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		was := running
		running = true
		mu.Unlock()
		if was {
			w.WriteHeader(http.StatusNotModified)
			return
		}
		w.WriteHeader(http.StatusNoContent)
	})
	mux.HandleFunc("POST /v1/stop", func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		was := running
		running = false
		mu.Unlock()
		if !was {
			w.WriteHeader(http.StatusNotModified)
			return
		}
		w.WriteHeader(http.StatusNoContent)
	})
	mux.HandleFunc("GET /v1/logs", func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		if running {
			_, _ = w.Write([]byte("line1\nline2\n"))
		}
	})

	srv := &http.Server{Handler: mux}
	go func() { _ = srv.Serve(ln) }()
	defer srv.Close()

	rt, err := resolveRuntime("auto", sock, "faf", "faf-server.service")
	if err != nil {
		t.Fatal(err)
	}
	if rt.kind() != "supervisor" || rt.target() != sock {
		t.Fatalf("resolveRuntime(auto, control.sock) = (%s, %s)", rt.kind(), rt.target())
	}

	st, err := rt.inspect()
	if err != nil || !st.running() || st.StartedAt != "2026-12-18T00:00:00Z" {
		t.Fatalf("inspect() = (%+v, %v), want running", st, err)
	}
	if err := rt.stop(); err != nil {
		t.Fatal(err)
	}
	st, err = rt.inspect()
	if err != nil || st.running() {
		t.Fatalf("after stop inspect() = (%+v, %v), want stopped", st, err)
	}
	if lines, err := rt.logs(50); err != nil || lines == nil || len(lines) != 0 {
		t.Fatalf("empty logs() = (%#v, %v), want an empty array", lines, err)
	}
	if err := rt.start(); err != nil {
		t.Fatal(err)
	}
	lines, err := rt.logs(50)
	if err != nil || len(lines) != 2 || lines[0] != "line1" || lines[1] != "line2" {
		t.Fatalf("logs() = (%v, %v)", lines, err)
	}

	a := &app{dir: dir, rt: rt, engineHost: "faf"}
	// This supervisor has no /v1/check-paths endpoint.
	must(t, os.WriteFile(filepath.Join(dir, "local.conf"), []byte("weights = "+filepath.Join(dir, "missing.faf")+"\n"), 0600))
	profile, err := a.summary("local")
	if err != nil || len(profile.Missing) == 0 || len(profile.PathIssues) != 0 {
		t.Fatalf("unexpected engine checks without supervisor support: %+v, %v", profile, err)
	}
	for _, code := range []int{127, 137} {
		mu.Lock()
		running, exitCode = false, code
		mu.Unlock()
		engine, _ := a.snapshot()
		if engine.Status != "failed" || engine.ExitCode == nil || *engine.ExitCode != code {
			t.Fatalf("supervisor exit %d reported as %+v", code, engine)
		}
		if code == 137 && (engine.Detail == nil || *engine.Detail != "the engine exited with code 137 (out of memory)") {
			t.Fatalf("lost supervisor OOM reason: %+v", engine)
		}
	}
	addr, port := a.address([]byte("host = 0.0.0.0\nport = 5301\n"))
	if addr != "faf:5301" || port != 5301 {
		t.Fatalf("address() with engineHost = (%q, %d), want (faf:5301, 5301)", addr, port)
	}
}

func TestSupervisorRejectsUnreadableSwitchBeforeStop(t *testing.T) {
	e := newEnv(t, 0)
	must(t, e.app.activate("alpha", []byte(e.file("alpha.conf"))))
	sock := filepath.Join(e.dir, "control.sock")
	ln, err := net.Listen("unix", sock)
	must(t, err)
	mux := http.NewServeMux()
	mux.HandleFunc("GET /v1/status", func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"status":"running","running":true}`))
	})
	mux.HandleFunc("POST /v1/stop", func(w http.ResponseWriter, r *http.Request) {
		t.Error("stopped the active engine before validating the new profile")
	})
	mux.HandleFunc("POST /v1/check-paths", func(w http.ResponseWriter, r *http.Request) {
		var req struct{ Checks []pathCheckRequest }
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Error(err)
			return
		}
		var results []pathCheckResult
		for _, c := range req.Checks {
			status := "ok"
			if c.Key == "weights" {
				status = filepath.Base(c.Path)
			}
			results = append(results, pathCheckResult{Key: c.Key, Path: c.Path, Mode: c.Mode, Status: status})
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"results": results})
	})
	srv := &http.Server{Handler: mux}
	go func() { _ = srv.Serve(ln) }()
	defer srv.Close()
	e.app.rt = newSupervisor(sock)
	for _, status := range []string{"not_found", "permission_denied", "protect_home"} {
		path := e.models + "/" + status
		e.write("beta", "weights = "+path+"\n")
		for _, action := range []string{"start", "restart"} {
			if message := e.act(action, "beta", 422)["error"].(string); !strings.Contains(message, path) {
				t.Fatal(message)
			}
		}
	}
	if e.app.active() != "alpha" || e.file(".active.conf") != e.file("alpha.conf") {
		t.Fatal("a failed switch replaced the active profile")
	}
}
