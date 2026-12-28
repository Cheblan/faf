package main

import (
	"bytes"
	"context"
	"net"
	"os"
	"strconv"
	"strings"
	"testing"
	"time"
)

const networkPath = "/api/webui/network"

func startTestPanel(t *testing.T) (*env, *panelServer) {
	t.Helper()
	e := newEnv(t, 0)
	s, err := e.app.startPanel("127.0.0.1", 0)
	must(t, err)
	e.url = "http://" + s.current.Addr
	t.Cleanup(func() { s.Shutdown(context.Background()) })
	return e, s
}

func expectPanelClosed(t *testing.T, address string) {
	t.Helper()
	until := time.Now().Add(2 * time.Second)
	for time.Now().Before(until) {
		conn, err := net.DialTimeout("tcp", strings.TrimPrefix(address, "http://"), 100*time.Millisecond)
		if err != nil {
			return
		}
		conn.Close()
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("listener still accepts connections on %s", address)
}

func TestNetworkLockedInContainer(t *testing.T) {
	t.Setenv("FAF_LOCK_NETWORK", "1")
	e, _ := startTestPanel(t)
	got := e.get(networkPath)
	if got["locked"] != true {
		t.Fatalf("expected locked=true, got %v", got)
	}
	res := e.call("POST", networkPath+"/preview", listenRequest{Host: "127.0.0.1", Port: freePort(t)}, 403)
	if errMsg, _ := res["error"].(string); !strings.Contains(errMsg, "container") {
		t.Fatalf("expected container lock error, got %v", res)
	}
}

func TestNetworkProofRequiresNewListener(t *testing.T) {
	e, s := startTestPanel(t)
	first := e.url
	port := freePort(t)
	req := listenRequest{Host: "127.0.0.1", Port: port}
	res := e.call("POST", networkPath+"/preview", req, 200)
	if res["timeout_ms"] != float64(30000) || res["listen_host"] != "127.0.0.1" {
		t.Fatalf("bad trial: %v", res)
	}
	token := res["token"].(string)
	proof := map[string]string{"token": token}
	if token == "" {
		t.Fatal("missing challenge")
	}
	if status, b := e.do("GET", networkPath, nil, nil); status != 200 || bytes.Contains(b, []byte(token)) {
		t.Fatalf("trial token exposed: %d", status)
	}
	e.call("POST", networkPath+"/preview", req, 409)
	e.call("POST", networkPath+"/cancel", map[string]string{"token": "old"}, 409)
	if status, _ := e.do("POST", "/confirm", proof, nil); status != 404 {
		t.Fatalf("old listener accepted confirmation: %d", status)
	}
	if e.app.loadWebuiConfig().ListenPort != 0 {
		t.Fatal("unconfirmed address persisted")
	}
	// A different tab can still complete setup while the test runs.
	e.call("PUT", "/api/webui/config", map[string]any{"scan_dirs": []string{e.models}, "setup_done": true}, 200)
	e.url = "http://127.0.0.1:" + strconv.Itoa(port)
	for _, path := range []string{"/", "/api/state", "/api/webui/config", networkPath, "/api/logs", "/api/profiles/alpha", "/confirm/../api/state"} {
		if status, _ := e.do("GET", path, nil, nil); status != 404 {
			t.Fatalf("exposed %s on trial: %d", path, status)
		}
	}
	if status, b := e.do("GET", "/confirm", nil, nil); status != 200 || bytes.Contains(b, []byte(token)) || !bytes.Contains(b, []byte("Keep this address")) {
		t.Fatal("invalid confirmation page")
	}
	for _, h := range []map[string]string{{"Origin": first, "Content-Type": "application/json"}, {"Host": "external.example", "Content-Type": "application/json"}, {"Content-Type": "text/plain"}} {
		if status, _ := e.do("POST", "/confirm", proof, h); status != 403 && status != 415 {
			t.Fatalf("accepted unsafe confirmation: %d", status)
		}
	}
	e.call("POST", "/confirm", map[string]string{"token": "wrong"}, 403)
	e.call("POST", "/confirm", proof, 200)
	expectPanelClosed(t, first)
	cfg := e.app.loadWebuiConfig()
	if !cfg.SetupDone || cfg.ListenPort != port || cfg.ListenHost != req.Host || len(cfg.ScanDirs) != 1 || cfg.ScanDirs[0] != e.models {
		t.Fatalf("lost settings: %+v", cfg)
	}
	got := e.get("/api/webui/config")
	if got["active_listen_port"] != float64(port) || got["restart_required"] != false {
		t.Fatalf("unexpected endpoint: %v", got)
	}
	if status, _ := e.do("POST", "/confirm", proof, nil); status != 404 {
		t.Fatal("confirmation replay accepted")
	}

	// A restart reads the confirmed address. Restoring defaults must use the new launch flags.
	s.Shutdown(context.Background())
	def := freePort(t)
	next, err := e.app.startPanel("127.0.0.1", def)
	must(t, err)
	defer next.Shutdown(context.Background())
	if e.get(networkPath)["listen_port"] != float64(port) {
		t.Fatal("restart ignored the saved port")
	}
	reset := e.call("POST", networkPath+"/preview", listenRequest{Defaults: true}, 200)
	if reset["listen_port"] != float64(def) {
		t.Fatal("reset did not honor --port")
	}
	e.url = "http://127.0.0.1:" + strconv.Itoa(def)
	e.call("POST", "/confirm", map[string]any{"token": reset["token"]}, 200)
	if cfg := e.app.loadWebuiConfig(); cfg.ListenPort != 0 || cfg.ListenHost != "" || !cfg.SetupDone {
		t.Fatalf("unexpected defaults: %+v", cfg)
	}
}

func TestNetworkRollback(t *testing.T) {
	e, s := startTestPanel(t)
	e.call("PUT", "/api/webui/config", map[string]any{"setup_done": true}, 200)
	before := e.file(".webui.json")
	original := e.get(networkPath)["listen_port"]
	for _, req := range []listenRequest{{Host: "", Port: 5380}, {Host: "bad host", Port: 5380}, {Host: "127.0.0.1", Port: 0}, {Host: "127.0.0.1", Port: 65536}, {Host: "224.0.0.1", Port: 5380}, {Host: "127.0.0.1", Port: int(original.(float64))}} {
		e.call("POST", networkPath+"/preview", req, 400)
	}
	busy, err := net.Listen("tcp", "127.0.0.1:0")
	must(t, err)
	defer busy.Close()
	e.call("POST", networkPath+"/preview", listenRequest{Host: "127.0.0.1", Port: busy.Addr().(*net.TCPAddr).Port}, 409)
	req := listenRequest{Host: "127.0.0.1", Port: freePort(t)}
	previewURL := "127.0.0.1:" + strconv.Itoa(req.Port)
	first, err := s.begin(req, 60*time.Millisecond)
	must(t, err)
	expectPanelClosed(t, previewURL)
	if e.get(networkPath)["testing"] != false {
		t.Fatal("test still active after expiry")
	}
	second := e.call("POST", networkPath+"/preview", req, 200)
	e.call("POST", networkPath+"/cancel", first, 409)
	e.call("POST", networkPath+"/cancel", second, 200)
	expectPanelClosed(t, previewURL)
	if got := e.get(networkPath); got["listen_port"] != original || got["testing"] != false {
		t.Fatalf("rollback changed current panel: %v", got)
	}
	if before != e.file(".webui.json") {
		t.Fatal("rollback rewrote the configuration")
	}
	e.call("POST", networkPath+"/preview", req, 200)
	s.Shutdown(context.Background())
	expectPanelClosed(t, e.url)
	expectPanelClosed(t, previewURL)
	if before != e.file(".webui.json") {
		t.Fatal("shutdown saved the trial")
	}
}

func TestNetworkSaveFailureKeepsOriginalListener(t *testing.T) {
	e, s := startTestPanel(t)
	original := e.url
	req := listenRequest{Host: "127.0.0.1", Port: freePort(t)}
	res := e.call("POST", networkPath+"/preview", req, 200)
	must(t, os.WriteFile(e.app.webuiConfigPath(), []byte("{broken"), 0o600))
	e.url = "http://127.0.0.1:" + strconv.Itoa(req.Port)
	e.call("POST", "/confirm", res, 500)
	e.url = original
	e.call("POST", networkPath+"/cancel", res, 200)
	if e.file(".webui.json") != "{broken" {
		t.Fatal("damaged config overwritten")
	}
	s.Shutdown(context.Background())
	if _, err := e.app.startPanel("127.0.0.1", 0); err == nil {
		t.Fatal("silently fell back to the launch address on damaged config")
	}
}
