package main

// The API against a fake Podman. The config checker is compiled from cfgcheck.cpp with the local C++ compiler, so
// validation is the engine's own; FAF_CFGCHECK=/path/to/cfgcheck uses a built one instead. The Go test cache does
// not see changes to ../serve: use -count=1 after editing the engine's option table.

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

var checker string

func TestMain(m *testing.M) { os.Exit(testMain(m)) }

func testMain(m *testing.M) int {
	if socket := os.Getenv("FAF_FAKE_PODMAN"); socket != "" {
		return serveFakePodman(socket, os.Getenv("FAF_FAKE_CONFIG"))
	}
	log.SetOutput(io.Discard)
	if checker = os.Getenv("FAF_CFGCHECK"); checker == "" {
		for _, compiler := range []string{"c++", "g++", "clang++"} {
			if _, err := exec.LookPath(compiler); err != nil {
				continue
			}
			dir, err := os.MkdirTemp("", "faf-cfgcheck-")
			if err != nil {
				panic(err)
			}
			defer os.RemoveAll(dir)
			checker = filepath.Join(dir, "cfgcheck")
			command := exec.Command(compiler, "-std=c++20", "-I.", "webui/cfgcheck.cpp", "serve/server_config.cpp",
				"-o", checker)
			command.Dir = ".."
			if out, err := command.CombinedOutput(); err != nil {
				fmt.Fprintf(os.Stderr, "cfgcheck does not build: %v\n%s", err, out)
				return 1
			}
			break
		}
	}
	return m.Run()
}

// serveFakePodman is for working on the UI without a GPU box (README): the test binary serves the fake until ^C.
func serveFakePodman(socket, config string) int {
	os.Remove(socket)
	fake, err := startFakePodman(socket, config, 3*time.Second)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	fmt.Println("fake Podman on", socket)
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	<-ctx.Done()
	fake.close()
	os.Remove(socket)
	return 0
}

const profileText = `# NAME: test profile
weights = MODELS/weights.faf
ngram = NGRAM
tokenizer = MODELS/tokenizer.json
temperature = 0.6
top-p = 0.95
top-k = 20
model-id = NAME-model
host = 127.0.0.1
port = PORT

# memory
capacity = 262144               # per slot
total-slots = 2
`

type env struct {
	t                                  *testing.T
	dir, models, profiles, static, url string
	port                               map[string]int
	fake                               *fakePodman
	app                                *app
}

func freePort(t *testing.T) int {
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer listener.Close()
	return listener.Addr().(*net.TCPAddr).Port
}

func must(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func newEnv(t *testing.T, startup time.Duration) *env {
	t.Helper()
	if checker == "" {
		t.Skip("no C++ compiler and no FAF_CFGCHECK")
	}
	dir, err := os.MkdirTemp("/tmp", "faf-") // short: unix socket paths are limited
	must(t, err)
	t.Cleanup(func() { os.RemoveAll(dir) })
	e := &env{t: t, dir: dir, models: dir + "/models", profiles: dir + "/profiles", static: dir + "/static",
		port: map[string]int{"alpha": freePort(t), "beta": freePort(t)}}
	for _, d := range []string{e.models, e.profiles, e.static + "/assets"} {
		must(t, os.MkdirAll(d, 0o755))
	}
	for path, content := range map[string]string{e.static + "/index.html": "<title>ui</title>",
		e.static + "/assets/app.js": "1", dir + "/secret.txt": "secret"} {
		must(t, os.WriteFile(path, []byte(content), 0o644))
	}
	must(t, os.Symlink(dir+"/secret.txt", e.static+"/link.txt"))
	must(t, os.Symlink("../secret.txt", e.static+"/relative.txt"))
	for _, file := range []string{"weights.faf", "ngram.table", "tokenizer.json", "vision.faf", "config.json", "preprocessor_config.json"} {
		must(t, os.WriteFile(e.models+"/"+file, make([]byte, 100), 0o644))
	}
	for name, ngram := range map[string]string{"alpha": e.models + "/ngram.table", "beta": e.models + "/absent"} {
		text := strings.NewReplacer("NAME", name, "MODELS", e.models, "NGRAM", ngram, "PORT", strconv.Itoa(e.port[name]))
		e.write(name, text.Replace(profileText))
	}
	e.fake, err = startFakePodman(dir+"/podman.sock", e.profiles+"/.active.conf", startup)
	must(t, err)
	t.Cleanup(e.fake.close)
	e.app, err = newApp(e.profiles, checker, "../docs/CONFIGURATION.md", e.static, "../deploy", "",
		newPodman(dir+"/podman.sock", "faf"))
	must(t, err)
	server := httptest.NewServer(e.app)
	e.url = server.URL
	t.Cleanup(server.Close)
	t.Cleanup(e.app.actions.Wait) // cleanups run last-in first-out: this one first
	return e
}

func (e *env) write(name, text string) {
	e.t.Helper()
	must(e.t, os.WriteFile(e.profiles+"/"+name+".conf", []byte(text), 0o644))
}

func (e *env) file(name string) string {
	e.t.Helper()
	data, err := os.ReadFile(e.profiles + "/" + name)
	must(e.t, err)
	return string(data)
}

func (e *env) listing() []string {
	entries, err := os.ReadDir(e.profiles)
	must(e.t, err)
	var names []string
	for _, entry := range entries {
		names = append(names, entry.Name())
	}
	return names
}

// do sends a request; body is nil, a raw string, or a value to encode. nil headers: JSON content type when mutating.
func (e *env) do(method, path string, body any, headers map[string]string) (int, []byte) {
	e.t.Helper()
	var reader io.Reader
	if raw, ok := body.(string); ok {
		reader = strings.NewReader(raw)
	} else if body != nil {
		data, err := json.Marshal(body)
		must(e.t, err)
		reader = strings.NewReader(string(data))
	}
	request, err := http.NewRequest(method, e.url+path, reader)
	must(e.t, err)
	if headers == nil && method != "GET" {
		headers = map[string]string{"Content-Type": "application/json"}
	}
	for key, value := range headers {
		if key == "Host" {
			request.Host = value
		} else {
			request.Header.Set(key, value)
		}
	}
	response, err := http.DefaultClient.Do(request)
	must(e.t, err)
	defer response.Body.Close()
	data, err := io.ReadAll(response.Body)
	must(e.t, err)
	return response.StatusCode, data
}

// call expects a status and decodes the JSON reply.
func (e *env) call(method, path string, body any, want int) map[string]any {
	e.t.Helper()
	status, data := e.do(method, path, body, nil)
	if status != want {
		e.t.Fatalf("%s %s %v: %d %s, want %d", method, path, body, status, data, want)
	}
	var reply map[string]any
	must(e.t, json.Unmarshal(data, &reply))
	return reply
}

func (e *env) get(path string) map[string]any { e.t.Helper(); return e.call("GET", path, nil, 200) }

func (e *env) engine() map[string]any {
	e.t.Helper()
	return e.get("/api/state")["engine"].(map[string]any)
}

func (e *env) waitStatus(status string) map[string]any {
	e.t.Helper()
	deadline := time.Now().Add(15 * time.Second)
	for {
		engine := e.engine()
		if engine["status"] == status {
			return engine
		}
		if time.Now().After(deadline) {
			e.t.Fatalf("never %s: %v", status, engine)
		}
		time.Sleep(20 * time.Millisecond)
	}
}

func (e *env) act(action, profile string, want int) map[string]any {
	e.t.Helper()
	body := map[string]any{"action": action}
	if profile != "" {
		body["profile"] = profile
	}
	return e.call("POST", "/api/engine", body, want)
}

// running starts a profile and waits until its engine answers.
func (e *env) running(profile string) {
	e.t.Helper()
	e.act("start", profile, 202)
	e.app.actions.Wait()
	e.waitStatus("running")
}

func (e *env) version(name string) string {
	e.t.Helper()
	return e.get("/api/profiles/" + name)["version"].(string)
}

func (e *env) set(name string, changes map[string]any, want int) map[string]any {
	e.t.Helper()
	return e.call("PUT", "/api/profiles/"+name, map[string]any{"version": e.version(name), "set": changes}, want)
}

func (e *env) steer(name, directive string) {
	e.write(name, e.file(name+".conf")+"# fake: "+directive+"\n")
}

func expect(t *testing.T, got map[string]any, want map[string]any) {
	t.Helper()
	for key, value := range want {
		if fmt.Sprint(got[key]) != fmt.Sprint(value) {
			t.Errorf("%s = %v, want %v (in %v)", key, got[key], value, got)
		}
	}
}

func TestStateListsProfiles(t *testing.T) {
	e := newEnv(t, time.Second)
	state := e.get("/api/state")
	if health, present := state["health"]; !present || health != nil {
		t.Error("health must be null")
	}
	_, data := e.do("GET", "/api/state", nil, nil)
	engine := `"engine":{"status":"stopped","detail":null,"profile":"alpha","since":null,"exit_code":null,` +
		`"stale":false,"runtime":"podman","target":"faf","container":"faf","checker_ok":true}`
	alpha := fmt.Sprintf(`"name":"alpha","model_id":"alpha-model","weights":"%s/weights.faf","weights_ok":true,`+
		`"weights_bytes":100,"missing":[]`, e.models)
	for _, want := range []string{engine, alpha, `"missing":["ngram"]`, `"env":{"deploy_mode":"container"`} {
		if !strings.Contains(string(data), want) {
			t.Errorf("state lacks %s:\n%s", want, data)
		}
	}
	// created at boot, and not a profile itself
	if e.file(".active.conf") != e.file("alpha.conf") || len(state["profiles"].([]any)) != 2 {
		t.Error("boot copy or listing")
	}
}

func TestSchema(t *testing.T) {
	e := newEnv(t, time.Second)
	_, data := e.do("GET", "/api/schema", nil, nil)
	want := `{"name":"slot-capacity","kind":"int","lo":4096,"hi":1048576,"default":"262144","help":`
	if !strings.Contains(string(data), want) || !strings.Contains(string(data), `"lo":null,"hi":null`) ||
		!strings.Contains(string(data), `"lm-head-lora":"lora"`) ||
		!strings.Contains(string(data), `"capacity":"slot-capacity"`) {
		t.Errorf("schema: %.300s", data)
	}
	out, err := exec.Command(checker, "--help").Output()
	must(t, err)
	fixture, err := os.ReadFile("testdata/help.txt")
	must(t, err)
	if string(out) != string(fixture) {
		t.Error("testdata/help.txt is out of date with cfgcheck --help")
	}
}

func TestSetEditsInPlace(t *testing.T) {
	e := newEnv(t, time.Second)
	original := e.file("alpha.conf")
	reply := e.set("alpha", map[string]any{"slot-capacity": "8192", "total-slots": nil, "mtp": "off"}, 200)
	want := strings.Replace(strings.Replace(original, "262144     ", "8192     ", 1), "total-slots = 2\n", "mtp = off\n", 1)
	if e.file("alpha.conf") != want || reply["text"] != want {
		t.Fatalf("got %q", e.file("alpha.conf"))
	}
	values := reply["values"].(map[string]any)
	if values["slot-capacity"] != "8192" || values["capacity"] != nil {
		t.Error(values)
	}
	if e.file("alpha.conf.bak") != original {
		t.Error("no backup of the previous file")
	}
}

func TestVersionConflict(t *testing.T) {
	e := newEnv(t, time.Second)
	stale := e.version("alpha")
	e.write("alpha", e.file("alpha.conf")+"mtp = off\n")
	before := e.file("alpha.conf")
	e.call("PUT", "/api/profiles/alpha", map[string]any{"version": stale, "set": map[string]any{"chunk": "1"}}, 409)
	if e.file("alpha.conf") != before {
		t.Error("the file changed")
	}
}

func TestInvalidValuesLeaveTheFileAlone(t *testing.T) {
	e := newEnv(t, time.Second)
	before, listing := e.file("alpha.conf"), e.listing()
	for _, c := range []struct {
		changes map[string]any
		message string
	}{
		{map[string]any{"chunk": "0"}, "chunk = 0 is out of range"},
		{map[string]any{"mtp": "yes"}, "expected on or off"},
		{map[string]any{"nope": "1"}, "unknown key 'nope'"},
		{map[string]any{"weights": "relative"}, "is relative"},
		{map[string]any{"chunk": ""}, "empty value"},
		{map[string]any{"model-id": "a # b"}, "can't contain"},
		{map[string]any{"model-id": "a\nport = 1"}, "can't contain"},
		{map[string]any{"port = 1\nchunk": "1"}, "invalid option name"},
	} {
		message := e.set("alpha", c.changes, 422)["error"].(string)
		if !strings.Contains(message, c.message) || strings.Contains(message, "check `") {
			t.Errorf("%v: %s", c.changes, message)
		}
	}
	version := e.version("alpha")
	for _, bad := range []string{`"set":{"chunk":5}`, `"set":[]`, `"text":5`, `"set":{},"text":""`, `"set":null`,
		`"set":{"capacity":"5000","slot-capacity":"6000"}`} {
		e.call("PUT", "/api/profiles/alpha", `{"version":"`+version+`",`+bad+`}`, 400)
	}
	e.call("PUT", "/api/profiles/alpha", `{"set":{}}`, 400)
	if e.file("alpha.conf") != before || !slices.Equal(e.listing(), listing) { // no .bak, no temporary files
		t.Error("the profiles directory changed", e.listing())
	}
}

func TestRawText(t *testing.T) {
	e := newEnv(t, time.Second)
	text := e.file("alpha.conf")
	put := func(text string, want int) map[string]any {
		return e.call("PUT", "/api/profiles/alpha", map[string]any{"version": e.version("alpha"), "text": text}, want)
	}
	if message := put(text+"slot-capacity = 5000\n", 422)["error"].(string); !strings.Contains(message,
		"duplicate key 'slot-capacity'") {
		t.Error(message)
	}
	if e.file("alpha.conf") != text {
		t.Error("the file changed")
	}
	put("# empty\n", 200)
	if e.file("alpha.conf") != "# empty\n" {
		t.Error("not saved")
	}
}

// The reply carries the engine's line, key and reason, not its C++ "function (file:line): check `...` failed:".
func TestCheckerMessage(t *testing.T) {
	e := newEnv(t, time.Second)
	for text, want := range map[string]string{
		"port = 70000\n":      "config file alpha.conf:1: port = 70000 is out of range [1, 65535]",
		"#\nbogus-key = 1\n":  "config file alpha.conf:2: unknown key 'bogus-key'; see faf-server --help",
		"mtp-margin = wide\n": `config file alpha.conf:1: mtp-margin = "wide" is not a number`,
	} {
		body := map[string]any{"version": e.version("alpha"), "text": text}
		if got := e.call("PUT", "/api/profiles/alpha", body, 422)["error"]; got != want {
			t.Errorf("got %q, want %q", got, want)
		}
	}
}

func TestDuplicateAndDelete(t *testing.T) {
	e := newEnv(t, time.Second)
	copyOf := func(name, from string, want int) map[string]any {
		return e.call("POST", "/api/profiles", map[string]any{"name": name, "from": from}, want)
	}
	if copyOf("gamma", "alpha", 201)["name"] != "gamma" || e.file("gamma.conf") != e.file("alpha.conf") {
		t.Error("not a copy")
	}
	copyOf("gamma", "beta", 409)
	copyOf("delta", "nope", 404)
	e.call("POST", "/api/profiles", `{"name":"delta"}`, 400)
	if created := e.call("POST", "/api/profiles", map[string]any{"name": "fresh", "blank": true}, 201); created["name"] != "fresh" {
		t.Fatalf("expected blank profile fresh, got %v", created)
	}
	e.call("POST", "/api/profiles", map[string]any{"name": "fresh", "blank": true}, 409)
	e.call("DELETE", "/api/profiles/fresh", nil, 200)
	e.call("DELETE", "/api/profiles/gamma", nil, 200)
	e.get("/api/profiles/alpha")
	e.call("GET", "/api/profiles/gamma", nil, 404)
	e.call("DELETE", "/api/profiles/alpha", nil, 200) // active, but nothing is running
	if e.engine()["profile"] != nil {
		t.Error("the active profile is gone")
	}
}

func TestDeleteProfileTargets(t *testing.T) {
	e := newEnv(t, time.Second)
	modelsRoot := t.TempDir()
	e.app.modelsDir = modelsRoot

	dirA := filepath.Join(modelsRoot, "model-a")
	dirB := filepath.Join(modelsRoot, "model-b")
	outsideDir := t.TempDir()
	must(t, os.MkdirAll(dirA, 0o755))
	must(t, os.MkdirAll(dirB, 0o755))
	must(t, os.WriteFile(filepath.Join(dirA, "weights.faf"), []byte("a"), 0o644))
	must(t, os.WriteFile(filepath.Join(dirB, "weights.faf"), []byte("b"), 0o644))
	must(t, os.WriteFile(filepath.Join(outsideDir, "weights.faf"), []byte("x"), 0o644))

	must(t, os.WriteFile(filepath.Join(e.app.dir, "pa.conf"), []byte("weights = "+filepath.Join(dirA, "weights.faf")+"\n"), 0o660))
	must(t, os.WriteFile(filepath.Join(e.app.dir, "pb.conf"), []byte("weights = "+filepath.Join(dirB, "weights.faf")+"\n"), 0o660))
	must(t, os.WriteFile(filepath.Join(e.app.dir, "pout.conf"), []byte("weights = "+filepath.Join(outsideDir, "weights.faf")+"\n"), 0o660))

	// Invalid target
	e.call("DELETE", "/api/profiles/pa?target=bogus", nil, 400)
	// Outside modelsDir refused
	e.call("DELETE", "/api/profiles/pout?target=weights", nil, 403)
	if _, err := os.Stat(filepath.Join(outsideDir, "weights.faf")); err != nil {
		t.Fatalf("outside file should remain: %v", err)
	}
	// Weights only keeps pa.conf
	e.call("DELETE", "/api/profiles/pa?target=weights", nil, 200)
	if _, err := os.Stat(dirA); !os.IsNotExist(err) {
		t.Fatalf("expected dirA deleted, got err=%v", err)
	}
	e.get("/api/profiles/pa")
	// Both deletes pb.conf and dirB
	e.call("DELETE", "/api/profiles/pb?target=both", nil, 200)
	if _, err := os.Stat(dirB); !os.IsNotExist(err) {
		t.Fatalf("expected dirB deleted, got err=%v", err)
	}
	e.call("GET", "/api/profiles/pb", nil, 404)

	// Unlinked & partial folders via /api/models/disk
	partDir := filepath.Join(modelsRoot, "partial-model")
	cacheDir := filepath.Join(modelsRoot, "prompt-cache")
	must(t, os.MkdirAll(partDir, 0o755))
	must(t, os.MkdirAll(cacheDir, 0o755))
	must(t, os.WriteFile(filepath.Join(partDir, ".weights.faf.abc.part"), []byte("12345"), 0o644))
	disk := e.get("/api/models/disk")
	items, _ := disk["models"].([]any)
	if len(items) != 1 {
		t.Fatalf("expected 1 disk model folder, got %v", items)
	}
	e.call("DELETE", "/api/models/disk/prompt-cache", nil, 403)
	e.call("DELETE", "/api/models/disk/..%2Fetc", nil, 400)

	// Managed loras directory and its children cannot be deleted via /api/models/disk or deleteModelFolderLocked.
	lorasDir := filepath.Join(modelsRoot, "loras")
	loraChild := filepath.Join(lorasDir, "my-lora")
	must(t, os.MkdirAll(loraChild, 0o755))
	e.call("DELETE", "/api/models/disk/loras", nil, 403)
	e.app.actionMu.Lock()
	e.app.profileMu.Lock()
	err := e.app.deleteModelFolderLocked(loraChild)
	e.app.profileMu.Unlock()
	e.app.actionMu.Unlock()
	if err == nil || !strings.Contains(err.Error(), "managed LoRAs directory") {
		t.Fatalf("expected 403 refusing child under managed loras, got %v", err)
	}
	if _, err := os.Stat(loraChild); err != nil {
		t.Fatalf("lora child dir should remain: %v", err)
	}

	// Model folder containing a LoRA referenced by a profile cannot be deleted.
	withLoraDir := filepath.Join(modelsRoot, "with-lora")
	must(t, os.MkdirAll(filepath.Join(withLoraDir, "sub-lora"), 0o755))
	must(t, os.WriteFile(filepath.Join(e.app.dir, "plora.conf"), []byte("lora = "+filepath.Join(withLoraDir, "sub-lora")+"\n"), 0o660))
	e.call("DELETE", "/api/models/disk/with-lora", nil, 409)
	if _, err := os.Stat(withLoraDir); err != nil {
		t.Fatalf("with-lora dir should remain while referenced by profile: %v", err)
	}
	_ = os.Remove(filepath.Join(e.app.dir, "plora.conf"))

	// Active LoRA download blocks deleting its parent folder.
	e.app.loras.mu.Lock()
	e.app.loras.job = loraDownloadJob{State: "downloading", Path: filepath.Join(withLoraDir, "sub-lora")}
	e.app.loras.mu.Unlock()
	e.call("DELETE", "/api/models/disk/with-lora", nil, 409)
	e.app.loras.mu.Lock()
	e.app.loras.job = loraDownloadJob{}
	e.app.loras.mu.Unlock()

	// Direct vision path without weights present or tokenizer skips companion JSON checks.
	var s profileSummary
	s.modelFiles(map[string]string{
		"weights": filepath.Join(modelsRoot, "missing.faf"),
		"vision":  filepath.Join(modelsRoot, "vision.faf"),
	}, map[string]string{})
	if slices.Contains(s.Missing, "config.json") || slices.Contains(s.Missing, "preprocessor_config.json") {
		t.Fatalf("expected companion JSON checks skipped when weights missing / tokenizer empty, got %v", s.Missing)
	}

	// vision = on with weights present and empty tokenizer also skips companion JSON checks.
	presentWeights := filepath.Join(modelsRoot, "present.faf")
	must(t, os.WriteFile(presentWeights, []byte("w"), 0o644))
	var sOn profileSummary
	sOn.modelFiles(map[string]string{
		"weights": presentWeights,
		"vision":  "on",
	}, map[string]string{})
	if slices.Contains(sOn.Missing, "config.json") || slices.Contains(sOn.Missing, "preprocessor_config.json") {
		t.Fatalf("expected companion JSON checks skipped when vision=on and tokenizer empty, got %v", sOn.Missing)
	}

	e.call("DELETE", "/api/models/disk/partial-model", nil, 200)
	if _, err := os.Stat(partDir); !os.IsNotExist(err) {
		t.Fatalf("expected partial-model deleted, got err=%v", err)
	}
}

func TestWithoutTheChecker(t *testing.T) {
	e := newEnv(t, time.Second)
	before := e.file("alpha.conf")
	version := e.version("alpha")
	e.app.checker = e.dir + "/absent"
	e.call("GET", "/api/schema", nil, 503)
	e.call("PUT", "/api/profiles/alpha", map[string]any{"version": version, "set": map[string]any{"chunk": "1"}}, 503)
	e.act("start", "alpha", 503)
	state := e.get("/api/state")
	if state["engine"].(map[string]any)["checker_ok"] != false {
		t.Error("checker_ok")
	}
	expect(t, state["profiles"].([]any)[0].(map[string]any), map[string]any{"port": e.port["alpha"]})
	if e.file("alpha.conf") != before || len(e.fake.calls()) != 0 {
		t.Error("something was changed")
	}
}

func TestClientAddressUsesTheHealthyProcess(t *testing.T) {
	e := newEnv(t, 0)
	e.running("alpha")
	url := "http://127.0.0.1:" + strconv.Itoa(e.port["alpha"]) + "/v1"
	expect(t, e.engine(), map[string]any{"local_api_url": url})
	e.set("alpha", map[string]any{"port": strconv.Itoa(e.port["beta"])}, 200)
	expect(t, e.engine(), map[string]any{"stale": true, "local_api_url": url})
	e.app.engineHost = "127.0.0.1"
	if _, ok := e.engine()["local_api_url"]; ok {
		t.Fatal("a polling override is not a client URL")
	}
}

func TestStartRestartSwitchStop(t *testing.T) {
	e := newEnv(t, 400*time.Millisecond)
	e.act("start", "alpha", 202)
	e.waitStatus("starting")
	if e.get("/api/state")["health"] != nil {
		t.Error("no health while loading")
	}
	engine := e.waitStatus("running")
	if since := engine["since"].(float64); time.Since(time.Unix(int64(since), 0)) > 10*time.Second {
		t.Error("since", since)
	}
	expect(t, engine, map[string]any{"profile": "alpha", "stale": false, "exit_code": nil, "detail": nil})
	expect(t, e.get("/api/state")["health"].(map[string]any), map[string]any{"model": "alpha-model"})
	e.app.actions.Wait()
	e.act("start", "alpha", 202) // already running it
	e.act("start", "", 202)
	if calls := e.fake.calls(); !slices.Equal(calls, []string{"start"}) {
		t.Fatal(calls)
	}

	e.set("alpha", map[string]any{"chunk": "512"}, 200)
	expect(t, e.engine(), map[string]any{"stale": true})
	e.call("DELETE", "/api/profiles/alpha", nil, 409)
	e.act("restart", "", 202)
	e.app.actions.Wait()
	expect(t, e.waitStatus("running"), map[string]any{"stale": false, "profile": "alpha"})
	if calls := e.fake.calls(); !slices.Equal(calls, []string{"start", "stop?t=90", "start"}) {
		t.Fatal(calls)
	}
	if !strings.Contains(e.file(".active.conf"), "chunk = 512") {
		t.Error("the engine's copy was not refreshed")
	}

	e.running("beta")
	expect(t, e.engine(), map[string]any{"profile": "beta"})
	expect(t, e.get("/api/state")["health"].(map[string]any), map[string]any{"model": "beta-model"})
	if e.file(".active") != "beta" || e.file(".active.conf") != e.file("beta.conf") {
		t.Error("active profile")
	}

	_, data := e.do("GET", "/api/metrics", nil, nil)
	for _, want := range []string{`{"name":"faf_agg_requests_total","labels":{"outcome":"ok"},"value":3}`,
		`"faf_agg_requests_total":"Chat completion requests by outcome."`, `"faf_ttft_seconds":"histogram"`,
		`"faf_agg_requests_total":"counter"`, `"faf_wall_decode_tokens_per_second_60s":"gauge"`} {
		if !strings.Contains(string(data), want) {
			t.Errorf("metrics lack %s: %s", want, data)
		}
	}

	lines := e.get("/api/logs")["lines"].([]any)
	serving := fmt.Sprintf("INF startup: serving on port %d", e.port["beta"])
	if !slices.Contains(lines, any(serving)) || strings.Contains(fmt.Sprint(lines), "\x1b") {
		t.Error("logs", lines)
	}
	if tail := e.get("/api/logs?tail=2")["lines"].([]any); !slices.Equal(tail, lines[len(lines)-2:]) {
		t.Error("tail", tail)
	}
	e.call("GET", "/api/logs?tail=x", nil, 400)

	e.act("stop", "", 202)
	e.app.actions.Wait()
	expect(t, e.waitStatus("stopped"), map[string]any{"exit_code": 0, "profile": "beta", "since": nil})
	if _, data := e.do("GET", "/api/metrics", nil, nil); string(data) != `{"metrics":null,"help":{},"type":{}}` {
		t.Errorf("stopped metrics %s", data)
	}
	e.act("stop", "", 202) // nothing to do
	if calls := e.fake.calls(); len(calls) != 6 {
		t.Error(calls)
	}
}

func TestMetricHistory(t *testing.T) {
	e := newEnv(t, 100*time.Millisecond)
	now := time.Now()
	e.app.sample(now.Add(-20 * time.Minute)) // stopped: nothing recorded
	e.running("alpha")
	e.app.sample(now.Add(-20 * time.Minute))
	e.app.sample(now.Add(-10 * time.Second))
	e.act("stop", "", 202)
	e.app.actions.Wait()
	e.app.sample(now.Add(-5 * time.Second)) // down: a gap, not a sample

	query := url.Values{"series": {"faf_wall_decode_tokens_per_second_60s", `faf_agg_requests_total{outcome="ok"}`,
		`faf_ttft_seconds_bucket{le="+Inf"}`, "faf_not_a_number", "unknown"}}
	_, data := e.do("GET", "/api/metrics/history?"+query.Encode(), nil, nil)
	want := fmt.Sprintf(`{"interval":5,"t":[%d],"series":{`, now.Add(-10*time.Second).Unix())
	if !strings.HasPrefix(string(data), want) {
		t.Fatalf("default range is 15 minutes: %s", data)
	}
	for _, part := range []string{`"faf_wall_decode_tokens_per_second_60s":[81.5]`,
		`"faf_agg_requests_total{outcome=\"ok\"}":[3]`, `"faf_ttft_seconds_bucket{le=\"+Inf\"}":[3]`,
		`"faf_not_a_number":[null]`, `"unknown":[null]`} {
		if !strings.Contains(string(data), part) {
			t.Errorf("history lacks %s: %s", part, data)
		}
	}
	if reply := e.get("/api/metrics/history?range=3600&series=unknown"); len(reply["t"].([]any)) != 2 {
		t.Error("an hour holds both samples", reply)
	}
	e.get("/api/metrics/history?range=21600")
	for _, bad := range []string{"range=60", "range=x", "range=-900"} {
		e.call("GET", "/api/metrics/history?"+bad, nil, 400)
	}
	var many []string
	for i := range maxQueried {
		many = append(many, fmt.Sprintf("series=s%d", i))
	}
	e.get("/api/metrics/history?" + strings.Join(many, "&"))
	e.call("GET", "/api/metrics/history?"+strings.Join(append(many, "series=one-more"), "&"), nil, 400)
}

func TestNewProfilesKeepLoopback(t *testing.T) {
	e := newEnv(t, time.Second)
	blank, err := e.app.create("local", "")
	must(t, err)
	fromTemplate, err := e.app.createFromTemplate("stock", "thinkingcap-qwen4-35b-a3b")
	must(t, err)
	for _, p := range []*profile{blank, fromTemplate} {
		if p.Values["host"] != "127.0.0.1" {
			t.Fatalf("%s: exposed host %s", p.Name, p.Values["host"])
		}
	}
}

func TestChecksumFailureDoesNotStopRunningProfile(t *testing.T) {
	e := newEnv(t, 100*time.Millisecond)
	e.running("alpha")
	e.app.modelsDir = filepath.Dir(e.models)
	e.app.downloads.models = []modelBundle{{Dir: filepath.Base(e.models), badFile: "weights.faf", Blocked: "SHA-256 mismatch"}}
	for _, action := range []string{"start", "restart"} {
		if msg := e.act(action, "beta", 422)["error"].(string); !strings.Contains(msg, "SHA-256") {
			t.Fatal(msg)
		}
	}
	expect(t, e.engine(), map[string]any{"status": "running", "profile": "alpha"})
	if calls := e.fake.calls(); !slices.Equal(calls, []string{"start"}) {
		t.Fatal(calls)
	}
}

func TestValidationComesBeforeStopping(t *testing.T) {
	e := newEnv(t, 100*time.Millisecond)
	e.running("alpha")
	e.write("beta", "port = 0\n")
	listing := e.listing()
	message := e.act("start", "beta", 422)["error"].(string)
	if !strings.Contains(message, "beta.conf:1: port = 0 is out of range") {
		t.Error(message)
	}
	e.act("restart", "beta", 422)
	e.act("start", "nope", 404)
	e.act("reload", "", 400)
	expect(t, e.engine(), map[string]any{"status": "running", "profile": "alpha"})
	if calls := e.fake.calls(); !slices.Equal(calls, []string{"start"}) {
		t.Error(calls)
	}
	if !slices.Equal(e.listing(), listing) {
		t.Error("left files behind", e.listing())
	}
}

func TestEngineExitsWhileLoading(t *testing.T) {
	e := newEnv(t, 100*time.Millisecond)
	e.steer("beta", "fail")
	e.act("start", "beta", 202)
	expect(t, e.waitStatus("failed"), map[string]any{"exit_code": 1, "profile": "beta",
		"detail": "the engine exited with code 1"})
	if !slices.Contains(e.get("/api/logs")["lines"].([]any), any("ERR fatal: FafFile: can't open the weights")) {
		t.Error("the reason is not in the logs")
	}
	e.app.actions.Wait()
	e.running("alpha")
}

func TestStartCallFails(t *testing.T) {
	e := newEnv(t, time.Second)
	e.steer("alpha", "start-error")
	e.act("start", "alpha", 202)
	e.app.actions.Wait()
	engine := e.waitStatus("failed")
	if !strings.Contains(engine["detail"].(string), "/dev/kfd") || engine["exit_code"] != nil {
		t.Error(engine)
	}
	e.act("stop", "", 202) // acknowledges it
	expect(t, e.engine(), map[string]any{"status": "stopped", "detail": nil})
}

func TestHealthErrorIsFailedAndStartRestarts(t *testing.T) {
	e := newEnv(t, 100*time.Millisecond)
	e.steer("alpha", "unhealthy")
	e.act("start", "alpha", 202)
	if engine := e.waitStatus("failed"); !strings.Contains(engine["detail"].(string), "illegal memory access") {
		t.Error(engine)
	}
	e.app.actions.Wait()
	e.act("start", "alpha", 202)
	e.app.actions.Wait()
	if calls := e.fake.calls(); !slices.Equal(calls, []string{"start", "stop?t=90", "start"}) {
		t.Error(calls)
	}
}

func TestUnrequestedExitIsFailed(t *testing.T) {
	e := newEnv(t, 100*time.Millisecond)
	e.running("alpha")
	e.fake.exit(139)
	expect(t, e.waitStatus("failed"), map[string]any{"exit_code": 139})
}

func TestStoppingWhileLoadingIsNotAFailure(t *testing.T) {
	e := newEnv(t, time.Minute)
	e.act("start", "alpha", 202)
	e.app.actions.Wait()
	expect(t, e.engine(), map[string]any{"status": "starting"})
	e.act("stop", "", 202)
	e.app.actions.Wait()
	expect(t, e.engine(), map[string]any{"status": "stopped", "exit_code": 143})
}

func TestSwitchInFlight(t *testing.T) {
	e := newEnv(t, 100*time.Millisecond)
	e.steer("alpha", "slow-stop")
	e.running("alpha")
	e.act("start", "beta", 202)
	expect(t, e.engine(), map[string]any{"status": "stopping", "profile": "alpha"})
	e.act("stop", "", 409)
	e.act("start", "alpha", 409)
	e.call("DELETE", "/api/profiles/alpha", nil, 409) // being stopped
	e.call("DELETE", "/api/profiles/beta", nil, 409)  // about to start
	e.app.actions.Wait()
	expect(t, e.waitStatus("running"), map[string]any{"profile": "beta"})
}

func TestMissingContainerAndNoPodman(t *testing.T) {
	e := newEnv(t, time.Second)
	e.fake.setGone()
	engine := e.engine()
	if engine["status"] != "missing" || !strings.Contains(engine["detail"].(string), "up.sh") {
		t.Error(engine)
	}
	e.act("start", "alpha", 503)
	e.call("GET", "/api/logs", nil, 503)
	e.fake.close()
	engine = e.engine()
	if engine["status"] != "unavailable" || !strings.Contains(engine["detail"].(string), "cannot reach Podman") {
		t.Error(engine)
	}
	e.act("stop", "", 503)
	e.call("GET", "/api/logs", nil, 503)
	if reply := e.get("/api/metrics"); reply["metrics"] != nil {
		t.Error(reply)
	}
}

func TestHostHeader(t *testing.T) {
	e := newEnv(t, time.Second)
	evil := map[string]string{"Host": "evil.example", "Content-Type": "application/json"}
	for method, path := range map[string]string{"GET": "/api/state", "POST": "/api/engine", "DELETE": "/api/profiles/beta"} {
		if status, data := e.do(method, path, nil, evil); status != 403 {
			t.Errorf("%s %s: %d %s", method, path, status, data)
		}
	}
	if status, _ := e.do("GET", "/", nil, evil); status != 403 {
		t.Error("static", status)
	}
	if status, _ := e.do("GET", "/api/state", nil, map[string]string{"Host": "box.local:5380"}); status != 200 {
		t.Error(".local", status)
	}
}

func TestCrossSiteRequests(t *testing.T) {
	e := newEnv(t, time.Second)
	body := map[string]any{"action": "start", "profile": "alpha"}
	json := "application/json"
	for _, c := range []struct {
		headers map[string]string
		status  int
	}{
		{map[string]string{}, 415},
		{map[string]string{"Content-Type": "text/plain"}, 415},
		{map[string]string{"Content-Type": "application/x-www-form-urlencoded"}, 415},
		{map[string]string{"Content-Type": json, "Origin": "http://evil.example"}, 403},
		{map[string]string{"Content-Type": json, "Origin": "null"}, 403},
		{map[string]string{"Content-Type": json, "Origin": "http://127.0.0.1:1"}, 403},
	} {
		if status, data := e.do("POST", "/api/engine", body, c.headers); status != c.status {
			t.Errorf("%v: %d %s", c.headers, status, data)
		}
	}
	if status, _ := e.do("DELETE", "/api/profiles/beta", nil, map[string]string{}); status != 415 {
		t.Error("DELETE", status)
	}
	if status, _ := e.do("PUT", "/api/profiles/beta", "{}", map[string]string{"Content-Type": "text/plain"}); status != 415 {
		t.Error("PUT", status)
	}
	if e.get("/api/profiles/beta") == nil || len(e.fake.calls()) != 0 {
		t.Error("a refused request had an effect")
	}
	ok := map[string]string{"Content-Type": json + "; charset=utf-8", "Origin": e.url}
	if status, data := e.do("DELETE", "/api/profiles/beta", nil, ok); status != 200 {
		t.Error(status, string(data))
	}
}

func TestBodies(t *testing.T) {
	e := newEnv(t, time.Second)
	for _, body := range []string{"", "{", "[]", `"x"`, "null", strings.Repeat("[", 100000), `{"action":5}`} {
		e.call("POST", "/api/engine", body, 400)
	}
	huge := `{"action":"` + strings.Repeat("x", bodyLimit) + `"}`
	e.call("POST", "/api/engine", huge, 413)
	// without a Content-Length, too
	request, err := http.NewRequest("POST", e.url+"/api/engine", io.MultiReader(strings.NewReader(huge)))
	must(t, err)
	request.Header.Set("Content-Type", "application/json")
	response, err := http.DefaultClient.Do(request)
	must(t, err)
	response.Body.Close()
	if response.StatusCode != 413 {
		t.Error("chunked", response.StatusCode)
	}
}

func TestPaths(t *testing.T) {
	e := newEnv(t, time.Second)
	for path, want := range map[string]string{"/": "<title>ui</title>", "/index.html": "<title>ui</title>",
		"/assets/app.js": "1"} {
		if status, data := e.do("GET", path, nil, nil); status != 200 || string(data) != want {
			t.Errorf("%s: %d %s", path, status, data)
		}
	}
	for _, path := range []string{"/../secret.txt", "/%2e%2e/secret.txt", "/..%2fsecret.txt", "/assets/../../secret.txt",
		"/" + e.dir + "/secret.txt", "/%2F" + e.dir + "/secret.txt", "/link.txt", "/relative.txt", "/%00", "/assets",
		"/api", "/api/nope"} {
		if status, data := e.do("GET", path, nil, nil); status != 404 || strings.Contains(string(data), "secret\"") ||
			string(data) == "secret" {
			t.Errorf("%s: %d %s", path, status, data)
		}
	}
	for _, name := range []string{"..%2F..%2Fetc%2Fpasswd", ".active", ".active.conf", "..", "a%00b", "a%0A",
		strings.Repeat("x", 65), ""} {
		for _, method := range []string{"GET", "DELETE"} {
			e.call(method, "/api/profiles/"+name, nil, 400)
		}
	}
	for _, name := range []string{"../x", "x/y", ".x", "a\n", ""} {
		e.call("POST", "/api/profiles", map[string]any{"name": name, "from": "alpha"}, 400)
		e.call("POST", "/api/profiles", map[string]any{"name": "ok", "from": name}, 400)
	}
	e.act("start", "../alpha", 400)
	e.call("POST", "/api/engine", `{"action":"start","profile":""}`, 400)
	if stray, _ := filepath.Glob(e.dir + "/*.conf"); len(stray) != 0 {
		t.Error(stray)
	}
}

func TestSeedsAnEmptyDirectory(t *testing.T) {
	if checker == "" {
		t.Skip("no C++ compiler and no FAF_CFGCHECK")
	}
	dir := t.TempDir()
	a, err := newApp(dir, checker, "", "", "../deploy", "", newPodman(dir+"/no.sock", "x"))
	must(t, err)
	if !slices.Equal(a.names(), []string{"mistral5-nano", "thinkingcap-qwen3.8-flash-next", "thinkingcap-qwen4-35b-a3b"}) || a.active() != "mistral5-nano" {
		t.Fatal(a.names(), a.active())
	}
	want, err := os.ReadFile("../deploy/faf-server.mistral5-nano.conf")
	must(t, err)
	got, err := os.ReadFile(a.activeConf())
	must(t, err)
	if string(got) != string(want) {
		t.Error(".active.conf")
	}
	for _, name := range a.names() { // the seeded deploy configs pass the checker through an edit
		p, err := a.profile(name)
		must(t, err)
		p, err = a.save(name, update{Version: &p.Version, Set: map[string]*string{"slot-capacity": str("131072")}})
		must(t, err)
		if !strings.Contains(p.Text, "capacity = 131072") {
			t.Error(name)
		}
	}
	// an existing directory is not reseeded
	must(t, os.Remove(dir+"/thinkingcap-qwen4-35b-a3b.conf"))
	a, err = newApp(dir, checker, "", "", "../deploy", "", newPodman(dir+"/no.sock", "x"))
	must(t, err)
	if len(a.names()) != 2 {
		t.Error(a.names())
	}
}

func TestPathsDiscoversModelsAndLoras(t *testing.T) {
	e := newEnv(t, time.Second)
	e.app.modelsDir = e.models
	for _, rel := range []string{
		"m1/weights.faf",
		"m1/vision.faf",
		"m1/ngram.table",
		"m1/tokenizer.json",
		"lora1/peft/adapter_config.json",
		"lora1/peft/adapter_model.safetensors",
		"lora_incomplete/adapter_config.json",
		"prompt-cache/blob.bin",
	} {
		p := filepath.Join(e.models, rel)
		must(t, os.MkdirAll(filepath.Dir(p), 0o755))
		must(t, os.WriteFile(p, []byte("x"), 0o644))
	}
	got := e.get("/api/paths")
	toStrs := func(key string) []string {
		raw := got[key].([]any)
		out := make([]string, len(raw))
		for i, v := range raw {
			out[i] = v.(string)
		}
		return out
	}
	if !slices.Contains(toStrs("weights"), filepath.Join(e.models, "m1/weights.faf")) {
		t.Errorf("missing weights: %v", toStrs("weights"))
	}
	if slices.Contains(toStrs("weights"), filepath.Join(e.models, "m1/vision.faf")) {
		t.Errorf("vision.faf must not be listed in weights: %v", toStrs("weights"))
	}
	if !slices.Equal(toStrs("lora"), []string{"off", filepath.Join(e.models, "lora1/peft")}) {
		t.Errorf("lora: %v", toStrs("lora"))
	}
	if !slices.Contains(toStrs("prompt-cache-dir"), filepath.Join(e.models, "prompt-cache")) {
		t.Errorf("prompt-cache-dir: %v", toStrs("prompt-cache-dir"))
	}
}

func TestWebuiConfigAndMultiRootPaths(t *testing.T) {
	e := newEnv(t, time.Second)
	e.app.modelsDir = e.models

	// Initial GET /api/webui/config should return setup_done=false and default scan dir.
	cfg := e.get("/api/webui/config")
	if cfg["setup_done"] != false {
		t.Fatalf("expected setup_done=false initially, got %v", cfg["setup_done"])
	}
	dirs := cfg["scan_dirs"].([]any)
	if len(dirs) != 1 || dirs[0].(string) != e.models {
		t.Fatalf("unexpected default scan_dirs: %v", dirs)
	}

	// Create a second models root with its own weights, tokenizer, and LoRA.
	extra := t.TempDir()
	for _, rel := range []string{
		"m1/weights.faf",
		"m1/tokenizer.json",
	} {
		p := filepath.Join(e.models, rel)
		must(t, os.MkdirAll(filepath.Dir(p), 0o755))
		must(t, os.WriteFile(p, []byte("x"), 0o644))
	}
	for _, rel := range []string{
		"m2/model.faf",
		"m2/tokenizer.json",
		"lora2/adapter_config.json",
		"lora2/adapter_model.safetensors",
	} {
		p := filepath.Join(extra, rel)
		must(t, os.MkdirAll(filepath.Dir(p), 0o755))
		must(t, os.WriteFile(p, []byte("x"), 0o644))
	}

	// Invalid scan_dirs must return HTTP 400.
	e.call("PUT", "/api/webui/config", map[string]any{"scan_dirs": []string{}}, http.StatusBadRequest)
	e.call("PUT", "/api/webui/config", map[string]any{"scan_dirs": []string{"relative/path"}}, http.StatusBadRequest)
	e.call("PUT", "/api/webui/config", map[string]any{"listen_host": "bad host"}, http.StatusBadRequest)
	e.call("PUT", "/api/webui/config", map[string]any{"listen_port": 70000}, http.StatusBadRequest)

	// A valid address also has to go through a live connection test.
	e.call("PUT", "/api/webui/config", map[string]any{
		"listen_host": "127.0.0.1",
		"listen_port": 5399,
	}, http.StatusBadRequest)

	// Save both roots + setup_done=true.
	updated := e.call("PUT", "/api/webui/config", map[string]any{
		"setup_done": true,
		"scan_dirs":  []string{e.models, extra, e.models + "/"}, // duplicate should be deduped
	}, http.StatusOK)
	if updated["setup_done"] != true {
		t.Fatalf("expected setup_done=true, got %v", updated["setup_done"])
	}
	if len(updated["scan_dirs"].([]any)) != 2 {
		t.Fatalf("expected 2 deduplicated scan_dirs, got %v", updated["scan_dirs"])
	}
	statuses := updated["scan_dir_status"].([]any)
	if len(statuses) != 2 {
		t.Fatalf("expected 2 scan_dir_status entries, got %v", statuses)
	}
	for _, item := range statuses {
		s := item.(map[string]any)
		if s["exists"] != true || s["readable"] != true || s["models"].(float64) < 1 {
			t.Fatalf("unexpected scan_dir_status: %v", s)
		}
	}

	// .webui.json must not leak into /api/state profiles.
	state := e.get("/api/state")
	for _, p := range state["profiles"].([]any) {
		if strings.HasPrefix(p.(map[string]any)["name"].(string), ".webui") {
			t.Fatalf(".webui.json leaked into profiles: %v", p)
		}
	}

	// /api/paths must discover files from BOTH roots.
	got := e.get("/api/paths")
	toStrs := func(key string) []string {
		raw := got[key].([]any)
		out := make([]string, len(raw))
		for i, v := range raw {
			out[i] = v.(string)
		}
		return out
	}
	weights := toStrs("weights")
	if !slices.Contains(weights, filepath.Join(e.models, "m1/weights.faf")) ||
		!slices.Contains(weights, filepath.Join(extra, "m2/model.faf")) {
		t.Fatalf("expected weights from both roots, got %v", weights)
	}
	loras := toStrs("lora")
	if !slices.Contains(loras, filepath.Join(extra, "lora2")) {
		t.Fatalf("expected lora from second root, got %v", loras)
	}
}

func TestStaticBrandAssets(t *testing.T) {
	e := newEnv(t, 0)
	cases := []struct {
		name string
		body string
		want string
	}{
		{"favicon.svg", "<svg xmlns='http://www.w3.org/2000/svg'></svg>", "image/svg+xml"},
		{"manifest.webmanifest", `{"name":"faf"}`, "application/manifest+json"},
		{"icon-192.png", "pngdata", "image/png"},
	}
	for _, tc := range cases {
		must(t, os.WriteFile(filepath.Join(e.static, tc.name), []byte(tc.body), 0o644))
		resp, err := http.Get(e.url + "/" + tc.name)
		must(t, err)
		data, err := io.ReadAll(resp.Body)
		resp.Body.Close()
		must(t, err)
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("%s: status %d, want 200", tc.name, resp.StatusCode)
		}
		if got := resp.Header.Get("Content-Type"); !strings.HasPrefix(got, tc.want) {
			t.Fatalf("%s: Content-Type %q, want prefix %q", tc.name, got, tc.want)
		}
		if string(data) != tc.body {
			t.Fatalf("%s: body mismatch", tc.name)
		}
	}
}
