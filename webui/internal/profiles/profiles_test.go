package profiles

import (
	"os"
	"path/filepath"
	"testing"
)

func TestStateFallbackAndWrite(t *testing.T) {
	dir := t.TempDir()
	// Legacy .webui.json fallback.
	if err := os.WriteFile(filepath.Join(dir, LegacyStateFile), []byte(`{"autostart_on_boot":true,"setup_done":true}`), 0o644); err != nil {
		t.Fatal(err)
	}
	st, err := ReadState(dir)
	if err != nil {
		t.Fatal(err)
	}
	if !st.AutostartOnBoot || !st.SetupDone {
		t.Fatalf("unexpected fallback state: %+v", st)
	}
	// Writing creates state.json which takes precedence.
	st.AutostartOnBoot = false
	if err := WriteState(dir, st); err != nil {
		t.Fatal(err)
	}
	st2, err := ReadState(dir)
	if err != nil {
		t.Fatal(err)
	}
	if st2.AutostartOnBoot || !st2.SetupDone {
		t.Fatalf("unexpected state after write: %+v", st2)
	}
}

func TestActivateAndList(t *testing.T) {
	dir := t.TempDir()
	if err := AtomicWrite(filepath.Join(dir, "a.conf"), []byte("model-id = alpha\nport = 5301\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := AtomicWrite(filepath.Join(dir, "b.conf"), []byte("model-id = beta\nport = 5302\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := Activate(dir, "b.conf"); err != nil {
		t.Fatal(err)
	}
	if got := Active(dir); got != "b.conf" {
		t.Fatalf("got active %q, want b.conf", got)
	}
	list := List(dir)
	if len(list) != 2 || !list[1].Active || list[1].ModelID != "beta" || list[1].Port != 5302 {
		t.Fatalf("unexpected list: %+v", list)
	}
	if u := EngineURL(dir); u != "http://127.0.0.1:5302" {
		t.Fatalf("got url %q, want http://127.0.0.1:5302", u)
	}
}

func TestCreateForModelAndDelete(t *testing.T) {
	dir := t.TempDir()
	seed := t.TempDir()
	if err := os.WriteFile(filepath.Join(seed, "faf-server.conf"), []byte("host = 0.0.0.0\nport = 5300\nslots = 4\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	name, err := CreateForModel(dir, seed, "my-model", "my-model", "/models/my-model/weights.faf", "/models/my-model/ngram.table", "/models/my-model/tokenizer.json")
	if err != nil {
		t.Fatal(err)
	}
	if name != "my-model.conf" {
		t.Fatalf("got %q, want my-model.conf", name)
	}
	data, err := Read(dir, name)
	if err != nil {
		t.Fatal(err)
	}
	kv := ParseQuick(data)
	if kv["weights"] != "/models/my-model/weights.faf" || kv["model-id"] != "my-model" {
		t.Fatalf("unexpected kv: %+v", kv)
	}
	if err := Activate(dir, name); err != nil {
		t.Fatal(err)
	}
	if err := Delete(dir, name); err == nil {
		t.Fatal("expected deleting active profile to fail")
	}
	other, err := CreateFromTemplate(dir, seed, "other", "faf-server.conf")
	if err != nil {
		t.Fatal(err)
	}
	if err := Activate(dir, other); err != nil {
		t.Fatal(err)
	}
	if err := Delete(dir, name); err != nil {
		t.Fatal(err)
	}
}
