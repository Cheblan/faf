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
