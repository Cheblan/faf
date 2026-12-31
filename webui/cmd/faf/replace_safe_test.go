package main

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"faf/webui/internal/profiles"
)

func TestCheckModelDirReplaceSafe(t *testing.T) {
	primary := t.TempDir()
	secondary := t.TempDir()
	profDir := t.TempDir()
	roots := []string{primary, secondary}

	modelDir := filepath.Join(primary, "demo-faf")
	if err := os.MkdirAll(modelDir, 0o755); err != nil {
		t.Fatal(err)
	}
	conf := "weights = " + filepath.Join(modelDir, "weights.faf") + "\n"
	if err := os.WriteFile(filepath.Join(profDir, "demo.conf"), []byte(conf), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := profiles.Activate(profDir, "demo.conf"); err != nil {
		t.Fatal(err)
	}

	// Stopped active profile MUST be allowed to replace/update.
	if err := checkModelDirReplaceSafe(context.Background(), profDir, roots, "", modelDir); err != nil {
		t.Fatalf("expected stopped active profile update allowed, got %v", err)
	}
	// Non-existent target directory inside allowed root MUST be allowed.
	newDir := filepath.Join(primary, "brand-new-faf")
	if err := checkModelDirReplaceSafe(context.Background(), profDir, roots, "", newDir); err != nil {
		t.Fatalf("expected non-existent target dir allowed, got %v", err)
	}
	// Secondary scan root MUST be allowed.
	secDir := filepath.Join(secondary, "sec-faf")
	if err := os.MkdirAll(secDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := checkModelDirReplaceSafe(context.Background(), profDir, roots, "", secDir); err != nil {
		t.Fatalf("expected secondary scan root update allowed, got %v", err)
	}
	// Outside allowed roots MUST be rejected.
	outside := filepath.Join(t.TempDir(), "escape-faf")
	if err := checkModelDirReplaceSafe(context.Background(), profDir, roots, "", outside); err == nil {
		t.Fatal("expected target outside allowed roots to be rejected")
	}
	// Reserved dir MUST be rejected.
	if err := checkModelDirReplaceSafe(context.Background(), profDir, roots, "", filepath.Join(primary, "loras")); err == nil {
		t.Fatal("expected reserved loras dir to be rejected")
	}
}
