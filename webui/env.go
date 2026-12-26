package main

import (
	"errors"
	"os"
	"os/user"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
)

type runtimeEnvInfo struct {
	DeployMode     string `json:"deploy_mode"`
	EngineUser     string `json:"engine_user,omitempty"`
	WebuiUser      string `json:"webui_user,omitempty"`
	HasAllowHelper bool   `json:"has_allow_helper,omitempty"`
}

type pathCheckRequest struct {
	Key  string `json:"key"`
	Path string `json:"path"`
	Mode string `json:"mode"` // "read" or "write"
}

type pathCheckResult struct {
	Key    string `json:"key"`
	Path   string `json:"path"`
	Mode   string `json:"mode"`
	Status string `json:"status"` // "ok", "not_found", "permission_denied", "protect_home", "checksum_mismatch"
	Detail string `json:"detail,omitempty"`
}

func currentProcessUser() string {
	if u, err := user.Current(); err == nil && u.Username != "" {
		return u.Username
	}
	return strconv.Itoa(os.Geteuid())
}

// detectDeployMode classifies the runtime environment without relying solely on --runtime
// (since compose.yaml also uses --runtime supervisor).
func detectDeployMode(runtimeKind string, exists func(string) bool, getenv func(string) string) string {
	if runtimeKind == "podman" || runtimeKind == "docker" {
		return "container"
	}
	if exists("/run/.containerenv") || exists("/.dockerenv") || strings.TrimSpace(getenv("container")) != "" {
		return "container"
	}
	if strings.TrimSpace(getenv("INVOCATION_ID")) != "" || strings.TrimSpace(getenv("JOURNAL_STREAM")) != "" {
		return "systemd"
	}
	return "bare"
}

func fileExists(p string) bool {
	_, err := os.Stat(p)
	return err == nil
}

func isHomePath(p string) bool {
	clean := filepath.Clean(p)
	return strings.HasPrefix(clean, "/home/") || clean == "/home" ||
		strings.HasPrefix(clean, "/root/") || clean == "/root"
}

func isPermOrROFS(err error) bool {
	return errors.Is(err, os.ErrPermission) || errors.Is(err, syscall.EACCES) ||
		errors.Is(err, syscall.EPERM) || errors.Is(err, syscall.EROFS)
}

func permStatus(path, deployMode string) string {
	if deployMode == "systemd" && isHomePath(path) {
		return "protect_home"
	}
	return "permission_denied"
}

// checkPathAccess inspects read or write accessibility for a single path and distinguishes
// ENOENT from EACCES/EROFS and systemd ProtectHome blocks.
func checkPathAccess(req pathCheckRequest, deployMode string) pathCheckResult {
	res := pathCheckResult{Key: req.Key, Path: req.Path, Mode: req.Mode, Status: "ok"}
	p := strings.TrimSpace(req.Path)
	if p == "" {
		res.Status = "not_found"
		return res
	}
	if req.Mode == "write" {
		// Walk up to the nearest existing ancestor directory and test W_OK | X_OK.
		dir := filepath.Clean(p)
		for {
			info, err := os.Stat(dir)
			if err == nil {
				if !info.IsDir() {
					dir = filepath.Dir(dir)
					continue
				}
				if aerr := syscall.Access(dir, 0x2|0x1); aerr != nil { // W_OK | X_OK
					res.Status = permStatus(p, deployMode)
					res.Detail = aerr.Error()
				}
				return res
			}
			if isPermOrROFS(err) {
				res.Status = permStatus(p, deployMode)
				res.Detail = err.Error()
				return res
			}
			parent := filepath.Dir(dir)
			if parent == dir {
				res.Status = "not_found"
				res.Detail = err.Error()
				return res
			}
			dir = parent
		}
	}
	// Read mode.
	_, err := os.Stat(p)
	if err == nil {
		if aerr := syscall.Access(p, 0x4); aerr != nil { // R_OK
			res.Status = permStatus(p, deployMode)
			res.Detail = aerr.Error()
		}
		return res
	}
	if isPermOrROFS(err) {
		res.Status = permStatus(p, deployMode)
		res.Detail = err.Error()
		return res
	}
	// If stat returned ENOENT, still check whether a parent directory denies traversal.
	dir := filepath.Dir(filepath.Clean(p))
	for {
		_, derr := os.Stat(dir)
		if derr == nil {
			res.Status = "not_found"
			res.Detail = err.Error()
			return res
		}
		if isPermOrROFS(derr) {
			res.Status = permStatus(p, deployMode)
			res.Detail = derr.Error()
			return res
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			res.Status = "not_found"
			res.Detail = err.Error()
			return res
		}
		dir = parent
	}
}
