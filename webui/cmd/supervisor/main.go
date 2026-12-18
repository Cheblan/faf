// Command fastasfuck-supervisor supervises fastasfuck_server over a local UNIX socket
// with a fixed 5-endpoint control API (status, start, stop, restart, logs).
package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

var ansiRE = regexp.MustCompile(`\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-_])`)

type statusPayload struct {
	Status    string `json:"status"`
	Running   bool   `json:"running"`
	ExitCode  int    `json:"exit_code"`
	OOMKilled bool   `json:"oom_killed"`
	Error     string `json:"error,omitempty"`
	StartedAt string `json:"started_at,omitempty"`
}

type logRing struct {
	mu    sync.Mutex
	lines []string
	cap   int
}

func newLogRing(capacity int) *logRing {
	if capacity < 1 {
		capacity = 1
	}
	return &logRing{cap: capacity}
}

func (r *logRing) append(line string) {
	clean := ansiRE.ReplaceAllString(strings.TrimRight(line, "\r\n"), "")
	r.mu.Lock()
	r.lines = append(r.lines, clean)
	if len(r.lines) > r.cap {
		drop := len(r.lines) - r.cap
		r.lines = append([]string(nil), r.lines[drop:]...)
	}
	r.mu.Unlock()
}

func (r *logRing) tail(n int) []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	if n <= 0 || n >= len(r.lines) {
		out := make([]string, len(r.lines))
		copy(out, r.lines)
		return out
	}
	out := make([]string, n)
	copy(out, r.lines[len(r.lines)-n:])
	return out
}

type supervisor struct {
	server         string
	config         string
	fallbackConfig string
	extraArgs      []string
	stopTimeout    time.Duration
	logs           *logRing

	opMu sync.Mutex // serializes start/stop/restart transitions

	mu          sync.Mutex
	cmd         *exec.Cmd
	done        chan struct{}
	stopping    bool
	status      string
	exitCode    int
	oomKilled   bool
	errMsg      string
	startedAt   string
	stdoutPipe  io.ReadCloser
	stderrPipe  io.ReadCloser
}

func newSupervisor(server, config, fallback string, extraArgs []string, stopTimeout time.Duration, logLines int) *supervisor {
	return &supervisor{
		server:         server,
		config:         config,
		fallbackConfig: fallback,
		extraArgs:      append([]string(nil), extraArgs...),
		stopTimeout:    stopTimeout,
		logs:           newLogRing(logLines),
		status:         "stopped",
	}
}

func (s *supervisor) resolveConfig() (string, error) {
	for _, p := range []string{s.config, s.fallbackConfig} {
		if p == "" {
			continue
		}
		if info, err := os.Stat(p); err == nil && info.Mode().IsRegular() {
			return p, nil
		}
	}
	return "", fmt.Errorf("config not found (%s)", s.config)
}

func (s *supervisor) snapshot() statusPayload {
	s.mu.Lock()
	defer s.mu.Unlock()
	return statusPayload{
		Status:    s.status,
		Running:   s.status == "running" || s.status == "stopping",
		ExitCode:  s.exitCode,
		OOMKilled: s.oomKilled,
		Error:     s.errMsg,
		StartedAt: s.startedAt,
	}
}

func (s *supervisor) pump(rc io.ReadCloser, dst *os.File, wg *sync.WaitGroup) {
	defer wg.Done()
	sc := bufio.NewScanner(rc)
	sc.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	for sc.Scan() {
		line := sc.Text()
		s.logs.append(line)
		_, _ = fmt.Fprintln(dst, line)
	}
}

func (s *supervisor) start() (bool, error) {
	s.opMu.Lock()
	defer s.opMu.Unlock()

	s.mu.Lock()
	if s.cmd != nil {
		s.mu.Unlock()
		return false, nil // already running
	}
	s.mu.Unlock()

	cfg, err := s.resolveConfig()
	if err != nil {
		return false, err
	}

	args := make([]string, 0, 2+len(s.extraArgs))
	args = append(args, "--config", cfg)
	args = append(args, s.extraArgs...)
	cmd := exec.Command(s.server, args...)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}

	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return false, err
	}
	stderr, err := cmd.StderrPipe()
	if err != nil {
		return false, err
	}
	if err := cmd.Start(); err != nil {
		return false, err
	}

	done := make(chan struct{})
	var pumpWG sync.WaitGroup
	pumpWG.Add(2)
	go s.pump(stdout, os.Stdout, &pumpWG)
	go s.pump(stderr, os.Stderr, &pumpWG)

	s.mu.Lock()
	s.cmd = cmd
	s.done = done
	s.stopping = false
	s.status = "running"
	s.exitCode = 0
	s.oomKilled = false
	s.errMsg = ""
	s.startedAt = time.Now().UTC().Format(time.RFC3339Nano)
	s.stdoutPipe = stdout
	s.stderrPipe = stderr
	s.mu.Unlock()

	go func() {
		pumpWG.Wait()
		waitErr := cmd.Wait()

		s.mu.Lock()
		wasStopping := s.stopping
		code := 0
		oom := false
		errStr := ""
		if waitErr != nil {
			var exitErr *exec.ExitError
			if errors.As(waitErr, &exitErr) {
				if ws, ok := exitErr.Sys().(syscall.WaitStatus); ok && ws.Signaled() {
					sig := ws.Signal()
					code = 128 + int(sig)
					if sig == syscall.SIGKILL && !wasStopping {
						oom = true
						errStr = "killed by SIGKILL"
					} else if !wasStopping {
						errStr = "signal: " + sig.String()
					}
				} else {
					code = exitErr.ExitCode()
					if !wasStopping {
						errStr = fmt.Sprintf("exit status %d", code)
					}
				}
			} else if !wasStopping {
				code = 1
				errStr = waitErr.Error()
			}
		}
		if wasStopping {
			s.status = "stopped"
			s.exitCode = 0
			s.oomKilled = false
			s.errMsg = ""
		} else if code != 0 {
			s.status = "exited"
			s.exitCode = code
			s.oomKilled = oom
			s.errMsg = errStr
		} else {
			s.status = "stopped"
			s.exitCode = 0
			s.oomKilled = false
			s.errMsg = ""
		}
		s.cmd = nil
		s.stopping = false
		close(done)
		s.mu.Unlock()
	}()

	return true, nil
}

func (s *supervisor) stop() (bool, error) {
	s.opMu.Lock()
	defer s.opMu.Unlock()
	return s.stopLocked()
}

func (s *supervisor) stopLocked() (bool, error) {
	s.mu.Lock()
	cmd := s.cmd
	done := s.done
	if cmd == nil {
		s.mu.Unlock()
		return false, nil
	}
	s.stopping = true
	s.status = "stopping"
	pid := cmd.Process.Pid
	s.mu.Unlock()

	_ = syscall.Kill(-pid, syscall.SIGTERM)

	timer := time.NewTimer(s.stopTimeout)
	defer timer.Stop()
	select {
	case <-done:
	case <-timer.C:
		_ = syscall.Kill(-pid, syscall.SIGKILL)
		<-done
	}
	return true, nil
}

func (s *supervisor) restart() error {
	s.opMu.Lock()
	defer s.opMu.Unlock()

	if _, err := s.stopLocked(); err != nil {
		return err
	}
	// Release opMu? No: startLocked helper avoids re-locking opMu.
	s.mu.Lock()
	running := s.cmd != nil
	s.mu.Unlock()
	if running {
		return errors.New("child still running after stop")
	}
	cfg, err := s.resolveConfig()
	if err != nil {
		return err
	}
	return s.startWithConfigLocked(cfg)
}

func (s *supervisor) startWithConfigLocked(cfg string) error {
	args := make([]string, 0, 2+len(s.extraArgs))
	args = append(args, "--config", cfg)
	args = append(args, s.extraArgs...)
	cmd := exec.Command(s.server, args...)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	stderr, err := cmd.StderrPipe()
	if err != nil {
		return err
	}
	if err := cmd.Start(); err != nil {
		return err
	}
	done := make(chan struct{})
	var pumpWG sync.WaitGroup
	pumpWG.Add(2)
	go s.pump(stdout, os.Stdout, &pumpWG)
	go s.pump(stderr, os.Stderr, &pumpWG)
	s.mu.Lock()
	s.cmd = cmd
	s.done = done
	s.stopping = false
	s.status = "running"
	s.exitCode = 0
	s.oomKilled = false
	s.errMsg = ""
	s.startedAt = time.Now().UTC().Format(time.RFC3339Nano)
	s.stdoutPipe = stdout
	s.stderrPipe = stderr
	s.mu.Unlock()
	go func() {
		pumpWG.Wait()
		waitErr := cmd.Wait()
		s.mu.Lock()
		wasStopping := s.stopping
		code := 0
		oom := false
		errStr := ""
		if waitErr != nil {
			var exitErr *exec.ExitError
			if errors.As(waitErr, &exitErr) {
				if ws, ok := exitErr.Sys().(syscall.WaitStatus); ok && ws.Signaled() {
					sig := ws.Signal()
					code = 128 + int(sig)
					if sig == syscall.SIGKILL && !wasStopping {
						oom = true
						errStr = "killed by SIGKILL"
					} else if !wasStopping {
						errStr = "signal: " + sig.String()
					}
				} else {
					code = exitErr.ExitCode()
					if !wasStopping {
						errStr = fmt.Sprintf("exit status %d", code)
					}
				}
			} else if !wasStopping {
				code = 1
				errStr = waitErr.Error()
			}
		}
		if wasStopping || code == 0 {
			s.status = "stopped"
			s.exitCode = 0
			s.oomKilled = false
			s.errMsg = ""
		} else {
			s.status = "exited"
			s.exitCode = code
			s.oomKilled = oom
			s.errMsg = errStr
		}
		s.cmd = nil
		s.stopping = false
		close(done)
		s.mu.Unlock()
	}()
	return nil
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}

func (s *supervisor) handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /v1/status", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, s.snapshot())
	})
	mux.HandleFunc("POST /v1/start", func(w http.ResponseWriter, r *http.Request) {
		started, err := s.start()
		if err != nil {
			writeJSON(w, http.StatusInternalServerError, map[string]string{"message": err.Error()})
			return
		}
		if !started {
			w.WriteHeader(http.StatusNotModified)
			return
		}
		w.WriteHeader(http.StatusNoContent)
	})
	mux.HandleFunc("POST /v1/stop", func(w http.ResponseWriter, r *http.Request) {
		stopped, err := s.stop()
		if err != nil {
			writeJSON(w, http.StatusInternalServerError, map[string]string{"message": err.Error()})
			return
		}
		if !stopped {
			w.WriteHeader(http.StatusNotModified)
			return
		}
		w.WriteHeader(http.StatusNoContent)
	})
	mux.HandleFunc("POST /v1/restart", func(w http.ResponseWriter, r *http.Request) {
		if err := s.restart(); err != nil {
			writeJSON(w, http.StatusInternalServerError, map[string]string{"message": err.Error()})
			return
		}
		w.WriteHeader(http.StatusNoContent)
	})
	mux.HandleFunc("GET /v1/logs", func(w http.ResponseWriter, r *http.Request) {
		tail := 200
		if q := r.URL.Query().Get("tail"); q != "" {
			if n, err := strconv.Atoi(q); err == nil && n > 0 {
				tail = n
			}
		}
		lines := s.logs.tail(tail)
		w.Header().Set("Content-Type", "text/plain; charset=utf-8")
		for _, line := range lines {
			_, _ = io.WriteString(w, line+"\n")
		}
	})
	return mux
}

func main() {
	server := flag.String("server", "/opt/fastasfuck/bin/fastasfuck_server", "path to fastasfuck_server binary")
	config := flag.String("config", "/profiles/.active.conf", "primary engine config path")
	fallback := flag.String("fallback-config", "", "optional fallback config path if --config is absent")
	socket := flag.String("socket", "/run/fastasfuck/control.sock", "control UNIX socket path")
	socketMode := flag.String("socket-mode", "0660", "octal permissions for control socket")
	autostart := flag.Bool("autostart", true, "start engine automatically on boot if config exists")
	stopTimeout := flag.Duration("stop-timeout", 90*time.Second, "SIGTERM grace period before SIGKILL")
	logLines := flag.Int("log-lines", 4000, "retained log lines for /v1/logs")
	flag.Parse()

	log.SetPrefix("[supervisor] ")
	modeVal, err := strconv.ParseUint(strings.TrimSpace(*socketMode), 8, 32)
	if err != nil {
		log.Fatalf("invalid --socket-mode %q: %v", *socketMode, err)
	}
	if err := os.MkdirAll(filepath.Dir(*socket), 0o755); err != nil {
		log.Fatalf("mkdir socket dir: %v", err)
	}
	_ = os.Remove(*socket)

	ln, err := net.Listen("unix", *socket)
	if err != nil {
		log.Fatalf("listen %s: %v", *socket, err)
	}
	if err := os.Chmod(*socket, os.FileMode(modeVal)); err != nil {
		_ = ln.Close()
		_ = os.Remove(*socket)
		log.Fatalf("chmod %s: %v", *socket, err)
	}

	sup := newSupervisor(*server, *config, *fallback, flag.Args(), *stopTimeout, *logLines)
	if *autostart {
		if _, err := sup.resolveConfig(); err == nil {
			if _, err := sup.start(); err != nil {
				log.Printf("autostart failed: %v", err)
			}
		} else {
			log.Printf("autostart deferred: %v", err)
		}
	}

	srv := &http.Server{Handler: sup.handler()}
	go func() {
		if err := srv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
			log.Printf("http serve: %v", err)
		}
	}()

	sigCtx, stopSig := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM, syscall.SIGHUP)
	defer stopSig()
	<-sigCtx.Done()

	log.Printf("shutting down...")
	_, _ = sup.stop()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	_ = srv.Shutdown(ctx)
	cancel()
	_ = os.Remove(*socket)
}
