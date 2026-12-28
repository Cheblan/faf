// Command webui is the faf web UI: engine profiles, and the engine lifecycle via Podman, Docker, or systemd.
package main

import (
	"context"
	"errors"
	"flag"
	"log"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"
)

func socketExists(path string) bool {
	if path == "" {
		return false
	}
	info, err := os.Stat(path)
	return err == nil && info.Mode()&os.ModeSocket != 0
}

func resolveRuntime(rtFlag, socketFlag, container, unit string) (engineRuntime, error) {
	xdg := os.Getenv("XDG_RUNTIME_DIR")
	podmanUserSock := ""
	dockerUserSock := ""
	if xdg != "" {
		podmanUserSock = filepath.Join(xdg, "podman", "podman.sock")
		dockerUserSock = filepath.Join(xdg, "docker.sock")
	}
	pickSocket := func(explicit string, candidates ...string) string {
		if explicit != "" {
			return explicit
		}
		for _, c := range candidates {
			if socketExists(c) {
				return c
			}
		}
		return candidates[0]
	}

	switch strings.ToLower(strings.TrimSpace(rtFlag)) {
	case "", "auto":
		if socketFlag != "" {
			lower := strings.ToLower(socketFlag)
			if strings.Contains(lower, "control.sock") || strings.Contains(lower, "supervisor") {
				return newSupervisor(socketFlag), nil
			}
			if strings.Contains(lower, "docker") {
				return newDocker(socketFlag, container), nil
			}
			return newPodman(socketFlag, container), nil
		}
		if socketExists("/run/faf/control.sock") {
			return newSupervisor("/run/faf/control.sock"), nil
		}
		for _, c := range []struct {
			kind, path string
		}{
			{"podman", "/run/podman.sock"},
			{"docker", "/run/docker.sock"},
			{"podman", podmanUserSock},
			{"docker", dockerUserSock},
			{"docker", "/var/run/docker.sock"},
		} {
			if socketExists(c.path) {
				return newContainerRuntime(c.kind, c.path, container), nil
			}
		}
		if exec.Command("systemctl", "--user", "show-environment").Run() == nil {
			return newSystemdRuntime(true, unit), nil
		}
		return newPodman("/run/podman.sock", container), nil
	case "supervisor":
		return newSupervisor(pickSocket(socketFlag, "/run/faf/control.sock")), nil
	case "podman":
		return newPodman(pickSocket(socketFlag, "/run/podman.sock", podmanUserSock), container), nil
	case "docker":
		return newDocker(pickSocket(socketFlag, "/run/docker.sock", "/var/run/docker.sock", dockerUserSock), container), nil
	case "systemd":
		return newSystemdRuntime(false, unit), nil
	case "systemd-user":
		return newSystemdRuntime(true, unit), nil
	default:
		return nil, errors.New("--runtime must be one of: auto, supervisor, podman, docker, systemd, systemd-user")
	}
}

func main() {
	runtimeFlag := flag.String("runtime", "auto", "engine runtime: auto, supervisor, podman, docker, systemd, systemd-user")
	socket := flag.String("socket", "", "supervisor or Podman/Docker API unix socket")
	container := flag.String("engine-container", "faf", "name of the engine container (podman/docker)")
	unit := flag.String("engine-unit", "faf-server.service", "systemd unit name (systemd/systemd-user)")
	engineHost := flag.String("engine-host", "", "optional engine hostname override for health/metrics polling (e.g. faf)")
	profiles := flag.String("profiles", "/profiles", "directory of engine .conf files")
	checker := flag.String("checker", "/app/cfgcheck", "binary built from cfgcheck.cpp")
	modelsDir := flag.String("models-dir", "", "model download directory and default scan root (default /models)")
	static := flag.String("static", "/app/static", "the built frontend")
	docs := flag.String("docs", "/app/CONFIGURATION.md", "option groups come from its section 2")
	seed := flag.String("seed", "/app/deploy", "configs copied into an empty profiles directory")
	host := flag.String("host", "0.0.0.0", "address to listen on")
	port := flag.Int("port", 5380, "port to listen on")
	flag.Parse()
	if flag.Arg(0) == "models" {
		os.Exit(runModelsCLI(flag.Args()[1:]))
	}
	log.SetPrefix("[webui] ")
	if flag.NArg() > 0 {
		log.Fatalf("unexpected argument %q", flag.Arg(0))
	}

	rt, err := resolveRuntime(*runtimeFlag, *socket, *container, *unit)
	if err != nil {
		log.Fatal(err)
	}
	a, err := newApp(*profiles, *checker, *docs, *static, *seed, *modelsDir, rt)
	if err != nil {
		log.Fatal(err)
	}
	a.engineHost = strings.TrimSpace(*engineHost)
	server, err := a.startPanel(*host, *port)
	if err != nil {
		log.Fatal(err)
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM, syscall.SIGHUP)
	go a.sampleMetrics(ctx)
	if !a.checkerOK() {
		log.Printf("config checker not found: %s", a.checker)
	}

	<-ctx.Done()
	stop() // a second signal kills
	timeout, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	server.Shutdown(timeout)
	a.downloads.mu.Lock()
	if a.downloads.cancel != nil {
		a.downloads.cancel()
	}
	a.downloads.mu.Unlock()
	a.actions.Wait() // finish a switch in flight, if we are given the time
}
