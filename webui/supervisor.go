// Supervisor engine runtime over a dedicated faf-supervisor UNIX socket.
package main

import (
	"context"
	"fmt"
	"os"
	"time"

	"faf/webui/internal/supclient"
)

type supervisorRuntime struct {
	socket string
	client *supclient.Client
}

func newSupervisor(socket string) *supervisorRuntime {
	return &supervisorRuntime{
		socket: socket,
		client: supclient.New(socket),
	}
}

func (s *supervisorRuntime) kind() string   { return "supervisor" }
func (s *supervisorRuntime) target() string { return s.socket }
func (s *supervisorRuntime) missingMsg() string {
	return fmt.Sprintf("supervisor socket not found at %s", s.socket)
}
func (s *supervisorRuntime) unavailableHint() string {
	if s.socket == supclient.DefaultSocket {
		switch detectDeployMode(s.kind(), fileExists, os.Getenv) {
		case "systemd":
			return "sudo systemctl start faf-server.service"
		case "container":
			if os.Getenv("container") == "docker" || (fileExists("/.dockerenv") && os.Getenv("container") == "") {
				return "docker compose up -d faf"
			}
			return "podman compose up -d faf"
		}
	}
	return s.missingHint()
}
func (s *supervisorRuntime) missingHint() string {
	return "ensure faf-supervisor is running with --socket " + s.socket
}

func (s *supervisorRuntime) inspect() (*runtimeState, error) {
	st, err := s.client.Status(context.Background())
	if err != nil {
		return nil, err
	}
	return &runtimeState{
		Status:     st.Status,
		Running:    st.Running,
		ExitCode:   st.ExitCode,
		OOMKilled:  st.OOMKilled,
		Error:      st.Error,
		StartedAt:  st.StartedAt,
		DeployMode: st.DeployMode,
		EngineUser: st.EngineUser,
	}, nil
}

func (s *supervisorRuntime) start() error {
	_, err := s.client.Start(context.Background())
	return err
}

func (s *supervisorRuntime) stop() error {
	_, err := s.client.Stop(context.Background())
	return err
}

func (s *supervisorRuntime) checkPaths(checks []pathCheckRequest) (runtimeEnvInfo, []pathCheckResult, error) {
	reqs := make([]supclient.PathCheckRequest, len(checks))
	for i, c := range checks {
		reqs[i] = supclient.PathCheckRequest{Key: c.Key, Path: c.Path, Mode: c.Mode}
	}
	reply, err := s.client.CheckPaths(context.Background(), reqs)
	if err != nil {
		return runtimeEnvInfo{}, nil, err
	}
	res := make([]pathCheckResult, len(reply.Results))
	for i, r := range reply.Results {
		res[i] = pathCheckResult{Key: r.Key, Path: r.Path, Mode: r.Mode, Status: r.Status, Detail: r.Detail}
	}
	return runtimeEnvInfo{DeployMode: reply.DeployMode, EngineUser: reply.EngineUser}, res, nil
}

func (s *supervisorRuntime) logs(tail int) ([]string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	return s.client.Logs(ctx, tail)
}
