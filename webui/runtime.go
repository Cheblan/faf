// Engine runtime abstraction: Podman, Docker, and systemd (system or --user).
package main

type runtimeState struct {
	Status     string
	Running    bool
	ExitCode   int
	OOMKilled  bool
	Error      string
	StartedAt  string
	DeployMode string `json:"deploy_mode,omitempty"`
	EngineUser string `json:"engine_user,omitempty"`
}

func (s *runtimeState) running() bool {
	return s != nil && (s.Running || s.Status == "running" || s.Status == "paused")
}

type engineRuntime interface {
	kind() string
	target() string
	missingMsg() string
	unavailableHint() string
	missingHint() string
	inspect() (*runtimeState, error)
	start() error
	stop() error
	logs(tail int) ([]string, error)
}
