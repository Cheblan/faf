// Package supclient is the typed UNIX socket client for faf-supervisor.
package supclient

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"strconv"
	"strings"
	"time"
)

const DefaultSocket = "/run/faf/control.sock"

type StatusPayload struct {
	Status     string `json:"status"`
	Running    bool   `json:"running"`
	ExitCode   int    `json:"exit_code"`
	OOMKilled  bool   `json:"oom_killed"`
	Error      string `json:"error,omitempty"`
	StartedAt  string `json:"started_at,omitempty"`
	DeployMode string `json:"deploy_mode,omitempty"`
	EngineUser string `json:"engine_user,omitempty"`
}

func (s *StatusPayload) IsRunning() bool {
	return s != nil && (s.Running || s.Status == "running" || s.Status == "paused")
}

type PathCheckRequest struct {
	Key  string `json:"key"`
	Path string `json:"path"`
	Mode string `json:"mode"`
}

type PathCheckResult struct {
	Key    string `json:"key"`
	Path   string `json:"path"`
	Mode   string `json:"mode"`
	Status string `json:"status"`
	Detail string `json:"detail,omitempty"`
}

type PathCheckReply struct {
	DeployMode string            `json:"deploy_mode"`
	EngineUser string            `json:"engine_user"`
	Results    []PathCheckResult `json:"results"`
}

type Client struct {
	Socket string
	http   *http.Client
}

func New(socket string) *Client {
	if strings.TrimSpace(socket) == "" {
		socket = DefaultSocket
	}
	return &Client{
		Socket: socket,
		http: &http.Client{Transport: &http.Transport{
			DisableKeepAlives: true,
			DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
				var d net.Dialer
				return d.DialContext(ctx, "unix", socket)
			},
		}},
	}
}

func SocketExists(path string) bool {
	if path == "" {
		return false
	}
	info, err := os.Stat(path)
	return err == nil && info.Mode()&os.ModeSocket != 0
}

func (c *Client) Call(ctx context.Context, method, path string, payload any, timeout time.Duration, okCodes ...int) (int, []byte, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	unreachable := func(err error) error {
		if errors.Is(err, os.ErrPermission) || strings.Contains(err.Error(), "permission denied") {
			return fmt.Errorf("permission denied on %s — run: sudo usermod -aG faf $USER && newgrp faf: %w", c.Socket, err)
		}
		if errors.Is(err, os.ErrNotExist) || strings.Contains(err.Error(), "no such file or directory") {
			return fmt.Errorf("supervisor socket not found at %s (is faf-server.service running?): %w", c.Socket, err)
		}
		return fmt.Errorf("cannot reach supervisor at %s: %w", c.Socket, err)
	}
	var bodyReader io.Reader
	if payload != nil {
		b, err := json.Marshal(payload)
		if err != nil {
			return 0, nil, err
		}
		bodyReader = bytes.NewReader(b)
	}
	req, err := http.NewRequestWithContext(ctx, method, "http://supervisor"+path, bodyReader)
	if err != nil {
		return 0, nil, unreachable(err)
	}
	if payload != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := c.http.Do(req)
	if err != nil {
		return 0, nil, unreachable(err)
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return 0, nil, unreachable(err)
	}
	for _, code := range okCodes {
		if resp.StatusCode == code {
			return resp.StatusCode, body, nil
		}
	}
	var reply struct{ Message string }
	if json.Unmarshal(body, &reply) != nil || reply.Message == "" {
		reply.Message = strings.TrimSpace(resp.Status + " " + string(body))
	}
	return resp.StatusCode, nil, errors.New("supervisor: " + reply.Message)
}

func (c *Client) Status(ctx context.Context) (*StatusPayload, error) {
	_, body, err := c.Call(ctx, http.MethodGet, "/v1/status", nil, 15*time.Second, http.StatusOK)
	if err != nil {
		return nil, err
	}
	var st StatusPayload
	if err := json.Unmarshal(body, &st); err != nil || st.Status == "" {
		return nil, errors.New("supervisor: unreadable status reply")
	}
	if st.Error == fmt.Sprintf("exit status %d", st.ExitCode) {
		st.Error = ""
	}
	return &st, nil
}

func (c *Client) Start(ctx context.Context) (changed bool, err error) {
	code, _, err := c.Call(ctx, http.MethodPost, "/v1/start", nil, 30*time.Second, http.StatusNoContent, http.StatusNotModified)
	return code == http.StatusNoContent, err
}

func (c *Client) Stop(ctx context.Context) (changed bool, err error) {
	code, _, err := c.Call(ctx, http.MethodPost, "/v1/stop", nil, 2*time.Minute, http.StatusNoContent, http.StatusNotModified)
	return code == http.StatusNoContent, err
}

func (c *Client) Restart(ctx context.Context) error {
	_, _, err := c.Call(ctx, http.MethodPost, "/v1/restart", nil, 2*time.Minute+30*time.Second, http.StatusNoContent)
	return err
}

func (c *Client) Logs(ctx context.Context, tail int) ([]string, error) {
	if tail <= 0 {
		tail = 200
	}
	_, body, err := c.Call(ctx, http.MethodGet, "/v1/logs?tail="+strconv.Itoa(tail), nil, 15*time.Second, http.StatusOK)
	if err != nil {
		return nil, err
	}
	lines := []string{}
	for _, line := range strings.Split(strings.TrimRight(string(body), "\r\n"), "\n") {
		if line != "" {
			lines = append(lines, line)
		}
	}
	return lines, nil
}

func (c *Client) CheckPaths(ctx context.Context, checks []PathCheckRequest) (PathCheckReply, error) {
	_, body, err := c.Call(ctx, http.MethodPost, "/v1/check-paths", map[string]any{"checks": checks}, 5*time.Second, http.StatusOK)
	if err != nil {
		return PathCheckReply{}, err
	}
	var reply PathCheckReply
	if err := json.Unmarshal(body, &reply); err != nil {
		return PathCheckReply{}, err
	}
	return reply, nil
}
