// Live Web UI address changes. Only the trial listener accepts the proof.
package main

import (
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"strconv"
	"syscall"
	"time"
)

const confirmationWindow = 30 * time.Second

// configMu protects the active listener, the trial and the saved settings together.
type panelServer struct {
	a       *app
	current *http.Server
	trial   *listenTrial
}

type listenTrial struct {
	server   *http.Server
	host     string
	port     int
	defaults bool
	token    string
	deadline time.Time
	timer    *time.Timer
}

type listenRequest struct {
	Host     string `json:"listen_host"`
	Port     int    `json:"listen_port"`
	Defaults bool   `json:"use_defaults"`
}

type interfaceAddress struct {
	Name    string `json:"name"`
	Address string `json:"address"`
}

func interfaceAddresses() ([]interfaceAddress, error) {
	interfaces, err := net.Interfaces()
	if err != nil {
		return nil, err
	}
	out := []interfaceAddress{}
	for _, iface := range interfaces {
		if iface.Flags&net.FlagUp == 0 {
			continue
		}
		addrs, err := iface.Addrs()
		if err != nil {
			continue // The interface may have disappeared since enumeration.
		}
		for _, addr := range addrs {
			if ip, _, err := net.ParseCIDR(addr.String()); err == nil && (ip.IsLoopback() || ip.IsGlobalUnicast()) {
				out = append(out, interfaceAddress{iface.Name, ip.String()})
			}
		}
	}
	return out, nil
}

func (a *app) startPanel(host string, port int) (*panelServer, error) {
	a.configMu.Lock()
	defer a.configMu.Unlock()
	cfgPath := a.activeWebuiConfigPath()
	cfg, err := a.readWebuiConfigLocked()
	if err != nil {
		return nil, fmt.Errorf("cannot load %s: %w", cfgPath, err)
	}
	a.defaultListenHost, a.defaultListenPort = host, port
	a.listenHost, a.listenPort = a.listenAddress(cfg)
	s := &panelServer{a: a}
	a.network = s
	s.current, err = s.bind(a.listenHost, a.listenPort)
	if err != nil {
		return nil, fmt.Errorf("cannot listen on %s:%d (check --host, --port and %s): %w", a.listenHost, a.listenPort, cfgPath, err)
	}
	if port == 0 && cfg.ListenPort == 0 {
		_, actualPort, _ := net.SplitHostPort(s.current.Addr)
		a.listenPort, _ = strconv.Atoi(actualPort)
		a.defaultListenPort = a.listenPort
	}
	log.Printf("listening on http://%s/ (no password); runtime=%s target=%s profiles=%s", s.current.Addr, a.rt.kind(), a.rt.target(), a.dir)
	return s, nil
}

// Bind first. A bad address, a busy port or a timed-out test must leave the old panel reachable.
func (s *panelServer) bind(host string, port int) (*http.Server, error) {
	address := net.JoinHostPort(host, strconv.Itoa(port))
	// Go's generic "tcp" may also accept IPv6 on 0.0.0.0, or IPv4 on ::.
	network := "tcp"
	if host == "0.0.0.0" {
		network = "tcp4"
	} else if host == "::" {
		network = "tcp6"
	}
	ln, err := net.Listen(network, address)
	if err != nil {
		return nil, err
	}
	srv := &http.Server{Addr: ln.Addr().String(), ReadHeaderTimeout: 10 * time.Second, ReadTimeout: time.Minute, IdleTimeout: 2 * time.Minute}
	srv.Handler = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		s.a.configMu.Lock()
		active := s.current == srv
		s.a.configMu.Unlock()
		if active {
			s.a.ServeHTTP(w, r)
			return
		}
		s.confirmation(w, r, srv)
	})
	go func() {
		if err := srv.Serve(ln); !errors.Is(err, http.ErrServerClosed) {
			log.Printf("listener %s stopped: %v", address, err)
		}
	}()
	return srv, nil
}

// isContainerized detects when the Web UI process itself runs inside a container
// (Podman/Docker) or has FAF_LOCK_NETWORK=1 set. Checking runtime markers avoids
// locking a host-run Web UI that merely manages a containerized engine.
func isContainerized() bool {
	if os.Getenv("FAF_LOCK_NETWORK") == "1" {
		return true
	}
	for _, marker := range []string{"/run/.containerenv", "/.dockerenv"} {
		if _, err := os.Stat(marker); err == nil {
			return true
		}
	}
	return false
}

func (s *panelServer) api(r *http.Request, path string) (int, any, error) {
	locked := isContainerized()
	switch {
	case (r.Method == http.MethodGet || r.Method == http.MethodHead) && path == "/api/webui/network":
		addresses, err := interfaceAddresses()
		s.a.configMu.Lock()
		defer s.a.configMu.Unlock()
		var remaining int64
		if s.trial != nil {
			remaining = max(0, time.Until(s.trial.deadline).Milliseconds())
		}
		return http.StatusOK, map[string]any{
			"listen_host": s.a.listenHost, "listen_port": s.a.listenPort,
			"default_listen_host": s.a.defaultListenHost, "default_listen_port": s.a.defaultListenPort,
			"interfaces": addresses, "interfaces_unavailable": err != nil, "testing": s.trial != nil,
			"remaining_ms": remaining, "locked": locked,
		}, nil
	case r.Method == http.MethodPost && path == "/api/webui/network/preview":
		if locked {
			return 0, nil, fail(http.StatusForbidden, "listen address and port are locked inside a container. Change the port mapping in Compose or container run flags instead")
		}
		var req listenRequest
		if err := readJSON(r, &req); err != nil {
			return 0, nil, err
		}
		data, err := s.begin(req, confirmationWindow)
		return http.StatusOK, data, err
	case r.Method == http.MethodPost && path == "/api/webui/network/cancel":
		var body struct {
			Token string `json:"token"`
		}
		if err := readJSON(r, &body); err != nil {
			return 0, nil, err
		}
		s.a.configMu.Lock()
		defer s.a.configMu.Unlock()
		if s.trial == nil || s.trial.token != body.Token {
			return 0, nil, fail(409, "this test is no longer active")
		}
		s.discardLocked()
		return http.StatusOK, map[string]bool{"ok": true}, nil
	}
	return 0, nil, fail(404, "not found")
}

func (s *panelServer) begin(req listenRequest, window time.Duration) (map[string]any, error) {
	host, port := req.Host, req.Port
	if req.Defaults {
		host, port = s.a.defaultListenHost, s.a.defaultListenPort
	} else {
		var err error
		if host, err = cleanListenHost(host); err != nil {
			return nil, err
		}
		if host == "" {
			return nil, fail(400, "enter a listen address")
		}
		if ip := net.ParseIP(host); ip != nil && !ip.IsUnspecified() && !ip.IsLoopback() && !ip.IsGlobalUnicast() {
			return nil, fail(400, "choose a unicast address or an all-interfaces address")
		}
	}
	if port < 1 || port > 65535 {
		return nil, fail(400, "enter a port between 1 and 65535")
	}
	s.a.configMu.Lock()
	defer s.a.configMu.Unlock()
	if s.current == nil {
		return nil, fail(503, "the panel is shutting down")
	}
	if s.trial != nil {
		return nil, fail(409, "another address is being tested. Wait up to 30 seconds and try again")
	}
	if host == s.a.listenHost && port == s.a.listenPort {
		return nil, fail(400, "the panel already uses this address and port")
	}

	srv, err := s.bind(host, port)
	if err != nil {
		if errors.Is(err, syscall.EADDRINUSE) {
			if port == s.a.listenPort && (net.ParseIP(host).IsUnspecified() || net.ParseIP(s.a.listenHost).IsUnspecified()) {
				return nil, fail(409, "port %d overlaps the current address. Confirm a different port first, then test %d again", port, port)
			}
			return nil, fail(409, "cannot listen on port %d. It is already in use. Choose a different port", port)
		}
		if errors.Is(err, syscall.EADDRNOTAVAIL) {
			return nil, fail(409, "this address is not assigned to the server. Choose one of the listed interfaces")
		}
		if errors.Is(err, syscall.EACCES) {
			return nil, fail(409, "the panel cannot use port %d. Choose a port above 1023", port)
		}
		return nil, fail(409, "cannot listen on %s. Your current address still works. %v", net.JoinHostPort(host, strconv.Itoa(port)), err)
	}
	t := &listenTrial{server: srv, host: host, port: port, defaults: req.Defaults, token: rand.Text(), deadline: time.Now().Add(window)}
	s.trial = t
	t.timer = time.AfterFunc(window, func() {
		s.a.configMu.Lock()
		defer s.a.configMu.Unlock()
		if s.trial == t {
			s.discardLocked()
		}
	})
	return map[string]any{"listen_host": host, "listen_port": port, "token": t.token, "timeout_ms": window.Milliseconds()}, nil
}

// Closing a candidate cannot interrupt work on the active panel.
func (s *panelServer) discardLocked() {
	t := s.trial
	s.trial = nil
	t.timer.Stop()
	go t.server.Close()
}

func (s *panelServer) confirm(srv *http.Server, token string) error {
	s.a.configMu.Lock()
	defer s.a.configMu.Unlock()
	t := s.trial
	if t == nil || t.server != srv || !time.Now().Before(t.deadline) {
		return fail(410, "this test has expired")
	}
	if token != t.token {
		return fail(403, "open the confirmation link shown in Settings")
	}

	// Read again so a concurrent folder change or setup completion survives confirmation.
	cfg, err := s.a.readWebuiConfigLocked()
	if err == nil {
		cfg.ListenHost, cfg.ListenPort = t.host, t.port
		if t.defaults {
			cfg.ListenHost, cfg.ListenPort = "", 0
		}
		err = s.a.writeWebuiConfigLocked(cfg)
	}
	if err != nil {
		return fail(500, "could not save the new address. The previous address is still active. %v", err)
	}
	t.timer.Stop()
	old := s.current
	s.current, s.trial = srv, nil
	s.a.listenHost, s.a.listenPort = t.host, t.port
	log.Printf("Web UI moved to %s", srv.Addr)
	go func() {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		if old.Shutdown(ctx) != nil {
			old.Close()
		}
	}()
	return nil
}

func (s *panelServer) Shutdown(ctx context.Context) {
	s.a.configMu.Lock()
	if s.trial != nil {
		s.discardLocked()
	}
	old := s.current
	s.current = nil
	s.a.configMu.Unlock()
	if old != nil {
		old.Shutdown(ctx)
	}
}
