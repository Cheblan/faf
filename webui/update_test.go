package main

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

func TestIsNewerVersion(t *testing.T) {
	cases := []struct {
		cur, lat string
		want     bool
	}{
		{"2.4.0", "2.4.1", true},
		{"2.4.0", "v2.4.1", true},
		{"2.4.0", "2.10.0", true},
		{"2.4.0", "3.0.0", true},
		{"2.4.0", "2.4.0", false},
		{"2.5.0", "2.4.9", false},
		{"dev", "2.4.1", false},
		{"0.0.0-dev", "2.4.1", false},
		{"2.4.0", "dev", false},
	}
	for _, tc := range cases {
		if got := isNewerVersion(tc.cur, tc.lat); got != tc.want {
			t.Errorf("isNewerVersion(%q, %q) = %v, want %v", tc.cur, tc.lat, got, tc.want)
		}
	}
}

func TestUpdateCheckStrictlyOptInAndETagCached(t *testing.T) {
	oldVer := buildVersion
	buildVersion = "2.4.0"
	t.Cleanup(func() { buildVersion = oldVer })

	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := calls.Add(1)
		if r.Header.Get("If-None-Match") == `"etag-v1"` {
			w.WriteHeader(http.StatusNotModified)
			return
		}
		if n == 1 {
			w.Header().Set("ETag", `"etag-v1"`)
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"tag_name":"2.4.1","html_url":"https://github.com/Cheblan/faf/releases/tag/2.4.1"}`)
			return
		}
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer srv.Close()

	a, err := newApp(t.TempDir(), checker, "", "", "", t.TempDir(), newPodman("unused", "faf"))
	must(t, err)
	a.updates.apiURL = srv.URL

	// 1. Default OFF: zero outbound requests even on manual /api/update/check.
	for _, req := range []struct{ method, path string }{
		{"GET", "/api/update"},
		{"POST", "/api/update/check"},
	} {
		r := httptest.NewRequest(req.method, "http://localhost"+req.path, strings.NewReader("{}"))
		r.Header.Set("Content-Type", "application/json")
		w := httptest.NewRecorder()
		a.ServeHTTP(w, r)
		if w.Code != 200 {
			t.Fatalf("%s %s -> %d: %s", req.method, req.path, w.Code, w.Body)
		}
		var res updateStatusResponse
		must(t, json.Unmarshal(w.Body.Bytes(), &res))
		if res.Enabled || res.UpdateAvailable {
			t.Fatalf("expected disabled response, got %+v", res)
		}
	}
	if calls.Load() != 0 {
		t.Fatalf("expected 0 outbound calls when disabled, got %d", calls.Load())
	}

	// 2. Enable opt-in: first call hits GitHub and reports 2.4.1 available.
	on := true
	_, err = a.saveWebuiConfig(nil, nil, nil, nil, nil, &on)
	must(t, err)
	res := a.updateStatus(context.Background(), false)
	if !res.Enabled || !res.UpdateAvailable || res.LatestVersion != "2.4.1" || calls.Load() != 1 {
		t.Fatalf("unexpected enabled response: %+v (calls=%d)", res, calls.Load())
	}

	// 3. Cached call within 24h makes zero extra requests.
	res2 := a.updateStatus(context.Background(), false)
	if !res2.UpdateAvailable || calls.Load() != 1 {
		t.Fatalf("expected cached response without HTTP call: %+v (calls=%d)", res2, calls.Load())
	}

	// 4. Forced refresh sends If-None-Match and handles 304 cleanly while preserving latest.
	res3 := a.updateStatus(context.Background(), true)
	if !res3.UpdateAvailable || res3.LatestVersion != "2.4.1" || res3.Error != "" || calls.Load() != 2 {
		t.Fatalf("expected 304 ETag hit: %+v (calls=%d)", res3, calls.Load())
	}

	// 5. Failed check must not advance checked_at.
	failSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusTooManyRequests)
	}))
	defer failSrv.Close()
	a2, err := newApp(t.TempDir(), checker, "", "", "", t.TempDir(), newPodman("unused", "faf"))
	must(t, err)
	a2.updates.apiURL = failSrv.URL
	_, err = a2.saveWebuiConfig(nil, nil, nil, nil, nil, &on)
	must(t, err)
	resFail := a2.updateStatus(context.Background(), true)
	if resFail.Error == "" || resFail.CheckedAt != "" {
		t.Fatalf("expected error with empty checked_at on 429, got %+v", resFail)
	}
	// Non-forced retry immediately after 429 must honor retryAfter backoff.
	var failCalls atomic.Int32
	failSrv2 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		failCalls.Add(1)
		w.WriteHeader(http.StatusTooManyRequests)
	}))
	defer failSrv2.Close()
	a3, err := newApp(t.TempDir(), checker, "", "", "", t.TempDir(), newPodman("unused", "faf"))
	must(t, err)
	a3.updates.apiURL = failSrv2.URL
	_, err = a3.saveWebuiConfig(nil, nil, nil, nil, nil, &on)
	must(t, err)
	_ = a3.updateStatus(context.Background(), false)
	_ = a3.updateStatus(context.Background(), false)
	if failCalls.Load() != 1 {
		t.Fatalf("expected 429 backoff to suppress immediate retry, got %d calls", failCalls.Load())
	}
}
