// Strictly opt-in release update checker backed by GitHub Releases API.
// Makes zero outbound requests unless check_updates is explicitly enabled in .webui.json.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"
)

// Set via -ldflags="-X main.buildVersion=<X.Y.Z>" during release builds.
var buildVersion = "dev"

const (
	defaultReleasesAPIURL = "https://api.github.com/repos/Cheblan/faf/releases/latest"
	updateCheckInterval   = 24 * time.Hour
	updateErrorBackoff    = 15 * time.Minute
	updateRateLimitBackoff = time.Hour
)

type updateChecker struct {
	mu         sync.Mutex
	client     http.Client
	apiURL     string
	etag       string
	latest     string
	releaseURL string
	checkedAt  time.Time
	retryAfter time.Time
	lastErr    string
}

type updateStatusResponse struct {
	Enabled         bool   `json:"enabled"`
	CurrentVersion  string `json:"current_version"`
	LatestVersion   string `json:"latest_version,omitempty"`
	ReleaseURL      string `json:"release_url,omitempty"`
	UpdateAvailable bool   `json:"update_available"`
	CheckedAt       string `json:"checked_at,omitempty"`
	Containerized   bool   `json:"containerized"`
	Error           string `json:"error,omitempty"`
}

func (u *updateChecker) endpoint() string {
	if u.apiURL != "" {
		return u.apiURL
	}
	return defaultReleasesAPIURL
}

func parseSemver(raw string) ([3]int, bool) {
	s := strings.TrimSpace(strings.TrimPrefix(raw, "v"))
	if s == "" || s == "dev" || strings.HasPrefix(s, "0.0.0") {
		return [3]int{}, false
	}
	s, _, _ = strings.Cut(s, "-")
	s, _, _ = strings.Cut(s, "+")
	parts := strings.Split(s, ".")
	if len(parts) < 2 || len(parts) > 3 {
		return [3]int{}, false
	}
	var out [3]int
	for i, p := range parts {
		n, err := strconv.Atoi(p)
		if err != nil || n < 0 {
			return [3]int{}, false
		}
		out[i] = n
	}
	return out, true
}

func isNewerVersion(current, latest string) bool {
	cur, okCur := parseSemver(current)
	lat, okLat := parseSemver(latest)
	if !okCur || !okLat {
		return false
	}
	for i := 0; i < 3; i++ {
		if lat[i] != cur[i] {
			return lat[i] > cur[i]
		}
	}
	return false
}

func (a *app) updateStatus(ctx context.Context, force bool) updateStatusResponse {
	enabled := a.loadWebuiConfig().CheckUpdates
	containerized := isContainerized()
	cur := strings.TrimPrefix(strings.TrimSpace(buildVersion), "v")
	if cur == "" {
		cur = "dev"
	}
	if !enabled {
		return updateStatusResponse{
			Enabled:        false,
			CurrentVersion: cur,
			Containerized:  containerized,
		}
	}

	u := &a.updates
	u.mu.Lock()
	now := time.Now().UTC()
	backoffActive := !u.retryAfter.IsZero() && now.Before(u.retryAfter)
	needFetch := force || (!backoffActive && (u.checkedAt.IsZero() || now.Sub(u.checkedAt) >= updateCheckInterval))
	etag := u.etag
	client := u.client
	apiURL := u.endpoint()
	u.mu.Unlock()

	if needFetch {
		if client.Timeout == 0 {
			client.Timeout = 10 * time.Second
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, apiURL, nil)
		if err == nil {
			req.Header.Set("Accept", "application/vnd.github+json")
			req.Header.Set("User-Agent", "faf-webui/"+cur)
			if etag != "" {
				req.Header.Set("If-None-Match", etag)
			}
			resp, doErr := client.Do(req)
			u.mu.Lock()
			attemptAt := time.Now().UTC()
			if doErr != nil {
				u.lastErr = "could not reach GitHub releases"
				u.retryAfter = attemptAt.Add(updateErrorBackoff)
			} else {
				func() {
					defer resp.Body.Close()
					switch resp.StatusCode {
					case http.StatusNotModified:
						u.checkedAt = attemptAt
						u.retryAfter = time.Time{}
						u.lastErr = ""
					case http.StatusOK:
						var rel struct {
							TagName string `json:"tag_name"`
							HTMLURL string `json:"html_url"`
						}
						if err := json.NewDecoder(io.LimitReader(resp.Body, 256<<10)).Decode(&rel); err != nil {
							u.lastErr = "invalid release response"
							u.retryAfter = attemptAt.Add(updateErrorBackoff)
							return
						}
						tag := strings.TrimSpace(strings.TrimPrefix(rel.TagName, "v"))
						if tag == "" {
							u.lastErr = "missing release tag"
							u.retryAfter = attemptAt.Add(updateErrorBackoff)
							return
						}
						u.latest = tag
						u.releaseURL = rel.HTMLURL
						if et := resp.Header.Get("ETag"); et != "" {
							u.etag = et
						}
						u.checkedAt = attemptAt
						u.retryAfter = time.Time{}
						u.lastErr = ""
					case http.StatusForbidden, http.StatusTooManyRequests:
						u.lastErr = "GitHub rate limit reached; try again later"
						backoff := updateRateLimitBackoff
						if ra := strings.TrimSpace(resp.Header.Get("Retry-After")); ra != "" {
							if secs, perr := strconv.Atoi(ra); perr == nil && secs > 0 {
								if d := time.Duration(secs) * time.Second; d > backoff && d <= 24*time.Hour {
									backoff = d
								}
							}
						}
						u.retryAfter = attemptAt.Add(backoff)
					default:
						u.lastErr = "GitHub returned HTTP " + strconv.Itoa(resp.StatusCode)
						u.retryAfter = attemptAt.Add(updateErrorBackoff)
					}
				}()
			}
			u.mu.Unlock()
		} else {
			u.mu.Lock()
			u.lastErr = errors.New("invalid update endpoint").Error()
			u.retryAfter = time.Now().UTC().Add(updateErrorBackoff)
			u.mu.Unlock()
		}
	}

	u.mu.Lock()
	defer u.mu.Unlock()
	res := updateStatusResponse{
		Enabled:         true,
		CurrentVersion:  cur,
		LatestVersion:   u.latest,
		ReleaseURL:      u.releaseURL,
		UpdateAvailable: isNewerVersion(cur, u.latest),
		Containerized:   containerized,
		Error:           u.lastErr,
	}
	if !u.checkedAt.IsZero() {
		res.CheckedAt = u.checkedAt.Format(time.RFC3339)
	}
	return res
}
