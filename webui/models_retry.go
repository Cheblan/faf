package main

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"
)

// Installed only for a single file, after resolving its size from the API.
type modelTransport struct {
	manager *downloadManager
	*modelsCLI
	client http.Client
	size   int64
	err    error
}

func waitModelRetry(ctx context.Context, delay time.Duration) error {
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-time.After(delay):
		return nil
	}
}

func retryDelay(attempt int, after string) time.Duration {
	delay := time.Second << min(6, max(0, attempt-1))
	if n, err := strconv.ParseUint(after, 10, 64); err == nil {
		delay = max(delay, time.Duration(min(n, 60))*time.Second)
	} else if when, err := http.ParseTime(after); err == nil {
		delay = max(delay, time.Until(when))
	}
	return min(delay, time.Minute)
}

type modelStream struct {
	transport *modelTransport
	original  *http.Request
	offset    int64
	attempts  int
	deadline  time.Time
	cause     string
	body      io.ReadCloser
	cancel    context.CancelFunc
	timer     *time.Timer
}

func (t *modelTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	s := &modelStream{transport: t, original: req, deadline: time.Now().Add(t.limit)}
	if r := req.Header.Get("Range"); r != "" {
		offset, err := strconv.ParseInt(strings.TrimSuffix(strings.TrimPrefix(r, "bytes="), "-"), 10, 64)
		if err != nil {
			return nil, err
		}
		s.offset = offset
	}
	resp, err := s.open(false)
	t.err = err // d.request hides transport errors.
	return resp, err
}

func retryCause(err error, stalled bool) string {
	if stalled {
		return "stall"
	}
	if e, ok := err.(*url.Error); ok {
		err = e.Err
	}
	if strings.ContainsAny(err.Error(), "?\r\n") || strings.Contains(err.Error(), "://") {
		return "network error"
	}
	return "network error: " + err.Error()
}

// Always follow redirects anew from the resolve URL. Signed CDN URLs expire.
func (s *modelStream) open(resume bool) (*http.Response, error) {
	ctx := s.original.Context()
	t := s.transport
	var after string
	for {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		left := time.Until(s.deadline)
		if left <= 0 {
			return nil, fmt.Errorf("no progress for %s at byte %d: %s", t.limit, s.offset, s.cause)
		}
		if s.cause != "" {
			delay := min(left, retryDelay(s.attempts, after))
			d := t.manager
			d.mu.Lock()
			fmt.Fprintf(t.log, "retry %s at byte %d: %s, waiting %s\n", d.job.File, s.offset, s.cause, delay)
			d.mu.Unlock()
			if err := t.wait(ctx, delay); err != nil {
				return nil, err
			}
			if left = time.Until(s.deadline); left <= 0 {
				continue
			}
		}
		after = ""
		s.attempts++
		attempt, cancel := context.WithCancel(ctx)
		req := s.original.Clone(attempt)
		if resume && s.offset == 0 {
			req.Header.Del("Range")
		} else if resume {
			req.Header.Set("Range", fmt.Sprintf("bytes=%d-", s.offset))
		}
		timer := time.AfterFunc(min(t.stall, left), cancel)
		resp, err := t.client.Do(req)
		stalled := !timer.Stop()
		if err != nil {
			s.cause = retryCause(err, stalled)
			cancel()
			if resp != nil { // Redirect policy rejected the request.
				return nil, fmt.Errorf("%s", s.cause)
			}
			continue
		}
		code := resp.StatusCode
		if code == 408 || code == 429 || code >= 500 && code < 600 {
			s.cause = fmt.Sprintf("HTTP %d", code)
			after = resp.Header.Get("Retry-After")
			cancel()
			resp.Body.Close()
			continue
		}
		if code == 206 || (resume && s.offset > 0) {
			if t.size == 0 {
				_, total, _ := strings.Cut(resp.Header.Get("Content-Range"), "/")
				if size, err := strconv.ParseInt(total, 10, 64); err == nil {
					t.size = size
				}
			}
			expected := fmt.Sprintf("bytes %d-%d/%d", s.offset, t.size-1, t.size)
			if t.size <= s.offset || code != 206 || resp.Header.Get("Content-Range") != expected || (resp.ContentLength >= 0 && resp.ContentLength != t.size-s.offset) {
				cancel()
				resp.Body.Close()
				return nil, fmt.Errorf("cannot resume at byte %d: HTTP %d, expected 206 with Content-Range %q (.part kept)", s.offset, code, expected)
			}
		} else if code == 200 {
			// fetchFile handles servers ignoring the initial Range by restarting at zero.
			s.offset = 0
			if t.size == 0 && resp.ContentLength > 0 {
				t.size = resp.ContentLength
			}
		} else if resume {
			cancel()
			resp.Body.Close()
			return nil, fmt.Errorf("Hugging Face returned HTTP %d", code)
		}
		s.body, s.cancel, s.timer = resp.Body, cancel, timer
		resp.Body = s
		return resp, nil
	}
}

func (s *modelStream) Close() error {
	s.cancel()
	if s.body == nil {
		return nil
	}
	return s.body.Close()
}

func (s *modelStream) Read(p []byte) (int, error) {
	for {
		if err := s.original.Context().Err(); err != nil {
			return 0, err
		}
		if s.body == nil {
			if _, err := s.open(true); err != nil {
				return 0, err
			}
		}
		s.timer.Reset(min(s.transport.stall, time.Until(s.deadline)))
		n, err := s.body.Read(p)
		stalled := !s.timer.Stop()
		if n > 0 {
			if size := s.transport.size; size > 0 && int64(n) > size-s.offset {
				return 0, fmt.Errorf("unexpected response size")
			}
			s.deadline = time.Now().Add(s.transport.limit)
			s.offset += int64(n)
			s.attempts = 0
		}
		total := s.transport.size
		if err == nil || (total > 0 && s.offset >= total) || (total == 0 && err == io.EOF) {
			return n, err
		}
		s.cause = retryCause(err, stalled)
		s.Close()
		s.body = nil
		// Deliver even the last bytes of a broken response before reconnecting.
		if n > 0 {
			return n, nil
		}
	}
}
