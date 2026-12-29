// Resumable HTTP stream transport with stall detection, Retry-After backoff,
// Content-Range verification, and fresh redirect resolution for expiring CDN URLs.
// Adapted from PR #82 by SunSung m5-box <mail@embedded.biz.ua>.
package models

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

const (
	DefaultStallTimeout  = 3 * time.Minute
	DefaultProgressLimit = 30 * time.Minute
)

// RetryTransport wraps an http.RoundTripper (via http.Client) to transparently
// reconnect and resume single-file downloads on network drops, stalls, and
// retryable HTTP statuses (408, 429, 5xx).
type RetryTransport struct {
	Client   http.Client
	File     string
	Size     int64
	Stall    time.Duration
	Limit    time.Duration
	Wait     func(context.Context, time.Duration) error
	OnRetry  func(file string, offset int64, cause string, delay time.Duration)
	LastErr  error
}

func defaultWait(ctx context.Context, delay time.Duration) error {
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

func (t *RetryTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	stall := t.Stall
	if stall <= 0 {
		stall = DefaultStallTimeout
	}
	limit := t.Limit
	if limit <= 0 {
		limit = DefaultProgressLimit
	}
	wait := t.Wait
	if wait == nil {
		wait = defaultWait
	}
	s := &retryStream{
		transport: t,
		original:  req,
		stall:     stall,
		limit:     limit,
		wait:      wait,
		deadline:  time.Now().Add(limit),
	}
	if r := req.Header.Get("Range"); r != "" {
		offset, err := strconv.ParseInt(strings.TrimSuffix(strings.TrimPrefix(r, "bytes="), "-"), 10, 64)
		if err != nil {
			return nil, err
		}
		s.offset = offset
	}
	resp, err := s.open(false)
	t.LastErr = err
	return resp, err
}

type retryStream struct {
	transport *RetryTransport
	original  *http.Request
	stall     time.Duration
	limit     time.Duration
	wait      func(context.Context, time.Duration) error
	offset    int64
	attempts  int
	deadline  time.Time
	cause     string
	body      io.ReadCloser
	cancel    context.CancelFunc
	timer     *time.Timer
}

// Always follow redirects anew from the resolve URL because signed CDN URLs expire.
func (s *retryStream) open(resume bool) (*http.Response, error) {
	ctx := s.original.Context()
	t := s.transport
	var after string
	for {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		left := time.Until(s.deadline)
		if left <= 0 {
			return nil, fmt.Errorf("no progress for %s at byte %d: %s", s.limit, s.offset, s.cause)
		}
		if s.cause != "" {
			delay := min(left, retryDelay(s.attempts, after))
			if t.OnRetry != nil {
				t.OnRetry(t.File, s.offset, s.cause, delay)
			}
			if err := s.wait(ctx, delay); err != nil {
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
		timer := time.AfterFunc(min(s.stall, left), cancel)
		resp, err := t.Client.Do(req)
		stalled := !timer.Stop()
		if err != nil {
			s.cause = retryCause(err, stalled)
			cancel()
			if resp != nil {
				return nil, fmt.Errorf("%s", s.cause)
			}
			continue
		}
		code := resp.StatusCode
		if code == 408 || code == 429 || (code >= 500 && code < 600) {
			s.cause = fmt.Sprintf("HTTP %d", code)
			after = resp.Header.Get("Retry-After")
			cancel()
			resp.Body.Close()
			continue
		}
		if code == 206 || (resume && s.offset > 0) {
			if t.Size == 0 {
				_, total, _ := strings.Cut(resp.Header.Get("Content-Range"), "/")
				if size, err := strconv.ParseInt(total, 10, 64); err == nil {
					t.Size = size
				}
			}
			expected := fmt.Sprintf("bytes %d-%d/%d", s.offset, t.Size-1, t.Size)
			if t.Size <= s.offset || code != 206 || resp.Header.Get("Content-Range") != expected || (resp.ContentLength >= 0 && resp.ContentLength != t.Size-s.offset) {
				cancel()
				resp.Body.Close()
				return nil, fmt.Errorf("cannot resume at byte %d: HTTP %d, expected 206 with Content-Range %q (.part kept)", s.offset, code, expected)
			}
		} else if code == 200 {
			s.offset = 0
			if t.Size == 0 && resp.ContentLength > 0 {
				t.Size = resp.ContentLength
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

func (s *retryStream) Close() error {
	if s.cancel != nil {
		s.cancel()
	}
	if s.body == nil {
		return nil
	}
	return s.body.Close()
}

func (s *retryStream) Read(p []byte) (int, error) {
	for {
		if err := s.original.Context().Err(); err != nil {
			return 0, err
		}
		if s.body == nil {
			if _, err := s.open(true); err != nil {
				return 0, err
			}
		}
		s.timer.Reset(min(s.stall, time.Until(s.deadline)))
		n, err := s.body.Read(p)
		stalled := !s.timer.Stop()
		if n > 0 {
			if size := s.transport.Size; size > 0 && int64(n) > size-s.offset {
				return 0, fmt.Errorf("unexpected response size")
			}
			s.deadline = time.Now().Add(s.limit)
			s.offset += int64(n)
			s.attempts = 0
		}
		total := s.transport.Size
		if err == nil || (total > 0 && s.offset >= total) || (total == 0 && err == io.EOF) {
			return n, err
		}
		s.cause = retryCause(err, stalled)
		s.Close()
		s.body = nil
		if n > 0 {
			return n, nil
		}
	}
}
