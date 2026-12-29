package models

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"time"
)

var (
	// ErrExistingChecksum is returned when an already-installed file fails SHA-256 verification.
	ErrExistingChecksum = errors.New("checksum mismatch against Hugging Face LFS digest")
	// ErrIncompatibleFaf is returned when a .faf weights file is incompatible with this engine build.
	ErrIncompatibleFaf = errors.New("incompatible .faf weights file")
)

// FetchConfig configures a single FetchFile call shared by faf CLI, faf-tui, and faf-webui.
type FetchConfig struct {
	Client     *http.Client
	VerifyOnly bool
	Retry      bool
	Stall      time.Duration
	Limit      time.Duration
	Idle       time.Duration
	Bearer     string
	OnPhase    func(phase string)
	OnBytes    func(delta int64)
	OnRetry    func(file string, offset int64, cause string, delay time.Duration)
}

// FetchResult describes the verified/downloaded file returned by FetchFile.
type FetchResult struct {
	Format string
	Info   fs.FileInfo
}

// FetchFile downloads, resumes, or verifies a single model file inside dir.
// It uses O_NOFOLLOW|O_NONBLOCK, non-blocking flock on partials, Seek(offset)
// when resuming files without a SHA-256, optional RetryTransport reconnects,
// .faf header compatibility checks, and atomic no-overwrite publish (Link+Remove).
func FetchFile(ctx context.Context, dir *os.Root, downloadURL, revision string, f *File, cfg FetchConfig) (FetchResult, error) {
	const flags = syscall.O_NOFOLLOW | syscall.O_NONBLOCK
	partName := f.PartialName(revision)
	file, err := dir.OpenFile(f.Name, os.O_RDONLY|flags, 0)
	existing := err == nil
	if !cfg.VerifyOnly && errors.Is(err, fs.ErrNotExist) {
		file, err = dir.OpenFile(partName, os.O_CREATE|os.O_RDWR|flags, 0o644)
	}
	if err != nil {
		return FetchResult{}, err
	}
	defer file.Close()

	info, err := file.Stat()
	if err != nil {
		return FetchResult{}, err
	}
	if !SafeInfo(info, f.Size, !existing) {
		return FetchResult{}, errors.New("unsafe partial or destination file")
	}
	if !existing {
		if err := syscall.Flock(int(file.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
			return FetchResult{}, err
		}
	}

	idle := cfg.Idle
	if idle <= 0 {
		idle = 3 * time.Minute
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	timer := time.AfterFunc(idle, cancel)
	defer timer.Stop()

	hash := sha256.New()
	needHash := f.SHA256 != ""
	progress := func(n int64) error {
		timer.Reset(idle)
		if cfg.OnBytes != nil {
			cfg.OnBytes(n)
		}
		return ctx.Err()
	}
	copyBytes := func(dst io.Writer, src io.Reader, length int64) error {
		for length > 0 {
			n, err := io.CopyN(dst, src, min(length, 4<<20))
			if ctxErr := progress(n); ctxErr != nil {
				return ctxErr
			}
			if err != nil {
				return err
			}
			length -= n
		}
		return nil
	}

	offset := info.Size()
	if !existing && f.Size > 0 && offset > f.Size {
		if err := file.Truncate(0); err != nil {
			return FetchResult{}, err
		}
		offset = 0
	}
	if needHash {
		if err := copyBytes(hash, file, offset); err != nil {
			return FetchResult{}, err
		}
	} else {
		// Always seek to offset so resuming a file without SHA-256 appends
		// instead of overwriting from byte 0. (Fix from PR #82 / SUNsung.)
		if _, err := file.Seek(offset, io.SeekStart); err != nil {
			return FetchResult{}, err
		}
		if err := progress(offset); err != nil {
			return FetchResult{}, err
		}
	}

	if !existing && (f.Size == 0 || offset < f.Size) {
		if cfg.OnPhase != nil {
			cfg.OnPhase("downloading")
		}
		resp, err := doFetchRequest(ctx, downloadURL, offset, f, cfg)
		if err != nil {
			return FetchResult{}, err
		}
		defer resp.Body.Close()
		if offset > 0 && resp.StatusCode == http.StatusOK {
			if err := file.Truncate(0); err != nil {
				return FetchResult{}, err
			}
			if _, err := file.Seek(0, io.SeekStart); err != nil {
				return FetchResult{}, err
			}
			hash.Reset()
			_ = progress(-offset)
			offset = 0
		}
		dst := io.Writer(file)
		if needHash {
			dst = io.MultiWriter(file, hash)
		}
		if f.Size > 0 {
			if err := copyBytes(dst, resp.Body, f.Size-offset); err != nil {
				return FetchResult{}, fmt.Errorf("download interrupted, retry to resume: %w", err)
			}
		} else {
			buf := make([]byte, 4<<20)
			for {
				n, rerr := resp.Body.Read(buf)
				if n > 0 {
					if _, werr := dst.Write(buf[:n]); werr != nil {
						return FetchResult{}, werr
					}
					if ctxErr := progress(int64(n)); ctxErr != nil {
						return FetchResult{}, ctxErr
					}
				}
				if errors.Is(rerr, io.EOF) {
					break
				}
				if rerr != nil {
					return FetchResult{}, fmt.Errorf("download interrupted, retry to resume: %w", rerr)
				}
			}
		}
	}

	if needHash && !strings.EqualFold(hex.EncodeToString(hash.Sum(nil)), f.SHA256) {
		if existing {
			return FetchResult{}, ErrExistingChecksum
		}
		_ = dir.Remove(partName)
		return FetchResult{}, errors.New("SHA256 mismatch against Hugging Face LFS digest, retry to download again")
	}

	formatSummary := ""
	if strings.HasSuffix(f.Name, ".faf") && f.Name != "vision.faf" {
		checkPath := filepath.Join(dir.Name(), f.Name)
		if !existing {
			checkPath = filepath.Join(dir.Name(), partName)
		}
		hdr, err := CheckCompat(checkPath)
		if err != nil {
			if !existing {
				_ = dir.Remove(partName)
			}
			return FetchResult{}, fmt.Errorf("%w: %v", ErrIncompatibleFaf, err)
		}
		formatSummary = hdr.Summary()
	}

	if existing {
		return FetchResult{Format: formatSummary, Info: info}, nil
	}
	if err := ctx.Err(); err != nil {
		return FetchResult{}, err
	}
	if err := file.Sync(); err != nil {
		return FetchResult{}, err
	}
	finalInfo, err := file.Stat()
	if err != nil {
		return FetchResult{}, err
	}
	// Publish atomically without ever overwriting an existing destination file.
	if err := dir.Link(partName, f.Name); err != nil {
		return FetchResult{}, err
	}
	return FetchResult{Format: formatSummary, Info: finalInfo}, dir.Remove(partName)
}

func doFetchRequest(ctx context.Context, downloadURL string, offset int64, f *File, cfg FetchConfig) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, downloadURL, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Accept-Encoding", "identity")
	if offset > 0 {
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-", offset))
	}
	if tok := strings.TrimSpace(cfg.Bearer); tok != "" {
		req.Header.Set("Authorization", "Bearer "+tok)
	}
	client := http.Client{}
	if cfg.Client != nil {
		client = *cfg.Client
	}
	var rt *RetryTransport
	if cfg.Retry {
		rt = &RetryTransport{
			Client:  client,
			File:    f.Name,
			Size:    f.Size,
			Stall:   cfg.Stall,
			Limit:   cfg.Limit,
			OnRetry: cfg.OnRetry,
		}
		client = http.Client{Transport: rt}
	}
	resp, err := client.Do(req)
	if err != nil {
		if rt != nil && rt.LastErr != nil {
			return nil, rt.LastErr
		}
		return nil, errors.New("cannot reach Hugging Face, check network and TLS certificates")
	}
	size := f.Size
	expected := size
	switch resp.StatusCode {
	case http.StatusPartialContent:
		if size > 0 && resp.Header.Get("Content-Range") != fmt.Sprintf("bytes %d-%d/%d", offset, size-1, size) {
			resp.Body.Close()
			return nil, errors.New("unexpected byte range")
		}
		if size > 0 {
			expected -= offset
		}
	case http.StatusOK:
	default:
		resp.Body.Close()
		return nil, fmt.Errorf("Hugging Face returned HTTP %d", resp.StatusCode)
	}
	if size > 0 && resp.ContentLength >= 0 && resp.ContentLength != expected {
		resp.Body.Close()
		return nil, errors.New("unexpected response size")
	}
	return resp, nil
}
