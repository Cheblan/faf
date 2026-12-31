package models

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
)

const (
	// DefaultParallelStreams is the empirical sweet spot measured against HF CDN.
	DefaultParallelStreams = 4
	MaxParallelStreams     = 16
	defaultMinParallelSize = 64 << 20
	defaultChunkSize       = 32 << 20
)

var (
	// ErrExistingChecksum is returned when an already-installed file fails SHA-256 verification.
	ErrExistingChecksum = errors.New("checksum mismatch against Hugging Face LFS digest")
	// ErrIncompatibleFaf is returned when a .faf weights file is incompatible with this engine build.
	ErrIncompatibleFaf = errors.New("incompatible .faf weights file")
	// ErrRateLimited is returned when Hugging Face API responds with HTTP 429.
	ErrRateLimited     = errors.New("Hugging Face API rate limit reached")
	errNoRangeSupport  = errors.New("server ignored Range header")
)

// ResolveStreams returns the requested stream count clamped to [1, MaxParallelStreams],
// reading FAF_DL_STREAMS when explicit == 0.
func ResolveStreams(explicit int) int {
	n, _ := ResolveStreamsChecked(explicit)
	return n
}

// ResolveStreamsChecked returns the effective stream count in [1, MaxParallelStreams]
// and a non-empty warning when the explicit value or FAF_DL_STREAMS was out of range
// or invalid.
func ResolveStreamsChecked(explicit int) (int, string) {
	if explicit < 0 {
		return 1, fmt.Sprintf("streams %d is out of range (1-%d); clamping to 1", explicit, MaxParallelStreams)
	}
	if explicit > MaxParallelStreams {
		return MaxParallelStreams, fmt.Sprintf("streams %d is out of range (1-%d); clamping to %d", explicit, MaxParallelStreams, MaxParallelStreams)
	}
	if explicit > 0 {
		return explicit, ""
	}
	if raw := strings.TrimSpace(os.Getenv("FAF_DL_STREAMS")); raw != "" {
		parsed, err := strconv.Atoi(raw)
		if err != nil {
			return DefaultParallelStreams, fmt.Sprintf("invalid FAF_DL_STREAMS=%q; using default %d", raw, DefaultParallelStreams)
		}
		if parsed < 1 {
			return 1, fmt.Sprintf("FAF_DL_STREAMS=%d is out of range (1-%d); clamping to 1", parsed, MaxParallelStreams)
		}
		if parsed > MaxParallelStreams {
			return MaxParallelStreams, fmt.Sprintf("FAF_DL_STREAMS=%d is out of range (1-%d); clamping to %d", parsed, MaxParallelStreams, MaxParallelStreams)
		}
		return parsed, ""
	}
	return DefaultParallelStreams, ""
}

// FetchConfig configures a single FetchFile call shared by faf CLI, faf-tui, and faf-webui.
type FetchConfig struct {
	Client          *http.Client
	VerifyOnly      bool
	Replace         bool         // download to temp partial and atomically replace existing destination file
	BeforeReplace   func() error // optional guard called immediately before atomic rename when Replace is true
	Retry           bool
	Streams         int   // 0 uses FAF_DL_STREAMS or DefaultParallelStreams (4)
	ChunkSize       int64 // 0 uses defaultChunkSize (32 MiB)
	MinParallelSize int64 // 0 uses defaultMinParallelSize (64 MiB)
	Stall           time.Duration
	Limit           time.Duration
	Idle            time.Duration
	Bearer          string
	OnPhase         func(phase string)
	OnBytes         func(delta int64)
	OnRetry         func(file string, offset int64, cause string, delay time.Duration)
}

// FetchResult describes the verified/downloaded file returned by FetchFile.
type FetchResult struct {
	Format string
	Info   fs.FileInfo
}

type partState struct {
	Size      int64 `json:"size"`
	ChunkSize int64 `json:"chunk_size"`
	Start     int64 `json:"start"`
	Done      []int `json:"done"`
}

func savePartState(dir *os.Root, stateName string, st partState) error {
	data, err := json.Marshal(st)
	if err != nil {
		return err
	}
	tmp := stateName + ".tmp"
	if err := dir.WriteFile(tmp, data, 0o644); err != nil {
		return err
	}
	if err := dir.Rename(tmp, stateName); err != nil {
		_ = dir.Remove(tmp)
		return err
	}
	return nil
}

// FetchFile downloads, resumes, or verifies a single model file inside dir.
// It uses O_NOFOLLOW|O_NONBLOCK, non-blocking flock on partials, Seek(offset)
// when resuming files without a SHA-256, parallel Range chunk downloads for
// large files (default 4 streams, configurable via FAF_DL_STREAMS / Streams),
// .faf header compatibility checks, and atomic no-overwrite publish (Link+Remove).
func FetchFile(ctx context.Context, dir *os.Root, downloadURL, revision string, f *File, cfg FetchConfig) (FetchResult, error) {
	const flags = syscall.O_NOFOLLOW | syscall.O_NONBLOCK
	partName := f.PartialName(revision)
	stateName := partName + ".state"

	idle := cfg.Idle
	if idle <= 0 {
		idle = 3 * time.Minute
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	timer := time.AfterFunc(idle, cancel)
	defer timer.Stop()

	var progressMu sync.Mutex
	setPhase := func(phase string) {
		if cfg.OnPhase != nil {
			progressMu.Lock()
			cfg.OnPhase(phase)
			progressMu.Unlock()
		}
	}
	progress := func(n int64) error {
		progressMu.Lock()
		timer.Reset(idle)
		if cfg.OnBytes != nil {
			cfg.OnBytes(n)
		}
		progressMu.Unlock()
		return ctx.Err()
	}

	var (
		file     *os.File
		err      error
		existing bool
	)
	if cfg.Replace && !cfg.VerifyOnly {
		// If the destination file already matches the target LFS SHA-256, skip re-downloading.
		if f.SHA256 != "" {
			if ef, oerr := dir.OpenFile(f.Name, os.O_RDONLY|flags, 0); oerr == nil {
				einfo, serr := ef.Stat()
				if serr == nil && SafeInfo(einfo, f.Size, false) {
					setPhase("checking")
					h := sha256.New()
					buf := make([]byte, 4<<20)
					var hashed int64
					var readErr error
					for {
						if cerr := ctx.Err(); cerr != nil {
							readErr = cerr
							break
						}
						n, rerr := ef.Read(buf)
						if n > 0 {
							h.Write(buf[:n])
							hashed += int64(n)
							if perr := progress(int64(n)); perr != nil {
								readErr = perr
								break
							}
						}
						if errors.Is(rerr, io.EOF) {
							break
						}
						if rerr != nil {
							readErr = rerr
							break
						}
					}
					_ = ef.Close()
					if errors.Is(readErr, context.Canceled) || errors.Is(readErr, context.DeadlineExceeded) {
						return FetchResult{}, readErr
					}
					if readErr == nil && strings.EqualFold(hex.EncodeToString(h.Sum(nil)), f.SHA256) {
						if cerr := ctx.Err(); cerr != nil {
							return FetchResult{}, cerr
						}
						formatSummary := ""
						if strings.HasSuffix(f.Name, ".faf") && f.Name != "vision.faf" {
							hdr, herr := CheckCompat(filepath.Join(dir.Name(), f.Name))
							if herr != nil {
								return FetchResult{}, fmt.Errorf("%w: %v", ErrIncompatibleFaf, herr)
							}
							formatSummary = hdr.Summary()
						}
						_ = dir.Remove(partName)
						_ = dir.Remove(stateName)
						return FetchResult{Format: formatSummary, Info: einfo}, nil
					}
					if hashed > 0 && readErr == nil {
						progressMu.Lock()
						if cfg.OnBytes != nil {
							cfg.OnBytes(-hashed)
						}
						progressMu.Unlock()
					}
				} else {
					_ = ef.Close()
				}
			}
		}
		// Check free space only for files that actually need downloading.
		// Never trust logical Size() of sparse parallel partials; use validated
		// partState bytes or allocated filesystem blocks instead.
		if f.Size > 0 {
			var disk syscall.Statfs_t
			if syscall.Statfs(dir.Name(), &disk) == nil {
				avail := int64(disk.Bavail) * int64(disk.Bsize)
				need := f.Size
				if f.SHA256 != "" {
					if pinfo, perr := dir.Lstat(partName); perr == nil && pinfo.Mode().IsRegular() {
						var have int64
						if raw, serr := dir.ReadFile(stateName); serr == nil {
							var saved partState
							if json.Unmarshal(raw, &saved) == nil && saved.Size == f.Size && saved.ChunkSize > 0 && saved.Start >= 0 && saved.Start <= f.Size {
								have = saved.Start
								seen := make(map[int]bool, len(saved.Done))
								for _, idx := range saved.Done {
									if idx < 0 || seen[idx] {
										continue
									}
									seen[idx] = true
									cs := saved.Start + int64(idx)*saved.ChunkSize
									if cs < f.Size {
										have += min(f.Size, cs+saved.ChunkSize) - cs
									}
								}
							}
						} else if pinfo.Size() <= f.Size {
							if st, ok := pinfo.Sys().(*syscall.Stat_t); ok && st.Blocks >= 0 {
								have = min(pinfo.Size(), st.Blocks*512)
							} else {
								have = pinfo.Size()
							}
						}
						if have < need {
							need -= have
						} else {
							need = 0
						}
					}
				}
				if need > avail {
					return FetchResult{}, fmt.Errorf("not enough free space (need %.2f GiB, have %.2f GiB)", float64(need)/(1<<30), float64(avail)/(1<<30))
				}
			}
		}
		file, err = dir.OpenFile(partName, os.O_CREATE|os.O_RDWR|flags, 0o644)
	} else {
		file, err = dir.OpenFile(f.Name, os.O_RDONLY|flags, 0)
		existing = err == nil
		if !cfg.VerifyOnly && errors.Is(err, fs.ErrNotExist) {
			file, err = dir.OpenFile(partName, os.O_CREATE|os.O_RDWR|flags, 0o644)
		}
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
		// On Replace without a SHA-256 digest, never resume a stale partial that
		// may belong to a different commit on the same mutable branch name.
		if cfg.Replace && f.SHA256 == "" {
			_ = dir.Remove(stateName)
			if err := file.Truncate(0); err != nil {
				return FetchResult{}, err
			}
			if _, err := file.Seek(0, io.SeekStart); err != nil {
				return FetchResult{}, err
			}
			if st, err := file.Stat(); err == nil {
				info = st
			}
		}
	}

	hash := sha256.New()
	needHash := f.SHA256 != ""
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

	streams := ResolveStreams(cfg.Streams)
	chunkSize := cfg.ChunkSize
	if chunkSize <= 0 {
		chunkSize = defaultChunkSize
	}
	minPar := cfg.MinParallelSize
	if minPar <= 0 {
		minPar = defaultMinParallelSize
	}
	useParallel := !existing && streams > 1 && f.Size >= minPar

	var verifiedHash bool
	if useParallel {
		setPhase("downloading")
		perr := fetchParallel(ctx, dir, file, stateName, downloadURL, f, streams, chunkSize, info.Size(), cfg, progress)
		if perr == nil {
			_ = dir.Remove(stateName)
			if needHash {
				setPhase("checking")
				if _, err := file.Seek(0, io.SeekStart); err != nil {
					return FetchResult{}, err
				}
				buf := make([]byte, 4<<20)
				for {
					n, rerr := file.Read(buf)
					if n > 0 {
						hash.Write(buf[:n])
						progressMu.Lock()
						timer.Reset(idle)
						progressMu.Unlock()
					}
					if errors.Is(rerr, io.EOF) {
						break
					}
					if rerr != nil {
						return FetchResult{}, rerr
					}
					if err := ctx.Err(); err != nil {
						return FetchResult{}, err
					}
				}
				verifiedHash = true
			}
		} else if errors.Is(perr, errNoRangeSupport) {
			// Server rejected or ignored Range; reset the sparse partial file and fall back cleanly to single-stream.
			_ = dir.Remove(stateName)
			if err := file.Truncate(0); err != nil {
				return FetchResult{}, err
			}
			if _, err := file.Seek(0, io.SeekStart); err != nil {
				return FetchResult{}, err
			}
			st, err := file.Stat()
			if err != nil {
				return FetchResult{}, err
			}
			info = st
			useParallel = false
		} else {
			return FetchResult{}, perr
		}
	}

	if !useParallel {
		offset := info.Size()
		if !existing {
			if raw, serr := dir.ReadFile(stateName); serr == nil {
				var saved partState
				contig := int64(0)
				if json.Unmarshal(raw, &saved) == nil && saved.Size == f.Size && saved.ChunkSize > 0 && saved.Start >= 0 && saved.Start <= f.Size {
					doneSet := make(map[int]bool, len(saved.Done))
					for _, idx := range saved.Done {
						doneSet[idx] = true
					}
					contig = saved.Start
					for i := 0; doneSet[i] && contig < f.Size; i++ {
						contig = min(f.Size, contig+saved.ChunkSize)
					}
				}
				if err := file.Truncate(contig); err != nil {
					return FetchResult{}, err
				}
				_ = dir.Remove(stateName)
				offset = contig
			}
		}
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
			setPhase("downloading")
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
		verifiedHash = needHash
	}

	if needHash && verifiedHash && !strings.EqualFold(hex.EncodeToString(hash.Sum(nil)), f.SHA256) {
		if existing {
			return FetchResult{}, ErrExistingChecksum
		}
		_ = dir.Remove(partName)
		_ = dir.Remove(stateName)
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
				_ = dir.Remove(stateName)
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
	if cfg.Replace && !cfg.VerifyOnly {
		cleanupUnresumable := func() {
			if f.SHA256 == "" {
				_ = dir.Remove(partName)
				_ = dir.Remove(stateName)
			}
		}
		if cfg.BeforeReplace != nil {
			if err := cfg.BeforeReplace(); err != nil {
				cleanupUnresumable()
				return FetchResult{}, err
			}
		}
		// Atomically replace existing destination file after sync + verification.
		if err := dir.Rename(partName, f.Name); err != nil {
			cleanupUnresumable()
			return FetchResult{}, err
		}
		return FetchResult{Format: formatSummary, Info: finalInfo}, nil
	}
	// Publish atomically without ever overwriting an existing destination file.
	if err := dir.Link(partName, f.Name); err != nil {
		return FetchResult{}, err
	}
	return FetchResult{Format: formatSummary, Info: finalInfo}, dir.Remove(partName)
}

func fetchParallel(
	parentCtx context.Context,
	dir *os.Root,
	file *os.File,
	stateName, downloadURL string,
	f *File,
	streams int,
	chunkSize, existingSize int64,
	cfg FetchConfig,
	progress func(int64) error,
) error {
	st := partState{Size: f.Size, ChunkSize: chunkSize, Start: existingSize}
	doneSet := make(map[int]bool)
	if raw, err := dir.ReadFile(stateName); err == nil {
		var saved partState
		if json.Unmarshal(raw, &saved) == nil && saved.Size == f.Size && saved.ChunkSize > 0 && saved.Start >= 0 && saved.Start <= f.Size {
			st = saved
			chunkSize = saved.ChunkSize
			for _, idx := range saved.Done {
				doneSet[idx] = true
			}
		} else {
			// Stale or corrupt parallel state; drop sparse partial contents safely.
			if err := file.Truncate(0); err != nil {
				return err
			}
			st.Start = 0
		}
	}
	if st.Start > f.Size {
		st.Start = 0
		doneSet = make(map[int]bool)
		st.Done = nil
	}
	// Persist initial state before any worker WriteAt can extend the file with sparse zero holes.
	if err := savePartState(dir, stateName, st); err != nil {
		return err
	}
	rem := f.Size - st.Start
	if rem <= 0 {
		return nil
	}
	numChunks := int((rem + chunkSize - 1) / chunkSize)
	chunkBounds := func(idx int) (start, end int64) {
		start = st.Start + int64(idx)*chunkSize
		end = min(f.Size, start+chunkSize) - 1
		return start, end
	}

	var already int64 = st.Start
	var pending []int
	for i := 0; i < numChunks; i++ {
		cs, ce := chunkBounds(i)
		if doneSet[i] {
			already += ce - cs + 1
		} else {
			pending = append(pending, i)
		}
	}
	var reported atomic.Int64
	parProgress := func(n int64) error {
		reported.Add(n)
		return progress(n)
	}
	if already > 0 {
		if err := parProgress(already); err != nil {
			return err
		}
	}
	if len(pending) == 0 {
		return nil
	}

	client := *defaultHFClient(0)
	if cfg.Client != nil {
		client = *cfg.Client
	}
	ctx, cancel := context.WithCancel(parentCtx)
	defer cancel()

	jobs := make(chan int, len(pending))
	for _, idx := range pending {
		jobs <- idx
	}
	close(jobs)

	var (
		stateMu  sync.Mutex
		errOnce  sync.Once
		firstErr error
		wg       sync.WaitGroup
	)
	setErr := func(err error) {
		errOnce.Do(func() {
			firstErr = err
			cancel()
		})
	}

	workers := min(streams, len(pending))
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			buf := make([]byte, 1<<20)
			for idx := range jobs {
				if ctx.Err() != nil {
					return
				}
				cs, ce := chunkBounds(idx)
				if err := fetchChunk(ctx, &client, file, downloadURL, f, cs, ce, cfg, buf, parProgress); err != nil {
					setErr(err)
					return
				}
				stateMu.Lock()
				st.Done = append(st.Done, idx)
				serr := savePartState(dir, stateName, st)
				stateMu.Unlock()
				if serr != nil {
					setErr(serr)
					return
				}
			}
		}()
	}
	wg.Wait()
	if errors.Is(firstErr, errNoRangeSupport) {
		if r := reported.Load(); r > 0 {
			_ = progress(-r)
		}
	}
	return firstErr
}

func fetchChunk(
	ctx context.Context,
	client *http.Client,
	file *os.File,
	downloadURL string,
	f *File,
	start, end int64,
	cfg FetchConfig,
	buf []byte,
	progress func(int64) error,
) error {
	pos := start
	maxAttempts := 1
	if cfg.Retry {
		maxAttempts = 8
	}
	var lastErr error
	for attempt := 0; attempt < maxAttempts && pos <= end; attempt++ {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if attempt > 0 {
			delay := retryDelay(attempt, "")
			if cfg.OnRetry != nil {
				cause := "network error"
				if lastErr != nil {
					cause = lastErr.Error()
				}
				cfg.OnRetry(f.Name, pos, cause, delay)
			}
			if err := defaultWait(ctx, delay); err != nil {
				return err
			}
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, downloadURL, nil)
		if err != nil {
			return err
		}
		req.Header.Set("Accept-Encoding", "identity")
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-%d", pos, end))
		if tok := strings.TrimSpace(cfg.Bearer); tok != "" && isHFHost(downloadURL) {
			req.Header.Set("Authorization", "Bearer "+tok)
		}
		resp, err := client.Do(req)
		if err != nil {
			lastErr = err
			continue
		}
		if resp.StatusCode == http.StatusOK {
			resp.Body.Close()
			return errNoRangeSupport
		}
		if resp.StatusCode == 408 || resp.StatusCode == 429 || (resp.StatusCode >= 500 && resp.StatusCode < 600) {
			resp.Body.Close()
			lastErr = fmt.Errorf("HTTP %d", resp.StatusCode)
			continue
		}
		wantRange := fmt.Sprintf("bytes %d-%d/%d", pos, end, f.Size)
		if resp.StatusCode != http.StatusPartialContent || resp.Header.Get("Content-Range") != wantRange {
			code := resp.StatusCode
			resp.Body.Close()
			return fmt.Errorf("unexpected byte range (HTTP %d, want %q)", code, wantRange)
		}
		for pos <= end {
			limit := min(int64(len(buf)), end-pos+1)
			n, rerr := resp.Body.Read(buf[:limit])
			if n > 0 {
				if _, werr := file.WriteAt(buf[:n], pos); werr != nil {
					resp.Body.Close()
					return werr
				}
				pos += int64(n)
				if perr := progress(int64(n)); perr != nil {
					resp.Body.Close()
					return perr
				}
			}
			if errors.Is(rerr, io.EOF) {
				break
			}
			if rerr != nil {
				lastErr = rerr
				break
			}
		}
		resp.Body.Close()
		if pos <= end && lastErr == nil {
			lastErr = io.ErrUnexpectedEOF
		}
	}
	if pos <= end {
		if lastErr != nil {
			return fmt.Errorf("download interrupted, retry to resume: %w", lastErr)
		}
		return errors.New("download interrupted, retry to resume")
	}
	return nil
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
	if tok := strings.TrimSpace(cfg.Bearer); tok != "" && isHFHost(downloadURL) {
		req.Header.Set("Authorization", "Bearer "+tok)
	}
	client := *defaultHFClient(0)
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
