package main

import (
	"cmp"
	"context"
	"crypto/sha1"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"time"
)

const modelsUsage = `Usage:
  faf-webui models list
  faf-webui models pull|verify <id|owner/repo> [--weights FILE.faf] [--models-dir ROOT | --dir PATH]
ROOT holds bundle directories (default /models). PATH holds the files directly.`

type modelsCLI struct {
	out, log io.Writer
	base     string
	wait     func(context.Context, time.Duration) error
	stall    time.Duration
	limit    time.Duration
}

type catalogModel struct {
	ID, Name, Repo, Dir string
	Files               []string
	Alternatives        []struct{ Weights string }
}

func (m catalogModel) weights() []string {
	names := []string{m.Files[len(m.Files)-1]}
	for _, a := range m.Alternatives {
		names = append(names, a.Weights)
	}
	return names
}

type modelArgs struct{ target, root, dir, weights string }

func parseModelArgs(args []string) (modelArgs, error) {
	var a modelArgs
	for len(args) > 0 {
		arg := args[0]
		args = args[1:]
		if !strings.HasPrefix(arg, "-") && a.target == "" {
			a.target = arg
			continue
		}
		key, value, set := strings.Cut(arg, "=")
		var dst *string
		switch key {
		case "--models-dir":
			dst = &a.root
		case "--dir":
			dst = &a.dir
		case "--weights":
			dst = &a.weights
		default:
			return a, fmt.Errorf("unexpected argument %q", arg)
		}
		if !set && len(args) > 0 && !strings.HasPrefix(args[0], "-") {
			value, args = args[0], args[1:]
		}
		if value == "" || *dst != "" {
			return a, fmt.Errorf("expected one value for %s", key)
		}
		*dst = value
	}
	if a.target == "" || (a.dir != "" && a.root != "") {
		return a, errors.New(modelsUsage)
	}
	if w := a.weights; w != "" && (!validModelFilename(w) || !strings.HasSuffix(w, ".faf") || w == "vision.faf") {
		return a, fmt.Errorf("invalid weights filename %q", w)
	}
	if a.root == "" {
		a.root = "/models"
	}
	return a, nil
}

func runModelsCLI(args []string) int {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM, syscall.SIGHUP)
	defer stop()
	return (&modelsCLI{out: os.Stdout, log: os.Stderr}).run(ctx, args)
}

func (c *modelsCLI) run(ctx context.Context, args []string) int {
	fail := func(code int, err error) int { fmt.Fprintln(c.log, err); return code }
	if slices.Contains(args, "--help") || slices.Contains(args, "-h") {
		fmt.Fprintln(c.out, modelsUsage)
		return 0
	}
	var catalog []catalogModel
	if err := json.Unmarshal(catalogJSON, &catalog); err != nil {
		return fail(1, err)
	}
	if len(args) == 1 && args[0] == "list" {
		for _, m := range catalog {
			fmt.Fprintf(c.out, "%s\t%s\t%s\t%s\n", m.ID, m.Name, m.Repo, strings.Join(m.weights(), ", "))
		}
		return 0
	}
	if len(args) == 0 || (args[0] != "pull" && args[0] != "verify") {
		return fail(2, errors.New(modelsUsage))
	}
	a, err := parseModelArgs(args[1:])
	if err != nil {
		return fail(2, err)
	}
	var wanted []string
	m := modelBundle{Repo: a.target, Dir: repoDirName(a.target), Custom: true}
	if !validHFRepo(a.target) {
		i := slices.IndexFunc(catalog, func(e catalogModel) bool { return e.ID == a.target })
		if i < 0 {
			return fail(2, fmt.Errorf("unknown model %q", a.target))
		}
		entry := catalog[i]
		m = modelBundle{Repo: entry.Repo, Dir: entry.Dir}
		wanted = entry.Files
		if a.weights != "" {
			if !slices.Contains(entry.weights(), a.weights) {
				return fail(2, fmt.Errorf("unknown weights %q for %s", a.weights, a.target))
			}
			wanted[len(wanted)-1] = a.weights
		}
	}
	a.root = filepath.Clean(a.root)
	if a.dir != "" {
		a.root, m.Dir = filepath.Clean(a.dir), "."
		if _, err := os.Lstat(a.root); errors.Is(err, os.ErrNotExist) {
			a.root, m.Dir = filepath.Dir(a.root), filepath.Base(a.root)
		}
	}
	d := &downloadManager{hfAPIBase: c.base, hfDownloadBase: c.base}
	d.client.CheckRedirect = func(req *http.Request, via []*http.Request) error {
		if len(via) >= 10 || (c.base == "" && req.URL.Scheme != "https") {
			return errors.New("invalid download redirect")
		}
		return nil
	}
	info, err := d.resolveRepo(ctx, m.Repo)
	if err != nil {
		return fail(1, err)
	}
	if m.Custom {
		wanted = pickCustomBundleFiles(info, a.weights)
		if len(wanted) == 0 {
			return fail(2, fmt.Errorf("no matching .faf weights in %s", m.Repo))
		}
	}
	blobs := make(map[string]string)
	for _, s := range info.Siblings {
		blobs[s.RFilename] = ""
		if s.LFS == nil {
			blobs[s.RFilename] = s.BlobID
		}
	}
	// Keep catalog order for verify, even if live metadata omits a file.
	if args[0] == "verify" && !m.Custom {
		for _, name := range wanted {
			if _, ok := blobs[name]; !ok {
				info.Siblings = append(info.Siblings, hfRepoFile{RFilename: name})
			}
		}
	}
	if err := applyRepoFiles(&m, info, wanted); err != nil {
		return fail(1, err)
	}
	for _, f := range m.Files {
		if strings.ContainsAny(f.Name, "\r\n\x1b") {
			return fail(2, fmt.Errorf("invalid model filename %q", f.Name))
		}
	}
	if args[0] == "pull" {
		err = c.pull(ctx, d, a.root, m, blobs)
	} else {
		err = c.verify(ctx, a.root, m, blobs)
	}
	if err == nil || args[0] == "verify" && ctx.Err() == nil {
		fmt.Fprintln(c.out, m.Repo, m.Revision)
	}
	if err != nil {
		return fail(1, err)
	}
	return 0
}

var errModelMismatch = errors.New("MISMATCH (file may be corrupted or from another revision)")

func checkModelFile(ctx context.Context, dir *os.Root, f modelFile, blob string, log io.Writer) error {
	before, err := dir.Lstat(f.Name)
	if err != nil {
		return err
	}
	if !f.safe(before, false) {
		return errModelMismatch
	}
	file, err := dir.OpenFile(f.Name, os.O_RDONLY|syscall.O_NOFOLLOW|syscall.O_NONBLOCK, 0)
	if err != nil {
		return err
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		return err
	}
	if !os.SameFile(before, info) {
		return errors.New("file changed during verification")
	}
	if !f.safe(info, false) {
		return errModelMismatch
	}
	h, want := sha256.New(), f.SHA256
	if want == "" {
		if blob == "" {
			return nil
		}
		h, want = sha1.New(), blob
		fmt.Fprintf(h, "blob %d\x00", info.Size())
	}
	j := downloadJob{File: f.Name, Total: info.Size()}
	last := time.Now()
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		n, err := io.CopyN(h, file, 4<<20)
		j.Bytes += n
		if log != nil && time.Since(last) >= 10*time.Second {
			printProgress(log, j, "progress")
			last = time.Now()
		}
		if err == io.EOF {
			break
		}
		if err != nil {
			return err
		}
	}
	if hex.EncodeToString(h.Sum(nil)) != want {
		return errModelMismatch
	}
	return nil
}

func modelStatus(f modelFile, blob string) string {
	if f.SHA256 == "" && blob == "" {
		return "no hash published"
	}
	return "ok"
}

func (c *modelsCLI) verify(ctx context.Context, root string, m modelBundle, blobs map[string]string) error {
	base, err := openModelRoot(root)
	var dir *os.Root
	if err == nil {
		defer base.Close()
		info, e := base.Lstat(m.Dir)
		if e == nil && !info.IsDir() {
			return fmt.Errorf("expected a directory, not a link: %s", m.Dir)
		}
		err = e
		if err == nil {
			dir, err = base.OpenRoot(m.Dir)
		}
	}
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	if dir != nil {
		defer dir.Close()
	}
	failed := false
	for _, f := range m.Files {
		if err := ctx.Err(); err != nil {
			return err
		}
		printProgress(c.log, downloadJob{File: f.Name, Total: f.Size}, "start")
		blob, listed := blobs[f.Name]
		if !listed {
			fmt.Fprintln(c.out, f.Name, "MISSING from", m.Repo)
			failed = true
			continue
		}
		status := modelStatus(f, blob)
		check := os.ErrNotExist
		if dir != nil {
			check = checkModelFile(ctx, dir, f, blob, c.log)
			if ctx.Err() != nil {
				return ctx.Err()
			}
		}
		if check != nil {
			failed = true
			status = "ERROR"
			if errors.Is(check, os.ErrNotExist) {
				status = "MISSING"
			} else {
				if errors.Is(check, errModelMismatch) {
					status = "MISMATCH"
				}
				fmt.Fprintln(c.log, f.Name, check)
			}
		}
		fmt.Fprintln(c.out, f.Name, status)
	}
	if failed {
		return errors.New("verification failed")
	}
	return ctx.Err()
}

func (c *modelsCLI) pull(ctx context.Context, d *downloadManager, root string, m modelBundle, blobs map[string]string) error {
	if c.wait == nil {
		c.wait = waitModelRetry
	}
	c.stall = cmp.Or(c.stall, time.Minute)
	c.limit = cmp.Or(c.limit, 30*time.Minute)
	base, err := openModelRoot(root)
	if err != nil {
		return err
	}
	defer base.Close()
	if err := m.inspect(base); err != nil {
		return err
	}
	d.idleLimit = time.Hour
	client := d.client
	for i, f := range m.Files {
		if err := ctx.Err(); err != nil {
			return err
		}
		// One fetch per file gives deterministic start/finish lines even for tiny files.
		one := m
		one.Files, one.Size = m.Files[i:i+1], f.Size
		_, statErr := base.Lstat(filepath.Join(m.Dir, f.Name))
		transport := &modelTransport{modelsCLI: c, client: client, size: f.Size, manager: d}
		d.client.Transport = transport
		d.job = downloadJob{File: f.Name, Total: f.Size}
		c.progress(d, "start")
		done := make(chan error, 1)
		go func() { done <- d.fetch(ctx, root, &one, false) }()
		ticker := time.NewTicker(10 * time.Second)
	waiting:
		for {
			select {
			case <-ticker.C:
				c.progress(d, "progress")
			case err = <-done:
				break waiting
			}
		}
		ticker.Stop()
		if err = cmp.Or(transport.err, err); err != nil {
			return err
		}
		if blob := blobs[f.Name]; blob != "" {
			if err := checkFetchedBlob(ctx, base, m.Dir, f, blob, !errors.Is(statErr, os.ErrNotExist)); err != nil {
				return err
			}
		}
		c.progress(d, "finished")
		fmt.Fprintln(c.out, f.Name, modelStatus(f, blobs[f.Name]))
	}
	return ctx.Err()
}

func checkFetchedBlob(ctx context.Context, base *os.Root, name string, f modelFile, blob string, existed bool) error {
	dir, err := base.OpenRoot(name)
	if err != nil {
		return err
	}
	defer dir.Close()
	err = checkModelFile(ctx, dir, f, blob, nil)
	if errors.Is(err, errModelMismatch) {
		if !existed {
			if removeErr := dir.Remove(f.Name); removeErr != nil {
				return fmt.Errorf("%s: %w: %v", f.Name, err, removeErr)
			}
			return fmt.Errorf("%s: %w, removed download", f.Name, err)
		}
		return fmt.Errorf("%s: %w, move it aside and retry", f.Name, err)
	}
	return err
}

func (c *modelsCLI) progress(d *downloadManager, event string) {
	d.mu.Lock()
	defer d.mu.Unlock()
	printProgress(c.log, d.job, event)
}

func printProgress(log io.Writer, j downloadJob, event string) {
	percent := float64(j.Bytes) * 100 / float64(max(1, j.Total))
	fmt.Fprintf(log, "%s %s %d/%d bytes (%.1f%%)\n", event, j.File, j.Bytes, j.Total, percent)
}
