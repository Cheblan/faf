package loras

import (
	"context"
	"crypto/sha1"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"time"
)

func isHexCommitSHA(s string) bool {
	s = strings.TrimSpace(s)
	if len(s) != 40 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')) {
			return false
		}
	}
	return true
}

func defaultTrackRef(rev string) string {
	r := strings.TrimSpace(rev)
	if r == "" || isHexCommitSHA(r) {
		return "main"
	}
	return r
}

func openLocalNoFollow(dir, name string) (*os.Root, *os.File, os.FileInfo, error) {
	root, err := os.OpenRoot(dir)
	if err != nil {
		return nil, nil, nil, err
	}
	f, err := root.OpenFile(name, os.O_RDONLY|syscall.O_NOFOLLOW|syscall.O_NONBLOCK, 0)
	if err != nil {
		_ = root.Close()
		return nil, nil, nil, err
	}
	info, err := f.Stat()
	if err != nil || !info.Mode().IsRegular() {
		_ = f.Close()
		_ = root.Close()
		if err == nil {
			err = errors.New("not a regular file")
		}
		return nil, nil, nil, err
	}
	return root, f, info, nil
}

func sha256LocalFile(dir, name string) (string, int64, error) {
	root, f, info, err := openLocalNoFollow(dir, name)
	if err != nil {
		return "", 0, err
	}
	defer root.Close()
	defer f.Close()
	if info.Size() > WeightsMaxBytes {
		return "", 0, errors.New("file exceeds safety limit")
	}
	h := sha256.New()
	n, err := io.Copy(h, io.LimitReader(f, WeightsMaxBytes+1))
	if err != nil {
		return "", 0, err
	}
	if n > WeightsMaxBytes {
		return "", 0, errors.New("file exceeds safety limit")
	}
	return hex.EncodeToString(h.Sum(nil)), n, nil
}

const maxInlineWeightsBlobBytes = 64 << 20

func gitBlobSHA1LocalFile(dir, name string, maxBytes int64) (string, int64, error) {
	root, f, info, err := openLocalNoFollow(dir, name)
	if err != nil {
		return "", 0, err
	}
	defer root.Close()
	defer f.Close()
	if info.Size() > maxBytes {
		return "", info.Size(), errors.New("file invalid or exceeds safety limit")
	}
	h := sha1.New()
	if _, err := fmt.Fprintf(h, "blob %d\x00", info.Size()); err != nil {
		return "", info.Size(), err
	}
	if _, err := io.Copy(h, io.LimitReader(f, info.Size()+1)); err != nil {
		return "", info.Size(), err
	}
	return hex.EncodeToString(h.Sum(nil)), info.Size(), nil
}

// FetchRepoInfo fetches commit SHA and sibling file metadata (including LFS SHA-256) from Hugging Face.
func (c *Client) FetchRepoInfo(ctx context.Context, repo, rev string) (RepoInfo, RateLimit, error) {
	if wait := c.hardCooldownLeft(); wait > 0 {
		return RepoInfo{}, c.SnapshotRateLimit(), statusErr(http.StatusTooManyRequests, "Hugging Face API rate limit reached; try again in %ds", wait)
	}
	cleanRepo, _, _, err := ResolveHFInput(repo)
	if err != nil {
		return RepoInfo{}, c.SnapshotRateLimit(), statusErr(http.StatusBadRequest, "%s", err.Error())
	}
	cleanRev, err := CleanRef(rev)
	if err != nil {
		return RepoInfo{}, c.SnapshotRateLimit(), statusErr(http.StatusBadRequest, "%s", err.Error())
	}
	apiURL := c.baseURL() + "/api/models/" + cleanRepo + "/revision/" + url.PathEscape(cleanRev) + "?blobs=true"
	req, cancel, err := c.newHFRequest(ctx, apiURL, 20*time.Second)
	if err != nil {
		return RepoInfo{}, c.SnapshotRateLimit(), err
	}
	defer cancel()
	req.Header.Set("Accept", "application/json")
	resp, err := c.httpClient().Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return RepoInfo{}, c.SnapshotRateLimit(), ctx.Err()
		}
		return RepoInfo{}, c.SnapshotRateLimit(), statusErr(http.StatusBadGateway, "cannot reach Hugging Face API")
	}
	defer resp.Body.Close()
	rl := c.recordRateLimit(resp)
	switch resp.StatusCode {
	case http.StatusOK:
	case http.StatusTooManyRequests:
		wait := 60
		if rl.ResetSeconds != nil {
			wait = *rl.ResetSeconds
		}
		return RepoInfo{}, rl, statusErr(http.StatusTooManyRequests, "Hugging Face API rate limit reached; try again in %ds", wait)
	case http.StatusUnauthorized, http.StatusForbidden:
		return RepoInfo{}, rl, statusErr(http.StatusForbidden, "repository requires authentication (set HF_TOKEN for gated repos)")
	case http.StatusNotFound:
		return RepoInfo{}, rl, statusErr(http.StatusNotFound, "repository or revision not found on Hugging Face")
	default:
		return RepoInfo{}, rl, statusErr(http.StatusBadGateway, "Hugging Face API returned HTTP %d", resp.StatusCode)
	}
	var info RepoInfo
	if err := json.NewDecoder(io.LimitReader(resp.Body, 4<<20)).Decode(&info); err != nil {
		return RepoInfo{}, rl, statusErr(http.StatusBadGateway, "invalid Hugging Face API response")
	}
	return info, rl, nil
}

// CheckUpdates checks every local LoRA entry that has a Hugging Face repo reference against HF metadata.
// Zero outbound requests are made unless the caller explicitly invokes this method.
func (c *Client) CheckUpdates(ctx context.Context, entries []LocalEntry) UpdateCheckResponse {
	now := time.Now().UTC().Format(time.RFC3339)
	items := make([]UpdateItem, 0, len(entries))
	// Cache repo/ref lookups inside a single batch check (multiple subfolders can share a repo).
	type infoRes struct {
		info RepoInfo
		err  error
	}
	cache := make(map[string]infoRes)

	for _, e := range entries {
		if strings.TrimSpace(e.Repo) == "" {
			continue
		}
		trackRef := defaultTrackRef(e.TrackRef)
		if e.TrackRef == "" {
			trackRef = defaultTrackRef(e.Revision)
		}
		item := UpdateItem{
			Path:              e.Path,
			Dir:               e.Dir,
			Repo:              e.Repo,
			Subfolder:         e.Subfolder,
			TrackRef:          trackRef,
			CurrentSHA:        e.CommitSHA,
			CurrentWeightsSHA: e.WeightsSHA256,
			CheckedAt:         now,
		}
		// Read optional extra fields from MetaFile if present.
		var meta Meta
		if mb, err := os.ReadFile(filepath.Join(e.Path, MetaFile)); err == nil {
			_ = json.Unmarshal(mb, &meta)
		}
		if item.CurrentSHA == "" && isHexCommitSHA(meta.Revision) {
			item.CurrentSHA = strings.ToLower(meta.Revision)
		}
		if item.CurrentWeightsSHA == "" {
			item.CurrentWeightsSHA = meta.WeightsSHA256
		}
		key := strings.ToLower(e.Repo) + "@" + trackRef
		res, ok := cache[key]
		if !ok {
			info, _, err := c.FetchRepoInfo(ctx, e.Repo, trackRef)
			res = infoRes{info: info, err: err}
			cache[key] = res
		}
		if res.err != nil {
			item.Error = res.err.Error()
			items = append(items, item)
			continue
		}
		item.LatestSHA = res.info.SHA

		wRel := "adapter_model.safetensors"
		cRel := "adapter_config.json"
		if e.Subfolder != "" {
			wRel = e.Subfolder + "/" + wRel
			cRel = e.Subfolder + "/" + cRel
		}
		var remW, remC *RepoSibling
		for i := range res.info.Siblings {
			s := &res.info.Siblings[i]
			switch s.RFilename {
			case wRel:
				remW = s
			case cRel:
				remC = s
			}
		}

		if remW == nil && remC == nil {
			item.Error = fmt.Sprintf("LoRA files not found at %s (removed or renamed on Hugging Face)", trackRef)
			items = append(items, item)
			continue
		}

		var changed []string
		weightsExact, weightsSizeOnly, configExact, configSizeOnly := false, false, false, false
		if remW != nil && remW.LFS != nil && remW.LFS.SHA256 != "" {
			item.LatestWeightsSHA = remW.LFS.SHA256
			if item.CurrentWeightsSHA == "" {
				if sum, _, err := sha256LocalFile(e.Path, "adapter_model.safetensors"); err == nil {
					item.CurrentWeightsSHA = sum
				}
			}
			if item.CurrentWeightsSHA != "" {
				weightsExact = true
				if !strings.EqualFold(item.CurrentWeightsSHA, remW.LFS.SHA256) {
					changed = append(changed, "adapter_model.safetensors")
				}
			}
		} else if remW != nil && remW.BlobID != "" {
			if got, _, err := gitBlobSHA1LocalFile(e.Path, "adapter_model.safetensors", maxInlineWeightsBlobBytes); err == nil {
				weightsExact = true
				if !strings.EqualFold(got, remW.BlobID) {
					changed = append(changed, "adapter_model.safetensors")
				}
			} else if remW.Size > 0 {
				localWSize := meta.WeightsSize
				if localWSize <= 0 {
					if info, serr := os.Lstat(filepath.Join(e.Path, "adapter_model.safetensors")); serr == nil && info.Mode().IsRegular() {
						localWSize = info.Size()
					}
				}
				if localWSize > 0 {
					weightsSizeOnly = true
					if remW.Size != localWSize {
						changed = append(changed, "adapter_model.safetensors")
					}
				}
			}
		} else if remW != nil && remW.Size > 0 {
			localWSize := meta.WeightsSize
			if localWSize <= 0 {
				if info, err := os.Lstat(filepath.Join(e.Path, "adapter_model.safetensors")); err == nil && info.Mode().IsRegular() {
					localWSize = info.Size()
				}
			}
			if localWSize > 0 {
				weightsSizeOnly = true
				if remW.Size != localWSize {
					changed = append(changed, "adapter_model.safetensors")
				}
			}
		}

		if remC != nil {
			switch {
			case remC.LFS != nil && remC.LFS.SHA256 != "":
				localCSHA := meta.ConfigSHA256
				if localCSHA == "" {
					if sum, _, err := sha256LocalFile(e.Path, "adapter_config.json"); err == nil {
						localCSHA = sum
					}
				}
				if localCSHA != "" {
					configExact = true
					if !strings.EqualFold(localCSHA, remC.LFS.SHA256) {
						changed = append(changed, "adapter_config.json")
					}
				}
			case remC.BlobID != "":
				if got, _, err := gitBlobSHA1LocalFile(e.Path, "adapter_config.json", ConfigMaxBytes); err == nil {
					configExact = true
					if !strings.EqualFold(got, remC.BlobID) {
						changed = append(changed, "adapter_config.json")
					}
				}
			case remC.Size > 0:
				if info, err := os.Lstat(filepath.Join(e.Path, "adapter_config.json")); err == nil && info.Mode().IsRegular() {
					configSizeOnly = true
					if info.Size() != remC.Size {
						changed = append(changed, "adapter_config.json")
					}
				}
			}
		}

		sameCommit := item.CurrentSHA != "" && item.LatestSHA != "" && strings.EqualFold(item.CurrentSHA, item.LatestSHA)
		allExact := (weightsExact || configExact) &&
			(remW == nil || weightsExact) &&
			(remC == nil || configExact)
		switch {
		case len(changed) > 0:
			item.UpdateAvailable = true
			item.ChangedFiles = changed
		case sameCommit:
			// Exact same commit SHA: guaranteed up to date.
		case weightsSizeOnly || configSizeOnly:
			item.Unverified = true
			if item.CurrentSHA == "" {
				item.Note = "non-LFS file matched size only"
			} else {
				item.Note = "new commit, but non-LFS file size matches"
			}
		case allExact:
			item.UpdateAvailable = false
		case item.CurrentSHA != "" && item.LatestSHA != "" && !sameCommit:
			item.UpdateAvailable = true
			item.ChangedFiles = []string{fmt.Sprintf("commit %s → %s", shortSHA(item.CurrentSHA), shortSHA(item.LatestSHA))}
		default:
			item.Error = "no local checksum or revision metadata to compare"
		}
		items = append(items, item)
	}
	return UpdateCheckResponse{
		Items:     items,
		RateLimit: c.SnapshotRateLimit(),
		CheckedAt: now,
	}
}

func shortSHA(s string) string {
	if len(s) > 7 {
		return s[:7]
	}
	return s
}
