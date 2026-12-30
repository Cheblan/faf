package main

import (
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"faf/webui/internal/memusage"
)

const (
	giB                 = memusage.GiB
	defaultRAMMarginGiB = memusage.DefaultRAMMarginGiB
)

type (
	hostMemory       = memusage.HostMemory
	engineMemory     = memusage.EngineMemory
	profileFileSizes = memusage.ProfileFileSizes
	memoryReply      = memusage.Reply
)

var (
	parseMeminfo       = memusage.ParseMeminfo
	computeMemoryReply = memusage.ComputeReply
)

func (a *app) loadMemoryCacheLocked() {
	if a.memLoaded {
		return
	}
	a.memLoaded = true
	a.memCache = memusage.LoadCache(a.dir)
}

func (a *app) recordMemorySnapshot(profile string, eng *engineMemory) {
	if profile == "" || eng == nil || eng.WeightsBytes == 0 {
		return
	}
	clean := memusage.CleanSnapshot(eng)
	a.memMu.Lock()
	a.loadMemoryCacheLocked()
	if memusage.StructEqual(a.memCache[profile], &clean) {
		a.memMu.Unlock()
		return
	}
	a.memCache[profile] = &clean
	cp := make(map[string]*engineMemory, len(a.memCache))
	for k, v := range a.memCache {
		c := *v
		cp[k] = &c
	}
	a.memMu.Unlock()
	_ = memusage.SaveCache(a.dir, cp)
}

func (a *app) getMemorySnapshots() map[string]*engineMemory {
	a.memMu.Lock()
	defer a.memMu.Unlock()
	a.loadMemoryCacheLocked()
	if len(a.memCache) == 0 {
		return nil
	}
	out := make(map[string]*engineMemory, len(a.memCache))
	for k, v := range a.memCache {
		cp := *v
		out[k] = &cp
	}
	return out
}

func (a *app) profileFileSizesAll() map[string]profileFileSizes {
	entries, err := os.ReadDir(a.dir)
	if err != nil {
		return nil
	}
	_, aliases := a.meta()
	out := map[string]profileFileSizes{}
	for _, ent := range entries {
		name := ent.Name()
		if ent.IsDir() || !strings.HasSuffix(name, ".conf") || strings.HasPrefix(name, ".") {
			continue
		}
		pname := strings.TrimSuffix(name, ".conf")
		data, err := a.read(pname)
		if err != nil {
			continue
		}
		vals := parseConf(string(data), aliases)
		var fs profileFileSizes
		fs.VisionBytes = memusage.ResolveVisionBytes(vals["vision"], vals["weights"])
		if loraDir := strings.TrimSpace(vals["lora"]); loraDir != "" && !strings.EqualFold(loraDir, "off") {
			fs.LoraBytes = memusage.LoraBF16Bytes(filepath.Join(memusage.ExpandHome(loraDir), "adapter_model.safetensors"))
		}
		if ngramPath := expandHomePath(vals["ngram"]); ngramPath != "" {
			fs.NgramBytes = memusage.StatFileBytes(ngramPath)
		}
		if fs.VisionBytes > 0 || fs.LoraBytes > 0 || fs.NgramBytes > 0 {
			out[pname] = fs
		}
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

func (a *app) profileRAMMarginBytes() uint64 {
	name := a.active()
	if name == "" {
		return defaultRAMMarginGiB * giB
	}
	data, err := a.read(name)
	if err != nil {
		return defaultRAMMarginGiB * giB
	}
	_, aliases := a.meta()
	values := parseConf(string(data), aliases)
	raw := strings.TrimSpace(values["prompt-cache-ram-margin-gib"])
	if raw == "" {
		return defaultRAMMarginGiB * giB
	}
	n, err := strconv.ParseUint(raw, 10, 64)
	if err != nil {
		return defaultRAMMarginGiB * giB
	}
	return n * giB
}

func (a *app) memory() memoryReply {
	host := memusage.ReadHostMemory()
	margin := a.profileRAMMarginBytes()
	running := false
	var eng *engineMemory
	if c, err := a.rt.inspect(); err == nil && c.running() {
		running = true
		if addr := a.engineAddress(); addr != "" {
			if code, body, err := getFromEngine(addr, "/memory"); err == nil && code == http.StatusOK {
				var parsed engineMemory
				if json.Unmarshal(body, &parsed) == nil {
					eng = &parsed
					a.recordMemorySnapshot(a.active(), eng)
				}
			}
		}
	}
	rep := computeMemoryReply(host, running, eng, margin)
	rep.Snapshots = a.getMemorySnapshots()
	rep.FileSizes = a.profileFileSizesAll()
	return rep
}
