package main

import (
	"encoding/binary"
	"encoding/json"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

const (
	giB                 uint64 = 1 << 30
	defaultRAMMarginGiB uint64 = 8
	procMeminfoPath            = "/proc/meminfo"
	memoryCacheFile            = ".memory-cache.json"
)

type hostMemory struct {
	TotalBytes     uint64 `json:"total_bytes"`
	AvailableBytes uint64 `json:"available_bytes"`
	FreeBytes      uint64 `json:"free_bytes"`
	CachedBytes    uint64 `json:"cached_bytes"`
	BuffersBytes   uint64 `json:"buffers_bytes"`
}

type engineMemory struct {
	WeightsBytes          uint64 `json:"weights_bytes"`
	KVBytes               uint64 `json:"kv_bytes"`
	NgramBytes            uint64 `json:"ngram_bytes"`
	NgramInRAM            bool   `json:"ngram_in_ram"`
	NgramRowCacheBytes    uint64 `json:"ngram_row_cache_bytes"`
	LoraBytes             uint64 `json:"lora_bytes"`
	LoraScratchBytes      uint64 `json:"lora_scratch_bytes"`
	RabitqMtpBytes        uint64 `json:"rabitq_mtp_bytes"`
	VisionBytes           uint64 `json:"vision_bytes"`
	OtherGPUBytes         uint64 `json:"other_gpu_bytes"`
	GPUTotalBytes         uint64 `json:"gpu_total_bytes"`
	PromptCacheRAMBytes   uint64 `json:"prompt_cache_ram_bytes"`
	PromptCacheSpareBytes uint64 `json:"prompt_cache_spare_bytes"`
	PromptCacheRAMEntries int64  `json:"prompt_cache_ram_entries"`
	PromptCacheDiskBytes  uint64 `json:"prompt_cache_disk_bytes"`
	PromptCacheDiskEnts   int64  `json:"prompt_cache_disk_entries"`
	RAMMarginBytes        uint64 `json:"ram_margin_bytes"`
	MemAvailableBytes     uint64 `json:"mem_available_bytes"`
	SlotBytes             uint64 `json:"slot_bytes"`
	Slots                 int64  `json:"slots"`
	Capacity              int64  `json:"capacity"`
	TotalCapacity         int64  `json:"total_capacity"`
	KVCache               string `json:"kv_cache"`
	SparesOff             bool   `json:"spares_off"`
	RAMTierOff            bool   `json:"ram_tier_off"`
}

type profileFileSizes struct {
	VisionBytes uint64 `json:"vision_bytes,omitempty"`
	LoraBytes   uint64 `json:"lora_bytes,omitempty"`
	NgramBytes  uint64 `json:"ngram_bytes,omitempty"`
}

type memoryReply struct {
	Host              hostMemory                  `json:"host"`
	EngineRunning     bool                        `json:"engine_running"`
	Engine            *engineMemory               `json:"engine"`
	FAFAccountedBytes uint64                      `json:"faf_accounted_bytes"`
	SystemOtherBytes  uint64                      `json:"system_other_bytes"`
	RAMMarginBytes    uint64                      `json:"ram_margin_bytes"`
	Snapshots         map[string]*engineMemory    `json:"snapshots,omitempty"`
	FileSizes         map[string]profileFileSizes `json:"file_sizes,omitempty"`
}

func parseMeminfo(data string) hostMemory {
	var hm hostMemory
	for _, line := range strings.Split(data, "\n") {
		key, rest, ok := strings.Cut(line, ":")
		if !ok {
			continue
		}
		fields := strings.Fields(rest)
		if len(fields) == 0 {
			continue
		}
		v, err := strconv.ParseUint(fields[0], 10, 64)
		if err != nil {
			continue
		}
		// /proc/meminfo reports KiB when suffixed with kB (standard Linux kernel unit).
		bytes := v
		if len(fields) < 2 || strings.EqualFold(fields[1], "kB") {
			bytes = v * 1024
		}
		switch strings.TrimSpace(key) {
		case "MemTotal":
			hm.TotalBytes = bytes
		case "MemAvailable":
			hm.AvailableBytes = bytes
		case "MemFree":
			hm.FreeBytes = bytes
		case "Cached":
			hm.CachedBytes = bytes
		case "Buffers":
			hm.BuffersBytes = bytes
		}
	}
	return hm
}

func readHostMemory() hostMemory {
	data, err := os.ReadFile(procMeminfoPath)
	if err != nil {
		return hostMemory{}
	}
	return parseMeminfo(string(data))
}

func accountedFAFBytes(e *engineMemory) uint64 {
	if e == nil {
		return 0
	}
	total := e.WeightsBytes + e.KVBytes + e.NgramRowCacheBytes +
		e.LoraBytes + e.LoraScratchBytes + e.RabitqMtpBytes +
		e.VisionBytes + e.OtherGPUBytes +
		e.PromptCacheRAMBytes + e.PromptCacheSpareBytes
	if e.NgramInRAM {
		total += e.NgramBytes
	}
	return total
}

func computeMemoryReply(host hostMemory, running bool, eng *engineMemory, fallbackMargin uint64) memoryReply {
	if host.AvailableBytes == 0 && eng != nil && eng.MemAvailableBytes > 0 {
		host.AvailableBytes = eng.MemAvailableBytes
	}
	if host.AvailableBytes > host.TotalBytes && host.TotalBytes > 0 {
		host.AvailableBytes = host.TotalBytes
	}
	used := uint64(0)
	if host.TotalBytes > host.AvailableBytes {
		used = host.TotalBytes - host.AvailableBytes
	}
	faf := accountedFAFBytes(eng)
	sysOther := uint64(0)
	if used > faf {
		sysOther = used - faf
	}
	margin := fallbackMargin
	if eng != nil && eng.RAMMarginBytes > 0 {
		margin = eng.RAMMarginBytes
	}
	return memoryReply{
		Host:              host,
		EngineRunning:     running,
		Engine:            eng,
		FAFAccountedBytes: faf,
		SystemOtherBytes:  sysOther,
		RAMMarginBytes:    margin,
	}
}

func (a *app) memoryCachePath() string {
	return filepath.Join(a.dir, memoryCacheFile)
}

func (a *app) loadMemoryCacheLocked() {
	if a.memLoaded {
		return
	}
	a.memLoaded = true
	a.memCache = map[string]*engineMemory{}
	data, err := os.ReadFile(a.memoryCachePath())
	if err != nil {
		return
	}
	var loaded map[string]*engineMemory
	if json.Unmarshal(data, &loaded) == nil && loaded != nil {
		for k, v := range loaded {
			if v != nil && v.WeightsBytes > 0 {
				a.memCache[k] = v
			}
		}
	}
}

func memoryStructEqual(a, b *engineMemory) bool {
	if a == nil || b == nil {
		return a == b
	}
	return a.WeightsBytes == b.WeightsBytes &&
		a.KVBytes == b.KVBytes &&
		a.NgramBytes == b.NgramBytes &&
		a.NgramInRAM == b.NgramInRAM &&
		a.NgramRowCacheBytes == b.NgramRowCacheBytes &&
		a.LoraBytes == b.LoraBytes &&
		a.LoraScratchBytes == b.LoraScratchBytes &&
		a.RabitqMtpBytes == b.RabitqMtpBytes &&
		a.VisionBytes == b.VisionBytes &&
		a.OtherGPUBytes == b.OtherGPUBytes &&
		a.Slots == b.Slots &&
		a.Capacity == b.Capacity &&
		a.TotalCapacity == b.TotalCapacity &&
		a.KVCache == b.KVCache
}

func (a *app) recordMemorySnapshot(profile string, eng *engineMemory) {
	if profile == "" || eng == nil || eng.WeightsBytes == 0 {
		return
	}
	// Strip ephemeral runtime counters so the cached snapshot reflects steady static allocations.
	clean := *eng
	clean.PromptCacheRAMBytes = 0
	clean.PromptCacheSpareBytes = 0
	clean.PromptCacheRAMEntries = 0
	clean.MemAvailableBytes = 0

	a.memMu.Lock()
	a.loadMemoryCacheLocked()
	if memoryStructEqual(a.memCache[profile], &clean) {
		a.memMu.Unlock()
		return
	}
	a.memCache[profile] = &clean
	data, err := json.MarshalIndent(a.memCache, "", "  ")
	path := a.memoryCachePath()
	a.memMu.Unlock()
	if err == nil {
		tmp := path + ".tmp"
		if os.WriteFile(tmp, data, 0o644) == nil {
			_ = os.Rename(tmp, path)
		}
	}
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

func statFileBytes(p string) uint64 {
	p = strings.TrimSpace(p)
	if p == "" || strings.EqualFold(p, "off") || strings.EqualFold(p, "none") {
		return 0
	}
	st, err := os.Stat(p)
	if err != nil || st.IsDir() || st.Size() <= 0 {
		return 0
	}
	return uint64(st.Size())
}

// loraBF16Bytes estimates uploaded GPU bytes (BF16) by reading the safetensors JSON header.
// FP32 tensors are halved when cast to BF16 during upload.
func loraBF16Bytes(path string) uint64 {
	raw := statFileBytes(path)
	if raw == 0 {
		return 0
	}
	f, err := os.Open(path)
	if err != nil {
		return raw
	}
	defer f.Close()
	var hdrLen uint64
	if err := binary.Read(f, binary.LittleEndian, &hdrLen); err != nil || hdrLen == 0 || hdrLen > (16<<20) {
		return raw
	}
	hdr := make([]byte, hdrLen)
	if _, err := io.ReadFull(f, hdr); err != nil {
		return raw
	}
	var meta map[string]json.RawMessage
	if err := json.Unmarshal(hdr, &meta); err != nil {
		return raw
	}
	var total uint64
	for k, v := range meta {
		if k == "__metadata__" {
			continue
		}
		var info struct {
			Dtype       string  `json:"dtype"`
			DataOffsets []int64 `json:"data_offsets"`
		}
		if json.Unmarshal(v, &info) != nil || len(info.DataOffsets) != 2 || info.DataOffsets[1] <= info.DataOffsets[0] {
			continue
		}
		sz := uint64(info.DataOffsets[1] - info.DataOffsets[0])
		switch strings.ToUpper(info.Dtype) {
		case "F32":
			sz /= 2
		case "F64":
			sz /= 4
		}
		total += sz
	}
	if total == 0 {
		return raw
	}
	return total
}

func resolveVisionBytes(vals map[string]string) uint64 {
	v := strings.TrimSpace(vals["vision"])
	low := strings.ToLower(v)
	if low == "" || low == "off" || low == "false" || low == "0" || low == "none" {
		return 0
	}
	if low == "on" || low == "true" || low == "1" {
		w := strings.TrimSpace(vals["weights"])
		if w == "" {
			return 0
		}
		dir := filepath.Dir(w)
		if b := statFileBytes(filepath.Join(dir, "vision.faf")); b > 0 {
			return b
		}
		return statFileBytes(filepath.Join(dir, "vision.strixw"))
	}
	return statFileBytes(v)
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
		fs.VisionBytes = resolveVisionBytes(vals)
		if loraDir := strings.TrimSpace(vals["lora"]); loraDir != "" && !strings.EqualFold(loraDir, "off") {
			fs.LoraBytes = loraBF16Bytes(filepath.Join(loraDir, "adapter_model.safetensors"))
		}
		if ngramPath := expandHomePath(vals["ngram"]); ngramPath != "" {
			fs.NgramBytes = statFileBytes(ngramPath)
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
	host := readHostMemory()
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
