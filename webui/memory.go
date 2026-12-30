package main

import (
	"encoding/json"
	"net/http"
	"os"
	"strconv"
	"strings"
)

const (
	giB                  uint64 = 1 << 30
	defaultRAMMarginGiB  uint64 = 8
	procMeminfoPath             = "/proc/meminfo"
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

type memoryReply struct {
	Host              hostMemory    `json:"host"`
	EngineRunning     bool          `json:"engine_running"`
	Engine            *engineMemory `json:"engine"`
	FAFAccountedBytes uint64        `json:"faf_accounted_bytes"`
	SystemOtherBytes  uint64        `json:"system_other_bytes"`
	RAMMarginBytes    uint64        `json:"ram_margin_bytes"`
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
				}
			}
		}
	}
	return computeMemoryReply(host, running, eng, margin)
}
