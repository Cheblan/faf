// Package memusage provides shared unified-memory telemetry, persistent
// per-profile snapshots, KvPagePool-exact estimation, and TrueColor ANSI bar
// rendering for both faf-webui and the faf TUI.
package memusage

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

const (
	GiB                    uint64 = 1 << 30
	MiB                    uint64 = 1 << 20
	DefaultRAMMarginGiB    uint64 = 8
	DefaultNgramCacheRows  int64  = 16777216
	KVPageSize             int64  = 256
	ProcMeminfoPath               = "/proc/meminfo"
	CacheFileName                 = ".memory-cache.json"
)

type HostMemory struct {
	TotalBytes     uint64 `json:"total_bytes"`
	AvailableBytes uint64 `json:"available_bytes"`
	FreeBytes      uint64 `json:"free_bytes"`
	CachedBytes    uint64 `json:"cached_bytes"`
	BuffersBytes   uint64 `json:"buffers_bytes"`
}

type EngineMemory struct {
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

type ProfileFileSizes struct {
	WeightsBytes uint64 `json:"weights_bytes,omitempty"`
	VisionBytes  uint64 `json:"vision_bytes,omitempty"`
	LoraBytes    uint64 `json:"lora_bytes,omitempty"`
	NgramBytes   uint64 `json:"ngram_bytes,omitempty"`
}

type Reply struct {
	Host              HostMemory                  `json:"host"`
	EngineRunning     bool                        `json:"engine_running"`
	Engine            *EngineMemory               `json:"engine"`
	FAFAccountedBytes uint64                      `json:"faf_accounted_bytes"`
	SystemOtherBytes  uint64                      `json:"system_other_bytes"`
	RAMMarginBytes    uint64                      `json:"ram_margin_bytes"`
	Snapshots         map[string]*EngineMemory    `json:"snapshots,omitempty"`
	FileSizes         map[string]ProfileFileSizes `json:"file_sizes,omitempty"`
}

type ArchSpec struct {
	NAttn          int
	W              int64
	QSAD           int64
	QSAKeysPerPage int64
	FixedPerSlot   uint64
	RabitqMtp      uint64
	Scratch        uint64
	NgramRowBytes  uint64
}

var ArchSpecs = map[string]ArchSpec{
	"mistral5": {NAttn: 8, W: 256, QSAD: 128, QSAKeysPerPage: 256, FixedPerSlot: 50 * MiB, RabitqMtp: 262 * MiB, Scratch: 24 * GiB / 10, NgramRowBytes: 0},
	"qwen4exp": {NAttn: 12, W: 512, QSAD: 128, QSAKeysPerPage: 64, FixedPerSlot: 160 * MiB, RabitqMtp: 500 * MiB, Scratch: 25 * GiB / 10, NgramRowBytes: 191},
	"qwen4moe": {NAttn: 10, W: 512, QSAD: 128, QSAKeysPerPage: 64, FixedPerSlot: 110 * MiB, RabitqMtp: 460 * MiB, Scratch: 22 * GiB / 10, NgramRowBytes: 159},
}

func ParseMeminfo(data string) HostMemory {
	var hm HostMemory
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

func ReadHostMemory() HostMemory {
	data, err := os.ReadFile(ProcMeminfoPath)
	if err != nil {
		return HostMemory{}
	}
	return ParseMeminfo(string(data))
}

func AccountedFAFBytes(e *EngineMemory) uint64 {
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

func ComputeReply(host HostMemory, running bool, eng *EngineMemory, fallbackMargin uint64) Reply {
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
	faf := AccountedFAFBytes(eng)
	sysOther := uint64(0)
	if used > faf {
		sysOther = used - faf
	}
	margin := fallbackMargin
	if eng != nil && eng.RAMMarginBytes > 0 {
		margin = eng.RAMMarginBytes
	}
	return Reply{
		Host:              host,
		EngineRunning:     running,
		Engine:            eng,
		FAFAccountedBytes: faf,
		SystemOtherBytes:  sysOther,
		RAMMarginBytes:    margin,
	}
}

func StructEqual(a, b *EngineMemory) bool {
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

func LoadCache(profDir string) map[string]*EngineMemory {
	out := map[string]*EngineMemory{}
	data, err := os.ReadFile(filepath.Join(profDir, CacheFileName))
	if err != nil {
		return out
	}
	var loaded map[string]*EngineMemory
	if json.Unmarshal(data, &loaded) == nil && loaded != nil {
		for k, v := range loaded {
			if v != nil && v.WeightsBytes > 0 {
				out[k] = v
			}
		}
	}
	return out
}

func SaveCache(profDir string, cache map[string]*EngineMemory) error {
	data, err := json.MarshalIndent(cache, "", "  ")
	if err != nil {
		return err
	}
	path := filepath.Join(profDir, CacheFileName)
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, data, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

func CleanSnapshot(eng *EngineMemory) EngineMemory {
	clean := *eng
	clean.PromptCacheRAMBytes = 0
	clean.PromptCacheSpareBytes = 0
	clean.PromptCacheRAMEntries = 0
	clean.MemAvailableBytes = 0
	return clean
}

func StatFileBytes(p string) uint64 {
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

func ExpandHome(p string) string {
	p = strings.TrimSpace(p)
	if p == "~" || strings.HasPrefix(p, "~/") {
		if home, err := os.UserHomeDir(); err == nil && home != "" {
			return filepath.Join(home, strings.TrimPrefix(p, "~"))
		}
	}
	return p
}

// LoraBF16Bytes estimates uploaded GPU bytes (BF16) by reading the safetensors JSON header.
func LoraBF16Bytes(path string) uint64 {
	raw := StatFileBytes(path)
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

func ResolveVisionBytes(visionVal, weightsVal string) uint64 {
	v := strings.TrimSpace(visionVal)
	low := strings.ToLower(v)
	if low == "" || low == "off" || low == "false" || low == "0" || low == "none" {
		return 0
	}
	if low == "on" || low == "true" || low == "1" {
		w := ExpandHome(weightsVal)
		if w == "" {
			return 0
		}
		dir := filepath.Dir(w)
		if b := StatFileBytes(filepath.Join(dir, "vision.faf")); b > 0 {
			return b
		}
		return StatFileBytes(filepath.Join(dir, "vision.strixw"))
	}
	return StatFileBytes(ExpandHome(v))
}

func FetchEngine(ctx context.Context, baseURL string, timeout time.Duration) *EngineMemory {
	baseURL = strings.TrimRight(strings.TrimSpace(baseURL), "/")
	if baseURL == "" {
		return nil
	}
	if timeout <= 0 {
		timeout = 1500 * time.Millisecond
	}
	reqCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, baseURL+"/memory", nil)
	if err != nil {
		return nil
	}
	client := &http.Client{Timeout: timeout, Transport: &http.Transport{DisableKeepAlives: true}}
	resp, err := client.Do(req)
	if err != nil {
		return nil
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return nil
	}
	var parsed EngineMemory
	if json.Unmarshal(body, &parsed) != nil {
		return nil
	}
	return &parsed
}

func align256(v uint64) uint64 { return (v + 255) &^ 255 }

func kv8Bytes(cap, w int64) uint64 {
	return uint64(cap*w)*2 + uint64((cap/32)*w)*4 + uint64(cap*(w/32))*4
}

func bf16zPlaneBytes(w int64) uint64 {
	return 16 + uint64(KVPageSize*w) + uint64(KVPageSize*w/2) + uint64(KVPageSize)*8 + 256*4
}

func KVPageBytes(arch, kvPrec string, useMtp bool) uint64 {
	sp, ok := ArchSpecs[arch]
	if !ok {
		return 0
	}
	kvMode := strings.ToLower(strings.TrimSpace(kvPrec))
	q8 := kvMode == "q8"
	bf16z := kvMode == "bf16z"
	const e uint64 = 2
	var cur uint64
	if q8 {
		sz := kv8Bytes(KVPageSize, sp.W)
		for i := 0; i < sp.NAttn; i++ {
			cur = align256(cur) + sz
		}
	} else if bf16z {
		sz := bf16zPlaneBytes(sp.W)
		for i := 0; i < sp.NAttn; i++ {
			cur = align256(cur) + sz
			cur = align256(cur) + sz
		}
	} else {
		sz := uint64(KVPageSize*sp.W) * e
		for i := 0; i < sp.NAttn; i++ {
			cur = align256(cur) + sz
			cur = align256(cur) + sz
		}
	}
	bkSz := uint64(sp.QSAKeysPerPage*sp.QSAD) * e
	for i := 0; i < sp.NAttn; i++ {
		cur = align256(cur) + bkSz
	}
	if useMtp {
		mtpKvSz := uint64(KVPageSize*sp.W) * e
		if bf16z && arch != "qwen4exp" {
			mtpKvSz = bf16zPlaneBytes(sp.W)
		}
		cur = align256(cur) + mtpKvSz
		cur = align256(cur) + mtpKvSz
		cur = align256(cur) + bkSz
	}
	return align256(cur)
}

func bf16zExtraBytes(arch string, pages uint64, useMtp bool) uint64 {
	sp, ok := ArchSpecs[arch]
	if !ok || pages == 0 {
		return 0
	}
	planes := uint64(sp.NAttn * 2)
	if useMtp && arch != "qwen4exp" {
		planes += 2
	}
	maxSlots := (pages*planes + 63) / 64
	if maxSlots < 16 {
		maxSlots = 16
	}
	rawSlab := maxSlots * uint64(KVPageSize*sp.W) * 2
	stageRows := uint64(65536)
	if arch == "mistral5" {
		stageRows = 262144
	}
	stageBuf := 2 * stageRows * uint64(sp.W) * 2
	return rawSlab + stageBuf
}

func EstimateKVBytes(arch, kvPrec string, poolTokens, slots int64, useMtp bool) uint64 {
	sp, ok := ArchSpecs[arch]
	if !ok || poolTokens <= 0 {
		return 0
	}
	pages := uint64((poolTokens + KVPageSize - 1) / KVPageSize)
	if slots < 1 {
		slots = 1
	}
	var extra uint64
	if strings.EqualFold(kvPrec, "bf16z") {
		extra = bf16zExtraBytes(arch, pages, useMtp)
	}
	return pages*KVPageBytes(arch, kvPrec, useMtp) + extra + uint64(slots)*sp.FixedPerSlot
}

func ScaleKVBytes(base uint64, arch, prevKv, nextKv string, prevPool, nextPool int64, prevMtp, nextMtp bool) uint64 {
	if base == 0 {
		return 0
	}
	est := float64(base)
	pPrev := KVPageBytes(arch, prevKv, prevMtp)
	pNext := KVPageBytes(arch, nextKv, nextMtp)
	if pPrev > 0 && pNext > 0 && pPrev != pNext {
		est *= float64(pNext) / float64(pPrev)
	} else if prevKv != "" && nextKv != "" && !strings.EqualFold(prevKv, nextKv) {
		ratio := func(k string) float64 {
			switch strings.ToLower(k) {
			case "q8":
				return 0.62
			case "bf16z":
				return 0.78
			default:
				return 1.0
			}
		}
		est *= ratio(nextKv) / ratio(prevKv)
	}
	if prevPool > 0 && nextPool > 0 && prevPool != nextPool {
		est *= float64(nextPool) / float64(prevPool)
	}
	if est < 0 {
		return 0
	}
	return uint64(math.Round(est))
}

func EstimateNgramRowCacheBytes(arch, rawRows string) uint64 {
	sp, ok := ArchSpecs[arch]
	if !ok || sp.NgramRowBytes == 0 {
		return 0
	}
	n := DefaultNgramCacheRows
	if s := strings.TrimSpace(rawRows); s != "" {
		parsed, err := strconv.ParseInt(s, 10, 64)
		if err != nil {
			return 0
		}
		n = parsed
	}
	if n <= 0 {
		return 0
	}
	return uint64(n) * sp.NgramRowBytes
}

func isEnabled(val string, fallback bool) bool {
	s := strings.TrimSpace(strings.ToLower(val))
	if s == "" {
		return fallback
	}
	return s != "off" && s != "false" && s != "0" && s != "none"
}

func parseInt64Or(s string, fallback int64) int64 {
	n, err := strconv.ParseInt(strings.TrimSpace(s), 10, 64)
	if err != nil {
		return fallback
	}
	return n
}

func effectivePoolTokens(slots, slotCap, totalCap int64) int64 {
	if totalCap > 0 {
		return totalCap
	}
	if slots > 0 && slotCap > 0 {
		return slots * slotCap
	}
	return 0
}

type Segment struct {
	ID    string
	Label string
	Bytes uint64
	RGB   string // "r;g;b" for TrueColor ANSI
}

type PreviewInput struct {
	ProfileName      string
	Arch             string
	WeightsBytes     uint64
	NgramBytes       uint64
	VisionBytes      uint64
	LoraBytes        uint64
	IsRunningProfile bool
	Eff              map[string]string
}

type BarModel struct {
	Mode            string // "live" | "loading" | "estimated" | "host"
	Total           uint64
	Used            uint64
	Free            uint64
	OverSubscribed  bool
	ScaleDenom      uint64
	Margin          uint64
	BelowMargin     bool
	LoadingBytes    uint64
	HasLoadingMark  bool
	Segments        []Segment
	Note            string
}

func BuildModel(rep Reply, preview *PreviewInput, idleSysBytes uint64) *BarModel {
	total := rep.Host.TotalBytes
	if total == 0 {
		return nil
	}
	var liveEng *EngineMemory
	if rep.EngineRunning && rep.Engine != nil {
		liveEng = rep.Engine
	}
	hostUsedNow := uint64(0)
	if total > rep.Host.AvailableBytes {
		hostUsedNow = total - rep.Host.AvailableBytes
	}
	isLoading := rep.EngineRunning && liveEng == nil
	sysOther := rep.SystemOtherBytes
	if isLoading {
		if idleSysBytes > 0 {
			sysOther = idleSysBytes
		} else {
			sysOther = min(hostUsedNow, 6*GiB)
		}
	}

	mode := "host"
	if liveEng != nil {
		mode = "live"
	} else if isLoading {
		mode = "loading"
	}
	var weights, kv, ngram, promptCache, rabitqMtp, lora, vision, otherGpu uint64
	ngramLabel := "N-gram"
	margin := rep.RAMMarginBytes
	note := ""

	if preview != nil {
		eff := preview.Eff
		arch := preview.Arch
		sp, hasSp := ArchSpecs[arch]
		sameRun := liveEng != nil && preview.IsRunningProfile
		var snap *EngineMemory
		if !sameRun && preview.ProfileName != "" && rep.Snapshots != nil {
			snap = rep.Snapshots[preview.ProfileName]
		}
		fs := ProfileFileSizes{WeightsBytes: preview.WeightsBytes, VisionBytes: preview.VisionBytes, LoraBytes: preview.LoraBytes, NgramBytes: preview.NgramBytes}
		if preview.ProfileName != "" && rep.FileSizes != nil {
			if cached, ok := rep.FileSizes[preview.ProfileName]; ok {
				if fs.WeightsBytes == 0 {
					fs.WeightsBytes = cached.WeightsBytes
				}
				if fs.VisionBytes == 0 {
					fs.VisionBytes = cached.VisionBytes
				}
				if fs.LoraBytes == 0 {
					fs.LoraBytes = cached.LoraBytes
				}
				if fs.NgramBytes == 0 {
					fs.NgramBytes = cached.NgramBytes
				}
			}
		}
		if mStr := strings.TrimSpace(eff["prompt-cache-ram-margin-gib"]); mStr != "" {
			if m, err := strconv.ParseUint(mStr, 10, 64); err == nil {
				margin = m * GiB
			}
		}
		defKv := "bf16"
		defSlots, defCap, defTotal := int64(4), int64(262144), int64(0)
		if sameRun {
			if liveEng.KVCache != "" {
				defKv = liveEng.KVCache
			}
			defSlots, defCap, defTotal = liveEng.Slots, liveEng.Capacity, liveEng.TotalCapacity
		} else if snap != nil {
			if snap.KVCache != "" {
				defKv = snap.KVCache
			}
			defSlots, defCap, defTotal = snap.Slots, snap.Capacity, snap.TotalCapacity
		}
		nextKv := strings.ToLower(strings.TrimSpace(eff["kv-cache"]))
		if nextKv == "" {
			nextKv = defKv
		}
		nextSlots := parseInt64Or(eff["total-slots"], defSlots)
		nextCap := parseInt64Or(eff["slot-capacity"], defCap)
		nextTotal := parseInt64Or(eff["total-capacity"], defTotal)
		nextPool := effectivePoolTokens(nextSlots, nextCap, nextTotal)
		nextMtp := isEnabled(eff["mtp"], true)
		nextNgramOn := strings.EqualFold(strings.TrimSpace(eff["ngram-in-ram"]), "on")
		nextLoraOn := isEnabled(eff["lora"], false)
		nextVisionOn := isEnabled(eff["vision"], false)

		if sameRun {
			weights = liveEng.WeightsBytes
			kv = liveEng.KVBytes
			ngram = liveEng.NgramRowCacheBytes
			if liveEng.NgramInRAM {
				ngram += liveEng.NgramBytes
			} else if ngram > 0 {
				ngramLabel = "N-gram cache"
			}
			promptCache = liveEng.PromptCacheRAMBytes + liveEng.PromptCacheSpareBytes
			rabitqMtp = liveEng.RabitqMtpBytes
			lora = liveEng.LoraBytes + liveEng.LoraScratchBytes
			vision = liveEng.VisionBytes
			otherGpu = liveEng.OtherGPUBytes

			prevPool := effectivePoolTokens(liveEng.Slots, liveEng.Capacity, liveEng.TotalCapacity)
			estKv := ScaleKVBytes(kv, arch, liveEng.KVCache, nextKv, prevPool, nextPool, true, nextMtp)
			if diffAbs(estKv, kv) >= 64*MiB {
				kv = estKv
				mode = "estimated"
			}
			if arch != "mistral5" && nextNgramOn != liveEng.NgramInRAM {
				if nextNgramOn {
					known := liveEng.NgramBytes
					if known == 0 {
						known = fs.NgramBytes
					}
					ngram = known
					ngramLabel = "N-gram"
				} else {
					ngram = EstimateNgramRowCacheBytes(arch, eff["ngram-cache-rows"])
					ngramLabel = "N-gram cache"
				}
				mode = "estimated"
			} else if arch != "mistral5" && !nextNgramOn && !liveEng.NgramInRAM && strings.TrimSpace(eff["ngram-cache-rows"]) != "" {
				est := EstimateNgramRowCacheBytes(arch, eff["ngram-cache-rows"])
				if diffAbs(est, ngram) >= 64*MiB {
					ngram = est
					ngramLabel = "N-gram cache"
					mode = "estimated"
				}
			}
			if strings.EqualFold(strings.TrimSpace(eff["prompt-cache"]), "off") && promptCache > 0 {
				promptCache = 0
				mode = "estimated"
			}
			if !nextLoraOn && lora > 0 {
				lora = 0
				mode = "estimated"
			}
			if !nextVisionOn && vision > 0 {
				vision = 0
				mode = "estimated"
			}
		} else if snap != nil {
			if isLoading {
				mode = "loading"
			} else {
				mode = "estimated"
			}
			weights = fs.WeightsBytes
			if weights == 0 {
				weights = snap.WeightsBytes
			}
			snapPool := effectivePoolTokens(snap.Slots, snap.Capacity, snap.TotalCapacity)
			kv = ScaleKVBytes(snap.KVBytes, arch, snap.KVCache, nextKv, snapPool, nextPool, true, nextMtp)
			if arch != "mistral5" {
				if nextNgramOn {
					ngram = fs.NgramBytes
					if ngram == 0 {
						ngram = snap.NgramBytes
					}
					ngramLabel = "N-gram"
				} else {
					ngram = EstimateNgramRowCacheBytes(arch, eff["ngram-cache-rows"])
					ngramLabel = "N-gram cache"
				}
			}
			rabitqMtp = snap.RabitqMtpBytes
			if rabitqMtp == 0 && nextMtp && hasSp {
				rabitqMtp = sp.RabitqMtp
			}
			if nextLoraOn {
				if snap.LoraBytes > 0 {
					lora = snap.LoraBytes + snap.LoraScratchBytes
				} else {
					lora = fs.LoraBytes
				}
			}
			if nextVisionOn {
				if snap.VisionBytes > 0 {
					vision = snap.VisionBytes
				} else {
					vision = fs.VisionBytes
				}
			}
			otherGpu = snap.OtherGPUBytes
			if otherGpu == 0 && hasSp {
				otherGpu = sp.Scratch
			}
		} else {
			if isLoading {
				mode = "loading"
			} else {
				mode = "estimated"
			}
			weights = fs.WeightsBytes
			if hasSp && nextPool > 0 {
				kv = EstimateKVBytes(arch, nextKv, nextPool, nextSlots, nextMtp)
			}
			if arch != "mistral5" {
				if nextNgramOn {
					ngram = fs.NgramBytes
					ngramLabel = "N-gram"
				} else {
					ngram = EstimateNgramRowCacheBytes(arch, eff["ngram-cache-rows"])
					ngramLabel = "N-gram cache"
				}
			}
			if hasSp && nextMtp {
				rabitqMtp = sp.RabitqMtp
			}
			if nextLoraOn {
				lora = fs.LoraBytes
			}
			if nextVisionOn {
				vision = fs.VisionBytes
			}
			if hasSp {
				otherGpu = sp.Scratch
			}
		}
	} else if isLoading && len(rep.Snapshots) > 0 {
		for _, snap := range rep.Snapshots {
			if snap == nil {
				continue
			}
			weights = snap.WeightsBytes
			kv = snap.KVBytes
			if snap.NgramInRAM {
				ngram = snap.NgramBytes
			} else {
				ngram = snap.NgramRowCacheBytes
				ngramLabel = "N-gram cache"
			}
			rabitqMtp = snap.RabitqMtpBytes
			lora = snap.LoraBytes + snap.LoraScratchBytes
			vision = snap.VisionBytes
			otherGpu = snap.OtherGPUBytes
			break
		}
	} else if liveEng != nil {
		weights = liveEng.WeightsBytes
		kv = liveEng.KVBytes
		if liveEng.NgramInRAM {
			ngram = liveEng.NgramBytes
		} else {
			ngram = liveEng.NgramRowCacheBytes
			ngramLabel = "N-gram cache"
		}
		promptCache = liveEng.PromptCacheRAMBytes + liveEng.PromptCacheSpareBytes
		rabitqMtp = liveEng.RabitqMtpBytes
		lora = liveEng.LoraBytes + liveEng.LoraScratchBytes
		vision = liveEng.VisionBytes
		otherGpu = liveEng.OtherGPUBytes
	}

	fafTotal := weights + kv + ngram + promptCache + rabitqMtp + lora + vision + otherGpu
	used := fafTotal + sysOther
	sysLabel := "System"
	if isLoading && fafTotal == 0 {
		used = hostUsedNow
		sysOther = hostUsedNow
		sysLabel = "In use"
	}
	over := used > total
	free := uint64(0)
	if total > used {
		free = total - used
	}
	denom := total
	if over {
		denom = used
	}
	if isLoading {
		note = fmt.Sprintf("In RAM: %s of ~%s (incl. system)", FmtBytes(hostUsedNow), FmtBytes(used))
	}

	all := []Segment{
		{ID: "weights", Label: "Weights", Bytes: weights, RGB: "238;119;152"},
		{ID: "kv", Label: "KV/State", Bytes: kv, RGB: "224;184;240"},
		{ID: "ngram", Label: ngramLabel, Bytes: ngram, RGB: "94;212;212"},
		{ID: "prompt_cache", Label: "Cache", Bytes: promptCache, RGB: "109;213;140"},
		{ID: "rabitq", Label: "MTP/RQ", Bytes: rabitqMtp, RGB: "168;196;245"},
		{ID: "lora", Label: "LoRA", Bytes: lora, RGB: "242;191;104"},
		{ID: "vision", Label: "Vision", Bytes: vision, RGB: "232;184;154"},
		{ID: "other_gpu", Label: "Scratch", Bytes: otherGpu, RGB: "182;194;255"},
		{ID: "system", Label: sysLabel, Bytes: sysOther, RGB: "110;112;130"},
	}
	segs := make([]Segment, 0, len(all))
	for _, s := range all {
		if s.Bytes > 0 {
			segs = append(segs, s)
		}
	}
	return &BarModel{
		Mode:           mode,
		Total:          total,
		Used:           used,
		Free:           free,
		OverSubscribed: over,
		ScaleDenom:     denom,
		Margin:         margin,
		BelowMargin:    margin > 0 && free < margin,
		LoadingBytes:   min(hostUsedNow, denom),
		HasLoadingMark: isLoading && fafTotal > 0,
		Segments:       segs,
		Note:           note,
	}
}

func diffAbs(a, b uint64) uint64 {
	if a > b {
		return a - b
	}
	return b - a
}

func FmtBytes(bytes uint64) string {
	if bytes >= GiB {
		return fmt.Sprintf("%.1fG", float64(bytes)/float64(GiB))
	}
	if bytes >= MiB {
		return fmt.Sprintf("%.0fM", float64(bytes)/float64(MiB))
	}
	if bytes == 0 {
		return "0M"
	}
	if bytes < MiB/10 {
		return "<0.1M"
	}
	return fmt.Sprintf("%.1fM", float64(bytes)/float64(MiB))
}

func ansiWrap(color bool, code, s string) string {
	if !color || code == "" {
		return s
	}
	return "\x1b[" + code + "m" + s + "\x1b[0m"
}

// RenderBarLines renders the compact 3-line TrueColor ANSI memory breakdown bar for the TUI.
func RenderBarLines(m *BarModel, cols int, color bool) []string {
	if m == nil || m.Total == 0 {
		return nil
	}
	barW := cols - 4
	if barW < 16 {
		barW = 16
	}
	if barW > 110 {
		barW = 110
	}

	badge := ""
	switch m.Mode {
	case "live":
		badge = ansiWrap(color, "1;38;2;109;213;140", "[Live]")
	case "estimated":
		badge = ansiWrap(color, "1;38;2;242;191;104", "[Estimated usage]")
	case "loading":
		badge = ansiWrap(color, "1;38;2;168;196;245", "[Loading]")
	}
	freeColor := "90"
	if m.BelowMargin {
		freeColor = "38;2;242;191;104"
	}
	usedStr := FmtBytes(m.Used)
	if m.OverSubscribed {
		usedStr = ansiWrap(color, "1;38;2;245;154;168", usedStr)
	} else {
		usedStr = ansiWrap(color, "1", usedStr)
	}
	freePart := ansiWrap(color, freeColor, FmtBytes(m.Free)+" free")
	if m.OverSubscribed {
		freePart = ansiWrap(color, "1;38;2;245;154;168", "over "+FmtBytes(m.Used-m.Total))
	}
	title := ansiWrap(color, "1", "Unified memory")
	if badge != "" {
		title += " " + badge
	}
	summary := fmt.Sprintf("%s / %s · %s", usedStr, FmtBytes(m.Total), freePart)
	hdr := "  " + title + "   " + summary

	// Build cell-by-cell segment RGB map across barW columns.
	cellRGB := make([]string, barW)
	cursor := 0
	for _, seg := range m.Segments {
		if seg.Bytes == 0 {
			continue
		}
		w := int(math.Round(float64(seg.Bytes) / float64(m.ScaleDenom) * float64(barW)))
		if w == 0 && float64(seg.Bytes)/float64(m.ScaleDenom) > 0.008 {
			w = 1
		}
		for i := 0; i < w && cursor < barW; i++ {
			cellRGB[cursor] = seg.RGB
			cursor++
		}
	}
	marginIdx := -1
	if m.Margin > 0 && m.Margin < m.Total {
		marginIdx = int(math.Round(float64(m.Total-m.Margin) / float64(m.ScaleDenom) * float64(barW)))
		if marginIdx < 0 {
			marginIdx = 0
		}
		if marginIdx >= barW {
			marginIdx = barW - 1
		}
	}
	loadIdx := -1
	if m.HasLoadingMark {
		loadIdx = int(math.Round(float64(m.LoadingBytes) / float64(m.ScaleDenom) * float64(barW)))
		if loadIdx < 0 {
			loadIdx = 0
		}
		if loadIdx >= barW {
			loadIdx = barW - 1
		}
	}

	var bar strings.Builder
	bar.WriteString("  ")
	for i := 0; i < barW; i++ {
		if i == loadIdx {
			bar.WriteString(ansiWrap(color, "1;38;2;236;238;245", "┃"))
			continue
		}
		if i == marginIdx {
			mc := "38;2;236;238;245"
			if m.BelowMargin {
				mc = "1;38;2;242;191;104"
			}
			bar.WriteString(ansiWrap(color, mc, "┆"))
			continue
		}
		rgb := cellRGB[i]
		if rgb == "" {
			bar.WriteString(ansiWrap(color, "38;2;47;48;60", "█"))
			continue
		}
		ch := "█"
		if loadIdx >= 0 && i > loadIdx {
			ch = "▒"
		}
		bar.WriteString(ansiWrap(color, "38;2;"+rgb, ch))
	}

	// Build compact single-line legend (wraps cleanly if narrow).
	var parts []string
	for _, seg := range m.Segments {
		dot := ansiWrap(color, "38;2;"+seg.RGB, "●")
		parts = append(parts, fmt.Sprintf("%s %s %s", dot, seg.Label, FmtBytes(seg.Bytes)))
	}
	parts = append(parts, fmt.Sprintf("%s Free %s", ansiWrap(color, "38;2;70;72;86", "●"), FmtBytes(m.Free)))
	if m.Margin > 0 {
		parts = append(parts, fmt.Sprintf("%s margin %s", ansiWrap(color, freeColor, "┆"), FmtBytes(m.Margin)))
	}
	legend := "  " + strings.Join(parts, "  ")
	lines := []string{hdr, bar.String(), legend}
	if m.Note != "" {
		lines = append(lines, "  "+ansiWrap(color, "90", m.Note))
	}
	return lines
}
