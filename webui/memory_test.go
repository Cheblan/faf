package main

import "testing"

func TestParseMeminfo(t *testing.T) {
	sample := `MemTotal:       131072000 kB
MemFree:         20000000 kB
MemAvailable:    41943040 kB
Buffers:           512000 kB
Cached:          12000000 kB
SwapTotal:              0 kB
`
	hm := parseMeminfo(sample)
	if hm.TotalBytes != 131072000*1024 {
		t.Fatalf("TotalBytes = %d, want %d", hm.TotalBytes, uint64(131072000)*1024)
	}
	if hm.AvailableBytes != 41943040*1024 {
		t.Fatalf("AvailableBytes = %d, want %d", hm.AvailableBytes, uint64(41943040)*1024)
	}
	if hm.FreeBytes != 20000000*1024 {
		t.Fatalf("FreeBytes = %d, want %d", hm.FreeBytes, uint64(20000000)*1024)
	}
	if hm.CachedBytes != 12000000*1024 || hm.BuffersBytes != 512000*1024 {
		t.Fatalf("unexpected cache/buffers: %+v", hm)
	}
}

func TestComputeMemoryReplyRunning(t *testing.T) {
	host := hostMemory{TotalBytes: 128 * giB, AvailableBytes: 32 * giB}
	eng := &engineMemory{
		WeightsBytes:          60 * giB,
		KVBytes:               8 * giB,
		NgramBytes:            12 * giB,
		NgramInRAM:            true,
		NgramRowCacheBytes:    0,
		LoraBytes:             1 * giB,
		RabitqMtpBytes:        1 * giB,
		OtherGPUBytes:         2 * giB,
		PromptCacheRAMBytes:   4 * giB,
		PromptCacheSpareBytes: 1 * giB,
		RAMMarginBytes:        10 * giB,
	}
	rep := computeMemoryReply(host, true, eng, 8*giB)
	wantFAF := uint64(89) * giB
	if rep.FAFAccountedBytes != wantFAF {
		t.Fatalf("FAFAccountedBytes = %d, want %d", rep.FAFAccountedBytes, wantFAF)
	}
	// Used = 128 - 32 = 96 GiB -> SystemOther = 96 - 89 = 7 GiB.
	if rep.SystemOtherBytes != 7*giB {
		t.Fatalf("SystemOtherBytes = %d, want %d", rep.SystemOtherBytes, 7*giB)
	}
	if rep.RAMMarginBytes != 10*giB {
		t.Fatalf("RAMMarginBytes = %d, want %d", rep.RAMMarginBytes, 10*giB)
	}
}

func TestComputeMemoryReplyNgramNotInRAMAndClampsSystem(t *testing.T) {
	host := hostMemory{TotalBytes: 64 * giB, AvailableBytes: 30 * giB}
	eng := &engineMemory{
		WeightsBytes:       30 * giB,
		KVBytes:            6 * giB,
		NgramBytes:         20 * giB, // ignored when NgramInRAM is false
		NgramInRAM:         false,
		NgramRowCacheBytes: 1 * giB,
	}
	rep := computeMemoryReply(host, true, eng, 8*giB)
	if rep.FAFAccountedBytes != 37*giB {
		t.Fatalf("FAFAccountedBytes = %d, want %d", rep.FAFAccountedBytes, 37*giB)
	}
	if rep.SystemOtherBytes != 0 {
		t.Fatalf("SystemOtherBytes should clamp to 0, got %d", rep.SystemOtherBytes)
	}
	if rep.RAMMarginBytes != 8*giB {
		t.Fatalf("RAMMarginBytes should fall back to 8 GiB, got %d", rep.RAMMarginBytes)
	}
}

func TestComputeMemoryReplyStopped(t *testing.T) {
	host := hostMemory{TotalBytes: 128 * giB, AvailableBytes: 118 * giB}
	rep := computeMemoryReply(host, false, nil, 6*giB)
	if rep.EngineRunning || rep.Engine != nil {
		t.Fatalf("expected stopped reply without engine: %+v", rep)
	}
	if rep.FAFAccountedBytes != 0 || rep.SystemOtherBytes != 10*giB {
		t.Fatalf("unexpected stopped bytes: faf=%d sys=%d", rep.FAFAccountedBytes, rep.SystemOtherBytes)
	}
	if rep.RAMMarginBytes != 6*giB {
		t.Fatalf("RAMMarginBytes = %d, want %d", rep.RAMMarginBytes, 6*giB)
	}
}

func TestMemorySnapshotPersistence(t *testing.T) {
	dir := t.TempDir()
	a := &app{dir: dir}
	eng := &engineMemory{
		WeightsBytes:        50 * giB,
		KVBytes:             22 * giB,
		RabitqMtpBytes:      220 * (1 << 20),
		PromptCacheRAMBytes: 3 * giB,
		Slots:               4,
		Capacity:            262144,
		TotalCapacity:       2097152,
		KVCache:             "bf16",
	}
	a.recordMemorySnapshot("mistral5-nano", eng)

	// Re-load from disk via a fresh app instance.
	b := &app{dir: dir}
	snaps := b.getMemorySnapshots()
	got := snaps["mistral5-nano"]
	if got == nil {
		t.Fatalf("expected persisted snapshot for mistral5-nano, got %+v", snaps)
	}
	if got.WeightsBytes != 50*giB || got.KVBytes != 22*giB || got.PromptCacheRAMBytes != 0 {
		t.Fatalf("unexpected persisted snapshot: %+v", got)
	}
}
