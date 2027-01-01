package memusage

import (
	"strings"
	"testing"
)

func TestKVPageBytesMatchesMistral5(t *testing.T) {
	// 8 * (128+128+64) + (128+128+64) = 2880 KiB/page; 8192 pages = 22.5 GiB (+ 200 MiB state = 22.7 GiB).
	got := EstimateKVBytes("mistral5", "bf16", 2097152, 4, true)
	want := uint64(8192)*2880*1024 + 4*50*MiB
	if got != want {
		t.Fatalf("mistral5 bf16 = %d, want %d", got, want)
	}
	q8 := EstimateKVBytes("mistral5", "q8", 2097152, 4, true)
	wantQ8 := uint64(8192)*1984*1024 + 4*50*MiB
	if q8 != wantQ8 {
		t.Fatalf("mistral5 q8 = %d, want %d", q8, wantQ8)
	}
}

// The pool's page sizes with rot6, MTP layer included (tools/test_rot6.cpp checks the engine against the same numbers).
func TestKVPageBytesRot6(t *testing.T) {
	for arch, want := range map[string]uint64{"mistral5": 1483776, "qwen4exp": 2795520, "qwen4moe": 2365440} {
		if got := KVPageBytes(arch, " Rot6 ", true); got != want {
			t.Errorf("%s rot6 page = %d, want %d", arch, got, want)
		}
	}
	if got := KVPageBytes("qwen4moe", "rot6", false); got != 2365440-2*99328-16384 {
		t.Errorf("qwen4moe rot6 page without MTP = %d", got)
	}
}

func TestBuildModelAndRenderBar(t *testing.T) {
	rep := ComputeReply(HostMemory{TotalBytes: 128 * GiB, AvailableBytes: 40 * GiB}, true, &EngineMemory{
		WeightsBytes:   50 * GiB,
		KVBytes:        22 * GiB,
		RabitqMtpBytes: 262 * MiB,
		VisionBytes:    3 * GiB,
		OtherGPUBytes:  2 * GiB,
		RAMMarginBytes: 8 * GiB,
	}, 8*GiB)
	m := BuildModel(rep, nil, 0)
	if m == nil || m.Mode != "live" || m.Free != 40*GiB {
		t.Fatalf("unexpected model: %+v", m)
	}
	lines := RenderBarLines(m, 96, false)
	if len(lines) < 3 {
		t.Fatalf("expected >= 3 lines, got %d", len(lines))
	}
	out := strings.Join(lines, "\n")
	if !strings.Contains(out, "[Live]") || !strings.Contains(out, "Weights") || !strings.Contains(out, "KV/State") {
		t.Fatalf("unexpected render output:\n%s", out)
	}
}
