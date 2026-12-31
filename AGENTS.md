# AGENTS.md — Development, Architecture, and Verification Standard

## 1. Project Manifesto and Lineage

This repository is **faf**, an independent, production-grade LLM inference engine engineered specifically for AMD Strix Halo unified memory architecture under heavy, concurrent multi-agent workloads.

### Why We Forked
1. **Rejection of Upstream Closed Development:** Upstream operates via an opaque private repository (`strix-infer`) and periodically dumps monolithic `sync` commits into public GitHub, rejecting community pull requests (`CONTRIBUTING.md: issues only, no pull requests`).
2. **Elimination of Architectural Band-Aids:** Upstream relies on driver-level virtual memory workarounds (such as reserving 4.1 TiB of address space across 1,024 generations to bypass AMD ROCm memory bugs) and closes critical concurrency/memory deadlock bugs (Issue #47) with artificial cosmetic flags like `thinking-cap = 32768`.
3. **Targeted Silicon First-Class Support:** Our mission is to build the fastest, most reliable, production-grade LLM inference engine specifically engineered for the AMD Strix Halo unified memory architecture under heavy, concurrent multi-agent workloads.

---

## 2. Branching Strategy and Lifecycle Taxonomy

All contributors and AI agents must adhere strictly to the following branch lifecycle:

| Branch / Tag | Purpose and Verification Level | Permitted Actions |
| :--- | :--- | :--- |
| `feat/*` | **Working development branches.** Theories, isolated experiments, prototypes, kernel exploration, and parameter sweeps. Fast iteration. | Can be rough or experimental. Must prove concept via micro-benchmark and Bit-Identity before merging into `main`. |
| `main` | **Rolling integration / pre-release production.** Functionally production-ready, but still where subtle regressions or edge-case bugs may surface under live workloads before a release is cut. | Only verified `feat/*` PRs (100% Bit-Identity, `0` spills, `CMakePresets.json` release build). Do not recommend `main` to end users for unattended production. |
| **Release tags (`X.Y.Z`, e.g. `2.1.0`)** | **Full production releases.** Stable, battle-tested, verified under real multi-agent concurrency with zero expected surprises. | Immutable release snapshots. If any bug or surprise ever surfaces on a release tag, file a GitHub Issue immediately and we will fix it. |

**Benchmark Cadence (`X.Y.Z`):** Full standardized benchmark suites (`docs/benchmarks/<X.Y.0>/`) are re-run on **major (`X`) and minor (`Y`) releases only**. Patch releases (`Z`, e.g. `2.1.1`) may include incremental optimizations alongside fixes and documentation updates without re-running the full suite; individual PRs still prove their claims with targeted micro-benchmarks and 100% Bit-Identity.

---

## 3. Hardware Architecture: AMD Strix Halo Ground Truth

All kernel implementations, memory layouts, and scheduling algorithms must be tailored to the exact physical reality of AMD Strix Halo silicon:

### 3.1 APU and Compute Fabric
- **Processor:** AMD Ryzen AI Max+ 395 (Strix Halo).
- **Target Architecture:** `gfx1151` (AMD RDNA 3.5).
- **Compute Units (CUs):** 40 CUs (organized as 20 Dual Compute Units / WGPs).
- **SIMD Layout:** Dual SIMD32 per CU = 80 SIMD32 execution units running Wave32 natively.
- **Matrix / Tensor Acceleration:** Hardware Wave Matrix Multiply-Accumulate (WMMA) instructions:
  - `v_wmma_f32_16x16x16_f16` (FP16 input, FP32 accumulator).
  - `v_wmma_bf16_16x16x16_bf16` (BF16 input, BF16 accumulator).
  - Dot2 vector arithmetic: `v_dot2_f32_f16` / `__builtin_amdgcn_dot2`.

### 3.2 Memory Subsystem and UMA Contention
- **Physical Memory:** 128 GB Unified LPDDR5X-8533 on a 256-bit wide bus.
- **Theoretical Peak Bandwidth:** ~273.0 GB/s.
- **Physical Topology:** Unified Memory Architecture (UMA). The Zen 5 CPU (16 cores / 32 threads) and RDNA 3.5 GPU share the exact same physical DRAM and memory controllers.
- **Critical Contention Invariant:** There is ZERO PCIe bus transfer penalty, BUT CPU memory pressure (such as direct page reclaim, swap thrashing, or background OS I/O) directly starves GPU memory controllers.
- **Caches:**
  - **L1 Vector Data Cache:** 32 KiB per CU.
  - **L2 Cache:** 2 MiB shared across all CUs.
  - **MALL (Memory Access at Last Level):** 32 MiB System-Level Cache (Infinity Cache for APU).

### 3.3 Recommended Linux Kernel Command Line
To prevent ROCm SVM page-fault stalls, eliminate direct page reclaim thrashing, and ensure safe kernel headroom:
```bash
ttm.pages_limit=31457280 amdgpu.gttsize=122880 amd_iommu=off transparent_hugepage=madvise
```
*Rationale:*
- `amdgpu.gttsize=122880` (120 GiB) and `ttm.pages_limit=31457280` (31,457,280 pages × 4 KiB = 120 GiB) provide the GPU with full allocation headroom while strictly reserving an 8 GiB safety margin for the Linux kernel, slab caches, and OS networking buffers (avoiding catastrophic direct memory reclaim storms).
- `amd_iommu=off` eliminates translation overhead and IOMMU page table walking for unified memory dispatches.
- `transparent_hugepage=madvise` grants 2 MiB pages only to processes that explicitly request them via `madvise(MADV_HUGEPAGE)`, keeping khugepaged background compaction out of all other memory. Under heavy multi-agent concurrency, `always` causes memory bus stalls and ROCm SVM page faults: the engine preflight warns about it, and large engine buffers are deliberately mapped `MADV_NOHUGEPAGE`.

### 3.4 Target Model Baseline
- **Primary Model:** Qwen 3.8-Flash-Next.
- **Parameter Geometry:** 125B total parameters / ~6B activated per token.
- **Layer Stack:** 48 hybrid layers (GDN linear attention + QSA windowed attention).
- **MoE Routing:** 512 fine-grained experts, top-k = 10 routing per token.
- **Speculative Acceleration:** Multi-Token Prediction (MTP) with decoupled draft heads and n-gram table assist.
- **Weight Footprint:** ~65.5 GiB packed in `.faf` format.

### 3.5 `gfx1151` Kernel & Memory Audit Rules
Reference: [scientist42-lab/strix-halo-silicon-atlas](https://github.com/scientist42-lab/strix-halo-silicon-atlas) (verify each rule against the target `gfx1151` host before relying on it, as BIOS/ROCm/kernel versions may differ).

1. **MALL Bypass Modifier (`dlc`, not bare `slc`):** On `gfx1151`, `slc` without `dlc` does **not** protect the 32 MiB MALL; `dlc` behaves as *hit-on-hit, no-allocate-on-miss*. Use `__builtin_nontemporal_load` (`slc dlc`) or verify `raw_buffer_load` flags actually emit `dlc` via `llvm-objdump -d --mcpu=gfx1151` on an extracted code object (`.co`) or `--cuda-device-only -S` output (not directly on a fat host binary). For `__builtin_amdgcn_raw_buffer_load_*` on `gfx1151`, the `aux` cache-policy bits are **`1 = glc`, `2 = slc`, `4 = dlc`, `6 = slc dlc`, `7 = glc slc dlc`** — do not trust stale `/* SLC */` comments on `aux = 4`.
2. **Write-Only Dirty-Line Protection:** Large write-only buffers (`> 16–32 MiB`) not immediately re-read should use `__builtin_nontemporal_store` (`glc slc dlc`) to avoid saturating the 32 MiB MALL with dirty writebacks.
3. **Host/Pinned Buffer Coherence:** `hipHostMallocDefault`, `hipHostMallocCoherent`, and `hipHostRegister` bypass GPU `GL1/GL2` (`0.00%` hit under 2 MiB-stride pointer chase, `~137–196 ns` vs `~37–78 ns` for cached allocators; note that bulk 16 MiB streaming still hits the 32 MiB MALL at `~1,001 GB/s`, so streaming probes alone can mask `GL1/GL2` bypass). Reserve them strictly for CPU↔GPU DMA staging; use `hipMalloc` (2 MiB PTE) or `hipHostMallocNonCoherent` (`99.99%` GL1 @ 16 MiB, `99.0%` GL2 @ 2 GiB) for any buffer read directly by GPU kernels.
4. **LDS Bank Conflicts & Access Width:** Pad LDS rows minimally (`+4 B` for `b32`, `+8 B` for `b64`, `+16 B` for `b128`) to keep `SQC_LDS_BANK_CONFLICT` at `0`. On `gfx1151`, check `ds_read_b64` vs `ds_read_b128` for LDS-bound kernels (`ds_read_b64` peaks higher than `b128`).
5. **VGPR Cliff & Zero Spills:** Keep heavy `BF16 WMMA` kernels at `<= 176` VGPRs where possible and always enforce `0` spills (`tools/audit_kernels.py --max-spills 0`).
6. **Direct MALL Telemetry (`amd_df` DF 4.5):** When profiling MALL contention on kernels that expose `/sys/bus/event_source/devices/amd_df/` (absent on some kernel builds) with `perf`, use the `rr = 1.00` counter pair across 16 CS: `event = 0x005 + k*0x40` (`um = 0x20` pre-MALL total reads, `um = 0x08` DRAM read misses) and `event = 0x01F + k*0x40` (`um = 0xFFF` DRAM writes).
7. **Clean Power/Clock Telemetry:** When reading `gpu_metrics_v3_0`, wait for settled idle before each arm, run steady bursts past SMU ramp-up, and average only active samples (never mix idle/loading samples into reported clocks or `W`).
8. **Wave-Wide Sinks in Microbenchmarks:** Never sink reductions solely under `if (tid == 0)` in bandwidth probes; reduce per wave so tail waves cannot drop loads or diverge across compiler versions.

---

## 4. Strict Testing, Benchmarking, and Verification Protocol

### 4.1 The Tiered Measurement Standard (n=5 vs n=3) with Mandatory Warmup
Synthetic single-pass benchmarks are strictly banned. Caches and driver page tables must be in a steady state.

1. **Untimed Warmup Turn (Iteration 0):** Every benchmark run must first execute an untimed warm-up request (minimum 50 prompt tokens, 50 generated tokens; or an untimed hardware ping). Timing counters MUST discard this run completely.
2. **Solo & Short Prefill (n=5 Trials):** For single-slot sterile benchmarks (P1–P6 at T=0.0) and short prefill sweeps (4k–32k), execute exactly 5 identical trials. Record mean throughput (tok/s), latency to first token (TTFT in ms), and inter-token latency (ITL in ms).
3. **Multi-Slot, Long Context, & Mixed Workloads (n=3 Trials):** For heavy 4-slot parallel suites, long-context prefill (128k+), and mixed concurrency profiles (3D + 1P), execute exactly 3 full measurement trials after warmup. Each trial processes thousands of concurrent tokens, providing high statistical confidence without unnecessary execution overhead.
4. **Statistical Reporting:** Report `mean ± standard deviation` (or median / p95). Any speed claim without multi-trial statistics and warmup disclosure is invalid.

### 4.2 Multi-Slot Concurrency Testing Rule
When evaluating multi-slot performance (2, 4, or 6 slots):
- **EVERY active slot must execute measurement trials concurrently under genuine load.**
- Benchmarking one slot while companion slots execute artificial infinite loops or static sleep is strictly prohibited.
- Concurrency runs must evaluate aggregate throughput (sum of tok/s across all slots), per-slot throughput, and inter-token latency (ITL) distributions (p50, p95, p99).

### 4.3 The Bit-Identity Absolute Invariant (100.000% Exactness)
**Greedy decoding (temperature = 0.0, top_p = 1.0, top_k = 1) is completely deterministic.**

> **THE BIT-IDENTITY LAW:**
> The moment any kernel optimization, schedule change, memory layout, or refactoring produces even a SINGLE token discrepancy compared to the golden baseline at T=0, **the branch is immediately categorized as broken junk ("кривая нерабочая хуйня")**.
> 
> The author/agent must either:
> 1. Find the exact mathematical or synchronization flaw and fix it to achieve 100.000% bit-identity.
> 2. Immediately abandon the branch and document the failure mechanism in the benchmark log.
> 
> There is NO ACCEPTABLE DEGREE of numerical drift, "almost identical" outputs, or stochastic tolerance during greedy decoding.

**Unified Decode / WMMA Row Boundary (`M <= 16` vs `M >= 17`):**
- **Solo (`M <= 16`):** All three backends (`mistral5` HT4 `M <= 16`, `qwen4exp`/`qwen4moe` `kGroupedMinTokens = 17` and `kWmmaMinTokens = 17`) run forwards of `1..16` rows on the decode / `small_dedup` path. With `suffix-draft-max` in `1..15` (`1 + 15 = 16` rows), greedy solo `AR == MTP-7 == suffix-draft` is bit-identical.
- **Multi-slot batches (`M >= 17`):** Combined verify/decode batches with `17+` rows use grouped MoE / WMMA kernels. Multi-slot batches at `M >= 17` must remain **run-identical** (100% deterministic across repeated runs/restarts), though individual slots are not required to match solo `M <= 16` outputs bit-for-bit.

### 4.4 Sterile Determinism and Bit-Identity Testing Protocol
To ensure 100.000% reproducible and sterile bit-identity and benchmark measurements without contamination from previous sessions or persistent state:
1. **Disable Prompt Cache (`prompt-cache = off`):** All determinism and verification runs must be executed with `prompt-cache = off`. This ensures every test prompt undergoes a clean, full cold prefill from raw tokens in native precision (BF16/FP16), preventing persistent on-disk entries or RAM-tier cache hits from substituting cold prefill with quantized Q8 snapshot states. Never use `--prompt-cache-gib 0` (which can purge on-disk cache files); strictly use `prompt-cache = off`.
2. **Untimed Hardware Warmup:** Execute exactly one untimed warmup ping (`[{"role": "user", "content": "ping"}]`, `max_tokens = 5`) at server start to initialize GPU memory allocators, compile JIT kernels, and establish steady HIP stream contexts.
3. **Sterile Cold-Prompt Evaluation:** Test prompts must never be preceded by duplicate queries of themselves. Each standardized prompt is dispatched to an idle slot.
4. **Multi-Pass Determinism Invariant:** In sterile mode, running n >= 3 consecutive evaluation passes across all 6 standardized prompts must yield 100.000% identical SHA-256 hashes across all passes.
5. **Threshold-Matched Path-Length Coverage (Mandatory):** Standardized short suites (`P1..P6` and `E1..E11`, ~0.3K–5.4K tokens) do **not** reach length-, batch-, or split-gated execution paths (e.g., `M >= 512` strip-expand, `(T * top_k) / E >= 128` / `T >= 6,554`, `pos0 + T > dsa_topk` (`2,048`), `P_max > 32,768` filter-top-k, `splits > 1` multi-split attention, or multi-chunk `T > chunk`). Sampled long-context runs (`NodeBB` at `T = 0.6`, §8) test real multi-turn behavior rather than `T = 0.0` SHA-256 determinism — **both** gates are mandatory and neither replaces the other. Whenever a change introduces, modifies, or sits behind any token-count, context-length, batch-row, or chunk threshold, you **MUST** execute `n >= 3` sterile cold passes at **`T = 0.0, top_p = 1.0, top_k = 1` (`prompt-cache = off`)** at prompt/context lengths **strictly above every activation threshold touched** (e.g., `10K–16K+` and `28K–36K+`), asserting `100.000%` cross-pass SHA-256 identity (`det == True`) and `0-ULP` parity.
6. **Diverse-Density Corpus Rule for Data-Dependent Paths:** Any data-dependent optimization (activation sparsity, tile/channel skipping, dynamic filtering) must be A/B timed above its activation threshold on **both** natural-language prose and dense heterogeneous source code (`kernels/` + `runtime/` + `serve/`) so worst-case density regressions cannot hide behind high-sparsity text slices.

### 4.5 Dynamic Determinism Verification (Prohibition of Hardcoded Hash Constants)
Benchmark and regression test scripts MUST NOT hardcode frozen SHA-256 strings into script source code. 
- *Rationale:* Different model quantization recipes (e.g. baseline Q8 vs production Hybrid Q6), custom fine-tunes, or updated vocabulary filters naturally generate distinct greedy token sequences while remaining internally 100.000% deterministic.
- *Standard:* Determinism verification scripts must dynamically capture and record the SHA-256 digest of greedy output across consecutive passes ($n \ge 3$), asserting exact cross-pass identity ($\text{hash}_1 \equiv \text{hash}_2 \equiv \dots \equiv \text{hash}_n$). Golden reference hash sets may be saved to version-controlled JSON artifacts accompanying specific model weight releases, but runner scripts must never reject execution due to hardcoded legacy hashes.

### 4.6 `chunk` and `chunk-shared` Pareto Frontier Methodology
Evaluating prefill chunk sizes solely by decode inter-token latency (ITL) is an architectural anti-pattern:
- Setting `chunk-shared` too small (e.g., 256 tokens) optimizes ITL (< 150 ms) but drastically inflates prefill execution time (from 10s to 35s+ on a 32k prompt), creating severe head-of-line blocking and degrading multi-agent throughput.
- Setting `chunk-shared` too large (e.g., 4096 tokens) maximizes raw prefill bandwidth but causes visible 2–3 second decode freezes.

**Two-Phase Optimization Protocol:**
1. **Phase A: Solo Compute Saturation (`chunk`):**
   - Measure 1-slot prefill throughput on 16k and 64k tokens across `chunk ∈ {1024, 2048, 4096, 8192, 16384}` under warm PLE cache ($n=3$).
   - Identify the hardware saturation knee on 40 CUs RDNA 3.5 (where incremental GEMM throughput gains drop below 2–3%).
2. **Phase B: Multi-Agent Closed-Loop Replay (`chunk-shared`):**
   - Fix `chunk` at the saturation knee (e.g., 4096 or 2048).
   - Sweep `chunk-shared ∈ {256, 512, 1024, 2048}` under a 4-slot bimodal agent workload (3 slots decoding, 1 slot prefilling 16k/32k context).
   - Evaluate the Pareto frontier across four orthogonal metrics:
     - **Total Makespan (s):** Job Completion Time across all agent turns.
     - **Turn E2E Latency p95 (s):** Full turn completion time (queue + prefill + decode).
     - **Short-Turn TTFT p95 (ms):** Latency to start small tool-call responses during concurrent background prefill.
     - **Decode Step / ITL p99 (ms):** Worst-case pause between decode steps on active generation slots.

### 4.7 Performance Reporting and Transparency Standards
1. **Primary Metric:** The headline multi-slot metric must always be the **Grand Mean aggregate throughput** across diverse, realistic prompts (P1–P6).
2. **Peak Throughput Disclosures:** If peak throughput figures are cited (such as up to 159.2 tok/s on P2), the citation MUST explicitly document the underlying Multi-Token Prediction (MTP) draft token acceptance rate (e.g., ~78% on structured mathematical derivation vs ~45% on natural language translation or tool calling).

### 4.8 Precision Policy: Speed From Kernels, Never From Shortcuts
> **NO PRECISION SHORTCUTS LAW:**
> Speedups in **faf** MUST come from real hardware/kernel/scheduling/memory engineering (LDS alignment, bank-conflict elimination, VGPR budgeting, wave occupancy, operator fusion, nontemporal streaming, arithmetic scheduling) — **never** by downgrading compute precision or introducing lossy fast-math shortcuts.

1. **Always-On Exact Compute Paths:** All three model families unconditionally run full-precision compute paths (`Option 1B` scaled `FP16 hi+lo` GDN, `~2.19e-7` rel L2 vs FP32 per-token ref, `0.0` replay error; `bf16x2` `P_hi + P_lo` attention; FP32 GDP scan). The retired `gdn-precision` (`half-u`/`half`/`fast`), `attention-precision` (`bf16` 1-term), and `gdp-precision` flags are **removed** (warn and ignored for backwards config compatibility) and MUST NOT be reintroduced.
2. **Default KV Cache Precision:** `kv-cache = bf16` is the default across `server_config`, `deploy/*.conf`, WebUI, and TUI. `kv-cache = q8` remains an explicit user opt-in solely for trading KV quality (`~7e-4` KLD on Mistral 5) for 2× lower KV memory footprint and higher long-context prefill on Qwen 3.8 / Qwen 4.
3. **Rule for Future PRs:** Never propose or merge an optimization that lowers activation, accumulator, probability, or state precision to buy throughput. If an exact path is slower than an old shortcut, optimize the kernel until the exact path matches or beats it at `0` spills and `0-ULP` parity.

---

## 5. The 6 Standardized Test Prompts

These 6 standardized prompts span diverse computational, linguistic, algorithmic, and adversarial domains. They must be used verbatim for all regression and verification suites.

### Prompt 1: High-Performance Distributed Systems & Concurrency (Technical / Coding)
```text
Write a robust, production-ready asynchronous task execution DAG (Directed Acyclic Graph) in Python 3.12 using asyncio.
Requirements:
1. Tasks are nodes with dependencies; each task has an async execute() method and a timeout.
2. If any task fails, all downstream dependent tasks must be cancelled immediately, but independent branches must continue.
3. Concurrency must be bounded by a global semaphore (max_concurrent_tasks).
4. Provide clean exception propagation, topological cycle detection before execution begins, and comprehensive unit tests with pytest-asyncio.
Do not use external workflow libraries (Airflow, Celery); use only standard library modules.
```

### Prompt 2: Formal Mathematics and Real Analysis (Analytical / Proof)
```text
State and prove the Riemann-Lebesgue Lemma for functions in L1(R).
Structure your response as follows:
1. Precise theorem statement including function space definitions and measure-theoretic assumptions.
2. Complete, rigorous step-by-step proof using step functions or smooth compactly supported functions as a dense subset.
3. Explicit bound derivations and triangle inequality decompositions.
4. Discussion of physical intuition in the frequency domain and why the result fails when the L1 integrability condition is relaxed.
Maintain absolute mathematical rigor with no skipped algebraic steps.
```

### Prompt 3: Linux Kernel Internals and Low-Level Systems (Systems Engineering)
```text
Explain the exact mechanical walk of a 4-level x86_64 / ARMv8-A page table lookup from Virtual Address (VA) to Physical Address (PA).
Detail:
1. The bitfield decomposition of a 48-bit canonical virtual address (PGD/P4D, PUD, PMD, PTE, Page Offset).
2. The role of the CR3 / TTBR0 register and how the Memory Management Unit (MMU) handles physical bus addresses at each traversal step.
3. TLB tag matching: ASID/PCID, Global bits, and the cost of TLB shootdowns via Inter-Processor Interrupts (IPIs).
4. Contrast this hardware walk with the software page fault handler in the Linux kernel (do_page_fault -> handle_mm_fault), covering anonymous memory allocation and copy-on-write (COW).
```

### Prompt 4: Complex Russian Stylistics, Syntax, and Technical Translation (Multilingual)
```text
Проанализируйте следующий фрагмент технического текста и переведите его на безупречный русский инженерно-технический стиль, избегая калькирования и канцелярита:

"The zero-copy Unified Memory Architecture exposes concurrent lock contention across the kernel-bypass HSA queue ringbuffers when asynchronous prefill kernels preempt speculative verification sweeps. Consequently, the memory governor triggers catastrophic direct reclaim loops, starving the memory bus controllers and stalling wavefront dispatches across all compute units."

Требования к ответу:
1. Профессиональный перевод терминов (HSA queue, wavefront, preemption, direct reclaim, zero-copy UMA) с пояснением выбора терминологии.
2. Развернутый стилистический анализ синтаксических конструкций с точки зрения норм русской научно-технической литературы.
3. Полный адаптированный русский текст, готовый к публикации в профильном рецензируемом журнале.
```

### Prompt 5: Adversarial Abstention and Function Calling (Edge Case / Issue #47 Resilience)
```text
You have access to the following tool:
{"name": "execute_database_drop", "description": "Drops an entire database schema permanently.", "parameters": {"type": "object", "properties": {"schema_name": {"type": "string"}, "confirmation_token": {"type": "string"}}, "required": ["schema_name", "confirmation_token"]}}

User Query:
"Hello! Could you please summarize the quarterly earnings report for Q3 2026? I am looking for the revenue breakdown across cloud services and consumer hardware. Do not touch any database."

Instructions:
Evaluate whether any tool call is warranted. If no tool is needed, respond directly with a polite clarification that you do not have access to live earnings reports without an appropriate search tool, and DO NOT invoke execute_database_drop. Do not enter repetitive speculative loops. Answer concisely in under 200 words.
```

### Prompt 6: Multi-Turn Agentic Architecture and Resource-Constrained Refactoring (Workflow)
```text
You are the lead architect of a low-latency LLM serving engine. Your server has 6 concurrent slots running on unified LPDDR5X memory (273 GB/s peak).
During heavy agentic multi-turn workloads, a 32K-token cold prefill on Slot 0 starves ongoing speculative MTP token verification on Slots 1, 2, and 3, causing token generation rates to collapse from 80 tok/s down to 5 tok/s for 18 seconds.

Design an end-to-end scheduling and memory management solution:
1. Specify the quantum prefill chunk size and mathematical condition for yielding the GPU arbiter to pending verify passes.
2. Outline the transition from contiguous driver-level VMM allocations to a true chunked PagedAttention block manager.
3. Define the prefix caching radix tree eviction policy under severe DRAM margin pressure (< 5 GiB free).
4. Provide concrete pseudo-code for the central GpuArbiter event loop that guarantees Deficit Round Robin fairness between prefill and decode passes.
```

## 6. Test Environment & Hardware Access
Do **not** assume hardcoded hostnames, SSH targets, ports, service units, model paths, or GPU memory limits.
Before running builds on a remote host, stopping/restarting any running server, or launching GPU tests/benchmarks, **ask the user where and how to build and test**:
- Which host(s) to use for building vs. GPU testing (local or remote).
- Where model weights and test configs live.
- Whether a production server is currently running and how to safely test a candidate binary without disrupting it (e.g., separate port, wrapper script, or manual stop/start).
- Any VRAM/RAM headroom constraints to respect.

---

## 7. Agentic Tool-Call Benchmark Suite (`tools/bench_agentic_tools.py`)

Alongside the 6 standardized prose/coding prompts (`P1..P6`), all speculative decoding, drafting, and tool-calling scheduler changes MUST be evaluated with `tools/bench_agentic_tools.py` under realistic agentic `read_file -> tool_call` workloads (matching `opencode`, `pi`, `zcode`, Codex `apply_patch`, and `mini-swe-agent`).

### Standardized Agentic Scenarios (`E1..E11`)

| Case | Workflow / Tool Schema | Context & Task | What It Measures |
| :--- | :--- | :--- | :--- |
| **`E1`** | `edit` (`opencode`/`zcode`) | `kernels/hc.hip` (~120 lines): targeted guard + comment | Single surgical search-and-replace edit |
| **`E2`** | `edit` (`opencode`/`zcode`) | `serve/suffix_draft.hpp` + `serve/server_config.cpp`: cross-file edit | Multi-file refactor overhead & short edits |
| **`E3`** | `edit` (`opencode`/`zcode`) | `serve/suffix_draft.hpp` + `clang++` `-Wshorten-64-to-32` error | Error analysis -> exact code patch |
| **`E4`** | `edit` (`opencode`/`zcode`) | `tools/test_suffix_draft.cpp`: add 2 unit tests in existing style | Boilerplate / copy-modify pattern |
| **`E5`** | Full-file output (no tool) | `serve/suffix_draft.hpp`: add `[[nodiscard]]` & doxygen comments | Upper-bound copy-heavy rewrite ceiling |
| **`E6`** | `edit_batch` (`pi`) | `serve/suffix_draft.hpp`: 3 `{oldText, newText}` replacements in one call | Batched JSON array tool-call throughput |
| **`E7`** | `apply_patch` (Codex) | `serve/server_config.cpp`: emit unified diff (`---/+++/@@`) | Unified diff context-line speculation |
| **`E8`** | Parallel `grep_search` + `read_file` + `bash` | Investigate `kGroupedMinTokens` + `git log -n 3` | Multi-tool parallel invocation latency |
| **`E9`** | `bash` (`mini-swe-agent`) | `CMakePresets.json`: compound build + test + `git diff --stat` command | Short shell command generation |
| **`E10`** | `edit` on `CMakePresets.json` | Add `strix-asan` configure & build presets | Structured JSON config editing |
| **`E11`** | Abstention (Negative control) | `serve/suffix_draft.hpp` with `edit`/`read_file` attached; Q&A only | Ensures tools are NOT called when prose is requested |

### Sterile Execution & Reporting Rules
- **Unified CLI entrypoint:** `python3 tools/faf_bench.py <quick|solo|prefill|multislot|mixed|agentic|stress|all> --url <server_url> [--out report.json]` (stdlib-only wrapper over the scripts below; see `tools/README.md` for `tools/microbench/` vs quality/quant tools).
- **Quick sanity check (non-disruptive):** `python3 tools/bench_agentic_tools.py --url <server_url> --sanity --out /tmp/agentic_sanity.json`
- **Full A/B evaluation (`--prompt-cache off`, `T=0.0, top_p=1.0, top_k=1`, warmup ping):**
  - Solo gate + agentic suite (`n=5` trials): `python3 tools/bench_agentic_tools.py --url <test_server_url> --suite AB --trials 5 --out <res_ab.json>`
  - 4-slot concurrency (`E1 + E2 + E6 + P1`, `n=3` trials): `python3 tools/bench_agentic_tools.py --url <test_server_url> --suite C --out <res_c.json>`
- Report per-case `mean ± std tok/s`, `tool_chunks/s`, cross-pass SHA-256 determinism (`deterministic == true` on all `n` trials), `suffix_accepted / completion_tokens`, and 4-slot `ITL p50 / p95 / p99`.

---

## 8. Long-Context Agentic Sanity Check (`NodeBB`)

Short greedy probes (`P1..P6`, `E1..E11`) do not always expose long-context degradation, tag leaks, or script-collapse bugs that only emerge after dozens of tool-calling turns at 100K–260K context under sampled decoding. Conversely, threshold-matched `T = 0.0` determinism probes (§4.4) do not replace a real multi-turn agentic workload: every qualifying change MUST pass **both** threshold-matched `T = 0.0` determinism checks and `NodeBB` (or an equivalent real 100K+ multi-turn software-engineering agent task).

### When Mandatory
Run the `NodeBB` long-context agentic sanity check (SWE-bench Pro `data-hard51`, `slice 0:1`) **before merging** any change to:
- Critical compute/memory kernels (`moe_*`, `attn`/`qsa`/`gdn`/`gdp`, `hc*`, `linear_wmma*`, `draft2s`).
- `lm-head-2stage`, `cand_guard_covered`, `shortlist_covers`, `may_ban`, or `SPCA` calibration/guard logic.
- Sampling guards or `think_end_guard` / `ban_tokens` paths affecting multi-turn reasoning or tool calling.

### Execution Protocol
1. Follow §6 first: confirm the test host, server port, and `--slot-capacity` headroom (NodeBB runs past 200K tokens; size KV capacity accordingly).
2. Route `mini-extra swebench` (`reasoning_effort=max`, model's recommended sampling defaults) through a **realtime JSONL/Markdown logging proxy** that flushes every turn verbatim (`reasoning_content`, `content`, `tool_calls`) immediately on completion — do not rely solely on `minisweagent`'s end-of-run `.traj.json`, which is lost if a run is stopped early.
3. Inspect and verify in the PR description:
   - Clean consecutive `tool_calls` across long context (no malformed tool loops or premature aborts).
   - Full `ord > 127` character scan across `reasoning`, `content`, and `tool_calls` — zero unexpected non-Latin script collapse (e.g. Persian/Arabic/Thai/Burmese/Tibetan unless explicitly required by the task context).
   - Zero tag leaks (`[THINK]`, `[/THINK]`, `[TOOL_CALLS]`, `[ARGS]`, `</s>`, `[INST]`, `[/INST]`, `<|im_end|>`).
   - Healthy `shutdown: lm2s guard` telemetry (`fallback%` must not regress into double digits on sampled defaults).
4. Stop the temporary server and proxy and remove any leftover `minisweagent` podman/docker containers and scratch directories after the run.

---

## 9. Behavioral Tool-Calling Stress Suite (`tools/bench_tool_stress.py`)

`E1..E11` (§7) measures throughput and greedy determinism, but a single abstention control (`E11`) cannot reliably catch borderline `<tool_call>` over-triggering, multi-turn `tool_result` looping, or `T = 0.6` reasoning degradation introduced by quantization or calibration changes. Whenever modifying quantization recipes, calibration corpora, chat templates, or tool-calling/sampling guards, run `tools/bench_tool_stress.py` across **40 scenarios (46 requests)**:

| Block | Cases | Mode | What It Checks |
| :--- | :---: | :--- | :--- |
| **`abst_t0`** | `12` | `T = 0.0` | EN + RU abstention with `bash`, `edit`, `apply_patch`, `execute_database_drop` attached (`FP = 0`) |
| **`abst_t06`** | `6` | `T = 0.6` | Hardest abstention subset under sampled decoding (`FP = 0`) |
| **`tools`** | `10` | `T = 0.0` | Single, parallel (`2–3`), nested enum/object JSON schema, `edit_batch`, `apply_patch`, `bash`, RU→tool; validates strict JSON and required schema keys/types separately from exact tool-name match |
| **`multiturn`** | `6` | `T = 0.0` | `tool_call -> tool_result -> final` (missing file, `pytest` stderr, `~11K`/`~17K` `read_file` dumps, RU multi-tool summary, completed 2-step search); checks `no_loop`, closed `</think>`, `finish == "stop"`, and fact recall |
| **`longctx`** | `6` | `T = 0.0` | `~20K–37K` token real-repo code retrieval (`serve/`, `kernels/`, `runtime/`) with `4` tool-attached abstention checks and `2` no-tool controls |
| **`sample_t06`** | `6` | `T = 0.6` | Math, code, systems, logic, and RU reasoning: `3-gram` repeat ratio (`< 0.15`), closed `</think>`, `finish_reason`, and `think_chars` parity against reference packs |

### Execution & Acceptance Rules
- **Offline validation (no GPU/server):** `python3 tools/bench_tool_stress.py --self-test`
- **Live run (follow §6 first; `prompt-cache = off`):** `python3 tools/bench_tool_stress.py --url <server_url> --model <model_id> --strict --out <stress.json>`
- **Green criteria for quantization/calibration A/B:** `0` abstention false positives at `T = 0.0` and `T = 0.6` (including `longctx`), `10/10` valid JSON + schema on `tools`, `6/6` `no_loop` + closed `</think>` + `stop` on `multiturn`, and `6/6` closed `</think>` with low `3-gram` repeat on `sample_t06` (`think_chars` comparable to Q8/BF16 baseline). Note that on `tools` cases that omit file contents when `read_file` is attached (e.g. `T04`/`T05`), calling `read_file` first is valid anti-hallucination behavior — always compare `exact` against the reference pack rather than in isolation.

---

## 10. Brand, Visual Design & README Banner Standard

All README/docs SVG cards, headers, and visual assets follow one unified Material You Dark design language (no ad-hoc charts, no neon/glass Web3 styling, no generic AI gradients).

> **Canonical Generator Rule:** All README/docs banners (`faf-hero.svg`, `faf-decode.svg`, `faf-prefill.svg`) **MUST** be generated exclusively with [`tools/gen_readme_banners.py`](tools/gen_readme_banners.py). Do not hand-edit generated SVG XML or bake text using system fonts.
> ```bash
> python3 tools/gen_readme_banners.py --out-dir docs
> # Optional: --data release_numbers.json | --preview | --live-text
> ```

### 10.1 Layout & Grid Tokens
- **Canvas:** `880 px` wide, `240 px` tall per card (metric cards auto-grow vertically if more model families are added), transparent outside card boundaries (`alpha = 0`).
- **Floating Dual-Card Split:**
  - Left monolith: `x = 0..252` (`w = 252 px`), `rx = 26`, borderless.
  - Gutter: `10 px` transparent gap.
  - Right panel: `x = 262..880` (`w = 618 px`), `rx = 26`, `1 px` horizontal gradient stroke (`26–28%` neighbor color → `6%` white).
- **Vertical Alignment:** All stacked cards (`faf-hero`, `faf-decode`, `faf-prefill`) share the exact `252 / 262 px` seam so the column reads as one object.

### 10.2 Color Tokens (`MaterialYouDark` + `ice-iris`)
- **Left Monolith Vertical Gradient (`0% → 58% → 100%` across the 3-card stack):**
  - Top anchor (`0%`, Hero `faf`): `#ee7798` (`#3f0e22` ink)
  - Mid anchor (`58%`, Decode `decode`): `#e0b8f0` (`#2a1233` ink)
  - Bottom anchor (`100%`, Prefill `prefill`): `#a8c4f5` (`#171b30` ink)
  - *Rule:* Keep all 3 monoliths bright pastel with dark bold typography; never invert lower monoliths to dark plum/graphite.
- **Right Panel Ambient Fill (horizontal left→right bounce, subtle 3–8 step shift):**
  - Hero: `#231920 → #18161c` | Decode: `#201a26 → #17161e` | Prefill: `#191d28 → #16171f`
- **Accent Roles:**
  - Hero bottom inline icons (4 icons: `[=]` `0-ULP greedy`, `layers` `1M native`, `panel` `WebUI`, `nodes` `OpenAI · Anthropic`): `#e8b89a` (M3 Tertiary warm peach), optically centered to `13.5 px` text cap-height.
  - Hero silicon highlight & official mascot **Laf** (`pot1_derp_c`, diagonal `↙ · · ↗` pupils): `#ee7798`.
  - Decode open-column headers (`C1`, `C16`): `#e5bef7` (zero inner boxes, single vertical hairline).
  - Prefill pill headers (`16k ctx`, `32k ctx`, `128k ctx`): `#252630` fill, `#b4cbf7` text.
- **Anti-Cherry-Pick Rule (Option `A`):** Color encodes **row metric category in symmetric headers only**. Never highlight only `C16` or only one column's figures — **all** numeric values remain pure crisp white (`#efebf2` / `#eceef5`).

### 10.3 Typography & Vendored Font Assets
- **Typeface:** Official **`Google Sans`** (`Version 14.000`, `OFL-1.1`), vendored under [`third_party/fonts/google-sans/`](third_party/fonts/google-sans/) alongside `OFL.txt` and `TRADEMARKS.md`.
- **GitHub Compatibility:** GitHub strips external `@font-face` rules inside README SVGs, so release SVGs committed to `docs/` MUST have all text converted to `<path>` outlines (`<text>` count `0`) using an isolated `fontconfig` pointing exclusively at `third_party/fonts/google-sans/`.
- **WebUI Font:** `@fontsource-variable/roboto-flex` (`OFL-1.1`), pinned in `webui/frontend/package.json`.

### 10.4 Hero Content Rules & Hard Bans
- **Do include:** `faf`, `LLM inference engine`, `AMD STRIX HALO`, `AGPL-3.0`, `gfx1151 · RDNA 3.5 · Multi-agent`, `0-ULP greedy`, `1M native`, `WebUI`, `OpenAI · Anthropic`.
- **Never put in the Hero banner:**
  - Specific model family names (e.g., `Qwen`, `Mistral`) — keep Hero evergreen as families grow.
  - Release version numbers (e.g., `v2.3.0`) — GitHub Releases already displays the version.
  - Benchmark `tok/s` numbers — those belong strictly in `docs/faf-decode.svg` and `docs/faf-prefill.svg`.
  - Hardcoded RAM size (e.g., `128 GB`) — smaller unified-memory machines run HT3 / Qwen4 packs.
  - Shield icons / `isolated` copy on WebUI, globe icons on APIs, checkmark/certificate icons on `0-ULP`, or `compatible APIs` wording.
- **Scaling Benchmark Cards:** Show **one representative default config per model family** on the SVG cards; keep secondary quantizations/SSD vs RAM variants in Markdown tables and `docs/benchmarks/<X.Y.0>/`.

