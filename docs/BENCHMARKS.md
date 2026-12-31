# Comprehensive Production Benchmarks & Verification Suite

*Top summary covers the complete **`3.0.0`** suite (**63/63** raw JSONs across all 7 targets: ThinkingCap Qwen4-35B-A3B Speedy & Near-Native in both RAM and SSD modes, ThinkingCap Qwen 3.8 Flash Next, and Mistral 5 Nano Speedy HT4 & Near-Native — solo, agentic `E1..E11` `suffix=on/off`, Suite C, prefill `4k–128k` on **both `bf16` and `q8` KV**, multi-slot `1/2/4/6/8/12/16`, and mixed `3D+1P / 2D+2P / 1D+3P` at `chunk = 8192` (`16384` on Mistral 5), `chunk-shared = 512, prefill-yield = 4, kv-cache = bf16, gdn = exact, attention = bf16x2`). Detailed historical tables in Sections 2–6 and Section 9 reflect the **`1.8.0`** baseline; raw **`2.3.0`** / **`2.2.0`** / **`2.1.0`** / **`2.0.0`** suites remain in their respective folders.*

> **Benchmark cadence (`X.Y.Z`):** Full benchmark suites are re-measured on **major (`X`) and minor (`Y`)** releases only. Patch releases (`Z`, e.g. `2.1.1`) may ship targeted optimizations that make them faster than the preceding `X.Y.0` baseline without re-running the entire suite.

## 1. System Ground Truth & Hardware Baseline

All benchmark results documented herein were gathered on bare-metal hardware under production operating system conditions:

| Parameter | Hardware Specification |
|---|---|
| **Processor** | AMD Ryzen AI Max+ 395 (Strix Halo) |
| **GPU Architecture** | AMD RDNA 3.5 (`gfx1151`), 40 Compute Units (20 Dual CUs / WGPs), Wave32 |
| **Unified DRAM** | 128 GB Unified LPDDR5X-8533 on a 256-bit memory bus (~273.0 GB/s theoretical peak) |
| **Operating System** | Arch Linux (Linux Kernel 7.3-zen, x86_64) |
| **Kernel Command Line** | `ttm.pages_limit=31457280 amdgpu.gttsize=122880 amd_iommu=off transparent_hugepage=madvise` |
| **Models Benchmarked (`3.0.0`)** | **ThinkingCap Qwen4-35B-A3B** (`qwen4moe`, Speedy `24.24 GiB` & Near-Native `36.05 GiB`, RAM & SSD modes), **ThinkingCap Qwen 3.8 Flash Next** (`qwen4exp`, `65.5 GiB`, SSD mode), **Mistral 5 Nano** (`mistral5`, Speedy HT4 `51 GiB` & Near-Native `53 GiB`) |
| **KV Cache & Math Precision (`3.0.0`)** | Default **BF16 KV** (`kv-cache = bf16`) with **exact** GDN Option 1B (`FP16 hi+lo`, `~2.2e-7` rel L2) + **`bf16x2`** attention (`P_hi + P_lo`) + exact FP32 GDP; prefill also cross-measured on **Q8 KV** (`kv-cache = q8`). Precision shortcuts (`gdn-precision`, `attention-precision`, `gdp-precision`) were retired in `3.0.0`. |
| **Speculative Decoding** | Multi-Token Prediction (`mtp-draft = 7`, **`mtp-vocab-filter = en`** default since `1.8.0`), Two-Stage Act-PCA (`draft-head-2stage = on`, `lm-head-2stage = on` with **Subspace-Deflated Split-RaBitQ `z = 8.50`** in `3.0.0`), Lossless **Suffix Drafting** (`suffix-draft = on`, `suffix-draft-max = 10`, `suffix-min-match = 4`) |
| **Serving Configuration** | `3.0.0`: `chunk = 8192` (`16384` Mistral 5), `chunk-shared = 512`, `prefill-yield = 4`, `kv-cache = bf16` · `2.1.0–2.3.0`: `chunk = 8192`, `kv-cache = q8` · `prompt-cache = off` for sterile runs |

Raw JSON artifacts:
- **3.0.0 (Current — FULL 63/63 suite):** [`docs/benchmarks/3.0.0/`](benchmarks/3.0.0/) (`thinkingcap-qwen4-35b-a3b-speedy-ram`, `thinkingcap-qwen4-35b-a3b-speedy-ssd`, `thinkingcap-qwen4-35b-a3b-near-native-ram`, `thinkingcap-qwen4-35b-a3b-near-native-ssd`, `thinkingcap-qwen3.8-fn`, `mistral5-nano-speedy-ht4`, `mistral5-nano-near-native` × all 9 JSON suites incl. `bf16` & `q8` prefill)
- **2.3.0 (Previous — FULL 35/35 suite):** [`docs/benchmarks/2.3.0/`](benchmarks/2.3.0/) (`qwen4-35b-a3b-ram`, `qwen4-35b-a3b-ssd`, `thinking-cap-qwen3.8-fn`, `mistral5-nano-speedy-ht4`, `mistral5-nano-near-native` × all 7 JSON suites)
- **2.2.0 (Previous — FULL 35/35 suite):** [`docs/benchmarks/2.2.0/`](benchmarks/2.2.0/)
- **2.1.0 (solo & prefill only):** [`docs/benchmarks/2.1.0/`](benchmarks/2.1.0/)
- **2.0.0 (`solo`, `prefill`, `multislot`, `mixed`):** [`docs/benchmarks/2.0.0/`](benchmarks/2.0.0/)
- **Historical baselines:** [`docs/benchmarks/1.8.0/`](benchmarks/1.8.0/) · [`docs/benchmarks/1.7.1/`](benchmarks/1.7.1/) · [`docs/benchmarks/1.7.0/`](benchmarks/1.7.0/) · [`docs/benchmarks/1.5.0/`](benchmarks/1.5.0/) · [`docs/benchmarks/1.0.0/`](benchmarks/1.0.0/)

### Latest `3.0.0` Complete Suite Summary (`de89ba5`, `kv-cache = bf16`, `gdn = exact`, `attention = bf16x2`, `prompt-cache = off`)

#### A. Solo (`T = 0.0`, `n = 5`), Agentic `E1..E11` (`srv_tok_s`, `n = 5`), Suite C (`n = 3`), & Prefill on **`bf16` KV** (`4k–32k n = 5`, `64k–128k n = 3`)

| Config | Solo EN / All-6 (`tok/s`) | Agentic `off → on` (`srv_tok_s`) | `sfx` acc / tok | Suite C (`4`-slot) | `4k` warm *(cold)* | `16k` warm *(cold)* | `32k` warm | `64k` warm | `128k` warm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`thinkingcap-qwen4-35b-a3b-speedy-ram`** | **134.85 / 123.00** | 180.90 → **182.27** (+0.76%) | 1,128 / 2,616 | **178.21 ± 58.96** | **3,474.6** *(3,628.2)* | **3,604.0** *(3,609.5)* | **3,478.3** | **3,370.1** | **3,245.2** |
| **`thinkingcap-qwen4-35b-a3b-speedy-ssd`** | **134.42 / 122.58** | 180.83 → **181.44** (+0.34%) | 1,108 / 2,616 | **175.10 ± 54.75** | 3,286.6 *(2,588.3)* | **3,583.7** *(3,126.5)* | **3,466.4** | **3,362.5** | **3,239.7** |
| **`thinkingcap-qwen4-35b-a3b-near-native-ram`** | **113.84 / 104.19** | 153.08 → **155.87** (+1.82%) | 1,384 / 3,509 | **153.37 ± 43.47** | **3,375.4** *(3,483.7)* | **3,565.7** *(3,569.9)* | **3,448.0** | **3,343.0** | **3,222.3** |
| **`thinkingcap-qwen4-35b-a3b-near-native-ssd`** | **112.97 / 103.43** | 152.83 → **155.60** (+1.81%) | 1,400 / 3,509 | **151.81 ± 51.73** | 3,200.8 *(2,645.2)* | **3,541.7** *(3,094.5)* | **3,426.8** | **3,321.7** | **3,202.2** |
| **`thinkingcap-qwen3.8-fn`** | **95.92 / 87.38** | 116.20 → **117.66** (+1.25%) | 997 / 2,490 | **112.41 ± 42.48** | 1,770.7 *(1,501.9)* | **1,876.1** *(1,691.9)* | **1,815.4** | **1,807.6** | **1,791.6** |
| **`mistral5-nano-speedy-ht4`** | **110.71 / 104.12** | 137.13 → **148.01** (+7.93%) | 1,899 / 4,472 | **151.49 ± 52.26** | **2,642.8** *(2,659.0)* | **2,915.0** *(2,913.8)* | **2,864.0** | **2,772.0** | **2,651.5** |
| **`mistral5-nano-near-native`** | **81.65 / 75.74** | 103.06 → **113.49** (+10.12%) | 1,856 / 3,612 | **115.38 ± 39.70** | **2,573.2** *(2,578.5)* | **2,859.4** *(2,867.7)* | **2,810.0** | **2,717.1** | **2,606.2** |

*(Parity: `42/42` solo greedy `5/5` SHA-256 deterministic; `qwen4-speedy ram == ssd: 6/6`, `qwen4-near-native ram == ssd: 6/6`; `77/77` agentic `E1..E11` `suffix=off == suffix=on` exact bit-identical. Kernel audit at merge: `3,805 / 3,805` kernels, `0` spills. Note: Mistral 5 prefill uses `chunk = 16384`; Qwen uses `chunk = 8192`.)*

#### A2. Prefill Scaling Cross-Check on **`q8` KV** (`exact` GDN + `bf16x2` attn, `4k–32k n = 5`, `64k–128k n = 3`)

| Config | `4k` warm *(cold)* | `16k` warm *(cold)* | `32k` warm | `64k` warm | `128k` warm | Δ `128k` vs `bf16` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`thinkingcap-qwen4-35b-a3b-speedy-ram`** | 3,625.3 *(3,816.8)* | **3,891.7** *(3,897.1)* | **3,818.9** | **3,740.1** | **3,613.4** | +368.2 |
| **`thinkingcap-qwen4-35b-a3b-speedy-ssd`** | 3,609.8 *(3,762.0)* | **3,883.3** *(3,864.0)* | **3,811.0** | **3,733.7** | **3,608.4** | +368.8 |
| **`thinkingcap-qwen4-35b-a3b-near-native-ram`** | 3,540.4 *(3,680.2)* | **3,860.7** *(3,871.2)* | **3,790.5** | **3,711.1** | **3,589.0** | +366.6 |
| **`thinkingcap-qwen4-35b-a3b-near-native-ssd`** | 3,504.1 *(3,619.0)* | **3,833.7** *(3,816.8)* | **3,764.3** | **3,687.1** | **3,566.7** | +364.5 |
| **`thinkingcap-qwen3.8-fn`** | 1,824.6 *(1,592.6)* | **2,025.0** *(1,846.8)* | **2,020.3** | **2,005.3** | **1,980.5** | +189.0 |
| **`mistral5-nano-speedy-ht4`** | 2,638.1 *(2,658.2)* | **2,906.6** *(2,904.4)* | **2,858.1** | **2,769.0** | **2,649.0** | −2.5 |
| **`mistral5-nano-near-native`** | 2,563.4 *(2,599.3)* | **2,850.7** *(2,860.2)* | **2,808.4** | **2,715.0** | **2,603.7** | −2.5 |

#### B. Multi-Slot Concurrency Scaling (`1, 2, 4, 6, 8, 12, 16` Slots, `T = 0.6`, `n = 3`, `max_tokens = 256`, `kv = bf16`, EN Pool)

*Format: **`Agg Wall` (`total_tokens / wall_sec`)** / `(Sum Per-Slot decode_tps)` `[ITL p50 / p95 / p99 ms]`. Qwen uses `top_p=0.95, top_k=20, min_p=0`; Mistral 5 uses `top_p=1.0, top_k=0, min_p=0.005`.*

| Slots | `qwen4-speedy-ram` | `qwen4-speedy-ssd` | `qwen4-nn-ram` | `qwen4-nn-ssd` | `qwen3.8-fn` | `mistral5-speedy-ht4` | `mistral5-nn` |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **119.32 ± 6.71** *(125.25)* | **123.72 ± 12.17** *(129.55)* | **103.46 ± 14.93** *(108.22)* | **103.20 ± 14.83** *(107.91)* | **89.36 ± 11.74** *(95.38)* | **96.44 ± 9.33** *(102.72)* | **74.37 ± 6.71** *(78.44)* |
| **2** | **156.96 ± 23.08** *(166.68)* | **157.65 ± 19.51** *(162.65)* | **128.68 ± 16.00** *(139.70)* | **134.83 ± 14.29** *(142.03)* | **99.03 ± 14.74** *(112.72)* | **143.15 ± 30.78** *(168.69)* | **108.87 ± 17.85** *(124.96)* |
| **4** | **182.30 ± 15.33** *(206.38)* | **176.11 ± 16.70** *(199.48)* | **152.67 ± 8.95** *(171.27)* | **154.86 ± 10.70** *(172.57)* | **117.27 ± 9.27** *(139.40)* | **182.14 ± 14.37** *(230.07)* | **139.99 ± 5.18** *(168.83)* |
| **6** | **216.97 ± 3.37** *(255.03)* | **209.08 ± 1.34** *(241.14)* | **172.85 ± 3.02** *(204.02)* | **176.48 ± 4.68** *(201.72)* | **137.57 ± 4.40** *(172.12)* | **200.82 ± 10.45** *(248.61)* | **152.21 ± 3.96** *(186.84)* |
| **8** | **241.94 ± 6.48** *(284.91)* | **235.95 ± 7.85** *(282.35)* | **195.48 ± 5.68** *(225.86)* | **192.28 ± 6.95** *(226.24)* | **146.55 ± 6.27** *(177.53)* | **218.88 ± 13.34** *(266.54)* | **159.10 ± 1.46** *(196.60)* |
| **12** | **298.90 ± 11.25** *(379.89)* | **300.32 ± 5.74** *(375.62)* | **247.32 ± 9.89** *(296.51)* | **241.56 ± 9.10** *(293.92)* | **193.73 ± 2.62** *(254.26)* | **255.99 ± 14.53** *(318.55)* | **174.35 ± 9.01** *(214.99)* |
| **16** | **339.48 ± 8.88** *(405.49)* `[6.0/122/131]` | **338.72 ± 5.03** *(409.50)* `[5.0/122/183]` | **279.07 ± 3.10** *(334.84)* `[5.1/153/222]` | **275.15 ± 11.25** *(329.64)* `[5.9/153/234]` | **213.29 ± 10.13** *(260.22)* `[4.4/200/211]` | **279.65 ± 1.76** *(333.22)* `[75.1/87/130]` | **196.44 ± 7.62** *(239.91)* `[104.4/120/178]` |

#### C. Mixed Concurrency Isolation (`chunk = 8192` / `16384`, `chunk-shared = 512`, `prefill-yield = 4`, `kv = bf16`, `16k` prefill, `n = 3`)

| Config | `3D + 1P` (dec/slot · pref agg · p50/p95/max ms) | `2D + 2P` | `1D + 3P` |
| :--- | :---: | :---: | :---: |
| **`thinkingcap-qwen4-35b-a3b-speedy-ram`** | **32.00 ± 0.96** · 1,299.6 · 41.9 / 253.3 / 387.7 | **38.50 ± 0.52** · 1,393.9 · 38.0 / 248.1 / 359.9 | **41.12 ± 4.37** · 1,940.6 · 27.4 / 237.3 / 340.2 |
| **`thinkingcap-qwen4-35b-a3b-speedy-ssd`** | **31.33 ± 0.48** · 1,274.7 · 43.6 / 257.2 / 370.3 | **37.79 ± 0.63** · 1,392.2 · 38.1 / 249.6 / 357.8 | **41.69 ± 4.60** · 1,834.2 · 29.2 / 237.1 / 336.5 |
| **`thinkingcap-qwen4-35b-a3b-near-native-ram`** | **25.78 ± 0.19** · 1,148.4 · 50.3 / 282.7 / 434.0 | **32.80 ± 0.50** · 1,241.3 · 45.0 / 277.7 / 423.2 | **36.97 ± 4.29** · 1,835.6 · 34.0 / 268.1 / 397.0 |
| **`thinkingcap-qwen4-35b-a3b-near-native-ssd`** | **27.15 ± 1.42** · 1,126.3 · 50.8 / 286.1 / 458.8 | **32.56 ± 0.58** · 1,246.1 · 44.2 / 277.7 / 421.4 | **40.32 ± 5.21** · 1,611.3 · 32.5 / 268.1 / 431.6 |
| **`thinkingcap-qwen3.8-fn`** | **18.46 ± 0.28** · 699.0 · 66.7 / 510.5 / 740.0 | **21.91 ± 0.33** · 759.5 · 58.3 / 499.4 / 729.1 | **27.32 ± 3.41** · 965.3 · 41.4 / 478.0 / 672.3 |
| **`mistral5-nano-speedy-ht4`** | **19.28 ± 0.61** · 1,150.7 · 34.2 / 348.4 / 379.3 | **22.90 ± 0.70** · 1,202.9 · 30.8 / 342.5 / 369.9 | **23.37 ± 2.49** · 1,456.4 · 24.3 / 336.3 / 363.1 |
| **`mistral5-nano-near-native`** | **18.01 ± 0.37** · 1,028.7 · 45.7 / 362.6 / 416.6 | **21.35 ± 0.56** · 1,069.7 · 42.3 / 359.4 / 429.0 | **25.00 ± 1.81** · 1,200.0 · 34.2 / 350.3 / 405.6 |

#### D. `lm-head-2stage` Subspace-Deflated Split-RaBitQ (`z = 8.50`) Fallback Telemetry (`3.0.0`)

- **Greedy (`T = 0.0`, `suffix_off` runs):** `qwen4-speedy-ram: 0.32%` (`45 / 14,146`), `qwen4-speedy-ssd: 0.32%` (`45 / 14,145`), `qwen4-nn-ram: 0.19%` (`35 / 18,784`), `qwen4-nn-ssd: 0.19%` (`35 / 18,818`), `qwen3.8-fn: 0.52%` (`70 / 13,572`), `mistral5-speedy-ht4: 0.59%` (`155 / 26,244`), `mistral5-nn: 0.79%` (`165 / 20,931`).
- **Multi-Slot (`1..16`, `T = 0.6`):**
  - **Mistral 5 (`min_p=0.005, top_k=0`):** `speedy-ht4: 0.42%` (`206 / 49,189`), `near-native: 0.46%` (`220 / 48,004`) — matches `2.3.0` multi-slot throughput.
  - **Qwen (`top_p=0.95, top_k=20`):** `qwen4-speedy-ram: 26.52%` (`15,223 / 57,410`), `qwen4-speedy-ssd: 26.63%` (`15,198 / 57,073`), `qwen4-nn-ram: 26.98%` (`15,417 / 57,133`), `qwen4-nn-ssd: 26.92%` (`15,487 / 57,535`), `qwen3.8-fn: 27.11%` (`14,631 / 53,969`). Under wide `top_p=0.95` flat rows, the strict `z = 8.50` bound (audited for `0` misses across `6.512T` evaluations) falls back to exact Full Q8 ~27% of the time, accounting for the Qwen `C16` delta vs. `2.3.0` (`kGuardCSigma = 6.2`). Tuning the flat-row bypass/threshold is tracked as a follow-up.
- **Main mixed run (`solo + agentic + suite C + mixed`):** `qwen4-speedy-ram: 12.41%` (`6,921 / 55,762`), `qwen4-speedy-ssd: 12.13%` (`6,870 / 56,655`), `qwen4-nn-ram: 10.75%` (`6,254 / 58,181`), `qwen4-nn-ssd: 11.13%` (`6,922 / 62,207`), `qwen3.8-fn: 14.81%` (`8,578 / 57,904`), `mistral5-speedy-ht4: 0.35%` (`231 / 65,407`), `mistral5-nn: 0.38%` (`238 / 63,359`).

### Previous `2.3.0` Complete Suite Summary (`0439c0d`, `chunk = 8192, chunk-shared = 512, prefill-yield = 4, kv-cache = q8, prompt-cache = off`)

#### A. Solo (`T = 0.0`, `n = 5`), Agentic `E1..E11` (`srv_tok_s`, `n = 5`), Suite C (`n = 3`), & Prefill (`4k–32k n = 5`, `64k–128k n = 3`)

| Config | Solo EN / All-6 (`tok/s`) | Agentic `off → on` (`srv_tok_s`) | `sfx` acc / tok | Suite C (`4`-slot) | `4k` warm *(cold)* | `16k` warm *(cold)* | `32k` warm | `64k` warm | `128k` warm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen4-35b-a3b-ram`** | **134.57 / 123.78** | 180.61 → **184.09** (+1.93%) | 1,050 / 3,770 | 201.12 ± 7.26 | **3,744.5** *(3,998.6)* | **3,948.7** *(3,948.8)* | **3,894.5** | **3,806.5** | **3,691.7** |
| **`qwen4-35b-a3b-ssd`** | **134.64 / 123.79** | 180.41 → **184.21** (+2.11%) | 1,050 / 3,770 | **203.19 ± 3.12** | 3,575.5 *(2,818.4)* | **3,940.7** *(3,432.6)* | **3,885.1** | **3,802.1** | **3,689.3** |
| **`thinking-cap-qwen3.8-fn`** | **90.11 / 82.84** | 116.40 → **118.75** (+2.02%) | 953 / 2,532 | **127.77 ± 2.36** | 1,837.2 *(1,634.0)* | **2,032.9** *(1,878.7)* | **2,023.5** | **1,998.2** | **1,970.0** |
| **`mistral5-nano-speedy-ht4`** | **107.20 / 100.11** | 127.84 → **139.64** (+9.23%) | 1,202 / 3,669 | **162.84 ± 0.93** | **2,523.6** *(2,598.3)* | **2,632.0** *(2,636.2)* | **2,618.1** | **2,546.8** | **2,465.5** |
| **`mistral5-nano-near-native`** | **79.52 / 73.85** | 102.66 → **110.32** (+7.46%) | 1,253 / 3,673 | **132.23 ± 7.53** | **2,513.5** *(2,559.6)* | **2,599.6** *(2,607.2)* | **2,579.3** | **2,502.9** | **2,424.3** |

*(Parity: `30/30` solo greedy `5/5` SHA-256 deterministic, `qwen4 ram == ssd: 6/6`; `55/55` agentic `E1..E11` `suffix=off == suffix=on` exact bit-identical; `68/68` `bare (AR) == MTP-7 == suffix-draft` across all 4 distinct weights. Kernel audit: `3,619 / 3,619` kernels, `0` spills.)*

#### B. Multi-Slot Concurrency Scaling (`1, 2, 4, 6, 8, 12, 16` Slots, `T = 0.6`, `n = 3`, `max_tokens = 256`, EN Pool)

*Format: **`Agg Wall` (`total_tokens / wall_sec`)** / `(Sum Per-Slot decode_tps)` `[ITL p50 / p95 / p99 ms]`. Qwen uses `top_p=0.95, top_k=20, min_p=0`; Mistral 5 uses `top_p=1.0, top_k=0, min_p=0.005`.*

| Slots | `qwen4-35b-a3b-ram` | `qwen4-35b-a3b-ssd` | `thinking-cap-qwen3.8-fn` | `mistral5-nano-speedy-ht4` | `mistral5-nano-near-native` |
| ---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **136.08 ± 4.83** *(143.45)* | **137.28 ± 11.76** *(144.67)* | **92.88 ± 12.58** *(98.33)* | **102.60 ± 3.89** *(108.62)* | **72.35 ± 9.73** *(75.87)* |
| **2** | **160.03 ± 34.08** *(215.44)* | **172.22 ± 16.84** *(181.71)* | **106.22 ± 9.85** *(117.74)* | **138.94 ± 26.72** *(157.39)* | **105.44 ± 14.38** *(120.70)* |
| **4** | **207.82 ± 16.70** *(238.85)* | **200.41 ± 6.85** *(231.23)* | **122.95 ± 5.09** *(148.59)* | **181.70 ± 10.84** *(222.55)* | **141.60 ± 7.70** *(170.86)* |
| **6** | **240.25 ± 7.37** *(285.90)* | **239.40 ± 5.37** *(286.91)* | **144.53 ± 3.73** *(179.89)* | **201.96 ± 4.16** *(241.10)* | **150.83 ± 7.56** *(191.26)* |
| **8** | **266.84 ± 12.10** *(321.83)* | **271.74 ± 7.86** *(316.07)* | **155.34 ± 6.58** *(191.78)* | **203.63 ± 12.55** *(270.04)* | **159.41 ± 11.36** *(194.13)* |
| **12** | **347.34 ± 10.85** *(435.38)* | **337.03 ± 8.75** *(427.45)* | **200.98 ± 10.48** *(265.00)* | **266.16 ± 17.11** *(330.47)* | **179.16 ± 13.51** *(222.79)* |
| **16** | **396.60 ± 4.88** *(482.28)* `[0.6/105/172]` | **395.48 ± 17.66** *(473.88)* `[0.7/108/169]` | **225.35 ± 4.68** *(286.73)* `[0.5/185/196]` | **282.09 ± 11.53** *(358.07)* `[65.8/82.6/101]` | **198.19 ± 2.67** *(245.37)* `[105/117/180]` |

#### C. Mixed Concurrency Isolation (`chunk = 8192, chunk-shared = 512, prefill-yield = 4`, `16k` prefill, `n = 3`)

| Config | `3D + 1P` (dec/slot · pref agg · p50/p95/max ms) | `2D + 2P` | `1D + 3P` |
| :--- | :---: | :---: | :---: |
| **`qwen4-35b-a3b-ram`** | **34.88 ± 0.48** · 1,410.7 · 41.4 / 246.0 / 342.5 | **38.98 ± 0.45** · 1,547.7 · 36.1 / 230.6 / 341.3 | **46.32 ± 5.09** · 1,993.3 · 30.0 / 224.9 / 335.7 |
| **`qwen4-35b-a3b-ssd`** | **33.24 ± 0.87** · 1,399.8 · 44.6 / 242.4 / 346.3 | **39.32 ± 0.80** · 1,550.0 · 35.8 / 231.3 / 337.9 | **37.07 ± 13.64** · 2,322.8 · 29.3 / 225.3 / 1,182.6 |
| **`thinking-cap-qwen3.8-fn`** | **20.17 ± 0.39** · 746.7 · 85.8 / 478.9 / 651.8 | **23.13 ± 0.42** · 809.2 · 62.2 / 472.1 / 641.8 | **29.36 ± 2.10** · 976.3 · 51.1 / 448.5 / 632.5 |
| **`mistral5-nano-speedy-ht4`** | **19.25 ± 0.88** · 1,119.1 · 34.8 / 359.8 / 392.7 | **21.36 ± 0.35** · 1,178.0 · 30.9 / 351.4 / 384.1 | **23.97 ± 2.06** · 1,357.6 · 25.1 / 346.4 / 370.8 |
| **`mistral5-nano-near-native`** | **17.15 ± 0.84** · 994.7 · 47.3 / 379.4 / 447.9 | **20.81 ± 0.39** · 1,044.9 · 42.4 / 369.5 / 414.8 | **18.52 ± 1.44** · 1,446.0 · 33.9 / 360.8 / 428.5 |

#### D. `lm-head-2stage` v3 Adaptive Guard Telemetry (`2.3.0`, post-`#22` recalibration)

- **Greedy (`T = 0.0`, `sfxoff + bare` runs):** **`0.00%`** fallback (`2 / 127,886` checked rows).
- **Mixed + Multi-Slot (`T = 0.6`, `sfxon` runs):** `qwen4-ram: 0.01%` (`10 / 115,931`, down from `22.87%`), `qwen4-ssd: 0.01%` (`14 / 115,169`, down from `30.13%`), `qwen3.8: 0.00%` (`3 / 115,421`, down from `12.88%`), `mistral5-speedy-ht4: 0.03%` (`27 / 104,314`, down from `4.90%`), `mistral5-near-native: 0.02%` (`23 / 111,112`, down from `4.67%`).

### Previous `2.2.0` Complete Suite Summary (`139d698`, `chunk = 8192, chunk-shared = 512, prefill-yield = 4, prompt-cache = off`)

#### A. Solo (`T = 0.0`, `n = 5`), Agentic `E1..E11` (`srv_tok_s`, `n = 5`), Suite C (`n = 3`), & Prefill (`4k–32k n = 5`, `64k–128k n = 3`)

| Config | Solo EN / All-6 (`tok/s`) | Agentic `off → on` (`srv_tok_s`) | `sfx` acc / tok | Suite C (`4`-slot) | `4k` warm *(cold)* | `16k` warm *(cold)* | `32k` warm | `64k` warm | `128k` warm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen4-35b-a3b-ram`** | **136.33 / 125.22** | 177.96 → **182.21** (+2.39%) | 960 / 3,483 | **205.03 ± 1.19** | 3,309.1 *(3,573.2)* | **3,653.8** *(3,651.6)* | **3,614.1** | **3,529.6** | **3,426.0** |
| **`qwen4-35b-a3b-ssd`** | 133.90 / 122.42 | 178.23 → 181.84 (+2.03%) | 967 / 3,483 | 198.73 ± 4.46 | 3,168.2 *(2,615.1)* | 3,644.7 *(3,187.9)* | 3,607.0 | 3,529.6 | 3,425.9 |
| **`thinking-cap-qwen3.8-fn`** | **89.82 / 82.58** | 116.22 → **117.70** (+1.28%) | 958 / 2,497 | **127.13 ± 4.36** | 1,760.2 *(1,391.7)* | **1,941.3** *(1,696.7)* | **1,928.5** | **1,900.4** | **1,870.5** |
| **`mistral5-nano-speedy-ht4`** | **94.03 / 87.63** | 107.06 → **116.60** (+8.91%) | 1,329 / 3,843 | **131.06 ± 3.88** | **2,083.4** *(2,127.7)* | **2,136.2** *(2,145.0)* | **2,104.9** | **2,036.4** | **1,948.0** |
| **`mistral5-nano-near-native`** | 74.78 / 69.26 | 91.32 → 99.80 (+9.29%) | 1,621 / 4,469 | 113.11 ± 6.89 | 2,048.2 *(2,103.1)* | 2,129.3 *(2,130.4)* | 2,105.1 | 2,043.8 | 1,953.4 |

*(Parity: `30/30` solo greedy `5/5` SHA-256 deterministic; `55/55` agentic `E1..E11` `suffix=off == suffix=on` exact bit-identical; `68/68` `bare (AR) == MTP-7 == suffix-draft` across all 4 weights. Note: Mistral 5 emits complete tool calls in one SSE chunk, so `srv_tok_s` is reported instead of client chunk-rate.)*

#### B. Multi-Slot Concurrency Scaling (`1, 2, 4, 6, 8, 12, 16` Slots, `T = 0.6`, `n = 3`, `max_tokens = 256`, EN Pool)

*Format: **`Agg Wall` (`total_tokens / wall_sec`)** / `(Sum Per-Slot decode_tps)` `[ITL p50 / p95 / p99 ms]`. Qwen uses `top_p=0.95, top_k=20, min_p=0`; Mistral 5 uses `top_p=1.0, top_k=0, min_p=0.005`.*

| Slots | `qwen4-35b-a3b-ram` | `qwen4-35b-a3b-ssd` | `thinking-cap-qwen3.8-fn` | `mistral5-nano-speedy-ht4` | `mistral5-nano-near-native` |
| ---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 114.70 ± 6.82 *(120.05)* | 111.44 ± 6.28 *(116.48)* | 87.09 ± 10.85 *(91.86)* | 85.82 ± 4.65 *(90.23)* | 67.70 ± 9.99 *(70.98)* |
| **2** | 143.70 ± 15.98 *(156.71)* | 142.82 ± 13.27 *(150.81)* | 91.39 ± 8.66 *(103.19)* | 111.38 ± 14.81 *(126.25)* | 90.28 ± 16.50 *(104.32)* |
| **4** | 166.67 ± 8.95 *(187.93)* | 168.89 ± 8.58 *(191.74)* | 111.29 ± 4.22 *(130.00)* | 130.28 ± 12.59 *(174.97)* | 113.15 ± 4.73 *(142.01)* |
| **6** | 186.40 ± 1.44 *(214.77)* | 188.34 ± 4.75 *(219.82)* | 130.45 ± 1.65 *(158.48)* | 151.73 ± 6.31 *(190.63)* | 124.02 ± 6.57 *(157.54)* |
| **8** | 202.87 ± 9.06 *(229.29)* | 200.76 ± 6.23 *(231.54)* | 138.48 ± 8.61 *(164.50)* | 165.12 ± 10.70 *(206.65)* | 130.59 ± 4.08 *(162.76)* |
| **12** | 239.79 ± 2.63 *(281.60)* | 236.31 ± 1.17 *(284.93)* | 173.05 ± 3.98 *(221.01)* | 197.61 ± 5.60 *(247.13)* | 150.77 ± 5.46 *(184.20)* |
| **16** | **257.01 ± 4.56** *(307.25)* `[9.9/169/254]` | **263.56 ± 3.33** *(304.01)* `[10.5/174/241]` | **191.57 ± 3.30** *(234.99)* `[5.2/229/252]` | **212.59 ± 9.03** *(268.99)* `[90.5/108/159]` | **161.08 ± 2.88** *(197.92)* `[127/146/252]` |

#### C. Mixed Concurrency Isolation (`chunk = 8192, chunk-shared = 512, prefill-yield = 4`, `16k` prefill, `n = 3`)

| Config | `3D + 1P` (dec/slot · pref agg · p50/p95/max ms) | `2D + 2P` | `1D + 3P` |
| :--- | :---: | :---: | :---: |
| **`qwen4-35b-a3b-ram`** | **28.11 ± 0.69** · 1,170.3 · 37.1 / 277.5 / 396.9 | **31.97 ± 0.12** · 1,306.2 · 27.7 / 269.6 / 400.3 | **35.93 ± 5.20** · 1,874.9 · 21.3 / 257.5 / 375.0 |
| **`qwen4-35b-a3b-ssd`** | **30.04 ± 0.59** · 1,170.5 · 35.6 / 272.5 / 400.2 | **32.21 ± 0.77** · 1,332.7 · 28.1 / 263.9 / 406.2 | **35.58 ± 5.41** · 1,929.8 · 21.1 / 254.9 / 373.1 |
| **`thinking-cap-qwen3.8-fn`** | **17.54 ± 0.02** · 676.8 · 60.6 / 513.9 / 726.7 | **20.54 ± 0.17** · 733.5 · 46.4 / 505.8 / 701.7 | **27.87 ± 2.07** · 895.0 · 44.3 / 487.3 / 682.0 |
| **`mistral5-nano-speedy-ht4`** | **16.31 ± 0.22** · 947.6 · 42.1 / 406.8 / 459.5 | **18.38 ± 0.26** · 1,001.9 · 36.8 / 402.0 / 527.7 | **19.38 ± 4.62** · 1,221.9 · 27.1 / 387.3 / 470.9 |
| **`mistral5-nano-near-native`** | **15.51 ± 0.30** · 874.4 · 52.6 / 414.2 / 481.8 | **18.51 ± 0.04** · 916.1 · 46.8 / 412.3 / 582.5 | **19.76 ± 0.52** · 1,134.9 · 36.2 / 396.5 / 605.3 |

#### D. `lm-head-2stage` v3 Adaptive Guard Telemetry (`kGuardCSigma = 6.2`)

- **Greedy (`T = 0.0`, `sfxoff` runs):** **`0.00%`** fallback on all 5 configs (`0 / 103,942` checked rows).
- **Mixed + Multi-Slot (`T = 0.6`, `sfxon` runs):** `qwen4-ram: 22.87%` (`26,176 / 114,442`), `qwen4-ssd (resume window): 30.13%` (`7,428 / 24,655`), `qwen3.8: 12.88%` (`14,127 / 109,685`), `mistral5-speedy-ht4: 4.90%` (`5,258 / 107,293`), `mistral5-near-native: 4.67%` (`5,388 / 115,318`). Replacing hardcoded `kGuardCSigma = 6.2` with held-out calibrated `(m0, kappa)` + bounded per-slot EMA boost is planned for `2.2.1`.

### Previous `2.1.0` Solo & Prefill Summary (`chunk = 8192`, `prompt-cache = off`)

*Measured on bare-metal AMD Strix Halo (`gfx1151`, 128 GB LPDDR5X-8533) using `tools/bench/bench_solo_sterile.py` (`T = 0.0`, `n = 5`) and `tools/bench/bench_prefill_scaling.py` (non-repeating `serve/*.cpp + serve/*.hpp` corpus; `n = 5` for `4k–32k`, `n = 3` for `64k–128k`). Every model passed `100.000%` SHA-256 determinism across all 5 trials.*

| Config | Solo EN / All-6 (`tok/s`) | `4k` warm *(cold)* | `16k` warm *(cold)* | `32k` warm | `64k` warm | `128k` warm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen4-35b-a3b-ram`** (`ngram-in-ram = on`) | **132.77 / 122.01** | **3,359.0** *(3,649.2)* | **3,652.8** *(3,658.8)* | **3,600.1** | **3,515.5** | **3,397.2** |
| **`qwen4-35b-a3b-ssd`** (`ngram-in-ram = off`) | 132.01 / 121.28 | 3,155.8 *(2,493.9)* | 3,636.2 *(3,013.6)* | 3,591.2 | 3,515.1 | 3,398.8 |
| **`thinking-cap-qwen3.8-fn`** (`ngram-in-ram = off`) | **89.06 / 81.77** | **1,805.7** *(1,882.7)* | **1,938.4** *(1,937.2)* | **1,921.9** | **1,894.7** | **1,856.8** |
| **`mistral5-nano-speedy-ht4`** (`weights_speedy_ht4.faf`) | **84.66 / 78.66** | **2,093.9** *(2,114.0)* | **2,136.6** *(2,138.0)* | **2,089.3** | **2,022.5** | **1,940.2** |
| **`mistral5-nano-near-native`** (`weights_near_native.faf`) | 70.46 / 65.80 | 1,894.3 *(1,780.4)* | 2,004.9 *(2,005.1)* | 2,035.2 | 1,992.4 | 1,915.2 |

*(Notes: `thinking-cap-qwen3.8-fn` numbers reflect the `runtime/qweight.hpp` fix restricting `packed_rm` to `Q5/Q6 G=32, N >= 4096` — disabling `Q4` `packed_rm` recovered `+60..75 tok/s` across `16k–128k` and eliminated a `+186 ms` non-aligned `M` penalty in `dense_lin`. Within `2.1.0`, every model is `5/5` deterministic and `qwen4-35b-a3b-ram == qwen4-35b-a3b-ssd` `6/6` SHA-256 bit-identically. Cross-version SHA-256 vs `2.0.0` differs as expected: `qwen4` switched to `chat-template = qwen4` (`0/6`), `mistral5-nano` enabled `gdp-precision = half-u` WY/UT WMMA and DSA v2 (`1/6` on both packs), and the `2.1.0` Qwen 3.8 FN run matches `1.8.0` on `P1` (`d4e53aafaf`) rather than `2.0.0` (`2bdbe9e3fb`, `1/6` — captured against a different Qwen 3.8 checkpoint).)*

---

## 2. Single-Stream (Solo) Performance & Determinism (`1.8.0`)

- **Execution Profile:** 1 Active Slot, Greedy Decoding (`T = 0.0`, `top_p = 1.0`, `top_k = 1`, `seed = 2281488`).
- **Draft Vocabulary Filter:** Default `mtp-vocab-filter = en` (~93k English/code draft rows; full 248k verifier unchanged).
- **Sterile Condition:** Prompt-cache snapshot substitution disabled (`prompt-cache = off`). Clean cold prefill on every run.
- **Protocol:** `n = 5` consecutive measurement trials per prompt (+ 1 untimed hardware warmup ping).
- **Determinism Standard:** Dynamic SHA-256 hash match across all 5 trials (no hardcoded hashes).

| Task | Domain / Subject | Qwen4-35B-A3B (`tok/s`, TTFT, SHA-256) | Qwen 3.8 Flash Next (`tok/s`, TTFT, SHA-256) |
|---|---|---|---|
| **P1** | Systems & Concurrency (Python 3.12 DAG) | **108.70 ± 0.06** · 55.9 ms · `f03c69...` (100%) | **98.60 ± 0.11** · 83.4 ms · `d4e53a...` (100%) |
| **P2** | Formal Mathematics (Riemann-Lebesgue Lemma) | **133.61 ± 0.11** · 50.4 ms · `66350c...` (100%) | **105.67 ± 0.08** · 77.7 ms · `9f51ac...` (100%) |
| **P3** | Linux Kernel Internals (4-Level Page Walk) | **106.22 ± 0.09** · 56.6 ms · `f283ce...` (100%) | **76.93 ± 0.12** · 87.0 ms · `3edcbd...` (100%) |
| **P4** | Russian Technical Translation & Stylistics *(out-of-filter)* | **64.15 ± 0.02** · 54.3 ms · `9ea9b8...` (100%) | **45.70 ± 0.02** · 88.4 ms · `ce0bd7...` (100%) |
| **P5** | Adversarial Abstention & Tool Dispatch | **111.91 ± 0.02** · 55.1 ms · `3acc7e...` (100%) | **71.45 ± 0.01** · 91.4 ms · `59a66b...` (100%) |
| **P6** | Agentic Engine Architecture & DRR Arbiter | **104.79 ± 0.03** · 58.8 ms · `f3a11c...` (100%) | **72.41 ± 0.01** · 91.4 ms · `acc93d...` (100%) |
| **GRAND MEAN** | **EN Prompts (`P1–P3, P5–P6`; excl. P4)** | **113.05 tok/s** · **55.3 ms** · **100.000% MATCH** | **85.01 tok/s** · **86.2 ms** · **100.000% MATCH** |

*Note on `P4` (Russian) & `mtp-vocab-filter = en`:* Starting in `1.8.0`, all `deploy/*.conf` files and standard benchmark runs use `mtp-vocab-filter = en` by default, so **Grand Mean** is computed across `P1–P3, P5–P6` (excluding `P4`). Because Cyrillic tokens are not in the `en` draft shortlist, `P4` falls back more often to single-token steps (`64.15` / `45.70 tok/s` vs `101.35` / `72.12 tok/s` under `all` in `1.7.1`) while remaining 100% lossless (`100.000%` SHA-256 determinism). For Russian workloads, set `mtp-vocab-filter = en+ru`.

### 2.1 MTP Vocabulary Filter: Universal `all` vs Localized `en+ru` (Historical 1.0.0 Ablation on 125B)

The engine provides `--mtp-vocab-filter` to control the vocabulary coverage of the MTP draft head without affecting the full base model vocabulary (`--lm-head-2stage` / full Q8 verifier always evaluates the full 248,320-token vocabulary, preserving 100.000% Bit-Identity `H_all == H_en_ru`). On `1.0.0` (legacy Q4 draft head on 125B), pruning from `all` (248,320 rows, 357.6 MB) to `en+ru` (160,904 rows, 231.7 MB) cut draft latency from 2.11 ms to 1.57 ms (**+4.4% to +4.6%** decode throughput). With `--draft-head-2stage on` (default since `1.5.0`), the candidate shortlist already cuts draft latency further, while `en+ru` remains recommended for English/Russian production deployments.

---

## 3. Agentic Tool-Call Suite (`E1–E11`, `suffix-draft = off` vs `on`, `1.8.0`)

- **Execution Profile:** 1 Active Slot, `T = 0.0`, `n = 5` trials per case (`prompt-cache = off`, `suffix-draft-max = 10`, `suffix-min-match = 4`).
- **Script:** [`tools/bench_agentic_tools.py`](../tools/bench_agentic_tools.py) (`--suite B --trials 5`), covering `edit`, `edit_batch`, `apply_patch`, parallel `grep_search`/`read_file`/`bash`, full-file refactor (`E5`), and tool abstention (`E11`).
- **Determinism:** All 11 cases are **100.000% deterministic** across all 5 trials in both `suffix-draft = off` and `suffix-draft = on`.

| Case | Workflow | Qwen4-35B-A3B (`off` → `on`, Δ) | Qwen 3.8 Flash Next (`off` → `on`, Δ) |
|---|---|---|---|
| **E1** | `edit` (`kernels/hc.hip` check + comment) | 136.83 ± 0.13 → **150.45 ± 0.03** (**+9.95%**) | 125.01 ± 0.12 → 124.80 ± 0.14 (-0.16%) |
| **E2** | `edit` (multi-file `SuffixIndex` + config) | 209.64 ± 0.18 → 189.85 ± 0.11 (-9.44%) | 124.36 ± 0.10 → **141.22 ± 0.13** (**+13.56%**) |
| **E3** | `edit` (clang `-Wshorten-64-to-32` fix) | 143.38 ± 0.35 → **169.37 ± 0.04** (**+18.12%**) | 137.01 ± 0.06 → 127.02 ± 0.17 (-7.29%) |
| **E4** | `edit` (add 2 unit tests in `main()`) | 157.80 ± 0.28 → 153.78 ± 0.06 (-2.55%) | 147.31 ± 0.09 → **188.68 ± 0.59** (**+28.08%**) |
| **E5** | Full-file refactor (`suffix_draft.hpp`, no tools) | 185.45 ± 0.38 → **237.60 ± 0.09** (**+28.12%**) | 121.57 ± 0.13 → **147.56 ± 0.03** (**+21.38%**) |
| **E6** | `edit_batch` (3 batched replacements) | 185.57 ± 0.55 → **199.61 ± 0.53** (+7.57%) | 126.45 ± 0.24 → **129.50 ± 0.23** (+2.41%) |
| **E7** | `apply_patch` (unified diff on `server_config.cpp`) | 178.74 ± 0.39 → **184.02 ± 0.21** (+2.95%) | 152.41 ± 0.07 → 122.96 ± 0.10 (-19.32%) |
| **E8** | Parallel exploration (`grep_search` + `read_file` + `bash`) | 190.70 ± 0.34 → **190.87 ± 0.29** (+0.09%) | 140.91 ± 0.08 → 140.68 ± 0.18 (-0.17%) |
| **E9** | Compound `bash` (build + test + `git diff`) | 182.18 ± 0.39 → **225.98 ± 0.45** (**+24.04%**) | 139.75 ± 0.21 → **146.09 ± 0.18** (+4.53%) |
| **E10** | `edit` (`CMakePresets.json` `strix-asan`) | 194.74 ± 0.24 → **196.95 ± 0.28** (+1.14%) | 133.25 ± 0.14 → **134.19 ± 0.02** (+0.70%) |
| **E11** | Tool abstention (direct prose answer) | 112.25 ± 0.15 → 112.21 ± 0.13 (-0.04%) | 70.29 ± 0.07 → 70.26 ± 0.06 (-0.04%) |
| **GRAND MEAN** | **Mean (Geomean Ratio)** | **170.66 → 182.79 tok/s (+7.11%, `1.0670×`)** | **128.94 → 133.90 tok/s (+3.85%, `1.0323×`)** |

---

## 4. Prefill Context Scaling (`1.8.0`, 1 Slot)

Evaluated on non-repeating C++ source repository files (`serve/*.cpp`, `serve/*.hpp`) at `T = 0.0` (`chunk = 4096`, `prompt-cache = off`), comparing cold NVMe lookahead reads with warm RAM/PLE cache (`n = 5` for 4k–32k, `n = 3` for 64k–128k):

| Context Target | Evaluated Tokens | Qwen4-35B-A3B (Cold NVMe / Warm RAM / TTFT) | Qwen 3.8 Flash Next (Cold NVMe / Warm RAM / TTFT) |
|---|---|---|---|
| **4k Context** | 4,147 / 4,146 tok | 2,317.8 / **3,038.4 ± 352.8 tok/s** (1.47 s, n = 5) | 1,425.9 / **1,664.1 ± 116.0 tok/s** (2.65 s, n = 5) |
| **16k Context** | 15,684 / 15,682 tok | 3,004.8 / **3,279.6 ± 2.8 tok/s** (4.95 s, n = 5) | 1,685.4 / **1,791.1 ± 0.4 tok/s** (9.01 s, n = 5) |
| **32k Context** | 30,324 / 30,326 tok | 3,277.6 / **3,278.0 ± 1.1 tok/s** (9.41 s, n = 5) | 1,778.4 / **1,778.6 ± 0.4 tok/s** (17.28 s, n = 5) |
| **64k Context** | 60,399 tokens | 3,233.0 / **3,234.7 ± 1.1 tok/s** (18.57 s, n = 3) | 1,766.1 / **1,764.8 ± 0.6 tok/s** (34.01 s, n = 3) |
| **128k Context** | 124,853 / 124,857 tok | 3,090.8 / **3,089.5 ± 0.7 tok/s** (40.81 s, n = 3) | 1,716.5 / **1,716.9 ± 0.1 tok/s** (73.36 s, n = 3) |

*Note on I/O Lookahead:* On prompts ≥ 16k, Cold NVMe and Warm RAM prefill throughput are virtually identical (< 1% delta) because the engine's `set_lookahead` thread asynchronously reads chunk `k+1` from NVMe into pinned host memory while chunk `k` executes on the GPU compute units.

---

## 5. Multi-Slot Concurrency Scaling (`1.8.0`, 1, 2, 4 Slots)

- **Execution Profile:** Concurrent multi-agent execution across slots (`T = 0.6`, `n = 3` full measurement trials after untimed warmup).
- **Prompts:** Parallel dispatch over the EN prompt pool (`P1–P3, P5–P6`, excluding `P4` under default `mtp-vocab-filter = en`).

| Active Slots | Qwen4-35B-A3B (Agg / Per-Slot / ITL p50 / p95) | Qwen 3.8 Flash Next (Agg / Per-Slot / ITL p50 / p95) |
|---|---|---|
| **1 Slot** | **113.74 ± 13.16 tok/s** (119.46/slot · 0.1 / 29.1 ms) | **82.84 ± 6.65 tok/s** (87.23/slot · 0.1 / 41.7 ms) |
| **2 Slots** | **148.69 ± 15.30 tok/s** (85.23/slot · 0.1 / 44.4 ms) | **101.84 ± 17.45 tok/s** (57.30/slot · 0.1 / 72.5 ms) |
| **4 Slots** | **167.58 ± 6.87 tok/s** (**46.81/slot** · 0.2 / 66.9 ms) | **121.66 ± 14.86 tok/s** (**37.27/slot** · 0.2 / 103.0 ms) |

---

## 6. Mixed Concurrency Isolation (`1.8.0`) & Chunk Pareto Frontier (`1.0.0` Study)

### Production Default (`1.8.0`, `chunk = 4096, chunk-shared = 1024, prefill-yield = 2`)
Evaluated strictly inside the mutual contention window (decoders continuously looped with `max_tokens = 512` to prevent early EOS idle tails; token counts proportionally weighted by server SSE `usage.completion_tokens`, `n = 3` trials):

| Profile | Qwen4-35B-A3B (Dec/Slot · Prefill Agg · Step p50/p95 · Max) | Qwen 3.8 Flash Next (Dec/Slot · Prefill Agg · Step p50/p95 · Max) |
|---|---|---|
| **3D + 1P** | **15.47 ± 1.60** · **2,243.7 ± 57.7** · 66.6 / 402.9 ms · **470.8 ms** | **10.42 ± 0.96** · **1,257.4 ± 15.2** · 256.3 / 747.8 ms · **808.0 ms** |
| **2D + 2P** | **16.91 ± 0.64** · **2,326.5 ± 18.5** · 47.4 / 399.2 ms · **421.3 ms** | **9.66 ± 0.36** · **1,309.8 ± 3.7** · 76.2 / 732.8 ms · **767.1 ms** |
| **1D + 3P** | **20.89 ± 1.31** · **2,429.7 ± 21.1** · 31.0 / 384.6 ms · **400.9 ms** | **13.70 ± 1.05** · **1,362.3 ± 5.5** · 48.8 / 704.3 ms · **2,151.4 ms** |

### AR Multi-Slot Scaling (`--mtp off`) & `AR == MTP4` Greedy Parity (`1.7.1 → 1.8.0`)
In `1.8.0`, autoregressive (`--mtp off`) decode steps are batched across concurrent slots (`C1/C2/C4`, `T = 0.0`, `n = 3`) and `hc_down` / `attention_gqa` reductions are aligned so greedy `MTP4` matches `AR` bit-for-bit across all 8 test prompts (`P1–P6`, `4K Code`, `32K Prose`):

| Metric | Qwen4-35B-A3B (`1.7.1 → 1.8.0`) | Qwen 3.8 Flash Next (`1.7.1 → 1.8.0`) |
|---|---|---|
| **AR 1 Slot (`C1`)** | `66.21 → 68.35 tok/s` (`+3.2%`) | `42.98 → 44.23 tok/s` (`+2.9%`) |
| **AR 2 Slots (`C2`)** | `66.71 →` **`102.56 tok/s`** (**`+53.7%`**) | `43.28 →` **`65.64 tok/s`** (**`+51.7%`**) |
| **AR 4 Slots (`C4`)** | `66.59 →` **`138.88 tok/s`** (**`+108.6%`**) | `43.20 →` **`87.26 tok/s`** (**`+102.0%`**) |
| **`AR == MTP4` Greedy Parity** | `1/8 →` **`8/8 (100%)`** | `4/8 →` **`8/8 (100%)`** |

### Architectural Reference: Chunk Saturation Knee & Triad (`1.0.0` Study on 125B, `docs/benchmarks/1.0.0/`)
Why `(chunk = 4096, chunk-shared = 1024)` is the production default (swept on `Qwen 3.8 Flash Next` 125B in `1.0.0`, [`docs/benchmarks/1.0.0/benchmark_chunk_pareto.json`](benchmarks/1.0.0/benchmark_chunk_pareto.json)):

1. **Solo Compute Saturation Knee (`chunk`):** `4096` captures the RDNA 3.5 compute saturation knee (`1,819.5 tok/s` monotonic on 16k vs `1,668.0` at `2048` and `1,907.2` at `8192`).
2. **MoE Routing Mathematics (`chunk-shared`):** With 512 fine-grained experts and `top-k = 10`, `chunk-shared = 256` sends only ~5 tokens per expert (degrading prefill by `-58.5%` and bloating makespan from `20.8 s` to `56.1 s`), whereas `chunk-shared = 1024` sustains ~20 tokens per expert while bounding steady-state decode step p95 under ~750 ms on 125B (~400 ms on 35B).
3. **1D + 3P Max ITL:** During the ~44s prefill window, when the single decoder transitions between looped queries, an isolated prefill slot can execute one solo `4096`-token quantum (~2.3s on 125B) before the GpuArbiter detects renewed decode concurrency and returns to `chunk-shared = 1024`.

---

## 7. UMA Memory Footprint & Partitioning (128 GB Allocation)

On AMD Strix Halo, CPU and GPU share 128 GB Unified LPDDR5X DRAM on a 256-bit bus. Memory buffers are statically allocated and validated at engine startup to completely avoid Linux direct page reclaim storms:

| Memory Component | Qwen4-35B-A3B (`35B`) | Qwen 3.8 Flash Next (`125B`) | Mistral 5 Nano (`95B`, `speedy_ht4`) | Engineering Function |
|---|---|---|---|---|
| **Model Weights (`weights.faf` + `vision.faf`)** | **~24.9 GiB** (19.5%) | **~66.3 GiB** (51.8%) | **~53.5 GiB** (41.8%) | Resident in GPU-accessible DRAM ([35B](WEIGHTS_QWEN4_35B_A3B.md) / [125B](WEIGHTS_QWEN3.8_FLASH_NEXT.md) / [Mistral 5](WEIGHTS_MISTRAL5_NANO.md)) |
| **Paged KV Cache Pool (`KvPagePool`, Q8, 4 slots)** | **~27.9 GiB** (21.8%) (`2M pool, 1M/slot`) | **~16.3 GiB** (12.7%) (`1M pool, 512k/slot`) | **~15.5 GiB** (12.1%) (`2M pool, 1M/slot`) | Pre-committed Q8 PagedAttention KV pool (`2M` total / `1M` per slot on 35B & Mistral 5; `1M` total / `512k` per slot on 125B) |
| **Prompt Cache RAM Tier (Hot Snapshots)** | **~57.2 GiB** (44.7%) | **~27.5 GiB** (21.5%) | **~46.8 GiB** (36.6%) | In-memory KV snapshot tier for instant multi-turn agent switching (`low-memory = adapt`) |
| **Prompt Cache Checkpoints & Deltas** | ~2.2 GiB (1.7%) | ~2.2 GiB (1.7%) | ~2.2 GiB (1.7%) | Per-conversation turn checkpoints + delta snapshots in RAM/disk |
| **PLE NVMe Streamer Row Cache** | ~2.5 GiB (1.9%) | ~3.0 GiB (2.3%) | **0.0 GiB** (0.0%) | 16,777,216 dynamic n-gram hot rows cached in RAM (`ngram-cache-rows = 16777216`; Mistral 5 uses no n-gram table) |
| **Working Scratch, Staging & Per-Slot State** | ~5.3 GiB (4.1%) | ~4.7 GiB (3.7%) | ~2.0 GiB (1.6%) | KV8 prefill staging, QSA/DSA score buffers, per-slot GDN/GDP recurrent states, and `chunk = 8192` GEMM/WMMA workspaces |
| **Kernel Headroom & Linux OS Safety Margin** | 8.0 GiB (6.3%) | 8.0 GiB (6.3%) | 8.0 GiB (6.3%) | Protected headroom for Linux kernel slabs, TCP sockets, and direct reclaim safety (`prompt-cache-ram-margin-gib = 8`, `amdgpu.gttsize=122880`) |
| **Total Physical DRAM** | **128.0 GiB** | **128.0 GiB** | **128.0 GiB** | **Guaranteed zero direct memory reclaim storms** |

---

## 8. OpenAI Responses API (`/v1/responses`) Multi-Turn Savings

The engine natively supports incremental session state via `previous_response_id` over both HTTP and WebSocket (`ws://`):

```mermaid
%%{init: {'sequence': {'mirrorActors': false}}}%%
sequenceDiagram
    autonumber
    actor Client as Codex CLI / OpenCode 2
    participant Engine as faf-server (/v1/responses)
    participant GPU as AMD Strix Halo (128 GB UMA)

    Note over Client,Engine: Turn 1: Cold Repository Ingestion (15,000 tokens)
    Client->>Engine: POST /v1/responses (full repository context, prompt_cache=on)
    Engine->>GPU: Full prefill (15,000 tokens @ ~1,789 tok/s = 8.4s)
    Engine-->>Client: Streaming response + response.id: "resp_step1"

    Note over Client,Engine: Turn 2: Agent Tool Execution (Delta: 35 tokens)
    Client->>Engine: POST /v1/responses (previous_response_id: "resp_step1", tool_output)
    Engine->>GPU: Reuses 100% of live KV cache on GPU (Delta prefill: 35 tokens @ 0.02s)
    Engine-->>Client: Instant streaming response (TTFT: 24 ms instead of 8.4 s)
```

- **Cold Turn (Turn 1):** Ingests 15,000 tokens of file contents and system prompts (~4.7 s on 35B, ~8.4 s on 125B).
- **Subsequent Turns (Turns 2..N):** Client sends only new tool outputs (`previous_response_id`). The server matches the live GPU session and prefills **only the 20–50 token delta in < 25 ms**, eliminating 99.8% of redundant prefill computation.

---

## 9. Reproducibility Standard Commands

Use the single stdlib-only CLI entrypoint ([`tools/faf_bench.py`](../tools/faf_bench.py)) against any server started with `prompt-cache = off`:

```bash
# Quick smoke (P1..P6 greedy determinism n=2 + agentic sanity E1..E11)
python3 tools/faf_bench.py quick --url http://127.0.0.1:5300

# Full standardized suite (solo, prefill, multislot, mixed, agentic, stress)
python3 tools/faf_bench.py all --url http://127.0.0.1:5300 --out bench_report.json
```

Individual suites are also selectable as subcommands (`solo`, `prefill`, `multislot`, `mixed`, `agentic`, `stress`) or invoked directly via `tools/bench/` and `tools/`. Developer C++/HIP kernel microbenchmarks live separately under [`tools/microbench/`](../tools/README.md).

```bash
MODEL=qwen4-35b-a3b   # or qwen3.8-flash-next
OUT=docs/benchmarks/1.8.0/$MODEL

# 1. Solo Sterile Benchmark (1 slot, T=0.0, n=5, prompt-cache=off)
python3 tools/bench/bench_solo_sterile.py --trials 5 --output $OUT/benchmark_solo_sterile_n5.json

# 2. Agentic Tool-Call Suite E1-E11 (1 slot, T=0.0, n=5, suffix-draft=on/off)
python3 tools/bench_agentic_tools.py --model $MODEL --suite B --trials 5 --out $OUT/benchmark_agentic_e1_e11.json

# 3. Prefill Context Scaling Benchmark on C++ codebase (4k-128k)
# Between model runs, drop page cache & compact memory so ttm_pool allocates 2 MiB (order 9) pages:
sudo sh -c 'sync && echo 3 > /proc/sys/vm/drop_caches && echo 1 > /proc/sys/vm/compact_memory'
python3 tools/bench/bench_prefill_scaling.py --repo . --reset-cache --output $OUT/benchmark_prefill_scaling.json

# 4. Multi-Slot Concurrency Benchmark (1, 2, 4 slots, T=0.6, n=3)
python3 tools/bench/bench_multislot_scaling.py --trials 3 --output $OUT/benchmark_multislot_scaling.json

# 5. Mixed Concurrency Isolation Benchmark (3D + 1P / 2D + 2P / 1D + 3P)
python3 tools/bench/bench_mixed_concurrency.py --trials 3 --output $OUT/benchmark_mixed_4096_1024.json
```
