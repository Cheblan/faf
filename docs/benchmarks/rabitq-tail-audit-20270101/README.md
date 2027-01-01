# Split-RaBitQ 15T Certification Audit Data Pack (PR #115, `385c574`)

Audits [`Cheblan/faf` PR #115](https://github.com/Cheblan/faf/pull/115) (`perf/rabitq-sampled` @ `385c57447a3102ca68fa713d774a45c979635e81`) on AMD Strix Halo (`gfx1151`, ROCm `10.2.0`) with `cmake --preset prod` (`audit_rabitq_tail` SHA-256 `848c7c3e5f4207d2d7c0249f5b43126b86d34e4a3786097879e037505ba47e7f`, `tools/audit_kernels.py --max-spills 0`: **`3,861 / 3,861` kernels, `0` warnings, `0` spills**).

> **Progress (2/3 models complete — `10.04T` stage evals PASS):**
> - `qwen4moe` (`R=512 [hi=64 q8, lo=448 rot-Q4]`): **COMPLETE — PASS** (`2.510T` pairs/stage, `5.021T` evals)
> - `qwen4exp` (`R=256 [hi=64 q8, lo=192 rot-Q4]`): **COMPLETE — PASS** (`2.510T` pairs/stage, `5.021T` evals)
> - `mistral5` (`R=256 [hi=64 q8, lo=192 rot-Q4]`): actively running (~58% complete, `cs_viol=0, z85_miss=0`); will be appended when finished.

### Key Headlines (Across Completed `10.042T` Stage Evaluations)
- **Pre-flight gates (both models):** `exact_q8` vs `linear_q8` selftest **`diff_bits=0, max_abs=0`**; cold `T=0.0` Bit-ID precheck (`short/CJK/14K/32K`): **`9/9` matched, `0` mismatches**.
- **Fallbacks & safety:** **`fallback_rows = 0` (`0.00%`)**, **`sub_hi_cs_violations = 0`**, **`nan_inf_rows = 0`**, **`overflow_pos = 0`**, **`suspected_bitflips = 0`** across all 7 domains and all 3 context buckets (including `2,251,456` `ctx_32k+` rows combined).
- **Misses at `z = 6.0 / 7.0 / 8.0 / 8.5`:** **`0 / 0 / 0 / 0`** across all 7 sampling criteria (`argmax, top20, top40, top64, minp005, minp05, topp95`) on both `s0` and `s2` for both models.
- **Headroom to `z = 8.50`:** `qwen4moe` worst residual **`-7.0346σ`** (`s2`, **`1.47σ` margin**); `qwen4exp` worst residual **`-7.1540σ`** (`s2`, **`1.35σ` margin**).
- **Outlier reproducibility (`outliers.jsonl.gz`, 10k capped each):** `qwen4moe` `max_gpu_diff=0.00e+00, max_cpu_fp64_diff=0.00e+00`; `qwen4exp` `max_gpu_diff=0.00e+00, max_cpu_fp64_diff=1.00e-05`.

---

## 1. Per-Model Summary (`z = 8.5`, `x_bits = 6`, `seed = 0x5241424954513132`, `batch_t = 32`)

| Metric | `qwen4-35b-a3b-speedy` (`qwen4moe`) | `qwen3.8-flash-next` (`qwen4exp`) |
| :--- | :---: | :---: |
| **Config (`N / n_valid / K / P / R / hi / lo`)** | `248,320 / 248,077 / 2048 / 2048 / 512 / 64 / 448` | `248,320 / 248,077 / 2560 / 2560 / 256 / 64 / 192` |
| **Status / Elapsed** | `COMPLETE` (`12,985.2 s` / `3.61 h`) | `COMPLETE` (`16,473.3 s` / `4.58 h`) |
| **Rows (`decode_rows`)** | `10,119,520` (`36,192`) | `10,119,520` (`36,192`) |
| **Pairs per stage (`s0`, `s2`)** | **`2,510,420,163,040`** | **`2,510,420,163,040`** |
| **Rate (`rows/s` / `M pairs/s`)** | `779.3` / `193.3` | `614.3` / `152.4` |
| **`fallback_rows` / `cs_viol` / `NaN` / Bit-flips** | **`0 / 0 / 0 / 0`** | **`0 / 0 / 0 / 0`** |
| **`surv0` (`p50 / p95 / p99 / max`)** | `11 / 3,703 / 22,764 / 106,118` | `33 / 5,771 / 40,885 / 186,163` |
| **`surv2` (`p50 / p95 / p99 / max`)** | `1 / 159 / 581 / 6,295` | `3 / 405 / 1,012 / 23,838` |
| **`s0` (`mean / var / skew / kurt`)** | `+0.00039 / 0.99659 / +0.00023 / 2.99702` | `+0.00064 / 0.99730 / -0.00029 / 2.99745` |
| **`s0` `[min_z, max_z]`** | `[-6.5995, +6.7146]` | `[-6.7349, +7.0188]` |
| **`s2` (`mean / var / skew / kurt`)** | **`+0.00152 / 0.99283 / -0.00062 / 2.99708`** | **`+0.00039 / 0.99221 / -0.00073 / 2.99690`** |
| **`s2` `[min_z, max_z]`** | `[-7.0346, +6.9397]` | `[-7.1540, +6.7440]` |
| **Misses at `z = 5.0` (`s0` / `s2`)** | `top20=2, top40=1, topp95=1` / `top64=1` | `top40=7, top64=29, topp95=1` / `top40=3, top64=1, topp95=2` |
| **Misses at `z = 6.0 / 7.0 / 8.0 / 8.5`** | **`0 / 0 / 0 / 0`** | **`0 / 0 / 0 / 0`** |
| **Row-max `s0` (`p50/p95/p99/p99.9/p99.99`)** | `4.55 / 5.05 / 5.40 / 5.75 / 6.00` | `4.55 / 5.05 / 5.30 / 5.65 / 5.95` |
| **Row-max `s2` (`p50/p95/p99/p99.9/p99.99`)** | `4.55 / 5.05 / 5.35 / 5.70 / 6.15` | `4.55 / 5.05 / 5.35 / 5.75 / 6.05` |
| **End temp / `MemAvailable` during run** | `71.0 °C` / `84.0 GiB` | `73.0 °C` / `38.5 GiB` |

---

## 2. Empirical One-Sided Tail CDF (`count_pos`) vs. `exp(-z²/2)` (`E`) and Ideal Gaussian `erfc(z/√2)/2` (`G`)

| `z >=` | Q4 `s0` | Q4 `s2` | Q3.8 `s0` | Q3.8 `s2` |
| :---: | :---: | :---: | :---: | :---: |
| **`2.0`** | `56,704,378,500` (`0.167×E`, `0.993×G`) | `56,264,817,237` (`0.166×E`, `0.985×G`) | `56,805,723,998` (`0.167×E`, `0.995×G`) | `56,015,236,907` (`0.165×E`, `0.981×G`) |
| **`3.0`** | `3,310,567,479` (`0.119×E`, `0.977×G`) | `3,255,070,597` (`0.117×E`, `0.961×G`) | `3,320,053,061` (`0.119×E`, `0.980×G`) | `3,230,956,163` (`0.116×E`, `0.953×G`) |
| **`4.0`** | `75,217,898` (`0.089×E`, `0.946×G`) | `72,304,131` (`0.086×E`, `0.909×G`) | `76,015,353` (`0.090×E`, `0.956×G`) | `71,808,254` (`0.085×E`, `0.903×G`) |
| **`5.0`** | `643,635` (`0.069×E`, `0.894×G`) | `610,843` (`0.065×E`, `0.849×G`) | `573,159` (`0.061×E`, `0.796×G`) | `580,919` (`0.062×E`, `0.807×G`) |
| **`5.5`** | `51,999` (`0.077×E`, `1.091×G`) | `33,686` (`0.050×E`, `0.707×G`) | `24,586` (`0.036×E`, `0.516×G`) | `44,000` (`0.065×E`, `0.923×G`) |
| **`6.0`** | `926` (`0.024×E`, `0.374×G`) | `2,072` (`0.054×E`, `0.837×G`) | `682` (`0.018×E`, `0.275×G`) | `1,216` (`0.032×E`, `0.491×G`) |
| **`6.5`** | `3` (`0.002×E`, `0.030×G`) | `63` (`0.038×E`, `0.625×G`) | `49` (`0.029×E`, `0.486×G`) | `8` (`0.005×E`, `0.079×G`) |
| **`7.0`** | **`0`** (`0.000×E`, `0.000×G`) | **`0`** (`0.000×E`, `0.000×G`) | `1` (`0.017×E`, `0.311×G`) | **`0`** (`0.000×E`, `0.000×G`) |
| **`7.5` / `8.0` / `8.5`** | **`0`** | **`0`** | **`0`** | **`0`** |

---

## 3. Per-Domain & Per-Context Breakdown (`fb=0, cs=0, nan=0` on every slice)

| Slice | Rows (each) | Q4 `s0` `[min, max]` (`k`) | Q4 `s2` `[min, max]` (`k`) | Q3.8 `s0` `[min, max]` (`k`) | Q3.8 `s2` `[min, max]` (`k`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `code` | `1,627,488` | `[-6.512, +6.449]` (`2.9967`) | `[-6.561, +6.651]` (`2.9974`) | `[-6.356, +7.019]` (`2.9965`) | `[-7.154, +6.470]` (`2.9973`) |
| `prose` | `1,101,600` | `[-6.455, +6.565]` (`2.9977`) | `[-6.264, +6.316]` (`2.9982`) | `[-6.569, +6.739]` (`2.9974`) | `[-6.496, +6.516]` (`2.9970`) |
| `math` | `1,617,088` | `[-6.582, +6.442]` (`2.9970`) | `[-6.545, +6.548]` (`2.9969`) | `[-6.614, +6.575]` (`2.9978`) | `[-7.044, +6.569]` (`2.9972`) |
| `ru` | `1,138,112` | `[-6.162, +6.715]` (`2.9965`) | `[-6.398, +6.790]` (`2.9973`) | `[-6.735, +6.790]` (`2.9977`) | `[-6.635, +6.376]` (`2.9977`) |
| `cjk` | `1,476,736` | `[-6.600, +6.510]` (`2.9964`) | `[-6.600, +6.431]` (`2.9971`) | `[-6.433, +6.486]` (`2.9954`) | `[-6.609, +6.744]` (`2.9966`) |
| `tool_calls` | `1,508,352` | `[-6.314, +6.476]` (`2.9978`) | `[-7.035, +6.349]` (`2.9985`) | `[-6.540, +6.506]` (`2.9973`) | `[-6.751, +6.476]` (`2.9968`) |
| `adversarial` | `1,650,144` | `[-6.516, +6.433]` (`2.9971`) | `[-6.472, +6.940]` (`2.9948`) | `[-6.354, +6.292]` (`2.9998`) | `[-6.437, +6.454]` (`2.9958`) |
| `ctx_lt_4k` | `3,107,968` | `[-6.582, +6.715]` (`2.9974`) | `[-6.938, +6.940]` (`2.9970`) | `[-6.614, +7.019]` (`2.9977`) | `[-7.044, +6.744]` (`2.9974`) |
| `ctx_16k` | `5,885,824` | `[-6.600, +6.433]` (`2.9969`) | `[-7.035, +6.651]` (`2.9971`) | `[-6.735, +6.790]` (`2.9974`) | `[-6.751, +6.516]` (`2.9967`) |
| `ctx_32k+` | `1,125,728` | `[-6.230, +6.395]` (`2.9966`) | `[-6.549, +6.603]` (`2.9972`) | `[-6.378, +6.422]` (`2.9971`) | `[-7.154, +6.251]` (`2.9965`) |

## Files Included

Each model folder (`qwen4-35b-a3b-speedy/`, `qwen3.8-flash-next/`) contains:
- `env.txt` — sanitized build/runtime metadata (no hostnames/IPs)
- `summary.json` — full final checkpoint with global/domain/context breakdowns and `miss_by_z`
- `hist_stage0.csv` — full Stage 0 z-error histogram (`0.05` bins)
- `hist_stage2.csv` — full Stage 2 z-error histogram (`0.05` bins)
- `hist_rowmax.csv` — per-row max `|z|` histogram
- `outliers.jsonl.gz` — first `10,000` verified outlier records (`gzip -9`)
- `run.log` — complete stdout log including `selftest`, `bitid`, and 60s progress lines
