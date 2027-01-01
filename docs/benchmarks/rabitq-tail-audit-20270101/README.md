# Split-RaBitQ 15T Certification Audit — `qwen4moe` Data Pack (PR #115, `385c574`)

**Verdict for `qwen4moe` (`R=512 [hi=64 q8, lo=448 rot-Q4]`): PASS** — **`2.510 trillion`** `(row, token)` pairs per stage (**`5.021 trillion`** stage evaluations) across **`10,119,520`** real hidden-state rows (`36,192` live decode rows) on AMD Strix Halo (`gfx1151`, ROCm `10.2.0`), auditing [`Cheblan/faf` PR #115](https://github.com/Cheblan/faf/pull/115) (`perf/rabitq-sampled` @ `385c57447a3102ca68fa713d774a45c979635e81`).

> **Scope note (1/3 of 15T run):** This initial pack publishes the completed `qwen4moe` certification run immediately for PR #115 review. The remaining two models (`qwen4exp` `R=256/64/192` and `mistral5` `R=256/64/192`, `2.5T` pairs/stage each) are actively running and will be appended once complete.

### Key Headlines (`qwen4-35b-a3b-speedy`)
- **Build & kernels:** `cmake --preset prod`, `audit_rabitq_tail` SHA-256 `848c7c3e5f4207d2d7c0249f5b43126b86d34e4a3786097879e037505ba47e7f`, `tools/audit_kernels.py --max-spills 0`: **`3,861 / 3,861` kernels, `0` warnings, `0` spills**.
- **Pre-flight gates:** `exact_q8` vs `linear_q8` selftest **`diff_bits=0, max_abs=0`**; cold `T=0.0` Bit-ID precheck (`short/CJK/14K/32K`): **`9/9` matched, `0` mismatches**.
- **Fallbacks & safety:** **`fallback_rows = 0` (`0.00%`)**, **`sub_hi_cs_violations = 0`**, **`nan_inf_rows = 0`**, **`overflow_pos = 0`**, **`suspected_bitflips = 0`** across all 7 domains and all 3 context buckets (including `1,125,728` `ctx_32k+` rows).
- **Misses at `z = 6.0 / 7.0 / 8.0 / 8.5`:** **`0 / 0 / 0 / 0`** across all 7 sampling criteria (`argmax, top20, top40, top64, minp005, minp05, topp95`) on both `s0` and `s2`.
- **Misses at `z = 5.0`:** `s0`: `top20=2, top40=1, topp95=1` (`0` `argmax/top64/minp005/minp05`); `s2`: `top64=1` (`0` on all other 6 criteria).
- **Headroom to `z = 8.50`:** worst residual across `2.510T` pairs/stage was **`-7.0346σ`** / **`+6.9397σ`** (`s2`, **`1.47σ` below `8.50`**) and **`+6.7146σ`** (`s0`, **`1.79σ` below `8.50`**).
- **Reproducibility (`outliers.jsonl.gz`):** All `10,000` logged records (capped; `max_abs_z_logged = 6.67344`) reproduced with **`max_gpu_diff = 0.00e+00`** and **`max_cpu_fp64_diff = 0.00e+00`**.

---

## 1. Run Summary (`z = 8.5`, `x_bits = 6`, `seed = 0x5241424954513132`, `batch_t = 32`)

| Metric | `qwen4-35b-a3b-speedy` (`ThinkingCap-Qwen4-35B-A3B-faf`) |
| :--- | :---: |
| **Config (`N / n_valid / K / P / R / hi / lo`)** | `248,320 / 248,077 / 2048 / 2048 / 512 / 64 / 448` |
| **Status / Elapsed** | `COMPLETE` (`12,985.2 s` / `3.61 h`) |
| **Rows (`decode_rows`)** | `10,119,520` (`36,192`) |
| **Pairs per stage (`s0`, `s2`)** | **`2,510,420,163,040`** (`5.021T` total stage evals) |
| **Rate (`rows/s` / `M pairs/s`)** | `779.3` / `193.3` |
| **`fallback_rows` / `cs_viol` / `NaN` / Bit-flips** | **`0 / 0 / 0 / 0`** |
| **`surv0` (`p50 / p95 / p99 / max`)** | `11 / 3,703 / 22,764 / 106,118` |
| **`surv2` (`p50 / p95 / p99 / max`)** | `1 / 159 / 581 / 6,295` |
| **`s0` (`mean / var / skew / kurt`)** | `+0.00039 / 0.99659 / +0.00023 / 2.99702` |
| **`s0` `[min_z, max_z]`** | `[-6.5995, +6.7146]` |
| **`s2` (`mean / var / skew / kurt`)** | **`+0.00152 / 0.99283 / -0.00062 / 2.99708`** |
| **`s2` `[min_z, max_z]`** | `[-7.0346, +6.9397]` |
| **Row-max `s0` (`p50 / p95 / p99 / p99.9 / p99.99`)** | `4.55 / 5.05 / 5.40 / 5.75 / 6.00` |
| **Row-max `s2` (`p50 / p95 / p99 / p99.9 / p99.99`)** | `4.55 / 5.05 / 5.35 / 5.70 / 6.15` |
| **Peak temp / `MemAvailable` during run** | `71.0 °C` end (`74–80 °C` run) / `84.0 GiB` |

---

## 2. Empirical One-Sided Tail CDF (`count_pos`) vs. `exp(-z²/2)` (`E`) and Ideal Gaussian `erfc(z/√2)/2` (`G`)

| `z >=` | `s0` count | `s0` vs `E` / `G` | `s2` count | `s2` vs `E` / `G` |
| :---: | :---: | :---: | :---: | :---: |
| **`2.0`** | `56,704,378,500` | `0.167×E` / `0.993×G` | `56,264,817,237` | `0.166×E` / `0.985×G` |
| **`3.0`** | `3,310,567,479` | `0.119×E` / `0.977×G` | `3,255,070,597` | `0.117×E` / `0.961×G` |
| **`4.0`** | `75,217,898` | `0.089×E` / `0.946×G` | `72,304,131` | `0.086×E` / `0.909×G` |
| **`5.0`** | `643,635` | `0.069×E` / `0.894×G` | `610,843` | `0.065×E` / `0.849×G` |
| **`5.5`** | `51,999` | `0.077×E` / `1.091×G` | `33,686` | `0.050×E` / `0.707×G` |
| **`6.0`** | `926` | `0.024×E` / `0.374×G` | `2,072` | `0.054×E` / `0.837×G` |
| **`6.5`** | `3` | `0.002×E` / `0.030×G` | `63` | `0.038×E` / `0.625×G` |
| **`7.0`** | **`0`** | `0.000×E` / `0.000×G` | **`0`** | `0.000×E` / `0.000×G` |
| **`7.5` / `8.0` / `8.5`** | **`0`** | `0.000×E` / `0.000×G` | **`0`** | `0.000×E` / `0.000×G` |

*Note: `s0` stays strictly below `1.10×G` everywhere and drops to `0.374×G` at `6.0σ` and `0.030×G` at `6.5σ`. `s2` stays strictly sub-Gaussian at every threshold (`<= 0.985×G`), hitting `0.625×G` at `6.5σ` and `0` events `>= 7.0σ`.*

---

## 3. Per-Domain & Per-Context Breakdown

| Slice | Rows | `fb` / `cs` / `nan` | `s0` `[min_z, max_z]` (`kurt`) | `s2` `[min_z, max_z]` (`kurt`) |
| :--- | :---: | :---: | :---: | :---: |
| `code` | `1,627,488` | `0 / 0 / 0` | `[-6.512, +6.449]` (`2.9967`) | `[-6.561, +6.651]` (`2.9974`) |
| `prose` | `1,101,600` | `0 / 0 / 0` | `[-6.455, +6.565]` (`2.9977`) | `[-6.264, +6.316]` (`2.9982`) |
| `math` | `1,617,088` | `0 / 0 / 0` | `[-6.582, +6.442]` (`2.9970`) | `[-6.545, +6.548]` (`2.9969`) |
| `ru` | `1,138,112` | `0 / 0 / 0` | `[-6.162, +6.715]` (`2.9965`) | `[-6.398, +6.790]` (`2.9973`) |
| `cjk` | `1,476,736` | `0 / 0 / 0` | `[-6.600, +6.510]` (`2.9964`) | `[-6.600, +6.431]` (`2.9971`) |
| `tool_calls` | `1,508,352` | `0 / 0 / 0` | `[-6.314, +6.476]` (`2.9978`) | `[-7.035, +6.349]` (`2.9985`) |
| `adversarial` | `1,650,144` | `0 / 0 / 0` | `[-6.516, +6.433]` (`2.9971`) | `[-6.472, +6.940]` (`2.9948`) |
| `ctx_lt_4k` | `3,107,968` | `0 / 0 / 0` | `[-6.582, +6.715]` (`2.9974`) | `[-6.938, +6.940]` (`2.9970`) |
| `ctx_16k` | `5,885,824` | `0 / 0 / 0` | `[-6.600, +6.433]` (`2.9969`) | `[-7.035, +6.651]` (`2.9971`) |
| `ctx_32k+` | `1,125,728` | `0 / 0 / 0` | `[-6.230, +6.395]` (`2.9966`) | `[-6.549, +6.603]` (`2.9972`) |

---

## 4. Logged `|z| >= 6.5` Outliers (`outliers.jsonl.gz`)

`outliers.jsonl` hit the `10,000`-record cap ~41 min into the run (`max_abs_z_logged = 6.67344`; full 3.61 h counts live in `summary.json` and `hist_stage*.csv`). All `7` logged `|z| >= 6.5` events were non-argmax low-rank `s2` tokens (`code` token `185752`, `ru` token `83740`, `rank_true` `16,018–214,081`) with exact `0.0` GPU and CPU FP64 reproduction error.

## Files Included

- `qwen4-35b-a3b-speedy/env.txt` — sanitized build/runtime metadata (no hostnames/IPs)
- `qwen4-35b-a3b-speedy/summary.json` — full final checkpoint with global/domain/context breakdowns and `miss_by_z`
- `qwen4-35b-a3b-speedy/hist_stage0.csv` — full Stage 0 z-error histogram (`0.05` bins)
- `qwen4-35b-a3b-speedy/hist_stage2.csv` — full Stage 2 z-error histogram (`0.05` bins)
- `qwen4-35b-a3b-speedy/hist_rowmax.csv` — per-row max `|z|` histogram
- `qwen4-35b-a3b-speedy/outliers.jsonl.gz` — first `10,000` verified outlier records (`gzip -9`)
- `qwen4-35b-a3b-speedy/run.log` — complete stdout log including `selftest`, `bitid`, and 60s progress lines
