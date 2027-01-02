# Split-RaBitQ 15T Certification Audit Data Pack (PR #115, `385c574`)

**Overall Verdict: PASS (3/3 models)** — **`7.525 trillion`** `(row, token)` pairs per stage (**`15.049 trillion`** total stage evaluations) across **`29,789,920`** real hidden-state rows (`108,352` live decode rows) on AMD Strix Halo (`gfx1151`, ROCm `10.2.0`), auditing [`Cheblan/faf` PR #115](https://github.com/Cheblan/faf/pull/115) (`perf/rabitq-sampled` @ `385c57447a3102ca68fa713d774a45c979635e81`).

**Credit:** Built and executed end-to-end by **[@abliter8-ai](https://github.com/abliter8-ai)** (`abliter8`) across `12.69` AMD Strix Halo box-hours (on top of the earlier `21.08`-box-hour `6.512T` overnight audit in [`rabitq-tail-audit-20261230/`](../rabitq-tail-audit-20261230/README.md) — `33.77` box-hours / `21.56T` total stage evaluations across both campaigns). Huge thanks for donating the compute and running the full certification.

### Key Headlines (All 3 Models, `15.049T` Stage Evaluations)
- **Build & kernels:** `cmake --preset prod`, single shared `audit_rabitq_tail` binary (SHA-256 `848c7c3e5f4207d2d7c0249f5b43126b86d34e4a3786097879e037505ba47e7f`), `tools/audit_kernels.py --max-spills 0`: **`3,861 / 3,861` kernels, `0` warnings, `0` spills**.
- **Pre-flight gates (all 3 models):** `exact_q8` vs `linear_q8` selftest **`diff_bits=0, max_abs=0`**; cold `T=0.0` Bit-ID precheck (`short/CJK/14K/32K`): **`9/9` matched, `0` mismatches** on every model.
- **Fallbacks & safety:** **`fallback_rows = 0` (`0.00%`)**, **`sub_hi_cs_violations = 0`**, **`nan_inf_rows = 0`**, **`overflow_pos = 0`**, **`suspected_bitflips = 0`** across all `29,789,920` rows, all 7 domains (including `mistral5` `adversarial`: `0` fallbacks across `1,631,200` rows vs `11.97%` at `R64_64`), and all 3 context buckets (`3,307,264` `ctx_32k+` rows).
- **Misses at `z = 6.0 / 7.0 / 8.0 / 8.5`:** **`0 / 0 / 0 / 0`** across all 7 sampling criteria (`argmax, top20, top40, top64, minp005, minp05, topp95`) on both `s0` and `s2` for all 3 models.
- **Headroom to `z = 8.50`:** worst residual across all `15.049T` stage evaluations was **`-7.1540σ`** (`qwen4exp s2`, **`1.35σ` below `8.50`**). `qwen4moe` peaked at `-7.0346σ` (`1.47σ` margin) and `mistral5` peaked at `-6.9595σ` (`1.54σ` margin; `0` events `>= 7.0σ` on both `s0` and `s2`). Zero events `>= 7.5σ` anywhere.
- **Outlier reproducibility (`outliers.jsonl.gz`, 10k capped per model):** `max_gpu_diff = 0.00e+00` across all `30,000` logged records; `max_cpu_fp64_diff = 0.00e+00` (`qwen4moe`) / `1.00e-05` (`qwen4exp`, `mistral5`).
- **Hard stops:** None tripped (`tail_knee_exceeds_2x_exp_*` did not trip on any model or domain, including `mistral5` `adversarial`).

---

## 1. Per-Model Summary (`z = 8.5`, `x_bits = 6`, `seed = 0x5241424954513132`, `batch_t = 32`)

| Metric | `qwen4-35b-a3b-speedy` (`qwen4moe`) | `qwen3.8-flash-next` (`qwen4exp`) | `mistral5-speedy-ht4` (`mistral5`) |
| :--- | :---: | :---: | :---: |
| **Config (`N / n_valid / K / P / R / hi / lo`)** | `248,320 / 248,077 / 2048 / 2048 / 512 / 64 / 448` | `248,320 / 248,077 / 2560 / 2560 / 256 / 64 / 192` | `262,144 / 262,144 / 3072 / 3072 / 256 / 64 / 192` |
| **Status / Elapsed** | `COMPLETE` (`12,985.2 s` / `3.61 h`) | `COMPLETE` (`16,473.3 s` / `4.58 h`) | `COMPLETE` (`16,235.8 s` / `4.51 h`) |
| **Rows (`decode_rows`)** | `10,119,520` (`36,192`) | `10,119,520` (`36,192`) | `9,550,880` (`35,968`) |
| **Pairs per stage (`s0`, `s2`)** | **`2,510,420,163,040`** | **`2,510,420,163,040`** | **`2,503,705,886,720`** |
| **Rate (`rows/s` / `M pairs/s`)** | `779.3` / `193.3` | `614.3` / `152.4` | `588.3` / `154.2` |
| **`fb` / `cs_viol` / `NaN` / Bit-flips** | **`0 / 0 / 0 / 0`** | **`0 / 0 / 0 / 0`** | **`0 / 0 / 0 / 0`** |
| **`surv0` (`p50 / p95 / p99 / max`)** | `11 / 3,703 / 22,764 / 106,118` | `33 / 5,771 / 40,885 / 186,163` | `335 / 9,456 / 20,447 / 137,021` |
| **`surv2` (`p50 / p95 / p99 / max`)** | `1 / 159 / 581 / 6,295` | `3 / 405 / 1,012 / 23,838` | `1 / 3,645 / 4,063 / 5,536` |
| **`s0` (`mean / var / skew / kurt`)** | `+0.00039 / 0.99659 / +0.00023 / 2.99702` | `+0.00064 / 0.99730 / -0.00029 / 2.99745` | `+0.00230 / 0.99891 / -0.00029 / 2.99426` |
| **`s0` `[min_z, max_z]`** | `[-6.5995, +6.7146]` | `[-6.7349, +7.0188]` | `[-6.9595, +6.8208]` |
| **`s2` (`mean / var / skew / kurt`)** | **`+0.00152 / 0.99283 / -0.00062 / 2.99708`** | **`+0.00039 / 0.99221 / -0.00073 / 2.99690`** | **`+0.00391 / 0.99265 / +0.00016 / 2.99529`** |
| **`s2` `[min_z, max_z]`** | `[-7.0346, +6.9397]` | `[-7.1540, +6.7440]` | `[-6.7532, +6.8523]` |
| **Misses at `z = 5.0` (`s0` / `s2`)** | `top20=2, top40=1, topp95=1` / `top64=1` | `top40=7, top64=29, topp95=1` / `top40=3, top64=1, topp95=2` | `topp95=2` / `top40=1` |
| **Misses at `z = 6.0 / 7.0 / 8.0 / 8.5`** | **`0 / 0 / 0 / 0`** | **`0 / 0 / 0 / 0`** | **`0 / 0 / 0 / 0`** |
| **Row-max `s0` (`p50/p95/p99/p99.9/p99.99`)** | `4.55 / 5.05 / 5.40 / 5.75 / 6.00` | `4.55 / 5.05 / 5.30 / 5.65 / 5.95` | `4.55 / 5.10 / 5.40 / 5.90 / 6.30` |
| **Row-max `s2` (`p50/p95/p99/p99.9/p99.99`)** | `4.55 / 5.05 / 5.35 / 5.70 / 6.15` | `4.55 / 5.05 / 5.35 / 5.75 / 6.05` | `4.55 / 5.10 / 5.40 / 5.85 / 6.20` |
| **End temp / `MemAvailable` during run** | `71.0 °C` / `84.0 GiB` | `73.0 °C` / `38.5 GiB` | `76.0 °C` / `60.1 GiB` |

---

## 2. Empirical One-Sided Tail CDF (`count_pos`) vs. `exp(-z²/2)` (`E`) and Ideal Gaussian `erfc(z/√2)/2` (`G`)

| `z >=` | Q4 `s0` | Q4 `s2` | Q3.8 `s0` | Q3.8 `s2` | M5 `s0` | M5 `s2` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`2.0`** | `56,704,378,500` (`0.167×E`, `0.993×G`) | `56,264,817,237` (`0.166×E`, `0.985×G`) | `56,805,723,998` (`0.167×E`, `0.995×G`) | `56,015,236,907` (`0.165×E`, `0.981×G`) | `57,032,955,424` (`0.168×E`, `1.001×G`) | `56,469,621,072` (`0.167×E`, `0.991×G`) |
| **`3.0`** | `3,310,567,479` (`0.119×E`, `0.977×G`) | `3,255,070,597` (`0.117×E`, `0.961×G`) | `3,320,053,061` (`0.119×E`, `0.980×G`) | `3,230,956,163` (`0.116×E`, `0.953×G`) | `3,335,179,421` (`0.120×E`, `0.987×G`) | `3,243,222,828` (`0.117×E`, `0.960×G`) |
| **`4.0`** | `75,217,898` (`0.089×E`, `0.946×G`) | `72,304,131` (`0.086×E`, `0.909×G`) | `76,015,353` (`0.090×E`, `0.956×G`) | `71,808,254` (`0.085×E`, `0.903×G`) | `74,701,130` (`0.089×E`, `0.942×G`) | `73,340,159` (`0.087×E`, `0.925×G`) |
| **`5.0`** | `643,635` (`0.069×E`, `0.894×G`) | `610,843` (`0.065×E`, `0.849×G`) | `573,159` (`0.061×E`, `0.796×G`) | `580,919` (`0.062×E`, `0.807×G`) | `773,328` (`0.083×E`, `1.078×G`) | `647,616` (`0.069×E`, `0.902×G`) |
| **`5.5`** | `51,999` (`0.077×E`, `1.091×G`) | `33,686` (`0.050×E`, `0.707×G`) | `24,586` (`0.036×E`, `0.516×G`) | `44,000` (`0.065×E`, `0.923×G`) | `54,061` (`0.080×E`, `1.137×G`) | `49,386` (`0.073×E`, `1.039×G`) |
| **`6.0`** | `926` (`0.024×E`, `0.374×G`) | `2,072` (`0.054×E`, `0.837×G`) | `682` (`0.018×E`, `0.275×G`) | `1,216` (`0.032×E`, `0.491×G`) | `5,979` (`0.157×E`, `2.421×G`) | `3,277` (`0.086×E`, `1.327×G`) |
| **`6.5`** | `3` (`0.002×E`, `0.030×G`) | `63` (`0.038×E`, `0.625×G`) | `49` (`0.029×E`, `0.486×G`) | `8` (`0.005×E`, `0.079×G`) | `69` (`0.041×E`, `0.686×G`) | `35` (`0.021×E`, `0.348×G`) |
| **`7.0`** | **`0`** | **`0`** | `1` (`0.017×E`, `0.311×G`) | **`0`** | **`0`** | **`0`** |
| **`7.5` / `8.0` / `8.5`** | **`0`** | **`0`** | **`0`** | **`0`** | **`0`** | **`0`** |

*Note on `mistral5 s0`: `z>=5.5` is `1.137×G` (`0.080×E`), `z>=6.0` bumps to `2.421×G` (`0.157×E`, well under `E`), drops right back to `0.686×G` (`0.041×E`) at `z>=6.5`, and hits `0` at `z>=7.0`. `adversarial` itself had `s0 kurt=2.9804`, `[-6.489, +6.057]`, and `0` fallbacks.*

---

## 3. Per-Domain & Per-Context Breakdown (`fb=0, cs=0, nan=0` on every slice across all 3 models)

### `qwen4-35b-a3b-speedy` (`qwen4moe`) & `qwen3.8-flash-next` (`qwen4exp`)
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

### `mistral5-speedy-ht4` (`mistral5`)
| Slice | Rows | `s0` `[min, max]` (`k`) | `s2` `[min, max]` (`k`) |
| :--- | :---: | :---: | :---: |
| `code` | `1,577,472` | `[-6.603, +6.821]` (`2.9968`) | `[-6.753, +6.596]` (`2.9969`) |
| `prose` | `981,984` | `[-6.274, +6.662]` (`2.9994`) | `[-6.520, +6.310]` (`2.9989`) |
| `math` | `1,553,472` | `[-6.960, +6.739]` (`2.9985`) | `[-6.468, +6.524]` (`2.9960`) |
| `ru` | `942,880` | `[-6.654, +6.628]` (`2.9962`) | `[-6.235, +6.533]` (`2.9964`) |
| `cjk` | `1,385,856` | `[-6.314, +6.328]` (`2.9968`) | `[-6.326, +6.329]` (`2.9948`) |
| `tool_calls` | `1,478,016` | `[-6.442, +6.583]` (`2.9953`) | `[-6.484, +6.852]` (`2.9947`) |
| `adversarial` | `1,631,200` | `[-6.489, +6.057]` (`2.9804`) | `[-6.588, +6.175]` (`2.9913`) |
| `ctx_lt_4k` | `2,973,984` | `[-6.960, +6.821]` (`2.9944`) | `[-6.753, +6.533]` (`2.9958`) |
| `ctx_16k` | `5,521,088` | `[-6.489, +6.739]` (`2.9944`) | `[-6.545, +6.726]` (`2.9952`) |
| `ctx_32k+` | `1,055,808` | `[-6.279, +6.588]` (`2.9930`) | `[-6.473, +6.852]` (`2.9945`) |

## Files Included

Each model folder (`qwen4-35b-a3b-speedy/`, `qwen3.8-flash-next/`, `mistral5-speedy-ht4/`) contains:
- `env.txt` — sanitized build/runtime metadata (no hostnames/IPs)
- `summary.json` — full final checkpoint with global/domain/context breakdowns and `miss_by_z`
- `hist_stage0.csv` — full Stage 0 z-error histogram (`0.05` bins)
- `hist_stage2.csv` — full Stage 2 z-error histogram (`0.05` bins)
- `hist_rowmax.csv` — per-row max `|z|` histogram
- `outliers.jsonl.gz` — first `10,000` verified outlier records (`gzip -9`)
- `run.log` — complete stdout log including `selftest`, `bitid`, and 60s progress lines
