# Overnight 3-Halo `Subspace-Deflated Split-RaBitQ` Tail-Audit Results (`2026-12-30`)

**Executed & contributed by [@abliter8-ai](https://github.com/abliter8-ai) (`abliter8`, [PR #98](https://github.com/Cheblan/faf/pull/98)) — thanks for running all 3 AMD Strix Halo boxes in parallel (`21.08` total box-hours).**

**Overall Verdict: PASS across all 3 models** — **`3.256 trillion`** `(row, token)` pairs per stage (`6.512 trillion` total stage evaluations) across **`12,919,136`** real hidden-state rows (`46,976` live decode rows), **7.0 h per AMD Strix Halo (`gfx1151`, ROCm 10.2.0)**, pinned to `Cheblan/faf` `main` **`9c94c35f66b3fac3f4e3359be0582752409f21e1`** (post-PR #94).

### Key Headlines
- **`sub_hi` Cauchy–Schwarz violations:** **`0`** across all 3 models, 7 domains, and 3 context buckets.
- **`NaN`/`Inf` rows & suspected LPDDR5X bit-flips:** **`0` / `0`** (every logged `z >= 6.5` outlier reproduced with `gpu_diff = 0.0` and `cpu_fp64_diff <= 1.0e-5`).
- **Pre-flight gates (all 3 boxes):** `0-ULP` parity vs `kernels::linear_q8` (`diff_bits = 0`, `max_abs = 0.0`); cold `T = 0.0` Bit-ID precheck (`P1..P6`, `CJK_long`, `CTX_14K`, `CTX_32K`): **`9/9` matched, `0` mismatches**.
- **Misses at `z = 6.0 / 7.0 / 8.0 / 8.5`:** **`0 / 0 / 0 / 0`** across all 7 sampling criteria (`argmax, top20, top40, top64, minp005, minp05, topp95`) on both Stage 0 and Stage 2 for all 3 models.
- **Misses at `z = 5.0`:** `0` on Mistral 5 and Qwen4; **`1` `top64` + `1` `topp95`** on Qwen3.8 (`0` `argmax`, `0` `top20`, `0` `top40`, `0` `minp005`, `0` `minp05`).
- **Production `z = 8.50` headroom:** single largest residual across all `3.256T` pairs/stage was **`+7.1475σ`** (Mistral 5 Stage 2, **`1.35σ` below `8.50`**); Qwen4 peaked at **`+6.6475σ`** and Qwen3.8 at **`+6.7319σ`** (both **`0` events `>= 7.0σ`**).

---

## 1. Per-Model Summary (`z = 8.5`, `x_bits = 6`, `seed = 0x5241424954513132`, `P = K`, `sub_lo = 0`)

| Metric | `mistral5-speedy-ht4` (`NemoChonk-Nano-95B`) | `qwen4-35b-a3b-speedy` (`ThinkingCap-Qwen4-35B`) | `qwen3.8-flash-next` (`ThinkingCap-Qwen3.8-125B`) |
| :--- | :---: | :---: | :---: |
| **Config (`N` / `n_valid` / `K` / `sub_R`)** | `262,144 / 262,144 / 3072 / 64` | `248,320 / 248,077 / 2048 / 128` | `248,320 / 248,077 / 2560 / 64` |
| **Status / Elapsed** | `COMPLETE` (`7.04 h`) | `COMPLETE` (`7.00 h`) | `COMPLETE` (`7.04 h`) |
| **Rows (`decode_rows`)** | `3,634,176` (`13,440`) | `4,927,008` (`17,600`) | `4,357,952` (`15,936`) |
| **Pairs per stage (`s0`, `s2`)** | **`952,677,433,344`** | **`1,222,277,363,616`** | **`1,081,107,658,304`** |
| **Rate (`rows/s` / `M pairs/s`)** | `143.4` / `37.6` | `195.5` / `48.5` | `172.0` / `42.7` |
| **`sub_hi` CS viol / `NaN` / Bit-flips** | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 0 / 0` |
| **Fallback rows (`overall` %)** | `75,579` (`2.08%`)\* | `16,970` (`0.34%`) | `20,529` (`0.47%`) |
| **`surv0` (`p50 / p95 / p99 / max`)** | `926 / 29,754 / 57,348 / 223,118` | `227 / 43,972 / 126,793 / 216,244` | `159 / 36,304 / 124,428 / 229,841` |
| **`surv2` (`p50 / p95 / p99 / max`)** | **`2`** `/ 4,103 / 4,380 / 34,322` | **`4`** `/ 1,605 / 2,140 / 34,143` | **`9`** `/ 1,309 / 2,365 / 61,968` |
| **`s0` (`mean / var / skew / kurt`)** | `+0.00041 / 1.00424 / -0.0120 / 3.0306` | `-0.00048 / 0.99645 / -0.0009 / 2.9972` | `+0.00049 / 0.99763 / -0.0006 / 2.9976` |
| **`s2` (`mean / var / skew / kurt`)** | **`+0.00295 / 0.99412 / +0.0024 / 2.9979`** | **`-0.00014 / 0.99130 / -0.0003 / 2.9963`** | **`+0.00110 / 0.99165 / -0.0001 / 2.9973`** |
| **`s0` `[min_z, max_z]`** | `[-6.6616, +6.6646]` | `[-6.6778, +6.6310]` | `[-6.9320, +6.6997]` |
| **`s2` `[min_z, max_z]`** | `[-7.0612, +7.1475]` | `[-6.9142, +6.6475]` | `[-7.0260, +6.7319]` |
| **Row-max `s2` (`p50/p95/p99/p99.9`)** | `4.50 / 5.00 / 5.35 / 5.85` | `4.50 / 5.00 / 5.30 / 5.70` | `4.50 / 5.00 / 5.30 / 5.70` |
| **Logged `outliers.jsonl.gz` repro (`z>=6.5`)** | `39` (`gpu=0.0`, `cpu<=1.0e-05`) | `2` (`gpu=0.0`, `cpu<=3.0e-07`) | `4` (`gpu=0.0`, `cpu<=0.0e+00`) |

\* `74,534` of `75,579` Mistral 5 fallbacks (`98.6%`) are in the degenerate `adversarial` slice (`11.97%` fallback on flat repeated ASCII/base64/random junk); the 6 real domains (`code, prose, math, ru, cjk, tool_calls`) have **`0.02%–0.08%`** fallback (`1,045 / 3,011,712 = 0.035%`).

---

## 2. Empirical One-Sided Tail CDF vs. `exp(-z²/2)` (`E`) and Ideal Gaussian `erfc(z/√2)/2` (`G`)

| `z >=` | M5 `s0` | M5 `s2` | Q4 `s0` | Q4 `s2` | Q3.8 `s0` | Q3.8 `s2` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`2.0`** | `21,776,744,964` (`0.169×E`, `1.00×G`) | `21,580,432,667` (`0.167×E`, `1.00×G`) | `27,495,598,832` (`0.166×E`, `0.99×G`) | `27,200,815,741` (`0.164×E`, `0.98×G`) | `24,464,467,302` (`0.167×E`, `0.99×G`) | `24,155,453,104` (`0.165×E`, `0.98×G`) |
| **`3.0`** | `1,283,751,852` (`0.121×E`, `1.00×G`) | `1,267,319,054` (`0.120×E`, `0.99×G`) | `1,602,792,283` (`0.118×E`, `0.97×G`) | `1,561,060,737` (`0.115×E`, `0.95×G`) | `1,432,140,438` (`0.119×E`, `0.98×G`) | `1,396,464,213` (`0.116×E`, `0.96×G`) |
| **`4.0`** | `29,192,108` (`0.091×E`, `0.97×G`) | `29,160,918` (`0.091×E`, `0.97×G`) | `35,280,002` (`0.086×E`, `0.91×G`) | `35,116,824` (`0.086×E`, `0.91×G`) | `31,905,402` (`0.088×E`, `0.93×G`) | `31,189,947` (`0.086×E`, `0.91×G`) |
| **`5.0`** | `305,441` (`0.086×E`, `1.12×G`) | `232,453` (`0.065×E`, `0.85×G`) | `307,041` (`0.067×E`, `0.88×G`) | `304,729` (`0.067×E`, `0.87×G`) | `256,601` (`0.064×E`, `0.83×G`) | `263,217` (`0.065×E`, `0.85×G`) |
| **`5.5`** | `19,528` (`0.076×E`, `1.08×G`) | `19,239` (`0.075×E`, `1.06×G`) | `22,943` (`0.070×E`, `0.99×G`) | `20,180` (`0.061×E`, `0.87×G`) | `13,141` (`0.045×E`, `0.64×G`) | `17,020` (`0.058×E`, `0.83×G`) |
| **`6.0`** | `434` (`0.030×E`, `0.46×G`) | `2,323` (`0.160×E`, `2.47×G`) | `514` (`0.028×E`, `0.43×G`) | `614` (`0.033×E`, `0.51×G`) | `936` (`0.057×E`, `0.88×G`) | `557` (`0.034×E`, `0.52×G`) |
| **`6.5`** | `9` (`0.014×E`, `0.24×G`) | `212` (`0.333×E`, `5.54×G`) | `3` (`0.004×E`, `0.06×G`) | `6` (`0.007×E`, `0.12×G`) | `7` (`0.010×E`, `0.16×G`) | `2` (`0.003×E`, `0.05×G`) |
| **`7.0`** | **`0`** | `5` (`0.229×E`, `4.10×G`) | **`0`** | **`0`** | **`0`** | **`0`** |
| **`7.5`** | **`0`** | **`0`** | **`0`** | **`0`** | **`0`** | **`0`** |
| **`8.5`** | **`0`** | **`0`** | **`0`** | **`0`** | **`0`** | **`0`** |

---

## 3. Forensic Note on Mistral 5 Stage 2 (`6.0–7.15σ` Counts)

While Qwen4 and Qwen3.8 remain strictly sub-Gaussian through `7.0σ` (`0` hits `>= 7.0σ`), Mistral 5 Stage 2 shows `2,323` hits `>= 6.0σ` (`0.160×E`, `2.47×G`), `212` hits `>= 6.5σ` (`0.333×E`, `5.54×G`), and `5` hits `>= 7.0σ` (`0.229×E`, `4.10×G`, peaking at `7.1475σ`, `0` hits `>= 7.5σ`).

Inspecting `outliers.jsonl.gz` shows this is **fixed-seed periodic-template resonance**, not a heavy tail or numerical bug:
- **33 of 39** logged `z >= 6.5` events (`84.6%`) belong to a **single rare Tajik token** (`token_id = 134602`, `' беҳтарин'`, `rank_true = #122k–#246k` out of `262,144`, `true_dot = -4.2..-6.2`), occurring exclusively in `tool_calls` at exact **134-token strides** matching the repeated `kTools` prompt template length.
- Because Split-RaBitQ uses one fixed deterministic rotation seed, repeated JSON blocks produce nearly collinear hidden states `x_perp` that deterministically re-hit the same `~6.9σ` cosine alignment hundreds of times.
- Crucially: kurtosis stays Gaussian (`2.9979`), variance stays `< 1.0` (`0.9941`), the ratio to `exp(-z²/2)` **drops from `0.333×E` at `6.5σ` to `0.229×E` at `7.0σ` and `0` at `7.5σ`**, and **`0` `argmax` or `rank <= 64` outliers** appear across all `30,000` logged records on all three models.
- *Note on `outliers.jsonl.gz` cap:* Per spec, each box capped `outliers.jsonl` at `10,000` records (`~2h` into each 7h run), so Mistral 5's final `max_z = 7.1475` occurred after the JSONL cap; all `39` logged `z >= 6.5` records (up to `6.9653σ`) reproduced identically (`gpu_diff = 0.0`, `cpu_fp64_diff <= 1.0e-5`). Full `7h` counts live in `summary.json` and `hist_stage*.csv`.

---

## 4. Domain & Context-Length Slices (`s2` `var / kurt [min, max]` and fallback %)

| Slice | M5 (`mistral5`) | Q4 (`qwen4moe`) | Q3.8 (`qwen4exp`) |
| :--- | :---: | :---: | :---: |
| **`code`** | `596,640` rows, fb `0.02%`, `v=0.993 k=2.996` `[-6.41,+6.34]` | `786,592` rows, fb `0.01%`, `v=0.991 k=2.996` `[-6.33,+6.29]` | `723,600` rows, fb `0.02%`, `v=0.992 k=2.997` `[-6.71,+6.43]` |
| **`prose`** | `372,000` rows, fb `0.04%`, `v=0.994 k=2.998` `[-7.06,+6.79]` | `531,792` rows, fb `0.00%`, `v=0.991 k=2.997` `[-6.39,+6.65]` | `465,584` rows, fb `0.33%`, `v=0.992 k=2.997` `[-7.03,+6.73]` |
| **`math`** | `587,888` rows, fb `0.02%`, `v=0.992 k=2.996` `[-6.54,+6.60]` | `781,632` rows, fb `0.01%`, `v=0.992 k=2.997` `[-6.42,+6.34]` | `686,112` rows, fb `0.37%`, `v=0.992 k=2.997` `[-6.89,+6.61]` |
| **`ru`** | `357,904` rows, fb `0.08%`, `v=0.994 k=3.002` `[-6.23,+6.24]` | `550,448` rows, fb `1.24%`, `v=0.992 k=2.997` `[-6.91,+6.19]` | `481,936` rows, fb `0.27%`, `v=0.991 k=2.998` `[-6.48,+6.27]` |
| **`cjk`** | `531,360` rows, fb `0.03%`, `v=0.994 k=2.998` `[-6.15,+6.20]` | `727,856` rows, fb `0.78%`, `v=0.992 k=2.998` `[-6.60,+6.40]` | `638,848` rows, fb `2.25%`, `v=0.992 k=2.998` `[-6.75,+6.39]` |
| **`tool_calls`** | `565,920` rows, fb `0.03%`, `v=0.992 k=2.998` `[-6.19,+7.15]` | `742,464` rows, fb `0.58%`, `v=0.990 k=2.995` `[-6.43,+6.55]` | `652,304` rows, fb `0.09%`, `v=0.992 k=2.997` `[-6.64,+6.35]` |
| **`adversarial`** | `622,464` rows, fb `11.97%`, `v=0.999 k=3.000` `[-6.09,+6.40]` | `806,224` rows, fb `0.00%`, `v=0.991 k=2.995` `[-6.36,+6.40]` | `709,568` rows, fb `0.00%`, `v=0.992 k=2.996` `[-6.58,+6.33]` |
| **`ctx_lt_4k`** | `1,117,872` rows, fb `2.83%`, `v=0.994 k=2.998` `[-6.65,+6.79]` | `1,507,840` rows, fb `0.28%`, `v=0.992 k=2.997` `[-6.60,+6.65]` | `1,358,464` rows, fb `1.01%`, `v=0.991 k=2.997` `[-7.03,+6.73]` |
| **`ctx_16k`** | `2,110,224` rows, fb `1.67%`, `v=0.994 k=2.998` `[-7.06,+7.15]` | `2,864,768` rows, fb `0.37%`, `v=0.991 k=2.996` `[-6.91,+6.51]` | `2,521,920` rows, fb `0.23%`, `v=0.992 k=2.997` `[-6.69,+6.48]` |
| **`ctx_32k+`** | `406,080` rows, fb `2.17%`, `v=0.994 k=2.997` `[-6.30,+6.88]` | `554,400` rows, fb `0.36%`, `v=0.991 k=2.996` `[-6.75,+6.26]` | `477,568` rows, fb `0.18%`, `v=0.992 k=2.997` `[-6.89,+6.39]` |

## 5. Contents & Reproduction

- **Opt-in harness (zero production `faf-server` fast-path edits):** `kernels/rabitq_tail_audit.{hpp,hip}`, `tools/audit_rabitq_tail.cpp`, `run_tail_audit.sh`, plus 3-line target registration in `CMakeLists.txt` and a 1-line `last_hidden_buffer()` const getter in `runtime/mistral5.hpp`.
- **Compact results (`~2.2 MB` total; `pca_r1024.bin` excluded, `env.txt` sanitized of hostnames/usernames/UUIDs):**
  - `mistral5-speedy-ht4/{summary.json,hist_stage0.csv,hist_stage2.csv,hist_rowmax.csv,outliers.jsonl.gz,env.txt}`
  - `qwen4-35b-a3b-speedy/{summary.json,hist_stage0.csv,hist_stage2.csv,hist_rowmax.csv,outliers.jsonl.gz,env.txt}`
  - `qwen3.8-flash-next/{summary.json,hist_stage0.csv,hist_stage2.csv,hist_rowmax.csv,outliers.jsonl.gz,env.txt}`
- **Run:** `./run_tail_audit.sh <mistral5|qwen4moe|qwen4exp> <model_dir> <out_dir> --hours 7.0 --min-rows 500000`

### Build & Kernel Hygiene (`gfx1151`, `prod` preset)
- Exact deployed binary SHA-256 across all 3 Halos: `838271a640e892a526d863241cbe07e88c82299d7997d2c24552cec266aa9ae7` (`3,842 / 3,842` kernels, `0` VGPR/SGPR spills).
