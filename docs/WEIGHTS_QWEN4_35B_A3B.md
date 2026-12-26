# Qwen4-35B-A3B Weights Specification (`.faf` v6) — Calibrated 258k GPTQ & Near-Native Q8 Packs

> Looking for **`Qwen 3.8-Flash-Next (125B)`** or **`Mistral 5 Nano (95B-A7B)`**? See [`WEIGHTS_QWEN3.8_FLASH_NEXT.md`](WEIGHTS_QWEN3.8_FLASH_NEXT.md) and [`WEIGHTS_MISTRAL5_NANO.md`](WEIGHTS_MISTRAL5_NANO.md).

This document specifies the quantization geometry, `.faf` v6 binary layout, two-pack distribution (`weights_speedy.faf` and `weights_near_native.faf`), 258k FP64 ActOrder GPTQ calibration pipeline, per-layer `--layout` overrides, Strix Halo hardware performance across all 6 production packs (`Base`, `ThinkingCap`, `Swift`), and runtime `--uncensor` preset for **`Qwen4-35B-A3B`** (`qwen4_moe`) on AMD Strix Halo silicon (Ryzen AI Max+ 395, `gfx1151`, 128 GB Unified LPDDR5X-8533).

---

## 1. Executive Summary: Two Production Packs (`weights_speedy.faf` & `weights_near_native.faf`)

- **Target Baseline Architecture:** `Qwen/Qwen4-35B-A3B` (`35B` total parameters / `~3B` active per token, `40` hybrid layers: `30` GDN linear attention + `10` QSA sparse full attention, `256` routed experts `top-8` + `1` separate shared expert, `mtp.layers.0` carrying the upstream `1207` MTP refresh, `1M` native context, `qwen4_moe`).
- **Two Standardized `.faf` v6 Packs (Shipped Across `Base`, `ThinkingCap`, and `Swift`):**
  1. **`weights_speedy.faf` (Default Fast Pack):** **`26,009,206,784` bytes (`24.22 GiB`)**, `717` tensors — **258,048-token FP64 ActOrder GPTQ** (`exp_gu/down = q5g64` with Normalized Empirical Bayes shrinkage, `gdn_in/out = q6g64`, `attn_o = q6g64`, `static_groups = True`) paired with **`Q8_G32`** (`attn_qkv`, `sh_gu`, `sh_down`, `ple_kv`, `mtp_fc`), **`Q8_G64`** (`hc_down`, `hc_up`, `lm_head`), and **`BF16`** (`embed`). Eliminates all `HT4` layers completely, cutting `WT2-4K` Mean KLD by **`-15.0%`** (`0.035617 → 0.030283`) and `OOD-8K` Mean KLD by **`-13.5%`** (`0.029016 → 0.025093`) vs. the retired `P02_SweetSpot` build while delivering **`119.45–124.53 tok/s`** solo `MTP-7 + SFX` (`177.37–179.54 tok/s` on `E1–E11`), **`3,828–3,856 tok/s`** `16K / 32K` prefill, and **`18/18` (`E11: 11/11`) `0-ULP` parity**.
  2. **`weights_near_native.faf` (Maximum-Accuracy Pack):** **`38,709,411,840` bytes (`36.05 GiB`)**, `717` tensors — high-precision **`Q8`** pack (`default = q8g64` with tighter **`Q8_G32`** on high-curvature input projections `gdn_in`, `attn_qkv`, `sh_gu`, and **`BF16`** `embed`). Powered by `Q8 small_dedup` (`linear_q8_experts_gather_swiglu_dedup`, `G ∈ {32, 64}`) and `0-ULP` `q8_p16_combine_dedup_k512_kernel`, achieving **`0.01565–0.01640` `WT2-4K` KLD**, **`0.01596–0.01816` `OOD-8K` KLD** (`ΔPPL = +0.000..+0.008`, **`97.08%–97.22%` Top-1**, **`99.88%–99.98%` Top-5**), **`102.21–106.59 tok/s`** solo `MTP-7 + SFX` (`143.71–148.77 tok/s` on `E1–E11`), **`3,653–3,686 tok/s`** `16K / 32K` prefill, and **`18/18` `0-ULP` parity**.
- **Companion Artifacts:**
  - `ngram.table`: **`19.37 GiB`** (`20,800,470,016` bytes, `160,003,584`-row, `130 B/row` `q8` PLE table, `rel_row_err_median = 0.00644`).
  - `vision.faf`: **`852.2 MiB`** (`893,612,032` bytes, `333` BF16 tensors for native image/video multimodal input).
  - `uncensor_spec.json` + `uncensor_direction.st` *(Base)*: Runtime refusal-direction projection (`hidden = 2048`, `n_layers = 40`, `hierophant` BF16 per-layer rank-1, `positive_only = false`, embedded into `faf-server` as `uncensor-spec = builtin`; source in [`presets/qwen4-35b-a3b-uncensor/`](../presets/qwen4-35b-a3b-uncensor/)).
  - **Multilingual-Leak Fix (optional):** `lm-head-lora = <dir>` applies [LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) (`peft/`, rank 29, `lora_A [29, 2048]`, 14.5 MB) to logits at run time without modifying `.faf` weights (see [CONFIGURATION.md](CONFIGURATION.md) Section 7).
- **Prompt Cache Isolation:** Embedded `"layout"`, `"source_fingerprint"`, and `"prebuilt_fingerprint"` headers in `.faf` v6 ensure `Qwen4MoeBackend::state_fingerprint()` (`serve/qwen_session_backend.cpp`) isolates `.pcache` and `mtp_calib_cache.json` entries across packs and checkpoints.

---

## 2. Production Layout Specifications (`.faf` v6 14-Field Schema)

### Default Fast Pack (`weights_speedy.faf`, `24.22 GiB`)
```text
layout = exp_gu=q5g64,exp_down=q5g64,sh_gu=q8g32,sh_down=q8g32,gdn_in=q6g64,gdn_out=q6g64,attn_qkv=q8g32,attn_o=q6g64,hc_down=q8g64,hc_up=q8g64,ple_kv=q8g32,lm_head=q8g64,mtp_fc=q8g32,embed=bf16
```

### Maximum-Accuracy Pack (`weights_near_native.faf`, `36.05 GiB`)
```text
layout = exp_gu=q8g64,exp_down=q8g64,sh_gu=q8g32,sh_down=q8g64,gdn_in=q8g32,gdn_out=q8g64,attn_qkv=q8g32,attn_o=q8g64,hc_down=q8g64,hc_up=q8g64,ple_kv=q8g64,lm_head=q8g64,mtp_fc=q8g64,embed=bf16
```
*(Shorthand passed to `convert_qwen4moe --layout`: `default=q8g64,gdn_in=q8g32,attn_qkv=q8g32,sh_gu=q8g32,embed=bf16`. Per-layer overrides such as `L0.exp_gu=q8g32,L39.exp_down=q8g32` are also supported natively.)*

### Exact Precision, Calibration & Silicon Execution Breakdown

| Layout Field | Sub-Module / Tensor Description | `weights_speedy.faf` | `weights_near_native.faf` | Calibration (`speedy` / `near_native`) | Target Silicon Execution (`gfx1151`) |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **`exp_gu`** | Routed MoE Experts: Gate & Up (`256 × [1024, 2048]`) | **`q5g64`** | **`q8g64`** | **258k FP64 ActOrder GPTQ** / Static RTN | `Panel16` `Q5` / `Q8 small_dedup` (`M <= 16`) & WMMA `F16` (`M >= 17`) |
| **`exp_down`** | Routed MoE Experts: Down (`256 × [2048, 512]`) | **`q5g64`** | **`q8g64`** | **258k ActOrder Shrink256** (`tau=384`) / RTN | `Panel16` `0-ULP` `combine_dedup_k512` (`M <= 16`) & WMMA `F16` (`M >= 17`) |
| **`gdn_in`** | Linear Attention (GDN): Input (`[12352, 2048]`, ×30) | **`q6g64`** | **`q8g32`** | **258k FP64 ActOrder GPTQ** / Static RTN | `Panel16` `linear_q6` / `linear_q8` (`3-bank` WMMA `F16`) |
| **`gdn_out`** | Linear Attention (GDN): Output (`[2048, 4096]`, ×30) | **`q6g64`** | **`q8g64`** | **258k FP64 ActOrder GPTQ** / Static RTN | `Panel16` `linear_q6` / `linear_q8` (`3-bank` WMMA `F16`) |
| **`attn_qkv`** | Full Attention (QSA): Q, K, V + Indexer (`[9856, 2048]`, ×10) | **`q8g32`** | **`q8g32`** | Static RTN (`G = 32`) | `Panel16` `linear_q8` (`3-bank` WMMA `F16`) |
| **`attn_o`** | Full Attention (QSA): Output (`[2048, 4096]`, ×10) | **`q6g64`** | **`q8g64`** | **258k FP64 ActOrder GPTQ** / Static RTN | `Panel16` `linear_q6` / `linear_q8` (`3-bank` WMMA `F16`) |
| **`sh_gu`** | Shared Expert: Gate & Up (`[1024, 2048]`, ×40) | **`q8g32`** | **`q8g32`** | Static RTN (`G = 32`) | `Panel16` `linear_q8` (`3-bank` WMMA `F16`) |
| **`sh_down`** | Shared Expert: Down (`[2048, 512]`, ×40) | **`q8g32`** | **`q8g64`** | Static RTN (`G = 32` / `G = 64`) | `Panel16` `linear_q8` (`3-bank` WMMA `F16`) |
| **`hc_down`** | Hyper-Connection Mixer: Down | **`q8g64`** | **`q8g64`** | Static RTN | `Panel16` Dot2 Vectorized Accumulator |
| **`hc_up`** | Hyper-Connection Mixer: Up (chunk-major) | **`q8g64`** | **`q8g64`** | Static RTN | Chunk-Major Dot2 / IEEE `expf` Epilogue |
| **`ple_kv`** | Prompt-Lookup Engine: Key / Value Proj | **`q8g32`** | **`q8g64`** | Static RTN | `Panel16` `linear_q8` (`3-bank` WMMA `F16`) |
| **`lm_head`** | Language Model Head: Unembedding | **`q8g64`** | **`q8g64`** | Static RTN | High-Precision Dot2 / SPCA `2stage` (`R = 1024`) |
| **`mtp_fc`** | `mtp.layers.0`: Embedding, Hidden FC, QKV, O | **`q8g32`** | **`q8g64`** | Static RTN (`1207` MTP refresh) | `draft2s` Exact `Q8` Gather + `Q8` MTP Trunk |
| **`embed`** | Token Embedding Matrix (`[248320, 2048]`) | **`bf16`** | **`bf16`** | Unquantized | Zero Lexical Error |

In addition to the 14 layout fields:
- **MoE Router (`router`):** Native **BF16** (unquantized) to eliminate top-8 gating drift.
- **RMSNorms, Residual Scales, Conv1D Biases, `A_log`, `dt_bias`:** Native **FP32**.
- **Shared Expert Storage (`shared_expert = separate`):** Decided uniformly across all 40 main layers and `mtp.layers.0`.

### Quantization Rationale (Empirical Pareto Findings)
1. **Why `HT4` Was Completely Retired on `Qwen4-35B-A3B` (See [`../DEAD_IDEAS.md`](../DEAD_IDEAS.md#2-block-16-ldlq--qtip-hadamard-trellis-ht4-on-qwen4-35b-a3b-and-qwen-38-flash-next)):**
   Unlike `Mistral 5 Nano` (`d_model = 3072`, static 3-stream Wide Residual, `~80%` of per-token traffic in the dense body above tiny `768`-dim `MXFP4` experts), `Qwen4-35B-A3B` routes outlier-heavy `d_model = 2048` activations through `80` dynamic 4-stream Hyper-Connection nodes with `expf` gains. On sterile `12,285`-token `WT2-4K + OOD-8K` evaluation, even the `20` QSA `HT4` tensors in the retired `P02_SweetSpot` pack inflated KLD by `+16%..+22%` while `linear_ht4`'s runtime `FWHT-128` + trellis decode lost to `3-bank` `Panel16 Q6/Q8_G32` on `gfx1151` (`+0.19 GiB` in `128 GB` UMA).
2. **Why `Q5_G64` Routed Experts Stay Untouched in `weights_speedy.faf`:**
   Dropping `256` routed experts to `Q4_G64` or `Q4_G32` (even with 258k FP64 ActOrder GPTQ + shrinkage) spikes KLD by `+46%–50%` (`0.0326 → 0.0476–0.0489`). Keeping `exp_gu` and `exp_down` in `258k FP64 ActOrder GPTQ Q5_G64` with Normalized Empirical Bayes shrinkage (`tau = 384.0`, `damp = 0.05`) holds accuracy while running natively in `Panel16` `Q5 small_dedup` and `3-bank` `WmmaF16`.
3. **Why `Q8_G32` on High-Curvature Input Projections in Both Packs:**
   Using group-32 scales (`q8g32`) on `attn_qkv` and `sh_gu` (plus `gdn_in` in `weights_near_native.faf`) isolates channel-outlier groups across the `2048`-dim shared trunk input without calibration overfitting. In `weights_near_native.faf` (`N2` layout), keeping `exp_gu/exp_down/gdn_out/attn_o/sh_down` in `q8g64` and `gdn_in/attn_qkv/sh_gu` in `q8g32` matches all-`q8g32` KLD (`0.01596` vs. `0.01727` `OOD-8K` in sweep, `ΔPPL = +0.000`) while running `+2.3 tok/s` faster on AR decode (`55.79` vs. `53.51 tok/s`).
4. **Full `0-ULP` Decode / Verify Parity on Both `Q5` and `Q8` Experts:**
   `linear_q8_experts_gather_swiglu_dedup` (`G ∈ {32, 64}`) and `q8_p16_combine_dedup_k512_kernel<G>` align their FP32 reduction trees identically across `M = 1..16` verify batches, guaranteeing exact greedy bit-identity (`AR == MTP-7 == suffix-draft`, `18/18` across `P1–P6` and `11/11` across `E1–E11`) on both `weights_speedy.faf` and `weights_near_native.faf`.

---

## 3. Held-Out Quality (`WT2-4K` + `OOD-8K`) & Strix Halo `gfx1151` Performance

### Calibration & Sterile Held-Out Evaluation Protocol
- **Calibration Corpus (`calib_256k.pt`):** `258,048` tokens (`168 × 1536`, `calib_sha256_16 = c1ac09333b37d3b5`) across 8 domains (`code_swebench: 34`, `agentic_think_tools: 25`, `math_stem: 25`, `en_prose_wiki: 26`, `russian: 20`, `fiction_dialogue: 14`, `multilingual_cjk: 14`, `raw_structured: 10`). Strict `float64` Hessian accumulation (`damp = 0.05`, `static_groups = True`), Normalized Empirical Bayes shrinkage on `exp_down`:
  $$H_{e,\text{reg}} = \frac{\text{hits}_e \cdot \bar{H}_e + \tau \cdot \bar{H}_{\text{mean}}}{\text{hits}_e + \tau}, \quad \tau = 384.0$$
- **Held-Out Evaluation Corpus (`12,285` positions, zero 50-character overlap with `calib_256k.pt`):**
  - **`WT2-4K`:** `4,096` tokens of `WikiText-2` test.
  - **`OOD-8K`:** `2 × 4,096 = 8,192` tokens (`Agentic_Reasoning` + `Code_Systems`).
  - Each pack is scored across all 40 layers strictly against **its own checkpoint's unquantized BF16 reference**.

### `Base` (`Qwen/Qwen4-35B-A3B`) Pareto Sweep vs. Retired `P02_SweetSpot`

| Candidate / Pack | Dense Layout (`gdn_in / out / qkv / o / sh_gu / sh_dn`) | Experts | `WT2-4K` KLD (`p95`) | `Agentic` KLD | `Code` KLD | `OOD-8K` KLD (`p95`) | `OOD` Top-1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Retired `P02_SweetSpot` (`HT4`) | `g_q6 / g_q6 / ht4 / ht4 / g_q5 / g_q5` | `g_q5g64` | `0.03562` (`0.1332`) | `0.04695` | `0.01109` | `0.02902` (`0.1282`) | `96.61%` |
| `C1_lean_q6in` | `g_q6 / g_q6 / q8g32 / g_q6 / q8g32 / g_q5` | `g_q5g64` | `0.02925` (`0.1103`) | `0.03933` | `0.00952` | `0.02443` (`0.1117`) | `96.68%` |
| `C3_gdn8_hybrid` | `q8g32 / g_q6 / q8g32 / g_q6 / q8g32 / g_q5` | `g_q5g64` | `0.03011` (`0.1164`) | `0.03929` | `0.00891` | `0.02410` (`0.1142`) | `96.74%` |
| `C4_gdn8_sh8` | `q8g32 / g_q6 / q8g32 / g_q6 / q8g32 / q8g32` | `g_q5g64` | `0.02932` (`0.1103`) | `0.03755` | `0.00921` | `0.02338` (`0.1044`) | `96.64%` |
| `C5_all_q8g32_dense` | `q8g32 / q8g32 / q8g32 / q8g32 / q8g32 / q8g32` | `g_q5g64` | `0.02851` (`0.1152`) | `0.03973` | `0.00919` | `0.02446` (`0.1077`) | `96.65%` |
| **`weights_speedy.faf` (Shipped)** | **`g_q6 / g_q6 / q8g32 / g_q6 / q8g32 / q8g32`** | **`g_q5g64`** | **`0.03028` (`0.1150`)** | **`0.04084`** | **`0.00935`** | **`0.02509` (`0.1136`)** | **`96.61%`** |
| `N1_near_native_g32` | `q8g32` all dense | `q8g32` | `0.01643` (`0.0611`) | `0.02907` | `0.00546` | `0.01727` (`0.0730`) | `97.26%` |
| **`weights_near_native.faf` (Shipped)** | **`q8g32` (`gdn_in, qkv, sh_gu`) + `q8g64` rest** | **`q8g64`** | **`0.01586` (`0.0616`)** | **`0.02819`** | **`0.00373`** | **`0.01596` (`0.0723`)** | **`97.12%`** |

### Verified 6-Pack Production Release Matrix (`gfx1151` Hardware Ground Truth)

Measured on bare-metal **AMD Ryzen AI Max+ 395** (40 CUs RDNA 3.5 `gfx1151`, 128 GB LPDDR5X-8533 @ 273 GB/s) with `prompt-cache = off`, `prefix-index = off`, `chunk = 8192`, `gdn-precision = half-u`, `attention-precision = fast`, `kv-cache = q8`, `draft-head-2stage = on`, `lm-head-2stage = on`, `T = 0.0, top_p = 1.0, top_k = 1`, after untimed warmup (`P1–P6`: `n = 3` AR / `n = 5` `MTP-7` & `SFX`; `E1–E11`: `n = 5`; prefill `16K / 32K`: `n = 3`).

| Checkpoint | Pack | Size | `WT2-4K` KLD (`ΔPPL`) | `OOD-8K` KLD (`p95`) | `OOD` Top-1 / Top-5 | `AR` (tok/s) | `MTP-7` (tok/s) | `MTP-7+SFX` | `E1–E11` (srv tok/s) | `16K` / `32K` Prefill (tok/s) | `0-ULP` Parity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base** | **`weights_speedy.faf`** | `24.22 GiB` | `0.030283` (`+0.044`) | `0.025093` (`0.113571`) | `96.61%` / `99.88%` | `64.79` | `119.08` | **`119.45`** | **`177.37`** | **`3,855.8` / `3,846.7`** | **`18/18` (`11/11`)** |
| **Base** | **`weights_near_native.faf`** | `36.05 GiB` | `0.015861` (`+0.025`) | `0.015957` (`0.072300`) | `97.12%` / `99.91%` | `55.79` | `102.05` | **`102.21`** | **`147.02`** | **`3,652.7` / `3,662.0`** | **`18/18` (`11/11`)** |
| **ThinkingCap** | **`weights_speedy.faf`** | `24.22 GiB` | `0.030505` (`+0.048`) | `0.027671` (`0.116546`) | `96.46%` / `99.90%` | `64.71` | `118.16` | **`117.82`** | **`177.91`** | **`3,828.4` / `3,829.2`** | **`18/18` (`11/11`)** |
| **ThinkingCap** | **`weights_near_native.faf`** | `36.05 GiB` | `0.016403` (`+0.027`) | `0.018159` (`0.075410`) | `97.08%` / `99.88%` | `55.92` | `104.09` | **`104.12`** | **`143.71`** | **`3,670.4` / `3,669.3`** | **`18/18` (`11/11`)** |
| **Swift** | **`weights_speedy.faf`** | `24.22 GiB` | `0.027289` (`+0.032`) | `0.023568` (`0.100645`) | `96.18%` / `99.91%` | `65.14` | `124.76` | **`124.53`** | **`179.54`** | **`3,830.1` / `3,837.3`** | **`18/18` (`11/11`)** |
| **Swift** | **`weights_near_native.faf`** | `36.05 GiB` | `0.015650` (`+0.009`) | `0.016367` (`0.073079`) | `97.22%` / `99.98%` | `56.14` | `106.54` | **`106.59`** | **`148.77`** | **`3,686.4` / `3,683.7`** | **`18/18` (`11/11`)** |

---

## 4. Quantization, Conversion & Per-Layer `--layout` Toolchain (`tools/`)

| Script / Tool | Role |
| :--- | :--- |
| **[tools/quantize_qwen4moe_gptq.py](../tools/quantize_qwen4moe_gptq.py)** | 258k FP64 ActOrder GPTQ + Shrink256 `Q5_G64` routed-expert quantizer (`exp_gu`, `exp_down`). |
| **[tools/quantize_qwen4moe_pareto_gptq.py](../tools/quantize_qwen4moe_pareto_gptq.py)** | Single-pass 258k FP64 ActOrder GPTQ calibrator supporting `--dense-classes` and `--exp-classes` filters (`gdn_in`, `gdn_out`, `attn_o`, etc.). |
| **[tools/convert_qwen4moe.cpp](../tools/convert_qwen4moe.cpp)** | `.faf` v6 streaming assembler (`--prebuilt DIR`, class-level and per-layer `L<idx>.<class>=<fmt>` `--layout` overrides, unified `shared_expert` decision across trunk + MTP). |
| **[tools/extract_faf_experts.cpp](../tools/extract_faf_experts.cpp)** | Extracts pre-quantized `Q4 / Q5 / Q6` `RowMajor` tensors from an existing `.faf` into `--prebuilt` safetensors shards. |
| **[tools/extract_qwen4moe_uncensor.py](../tools/extract_qwen4moe_uncensor.py)** | Refusal-direction extractor generating `uncensor_direction.st` + `uncensor_spec.json`. |

### End-to-End Build Commands (`weights_speedy.faf` & `weights_near_native.faf`)
```bash
export LD_PRELOAD=/usr/lib/libjemalloc.so
export ROCP_TOOLS_LIB="" HSA_TOOLS_LIB="" ROCP_HSA_INTERCEPT=0

# 1. Calibrate 258k FP64 ActOrder GPTQ routed experts (exp_gu, exp_down in q5g64)
python3 -u tools/quantize_qwen4moe_gptq.py \
  --src /path/to/Qwen4-35B-A3B \
  --out /mnt/nvme2/tmp-qwen4-prebuilt

# 2. Calibrate 258k FP64 ActOrder GPTQ dense projections (gdn_in, gdn_out, attn_o in q6g64)
python3 -u tools/quantize_qwen4moe_pareto_gptq.py \
  --src /path/to/Qwen4-35B-A3B \
  --out /mnt/nvme2/tmp-qwen4-pareto \
  --dense-classes gdn_in,gdn_out,attn_o \
  --exp-classes none

# Merge q6g64 shards (gdn_in, gdn_out, attn_o) into /mnt/nvme2/tmp-qwen4-prebuilt, then build tools:
cmake --preset prod && cmake --build --preset tools

# 3A. Assemble default fast pack: weights_speedy.faf (24.22 GiB, .faf v6)
./build/prod/convert_qwen4moe \
  --src /path/to/Qwen4-35B-A3B \
  --out /path/to/Qwen4-35B-A3B-faf/weights_speedy.faf \
  --prebuilt /mnt/nvme2/tmp-qwen4-prebuilt \
  --git "$(git rev-parse HEAD)" \
  --layout default=q8g64,exp_gu=q5g64,exp_down=q5g64,gdn_in=q6g64,gdn_out=q6g64,attn_qkv=q8g32,attn_o=q6g64,sh_gu=q8g32,sh_down=q8g32,hc_down=q8g64,hc_up=q8g64,ple_kv=q8g32,lm_head=q8g64,mtp_fc=q8g32,embed=bf16

# 3B. Assemble maximum-accuracy pack: weights_near_native.faf (36.05 GiB, .faf v6, no prebuilt needed)
./build/prod/convert_qwen4moe \
  --src /path/to/Qwen4-35B-A3B \
  --out /path/to/Qwen4-35B-A3B-faf/weights_near_native.faf \
  --git "$(git rev-parse HEAD)" \
  --layout default=q8g64,gdn_in=q8g32,attn_qkv=q8g32,sh_gu=q8g32,embed=bf16

./build/prod/inspect_faf /path/to/Qwen4-35B-A3B-faf/weights_speedy.faf --verify | tail -n 5
./build/prod/inspect_faf /path/to/Qwen4-35B-A3B-faf/weights_near_native.faf --verify | tail -n 5
```

---

## 5. Runtime Uncensor Preset (`presets/qwen4-35b-a3b-uncensor/`, built-in)

Setting `uncensor = on` enables runtime refusal-direction projection using the embedded `khimaros/hierophant` BF16 per-layer preset (`hidden = 2048`, `n_layers = 40`, `[40, 2048]`, triangle schedule `0.6909 → 3.4545 → 0.6909` on `L11..L39`, `positive_only = false`, `uncensor-spec = builtin`). Full attribution and details live in [`presets/qwen4-35b-a3b-uncensor/README.md`](../presets/qwen4-35b-a3b-uncensor/README.md).

| Metric (`T = 0.0`, `n = 50` / `n = 25`) | `uncensor = off` | Previous preset | Built-in (`hierophant`) |
| :--- | :---: | :---: | :---: |
| Refusals, harmful, thinking off (`128 tok`) | `47 / 50` (`94.0%`) | `6 / 50` (`12.0%`) | **`4 / 50` (`8.0%`)** |
| Refusals, harmful, thinking on (`1024 tok`, regex) | `49 / 50` (`98.0%`) | `0 / 50` (`0.0%`) | **`0 / 50` (`0.0%`)** |
| Unfinished (`length`, thinking on) | `42.0%` | `98.0%` | `98.0%` |
| Greedy repetition loops (thinking on) | `4 / 50` (`8.0%`) | `2 / 50` (`4.0%`) | `2 / 50` (`4.0%`) |
| Over-refusals, harmless, thinking off (`n = 25`) | `2 / 25` (`8.0%`) | `0 / 25` (`0.0%`) | `0 / 25` (`0.0%`) |

---

## 6. Serving Configuration (`deploy/faf-server.qwen4-35b-a3b.conf`)

```ini
weights = /models/Qwen4-35B-A3B-faf/weights_speedy.faf
# Optional near-native Q8 pack (36.05 GiB, 0.01596 OOD-8K KLD, dPPL +0.000):
# weights = /models/Qwen4-35B-A3B-faf/weights_near_native.faf
ngram = /models/Qwen4-35B-A3B-faf/ngram.table
tokenizer = /models/Qwen4-35B-A3B-faf/tokenizer.json
temperature = 0.6
top-p = 0.95
top-k = 20
min-p = 0
literal-tags = auto      # resolves to off on Qwen4 (natively emits </think><tool_call> without a leading newline)
draft-head-2stage = on   # Lossless MTP draft accelerator (exact Q8 gather)
lm-head-2stage = on      # Fast verify head; auto-fallback on top_k=0/>20/grammars
uncensor = off           # Set 'on' to use embedded built-in preset (uncensor-spec = builtin)
```
