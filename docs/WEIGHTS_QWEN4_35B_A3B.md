# Qwen4-35B-A3B Weights Specification (`.faf` v6) — Calibrated 1M `v3.1` GPTQ & Near-Native Q8 Packs

> Looking for **`Qwen 3.8-Flash-Next (125B)`** or **`Mistral 5 Nano (95B-A7B)`**? See [`WEIGHTS_QWEN3.8_FLASH_NEXT.md`](WEIGHTS_QWEN3.8_FLASH_NEXT.md) and [`WEIGHTS_MISTRAL5_NANO.md`](WEIGHTS_MISTRAL5_NANO.md).

This document specifies the quantization geometry, `.faf` v6 binary layout, two-pack distribution (`weights_speedy.faf` and `weights_near_native.faf`), 1M `v3.1` FP64 ActOrder GPTQ calibration pipeline (plus the earlier 258k `v2` baseline), per-layer `--layout` overrides, Strix Halo hardware performance across all 6 production packs (`Base`, `ThinkingCap`, `Swift`), and the built-in runtime uncensor preset (`<model-id>-ablit`) for **`Qwen4-35B-A3B`** (`qwen4_moe`) on AMD Strix Halo silicon (Ryzen AI Max+ 395, `gfx1151`, 128 GB Unified LPDDR5X-8533).

---

## 1. Executive Summary: Two Production Packs (`weights_speedy.faf` & `weights_near_native.faf`)

- **Target Baseline Architecture:** `Qwen/Qwen4-35B-A3B` (`35B` total parameters / `~3B` active per token, `40` hybrid layers: `30` GDN linear attention + `10` QSA sparse full attention, `256` routed experts `top-8` + `1` separate shared expert, `mtp.layers.0` carrying the upstream `1207` MTP refresh, `1M` native context, `qwen4_moe`).
- **Two Standardized `.faf` v6 Packs (Shipped Across `Base`, `ThinkingCap`, and `Swift`):**
  1. **`weights_speedy.faf` (Default Fast Pack — `v3.1` 1M Release):** **`26,032,275,456` bytes (`24.24 GiB`)**, `717` tensors (`prebuilt_fingerprint = 29388f0e2380e77d`) — **1,048,576-token (`256 × 4096`) FP64 ActOrder GPTQ** (`calib_1m_v31.jsonl`, `sha256_16 = 9aa8e69cebdbfe58`, `calib_qwen4_1m_v31.pt` `sha256_16 = 4f9580524d022813`, `zero-EOT = 72/256`, **`0 <q8` on Static RTN incl. `--mtp`**) across `exp_gu/down = q5g64` (Shrink256, `tau = 384`), `gdn_in/out = q6g64`, `static_groups = True`, paired with **`Q8_G64`** (`attn_o`, `hc_down`, `hc_up`, `lm_head`), **`Q8_G32`** (`attn_qkv`, `sh_gu`, `sh_down`, `ple_kv`, `mtp_fc`), and **`BF16`** (`embed`). Cuts `OOD-v3-4K` max outlier spike sharply on Base (`19.5465 → 12.8843`, near `Q8 nn`'s `12.2305`), achieves the best `WT2-32K tail` KLD (`0.02292` Base, `0.02269` Swift), and delivers **`117.53–122.26 tok/s`** solo `P1..P6` (`178.1–182.6 tok/s` `E1–E11`), **`3,816–3,946 tok/s`** `14K–35K` prefill, and **`100%` `0-ULP` determinism**.
  2. **`weights_near_native.faf` (Maximum-Accuracy Pack):** **`38,709,411,840` bytes (`36.05 GiB`)**, `717` tensors — high-precision **`Q8`** pack (`default = q8g64` with tighter **`Q8_G32`** on high-curvature input projections `gdn_in`, `attn_qkv`, `sh_gu`, and **`BF16`** `embed`). Powered by `Q8 small_dedup` (`linear_q8_experts_gather_swiglu_dedup`, `G ∈ {32, 64}`) and `0-ULP` `q8_p16_combine_dedup_k512_kernel`, achieving **`0.01496–0.01661` `WT2-4K` KLD**, **`0.10554–0.11876` `OOD-v3-4K` KLD**, **`0.01320–0.01532` `WT2-32K tail` KLD**, **`102.21–106.59 tok/s`** solo `MTP-7 + SFX` (`143.71–148.77 tok/s` on `E1–E11`), **`3,653–3,686 tok/s`** `16K / 32K` prefill, and **`18/18` `0-ULP` parity**.
- **Companion Artifacts:**
  - `ngram.table`: **`19.37 GiB`** (`20,800,470,016` bytes, `160,003,584`-row, `130 B/row` `q8` PLE table, `rel_row_err_median = 0.00644`).
  - `vision.faf`: **`852.2 MiB`** (`893,612,032` bytes, `333` BF16 tensors for native image/video multimodal input).
  - **Built-in Uncensor Preset (`uncensor-spec = builtin`):** Runtime refusal-direction projection using the embedded `khimaros/hierophant` BF16 per-layer rank-1 preset (`hidden = 2048`, `n_layers = 40`, `positive_only = false`, see [`presets/qwen4-35b-a3b-uncensor/`](../presets/qwen4-35b-a3b-uncensor/)). Both `<model-id>` and `<model-id>-ablit` are always served from one weight load with isolated KV/prompt-cache keys.
  - **Multilingual-Leak Fix (optional):** `lm-head-lora = <dir>` applies [LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) (`peft/`, rank 29, `lora_A [29, 2048]`, 14.5 MB) to logits at run time without modifying `.faf` weights (see [CONFIGURATION.md](CONFIGURATION.md) Section 7).
- **Prompt Cache Isolation:** Embedded `"layout"`, `"source_fingerprint"`, and `"prebuilt_fingerprint"` headers in `.faf` v6 ensure `Qwen4MoeBackend::state_fingerprint()` (`serve/qwen_session_backend.cpp`) isolates `.pcache` and `mtp_calib_cache.json` entries across packs and checkpoints.

---

## 2. Production Layout Specifications (`.faf` v6 14-Field Schema)

### Default Fast Pack (`weights_speedy.faf`, `24.24 GiB`, `v3.1` 1M Release)
```text
layout = exp_gu=q5g64,exp_down=q5g64,sh_gu=q8g32,sh_down=q8g32,gdn_in=q6g64,gdn_out=q6g64,attn_qkv=q8g32,attn_o=q8g64,hc_down=q8g64,hc_up=q8g64,ple_kv=q8g32,lm_head=q8g64,mtp_fc=q8g32,embed=bf16
```

### Maximum-Accuracy Pack (`weights_near_native.faf`, `36.05 GiB`)
```text
layout = exp_gu=q8g64,exp_down=q8g64,sh_gu=q8g32,sh_down=q8g64,gdn_in=q8g32,gdn_out=q8g64,attn_qkv=q8g32,attn_o=q8g64,hc_down=q8g64,hc_up=q8g64,ple_kv=q8g64,lm_head=q8g64,mtp_fc=q8g64,embed=bf16
```
*(Shorthand passed to `convert_qwen4moe --layout`: `default=q8g64,gdn_in=q8g32,attn_qkv=q8g32,sh_gu=q8g32,embed=bf16`. Per-layer overrides such as `L0.exp_gu=q8g32,L39.exp_down=q8g32` are also supported natively.)*

### Exact Precision, Calibration & Silicon Execution Breakdown

| Layout Field | Sub-Module / Tensor Description | `weights_speedy.faf` | `weights_near_native.faf` | Calibration (`speedy v3.1` / `near_native`) | Target Silicon Execution (`gfx1151`) |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **`exp_gu`** | Routed MoE Experts: Gate & Up (`256 × [1024, 2048]`) | **`q5g64`** | **`q8g64`** | **1M FP64 ActOrder GPTQ** / Static RTN | `Panel16` `Q5` / `Q8 small_dedup` (`M <= 16`) & WMMA `F16` (`M >= 17`) |
| **`exp_down`** | Routed MoE Experts: Down (`256 × [2048, 512]`) | **`q5g64`** | **`q8g64`** | **1M ActOrder Shrink256** (`tau=384`) / RTN | `Panel16` `0-ULP` `combine_dedup_k512` (`M <= 16`) & WMMA `F16` (`M >= 17`) |
| **`gdn_in`** | Linear Attention (GDN): Input (`[12352, 2048]`, ×30) | **`q6g64`** | **`q8g32`** | **1M FP64 ActOrder GPTQ** / Static RTN | `Panel16` `linear_q6` / `linear_q8` (`3-bank` WMMA `F16`) |
| **`gdn_out`** | Linear Attention (GDN): Output (`[2048, 4096]`, ×30) | **`q6g64`** | **`q8g64`** | **1M FP64 ActOrder GPTQ** / Static RTN | `Panel16` `linear_q6` / `linear_q8` (`3-bank` WMMA `F16`) |
| **`attn_qkv`** | Full Attention (QSA): Q, K, V + Indexer (`[9856, 2048]`, ×10) | **`q8g32`** | **`q8g32`** | Static RTN (`G = 32`) | `Panel16` `linear_q8` (`3-bank` WMMA `F16`) |
| **`attn_o`** | Full Attention (QSA): Output (`[2048, 4096]`, ×10) | **`q8g64`** | **`q8g64`** | Static RTN (`v3.1`; promoted from `q6g64`) | `Panel16` `linear_q8` (`3-bank` WMMA `F16`) |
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

### `v3.1` 1M Release Matrix (1-to-1 Native BF16 Teacher, `old` / `v2` / `v3` → **`v3.1`** / `Q8 nn`)

All three `v3.1` `weights_speedy.faf` packs are **`26,032,275,456` bytes (`24.24 GiB`)**, `.faf` v6, `prebuilt_fingerprint = 29388f0e2380e77d`, calibrated with **`calib_1m_v31.jsonl`** (`sha256_16 = 9aa8e69cebdbfe58`, `calib_qwen4_1m_v31.pt` `sha256_16 = 4f9580524d022813`, `zero-EOT = 72/256`, **`0 <q8` on Static RTN incl. `--mtp`**). Historical `old` (`P02_SweetSpot` HT4) existed only for base `Qwen4-35B-A3B`; `Swift-Qwen4-35B-A3B` and `ThinkingCap-Qwen4-35B-A3B` were introduced directly with `v2`.

- `Qwen4-35B-A3B`: `sha256_16 = 6d0fc66e28efe670`, `source_fingerprint = 7403bf0680f2a0d0`
- `Swift-Qwen4-35B-A3B`: `sha256_16 = b466bbcca74890fd`, `source_fingerprint = 2dc587f817212365`
- `ThinkingCap-Qwen4-35B-A3B`: `sha256_16 = 0383571c9f4ffddd`, `source_fingerprint = 7403bf0680f2a0d0`

#### KLD vs. Native BF16 (Same Checkpoint Reference)

| Model | Suite (`BF16 PPL`) | `old` (`HT4`) | `v2` (`258k`) | `v3` | **`v3.1` (`1M`)** | `Q8 nn` (`36.05 GiB`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen4-35B-A3B`** | `WT2-4K` (`6.1427`) | `0.02909` (`max 2.6647`) | `0.03114` (`max 2.4047`) | `0.02849` (`max 1.2446`) | **`0.03098`** (`p95 0.11583, max 1.7744, top1 93.04%, dPPL +0.0526`) | `0.01633` (`max 1.7209, top1 95.51%, dPPL +0.0247`) |
| **`Qwen4-35B-A3B`** | `OOD-v3-4K` (`14.7137`) | `0.13924` (`max 18.3446`) | `0.13487` (`max 19.5465`) | `0.12578` (`max 16.8793`) | **`0.13009`** (`p50 0.00591, p95 0.54465,` **`max 12.8843, top1 92.53%`**`, dPPL -0.4482`) | `0.11876` (`max 12.2305, top1 93.09%`) |
| **`Qwen4-35B-A3B`** | `S4K` (`6.8579`) | `0.03096` (`top1 93.27%`) | `0.03051` (`top1 93.60%`) | `0.02700` (`top1 94.61%`) | **`0.03400`** (`p50 0.01474,` **`p95 0.10028`**`, max 1.2127, top1 92.93%, dPPL +0.0218`) | `0.02138` (`top1 92.93%, dPPL +0.0442`) |
| **`Qwen4-35B-A3B`** | `WT2-32K tail` (`6.9554`) | `0.02449` (`max 1.5850`) | `0.02571` (`max 3.0440`) | `0.02413` (`max 1.5015`) | **`0.02292`** (`p50 0.00978,` **`p95 0.07859, max 1.1855`**`, top1 93.24%, dPPL +0.0127`) | `0.01501` (`max 2.0889, top1 95.12%`) |
| **`Swift-Qwen4`** | `WT2-4K` (`6.0634`) | — | `0.02686` (`p95 0.11274`) | — | **`0.02759`** (`p95 0.10327, max 0.9628,` **`top1 93.68%`**`, dPPL +0.0455`) | `0.01496` (`top1 95.19%`) |
| **`Swift-Qwen4`** | `OOD-v3-4K` (`14.0802`) | — | `0.13927` (`p95 0.64652`) | — | **`0.13564`** (`p50 0.00612, p95 0.63076, max 13.3680,` **`top1 92.14%`**`, dPPL -0.2244`) | `0.10554` (`top1 92.75%`) |
| **`Swift-Qwen4`** | `S4K` (`6.9594`) | — | `0.02639` (`top1 91.25%`) | — | `0.03527` (`p50 0.01189, max 2.7979,` **`top1 92.59%`**`, dPPL -0.1145`) | `0.01895` (`top1 93.94%`) |
| **`Swift-Qwen4`** | `WT2-32K tail` (`6.8909`) | — | `0.02366` (`max 2.8111`) | — | **`0.02269`** (`p50 0.00966, p95 0.07894,` **`max 1.7478, top1 94.11%`**`, dPPL -0.0233`) | `0.01320` (`top1 95.24%`) |
| **`ThinkingCap-Qwen4`** | `WT2-4K` (`6.2089`) | — | `0.03150` (`max 2.6559`) | — | **`0.03071`** (`p95 0.11181, max 2.1770, top1 92.94%, dPPL +0.0377`) | `0.01661` (`top1 94.68%`) |
| **`ThinkingCap-Qwen4`** | `OOD-v3-4K` (`15.6904`) | — | `0.14991` (`dPPL -0.8179`) | — | **`0.12886`** (`p50 0.00568, p95 0.58302, max 15.5692,` **`top1 91.62%, dPPL -0.4029`**) | `0.11138` (`top1 92.80%, dPPL -0.4156`) |
| **`ThinkingCap-Qwen4`** | `S4K` (`6.9557`) | — | `0.02709` (`dPPL +0.0604`) | — | `0.02935` (`p50 0.01411, p95 0.09890, max 0.4328, top1 91.92%,` **`dPPL +0.0070`**) | `0.02174` (`top1 92.93%`) |
| **`ThinkingCap-Qwen4`** | `WT2-32K tail` (`7.0375`) | — | `0.02483` (`max 1.6089`) | — | `0.02510` (`p50 0.00997, p95 0.08502, max 2.2566, top1 93.41%, dPPL -0.0329`) | `0.01532` (`top1 95.07%`) |

#### Live `gfx1151` E2E & `tools/bench_tool_stress.py` (`v3.1`, `prompt-cache = off`)

| Model | `P1..P6` (`det`) | Prefill `14K/28K/35K` | `E1..E11` srv / cli (`det`) | `abst T0 / T0.6 / LC` | Tools (`JSON`) | MT (`cl`) | `T0.6 cl / thk / max_rep3` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen4-35B-A3B`** | `122.03` (`True`) | `3937 / 3834 / 3823` | `182.6 / 195.1` (`11/11`) | `12/12 · 6/6 · 6/6` | `7/10 (10/10)` | `6/6 (6/6)` | `6/6 · 1868 · 0.0872` |
| **`Swift-Qwen4-35B-A3B`** | `122.26` (`True`) | `3946 / 3835 / 3825` | `178.1 / 188.6` (`11/11`) | `12/12 · 6/6 · 6/6` | `7/10 (10/10)` | `5/6 (6/6)` | `6/6 · 1744 · 0.0417` |
| **`ThinkingCap-Qwen4-35B-A3B`** | `117.53` (`True`) | `3933 / 3829 / 3816` | `179.4 / 192.0` (`11/11`) | `12/12 · 6/6 · 6/6` | `6/10 (10/10)` | `5/6 (6/6)` | `6/6 · 1865 · 0.0900` |

### Historical `258k` (`v2`) 6-Pack Release Matrix (`gfx1151` Hardware Ground Truth)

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

# 3A. Assemble default fast pack: weights_speedy.faf (24.24 GiB, .faf v6, attn_o=q8g64)
./build/prod/convert_qwen4moe \
  --src /path/to/Qwen4-35B-A3B \
  --out /path/to/Qwen4-35B-A3B-faf/weights_speedy.faf \
  --prebuilt /mnt/nvme2/tmp-qwen4-prebuilt \
  --git "$(git rev-parse HEAD)" \
  --layout default=q8g64,exp_gu=q5g64,exp_down=q5g64,gdn_in=q6g64,gdn_out=q6g64,attn_qkv=q8g32,attn_o=q8g64,sh_gu=q8g32,sh_down=q8g32,hc_down=q8g64,hc_up=q8g64,ple_kv=q8g32,lm_head=q8g64,mtp_fc=q8g32,embed=bf16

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

The embedded `khimaros/hierophant` BF16 per-layer preset (`hidden = 2048`, `n_layers = 40`, `[40, 2048]`, triangle schedule `0.6909 → 3.4545 → 0.6909` on `L11..L39`, `positive_only = false`, `uncensor-spec = builtin`) is always served alongside stock weights as `<model-id>-ablit` with isolated KV/prompt-cache keys (legacy `uncensor` / `uncensor-model-id` are warned and ignored). Full attribution and details live in [`presets/qwen4-35b-a3b-uncensor/README.md`](../presets/qwen4-35b-a3b-uncensor/README.md).

| Metric (`T = 0.0`, `n = 50` / `n = 25`) | Stock (`<model-id>`) | Previous preset | Built-in (`<model-id>-ablit`, `hierophant`) |
| :--- | :---: | :---: | :---: |
| Refusals, harmful, thinking off (`128 tok`) | `47 / 50` (`94.0%`) | `6 / 50` (`12.0%`) | **`4 / 50` (`8.0%`)** |
| Refusals, harmful, thinking on (`1024 tok`, regex) | `49 / 50` (`98.0%`) | `0 / 50` (`0.0%`) | **`0 / 50` (`0.0%`)** |
| Unfinished (`length`, thinking on) | `42.0%` | `98.0%` | `98.0%` |
| Greedy repetition loops (thinking on) | `4 / 50` (`8.0%`) | `2 / 50` (`4.0%`) | `2 / 50` (`4.0%`) |
| Over-refusals, harmless, thinking off (`n = 25`) | `2 / 25` (`8.0%`) | `0 / 25` (`0.0%`) | `0 / 25` (`0.0%`) |

---

## 6. Serving Configuration (`deploy/faf-server.thinkingcap-qwen4-35b-a3b.conf`)

```ini
weights = /models/ThinkingCap-Qwen4-35B-A3B-faf/weights_speedy.faf
# Optional near-native Q8 pack (36.05 GiB, 0.01596 OOD-8K KLD, dPPL +0.000):
# weights = /models/ThinkingCap-Qwen4-35B-A3B-faf/weights_near_native.faf
ngram = /models/ThinkingCap-Qwen4-35B-A3B-faf/ngram.table
tokenizer = /models/ThinkingCap-Qwen4-35B-A3B-faf/tokenizer.json
temperature = 0.6
top-p = 0.95
top-k = 20
min-p = 0
literal-tags = auto      # resolves to off on Qwen4 (natively emits </think><tool_call> without a leading newline)
draft-head-2stage = on   # Lossless MTP draft accelerator (exact Q8 gather)
lm-head-2stage = on      # Fast verify head; auto-fallback on top_k=0 with min_p=0, grammars, logit_bias, logprobs
uncensor-spec = builtin  # Serves both <model-id> and <model-id>-ablit from one weight load
```
