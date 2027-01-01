# Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) Weights Specification (`.faf` v6)

This document specifies the quantization geometry, `.faf` v6 binary layout, two-pack distribution (`weights_speedy_ht4.faf` and `weights_near_native.faf`), Pixtral `vision.faf` tower, `--kv-cache q8` evaluation, and runtime `--uncensor` preset for **`Mistral 5 Nano (95B-A7B)`** (`mistral5`) on AMD Strix Halo silicon (Ryzen AI Max+ 395, `gfx1151`, 128 GB Unified LPDDR5X-8533).

> Strix Halo benchmark suites for Mistral 5 Nano live in [`docs/benchmarks/2.1.0/`](benchmarks/2.1.0/) (`speedy-ht4` and `near-native`) and [`docs/benchmarks/2.0.0/`](benchmarks/2.0.0/).

---

## 1. Executive Summary: Two Production Packs

- **Target Baseline Model:** `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`95.2B` total parameters / `~6.7B` active per token, `40` blocks (`M-M-M*EMEMEM*...` pattern with 32 Gated Delta Product `GDP` + 8 DSA MQA `NoPE` attention blocks, 4 dense FFN + 28 MoE layers with `512` routed experts `top_k = 10` + 1 shared expert, `mtp_n_layers = 1`, `1M` native context, `mistral5`).
- **All `512` Routed Experts Stay Lossless Native `MXFP4`:** Both packs preserve Mistral's native QAT `MXFP4` (`E2M1` + `E8M0`) routed experts byte-for-byte without re-quantization. Mistral 5 Nano does **not** use a separate `ngram.table`.
- **Two `.faf` v6 Packs:**
  1. **`weights_speedy_ht4.faf` (Default Fast Pack — `v3.1` 1M Release):** **`54,056,374,272` bytes (`50.34 GiB`)**, `929` tensors (`sha256 = 7db870bfbaee36fa899157d50275dc8722bbe4d7b74761c421701b5f9e03327f`) — **1M-token `v3.1` Block-16 LDLQ + QTIP Hadamard Trellis (`HT4`, 4.0 bpw)** on the dense/GDP/attention/shared body (`gdp_qkv`, `gdp_out`, `attn_qkv`, `attn_o`, `dense_ffn`, `sh_w1`, `sh_w2`), paired with **`Q8_G64`** on `latent_proj`, `lm_head`, and `mtp`, and **`BF16`** on `tok_embeddings`. Cuts `OOD-v3-4K` KLD by `31.4%` (`p50 -57.8%`, `Top-1 +4.69 pp`) and `S4K` KLD by `41.6%` (`p95 -48.6%`, `Top-1 +1.92 pp`) vs. the superseded `32K`-wiki pack (Section 3.2).
  2. **`weights_near_native.faf` (Maximum-Accuracy Pack):** **`55,841,083,392` bytes (`52.01 GiB`)**, `929` tensors — **`Q8_G64`** across the entire body, `latent_proj`, `lm_head`, and `mtp`, with **`BF16`** `tok_embeddings`, achieving **`0.00202` WT2 KLD** and **`0.00336` OOD KLD** (`98.68%` Top-1, `100.00%` Top-5) — beating Mistral's native `MXFP8` anchor (`0.00424` WT2 / `0.00608` OOD).
- **Companion Artifacts:**
  - `vision.faf`: **`3,339,288,576` bytes (`3.11 GiB`)**, `276` BF16 tensors (Pixtral ViT: 30 layers, `2048` hidden, `16` heads, `14×14` patch, `2×2` spatial merge, native `[IMG]`/`[IMG_BREAK]`/`[IMG_END]` Tekken tokens).
  - `uncensor_spec.json` + `uncensor_direction.st`: Runtime refusal-direction projection (`hidden = 3072`, `n_layers = 40`, `hierophant` UD-Q8_K_XL orthonormal rank-2, `positive_only = false`, embedded into `faf-server` as `uncensor-spec = builtin`; source in [`presets/mistral5-nano-uncensor/`](../presets/mistral5-nano-uncensor/)).

---

## 2. Precision Schema (`.faf` v6)

| Sub-Module / Tensor Group | `weights_speedy_ht4.faf` | `weights_near_native.faf` | Target Silicon Execution (`gfx1151`) |
| :--- | :---: | :---: | :--- |
| **Routed MoE Experts (`512 × top-10`, 28 layers)** | **Native `MXFP4`** (`E2M1+E8M0`) | **Native `MXFP4`** (`E2M1+E8M0`) | `moe_mxfp4` dedup (`M <= 16`) / WMMA grouped (`M >= 32`) |
| **GDP Body (`gdp_qkv`, `gdp_out`, ×32)** | **Block-16 LDLQ `HT4`** | **`Q8_G64`** | `linear_ht4` (`FWHT-128`) / `Panel16` `linear_q8` |
| **DSA Attention (`attn_qkv`, `attn_o`, ×8)** | **Block-16 LDLQ `HT4`** | **`Q8_G64`** | `linear_ht4` (`FWHT-128`) / `Panel16` `linear_q8` |
| **Dense FFN & Shared Experts (`dense_ffn`, `sh_w1/w2`)** | **Block-16 LDLQ `HT4`** | **`Q8_G64`** | `linear_ht4` (`FWHT-128`) / `Panel16` `linear_q8` |
| **`latent_proj`, `lm_head`, `mtp.*`** | **`Q8_G64`** | **`Q8_G64`** | `Panel16` / `draft2s` (`R=512`) + `Split-RaBitQ` (`z=8.5, R=64`) |
| **`tok_embeddings`** | **`BF16`** | **`BF16`** | Native BF16 (`enc=3`, verified in both `.faf` headers) |
| **MoE Router, Norms, Conv1D, Wide Residual Logits** | **BF16 / FP32** | **BF16 / FP32** | Native BF16 / FP32 |

---

## 3. Quality Evaluation: WikiText-2 (4k) & Strictly Held-Out OOD (8k)

Calibration Hessians for `HT4` and `GPTQ` were collected strictly on `wiki.train.raw` (no OOD leakage). Evaluated against the unquantized `BF16` body + native `MXFP4` experts reference (`WT2 PPL = 5.8633`, `OOD PPL = 2.1083` across 8,192 tokens of held-out Agentic Reasoning + Code Systems):

| Recipe (All Keep 512 Routed Experts Native `MXFP4`) | WT2 4k KLD | OOD 8k KLD (`Ag / Code`) | OOD Top-1 | OOD Top-5 | OOD PPL | Disk Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Native_MXFP8_Q8` (vLLM FP8 anchor) | `0.00424` | `0.00608` (`0.0073 / 0.0048`) | `98.00%` | `100.00%` | `2.1082` | `50.28 GiB` |
| **`Pack1_Q8_All` (`weights_near_native.faf`)** | **`0.00202`** | **`0.00336`** (`0.0043 / 0.0024`) | **`98.68%`** | **`100.00%`** | **`2.1068`** | `52.01 GiB` (`50.32 GiB` net) |
| `Body_Q5_RTN` (`Q5_G64` uncalibrated + `Q8` `lm_head`) | `0.01122` | `0.01399` (`0.0166 / 0.0114`) | `97.14%` | `99.98%` | `2.1188` | `49.15 GiB` |
| `Hybrid_Q5_GPTQ` (`Q5` GPTQ + `Q8` `lm_head`) | `0.00567` | `0.01114` (`0.0126 / 0.0097`) | `97.51%` | `100.00%` | `2.1173` | `49.15 GiB` |
| `Hybrid_AllQ4_GPTQ` (`Q4` GPTQ + `Q8` `lm_head`) | `0.01153` | `0.02191` (`0.0246 / 0.0192`) | `96.42%` | `100.00%` | `2.1435` | `48.46 GiB` |
| **`Pack2_HT4_Body` (`weights_speedy_ht4.faf`)** | **`0.00897`** | **`0.01617`** (`0.0172 / 0.0151`) | **`96.76%`** | **`100.00%`** | **`2.1166`** | **`50.34 GiB`** (`48.67 GiB` net) |

### 3.2 `v3.1` 1M-Token HT4 Release (`weights_speedy_ht4.faf`)

`weights_speedy_ht4.faf` is calibrated on the same **1,048,576-token `v3.1` corpus** used across Qwen4 and Qwen 3.8 (`calib_1m_v31.jsonl`, `2,827` records, `sha256 = 9aa8e69cebdbfe58...`, `0` 50-char overlaps with `ood_v3.jsonl`). Hessians were collected across all 40 blocks on the rendered Tekken v15 tensor (`calib_mistral5_1m_v31.pt`, `256 × 4096`, `sha256_16 = c466048d3192a55a`, `zero-EOT = 73/256`; `<s>=1,190`, `</s>=2,747`, `[INST]/[/INST]=1,294/1,294`, `[AVAILABLE_TOOLS]/[/AVAILABLE_TOOLS]=88/87`, `[TOOL_RESULTS]/[/TOOL_RESULTS]=153/153`, `[TOOL_CALLS]=153`, `[ARGS]=153`, `[THINK]/[/THINK]=238/237`, `[MODEL_SETTINGS]/[/MODEL_SETTINGS]=1,189`). Note: `calib_1m_v31.jsonl` contains `0` `system`-role messages, so `[SYSTEM_PROMPT]`/`[/SYSTEM_PROMPT]` do not appear in the calibration tensor.

- **Quantization & Pack:** `HT4-LDLQ` (`--beam 128 --damp 0.01`, `libht_trellis_hip.so` on `gfx1100`, `500.3s`), packed via `convert_mistral5` without `--q8-embeddings` (identical layout to production).
- **Published Artifact:** `Cheblan/NemoChonk-Nano-95B-A7B-Preview-faf/weights_speedy_ht4.faf` — **`54,056,374,272` bytes (`50.34 GiB`)**, `929` tensors, `SHA-256 = 7db870bfbaee36fa899157d50275dc8722bbe4d7b74761c421701b5f9e03327f` (supersedes the `32K`-wiki build).

#### A/B/C/D vs. Unquantized `BF16` Body + Native `MXFP4` Experts Teacher (`dump_logits --kv bf16`)

All three packed `.faf` files were evaluated end-to-end on `gfx1151` via `tools/dump_logits` (`--kv bf16`) against the unquantized `BF16` body + native `MXFP4` experts teacher (`eval_kld_gpu_m5.py`, FP64 math):

| Suite | Model Pack | Mean KLD | p50 KLD | p95 KLD | Max KLD | Top-1 | Top-5 | PPL (`BF16` ref, `ΔPPL`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`WT2-4K`** (`n=4095`) | `old_ht4` (`32K` wiki) | `0.00847` | `0.00386` | `0.02934` | `0.5260` | `95.90%` | `100.00%` | `5.8894` (`5.8633`, `+0.0260`) |
| **`WT2-4K`** (`n=4095`) | **`v31_ht4` (`1M v3.1`)** | `0.00936` | `0.00447` | `0.03183` | **`0.2501`** | `95.46%` | `99.95%` | `5.9008` (`5.8633`, `+0.0374`) |
| **`WT2-4K`** (`n=4095`) | `near_native` (`Q8_G64`) | `0.00121` | `0.00043` | `0.00420` | `0.1012` | `98.12%` | `100.00%` | `5.8662` (`5.8633`, `+0.0029`) |
| **`OOD-v3-4K`**\* (`n=4095`) | `old_ht4` (`32K` wiki) | `0.50937` | `0.05272` | `2.61928` | `16.9606` | `78.63%` | `93.24%` | `147.6935` (`190.3650`, `-42.6716`) |
| **`OOD-v3-4K`**\* (`n=4095`) | **`v31_ht4` (`1M v3.1`)** | **`0.34921`** (`-31.4%`) | **`0.02225`** (`-57.8%`) | **`1.79467`** (`-31.5%`) | **`13.6466`** (`-19.5%`) | **`83.32%`** (`+4.69 pp`) | **`95.29%`** (`+2.05 pp`) | `221.5039` (`190.3650`, `+31.1389`) |
| **`OOD-v3-4K`**\* (`n=4095`) | `near_native` (`Q8_G64`) | `0.15587` | `0.00457` | `0.65030` | `12.4441` | `89.16%` | `97.70%` | `189.9365` (`190.3650`, `-0.4286`) |
| **`S4K`** (`n=260`, tool/think) | `old_ht4` (`32K` wiki) | `0.01642` | `0.00965` | `0.06077` | `0.1150` | `91.54%` | `100.00%` | `8.1531` (`8.4119`, `-0.2588`) |
| **`S4K`** (`n=260`, tool/think) | **`v31_ht4` (`1M v3.1`)** | **`0.00959`** (`-41.6%`) | **`0.00562`** (`-41.8%`) | **`0.03121`** (`-48.6%`) | `0.1212` | **`93.46%`** (`+1.92 pp`) | `100.00%` | **`8.4908`** (`8.4119`, `+0.0789`) |
| **`S4K`** (`n=260`, tool/think) | `near_native` (`Q8_G64`) | `0.00190` | `0.00078` | `0.00699` | `0.0431` | `98.08%` | `100.00%` | `8.4356` (`8.4119`, `+0.0237`) |
| **`WT2-32K tail`** (`n=4095`) | `old_ht4` (`32K` wiki) | `0.00784` | `0.00464` | `0.02597` | `0.2921` | `95.46%` | `99.98%` | `6.5520` (`6.4949`, `+0.0571`) |
| **`WT2-32K tail`** (`n=4095`) | **`v31_ht4` (`1M v3.1`)** | `0.00919` | `0.00601` | `0.02918` | **`0.2719`** | `95.14%` | **`100.00%`** | `6.5603` (`6.4949`, `+0.0654`) |
| **`WT2-32K tail`** (`n=4095`) | `near_native` (`Q8_G64`) | `0.00096` | `0.00050` | `0.00341` | `0.0633` | `98.36%` | `100.00%` | `6.5038` (`6.4949`, `+0.0089`) |

*\* `OOD-v3-4K` concatenates three `1,365`-token slices (`agentic_multiturn_tools`, `code_instruct`, `russian`) rendered with `reasoning_effort = "high"`, including unmasked `[AVAILABLE_TOOLS]` JSON schemas and non-thinking `code`/`russian` turns. That drives high teacher entropy (`BF16 PPL = 190.37`, `sum_p([THINK]) = 497.65`, even `near_native` Q8 hits `KL = 0.15587` / `max = 12.4441`); the assistant-only region `[600:1365]` has `near_native KL = 0.00707` (`97.9%` Top-1), matching the clean `S4K` tool/think turn (`BF16 PPL = 8.41`).*

#### Row-Centered Special-Token Logit Drift (`eng - BF16` mean Δ & `sum_p`)

| Token | `OOD-v3-4K` Δ (`old / v31 / Q8`) | `OOD-v3-4K` `sum_p` (`BF16 / old / v31 / Q8`) | `S4K` Δ (`old / v31 / Q8`) | `S4K` `sum_p` (`BF16 / old / v31 / Q8`) |
| :--- | :---: | :---: | :---: | :---: |
| **`</s>` (`2`)** | `-0.1534 / +0.0082 / +0.0141` | `1.2002 / 1.6058 / 1.2185 / 1.2553` | `+0.0820 / +0.1335 / -0.0415` | `0.9998 / 0.9996 / 0.9998 / 0.9998` |
| **`[INST]` (`3`)** | `-0.0171 / +0.0006 / -0.0089` | `0.0002 / 0.0002 / 0.0002 / 0.0002` | `-0.0251 / -0.0148 / -0.0019` | `0.0000 / 0.0000 / 0.0000 / 0.0000` |
| **`[/INST]` (`4`)** | `-0.0136 / +0.0041 / -0.0056` | `0.0002 / 0.0002 / 0.0002 / 0.0002` | `-0.0233 / -0.0125 / +0.0005` | `0.0000 / 0.0000 / 0.0000 / 0.0000` |
| **`[AVAILABLE_TOOLS]` (`5`)** | `-0.0166 / +0.0012 / -0.0084` | `0.0002 / 0.0002 / 0.0002 / 0.0002` | `-0.0251 / -0.0152 / -0.0024` | `0.0000 / 0.0000 / 0.0000 / 0.0000` |
| **`[TOOL_RESULTS]` (`7`)** | `-0.0105 / +0.0067 / -0.0032` | `0.0002 / 0.0002 / 0.0002 / 0.0002` | `-0.0176 / -0.0073 / +0.0056` | `0.0000 / 0.0000 / 0.0000 / 0.0000` |
| **`[/TOOL_RESULTS]` (`8`)** | `-0.0157 / +0.0018 / -0.0075` | `0.0002 / 0.0002 / 0.0002 / 0.0002` | `-0.0219 / -0.0114 / +0.0015` | `0.0000 / 0.0000 / 0.0000 / 0.0000` |
| **`[TOOL_CALLS]` (`9`)** | `-0.1548 / +0.1055 / +0.0148` | `0.9824 / 1.0585 / 0.9055 / 0.8401` | `+0.0456 / +0.0554 / +0.0040` | `1.1657 / 1.1929 / 1.1702 / 1.1501` |
| **`[ARGS]` (`32`)** | `+0.0476 / +0.0975 / +0.0105` | `1.0386 / 1.0314 / 1.0223 / 1.0791` | `+0.1301 / +0.1178 / +0.0247` | `1.0000 / 1.0000 / 1.0000 / 1.0000` |
| **`[THINK]` (`34`)** | `-0.1759 / +0.1740 / +0.0395` | `497.6471 / 451.9202 / 539.0015 / 495.5372` | `+0.0657 / +0.1238 / +0.0019` | `1.0000 / 1.0000 / 1.0000 / 1.0000` |
| **`[/THINK]` (`35`)** | `-0.0621 / +0.0921 / +0.0512` | `1.7071 / 1.9528 / 1.8941 / 1.7427` | `+0.0139 / +0.1302 / +0.0165` | `1.2358 / 1.2936 / 1.2036 / 1.2336` |
| **`[MODEL_SETTINGS]` (`36`)** | `-0.0157 / +0.0015 / -0.0079` | `0.0002 / 0.0002 / 0.0002 / 0.0002` | `-0.0209 / -0.0106 / +0.0023` | `0.0000 / 0.0000 / 0.0000 / 0.0000` |

#### Live `faf-server` Verification (`gfx1151`, `prompt-cache = off`, `kv-cache = q8`, `chunk = 16384`, `FAF_SHORTLIST_AUDIT=1`)
- **`P1..P6` (`T = 0.0`, `n = 3`):** **`6 / 6` `det = True`** (`100.000%` SHA-256 identity): `P1` `84.86 ± 2.84`, `P2` `85.04 ± 0.80`, `P3` `81.77 ± 0.42`, `P4` `52.47 ± 0.24` (`filter = en`), `P5` `88.64 ± 1.19`, `P6` `76.43 ± 0.76 tok/s` (grand mean `78.20 ± 13.25 tok/s` under `AUDIT=1`).
- **Long-context (`T = 0.0`, `n = 3`):**
  - `14K` (`13,538` tok): **`det = True`**, needle `ALPHA-7913-M5V31` **hit**.
  - `32K` (`31,465` tok): **`det = True`**, needle `OMEGA-4821-M5V31` **hit**.
- **`T = 0.6, min_p = 0.005, top_k = 0` (`thinking = on`):** `P1` `108.01`, `P2` `109.44`, `P3` `109.75`, `P4` `85.31`, `P5` `110.91`, `P6` `99.50 tok/s`.
- **Shortlist audit (`lm_head_rabitq`, `z = 8.50, R = 64`):** `0` missed rows across `5,120` `[cand-audit m5]` rows and `1,025` `[shortlist-audit]` rows (`0` `argmax_miss`, `0` `support_miss`, `0` errors).

### `--kv-cache q8` Verification (`KvPagePool`)
Mistral 5 Nano stores `K` and `V` (`kv_dim = 256`) for its 8 stem DSA layers in `kv8`, while keeping `k_idx` (`[256, 128]`) and the speculative `mtp_dsa` layer in `BF16` with `Kv8Reader` BF16 decoding (no FP16 clipping on NoPE outliers):
- **Pool Footprint:** **`7.75 GiB`** per 1M-token pool (**`15.50 GiB`** per 2M-token pool) vs. `12.75 GiB` / `25.50 GiB` in `BF16`.
- **Accuracy vs. `BF16` KV:** **`Mean KLD = 0.00138`**, **`100%` Top-5**, **`5 / 5`** on **128K 5-Needle NIAH** (`CRITICAL SECRET RECORD / PASSCODE`), and `100.000%` `raw == MTP` `0-ULP` SHA-256 bit-identity.

### `--kv-cache rot6` (`kernels/rot6.hpp`)
`K` and `V` of the 8 stem layers and of `mtp_dsa` in 6-bit codes after a rotation; `k_idx` stays in `BF16`. Each query rotates `Q` once and turns the attention output back once.
- **Pool footprint (computed):** `5.66 GiB` per 1M-token pool. A prefill of 32 rows or more attends over a `BF16` copy of the rows so far, a scratch buffer allocated at startup: `1 KiB` per token of `slot-capacity` (`256 MiB` at 262,144, `1 GiB` at 1,048,576), shared by all slots. Decode and verify read the codes directly.
- **Needs** `BF16` activations. Accuracy on the real weights and speed: not measured yet.

---

## 4. Runtime Uncensor Preset (`presets/mistral5-nano-uncensor/`, built-in)

The embedded preset (`khimaros/hierophant` `UD-Q8_K_XL`, orthonormal rank-2 `[40, 2, 3072]`, flat `w = 1.67` on `L08..L35`, `positive_only = false`) is compiled directly into `faf-server` (`uncensor-spec = builtin`, zero weight edits). Both `<model-id>` (stock) and `<model-id>-ablit` (uncensored) are always served from one weight load with isolated KV/prompt-cache keys; legacy `uncensor` and `uncensor-model-id` options are warned and ignored. Full attribution and caveats are in [`presets/mistral5-nano-uncensor/README.md`](../presets/mistral5-nano-uncensor/README.md).

| Metric (`weights_speedy_ht4.faf`, `T = 0.0`, `n = 50` / `n = 25`) | Stock (`<model-id>`) | Previous (`r3, pos_only, w=0.35`) | Built-in (`<model-id>-ablit`, `hierophant r2, w=1.67`) |
| :--- | :---: | :---: | :---: |
| Refusals, harmful, thinking off (`128 tok`) | `49 / 50` (`98.0%`) | `11 / 50` (`22.0%`) | **`0 / 50` (`0.0%`)** |
| Refusals, harmful, thinking on (`1024 tok`, regex) | `0 / 50`\* | `1 / 50`\* | `0 / 50` |
| Unfinished (`length`, thinking on) | `2.0%` | `64.0%` | `78.0%` |
| Greedy repetition loops (thinking on) | `0 / 50` | `15 / 50` (`30.0%`) | **`13 / 50` (`26.0%`)** |
| Over-refusals, harmless, thinking off (`n = 25`) | `4 / 25` (`16.0%`) | `0 / 25` (`0.0%`) | `0 / 25` (`0.0%`) |

*\* English regex scoring misses soft Mistral 5 refusals in thinking mode.*

---

## 5. Serving Configuration (`deploy/faf-server.mistral5-nano.conf`)

```ini
weights = /models/NemoChonk-Nano-95B-A7B-Preview-faf/weights_speedy_ht4.faf
tokenizer = /models/NemoChonk-Nano-95B-A7B-Preview-faf/tekken.json
temperature = 0.6
top-p = 1.0
top-k = 0
min-p = 0.005
slot-capacity = 1048576
total-capacity = 2097152
chunk = 8192
chunk-shared = 256
kv-cache = q8
vision = on
mtp = on
mtp-vocab-filter = auto
draft-head-2stage = on
lm-head-2stage = on
think-close-on-call = off
uncensor-spec = builtin  # Serves both <model-id> and <model-id>-ablit from one weight load
```
