# Dead Ideas & Disproved Hypotheses

This file documents architectures, drafters, and optimizations that were implemented, benchmarked rigorously on AMD Strix Halo (`gfx1151`), and **rejected** — so contributors and agents do not burn time re-exploring dead ends without a fundamentally different premise.

---

## 1. DFlash2 Parallel Block Drafter (vs. Native MTP-7)

- **Archived branch:** `dead/dflash2-eval` (`403f771`, branched from `main` @ `cf98dfc`)
- **Hardware:** AMD Ryzen AI Max+ 395 (`gfx1151`, LPDDR5X-8533, 273 GB/s peak)
- **Protocol:** `P1–P6` standardized prompts (`max_tokens=256`, `T=0.0`, `top_p=1.0`, `top_k=1`, `--prompt-cache off`, `--suffix-draft off`, `trials=2`, untimed warmup ping). All 6 SHA-256 digests matched native `MTP-7` **bit-for-bit (`det_all=True`)**.
- **Verdict:** **NO-GO.** Even after porting DFlash2 completely to `Act::BF16`, adding compact `draft_head_2s`, and implementing a sunk-cost post-draft Cost gate (`OnlineMtpLut`), it still loses to native `MTP-7` on both models — and even at a hypothetical **`0.00 ms` draft time**, the headroom is only `+2.8%` to `+3.7%` EN.

### What Actually Happened

1. **Acceptance quality (`tok/fwd`) is not the problem.**
   At full `block=8` (7 drafts), DFlash2 matches or beats `MTP-7` in raw tokens accepted per verify forward:
   - `Qwen4-35B-A3B` (`dflash2_incoai_q4_hybrid.faf`): `2.96` vs `2.91` EN (`+1.7%`; `P3: 2.98 vs 2.94`, `P5: 2.83 vs 2.43`, `P6: 2.51 vs 2.44`).
   - `Qwen3.8-Flash-Next` (`dflash2_q6q8.faf`): `3.80` vs `3.54` EN (`+7.4%`; `P1: 4.83 vs 4.41`, `P3: 3.88 vs 3.37`, `P5: 2.72 vs 2.40`, `P6: 2.91 vs 2.67`).

2. **Fixed-block DFlash2 gets crushed by verify cost.**
   Without per-position truncation, DFlash2 blindly runs `M=8` verify (`~30 ms` on Qwen4, `~48 ms` on Q3.8-FN) even when only 1–2 tokens are accepted. Native `MTP-7` stops early via its Cost gate and averages much shorter verify passes (`~20.5–25.8 ms/fwd` on Qwen4, `~33.0–42.7 ms/fwd` on Q3.8-FN). Shrinking the fixed block to `b4`/`b5` cuts verify cost but destroys acceptance on easy prompts (e.g., `P2_math` on Q3.8-FN drops `4.83 → 3.76 tok/fwd`).

3. **Full optimization (`Act::BF16` + compact `draft_head_2s` + post-draft Cost gate) closes most of the gap, not all of it.**
   Each optimization worked exactly as predicted:
   - `Act::BF16` end-to-end (`dflash_features_`, `dynconv`, `silu_mul`, `split_rows`, `qk_norm_rope`, `attention`, `kv_ring_store`, `selector_walk`, `0` spills, `16` waves/SIMD): **`-0.73 ms/round`** on Qwen4, **`-1.18 ms/round`** on Q3.8-FN.
   - Compact `draft_head_2s` (vs full 248k `lm_head_2s`): **`-0.49 ms/round`** on both models.
   - Sunk-cost post-draft Cost gate (`OnlineMtpLut`, truncating `8 → 2..8` before `forward_verify_rows` using `selector_walk` top-1 softmax probability and online `verify_time_ns`): **`+24.2 tok/s` (`+25.8%`)** on Qwen4 and **`+12.8 tok/s` (`+17.8%`)** on Q3.8-FN, beating manual margin thresholds.

### Measured Results (`--prompt-cache off`, `T=0.0`, `suffix=off`)

#### `Qwen4-35B-A3B` (`dflash2_incoai_q4_hybrid.faf`, 400 MB, `hc_mixed`, `block=8`)

| Configuration | `d` (`ms/round`) | Measured EN / ALL (tok/s) | CF `d=1.5 ms` | CF `d=1.0 ms` | CF `d=0.0 ms` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline: `MTP-7` (`filter=en`)** | `0.67 ms/step` | **`127.10 / 117.88`** | — | — | — |
| DFlash2 `F32 + lm_head_2s + gate=off` | `3.42 ms` | `90.17 / 84.73` | — | — | `100.8 / 94.7` |
| DFlash2 `BF16 + lm_head_2s + gate=off` | `2.69 ms` | `91.87 / 86.50` | `95.5 / 89.9` | `97.0 / 91.3` | `100.4 / 94.5` |
| DFlash2 `BF16 + draft_head_2s (en) + gate=off` | `2.20 ms` | `93.73 / 85.08` | `95.9 / 87.1` | `97.5 / 88.5` | `100.9 / 91.5` |
| DFlash2 `BF16 + draft_head_2s (en) + gate=cost` | `2.24 ms` | `117.94 / 108.56` | `121.8 / 112.2` | `124.6 / 114.8` | `130.6 / 120.4` |
| DFlash2 `BF16 + draft_head_2s (en+ru) + gate=cost` | `2.28 ms` | `117.84 / 111.89` | `121.9 / 115.8` | `124.7 / 118.5` | `130.7 / 124.2` |
| DFlash2 `BF16 + draft_head_2s (en) + margin=1.5` | `2.23 ms` | `117.15 / 108.99` | `121.3 / 112.9` | `124.4 / 115.8` | `130.9 / 122.1` |

#### `Qwen3.8-Flash-Next` (`dflash2_q6q8.faf`, 655 MB, `stream_mean`, `block=8`, and `dflash2_q4_hybrid.faf`, 527 MB)

| Configuration | `d` (`ms/round`) | Measured EN / ALL (tok/s) | CF `d=1.5 ms` | CF `d=1.0 ms` | CF `d=0.0 ms` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline: `MTP-7` (`filter=en`)** | `0.75 ms/step` | **`91.35 / 83.38`** | — | — | — |
| DFlash2 `F32 + lm_head_2s + gate=off` | `5.75 ms` | `69.48 / 65.19` | — | — | `77.7 / 72.9` |
| DFlash2 `BF16 + lm_head_2s + gate=off` | `4.57 ms` | `71.90 / 67.52` | `76.3 / 71.7` | `77.1 / 72.4` | `78.7 / 73.9` |
| DFlash2 `BF16 + draft_head_2s (en) + gate=off` | `4.08 ms` | `72.21 / 64.20` | `75.9 / 67.5` | `76.7 / 68.2` | `78.3 / 69.6` |
| DFlash2 `BF16 + draft_head_2s (en) + gate=cost` | `4.05 ms` | `85.03 / 77.03` | `90.9 / 82.4` | `92.2 / 83.5` | `94.8 / 85.9` |
| DFlash2 `BF16 + draft_head_2s (en+ru) + gate=cost` | `4.09 ms` | `84.39 / 80.44` | `90.1 / 86.0` | `91.3 / 87.1` | `93.8 / 89.6` |
| DFlash2 `BF16 + q4_hybrid (en) + gate=cost` | `3.40 ms` | `84.56 / 76.76` | `88.9 / 80.7` | `90.1 / 81.8` | `92.7 / 84.2` |
| DFlash2 `BF16 + draft_head_2s (en) + margin=1.0` | `4.06 ms` | `83.09 / 75.90` | `88.8 / 81.3` | `90.1 / 82.4` | `92.6 / 84.8` |

*(CF = counterfactual throughput if draft time per round were reduced to 1.5 / 1.0 / 0.0 ms while keeping measured verify times and acceptance unchanged.)*

### Other Details Worth Preserving

- **Weight format gotchas (already handled in `dead/dflash2-eval`):**
  - Older v4 packs store unfused `q_proj/k_proj/v_proj` + `gate_proj/up_proj`; newer v5 hybrid packs store `kv_proj` + `gate_up_proj`; fused packs store `qkv_proj` + `gate_up_proj`.
  - In `Qwen4-35B-A3B`, both v4 and v5 packs list 0-based layer outputs `target_layer_ids = 19,23,27,31,35`. Because `hc_mixed` (`u_`) is tapped at the *input* of `hc_attn`, it must be tapped at **`lid + 1`** (`{20,24,28,32,36}`). Tapping `{19,23,27,31,35}` drops `P2_math` from `4.00` to `2.15 tok/fwd`.
- **Multilingual (`P4_ru`):** Unoptimized DFlash2 beats `MTP-7 (filter=en)` on Cyrillic only because `lm_head_2s` has no English filter; with `filter=en+ru`, `MTP-7` already reaches `102.55 tok/s` (Qwen4) and `83.30 tok/s` (Q3.8-FN), well ahead of DFlash2 `en+ru` (`82.19` and `60.68 tok/s`).
- **Memory & complexity cost:** Adds 400–655 MB of extra draft weights, ~200 MB of `dflash_features_` scratch (`max_tokens * 5 * d * 2 B`), 5 transformer layers of draft compute, and feature-injection ring buffers per slot.

### When Could This Be Worth Revisiting?

Only if **at least one** of these changes qualitatively:
1. A next-generation parallel drafter achieves **significantly higher `tok/fwd`** (e.g., `+25–40%` over MTP-7 at `block=8`, not `+1.7–7.4%`), **or**
2. Target model verify becomes cheap enough relative to drafting (e.g., fast `M=8` WMMA verify) that draft latency dominates round time and a sub-1 ms parallel drafter wins on Amdahl's law.


---

## 2. Block-16 LDLQ / QTIP Hadamard Trellis (`HT4`) on Qwen4-35B-A3B and Qwen 3.8-Flash-Next

- **Evaluated architectures:** `Qwen4-35B-A3B` (`qwen4moe`, `d_model = 2048`, 40 layers, 4-stream Hyper-Connections, 256 experts top-8) and `Qwen 3.8-Flash-Next` (`qwen4exp`, `d_model = 2560`, 48 layers, 4-stream Hyper-Connections, 512 experts top-10)
- **Hardware:** AMD Ryzen AI Max+ 395 (`gfx1151`, 40 CUs / 20 WGPs, 128 GB LPDDR5X-8533)
- **Protocol:** Full-depth held-out KLD / PPL across `12,285` sterile tokens (`WT2-4K`: `4,096` WikiText-2 test tokens; `OOD-8K`: `4,096` Agentic Reasoning + `4,096` Code Systems tokens, zero 50-char overlap with `258,048`-token `calib_256k.pt`), plus bare-metal `gfx1151` `P1–P6` (`T = 0.0`, `18/18` `AR == MTP-7 == SFX`), `E1–E11`, and `16K / 32K` prefill (`--prompt-cache off --prefix-index off`).
- **Verdict:** **NO-GO on both Qwen models (`qwen4moe` and `qwen4exp`).** Strictly Pareto-dominated in **held-out KLD**, **bare-metal `gfx1151` throughput**, and **calibration cost** by `Panel16` `FP64 ActOrder GPTQ` (`Q4_G128` / `Q5_G64` / `Q6_G64`) + `Q8_G32 / Q8_G64`. Completely retired from `Qwen4-35B-A3B` (`P02_SweetSpot` replaced by `weights_speedy.faf` and `weights_near_native.faf`) and excluded from `Qwen 3.8-Flash-Next`.

### Why `P02_SweetSpot` (`attn_qkv=ht4, attn_o=ht4`) Initially Misled & Failed Multi-Domain Validation

1. **Short single-slice evaluation masked long-horizon Hyper-Connection amplification.**
   On `Qwen4-35B-A3B`, putting `gdn_in` into `HT4` failed immediately even on a short `1,807`-token slice (`Mean KLD = 0.0406` vs. `0.0326` `Q8` dense baseline), while `attn_qkv=ht4, attn_o=ht4` (`20` tensors across the `10` QSA layers in `P02_SweetSpot`) appeared benign on that single `1,807`-token document (`0.03525` KLD).
2. **Full `12,285`-token multi-domain evaluation exposed a `+16%..+22%` KLD penalty from just those `20` `HT4` tensors.**
   Replacing `attn_qkv=ht4, attn_o=ht4` with `attn_qkv=q8g32, attn_o=gptq_q6g64` (keeping the exact same `258k GPTQ Q5_G64` routed experts and `Q6_G64` `gdn_in/out`) immediately cut error across every domain while running at equal or higher `tok/s` on `gfx1151`:

| `Qwen4-35B-A3B` Recipe (`256` Experts `GPTQ Q5_G64` unless noted) | Size | `WT2-4K` Mean / p95 KLD | `Agentic` Mean / p95 KLD | `Code` Mean / p95 KLD | `OOD-8K` Mean / p95 KLD | `gfx1151` `AR` / `MTP-7+SFX` | `16K / 32K` Prefill |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Retired `P02_SweetSpot` (`attn_qkv/o = ht4`)** | `24.03 GiB` | `0.03562 / 0.13320` | `0.04695 / 0.21112` | `0.01109 / 0.04653` | `0.02902 / 0.12816` | `— / 117.16`* | `—` |
| `C1_lean_q6in` (`qkv=q8g32, o=g_q6, sh=q8g32/g_q5`) | `24.19 GiB` | `0.02925 / 0.11027` | `0.03933 / 0.18112` | `0.00952 / 0.04005` | `0.02443 / 0.11174` | `65.29 / 122.09` | `3,696.5 / 3,783.1` |
| `C4_gdn8_sh8` (`gdn_in/qkv/sh=q8g32, out/o=g_q6`) | `24.51 GiB` | `0.02932 / 0.11025` | `0.03755 / 0.17823` | `0.00921 / 0.03711` | `0.02338 / 0.10445` | `60.55 / 113.13` | `3,823.9 / 3,775.1` |
| **Shipped `weights_speedy.faf` (zero `HT4`)** | **`24.22 GiB`** | **`0.03028 / 0.11503`** | **`0.04084 / 0.19174`** | **`0.00935 / 0.03702`** | **`0.02509 / 0.11357`** | **`64.79 / 119.45`** | **`3,855.8 / 3,846.7`** |
| **Shipped `weights_near_native.faf` (`Q8_G32/G64`)** | **`36.05 GiB`** | **`0.01586 / 0.06155`** | **`0.02819 / 0.12582`** | **`0.00373 / 0.01673`** | **`0.01596 / 0.07230`** | **`55.79 / 102.21`** | **`3,652.7 / 3,662.0`** |

*\*`P02_SweetSpot` `117.16 tok/s` (`ALL`, `127.10` `EN`) from `2.3.0` solo `P1–P6`; all other rows measured back-to-back on the same binary with `chunk = 8192`, `T = 0.0`, `18/18` `0-ULP` parity.*

### Why `HT4` Works on `Mistral 5 Nano` (`weights_speedy_ht4.faf`), Yet Fails on Both `Qwen` Models

The divergence is governed by four concrete physical and mathematical invariants — not tuning hyper-parameters:

1. **Active DRAM Byte Share: `Latent-Shortcut MoE (768)` vs. Full-Dimension MoE (`2048 / 2560`).**
   - **`Mistral 5 Nano (95B-A7B)` (`~80%` of active per-token bytes sit in the dense body):**
     All `512` routed experts operate inside a compressed `d_latent = 768` bottleneck (`768 → 4096 → 768` on `28/40` blocks) and ship in native QAT `MXFP4`, reading only **`~0.93 GB/tok`** across all `top-10` active experts combined. Conversely, the `d_model = 3072` dense body (`32 × GDP`, `8 × DSA`, `4 ×` dense FFNs, `28 ×` full-width shared experts) streams **`~3.7 GB/tok`** in `Q8_G64` (`weights_near_native.faf`) — **4× heavier than all routed experts**. Compressing that body from `Q8` (`8.25 bpw`) to `HT4` (`4.25 bpw`) cuts total per-token DRAM traffic nearly in half (`~4.6 → ~2.8 GB/tok`), delivering **`+20.7%` solo decode** (`88.78 → 107.20 tok/s`) and **`+24.4%` `16K` prefill** (`2,115.6 → 2,632.0+ tok/s`).
   - **`Qwen 3.8-Flash-Next (125B-A6B)` (`97.0%` of weights are already `4-bit`, `Q6` dense body is `< 3%`):**
     Routed experts are full-width (`d_model = 2560` across all `48/48` layers). **`63.54 GiB` out of `65.51 GiB`** (`exp_gu`, `exp_down`, `gdn_in`) already sit in **`FP64 ActOrder GPTQ Q4_G128`** (`Mean KLD = 0.0214–0.0216`). All remaining `Q6_G64` dense projections (`gdn_out`, `attn_qkv`, `attn_o`, `sh_gu`, `sh_down`) total **`< 1.97 GiB` across all 48 layers**. Dropping `< 1.97 GiB` from `Q6` to `HT4` saves `< 0.6 GiB` out of `128 GB` UMA while degrading output projections; converting `63.54 GiB` from `Q4_G128` (`~4.25 bpw`) to `HT4` (`~4.25 bpw`) saves **zero bytes** while imposing `FWHT-128` + trellis LUT overhead on `gdn_in` and `512` routed experts.
   - **`Qwen4-35B-A3B` (`24.22 GiB` total in `128 GB` UMA):**
     Eliminating `HT4` in `weights_speedy.faf` adds only **`+0.19 GiB`** (`24.03 → 24.22 GiB`), leaves `> 100 GiB` of unified memory for PLE / KV / prompt-cache, cuts `WT2-4K` and `OOD-8K` KLD by `13.5%–17.9%`, and runs faster on decode (`119.45 tok/s`, `177.37 tok/s` on `E1–E11`) and `3,855.8 tok/s` on `16K` prefill.

2. **Activation Outliers & Residual Topology: Dynamic 4-Stream Hyper-Connections (`expf`) vs. Static 3-Stream Wide Residual.**
   - **Both Qwen architectures (`80` and `96` dynamic Hyper-Connection nodes):**
     Qwen activations `u` carry severe channel outliers (`RMS ~ 266`, Hessian diagonal $X^T X \approx 71{,}000$ vs. `~0.05` tail eigenvalues) routed through data-dependent 4-stream `hc_down → RMSNorm → hc_up` mixers with exponential stream gains (`expf`). Rotating a `71,000`-curvature outlier through `FWHT-128` smears 4-bit trellis quantization floor noise across all 127 quiet channels in that 128-element block; `80–96` cascaded `expf` mixers then amplify that injected noise exponentially down the trunk.
   - **`Mistral 5 Nano`:**
     Trained natively (QAT) with 4-bit `MXFP4` expert quantization noise in the loop at wider `d_model = 3072`, and uses a **static** 3-stream Wide Residual (`max_forget = 0.1`, no dynamic `expf` stream-gain amplification). Its smooth activation spectrum keeps full-body `HT4` at `0.00897` `WT2-4K` / `0.01617` `OOD-8K` KLD (beating `AllQ4_GPTQ` `0.02191`).

3. **`gfx1151` Kernel Execution Physics: `3-Bank Panel16 FP16 WMMA` vs. `FWHT-128 + 16×16 Trellis`.**
   - `Panel16` `Q4 / Q5 / Q6 / Q8` unpacks in a handful of bitwise VALU instructions directly into conflict-free `3-bank` `v_wmma_f32_16x16x16_f16` (prefill) and `dot2` / `small_dedup` (decode) pipelines with zero input/output butterfly synchronization.
   - `linear_ht4` pays an unconditional runtime `FWHT-128` Hadamard butterfly (`LDS` / `DPP` `permlanex16`) on input activations plus sequential 16-step trellis state decoding. That VALU/LDS overhead is amortized **only** when halving multi-gigabyte `Q8` DRAM reads on `3072+`-wide dense matrices (`Mistral 5 Nano`), and loses or ties against `Panel16 Q4/Q6/Q8` at `d_model = 2048..2560`.

4. **Calibration Cost Across Multi-Checkpoint Releases (`Base`, `ThinkingCap`, `Swift`).**
   - `Block-16 LDLQ + QTIP HT4 (beam = 128)` requires hours of heavy GPU beam search per `Qwen4` checkpoint (and days on `63.54 GiB` of `Qwen 3.8` weights), whereas closed-form `FP64 ActOrder GPTQ` (`static_groups = True`) calibrates an entire `Qwen4` or `125B Qwen 3.8` checkpoint in ~30–45 minutes on a single 24 GB GPU and `Q8_G32` RTN is instantaneous.

### When Could `HT4` Be Worth Using on a New Model?

Only when **all three** architectural conditions hold simultaneously (as on `Mistral 5 Nano`):
1. **Dense / shared projections dominate active per-token DRAM traffic** (e.g., latent-compressed or already-4-bit routed experts paired with a multi-gigabyte `d_model >= 3072` `BF16/Q8` dense body).
2. **Smooth activation spectrum without dynamic exponential Hyper-Connection cascades** (so `FWHT-128` rotation does not contaminate quiet channels ahead of `expf` mixers, verified on `>= 12K` multi-domain `WT2 + OOD` KLD).
3. **`4-bit` closed-form `FP64 ActOrder GPTQ` (`Q4_G64 / Q4_G128`) fails the KLD target on those dense layers** while `HT4` holds KLD and delivers a measured bare-metal `gfx1151` speedup over `Panel16 Q6 / Q8_G32`.
