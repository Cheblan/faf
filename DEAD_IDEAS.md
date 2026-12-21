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
