# FLUX.2 text-encoder runtime semantics — parity findings (flux2_txt)

Date: 2026-12-24 · Host: bert (build+GPU smoke via `podman` ci-runner builder; golden on CPU) ·
Scope: `runtime/flux2_txt.{hpp,cpp}`, `tools/smoke_flux2_txt.cpp`, `tools/ref_flux2_txt.py`.

## The one real bug: tap writes overlapped (fixed)

`Flux2Txt::forward` wrote each tapped layer's post-residual stream as one contiguous `n*H` block
at `emb_out + slot*H*es`. The three writes therefore **overlapped and overwrote each other**
(tap0 → elements `[0, n*H)`, tap1 → `[H, H+n*H)`, tap2 → `[2H, 2H+n*H)`); everything past
`2H + n*H` stayed zero (for the 21-token P1: exactly 40 fully-zero 4096-blocks + 45 scattered
zeros = 163,885 zeros in the dump), and only row 0 of the output was ever correct. The output
contract — and diffusers 0.43.0 `Flux2KleinPipeline._get_qwen3_prompt_embeds`
(`stack(dim=1) → permute(0,2,1,3) → reshape`) — is **row-major `[n, 3*4096]`: row t =
`[tap9_t | tap18_t | tap27_t]`**, i.e. tap `i` of row t lives at element `(t*3 + i)*4096`.
Fix: write the tap **per row** (one out-of-place `residual_add` of `H` elements each, dst stride
`3*H`), same values, second destination, before the in-place stream add. No kernel, template,
tokenizer, truncation, tap-index, or norm change was needed.

## Semantics claims — all verified

- **Chat template**: the hardcoded `flux2_txt_chat_template()` string matches the jinja render of
  `apply_chat_template([{user}], add_generation_prompt=True, enable_thinking=False)`
  character-for-character on all 3 prompts, and the engine's dumped ids match
  `AutoTokenizer.encode` of the templated string **token-for-token** (incl. the unicode prompt).
- **512-token truncation**: P3 (547 tokens) truncates to the first 512; ids equal HF's first 512.
- **Tap indices**: engine feature blocks 0/1/2 match golden `hidden_states[9]/[18]/[27]` with a
  3.5–19× l2 margin over the neighbouring indices (P3: 0.0015 vs 0.0231/0.0250 for block 0;
  0.0046 vs 0.0868/0.0945 for block 2) — empirically the taps are the post-residual streams of
  0-based decoder layers **8/17/26**. Consistent with transformers 5.27.1's `output_capturing`
  hook (`capture_initial_hidden_state` prepends layer-0's input, then each layer's post-MLP
  residual ⇒ `hidden_states[k≥1]` = output of layer k-1).
- **Final norm NOT applied**: taps match the raw pre-norm hidden states at the bf16 floor; the
  engine never applies `model.norm` (logits path only).
- **Output shape/dtype**: `[n, 3*4096]` bf16, bit-identical across fresh-scratch reruns (all 3
  prompts: `determinism: BIT-IDENTICAL`, 0 nonfinite).

## 3-prompt diff table (engine GPU bf16 vs HF golden, bf16 CPU, transformers 5.27.1)

Prompts: P1 short (21 tok) · P2 ~400 chars (104 tok) · P3 unicode edge (CJK/emoji/RTL/math/ZWJ,
547 tok → truncated 512). Golden = `concat(hidden_states[9,18,27], -1)`, unpadded forward.
House convention: `den = max(|golden|, 1e-2)`. (Verbatim rows from `f2v2_gold_final.log`.)

```
########## GOLD p1 ##########   (short: "A cat holding a sign that says hello world", 21 tokens)
--- row-major [n, 3*4096] (documented contract: row t = [tap9|tap18|tap27]) ---
tap hs[9]              n=   86016 max_abs=32.000000 max_rel=3.320312 rel50/99=0.013072/0.585938 l2_rel=0.001439 cos=0.999999006
tap hs[18]             n=   86016 max_abs=32.000000 max_rel=14.257812 rel50/99=0.018293/1.051466 l2_rel=0.001461 cos=0.999998972
tap hs[27]             n=   86016 max_abs=32.000000 max_rel=31.250000 rel50/99=0.017699/1.102885 l2_rel=0.001681 cos=0.999998627
ALL                    n=  258048 max_abs=32.000000 max_rel=31.250000 rel50/99=0.015789/0.878658 l2_rel=0.001532 cos=0.999998866
padded-vs-unp          n=  258048 max_abs=1.000000 max_rel=20.117188 rel50/99=0.000000/0.230769 l2_rel=0.000271 cos=0.999999963
engine block 0 (tap hs[9]): best = hs[9] (l2_rel=0.001439); next: hs[8]=0.0051, hs[10]=0.0052, hs[7]=0.0064
engine block 1 (tap hs[18]): best = hs[18] (l2_rel=0.001461); next: hs[17]=0.0054, hs[19]=0.0085, hs[20]=0.0119
engine block 2 (tap hs[27]): best = hs[27] (l2_rel=0.001681); next: hs[26]=0.0168, hs[28]=0.0194, hs[25]=0.0251
elementwise: max_abs=32.000000 max_rel=31.250000 (strict < 1e-2): FAIL
aggregate bf16-parity: l2_rel=0.001532 (< 1e-2) cos=0.999998866 (> 0.999) max_abs/max|golden|=0.001420 (< 1e-2): PASS

########## GOLD p2 ##########   (~400 chars: sea-captain portrait, 104 tokens)
--- row-major [n, 3*4096] (documented contract: row t = [tap9|tap18|tap27]) ---
tap hs[9]              n=  425984 max_abs=32.000000 max_rel=3.613281 rel50/99=0.013158/0.585938 l2_rel=0.001459 cos=0.999998977
tap hs[18]             n=  425984 max_abs=32.000000 max_rel=19.533333 rel50/99=0.019531/1.025391 l2_rel=0.001545 cos=0.999998844
tap hs[27]             n=  425984 max_abs=32.000000 max_rel=31.250000 rel50/99=0.015957/1.000000 l2_rel=0.002170 cos=0.999997687
ALL                    n= 1277952 max_abs=32.000000 max_rel=31.250000 rel50/99=0.015625/0.846154 l2_rel=0.001759 cos=0.999998492
padded-vs-unp          n= 1277952 max_abs=2.500000 max_rel=39.843750 rel50/99=0.000000/0.080717 l2_rel=0.000393 cos=0.999999923
engine block 0 (tap hs[9]): best = hs[9] (l2_rel=0.001459); next: hs[8]=0.0121, hs[10]=0.0129, hs[7]=0.0150
engine block 1 (tap hs[18]): best = hs[18] (l2_rel=0.001545); next: hs[17]=0.0119, hs[19]=0.0144, hs[20]=0.0231
engine block 2 (tap hs[27]): best = hs[27] (l2_rel=0.002170); next: hs[26]=0.0406, hs[28]=0.0466, hs[25]=0.0569
elementwise: max_abs=32.000000 max_rel=31.250000 (strict < 1e-2): FAIL
aggregate bf16-parity: l2_rel=0.001759 (< 1e-2) cos=0.999998492 (> 0.999) max_abs/max|golden|=0.001420 (< 1e-2): PASS

########## GOLD p3 ##########   (unicode edge: CJK/emoji/RTL/math/ZWJ; 547 tokens -> truncated 512)
--- row-major [n, 3*4096] (documented contract: row t = [tap9|tap18|tap27]) ---
tap hs[9]              n= 2097152 max_abs=32.000000 max_rel=4.333333 rel50/99=0.013393/0.585938 l2_rel=0.001541 cos=0.999998853
tap hs[18]             n= 2097152 max_abs=64.000000 max_rel=15.234375 rel50/99=0.019737/1.000000 l2_rel=0.003074 cos=0.999996106
tap hs[27]             n= 2097152 max_abs=64.000000 max_rel=69.531250 rel50/99=0.017143/1.050000 l2_rel=0.004588 cos=0.999990218
ALL                    n= 6291456 max_abs=64.000000 max_rel=69.531250 rel50/99=0.016216/0.833333 l2_rel=0.003445 cos=0.999994551
engine block 0 (tap hs[9]): best = hs[9] (l2_rel=0.001541); next: hs[8]=0.0231, hs[10]=0.0250, hs[7]=0.0294
engine block 1 (tap hs[18]): best = hs[18] (l2_rel=0.003074); next: hs[17]=0.0242, hs[19]=0.0276, hs[20]=0.0454
engine block 2 (tap hs[27]): best = hs[27] (l2_rel=0.004588); next: hs[26]=0.0868, hs[28]=0.0945, hs[25]=0.1220
elementwise: max_abs=64.000000 max_rel=69.531250 (strict < 1e-2): FAIL
aggregate bf16-parity: l2_rel=0.003445 (< 1e-2) cos=0.999994551 (> 0.999) max_abs/max|golden|=0.002841 (< 1e-2): PASS
```

(Tokenization lines, common to all 3: `jinja render == hardcoded string: YES`,
`ids match HF AutoTokenizer encode of the templated prompt: YES (token-for-token)`, P3
`HF ids: 547 tokens (truncated to 512); engine ids: 512`. Consecutive-index deltas for the
separability argument are in `f2v2_gold_final.log`.)

## Verdict: PASS — bf16 parity; element-wise max_rel is the cancellation floor, not a bug

Aggregate parity passes with margin on all 3 prompts: **l2_rel = 0.0015 / 0.0018 / 0.0034**
(≪ 1e-2), **cos ≥ 0.999990** (per-tap min 0.9999902, P3 tap hs[27]), max_abs 32–64 vs golden
magnitudes up to ~22,528 (normalized max_abs/max|golden| = 0.0014 / 0.0014 / 0.0028, all < 1e-2),
rel50 ≈ 0.016. The **element-wise guarded max_rel (31–70) cannot be brought
below 1e-2 by any bf16 implementation** — evidence: (1) two *legitimate* HF goldens (padded vs
unpadded, both the pipeline's own semantics) differ at max_rel 20–40, rel99 0.08–0.23;
(2) CPU-bf16 vs CPU-fp32 golden differs at max_rel 15.8, l2_rel 0.0038 — the same magnitude as
the engine's own l2 vs the bf16 golden (0.0015–0.0034), i.e. the engine sits **at the bf16
quantization floor** relative to an fp32 reference; (3) the residual stream is heavy-tailed
(values ~1e-3 to ~2.2e4), so cancellation points (huge operands, tiny result) make tiny-magnitude
elements swing by O(ulp) — the guarded tail (den floor 1e-2) registers these as rel ≫ 1 while
their absolute mass is negligible. Pre-fix (overlapping writes): l2_rel 0.045/0.130/0.199,
cos 0.999/0.992/0.980 — the fix improved l2 by 30–60× and is the difference between "row 0
only" and full parity.

## Artifacts (bert)

- Dumps: `/home/bert/faf-work/f2v2_p{1,2,3}_{ids,out}.bin` (post-fix); pre-fix `f2_p*` retained.
- Golden logs: `/home/bert/faf-work/f2v2_gold_all.log` (first post-fix run),
  `f2v2_gold_final.log` (final verdicts). Prompts: `/home/bert/faf-work/prompts.json`.
- Runner: `/home/bert/faf-work/run_smoke_f2v2.sh` (GPU smoke), `run_gold_f2v2.sh` (CPU golden).
- Ref script: `tools/ref_flux2_txt.py` (repo; rsynced to bert checkout). `--diag-taps` runs the
  tap-index scan (all 37 golden indices + consecutive-index separability).
- Probe scripts (kept on bert): `analyze_f2p1.py`, `analyze2.py`, `analyze3.py`, `probe_floor.py`
  — the overlap forensics and the bf16-floor evidence above.
