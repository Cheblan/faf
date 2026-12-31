# Backward trace: blk37-44 video divergence — findings log

Goal: walk backward from blk36 to find the FIRST block where engine video diverges from golden.
Method: per-block video l2_rel trajectory from parity log, then stage dumps at the culprit block.
Gate: l2_rel < 1e-2 (0.01), cos > 0.999.

## Step 1 — full per-block video l2_rel trajectory
Source: /home/bert/faf-work/ltx2_parity_gen_full.log (grep blk*_video_hidden)

```
blk00 0.008977 PASS   <- only PASS
blk01 0.014694 FAIL   <- first FAIL (just over 0.01 gate)
blk02 0.014004 ... blk24 0.075478   (slow climb, ~5x over 24 blocks)
blk25 0.244915  <- SHARP JUMP (3.2x)
blk26 0.478819  <- SHARP JUMP (2.0x)
blk27 0.501344  <- PEAK of episode A
blk28 0.481259 ... blk36 0.111543   (slow decay)
blk37 1.775845  <- BLOW-UP (16x)
blk38 2.295097 ... blk42 2.648378 (peak) ... blk44 1.777063
blk45 0.965706 ... blk47 0.150144   (decay)
```

**Two distinct episodes + a baseline:**
- Baseline blk01–24: 0.0147 → 0.0755. Growth ~ sqrt(N) random-walk (sqrt(24)=4.9; 0.0147*4.9=0.072 ≈ blk24). Consistent with bf16 noise floor, NOT a discrete bug.
- **Episode A, blk25–27**: 0.075 → 0.245 → 0.479 → 0.501. A 6.7x jump in 2 blocks — too fast for noise. This is a discrete event.
- **Episode B, blk37–44**: 0.111 → 1.776 → ... → 2.648. The blow-up we're chasing.

Key: Episode B's *input* (blk36 out = 0.1115) is the RESIDUAL of episode A after it decayed. So B rides on A's leftover. Need to determine if B is independent or purely A's residue amplified by blk37's FF.

## Step 2 — blk25 stage trace (first discrete jump, episode A onset)
Ran engine with STRIX_LTX2_DBG_BLK=25; tools/trace25.py.

```
blk25 input  (norm1 l2_rel vs golden rmsnorm): 0.0695   <- matches blk24 out (0.075)
blk25 output l2_rel:                            0.2449   <- 3.5x amplification inside blk25
tok44 norm1 cosine (golden vs engine):          0.9898   <- ALIGNED
tok44 out  cosine (golden vs engine):           0.9686   <- ALIGNED
```

Per-stage tok44 norm growth through blk25:
```
norm1 64.0 -> norm1_mod 18.5 -> attn 57.9 -> proj 259.6 -> after_self 480.5
-> norm2 64.1 -> after_cross 481.4 -> after_a2v 481.4
-> ff_norm 64.0 -> ff_mod 13.4(MAX tok) -> ff_w1 182.8 -> ff_gelu 38.3
-> ff_w2 243.2(MAX tok) -> after_ff 1562.8(MAX tok)
```

**Finding:** At blk25 tok44 IS the max-norm token in the FF branch (ff_mod, ff_w2, after_ff all peak at tok44) — same signature as blk37. BUT tok44's *direction* is still aligned (cosine 0.97 at input AND output). So blk25's FF amplifies tok44's magnitude while keeping it pointed the right way.

**Contrast with blk37:** there tok44 ff_mod cosine = 0.557 (MISALIGNED). So the tok44 *direction* error is injected somewhere in blk26–36, not at blk25. blk25 = magnitude amplification (correct direction); blk37 = magnitude + direction error.

Next: find where tok44's ff_mod direction starts to rotate away from golden, walking blk26→36.

## Step 3 — tok44 ff_mod direction trace, blk00→37 (tools/trace_ffdir.py)
Compared engine `blkNN_s_ff_mod.bin` vs golden `blkNN_ff_in.bin` (FF hook dump) at blk00/25/36/37:

```
blk | tok44 ff_mod cos(gold,eng) | ff_mod l2_rel | tok44 norm gold/eng | tok44 rank gold/eng
  0 |                     0.9986 |       0.0542 |     13.6/    13.6 | 41/42
 25 |                     0.8450 |       0.2544 |     12.5/    13.4 |  2/ 1
 36 |                     0.7414 |       0.3576 |     10.8/    15.0 | 14/ 1
 37 |                     0.5572 |       0.3493 |     11.9/    18.9 |  5/ 1
```

**Findings:**
1. blk00 tok44 is aligned (cos 0.9986, norms identical 13.6/13.6, rank 41/42). So blk00 is NOT the source.
2. From blk00→37 the engine's tok44 ff_mod **rotates away** (cos 0.9986→0.5572) AND **grows** (13.6→18.9) while golden's tok44 stays flat (13.6→11.9). Engine tok44 climbs to rank 1 (the max); golden's tok44 stays mid-pack (rank 2–14).
3. The rotation is **gradual and monotonic**, not a single jump. No discrete "first bad block" — it is a systematic error that compounds every block.
4. ff_mod l2_rel also climbs 0.054→0.35, so tok44 is the loudest but not the only diverging token.

**Conclusion (close):** The blk37–44 blow-up is the blk37 FF amplifying a tok44 *direction* error that has been accumulating since blk01. The FF kernel is correct (golden tok44 FF is normal); it is a magnifier. The root cause is a systematic per-block error that rotates tok44's hidden direction. Because it compounds from blk01 with no single onset, the next move is to find the *per-op* error that rotates tok44 — i.e. compare engine vs golden at the sub-op level (norm1→attn→cross→a2v→ff) for an early block (blk01–05) where cos is still high, to catch the rotation while it is small and attributable.

## Step 4 — blk01 stage trace (tools/trace01.py)
Ran engine STRIX_LTX2_DBG_BLK=1. Engine blk01 sub-ops vs golden blk01_in_v / blk01_ff_in / blk01_ff_out / blk01_video_hidden:

```
stage            tok44 cos   l2_rel   gold_norm  eng_norm
input(norm1)       1.0000    0.0081      64.00     63.98
FF_in(ff_mod)      0.9989    0.0457      10.02     10.00
FF_out(ff_w2)      0.9999    0.0177     265.18    262.50
output(after_ff)   0.9999    0.0147     516.54    510.93
```

**Findings:**
1. **blk01 does NOT seed the tok44 rotation.** tok44 cos is 0.9989–1.0000 at every blk01 stage. (Refines Step 3: the rotation is not injected at blk01; it builds later.)
2. **But blk01 DOES inject broad divergence:** overall l2_rel grows 0.0081 (input) → 0.0457 (FF input), a 5.6x growth across norm1→self-attn→cross→a2v→norm3. temb is identical (same timesteps) and RMSNorm is benign, so the growth is attributable to the **attention** (self-attn / cross-attn / a2v).
3. blk01's FF *reduces* divergence (ff_mod 0.0457 → ff_w2 0.0177 → out 0.0147) because blk01's FF gate is small. Contrast blk37, where the FF gate is large and amplifies. So FF gain grows by block; attention seeds the error.

**Narrowed to:** the **attention** (self-attn / cross-attn / a2v). It seeds divergence broadly across tokens from an early block; tok44 is the fastest-growing mode that later dominates and gets amplified by the high-gain FF near blk37.

**Limitation:** golden dumps only in_v / ff_in / ff_out / video_hidden — not the attention sub-ops — so engine dumps alone cannot separate self-attn vs cross-attn vs a2v.

**Next step:** extend tools/gold_ltx2.py to dump the attention sub-op outputs (norm1_mod, attn, after_self, norm2_mod, cross_proj, after_cross, a2v_proj, after_a2v) for one early block, re-run golden (~62s), then compare engine blk01 sub-ops vs golden to pin the exact attention op.

## Step 5 — blk01 attention sub-op trace (tools/trace01attn.py, golden --attn-blk 1)
Added `--attn-blk N` hook to tools/gold_ltx2.py: wraps `blk.attn1/attn2/audio_to_video_attn/norm1/norm2/audio_to_video_norm/norm3` forward, dumps `blkNN_attnop_<name>.bin` fp32. Re-ran golden with `--attn-blk 1` (determinism verified: blk01_in_v max_abs_diff 0.0 vs backup). Engine self-attn pipeline confirmed from runtime/ltx2_gen.cpp:530-563: `norm1 -> norm1_mod -> qn/kn -> qr/kr -> attn(raw) -> attn_gated(head-gate) -> proj(out-proj)`. Golden `attn1` module output == post-projection == engine `proj` (NOT engine `attn`).

```
engine stage        golden op               l2_rel   tok44 cos   gold/eng norm44
norm1               norm1                   0.0081   1.0000      63.98 / 63.98
proj (self-attn)    attn1                   0.0549   0.9986     242.20 / 240.70
norm2               norm2                   0.0158   0.9999      64.00 / 63.97
cross_proj          attn2                   0.0001   1.0000       7.16 /  7.16
a2v_proj            audio_to_video_attn     0.1444   0.9902      13.09 / 13.55
ff_norm             norm3                   0.0153   0.9999      63.99 / 63.98
```

**Findings:**
1. **blk01 still does NOT seed the tok44 rotation** — every sub-op tok44 cosine ≥ 0.9902. Confirms Step 4.
2. **Cross-attn is essentially exact** (l2_rel 0.0001, cos 1.0000). Ruled out.
3. **Self-attn is clean** (l2_rel 0.0549, cos 0.9986). Not the seed.
4. **a2v is the loudest sub-op** (l2_rel 0.1444, cos 0.9902) but its tok44 magnitude is close (13.55 vs 13.09) and direction is still ~aligned. It is the largest *per-op* error at blk01 but not a direction-rotation seed.
5. The l2_rel ordering (cross 0.0001 < norm1 0.0081 < norm2/ff_norm 0.015 < self-attn 0.055 < a2v 0.144) shows error accumulates through the block but no single op is catastrophic at blk01.

**Conclusion:** blk01 (and by extension the early blocks) has no single culprit op — the per-block error is small and spread across attention. The tok44 *direction* rotation (Step 3: cos 0.9986→0.5572) is NOT injected at blk01. It must build up over many blocks. Next: run the same `--attn-blk` trace at **blk25** (episode A onset, where l2_rel jumps 0.075→0.245) to see whether a specific op turns bad there, since blk25 is the first *discrete* event rather than noise-floor accumulation.

## Step 6 — blk25 attention sub-op trace (tools/trace01attn.py 25, golden --attn-blk 25)
Re-ran golden with `--attn-blk 25` (determinism verified: blk25_in_v max_abs_diff 0.0). Engine blk25 dumps already present from earlier STRIX_LTX2_DBG_BLK=25 run (engine code unchanged since).

```
engine stage        golden op               l2_rel   tok44 cos   gold/eng norm44
norm1 (input)       norm1                   0.0695   0.9897      63.95 /  63.97
proj (self-attn)    attn1                   0.2520   0.7810     207.07 / 259.62
norm2               norm2                   0.0680   0.9903      63.99 /  64.05
cross_proj          attn2                   1.0380   0.7821       9.13 /  22.29
a2v_proj            audio_to_video_attn     1.0458   0.6598       1.10 /   2.16
ff_norm             norm3                   0.0738   0.9894      63.97 /  64.00
```

**Findings:**
1. **blk25 input already diverged** (l2_rel 0.0695, tok44 cos 0.9897) — matches blk24 out (0.075). Accumulated, NOT injected here.
2. **Self-attn diverges** (l2_rel 0.2520, tok44 cos 0.7810) — but norm2 (rmsnorm of after_self) stays aligned (cos 0.9903), so the self-attn contribution to the residual is gated down (gate_msa small).
3. **Cross-attn & a2v have HUGE relative divergence** (l2_rel > 1.0, tok44 cos 0.78 / 0.66) — the engine's cross/a2v outputs are ~2.4x/2x the golden's norm. BUT their absolute magnitudes are tiny (gold norm44 9.13 / 1.10) and gated down (after_cross ≈ after_self, after_a2v ≈ after_cross), so they do NOT drive the residual.
4. **FF amplifies**: ff_norm (0.0738) → blk25 output (0.2449), ~3.3x. The FF is the amplifier at blk25 (large FF gate, per Step 2).

**Conclusion:** blk25 is an **amplifier, not the source**. The divergence is injected earlier (accumulates blk01–24 to 0.075); blk25's FF amplifies it 3.3x to 0.245. The cross-attn/a2v kernels show strong relative sensitivity (l2_rel > 1) to their already-diverged inputs, but at blk25 these paths are gated down and don't feed the residual. So the blk25 jump is the FF gain turning on, not a new bad op.

**Implication:** the source is the *accumulating* error, and the FF gain (which grows by block) is what turns accumulation into the blk25–27 and blk37–44 episodes. To find the source we must find which op first rotates tok44's direction — blk01 and blk25 both show the rotation is already present in the input and merely propagated. Next: the cross-attn/a2v l2_rel>1 is the strongest per-op signal; check whether it is a genuine kernel sensitivity or purely input-driven by feeding the GOLDEN blk25 input through the engine's cross/a2v (or compare a block where cross/a2v input is clean).

## Step 7 — blk00 attention sub-op trace (tools/trace01attn.py 0, golden --attn-blk 0) — DECISIVE
Ran golden with `--attn-blk 0` (determinism verified: blk00_in_v max_abs_diff 0.0). blk00 input is the clean video_tokens.

```
engine stage        golden op               l2_rel   tok44 cos   gold/eng norm44
norm1 (input)       norm1                   0.0000   1.0000      64.00 /  64.00
proj (self-attn)    attn1                   0.0039   1.0000     340.86 / 340.61
norm2               norm2                   0.0030   1.0000      64.04 /  64.04
cross_proj          attn2                   0.6187   0.7945       4.57 /   4.16
a2v_proj            audio_to_video_attn     0.2873   0.9670       0.88 /   1.07
ff_norm             norm3                   0.0160   0.9999      64.08 /  63.92
```

**Findings — H1 refuted, H2 confirmed:**
1. blk00 input is PERFECTLY clean (norm1 l2_rel 0.0000, cos 1.0000). Self-attn clean (0.0039). norm2 clean (0.0030).
2. **Cross-attn diverges to l2_rel 0.6187 (tok44 cos 0.7945) DESPITE the clean input.** The cross-attn query (norm2_mod, from clean norm2 + identical temb/scale_shift_table) and key/value (text encoder_hidden_states, identical) are both clean — so the divergence is NOT input-driven.
3. **a2v diverges to 0.2873 (tok44 cos 0.9670)** despite clean input too (smaller than cross-attn).
4. ff_norm stays clean (0.0160) because cross/a2v outputs are tiny (norm44 4.57/0.88) and gated down — so at blk00 they don't yet feed the residual.

**Verdict:** the **cross-attn kernel is wrong** (and a2v to a lesser degree). The error is present at the very first block with a clean input ⇒ it is a kernel bug, NOT softmax amplification of a diverged query (H1). This is the first *injected* divergence found in the whole trace.

**Caveat:** cross/a2v are gated down at blk00, so this bug alone doesn't explain the blk37–44 blow-up — but it is a real, concrete, block-0 defect and the strongest per-op signal. It likely contributes to the accumulating error that the FF later amplifies.

**Next step (smallest unit):** localize the cross-attn kernel bug. Candidates, in order of likelihood: (a) **cross rope** — ca_video_rotary_emb is 1-axis (steps=A/2, pad 0), different from self-attn's 3-axis rope which is verified correct; (b) QK rms_norm_across_heads on the cross path; (c) cross attention/output-proj. The engine does NOT currently dump cross-attn q/k post-rope, so add `blkNN_s_cross_qn/cross_kn/cross_qr/cross_kr` dumps (or reuse qn/qr if shared) to isolate rope vs attention.

## Step 8 — q/k/v trace (trace_qkv.py + trace_crossattn.py): ROOT CAUSE FOUND — Step 7 verdict OVERTURNED

Two minimal tests on the EXISTING blk00 dumps (no re-runs), run on bert 2026-12-26.

### Test 1 — tools/trace_qkv.py 0 (engine q/k/v projections vs golden attnop dumps)
```
cross_qn: golden 196608 fp32 (48x4096),  engine 196608 bf16  -> l2_rel=0.002883  tok44 cos=0.999996  PASS
cross_kn: golden 4194304 fp32 (1024x4096), engine 1048576 bf16 (256x4096) -> l2_rel=0.554911  SHAPE MISMATCH
cross_v:  golden 4194304 fp32 (1024x4096), engine 1048576 bf16 (256x4096) -> l2_rel=0.769108  SHAPE MISMATCH
```
File sizes: blk00_attnop_cross_{k,kn,v}.bin = 16777216 B = **1024 rows** x 4096; engine cross_{kn,v} = 1048576 elems = **256 rows**. The q side matches (q is Tv=48 rows on both sides).

### Test 2 — tools/trace_crossattn.py 0 (recompute attention from engine's OWN qn/kn/v, fp64, vs engine cross_attn)
```
l2_rel(recomp, eng) = 0.001699   tok44 cos = 0.999998
```
The WMMA attention kernel is CORRECT given its inputs (0.0017 = bf16 floor). **Step 7's "cross-attn kernel is wrong" verdict is REFUTED** — the kernel was fed the wrong k/v.

### Source proof of the mismatch (bert diffusers + gold_ltx2.py)
- pipeline_ltx2.py `__call__(max_sequence_length: int = 1024)` (line 978) -> internal `encode_prompt(max_sequence_length=1024)` (lines 1234-1243) -> connectors emit **1024** video/audio tokens -> DiT cross-attn consumes 1024-row k/v. Matches the 16 MB golden dumps.
- gold_ltx2.py separately computes video_tokens.bin/audio_tokens.bin with `max_sequence_length=256` and the engine replays THOSE (parity_ltx2_gen.cpp: Nt = vt.size()/4096 = 256).
- The two tensors differ in shape AND content: left-padded, so real tokens sit at different positions (RoPE positions differ inside the connector; connector attention may mix padding). The engine's k/v is NOT a subset of the golden's.

### Same-path contract gaps checked while localizing
- **Rope: RULED OUT.** transformer_ltx2.py block forward calls attn2 with `query_rotary_emb=None` (line ~705) — text cross-attn has NO rope; the engine's rope-free cross path is correct.
- **Mask: GAP.** Golden applies `encoder_attention_mask` (excludes padded text tokens) in attn2; the engine parity runs UNMASKED because gold_ltx2.py never dumps text_mask.bin (parity tool supports it: gold_dir/text_mask.bin, fp32 [Nt], masked kernel when not all-valid).
- **Text-token modulation: structure matches.** Golden: `encoder_hidden_states*(1+scale_text_kv)+shift_text_kv` from prompt_scale_shift_table + temb_prompt; engine sev/shv = b.ptable + temb_prompt row (ltx2_gen.cpp:511-516). Same params (values not yet re-verified, structure correct).

### Verdict
The blk00 "cross-attn divergence" (l2 0.62) and the accumulating error the FF amplifies at blk25-27 / blk37-44 are explained by a **golden-harness contract bug, not an engine q/k/v bug**: the engine was fed 256-row tokens encoded at max_seq=256 instead of the 1024-row tokens the golden DiT actually consumed, and never got the padding mask. q projection + QK norm (0.0029) and the attention kernel (0.0017) are proven correct.

### Next minimal experiment (one repeatable cycle)
Make the engine replay EXACTLY what the DiT consumed, then re-run parity once:
- **Option A (1 line + mask):** pass `max_sequence_length=256` to the pipe() call in gold_ltx2.py so the internal encode matches the dumped video_tokens.bin; ALSO dump the connector/prompt mask to text_mask.bin. Keeps the Nt=256 contract. Relies on external encode == internal encode (deterministic, near-certain but unproven).
- **Option B (robust, ~6 lines):** extend the existing tf_fwd monkey-patch to dump the FIRST transformer call's encoder_hidden_states / audio_encoder_hidden_states / encoder_attention_mask / audio_encoder_attention_mask to video_tokens.bin / audio_tokens.bin / text_mask.bin. Zero assumptions; Nt becomes 1024 (engine is shape-flexible: Nt derived from tensor size; masked kernel handles it).
Then: re-run golden (~62 s, determinism-check blk00_in_v) -> re-run parity (forward 0.68 s) -> re-run trace_qkv.py 0 (k/v should now match) -> check blk37-44 trajectory.

### Open second signal (do NOT chase yet)
a2v diverged at blk00 too (l2 0.2873, cos 0.9670) despite replayed-identical inputs — a2v does NOT consume text tokens, so it is NOT explained by this bug. Candidate: the ca rope (cos_cv/sin_cv, 1-axis). Its output is tiny (norm44 0.88 vs residual ~500) and gated. Re-isolate it ONLY after the k/v fix, when its input is clean — that makes it a cleanly attributable signal.

## Step 9 — FIX APPLIED + CONFIRMED (option B: dump what the DiT consumed)

Fix: gold_ltx2.py tf_fwd now dumps the FIRST transformer call's encoder_hidden_states /
audio_encoder_hidden_states / encoder_attention_mask to gold_dir video_tokens.bin / audio_tokens.bin /
text_mask.bin (overwriting the encode_prompt-time 256-row dumps). meta.json shapes refreshed.
Engine unchanged (Nt derived from tensor size; masked kernel used only when mask has zeros).

Re-run (bert, seed 1234, H128 W128 F17 steps8, --attn-blk 0):
- GOLD LTX2 OK, video_tokens [1024,4096], audio_tokens [1024,2048]. video_tokens.bin 16777216 B (1024 rows).
- DETERMINISM: blk00_in_v.bin AND blk37_video_hidden.bin BYTE-IDENTICAL to pre-fix backup
  (ltx2_gold1_predetbak/) -> golden computation unchanged; only the dumped conditioning tensors changed.
- MASK: real encoder_attention_mask is ALL ONES (1024 valid, 0 pad) -> masking was NEVER a gap;
  the engine's unmasked cross-attn already matched on that axis. Sole defect was the k/v tensor length.

### Post-fix parity (parity_ltx2_gen, Nt=1024, forward 0.87s) — video l2_rel trajectory
```
blk00 0.003397 PASS  (was 0.008977)
blk01 0.004475 PASS  (was 0.014694 FAIL)
blk12 0.009650 PASS  <- last PASS
blk13 0.012449 FAIL  <- first FAIL (noise floor, just over 0.01)
blk24 0.025224       (was 0.075478)
blk25 0.082604 / blk26 0.246212 / blk27 0.271202  <- episode A, was 0.245/0.479/0.501 (2x better)
blk36 0.042663
blk37 0.048609       <- was 1.775845 (36x better) BLOW-UP GONE
blk42 0.060218       <- was 2.648378 (44x better)
blk44 0.058195       <- was 1.777063
blk47 0.031759
```
Audio: blk00 0.0061 / blk01 0.0082 PASS, rises to a SMOOTH ~0.04-0.05 plateau (blk10-40), decays to
0.014 at blk47. NO episodes, NO blow-up. Was "audio plateaus ~0.2" pre-fix (4-5x better).

### Verdict
**The blk37-44 video blow-up (the blocker, l2 1.7-2.6) is RESOLVED** (now 0.048-0.060). Root cause was
the golden-harness k/v contract bug (engine replayed 256-row tokens; golden DiT consumed 1024-row).
Diagnosis CONFIRMED by the fix. Audio improved 4-5x and is now a smooth noise-floor curve.

### Remaining signal: episode A (video blk25-27, peak 0.271) — NOT chased
Reduced 2x (was 0.501) but still a discrete video-specific jump above the noise floor. KEY: audio is
SMOOTH through blk25-27 (no jump) -> episode A is video-specific, NOT general FF amplification (audio
has FF too and stays flat). The video-specific op that diverged at blk00 is a2v (audio-to-video, l2
0.2873, does NOT consume text tokens). a2v is gated down at blk00 (norm44 0.88) so its error accumulates
and the high-gain FF at blk25-27 amplifies it -> episode A. SUSPECT: a2v ca-rope (cos_cv/sin_cv, 1-axis).
This is the next cleanly-isolated signal (its input is now clean). Do NOT chase without a decision —
the stated blocker (blk37-44) is fixed.