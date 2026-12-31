# blk45/46 "issue" — diagnosis + a2v ca-rope root cause found

Date: 2026-12-27. Continues `ltx2_port_bug_findings.md` + `per_step_drift.md` + `blk37_backward_trace.md`.
Goal: fix the blk45→46 step-0 divergence jump (JUMP #2).

## TL;DR
1. The blk45→46 **l2_rel jump is mostly a metric artifact**, not a discrete blk46 fault.
2. Per-block math (adaLN/temb, k/v, attention, FF, norms) is **verified correct** at step 0.
3. ~~Root-cause bug: a2v key rope~~ **RETRACTED** — the audio self rope and `cross_attn_audio_rope`
   are IDENTICAL (same coords, base_num_frames, dim), so the engine's reuse is correct. The a2v/v2a
   ropes are NOT the bug. See §3 correction.

## 1. The blk45/46 jump is a denominator artifact
Re-ran step-0 map with the audio-fixed teacher engine (`ltx2_e24` vs `ltx2_i24`):
blk00 is **clean (0.0043)** — the findings note's "blk00_step0 = 1.70" was a stale/buggy measurement
(teacher AND non-teacher step-0 maps are byte-identical; they only diverge at step ≥1).
The blk45→46 jump persists: blk44 0.096 → blk45 0.175 → blk46 0.293 → blk47 0.102.

Separating numerator ‖d‖ (abs error) from denominator ‖g‖ (golden norm), blk40→47:
```
blk   ||d||     ||g||     l2_rel   row36(outlier) l2rel
43     687     11759     0.058        0.007
44     963     10025     0.096        0.010
45    1473      8409     0.175        0.026
46    2117      7214↓    0.293        0.243   <- ||g|| collapses (outlier crushed)
47    2501     24488↑    0.102        0.081   <- ||g|| jumps back, l2_rel falls
```
- ‖d‖ rises **smoothly/monotonically** (accelerates mildly at blk44: 1.21→1.40→1.53/block). No spike at 46.
- The l2_rel **spike at 46** = golden's giant outlier (row 36, val ~11k) gets crushed (‖g‖ 11759→7214).
  At blk47 ‖g‖ jumps back (rms 16→55) so l2_rel *falls* even though ‖d‖ still climbs.
- Divergence is **broad** (~0.4/row across many tokens), not localized to the outlier.
⇒ No discrete blk46 bug. It is gradual accumulation + a denominator effect.

## 2. Per-block math verified correct (blk46 step-0 sub-ops, engine e46 vs golden i46)
Re-ran golden `--attn-blk 46` (→ `ltx2_i46`) + engine `STRIX_LTX2_DBG_BLK=46` (→ `ltx2_e46`).
```
stage              STEP0 l2   LASTSTEP l2
norm3/ff_norm       0.189       0.0276
ff_mod (ff_in)      0.600       0.0698
ff_w2  (ff_out)     0.277       0.0313
resid after_a2v     0.208       0.0271
resid after_ff      0.293       0.0472   <- blk46 CLEAN at last step, diverged at step 0
self proj           0.492       0.0530
cross_kn            0.0020      (bf16 floor — k/v fix holds)
cross_v             0.0013      (bf16 floor)
```
- **blk46 matches at the LAST step (0.047) but diverges at step 0 (0.293)** ⇒ block math right,
  step-0 forward wrong (matches findings note's hypothesis, but NOT "from blk00" — blk00 is clean).
- **ff_mod "3.2× amplification" is NOT a modulation bug.** Solved golden's per-dim adaLN scale/shift
  from its own norm3/ff_in (fit residual 0.00047 = exact), then: engine ff_mod ==
  engine_norm3 × **golden's** scale/shift to **0.0025** (bf16 floor). The engine uses the CORRECT
  modulation. The 0.600 is the norm3 error (0.189) propagated through a modulation whose output norm
  (0.21) is ~5× smaller than norm3's (1.0). temb/adaLN verified correct.
- blk00 ff_mod at step 0 is clean (0.0063) ⇒ temb correct at step 0 too.

## 3. a2v cross-attn rope — RETRACTED (not a bug)

**CORRECTION (verified vs diffusers):** the audio self rope and `cross_attn_audio_rope` are
IDENTICAL — same coords (prepared once by `audio_rope.prepare_audio_coords` with scale_factor=4,
then shared via `audio_coords[:,0:1,:]`), same `base_num_frames=20` (`cross_attn_pos_embed_max_pos
= max(20,20)`), same `dim=2048` (`audio_inner_dim = 32×64 = audio_cross_attention_dim`), same
theta/rope_type. The cross rope's own `scale_factors=(8,32,32)` are NEVER used for coord prep. So
the engine reusing `cos_a/sin_a` for the a2v key / v2a query is CORRECT. `cos_cv` also matches
`cross_attn_rope` (same frame coord as the already-verified video self rope). **The a2v/v2a ropes
are not the bug** — the blk00 a2v divergence must come from elsewhere (attn kernel / projection /
norm). The "Fix direction" below is VOID.
diffusers `transformer_ltx2.py`:
- a2v = Q:video / K,V:audio. Query rope = `cross_attn_rope` (video, frame-axis).
  Key rope = `cross_attn_audio_rope` (audio, frame-axis).
- `audio_rope` (audio SELF-attn) is built with `scale_factors=[audio_scale_factor]`.
- `cross_attn_audio_rope` (a2v KEY) is built with the DEFAULT `scale_factors=(8,32,32)`.
- Model config: `audio_scale_factor = 4`.
  ⇒ audio_rope: audio_latents_per_second = 16000/160/**4** = 25.
  ⇒ cross_attn_audio_rope: 16000/160/**8** = 12.5.  **Different coordinates.**

engine `runtime/ltx2_gen.cpp`:
- Builds ONE audio rope `ra`→`cos_a/sin_a` (lines ~454-463; comment: *"also the audio cross rope
  (same coords)"*) and applies it to BOTH the audio self-attn AND the a2v key (line 666:
  `ltx2_rope_split(ak2, cos_a, sin_a, ak2r, Ta, ...)`).
- So the a2v key is roped with the self-attn coords (25 latents/s) instead of the cross coords (12.5).

This is the a2v ca-rope defect `blk37_backward_trace.md` steps 7-9 kept flagging (a2v diverges at
blk00 with clean input, l2 0.287; video-specific; gated-down so it feeds the residual slowly and the
high-gain FF amplifies it → the gradual climb / episode A).

### Fix direction
Build a SEPARATE cross-audio rope for the a2v key (and the v2a key, line 689 uses cos_cv for the
video side — check v2a too) using scale_factor=8 coordinates, instead of reusing `cos_a/sin_a`.
Need the exact coord formula for the scale_factor=8 cross rope (engine's current amids uses
`(ts+te)/2/100`; the cross rope's audio_latents_per_second is 12.5 not 25). Verify by re-running
parity and checking the blk00 a2v_proj l2 drops toward the bf16 floor and the step-0 climb flattens.

## Caveats / not yet done
- The a2v is gated-down, so this bug's contribution to the FINAL video may be modest; there may be
  additional accumulating error. Fix + re-run parity to quantify.
- Did NOT yet confirm the a2v QUERY rope (cos_cv) is correct — blk37 trace suspected it; the key rope
  is the one with hard config evidence (scale_factor 4 vs 8).
- v2a (line 688-689) uses cos_a for the audio query and cos_cv for the video key — same reuse pattern,
  likely same bug; verify.

## Dirs on bert (this session)
- ltx2_i46 / ltx2_g46: golden --attn-blk 46 (step0 attnop + ff_in/ff_out for all blocks).
- ltx2_e46: engine teacher DBG_BLK=46 (blk00+blk46 step0 stage dumps).
- Reuse: ltx2_g24/ltx2_i24 (golden/int), ltx2_e24 (engine teacher blk24).
