# Per-step drift isolation (teacher-forced DiT velocity)

Method: `ltx2_denoise ... teacher` feeds the engine the **golden's** per-step packed latents
`x_i` (from `scheduler.json[i].hidden_states`) instead of the engine's own trajectory, and dumps
its velocity `v_engine_i` (`step{i}_out.bin`). The golden dumps its velocity per step
(`step{i:02d}_out.bin`, added to `gold_ltx2.py`'s `tf_fwd`). Same input => any velocity delta is
pure DiT forward-pass drift, NOT trajectory/scheduler compounding.

## Result (video velocity, golden vs engine, identical inputs)

| step | sigma | l2_rel | cos |
|---|---|---|---|
| 0 | 1.000 | 0.2629 | 0.9652 |
| 1 | 0.875 | 0.3084 | 0.9534 |
| 2 | 0.750 | 0.3284 | 0.9466 |
| 3 | 0.625 | 0.2307 | 0.9734 |
| 4 | 0.500 | 0.1922 | 0.9815 |
| 5 | 0.375 | 0.1588 | 0.9875 |
| 6 | 0.250 | 0.0657 | 0.9978 |
| 7 | 0.125 | 0.0935 | 0.9957 |

## Reading

- Drift is present at **step 0** (l2 0.263). It is NOT a compounding trajectory artifact — the DiT
  forward pass diverges from the golden on the very first step, for every step.
- Magnitude is largest at high sigma (steps 0-2, l2 0.26-0.33) and smallest at low sigma
  (steps 6-7, l2 0.07-0.09). The DiT is most wrong on noisy inputs.
- Cross-ref: the single-step parity (last step) shows blk00-12 PASS, blk13+ FAIL, and at blk26 the
  residual is stable through self/cross/a2v (~0.087) then the **FF amplifies** it to 0.246. The
  teacher-forced velocity drift (final output = after all 48 blocks) is consistent with that.
- So: error ORIGINATES in the later blocks (from ~blk13) and the FF amplifies it downstream. The
  scheduler/euler update and the trajectory are not the source.

## Next drill-in candidates

1. Per-block hidden states **at step 0** (not just the last step) to confirm blk13 is the origin at
   every step, not only the last. Needs golden per-block dumps for step 0.
2. `cmp_blk.py 13` (last step) to see which op inside blk13 first departs (norm1 / attn / norm2 / ff).
3. Verify the engine's `proj_in` (pre_projected=false path) reproduces the golden's post-proj_in
   `blk00_in_v`, ruling proj_in out as the step-0 drift source.

---

## Step-0 per-block divergence map (teacher-forced, `cmp_step0.py`)

Golden fp32 vs engine bf16 `blk%02d_step0_video_hidden.bin`, blk00..47. Drift is a **gradual
climb**, not a single origin, with two distinct jumps:

- blk00-09: 0.004 -> 0.007 (clean, bf16 floor)
- blk10-22: 0.009 -> 0.026 (slow climb)
- **blk23->24: 0.041 -> 0.065  (JUMP #1)**
- blk24-44: 0.065 -> 0.133 (climb)
- **blk45->46: 0.235 -> 0.388  (JUMP #2, peak blk46)** then drops to 0.130 at blk47

blk13 hypothesis is **REFUTED** at step 0 — divergence is distributed, not localized to blk13.

## blk46 norm3 isolation — norm3 kernel EXONERATED

`cmp_norm3_internal.py` (reconstruction-free): apply affine-free RMSNorm to the engine's OWN
`s_after_a2v` in Python and compare to the engine's OWN `s_ff_norm`:

```
[internal] engine after_a2v -> python RMSNorm vs engine s_ff_norm : l2_rel=0.001456 cos=0.999999
[internal] engine s_ff_norm vs engine s_ff_mod (modulation delta)  : l2_rel=4.217    cos=0.412
[direct]   golden ff_in vs engine s_ff_mod                          : l2_rel=0.742563 cos=0.708533
```

- The engine's `s_ff_norm` is EXACTLY the affine-free RMSNorm of its own `s_after_a2v`
  (0.0015 = pure bf16 rounding). **norm3 kernel is correct.**
- The 0.743 `ff_in`/`s_ff_mod` divergence is therefore **entirely residual-stream drift**, not a
  norm bug. The FF inherits bad input; w2 partly averages it away (ff_out 0.366 < ff_in 0.790).
- Checkpoint has ZERO residual-norm weight keys (norm1/2/3 affine-free); QK-norms use
  `rmsnorm_standard` (`x/rms(x)*w`) matching diffusers exactly. Both norm paths verified correct.

## Anchor alignment verified (`cmp_anchor.py`, blk00)

```
engine in_v vs golden in_v : l2_rel=0.002730 cos=0.999996   <- anchor ALIGNED
engine out  vs golden out  : l2_rel=0.004313 cos=0.999991   <- block output matches
engine in_v vs engine out  : l2_rel=0.928235 cos=0.372702   <- block changes residual (expected)
```

The golden `in_v`/`video_hidden` anchors ARE the same tensors the engine uses. blk00 is clean
end-to-end (`cmp_blk_delta.py`: delta l2=0.0045, cos=0.999990).

## Residual-stream walk caveat (`cmp_blk46_walk.py`)

The engine's `s_after_self`/`s_after_cross`/`s_after_a2v` stage dumps are NOT the residual stream
— they appear to be the attention-output deltas (pre-gate), since blk00's `s_after_self` is 0.897
off the `in_v` anchor while `s_after_ff` matches the block output at 0.004. Do NOT interpret these
as residual-stream stages. The reliable per-block residual probe is `in_v` -> `video_hidden`.

## Current state

- norm3 kernel: CORRECT (0.0015 internal).
- norm1/norm2/QK-norms: CORRECT (formula verified vs diffusers).
- FF modulation (`k_mod_ss_col`): CORRECT (`x*(1+scale)+shift` matches diffusers).
- a2v / cross-attn / self-attn kernels: CORRECT (bf16 floor, verified earlier).
- blk00: CLEAN (delta 0.0045).
- Divergence: gradual climb, jumps at blk23->24 and blk45->46. Origin is distributed, inherited
  through the residual stream, amplified by the FF at each block.

## Next drill-in candidates (revised)

1. **blk23->24 is the FIRST significant jump.** Re-run engine with `STRIX_LTX2_DBG_BLK=24` and
   golden with `--attn-blk 24` to get intra-block stages for the first-jump block.
2. Determine whether blk24 *injects* error or *inherits* it: compare golden blk24 in_v vs
   golden blk23 video_hidden (must match by construction) and engine blk24 video_hidden divergence
   vs blk23's. If blk24's output diverges more than its input, blk24 amplifies.
3. The blk45->46 jump coincides with the golden residual max collapsing 6816->776 (blk46) then
   rms jumping 16.27->55.23 (blk47). Investigate whether blk46/47 have special structure
   (e.g. a different block type, gate, or modulation) that the engine mishandles.
