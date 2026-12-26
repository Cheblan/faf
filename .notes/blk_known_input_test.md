# Per-block known-input test harness (TF) — build + first results

Date: 2026-12-27. Continues `blk45_46_diagnosis.md` / `per_step_drift.md`.
Goal: test EVERY blk step with KNOWN inputs so a deviation is attributable to that block alone,
instead of compounding drift from blk00.

## What changed (2 files)

1. `runtime/ltx2_gen.cpp` — block-level teacher-forcing reworked:
   - `STRIX_LTX2_TF_DIR=<gold_int_dir>`: each block is now computed from the golden's EXACT dumped
     input (`blk{i}_in_v` / `blk{i}_in_a`, fp32→bf16) loaded at the TOP of the block loop — so every
     block, including blk00, sees a known input. (Previously it loaded the previous block's golden
     OUTPUT after each block, which left blk00 on the engine's own proj_in.)
   - `STRIX_LTX2_TF_STEP=0`: loads the golden's preserved step-0 dumps (`blk{i}_step0_in_v.bin`)
     instead of the last step's (`blk{i}_in_v.bin`, what a gold_ltx2.py run leaves on disk).
   - The engine's own `blk{i}_video_hidden/audio_hidden` dumps still capture the ENGINE's output
     (dumped before the next block's input load), so parity compares engine-vs-golden per block.
2. `tools/parity_ltx2_gen.cpp` — new optional `step` arg:
   - `parity_ltx2_gen <faf> <gold_dir> <int_dir> [eng_dir] [step]`, step = `0` or `last` (default).
   - `step=0`: feeds `blk00_step0_in_v/in_a`, uses step-0 timesteps, sets `STRIX_LTX2_TF_STEP=0`,
     and pairs comparisons against the golden's preserved `blk{i}_step0_*` dumps.
   - `STRIX_LTX2_TF=1` enables TF (sets TF_DIR; + TF_STEP=0 when step=0).

No change to `gold_ltx2.py` (its step-0 preserve glob already dumps `blk{i}_step0_in_v/in_a/...`
for all 48 blocks) or `ltx2_denoise.cpp` (TF env vars pass through via getenv if you want the
full-loop variant: `STRIX_LTX2_TF_DIR=... STRIX_LTX2_TF_STEP=0 ltx2_denoise ... teacher`).

## Simple steps (bert)

```bash
# 0) sync the two files (if edited elsewhere) + build
scp runtime/ltx2_gen.cpp bert:/home/bert/faf-work/fastasfuck/runtime/
scp tools/parity_ltx2_gen.cpp bert:/home/bert/faf-work/fastasfuck/tools/
ssh bert 'podman run --rm --pull=never --security-opt label=disable --user root \
  -v /home/bert/faf-work:/work ghcr.io/cheblan/fastasfuck-ci-runner:builder \
  bash -c "cd /work/fastasfuck/build/flux2vae && ninja parity_ltx2_gen ltx2_denoise"'

# 1) known-input test, LAST step (golden dumps on disk are the last step's)
ssh bert 'mkdir -p /home/bert/faf-work/ltx2_e_tf_last && podman run --rm --security-opt label=disable \
  --device /dev/kfd --device /dev/dri \
  -v /home/bert/faf-work/fastasfuck:/w -v /home/bert/faf-work/ltx2_faf:/faf \
  -v /home/bert/faf-work/ltx2_gold1:/g -v /home/bert/faf-work/ltx2_gold1_int:/i \
  -v /home/bert/faf-work/ltx2_e_tf_last:/e -e STRIX_LTX2_TF=1 \
  --entrypoint /w/build/flux2vae/parity_ltx2_gen ghcr.io/cheblan/faf:2.3.0 \
  /faf/ltx2_dit.faf /g /i /e'

# 2) known-input test, STEP 0 (uses the preserved blk{i}_step0_* dumps + step-0 timesteps)
#    same as (1) but: out dir ltx2_e_tf_s0, and append arg  `0`  after /e
```

Read the per-block `blkNN_video_hidden.bin l2_rel=... PASS/FAIL` lines: with TF on, each line is
that block's ISOLATED error (known input), not accumulated drift. Gate: l2_rel < 1e-2, cos > 0.999.

## First results (this harness, ltx2_gold1_int, 128x128x17, 8 steps, Nt=1024)

Anchors clean in both TF runs: `blk00_in_v/in_a l2_rel=0.000000` (inputs fed exactly).

| run | video | audio | errors |
|---|---|---|---|
| no-TF last (baseline, compounding) | 0.003→0.017 climb, episode A blk25-27 →0.27, ~0.05 tail | FAIL from blk02 (0.011+) | 81 |
| **TF last (known inputs)** | **all 48 PASS (≤0.009)** | **all 48 PASS (≤0.005)** | **0** |
| **TF step 0 (known inputs)** | **all 48 PASS (≤0.009)** | 26 FAIL (0.010–0.051, worst blk35) | 26 |

no-TF baseline reproduces the post-fix trajectory from `ltx2_port_bug_findings.md` exactly
(blk00 0.0034, blk24 0.025, blk25 0.083, blk26 0.246, blk27 0.271) → no regression on the
default path.

## What this proves

1. **The blk46/47 (and blk25-27) "jumps" are NOT discrete block bugs.** Given known inputs, every
   video block — including 46/47 — matches the golden at the bf16 floor, at BOTH step 0 and the
   last step. The jumps are accumulated bf16 drift in the chained run, amplified by FF gain at
   specific blocks (confirms `blk45_46_diagnosis.md`'s "denominator artifact / gradual accumulation"
   reading, now with per-block proof).
2. **The whole DiT port is correct at the bf16 floor** when each block sees a known input (TF last
   step: 0 errors across all 96 video+audio block dumps).
3. **NEW lead — audio at step 0:** with known inputs the audio stream still diverges at step 0
   (t=1000, 0.010–0.051, above the 0.01 gate) but is clean at the last step (t=125). Video is
   clean at both. So there is an audio-specific, high-sigma/t=1000 error (audio time-embed/adaLN
   path is the prime suspect — it is step-dependent, input is verified exact). This is the next
   cleanly-isolated signal; drill with `STRIX_LTX2_DBG_BLK=<worst audio blk>` + golden
   `--attn-blk` on the audio sub-ops.

## Caveats

- TF pairs the engine's plain dumps against the golden's step-0 dumps only when `step=0` is passed;
  without it, parity pairs against the last-step dumps (default).
- The golden's plain `blk{i}_*.bin` are the LAST step's (overwritten each step); only step 0 is
  preserved. Testing a middle step needs gold_ltx2.py to preserve it (not done).
- Changes are uncommitted in the working tree (alongside the earlier session's ltx2 WIP).
