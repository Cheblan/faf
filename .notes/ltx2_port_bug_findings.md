# LTX-2.5 DiT port — blk-step bug hunt: findings & handoff

Date: 2026-12-26. Goal: find why the engine's LTX-2.5 video output is garbage vs the diffusers
golden. Suspect was "a bug in the blk step code". Result: the blk-step block math is **correct**;
one real harness bug was found & fixed (#1); a **second, step-0-specific fault** remains.

## Bug #1 (FIXED, uncommitted): audio tokens were video tokens

`tools/ltx2_denoise.cpp:156` was:
```cpp
const std::vector<uint16_t> dev_at = to_bf16(vt);  // WRONG: video buffer as audio
```
Fixed to load `audio_tokens.bin` into its own `atk` vector and `dev_at = to_bf16(atk)`.
Effect: audio-cross k/v, a2v, v2a were fed 4096-wide video data as 2048-wide audio → audio stream
garbage (`cross_a_kn/v`, `at2` ~2.0 off). After the fix the whole blk24 block passes (worst 0.024).

## Verified CORRECT (not the bug): the per-block forward

With identical inputs the engine block forward matches diffusers to the bf16 floor:
- blk24 all sub-ops PASS after the audio fix (norm1/mod, qn/kn, qr/kr, attn, gated, proj,
  after_self, cross, a2v_normv/norma, a2v_qn/kn/v/qr/kr/attn/proj, after_a2v, v2a, ff, audio path).
- engine blk00 `after_ff` vs a golden-input probe replay = **0.0034**.
So self/cross/a2v/v2a/FF, adaLN modulation rows, head gates (2*sigmoid), split-rope, and the
`ltx2_attn_scalar`/`pixtral_vision_attn_split` kernels are all correct.

## Remaining fault: STEP-0-specific (the real residual bug)

- Step-0 preserved outputs diverge from block 0 onward: `blk00_step0_video_hidden` engine vs golden
  = **1.70** (and stays ~1.7–5 through blk47).
- BUT the same block matches at the LAST step: engine blk00 `after_ff` (step 7) vs probe = 0.0034.
- ⇒ the block math is right; the **step-0 forward** is wrong. Isolate to the `t=1000`/`sigma=1`
  path: the time-embedding/sinusoid (`sinusoid256`/`time_mlp`) at t=1000, or the initial-latent x0
  handling at the first denoise step. The non-teacher trajectory compounds this into garbage video
  (final latents cos 0.006; decoded frames are noise).

## Side-by-side harness (all parameterized, ready to reuse)

1. Golden: `python3 tools/gold_ltx2.py --model-dir /home/bert/models/LTX-2.5-Diffusers --out G --dump-int I --attn-blk N`
2. Engine (teacher, step dumps): podman faf image, `STRIX_LTX2_DBG_BLK=N`,
   `ltx2_dit.faf G I E 1 teacher`
3. Probe (diffusers replay of block N, fp32/bf16, engine-named `blkN_s_*`):
   `python3 tools/probe_ltx2_blk0.py --model-dir … --int I --gold G [--in-dir E] --out P --blk N`
   `--in-dir E` makes it read the ENGINE's `blk{N-1}_video_hidden` as block-N input (bf16), so both
   sides see identical inputs. Without it, uses golden `blk{N}_in_v` (fp32). NOTE: probe replays
   `sched[-1]` (LAST step), not step 0 — add a step-0 option to drill the remaining fault.
4. Compare: `python3 tools/cmp_ltx2_stages.py E P blkN_s_`

## Exact commands used (bert)

```
# golden
ssh bert 'cd /home/bert/faf-work/fastasfuck && /home/bert/faf-work/ltx25venv/bin/python3 tools/gold_ltx2.py \
  --model-dir /home/bert/models/LTX-2.5-Diffusers --out /home/bert/faf-work/ltx2_g24 \
  --dump-int /home/bert/faf-work/ltx2_i24 --attn-blk 24'
# engine teacher blk24 (GPU)
ssh bert 'podman run --rm --security-opt label=disable --device /dev/kfd --device /dev/dri \
  -v /home/bert/faf-work/fastasfuck:/w -v /home/bert/faf-work/ltx2_faf:/faf -v /home/bert/faf-work/ltx2_g24:/g24 \
  -v /home/bert/faf-work/ltx2_i24:/i24 -v /home/bert/faf-work/ltx2_e24:/e24 -e STRIX_LTX2_DBG_BLK=24 \
  --entrypoint /w/build/flux2vae/ltx2_denoise ghcr.io/cheblan/faf:2.3.0 /faf/ltx2_dit.faf /g24 /i24 /e24 1 teacher'
# build (HIP) — must run as root in ci-runner, mount /work
ssh bert 'podman run --rm --pull=never --security-opt label=disable --user root -v /home/bert/faf-work:/work \
  ghcr.io/cheblan/fastasfuck-ci-runner:builder bash -c "cd /work/fastasfuck/build/flux2vae && ninja ltx2_denoise"'
```
Dirs on bert: ltx2_g24 (golden), ltx2_i24 (int/sched), ltx2_e24 (engine teacher blk24),
ltx2_p24 (probe blk24), ltx2_e25 (engine non-teacher), ltx2_p0 (probe blk0).
Model: /home/bert/models/LTX-2.5-Diffusers ; faf: /home/bert/faf-work/ltx2_faf/ltx2_dit.faf.
venv: /home/bert/faf-work/ltx25venv/bin/python3.

## Uncommitted source changes (this session)

- `tools/ltx2_denoise.cpp` — audio-token fix (#1).
- `tools/probe_ltx2_blk0.py` — `--blk`, `--in-dir`, bf16 input loader, audio-cross + `cross_a_at2` dumps.
- `tools/cmp_ltx2_stages.py` — optional block-prefix arg.
- `runtime/ltx2_gen.cpp` — dbg dumps for audio-cross sub-ops + `cross_a_at2` (harmless, behind dbg_here).

## Next step for a fresh context

Drill the step-0 path: make the probe replay step 0 (not `sched[-1]`) and compare engine vs probe at
t=1000 for blk00 (`--blk 0`), focusing on `temb`/`sinb` and x0. If step-0 `temb`/`sinb` match but the
output still diverges, the fault is the x0/initial-latent feed at step 0. Confirm by comparing the
engine's step-0 `blk00_in_v` to golden `blk00_in_v` (they should be equal in teacher mode).
