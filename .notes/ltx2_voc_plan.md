# LTX-2.5 vocoder (ltx2_voc) port — working plan

Goal: finish LTX2VocoderWithBWE so the LTX-2.5 spike produces sound, then serve wiring (faf_video).

## Reference (diffusers 0.44.0.dev0 vocoder_ltx2.py, on bert ltx25venv)
- LTX2VocoderWithBWE.forward(mel_spec [B,2,Tm,64]):
  1. vocoder(mel_spec): transpose(2,3)->[B,2,64,Tm], flatten(1,2)->[B,128,Tm] (128 = c*64+m, c outer),
     conv_in(128->1536 k7 p3) -> 6x [ConvTranspose1d up + mean of 3 ResBlocks] -> act_out(AntiAlias SnakeBeta)
     -> conv_out(24->2 k7 p3, NO bias) => x [B,2,N] 16 kHz, N = Tm*160.
  2. pad x to multiple of hop(80); mel_stft(x.flatten(0,1)) -> log_mel [B*2,64,N/80]; unflatten-> [B,2,64,N/80];
     transpose(2,3) -> mel_for_bwe [B,2,N/80,64].
  3. residual = bwe_generator(mel_for_bwe) (same LTX2Vocoder shape, hidden 512, ups [6,5,2,2,2]=240x)
     -> [B,2,3N] 48 kHz.
  4. skip = resampler(x) (UpSample1d ratio 3, hann) -> [B,2,3N]; waveform = clamp(residual+skip,-1,1)[..., :3N].

## Golden (bert /home/bert/faf-work/ltx2_audio_gold)
- mel_out.bin [1,2,69,64] fp32 channels-first; wav_out.bin [1,2,33120] fp32. Ta=18, Tm=69, N=11040, 3N=33120.
- Gate: l2_rel < 1e-2, cos > 0.999 (house).

## Verified length facts (empirical on bert)
- ConvTranspose1d upsamplers: all have k-s even -> p=(k-s)/2 exact -> L_out = L*s exactly (no crop).
- AntiAliasAct1d (Up r2 k12 -> SnakeBeta -> Down r2 k12): preserves length L->L.
  - UpSample1d kaiser: pad_in=5, pad_left=15, pad_right=15; conv_t stride2 k12 pad0 -> (L+9)*2+12=2L+22; crop[15:-15]->2L.
  - DownSample1d: pad_left=5, pad_right=6; conv1d stride2 k12 -> floor((L+11-12)/2)+1 = L/2 (even L).
- Resampler UpSample1d hann r3: k=43, pad_in=7(width), pad_left=42, pad_right=40; conv_t stride3 k43 pad0 -> 3L+82; crop[42:-40]->3L.
  - hann filter recomputed host-side (persistent=False, NOT in faf). Matches module filter (verified).

## ConvTranspose1d recipe (derived + verified)
weight w [Cin,Cout,k], stride s, pad p=(k-s)//2. Zero-stuff z [L*s,Cin] (z[i*s]=x[i] else 0),
cross-correlate with FLIPPED weight at pad_c=k-1-p, stride 1. GEMM weight W_t [Cout, Cin*k] with
W_t[co, ci*k+tap] = w[ci, co, k-1-tap] (built host-side at load). im2col_1d(z, col, L*s, Cin, k, 1, pad_c, ld)
+ vision_linear_bias(col, W_t, bias, out, L*s, Cout, Cin*k). L_out = L*s (k-s even for all 11 upsamplers).

## Weight names (ltx2_voc.faf, as-is diffusers)
- vocoder.conv_in.{weight[1536,128,7],bias[1536]}, vocoder.upsamplers.{0..5}.{weight[Cin,Cout,k],bias[Cout]},
  vocoder.resnets.{0..17}.{convs1,convs2}.{0,1,2}.{weight[C,C,k],bias[C]}, .acts1/.acts2.{0,1,2}.act.{alpha,beta}[C],
  .acts1/.acts2.{0,1,2}.{upsample,downsample}.filter[1,1,12], vocoder.act_out.act.{alpha,beta}[24],
  vocoder.act_out.{upsample,downsample}.filter, vocoder.conv_out.weight[2,24,7] (NO bias).
- bwe_generator.* same shape (hidden 512, ups [6,5,2,2,2], conv_out.weight[2,16,7] NO bias).
- mel_stft.stft_fn.forward_basis[514,1,512], mel_stft.mel_basis[64,257]. NO resampler weights.

## Build (bert)
Rootless podman: container root (uid 0) maps to host bert, so build as `--user 0:0` (NOT 1000:1000 —
that maps to a subuid and can't write bert's files).
podman run --rm --user 0:0 --security-opt label=disable -v /home/bert/faf-work:/work \
  ghcr.io/cheblan/fastasfuck-ci-runner:builder bash -c 'cd /work/fastasfuck/build/flux2vae && ninja <target>'
GPU run adds: --device /dev/kfd --device /dev/dri. rsync per-file to /home/bert/faf-work/fastasfuck.

## Steps
1. [x] ConvTranspose1d: zero_stuff_1d kernel + runtime conv_transpose1d + load-time weight flip + unit test.
2. [x] Antialias up/down depthwise kernels + unit test.
3. [x] MelSTFT (stft_im2col + GEMM + fused magnitude/mel/log) + resampler (host hann).
4. [~] Full Ltx2Voc::forward + parity_ltx2_voc tool vs wav_out.bin. Build + run on bert, iterate to gate.
5. [ ] Serve wiring (faf_video role).

## Parity status (commit 7308b9e)
- parity_ltx2_voc: l2_rel=0.018338, cos=0.999834. Gate l2<1e-2 FAILS, cos>0.999 PASSES.
- SnakeBeta BF16-rounding fix (round exp/sin/mul/div intermediates to BF16 to match diffusers)
  improved l2_rel 0.0259 -> 0.0183. Kept.
- Error is CUMULATIVE BF16 accumulation noise across the 6 upsample stages, NOT a structural bug:
  stage0 0.39% -> stage4 0.81% -> up5 0.62% -> stage5 resnet0 act1 0.63%->1.07% (branch accum)
  -> wav16 1.71% -> out 1.83%. cos stays >=0.9999 throughout (noise, not signal corruption).
- Golden runs on CPU (gold_ltx2_audio.py has no .cuda()); engine uses GPU WMMA. Conv/antialias
  accumulation-order difference is the residual gap. Golden itself is 0.025 from FP32-truth
  (BF16 activation-rounding floor); engine is a faithful BF16 replica (post-fix engine-vs-truth 0.023).
- Pointwise ops verified faithful: snakebeta (fixed), mean3, ltx2_add all FP32-accum single-round.
  antialias_up/down rounding change was neutral (reverted). ld-pad WMMA path verified correct.
- Stage5 (24-ch) has highest kurtosis (mean|.|=0.128 vs rms=0.262) -> largest BF16 rounding error.
