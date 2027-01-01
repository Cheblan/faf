## Current Task
Continue from gemma4-te-layer-parity to gemma4-te-wire-into-backend.

## Hot Context
- runtime/ltx2_txt.cpp
- runtime/ltx2_txt.hpp
- tools/parity_ltx2_txt.cpp
- kernels/norm.hip

## Current Truth
- Gemma4 TE runtime implemented in runtime/ltx2_txt.{hpp,cpp}: 48-layer decoder, per-layer geometry derived from weight shapes (sliding head_dim 256 16q:8kv has v_proj; full head_dim 512 16q:1kv v=k), embedding scaled by sqrt(hidden), final RMSNorm applied to hs[48] only.
- Embedding parity PASSES (hidden[0] matches safetensors exactly, cos 1.0000).
- Final norm (model.language_model.norm, weight mean ~20 max 600) applied to hs[48] via scratch+D2D copy; hidden[48] improved to l2_rel=0.065 cos=0.9996.
- Attention scaling fixed to 1.0 (not 1/sqrt(head_dim)) via ltx2_attn_causal_wide(...,1.0f,...).
- hs48 offset verified correct (4055040 = 48*11*3840*2); pre-norm |hs48|=40.50 (reasonable).
- Parity test: 11 real tokens (ref positions 245..255), pe=2069760 floats (11*3840*49). Model hidden=3840 layers=48 inter=15360 vocab=262144 heads=16 eps=1e-06 embed_scale=61.9677.
- rmsnorm_standard_kernel reads x TWICE (once for sq_sum, once for output) and is marked __restrict__ on x and out — in-place (x==out) aliasing is the suspect for hidden[1..47] divergence; ltx2_txt.cpp has many in-place rmsnorm calls (q_norm, k_norm, v_norm, post_attention_ln, post_ff_ln).
- make_ltx2_tokens.py verified byte-identical to gold_ltx2.py forward-hook ground truth.
- Pre-computed connector tokens in ltx2_gold_violin/: video_tokens.bin [1024,4096], audio_tokens.bin [1024,2048], text_mask.bin [1024]; loaded via STRIX_LTX2_TEST_TOKENS (prompt field ignored).

## Verified Facts
- Current stage: gemma4-te-layer-parity
- Next stage: gemma4-te-wire-into-backend

## Invalidated Assumptions
- Earlier belief that hidden[1..5] passed after the attention-scaling fix is inconsistent with the current run (hidden[1] l2_rel=0.54); the attention-scaling fix may not have been synced/applied in the run that showed 9 errors, or a regression was introduced.
- Assumption that in-place rmsnorm is safe: the kernel is __restrict__ and reads x twice, so in-place aliasing is likely undefined behavior — but prior runs with the same in-place calls reportedly passed hidden[1..5], which is unexplained.

## Open Decisions
- Whether to eliminate ALL in-place rmsnorm_standard calls in ltx2_txt.cpp (route through scratch + D2D copy) as the first fix to test.
- Whether the hidden[1..47] divergence is per-layer (attention/MLP/norm) or accumulates from a single early layer — needs a per-layer magnitude/cos trace vs reference.
- Whether to wire text_encode() into serve/video_backend_ltx.cpp:452 once parity passes, and build/integrate a Gemma tokenizer (262k vocab).

## Active Files
- runtime/ltx2_txt.cpp
- runtime/ltx2_txt.hpp
- tools/parity_ltx2_txt.cpp
- kernels/norm.hip

## Active Rules
- N/A

## Recently Accessed Files
- runtime/ltx2_txt.cpp
- runtime/ltx2_txt.hpp
- tools/parity_ltx2_txt.cpp
- kernels/norm.hip

## Artifacts
- parity_tool: tools/parity_ltx2_txt.cpp
- te_runtime: runtime/ltx2_txt.cpp
- te_header: runtime/ltx2_txt.hpp
- norm_kernel: kernels/norm.hip
- token_tool: tools/make_ltx2_tokens.py
- plugin_point: serve/video_backend_ltx.cpp:452

## Current Blocker
- Gemma4 TE layer parity: hidden[0] (embedding) passes and hidden[48] (final-norm output) is close (cos 0.9996), but hidden[1..47] fail (hidden[1] l2_rel=0.54 cos=0.847; worst hidden[11] l2_rel=3.99 cos=0.072). packed l2_rel=0.306 cos=0.952 FAIL.

## Verification
- ssh bert podman parity_ltx2_txt /work/ltx2_faf/ltx2_txt.faf /work/tok_parity_real.bin /work/ltx2_txt_gold/prompt_embeds.bin 256 → hidden[0] PASS, hidden[1] l2_rel=0.540293 cos=0.847023, hidden[11] l2_rel=3.992888 cos=0.072311, hidden[48] l2_rel=0.064896 cos=0.999593, packed l2_rel=0.305983 cos=0.952341 FAIL (49 errors). Debug: STRIX_LTX2_TXT_DUMP_SCALAR=1 prints hs48 offset=4055040 PRE-norm |hs48|=40.50.

## Compression Risk
- N/A

## Do Not Repeat
- Do not reload full history unless the handoff lacks required evidence.

## Next Minimal Step
- /skill:gemma4-te-wire-into-backend
