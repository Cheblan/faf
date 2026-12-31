# LTX-2.5 TE/Connector port plan (serve-wiring prerequisite)

Goal: turn a text prompt into the video/audio cross-attn tokens the DiT consumes, so the
`faf_video` serve can generate. Two new runtime modules + serve wiring.

## Reference architecture (diffusers main + transformers 5.27.1, on bert)

### Text encoder — `Gemma4UnifiedForConditionalGeneration` (text path only)
- config: 48 layers, hidden 3840, intermediate 15360, 16 q heads / 8 kv heads, head_dim 256,
  vocab 262144, rms_norm_eps 1e-6, hidden_act gelu_pytorch_tanh, tie_word_embeddings.
- `layer_types`: mix of `sliding_attention` (window 1024) and `full_attention` per layer.
- `attention_k_eq_v = True` → **v_proj absent; value states == key states** (k_norm applied, v_norm no-scale).
- `use_bidirectional_attention = "vision"` → text path is **causal**.
- `kv_sharing_modes = None`, `per_layer_config = None`, `use_double_wide_mlp = False` for text.
- Per decoder layer: input_layernorm → self_attn (q/k/v proj + q_norm/k_norm/v_norm RMSNorm + RoPE +
  causal attn + o_proj) → post_attention_layernorm → MLP (gate/up/down, gelu_pytorch_tanh) →
  pre/post_feedforward_layernorm (need to read exact residual wiring in modeling_gemma4_unified.py).
- RoPE: `Gemma4UnifiedTextRotaryEmbedding` (theta from config; read exact formula).
- Pipeline packs per-layer hidden states: `torch.stack(hidden_states, dim=-1)` → `[B, seq, 3840, 49]`
  → `flatten(2,3)` → `prompt_embeds [B, seq, 3840*49=188160]`. hidden_states = 49 entries
  (embedding output + 48 layer outputs).

### Connector — `LTX2TextConnectors` (connectors/config.json, per_modality_projections=True)
- caption_channels 3840, text_proj_in_factor 49, proj_bias **True**.
- `per_token_rms_norm` on the 4D `[B,seq,3840,49]` (rsqrt over dim=2, eps 1e-6) → flatten(2,3) →
  zero-out masked tokens.
- video_scale = sqrt(4096/3840), audio_scale = sqrt(2048/3840); emb *= scale.
- `video_text_proj_in`: Linear(188160 → 4096, bias). `audio_text_proj_in`: Linear(188160 → 2048, bias).
- Additive attn mask: `(mask-1)*finfo.max`, reshaped `[B,1,1,L]`.
- `LTX2ConnectorTransformer1d` ×2:
  - video: 32 heads × 128 = inner 4096; audio: 32 heads × 64 = inner 2048. **8 layers each.**
  - learnable_registers = 128 (replace padded tail; valid tokens argsort-to-front, tail ← registers).
  - RoPE `LTX2RotaryPosEmbed1d` rope_type="split", theta 10000, base_seq_len 4096, double_precision.
  - block: RMSNorm(no affine) → gated attn (LTX2Attention, apply_gated_attention=True) → residual;
    RMSNorm(no affine) → FeedForward(gelu-approximate) → residual.
  - norm_out RMSNorm(no affine).
- Output: video tokens `[B,seq,4096]`, audio tokens `[B,seq,2048]`, binary mask. Masked video emb *= mask.

## Engine status
- DiT `Ltx2Gen::forward` already consumes `vt [Nt,4096]` / `at [Nt,2048]` + `text_mask [Nt]`.
- `time_ltx2_gen.cpp` replays golden connector tokens (no TE/connector in engine).
- `.faf`: ltx2_txt.faf (23.9 GB), ltx2_conn.faf (6.3 GB) on bert:/home/bert/faf-work/ltx2_faf/.
- Precedent TE ports: runtime/flux2_txt.cpp, qwen_image_txt.cpp, wan_txt.cpp (study for load/arena pattern).

## Phases
0. **Golden TE dump** — DONE. tools/gold_ltx2_txt.py dumps pe/pm/vt/at/amask to
   bert:/home/bert/faf-work/ltx2_txt_gold/. Shapes: pe [1,256,188160], pm [1,256],
   vt [1,256,4096], at [1,256,2048], amask [1,256]. (fox prompt, max_seq 256.)
   NOTE: connector output seq == input seq == 256 (padded); DiT text_rows Nt=256.
1. **Connector (Ltx2Conn)** — runtime/ltx2_conn.{hpp,cpp} + kernels. Test vs golden video_tokens/audio_tokens.
   Smaller, self-contained, and it's exactly what the DiT consumes → do first.
2. **TE (Ltx2Txt)** — runtime/ltx2_txt.{hpp,cpp} + kernels. Gemma tokenizer + 48-layer text path.
   Test vs golden pe. Bigger; sliding-attention + causal + QK-norm need care.
3. **Serve wiring** — faf_video role: tokenize → TE → connector → 8-step DiT loop → video/audio decode → mux.

## Concerns
- Memory: TE 24 GB + DiT 38 GB both large; may need sequential load/unload or GTT budgeting.
- TE parity gate (l2<1e-2, cos>0.999) over 48 layers + bf16 — same rounding-floor question as gen.
- Connector split-RoPE + learnable registers + gated attention are the fiddly bits.

## Build / run (unchanged)
- Build: `podman run --rm --user 0:0 --security-opt label=disable -v /home/bert/faf-work:/work
  ghcr.io/cheblan/fastasfuck-ci-runner:builder bash -c 'cd /work/fastasfuck/build/flux2vae && ninja <target>'`
- GPU: add `--device /dev/kfd --device /dev/dri`. rsync per-file to bert:/home/bert/faf-work/fastasfuck.
