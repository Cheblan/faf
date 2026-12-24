#!/usr/bin/env python3
"""Golden comparison for the FLUX.2 (klein) text-encoder runtime (smoke_flux2_txt).

Reproduces diffusers 0.43.0 Flux2KleinPipeline._get_qwen3_prompt_embeds on the ORIGINAL HF
checkpoint (text_encoder/, Qwen3ForCausalLM, bf16, CPU) + the checkpoint tokenizer:
  - chat template: single user message, add_generation_prompt=True, enable_thinking=False
    (the pipeline's apply_chat_template call); the hardcoded string in runtime/flux2_txt.hpp is
    checked character-for-character against the jinja render, and the engine's dumped ids are
    checked token-for-token against AutoTokenizer.encode of the templated string;
  - truncation at max_sequence_length = 512 tokens (the pipeline's truncation=True);
  - embedding = concat(hidden_states[9], hidden_states[18], hidden_states[27], dim=-1), the
    pipeline's stack+permute+reshape = ROW-MAJOR [n, 3*4096]: row t holds [tap9_t | tap18_t |
    tap27_t]. transformers' hidden_states[0] is the embedding output and hidden_states[k] (k>=1)
    is the output of decoder layer k-1 (5.27.1 output_capturing hook: capture_initial_hidden_state
    prepends layer 0's input, then each layer's post-MLP residual), so the taps select the
    post-residual streams of 0-based layers 8/17/26 and the final RMSNorm is NOT applied (it is
    on the logits path only).

--diag-taps additionally answers the tap-index question empirically: for each engine feature
block it scans ALL golden hidden_states indices 0..36 (aggregate l2_rel) and reports the index
the block actually matches, plus the consecutive-index deltas to show how separable the tap
indices are (neighbours +-1 differ by one layer's residual delta).

Diff reporting follows the house convention (tools/qit_ref/compare_dumps.py): guarded relative
error den = max(|golden|, 1e-2), plus l2_rel, cos, rel p50/p99, per tap slice. Two verdicts are
printed: the STRICT element-wise max_rel < 1e-2 and the AGGREGATE bf16-parity criterion
(l2_rel < 1e-2 and cos > 0.999 and max_abs/max|golden| < 1e-2). The element-wise tail is
cancellation-dominated bf16 noise that no bf16 implementation can beat (two legitimate HF
goldens - padded vs unpadded - differ at max_rel 20-40; cpu-bf16 vs cpu-fp32 at ~16), so the
aggregate criterion is the meaningful parity gate. See .notes/flux2_txt_semantics.md.

Usage: ref_flux2_txt.py <text_encoder-dir> <tokenizer-dir> <ids.bin> <out.bin> "<prompt>" [--diag-taps]
  ids.bin: int32 LE [n]        (smoke_flux2_txt's <prefix>_ids.bin dump)
  out.bin: bf16 LE [n, 12288]  (smoke_flux2_txt's <prefix>_out.bin dump)
"""
import sys

import numpy as np
import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM

TAPS = (9, 18, 27)
MAX_LEN = 512
HIDDEN = 4096
# The hardcoded string in runtime/flux2_txt.hpp's flux2_txt_chat_template().
HARDCODED_TEMPLATE = "<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def load_bf16(path):
    raw = np.fromfile(path, dtype="<u2")
    return (raw.astype(np.uint32) << 16).view(np.float32).copy()


def diff_report(name, a, b):
    """a = engine, b = golden. House convention: den = max(|b|, 1e-2). Returns (max_abs, max_rel)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    num = np.abs(a - b)
    den = np.maximum(np.abs(b), 1e-2)
    rel = num / den
    l2 = float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))
    cos = float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    p50, p99 = np.percentile(rel, [50, 99])
    print(f"{name:22s} n={a.size:8d} max_abs={num.max():.6f} max_rel={rel.max():.6f} "
          f"rel50/99={p50:.6f}/{p99:.6f} l2_rel={l2:.6f} cos={cos:.9f}")
    return float(num.max()), float(rel.max())


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    diag = "--diag-taps" in sys.argv
    if len(args) != 5:
        print(__doc__)
        return 2
    te_dir, tok_dir, ids_path, out_path, prompt = args

    # ---- the engine's dump --------------------------------------------------
    ids = np.fromfile(ids_path, dtype="<i4")
    flat = load_bf16(out_path)
    n = int(ids.size)
    if flat.size != n * 3 * HIDDEN:
        print(f"FAIL: out.bin has {flat.size} elements, expected {n} * {3 * HIDDEN}")
        return 1
    print(f"engine dump: n={n} tokens, out [{n}, {3 * HIDDEN}]")

    # ---- tokenizer / template check ------------------------------------------
    tok = AutoTokenizer.from_pretrained(tok_dir)
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    hard = HARDCODED_TEMPLATE.format(p=prompt)
    tmpl_ok = text == hard
    print(f"jinja render == runtime/flux2_txt.hpp hardcoded string (char-for-char): "
          f"{'YES' if tmpl_ok else 'NO'}")
    if not tmpl_ok:
        for i, (x, y) in enumerate(zip(text, hard)):
            if x != y:
                print(f"  first char diff at {i}: jinja {x!r} vs hardcoded {y!r} "
                      f"(context jinja {text[max(0,i-20):i+20]!r})")
                break
        print(f"  len jinja={len(text)} hardcoded={len(hard)}")
    hf_ids = tok(text, add_special_tokens=False)["input_ids"]
    hf_trunc = hf_ids[:MAX_LEN]
    print(f"template repr: {text[:60]!r}...{text[-40:]!r}")
    print(f"HF ids: {len(hf_ids)} tokens (truncated to {len(hf_trunc)}); engine ids: {n}")
    if len(hf_trunc) != n:
        ids_ok, first_bad = False, -2  # -2: length mismatch, no common prefix to point at
    else:
        ids_ok = True
        first_bad = -1
        for i, (e, h) in enumerate(zip(ids.tolist(), hf_trunc)):
            if e != h:
                ids_ok, first_bad = False, i
                break
    if ids_ok:
        print("ids match HF AutoTokenizer encode of the templated prompt: YES (token-for-token)")
    elif first_bad == -2:
        print(f"ids match HF AutoTokenizer encode of the templated prompt: NO "
              f"(length: engine {n} vs HF {len(hf_trunc)})")
    else:
        print(f"ids match HF AutoTokenizer encode of the templated prompt: NO "
              f"(first diff at token {first_bad}: engine {ids[first_bad]} vs HF {hf_trunc[first_bad]})")
    if not ids_ok:
        print("FAIL: token ids differ - the runtime's template/tokenizer does not reproduce HF")
        return 1

    # ---- the golden forward (bf16, CPU, unpadded) ----------------------------
    try:
        model = Qwen3ForCausalLM.from_pretrained(te_dir, dtype=torch.bfloat16)
    except TypeError:
        model = Qwen3ForCausalLM.from_pretrained(te_dir, torch_dtype=torch.bfloat16)
    model.eval()
    input_ids = torch.tensor([hf_trunc], dtype=torch.long)
    with torch.no_grad():
        out = model(input_ids, output_hidden_states=True, use_cache=False)
    hs = [h[0].float().cpu().numpy() for h in out.hidden_states]  # each [n, 4096]
    golden = np.concatenate([hs[k] for k in TAPS], axis=-1)  # row-major [n, 3*4096]
    print(f"golden: hidden_states{TAPS} concat -> [{golden.shape[0]}, {golden.shape[1]}] "
          f"(len(hidden_states)={len(hs)})")

    # ---- engine vs golden under the documented ROW-MAJOR contract -------------
    ours = flat.reshape(n, 3 * HIDDEN)
    print("--- row-major [n, 3*4096] (documented contract: row t = [tap9|tap18|tap27]) ---")
    ok = True
    worst_abs = worst_rel = 0.0
    gmax = float(np.abs(golden).max())
    for i, k in enumerate(TAPS):
        ma, mr = diff_report(f"tap hs[{k}]", ours[:, i * HIDDEN:(i + 1) * HIDDEN],
                             golden[:, i * HIDDEN:(i + 1) * HIDDEN])
        worst_abs, worst_rel = max(worst_abs, ma), max(worst_rel, mr)
    ma, mr = diff_report("ALL", ours, golden)
    worst_abs, worst_rel = max(worst_abs, ma), max(worst_rel, mr)
    l2_all = float(np.linalg.norm(ours.astype(np.float64) - golden) / (np.linalg.norm(golden) + 1e-30))
    o64, g64 = ours.astype(np.float64), golden.astype(np.float64)
    cos_all = float(np.sum(o64 * g64) / (np.linalg.norm(o64) * np.linalg.norm(g64) + 1e-30))

    # ---- padding equivalence: the pipeline's padded (max_length=512) forward
    # must equal the unpadded golden on the real tokens (for n < 512) -----------
    if n < MAX_LEN:
        pad_ids = torch.tensor([hf_trunc + [tok.pad_token_id] * (MAX_LEN - n)], dtype=torch.long)
        pad_mask = torch.tensor([[1] * n + [0] * (MAX_LEN - n)], dtype=torch.long)
        with torch.no_grad():
            out_p = model(pad_ids, attention_mask=pad_mask, output_hidden_states=True, use_cache=False)
        golden_p = np.concatenate([out_p.hidden_states[k][0, :n].float().cpu().numpy() for k in TAPS], axis=-1)
        diff_report("padded-vs-unp", golden_p, golden)
        del out_p

    # ---- empirical tap-index diagnostics ---------------------------------------
    # Which golden hidden_states index does each engine feature block actually match? Scans all
    # indices 0..36 (aggregate l2 over all tokens) - the minimum identifies the index the engine
    # taps; neighbours +-1 differ by one layer's residual delta, so the margin is visible.
    if diag:
        print("--- diag: engine block i (row-major) vs ALL golden hidden_states indices ---")
        for i in range(3):
            blk = ours[:, i * HIDDEN:(i + 1) * HIDDEN]
            l2s = [float(np.linalg.norm(blk - hs[k]) / (np.linalg.norm(hs[k]) + 1e-30))
                   for k in range(len(hs))]
            top = np.argsort(l2s)[:4]
            print(f"engine block {i} (tap hs[{TAPS[i]}]): best = hs[{top[0]}] (l2_rel={l2s[top[0]]:.6f}); "
                  f"next: " + ", ".join(f"hs[{k}]={l2s[k]:.4f}" for k in top[1:]))
        # consecutive-layer deltas at the taps: how separable the indices are at all
        print("--- diag: consecutive-index deltas (separability of the tap indices) ---")
        for k in (8, 9, 17, 18, 26, 27):
            if k + 1 < len(hs):
                d = float(np.linalg.norm(hs[k] - hs[k + 1]) / (np.linalg.norm(hs[k + 1]) + 1e-30))
                print(f"  l2_rel(hs[{k}], hs[{k+1}]) = {d:.6f}")

    strict = "PASS" if worst_rel < 1e-2 else "FAIL"
    agg = (l2_all < 1e-2) and (cos_all > 0.999) and (worst_abs / gmax < 1e-2)
    print(f"elementwise: max_abs={worst_abs:.6f} max_rel={worst_rel:.6f} (strict < 1e-2): {strict}")
    print(f"aggregate bf16-parity: l2_rel={l2_all:.6f} (< 1e-2) cos={cos_all:.9f} (> 0.999) "
          f"max_abs/max|golden|={worst_abs / gmax:.6f} (< 1e-2): {'PASS' if agg else 'FAIL'}")
    if strict == "FAIL" and agg:
        print("note: element-wise max_rel is the cancellation-tail bf16 floor (golden-vs-golden "
              "padded-vs-unpadded itself reaches max_rel 20-40); aggregate parity holds - see "
              ".notes/flux2_txt_semantics.md")
    return 0 if agg else 1


if __name__ == "__main__":
    sys.exit(main())
