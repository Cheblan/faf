#!/usr/bin/env python3
# Definitive Gemma4 TE reference probe for the engine parity investigation.
#
# Runs the LTX-2.5 text encoder (Gemma4UnifiedForConditionalGeneration) three ways and dumps the
# packed per-layer hidden states so we can answer, with data instead of theory:
#   1. PADDED  : the exact golden path (left-pad the fox prompt to max_seq, attention_mask) ->
#                must reproduce ltx2_txt_gold/prompt_embeds.bin (sanity: our env == golden env).
#   2. UNPADDED: the 11 real token ids, no padding, all-ones mask -> the engine's Ltx2Txt::forward
#                runs exactly this. Compare against the golden tail to test the parity tool's
#                "RoPE attention is relative, so unpadded == padded-tail" claim.
#   3. Also records, for layer 47: the raw layer output vs norm(layer output), and the final-norm
#      weight stats, to pin down what the golden's hidden[48] actually is.
#
# Usage (bert): /home/bert/faf-work/ltx25venv/bin/python3 tools/ref_gemma4_te_probe.py \
#     --model-dir /home/bert/models/LTX-2.5-Diffusers --out /home/bert/faf-work/ref_te_probe \
#     --ids /home/bert/faf-work/tok_parity_real.bin --gold /home/bert/faf-work/ltx2_txt_gold/prompt_embeds.bin
#
# Outputs in --out:
#   padded_pe.bin        fp32 [1, max_seq, 188160]   (the golden-path packed hidden states)
#   unpadded_pe.bin      fp32 [1, n_real, 188160]    (the engine-comparable packed hidden states)
#   unpadded_hs{l}.bin   fp32 [1, n_real, 3840]      per-layer (l = 0..48) for stage-by-stage diffs
#   report.txt           the comparisons below

import argparse
import json
import os

import numpy as np
import torch

torch.set_num_threads(32)


def pack(hidden_states):
    # mirrors pipeline: torch.stack(hidden_states, dim=-1).flatten(2, 3) -> [B, seq, 3840*49]
    return torch.stack(hidden_states, dim=-1).flatten(2, 3)


def l2cos(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    se = np.sum((a - b) ** 2)
    sg2 = np.sum(b * b)
    dot = np.sum(a * b)
    ne = np.sum(a * a)
    l2 = np.sqrt(se / max(sg2, 1e-30))
    cos = dot / np.sqrt(max(ne * sg2, 1e-30))
    return l2, cos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", required=True, help="int32 [n_real] real (unpadded) token ids")
    ap.add_argument("--gold", required=True, help="golden prompt_embeds.bin fp32 [1, max_seq, 188160]")
    ap.add_argument("--prompt", default="A red fox walking through snow at dusk, cinematic.")
    ap.add_argument("--max-seq", type=int, default=256)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rep = open(os.path.join(args.out, "report.txt"), "w")

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        rep.write(s + "\n")
        rep.flush()

    from transformers import AutoTokenizer, Gemma4UnifiedForConditionalGeneration

    te_dir = os.path.join(args.model_dir, "text_encoder")
    tok_dir = os.path.join(args.model_dir, "tokenizer")
    log("loading TE from", te_dir)
    model = Gemma4UnifiedForConditionalGeneration.from_pretrained(te_dir, torch_dtype=torch.bfloat16)
    model.eval()
    tok = AutoTokenizer.from_pretrained(tok_dir)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    log("pad_token", tok.pad_token, "id", tok.pad_token_id, "eos id", tok.eos_token_id)

    real_ids = np.fromfile(args.ids, dtype=np.int32)
    n_real = int(real_ids.size)
    log("real ids:", n_real, real_ids.tolist())

    gold = np.fromfile(args.gold, dtype=np.float32).reshape(1, args.max_seq, -1)
    log("gold", gold.shape)

    # ---- 1. PADDED run (the golden path) ----
    text_inputs = tok(args.prompt, padding="max_length", max_length=args.max_seq, truncation=True,
                      add_special_tokens=True, return_tensors="pt")
    pad_ids = text_inputs.input_ids
    pad_mask = text_inputs.attention_mask
    log("padded input_ids shape", tuple(pad_ids.shape), "mask sum", int(pad_mask.sum()))
    with torch.no_grad():
        out_p = model(input_ids=pad_ids, attention_mask=pad_mask, output_hidden_states=True)
    pe_p = pack(out_p.hidden_states).float().cpu().numpy()
    pe_p.tofile(os.path.join(args.out, "padded_pe.bin"))
    log("padded hidden_states:", len(out_p.hidden_states), "each", tuple(out_p.hidden_states[0].shape))

    # sanity: does our padded run reproduce the golden?
    l2, cos = l2cos(pe_p, gold)
    log("SANITY padded-vs-golden: l2_rel=%.6f cos=%.6f" % (l2, cos))

    # ---- 2. UNPADDED run (what the engine computes) ----
    ids_t = torch.tensor(real_ids, dtype=torch.long).unsqueeze(0)
    ones = torch.ones(1, n_real, dtype=torch.long)
    with torch.no_grad():
        out_u = model(input_ids=ids_t, attention_mask=ones, output_hidden_states=True)
    hs_u = out_u.hidden_states
    pe_u = pack(hs_u).float().cpu().numpy()
    pe_u.tofile(os.path.join(args.out, "unpadded_pe.bin"))
    for l, h in enumerate(hs_u):
        h.float().cpu().numpy().tofile(os.path.join(args.out, "unpadded_hs%d.bin" % l))

    # equivalence: unpadded real tokens vs golden tail
    gold_tail = gold[:, args.max_seq - n_real:, :]
    l2, cos = l2cos(pe_u, gold_tail)
    log("EQUIV unpadded-vs-golden-tail: l2_rel=%.6f cos=%.6f" % (l2, cos))

    # per-hidden-state equivalence (the parity tool's gate)
    H = pe_u.shape[2] // 49
    worst = (0, -1, 1.0)
    nfail = 0
    for l in range(49):
        e = pe_u[0, :, :].reshape(n_real, H, 49)[:, :, l].ravel()
        g = gold_tail[0].reshape(n_real, H, 49)[:, :, l].ravel()
        l2, cos = l2cos(e, g)
        if l2 > worst[0]:
            worst = (l2, l, cos)
        if not (l2 < 1e-2 and cos > 0.999):
            nfail += 1
            if l <= 3 or l >= 46 or l in (5, 11):
                log("  unpadded-vs-gold hidden[%2d] l2_rel=%.6f cos=%.6f FAIL" % (l, l2, cos))
    log("EQUIV per-layer: worst l=%d l2_rel=%.6f cos=%.6f, fails=%d/49" % (worst[1], worst[0], worst[2], nfail))

    # ---- 3. what is hidden[48]? raw layer-47 out vs norm(layer-47 out) ----
    txt = model.model.language_model
    with torch.no_grad():
        emb = txt.embed_tokens(ids_t)
        log("embed[0,0,:4] (pre-scale)", emb[0, 0, :4].float().cpu().numpy().tolist())
    last_raw = hs_u[48]                      # recorded layer-47 output (after layer_scalar)
    last_norm = txt.norm(last_raw)           # the model's final RMSNorm applied to it
    # golden hidden[48] for the last real token: [188160] -> reshape (H,49) -> [:,48]
    g48 = gold_tail[0, -1, :].reshape(H, 49)[:, 48].numpy()  # [H]
    for name, cand in (("raw_layer47", last_raw[0, -1].float().cpu().numpy()),
                       ("norm_layer47", last_norm[0, -1].float().cpu().numpy())):
        l2, cos = l2cos(cand, g48)
        log("golden hidden[48] vs %s: l2_rel=%.6f cos=%.6f" % (name, l2, cos))
    nw = txt.norm.weight.float().cpu().numpy()
    log("final norm weight: mean=%.3f max=%.3f min=%.3f" % (nw.mean(), nw.max(), nw.min()))

    log("DONE")
    rep.close()


if __name__ == "__main__":
    main()
