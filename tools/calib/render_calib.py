#!/usr/bin/env python3
"""Render universal model-agnostic calib JSONL(.gz) into [n_seqs, seq_len] .pt for any faf model.

Supports v3 1M (256 x 4096 = 1,048,576 tok):
  - Fixed 256-chunk quotas:
      agentic_multiturn_tools=44, code_instruct=42, math_stem_think=34, en_prose=56,
      russian=32, multilingual=18, dialogue=14, raw_structured=16
  - packing="contiguous_first" for kind=="doc" (en_prose, raw_structured):
      docs >= seq_len slice directly into contiguous [0:seq_len] windows with ZERO <|endoftext|> inside
  - Stratified deterministic shuffle so [0:128] and [128:256] have IDENTICAL domain proportions
      (ids[:128] is a ready balanced 512K slice)
  - Hard sanity gates for Qwen4 / FlashNext special tokens and zero-EOT chunk count
"""
import argparse
import gzip
import hashlib
import json
import os
import random
import re
import sys

import jinja2
import torch

QUOTAS_256 = {
    "agentic_multiturn_tools": 44,
    "code_instruct":           42,
    "math_stem_think":         34,
    "en_prose":                56,
    "russian":                 32,
    "multilingual":            18,
    "dialogue":                14,
    "raw_structured":          16,
}
QUOTAS_256_V31 = {
    "agentic_multiturn_tools": 44,
    "code_instruct":           42,
    "math_stem_think":         34,
    "en_prose":                56,
    "russian":                 16,  # chat (GrandMaster-PRO-MAX)
    "russian_doc":              4,  # zero-EOT prose (finepdfs-edu:rus_Cyrl); total RU = 20 (7.8%)
    "chinese":                  8,  # zero-EOT prose (finepdfs-edu:cmn_Hani); 32,768 tok (3.1%)
    "multilingual":            22,  # deu/fra/jpn/spa/kor zero-EOT + aya_dataset chat (8.6%)
    "dialogue":                14,
    "raw_structured":          16,
}
assert sum(QUOTAS_256_V31.values()) == 256
CONTIGUOUS_FIRST_DOMAINS = {"en_prose", "raw_structured", "russian_doc", "chinese", "multilingual"}


def load_jsonl(path: str):
    opener = gzip.open if path.endswith(".gz") else open
    recs = []
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


def make_jinja_renderer(jinja_path: str):
    src = open(jinja_path, "r", encoding="utf-8").read()
    src = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", src)
    env = jinja2.Environment(
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=["jinja2.ext.do", "jinja2.ext.loopcontrols"],
    )
    env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
    env.filters["tojson"] = lambda val, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
        val, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys
    )
    tmpl = env.from_string(src)

    def render(messages, tools=None, add_generation_prompt=False):
        kwargs = {
            "messages": messages,
            "add_generation_prompt": add_generation_prompt,
            "bos_token": "",
            "eos_token": "<|im_end|>",
        }
        if tools:
            kwargs["tools"] = tools
        return tmpl.render(**kwargs)

    return render


def pack_domain_seqs(tok, items, target: int, seq_len: int, eot_ids: list, contiguous_first: bool, max_doc_seqs: int | None = None):
    """items: list of (kind, source, rendered_text). Returns (seqs, leftover_ids)."""
    seqs = []
    short_buf = []
    if contiguous_first:
        doc_cap = target if max_doc_seqs is None else min(target, max_doc_seqs)
        # Group long docs by source and slice round-robin so no single language starves the others.
        by_src_long = {}
        short_items = []
        for kind, src, txt in items:
            ids = tok.encode(txt)
            if kind == "doc" and len(ids) >= seq_len:
                by_src_long.setdefault(src, []).append(ids)
            else:
                short_items.append(ids)
        src_keys = list(by_src_long.keys())
        src_ptrs = {s: [0, 0] for s in src_keys}  # [doc_idx, tok_pos]
        while len(seqs) < doc_cap and src_keys:
            progressed = False
            for s in src_keys:
                if len(seqs) >= doc_cap:
                    break
                docs = by_src_long[s]
                di, pos = src_ptrs[s]
                while di < len(docs) and pos + seq_len > len(docs[di]):
                    di += 1
                    pos = 0
                if di < len(docs):
                    seqs.append(docs[di][pos:pos + seq_len])
                    src_ptrs[s] = [di, pos + seq_len]
                    progressed = True
            if not progressed:
                break
        # Second pass: pack remaining chat/short items (e.g. aya_dataset) with EOT separators
        for ids in short_items:
            short_buf.extend(ids)
            short_buf.extend(eot_ids)
            while len(short_buf) >= seq_len and len(seqs) < target:
                seqs.append(short_buf[:seq_len])
                short_buf = short_buf[seq_len:]
            if len(seqs) >= target:
                return seqs, short_buf
        # Fallback: if still short of target, use leftovers from long docs
        for s in src_keys:
            docs = by_src_long[s]
            di, pos = src_ptrs[s]
            while di < len(docs) and len(seqs) < target:
                short_buf.extend(docs[di][pos:])
                short_buf.extend(eot_ids)
                di += 1
                pos = 0
                while len(short_buf) >= seq_len and len(seqs) < target:
                    seqs.append(short_buf[:seq_len])
                    short_buf = short_buf[seq_len:]
    else:
        for _, _, txt in items:
            short_buf.extend(tok.encode(txt))
            short_buf.extend(eot_ids)
            while len(short_buf) >= seq_len and len(seqs) < target:
                seqs.append(short_buf[:seq_len])
                short_buf = short_buf[seq_len:]
            if len(seqs) >= target:
                return seqs, short_buf
    return seqs, short_buf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--template", choices=("qwen4", "flash-next", "mistral5"), required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--jinja", required=True)
    ap.add_argument("--n-seqs", type=int, default=256)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--profile", choices=("v3", "v31"), default="v31")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-asserts", action="store_true")
    args = ap.parse_args()

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    sys.path.insert(0, os.path.join(repo_root, "tools"))
    import sim_qwen4moe_quant as q4
    tok = q4.QwenTokenizer(args.tokenizer)
    render_fn = make_jinja_renderer(args.jinja)

    recs = load_jsonl(args.input)
    print(f"[render] loaded {len(recs)} recs from {args.input} (profile={args.profile}, template={args.template}, n_seqs={args.n_seqs}, seq_len={args.seq_len})", flush=True)

    base_quotas = QUOTAS_256_V31 if args.profile == "v31" else QUOTAS_256
    # Scale quotas proportionally if n_seqs != 256
    if args.n_seqs == 256:
        quotas = dict(base_quotas)
    else:
        quotas = {k: max(1, int(round(v * args.n_seqs / 256.0))) for k, v in base_quotas.items()}
        quotas["en_prose"] += args.n_seqs - sum(quotas.values())

    eot_token = "<|endoftext|>" if args.template in ("qwen4", "flash-next") else "</s>"
    eot_ids = tok.encode(eot_token)
    assert len(eot_ids) == 1, f"Expected single EOT token for {eot_token!r}, got {eot_ids}"
    eot_id = int(eot_ids[0])

    # Render strictly through native chat_template.jinja (ZERO fallback!)
    by_domain = {k: [] for k in quotas}
    render_errs = 0
    for r in recs:
        dom = r["domain"]
        if dom not in by_domain:
            continue
        if r["kind"] == "doc":
            txt = r["text"].strip()
        else:
            try:
                txt = render_fn(r["messages"], tools=r.get("tools"))
            except Exception as e:
                render_errs += 1
                if render_errs <= 3:
                    print(f"  [warn] skipping bad chat rec ({r.get('source')}): {e}", flush=True)
                continue
        by_domain[dom].append((r["kind"], r.get("source", ""), txt))
    if render_errs:
        print(f"  [note] skipped {render_errs} records due to jinja render errors", flush=True)

    # Pack each domain; contiguous_first for long-doc domains!
    dom_seqs = {}
    dom_actual = {}
    for dom, target in quotas.items():
        cf = dom in CONTIGUOUS_FIRST_DOMAINS
        doc_cap = (target // 2) if (dom == "multilingual" and cf) else None
        seqs, _ = pack_domain_seqs(tok, by_domain[dom], target, args.seq_len, eot_ids, contiguous_first=cf, max_doc_seqs=doc_cap)
        dom_seqs[dom] = seqs
        dom_actual[dom] = len(seqs)
        zero_eot = sum(1 for s in seqs if eot_id not in s)
        print(f"  domain {dom:26s}: {len(seqs):3d}/{target:3d} seqs  (zero-EOT={zero_eot:2d}, contiguous_first={cf})", flush=True)
        if not args.no_asserts:
            assert len(seqs) == target, f"Domain {dom} underfilled: {len(seqs)}/{target}"

    # Stratified deterministic shuffle: half_0 [0:N//2] and half_1 [N//2:N] get IDENTICAL domain proportions!
    rng = random.Random(args.seed)
    half_0, half_1 = [], []
    half_counts = {}
    for dom in quotas:
        seqs = list(dom_seqs[dom])
        rng.shuffle(seqs)
        h = len(seqs) // 2
        half_0.extend(seqs[:h])
        half_1.extend(seqs[h:h + h])
        half_counts[dom] = h
        # If odd count, drop into half_0 only (not hit for QUOTAS_256 — all even!)
        if len(seqs) % 2 == 1:
            half_0.append(seqs[-1])
    rng.shuffle(half_0)
    rng.shuffle(half_1)
    all_seqs = half_0 + half_1
    assert len(all_seqs) == args.n_seqs, f"Got {len(all_seqs)}/{args.n_seqs}"

    ids = torch.tensor(all_seqs, dtype=torch.long)
    sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()[:16]

    # Sanity gates
    flat = ids.reshape(-1)
    zero_eot_total = sum(1 for s in all_seqs if eot_id not in s)
    print(f"\n[audit] {tuple(ids.shape)} ({ids.numel()} tok), sha={sha}, half_counts={half_counts}")
    print(f"  zero-EOT chunks  : {zero_eot_total} / {args.n_seqs}")

    if args.template in ("qwen4", "flash-next"):
        def tid_of(s: str) -> int:
            enc = tok.encode(s)
            assert len(enc) == 1, f"Expected 1 token for {s!r}, got {enc}"
            return int(enc[0])

        n_thk_o = int((flat == tid_of("<think>")).sum().item())
        n_thk_c = int((flat == tid_of("</think>")).sum().item())
        n_tc_o = int((flat == tid_of("<tool_call>")).sum().item())
        n_tc_c = int((flat == tid_of("</tool_call>")).sum().item())
        n_ims = int((flat == tid_of("<|im_start|>")).sum().item())
        n_ime = int((flat == tid_of("<|im_end|>")).sum().item())
        n_eot = int((flat == eot_id).sum().item())
        print(f"  <think>          ({tid_of('<think>')}): {n_thk_o:6d} ({100*n_thk_o/flat.numel():.4f}%)")
        print(f"  </think>         ({tid_of('</think>')}): {n_thk_c:6d} ({100*n_thk_c/flat.numel():.4f}%)  diff={abs(n_thk_o-n_thk_c)}")
        print(f"  <tool_call>      ({tid_of('<tool_call>')}): {n_tc_o:6d} ({100*n_tc_o/flat.numel():.4f}%)")
        print(f"  </tool_call>     ({tid_of('</tool_call>')}): {n_tc_c:6d} ({100*n_tc_c/flat.numel():.4f}%)")
        print(f"  <|im_start|>     ({tid_of('<|im_start|>')}): {n_ims:6d} ({100*n_ims/flat.numel():.4f}%)")
        print(f"  <|im_end|>       ({tid_of('<|im_end|>')}): {n_ime:6d} ({100*n_ime/flat.numel():.4f}%)")
        print(f"  <|endoftext|>    ({eot_id}): {n_eot:6d} ({100*n_eot/flat.numel():.4f}%)")
        if args.template == "flash-next":
            n_tr_o = int((flat == tid_of("<tool_response>")).sum().item())
            n_tr_c = int((flat == tid_of("</tool_response>")).sum().item())
            print(f"  <tool_response>  ({tid_of('<tool_response>')}): {n_tr_o:6d} ({100*n_tr_o/flat.numel():.4f}%)")
            print(f"  </tool_response> ({tid_of('</tool_response>')}): {n_tr_c:6d} ({100*n_tr_c/flat.numel():.4f}%)")
        if args.template == "qwen4":
            tool_hdr_cnt = sum(t.count("<|im_start|>tool\n") for _, _, t in by_domain["agentic_multiturn_tools"])
            print(f"  native qwen4 `<|im_start|>tool` turns available: {tool_hdr_cnt}")

        if not args.no_asserts and args.n_seqs == 256:
            assert zero_eot_total >= 44, f"zero_eot_total {zero_eot_total} < 44"
            assert abs(n_thk_o - n_thk_c) <= 3, f"<think>={n_thk_o} vs </think>={n_thk_c} diff > 3"
            assert n_thk_c >= 900, f"</think>={n_thk_c} too low"
            assert n_ime >= 2500, f"<|im_end|>={n_ime} too low"
            if args.template == "qwen4":
                assert tool_hdr_cnt >= 100, f"Too few `<|im_start|>tool` turns: {tool_hdr_cnt}"
            else:
                assert n_tr_o >= 100, f"<tool_response>={n_tr_o} too low"

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({
        "ids": ids,
        "domains": dom_actual,
        "half_counts": half_counts,
        "zero_eot_chunks": zero_eot_total,
        "template": args.template,
        "seq_len": args.seq_len,
        "n_seqs": args.n_seqs,
        "seed": args.seed,
        "sha": sha,
    }, args.out)
    print(f"[DONE] saved {args.out}")


if __name__ == "__main__":
    main()
