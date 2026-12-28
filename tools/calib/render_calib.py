#!/usr/bin/env python3
"""Render universal model-agnostic calib JSONL(.gz) into [n_seqs, seq_len] .pt for any faf model.

Supports all three faf model families out of the box:
  - qwen4      : Qwen4-35B-A3B (`tokenizer.json` + `chat_template.jinja`)
  - flash-next : Qwen 3.8-Flash-Next (`tokenizer.json` + `chat_template.jinja`)
  - mistral5   : Mistral 5 Nano (`tekken.json`, pure-Python Tekken v15 + native chat renderer; `--jinja` not required)

Profiles:
  - v31 (default, 256 x 4096 = 1,048,576 tok):
      agentic_multiturn_tools=44, code_instruct=42, math_stem_think=34, en_prose=56,
      russian=16, russian_doc=4, chinese=8, multilingual=22, dialogue=14, raw_structured=16
  - v3 (legacy 256 x 4096):
      agentic_multiturn_tools=44, code_instruct=42, math_stem_think=34, en_prose=56,
      russian=32, multilingual=18, dialogue=14, raw_structured=16

Packing & balance:
  - packing="contiguous_first" for long-doc domains (en_prose, raw_structured, russian_doc, chinese, multilingual):
      docs >= seq_len slice directly into contiguous [0:seq_len] windows with ZERO EOT inside
      (multilingual caps docs at target//2 round-robin across sources so aya_dataset fills the rest)
  - Stratified deterministic shuffle so [0:N//2] and [N//2:N] have IDENTICAL domain proportions
  - Hard sanity gates for special tokens and zero-EOT chunk count
"""
import argparse
import base64
import gzip
import hashlib
import heapq
import json
import os
import random
import re
import sys
import unicodedata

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


# ---------------------------------------------------------------------------
# Pure-Python Tekken v15 tokenizer (matches serve/tokenizer.cpp semantics)
# ---------------------------------------------------------------------------

def _pretokenize_tekken(text: str):
    n = len(text)
    if n == 0:
        return []
    cats = [unicodedata.category(ch) for ch in text]
    is_l = [c[0] == "L" for c in cats]
    is_n = [c[0] == "N" for c in cats]
    is_m = [c[0] == "M" for c in cats]
    is_lo = [c == "Ll" for c in cats]
    is_ut = [c in ("Lu", "Lt") for c in cats]
    is_ws = [ch.isspace() for ch in text]
    is_nl = [ch in ("\r", "\n") for ch in text]
    is_up = [(is_l[k] and not is_lo[k]) or is_m[k] for k in range(n)]
    is_lw = [(is_l[k] and not is_ut[k]) or is_m[k] for k in range(n)]
    is_pu = [not is_ws[k] and not is_l[k] and not is_n[k] for k in range(n)]

    out = []
    i = 0
    while i < n:
        end = i
        # 1: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
        for use_prefix in (1, 0):
            if end != i:
                break
            p = i
            if use_prefix:
                if is_nl[p] or is_l[p] or is_n[p]:
                    continue
                p += 1
            if p >= n:
                continue
            q = p
            while q < n and is_up[q]:
                q += 1
            r = q
            while r < n and is_lw[r]:
                r += 1
            if r > q:
                end = r
                break
            for k in range(q, p, -1):
                if is_lw[k - 1]:
                    end = k
                    break
        # 2: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
        if end == i:
            for use_prefix in (1, 0):
                p = i
                if use_prefix:
                    if is_nl[p] or is_l[p] or is_n[p]:
                        continue
                    p += 1
                if p >= n:
                    continue
                q = p
                while q < n and is_up[q]:
                    q += 1
                if q > p:
                    r = q
                    while r < n and is_lw[r]:
                        r += 1
                    end = r
                    break
        # 3: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}
        if end == i and is_n[i]:
            j = i + 1
            while j < n and is_n[j]:
                j += 1
            rem = (j - i) % 3
            end = i + (rem if rem != 0 else 3)
        # 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
        if end == i and (is_pu[i] or (text[i] == " " and i + 1 < n and is_pu[i + 1])):
            j = i + (1 if text[i] == " " else 0)
            while j < n and is_pu[j]:
                j += 1
            while j < n and text[j] in ("\r", "\n", "/"):
                j += 1
            end = j
        # 5, 6, 7: \s*[\r\n]+|\s+(?!\S)|\s+
        if end == i and is_ws[i]:
            j = i
            last_nl_end = i
            while j < n and is_ws[j]:
                if is_nl[j]:
                    last_nl_end = j + 1
                j += 1
            if last_nl_end > i:
                end = last_nl_end
            elif j < n and j - i > 1:
                end = j - 1
            else:
                end = j
        if end <= i:
            end = i + 1
        out.append(text[i:end])
        i = end
    return out


class TekkenTokenizer:
    """Zero-dependency Tekken v15 BPE tokenizer matching serve/tokenizer.cpp."""

    def __init__(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            root = json.load(f)
        cfg = root["config"]
        self.n_vocab = int(cfg["default_vocab_size"])
        self.n_special = int(cfg["default_num_special_tokens"])
        self.special_by_str = {}
        self.by_bytes = {}
        self.byte_id = [-1] * 256
        self._cache = {}

        for st in root["special_tokens"]:
            tid = int(st["rank"])
            tstr = st["token_str"]
            if 0 <= tid < self.n_special:
                self.special_by_str[tstr] = tid

        for ve in root["vocab"]:
            tid = self.n_special + int(ve["rank"])
            if 0 <= tid < self.n_vocab:
                raw = base64.b64decode(ve["token_bytes"])
                self.by_bytes[raw] = tid
                if len(raw) == 1:
                    self.byte_id[raw[0]] = tid

        assert all(b >= 0 for b in self.byte_id), "Tekken: missing single-byte token"

    def special_id(self, token_str: str) -> int:
        if token_str not in self.special_by_str:
            raise KeyError(f"Tekken special token not found: {token_str!r}")
        return self.special_by_str[token_str]

    def _bpe_piece(self, piece_bytes: bytes):
        n = len(piece_bytes)
        if n == 0:
            return ()
        if n == 1:
            return (self.byte_id[piece_bytes[0]],)
        whole = self.by_bytes.get(piece_bytes)
        if whole is not None:
            return (whole,)
        cached = self._cache.get(piece_bytes)
        if cached is not None:
            return cached

        off = list(range(n))
        ln = [1] * n
        ids = [self.byte_id[b] for b in piece_bytes]
        prev_i = [i - 1 for i in range(n)]
        next_i = [i + 1 if i + 1 < n else -1 for i in range(n)]
        alive = [True] * n
        pq = []
        by_bytes = self.by_bytes

        def push(a: int):
            b = next_i[a]
            if b < 0:
                return
            la, lb = ln[a], ln[b]
            merged = piece_bytes[off[a]:off[a] + la + lb]
            mid = by_bytes.get(merged)
            if mid is not None:
                heapq.heappush(pq, (mid, a, b, la, lb))

        for i in range(n - 1):
            push(i)
        while pq:
            mid, a, b, la, lb = heapq.heappop(pq)
            if not alive[a] or not alive[b] or next_i[a] != b or ln[a] != la or ln[b] != lb:
                continue
            ln[a] = la + lb
            ids[a] = mid
            nb = next_i[b]
            next_i[a] = nb
            if nb >= 0:
                prev_i[nb] = a
            alive[b] = False
            if prev_i[a] >= 0:
                push(prev_i[a])
            push(a)

        res = []
        k = 0
        while k >= 0:
            res.append(ids[k])
            k = next_i[k]
        tup = tuple(res)
        if len(self._cache) < 200000:
            self._cache[piece_bytes] = tup
        return tup

    def encode_plain(self, text: str):
        out = []
        for piece in _pretokenize_tekken(text):
            out.extend(self._bpe_piece(piece.encode("utf-8")))
        return out

    def encode(self, text: str):
        # Fast path for single special token lookup or plain docs
        if text in self.special_by_str:
            return [self.special_by_str[text]]
        return self.encode_plain(text)


def _strip_strict(obj):
    if isinstance(obj, dict):
        return {k: v for k, v in obj.items() if k != "strict"}
    return obj


def _dump_py(val):
    if isinstance(val, dict):
        items = ", ".join(f"{json.dumps(k, ensure_ascii=False)}: {_dump_py(v)}" for k, v in val.items())
        return "{" + items + "}"
    if isinstance(val, list):
        return "[" + ", ".join(_dump_py(v) for v in val) + "]"
    if isinstance(val, bool):
        return "True" if val else "False"
    if val is None:
        return "None"
    return json.dumps(val, ensure_ascii=False)


def _dump_mistral5_tools(tools):
    cleaned = []
    for t in tools:
        if isinstance(t, dict):
            tc = {}
            for k, v in t.items():
                tc[k] = _strip_strict(v) if k == "function" else v
            cleaned.append(tc)
        else:
            cleaned.append(t)
    return _dump_py(cleaned)


def render_chat_mistral5_segments(messages, tools=None, effort="high"):
    """Mirrors serve/chat_template.cpp render_chat_mistral5, returning [(is_special, text), ...]."""
    segs = [("s", "<s>")]
    start = 0
    while start < len(messages) and messages[start].get("role") in ("developer", "system"):
        c = str(messages[start].get("content") or "")
        if c:
            segs.extend([("s", "[SYSTEM_PROMPT]"), ("p", c), ("s", "[/SYSTEM_PROMPT]")])
        start += 1

    emitted_prefix = False

    def emit_prefix():
        nonlocal emitted_prefix
        if emitted_prefix:
            return
        emitted_prefix = True
        if tools:
            segs.extend([("s", "[AVAILABLE_TOOLS]"), ("p", _dump_mistral5_tools(tools)), ("s", "[/AVAILABLE_TOOLS]")])
        segs.extend([("s", "[MODEL_SETTINGS]"), ("p", json.dumps({"reasoning_effort": effort})), ("s", "[/MODEL_SETTINGS]")])

    pending_ids = []
    k = start
    while k < len(messages):
        m = messages[k]
        role = m.get("role")
        if role in ("developer", "system"):
            pending_ids = []
            c = str(m.get("content") or "")
            if c:
                segs.extend([("s", "[SYSTEM_PROMPT]"), ("p", c), ("s", "[/SYSTEM_PROMPT]")])
        elif role == "user":
            pending_ids = []
            emit_prefix()
            segs.append(("s", "[INST]"))
            parts = []
            while k < len(messages) and messages[k].get("role") == "user":
                c = str(messages[k].get("content") or "")
                if c:
                    parts.append(c)
                k += 1
            k -= 1
            if parts:
                segs.append(("p", "\n\n".join(parts)))
            segs.append(("s", "[/INST]"))
        elif role == "assistant":
            rc = str(m.get("reasoning_content") or "")
            if rc:
                segs.extend([("s", "[THINK]"), ("p", rc), ("s", "[/THINK]")])
            c = str(m.get("content") or "")
            if c:
                segs.append(("p", c))
            for tc in (m.get("tool_calls") or []):
                pending_ids.append(str(tc.get("id") or ""))
                fn = tc.get("function") or {}
                name = str(fn.get("name") or "")
                argv = fn.get("arguments")
                if isinstance(argv, dict):
                    args_str = _dump_py(argv)
                elif isinstance(argv, str) and argv:
                    try:
                        parsed = json.loads(argv)
                        args_str = _dump_py(parsed) if isinstance(parsed, dict) else argv
                    except Exception:
                        args_str = argv
                else:
                    args_str = "{}"
                segs.extend([("s", "[TOOL_CALLS]"), ("p", name), ("s", "[ARGS]"), ("p", args_str)])
            segs.append(("s", "</s>"))
        elif role == "tool":
            run_end = k
            while run_end < len(messages) and messages[run_end].get("role") == "tool":
                run_end += 1
            run = messages[k:run_end]
            order = list(range(len(run)))
            if pending_ids and len(pending_ids) == len(run):
                by_id = {}
                for idx, tm in enumerate(run):
                    cid = str(tm.get("tool_call_id") or "")
                    if not cid or cid in by_id:
                        by_id = {}
                        break
                    by_id[cid] = idx
                if by_id and all(pid in by_id for pid in pending_ids):
                    order = [by_id[pid] for pid in pending_ids]
            pending_ids = []
            for idx in order:
                c = str(run[idx].get("content") or "")
                segs.extend([("s", "[TOOL_RESULTS]"), ("p", c), ("s", "[/TOOL_RESULTS]")])
            k = run_end - 1
        k += 1

    emit_prefix()
    return segs


# ---------------------------------------------------------------------------
# Qwen Jinja renderer (qwen4 / flash-next)
# ---------------------------------------------------------------------------

def make_jinja_renderer(jinja_path: str):
    import jinja2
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


def _encode_item(tok, item, is_mistral5: bool):
    if is_mistral5:
        if isinstance(item, str):
            return tok.encode_plain(item)
        ids = []
        for kind, val in item:
            if kind == "s":
                ids.append(tok.special_id(val))
            elif val:
                ids.extend(tok.encode_plain(val))
        return ids
    return tok.encode(item)


def pack_domain_seqs(tok, items, target: int, seq_len: int, eot_ids: list, contiguous_first: bool,
                     is_mistral5: bool = False, max_doc_seqs: int | None = None):
    """items: list of (kind, source, rendered_text_or_segments). Returns (seqs, leftover_ids)."""
    seqs = []
    short_buf = []
    if contiguous_first:
        doc_cap = target if max_doc_seqs is None else min(target, max_doc_seqs)
        by_src_long = {}
        short_items = []
        for kind, src, payload in items:
            ids = _encode_item(tok, payload, is_mistral5)
            if kind == "doc" and len(ids) >= seq_len:
                by_src_long.setdefault(src, []).append(ids)
            else:
                short_items.append(ids)
        src_keys = list(by_src_long.keys())
        src_ptrs = {s: [0, 0] for s in src_keys}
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
        for ids in short_items:
            short_buf.extend(ids)
            short_buf.extend(eot_ids)
            while len(short_buf) >= seq_len and len(seqs) < target:
                seqs.append(short_buf[:seq_len])
                short_buf = short_buf[seq_len:]
            if len(seqs) >= target:
                return seqs, short_buf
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
        for _, _, payload in items:
            short_buf.extend(_encode_item(tok, payload, is_mistral5))
            short_buf.extend(eot_ids)
            while len(short_buf) >= seq_len and len(seqs) < target:
                seqs.append(short_buf[:seq_len])
                short_buf = short_buf[seq_len:]
            if len(seqs) >= target:
                return seqs, short_buf
    return seqs, short_buf


def main():
    default_input = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib_1m_v31.jsonl")
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=default_input, help="Path to calib_1m_v31.jsonl(.gz)")
    ap.add_argument("--template", choices=("qwen4", "flash-next", "mistral5"), required=True)
    ap.add_argument("--tokenizer", required=True, help="tokenizer.json (qwen4/flash-next) or tekken.json (mistral5)")
    ap.add_argument("--jinja", default="", help="chat_template.jinja (required for qwen4/flash-next; optional/unused for mistral5)")
    ap.add_argument("--reasoning-effort", default="high", help="Mistral 5 reasoning effort (low/high/max)")
    ap.add_argument("--n-seqs", type=int, default=256)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--profile", choices=("v3", "v31"), default="v31")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-asserts", action="store_true")
    args = ap.parse_args()

    is_m5 = args.template == "mistral5"
    if is_m5:
        tok = TekkenTokenizer(args.tokenizer)
        render_fn = None
        eot_id = tok.special_id("</s>")
        eot_ids = [eot_id]
    else:
        if not args.jinja:
            ap.error("--jinja is required for --template qwen4 / flash-next")
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        sys.path.insert(0, os.path.join(repo_root, "tools"))
        import sim_qwen4moe_quant as q4
        tok = q4.QwenTokenizer(args.tokenizer)
        render_fn = make_jinja_renderer(args.jinja)
        eot_ids = tok.encode("<|endoftext|>")
        assert len(eot_ids) == 1, f"Expected single EOT token, got {eot_ids}"
        eot_id = int(eot_ids[0])

    recs = load_jsonl(args.input)
    print(f"[render] loaded {len(recs)} recs from {args.input} (profile={args.profile}, template={args.template}, n_seqs={args.n_seqs}, seq_len={args.seq_len})", flush=True)

    base_quotas = QUOTAS_256_V31 if args.profile == "v31" else QUOTAS_256
    if args.n_seqs == 256:
        quotas = dict(base_quotas)
    else:
        quotas = {k: max(1, int(round(v * args.n_seqs / 256.0))) for k, v in base_quotas.items()}
        quotas["en_prose"] += args.n_seqs - sum(quotas.values())

    by_domain = {k: [] for k in quotas}
    render_errs = 0
    for r in recs:
        dom = r["domain"]
        if dom not in by_domain:
            continue
        if r["kind"] == "doc":
            payload = r["text"].strip()
        elif is_m5:
            payload = render_chat_mistral5_segments(r["messages"], tools=r.get("tools"), effort=args.reasoning_effort)
        else:
            try:
                payload = render_fn(r["messages"], tools=r.get("tools"))
            except Exception as e:
                render_errs += 1
                if render_errs <= 3:
                    print(f"  [warn] skipping bad chat rec ({r.get('source')}): {e}", flush=True)
                continue
        by_domain[dom].append((r["kind"], r.get("source", ""), payload))
    if render_errs:
        print(f"  [note] skipped {render_errs} records due to jinja render errors", flush=True)

    dom_seqs = {}
    dom_actual = {}
    for dom, target in quotas.items():
        cf = dom in CONTIGUOUS_FIRST_DOMAINS
        doc_cap = (target // 2) if (dom == "multilingual" and cf) else None
        seqs, _ = pack_domain_seqs(
            tok, by_domain[dom], target, args.seq_len, eot_ids,
            contiguous_first=cf, is_mistral5=is_m5, max_doc_seqs=doc_cap,
        )
        dom_seqs[dom] = seqs
        dom_actual[dom] = len(seqs)
        zero_eot = sum(1 for s in seqs if eot_id not in s)
        print(f"  domain {dom:26s}: {len(seqs):3d}/{target:3d} seqs  (zero-EOT={zero_eot:2d}, contiguous_first={cf})", flush=True)
        if not args.no_asserts:
            assert len(seqs) == target, f"Domain {dom} underfilled: {len(seqs)}/{target}"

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
        if len(seqs) % 2 == 1:
            half_0.append(seqs[-1])
    rng.shuffle(half_0)
    rng.shuffle(half_1)
    all_seqs = half_0 + half_1
    assert len(all_seqs) == args.n_seqs, f"Got {len(all_seqs)}/{args.n_seqs}"

    ids = torch.tensor(all_seqs, dtype=torch.long)
    sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()[:16]

    flat = ids.reshape(-1)
    zero_eot_total = sum(1 for s in all_seqs if eot_id not in s)
    print(f"\n[audit] {tuple(ids.shape)} ({ids.numel()} tok), sha={sha}, half_counts={half_counts}")
    print(f"  zero-EOT chunks  : {zero_eot_total} / {args.n_seqs}")

    if is_m5:
        checks = ["<s>", "</s>", "[INST]", "[/INST]", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]"]
        counts = {}
        for tok_s in checks:
            tid = tok.special_id(tok_s)
            cnt = int((flat == tid).sum().item())
            counts[tok_s] = cnt
            print(f"  {tok_s:16s} ({tid:3d}): {cnt:6d} ({100*cnt/flat.numel():.4f}%)")
        if not args.no_asserts and args.n_seqs == 256:
            assert zero_eot_total >= 44, f"zero_eot_total {zero_eot_total} < 44"
            assert abs(counts["[THINK]"] - counts["[/THINK]"]) <= 3, f"[THINK]={counts['[THINK]']} vs [/THINK]={counts['[/THINK]']}"
            assert counts["[/THINK]"] >= 150, f"[/THINK]={counts['[/THINK]']} too low"
            assert counts["</s>"] >= 1500, f"</s>={counts['</s>']} too low"
            assert counts["[INST]"] == counts["[/INST]"] or abs(counts["[INST]"] - counts["[/INST]"]) <= 3
            assert counts["[TOOL_RESULTS]"] == counts["[/TOOL_RESULTS]"] or abs(counts["[TOOL_RESULTS]"] - counts["[/TOOL_RESULTS]"]) <= 3
            assert counts["[TOOL_CALLS]"] >= 100, f"[TOOL_CALLS]={counts['[TOOL_CALLS]']} too low"
    else:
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
