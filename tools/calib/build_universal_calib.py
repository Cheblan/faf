#!/usr/bin/env python3
"""Build a universal, model-agnostic, AGPL-3.0-compatible calibration & OOD corpus (v3 1M JSONL).

All records come exclusively from public, ungated, AGPL-3.0-compatible HuggingFace datasets:
  - apache-2.0 : NousResearch/hermes-function-calling-v1, interstellarninja/hermes_reasoning_tool_use,
                 open-r1/OpenR1-Math-220k, Vikhrmodels/GrandMaster-PRO-MAX, CohereLabs/aya_dataset,
                 HuggingFaceTB/cosmopedia, OpenAssistant/oasst_top1_2023-08-25
  - cc-by-4.0  : nvidia/Nemotron-Post-Training-Dataset-v1 (tool_calling, stem; per-row license checked),
                 nvidia/HelpSteer2 (helpfulness >= 3)
  - mit        : HuggingFaceH4/ultrachat_200k
  - odc-by     : bigcode/self-oss-instruct-sc2-exec-filter-50k, HuggingFaceFW/fineweb-edu,
                 HuggingFaceFW/finepdfs-edu (eng_Latn, strict ASCII filter), allenai/c4

Output schema (one JSON object per line, zero model-specific control tokens in content):
  - {"kind": "doc",  "domain": "...", "source": "...", "license": "...", "text": "..."}
  - {"kind": "chat", "domain": "...", "source": "...", "license": "...",
     "tools"?: [...], "messages": [{"role": ..., "content": ..., "reasoning_content"?: ..., "tool_calls"?: [...]}]}
"""
import argparse
import ast
import gzip
import hashlib
import json
import os
import re
import struct
import sys
import time
import urllib.parse
import urllib.request

ALLOWED_LICENSES = {
    "apache-2.0", "apache 2.0", "apache-2", "mit", "bsd-2-clause", "bsd-3-clause",
    "cc0-1.0", "cc0", "cc-by-4.0", "cc by 4.0", "cc-by-3.0", "cc by 3.0",
    "cc-by-sa-4.0", "cc by-sa 4.0", "odc-by", "odc-by-1.0",
}

THINK_RE = re.compile(r"<think>\s*(.*?)\s*</think>\s*", re.DOTALL)
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
TOOL_RESP_RE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.DOTALL)
CHATML_RE = re.compile(r"<\|im_start\|>(system|user|assistant)\n(.*?)<\|im_end\|>", re.DOTALL)


def norm_lic(lic):
    return str(lic or "").strip().lower()


def is_agpl_ok(lic) -> bool:
    return norm_lic(lic) in ALLOWED_LICENSES


def fetch_rows(dataset: str, config: str, split: str, offset: int, length: int = 100, retries: int = 5):
    params = urllib.parse.urlencode({
        "dataset": dataset, "config": config, "split": split, "offset": offset, "length": length,
    })
    url = f"https://datasets-server.huggingface.co/rows?{params}"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "faf-universal-calib/3.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                data = json.loads(r.read().decode("utf-8"))
            time.sleep(0.35)
            return [x.get("row", {}) for x in data.get("rows", [])]
        except Exception as e:
            if attempt + 1 == retries:
                print(f"  [warn] failed {dataset}({config}/{split}@{offset}): {e}", flush=True)
                return []
            time.sleep(2.0 * (attempt + 1))
    return []


def maybe_json(val):
    if isinstance(val, (dict, list)):
        return val
    if not isinstance(val, str):
        return None
    s = val.strip()
    if not s:
        return None
    try:
        return json.loads(s)
    except Exception:
        try:
            return ast.literal_eval(s)
        except Exception:
            return None


def split_think_strict(text: str):
    """Return (reasoning, rest, ok). Rejects unclosed or unbalanced <think> tags."""
    if not isinstance(text, str):
        return "", "", False
    n_open = text.count("<think>")
    n_close = text.count("</think>")
    if n_open != n_close:
        return "", "", False
    if n_open == 0:
        return "", text.strip(), True
    m = THINK_RE.search(text)
    if not m or n_open != 1:
        return "", "", False
    reasoning = m.group(1).strip()
    rest = (text[:m.start()] + text[m.end():]).strip()
    if "<think>" in rest or "</think>" in rest or not reasoning:
        return "", "", False
    return reasoning, rest, True


def record_text(rec) -> str:
    if rec["kind"] == "doc":
        return rec.get("text", "")
    parts = []
    if rec.get("tools"):
        parts.append(json.dumps(rec["tools"], ensure_ascii=False))
    for m in rec.get("messages", []):
        for k in ("content", "reasoning_content"):
            if m.get(k):
                parts.append(str(m[k]))
        if m.get("tool_calls"):
            parts.append(json.dumps(m["tool_calls"], ensure_ascii=False))
    return "\n".join(parts)


def make_leak_checker(forbidden_texts):
    ngrams = set()
    for t in forbidden_texts:
        s = t.strip()
        for i in range(0, max(0, len(s) - 50 + 1), 10):
            ngrams.add(s[i:i + 50])
    print(f"[leak] built {len(ngrams)} forbidden 50-char n-grams", flush=True)

    def is_clean(text: str) -> bool:
        if len(text) < 40:
            return False
        for i in range(0, max(0, len(text) - 50 + 1), 15):
            if text[i:i + 50] in ngrams:
                return False
        return True

    def add_text(text: str):
        for i in range(0, max(0, len(text) - 50 + 1), 10):
            ngrams.add(text[i:i + 50])

    return is_clean, add_text


def normalize_tool_calls(raw_tcs):
    out = []
    if not isinstance(raw_tcs, list):
        return out
    for tc in raw_tcs:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = fn.get("name")
        if not name or not isinstance(name, str):
            continue
        args = fn.get("arguments", {})
        if isinstance(args, str):
            parsed = maybe_json(args)
            args = parsed if isinstance(parsed, dict) else {"value": args}
        if not isinstance(args, dict):
            args = {}
        out.append({"type": "function", "function": {"name": name, "arguments": args}})
    return out


def parse_nemotron_tc(row):
    if not is_agpl_ok(row.get("license")):
        return None
    meta = maybe_json(row.get("metadata"))
    tools = meta.get("tools", []) if isinstance(meta, dict) else []
    if not isinstance(tools, list) or not tools:
        return None
    msgs = []
    has_tc = has_tool = has_think = False
    for m in row.get("messages", []):
        role = m.get("role", "")
        if role not in ("system", "user", "assistant", "tool"):
            continue
        content = str(m.get("content") or "")
        if role == "assistant":
            rc, rest, ok = split_think_strict(content)
            if not ok:
                return None
            tcs = normalize_tool_calls(m.get("tool_calls"))
            if rc:
                has_think = True
            if tcs:
                has_tc = True
            if not (rc or rest or tcs):
                return None
            rec_m = {"role": "assistant", "content": rest}
            if rc:
                rec_m["reasoning_content"] = rc
            if tcs:
                rec_m["tool_calls"] = tcs
            msgs.append(rec_m)
        elif role == "tool":
            has_tool = True
            msgs.append({"role": "tool", "content": content})
        else:
            if content.strip():
                msgs.append({"role": role, "content": content.strip()})
    # Drop if truncated before final assistant turn
    if not (has_tc and has_tool and has_think and len(msgs) >= 4):
        return None
    if msgs[-1]["role"] != "assistant" or not (msgs[-1].get("content") or msgs[-1].get("tool_calls")):
        return None
    return {
        "kind": "chat",
        "domain": "agentic_multiturn_tools",
        "source": "nvidia/Nemotron-Post-Training-Dataset-v1:tool_calling",
        "license": "CC-BY-4.0",
        "tools": tools,
        "messages": msgs,
    }


def parse_hermes_fc(row):
    tools = maybe_json(row.get("tools"))
    if not isinstance(tools, list) or not tools:
        return None
    convs = row.get("conversations")
    if isinstance(convs, str):
        convs = maybe_json(convs)
    if not isinstance(convs, list):
        return None
    msgs = []
    has_tc = has_tool = False
    for m in convs:
        role = m.get("from", "")
        val = str(m.get("value", "") or "")
        if role == "system":
            continue
        elif role == "human":
            msgs.append({"role": "user", "content": val.strip()})
        elif role == "gpt":
            rc, rest, ok = split_think_strict(val)
            if not ok:
                return None
            raw_tcs = TOOL_CALL_RE.findall(rest)
            tcs = []
            for rt in raw_tcs:
                obj = maybe_json(rt)
                if isinstance(obj, dict) and obj.get("name"):
                    args = obj.get("arguments", {})
                    if isinstance(args, str):
                        p = maybe_json(args)
                        args = p if isinstance(p, dict) else {"value": args}
                    tcs.append({"type": "function", "function": {"name": obj["name"], "arguments": args if isinstance(args, dict) else {}}})
            cleaned = TOOL_CALL_RE.sub("", rest).strip()
            rec_m = {"role": "assistant", "content": cleaned}
            if rc:
                rec_m["reasoning_content"] = rc
            if tcs:
                has_tc = True
                rec_m["tool_calls"] = tcs
            msgs.append(rec_m)
        elif role == "tool":
            for rr in (TOOL_RESP_RE.findall(val) or [val]):
                has_tool = True
                msgs.append({"role": "tool", "content": rr.strip()})
    if not (has_tc and has_tool and len(msgs) >= 3 and msgs[-1]["role"] == "assistant"):
        return None
    return {
        "kind": "chat",
        "domain": "agentic_multiturn_tools",
        "source": "NousResearch/hermes-function-calling-v1:func_calling",
        "license": "Apache-2.0",
        "tools": tools,
        "messages": msgs,
    }


def parse_hermes_reasoning_tc(row):
    tools = maybe_json(row.get("tools"))
    if not isinstance(tools, list):
        tools = []
    convs = row.get("conversations")
    if isinstance(convs, str):
        convs = maybe_json(convs)
    if not isinstance(convs, list):
        return None
    msgs = []
    has_think = False
    for m in convs:
        role = m.get("from", "")
        val = str(m.get("value", "") or "")
        if role == "system":
            continue
        elif role == "human":
            msgs.append({"role": "user", "content": val.strip()})
        elif role == "gpt":
            rc, rest, ok = split_think_strict(val)
            if not ok:
                return None
            raw_tcs = TOOL_CALL_RE.findall(rest)
            tcs = []
            for rt in raw_tcs:
                obj = maybe_json(rt)
                if isinstance(obj, dict) and obj.get("name"):
                    args = obj.get("arguments", {})
                    if isinstance(args, str):
                        p = maybe_json(args)
                        args = p if isinstance(p, dict) else {"value": args}
                    tcs.append({"type": "function", "function": {"name": obj["name"], "arguments": args if isinstance(args, dict) else {}}})
            cleaned = TOOL_CALL_RE.sub("", rest).strip()
            if rc:
                has_think = True
            rec_m = {"role": "assistant", "content": cleaned}
            if rc:
                rec_m["reasoning_content"] = rc
            if tcs:
                rec_m["tool_calls"] = tcs
            msgs.append(rec_m)
        elif role == "tool":
            for rr in (TOOL_RESP_RE.findall(val) or [val]):
                msgs.append({"role": "tool", "content": rr.strip()})
    if not (has_think and len(msgs) >= 2 and msgs[-1]["role"] == "assistant" and (msgs[-1].get("content") or msgs[-1].get("tool_calls"))):
        return None
    return {
        "kind": "chat",
        "domain": "agentic_multiturn_tools",
        "source": "interstellarninja/hermes_reasoning_tool_use",
        "license": "Apache-2.0",
        "tools": tools,
        "messages": msgs,
    }


def parse_nemotron_stem(row):
    if not is_agpl_ok(row.get("license")):
        return None
    msgs = []
    has_think = False
    for m in row.get("messages", []):
        role = m.get("role", "")
        content = str(m.get("content") or "")
        if role == "user":
            if len(content.strip()) < 20:
                return None
            msgs.append({"role": "user", "content": content.strip()})
        elif role == "assistant":
            rc, rest, ok = split_think_strict(content)
            if not ok or not rest:
                return None
            if rc:
                has_think = True
            rec_m = {"role": "assistant", "content": rest}
            if rc:
                rec_m["reasoning_content"] = rc
            msgs.append(rec_m)
    if not (len(msgs) >= 2 and has_think and msgs[-1]["role"] == "assistant" and msgs[-1]["content"]):
        return None
    return {
        "kind": "chat",
        "domain": "math_stem_think",
        "source": "nvidia/Nemotron-Post-Training-Dataset-v1:stem",
        "license": "CC-BY-4.0",
        "messages": msgs,
    }


def parse_openr1_math(row):
    prob = str(row.get("problem") or "").strip()
    gens = row.get("generations") or []
    corr = row.get("correctness_math_verify") or []
    chosen = None
    for i, g in enumerate(gens):
        if isinstance(g, str) and "</think>" in g:
            if not corr or (i < len(corr) and corr[i]):
                chosen = g
                break
    if not chosen or len(prob) < 15:
        return None
    rc, rest, ok = split_think_strict(chosen)
    if not (ok and rc and rest and len(rest) >= 10):
        return None
    return {
        "kind": "chat",
        "domain": "math_stem_think",
        "source": "open-r1/OpenR1-Math-220k",
        "license": "Apache-2.0",
        "messages": [
            {"role": "user", "content": prob},
            {"role": "assistant", "reasoning_content": rc, "content": rest},
        ],
    }


def parse_code_sc2(row):
    instr = str(row.get("instruction") or "").strip()
    resp = str(row.get("response") or "").strip()
    if len(instr) < 30 or len(resp) < 60:
        return None
    return {
        "kind": "chat",
        "domain": "code_instruct",
        "source": "bigcode/self-oss-instruct-sc2-exec-filter-50k",
        "license": "ODC-By-1.0",
        "messages": [
            {"role": "user", "content": instr},
            {"role": "assistant", "content": resp},
        ],
    }


def parse_finepdfs_eng(row, min_len=20000, max_len=26000):
    t = str(row.get("text") or "").strip()
    if len(t) < min_len:
        return None
    sample = t[:max_len]
    n = len(sample)
    ascii_alpha = sum(1 for ch in sample if "a" <= ch.lower() <= "z")
    non_ascii = sum(1 for ch in sample if ord(ch) > 127)
    if ascii_alpha / n < 0.65 or non_ascii / n > 0.05:
        return None
    return {
        "kind": "doc",
        "domain": "en_prose",
        "source": "HuggingFaceFW/finepdfs-edu:eng_Latn",
        "license": "ODC-By-1.0",
        "text": sample,
    }


def parse_cosmopedia(row, config_name, domain, min_len=500, max_len=22000):
    # Strictly row["text"] without prompt!
    t = str(row.get("text") or "").strip()
    if len(t) < min_len:
        return None
    return {
        "kind": "doc",
        "domain": domain,
        "source": f"HuggingFaceTB/cosmopedia:{config_name}",
        "license": "Apache-2.0",
        "text": t[:max_len],
    }


def parse_doc(row, source, lic, domain, min_len=300, max_len=20000):
    t = str(row.get("text") or "").strip()
    if len(t) < min_len:
        return None
    return {"kind": "doc", "domain": domain, "source": source, "license": lic, "text": t[:max_len]}


def parse_grandmaster_ru(row):
    if row.get("prompt_lang") not in ("ru", None) and row.get("answer_lang") != "ru":
        return None
    conv = row.get("conversation")
    if isinstance(conv, str):
        conv = maybe_json(conv)
    if not isinstance(conv, list) or len(conv) < 2:
        return None
    msgs = []
    for m in conv:
        r = m.get("role", "")
        c = str(m.get("content") or "").strip()
        if r in ("user", "assistant") and c:
            msgs.append({"role": r, "content": c})
    if len(msgs) < 2 or msgs[-1]["role"] != "assistant":
        return None
    return {
        "kind": "chat",
        "domain": "russian",
        "source": "Vikhrmodels/GrandMaster-PRO-MAX",
        "license": "Apache-2.0",
        "messages": msgs,
    }


def make_aya_parser(lang_counts, max_per_lang=28_000):
    excluded = {"eng", "rus"}
    allowed = {"zho", "cmn", "jpn", "kor", "deu", "fra", "spa", "arb", "ita", "por", "pol", "tur", "vie", "nld", "ukr", "hin"}

    def parse(row):
        lc = str(row.get("language_code") or "").strip().lower()
        if lc in excluded or lc not in allowed:
            return None
        inp = str(row.get("inputs") or "").strip()
        tgt = str(row.get("targets") or "").strip()
        if len(inp) < 20 or len(tgt) < 40:
            return None
        sz = len(inp) + len(tgt)
        if lang_counts.get(lc, 0) + sz > max_per_lang:
            return None
        lang_counts[lc] = lang_counts.get(lc, 0) + sz
        return {
            "kind": "chat",
            "domain": "multilingual",
            "source": f"CohereLabs/aya_dataset:{lc}",
            "license": "Apache-2.0",
            "messages": [
                {"role": "user", "content": inp},
                {"role": "assistant", "content": tgt},
            ],
        }

    return parse


def parse_oasst_top1(row):
    raw = str(row.get("text") or "")
    matches = CHATML_RE.findall(raw)
    if not matches:
        return None
    msgs = []
    for role, content in matches:
        c = content.strip()
        if not c or "<|im_start|>" in c or "<|im_end|>" in c:
            return None
        msgs.append({"role": role, "content": c})
    if len(msgs) < 2 or msgs[-1]["role"] != "assistant":
        return None
    return {
        "kind": "chat",
        "domain": "dialogue",
        "source": "OpenAssistant/oasst_top1_2023-08-25",
        "license": "Apache-2.0",
        "messages": msgs,
    }


def parse_helpsteer2(row):
    try:
        helpf = float(row.get("helpfulness", 0))
    except Exception:
        return None
    if helpf < 3:
        return None
    p = str(row.get("prompt") or "").strip()
    r = str(row.get("response") or "").strip()
    if len(p) < 20 or len(r) < 60:
        return None
    return {
        "kind": "chat",
        "domain": "dialogue",
        "source": "nvidia/HelpSteer2",
        "license": "CC-BY-4.0",
        "messages": [
            {"role": "user", "content": p},
            {"role": "assistant", "content": r},
        ],
    }


def parse_ultrachat(row):
    msgs = []
    for m in row.get("messages", []):
        r = m.get("role", "")
        c = str(m.get("content") or "").strip()
        if r in ("user", "assistant") and c:
            msgs.append({"role": r, "content": c})
    if len(msgs) < 4 or msgs[-1]["role"] != "assistant":
        return None
    return {
        "kind": "chat",
        "domain": "dialogue",
        "source": "HuggingFaceH4/ultrachat_200k",
        "license": "MIT",
        "messages": msgs,
    }


def collect_subsource(dataset, config, split, offsets, parser, max_chars, is_clean, add_text, max_rec_chars=30000):
    out = []
    total = 0
    for off in offsets:
        if total >= max_chars:
            break
        rows = fetch_rows(dataset, config, split, off, length=100)
        for row in rows:
            if total >= max_chars:
                break
            rec = parser(row)
            if rec is None:
                continue
            txt = record_text(rec)
            if len(txt) > max_rec_chars:
                continue
            if not is_clean(txt):
                continue
            out.append(rec)
            total += len(txt)
            add_text(txt)
    print(f"  [sub] {dataset}({config}/{split}): {len(out):4d} recs, {total:9d} chars (cap {max_chars})", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/mnt/nvme2/faf_calib_v3")
    ap.add_argument("--exclude-wt2", default="/mnt/nvme2/strixite-playground/bf16_eval/wt2.ids.bin")
    ap.add_argument("--exclude-ids", action="append", default=[])
    ap.add_argument("--tokenizer", default="/mnt/nvme2/Qwen4-35B-A3B-faf/tokenizer.json")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    forbidden = []
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    for rel in ("tools/bench_agentic_tools.py", "AGENTS.md"):
        p = os.path.join(repo_root, rel)
        if os.path.exists(p):
            forbidden.append(open(p, "r", encoding="utf-8", errors="ignore").read())
    if (args.exclude_wt2 or args.exclude_ids) and os.path.exists(args.tokenizer):
        sys.path.insert(0, os.path.join(repo_root, "tools"))
        import sim_qwen4moe_quant as q4
        tok = q4.QwenTokenizer(args.tokenizer)
        for p in ([args.exclude_wt2] if args.exclude_wt2 else []) + args.exclude_ids:
            if not p or not os.path.exists(p):
                continue
            raw = open(p, "rb").read()
            ids = struct.unpack(f"<{len(raw)//4}i", raw)
            for i in range(0, min(len(ids), 65536), 4096):
                forbidden.append(tok.decode(list(ids[i:i + 4096])))

    is_clean, add_text = make_leak_checker(forbidden)
    aya_lang_counts = {}

    # Independent max_chars per sub-source (scaled generously so 256 x 4096 = 1,048,576 tok fills with zero wrap!)
    sub_specs = [
        # --- agentic_multiturn_tools (target 44 seqs = 180K tok) ---
        ("agentic_multiturn_tools", "nvidia/Nemotron-Post-Training-Dataset-v1", "default", "tool_calling",
         [0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1200, 1400], parse_nemotron_tc, 620_000, 24000),
        ("agentic_multiturn_tools", "NousResearch/hermes-function-calling-v1", "func_calling", "train",
         [0, 100, 200, 300, 400, 500, 600, 800], parse_hermes_fc, 300_000, 24000),
        ("agentic_multiturn_tools", "interstellarninja/hermes_reasoning_tool_use", "default", "train",
         [0, 100, 200, 300, 400, 500, 600, 800], parse_hermes_reasoning_tc, 300_000, 24000),

        # --- code_instruct (target 42 seqs = 172K tok; NO Nemotron code split!) ---
        ("code_instruct", "bigcode/self-oss-instruct-sc2-exec-filter-50k", "default", "train",
         list(range(0, 4000, 100)), parse_code_sc2, 1_150_000, 20000),

        # --- math_stem_think (target 34 seqs = 139K tok) ---
        ("math_stem_think", "open-r1/OpenR1-Math-220k", "default", "train",
         [0, 100, 200, 300, 400, 600, 800, 1000], parse_openr1_math, 520_000, 24000),
        ("math_stem_think", "nvidia/Nemotron-Post-Training-Dataset-v1", "default", "stem",
         [0, 100, 200, 300, 400, 600, 800], parse_nemotron_stem, 480_000, 24000),

        # --- en_prose (target 56 seqs = 229K tok, contiguous_first >= 4096 tok docs!) ---
        ("en_prose", "HuggingFaceFW/finepdfs-edu", "eng_Latn", "train",
         list(range(0, 3600, 100)), parse_finepdfs_eng, 1_100_000, 30000),
        ("en_prose", "HuggingFaceTB/cosmopedia", "stanford", "train",
         [0, 100, 200, 400, 600], lambda r: parse_cosmopedia(r, "stanford", "en_prose"), 220_000, 26000),
        ("en_prose", "HuggingFaceTB/cosmopedia", "openstax", "train",
         [0, 100, 200, 400, 600], lambda r: parse_cosmopedia(r, "openstax", "en_prose"), 220_000, 26000),
        ("en_prose", "HuggingFaceTB/cosmopedia", "web_samples_v2", "train",
         [0, 100, 200, 400, 600], lambda r: parse_cosmopedia(r, "web_samples_v2", "en_prose"), 220_000, 26000),
        ("en_prose", "HuggingFaceFW/fineweb-edu", "sample-10BT", "train",
         [0, 200, 400, 600, 800, 1000, 1200], lambda r: parse_doc(r, "HuggingFaceFW/fineweb-edu", "ODC-By-1.0", "en_prose", 800, 22000), 300_000, 26000),

        # --- russian (target 32 seqs = 131K tok) ---
        ("russian", "Vikhrmodels/GrandMaster-PRO-MAX", "default", "train",
         list(range(0, 2000, 100)), parse_grandmaster_ru, 820_000, 24000),

        # --- multilingual (target 18 seqs = 74K tok, excl eng/rus, max_per_lang cap!) ---
        ("multilingual", "CohereLabs/aya_dataset", "default", "train",
         list(range(0, 4800, 100)), make_aya_parser(aya_lang_counts, max_per_lang=28_000), 360_000, 18000),

        # --- dialogue (target 14 seqs = 57K tok) ---
        ("dialogue", "OpenAssistant/oasst_top1_2023-08-25", "default", "train",
         [0, 100, 200, 400, 600, 800, 1000], parse_oasst_top1, 180_000, 20000),
        ("dialogue", "nvidia/HelpSteer2", "default", "train",
         [0, 100, 200, 400, 600, 800], parse_helpsteer2, 180_000, 20000),
        ("dialogue", "HuggingFaceH4/ultrachat_200k", "default", "train_sft",
         [0, 200, 400, 600], parse_ultrachat, 160_000, 20000),

        # --- raw_structured (target 16 seqs = 66K tok, contiguous_first!) ---
        ("raw_structured", "HuggingFaceTB/cosmopedia", "khanacademy", "train",
         [0, 100, 200, 400], lambda r: parse_cosmopedia(r, "khanacademy", "raw_structured"), 220_000, 24000),
        ("raw_structured", "HuggingFaceTB/cosmopedia", "auto_math_text", "train",
         [0, 100, 200, 400], lambda r: parse_cosmopedia(r, "auto_math_text", "raw_structured"), 220_000, 24000),
        ("raw_structured", "allenai/c4", "en", "train",
         [0, 200, 400, 600, 800], lambda r: parse_doc(r, "allenai/c4", "ODC-By-1.0", "raw_structured", 400, 18000), 220_000, 22000),
    ]

    calib_recs = []
    domain_counts, license_counts, source_counts = {}, {}, {}
    cur_dom = None
    for dom, ds, cfg, sp, offs, parser, cap, max_rec in sub_specs:
        if dom != cur_dom:
            print(f"[domain] {dom}", flush=True)
            cur_dom = dom
        recs = collect_subsource(ds, cfg, sp, offs, parser, cap, is_clean, add_text, max_rec_chars=max_rec)
        calib_recs.extend(recs)
        domain_counts[dom] = domain_counts.get(dom, 0) + len(recs)
        for r in recs:
            license_counts[r["license"]] = license_counts.get(r["license"], 0) + 1
            source_counts[r["source"]] = source_counts.get(r["source"], 0) + 1

    # Disjoint held-out OOD-v3
    print("[domain] ood_v3", flush=True)
    ood_recs = []
    for ds, cfg, sp, offs, parser, cap in [
        ("nvidia/Nemotron-Post-Training-Dataset-v1", "default", "tool_calling", [6000, 6200], parse_nemotron_tc, 80_000),
        ("bigcode/self-oss-instruct-sc2-exec-filter-50k", "default", "train", [9000, 9200], parse_code_sc2, 80_000),
        ("Vikhrmodels/GrandMaster-PRO-MAX", "default", "train", [6000, 6200], parse_grandmaster_ru, 80_000),
    ]:
        ood_recs.extend(collect_subsource(ds, cfg, sp, offs, parser, cap, is_clean, add_text, max_rec_chars=24000))

    def write_pair(path, recs):
        raw = ("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n").encode("utf-8")
        with open(path, "wb") as f:
            f.write(raw)
        with gzip.open(path + ".gz", "wb", compresslevel=9) as f:
            f.write(raw)
        return hashlib.sha256(raw).hexdigest(), len(raw), os.path.getsize(path + ".gz")

    c_sha, c_sz, c_gz = write_pair(os.path.join(args.out_dir, "calib_1m_v3.jsonl"), calib_recs)
    o_sha, o_sz, o_gz = write_pair(os.path.join(args.out_dir, "ood_v3.jsonl"), ood_recs)

    # Independent overlap proof
    calib_50 = set()
    for r in calib_recs:
        s = record_text(r)
        for i in range(0, max(0, len(s) - 50 + 1), 10):
            calib_50.add(s[i:i + 50])
    ov = sum(1 for r in ood_recs if any(record_text(r)[i:i + 50] in calib_50 for i in range(0, max(0, len(record_text(r)) - 50 + 1), 15)))
    assert ov == 0, f"OOD overlap detected: {ov}"

    manifest = {
        "name": "faf-calib-1m-v3",
        "license_policy": "AGPL-3.0 compatible only (Apache-2.0, MIT, CC-BY-4.0, ODC-By-1.0)",
        "calib": {
            "file": "calib_1m_v3.jsonl",
            "gz_file": "calib_1m_v3.jsonl.gz",
            "records": len(calib_recs),
            "bytes": c_sz,
            "gz_bytes": c_gz,
            "sha256": c_sha,
            "domains": domain_counts,
            "licenses": license_counts,
            "sources": source_counts,
            "aya_lang_chars": aya_lang_counts,
        },
        "ood": {
            "file": "ood_v3.jsonl",
            "gz_file": "ood_v3.jsonl.gz",
            "records": len(ood_recs),
            "bytes": o_sz,
            "gz_bytes": o_gz,
            "sha256": o_sha,
            "overlap_50char_vs_calib": ov,
        },
    }
    json.dump(manifest, open(os.path.join(args.out_dir, "manifest.json"), "w"), indent=2, ensure_ascii=False)
    print(f"\n[DONE] calib={len(calib_recs)} recs ({c_sz/1e6:.2f} MB / {c_gz/1e6:.2f} MB gz, sha={c_sha[:16]})")
    print(f"       ood  ={len(ood_recs)} recs ({o_sz/1e6:.2f} MB / {o_gz/1e6:.2f} MB gz, overlap={ov})")
    print(f"       licenses={license_counts}")
    print(f"       aya_langs={aya_lang_counts}")


if __name__ == "__main__":
    main()
