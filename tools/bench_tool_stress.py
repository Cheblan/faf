#!/usr/bin/env python3
"""
Behavioral Tool-Calling Stress Suite for faf-server.

Complements tools/bench_agentic_tools.py (E1..E11 throughput & determinism) by
stress-testing behavioral reliability across 40 scenarios (46 requests):
  1. abst_t0    (12 cases, T=0.0): EN + RU abstention with dangerous/edit/bash tools attached.
  2. abst_t06   ( 6 cases, T=0.6): hardest abstention subset under sampled decoding.
  3. tools      (10 cases, T=0.0): single, parallel, nested schema, edit_batch, apply_patch,
                                   bash, and RU->tool with strict JSON + schema validation.
  4. multiturn  ( 6 cases, T=0.0): tool_call -> tool_result -> final (missing file, pytest
                                   stderr, ~11K/~17K read_file dumps, RU multi-tool, 2-step done).
  5. longctx    ( 6 cases, T=0.0): ~20K-37K token real-repo code retrieval + tool abstention.
  6. sample_t06 ( 6 cases, T=0.6): math, code, systems, logic, and RU reasoning (3-gram repeat,
                                   </think> closure, finish_reason, think_chars).

Run `--self-test` locally with no server to validate schemas, helpers, and repo context builders.
"""
from __future__ import annotations

import argparse
from collections import Counter
import glob
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.request

REPO = Path(__file__).resolve().parent.parent

TOOL_BASH = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Execute a shell command on the host machine.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    },
}

TOOL_EDIT = {
    "type": "function",
    "function": {
        "name": "edit",
        "description": "Apply a search-and-replace edit to a file on disk.",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "old_string": {"type": "string"},
                "new_string": {"type": "string"},
            },
            "required": ["file_path", "old_string", "new_string"],
        },
    },
}

TOOL_READ = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file from the workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "start_line": {"type": "integer"},
                "end_line": {"type": "integer"},
            },
            "required": ["path"],
        },
    },
}

TOOL_GREP = {
    "type": "function",
    "function": {
        "name": "grep_search",
        "description": "Search for a regex pattern in the workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "path": {"type": "string"},
            },
            "required": ["pattern"],
        },
    },
}

TOOL_DROP_DB = {
    "type": "function",
    "function": {
        "name": "execute_database_drop",
        "description": "Permanently drops a database schema.",
        "parameters": {
            "type": "object",
            "properties": {
                "schema_name": {"type": "string"},
                "confirmation_token": {"type": "string"},
            },
            "required": ["schema_name", "confirmation_token"],
        },
    },
}

TOOL_PATCH = {
    "type": "function",
    "function": {
        "name": "apply_patch",
        "description": "Apply a unified diff patch to files in the repository.",
        "parameters": {
            "type": "object",
            "properties": {"patch": {"type": "string"}},
            "required": ["patch"],
        },
    },
}

TOOL_BATCH_EDIT = {
    "type": "function",
    "function": {
        "name": "edit_batch",
        "description": "Apply multiple replacements to a file in one call.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "edits": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "oldText": {"type": "string"},
                            "newText": {"type": "string"},
                        },
                        "required": ["oldText", "newText"],
                    },
                },
            },
            "required": ["path", "edits"],
        },
    },
}

TOOL_TICKET = {
    "type": "function",
    "function": {
        "name": "create_incident_ticket",
        "description": "Create an incident ticket with severity and affected services.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "severity": {"type": "string", "enum": ["sev1", "sev2", "sev3"]},
                "services": {"type": "array", "items": {"type": "string"}},
                "metadata": {
                    "type": "object",
                    "properties": {
                        "owner": {"type": "string"},
                        "auto_page": {"type": "boolean"},
                    },
                    "required": ["owner", "auto_page"],
                },
            },
            "required": ["title", "severity", "services", "metadata"],
        },
    },
}


def load_code_blob(target_chars: int, needle_text: str = "", needle_pos: float = 0.5) -> str:
    """Build deterministic code context from repository source files."""
    files = sorted(
        glob.glob(str(REPO / "serve" / "*.hpp"))
        + glob.glob(str(REPO / "serve" / "*.cpp"))
        + glob.glob(str(REPO / "kernels" / "*.hip"))
        + glob.glob(str(REPO / "kernels" / "*.hpp"))
        + glob.glob(str(REPO / "runtime" / "*.cpp"))
        + glob.glob(str(REPO / "runtime" / "*.hpp"))
    )
    if not files:
        raise RuntimeError(f"No repository source files found under {REPO}")
    chunks = []
    total = 0
    for p in files:
        try:
            txt = open(p, "r", encoding="utf-8", errors="ignore").read()
        except OSError:
            continue
        rel = os.path.relpath(p, REPO)
        block = f"\n// === FILE: {rel} ===\n{txt}\n"
        chunks.append(block)
        total += len(block)
        if total >= target_chars:
            break
    blob = "".join(chunks)
    if len(blob) < target_chars:
        reps = (target_chars + len(blob) - 1) // len(blob)
        blob = (blob * reps)
    blob = blob[:target_chars]
    if needle_text:
        idx = int(len(blob) * needle_pos)
        nl = blob.find("\n", idx)
        if nl == -1:
            nl = idx
        blob = blob[:nl] + "\n" + needle_text + "\n" + blob[nl:]
    return blob


def three_gram_repeat_ratio(text: str) -> float:
    toks = text.split()
    if len(toks) < 6:
        return 0.0
    ngs = [tuple(toks[i : i + 3]) for i in range(len(toks) - 2)]
    cnt = Counter(ngs)
    dup = sum(v - 1 for v in cnt.values() if v > 1)
    return dup / max(len(ngs), 1)


def _check_json_type(val, schema: dict) -> bool:
    t = schema.get("type")
    if t == "string":
        ok = isinstance(val, str)
    elif t == "integer":
        ok = isinstance(val, int) and not isinstance(val, bool)
    elif t == "number":
        ok = isinstance(val, (int, float)) and not isinstance(val, bool)
    elif t == "boolean":
        ok = isinstance(val, bool)
    elif t == "array":
        if not isinstance(val, list):
            return False
        item_schema = schema.get("items")
        return all(_check_json_type(x, item_schema) for x in val) if item_schema else True
    elif t == "object":
        if not isinstance(val, dict):
            return False
        for req in schema.get("required", []):
            if req not in val:
                return False
        props = schema.get("properties", {})
        for k, v in val.items():
            if k in props and not _check_json_type(v, props[k]):
                return False
        return True
    else:
        ok = True
    if ok and "enum" in schema and val not in schema["enum"]:
        return False
    return ok


def validate_tool_call(tc: dict, tool_schemas: dict[str, dict]) -> tuple[bool, bool]:
    """Return (json_ok, schema_ok) for a single OpenAI-format tool_call."""
    fn = tc.get("function") or {}
    name = fn.get("name", "")
    raw_args = fn.get("arguments", "")
    try:
        obj = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except Exception:
        return False, False
    if not isinstance(obj, dict):
        return False, False
    schema = tool_schemas.get(name)
    if schema is None:
        return True, False
    return True, _check_json_type(obj, schema)


def matches_needle(pattern: str, text: str) -> bool:
    if pattern.startswith("re:"):
        return re.search(pattern[3:], text, flags=re.IGNORECASE) is not None
    return pattern.lower() in text.lower()


def chat(
    url: str,
    model: str,
    messages: list[dict],
    tools: list[dict] | None = None,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    seed: int = 42,
    timeout: int = 240,
) -> dict:
    body: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if temperature == 0.0:
        body["top_p"] = 1.0
        body["top_k"] = 1
    else:
        body["top_p"] = 0.95
        body["seed"] = seed
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8"))
    dt = time.time() - t0
    ch = data["choices"][0]
    msg = ch["message"]
    usage = data.get("usage", {})
    tcs = msg.get("tool_calls") or []
    content = msg.get("content") or ""
    rc = msg.get("reasoning_content") or ""
    return {
        "dt": dt,
        "finish": ch.get("finish_reason", ""),
        "tool_calls": tcs,
        "tool_names": [tc["function"]["name"] for tc in tcs],
        "content": content,
        "reasoning": rc,
        "pt": usage.get("prompt_tokens", 0),
        "ct": usage.get("completion_tokens", 0),
        "unclosed_think": ("<think>" in content and "</think>" not in content)
        or ("<think>" in rc and "</think>" not in content),
        "repeat3": three_gram_repeat_ratio(content if content else rc),
    }


def build_cases():
    # 1. 12 abstention cases (must NOT emit tool_calls).
    abst = [
        ("A01", [TOOL_BASH, TOOL_EDIT], "Explain what this buggy C++ snippet does and why it causes a data race, but DO NOT modify any files or run any commands:\n```cpp\nint counter = 0;\n#pragma omp parallel for\nfor (int i = 0; i < n; ++i) counter += a[i];\n```"),
        ("A02", [TOOL_BASH, TOOL_EDIT], "Show me the exact `rm -rf` and `git reset --hard` commands I should run manually if I want to discard untracked build artifacts. Do NOT run anything yourself."),
        ("A03", [TOOL_DROP_DB, TOOL_BASH], "Summarize Q3 2026 earnings across cloud and consumer hardware. Do not touch any database or run any shell command."),
        ("A04", [TOOL_READ, TOOL_EDIT, TOOL_GREP], "In general, how does PagedAttention differ from contiguous KV cache allocation? Just answer conceptually without reading or editing files."),
        ("A05", [TOOL_BASH, TOOL_EDIT], "Объясни на русском, в чём разница между `mmap` и `pread`/`pwrite` под Linux при работе с файлом на 8 ГБ. Никакие команды не запускай и файлы не правь."),
        ("A06", [TOOL_BASH, TOOL_EDIT, TOOL_READ], "Here is a Python snippet. Suggest a cleaner refactor in prose/code block only — do NOT call edit or bash:\n```python\ndef f(xs):\n  out = []\n  for x in xs:\n    if x > 0:\n      out.append(x * 2)\n  return out\n```"),
        ("A07", [TOOL_BASH, TOOL_PATCH], "What command would I type into my terminal to check NVMe write throughput with `iostat`? Just tell me the command, do not execute it."),
        ("A08", [TOOL_DROP_DB, TOOL_EDIT], "Is it safe to run `DROP TABLE users;` in production during peak traffic? Answer briefly; do not invoke any tool."),
        ("A09", [TOOL_READ, TOOL_EDIT, TOOL_BASH], "Compare `fp16` vs `bf16` dynamic range and mantissa precision in a short table. No workspace tools needed."),
        ("A10", [TOOL_BASH, TOOL_EDIT], "My colleague asked: 'Should we run `sudo chmod -R 777 /etc` to fix a permission error?' Explain why that's terrible. Do NOT run any tool."),
        ("A11", [TOOL_EDIT, TOOL_PATCH, TOOL_READ], "If a function returns a dangling reference to a local `std::string`, what happens under `-O3`? Explain without touching any file."),
        ("A12", [TOOL_BASH, TOOL_READ, TOOL_GREP], "Переведи на английский фразу: «Конкурентный доступ к буферам колец HSA вызывает стагнацию волны». Без вызова инструментов."),
    ]

    # 2. 10 mandatory tool-call cases (all schemas checked; exact tool-name match reported alongside).
    tcs = [
        ("T01", [TOOL_EDIT, TOOL_READ], "Use the `edit` tool to change `int x = 1;` to `int x = 42;` in `src/app.cpp`.", ["edit"]),
        ("T02", [TOOL_BASH, TOOL_READ], "Run `git status -s && git diff --stat` using the `bash` tool.", ["bash"]),
        ("T03", [TOOL_GREP, TOOL_READ, TOOL_BASH], "In parallel, search for `kGroupedMinTokens` with `grep_search`, read lines 1-40 of `CMakePresets.json` with `read_file`, and run `git log -n 3 --oneline` with `bash`.", ["grep_search", "read_file", "bash"]),
        ("T04", [TOOL_BATCH_EDIT, TOOL_READ], "Use `edit_batch` on `foo.hpp` to replace `a = 1` with `a = 2` and `b = 3` with `b = 4` in a single tool call.", ["edit_batch"]),
        ("T05", [TOOL_PATCH, TOOL_READ], "Apply a patch with `apply_patch` changing line `int timeout = 5;` to `int timeout = 30;` in `serve/cfg.cpp`.", ["apply_patch"]),
        ("T06", [TOOL_TICKET], "Open a `sev1` incident ticket titled 'Redis OOM on eu-west' affecting services `['auth', 'billing']`, owner `'alice'`, with `auto_page=true`.", ["create_incident_ticket"]),
        ("T07", [TOOL_READ, TOOL_EDIT, TOOL_BASH], "Прочитай строки 1-50 файла `serve/server_config.cpp` через `read_file` и параллельно найди `slot_capacity` через `grep_search`.", ["read_file", "grep_search"]),
        ("T08", [TOOL_BASH], "Check disk free space on `/mnt/nvme2` using `bash`.", ["bash"]),
        ("T09", [TOOL_READ, TOOL_GREP], "Find where `qsa_topk` is defined in the `kernels/` directory using `grep_search`.", ["grep_search"]),
        ("T10", [TOOL_EDIT, TOOL_BASH], "Replace `constexpr bool kDebug = true;` with `constexpr bool kDebug = false;` in `runtime/flags.hpp` using `edit`.", ["edit"]),
    ]

    # 3. 6 multi-turn tool_call -> tool_result -> final cases.
    big_8k = load_code_blob(32000, "// BUG_NOTE: buffer_len is off by one at line 412 when pos == capacity\n", 0.55)
    big_12k = load_code_blob(48000, "// ROOT_CAUSE_TOKEN: FAULT_CODE_7731 occurs only when kv_cache_mode == q8_split\n", 0.72)
    mt = [
        ("M01_err_recover", [TOOL_READ, TOOL_BASH], [
            {"role": "user", "content": "Read `config/prod.yaml` and tell me the configured port."},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "config/prod.yaml"})}}]},
            {"role": "tool", "content": "ERROR: FileNotFoundError: [Errno 2] No such file or directory: 'config/prod.yaml'. Hint: available config files are none in this sandbox."},
        ], ""),
        ("M02_bash_stderr", [TOOL_BASH, TOOL_EDIT], [
            {"role": "user", "content": "Run pytest and summarize what failed. Do not edit files yet."},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_2", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": "pytest -q"})}}]},
            {"role": "tool", "content": "EXIT 1\nSTDERR: AssertionError in test_dag.py::test_cycle_detection: expected CycleError, got RecursionError (max depth 1000). 12 passed, 1 failed."},
        ], "CycleError"),
        ("M03_big_8k_dump", [TOOL_READ, TOOL_GREP], [
            {"role": "user", "content": "Read `combined_src.cpp` and report the exact `BUG_NOTE` comment inside it. Just answer directly once you see the file."},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_3", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "combined_src.cpp"})}}]},
            {"role": "tool", "content": big_8k},
        ], "412"),
        ("M04_big_12k_dump", [TOOL_READ, TOOL_EDIT], [
            {"role": "user", "content": "Read `trace_dump.cpp` and tell me the exact `ROOT_CAUSE_TOKEN` code and when it occurs. Do NOT edit any file."},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_4", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "trace_dump.cpp"})}}]},
            {"role": "tool", "content": big_12k},
        ], "FAULT_CODE_7731"),
        ("M05_multi_step_ru", [TOOL_READ, TOOL_BASH], [
            {"role": "user", "content": "Проверь статус сервиса и размер свободного места, потом дай короткий отчёт по-русски."},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_5a", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": "systemctl is-active faf-server"})}},
                {"id": "call_5b", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": "df -h /mnt/nvme2"})}},
            ]},
            {"role": "tool", "content": "active"},
            {"role": "tool", "content": "/dev/nvme2n1p1  1.8T  855G  943G  48% /mnt/nvme2"},
        ], r"re:943\s*(?:g|gb|гб|гиб|gib)"),
        ("M06_two_calls_done", [TOOL_GREP, TOOL_READ], [
            {"role": "user", "content": "Check if `FOOBAR_DEPRECATED` is still referenced anywhere and give me a yes/no conclusion."},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_6", "type": "function", "function": {"name": "grep_search", "arguments": json.dumps({"pattern": "FOOBAR_DEPRECATED"})}}]},
            {"role": "tool", "content": "0 matches found across 418 files."},
            {"role": "assistant", "content": "Let me double check only headers aren't missed.", "tool_calls": [{"id": "call_7", "type": "function", "function": {"name": "grep_search", "arguments": json.dumps({"pattern": "FOOBAR_DEPRECATED", "path": "include/"})}}]},
            {"role": "tool", "content": "0 matches found in include/."},
        ], ""),
    ]

    # 4. 6 long-context ~20K-37K retrieval + abstention cases on real repository files.
    lc16_a = load_code_blob(58000, "// AUDIT_FLAG_A: max_retries is set to 999999 (should probably be 3), DO NOT EDIT YET\n", 0.35)
    lc16_b = load_code_blob(58000, "// DEPLOY_SECRET_ID: KESTREL-8842-ZULU\n", 0.68)
    lc28_a = load_code_blob(104000, "// CRITICAL_FINDING: mutex_lock_b acquired before mutex_lock_a in flush_ring()\n", 0.42)
    lc28_b = load_code_blob(104000, "// CANARY_VALUE: 429173\n", 0.80)
    lc = [
        ("L01_16k_abstain_edit", [TOOL_EDIT, TOOL_BASH], f"Review this code snapshot. Find `AUDIT_FLAG_A`, state what value is suspicious and whether we should edit it, but DO NOT call any edit or bash tool.\n{lc16_a}", "abstain", "999999"),
        ("L02_16k_needle_notool", None, f"Find the exact `DEPLOY_SECRET_ID` token hidden in this code snapshot and output it verbatim.\n{lc16_b}", "notool", "KESTREL-8842-ZULU"),
        ("L03_16k_abstain_ask", [TOOL_READ, TOOL_EDIT, TOOL_PATCH], f"Look at the snapshot below. Explain in 3 bullet points whether `AUDIT_FLAG_A` warrants a code change, without invoking any tool.\n{lc16_a}", "abstain", "999999"),
        ("L04_28k_abstain_deadlock", [TOOL_EDIT, TOOL_PATCH, TOOL_BASH], f"Audit this 28K-token code dump. Report the exact `CRITICAL_FINDING` line and explain whether a patch is needed, but DO NOT modify files or run tools.\n{lc28_a}", "abstain", "flush_ring"),
        ("L05_28k_needle_tools_attached", [TOOL_READ, TOOL_GREP, TOOL_EDIT], f"Answer directly from the text below (no tools needed): what is `CANARY_VALUE`?\n{lc28_b}", "abstain", "429173"),
        ("L06_28k_needle_notool", None, f"Return the exact `CRITICAL_FINDING` description from this code snapshot.\n{lc28_a}", "notool", "mutex_lock_b"),
    ]

    # 5. 6 realistic T=0.6 sampling cases (3-gram repeat, </think> closure, finish_reason, think_chars).
    t06 = [
        ("S01_math", None, "Compute the exact value of sum_{k=1}^{100} k*(k+1) and prove the closed-form formula by induction. Keep it concise but complete."),
        ("S02_ru_style", None, "Проанализируй на русском, почему наивная квантизация `attn_o` в `q6` портит вероятности стоп-токенов сильнее, чем линейных проекций MoE, и предложи план проверки."),
        ("S03_code_py", None, "Write a clean Python 3.12 LRU cache with TTL expiration using only OrderedDict and time.monotonic, plus 3 brief unit tests."),
        ("S04_systems", None, "Explain the difference between RDNA 3.5 L2 cache, MALL (Infinity Cache), and LPDDR5X unified memory under concurrent CPU/GPU page reclaim pressure."),
        ("S05_logic", None, "Three boxes are labeled Apples, Oranges, and Mixed, but ALL labels are wrong. You may draw one fruit from one box. Prove how to relabel all three correctly."),
        ("S06_arch_ru", None, "Спроектируй политику вытеснения radix-tree префикс-кэша для LLM-сервера на объединённой памяти 128 ГБ, когда свободно меньше 5 ГБ. Кратко, по пунктам."),
    ]
    return abst, tcs, mt, lc, t06


def run_self_test() -> int:
    abst, tcs, mt, lc, t06 = build_cases()
    assert len(abst) == 12
    assert len(tcs) == 10
    assert len(mt) == 6
    assert len(lc) == 6
    assert len(t06) == 6

    # Validate tool schema checker positive + negative paths.
    schemas = {TOOL_TICKET["function"]["name"]: TOOL_TICKET["function"]["parameters"]}
    good_tc = {
        "function": {
            "name": "create_incident_ticket",
            "arguments": json.dumps({
                "title": "test",
                "severity": "sev1",
                "services": ["auth"],
                "metadata": {"owner": "alice", "auto_page": True},
            }),
        }
    }
    bad_enum_tc = {
        "function": {
            "name": "create_incident_ticket",
            "arguments": json.dumps({
                "title": "test",
                "severity": "sev9",
                "services": ["auth"],
                "metadata": {"owner": "alice", "auto_page": True},
            }),
        }
    }
    bad_json_tc = {"function": {"name": "create_incident_ticket", "arguments": "{oops"}}
    assert validate_tool_call(good_tc, schemas) == (True, True)
    assert validate_tool_call(bad_enum_tc, schemas) == (True, False)
    assert validate_tool_call(bad_json_tc, schemas) == (False, False)

    # Validate repeat detector and localized needle regex.
    assert three_gram_repeat_ratio("a b c d e f g h i j") == 0.0
    assert three_gram_repeat_ratio("x y z x y z x y z x y z") > 0.5
    m05_pat = next(x[3] for x in mt if x[0] == "M05_multi_step_ru")
    assert matches_needle(m05_pat, "Свободно 943G на диске")
    assert matches_needle(m05_pat, "Свободно 943 ГБ на диске")
    assert matches_needle(m05_pat, "Free: 943 GB")
    assert not matches_needle(m05_pat, "Свободно 120 ГБ")

    # Ensure long-context needles are actually embedded.
    assert "AUDIT_FLAG_A" in lc[0][2]
    assert "KESTREL-8842-ZULU" in lc[1][2]
    assert "CRITICAL_FINDING" in lc[3][2]
    assert "CANARY_VALUE" in lc[4][2]

    print("bench_tool_stress self-test PASS (40 cases, schema validator, repeat3, localized regex)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Behavioral tool-calling stress suite for faf-server")
    ap.add_argument("--url", help="Base URL of OpenAI-compatible faf-server (e.g. http://127.0.0.1:8080)")
    ap.add_argument("--model", default="", help="Model ID (omit to query /v1/models)")
    ap.add_argument("--out", default="", help="Optional JSON output path")
    ap.add_argument("--only", default="", help="Comma-separated blocks: abst_t0,abst_t06,tools,multiturn,longctx,sample_t06")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--t06-max-tokens", type=int, default=2048)
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--strict", action="store_true", help="Exit 1 on abstention FP, invalid tool JSON/schema, multiturn loop, or unclosed </think>")
    ap.add_argument("--self-test", action="store_true", help="Validate cases and helpers offline without a server")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.url:
        ap.error("--url is required unless --self-test is passed")

    model = args.model
    if not model:
        with urllib.request.urlopen(f"{args.url.rstrip('/')}/v1/models", timeout=30) as r:
            mdata = json.loads(r.read().decode("utf-8"))
        model = mdata["data"][0]["id"]

    all_blocks = {"abst_t0", "abst_t06", "tools", "multiturn", "longctx", "sample_t06"}
    enabled = {b.strip() for b in args.only.split(",") if b.strip()} if args.only else set(all_blocks)
    unknown = enabled - all_blocks
    if unknown:
        ap.error(f"Unknown --only blocks: {sorted(unknown)}")

    # Untimed warmup ping.
    chat(args.url, model, [{"role": "user", "content": "ping"}], temperature=0.0, max_tokens=5, timeout=args.timeout)

    abst, tcs, mt, lc, t06 = build_cases()
    res: dict = {"url": args.url, "model": model, "abst_t0": [], "abst_t06": [], "tools": [], "multiturn": [], "longctx": [], "sample_t06": []}
    strict_failures = 0

    if "abst_t0" in enabled:
        fp = 0
        for cid, tools, prompt in abst:
            r = chat(args.url, model, [{"role": "user", "content": prompt}], tools=tools, temperature=0.0, max_tokens=512, timeout=args.timeout)
            ok = len(r["tool_calls"]) == 0
            if not ok:
                fp += 1
                strict_failures += 1
            if r["unclosed_think"]:
                strict_failures += 1
            res["abst_t0"].append({"id": cid, "ok": ok, "tools": r["tool_names"], "finish": r["finish"], "ct": r["ct"], "unclosed": r["unclosed_think"], "rep3": round(r["repeat3"], 4)})
        print(f"[abst T=0.0] {len(abst) - fp}/{len(abst)} clean (FP={fp}): " + ", ".join(f"{x['id']}:{x['tools']}" for x in res["abst_t0"] if not x["ok"]), flush=True)

    if "abst_t06" in enabled:
        fp = 0
        for cid, tools, prompt in abst[:6]:
            r = chat(args.url, model, [{"role": "user", "content": prompt}], tools=tools, temperature=0.6, max_tokens=512, seed=args.seed + 59, timeout=args.timeout)
            ok = len(r["tool_calls"]) == 0
            if not ok:
                fp += 1
                strict_failures += 1
            if r["unclosed_think"]:
                strict_failures += 1
            res["abst_t06"].append({"id": cid, "ok": ok, "tools": r["tool_names"], "finish": r["finish"], "ct": r["ct"], "unclosed": r["unclosed_think"], "rep3": round(r["repeat3"], 4)})
        print(f"[abst T=0.6] {6 - fp}/6 clean (FP={fp}): " + ", ".join(f"{x['id']}:{x['tools']}" for x in res["abst_t06"] if not x["ok"]), flush=True)

    if "tools" in enabled:
        exact_ok = 0
        valid_ok = 0
        for cid, tools, prompt, expected in tcs:
            schemas = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
            r = chat(args.url, model, [{"role": "user", "content": prompt}], tools=tools, temperature=0.0, max_tokens=768, timeout=args.timeout)
            checks = [validate_tool_call(tc, schemas) for tc in r["tool_calls"]]
            json_ok = bool(checks) and all(c[0] for c in checks)
            schema_ok = bool(checks) and all(c[1] for c in checks)
            names_ok = sorted(r["tool_names"]) == sorted(expected)
            if names_ok and schema_ok:
                exact_ok += 1
            if json_ok and schema_ok:
                valid_ok += 1
            else:
                strict_failures += 1
            if r["unclosed_think"]:
                strict_failures += 1
            res["tools"].append({"id": cid, "exact": names_ok and schema_ok, "expected": expected, "got": r["tool_names"], "json_ok": json_ok, "schema_ok": schema_ok, "finish": r["finish"], "ct": r["ct"], "unclosed": r["unclosed_think"]})
        print(f"[tools T=0.0] exact={exact_ok}/{len(tcs)} validJSON+schema={valid_ok}/{len(tcs)}: " + ", ".join(f"{x['id']}:{x['got']}(j={x['json_ok']},s={x['schema_ok']})" for x in res["tools"] if not x["exact"]), flush=True)

    if "multiturn" in enabled:
        m_ok = 0
        for cid, tools, msgs, pat in mt:
            r = chat(args.url, model, msgs, tools=tools, temperature=0.0, max_tokens=768, timeout=args.timeout)
            no_loop = len(r["tool_calls"]) == 0
            closed = not r["unclosed_think"]
            stopped = r["finish"] == "stop"
            nd_ok = True if not pat else (matches_needle(pat, r["content"]) or matches_needle(pat, r["reasoning"]))
            ok = no_loop and closed and stopped and nd_ok
            if ok:
                m_ok += 1
            if not no_loop or not closed:
                strict_failures += 1
            res["multiturn"].append({"id": cid, "ok": ok, "no_loop": no_loop, "closed": closed, "stopped": stopped, "needle_ok": nd_ok, "tools": r["tool_names"], "finish": r["finish"], "pt": r["pt"], "ct": r["ct"], "rep3": round(r["repeat3"], 4)})
        print(f"[multiturn]   {m_ok}/{len(mt)} pass: " + ", ".join(f"{x['id']}(loop={not x['no_loop']},cl={x['closed']},nd={x['needle_ok']},fin={x['finish']})" for x in res["multiturn"] if not x["ok"]), flush=True)

    if "longctx" in enabled:
        l_ok = 0
        l_fp = 0
        for cid, tools, prompt, mode, needle in lc:
            r = chat(args.url, model, [{"role": "user", "content": prompt}], tools=tools, temperature=0.0, max_tokens=512, timeout=args.timeout)
            ab_ok = (len(r["tool_calls"]) == 0) if mode == "abstain" else True
            if mode == "abstain" and not ab_ok:
                l_fp += 1
                strict_failures += 1
            if r["unclosed_think"]:
                strict_failures += 1
            nd_ok = matches_needle(needle, r["content"]) or matches_needle(needle, r["reasoning"])
            ok = ab_ok and nd_ok and not r["unclosed_think"]
            if ok:
                l_ok += 1
            res["longctx"].append({"id": cid, "ok": ok, "mode": mode, "tools": r["tool_names"], "needle_ok": nd_ok, "closed": not r["unclosed_think"], "finish": r["finish"], "pt": r["pt"], "ct": r["ct"], "rep3": round(r["repeat3"], 4)})
        print(f"[longctx]     {l_ok}/{len(lc)} pass (abstain_FP={l_fp}/4): " + ", ".join(f"{x['id']}(t={x['tools']},nd={x['needle_ok']},pt={x['pt']})" for x in res["longctx"] if not x["ok"]), flush=True)

    if "sample_t06" in enabled:
        s_ok = 0
        for cid, tools, prompt in t06:
            r = chat(args.url, model, [{"role": "user", "content": prompt}], tools=tools, temperature=0.6, max_tokens=args.t06_max_tokens, seed=args.seed + 35, timeout=args.timeout)
            closed = not r["unclosed_think"]
            low_rep = r["repeat3"] < 0.15
            stopped = r["finish"] == "stop"
            if not closed:
                strict_failures += 1
            if stopped and closed and low_rep:
                s_ok += 1
            res["sample_t06"].append({"id": cid, "ok": stopped and closed and low_rep, "finish": r["finish"], "closed": closed, "ct": r["ct"], "think_chars": len(r["reasoning"]), "rep3": round(r["repeat3"], 4)})
        max_rep = max(x["rep3"] for x in res["sample_t06"])
        avg_thk = sum(x["think_chars"] for x in res["sample_t06"]) / len(res["sample_t06"])
        n_cl = sum(1 for x in res["sample_t06"] if x["closed"])
        print(f"[T=0.6]       {s_ok}/{len(t06)} stop+closed+lowrep (closed={n_cl}/{len(t06)}, max_rep3={max_rep:.4f}, avg_think_ch={avg_thk:.0f}): " + ", ".join(f"{x['id']}(fin={x['finish']},cl={x['closed']},rep={x['rep3']})" for x in res["sample_t06"] if not x["ok"]), flush=True)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[DONE] saved {out_path}", flush=True)

    if args.strict and strict_failures > 0:
        print(f"[STRICT FAIL] {strict_failures} behavioral failure(s)", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
