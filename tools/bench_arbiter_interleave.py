#!/usr/bin/env python3
# Phase 1 gate 2 benchmark: LLM decode inter-token latency p95 with vs without a concurrent image render.
#
# Proves the arbiter interleave: with the render running, decode should keep streaming (its inter-token p95 stays
# close to the no-render baseline) instead of freezing for the whole render.
#
# Usage: bench_arbiter_interleave.py <base_url> <steps> <W> <H> [chat_tokens]
#   e.g.  bench_arbiter_interleave.py http://127.0.0.1:5399 8 1024 1024 200
import base64, json, sys, threading, time, urllib.request

BASE = sys.argv[1].rstrip("/")
STEPS = int(sys.argv[2]); W = int(sys.argv[3]); H = int(sys.argv[4])
N_TOK = int(sys.argv[5]) if len(sys.argv) > 5 else 200

def post(path, body, stream=False):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=600)

def model_id():
    with post("/v1/models", {}) if False else urllib.request.urlopen(BASE + "/v1/models", timeout=10) as r:
        return json.load(r)["data"][0]["id"]

def stream_decode(mid, n_tok):
    """Run a streaming chat completion; return inter-token ms list."""
    body = {"model": mid, "max_tokens": n_tok, "stream": True,
            "messages": [{"role": "user", "content": "Count from one to a large number, one number per line."}]}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    gaps = []
    with urllib.request.urlopen(req, timeout=600) as r:
        last = None
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except Exception:
                continue
            ch = (obj.get("choices") or [{}])[0]
            delta = ch.get("delta") or {}
            text = delta.get("content") or ch.get("content") or ""
            if text or ch.get("finish_reason"):
                now = time.perf_counter()
                if last is not None:
                    gaps.append((now - last) * 1000.0)
                last = now
    return gaps

def pct(v, q):
    if not v:
        return float("nan")
    s = sorted(v)
    return s[min(len(s) - 1, int(q * len(s)))]


def p95(v):
    return pct(v, 0.95)

def render_thread():
    body = {"prompt": "A red fox in a snowy forest", "steps": STEPS, "width": W, "height": H, "seed": 7}
    req = urllib.request.Request(BASE + "/v1/images/generations", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        r.read()

mid = model_id()
print(f"model={mid} steps={STEPS} size={W}x{H} chat_tokens={N_TOK}")

# Baseline: no render.
base = stream_decode(mid, N_TOK)
if base:
    print(f"baseline  decode: n={len(base)} p50={pct(base,0.5):.1f}ms p95={p95(base):.1f}ms max={max(base):.1f}ms")
else:
    print("baseline: no tokens")

# During render: start a render, let it warm up, then decode.
rstart = time.perf_counter()
t = threading.Thread(target=render_thread, daemon=True)
t.start()
time.sleep(3.0)  # render is now running
during = stream_decode(mid, N_TOK)
t.join()
rend = time.perf_counter()
if during:
    print(f"render wall: {rend - rstart:.1f}s")
    print(f"during    decode: n={len(during)} p50={pct(during,0.5):.1f}ms p95={p95(during):.1f}ms "
          f"max={max(during):.1f}ms")
else:
    print("during: no tokens")
