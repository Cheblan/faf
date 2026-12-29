#!/usr/bin/env python3
"""
tools/faf_bench.py: Unified stdlib-only CLI entrypoint for standardized faf-server benchmarks.

Examples:
  python3 tools/faf_bench.py quick --url http://127.0.0.1:5300
  python3 tools/faf_bench.py solo --url http://127.0.0.1:5300 --out solo.json
  python3 tools/faf_bench.py all --url http://127.0.0.1:5300 --out full_bench.json
  python3 tools/faf_bench.py --self-test
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
BENCH_DIR = TOOLS_DIR / "bench"

if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from common import STANDARD_PROMPTS, query_chat_stream, summarize_series, warmup_server  # noqa: E402

ALL_SUITES = ["solo", "prefill", "multislot", "mixed", "agentic", "stress"]


def _http_get_json(url: str, timeout: float = 5.0) -> Optional[Dict[str, Any]]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return None


def discover_model(base_url: str, explicit_model: str) -> str:
    if explicit_model:
        return explicit_model
    data = _http_get_json(f"{base_url.rstrip('/')}/v1/models")
    if isinstance(data, dict):
        items = data.get("data") or []
        if items and isinstance(items[0], dict) and items[0].get("id"):
            return str(items[0]["id"])
    return "unknown"


def check_health_and_disclose(base_url: str) -> Dict[str, Any]:
    health = _http_get_json(f"{base_url.rstrip('/')}/health")
    print("=" * 88)
    print("FAF UNIFIED BENCHMARK SUITE")
    print(f"Target URL    : {base_url}")
    if health:
        status = health.get("status", "unknown")
        model = health.get("model_id") or health.get("model") or "-"
        print(f"Health        : {status} (model={model})")
    else:
        print("Health        : unreachable or /health unavailable")
    print("Cache warning : For sterile T=0.0 determinism and cold-prefill numbers,")
    print("                start faf-server with `prompt-cache = off`.")
    print("=" * 88)
    return health or {}


def run_quick_suite(
    base_url: str,
    model: str,
    trials: int,
    max_tokens: int,
    skip_agentic: bool,
    work_dir: Path,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    print(f"\n[quick] Running untimed warmup ping against {base_url}...")
    if not warmup_server(base_url):
        return {
            "suite": "quick",
            "ok": False,
            "error": "warmup ping failed",
            "duration_s": round(time.monotonic() - t0, 2),
        }

    tasks: Dict[str, Any] = {}
    all_det = True
    en_tps: List[float] = []
    all6_tps: List[float] = []

    for pid, name, prompt, default_max in STANDARD_PROMPTS:
        tok_cap = min(max_tokens, default_max) if max_tokens > 0 else default_max
        tpss: List[float] = []
        ttfts: List[float] = []
        hashes: List[str] = []
        tokens_seen: List[int] = []
        for trial in range(1, trials + 1):
            res = query_chat_stream(
                base_url=base_url,
                prompt=prompt,
                max_tokens=tok_cap,
                temperature=0.0,
                seed=2281488,
                model=model,
            )
            tpss.append(res["decode_tps"])
            ttfts.append(res["ttft_ms"])
            hashes.append(res["sha256"])
            tokens_seen.append(res["tokens"])
            print(
                f"  [{pid}] trial {trial}/{trials}: {res['tokens']} tok | "
                f"TTFT {res['ttft_ms']:.1f} ms | {res['decode_tps']:.2f} tok/s | "
                f"sha256={res['sha256'][:12]}"
            )
        det = len(set(hashes)) == 1
        all_det = all_det and det
        tps_stat = summarize_series(tpss)
        ttft_stat = summarize_series(ttfts)
        all6_tps.append(tps_stat["mean"])
        if pid != "P4":
            en_tps.append(tps_stat["mean"])
        tasks[pid] = {
            "name": name,
            "tokens": tokens_seen[0] if tokens_seen else 0,
            "decode_tps": tps_stat,
            "ttft_ms": ttft_stat,
            "sha256": hashes[0] if hashes else "",
            "deterministic": det,
            "trial_hashes": hashes,
        }

    agentic_ok = True
    agentic_summary: Optional[Dict[str, Any]] = None
    if not skip_agentic:
        out_path = work_dir / "quick_agentic_sanity.json"
        cmd = [
            sys.executable,
            str(TOOLS_DIR / "bench_agentic_tools.py"),
            "--url",
            base_url,
            "--model",
            model,
            "--sanity",
            "--out",
            str(out_path),
        ]
        print(f"\n[quick] Running agentic sanity check (E1..E11)...")
        proc = subprocess.run(cmd)
        agentic_ok = proc.returncode == 0
        if out_path.exists():
            agentic_summary = json.loads(out_path.read_text(encoding="utf-8"))

    en_mean = sum(en_tps) / len(en_tps) if en_tps else 0.0
    all6_mean = sum(all6_tps) / len(all6_tps) if all6_tps else 0.0
    ok = all_det and agentic_ok
    return {
        "suite": "quick",
        "ok": ok,
        "deterministic": all_det,
        "trials": trials,
        "grand_mean_en_tps": en_mean,
        "grand_mean_all6_tps": all6_mean,
        "metric": f"EN {en_mean:.2f} tok/s (all-6 {all6_mean:.2f})",
        "status": "PASS" if ok else ("DET_FAIL" if not all_det else "AGENTIC_FAIL"),
        "tasks": tasks,
        "agentic_sanity": agentic_summary,
        "duration_s": round(time.monotonic() - t0, 2),
    }


def _run_subprocess_suite(
    suite: str,
    cmd: List[str],
    out_path: Path,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    print(f"\n[{suite}] $ {' '.join(cmd)}")
    proc = subprocess.run(cmd)
    duration = round(time.monotonic() - t0, 2)
    payload: Optional[Dict[str, Any]] = None
    if out_path.exists():
        try:
            payload = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[{suite}] Warning: failed to parse {out_path}: {e}", file=sys.stderr)

    metric = "-"
    det_flag: Optional[bool] = None
    if isinstance(payload, dict):
        if suite == "solo":
            en = payload.get("grand_mean_decode_tps")
            a6 = payload.get("grand_mean_all6_decode_tps")
            tasks = payload.get("tasks") or {}
            det_flag = all(bool(t.get("deterministic")) for t in tasks.values()) if tasks else None
            if en is not None:
                metric = f"EN {en:.2f} tok/s" + (f" (all-6 {a6:.2f})" if a6 is not None else "")
        elif suite == "prefill":
            res = payload.get("results") or {}
            if isinstance(res, dict) and res:
                parts = []
                for k in list(res.keys())[:3]:
                    item = res[k]
                    if isinstance(item, dict):
                        wt = item.get("warm_tps")
                        if isinstance(wt, dict) and "mean" in wt:
                            parts.append(f"{k}:{wt['mean']:.0f}")
                if parts:
                    metric = "warm " + ", ".join(parts) + " tok/s"
        elif suite == "multislot":
            res = payload.get("results") or payload.get("scaling") or {}
            if isinstance(res, dict) and res:
                last_key = list(res.keys())[-1]
                item = res[last_key]
                if isinstance(item, dict):
                    agg = item.get("agg_wall_tps") or item.get("aggregate_tps") or item.get("mean_agg_tps")
                    if isinstance(agg, dict):
                        agg = agg.get("mean")
                    if isinstance(agg, (int, float)):
                        metric = f"{last_key} slots: {agg:.1f} tok/s"
        elif suite == "mixed":
            metric = f"{len(payload.get('profiles') or payload.get('results') or {})} profiles"
        elif suite == "agentic":
            metric = f"suite={payload.get('suite', 'AB')}"
        elif suite == "stress":
            summary = payload.get("summary") or {}
            if isinstance(summary, dict) and summary:
                passed = summary.get("passed")
                total = summary.get("total")
                if passed is not None and total is not None:
                    metric = f"{passed}/{total} cases"

    ok = proc.returncode == 0 and (det_flag is not False)
    status = "PASS" if ok else ("DET_FAIL" if det_flag is False else f"EXIT_{proc.returncode}")
    return {
        "suite": suite,
        "ok": ok,
        "returncode": proc.returncode,
        "deterministic": det_flag,
        "metric": metric,
        "status": status,
        "duration_s": duration,
        "data": payload,
    }


def build_suite_command(suite: str, args: argparse.Namespace, model: str, out_path: Path) -> List[str]:
    if suite == "solo":
        return [
            sys.executable,
            str(BENCH_DIR / "bench_solo_sterile.py"),
            "--url",
            args.url,
            "--trials",
            str(args.trials if args.trials is not None else 5),
            "--output",
            str(out_path),
        ]
    if suite == "prefill":
        cmd = [
            sys.executable,
            str(BENCH_DIR / "bench_prefill_scaling.py"),
            "--url",
            args.url,
            "--repo",
            str(args.repo),
            "--output",
            str(out_path),
        ]
        if args.reset_cache:
            cmd.append("--reset-cache")
        return cmd
    if suite == "multislot":
        cmd = [
            sys.executable,
            str(BENCH_DIR / "bench_multislot_scaling.py"),
            "--url",
            args.url,
            "--trials",
            str(args.trials if args.trials is not None else 3),
            "--slots",
            args.slots,
            "--max-tokens",
            str(args.max_tokens),
            "--output",
            str(out_path),
        ]
        if args.include_p4:
            cmd.append("--include-p4")
        return cmd
    if suite == "mixed":
        return [
            sys.executable,
            str(BENCH_DIR / "bench_mixed_concurrency.py"),
            "--url",
            args.url,
            "--trials",
            str(args.trials if args.trials is not None else 3),
            "--output",
            str(out_path),
        ]
    if suite == "agentic":
        cmd = [
            sys.executable,
            str(TOOLS_DIR / "bench_agentic_tools.py"),
            "--url",
            args.url,
            "--model",
            model,
            "--suite",
            args.agentic_suite,
            "--trials",
            str(args.trials if args.trials is not None else 5),
            "--out",
            str(out_path),
        ]
        return cmd
    if suite == "stress":
        cmd = [
            sys.executable,
            str(TOOLS_DIR / "bench_tool_stress.py"),
            "--url",
            args.url,
            "--model",
            model,
            "--out",
            str(out_path),
        ]
        if args.strict:
            cmd.append("--strict")
        if args.only:
            cmd.extend(["--only", args.only])
        return cmd
    raise ValueError(f"unknown suite: {suite}")


def print_summary_table(results: List[Dict[str, Any]]) -> None:
    print("\n" + "=" * 88)
    print(f"{'Suite':<12} | {'Status':<12} | {'Duration':>9} | {'Summary'}")
    print("-" * 88)
    for r in results:
        print(f"{r['suite']:<12} | {r['status']:<12} | {r['duration_s']:>8.1f}s | {r.get('metric', '-')}")
    print("=" * 88)


def run_self_test() -> int:
    """Offline end-to-end validation against an in-process mock OpenAI-compatible server."""

    class MockHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            if self.path == "/health":
                body = json.dumps({"status": "ok", "model_id": "mock-model"}).encode("utf-8")
            elif self.path == "/v1/models":
                body = json.dumps({"data": [{"id": "mock-model"}]}).encode("utf-8")
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            if not req.get("stream"):
                body = json.dumps(
                    {
                        "id": "cmpl-mock",
                        "choices": [{"message": {"role": "assistant", "content": "pong"}}],
                        "usage": {"prompt_tokens": 2, "completion_tokens": 1},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for tok in ("deterministic ", "mock ", "reply"):
                frame = {"choices": [{"delta": {"content": tok}}]}
                self.wfile.write(f"data: {json.dumps(frame)}\n\n".encode("utf-8"))
            final = {
                "choices": [],
                "usage": {"prompt_tokens": 10, "completion_tokens": 3},
                "timings": {"predicted_per_second": 100.0, "prompt_ms": 12.5},
            }
            self.wfile.write(f"data: {json.dumps(final)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        with tempfile.TemporaryDirectory(prefix="faf_bench_selftest_") as td:
            out_json = Path(td) / "report.json"
            url = f"http://127.0.0.1:{port}"
            rc = main(["quick", "--url", url, "--trials", "2", "--max-tokens", "8", "--skip-agentic", "--out", str(out_json)])
            if rc != 0:
                print(f"[self-test] FAIL: rc={rc}", file=sys.stderr)
                return 1
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            if rep.get("model") != "mock-model":
                print(f"[self-test] FAIL: unexpected model {rep.get('model')}", file=sys.stderr)
                return 1
            q = rep["suites"][0]
            if not q.get("ok") or not q.get("deterministic"):
                print(f"[self-test] FAIL: unexpected quick result {q}", file=sys.stderr)
                return 1
            if len(q.get("tasks", {})) != len(STANDARD_PROMPTS):
                print("[self-test] FAIL: expected all 6 standard prompts", file=sys.stderr)
                return 1
    finally:
        srv.shutdown()
        srv.server_close()

    # Also verify all underlying benchmark scripts exist and are valid targets
    for rel in [
        "tools/bench/bench_solo_sterile.py",
        "tools/bench/bench_prefill_scaling.py",
        "tools/bench/bench_multislot_scaling.py",
        "tools/bench/bench_mixed_concurrency.py",
        "tools/bench_agentic_tools.py",
        "tools/bench_tool_stress.py",
    ]:
        if not (REPO_ROOT / rel).is_file():
            print(f"[self-test] FAIL: missing {rel}", file=sys.stderr)
            return 1
    print("[self-test] PASS")
    return 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="faf_bench.py",
        description="Unified stdlib-only CLI for standardized faf-server benchmarks.",
    )
    ap.add_argument("--self-test", action="store_true", help="Run offline end-to-end validation against a mock server")
    sub = ap.add_subparsers(dest="command")

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--url", required=True, help="Base URL of running faf-server (e.g. http://127.0.0.1:5300)")
        p.add_argument("--model", default="", help="Model ID override (default: auto-discover from /v1/models)")
        p.add_argument("--out", default="", help="Write consolidated JSON report to this path")
        p.add_argument("--trials", type=int, default=None, help="Override trial count (default: n=5 solo/agentic, n=3 multislot/mixed)")

    p_quick = sub.add_parser("quick", help="Fast smoke: P1..P6 greedy determinism (n=2) + agentic sanity (E1..E11)")
    add_common(p_quick)
    p_quick.add_argument("--max-tokens", type=int, default=128, help="Max completion tokens per prompt (default: 128)")
    p_quick.add_argument("--skip-agentic", action="store_true", help="Skip E1..E11 agentic sanity check")

    p_solo = sub.add_parser("solo", help="Solo sterile P1..P6 (T=0.0, n=5, dynamic SHA-256)")
    add_common(p_solo)

    p_prefill = sub.add_parser("prefill", help="Prefill context scaling on local source corpus (4k..128k)")
    add_common(p_prefill)
    p_prefill.add_argument("--repo", default=str(REPO_ROOT), help="Path to repo root for non-repeating code corpus")
    p_prefill.add_argument("--reset-cache", action="store_true", help="Drop caches & compact memory before starting")

    p_ms = sub.add_parser("multislot", help="Multi-slot concurrency scaling (default 1,2,4 slots, T=0.6, n=3)")
    add_common(p_ms)
    p_ms.add_argument("--slots", default="1,2,4", help="Comma-separated slot counts (e.g. 1,2,4,6,8,12,16)")
    p_ms.add_argument("--max-tokens", type=int, default=256, help="Max completion tokens per slot (default: 256)")
    p_ms.add_argument("--include-p4", action="store_true", help="Include Russian P4 prompt")

    p_mix = sub.add_parser("mixed", help="Mixed decode + prefill isolation (3D+1P / 2D+2P / 1D+3P, n=3)")
    add_common(p_mix)

    p_ag = sub.add_parser("agentic", help="Agentic tool-call suite E1..E11 (n=5)")
    add_common(p_ag)
    p_ag.add_argument("--agentic-suite", choices=["A", "B", "C", "AB"], default="AB", help="Agentic suite selection")

    p_st = sub.add_parser("stress", help="Behavioral tool-calling stress suite (40 cases / 46 requests)")
    add_common(p_st)
    p_st.add_argument("--strict", action="store_true", help="Fail on abstention FP, invalid JSON/schema, loop, or unclosed </think>")
    p_st.add_argument("--only", default="", help="Comma-separated blocks (abst_t0,abst_t06,tools,multiturn,longctx,sample_t06)")

    p_all = sub.add_parser("all", help="Run solo, prefill, multislot, mixed, agentic, and stress suites")
    add_common(p_all)
    p_all.add_argument("--repo", default=str(REPO_ROOT), help="Path to repo root for prefill corpus")
    p_all.add_argument("--reset-cache", action="store_true", help="Drop caches & compact memory before prefill suite")
    p_all.add_argument("--slots", default="1,2,4", help="Comma-separated slot counts for multislot")
    p_all.add_argument("--max-tokens", type=int, default=256, help="Max completion tokens per slot for multislot")
    p_all.add_argument("--include-p4", action="store_true", help="Include Russian P4 prompt in multislot")
    p_all.add_argument("--agentic-suite", choices=["A", "B", "C", "AB"], default="AB", help="Agentic suite selection")
    p_all.add_argument("--strict", action="store_true", help="Pass --strict to stress suite")
    p_all.add_argument("--only", default="", help="Pass --only to stress suite")

    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()
    if not args.command:
        print("faf_bench.py: missing subcommand (try: --help or --self-test)", file=sys.stderr)
        return 2

    args.url = args.url.rstrip("/")
    health = check_health_and_disclose(args.url)
    model = discover_model(args.url, args.model)
    print(f"Model ID      : {model}")

    suites = ALL_SUITES if args.command == "all" else [args.command]
    results: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="faf_bench_") as td:
        work_dir = Path(td)
        for s in suites:
            if s == "quick":
                res = run_quick_suite(
                    base_url=args.url,
                    model=model,
                    trials=args.trials if args.trials is not None else 2,
                    max_tokens=args.max_tokens,
                    skip_agentic=args.skip_agentic,
                    work_dir=work_dir,
                )
            else:
                out_path = work_dir / f"{s}.json"
                cmd = build_suite_command(s, args, model, out_path)
                res = _run_subprocess_suite(s, cmd, out_path)
            results.append(res)

    print_summary_table(results)

    if args.out:
        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "url": args.url,
            "model": model,
            "health": health,
            "prompt_cache_note": "Sterile T=0.0 determinism and cold prefill require prompt-cache = off.",
            "suites": results,
        }
        out_file = Path(args.out)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[REPORT] Saved consolidated JSON to {out_file}")

    return 0 if all(r.get("ok") for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
