# `tools/` Overview

Tools are grouped by purpose so users benchmarking a running server do not have to wade through kernel harnesses or quantization scripts.

## 1. User-facing server benchmarks (`tools/faf_bench.py`)

Single stdlib-only CLI entrypoint covering all standardized HTTP E2E suites (no hardcoded hostnames, ports, or model paths):

```bash
python3 tools/faf_bench.py quick --url http://127.0.0.1:5300
python3 tools/faf_bench.py all   --url http://127.0.0.1:5300 --out bench_report.json
```

Subcommands: `quick`, `solo`, `prefill`, `multislot`, `mixed`, `agentic`, `stress`, `all`. Run `python3 tools/faf_bench.py --self-test` for offline validation against an in-process mock server.

Underlying suite scripts live in `tools/bench/` (`bench_solo_sterile.py`, `bench_prefill_scaling.py`, `bench_multislot_scaling.py`, `bench_mixed_concurrency.py`, `bench_ab_quant.py`, `common.py`), plus `tools/bench_agentic_tools.py` and `tools/bench_tool_stress.py`.

## 2. Production server, converters & build helpers

- `faf-server.cpp` — main HTTP inference server.
- `convert_*.cpp`, `convert_common.hpp`, `transcode_ngram_table.cpp`, `extract_faf_experts.cpp`, `inspect_faf.cpp` — `.faf` and n-gram table utilities.
- `audit_kernels.py` — register-spill gate run in CI.
- `embed_presets.py` — embeds built-in uncensor presets at build time.
- `import_hierophant_gguf.py`, `gen_readme_banners.py`, `reqlog.sh`.

## 3. Developer microbenchmarks (`tools/microbench/`)

Standalone C++/HIP kernel, scheduler, and replay harnesses (built via CMake `faf_add_microbench`):

- `bench_arbiter_prefill.cpp`, `bench_dsa_attn.cpp`, `bench_dsa_idx.cpp`, `bench_dsa_tiled.cpp`, `bench_gdp_replay.cpp`, `bench_hc.cpp`, `bench_ht4.cpp`, `bench_ht4_prefill.cpp`, `bench_linear_m.cpp`, `bench_logprob.cpp`, `bench_moe_small_t.cpp`, `bench_moe_uniq.cpp`, `bench_prefill_ideas.cpp` (+ `prefill_ideas_ring.hip`), `bench_suffix_replay.cpp` (+ `make_suffix_replay_corpus.py`, `make_suffix_replay_suite.py`), `bench_token_mask.cpp`, `bench_wmma_packed.cpp`.

## 4. Quality, quantization & calibration

- Accuracy evaluators: `eval_ppl_kld.cpp`, `eval_href_faf.cpp`, `dump_logits.cpp`.
- Calibration corpus & renderers: `calib/`.
- Quantizers & simulators: `quantize_*.py`, `sim_*.py`, `solve_qwen_quant.py`, `ht4_quant_lib.py`, `ht_trellis/`, `dump_mistral5_moe_lat.cpp`, `extract_*_uncensor.*`.

## 5. Tests

- C++/HIP unit & GPU tests: `test_*.cpp`, `test_wmma_decode_order.hip`, `check_stream_calls.cpp`, `check_text_end_guard.cpp`, `test_support.hpp`.
- Python tests: `test_ht3_quant.py`, `test_metrics.py`, `test_slot_routing.py`, `test_vision_responses.py`, `lm_head_lora_ref.py`.
