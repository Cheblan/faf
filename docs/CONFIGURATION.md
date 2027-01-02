# Server Configuration Guide (`faf-server.conf`)

This manual provides an in-depth reference for configuring the **faf** high-throughput LLM inference engine on AMD Strix Halo unified memory architecture (gfx1151 / Zen 5, 128 GB LPDDR5X-8533).

---

## 1. Syntax, Precedence, and Validation Rules

### 1.1 File Syntax
- **Format:** Key-value pairs structured as `key = value` (one setting per line).
- **Whitespace:** Whitespace around `=` is ignored (`chunk = 4096` is identical to `chunk=4096`).
- **Comments:** The `#` character marks comments anywhere on a line. Empty or whitespace-only lines are ignored.
- **Paths:** All filesystem paths defined in configuration files **must be absolute**. Relative paths depend on the invoker's working directory and are rejected at startup.
- **Booleans:** Flags take strictly `on` or `off`. Values such as `true`, `false`, `1`, or `0` are rejected by the strict parser.

### 1.2 Configuration Precedence
Engine configuration follows a strict layered precedence model:

```text
Built-in C++ Defaults < --config file1 < --config file2 < ... < CLI Flags (--key value)
```

1. **Built-in Defaults:** Compiled into `faf_server_options()` (`serve/server_config.cpp`).
2. **Configuration Files (`--config PATH`, repeatable):** Loaded left-to-right; later files override earlier ones while keeping duplicate keys within the same file as an error. This lets you keep your local overrides separate from the repo config:
   ```sh
   faf-server --config deploy/faf-server.conf --config deploy/my.conf
   ```
   If `--config` is omitted, the server operates on built-in defaults.
3. **Command-Line Flags (`--key value`):** Possess the highest precedence and override all configuration file entries and defaults.
4. **Home-Directory Tilde Expansion (`~/`):** Both `--config` and all `Path` / `PathOrOff` options (in config files and CLI flags) expand a leading `~` or `~/` using `$HOME` before absolute-path validation.

### 1.3 Strict Validation Invariant
The engine **never silently ignores unknown or invalid configuration options**. Any configuration defect causes an immediate, fatal startup abort naming the offending file, line number, or CLI flag:
- Unknown keys (protects against typos such as `total_slots` instead of `total-slots`).
- Duplicate keys in the file or across command-line flags.
- Lines missing an `=` delimiter or defining empty values.
- Type mismatches or numbers outside their physical allowed ranges `[lo, hi]`.
- Unreadable or missing configuration files.

---

## 2. Comprehensive Configuration Reference

### 2.1 Model Files & Binary Formats

`<models_dir>` defaults to `$FAF_MODELS_DIR`, else `~/models/strix-infer` (`/models` in `cfgcheck` / containers).

| Key | Type | Options | Default | Description |
| :--- | :---: | :---: | :---: | :--- |
| `weights` | `Path` | Valid file path | `<models_dir>/converted/Qwen3.8-Flash-Next.U-gdn_in-g128/weights.faf` | Absolute path to quantized base model weights in `.faf` binary format (FAF unified tensor layout). |
| `ngram` | `Path` | Valid file path | `<models_dir>/converted/Qwen3.8-Flash-Next.ngram-q8/ngram.table` | Absolute path to the prefix n-gram lookup table (int8 rows) powering the Prefix Lookahead Engine (PLE). |
| `tokenizer` | `Path` | Valid file path | `<models_dir>/Qwen3.8-Flash-Next/tokenizer.json` | Absolute path to the HuggingFace `tokenizer.json` or Mistral `tekken.json` vocabulary file. |
| `vision` | `PathOrOff` | Path to `vision.faf` / `vision.strixw`, `on`, `off` | `off` | Enables multimodal vision encoder (accepts `data:` URL images). Set an explicit path to the vision weights file (e.g. `/models/.../vision.faf`). Legacy `on` loads sibling `vision.faf` beside `--weights`, or `vision.strixw` fallback on Qwen models. When `off`, image parts return HTTP 400 and vision kernels are not loaded. |
| `vision-preprocess-limit` | `Int` | `1` to `16` | `2` | Maximum concurrent images processed (decode, resize, patch tensor pack) across request threads. Protects against host RAM memory spikes. Requests exceeding the limit receive a retryable HTTP 503. |
| `lora` | `PathOrOff` | Adapter directory, `off` | `off` | PEFT LoRA adapter directory (`adapter_config.json` + `adapter_model.safetensors`). Deprecated alias: `lm-head-lora`. Applies `y = W*x + scale*B*(A*x)` in FP32 FMA at run time without modifying quantized weights or MTP drafts. Supports `lm_head` and multi-layer linear targets across `qwen4exp`, `qwen4moe`, and `mistral5`. Hidden-layer LoRAs keep Split-RaBitQ enabled; `lm_head` LoRA disables Split-RaBitQ fail-closed. `off` = exact Bit-ID no-op. See Section 7. |
| `lora-scale` | `Number` | `0` to `8.0` | `1` | Strength multiplier on the adapter's own `lora_alpha / r` (rsLoRA: `/ sqrt(r)`). Deprecated alias: `lm-head-lora-scale`. `0` = exact Bit-ID no-op (adapter is still validated at startup); ignored while `lora = off`. |

---

### 2.2 Network & HTTP Server

| Key | Type | Options | Default | Description |
| :--- | :---: | :---: | :---: | :--- |
| `host` | `Text` | IP address or hostname | `0.0.0.0` | Network interface address to bind and listen for incoming HTTP connections. |
| `port` | `Int` | `1` to `65535` | `5300` | TCP port for HTTP/REST and WebSocket endpoints. |
| `model-id` | `Text` | Any non-empty string | `qwen3.8-flash-next` | Model identifier string reported by `/v1/models` and completion responses. |
| `model-aliases` | `TextOrOff` | Comma-separated strings, `off` | `off` | Additional model aliases for `/v1/models` to ensure client compatibility (e.g. `gpt-4o,qwen-turbo`). |
| `api-key` | `TextOrOff` | Secret token string, `off` | `off` | Optional API key required for client requests, sent as `Authorization: Bearer <key>` or `x-api-key: <key>` (the Anthropic clients' header). `off` disables authentication. |
| `request-read-timeout-s` | `Int` | `1` to `3600` | `30` | Maximum socket idle time (seconds) while request body is streaming before aborting with HTTP 408. |
| `log-level` | `Text` | `error`, `warn`, `info`, `debug` | `info` | Logging verbosity: `error`, `warn`, `info` (startup summary, the settings that differ from their defaults, and one `start` + one `done` line per request), or `debug` (adds every setting, the memory breakdown, and each request's routing / resume / sampling / MTP / suffix / PLE / cache detail lines). See 2.2.1. |
| `log-format` | `Text` | `text`, `json` | `text` | Log line format: `text` (under systemd the journal's `<N>` priority prefix; run by hand a timestamp and an `INF`/`WRN`/`ERR`/`DBG` tag, colored on a terminal unless `NO_COLOR` is set) or `json` (one object per line for log aggregators). See 2.2.1. |
| `capture-dir` | `PathOrOff` | Valid directory path, `off` | `off` | Debug capture directory for each request's token IDs and MTP steps. `off` disables capture. |

#### 2.2.1 Log Lines

Every line about a request carries `req=<id> slot=<n>` (`slot=-` before the request has a slot: `queued`, `wait`, `failed`), so the lines of concurrent requests on several slots read apart. At `info`, a request is two lines:

```text
2026-12-06 14:03:11.123 INF req=12 slot=1 start   POST /v1/chat/completions stream=1 prompt=3379 cached=0 max=1024 T=0
2026-12-06 14:03:17.807 INF req=12 slot=1 done    stop total=6.68s ttft=1.27s prefill=2669t/s gen=464tok@85.5t/s mtp=78.4%
```

`done` also shows `queue=` (when it waited), `think=` (reasoning tokens), `calls=` (tool calls), `with=` (when other requests overlapped on sibling slots, e.g. `with=req11(d),req13(p+d)` where `p` = prefill and `d` = decode; omitted when solo) and `err=` (a failed request: an `ERR` line; a cancelled one is `WRN`). `start` also carries `with=` when another request is already running. `prefill=` is shown for prefills of 1,024 new tokens or more. At `debug`, the same request adds `request` (client, body size, model, messages, tools, thinking, sampling, format, images), `slot` (why the dispatcher picked that slot, including size-aware LRU eviction), `resume`, `prefill` (including `shared_chunks=<N>` for chunks sliced to `chunk-shared` due to active sibling decode), `mtp`, `suffix`, `ple`, `guard` and `cache` lines, all prefixed `req=12 slot=1`.

The `request` line's sampling fields are `top_p=`, `top_k=`, then only the ones that are on: `min_p=`, `presence_penalty=`, `frequency_penalty=`, `repetition_penalty=`, `seed=` (when the request set one); `asked=` lists the fields the request set itself (`-`: all server defaults). It also shows, when used: `logit_bias=`, `logprobs=1` (with `top_logprobs=` when alternatives were asked), `tool_choice=` (`required` or the function named), `parallel_tool_calls=0`, `format=`, and for `/v1/completions` `batch=` (prompts), `n=`, `best_of=`, `fim=1` (a `suffix`), `echo=1`.

A request that runs as several generations (chat `n`, completions `n` / `best_of` over each prompt of a batch) keeps one id: each generation has its own `start` and `done` line, the `start` lines ending `job=<i> jobs=<total>` (0-based, in the order submitted), and the full `request` line prints on job 0. A request refused before the engine is one `failed` line (`WRN` for 4xx, `ERR` for 5xx) with `status=` and `err=`; routes that never reach the engine (`/tokenize`, `/detokenize`) log only that line, without `req=`.

Under systemd (stderr connected to the journal), lines start with the syslog priority `<N>` instead of a timestamp and tag: journald keeps its own timestamp, `journalctl -p info` hides debug lines, and errors / warnings are colored by journalctl.

With `log-format = json`, each line is one JSON object (`<N>` still precedes it under systemd, so `MESSAGE` is the bare object):

```json
{"ts":"2026-12-06T14:03:17.807+01:00","level":"info","req":12,"slot":1,"event":"done","finish":"stop","total_s":6.68,"ttft_s":1.27,"prefill_tps":2669,"gen_tok":464,"gen_tps":85.5,"mtp_pct":78.4}
```

`req` / `slot` / `event` are present only when the line has them (`"slot":null` before a slot is assigned); `"peers":[{"req":11,"slot":0,"phase":"decode"},...]` appears on `start`/`done` when sibling slots overlapped; a numeric field's unit is in its key (`_s`, `_tps`, `_pct`, `_kb`); prose lines carry `"msg"`. One request's lines: `tools/reqlog.sh <id>` (the journal of the `faf-server` user unit; `FAF_UNIT` names another, `FAF_LOG=<file>` or `< file` reads a log file), for either format.

---

### 2.3 Slot Memory & Unified Memory Architecture (UMA)

| Key | Type | Options | Default | Description |
| :--- | :---: | :---: | :---: | :--- |
| `total-slots` | `Int` | `1` to `16` | `4` | Number of concurrent sessions sharing the KV pool. |
| `slot-capacity`<br>*(deprecated alias: `capacity`)* | `Int` | `4096` to `1048576` | `262144` | Context capacity per slot in tokens (256K tokens per active slot). |
| `total-capacity` | `Int` | `0` to `16777216` | `1048576` | Global physical capacity ceiling across all slots (4 slots x 262,144 = 1,048,576 tokens). `0` = unconstrained by a global ceiling. |
| `kv-cache` | `Text` | `bf16z`, `bf16`, `q8` | `bf16z` | KV cache format: `bf16z` (default, 0-ULP lossless 12-bpw, ~76% of BF16 memory), `bf16` (uncompressed lossless), or `q8` (~56% of BF16 memory, lossy). |
| `rope-yarn-factor` | `Number` | `1.0` to `8.0` | `1` | Context extension multiplier using YaRN: positions = 262,144 x factor. `1` uses trained RoPE without scaling. |

---

### 2.4 Prefill Scheduling & Interleaving (Pareto Frontier)

| Key | Type | Options | Default | Description |
| :--- | :---: | :---: | :---: | :--- |
| `chunk` | `Int` | `1` to `16384` | `8192` | Solo prefill quantum in tokens. Matches the RDNA 3.5 compute saturation knee (40 CUs / 20 WGPs), maximizing GEMM bandwidth. |
| `chunk-shared` | `Int` | `0` to `16384` | `256` | Prefill quantum used when another slot is actively decoding. Text prefills run chunks of up to 2,048 tokens instead and pause each between two layers/blocks, once per `chunk-shared` tokens, so decode steps run in the pauses. A prompt with fewer than 2,048 tokens left runs in the pauses too, in chunks of `chunk-shared`. `0` = always full chunk. |
| `prefill-yield` | `Int` | `1` to `16` | `2` | Number of decode verify batches executed between exclusive `chunk-shared` prefill chunks while other slots are actively decoding (`1` = yield after every decode batch, `2` = balanced decode responsiveness and prefill throughput; short prefills with `< 1024` attained and runnable rows yield at most `1` batch). |
| `share-running-prefill` | `OnOff` | `on`, `off` | `off` | A text prompt whose start (1,024 tokens or more) another slot is prefilling right now waits for that state instead of computing the same tokens again. It gives up when that prefill is late by more than computing them would take. Several slots only. Helps agents that start in parallel with the same new system prompt; prompts without a common start are not affected. |

Among waiting prefills, the one with the fewest rows prefilled so far for its request goes first. At most four chunks of other prompts run past a waiting one (a bound that holds while at most five prefills wait). A chunk that starts while a long prompt is between its own chunks does not count against that bound, so a stream of short prompts can slow a long one to one chunk in six when no slot is decoding (one in five when one is). After a chunk the GPU may wait up to 2 ms for the slot that just ran it, so that its next chunk can still go first.

---

### 2.5 Compute Precision (Retired Options)

**`gdn-precision`, `attention-precision`, and `gdp-precision` have been removed.** All model families now unconditionally run exact compute paths (scaled `FP16 hi+lo` GDN Option 1B, `bf16x2` attention `P_hi + P_lo`, and exact FP32 GDP scan). Passing any of these legacy keys in a config file or on the CLI logs a startup warning and is ignored. The default KV cache format is `kv-cache = bf16z` (`bf16` uncompressed lossless and `q8` lossy remain explicit opt-ins).

---

### 2.6 Multi-Token Prediction (MTP) Speculative Drafting

| Key | Type | Options | Default | Description |
| :--- | :---: | :---: | :---: | :--- |
| `mtp` | `OnOff` | `on`, `off` | `on` | Enables hardware speculative decoding via the decoupled MTP draft head. |
| `mtp-draft` | `Int` | `1` to `15` | `7` | Maximum speculative chain length per verification pass (up to 7 candidate tokens). |
| `suffix-draft` | `OnOff` | `on`, `off` | `on` | Model-free suffix drafting (SuffixDecoding, arXiv 2411.04975): when the MTP head's first draft agrees with the continuation of the context's longest earlier repeat (code re-emitted from a file, tool-call arguments, paths, quoted text), that continuation is verified instead of the head's chain. **Lossless** — the verify decides every token (greedy: argmax; `T > 0`: Leviathan with a point-mass `q`). See Section 6. |
| `suffix-draft-max` | `Int` | `1` to `15` | `10` | Most suffix tokens per verify. The length itself is chosen per step from the calibrated verify cost curve and the online acceptance estimate. Solo verify has `1 + N <= 16` rows (`M <= 16` uses decode, `M >= 17` uses WMMA). |
| `suffix-min-match` | `Int` | `3` to `16` | `4` | Minimum backward match length (tokens) required to trigger a suffix draft. `4` suppresses noisy 3-token false hits in free-form prose while preserving full speedup on code/diff/tool-call spans. |
| `mtp-margin` | `Number` | `0.0` to `100.0` | `1.5` | Base logit margin between top-1 and top-2 candidates under greedy decoding (T = 0). Candidate is drafted only if logit_1 - logit_2 >= margin. |
| `mtp-escalating-margin` | `OnOff` | `on`, `off` | `on` | Increases margin threshold with each successive step in the draft chain to suppress tail hallucinations. |
| `mtp-margin-slope` | `Number` | `0.0` to `10.0` | `0.08` | Margin increase per draft step: margin_k = margin_0 + k * slope. |
| `mtp-gate-rule` | `Text` | `cost`, `margin` | `cost` | Gating rule for greedy decoding (T = 0): `cost` or `margin` (both produce identical lossless greedy output). |
| `sampled-gate` | `Text` | `cost`, `margin` | `cost` | Gating rule for stochastic sampling (T > 0): `cost` (evaluates expected time speedup using empirical verify latency tables) or `margin`. |
| `mtp-lut-mode` | `Text` | `auto`, `static` | `auto` | MTP cost-gating acceptance model: `auto` (online LUT) or `static` (`mtp-alpha`/`mtp-beta`/`mtp-bias`). |
| `mtp-speculative` | `Text` | `auto`, `on`, `off` | `auto` | Leviathan lossless speculative sampling at `T > 0` (exact target distribution; never runs at `T = 0`, bit-identity untouched): `auto` (on when `T > 0` and backend exposes draft candidates; works with any `top_k`/`top_p`/`min_p`), `on` (same as `auto`), or `off` (argmax drafts only; slower at `T > 0`, keep `auto`/`on`). |
| `mtp-vocab-filter` | `Text` | `auto`, `all`, `en`, or `en+<blocks>` | `auto` | Lossless draft-head vocabulary filter. Default `auto` drafts from the `en` rows, and from all rows for a conversation while its recent tokens are in another language. `en` retains ~93,294 rows (core + English/code, lossless since the full 248k verifier is unchanged); `all` retains all 248,320 rows (slower drafting, emits startup warning). Filter mode requires mandatory `en` with blocks combined via `+`: `eu`, `ru` (`cyrillic`), `zh` (`cn`), `ja` (`jp`), `ko` (`kr`), `ar` (`fa`), `other`. See Section 4. |
| `draft-head-2stage` | `OnOff` | `on`, `off` | `on` | Two-Stage Act-PCA MTP draft head (`R=512`, `M_cand=512`, `cap=1024`, exact Q8 gather). **100% lossless** (`KLD = 0.0000`). See Section 5. |
| `lm-head-2stage` | `OnOff` | `on`, `off` | `on` | Subspace-Deflated Split-RaBitQ verify LM head (`z = 8.5`, `x_bits = 6`, `P = K` on `gfx1151`, `sub_R = 256/512/256` with `sub_hi = 64` int8 + `sub_lo` rot-Q4, exact `0-ULP` Q8 Stage-3 rescore). Replaces the legacy Act-PCA `lm_head_2s` head. Supports `top_k 1..20` candidates and `top_k 21..64` / `min_p > 0` shortlist (including non-encouraging penalties `presence >= 0, frequency >= 0, repetition >= 1` at `T > 0`); automatically falls back to Full Q8 on `top_k=0` with `min_p=0`, `top_k > 64` without `min_p`, encouraging penalties, `T=0` with penalties, grammars, `logit_bias`, `logprobs`, FP32, `lm_head` LoRA, or any fail-closed guard trigger. Verified across `3.256T` `(row, token)` pairs/stage (`6.512T` total) with `0` misses at `z = 6.0..8.5`. See Section 5. |
| `mtp-calib` | `OnOff` | `on`, `off` | `on` | Executes automated hardware latency calibration on physical GPU silicon at server startup. |
| `mtp-calib-cache` | `OnOff` | `on`, `off` | `on` | Persists calibrated profile to `<weights_dir>/calibration/<weights_basename>.mtp_calib_cache.json` (fallback: `$CACHE_DIRECTORY` / `$XDG_CACHE_HOME/faf`, legacy `mtp_calib_cache.json` read-only compat) for instant subsequent launches. |
| `mtp-calib-cache-file` | `PathOrOff` | Valid file path, `off` | `off` | Explicit path to calibration JSON file (`off` = automatic based on model directory). |
| `mtp-verify-latencies` | `Text` | `auto` or CSV ms (`T=1..8`) | `auto` | Comma-separated list of verify latencies for `T=1..8` in ms. |
| `mtp-alpha` | `Number` | `0.01` to `10.0` | `0.85` | MTP cost-gating sigmoid temperature scaling factor alpha. |
| `mtp-beta` | `Number` | `-100.0` to `100.0` | `-0.04` | MTP cost-gating sigmoid step penalty factor beta. |
| `mtp-bias` | `Number` | `-100.0` to `100.0` | `0.0` | MTP cost-gating sigmoid bias shift. |
| `mtp-lut-step-penalty` | `Number` | `0.0` to `1.0` | `0.015` | MTP cost-gating empirical LUT step penalty deduction. |
| `mtp-ema-decay` | `Number` | `0.01` to `1.0` | `0.15` | MTP cost-gating Renewal-Reward exponential moving average (EMA) smoothing factor. |

With MTP off on a two-slot server, the arbiter skips the verify wait when one request uses candidates and the other needs full logits for the same vocabulary.
Matching formats and servers with more slots keep the usual wait.

---

### 2.7 Prefix Lookahead Engine (PLE)

| Key | Type | Options | Default | Description |
| :--- | :---: | :---: | :---: | :--- |
| `ngram-cache-rows` | `Int` | `0` to `67108864` | `16777216` | Capacity of hot n-gram table LRU row cache in host RAM (16,777,216 rows, ~2.5 GiB on 35B / ~3.0 GiB on 125B for Q8 tables). Enables instant RAM-tier lookahead without NVMe disk latency. `0` disables row caching. |
| `ngram-in-ram` | `OnOff` | `on`, `off` | `off` | Load the full PLE n-gram table into anonymous THP host RAM (`MAP_ANONYMOUS` + `MADV_HUGEPAGE` + best-effort `mlock`), protected from file page-cache eviction. Forces `ngram-cache-rows = 0` and fails startup fast if the table does not fit in available RAM. |

---

### 2.8 Persistent Multi-Tier Prompt Cache

| Key | Type | Options | Default | Description |
| :--- | :---: | :---: | :---: | :--- |
| `prompt-cache` | `Text` | `on`, `ram`, `off` | `on` | Multi-tier prompt cache mode: `on` (RAM + NVMe), `ram` (RAM-only, zero disk I/O and no shutdown flush), or `off` (disabled without purging disk files). |
| `prompt-cache-save-on-shutdown` | `OnOff` | `on`, `off` | `off` | Exports live slot KV states to the prompt cache before clean shutdown (only active when `prompt-cache = on`; skips `one_shot` requests). |
| `prefix-index` | `OnOff` | `on`, `off` | `on` | GPU paged KV prefix index: shares page-aligned prefixes across requests (`off` disables probe and publish so `--prompt-cache off` stays strictly `cached=0` at aligned chunk sizes). |
| `prompt-cache-dir` | `Path` | Valid directory path | `/models/prompt-cache` | Writable directory on NVMe storage (`O_DIRECT` required) for persistent session state snapshots. Each model/state fingerprint uses its own `<backend>-<pack>-<hash>/` subdirectory so switching models preserves other models' caches; stale entries across models (and legacy root `*.pcache` files) are evicted oldest-first by `mtime` only when total usage exceeds `prompt-cache-gib` or `prompt-cache-disk-free-gib`. Startup probes writability and fails fast if read-only; in containers with `:ro` `/models`, mount a separate `:rw` volume and pass `--prompt-cache-dir /cache`. |
| `prompt-cache-gib` | `Int` | `0` to `65536` | `128` | Maximum combined disk storage allocation (in GiB) across all model subdirectories in `prompt-cache-dir`. When `prompt-cache = on`, setting `0` disables **both** RAM and disk tiers (use `prompt-cache = ram` for RAM only). |
| `prompt-cache-ram-margin-gib`| `Int` | `0` to `4096` | `8` | Host RAM safety floor (in GiB); when free RAM drops below this margin, idle snapshots are flushed from RAM to NVMe. |
| `low-memory` | `Text` | `adapt`, `fail` | `adapt` | Memory governor behavior: `adapt` (smoothly evicts RAM tier caches under pressure) or `fail` (refuses startup if RAM floor is violated). |
| `prompt-cache-idle-s` | `Number` | `0` to `1e7` | `0` | Session idle timeout (seconds) before spilling inactive RAM snapshots to NVMe; `0` = evict-only (write to disk only on RAM pressure or shutdown). |
| `prompt-cache-write-gib-per-hour` | `Number` | `0` to `1e6` | `48` | Maximum disk write bandwidth throttle (GiB/hour) to protect NVMe endurance; `0` = no limit. |
| `prompt-cache-disk-free-gib` | `Int` | `0` to `65536` | `32` | Minimum free disk space floor required before pausing snapshot persistence. |
| `prompt-cache-checkpoints` | `Int` | `1` to `1000` | `16` | Maximum full session checkpoints retained per conversation. |
| `prompt-cache-delta-max-tokens` | `Int` | `0` to `16777216` | `65536` | Token delta ceiling before forcing a fresh full checkpoint snapshot (`0` = save every entry whole). |

#### Size+Frequency-Aware Slot Eviction LRU

When all slots are occupied and a new conversation arrives, the scheduler evicts the idle slot with the highest **effective idle time**:

```text
eff_idle = idle - bonus_scale * (45 * log2(max(N, 4096) / 4096) + 60 * log2(1 + heat * exp(-idle / 300)))
```

- `bonus_scale` is `0.2` when disk-backed `prompt-cache = on` is active (evicting to NVMe is cheap) and `1.0` for `ram` / `off` modes.
- Smaller idle contexts are evicted before large ones, while active (`heat`, capped at `8.0`) sessions are protected.
- `heat` resets to `0` when a request finishes with `stop` or `cancelled` (e.g. a completed subagent), and is preserved across `tool_calls`, `length`, and `error` so active agentic loops stay pinned.
- Because `heat` decays exponentially (`tau = 300 s`), abandoned hot slots never stick indefinitely.

#### Session Affinity, Slot Routing Priority, and Manual Slot Reset

Idle-slot selection follows the strict priority order `cont → sess → soft → empty → lru` (logged on `start` as `why=<...>`):

1. **`cont`:** Exact or saved-`RealignPatch` prefix continuation (`c == n && n < key.size()`, `c >= turn_pos`, or `c >= user_pos`). Ties prefer matching `session_key`. Saved byte-exact `RealignPatch` diffs survive across turns so re-tokenized assistant replies never bounce a conversation onto a neighbor slot.
2. **`sess`:** Optional session affinity (case-insensitive, trimmed, `<= 256` bytes), hashed with 64-bit FNV-1a (`0` mapped to `1`). Raw values are **never** stored or logged (only `sid=<8hex>` on `start`). Ignored for multi-choice requests (`n > 1`) and never causes parallel requests sharing a key to block on a busy slot. Checked in priority order:
   - **HTTP headers:** `X-Session-Id` → `X-Claude-Code-Session-Id` → `X-Opencode-Session` → `X-Session-Affinity` → `X-Ons-Session-Id` → `X-Litellm-Session-Id` → `Helicone-Session-Id` → `X-Conversation-Id` → `X-Task-Id` → `Session-Id` → `Session_Id` → `Thread-Id` → `Conversation_Id`.
   - **JSON body fallbacks** (when no header matches): `prompt_cache_key` → `session_id` → `litellm_session_id` → `metadata.session_id`.
3. **`soft`:** When no header is provided, matches an idle slot with `>= 16,384` tokens only when `c > system_pos + 1,024` and `c > n / 2`, so a new conversation sharing only `system + tools` never steals a live slot.
4. **`empty` / `lru`:** Unused slot, then size+frequency-aware LRU above.

- **Manual idle-slot reset / flush:** `POST /slots/{id}/reset` (same API-key auth as `/set_mtp`; proxied via WebUI `POST /api/slots/{id}/reset`, the `Flush slot` button in WebUI Status, and `f` on the Status tab in `faf tui`) atomically clears an idle slot's KV state, `realign_patches`, and `session_key` (`409 Conflict` if busy, `404` if out of range). `GET /health` reports per-slot `busy`, `idle_s`, `tokens`, and `has_session` (no raw session IDs).
- **SSD-safe prompt caching:** `prompt-cache = on` already writes incremental delta states (`delta_base`) bounded by `write-gib-per-hour`, preventing 200K+ contexts from being discarded during `RAM-only` eviction without excessive NVMe wear.

---

### 2.9 Reasoning & Tool-Calling Guards (Thinking Engine)

| Key | Type | Options | Default | Description |
| :--- | :---: | :---: | :---: | :--- |
| `thinking` | `OnOff` | `on`, `off` | `on` | Enables reasoning output blocks (`<think>...</think>`) for requests that do not specify thinking parameters. |
| `thinking-cap` | `Int` | `0` to `1048576` | `0` | Upper bound on generated thinking tokens (`0` = unconstrained). Forces reasoning termination and triggers answer generation. |
| `thinking-cap-grace` | `Int` | `0` to `65536` | `256` | Token grace period past `thinking-cap` allowing the model to finish its active sentence before closing the block. `0` = hard stop at the cap. |
| `think-nudge` | `OnOff` | `on`, `off` | `on` | Loop detection heuristic. Detects repetitive reasoning patterns and nudges the model to commit to a decision. |
| `tool-loop-guard` | `OnOff` | `on`, `off` | `on` | Exact periodic dead-loop guard for open tool calls (`period<=512`, `run>=8192` exact matching tokens). Aborts with `finish_reason="length"` and drops the incomplete call instead of spinning until client timeout. |
| `think-loop-abort` | `OnOff` | `on`, `off` | `on` | After `think-nudge` exhausts `max_nudges`, aborts a think block stuck in an exact periodic loop (`min_tokens=1024` post-nudge, `period<=512`, `run>=max(4*period, 1024)`) or a full fresh window at `>=95%` self-copy 8-grams with `finish_reason="length"` instead of spinning to `max_tokens`. |
| `think-nudge-rate` | `Number` | `0.01` to `1.0` | `0.25` | Repetition threshold: triggers when 25% of the last 1024 thinking tokens repeat earlier 8-grams. |
| `think-nudge-min-tokens` | `Int` | `1024` to `16777216` | `3072` | Minimum thinking tokens generated before cycle detection activates. |
| `think-nudge-wording` | `Text` | `commit`, `decide` | `commit` | Guidance prompt wording: `commit` (*"... commit to the most promising approach now"*) or `decide` (*"... state my decision and the exact next command"*). |
| `think-end-guard` | `OnOff` | `on`, `off` | `on` | Prevents turn finalization if `<think>` or `<tool_call>` blocks remain open. |
| `text-end-guard` | `OnOff` | `on`, `off` | `on` | Prevents turn finalization in answer text when a message ends mid-heading, mid-code span/fence, on trailing punctuation (`,` `:` `(` `[` `{`), or on a written-out `<tool_call>` tag. See 2.9.1. |
| `think-close-on-call` | `OnOff` | `on`, `off` | `on` | Automatically injects `</think>` before an opened `<tool_call>` if the model initiates a call inside reasoning. |
| `literal-tags` | `AutoOnOff` | `auto`, `on`, `off` | `auto` | Treats tag strings as literal text unless immediately preceded by a newline (guards against hallucinated formatting tags). `auto` picks per model: `off` on `Qwen4-35B-A3B` (it natively emits `</think><tool_call>` without a leading newline), `on` on `Qwen 3.8 Flash Next`. |
| `uncensor-spec` | `Text` | `builtin`, or valid file path | `builtin` | Path to `uncensor_spec.json`, or `builtin` to load the embedded preset (`qwen-uncensor-think`, `qwen4-35b-a3b-uncensor`, or `mistral5-nano-uncensor`) directly from the binary with no filesystem lookup. Both `<model-id>` (stock) and `<model-id>-ablit` (uncensored) are always served from one weight load with isolated KV/prompt-cache keys. Legacy `uncensor` and `uncensor-model-id` options are warned and ignored. |

#### 2.9.1 `text-end-guard` Details

When enabled, `Engine::text_end_guard()` vetoes end-of-turn inside answer text if the parser's last line shows an unfinished shape:
- A heading at a level already used earlier in the answer (e.g. `### 7` after `### 1.`..`### 6.`, not `#### 18`).
- An unclosed inline code span or ```` ``` ```` fence (counted on the parser's full line rather than a 512-byte tail window).
- Trailing `,`, `:`, `(`, `[`, or `{` (not `;`).
- A written-out tool call (`<tool_call>` + `<function=`) outside a code fence — labelled with `faf.written_tool_call: true`, `faf_agg_written_tool_calls_total`, and a warning log line.

Every response also reports refused tail shapes via `faf.cut_tail` (`span` / `fence` / `hashes` / `call` / `punctuation` / `heading`, with `cut_tail_certain: true` when unconditional) and `faf_agg_cut_tails_total{tail=...}`. It arms after 256 answer characters (or 16 for unconditional shapes like open fences, open spans, hashes, or written-out calls), vetoes at most 4 times per turn (requiring text growth between vetoes), and skips turns using `response_format` grammars. Veto counts appear as `faf_agg_text_end_blocked_total` on `/metrics` and `faf.text_end_blocked` on the response (last chunk for SSE). Host-only test: `tools/check_text_end_guard <tokenizer.json>`.

---

### 2.10 Default Sampling Parameters

Used when a request omits `temperature`, `top_p`, or `top_k`. Explicit request fields always override these defaults.

| Key | Type | Options | Default | Description |
| :--- | :---: | :---: | :---: | :--- |
| `temperature` | `Number` | `0.0` to `2.0` | `0.6` | Default sampling temperature (`0` = greedy) when a request omits `temperature`. |
| `top-p` | `Number` | `0.0001` to `1.0` | model's own | Default nucleus sampling `top_p`. Unset: `0.95` for Qwen, `1.0` for Mistral 5. |
| `top-k` | `Int` | `0` to `1000000` | model's own | Default `top_k` (`0` = off). Unset: `20` for Qwen, `0` for Mistral 5. `1..20` lets the GPU hand back only each row's top candidates (with `lm-head-2stage`); `21..64` at `T > 0` (non-encouraging penalties) uses shortlist rows; other values verify on full logits rows. Leviathan speculative MTP works with any value. |
| `min-p` | `Number` | `0.0` to `1.0` | model's own | Default `min_p` (`0` = off): tokens below `min_p` x the top token's probability are cut. Unset: `0` for Qwen, `0.005` for Mistral 5. |
| `presence-penalty` | `Number` | `-2.0` to `2.0` | `0` | Default `presence_penalty` (`0` = off), applied to generated tokens only. Values `>= 0` keep `lm-head-2stage` shortlist active at `T > 0`. |
| `frequency-penalty` | `Number` | `-2.0` to `2.0` | `0` | Default `frequency_penalty` (`0` = off), applied to generated tokens only. Values `>= 0` keep `lm-head-2stage` shortlist active at `T > 0`. |
| `repetition-penalty` | `Number` | `0.01` to `2.0` | `1` | Default `repetition_penalty` (`1` = off), applied to generated tokens only (`v / r` for `v > 0`, `v * r` for `v <= 0`). Values `>= 1` keep `lm-head-2stage` shortlist active at `T > 0`. |
| `penalty-last-n` | `Int` | `0` to `1048576` | `0` | Sliding window of recent generated tokens tracked for penalties (`0` = entire generated response). Useful for code/agent runs (e.g. `256`–`512`) so early variable names are not penalized. |

---

## 3. Production Golden Configurations (`deploy/`)

The repository ships three model-specific default configurations for **AMD Strix Halo (128 GB LPDDR5X-8533, 40 CUs RDNA 3.5)** (`deploy/faf-server.conf` remains available for generic `/models/` container mounts):

### 3.1 `Qwen4-35B-A3B` (`deploy/faf-server.thinkingcap-qwen4-35b-a3b.conf`)

```ini
# --- model files ---
weights = /models/ThinkingCap-Qwen4-35B-A3B-faf/weights_speedy.faf
ngram = /models/ThinkingCap-Qwen4-35B-A3B-faf/ngram.table
tokenizer = /models/ThinkingCap-Qwen4-35B-A3B-faf/tokenizer.json
temperature = 0.6
top-p = 0.95
top-k = 20
min-p = 0
model-id = thinkingcap-qwen4-35b-a3b

# --- HTTP & Concurrency ---
host = 0.0.0.0
port = 5300
total-slots = 4
log-level = info
log-format = text

# --- Memory controls ---
slot-capacity = 1048576
total-capacity = 2097152

# --- forward ---
rope-yarn-factor = 1
chunk = 8192
chunk-shared = 256
prefill-yield = 2

# --- K/V cache ---
kv-cache = bf16z

# --- MTP drafting ---
mtp = on
mtp-draft = 7
suffix-draft = on
suffix-draft-max = 10
suffix-min-match = 4
mtp-margin = 1.5
mtp-escalating-margin = on
mtp-margin-slope = 0.08
mtp-gate-rule = cost
sampled-gate = cost
mtp-lut-step-penalty = 0.015
mtp-ema-decay = 0.15
mtp-vocab-filter = auto

# --- PLE n-gram row cache ---
ngram-cache-rows = 16777216
ngram-in-ram = off

# --- prompt cache ---
low-memory = adapt
prompt-cache = on
prompt-cache-dir = /models/prompt-cache
prompt-cache-gib = 128
prompt-cache-ram-margin-gib = 8
prompt-cache-idle-s = 0
prompt-cache-write-gib-per-hour = 48
prompt-cache-disk-free-gib = 32
prompt-cache-checkpoints = 16
prompt-cache-delta-max-tokens = 65536

# --- serving behaviour ---
think-nudge = on
think-end-guard = on
literal-tags = auto
think-close-on-call = on
think-nudge-rate = 0.25
think-nudge-min-tokens = 3072
think-nudge-wording = commit
thinking = on
thinking-cap = 0
thinking-cap-grace = 256
vision = /models/ThinkingCap-Qwen4-35B-A3B-faf/vision.faf
vision-preprocess-limit = 2
draft-head-2stage = on
lm-head-2stage = on
lora = off
lora-scale = 1
uncensor-spec = builtin
```

### 3.2 `Qwen 3.8 Flash Next` 125B (`deploy/faf-server.thinkingcap-qwen3.8-flash-next.conf`)

```ini
# --- model files ---
weights = /models/Thinking-Cap-Qwen-3.8-FN-faf/weights.faf
ngram = /models/Thinking-Cap-Qwen-3.8-FN-faf/ngram.table
tokenizer = /models/Thinking-Cap-Qwen-3.8-FN-faf/tokenizer.json
temperature = 0.6
top-p = 0.95
top-k = 20
min-p = 0
model-id = thinkingcap-qwen3.8-flash-next

# --- HTTP & Concurrency ---
host = 0.0.0.0
port = 5300
total-slots = 4
log-level = info
log-format = text

# --- Memory controls ---
slot-capacity = 524288
total-capacity = 1048576

# --- forward ---
rope-yarn-factor = 2
chunk = 8192
chunk-shared = 256
prefill-yield = 2

# --- K/V cache ---
kv-cache = bf16z

# --- MTP drafting ---
mtp = on
mtp-draft = 7
suffix-draft = on
suffix-draft-max = 10
suffix-min-match = 4
mtp-margin = 1.5
mtp-escalating-margin = on
mtp-margin-slope = 0.08
mtp-gate-rule = cost
sampled-gate = cost
mtp-lut-step-penalty = 0.015
mtp-ema-decay = 0.15
mtp-vocab-filter = auto

# --- PLE n-gram row cache ---
ngram-cache-rows = 16777216
ngram-in-ram = off

# --- prompt cache ---
low-memory = adapt
prompt-cache = on
prompt-cache-dir = /models/prompt-cache
prompt-cache-gib = 128
prompt-cache-ram-margin-gib = 8
prompt-cache-idle-s = 0
prompt-cache-write-gib-per-hour = 48
prompt-cache-disk-free-gib = 32
prompt-cache-checkpoints = 16
prompt-cache-delta-max-tokens = 65536

# --- serving behaviour ---
think-nudge = on
think-end-guard = on
literal-tags = auto
think-close-on-call = on
think-nudge-rate = 0.25
think-nudge-min-tokens = 3072
think-nudge-wording = commit
thinking = on
thinking-cap = 0
thinking-cap-grace = 256
vision = /models/Thinking-Cap-Qwen-3.8-FN-faf/vision.faf
vision-preprocess-limit = 2
draft-head-2stage = on
lm-head-2stage = on
lora = off
lora-scale = 1
uncensor-spec = builtin
```

### 3.3 `Mistral 5 Nano` 95B-A7B (`deploy/faf-server.mistral5-nano.conf`)

```ini
# --- model files ---
weights = /models/NemoChonk-Nano-95B-A7B-Preview-faf/weights_speedy_ht4.faf
tokenizer = /models/NemoChonk-Nano-95B-A7B-Preview-faf/tekken.json
temperature = 0.6
top-p = 1.0
top-k = 0
min-p = 0.005
model-id = mistral-5-nano

# --- HTTP & Concurrency ---
host = 0.0.0.0
port = 5300
total-slots = 4
log-level = info
log-format = text

# --- Memory controls ---
slot-capacity = 1048576
total-capacity = 2097152

# --- forward ---
chunk = 16384
chunk-shared = 256
prefill-yield = 2

# --- K/V cache ---
kv-cache = bf16z

# --- Vision ---
vision = /models/NemoChonk-Nano-95B-A7B-Preview-faf/vision.faf
vision-preprocess-limit = 2

# --- MTP drafting ---
mtp = on
mtp-draft = 7
suffix-draft = on
suffix-draft-max = 10
suffix-min-match = 4
mtp-margin = 1.5
mtp-escalating-margin = on
mtp-margin-slope = 0.08
mtp-gate-rule = cost
sampled-gate = cost
mtp-lut-step-penalty = 0.015
mtp-ema-decay = 0.15
mtp-vocab-filter = auto
draft-head-2stage = on
lm-head-2stage = on
lora = off
lora-scale = 1
mtp-calib = on

# --- prompt cache ---
low-memory = adapt
prompt-cache = on
prompt-cache-dir = /models/prompt-cache
prompt-cache-gib = 128
prompt-cache-ram-margin-gib = 8
prompt-cache-idle-s = 0
prompt-cache-write-gib-per-hour = 48
prompt-cache-disk-free-gib = 32
prompt-cache-checkpoints = 16
prompt-cache-delta-max-tokens = 65536

# --- serving behaviour ---
thinking = on
think-nudge = on
think-end-guard = on
think-close-on-call = off
think-nudge-rate = 0.25
think-nudge-min-tokens = 3072
uncensor-spec = builtin
```

---

## 4. Draft Vocabulary Filtering (`--mtp-vocab-filter`)

`--mtp-vocab-filter` prunes unused language blocks from the MTP **draft** head matrix while keeping the full 248,320-token base model `lm_head` untouched.

> [!NOTE]
> The legacy `--mtp-vocab` integer flag has been removed. Passing `mtp-vocab` in a config file or CLI flag fails immediately at startup with a migration hint to use `--mtp-vocab-filter`.

### Default Behavior (`auto`)
The built-in default is:
```ini
mtp-vocab-filter = auto
```
Drafts are scored over ~93,294 rows (`core` + English/code), as with `en`. A conversation whose recent tokens are in another language is drafted over the full vocabulary instead, until its text is back in English:

- It widens when 8 or more of its last 64 tokens are outside the `en` rows, and narrows again when 2 or fewer are. Code and English prose do not reach 8 except where they quote other scripts; Russian, Chinese, Japanese and most other text does within a sentence or two.
- Each slot decides for itself. In a shared draft step the English slots still read the `en` rows only.
- Output is the same as with every other value: the full 248,320-token verifier decides each token.
- The head holds all rows, the `en` rows first: about 45 MB more GPU memory than `en` on Qwen and 40 MB on Mistral 5. A step over all rows reads 64 MB instead of 24 MB (Mistral 5: 67 instead of 32 MB), and its extra time is measured by the startup calibration.
- It needs `draft-head-2stage = on` (the default) and a Q8 `lm_head`. Otherwise `auto` works as `en`.

Every other value is a fixed vocabulary. `en` never widens, so a config file that names it keeps its old behaviour and memory use: replace it with `auto` to get the new one. `en+ru` and similar suit a server that mostly works in one other language, `all` scores every row on every step (slower drafting).

### Language Blocks & Syntax (`+`-separated)
Whenever filtering is enabled (`!= all`), `core` + `en` are **mandatory** and cannot be omitted — Qwen 3.8 performs internal `<think>` reasoning in English, and stripping `core` special tokens (`<think>`, `</think>`, `<tool_call>`, `<|im_end|>`) or raw byte-fallback tokens breaks speculative drafting. Trying to run without `en` (e.g. `ru` or `eu` alone) fails fatally at startup.

Combine blocks with `+`:

> Note: the `Q4 Footprint` column and measurements below are historical 1.x reference numbers; current builds run `draft-head-2stage = on` (`R=512, M_cand=512, cap=1024`) by default, and `draft-head-2stage = off` slices the native `Q8`/`Q6` `lm_head`.

| Block Tag (Aliases) | Included Vocabulary Content | Qwen 3.8 Rows | Q4 Footprint (1.x ref) | Example Config |
| :--- | :--- | :---: | :---: | :--- |
| `all` | Full unfiltered vocabulary (emits startup warning) | 248,320 | ~357.6 MB | `mtp-vocab-filter = all` |
| `auto` | `en`, and `all` for a conversation while its recent tokens leave `en` | 93,294 / 248,320 | — | `mtp-vocab-filter = auto` |
| `en` | **Mandatory base:** `core` (special tokens, 256 bytes, whitespace, digits, code/math symbols, single Greek math letters) + English/code ASCII-Latin (Epoch 1) | 93,294 | ~134.3 MB | `mtp-vocab-filter = en` |
| `+eu` | European Latin: multilingual ASCII-Latin words (auto-detected post-Han Epoch 3, `eu_ascii_start=151580`) + European Latin-1 / Latin-Ext diacritics (`de`, `fr`, `es`, `it`, `pt`, `pl`, `cs`, `hr`, `tr`, `nordic`, ...) | +47,272 | +68.1 MB | `mtp-vocab-filter = en+eu` (140,566 rows, 202.4 MB) |
| `+ru` (`cyrillic`) | Entire Cyrillic Unicode block (Russian, Ukrainian, Belarusian, Bulgarian, Serbian, etc.) + Cyrillic partial UTF-8 BPE fragments | +18,582 | +26.8 MB | `mtp-vocab-filter = en+ru` (111,876 rows, 161.1 MB) |
| `+zh` (`cn`) | Han / CJK ideographs + CJK punctuation/fullwidth + Han UTF-8 fragments | +53,978 | +77.7 MB | `mtp-vocab-filter = en+zh` (147,272 rows, 212.1 MB) |
| `+ja` (`jp`) | Hiragana + Katakana + CJK punctuation/fullwidth (automatically includes `zh` Kanji) | +59,457 | +85.6 MB | `mtp-vocab-filter = en+ja` (152,751 rows, 220.0 MB) |
| `+ko` (`kr`) | Hangul Syllables/Jamo + CJK punctuation/fullwidth + Hangul UTF-8 fragments | +7,277 | +10.5 MB | `mtp-vocab-filter = en+ko` (100,571 rows, 144.8 MB) |
| `+ar` (`fa`) | Arabic & Persian (`U+0600..0x06FF`, `U+FE70..0xFEFE`, excluding `U+FEFF` BOM) + Arabic UTF-8 fragments | +8,821 | +12.7 MB | `mtp-vocab-filter = en+ar` (102,115 rows, 147.0 MB) |
| `+other` | Vietnamese (`U+1EA0..0x1EF9`, `đ/ơ/ư`), Thai, Indic scripts, Greek words, Hebrew, rare scripts & Emoji | +13,524 | +19.5 MB | `mtp-vocab-filter = en+other` (106,818 rows, 153.8 MB) |

Common multi-language combinations:
- **English + Code + Russian:** `mtp-vocab-filter = en+ru` (`111,876` rows, `161.1 MB` Q4)
- **English + Code + European + Russian:** `mtp-vocab-filter = en+eu+ru` (`159,148` rows, `229.2 MB` Q4)
- **English + Code + Japanese (Kana + Kanji):** `mtp-vocab-filter = en+ja` (`152,751` rows, `220.0 MB` Q4)

### Measured Speedup & Determinism (`en+ru` Lossless, Strix Halo `gfx1151`)
Switching from the legacy `en+ru` filter (160,904 rows / 231.7 MB, which included Epoch-3 European Latin) to the separated lossless `en+ru` filter (`111,876` rows / `161.1 MB`, **−30.5%** draft-head footprint):
- **Draft Step Calibration Latency:** drops from **1.58 ms → 1.28 ms** (−19.0%).
- **Greedy Decoding (`T = 0.0`, Solo P1–P6, n=5):** **71.12 → 72.69 tok/s** (+2.2%; P2 hits **90.29 tok/s**) with **100.000% SHA-256 bit-identity** (`d4e53aafaf10e70f`, `9f51ac8d73f49616`, `d2e35593c5e11eb1`, `3754e442b5144c4e`, `59a66b4cf7b69c29`, `ffc67dbf037d2790`), because the full-precision base verifier always evaluates against the complete 248,320-token vocabulary.
- **Sampling Performance (`T = 0.6` / `T = 1.0`, `--prompt-cache off`):**
  - `T = 0.6` Solo (`P1/P2/P4/P6`): **75.14 → 76.79 tok/s**
  - `T = 0.6` 4-Slot Concurrent: **114.95 → 116.96 ± 2.48 tok/s** (`per_slot 33.78 tok/s`)
  - `T = 1.0` Solo (`P1/P4/P6`): **70.03 → 73.09 tok/s**
  - `T = 1.0` 33k `<think>`: **57.94 → 61.25 tok/s** (`+5.7%`, acceptance **69.32%**)
- **Automatic Calibration Isolation:** `mtp_calib_cache.json` fingerprints automatically hash the retained compact token ID list (`canonical#rows#hash64`) without invalidating `.pcache` KV snapshots.

---

## 5. Screened Vocabulary Heads

On AMD Strix Halo (`32 MiB` MALL cache, `273 GB/s` LPDDR5X), scanning the dense `lm_head.weight` (`~500–676 MB` in Q8 across 248–262k rows) dominates output-head bandwidth on every decode and verify step. Both screened heads are enabled out of the box:

```ini
draft-head-2stage = on
lm-head-2stage = on
```

### 5.1 Architecture & Startup Caching
1. **Act-PCA Basis Cache (`SPCA v3`):** Once per model weight + calibration fingerprint, the server captures real `final_mixed` BF16 hidden states (`runtime/act_pca.cpp`) and solves an exact FP64 full-rank eigensystem (`M_x`) for the orthonormal Activation-PCA basis `E` (`<weights_dir>/calibration/<weights_basename>.pca_r1024.bin`, legacy `draft2s_pca_r1024.bin` read-only compat, or `$CACHE_DIRECTORY` / `$XDG_CACHE_HOME/faf` keyed by weights path hash). This basis powers both `draft-head-2stage` and the optional low-rank subspace deflation (`sub_R`) inside `lm-head-2stage`. Before loading weights, `faf-server` checks for a valid cache hit and probes writability; if missing/stale and no location is writable, startup fails fast immediately. `<weights_basename>.mtp_calib_cache.json` isolates MTP calibration profiles across models in a flat directory.
2. **`draft-head-2stage` (Act-PCA, `kernels/draft2s.hip`):** Projects hidden states `x_r = x * E^T`, scores compressed Q4 (`G = 64`) projection weights (`R = 512, M_cand = 512, cap = 1024`) over the `--mtp-vocab-filter` draft subset (`auto` by default), and scores shortlisted candidates with exact Q8 Stage-3 dots.
3. **`lm-head-2stage` (Subspace-Deflated Split-RaBitQ, `kernels/rabitq_head.{hpp,hip}`):** Replaces the legacy Act-PCA `lm_head_2s` verify head with a clean-room multi-stage rotated screen (`arXiv:2405.12497`, `arXiv:2409.09913`, `arXiv:2610.02652`) plus exact FP64 MGS orthonormal subspace deflation (`sub_R`) and exact Q8 Stage-3 rescoring:
   - **Defaults on `gfx1151`:** `z = 8.5` (one-sided sub-Gaussian bound `exp(-z²/2) ≈ 2.0e-16 ≈ 2⁻⁵²·¹` per `(row, input)` pair), `x_bits = 6`, `P = K`, fixed deterministic seed `0x5241424954513132`, `sub_hi = 64` int8 + `sub_lo` rot-Q4 (`sub_R = 256` on Mistral 5 Nano `K = 3072` and Qwen 3.8 `K = 2560`; `sub_R = 512` on Qwen4-35B `K = 2048`).
   - **Stage 0 → Stage 2 → Stage 3:** 3-round orthogonal FWHT-512 rotation + 1-bit sign screen (`Stage 0`, `surv0_cap = 262,144`, parallel `subspace_deflate_x_kernel`) → coalesced RowMajor interleaved `(prefix, mag)` 2-bit magnitude refine (`Stage 1/2`, `surv2_cap = 65,536`, fixed `~2.2 KiB` LDS top-20) → exact unmodified Q8 dot-product rescore (`Stage 3`) on survivors only.
   - **Fail-Closed Coalesced Fallback:** On `NaN`/`Inf`, finite `x == 0`, overflow in subspace norms/residuals, `k_thr` exceeding seed rows, or survivor-cap exhaustion, `out_u_miss[t] = +INFINITY` triggers exact Full-Q8 fallback via a shared coalesced compact-gather path (skipping uncovered tail rows already settled before rejection).

### 5.2 Safety, `0-ULP` Parity & Automatic Fallback
- **`--draft-head-2stage` (`on`):** Strictly **100% lossless (`KLD = 0.0000`)** under both greedy (`T = 0`) and Leviathan (`T > 0`) decoding — the base verifier checks every proposed token against full-precision verify logits and cleanly rejects/resamples any miss with zero distribution bias.
- **`--lm-head-2stage` (`on`):**
  - **Greedy (`T = 0.0`):** exact **SHA-256 bit-identity** with Full Q8 (`0-ULP` Stage-3 parity; `q8_row_dot_ks_wave<KS>` and `seed_exact_thr*_kernel<KS>` mirror `linear_q_dense_kernel<8>` including ascending `KS` reduction, e.g. `KS = 2` on Mistral 5 `K = 3072`).
  - **Automatic Full-Q8 Fallback:** `top_p`-only (`top_k = 0, min_p = 0`), `top_k > 64` without `min_p`, encouraging penalties, `T = 0` with penalties, structured output / JSON grammars, `logit_bias`, `logprobs`, FP32, or any fail-closed guard trigger above.

### 5.3 Full 3-Model Tail Audit (`15.049T` Stage Evaluations — PASS)
Pinned to PR #115 (`perf/rabitq-sampled` @ `385c574`, `gfx1151`, ROCm `10.2.0`, `z = 8.5, x_bits = 6, P = K, batch_t = 32`, `sub_hi = 64` int8 + `sub_lo` rot-Q4, `surv2_cap = 65,536`, `12.69` Strix Halo box-hours). Full CSV histograms, outlier logs, and `run.log` files live in [`docs/benchmarks/rabitq-tail-audit-20270101/README.md`](benchmarks/rabitq-tail-audit-20270101/README.md) (`audit_rabitq_tail`, run by **[@abliter8-ai](https://github.com/abliter8-ai)**).

| Metric | Mistral 5 Nano (`95B`) | ThinkingCap Qwen4 (`35B`) | ThinkingCap Qwen3.8 (`125B`) |
| :--- | :---: | :---: | :---: |
| **Config (`N / K / R / hi / lo`)** | `262,144 / 3072 / 256 / 64 / 192` | `248,320 / 2048 / 512 / 64 / 448` | `248,320 / 2560 / 256 / 64 / 192` |
| **Rows (`live decode_rows`)** | `9,550,880` (`35,968`) | `10,119,520` (`36,192`) | `10,119,520` (`36,192`) |
| **Pairs per stage (`s0`, `s2`)** | **`2,503.7B`** | **`2,510.4B`** | **`2,510.4B`** |
| **`fb` / `cs_viol` / `NaN` / Bit-flips** | **`0 / 0 / 0 / 0`** | **`0 / 0 / 0 / 0`** | **`0 / 0 / 0 / 0`** |
| **Misses (`z = 6.0 / 7.0 / 8.0 / 8.5`)**\* | **`0 / 0 / 0 / 0`** | **`0 / 0 / 0 / 0`** | **`0 / 0 / 0 / 0`** |
| **`s2` (`var / kurt`)** | `0.9927 / 2.9953` | `0.9928 / 2.9971` | `0.9922 / 2.9969` |
| **`s2` `[min_z, max_z]`** | `[-6.7532, +6.8523]`† | `[-7.0346, +6.9397]` | `[-7.1540, +6.7440]` |
| **`surv2` (`p50 / p95 / p99`)** | `1 / 3,645 / 4,063` | `1 / 159 / 581` | `3 / 405 / 1,012` |
| **Fallback (all 7 domains, incl. `adversarial`)** | **`0.00%`** (`0`) | **`0.00%`** (`0`) | **`0.00%`** (`0`) |

*\* Evaluated across all 7 sampling criteria (`argmax, top20, top40, top64, minp005, minp05, topp95`) on both Stage 0 and Stage 2 across `29,789,920` rows (`108,352` live decode rows), all 7 domains (`code, prose, math, ru, cjk, tool_calls, adversarial`), and `<4K / 16K / 32K+` context buckets (`3,307,264` `ctx_32k+` rows). Pre-flight `0-ULP` selftest (`diff_bits = 0, max_abs = 0`) and cold `T = 0.0` Bit-ID (`9/9` per model) passed on all 3 models.*
*† Worst residual across all `15.049T` stage evaluations was `-7.1540σ` (`qwen4exp s2`, **`1.35σ` below `8.50`**); zero events `>= 7.5σ` anywhere. On `mistral5 s0`, the local bump at `z >= 6.0` (`2.421×G`, `0.157×E`, well under `E`) drops to `0.686×G` (`0.041×E`) at `z >= 6.5` and `0` at `z >= 7.0` (`adversarial`: `0` fallbacks across `1,631,200` rows, vs `11.97%` at `R = 64, sub_lo = 0`).*
*‡ The earlier `6.512T` overnight audit (`R = 64/128/64`, `sub_lo = 0`, `21.08` box-hours, also by [@abliter8-ai](https://github.com/abliter8-ai)) remains archived in [`docs/benchmarks/rabitq-tail-audit-20261230/README.md`](benchmarks/rabitq-tail-audit-20261230/README.md).*

### 5.4 When to Disable (`off`)
- **`--lm-head-2stage off`:** Only if you run strict full-vocab reference perplexity/KLD evals against Full Q8, want strictly unconditional dense Q8 evaluation (bypassing even the `z = 8.5` screen), or send exclusively auto-fallback traffic (`top_k = 0` with `min_p = 0`, grammars, `logit_bias`, or `logprobs`) and want to reclaim the Split-RaBitQ sidecar buffers.
- **`--draft-head-2stage off`:** Rarely needed — keep `on` unless A/B-benchmarking against the native dense draft head slice (`Q8`/`Q6`, filtered by `--mtp-vocab-filter`).

---

## 6. Suffix Drafting (`--suffix-draft` & `--suffix-draft-max`)

Agentic coding turns re-emit long spans that already sit in the context: file contents being edited, diff context lines, tool-call arguments, paths, identifiers, quoted error text. The chained MTP head saturates at ~2.1–2.4 tokens per verify on such spans because its acceptance collapses after step 0. Suffix drafting adds a second, model-free drafter that is near-free on the host (`serve/suffix_draft.hpp`):

1. **Index (`SuffixIndex`):** LZ77-style hash chains over the slot's token history (prompt + output). Every position is filed under the hash of the 3-gram ending there; a lookup walks at most 48 candidates newest-first and keeps the longest true backward match (up to 64 tokens). Append is O(1); a new prompt that shares a prefix with the slot's previous state re-syncs in O(changed tokens). Memory: 8 bytes per token + a 4 MiB head table per slot. `lookup_view` also strips leading line-number prefixes (e.g. `123: ` or `123| `) when matching so `edit`/`apply_patch` turns still hit long suffix chains against `read_file` output.
2. **Agreement check:** the MTP head still drafts step 0 (~0.9 ms). If its token equals the suffix continuation's first token and the chain's expected rate beats the head's (item 3), the continuation becomes the verify chain and the remaining head steps are skipped. If they disagree, the step continues as a normal MTP step, so suffix drafting only ever replaces a chain the head itself agreed to start.
3. **Length (`SuffixAcceptance::best_len`):** k maximizes `E(k) / cost(k + 1)`, where `E(k) = 1 + p0 + p0·p1 + … + p0·…·p(k-1)` and `cost` is the calibrated solo verify curve plus one draft step. The verify curve carries the MoE expert-union growth (SpecDec++ arXiv 2405.19715, MoESD arXiv 2505.19645). The chances are by position, because a chain is not accepted evenly along its length: `p0` is the head's own draft, `p1` the entry (does the copy follow at all — the weakest position of a short repeat), the rest the run (a copy under way). Entry and run are per-slot, decayed Beta estimates keyed by what proposed the chain (match-length class, or a line prefix — item 5) and by regime (greedy or sampled). A position that starts a line carries one more factor, learned per request: a file written out copies across line ends, while a diff starts every line with a mark of its own, so a chain there is cut at the line end. The suffix chain is taken only when its rate beats the head's (`HeadRate`): tokens per ms over the request's rounds in which a chain agreed with the head's first draft and was declined, starting from the head's full chain (`mtp-draft` + 1 tokens for their verify and draft steps). Only such a round measures the head, while the declined chain is scored on it as well (item 4), so a request opens with the head and hands a round to a chain where a long repeat proposes it or the head has shown less: with a head that keeps 7 of 8 tokens a round, the chains of short repeats lose that comparison (a 4–9 token repeat's first chain is worth 0.07–0.08 tokens per ms on the 125B's verify curve, the head's round 0.11–0.12), with one that keeps 2 they win it after two to four such rounds.
4. **Full-information learning (HedgeSpec, arXiv 2510.20064):** under greedy decoding, a suffix chain that agreed with the head but was declined is still scored against the verified tokens. Low-prior buckets therefore keep learning without exploration rounds.
5. **Line prefix:** a line written with other bytes in front of its source line (a unified diff's ` `, `-` or `+`, a quote's `> `, a deeper indent) starts with different tokens than the source, so no repeat is found until the line is half written. The engine keeps a line cursor: once an output line ends like a source line (the lookup view's, else one in the prompt), the source line after it is due. When the head's step-0 draft, together with the line's first tokens (at most 4), reads as up to 8 inserted ASCII bytes followed by the first bytes of that line (or of the one before it — a `+` line rewriting the line its `-` line just copied) and confirms a non-blank byte of it, the source line is retokenized behind the inserted bytes and becomes the chain. It is a class of its own in `SuffixAcceptance`.

**Losslessness:** a suffix token is an ordinary draft, so the verify accepts it only when the target's own row picks it (greedy: the argmax; `T > 0`: Leviathan with `q` a point mass on the token). `suffix-draft-max` is `1..15` (default `10`), so solo verify passes are `1..16` rows. Across all backends, `M <= 16` uses the decode path (`mistral5` `M <= 16`; `qwen4exp`/`qwen4moe` `kGroupedMinTokens = 17`, `kWmmaMinTokens = 17`), keeping greedy solo `AR == MTP-7 == suffix-draft` bit-identical; multi-slot batches of `M >= 17` rows use grouped/WMMA kernels and remain run-identical across restarts. `tools/test_suffix_engine.cpp` runs `Engine`'s real decode loop on a deterministic fake target. It checks that greedy output is identical with suffix drafting on and off, including chains rejected mid-way. `tools/test_suffix_draft.cpp` checks the index against a brute-force search.

**Calibration:** the solo verify grid now spans 1–16 rows, which covers suffix chains up to `suffix-draft-max = 15`. The calibration cache key gained `+solo16`, so existing `mtp_calib_cache.json` profiles recalibrate once.

**Metrics:** per response, `faf.suffix_rounds`, `faf.suffix_drafted_tokens`, `faf.suffix_accepted_tokens` and `faf.suffix_line_rounds` (the rounds whose chain came from a line prefix). Suffix tokens are also counted in `mtp_drafted_tokens` and `mtp_accepted_tokens`. The request log's debug `suffix` line reports the same counts.

**A/B:** run the same suite with `suffix-draft = off` and `suffix-draft = on`. For greedy (P1–P6, `prompt-cache = off`), the SHA-256 set must stay identical. Copy-heavy agent turns (editing a file that is in the context, multi-turn tool loops) are where the gain shows; on fresh prose the suffix path rarely engages and the decode loop runs as before.

**Replay bench (no GPU):** `tools/microbench/bench_suffix_replay.cpp` runs `Engine`'s real decode loop on recorded agent turns with a fake target that writes the recorded answer and a seeded model of the MTP head (`--head weak | mid | strong`, set to the tokens per decode forward of the published `suffix-draft = off` runs; default `strong`, the heads of 1.7.1), counts the verify forwards by rows and the draft steps, and prices them with the solo verify curve measured on gfx1151 (`--profile`). A turn's time is that of all its decode forwards; `--clock stream` takes the ones between its first and its last streamed chunk instead, which is what `tools/bench_agentic_tools.py` reports as tok/s (a tool call's first chunk is its name: the forward that reaches it is not in the time, its tokens are in the count). Every run checks that the output is the recorded answer and that a second pass repeats the first one's verify shapes. `tools/microbench/make_suffix_replay_corpus.py` cuts the turns out of a git history: each changed file as a whole-file `rewrite`, as search/replace `edit` calls, as an `apply_patch` unified diff (`patch`), and as a `fresh` control with nothing to copy from. `tools/microbench/make_suffix_replay_suite.py` writes suite B (E1–E11) as turns: the suite's prompts, with answers written to the tool names and token counts of the published runs (the answers themselves are not published), and the short ones in a few forms. It compares drafting policies token-exactly in seconds; it is not a measurement (the head is a model, the costs a table), so a change it favours still needs the gfx1151 A/B above.

```bash
python3 tools/microbench/make_suffix_replay_corpus.py --repo . --out corpus.jsonl
python3 tools/microbench/make_suffix_replay_suite.py --out suite.jsonl                 # E1..E11
./build/bench_suffix_replay tokenizer.json corpus.jsonl --profile 35b      # or 125b; default variants: mtp, suffix
./build/bench_suffix_replay tokenizer.json suite.jsonl --cases 1 --clock stream  # per turn, timed as the suite times it
./build/bench_suffix_replay tokenizer.json suite.jsonl --trace E2-edit           # one turn's forwards
```

## 7. PEFT LoRA (`--lora` & `--lora-scale`; deprecated aliases `--lm-head-lora` & `--lm-head-lora-scale`)

On `main`, `--lora` / `--lora-scale` support **general PEFT LoRA adapters** across all three backends (`qwen4exp`, `qwen4moe`, and `mistral5`), including `lm_head` as well as linear attention, GDN, indexer, FFN, shared-expert, and MoE projections listed in `runtime/lm_head_lora.hpp`. (Stable `2.3.0` supports `lm_head`-only adapters via `lm-head-lora`.) The legacy keys `lm-head-lora` and `lm-head-lora-scale` remain accepted as deprecated aliases for `lora` and `lora-scale`.

You can configure an adapter directly in your profile or via the **Web UI LoRA browser** (`Settings → Quick Settings → Model & Adapter → Browse`), which manages downloaded adapters inside `<models-dir>/loras/` (extra `scan_dirs` stay read-only).

LPFchan v3.2 uses a rank-37 adapter on `lm_head` alone. The older v2.0 adapters use rank 29.

```
logits' = W * h + scale * B * (A * h)      A = lora_A [37, d]   B = lora_B [248320, 37]   scale = lora_alpha / r * lora-scale
```

`A` is a language probe on the LM head's input and `B` holds per-token penalties (`-4.8125 .. 0`), so tokens of the wrong script are pushed down only when the context is in a language they do not belong to. The server reads the PEFT files directly; there is no conversion step, and the default is `off`.

```ini
lora = /models/loras/Qwen4-35B-A3B-Multilingual-Fix-LoRA/peft
lora-scale = 1          # optional; e.g. 0.8 for a weaker fix
```

| Model (`arch`) | Adapter | `lora_A` | `peft/adapter_model.safetensors` SHA-256 |
| :--- | :--- | :---: | :--- |
| `Qwen4-35B-A3B` (`qwen4moe`) | [LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA/tree/7aa8b663942e660f6b672b4584799778d4dac50c) | `[37, 2048]` | `44c9f9d63173599aee0dc6cde6e71a9063450079a50f1046540afb52ec2b6ba7` |
| `Qwen 3.8 Flash Next` (`qwen4exp`) | [LPFchan/Qwen3.8-Flash-Next-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen3.8-Flash-Next-Multilingual-Fix-LoRA/tree/2e7a71b9685ceca7edb794bb0f20b0d6153beef4) | `[37, 2560]` | `b6a7dd64832eb47cd930a43ae5a19223ff240a852c78a2542e207af1342166d8` |

Download the `peft/` directory (~18.5 MB) at the revision linked above. For Qwen4, run

```bash
hf download LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA \
  --revision 7aa8b663942e660f6b672b4584799778d4dac50c --include "peft/*" \
  --local-dir /models/loras/Qwen4-35B-A3B-Multilingual-Fix-LoRA
```

Point `lora` at the resulting `peft/` directory. The loader rejects GGUF files.

### 7.1 Where the Delta Is Applied
- **Run time, never merged.** Quantized weights (`Q8` / `Q6` / `Q4` / `HT3` / `HT4`) are kept intact as loaded. Adding `scale * B * (A * x)` in FP32 FMA at run time keeps the adapter a clean switch.
- **Every logits row of the trunk LM head** — single-token decode, a prefill's sampled rows, MTP / suffix verify rows, batched runs — through the one place they are made (`forward_batch` in `runtime/qwen4moe.cpp` / `runtime/qwen4exp.cpp` / `mistral5`). For `lm_head` LoRA, `z = A * h` runs through `linear_bf16w`; `kernels/logits_lora.hip` adds `scale * B * z` in place, **before** `logit_bias`, structured-output masks, the GPU top-20 candidates and any full row copied to the host.
- **Interaction with Split-RaBitQ (`lm-head-2stage = on`).** **Hidden-layer LoRA** (no `lm_head` target) keeps Split-RaBitQ enabled. **`lm_head` LoRA** disables Split-RaBitQ **fail-closed** (`bypassed` in startup logs) and computes exact dense Full Q8 logits plus the LoRA delta. A client-side `logit_bias` over ~74k token ids, the old workaround for multilingual leaks, is no longer needed.
- **MTP draft heads are not corrected.** A draft only proposes; the verify row decides every token (greedy: its argmax; `T > 0`: Leviathan against the draft's actual distribution), so the output distribution is the corrected one either way. The draft step keeps its launch count and stays bit-identical with the adapter on or off. The price is a rejected draft wherever the delta moves the verify's pick away from the draft's, which is what the adapter does in the leaking contexts. The acceptance cost is not measured yet (Section 7.4).

### 7.2 Load-Time Checks
The adapter is read before the weights (a bad path fails in under a second, not after the model load) and checked against the loaded model's architecture, dimensions, and allowlisted targets (`serve/lm_head_lora.cpp`, `runtime/lm_head_lora.hpp`). The wrong model's adapter is refused by name, e.g. `lora_A is [37, 2048], but the loaded model (...) has hidden size 2560 - this adapter is for another model`. Also refused, each with the file and field: `peft_type` other than `LORA`; unsupported/unknown `target_modules`; `r` outside `1..256` or different from the tensors; `lora_alpha <= 0`; `bias` other than `none`; `fan_in_fan_out`, `use_dora`, `modules_to_save`, non-uniform `rank_pattern` / `alpha_pattern`; symlinks escaping the adapter directory; duplicate JSON keys; dtypes other than `BF16` / `F16` / `F32`; non-finite values. `use_rslora` is honoured (`lora_alpha / sqrt(r)`). `F16` / `F32` adapters are rounded to `BF16` and the startup log reports how many values changed; the published adapters are `BF16` and load bit for bit.

Startup logs one `info` line when the adapter is active (`startup: lora source=...`), and `lora` / `lora-scale` set in a config file or by flag appear among the `startup: config ...` lines like any other overridden key (the path is printed as is; only `api-key` is masked).

### 7.3 Cost
- **`off`:** nothing is loaded, allocated or launched; the hot path gains one predictable host branch per forward. Outputs stay bit-identical to the build without the option.
- **`on`, memory:** Qwen stores two BF16 copies of `lora_B` (row-major and transposed, 18.38 MB each) and one BF16 `lora_A` (0.15–0.19 MB). The head uses `64 × rank` FP32 scratch values per session.
- **`on`, compute per forward with logits:** two additional launches compute `A * h` and the delta. For v3.2, each row requires `37 × d` multiply-adds and `248,320 × 37 = 9.19 M` delta FMAs. The delta kernel reads the transposed `B` once per tile of up to eight rows. An active `lm_head` adapter bypasses Split-RaBitQ and uses dense Full Q8 logits. Hidden-layer-only adapters keep Split-RaBitQ available.

### 7.4 Quality: What Is Claimed and What Is Not Measured Here
The LPFchan model cards report full-vocabulary `KL_general` on English prose and code for earlier revisions. Qwen4 v3.1 scored 0.006504 (+0.75% PPL), and Qwen 3.8 v3.0 scored 0.004673 (+0.43% PPL). The checksums above identify v3.2. These earlier measurements have not been reproduced on faf.

The verify and decode latency, end-to-end tok/s, MTP acceptance and leakage rate versus `logit_bias` remain unmeasured on Strix Halo for these adapters.

### 7.5 Determinism and Caches
- The delta kernel is deterministic (one thread owns a token id; a fixed `fma` chain over the rank), so greedy output with the adapter on is reproducible run to run. It is a different output from `off` by design.
- `mtp_calib_cache.json` profiles are keyed by the adapter: the vocabulary key gains `+lora_<fingerprint>` (shape, scale and both tensors), so each adapter and strength calibrates once and profiles made without an adapter stay valid for `off`.
- The Act-PCA basis (`<weights_basename>.pca_r1024.bin`, legacy `draft2s_pca_r1024.bin` read-only compat) is computed before the adapter is attached and does not depend on it. Active LoRAs append `lora-<fingerprint>` to `state_fingerprint()`, so prompt-cache entries are partitioned per adapter and strength (`on` and `off` use separate subdirectories).

### 7.6 Tests
- `test_lm_head_lora` (host only): the PEFT reader's checks on synthetic adapters and the reference arithmetic. With a downloaded adapter it also checks an independent NumPy evaluation: `python3 -I tools/lm_head_lora_ref.py <peft dir> /tmp/ref.bin && test_lm_head_lora --adapter <peft dir> --d <2048|2560> --ref /tmp/ref.bin`.
- `eval_ppl_kld --lm-head-lora <peft dir> [--lm-head-lora-scale S]` (GPU, `Qwen 3.8 Flash Next`): runs the same weights without and with the adapter over a corpus and reports the adapter's own KLD / PPL shift (the `KL_general` measurement on this engine's quantized head).
- `test_logits_lora` (GPU): `logits_lora` bit for bit against the host reference, `A * h` through `linear_bf16w`, and the two-stage head with the adapter against the full row with it.
