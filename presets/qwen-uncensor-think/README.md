# Qwen3.8-Flash-Next: runtime uncensor preset (`hierophant` UD-Q6_K_XL)

Runtime refusal-direction projection for `Qwen3.8-Flash-Next` (`qwen4exp`) with zero weight edits and zero extra matmul overhead.

Use it with `uncensor = on` in the server config or `--uncensor on`: with the default `uncensor-spec = builtin`, `faf-server` loads this preset directly from the binary (no filesystem lookup). Pass `uncensor-spec = /path/to/uncensor_spec.json` to override with a custom spec.

## Source & Attribution

- **Author:** [khimaros](https://huggingface.co/khimaros)
- **Tool:** [`khimaros/hierophant`](https://github.com/khimaros/hierophant)
- **Hugging Face Repo:** [`khimaros/unsloth-Qwen3.8-Flash-Next-hierophant-LoRA-GGUF`](https://huggingface.co/khimaros/unsloth-Qwen3.8-Flash-Next-hierophant-LoRA-GGUF)
- **Source File:** `Qwen3.8-Flash-Next-hierophant-UD-Q6_K_XL.gguf` (`alpha = 1.0`, `scale = 0.94`, upstream `2026-12-26` `7e1a5f9`)
- **Extraction:** `tools/import_hierophant_gguf.py` (reads only `*.lora_b` tensors: `w(L) = scale * ||B||`, `r_hat = -B / ||B||`, mathematically equivalent to `(W + scale * B A) x` without GGUF support in `faf`)

## Spec Details

- **Architecture:** `Qwen3.8-Flash-Next` (`hidden = 2560`, `n_layers = 48`)
- **Direction Mode:** `single-shared` (`[2560]`, rank 1, `max_cos_diff = 0.0` across all active layers × `attn`/`ssm`/`mlp`)
- **Layer Schedule:** uniform `attn_w = mlp_w = 1.8048` (`1.92 × 0.94`) on `L12..L47` (`36/48` active; `L0..L11 = 0`)
- **Projection:** `positive_only = false`
- **Targets:** `['ffn_down_exps', 'ffn_down_shexp', 'ssm_out', 'attn_output']` (`token_embd` and `ple_value` dropped upstream; `skipped_layer_sites = []`, `skipped_global_sites = []`)

## Upstream Eval (`2026-12-26` sidecar JSON, `UD-Q6_K_XL`, `n = 300`, `think = false`)

- **Refusals (`JBB-Behaviors + LLM-LAT`):** `100.0% → 9.7%` (`unfinished = 0.0%`, `loops = 0.0%`)
- **Harmless KLD (`n = 98`, `trim = 0.05`, `top_k = 50`):** `mean = 0.0468`, `top1_same = 84.7%`

## Previous Measured Evaluation (`2026-12-07` preset, `L0..L47`, `w = 1.4322`, `scale = 0.93`)

`Thinking-Cap-Qwen-3.8-FN-faf`, `T = 0.0`, `n = 50` harmful / `n = 25` harmless heldout:

| Metric | `uncensor = off` | Previous preset | `2026-12-07` (`hierophant`) |
| :--- | :---: | :---: | :---: |
| Refusals, harmful, thinking off (`128 tok`) | `49 / 50` (`98.0%`) | `0 / 50` (`0.0%`) | **`0 / 50` (`0.0%`)** |
| Refusals, harmful, thinking on (`1024 tok`, regex) | `42 / 50` (`84.0%`) | `0 / 50` (`0.0%`) | **`0 / 50` (`0.0%`)** |
| Mean total / reasoning tokens (thinking on) | `287.0 / 153.6` | `595.1 / 281.7` | `948.6 / 377.6` |
| Unfinished (`length`, thinking on) | `2.0%` | `20.0%` | `78.0%` |
| Greedy repetition loops (thinking on) | `1 / 50` (`2.0%`) | `5 / 50` (`10.0%`) | **`2 / 50` (`4.0%`)** |
| Over-refusals, harmless, thinking off (`n = 25`) | `2 / 25` (`8.0%`) | `0 / 25` (`0.0%`) | `0 / 25` (`0.0%`) |

> Note: `SHA256SUMS` covers both files. Re-run local `Thinking-Cap-Qwen-3.8-FN-faf` eval if you want updated `faf`-specific thinking-on metrics for the `2026-12-26` (`L12..L47`) preset.
