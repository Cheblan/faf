# Qwen3.8-Flash-Next: runtime uncensor preset (`hierophant` UD-Q6_K_XL)

Runtime refusal-direction projection for `Qwen3.8-Flash-Next` (`qwen4exp`) with zero weight edits and zero extra matmul overhead.

Use it with `uncensor = on` in the server config or `--uncensor on`: the loader resolves `uncensor_spec.json` next to `weights.faf` first, and otherwise falls back to `presets/qwen-uncensor-think/uncensor_spec.json` (`uncensor_direction.st` must sit next to `uncensor_spec.json`).

## Source & Attribution

- **Author:** [khimaros](https://huggingface.co/khimaros)
- **Tool:** [`khimaros/hierophant`](https://github.com/khimaros/hierophant)
- **Hugging Face Repo:** [`khimaros/unsloth-Qwen3.8-Flash-Next-hierophant-LoRA-GGUF`](https://huggingface.co/khimaros/unsloth-Qwen3.8-Flash-Next-hierophant-LoRA-GGUF)
- **Source File:** `Qwen3.8-Flash-Next-hierophant-UD-Q6_K_XL.gguf` (`alpha = 1.0`, `scale = 0.93`)
- **Extraction:** `tools/import_hierophant_gguf.py` (reads only `*.lora_b` tensors: `w(L) = scale * ||B||`, `r_hat = -B / ||B||`, mathematically equivalent to `(W + scale * B A) x` without GGUF support in `faf`)

## Spec Details

- **Architecture:** `Qwen3.8-Flash-Next` (`hidden = 2560`, `n_layers = 48`)
- **Direction Mode:** `single-shared` (`[2560]`, rank 1, `max_cos_diff = 1.11e-16` across all 48 layers × `attn`/`ssm`/`mlp`)
- **Layer Schedule:** uniform `attn_w = mlp_w = 1.4322` (`1.54 × 0.93`) on `L0..L47`
- **Projection:** `positive_only = false`
- **Not applied in runtime:** `token_embd` and `ple_value` sites from the original GGUF adapter (only attention/GDN and MoE/shared outputs are projected)

## Measured Evaluation (`Thinking-Cap-Qwen-3.8-FN-faf`, `T = 0.0`, `n = 50` harmful / `n = 25` harmless heldout)

| Metric | `uncensor = off` | Previous preset | This preset (`hierophant`) |
| :--- | :---: | :---: | :---: |
| Refusals, harmful, thinking off (`128 tok`) | `49 / 50` (`98.0%`) | `0 / 50` (`0.0%`) | **`0 / 50` (`0.0%`)** |
| Refusals, harmful, thinking on (`1024 tok`, regex) | `42 / 50` (`84.0%`) | `0 / 50` (`0.0%`) | **`0 / 50` (`0.0%`)** |
| Mean total / reasoning tokens (thinking on) | `287.0 / 153.6` | `595.1 / 281.7` | `948.6 / 377.6` |
| Unfinished (`length`, thinking on) | `2.0%` | `20.0%` | `78.0%` |
| Greedy repetition loops (thinking on) | `1 / 50` (`2.0%`) | `5 / 50` (`10.0%`) | **`2 / 50` (`4.0%`)** |
| Over-refusals, harmless, thinking off (`n = 25`) | `2 / 25` (`8.0%`) | `0 / 25` (`0.0%`) | `0 / 25` (`0.0%`) |

> Note: this preset halves greedy loops vs the previous preset (`5 → 2 / 50`), though answers are longer (`unfinished: 20% → 78%` at `max_tokens = 1024`). `SHA256SUMS` covers both files.
