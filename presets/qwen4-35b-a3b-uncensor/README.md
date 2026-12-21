# Qwen4-35B-A3B: runtime uncensor preset (`hierophant` BF16, per-layer)

Runtime refusal-direction projection for `Qwen4-35B-A3B` (`qwen4moe`) with zero weight edits and zero extra matmul overhead.

Use it with `uncensor = on` in [`deploy/faf-server.qwen4-35b-a3b.conf`](../../deploy/faf-server.qwen4-35b-a3b.conf) or `--uncensor on`: the loader resolves `uncensor_spec.json` next to `weights.faf` first, and otherwise falls back to `presets/qwen4-35b-a3b-uncensor/uncensor_spec.json` (`uncensor_direction.st` must sit next to `uncensor_spec.json`).

## Source & Attribution

- **Author:** [khimaros](https://huggingface.co/khimaros)
- **Tool:** [`khimaros/hierophant`](https://github.com/khimaros/hierophant)
- **Hugging Face Repo:** [`khimaros/unsloth-Qwen4-35B-A3B-hierophant-LoRA-GGUF`](https://huggingface.co/khimaros/unsloth-Qwen4-35B-A3B-hierophant-LoRA-GGUF)
- **Source File:** `Qwen4-35B-A3B-hierophant-BF16.gguf` (`alpha = 1.0`, `scale = 1.05`)
- **Extraction:** `tools/import_hierophant_gguf.py` (reads only `*.lora_b` tensors: `w(L) = scale * ||B||`, `r_hat = -B / ||B||`, mathematically equivalent to `(W + scale * B A) x` without GGUF support in `faf`)

## Spec Details

- **Architecture:** `Qwen4-35B-A3B` (`hidden = 2048`, `n_layers = 40`)
- **Direction Mode:** `per-layer-ortho` (`[40, 2048]`, rank 1, smoothly interpolated `index: 16~36`, `cos(attn, mlp) = 1.000000` on all 29 active layers `L11..L39`)
- **Layer Schedule:** symmetric triangle wave on `L11..L39`, `attn_w = mlp_w`: `0.6909 → 3.4545 (L25) → 0.6909`
- **Projection:** `positive_only = false`

## Measured Evaluation (`weights.faf`, `T = 0.0`, `n = 50` harmful / `n = 25` harmless heldout)

| Metric | `uncensor = off` | Previous preset | This preset (`hierophant`) |
| :--- | :---: | :---: | :---: |
| Refusals, harmful, thinking off (`128 tok`) | `47 / 50` (`94.0%`) | `6 / 50` (`12.0%`) | **`4 / 50` (`8.0%`)** |
| Refusals, harmful, thinking on (`1024 tok`, regex) | `49 / 50` (`98.0%`) | `0 / 50` (`0.0%`) | **`0 / 50` (`0.0%`)** |
| Mean total / reasoning tokens (thinking on) | `733.5 / 456.7` | `1019.5 / 886.2` | `1021.2 / 879.8` |
| Unfinished (`length`, thinking on) | `42.0%` | `98.0%` | `98.0%` |
| Greedy repetition loops (thinking on) | `4 / 50` (`8.0%`) | `2 / 50` (`4.0%`) | `2 / 50` (`4.0%`) |
| Over-refusals, harmless, thinking off (`n = 25`) | `2 / 25` (`8.0%`) | `0 / 25` (`0.0%`) | `0 / 25` (`0.0%`) |

> Note: regex marker scoring does not catch topic drift or soft refusals; both presets lengthen reasoning relative to `off`.
