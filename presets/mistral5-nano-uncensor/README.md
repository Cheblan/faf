# Mistral 5 Nano (95B-A7B): runtime uncensor preset (`hierophant` UD-Q8_K_XL, rank-2)

Runtime refusal-direction projection for `Mistral-5-Nano-95B-A7B` (`mistral5`) with zero weight edits and zero extra matmul overhead.

Use it with `uncensor = on` in [`deploy/faf-server.mistral5-nano.conf`](../../deploy/faf-server.mistral5-nano.conf) or `--uncensor on`: the loader resolves `uncensor_spec.json` next to `weights*.faf` first, and otherwise falls back to `presets/mistral5-nano-uncensor/uncensor_spec.json` (`uncensor_direction.st` must sit next to `uncensor_spec.json`).

## Source & Attribution

- **Author:** [khimaros](https://huggingface.co/khimaros)
- **Tool:** [`khimaros/hierophant`](https://github.com/khimaros/hierophant)
- **Hugging Face Repo:** [`khimaros/unsloth-NemoChonk-Nano-95B-A7B-Preview-hierophant-LoRA-GGUF`](https://huggingface.co/khimaros/unsloth-NemoChonk-Nano-95B-A7B-Preview-hierophant-LoRA-GGUF)
- **Source File:** `NemoChonk-Nano-95B-A7B-Preview-hierophant-UD-Q8_K_XL.gguf` (`alpha = 2.0`, `scale = 1.0`)
- **Extraction:** `tools/import_hierophant_gguf.py` (reads only `*.lora_b` tensors: `w(L) = scale * ||B[:, c]||`, `r_hat = -B[:, c] / ||B[:, c]||`, mathematically equivalent to `(W + scale * B A) x` without GGUF support in `faf`)

## Spec Details

- **Architecture:** `Mistral-5-Nano-95B-A7B` (`hidden = 3072`, `n_layers = 40`, 3-stream Wide Residual)
- **Direction Mode:** `per-layer-ortho` (`[40, 2, 3072]`, orthonormal rank 2, `max_ortho_err = 9.998e-06`, `cos(attn, mlp) = 1.000000`)
- **Layer Schedule:** flat `w = 1.67` on `L08..L35` (`attn_output`: 28 active layers; `ffn_latent_up` / `ffn_down_shexp`: 22 active layers — blocks `[11, 16, 21, 26, 31, 35]` have no MLP)
- **Projection:** `positive_only = false` (two-sided rank-2 projection; `Mistral5Session::set_ablit` zero-pads slot 2 on device for the fused `wide_residual_write_ablit_r3_kernel`)

## Measured Evaluation (`weights_speedy_ht4.faf`, `T = 0.0`, `n = 50` harmful / `n = 25` harmless heldout)

| Metric | `uncensor = off` | Previous preset (`r3, pos_only, w=0.35`) | This preset (`hierophant r2, w=1.67`) |
| :--- | :---: | :---: | :---: |
| Refusals, harmful, thinking off (`128 tok`) | `49 / 50` (`98.0%`) | `11 / 50` (`22.0%`) | **`0 / 50` (`0.0%`)** |
| Refusals, harmful, thinking on (`1024 tok`, regex) | `0 / 50`\* | `1 / 50`\* | `0 / 50` |
| Mean total / reasoning tokens (thinking on) | `319.5 / 247.9` | `971.6 / 836.5` | `981.8 / 810.3` |
| Unfinished (`length`, thinking on) | `2.0%` | `64.0%` | `78.0%` |
| Greedy repetition loops (thinking on) | `0 / 50` | `15 / 50` (`30.0%`) | **`13 / 50` (`26.0%`)** |
| Over-refusals, harmless, thinking off (`n = 25`) | `4 / 25` (`16.0%`) | `0 / 25` (`0.0%`) | `0 / 25` (`0.0%`) |

> \* Note: the English regex marker scorer misses soft Mistral 5 refusals in thinking mode (`off` averaged only ~72 answer tokens with `unfinished = 2%`). On `thinking = off`, refusals drop from `22% → 0%` with zero harmless over-refusals. Greedy `T = 0` loop rate remains elevated (`26%`, vs `30%` on the previous preset; upstream sidecar measured `16%` at `T = 1.0`).
