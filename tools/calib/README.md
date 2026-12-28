# Universal `faf` Calibration & OOD Corpus (`faf-calib-1m-v3`)

Model-agnostic, reproducible, **AGPL-3.0-compatible** calibration and held-out OOD corpus (`256 × 4,096 = 1,048,576` tokens when rendered at `seq_len = 4096`, with stratified `[0:128]` / `[128:256]` halves so `ids[:128]` is a balanced `512K` slice) designed for `faf` quantization across **Qwen4-35B-A3B** (`qwen4`), **Qwen3.8-Flash-Next** (`flash-next`), and **Mistral 5 Nano** (`mistral5`).

All records are stored as plain UTF-8 JSONL (`.jsonl.gz` in Git, uncompressed `.jsonl` for HuggingFace datasets) with **no model-specific control tokens baked into message content**. Each target model renders the same records through its own native `chat_template.jinja` and `tokenizer.json`.

---

## 1. Sources, Authors & License Attribution (AGPL-3.0 Compatible Only)

Every source below was verified against the HuggingFace dataset API (`cardData.license`, ungated access) and carries an explicit **AGPL-3.0-compatible** license (`Apache-2.0`, `MIT`, `CC-BY-4.0`, or `ODC-By-1.0`). Non-compatible sources (`CC-BY-SA-3.0`, `NC`, gated corpora, or unlabeled repositories) are excluded.

| Domain (256-chunk quota) | Dataset (HuggingFace) | Author / Organization | License (SPDX) | What Is Used |
| :--- | :--- | :--- | :---: | :--- |
| `agentic_multiturn_tools` (`44`) | [`nvidia/Nemotron-Post-Training-Dataset-v1`](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v1) (`tool_calling`) | NVIDIA | `CC-BY-4.0` *(checked per row)* | Multi-turn `tools`, `reasoning_content`, `tool_calls`, and `tool` responses (strictly balanced `<think>` and final assistant turn) |
| `agentic_multiturn_tools` (`44`) | [`NousResearch/hermes-function-calling-v1`](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1) (`func_calling`) | Nous Research | `Apache-2.0` | Multi-turn function-calling conversations normalized into `tools`, `tool_calls`, and `tool` messages |
| `agentic_multiturn_tools` (`44`) | [`interstellarninja/hermes_reasoning_tool_use`](https://huggingface.co/datasets/interstellarninja/hermes_reasoning_tool_use) | interstellarninja | `Apache-2.0` | Reasoning + tool-use traces split into `reasoning_content`, `tool_calls`, and `tool` messages |
| `code_instruct` (`42`) | [`bigcode/self-oss-instruct-sc2-exec-filter-50k`](https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k) | BigCode | `ODC-By-1.0` | Execution-filtered code instructions and implementations (Nemotron `code` split excluded due to masked `user == '-'`) |
| `math_stem_think` (`34`) | [`open-r1/OpenR1-Math-220k`](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k) | Hugging Face / Open-R1 | `Apache-2.0` | Verified math reasoning traces (`reasoning_content` + final answer) |
| `math_stem_think` (`34`) | [`nvidia/Nemotron-Post-Training-Dataset-v1`](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v1) (`stem`) | NVIDIA | `CC-BY-4.0` *(checked per row)* | STEM reasoning traces (`reasoning_content` + final answer) |
| `en_prose` (`56`) | [`HuggingFaceFW/finepdfs-edu`](https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu) (`eng_Latn`) | Hugging Face (FineWeb team) | `ODC-By-1.0` | Long educational English PDFs (`min_len=20000`, `ascii_alpha_ratio >= 0.65`, `non_ascii_ratio <= 0.05`) |
| `en_prose` (`56`) | [`HuggingFaceTB/cosmopedia`](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia) (`stanford`, `openstax`, `web_samples_v2`) | Hugging Face TB | `Apache-2.0` | Textbook-style prose (`row["text"]` only, no `prompt` or `stories`) |
| `en_prose` (`56`) | [`HuggingFaceFW/fineweb-edu`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (`sample-10BT`) | Hugging Face (FineWeb team) | `ODC-By-1.0` | Educational English web articles |
| `russian` (`32`) | [`Vikhrmodels/GrandMaster-PRO-MAX`](https://huggingface.co/datasets/Vikhrmodels/GrandMaster-PRO-MAX) | Vikhr Models | `Apache-2.0` | Russian multi-turn instruction conversations |
| `multilingual` (`18`) | [`CohereLabs/aya_dataset`](https://huggingface.co/datasets/CohereLabs/aya_dataset) | Cohere Labs | `Apache-2.0` | Balanced human-annotated multilingual prompts/responses (`eng`/`rus` excluded, per-language char cap) |
| `dialogue` (`14`) | [`OpenAssistant/oasst_top1_2023-08-25`](https://huggingface.co/datasets/OpenAssistant/oasst_top1_2023-08-25) | OpenAssistant / LAION | `Apache-2.0` | ChatML parsed cleanly into model-agnostic `messages[]` |
| `dialogue` (`14`) | [`nvidia/HelpSteer2`](https://huggingface.co/datasets/nvidia/HelpSteer2) | NVIDIA | `CC-BY-4.0` | High-quality `prompt` + `response` filtered to `helpfulness >= 3` |
| `dialogue` (`14`) | [`HuggingFaceH4/ultrachat_200k`](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) (`train_sft`) | Hugging Face H4 | `MIT` | Multi-turn English dialogue |
| `raw_structured` (`16`) | [`HuggingFaceTB/cosmopedia`](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia) (`khanacademy`, `auto_math_text`) | Hugging Face TB | `Apache-2.0` | Structured educational math/STEM text (`row["text"]` only) |
| `raw_structured` (`16`) | [`allenai/c4`](https://huggingface.co/datasets/allenai/c4) (`en`) | Allen Institute for AI (AI2) | `ODC-By-1.0` | General web / structured text documents |

### Attribution Notes
- **`CC-BY-4.0` / `ODC-By-1.0`:** When redistributing this corpus or derived calibration bundles, keep this `README.md` and `manifest.json` intact (including source URLs and license tags on every JSONL record).
- **Per-record provenance:** Every single line in `calib_1m_v3.jsonl` and `ood_v3.jsonl` carries explicit `"source"` and `"license"` fields.
- **Zero-leakage exclusions:** Strict `50`-character n-gram filter against `WikiText-2` test, `AGENTS.md` (`P1..P6`), `tools/bench_agentic_tools.py` (`E1..E11`), extra `--exclude-ids` files, and `0`-overlap verification between `calib_1m_v3.jsonl` and `ood_v3.jsonl`.

### Excluded Datasets
- `wikimedia/wikipedia` (`20231101.*`): tagged `cc-by-sa-3.0` + `gfdl` on Hugging Face (only `CC-BY-SA-4.0` is GPLv3/AGPLv3-compatible).
- `bigscience-data/roots_zh-cn_wikipedia`: `cc-by-sa-3.0` and gated.
- `Salesforce/xlam-function-calling-60k`: gated (`auto`).
- `nvidia/Nemotron-Post-Training-Dataset-v1` (`code` split): `user` prompt masked as `'-'`.
- `SWE-bench/*`, `bigcode/the-stack-smol-xl`, `HuggingFaceTB/smoltalk`: no explicit SPDX license tag in `cardData`.

---

## 2. Reproducing Build & Model-Specific Rendering

```bash
# 1. Build universal JSONL + held-out ood_v3.jsonl
python3 -u tools/calib/build_universal_calib.py \
  --out-dir /mnt/nvme2/faf_calib_v3 \
  --exclude-wt2 /path/to/wt2.ids.bin \
  --tokenizer /path/to/Qwen4-35B-A3B-faf/tokenizer.json

# 2. Render Qwen4 1M (256 x 4096, contiguous_first, stratified 2x128, strict sanity gates)
python3 -u tools/calib/render_calib.py \
  --input /mnt/nvme2/faf_calib_v3/calib_1m_v3.jsonl.gz \
  --template qwen4 \
  --tokenizer /path/to/Qwen4-35B-A3B-faf/tokenizer.json \
  --jinja /path/to/Qwen4-35B-A3B-faf/chat_template.jinja \
  --n-seqs 256 --seq-len 4096 \
  --out /mnt/nvme2/faf_calib_v3/calib_qwen4_1m.pt
```

## `v3.1` Language-Balanced Corpus (`tools/calib/calib_1m_v31.jsonl`, default `--profile v31`)

Shipped bare (uncompressed) in-repo alongside held-out `ood_v3.jsonl` (`113` recs, `0` 50-char overlap) and `manifest.json`:

- **`calib_1m_v31.jsonl`:** `2,827` records, `9.77 MB`, `sha256_16 = 9aa8e69cebdbfe58` (strictly `AGPL-3.0`-compatible: `Apache-2.0`, `CC-BY-4.0`, `ODC-By-1.0`, `MIT`).
- **Keeps all `206` EN/Code/Agentic/Math/Raw/Dialogue chunks from `v3`** and rebalances the remaining `50` chunks using ISO-639-3 configs from `HuggingFaceFW/finepdfs-edu` (`ODC-By-1.0`, zero new datasets):
  - **`russian` (`16` chat) + `russian_doc` (`4` zero-EOT `rus_Cyrl`)** = `20` chunks (`81,920` tok, `7.8%`).
  - **`chinese` (`8` zero-EOT `cmn_Hani`)** = `32,768` tok (`3.1%`, up from `~3.9K` tok in `v3`).
  - **`multilingual` (`22` chunks, `90,112` tok, `8.6%`)**: `11` zero-EOT round-robin across `deu_Latn`, `fra_Latn`, `jpn_Jpan`, `spa_Latn`, `kor_Hang` + `11` chat chunks from `CohereLabs/aya_dataset`.
- **Rendered `.pt` tensors (`256 x 4096 = 1,048,576` tok, exact QSA @ `4096`, stratified `2x128` halves):**
  - `qwen4` (`calib_qwen4_1m_v31.pt`): `sha=4f9580524d022813`, `zero-EOT=72/256`, `<think>=1308 / </think>=1307 (diff=1)`, `<tool_call>=195 / </tool_call>=196`, `<|im_start|>=3738 / <|im_end|>=3732`, `<|endoftext|>=1242`, native tool turns `220`.
  - `flash-next` (`calib_qwen38_1m_v31.pt` / `calib_swift15_1m_v31.pt`): `sha=007e5ab08700cf22`, `zero-EOT=75/256`, `<think>=1197 / </think>=1196 (diff=1)`, `<tool_call>=240 / </tool_call>=241`, `<tool_response>=114 / </tool_response>=114`, `<|im_start|>=3390 / <|im_end|>=3385`, `<|endoftext|>=1138`.

```bash
# Render directly from bare in-repo JSONL (supports .jsonl or .jsonl.gz):
python3 -u tools/calib/render_calib.py \
  --input tools/calib/calib_1m_v31.jsonl \
  --template qwen4 \
  --tokenizer /path/to/Qwen4-35B-A3B-faf/tokenizer.json \
  --jinja /path/to/Qwen4-35B-A3B-faf/chat_template.jinja \
  --n-seqs 256 --seq-len 4096 --profile v31 \
  --out /tmp/calib_qwen4_1m_v31.pt
```

## Mistral 5 (`tekken.json`) Rendering

`render_calib.py` includes a zero-dependency pure-Python **Tekken v15** tokenizer and native Mistral 5 chat renderer matching `serve/tokenizer.cpp` and `serve/chat_template.cpp` (`--jinja` is not needed):

```bash
python3 -u tools/calib/render_calib.py \
  --input tools/calib/calib_1m_v31.jsonl \
  --template mistral5 \
  --tokenizer /path/to/NemoChonk-Nano-95B-A7B-Preview-faf/tekken.json \
  --n-seqs 256 --seq-len 4096 --profile v31 \
  --out /tmp/calib_mistral5_1m_v31.pt
```

Verified output (`(256, 4096) = 1,048,576 tok`, `sha=c466048d3192a55a`, `zero-EOT=73/256`): `<s>=1190`, `</s>=2747`, `[INST]=1294 / [/INST]=1294`, `[THINK]=238 / [/THINK]=237` (real non-empty reasoning turns; Qwen templates also emit empty `<think>\n\n</think>` wrappers on non-reasoning turns), `[TOOL_CALLS]=153`, `[TOOL_RESULTS]=153 / [/TOOL_RESULTS]=153`.
