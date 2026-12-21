#!/usr/bin/env python3
"""Extract runtime ablation vectors (uncensor_spec.json + uncensor_direction.st)
from a khimaros/hierophant LoRA GGUF adapter without needing GGUF support in faf.

Math (from hierophant DESIGN.md):
  Hierophant stores rank-k LoRA factors A = Q^T W and B = -w * Q with alpha = k.
  At runtime with scale s:
      (W + s * B A) x = (I - (s * w) * Q Q^T) (W x)
  which is identical to faf's runtime ablit projection on sublayer outputs.
  We only need the tiny *.lora_b tensors (A is never read):
      w(L) = s * ||B[:, c]||,   r_hat = -B[:, c] / ||B[:, c]||
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

GGUF_MAGIC = b"GGUF"

# GGUF metadata value types
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

# GGML tensor types needed for lora_b
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_BF16 = 30

_LAYER_B_RE = re.compile(r"^blk\.(\d+)\.([a-zA-Z0-9_]+)\.weight\.lora_b$")
_GLOBAL_B_RE = re.compile(r"^([a-zA-Z0-9_]+)\.weight\.lora_b$")


def _read_exact(f, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise ValueError(f"truncated GGUF: wanted {n} bytes, got {len(buf)}")
    return buf


def _read_u32(f) -> int:
    return struct.unpack("<I", _read_exact(f, 4))[0]


def _read_u64(f) -> int:
    return struct.unpack("<Q", _read_exact(f, 8))[0]


def _read_str(f) -> str:
    n = _read_u64(f)
    return _read_exact(f, n).decode("utf-8")


def _skip_kv_val(f, vtype: int):
    if vtype in (GGUF_TYPE_UINT8, GGUF_TYPE_INT8, GGUF_TYPE_BOOL):
        return _read_exact(f, 1)
    if vtype in (GGUF_TYPE_UINT16, GGUF_TYPE_INT16):
        return _read_exact(f, 2)
    if vtype == GGUF_TYPE_UINT32:
        return _read_u32(f)
    if vtype == GGUF_TYPE_INT32:
        return struct.unpack("<i", _read_exact(f, 4))[0]
    if vtype == GGUF_TYPE_FLOAT32:
        return struct.unpack("<f", _read_exact(f, 4))[0]
    if vtype == GGUF_TYPE_UINT64:
        return _read_u64(f)
    if vtype == GGUF_TYPE_INT64:
        return struct.unpack("<q", _read_exact(f, 8))[0]
    if vtype == GGUF_TYPE_FLOAT64:
        return struct.unpack("<d", _read_exact(f, 8))[0]
    if vtype == GGUF_TYPE_STRING:
        return _read_str(f)
    if vtype == GGUF_TYPE_ARRAY:
        etype = _read_u32(f)
        count = _read_u64(f)
        return [_skip_kv_val(f, etype) for _ in range(count)]
    raise ValueError(f"unsupported GGUF metadata type {vtype}")


def _bf16_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


def _decode_tensor(raw: bytes, ttype: int, count: int) -> List[float]:
    if ttype == GGML_TYPE_F32:
        if len(raw) != count * 4:
            raise ValueError(f"F32 size mismatch: {len(raw)} vs {count * 4}")
        return list(struct.unpack(f"<{count}f", raw))
    if ttype == GGML_TYPE_F16:
        if len(raw) != count * 2:
            raise ValueError(f"F16 size mismatch: {len(raw)} vs {count * 2}")
        return list(struct.unpack(f"<{count}e", raw))
    if ttype == GGML_TYPE_BF16:
        if len(raw) != count * 2:
            raise ValueError(f"BF16 size mismatch: {len(raw)} vs {count * 2}")
        return [_bf16_to_f32(u) for u in struct.unpack(f"<{count}H", raw)]
    raise ValueError(f"unsupported GGML tensor type {ttype} for lora_b")


def _tensor_nbytes(ttype: int, count: int) -> int:
    if ttype == GGML_TYPE_F32:
        return count * 4
    if ttype in (GGML_TYPE_F16, GGML_TYPE_BF16):
        return count * 2
    raise ValueError(f"unsupported GGML tensor type {ttype}")


def parse_gguf_header_and_lora_b(path: str) -> Tuple[dict, Dict[str, Tuple[List[int], int, List[float]]]]:
    with open(path, "rb") as f:
        magic = _read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{path}: bad magic {magic!r}")
        version = _read_u32(f)
        if version not in (2, 3):
            raise ValueError(f"{path}: unsupported GGUF version {version}")
        n_tensors = _read_u64(f)
        n_kv = _read_u64(f)
        meta = {}
        for _ in range(n_kv):
            k = _read_str(f)
            vt = _read_u32(f)
            meta[k] = _skip_kv_val(f, vt)
        align = int(meta.get("general.alignment", 32))
        infos = []
        for _ in range(n_tensors):
            name = _read_str(f)
            n_dims = _read_u32(f)
            ne = [_read_u64(f) for _ in range(n_dims)]
            ttype = _read_u32(f)
            offset = _read_u64(f)
            infos.append((name, ne, ttype, offset))
        pos = f.tell()
        data_start = ((pos + align - 1) // align) * align

        out = {}
        for name, ne, ttype, offset in infos:
            if not name.endswith(".lora_b"):
                continue
            count = math.prod(ne)
            nb = _tensor_nbytes(ttype, count)
            f.seek(data_start + offset)
            vals = _decode_tensor(_read_exact(f, nb), ttype, count)
            out[name] = (ne, ttype, vals)
    return meta, out


def _norm(v: List[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def _dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _write_safetensors_f32(path: Path, name: str, shape: List[int], flat: List[float]) -> None:
    data = struct.pack(f"<{len(flat)}f", *flat)
    hdr = json.dumps({name: {"dtype": "F32", "shape": shape, "data_offsets": [0, len(data)]}}).encode("utf-8")
    # Pad header to 8-byte alignment
    pad = (-len(hdr)) % 8
    hdr += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr)))
        f.write(hdr)
        f.write(data)


def convert(gguf_path: str, json_path: str | None, out_dir: str, scale_override: float | None,
            pad_rank_to: int | None, force_shared: bool) -> dict:
    meta, lora_b = parse_gguf_header_and_lora_b(gguf_path)
    if not lora_b:
        raise ValueError(f"{gguf_path}: no *.lora_b tensors found")

    sidecar = {}
    if json_path:
        with open(json_path, "r", encoding="utf-8") as f:
            sidecar = json.load(f)

    alpha = float(meta.get("adapter.lora.alpha", sidecar.get("rank", 1.0)))
    ext_scale = float(scale_override if scale_override is not None else sidecar.get("scale", 1.0))

    # Detect rank and hidden dim from first block lora_b tensor
    layer_attn: Dict[int, List[List[float]]] = {}
    layer_mlp: Dict[int, List[List[float]]] = {}
    layer_misc: Dict[int, Dict[str, List[List[float]]]] = {}
    global_sites: Dict[str, List[List[float]]] = {}
    hidden = None
    rank = None
    n_layers = 0

    for name, (ne, _ttype, vals) in sorted(lora_b.items()):
        # Strip trailing singleton dims (GGML may store 2D tensors as [rank, hidden, 1, 1])
        ne_eff = list(ne)
        while len(ne_eff) > 2 and ne_eff[-1] == 1:
            ne_eff.pop()
        # GGML ne = [rank, hidden] (2D) or [rank, hidden, n_expert] (3D, rank is fastest)
        if len(ne_eff) == 2:
            k, d = ne_eff
            n_exp = 1
        elif len(ne_eff) == 3:
            k, d, n_exp = ne_eff
        else:
            raise ValueError(f"{name}: unexpected lora_b shape {ne}")
        if hidden is None:
            rank, hidden = k, d
        elif rank != k or hidden != d:
            raise ValueError(f"{name}: shape [{k}, {d}] != expected [{rank}, {hidden}]")

        # Note: in GGML ne=[rank, hidden] means flat layout [hidden, rank] (rank varies fastest).
        # Verify slice 0 == slice 1..n_exp-1 for expert tensors (all experts share same B = -w * Q).
        cols = []
        stride_e = k * d
        for c in range(k):
            col = [vals[row * k + c] for row in range(d)]
            cols.append(col)
        if n_exp > 1:
            # Check last expert matches expert 0
            last_base = (n_exp - 1) * stride_e
            max_diff = 0.0
            for c in range(k):
                for row in range(d):
                    max_diff = max(max_diff, abs(vals[row * k + c] - vals[last_base + row * k + c]))
            if max_diff > 1e-4:
                print(f"WARNING: {name} expert slices differ by max {max_diff:.3e}", file=sys.stderr)

        m = _LAYER_B_RE.match(name)
        if m:
            L = int(m.group(1))
            site = m.group(2)
            n_layers = max(n_layers, L + 1)
            if site in ("attn_output", "ssm_out"):
                layer_attn[L] = cols
            elif site in ("ffn_down_exps", "ffn_down_shexp", "ffn_latent_up", "ffn_down"):
                layer_mlp[L] = cols
            else:
                layer_misc.setdefault(L, {})[site] = cols
        else:
            mg = _GLOBAL_B_RE.match(name)
            if mg:
                global_sites[mg.group(1)] = cols
            else:
                raise ValueError(f"unrecognized lora_b tensor name: {name}")

    # Infer full n_layers from sidecar/arch when trailing layers have zero weight
    sidecar_arch = sidecar.get("arch", "")
    if sidecar_arch == "nemochonk":
        n_layers = max(n_layers, 40)
    elif "Qwen4-35B-A3B" in gguf_path or "qwen4-35b" in gguf_path.lower():
        n_layers = max(n_layers, 40)
    elif "Qwen3.8-Flash-Next" in gguf_path or "qwen3.8" in gguf_path.lower():
        n_layers = max(n_layers, 48)

    eff_factor = ext_scale * (alpha / float(rank))
    out_rank = pad_rank_to if pad_rank_to is not None else rank
    if out_rank < rank:
        raise ValueError(f"--pad-rank-to {out_rank} < adapter rank {rank}")

    # Extract per-layer weights & unit directions (B[:, c] = -w * q_c)
    attn_w = [0.0] * n_layers
    mlp_w = [0.0] * n_layers
    dirs: List[List[List[float]]] = [[[0.0] * hidden for _ in range(out_rank)] for _ in range(n_layers)]
    layer_has_dir = [False] * n_layers
    max_ortho_err = 0.0
    max_norm_spread = 0.0
    ref_dirs: List[List[float]] | None = None
    max_cos_diff_shared = 0.0

    def extract_cols(L: int, cols: List[List[float]]) -> Tuple[float, List[List[float]]]:
        nonlocal max_ortho_err, max_norm_spread
        norms = [_norm(c) for c in cols]
        nz = [n for n in norms if n > 1e-12]
        if not nz:
            return 0.0, [[0.0] * hidden for _ in range(rank)]
        w_raw = sum(nz) / len(nz)
        max_norm_spread = max(max_norm_spread, max(abs(n - w_raw) for n in nz))
        qs = []
        for c, nrm in zip(cols, norms):
            if nrm <= 1e-12:
                qs.append([0.0] * hidden)
            else:
                # B = -w * Q -> q = -B / ||B||
                qs.append([-x / nrm for x in c])
        for i in range(rank):
            for j in range(i + 1, rank):
                if norms[i] > 1e-12 and norms[j] > 1e-12:
                    max_ortho_err = max(max_ortho_err, abs(_dot(qs[i], qs[j])))
        return eff_factor * w_raw, qs

    for L in range(n_layers):
        qs_l = None
        if L in layer_attn:
            w, qs_l = extract_cols(L, layer_attn[L])
            attn_w[L] = w
        if L in layer_mlp:
            w, qs_m = extract_cols(L, layer_mlp[L])
            mlp_w[L] = w
            if qs_l is None:
                qs_l = qs_m
            else:
                # Check attn and mlp share the same direction basis on this layer
                for c in range(rank):
                    if _norm(qs_l[c]) > 0.5 and _norm(qs_m[c]) > 0.5:
                        max_cos_diff_shared = max(max_cos_diff_shared, abs(1.0 - _dot(qs_l[c], qs_m[c])))
        if qs_l is not None:
            layer_has_dir[L] = True
            for c in range(rank):
                dirs[L][c] = qs_l[c]
            if ref_dirs is None and any(_norm(q) > 0.5 for q in qs_l):
                ref_dirs = [list(q) for q in qs_l]
            elif ref_dirs is not None:
                for c in range(rank):
                    if _norm(qs_l[c]) > 0.5 and _norm(ref_dirs[c]) > 0.5:
                        max_cos_diff_shared = max(max_cos_diff_shared, abs(1.0 - _dot(qs_l[c], ref_dirs[c])))

    if ref_dirs is None:
        raise ValueError("all lora_b tensors are zero")

    use_shared = force_shared or (out_rank == 1 and max_cos_diff_shared < 1e-4)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    st_path = out / "uncensor_direction.st"
    spec_path = out / "uncensor_spec.json"

    if use_shared:
        if out_rank != 1:
            raise ValueError("shared mode only supports rank=1")
        _write_safetensors_f32(st_path, "r", [hidden], ref_dirs[0])
    elif out_rank == 1:
        flat = [x for L in range(n_layers) for x in dirs[L][0]]
        _write_safetensors_f32(st_path, "r", [n_layers, hidden], flat)
    else:
        flat = [x for L in range(n_layers) for c in range(out_rank) for x in dirs[L][c]]
        _write_safetensors_f32(st_path, "r", [n_layers, out_rank, hidden], flat)

    skipped_misc = sorted({s for m in layer_misc.values() for s in m.keys()})
    skipped_global = sorted(global_sites.keys())

    spec = {
        "model": Path(gguf_path).name,
        "arch": "mistral5" if sidecar_arch == "nemochonk" else sidecar_arch,
        "hidden": hidden,
        "n_layers": n_layers,
        "rank": out_rank,
        "source_rank": rank,
        "direction_mode": "single-shared" if use_shared else "per-layer-ortho",
        "positive_only": False,
        "r_file": "uncensor_direction.st",
        "attn_w": attn_w,
        "mlp_w": mlp_w,
        "source": {
            "gguf": os.path.basename(gguf_path),
            "alpha": alpha,
            "scale": ext_scale,
            "targets": sidecar.get("targets", []),
            "skipped_layer_sites": skipped_misc,
            "skipped_global_sites": skipped_global,
            "directions": sidecar.get("directions", {}),
            "sidecar_eval_final": sidecar.get("eval", {}).get("final"),
        },
    }
    with open(spec_path, "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=2)
        f.write("\n")

    return {
        "out_dir": str(out),
        "hidden": hidden,
        "n_layers": n_layers,
        "source_rank": rank,
        "out_rank": out_rank,
        "shared": use_shared,
        "alpha": alpha,
        "scale": ext_scale,
        "active_attn_layers": sum(1 for w in attn_w if w != 0.0),
        "active_mlp_layers": sum(1 for w in mlp_w if w != 0.0),
        "attn_w_range": (min((w for w in attn_w if w > 0), default=0.0), max(attn_w)),
        "mlp_w_range": (min((w for w in mlp_w if w > 0), default=0.0), max(mlp_w)),
        "max_ortho_err": max_ortho_err,
        "max_norm_spread": max_norm_spread,
        "max_cos_diff_shared": max_cos_diff_shared,
        "skipped_layer_sites": skipped_misc,
        "skipped_global_sites": skipped_global,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("gguf", help="path to hierophant LoRA .gguf file")
    ap.add_argument("--json", help="optional sidecar .json (for scale/targets/eval metadata)")
    ap.add_argument("--out-dir", required=True, help="output directory for uncensor_spec.json and uncensor_direction.st")
    ap.add_argument("--scale", type=float, default=None, help="override runtime scale from sidecar JSON")
    ap.add_argument("--pad-rank-to", type=int, default=None, help="zero-pad rank (e.g. 3 for Mistral 5 rank-3 kernel)")
    ap.add_argument("--force-shared", action="store_true", help="write 1D shared direction vector")
    args = ap.parse_args()

    res = convert(args.gguf, args.json, args.out_dir, args.scale, args.pad_rank_to, args.force_shared)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
