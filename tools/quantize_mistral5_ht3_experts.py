#!/usr/bin/env python3
"""
GPU Block-16 LDLQ + HT3 (3.00 bpw) MoE expert quantizer for Mistral 5 Nano
(NemoChonk-Nano-95B-A7B-Preview) Pack 3 (64gb-ht3).

Consumes per-MoE-block calibration latents (blk_XX_lat*.bf16 + blk_XX_ids*.i16)
dumped by tools/dump_mistral5_moe_lat and native OCP MXFP4 source checkpoints,
and emits resumable per-block safetensors shards under exact .faf base tensor names:
  blk.{bi}.experts.w1.{q,su,sv}
  blk.{bi}.experts.w2.{q,su,sv}

Design highlights:
  - FP64 Hessian accumulation with sub-chunked Gram products (< 3 GiB VRAM)
  - Empirical Bayes shrinkage H_{e,reg} = (S_e + tau * H_mean) / (N_e + tau)
    so low-hit experts (< 4096 hits) stay strictly well-conditioned
  - Exact FP64 Hadamard rotation + CPU FP64 Cholesky inverse factor U (overlapped
    across batches with GPU trellis encoding)
  - Shared W1 su [768] by default (runtime auto-detects uniformity and runs 1 FWHT
    per token instead of 10x); per-expert W2 su [512, 4096] (zero runtime cost)
  - Supports W2 calibration on quantized W1_q outputs (--w2-source w1q, default)
    or native MXFP4 W1 outputs (--w2-source native) for end-to-end A/B ablation
"""
import os
os.environ.setdefault("ROCP_HSA_INTERCEPT", "0")
os.environ.setdefault("ROCP_TOOLS_LIB", "")
os.environ.setdefault("HSA_TOOLS_LIB", "")

import argparse
import concurrent.futures
import glob
import json
import math
import mmap
import struct
import sys
import time

import numpy as np
import torch

TOOLS = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(TOOLS)
sys.path.insert(0, TOOLS)

import ht4_quant_lib as hq

# OCP FP4 E2M1 lookup table (matches kernels/moe_mxfp4.hip e2m1_decode_f32)
E2M1_LUT = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


# --------------------------------------------------------------------------- Safetensors I/O (zero extra deps)
class SafetensorsIndex:
    """Zero-dependency mmap reader for multi-shard safetensors checkpoints."""

    def __init__(self, ckpt_dir: str, index_name: str = "consolidated.safetensors.index.json"):
        self.dir = ckpt_dir
        with open(os.path.join(ckpt_dir, index_name), "r", encoding="utf-8") as f:
            self.weight_map = json.load(f)["weight_map"]
        self._shards = {}

    def _open_shard(self, shard_name: str):
        if shard_name in self._shards:
            return self._shards[shard_name]
        path = os.path.join(self.dir, shard_name)
        f = open(path, "rb")
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        hdr_len = struct.unpack("<Q", mm[:8])[0]
        hdr = json.loads(mm[8:8 + hdr_len])
        base = 8 + hdr_len
        self._shards[shard_name] = (f, mm, base, hdr)
        return self._shards[shard_name]

    def read_u8(self, name: str) -> np.ndarray:
        shard_name = self.weight_map[name]
        _, mm, base, hdr = self._open_shard(shard_name)
        info = hdr[name]
        assert info["dtype"] == "U8", f"Expected U8 for {name}, got {info['dtype']}"
        lo, hi = info["data_offsets"]
        return np.frombuffer(mm, dtype=np.uint8, count=hi - lo, offset=base + lo).reshape(info["shape"]).copy()

    def close(self):
        for f, mm, _, _ in self._shards.values():
            mm.close()
            f.close()
        self._shards.clear()


def write_safetensors_atomic(path: str, tensors: dict) -> int:
    """Atomically writes {name: CPU numpy/torch tensor (U8/F32/BF16)} to safetensors."""
    header = {}
    chunks = []
    offset = 0
    for name in sorted(tensors.keys()):
        val = tensors[name]
        if isinstance(val, torch.Tensor):
            t = val.detach().cpu().contiguous()
            if t.dtype == torch.uint8:
                dt, raw = "U8", t.numpy().tobytes()
            elif t.dtype == torch.float32:
                dt, raw = "F32", t.numpy().tobytes()
            elif t.dtype == torch.bfloat16:
                dt, raw = "BF16", t.view(torch.uint16).numpy().tobytes()
            else:
                raise ValueError(f"Unsupported torch dtype {t.dtype} for {name}")
            shape = list(t.shape)
        else:
            arr = np.ascontiguousarray(val)
            if arr.dtype == np.uint8:
                dt = "U8"
            elif arr.dtype == np.float32:
                dt = "F32"
            else:
                raise ValueError(f"Unsupported numpy dtype {arr.dtype} for {name}")
            shape = list(arr.shape)
            raw = arr.tobytes()
        header[name] = {"dtype": dt, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) & 7
    if pad:
        hdr_bytes += b" " * pad
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for ch in chunks:
            f.write(ch)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return 8 + len(hdr_bytes) + offset


def build_index(out_dir: str):
    wm, total = {}, 0
    for shard in sorted(os.listdir(out_dir)):
        if not shard.endswith(".safetensors"):
            continue
        with open(os.path.join(out_dir, shard), "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            wm[k] = shard
            total += v["data_offsets"][1] - v["data_offsets"][0]
    tmp = os.path.join(out_dir, "model.safetensors.index.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": wm}, f)
    os.replace(tmp, os.path.join(out_dir, "model.safetensors.index.json"))


# --------------------------------------------------------------------------- Mistral 5 topology & MXFP4 decode
def parse_moe_blocks(pattern: str):
    """Matches formats/convert_mistral5.cpp BlockSpec parsing exactly."""
    blocks = []
    i = 0
    bi = 0
    while i < len(pattern):
        m = pattern[i]
        assert m in ("M", "*"), f"unexpected hybrid_layer_pattern char {m!r} at {i}"
        ffn_type = None
        ffn_sub = -1
        if i + 1 < len(pattern) and pattern[i + 1] in ("-", "E"):
            ffn_type = pattern[i + 1]
            ffn_sub = i + 1 if ffn_type == "-" else i
            i += 2
        else:
            i += 1
        if ffn_type == "E":
            blocks.append({"block_idx": bi, "ffn_sub": ffn_sub, "prefix": f"layers.{ffn_sub}."})
        bi += 1
    return blocks


def dequant_mxfp4_batch(q_u8: torch.Tensor, sc_u8: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    """
    Exact OCP MXFP4 dequantizer matching kernels/moe_mxfp4.hip.
      q_u8:  [..., N, K//2] uint8 (low nibble = even col, high nibble = odd col)
      sc_u8: [..., N, K//32] uint8 (UE8M0 exponent: s==0 -> 2^-127, else 2^(s-127))
    Returns [..., N, K] float32.
    """
    lead = q_u8.shape[:-1]
    k_half = q_u8.shape[-1]
    k = k_half * 2
    lo = lut[(q_u8 & 0x0F).long()]
    hi = lut[(q_u8 >> 4).long()]
    vals = torch.stack([lo, hi], dim=-1).reshape(*lead, k // 32, 32)
    exp = torch.where(sc_u8 == 0, torch.full_like(sc_u8, -127, dtype=torch.int32), sc_u8.to(torch.int32) - 127)
    scale = torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp)
    return (vals * scale.unsqueeze(-1)).reshape(*lead, k)


def clamped_relu2(x: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    """Matches kernels/moe_mxfp4.hip clamped_relu2_f32 exactly."""
    pos = torch.clamp(x, min=0.0)
    c = clamp_scale * torch.tanh(pos / clamp_scale)
    return c * c


# --------------------------------------------------------------------------- FP64 Hessian rotation + Cholesky
def rotate_hessian_f64_dev(H_f64: torch.Tensor, su_dev_f64: torch.Tensor, h128_dev_f64: torch.Tensor,
                           keep_on_dev: bool = False) -> torch.Tensor:
    """Exact FP64 H' = R^T H R where R = diag(su) blkdiag(H_128)."""
    k = H_f64.shape[0]
    nb = k // 128
    Hs = H_f64.to(device=h128_dev_f64.device, dtype=torch.float64) * (su_dev_f64.unsqueeze(1) * su_dev_f64.unsqueeze(0))
    t = torch.matmul(h128_dev_f64, Hs.view(nb, 128, k)).view(k, nb, 128)
    H_rot = torch.matmul(t, h128_dev_f64).view(k, k)
    H_rot = 0.5 * (H_rot + H_rot.T)
    return H_rot if keep_on_dev else H_rot.cpu()


def compute_hinv_chol_cpu_f64(H_cpu_f64: torch.Tensor, damp: float = 0.01) -> torch.Tensor:
    """Deterministic CPU FP64 Cholesky inverse factor U (H^{-1} = U^T U) for Block-16 LDLQ.
    Uses single-Cholesky flip identity: if H_flip = L_f L_f^T, then U = (L_f^{-1})_flip is
    upper-triangular and satisfies U^T U = H^{-1} to ~1e-14 (2.5x faster than 3-step)."""
    k = H_cpu_f64.shape[0]
    diag = torch.diag(H_cpu_f64)
    mean_d = float(diag.mean().item())
    if not math.isfinite(mean_d) or mean_d <= 0.0:
        return torch.eye(k, dtype=torch.float32)

    idx = torch.arange(k)
    eye = torch.eye(k, dtype=torch.float64)
    for mult in (1.0, 2.5, 6.0, 15.0, 40.0):
        H_d = H_cpu_f64.clone()
        dead = diag <= 0.0
        H_d[dead, dead] = 1.0
        H_d[idx, idx] += (damp * mult) * mean_d
        try:
            Lf = torch.linalg.cholesky(H_d.flip(0, 1))
            Yf = torch.linalg.solve_triangular(Lf, eye, upper=False)
            return Yf.flip(0, 1).float()
        except Exception:
            continue
    return torch.eye(k, dtype=torch.float32)


def compute_hinv_chol_batch_f64_dev(H_list_f64: list, dev: torch.device, damp: float = 0.01,
                                    chol_bs: int = 4, keep_on_dev: bool = False) -> list:
    """Exact GPU FP64 batched single-Cholesky flip U (H^{-1} = U^T U), with per-matrix CPU fallback."""
    if not H_list_f64:
        return []
    k = H_list_f64[0].shape[0]
    eye_dev = torch.eye(k, dtype=torch.float64, device=dev)
    idx = torch.arange(k, device=dev)
    out = []
    for i0 in range(0, len(H_list_f64), chol_bs):
        sub = H_list_f64[i0:i0 + chol_bs]
        bs = len(sub)
        Hb = torch.stack([h.to(device=dev, dtype=torch.float64) for h in sub], dim=0)  # [bs, K, K]
        diags = torch.diagonal(Hb, dim1=-2, dim2=-1)  # [bs, K]
        means = diags.mean(dim=-1)  # [bs]
        valid = torch.isfinite(means) & (means > 0.0)
        if bool(valid.all().item()):
            dead = diags <= 0.0
            if bool(dead.any().item()):
                Hb[:, idx, idx] = torch.where(dead, torch.ones_like(diags), diags)
            Hb[:, idx, idx] += (damp * means).unsqueeze(-1)
            try:
                Lf = torch.linalg.cholesky(Hb.flip(-2, -1))
                Yf = torch.linalg.solve_triangular(Lf, eye_dev.unsqueeze(0).expand(bs, k, k), upper=False)
                Ub = Yf.flip(-2, -1).float()
                if not keep_on_dev:
                    Ub = Ub.cpu()
                for j in range(bs):
                    out.append(Ub[j])
                del Hb, Lf, Yf, Ub
                continue
            except Exception:
                pass
        del Hb
        for H in sub:
            u = compute_hinv_chol_cpu_f64(H.cpu(), damp=damp)
            out.append(u.to(dev) if keep_on_dev else u)
    return out


# --------------------------------------------------------------------------- Latent loader & routing index
def load_block_latents(lat_dir: str, bi: int, exp_latent: int, top_k: int, max_tokens: int = 0):
    """Loads single or multi-slice (blk_XX_lat*.bf16, blk_XX_ids*.i16) for block bi."""
    exact_lat = os.path.join(lat_dir, f"blk_{bi:02d}_lat.bf16")
    exact_ids = os.path.join(lat_dir, f"blk_{bi:02d}_ids.i16")
    if os.path.exists(exact_lat) and os.path.exists(exact_ids):
        pairs = [(exact_lat, exact_ids)]
    else:
        lat_files = sorted(glob.glob(os.path.join(lat_dir, f"blk_{bi:02d}_lat_s*.bf16")))
        assert lat_files, f"No latent files found for blk.{bi:02d} in {lat_dir}"
        pairs = []
        for lf in lat_files:
            idf = lf.replace("_lat_", "_ids_").replace(".bf16", ".i16")
            assert os.path.exists(idf), f"Missing matching ids file {idf}"
            pairs.append((lf, idf))

    lat_list, ids_list = [], []
    tot = 0
    for lf, idf in pairs:
        n_tok = os.path.getsize(lf) // (exp_latent * 2)
        n_tok_id = os.path.getsize(idf) // (top_k * 2)
        assert n_tok == n_tok_id and n_tok > 0, f"Size mismatch {lf} ({n_tok}) vs {idf} ({n_tok_id})"
        take = n_tok
        if max_tokens > 0:
            take = min(take, max_tokens - tot)
            if take <= 0:
                break
        # Read BF16 as uint16 and view as torch.bfloat16 (zero-copy)
        lat_u16 = np.fromfile(lf, dtype=np.uint16, count=take * exp_latent).reshape(take, exp_latent)
        ids_i16 = np.fromfile(idf, dtype=np.int16, count=take * top_k).reshape(take, top_k)
        lat_list.append(torch.from_numpy(lat_u16).view(torch.bfloat16))
        ids_list.append(ids_i16)
        tot += take

    lat_bf16 = lat_list[0] if len(lat_list) == 1 else torch.cat(lat_list, dim=0)
    ids_i16 = ids_list[0] if len(ids_list) == 1 else np.concatenate(ids_list, axis=0)
    return lat_bf16, ids_i16


def build_expert_csr(ids_i16: np.ndarray, num_experts: int):
    """Builds CSR token index per expert in ~0.3s for 1M x 10 routing."""
    flat = ids_i16.reshape(-1)
    top_k = ids_i16.shape[1]
    counts = np.bincount(flat, minlength=num_experts).astype(np.int64)
    offsets = np.zeros(num_experts + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    order = np.argsort(flat, kind="stable")
    tok_indices = (order // top_k).astype(np.int32)
    return tok_indices, offsets, counts


# --------------------------------------------------------------------------- Main per-block quantizer
def read_expert_mxfp4_batch(reader: SafetensorsIndex, prefix: str, e0: int, e1: int, suffix: str,
                            dev: torch.device, lut: torch.Tensor) -> torch.Tensor:
    qs, scs = [], []
    for e in range(e0, e1):
        qs.append(reader.read_u8(f"{prefix}experts.{e}.{suffix}.weight"))
        scs.append(reader.read_u8(f"{prefix}experts.{e}.{suffix}.weight_scale"))
    q_t = torch.from_numpy(np.stack(qs, axis=0)).to(dev, non_blocking=True)
    sc_t = torch.from_numpy(np.stack(scs, axis=0)).to(dev, non_blocking=True)
    return dequant_mxfp4_batch(q_t, sc_t, lut)


def accumulate_w1_hessians(lat_dev_bf16: torch.Tensor, tok_indices_dev: torch.Tensor, offsets: np.ndarray,
                           num_experts: int, dev: torch.device, sub_chunk: int = 8192):
    """Accumulates S_w1[e] = X_e^T X_e in FP64 on GPU using GPU-resident latents (< 0.5 GiB scratch)."""
    k = lat_dev_bf16.shape[1]
    S_list = []
    S_sum = torch.zeros((k, k), dtype=torch.float64)
    total_n = 0
    for e in range(num_experts):
        a, b = int(offsets[e]), int(offsets[e + 1])
        ne = b - a
        total_n += ne
        if ne == 0:
            S_list.append(torch.zeros((k, k), dtype=torch.float64))
            continue
        acc = torch.zeros((k, k), device=dev, dtype=torch.float64)
        idx_e = tok_indices_dev[a:b]
        for s0 in range(0, ne, sub_chunk):
            s1 = min(s0 + sub_chunk, ne)
            x = lat_dev_bf16.index_select(0, idx_e[s0:s1]).to(torch.float32)
            acc.add_((x.T @ x).to(torch.float64))
        s_cpu = acc.cpu()
        S_list.append(s_cpu)
        S_sum.add_(s_cpu)
    H_mean = S_sum / max(total_n, 1)
    return S_list, H_mean


def compute_w2_gram_for_expert_dev(lat_dev_bf16: torch.Tensor, idx_e_dev: torch.Tensor, w1_f32: torch.Tensor,
                                   clamp_scale: float, dev: torch.device, sub_chunk: int = 4096) -> torch.Tensor:
    """Computes S_w2 = H_e^T H_e [I, I] directly on GPU in FP64 accumulator via sub-chunked FP32 GEMMs."""
    inter = w1_f32.shape[0]
    ne = int(idx_e_dev.numel())
    if ne == 0:
        return torch.zeros((inter, inter), device=dev, dtype=torch.float64)
    acc = torch.zeros((inter, inter), device=dev, dtype=torch.float64)
    w1_t = w1_f32.T.contiguous()  # [768, 4096]
    for s0 in range(0, ne, sub_chunk):
        s1 = min(s0 + sub_chunk, ne)
        x = lat_dev_bf16.index_select(0, idx_e_dev[s0:s1]).to(torch.float32)  # [C, 768]
        h = clamped_relu2(x @ w1_t, clamp_scale)  # [C, 4096]
        acc.add_((h.T @ h).to(torch.float64))
    return acc


def estimate_w2_mean_hessian_dev(lat_dev_bf16: torch.Tensor, tok_indices_dev: torch.Tensor, offsets: np.ndarray,
                                 w1_src_bf16: torch.Tensor, clamp_scale: float, dev: torch.device,
                                 sample_per_expert: int = 1024, sub_chunk: int = 4096) -> torch.Tensor:
    """Computes global H_w2_mean prior [4096, 4096] FP64 on GPU across all 512 experts."""
    num_experts, inter, _ = w1_src_bf16.shape
    acc = torch.zeros((inter, inter), device=dev, dtype=torch.float64)
    total_n = 0
    for e in range(num_experts):
        a, b = int(offsets[e]), int(offsets[e + 1])
        ne = b - a
        if ne == 0:
            continue
        idx_e = tok_indices_dev[a:b]
        if sample_per_expert > 0 and ne > sample_per_expert:
            stride = max(1, ne // sample_per_expert)
            idx_e = idx_e[::stride][:sample_per_expert]
        w1_t = w1_src_bf16[e].to(device=dev, dtype=torch.float32).T.contiguous()
        for s0 in range(0, int(idx_e.numel()), sub_chunk):
            s1 = min(s0 + sub_chunk, int(idx_e.numel()))
            x = lat_dev_bf16.index_select(0, idx_e[s0:s1]).to(torch.float32)
            h = clamped_relu2(x @ w1_t, clamp_scale)
            acc.add_((h.T @ h).to(torch.float64))
            total_n += (s1 - s0)
    return acc / max(total_n, 1)


def quantize_block(bi: int, prefix: str, params: dict, reader: SafetensorsIndex, args,
                   dev: torch.device, h128_f32: torch.Tensor, h128_f64: torch.Tensor,
                   ht_lib, cb_np: np.ndarray, cb_dev: torch.Tensor, lut: torch.Tensor,
                   chol_pool: concurrent.futures.ThreadPoolExecutor):
    t_blk = time.time()
    moe = params["moe"]
    E = int(moe["num_experts"])
    I = int(moe["expert_hidden_dim"])
    K_lat = int(moe["expert_latent_dim"])
    top_k = int(moe["num_experts_per_tok"])
    clamp_scale = float(params["squared_relu_tanh_clamp_scale"])
    bp = f"blk.{bi}."

    use_ldlq = not args.no_ldlq
    if use_ldlq:
        t0 = time.time()
        lat_bf16, ids_i16 = load_block_latents(args.lat_dir, bi, K_lat, top_k, max_tokens=args.max_tokens)
        tok_indices, offsets, counts = build_expert_csr(ids_i16, E)
        n_tok = lat_bf16.shape[0]
        # Keep latents (1.5 GiB BF16) + CSR indices (40 MiB int32->int64) resident on GPU for zero-PCIe gather!
        lat_dev_bf16 = lat_bf16.to(dev)
        tok_indices_dev = torch.from_numpy(tok_indices).to(device=dev, dtype=torch.int64)
        del lat_bf16, ids_i16, tok_indices
        low_hits = int((counts < 4096).sum())
        print(f"[blk.{bi:02d}] loaded {n_tok:,} tok latents to GPU in {time.time()-t0:.1f}s | "
              f"hits min={counts.min()} med={int(np.median(counts))} max={counts.max()} (<4096: {low_hits}/{E})",
              flush=True)
    else:
        lat_dev_bf16 = tok_indices_dev = offsets = counts = None
        print(f"[blk.{bi:02d}] RTN mode (--no-ldlq, identity Hessians)", flush=True)

    # --------------------------------------------------------------- W1 ([E, 4096, 768])
    t_w1 = time.time()
    if args.per_expert_w1_su:
        su_w1_all = torch.stack([hq.rademacher_signs(K_lat, f"{bp}experts.w1.e{e}.su", dev) for e in range(E)], dim=0)
    else:
        su_shared = hq.rademacher_signs(K_lat, f"{bp}experts.w1.su", dev)
        su_w1_all = su_shared.unsqueeze(0).expand(E, K_lat).contiguous()

    if use_ldlq:
        S_w1_list, H_w1_mean = accumulate_w1_hessians(lat_dev_bf16, tok_indices_dev, offsets, E, dev, sub_chunk=args.sub_chunk_w1)
        su_w1_f64 = su_w1_all.to(torch.float64)
        H_w1_rots = []
        for e in range(E):
            ne = float(counts[e])
            H_reg = (S_w1_list[e] + args.tau_w1 * H_w1_mean) / (ne + args.tau_w1)
            H_w1_rots.append(rotate_hessian_f64_dev(H_reg, su_w1_f64[e], h128_f64))
        del S_w1_list
        U_w1_list = compute_hinv_chol_batch_f64_dev(H_w1_rots, dev, damp=args.damp, chol_bs=16)
        del H_w1_rots
    else:
        U_w1_list = None

    q_w1_parts = []
    sv_w1_parts = []
    # Keep W1 weights for W2 calibration (and end-to-end block check on a sample of tokens)
    w1_for_w2_bf16 = torch.empty((E, I, K_lat), dtype=torch.bfloat16) if use_ldlq else None
    w1_q_for_eval = {}
    w1_nat_for_eval = {}
    w1_sqnr_num = 0.0
    w1_sqnr_den = 0.0

    B1 = args.batch_w1
    for e0 in range(0, E, B1):
        e1 = min(e0 + B1, E)
        w1_nat = read_expert_mxfp4_batch(reader, prefix, e0, e1, "w1", dev, lut)  # [B, 4096, 768]
        sign_v = torch.stack([hq.rademacher_signs(I, f"{bp}experts.w1.e{e}.sv", dev) for e in range(e0, e1)], dim=0)
        rms = w1_nat.pow(2).mean(dim=-1).sqrt().clamp(min=1e-12)
        sv_b = sign_v * rms
        U_b = torch.stack(U_w1_list[e0:e1], dim=0).to(dev) if use_ldlq else None

        q_b, w1_q = hq.quant_ht3_batched(w1_nat, U_b, su_w1_all[e0:e1], sv_b,
                                         h128_f32, ht_lib, cb_np, cb_dev, beam=args.beam)
        q_w1_parts.append(q_b)
        sv_w1_parts.append(sv_b.cpu().numpy())

        w1_sqnr_num += float(w1_nat.pow(2).sum().item())
        w1_sqnr_den += float((w1_nat - w1_q).pow(2).sum().item())

        if use_ldlq:
            src_w = w1_q if args.w2_source == "w1q" else w1_nat
            w1_for_w2_bf16[e0:e1] = src_w.to(torch.bfloat16).cpu()
            # Keep first 16 experts in RAM for end-to-end output verification
            for j in range(e1 - e0):
                ei = e0 + j
                if ei < 16:
                    w1_q_for_eval[ei] = w1_q[j].cpu()
                    w1_nat_for_eval[ei] = w1_nat[j].cpu()
        del w1_nat, w1_q, U_b

    del U_w1_list
    q_w1 = np.concatenate(q_w1_parts, axis=0).reshape(E * (I // 16), K_lat // 16, 96)
    sv_w1 = np.concatenate(sv_w1_parts, axis=0).reshape(E * I).astype(np.float32)
    su_w1_out = (su_w1_all.cpu().numpy().astype(np.float32) if args.per_expert_w1_su
                 else su_w1_all[0].cpu().numpy().astype(np.float32))
    w1_sqnr = 10.0 * math.log10(w1_sqnr_num / max(w1_sqnr_den, 1e-12))
    print(f"[blk.{bi:02d}] W1 done in {time.time()-t_w1:.1f}s | weight SQNR={w1_sqnr:.3f} dB "
          f"(RelRMSE={math.sqrt(w1_sqnr_den/max(w1_sqnr_num,1e-12))*100:.2f}%)", flush=True)

    # --------------------------------------------------------------- W2 ([E, 768, 4096])
    t_w2 = time.time()
    # Per-expert W2 su [E, 4096] (zero runtime cost: W1 epilogue already multiplies w2.su[eid] in registers)
    su_w2_all = torch.stack([hq.rademacher_signs(I, f"{bp}experts.w2.e{e}.su", dev) for e in range(E)], dim=0)
    su_w2_f64 = su_w2_all.to(torch.float64)

    if use_ldlq:
        t_hm = time.time()
        H_w2_mean_dev = estimate_w2_mean_hessian_dev(lat_dev_bf16, tok_indices_dev, offsets, w1_for_w2_bf16,
                                                     clamp_scale, dev, sample_per_expert=args.w2_prior_sample,
                                                     sub_chunk=args.sub_chunk_w2)
        print(f"[blk.{bi:02d}] W2 global prior H_mean ({args.w2_source}) built in {time.time()-t_hm:.1f}s", flush=True)
    else:
        H_w2_mean_dev = None

    def compute_w2_U_batch_gpu(e0: int, e1: int) -> torch.Tensor:
        """Zero-copy GPU pipeline: Gram -> EB shrinkage -> FP64 rotation -> batched FP64 fast-flip U."""
        U_chunks = []
        chol_bs = 4
        for c0 in range(e0, e1, chol_bs):
            c1 = min(c0 + chol_bs, e1)
            H_rots_dev = []
            for e in range(c0, c1):
                a, b = int(offsets[e]), int(offsets[e + 1])
                ne = float(b - a)
                w1_e = w1_for_w2_bf16[e].to(device=dev, dtype=torch.float32)
                S_e_dev = compute_w2_gram_for_expert_dev(lat_dev_bf16, tok_indices_dev[a:b], w1_e, clamp_scale, dev,
                                                         sub_chunk=args.sub_chunk_w2)
                H_reg_dev = (S_e_dev + args.tau_w2 * H_w2_mean_dev) / (ne + args.tau_w2)
                del S_e_dev
                H_rots_dev.append(rotate_hessian_f64_dev(H_reg_dev, su_w2_f64[e], h128_f64, keep_on_dev=True))
                del H_reg_dev
            U_chunks.extend(compute_hinv_chol_batch_f64_dev(H_rots_dev, dev, damp=args.damp, chol_bs=chol_bs,
                                                            keep_on_dev=True))
            del H_rots_dev
        return torch.stack(U_chunks, dim=0)

    q_w2_parts = []
    sv_w2_parts = []
    w2_sqnr_num = 0.0
    w2_sqnr_den = 0.0
    e2e_sig = 0.0
    e2e_err = 0.0
    e2e_dot = 0.0
    e2e_qn = 0.0

    B2 = args.batch_w2
    batches = [(e0, min(e0 + B2, E)) for e0 in range(0, E, B2)]

    for e0, e1 in batches:
        U_b = compute_w2_U_batch_gpu(e0, e1) if use_ldlq else None

        w2_nat = read_expert_mxfp4_batch(reader, prefix, e0, e1, "w2", dev, lut)  # [B, 768, 4096]
        sign_v = torch.stack([hq.rademacher_signs(K_lat, f"{bp}experts.w2.e{e}.sv", dev) for e in range(e0, e1)], dim=0)
        rms = w2_nat.pow(2).mean(dim=-1).sqrt().clamp(min=1e-12)
        sv_b = sign_v * rms

        q_b, w2_q = hq.quant_ht3_batched(w2_nat, U_b, su_w2_all[e0:e1], sv_b,
                                         h128_f32, ht_lib, cb_np, cb_dev, beam=args.beam)
        q_w2_parts.append(q_b)
        sv_w2_parts.append(sv_b.cpu().numpy())

        w2_sqnr_num += float(w2_nat.pow(2).sum().item())
        w2_sqnr_den += float((w2_nat - w2_q).pow(2).sum().item())

        # End-to-end MoE output error on first 16 experts (up to 4096 routed tokens each)
        if use_ldlq:
            for j in range(e1 - e0):
                ei = e0 + j
                if ei in w1_q_for_eval:
                    a, b = int(offsets[ei]), int(offsets[ei + 1])
                    idx_eval = tok_indices_dev[a:min(b, a + 4096)]
                    if int(idx_eval.numel()) > 0:
                        x = lat_dev_bf16.index_select(0, idx_eval).to(torch.float32)
                        h_ref = clamped_relu2(x @ w1_nat_for_eval[ei].to(dev).T, clamp_scale)
                        y_ref = h_ref @ w2_nat[j].T
                        h_q = clamped_relu2(x @ w1_q_for_eval[ei].to(dev).T, clamp_scale)
                        y_q = h_q @ w2_q[j].T
                        e2e_sig += float(y_ref.pow(2).sum().item())
                        e2e_err += float((y_ref - y_q).pow(2).sum().item())
                        e2e_dot += float((y_ref * y_q).sum().item())
                        e2e_qn += float(y_q.pow(2).sum().item())

        del w2_nat, w2_q, U_b

    del lat_dev_bf16, tok_indices_dev, H_w2_mean_dev
    torch.cuda.empty_cache()

    q_w2 = np.concatenate(q_w2_parts, axis=0).reshape(E * (K_lat // 16), I // 16, 96)
    sv_w2 = np.concatenate(sv_w2_parts, axis=0).reshape(E * K_lat).astype(np.float32)
    su_w2_out = su_w2_all.cpu().numpy().astype(np.float32)
    w2_sqnr = 10.0 * math.log10(w2_sqnr_num / max(w2_sqnr_den, 1e-12))

    e2e_msg = ""
    if e2e_sig > 0.0:
        e2e_cos = e2e_dot / (math.sqrt(e2e_sig * max(e2e_qn, 1e-12)))
        e2e_rel = math.sqrt(e2e_err / e2e_sig) * 100.0
        e2e_sqnr = 10.0 * math.log10(e2e_sig / max(e2e_err, 1e-12))
        e2e_msg = f" | E2E(e0..15) cos={e2e_cos:.6f} RelRMSE={e2e_rel:.2f}% SQNR={e2e_sqnr:.3f} dB"

    print(f"[blk.{bi:02d}] W2 done in {time.time()-t_w2:.1f}s | weight SQNR={w2_sqnr:.3f} dB "
          f"(RelRMSE={math.sqrt(w2_sqnr_den/max(w2_sqnr_num,1e-12))*100:.2f}%){e2e_msg}", flush=True)

    tensors = {
        f"{bp}experts.w1.q": q_w1,
        f"{bp}experts.w1.su": su_w1_out,
        f"{bp}experts.w1.sv": sv_w1,
        f"{bp}experts.w2.q": q_w2,
        f"{bp}experts.w2.su": su_w2_out,
        f"{bp}experts.w2.sv": sv_w2,
    }
    shard_path = os.path.join(args.out, f"block_{bi:02d}.safetensors")
    nbytes = write_safetensors_atomic(shard_path, tensors)
    if not args.no_index:
        build_index(args.out)
    print(f"[blk.{bi:02d}] SAVED {shard_path} ({nbytes / (1024**3):.3f} GiB) in {time.time()-t_blk:.1f}s total",
          flush=True)


def main():
    ap = argparse.ArgumentParser(description="Mistral 5 HT3 (3.00 bpw) Block-16 LDLQ MoE expert quantizer")
    ap.add_argument("--src", required=True, help="Mistral 5 checkpoint directory (params.json + consolidated-*.safetensors)")
    ap.add_argument("--lat-dir", default="", help="Directory with blk_XX_lat*.bf16 + blk_XX_ids*.i16 from dump_mistral5_moe_lat")
    ap.add_argument("--out", required=True, help="Output directory for block_XX.safetensors + model.safetensors.index.json")
    ap.add_argument("--so", default=os.path.join(REPO, "build", "prod", "libht_trellis_hip.so"),
                    help="Path to libht_trellis_hip.so (or compatible ht_encode_bits_hip shared library)")
    ap.add_argument("--blocks", default="all", help="Comma-separated block indices (e.g. '3' or '3,5,7') or 'all'")
    ap.add_argument("--beam", type=int, default=128, help="Trellis Viterbi beam width (default: 128)")
    ap.add_argument("--damp", type=float, default=0.01, help="LDLQ Cholesky damping fraction (default: 0.01)")
    ap.add_argument("--tau-w1", type=float, default=512.0, help="Empirical Bayes shrinkage tau for W1 Hessians")
    ap.add_argument("--tau-w2", type=float, default=4096.0, help="Empirical Bayes shrinkage tau for W2 Hessians")
    ap.add_argument("--w2-source", choices=["w1q", "native"], default="w1q",
                    help="Compute W2 Hessian from quantized W1_q outputs (default) or native MXFP4 W1 outputs")
    ap.add_argument("--w2-prior-sample", type=int, default=1024,
                    help="Max routed tokens per expert for estimating global W2 H_mean prior (0 = all)")
    ap.add_argument("--per-expert-w1-su", action="store_true",
                    help="Use per-expert W1 su [E, 768] instead of shared W1 su [768] (shared is faster at runtime)")
    ap.add_argument("--no-ldlq", action="store_true", help="Ablation/smoke mode: RTN without Hessians")
    ap.add_argument("--max-tokens", type=int, default=0, help="Optional cap on calibration tokens (0 = all)")
    ap.add_argument("--batch-w1", type=int, default=16, help="Experts per GPU batch for W1 (default: 16)")
    ap.add_argument("--batch-w2", type=int, default=64, help="Experts per GPU batch for W2 (default: 64)")
    ap.add_argument("--sub-chunk-w1", type=int, default=8192, help="Token sub-chunk size for W1 Gram")
    ap.add_argument("--sub-chunk-w2", type=int, default=4096, help="Token sub-chunk size for W2 Gram")
    ap.add_argument("--chol-threads", type=int, default=4, help="Parallel CPU Cholesky workers")
    ap.add_argument("--overwrite", action="store_true", help="Re-quantize blocks even if shard already exists")
    ap.add_argument("--no-index", action="store_true", help="Skip rewriting model.safetensors.index.json (for parallel workers)")
    args = ap.parse_args()

    if not args.no_ldlq and not args.lat_dir:
        ap.error("--lat-dir is required unless --no-ldlq is set")

    # Enforce strict IEEE FP32 matmul (no TF32 truncation) during Hessian Gram accumulation
    torch.backends.cuda.matmul.allow_tf32 = False
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda:0")
    _ = torch.zeros(1, device=dev)
    torch.cuda.synchronize()

    with open(os.path.join(args.src, "params.json"), "r", encoding="utf-8") as f:
        params = json.load(f)
    all_moe = parse_moe_blocks(params["hybrid_layer_pattern"])
    if args.blocks == "all":
        sel = all_moe
    else:
        want = {int(x.strip()) for x in args.blocks.split(",") if x.strip()}
        sel = [b for b in all_moe if b["block_idx"] in want]
        missing = want - {b["block_idx"] for b in sel}
        assert not missing, f"Requested blocks are not MoE blocks: {sorted(missing)}"

    print(f"HT3 MoE quantizer: {len(sel)} blocks selected | beam={args.beam} damp={args.damp} "
          f"tau=({args.tau_w1},{args.tau_w2}) w2_source={args.w2_source} shared_w1_su={not args.per_expert_w1_su} "
          f"so={args.so}", flush=True)

    ht_lib, cb_np, cb_dev = hq.load_ht4_hip(dev, args.so)
    h128_f32 = hq.build_hadamard_128(dev, dtype=torch.float32)
    h128_f64 = hq.build_hadamard_128(dev, dtype=torch.float64)
    lut = torch.tensor(E2M1_LUT, device=dev, dtype=torch.float32)
    reader = SafetensorsIndex(args.src)

    t0 = time.time()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.chol_threads) as chol_pool:
            for blk in sel:
                bi = blk["block_idx"]
                shard_path = os.path.join(args.out, f"block_{bi:02d}.safetensors")
                if not args.overwrite and os.path.exists(shard_path):
                    print(f"[blk.{bi:02d}] resumed {shard_path}", flush=True)
                    continue
                quantize_block(bi, blk["prefix"], params, reader, args, dev,
                               h128_f32, h128_f64, ht_lib, cb_np, cb_dev, lut, chol_pool)
        if not args.no_index:
            build_index(args.out)
    finally:
        reader.close()

    print(f"ALL DONE: {len(sel)} blocks in {(time.time()-t0)/60.0:.2f} min -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
