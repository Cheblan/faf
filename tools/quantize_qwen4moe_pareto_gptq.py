#!/usr/bin/env python3
"""
Single-pass 258k FP64 ActOrder GPTQ calibrator for Qwen4-35B-A3B Pareto search.

Calibrates and packs exact .faf bytes (Q4/Q5/Q6) into modular per-format, per-class
safetensors shards under --out:
  Dense formats: gptq_q4g32, gptq_q4g64, gptq_q5g64, gptq_q6g64
    x 6 classes: gdn_in, gdn_out, attn_qkv, attn_o, sh_gu, sh_down
  Expert formats: gptq_q4g32, gptq_q4g64
    x 2 classes: exp_gu, exp_down (with Empirical Bayes shrinkage on exp_down)

Usage:
  LD_PRELOAD=/usr/lib/libjemalloc.so ROCP_HSA_INTERCEPT=0 ROCP_TOOLS_LIB="" HSA_TOOLS_LIB="" \
    python3 -u tools/quantize_qwen4moe_pareto_gptq.py \
      --src /mnt/nvme2/Qwen4-35B-A3B \
      --out /mnt/nvme2/tmp-qwen4-35b-pareto
"""
import os
os.environ.setdefault("ROCP_HSA_INTERCEPT", "0")
os.environ.setdefault("ROCP_TOOLS_LIB", "")
os.environ.setdefault("HSA_TOOLS_LIB", "")

import argparse
import concurrent.futures
import json
import struct
import sys
import time

import torch
import torch.nn.functional as F

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS)
import sim_qwen4moe_quant as sq
import sim_qwen4moe_gptq as sg
import sim_qwen_awq_gptq as sag
from quantize_qwen4moe_gptq import (
    pack_q5_components,
    dequant_packed_q5_torch,
    write_safetensors,
)

CALIB_PT = "/mnt/nvme2/strixite-playground/bf16_eval/calib_256k.pt"

NUM_LAYERS = 40
D_MODEL = 2048
HC_STREAMS = 4
NUM_EXPERTS = 256
TOP_K = 8
MOE_INTER = 512
EOS_ID = 248044

DENSE_FMTS = (
    ("gptq_q4g32", 4, 32),
    ("gptq_q4g64", 4, 64),
    ("gptq_q5g64", 5, 64),
    ("gptq_q6g64", 6, 64),
)
EXP_FMTS = (
    ("gptq_q4g32", 4, 32),
    ("gptq_q4g64", 4, 64),
)
DENSE_CLASSES = ("gdn_in", "gdn_out", "attn_qkv", "attn_o", "sh_gu", "sh_down")
EXP_CLASSES = ("exp_gu", "exp_down")


# ---------------------------------------------------------------------------
# Exact Q4 / Q5 / Q6 Packers & Dequantizers
# ---------------------------------------------------------------------------

def pack_q4_components(codes_u8: torch.Tensor, s_bf16: torch.Tensor, m_bf16: torch.Tensor):
    R, K = codes_u8.shape
    assert K % 64 == 0
    lo = codes_u8.to(torch.uint8) & 0x0F
    q_u8 = (lo[:, 0::2] | (lo[:, 1::2] << 4)).contiguous()
    return q_u8, s_bf16.to(torch.bfloat16).contiguous(), m_bf16.to(torch.bfloat16).contiguous()


def dequant_packed_q4_torch(q_u8: torch.Tensor, s_bf16: torch.Tensor, m_bf16: torch.Tensor, G: int) -> torch.Tensor:
    R, rb = q_u8.shape
    K = rb * 2
    lo_even = q_u8 & 0x0F
    lo_odd = (q_u8 >> 4) & 0x0F
    codes = torch.stack([lo_even, lo_odd], dim=-1).reshape(R, K).to(torch.float32)
    sf = s_bf16.float().repeat_interleave(G, dim=1)
    mf = m_bf16.float().repeat_interleave(G, dim=1)
    return codes * sf + mf


def pack_q6_components(codes_u8: torch.Tensor, s_bf16: torch.Tensor, m_bf16: torch.Tensor):
    R, K = codes_u8.shape
    assert K % 64 == 0
    c = codes_u8.to(torch.uint8)
    lo = c & 0x0F
    low_plane = lo[:, 0::2] | (lo[:, 1::2] << 4)
    hi = (c >> 4) & 0x03
    shifts = torch.tensor([0, 2, 4, 6], device=c.device, dtype=torch.uint8).view(1, 1, 4)
    high_plane = (hi.view(R, K // 4, 4) << shifts).sum(dim=2).to(torch.uint8)
    q_u8 = torch.cat([low_plane, high_plane], dim=1).contiguous()
    return q_u8, s_bf16.to(torch.bfloat16).contiguous(), m_bf16.to(torch.bfloat16).contiguous()


def dequant_packed_q6_torch(q_u8: torch.Tensor, s_bf16: torch.Tensor, m_bf16: torch.Tensor, G: int) -> torch.Tensor:
    R, rb = q_u8.shape
    K = (rb * 4) // 3
    low_plane = q_u8[:, : K // 2]
    high_plane = q_u8[:, K // 2 :]
    lo_even = low_plane & 0x0F
    lo_odd = (low_plane >> 4) & 0x0F
    lo_codes = torch.stack([lo_even, lo_odd], dim=-1).reshape(R, K)
    shifts = torch.tensor([0, 2, 4, 6], device=q_u8.device, dtype=torch.uint8).view(1, 1, 4)
    hi_codes = ((high_plane.unsqueeze(-1) >> shifts) & 0x03).reshape(R, K)
    codes = (lo_codes | (hi_codes << 4)).to(torch.float32)
    sf = s_bf16.float().repeat_interleave(G, dim=1)
    mf = m_bf16.float().repeat_interleave(G, dim=1)
    return codes * sf + mf


def pack_by_bits(codes_u8: torch.Tensor, s_bf16: torch.Tensor, m_bf16: torch.Tensor, bits: int):
    if bits == 4:
        return pack_q4_components(codes_u8, s_bf16, m_bf16)
    if bits == 5:
        return pack_q5_components(codes_u8, s_bf16, m_bf16)
    if bits == 6:
        return pack_q6_components(codes_u8, s_bf16, m_bf16)
    raise ValueError(f"Unsupported bits={bits}")


def dequant_by_bits(q_u8: torch.Tensor, s_bf16: torch.Tensor, m_bf16: torch.Tensor, bits: int, G: int) -> torch.Tensor:
    if bits == 4:
        return dequant_packed_q4_torch(q_u8, s_bf16, m_bf16, G=G)
    if bits == 5:
        return dequant_packed_q5_torch(q_u8, s_bf16, m_bf16, G=G)
    if bits == 6:
        return dequant_packed_q6_torch(q_u8, s_bf16, m_bf16, G=G)
    raise ValueError(f"Unsupported bits={bits}")


def run_packer_selftest(dev: torch.device):
    with torch.no_grad():
        R, K = 64, 512
        for bits, G in ((4, 32), (4, 64), (5, 64), (6, 64)):
            levels = 1 << bits
            codes = torch.randint(0, levels, (R, K), device=dev, dtype=torch.uint8)
            s = (torch.rand(R, K // G, device=dev) * 0.01 + 1e-4).to(torch.bfloat16)
            m = (torch.rand(R, K // G, device=dev) * 0.2 - 0.1).to(torch.bfloat16)
            q_u8, sb, mb = pack_by_bits(codes, s, m, bits)
            ref = codes.float() * s.float().repeat_interleave(G, dim=1) + m.float().repeat_interleave(G, dim=1)
            got = dequant_by_bits(q_u8, sb, mb, bits, G)
            max_err = float((ref - got).abs().max().item())
            assert max_err == 0.0, f"Packer selftest failed for q{bits}g{G}: max_err={max_err}"
    print("[SELFTEST] Q4g32/Q4g64/Q5g64/Q6g64 exact bit-pack roundtrip PASS", flush=True)


# ---------------------------------------------------------------------------
# Generic ActOrder Static-Group GPTQ Packers
# ---------------------------------------------------------------------------

def quant_gptq_dense_pack(w_2d: torch.Tensor, precomp, bits: int, G: int, row_subbatch: int = 4096):
    dev = w_2d.device
    R, K = w_2d.shape
    assert K % G == 0
    levels = float((1 << bits) - 1)
    n_g = K // G

    U_p, perm, invperm = precomp
    U_p = U_p.to(dev)
    perm = perm.to(dev)
    invperm = invperm.to(dev)

    q_parts, s_parts, m_parts = [], [], []
    for r0 in range(0, R, row_subbatch):
        r1 = min(r0 + row_subbatch, R)
        W_sub = w_2d[r0:r1].float()
        s_grp, m_grp, safe_s_grp = sag._rtn_minmax_params(W_sub.view(r1 - r0, n_g, G), levels)
        s_p = s_grp.repeat_interleave(G, dim=1)[:, perm]
        m_p = m_grp.repeat_interleave(G, dim=1)[:, perm]
        safe_sp = safe_s_grp.repeat_interleave(G, dim=1)[:, perm]

        W_p = W_sub[:, perm].clone()
        C_p = torch.empty((r1 - r0, K), device=dev, dtype=torch.uint8)

        for b0 in range(0, K, G):
            b1 = b0 + G
            W_blk = W_p[:, b0:b1].clone()
            s_blk = s_p[:, b0:b1]
            m_blk = m_p[:, b0:b1]
            safe_s_blk = safe_sp[:, b0:b1]
            Err_blk = torch.zeros_like(W_blk)
            U_blk = U_p[b0:b1, b0:b1]

            for j in range(G):
                wj = W_blk[:, j]
                sj = s_blk[:, j]
                mj = m_blk[:, j]
                code = ((wj - mj) / safe_s_blk[:, j]).round().clamp(0.0, levels)
                code = torch.where(sj > 0.0, code, torch.zeros_like(code))
                C_p[:, b0 + j] = code.to(torch.uint8)
                qj = code * sj + mj
                err = (wj - qj) / U_blk[j, j]
                Err_blk[:, j] = err
                if j + 1 < G:
                    W_blk[:, j + 1 :] -= err.unsqueeze(1) * U_blk[j, j + 1 :].unsqueeze(0)

            if b1 < K:
                W_p[:, b1:] -= Err_blk @ U_p[b0:b1, b1:]

        C_orig = C_p[:, invperm]
        q_sub, s_sub, m_sub = pack_by_bits(C_orig, s_grp, m_grp, bits)
        q_parts.append(q_sub.cpu())
        s_parts.append(s_sub.cpu())
        m_parts.append(m_sub.cpu())
        del W_sub, s_grp, m_grp, safe_s_grp, s_p, m_p, safe_sp, W_p, C_p, C_orig, q_sub, s_sub, m_sub

    return torch.cat(q_parts, dim=0), torch.cat(s_parts, dim=0), torch.cat(m_parts, dim=0)


def quant_gptq_exp_gu_pack(W_gu: torch.Tensor, precomp, bits: int, G: int):
    cnt, N, K = W_gu.shape
    q_u8, s_bf16, m_bf16 = quant_gptq_dense_pack(W_gu.reshape(cnt * N, K), precomp, bits=bits, G=G, row_subbatch=16384)
    return q_u8, s_bf16, m_bf16


def quant_gptq_exp_down_pack(W_dn: torch.Tensor, precomp_b, bits: int, G: int):
    cnt, N, K = W_dn.shape
    assert K % G == 0
    levels = float((1 << bits) - 1)
    n_g = K // G

    U_b, perm_raw, invperm_raw = precomp_b
    perm_b = perm_raw.unsqueeze(1).expand(cnt, N, K)
    invperm_b = invperm_raw.unsqueeze(1).expand(cnt, N, K)

    W_orig = W_dn.float()
    s_grp, m_grp, safe_s_grp = sag._rtn_minmax_params(W_orig.view(cnt, N, n_g, G), levels)
    s_p = torch.gather(s_grp.repeat_interleave(G, dim=2), 2, perm_b)
    m_p = torch.gather(m_grp.repeat_interleave(G, dim=2), 2, perm_b)
    safe_sp = torch.gather(safe_s_grp.repeat_interleave(G, dim=2), 2, perm_b)

    W_p = torch.gather(W_orig, 2, perm_b).clone()
    C_p = torch.empty((cnt, N, K), device=W_dn.device, dtype=torch.uint8)

    for b0 in range(0, K, G):
        b1 = b0 + G
        W_blk = W_p[:, :, b0:b1].clone()
        s_blk = s_p[:, :, b0:b1]
        m_blk = m_p[:, :, b0:b1]
        safe_s_blk = safe_sp[:, :, b0:b1]
        Err_blk = torch.zeros_like(W_blk)
        U_blk = U_b[:, b0:b1, b0:b1]

        for j in range(G):
            wj = W_blk[:, :, j]
            sj = s_blk[:, :, j]
            mj = m_blk[:, :, j]
            code = ((wj - mj) / safe_s_blk[:, :, j]).round().clamp(0.0, levels)
            code = torch.where(sj > 0.0, code, torch.zeros_like(code))
            C_p[:, :, b0 + j] = code.to(torch.uint8)
            qj = code * sj + mj
            err = (wj - qj) / U_blk[:, j, j].unsqueeze(1)
            Err_blk[:, :, j] = err
            if j + 1 < G:
                W_blk[:, :, j + 1 :] -= err.unsqueeze(2) * U_blk[:, j, j + 1 :].unsqueeze(1)

        if b1 < K:
            W_p[:, :, b1:] -= torch.bmm(Err_blk, U_b[:, b0:b1, b1:])

    C_orig = torch.gather(C_p, 2, invperm_b).reshape(cnt * N, K)
    s_flat = s_grp.reshape(cnt * N, n_g)
    m_flat = m_grp.reshape(cnt * N, n_g)
    q_u8, s_bf16, m_bf16 = pack_by_bits(C_orig, s_flat, m_flat, bits)
    return q_u8.cpu(), s_bf16.cpu(), m_bf16.cpu()


def build_subdir_index(sub_dir: str):
    wm, total = {}, 0
    for shard in sorted(os.listdir(sub_dir)):
        if not shard.endswith(".safetensors"):
            continue
        with open(os.path.join(sub_dir, shard), "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            wm[k] = shard
            total += v["data_offsets"][1] - v["data_offsets"][0]
    with open(os.path.join(sub_dir, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": wm}, f)


def qsa_attn_forward_exact_1seq(
    x_u: torch.Tensor,
    w_qkv: torch.Tensor,
    w_o: torch.Tensor,
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    w_idx_qk: torch.Tensor,
    idx_qn: torch.Tensor,
    idx_kn: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    budget: int = 2048,
    compress: int = 4,
    q_chunk: int = 64,
):
    """Exact Qwen4-35B-A3B QSA attention for 1 sequence [T, D] (matches kernels/qsa_indexer.hip)."""
    T = x_u.shape[0]
    dev = x_u.device
    dt = x_u.dtype
    top_blocks = budget // compress
    dense_limit = budget + (compress - 1)

    qkv = F.linear(x_u, w_qkv)
    qg = qkv[:, :8192].view(T, 16, 512)
    q, gate = qg[:, :, :256], qg[:, :, 256:]
    k = qkv[:, 8192:8704].view(T, 2, 256)
    v = qkv[:, 8704:9216].view(T, 2, 256)

    q = sq.rmsnorm_zc(q, q_norm, 1e-6).transpose(0, 1).unsqueeze(0)
    k = sq.rmsnorm_zc(k, k_norm, 1e-6).transpose(0, 1).unsqueeze(0)
    v = v.transpose(0, 1).unsqueeze(0)
    q = sq.rope_rotate_half(q, cos, sin)
    k = sq.rope_rotate_half(k, cos, sin)

    scale = 256.0 ** -0.5
    if T <= dense_limit:
        ke = k.repeat_interleave(8, dim=1)
        ve = v.repeat_interleave(8, dim=1)
        attn = F.scaled_dot_product_attention(q, ke, ve, is_causal=True, scale=scale)
        out = (attn.squeeze(0).transpose(0, 1).float() * torch.sigmoid(gate.float())).to(dt).reshape(T, 4096)
        return F.linear(out, w_o), out

    idx_qk = F.linear(x_u, w_idx_qk)
    idx_q = idx_qk[:, :512].view(T, 4, 128)
    idx_k = idx_qk[:, 512:640].view(T, 128)
    idx_q = sq.rmsnorm_zc(idx_q, idx_qn, 1e-6).transpose(0, 1).unsqueeze(0)
    idx_q = sq.rope_rotate_half(idx_q, cos, sin).squeeze(0).transpose(0, 1)

    nblocks = T // compress
    bk = idx_k[: nblocks * compress].view(nblocks, compress, 128).float().mean(dim=1).to(dt)
    bk = sq.rmsnorm_zc(bk, idx_kn, 1e-6)
    cos_b = cos[:, :, ::compress, :][:, :, :nblocks, :]
    sin_b = sin[:, :, ::compress, :][:, :, :nblocks, :]
    bk = sq.rope_rotate_half(bk.unsqueeze(0).unsqueeze(0), cos_b, sin_b).squeeze(0).squeeze(0)
    bk_f = bk.float()
    idx_sqrt = 128.0 ** -0.5

    k_t = k.squeeze(0).transpose(0, 1).contiguous()
    v_t = v.squeeze(0).transpose(0, 1).contiguous()
    q_t = q.squeeze(0).transpose(0, 1).contiguous()
    attn_out = torch.empty((T, 16, 256), device=dev, dtype=dt)

    ke_d = k[:, :, :dense_limit, :].repeat_interleave(8, dim=1)
    ve_d = v[:, :, :dense_limit, :].repeat_interleave(8, dim=1)
    ad = F.scaled_dot_product_attention(q[:, :, :dense_limit, :], ke_d, ve_d, is_causal=True, scale=scale)
    attn_out[:dense_limit] = ad.squeeze(0).transpose(0, 1)
    del ke_d, ve_d, ad

    b_arange = torch.arange(nblocks, device=dev)
    offs = torch.arange(compress - 1, device=dev).unsqueeze(0)
    for t0 in range(dense_limit, T, q_chunk):
        t1 = min(T, t0 + q_chunk)
        B = t1 - t0
        qf_i = idx_q[t0:t1].float()
        sc = torch.einsum("bhd,nd->bhn", qf_i, bk_f).clamp_min_(0.0).sum(dim=1) * idx_sqrt
        comp = (torch.arange(t0, t1, device=dev) + 1) // compress
        vis = b_arange.unsqueeze(0) < comp.unsqueeze(1)
        sc = sc.masked_fill(~vis, -float("inf"))
        _, top_b = torch.topk(sc, k=top_blocks, dim=-1, largest=True, sorted=False)
        tok_idx = (top_b.unsqueeze(-1) * compress + torch.arange(compress, device=dev)).reshape(B, budget)
        tail_pos = comp.unsqueeze(1) * compress + offs
        tail_valid = tail_pos <= torch.arange(t0, t1, device=dev).unsqueeze(1)
        all_idx = torch.cat([tok_idx, tail_pos.clamp_max(T - 1)], dim=1)
        kb_all = k_t[all_idx]
        vb_all = v_t[all_idx]
        mask_tail = torch.cat([torch.ones((B, budget), device=dev, dtype=torch.bool), tail_valid], dim=1)
        for kh in range(2):
            qh = q_t[t0:t1, kh * 8:(kh + 1) * 8, :].float()
            khh = kb_all[:, :, kh, :].float()
            vhh = vb_all[:, :, kh, :].float()
            logits = torch.bmm(qh, khh.transpose(1, 2)) * scale
            logits = logits.masked_fill(~mask_tail.unsqueeze(1), -float("inf"))
            oh = torch.bmm(torch.softmax(logits, dim=-1), vhh)
            attn_out[t0:t1, kh * 8:(kh + 1) * 8, :] = oh.to(dt)

    out = (attn_out.float() * torch.sigmoid(gate.float())).to(dt).reshape(T, 4096)
    return F.linear(out, w_o), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/mnt/nvme2/Qwen4-35B-A3B")
    ap.add_argument("--out", default="/mnt/nvme2/tmp-qwen4-35b-pareto")
    ap.add_argument("--n-seqs", type=int, default=168)
    ap.add_argument("--seq-len", type=int, default=1536)
    ap.add_argument("--cal-mb", type=int, default=4)
    ap.add_argument("--expert-chunk", type=int, default=64)
    ap.add_argument("--damp", type=float, default=0.05)
    ap.add_argument("--tau", type=float, default=384.0)
    ap.add_argument("--calib", default=CALIB_PT)
    ap.add_argument("--dense-fmts", default=",".join(fn for fn, _, _ in DENSE_FMTS))
    ap.add_argument("--exp-fmts", default=",".join(fn for fn, _, _ in EXP_FMTS))
    ap.add_argument("--dense-classes", default=",".join(DENSE_CLASSES))
    ap.add_argument("--exp-classes", default=",".join(EXP_CLASSES))
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--skip-layers", default="", help="Comma-separated layer indices to skip writing (still forwarded)")
    ap.add_argument("--qsa", action="store_true", help="Use exact sparse QSA attention when seq_len > 2051")
    ap.add_argument("--stream-dir", default="", help="NVMe dir for 2x128 streaming buffers when n_seqs > 128")
    ap.add_argument("--mtp", action="store_true", help="Also calibrate mtp.layers.0 experts (exp_gu, exp_down) after trunk")
    ap.add_argument("--mtp-fmt", default="gptq_q5g64", help="Format for MTP experts (default: gptq_q5g64)")
    args = ap.parse_args()

    def _parse_fmts(spec: str, allow_all: bool = True):
        out = []
        for tok in [s.strip() for s in spec.split(",") if s.strip()]:
            if tok == "none":
                continue
            assert tok.startswith("gptq_q") and "g" in tok, f"bad format '{tok}'"
            b = int(tok[6])
            g = int(tok.rsplit("g", 1)[1])
            assert b in (4, 5, 6) and g in (32, 64, 128), f"unsupported format '{tok}'"
            out.append((tok, b, g))
        return tuple(out)

    dense_fmts = _parse_fmts(args.dense_fmts)
    exp_fmts = _parse_fmts(args.exp_fmts)
    dense_classes = tuple(s.strip() for s in args.dense_classes.split(",") if s.strip() and s.strip() != "none")
    exp_classes = tuple(s.strip() for s in args.exp_classes.split(",") if s.strip() and s.strip() != "none")
    skip_layers = {int(s.strip()) for s in args.skip_layers.split(",") if s.strip()}

    os.makedirs(args.out, exist_ok=True)
    for fmt_name, _, _ in dense_fmts:
        for cls in dense_classes:
            os.makedirs(os.path.join(args.out, fmt_name, cls), exist_ok=True)
    for fmt_name, _, _ in exp_fmts:
        for cls in exp_classes:
            os.makedirs(os.path.join(args.out, fmt_name, cls), exist_ok=True)

    dev = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.88, dev)
    _ = torch.zeros(1, device=dev)
    torch.cuda.synchronize()
    cpu = torch.device("cpu")
    torch.cuda.reset_peak_memory_stats(dev)

    run_packer_selftest(dev)

    data = torch.load(args.calib, map_location="cpu", weights_only=True)
    ids_cal_2d = data["ids"][: args.n_seqs]
    assert ids_cal_2d.shape == (args.n_seqs, args.seq_len)
    T_cal = args.n_seqs * args.seq_len
    cal_sha = data["sha"]
    print(f"Corpus {args.n_seqs}x{args.seq_len}={T_cal} tokens sha={cal_sha}", flush=True)

    reader = sq.SafetensorsReader(args.src)
    lm = "model.language_model."
    with open(os.path.join(args.src, "config.json")) as f:
        cfg = json.load(f)
    tc = cfg.get("text_config", cfg)
    n_layers = min(tc["num_hidden_layers"], args.layers) if args.layers else tc["num_hidden_layers"]
    layer_types = tc.get("layer_types")
    cos_c, sin_c = sq.build_qwen_rope(args.seq_len, dev, torch.bfloat16)

    t0 = time.time()
    prefetch_pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)

    use_streaming = args.n_seqs > 128
    if use_streaming:
        assert args.n_seqs % 2 == 0, f"Streaming 2-half mode requires even n_seqs, got {args.n_seqs}"
        half_n = args.n_seqs // 2
        half_specs = [(0, half_n), (half_n, args.n_seqs)]
        stream_dir = args.stream_dir or os.path.join(args.out, "_stream_buf")
        os.makedirs(stream_dir, exist_ok=True)
        half_paths = [os.path.join(stream_dir, "half_0.bin"), os.path.join(stream_dir, "half_1.bin")]
        print(f"[stream] 2x{half_n} NVMe streaming enabled -> {stream_dir}", flush=True)
    else:
        half_specs = [(0, args.n_seqs)]
        half_paths = None

    import numpy as _np

    class _StreamHalfFile:
        def __init__(self, path: str, n_seqs: int, seq_len: int, streams: int, d_model: int):
            self.path = path
            self.n_seqs = n_seqs
            self.shape_tail = (seq_len, streams, d_model)
            self.seq_bytes = seq_len * streams * d_model * 2
            self.fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
            os.ftruncate(self.fd, n_seqs * self.seq_bytes)
            self._bufs = {}

        def _scratch(self, cnt: int) -> torch.Tensor:
            t = self._bufs.get(cnt)
            if t is None:
                t = torch.empty((cnt, *self.shape_tail), dtype=torch.bfloat16)
                self._bufs[cnt] = t
            return t

        def read(self, b0: int, b1: int) -> torch.Tensor:
            cnt = b1 - b0
            t = self._scratch(cnt)
            mv = memoryview(t.view(torch.uint8).numpy().reshape(-1))
            need = cnt * self.seq_bytes
            off = b0 * self.seq_bytes
            pos = 0
            while pos < need:
                got = os.preadv(self.fd, [mv[pos:]], off + pos)
                if got <= 0:
                    raise IOError(f"Short preadv on {self.path}: got {got} at {pos}/{need}")
                pos += got
            return t

        def write(self, b0: int, b1: int, t: torch.Tensor):
            t_c = t.contiguous()
            mv = memoryview(t_c.view(torch.uint8).numpy().reshape(-1))
            need = (b1 - b0) * self.seq_bytes
            off = b0 * self.seq_bytes
            pos = 0
            while pos < need:
                put = os.pwritev(self.fd, [mv[pos:]], off + pos)
                if put <= 0:
                    raise IOError(f"Short pwritev on {self.path}: put {put} at {pos}/{need}")
                pos += put

        def flush(self):
            pass

        def close(self):
            if self.fd >= 0:
                os.close(self.fd)
                self.fd = -1
            self._bufs.clear()

    class _RamHalfView:
        def __init__(self, tensor: torch.Tensor):
            self.t = tensor

        def read(self, b0: int, b1: int) -> torch.Tensor:
            return self.t[b0:b1]

        def write(self, b0: int, b1: int, val: torch.Tensor):
            self.t[b0:b1].copy_(val)

        def flush(self):
            pass

        def close(self):
            pass

    with torch.no_grad():
        emb_cpu = reader.read_tensor(lm + "embed_tokens.weight", cpu, torch.bfloat16)
        if use_streaming:
            half_files = []
            for hi, (h0, h1) in enumerate(half_specs):
                hf = _StreamHalfFile(half_paths[hi], h1 - h0, args.seq_len, HC_STREAMS, D_MODEL)
                for s0 in range(0, h1 - h0, 16):
                    s1 = min(s0 + 16, h1 - h0)
                    blk = F.embedding(ids_cal_2d[h0 + s0:h0 + s1], emb_cpu).unsqueeze(2).expand(
                        s1 - s0, args.seq_len, HC_STREAMS, D_MODEL).contiguous()
                    hf.write(s0, s1, blk)
                    del blk
                half_files.append(hf)
            cal_states_cpu = None
        else:
            cal_states_cpu = F.embedding(ids_cal_2d, emb_cpu).unsqueeze(2).expand(
                args.n_seqs, args.seq_len, HC_STREAMS, D_MODEL).contiguous()
            half_files = [_RamHalfView(cal_states_cpu)]
        del emb_cpu

        def _get_half(hi):
            return half_files[hi]

        for L in range(n_layers):
            tl = time.time()
            P = f"{lm}layers.{L}."
            is_attn = (layer_types[L] == "full_attention") if layer_types is not None else ((L + 1) % 4 == 0)

            # PLE (layer 1)
            if (P + "ple.key_proj.weight") in reader.wm:
                ple_p = P + "ple."
                mult = reader.read_tensor(ple_p + "ple_embedding.layer_multipliers", cpu).tolist()
                vsz = reader.read_tensor(ple_p + "ple_embedding.ngram_heads_vocab_sizes", cpu).tolist()
                offs = reader.read_tensor(ple_p + "ple_embedding.ngram_heads_offsets", cpu).tolist()
                w_ple_bf16 = torch.cat([
                    reader.read_tensor(ple_p + "key_proj.weight", dev, torch.bfloat16),
                    reader.read_tensor(ple_p + "value_proj.weight", dev, torch.bfloat16),
                ], dim=0)
                ple_cw = reader.read_tensor(ple_p + "conv1d.weight", dev, torch.float32)
                ple_nk = reader.read_tensor(ple_p + "norm_key.weight", dev, torch.float32)
                ple_nq = reader.read_tensor(ple_p + "norm_query.weight", dev, torch.float32)
                ple_nc = reader.read_tensor(ple_p + "norm_conv.weight", dev, torch.float32)
                for hi, (h0, h1) in enumerate(half_specs):
                    hs_buf = _get_half(hi)
                    for b_loc in range(h1 - h0):
                        ur_c, mi_c = sq.ple_ngram_ids_py(mult, vsz, offs, ids_cal_2d[h0 + b_loc].tolist(), eos=EOS_ID)
                        ple_c = reader.gather_ple_rows(ple_p, ur_c, dev)[torch.tensor(mi_c, device=dev, dtype=torch.long)].reshape(args.seq_len, D_MODEL)
                        xc_b = hs_buf.read(b_loc, b_loc + 1).squeeze(0).to(dev)
                        hs_buf.write(b_loc, b_loc + 1, sq.ple_forward(xc_b, ple_c, w_ple_bf16, ple_cw, ple_nk, ple_nq, ple_nc).unsqueeze(0).cpu())
                        del ple_c, xc_b
                    hs_buf.flush()
                del w_ple_bf16, ple_cw, ple_nk, ple_nq, ple_nc

            # Attn / GDN Hyper-Connection Mix
            ahc = P + "attn_hyper_connection."
            a_wd = reader.read_tensor(ahc + "input_mix_weight_down.weight", dev, torch.float32)
            a_wi = reader.read_tensor(ahc + "block_inject_weight.weight", dev, torch.float32)
            a_wu = reader.read_tensor(ahc + "input_mix_weight_up.weight", dev, torch.bfloat16)
            a_hn = reader.read_tensor(ahc + "hc_norm.weight", dev, torch.float32)
            ahcd_bf16 = (
                (a_wd * (1.0 + a_hn.unsqueeze(0))).to(torch.bfloat16),
                (a_wi * (1.0 + a_hn.unsqueeze(0))).to(torch.bfloat16),
            )
            del a_wd, a_wi

            in_cls = "attn_qkv" if is_attn else "gdn_in"
            out_cls = "attn_o" if is_attn else "gdn_out"
            write_layer = L not in skip_layers
            need_in = write_layer and (in_cls in dense_classes) and any(not os.path.exists(os.path.join(args.out, fn, in_cls, f"layer_{L:02d}.safetensors")) for fn, _, _ in dense_fmts)
            need_out = write_layer and (out_cls in dense_classes) and any(not os.path.exists(os.path.join(args.out, fn, out_cls, f"layer_{L:02d}.safetensors")) for fn, _, _ in dense_fmts)
            H_in_cpu = torch.zeros((D_MODEL, D_MODEL), dtype=torch.float64) if need_in else None
            H_out_cpu = torch.zeros((4096, 4096), dtype=torch.float64) if need_out else None

            if not is_attn:
                gp = P + "linear_attn."
                w_gdn_in = torch.cat([
                    reader.read_tensor(gp + "in_proj_qkv.weight", dev, torch.bfloat16),
                    reader.read_tensor(gp + "in_proj_z.weight", dev, torch.bfloat16),
                    reader.read_tensor(gp + "in_proj_b.weight", dev, torch.bfloat16),
                    reader.read_tensor(gp + "in_proj_a.weight", dev, torch.bfloat16),
                ], dim=0)
                gout_bf16 = reader.read_tensor(gp + "out_proj.weight", dev, torch.bfloat16)
                cw = reader.read_tensor(gp + "conv1d.weight", dev, torch.float32)
                A_log = reader.read_tensor(gp + "A_log", dev, torch.float32)
                dt_bias = reader.read_tensor(gp + "dt_bias", dev, torch.float32)
                gnorm = reader.read_tensor(gp + "norm.weight", dev, torch.float32)
                for hi, (h0, h1) in enumerate(half_specs):
                    hs_buf = _get_half(hi)
                    hn = h1 - h0
                    for b0 in range(0, hn, args.cal_mb):
                        b1 = min(b0 + args.cal_mb, hn)
                        xb = hs_buf.read(b0, b1).to(dev)
                        ub, win_b = sg.hc_mix_down_up_batched(xb, *ahcd_bf16, a_wu, a_hn, inject=True)
                        if need_in:
                            u_flat = ub.reshape(-1, D_MODEL).double()
                            H_in_cpu.add_((u_flat.T @ u_flat).cpu())
                            del u_flat
                        ym, og = sg.gdn_forward_batched(ub, w_gdn_in, gout_bf16, cw, A_log, dt_bias, gnorm, return_o_gated=True)
                        if need_out:
                            og64 = og.reshape(-1, 4096).double()
                            H_out_cpu.add_((og64.T @ og64).cpu())
                            del og64
                        hs_buf.write(b0, b1, (xb.float() + win_b.unsqueeze(-1) * ym.float().unsqueeze(2)).to(torch.bfloat16).cpu())
                        del xb, ub, win_b, ym, og
                    hs_buf.flush()
                    if L == 0:
                        print(f"    [L0 gdn half {hi}] done ({time.time()-tl:.1f}s)", flush=True)
                if need_in:
                    H_in_cpu.div_(float(T_cal))
                    pre_in = sg.prepare_actorder_chol_cpu(H_in_cpu, damp=args.damp)
                    for fn, bits, G in dense_fmts:
                        sp = os.path.join(args.out, fn, "gdn_in", f"layer_{L:02d}.safetensors")
                        if not os.path.exists(sp):
                            q, s, m = quant_gptq_dense_pack(w_gdn_in, pre_in, bits=bits, G=G)
                            key = P + "linear_attn.in_proj"
                            write_safetensors(sp, {key + ".q": q, key + ".scale": s, key + ".minv": m})
                    del pre_in
                if need_out:
                    H_out_cpu.div_(float(T_cal))
                    pre_out = sg.prepare_actorder_chol_cpu(H_out_cpu, damp=args.damp)
                    for fn, bits, G in dense_fmts:
                        sp = os.path.join(args.out, fn, "gdn_out", f"layer_{L:02d}.safetensors")
                        if not os.path.exists(sp):
                            q, s, m = quant_gptq_dense_pack(gout_bf16, pre_out, bits=bits, G=G)
                            key = P + "linear_attn.out_proj.weight"
                            write_safetensors(sp, {key + ".q": q, key + ".scale": s, key + ".minv": m})
                    del pre_out
                del w_gdn_in, gout_bf16, cw, A_log, dt_bias, gnorm
            else:
                ap = P + "self_attn."
                qkv_bf16 = torch.cat([
                    reader.read_tensor(ap + "q_proj.weight", dev, torch.bfloat16),
                    reader.read_tensor(ap + "k_proj.weight", dev, torch.bfloat16),
                    reader.read_tensor(ap + "v_proj.weight", dev, torch.bfloat16),
                ], dim=0)
                widx = reader.read_tensor(ap + "indexer.index_qk_proj.weight", dev, torch.bfloat16)
                ao_bf16 = reader.read_tensor(ap + "o_proj.weight", dev, torch.bfloat16)
                qn = reader.read_tensor(ap + "q_norm.weight", dev, torch.float32)
                kn = reader.read_tensor(ap + "k_norm.weight", dev, torch.float32)
                use_qsa = args.qsa and args.seq_len > 2051
                iqn = reader.read_tensor(ap + "indexer.q_layernorm.weight", dev, torch.float32) if use_qsa else None
                ikn = reader.read_tensor(ap + "indexer.k_layernorm.weight", dev, torch.float32) if use_qsa else None
                for hi, (h0, h1) in enumerate(half_specs):
                    hs_buf = _get_half(hi)
                    hn = h1 - h0
                    for b0 in range(0, hn, args.cal_mb):
                        b1 = min(b0 + args.cal_mb, hn)
                        xb = hs_buf.read(b0, b1).to(dev)
                        ub, win_b = sg.hc_mix_down_up_batched(xb, *ahcd_bf16, a_wu, a_hn, inject=True)
                        if need_in:
                            u_flat = ub.reshape(-1, D_MODEL).double()
                            H_in_cpu.add_((u_flat.T @ u_flat).cpu())
                            del u_flat
                        if use_qsa:
                            y_list, of_list = [], []
                            for bi in range(b1 - b0):
                                yi, ofi = qsa_attn_forward_exact_1seq(
                                    ub[bi], qkv_bf16, ao_bf16, qn, kn, widx, iqn, ikn, cos_c, sin_c
                                )
                                y_list.append(yi)
                                if need_out:
                                    of_list.append(ofi)
                            ym = torch.stack(y_list, dim=0)
                            of = torch.stack(of_list, dim=0) if need_out else None
                        else:
                            ym, of = sg.full_attn_forward_batched(ub, qkv_bf16, ao_bf16, qn, kn, cos_c, sin_c, return_out=True)
                        if need_out:
                            of64 = of.reshape(-1, 4096).double()
                            H_out_cpu.add_((of64.T @ of64).cpu())
                            del of64
                        hs_buf.write(b0, b1, (xb.float() + win_b.unsqueeze(-1) * ym.float().unsqueeze(2)).to(torch.bfloat16).cpu())
                        del xb, ub, win_b, ym, of
                    hs_buf.flush()
                if use_qsa:
                    del iqn, ikn
                if need_in:
                    H_in_cpu.div_(float(T_cal))
                    pre_in = sg.prepare_actorder_chol_cpu(H_in_cpu, damp=args.damp)
                    w_qkv_all = torch.cat([qkv_bf16, widx], dim=0)
                    for fn, bits, G in dense_fmts:
                        sp = os.path.join(args.out, fn, "attn_qkv", f"layer_{L:02d}.safetensors")
                        if not os.path.exists(sp):
                            q, s, m = quant_gptq_dense_pack(w_qkv_all, pre_in, bits=bits, G=G)
                            key = P + "self_attn.qkv"
                            write_safetensors(sp, {key + ".q": q, key + ".scale": s, key + ".minv": m})
                    del pre_in, w_qkv_all
                if need_out:
                    H_out_cpu.div_(float(T_cal))
                    pre_out = sg.prepare_actorder_chol_cpu(H_out_cpu, damp=args.damp)
                    for fn, bits, G in dense_fmts:
                        sp = os.path.join(args.out, fn, "attn_o", f"layer_{L:02d}.safetensors")
                        if not os.path.exists(sp):
                            q, s, m = quant_gptq_dense_pack(ao_bf16, pre_out, bits=bits, G=G)
                            key = P + "self_attn.o_proj.weight"
                            write_safetensors(sp, {key + ".q": q, key + ".scale": s, key + ".minv": m})
                    del pre_out
                del qkv_bf16, widx, ao_bf16, qn, kn
            del H_in_cpu, H_out_cpu, ahcd_bf16, a_wu, a_hn

            # MLP Hyper-Connection Mix -> accumulate raw sums S_e, N_e, H_mlp across BOTH halves
            mhc = P + "mlp_hyper_connection."
            m_wd = reader.read_tensor(mhc + "input_mix_weight_down.weight", dev, torch.float32)
            m_wi = reader.read_tensor(mhc + "block_inject_weight.weight", dev, torch.float32)
            m_wu = reader.read_tensor(mhc + "input_mix_weight_up.weight", dev, torch.bfloat16)
            m_hn = reader.read_tensor(mhc + "hc_norm.weight", dev, torch.float32)
            mhcd_bf16 = (
                (m_wd * (1.0 + m_hn.unsqueeze(0))).to(torch.bfloat16),
                (m_wi * (1.0 + m_hn.unsqueeze(0))).to(torch.bfloat16),
            )
            del m_wd, m_wi

            mp = P + "mlp."
            w_router_all = torch.cat([
                reader.read_tensor(mp + "gate.weight", dev, torch.bfloat16),
                reader.read_tensor(mp + "shared_expert_gate.weight", dev, torch.bfloat16),
            ], dim=0)
            w_sh_gu = torch.cat([
                reader.read_tensor(mp + "shared_expert.gate_proj.weight", dev, torch.bfloat16),
                reader.read_tensor(mp + "shared_expert.up_proj.weight", dev, torch.bfloat16),
            ], dim=0)
            w_sh_d = reader.read_tensor(mp + "shared_expert.down_proj.weight", dev, torch.bfloat16)
            gu_name = mp + "experts.gate_up_proj"
            dn_name = mp + "experts.down_proj"

            need_sh_gu = write_layer and ("sh_gu" in dense_classes) and any(not os.path.exists(os.path.join(args.out, fn, "sh_gu", f"layer_{L:02d}.safetensors")) for fn, _, _ in dense_fmts)
            need_sh_dn = write_layer and ("sh_down" in dense_classes) and any(not os.path.exists(os.path.join(args.out, fn, "sh_down", f"layer_{L:02d}.safetensors")) for fn, _, _ in dense_fmts)
            need_exp_gu = {fn: write_layer and ("exp_gu" in exp_classes) and (not os.path.exists(os.path.join(args.out, fn, "exp_gu", f"layer_{L:02d}.safetensors"))) for fn, _, _ in exp_fmts}
            need_exp_dn = {fn: write_layer and ("exp_down" in exp_classes) and (not os.path.exists(os.path.join(args.out, fn, "exp_down", f"layer_{L:02d}.safetensors"))) for fn, _, _ in exp_fmts}
            need_any_dn = any(need_exp_dn.values())
            need_any_gu = any(need_exp_gu.values())

            H_mlp_cpu = torch.zeros((D_MODEL, D_MODEL), dtype=torch.float64)
            H_sh_dn_cpu = torch.zeros((MOE_INTER, MOE_INTER), dtype=torch.float64) if need_sh_dn else None
            # Raw sums S_e [256, 512, 512] FP32 (256 MiB) + counts N_e [256] across BOTH halves!
            S_e_all = torch.zeros((NUM_EXPERTS, MOE_INTER, MOE_INTER), device=dev, dtype=torch.float32) if need_any_dn else None
            N_e_all = torch.zeros((NUM_EXPERTS,), device=dev, dtype=torch.long)

            def _load_chunk(c_start, c_cnt):
                return (
                    reader.read_slice_dim0(gu_name, c_start, c_cnt, cpu, torch.bfloat16),
                    reader.read_slice_dim0(dn_name, c_start, c_cnt, cpu, torch.bfloat16),
                )

            CHUNK = args.expert_chunk
            # Pass 1: BF16 forward over half_0 and half_1 (each <= 128 seqs -> u_mlp_h + cal_routed <= 6 GiB VRAM)
            for hi, (h0, h1) in enumerate(half_specs):
                hs_buf = _get_half(hi)
                hn = h1 - h0
                T_h = hn * args.seq_len
                u_mlp_h = torch.empty((T_h, D_MODEL), device=dev, dtype=torch.bfloat16)
                win_mlp_h = torch.empty((T_h, HC_STREAMS), device=dev, dtype=torch.float32)
                for b0 in range(0, hn, args.cal_mb):
                    b1 = min(b0 + args.cal_mb, hn)
                    xb = hs_buf.read(b0, b1).to(dev)
                    ub, win_b = sg.hc_mix_down_up_batched(xb, *mhcd_bf16, m_wu, m_hn, inject=True)
                    u_flat = ub.reshape(-1, D_MODEL)
                    s0, s1 = b0 * args.seq_len, b1 * args.seq_len
                    u_mlp_h[s0:s1] = u_flat
                    win_mlp_h[s0:s1] = win_b.reshape(-1, HC_STREAMS)
                    uf64 = u_flat.double()
                    H_mlp_cpu.add_((uf64.T @ uf64).cpu())
                    del xb, ub, win_b, u_flat, uf64

                cal_route = sq.moe_route_qwen(u_mlp_h, w_router_all)
                tidx_flat = cal_route[0].reshape(-1)
                tw_flat = cal_route[1].reshape(-1)
                ord_all = torch.argsort(tidx_flat, stable=True)
                sorted_tok_all = ord_all // TOP_K
                sorted_w_all = tw_flat[ord_all].unsqueeze(-1)
                counts_h = torch.bincount(tidx_flat, minlength=NUM_EXPERTS)
                N_e_all.add_(counts_h)
                offsets_h = torch.zeros(NUM_EXPERTS + 1, device=dev, dtype=torch.long)
                torch.cumsum(counts_h, dim=0, out=offsets_h[1:])

                sh_gu_c = F.linear(u_mlp_h, w_sh_gu)
                sh_h_c = F.silu(sh_gu_c[:, :MOE_INTER]) * sh_gu_c[:, MOE_INTER:]
                sh_out_h = F.linear(sh_h_c, w_sh_d).float() * cal_route[2].unsqueeze(-1)
                if need_sh_dn:
                    shf = sh_h_c.float()
                    H_sh_dn_cpu.add_((shf.T @ shf).cpu().double())
                    del shf
                del cal_route, sh_gu_c, sh_h_c, tidx_flat, tw_flat, ord_all

                cal_routed = torch.zeros((T_h, D_MODEL), device=dev, dtype=torch.float32)
                next_fut = prefetch_pool.submit(_load_chunk, 0, min(CHUNK, NUM_EXPERTS))
                for c0 in range(0, NUM_EXPERTS, CHUNK):
                    cnt = min(CHUNK, NUM_EXPERTS - c0)
                    c1 = c0 + cnt
                    gu_cpu, dn_cpu = next_fut.result()
                    if c1 < NUM_EXPERTS:
                        next_fut = prefetch_pool.submit(_load_chunk, c1, min(CHUNK, NUM_EXPERTS - c1))
                    gu_bf16 = gu_cpu.to(dev)
                    dn_bf16 = dn_cpu.to(dev)
                    del gu_cpu, dn_cpu
                    for le_i in range(cnt):
                        ge = c0 + le_i
                        p0, p1 = int(offsets_h[ge].item()), int(offsets_h[ge + 1].item())
                        if p1 <= p0:
                            continue
                        for q0 in range(p0, p1, 16384):
                            q1 = min(q0 + 16384, p1)
                            tok_q = sorted_tok_all[q0:q1]
                            xs = u_mlp_h[tok_q]
                            gue = F.linear(xs, gu_bf16[le_i])
                            hs = F.silu(gue[:, :MOE_INTER]) * gue[:, MOE_INTER:]
                            if need_any_dn:
                                hs_f = hs.float()
                                S_e_all[ge].add_(hs_f.T @ hs_f)
                                del hs_f
                            ye = F.linear(hs, dn_bf16[le_i]).float() * sorted_w_all[q0:q1]
                            cal_routed.index_add_(0, tok_q, ye)
                            del xs, gue, hs, ye
                    del gu_bf16, dn_bf16

                cal_moe = (cal_routed + sh_out_h).to(torch.bfloat16)
                for b0 in range(0, hn, args.cal_mb):
                    b1 = min(b0 + args.cal_mb, hn)
                    s0, s1 = b0 * args.seq_len, b1 * args.seq_len
                    xb = hs_buf.read(b0, b1).to(dev)
                    ym = cal_moe[s0:s1].view(b1 - b0, args.seq_len, 1, D_MODEL).float()
                    wb = win_mlp_h[s0:s1].view(b1 - b0, args.seq_len, HC_STREAMS, 1)
                    hs_buf.write(b0, b1, (xb.float() + wb * ym).to(torch.bfloat16).cpu())
                    del xb, ym, wb
                hs_buf.flush()
                if L == 0:
                    print(f"    [L0 mlp half {hi}] done ({time.time()-tl:.1f}s)", flush=True)
                del u_mlp_h, win_mlp_h, cal_routed, sh_out_h, cal_moe, counts_h, offsets_h, sorted_tok_all, sorted_w_all

            del mhcd_bf16, m_wu, m_hn, w_router_all

            # Pass 2: finalize H_e = S_e / max(N_e, 1) and full-corpus GPTQ pack
            H_mlp_cpu.div_(float(T_cal))
            act_precomp_mlp = sg.prepare_actorder_chol_cpu(H_mlp_cpu, damp=args.damp)
            del H_mlp_cpu

            if need_sh_gu:
                for fn, bits, G in dense_fmts:
                    sp = os.path.join(args.out, fn, "sh_gu", f"layer_{L:02d}.safetensors")
                    if not os.path.exists(sp):
                        q, s, m = quant_gptq_dense_pack(w_sh_gu, act_precomp_mlp, bits=bits, G=G)
                        key = mp + "shared_expert.gate_up"
                        write_safetensors(sp, {key + ".q": q, key + ".scale": s, key + ".minv": m})
            if need_sh_dn:
                H_sh_dn_cpu.div_(float(T_cal))
                pre_sh_dn = sg.prepare_actorder_chol_cpu(H_sh_dn_cpu, damp=args.damp)
                for fn, bits, G in dense_fmts:
                    sp = os.path.join(args.out, fn, "sh_down", f"layer_{L:02d}.safetensors")
                    if not os.path.exists(sp):
                        q, s, m = quant_gptq_dense_pack(w_sh_d, pre_sh_dn, bits=bits, G=G)
                        key = mp + "shared_expert.down_proj.weight"
                        write_safetensors(sp, {key + ".q": q, key + ".scale": s, key + ".minv": m})
                del H_sh_dn_cpu, pre_sh_dn
            del w_sh_gu, w_sh_d

            if need_any_dn or need_any_gu:
                tot_hits_all = max(int(N_e_all.sum().item()), 1)
                H_mean_all = (S_e_all.sum(dim=0) / float(tot_hits_all)) if need_any_dn else None
                gu_parts = {fn: ([], [], []) for fn, _, _ in exp_fmts}
                dn_parts = {fn: ([], [], []) for fn, _, _ in exp_fmts}
                next_fut = prefetch_pool.submit(_load_chunk, 0, min(CHUNK, NUM_EXPERTS))
                for c0 in range(0, NUM_EXPERTS, CHUNK):
                    cnt = min(CHUNK, NUM_EXPERTS - c0)
                    c1 = c0 + cnt
                    gu_cpu, dn_cpu = next_fut.result()
                    if c1 < NUM_EXPERTS:
                        next_fut = prefetch_pool.submit(_load_chunk, c1, min(CHUNK, NUM_EXPERTS - c1))
                    if need_any_dn:
                        hits_chunk = N_e_all[c0:c1]
                        H_e_chunk = S_e_all[c0:c1] / hits_chunk.clamp_min(1).float().view(cnt, 1, 1)
                        dn_bf16 = dn_cpu.to(dev)
                        dn_precomp_b = sg.prepare_exp_down_actorder_batch(
                            H_e_chunk, hits_chunk, H_mean_all, tau=args.tau, base_damp=args.damp, dev=dev
                        )
                        for fn, bits, G in exp_fmts:
                            if need_exp_dn[fn]:
                                q, s, m = quant_gptq_exp_down_pack(dn_bf16, dn_precomp_b, bits=bits, G=G)
                                dn_parts[fn][0].append(q)
                                dn_parts[fn][1].append(s)
                                dn_parts[fn][2].append(m)
                        del H_e_chunk, dn_bf16, dn_precomp_b
                    if need_any_gu:
                        gu_bf16 = gu_cpu.to(dev)
                        for fn, bits, G in exp_fmts:
                            if need_exp_gu[fn]:
                                q, s, m = quant_gptq_exp_gu_pack(gu_bf16, act_precomp_mlp, bits=bits, G=G)
                                gu_parts[fn][0].append(q)
                                gu_parts[fn][1].append(s)
                                gu_parts[fn][2].append(m)
                        del gu_bf16
                    del gu_cpu, dn_cpu

                for fn, _, _ in exp_fmts:
                    if need_exp_gu[fn]:
                        sp = os.path.join(args.out, fn, "exp_gu", f"layer_{L:02d}.safetensors")
                        key = mp + "experts_gate_up"
                        write_safetensors(sp, {
                            key + ".q": torch.cat(gu_parts[fn][0], dim=0),
                            key + ".scale": torch.cat(gu_parts[fn][1], dim=0),
                            key + ".minv": torch.cat(gu_parts[fn][2], dim=0),
                        })
                    if need_exp_dn[fn]:
                        sp = os.path.join(args.out, fn, "exp_down", f"layer_{L:02d}.safetensors")
                        key = mp + "experts_down"
                        write_safetensors(sp, {
                            key + ".q": torch.cat(dn_parts[fn][0], dim=0),
                            key + ".scale": torch.cat(dn_parts[fn][1], dim=0),
                            key + ".minv": torch.cat(dn_parts[fn][2], dim=0),
                        })
                del gu_parts, dn_parts, H_mean_all

            del act_precomp_mlp, S_e_all, N_e_all
            torch.cuda.empty_cache()

            peak_gb = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
            print(f"  [Layer {L:2d}/{n_layers-1}] {'Attn' if is_attn else 'GDN '} t={time.time()-tl:4.1f}s ({time.time()-t0:6.1f}s) VRAM={peak_gb:.2f}G", flush=True)

        # Optional MTP head expert calibration (q5g64 so 0 <q8 tensors fall back to Static RTN)
        if args.mtp and ("mtp.fc_embedding.weight" in reader.wm):
            tm = time.time()
            mf_tok = args.mtp_fmt.strip()
            assert mf_tok.startswith("gptq_q") and "g" in mf_tok
            mtp_bits = int(mf_tok[6])
            mtp_G = int(mf_tok.rsplit("g", 1)[1])
            mtp_dir = os.path.join(args.out, mf_tok, "mtp")
            os.makedirs(mtp_dir, exist_ok=True)
            mtp_shard = os.path.join(mtp_dir, "mtp.safetensors")
            if not os.path.exists(mtp_shard):
                emb_cpu = reader.read_tensor(lm + "embed_tokens.weight", cpu, torch.bfloat16)
                wn_emb = reader.read_tensor("mtp.pre_fc_norm_embedding.weight", dev, torch.float32)
                wn_hid = reader.read_tensor("mtp.pre_fc_norm_hidden.weight", dev, torch.float32)
                w_fc_emb = reader.read_tensor("mtp.fc_embedding.weight", dev, torch.bfloat16)
                w_fc_hid = reader.read_tensor("mtp.fc_hidden.weight", dev, torch.bfloat16)

                MP = "mtp.layers.0."
                mahc = MP + "attn_hyper_connection."
                ma_wd = reader.read_tensor(mahc + "input_mix_weight_down.weight", dev, torch.float32)
                ma_wi = reader.read_tensor(mahc + "block_inject_weight.weight", dev, torch.float32)
                ma_wu = reader.read_tensor(mahc + "input_mix_weight_up.weight", dev, torch.bfloat16)
                ma_hn = reader.read_tensor(mahc + "hc_norm.weight", dev, torch.float32)
                mahcd_bf16 = ((ma_wd * (1.0 + ma_hn.unsqueeze(0))).to(torch.bfloat16), (ma_wi * (1.0 + ma_hn.unsqueeze(0))).to(torch.bfloat16))
                del ma_wd, ma_wi

                ap = MP + "self_attn."
                qkv_m = torch.cat([
                    reader.read_tensor(ap + "q_proj.weight", dev, torch.bfloat16),
                    reader.read_tensor(ap + "k_proj.weight", dev, torch.bfloat16),
                    reader.read_tensor(ap + "v_proj.weight", dev, torch.bfloat16),
                ], dim=0)
                widx_m = reader.read_tensor(ap + "indexer.index_qk_proj.weight", dev, torch.bfloat16)
                ao_m = reader.read_tensor(ap + "o_proj.weight", dev, torch.bfloat16)
                qn_m = reader.read_tensor(ap + "q_norm.weight", dev, torch.float32)
                kn_m = reader.read_tensor(ap + "k_norm.weight", dev, torch.float32)
                use_qsa_m = args.qsa and args.seq_len > 2051
                iqn_m = reader.read_tensor(ap + "indexer.q_layernorm.weight", dev, torch.float32) if use_qsa_m else None
                ikn_m = reader.read_tensor(ap + "indexer.k_layernorm.weight", dev, torch.float32) if use_qsa_m else None

                mmhc = MP + "mlp_hyper_connection."
                mm_wd = reader.read_tensor(mmhc + "input_mix_weight_down.weight", dev, torch.float32)
                mm_wi = reader.read_tensor(mmhc + "block_inject_weight.weight", dev, torch.float32)
                mm_wu = reader.read_tensor(mmhc + "input_mix_weight_up.weight", dev, torch.bfloat16)
                mm_hn = reader.read_tensor(mmhc + "hc_norm.weight", dev, torch.float32)
                mmhcd_bf16 = ((mm_wd * (1.0 + mm_hn.unsqueeze(0))).to(torch.bfloat16), (mm_wi * (1.0 + mm_hn.unsqueeze(0))).to(torch.bfloat16))
                del mm_wd, mm_wi

                mmp = MP + "mlp."
                w_router_m = torch.cat([
                    reader.read_tensor(mmp + "gate.weight", dev, torch.bfloat16),
                    reader.read_tensor(mmp + "shared_expert_gate.weight", dev, torch.bfloat16),
                ], dim=0)
                gu_m_name = mmp + "experts.gate_up_proj"
                dn_m_name = mmp + "experts.down_proj"

                H_mtp_mlp = torch.zeros((D_MODEL, D_MODEL), dtype=torch.float64)
                S_e_m = torch.zeros((NUM_EXPERTS, MOE_INTER, MOE_INTER), device=dev, dtype=torch.float32)
                N_e_m = torch.zeros((NUM_EXPERTS,), device=dev, dtype=torch.long)

                for hi, (h0, h1) in enumerate(half_specs):
                    hs_buf = _get_half(hi)
                    hn = h1 - h0
                    T_h = hn * args.seq_len
                    u_mlp_h = torch.empty((T_h, D_MODEL), device=dev, dtype=torch.bfloat16)
                    for b0 in range(0, hn, args.cal_mb):
                        b1 = min(b0 + args.cal_mb, hn)
                        prev_raw = hs_buf.read(b0, b1).to(dev)
                        prev_shift = torch.zeros_like(prev_raw)
                        prev_shift[:, 1:] = prev_raw[:, :-1]
                        del prev_raw
                        emb_b = F.embedding(ids_cal_2d[h0 + b0:h0 + b1], emb_cpu).to(dev)
                        ne_b = sq.rmsnorm_zc(emb_b, wn_emb, 1e-6)
                        nh_b = sq.rmsnorm_zc(prev_shift, wn_hid.view(HC_STREAMS, D_MODEL), 1e-6)
                        mx_b = (F.linear(nh_b, w_fc_hid).float() + F.linear(ne_b, w_fc_emb).float().unsqueeze(2)).to(torch.bfloat16)
                        del prev_shift, emb_b, ne_b, nh_b
                        ub_a, win_a = sg.hc_mix_down_up_batched(mx_b, *mahcd_bf16, ma_wu, ma_hn, inject=True)
                        if use_qsa_m:
                            ym_a = torch.stack([
                                qsa_attn_forward_exact_1seq(ub_a[bi], qkv_m, ao_m, qn_m, kn_m, widx_m, iqn_m, ikn_m, cos_c, sin_c)[0]
                                for bi in range(b1 - b0)
                            ], dim=0)
                        else:
                            ym_a = sg.full_attn_forward_batched(ub_a, qkv_m, ao_m, qn_m, kn_m, cos_c, sin_c)
                        mx_b = (mx_b.float() + win_a.unsqueeze(-1) * ym_a.float().unsqueeze(2)).to(torch.bfloat16)
                        del ub_a, win_a, ym_a
                        ub_m, _ = sg.hc_mix_down_up_batched(mx_b, *mmhcd_bf16, mm_wu, mm_hn, inject=True)
                        uf = ub_m.reshape(-1, D_MODEL)
                        u_mlp_h[b0 * args.seq_len : b1 * args.seq_len] = uf
                        uf64 = uf.double()
                        H_mtp_mlp.add_((uf64.T @ uf64).cpu())
                        del mx_b, ub_m, uf, uf64

                    cal_route = sq.moe_route_qwen(u_mlp_h, w_router_m)
                    tidx_flat = cal_route[0].reshape(-1)
                    ord_all = torch.argsort(tidx_flat, stable=True)
                    sorted_tok_all = ord_all // TOP_K
                    counts_h = torch.bincount(tidx_flat, minlength=NUM_EXPERTS)
                    N_e_m.add_(counts_h)
                    offsets_h = torch.zeros(NUM_EXPERTS + 1, device=dev, dtype=torch.long)
                    torch.cumsum(counts_h, dim=0, out=offsets_h[1:])
                    del cal_route, tidx_flat, ord_all

                    for c0 in range(0, NUM_EXPERTS, args.expert_chunk):
                        cnt = min(args.expert_chunk, NUM_EXPERTS - c0)
                        gu_bf16 = reader.read_slice_dim0(gu_m_name, c0, cnt, dev, torch.bfloat16)
                        for le_i in range(cnt):
                            ge = c0 + le_i
                            p0, p1 = int(offsets_h[ge].item()), int(offsets_h[ge + 1].item())
                            if p1 <= p0:
                                continue
                            for q0 in range(p0, p1, 16384):
                                q1 = min(q0 + 16384, p1)
                                xs = u_mlp_h[sorted_tok_all[q0:q1]]
                                gue = F.linear(xs, gu_bf16[le_i])
                                hs = (F.silu(gue[:, :MOE_INTER]) * gue[:, MOE_INTER:]).float()
                                S_e_m[ge].add_(hs.T @ hs)
                                del xs, gue, hs
                        del gu_bf16
                    del u_mlp_h, counts_h, offsets_h, sorted_tok_all

                del emb_cpu, wn_emb, wn_hid, w_fc_emb, w_fc_hid, mahcd_bf16, ma_wu, ma_hn, qkv_m, widx_m, ao_m, qn_m, kn_m, iqn_m, ikn_m, mmhcd_bf16, mm_wu, mm_hn, w_router_m
                H_mtp_mlp.div_(float(T_cal))
                pre_mtp_mlp = sg.prepare_actorder_chol_cpu(H_mtp_mlp, damp=args.damp)
                del H_mtp_mlp
                tot_hits_m = max(int(N_e_m.sum().item()), 1)
                H_mean_m = S_e_m.sum(dim=0) / float(tot_hits_m)

                gu_q_l, gu_s_l, gu_m_l = [], [], []
                dn_q_l, dn_s_l, dn_m_l = [], [], []
                for c0 in range(0, NUM_EXPERTS, args.expert_chunk):
                    cnt = min(args.expert_chunk, NUM_EXPERTS - c0)
                    c1 = c0 + cnt
                    gu_bf16 = reader.read_slice_dim0(gu_m_name, c0, cnt, dev, torch.bfloat16)
                    gq, gs, gm = quant_gptq_exp_gu_pack(gu_bf16, pre_mtp_mlp, bits=mtp_bits, G=mtp_G)
                    gu_q_l.append(gq); gu_s_l.append(gs); gu_m_l.append(gm)
                    del gu_bf16
                    hits_chunk = N_e_m[c0:c1]
                    H_e_chunk = S_e_m[c0:c1] / hits_chunk.clamp_min(1).float().view(cnt, 1, 1)
                    dn_bf16 = reader.read_slice_dim0(dn_m_name, c0, cnt, dev, torch.bfloat16)
                    dn_pre_b = sg.prepare_exp_down_actorder_batch(H_e_chunk, hits_chunk, H_mean_m, tau=args.tau, base_damp=args.damp, dev=dev)
                    dq, ds, dm = quant_gptq_exp_down_pack(dn_bf16, dn_pre_b, bits=mtp_bits, G=mtp_G)
                    dn_q_l.append(dq); dn_s_l.append(ds); dn_m_l.append(dm)
                    del H_e_chunk, dn_bf16, dn_pre_b
                mtp_tensors = {
                    mmp + "experts_gate_up.q": torch.cat(gu_q_l, dim=0),
                    mmp + "experts_gate_up.scale": torch.cat(gu_s_l, dim=0),
                    mmp + "experts_gate_up.minv": torch.cat(gu_m_l, dim=0),
                    mmp + "experts_down.q": torch.cat(dn_q_l, dim=0),
                    mmp + "experts_down.scale": torch.cat(dn_s_l, dim=0),
                    mmp + "experts_down.minv": torch.cat(dn_m_l, dim=0),
                }
                write_safetensors(mtp_shard, mtp_tensors)
                build_subdir_index(mtp_dir)
                del mtp_tensors, gu_q_l, gu_s_l, gu_m_l, dn_q_l, dn_s_l, dn_m_l, pre_mtp_mlp, S_e_m, N_e_m, H_mean_m
                torch.cuda.empty_cache()
                print(f"  [MTP experts {mf_tok}] t={time.time()-tm:.1f}s -> {mtp_shard}", flush=True)

    prefetch_pool.shutdown()
    reader.close()
    for hf in half_files:
        hf.close()
    if use_streaming:
        import shutil
        shutil.rmtree(stream_dir, ignore_errors=True)

    for fn, _, _ in dense_fmts:
        for cls in dense_classes:
            build_subdir_index(os.path.join(args.out, fn, cls))
    for fn, _, _ in exp_fmts:
        for cls in exp_classes:
            build_subdir_index(os.path.join(args.out, fn, cls))

    meta = {
        "model": os.path.basename(os.path.normpath(args.src)),
        "method": "ActOrder Static-Groups FP64 GPTQ + Empirical Bayes shrinkage (exp_down)",
        "t_cal": T_cal,
        "calib_sha256_16": cal_sha,
        "damp": args.damp,
        "tau": args.tau,
        "dense_fmts": [fn for fn, _, _ in dense_fmts],
        "exp_fmts": [fn for fn, _, _ in exp_fmts],
        "dense_classes": list(dense_classes),
        "exp_classes": list(exp_classes),
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out, "calib_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[DONE] Pareto GPTQ calibration in {meta['elapsed_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
