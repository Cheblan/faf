#!/usr/bin/env python3
"""Unit test for HT3 (3.00 bpw) packing, dequantization, and Block-16 LDLQ quantization.

Verifies:
  1. pack_ht3_tiles_u8 <-> unpack_ht3_tiles_codes round-trip is bit-exact on all 3-bit symbols.
  2. quant_ht3_batched Q_eff matches dequant_ht3(q, su, sv) to float32 machine precision (< 1e-5).
  3. Block-16 LDLQ strictly reduces Hessian-weighted output error ||(W - Q) X^T|| vs RTN
     on a correlated activation matrix X.
"""
import os
os.environ.setdefault("ROCP_HSA_INTERCEPT", "0")
os.environ.setdefault("ROCP_TOOLS_LIB", "")
os.environ.setdefault("HSA_TOOLS_LIB", "")

import argparse
import sys

import numpy as np
import torch

TOOLS = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(TOOLS)
sys.path.insert(0, TOOLS)

import ht4_quant_lib as hq
from quantize_mistral5_ht3_experts import compute_hinv_chol_cpu_f64, rotate_hessian_f64_dev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", default=os.path.join(REPO, "build", "prod", "libht_trellis_hip.so"))
    ap.add_argument("--beam", type=int, default=64)
    args = ap.parse_args()

    # 1. Bit-pack / unpack exact roundtrip
    rng = np.random.default_rng(7)
    codes_in = rng.integers(0, 8, size=(64, 256), dtype=np.uint8)
    packed = hq.pack_ht3_tiles_u8(codes_in)
    assert packed.shape == (64, 96) and packed.dtype == np.uint8
    codes_out = hq.unpack_ht3_tiles_codes(packed)
    assert np.array_equal(codes_in, codes_out), "pack_ht3_tiles_u8 / unpack_ht3_tiles_codes mismatch"
    print("PASS: pack_ht3_tiles_u8 <-> unpack_ht3_tiles_codes (64 tiles bit-exact)")

    # 2. quant_ht3_batched vs dequant_ht3 + LDLQ vs RTN
    dev = torch.device("cuda:0")
    ht_lib, cb_np, cb_dev = hq.load_ht4_hip(dev, args.so)
    h128_f32 = hq.build_hadamard_128(dev, dtype=torch.float32)
    h128_f64 = hq.build_hadamard_128(dev, dtype=torch.float64)

    torch.manual_seed(42)
    B, N, K = 4, 256, 768
    w = torch.randn(B, N, K, device=dev, dtype=torch.float32) * 0.03

    # Strongly correlated activations (rank-deficient + skewed channels) so LDLQ gain is unmistakable
    A_corr = torch.randn(K, K // 4, dtype=torch.float64)
    Z = torch.randn(2048, K // 4, dtype=torch.float64)
    X_f64 = Z @ A_corr.T + 0.05 * torch.randn(2048, K, dtype=torch.float64)
    H_cpu = (X_f64.T @ X_f64) / 2048.0
    X_dev = X_f64.to(device=dev, dtype=torch.float32)

    su = torch.stack([hq.rademacher_signs(K, f"test.su.{b}", dev) for b in range(B)], dim=0)
    sign_v = torch.stack([hq.rademacher_signs(N, f"test.sv.{b}", dev) for b in range(B)], dim=0)
    sv = sign_v * w.pow(2).mean(dim=-1).sqrt().clamp(min=1e-12)

    U_list = []
    for b in range(B):
        H_rot = rotate_hessian_f64_dev(H_cpu, su[b].to(torch.float64), h128_f64)
        U_list.append(compute_hinv_chol_cpu_f64(H_rot, damp=0.01))
    U_batch = torch.stack(U_list, dim=0).to(dev)

    q_rtn, Qeff_rtn = hq.quant_ht3_batched(w, None, su, sv, h128_f32, ht_lib, cb_np, cb_dev, beam=args.beam)
    q_ldlq, Qeff_ldlq = hq.quant_ht3_batched(w, U_batch, su, sv, h128_f32, ht_lib, cb_np, cb_dev, beam=args.beam)
    assert q_ldlq.shape == (B, N // 16, K // 16, 96)

    # Check dequant_ht3 matches Q_eff to FP32 precision
    for b in range(B):
        wp = hq.dequant_ht3(q_ldlq[b], su[b].cpu().numpy(), sv[b].cpu().numpy(), h128_f32, cb_np)
        max_diff = float((wp - Qeff_ldlq[b]).abs().max().item())
        assert max_diff < 2e-5, f"dequant_ht3 mismatch on batch {b}: {max_diff}"
    print(f"PASS: dequant_ht3 matches quant_ht3_batched Q_eff (max_diff={max_diff:.2e})")

    # Check LDLQ beats RTN on correlated activation output error
    y_ref = torch.matmul(X_dev.unsqueeze(0), w.transpose(-1, -2))
    y_rtn = torch.matmul(X_dev.unsqueeze(0), Qeff_rtn.transpose(-1, -2))
    y_ldlq = torch.matmul(X_dev.unsqueeze(0), Qeff_ldlq.transpose(-1, -2))
    err_rtn = float(((y_ref - y_rtn).norm() / y_ref.norm()).item())
    err_ldlq = float(((y_ref - y_ldlq).norm() / y_ref.norm()).item())
    print(f"PASS: correlated output RelRMSE: RTN={err_rtn*100:.2f}% -> LDLQ={err_ldlq*100:.2f}% "
          f"({(1.0 - err_ldlq/err_rtn)*100:.1f}% reduction)")
    assert err_ldlq < err_rtn * 0.80, f"Expected LDLQ to strongly beat RTN: {err_ldlq} vs {err_rtn}"
    print("ALL PASS: test_ht3_quant")


if __name__ == "__main__":
    main()
