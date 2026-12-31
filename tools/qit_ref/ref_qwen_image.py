#!/usr/bin/env python3
"""Numpy reference for the Qwen-Image-2.1 DiT txt2img forward (extract + cached steps).

Follows the diffusers QwenImage21Transformer2DModel semantics independently of the engine:
  - joint [text; image] single stream, image rows last; noise_pred = image rows
  - shared modulation [scale1, gate1, scale2, gate2] per row: text/condition <- t=0 row,
    image <- t row; scales applied as (1 + scale); gates tanh'd per channel
  - text attention strictly causal (2.1 block-causal mask); image attends prefix + own block
  - 3-axis rope, interleaved pairs (2i, 2i+1), theta=10000, axes [16, 56, 56]
  - zero-centered text RMSNorm (weight + 1), plain RMSNorm qk-norm, plain LN block norms
  - bf16 activation storage (fp32 math inside each stage), mirroring the engine's dtype flow

Usage: ref_qwen_image.py <transformer-dir> <grid_h> <grid_w> <prefix> <t0> <steps> <dump-file>
"""
import json
import struct
import sys

import numpy as np

# ---------------------------------------------------------------- safetensors / bf16


def read_bf16_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        blob = f.read()  # data region; header data_offsets are relative to its start
    out = {}
    for name, meta in hdr.items():
        if name == "__metadata__":
            continue
        assert meta["dtype"] == "BF16", (name, meta["dtype"])
        a, b = meta["data_offsets"]
        u = np.frombuffer(blob[a:b], dtype="<u2").astype(np.uint32) << 16
        out[name] = u.view(np.float32).copy().reshape(meta["shape"])
    return out


def to_bf16(x):
    """Round fp32 values to the bf16 grid (RTNE), returned as fp32 - mirrors rtne_to_bf16."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    u = x.view(np.uint32)
    r = u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return (r & np.uint32(0xFFFF0000)).view(np.float32)


# ---------------------------------------------------------------- inputs (mirror the smoke tool)

MASK64 = (1 << 64) - 1


def lcg_fill(n, seed):
    """The smoke tool's deterministic synthetic input: LCG in [-2, 2], rounded to bf16."""
    s = (seed * 6364136223846793005 + 1442695040888963407) & MASK64
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        s = (s * 6364136223846793005 + 1442695040888963407) & MASK64
        out[i] = -2.0 + 4.0 * float((s >> 33) & 0xFFFFFF) / float(0x1000000)
    return to_bf16(out).reshape(-1)


# ---------------------------------------------------------------- math pieces


def silu(x):
    return x / (1.0 + np.exp(-x))


def gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))


def rmsnorm_zc(x, w, eps):
    """Zero-centered RMSNorm: effective scale is weight + 1 (checkpoint stores scale - 1)."""
    inv = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x * inv * (w + 1.0)


def rmsnorm_plain(x, w, eps):
    inv = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x * inv * w


def ln_plain(x, eps):
    mu = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mu) ** 2, axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps)


def rope_apply(x, pos_sel, inv_freq):
    """Interleaved-pair rope. x: [rows, heads, hd]; pos_sel: [rows, hd/2] positions; inv_freq: [hd/2].

    Mirrors the engine's rounding: cos/sin rounded to bf16, each product rounded to bf16 before
    the add/sub, final store rounded (rope_math::rotate's kBF16 path).
    """
    rows, heads, hd = x.shape
    half = hd // 2
    ang = pos_sel * inv_freq[None, :]
    c = to_bf16(np.cos(ang)).astype(np.float32)
    s = to_bf16(np.sin(ang)).astype(np.float32)
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]
    y0 = to_bf16(to_bf16(x0 * c[:, None, :]) - to_bf16(x1 * s[:, None, :]))
    y1 = to_bf16(to_bf16(x1 * c[:, None, :]) + to_bf16(x0 * s[:, None, :]))
    out = np.empty_like(x)
    out[..., 0::2] = y0
    out[..., 1::2] = y1
    return out


def attn_softmax(q, k, v, causal):
    """q: [nq, heads, hd]; k/v: [nkv, heads, hd]; scale 1/sqrt(hd); causal: q row r sees kv <= r."""
    nq, heads, hd = q.shape
    nkv = k.shape[0]
    scale = 1.0 / np.sqrt(hd)
    out = np.empty_like(q)
    for h in range(heads):
        sc = (q[:, h] @ k[:, h].T) * scale
        if causal:
            assert nq == nkv
            idx = np.arange(nq)[:, None]
            sc = np.where(idx >= np.arange(nkv)[None, :], sc, -np.inf)
        e = np.exp(sc - sc.max(axis=-1, keepdims=True))
        p = e / e.sum(axis=-1, keepdims=True)
        out[:, h] = p @ v[:, h]
    return out


# ---------------------------------------------------------------- the forward


def main():
    tdir, gh, gw, prefix, t0, steps, dump = sys.argv[1:8]
    dump_prefix = sys.argv[8] if len(sys.argv) > 8 else None
    gh, gw, prefix, steps = int(gh), int(gw), int(prefix), int(steps)
    t0, steps = float(t0), steps
    cfg = json.load(open(f"{tdir}/config.json"))
    idx = json.load(open(f"{tdir}/diffusion_pytorch_model.safetensors.index.json"))
    W = {}
    for shard in set(idx["weight_map"].values()):
        W.update(read_bf16_safetensors(f"{tdir}/{shard}"))

    heads = cfg["num_attention_heads"]
    hd = cfg["attention_head_dim"]
    layers = cfg["num_layers"]
    mlp_ratio = cfg.get("mlp_ratio", 3)
    in_ch = cfg["in_channels"]
    eps = cfg.get("eps", 1e-6)
    H = heads * hd
    inter = H * mlp_ratio
    T_DIM = 256  # QwenImage21TimestepProjEmbeddings hardcodes timestep_dim=256
    theta, axes = 10000.0, [16, 56, 56]  # model class hardcodes theta; config carries the axes
    time_factor, max_period = 1000.0, 10000.0

    P, L = prefix, gh * gw
    latents = lcg_fill(L * in_ch, 1).reshape(L, in_ch)
    txt_emb = lcg_fill(P * H, 2).reshape(P, H)

    # rope frequencies: contiguous segments per axis, theta^(-2i/axes[a])
    inv_freq = []
    for ax in axes:
        inv_freq.extend(theta ** (-2.0 * np.arange(ax // 2, dtype=np.float64) / ax))
    inv_freq = np.array(inv_freq, dtype=np.float32)
    assert inv_freq.size == hd // 2

    # positions: text advances all three axes; image pins frame at P, h/w on the zero-centred grid
    pos = np.zeros((P + L, 3), dtype=np.int64)
    pos[:P, :] = np.arange(P)[:, None]
    h0, w0 = -(gh - gh // 2), -(gw - gw // 2)
    for r in range(L):
        pos[P + r] = (P, h0 + r // gw, w0 + r % gw)
    a0, a1 = axes[0] // 2, axes[1] // 2
    pos_sel = np.empty((P + L, hd // 2), dtype=np.float32)
    for j in range(hd // 2):
        col = 0 if j < a0 else (1 if j < a0 + a1 else 2)
        pos_sel[:, j] = pos[:, col]

    # timestep: sinusoidal rows [t, 0], bf16-rounded like the engine
    half = T_DIM // 2
    freqs_t = np.exp(-np.log(max_period) * np.arange(half, dtype=np.float32) / half)

    def sin_rows(t):
        args = (time_factor * t) * freqs_t
        return to_bf16(np.concatenate([np.cos(args), np.sin(args)]).astype(np.float32))

    cache_k = [None] * layers
    cache_v = [None] * layers
    x_img = None  # the image rows carried between steps (the text prefix lives in the cache)
    out = None
    for step in range(steps):
        t = t0 - 0.1 * step
        extract = step == 0
        rows_p = P if extract else 0
        block_rows = rows_p + L

        sin_emb = to_bf16(np.stack([sin_rows(t), sin_rows(0.0)]))
        temb1 = to_bf16(silu(to_bf16(sin_emb @ W["time_text_embed.timestep_embedder.linear_1.weight"].T)))
        temb2 = to_bf16(silu(to_bf16(temb1 @ W["time_text_embed.timestep_embedder.linear_2.weight"].T)))
        mod = to_bf16(temb2 @ W["modulation.1.weight"].T)  # [2, 4H]
        no_scale = to_bf16(temb2 @ W["norm_out.linear.weight"].T)  # [2, H]
        assert mod.shape == (2, 4 * H)

        xi = to_bf16(latents @ W["img_in.weight"].T)
        if extract:
            tn = to_bf16(rmsnorm_zc(txt_emb, W["txt_in.text_norm.weight"], eps))
            tn = to_bf16(tn @ W["txt_in.in_layer.weight"].T)
            tn = to_bf16(gelu_tanh(tn))
            tn = to_bf16(tn @ W["txt_in.out_layer.weight"].T)
            xb = np.concatenate([tn, xi], axis=0)  # the block processes [text; image]
        else:
            # every step starts from the (same) latents through img_in - the text prefix is the
            # only part carried over, via the cache.
            xb = xi
        # the block's rope positions: the extract step spans [text; image], cached steps the image
        # rows at their joint-sequence positions (frame pinned at P).
        pos_block = pos_sel[:block_rows] if extract else pos_sel[P : P + L]
        last_qkv = last_attn = last_gu = last_h = last_proj = None

        for b in range(layers):
            p = f"transformer_blocks.{b}."
            wqkv = np.concatenate(
                [W[p + "attn.to_q.weight"], W[p + "attn.to_k.weight"], W[p + "attn.to_v.weight"]], axis=0
            )
            w_out = W[p + "attn.to_out.0.weight"]
            w_gu = np.concatenate([W[p + "img_mlp.gate_layer.weight"], W[p + "img_mlp.proj.weight"]], axis=0)
            w_mlp = W[p + "img_mlp.out.weight"]
            w_nq, w_nk = W[p + "attn.norm_q.weight"], W[p + "attn.norm_k.weight"]
            scale1_t, scale1_i = mod[1, 0:H], mod[0, 0:H]
            gate1_t, gate1_i = mod[1, H : 2 * H], mod[0, H : 2 * H]
            scale2_t, scale2_i = mod[1, 2 * H : 3 * H], mod[0, 2 * H : 3 * H]
            gate2_t, gate2_i = mod[1, 3 * H : 4 * H], mod[0, 3 * H : 4 * H]
            row_is_text = np.arange(block_rows)[:, None] < rows_p

            # attention leg
            y = to_bf16(ln_plain(xb, eps))
            sel_scale = np.where(row_is_text, scale1_t[None, :], scale1_i[None, :])
            y = to_bf16(y * (1.0 + sel_scale))
            qkv = to_bf16(y @ wqkv.T)
            q = qkv[:, 0:H].reshape(block_rows, heads, hd)
            k = qkv[:, H : 2 * H].reshape(block_rows, heads, hd)
            v = qkv[:, 2 * H : 3 * H].reshape(block_rows, heads, hd)
            q = to_bf16(rmsnorm_plain(q, w_nq, eps))
            k = to_bf16(rmsnorm_plain(k, w_nk, eps))
            q = to_bf16(rope_apply(q, pos_block, inv_freq))
            k = to_bf16(rope_apply(k, pos_block, inv_freq))
            if extract:
                cache_k[b], cache_v[b] = k[:P].copy(), v[:P].copy()
                a_txt = attn_softmax(q[:P], k[:P], v[:P], causal=True)
                a_img = attn_softmax(q[P:], k, v, causal=False)
                a = np.concatenate([a_txt, a_img], axis=0)
            else:
                ck = np.concatenate([cache_k[b], k], axis=0)
                cv = np.concatenate([cache_v[b], v], axis=0)
                cache_k[b], cache_v[b] = ck[:P].copy(), cv[:P].copy()
                a = attn_softmax(q, ck, cv, causal=False)
            a = to_bf16(a.reshape(block_rows, H))
            last_attn = a.copy()
            proj = to_bf16(a @ w_out.T)
            sel_gate = np.where(row_is_text, gate1_t[None, :], gate1_i[None, :])
            xb = to_bf16(xb + np.tanh(sel_gate) * proj)

            # MLP leg
            y = to_bf16(ln_plain(xb, eps))
            sel_scale = np.where(row_is_text, scale2_t[None, :], scale2_i[None, :])
            y = to_bf16(y * (1.0 + sel_scale))
            gu = to_bf16(y @ w_gu.T)
            h = to_bf16(silu(gu[:, :inter]) * gu[:, inter:])
            proj = to_bf16(h @ w_mlp.T)
            sel_gate = np.where(row_is_text, gate2_t[None, :], gate2_i[None, :])
            xb = to_bf16(xb + np.tanh(sel_gate) * proj)
            last_qkv, last_gu, last_h, last_proj = qkv, gu, h, proj

        x_img = xb[rows_p:]
        y = to_bf16(ln_plain(x_img, eps))
        y = to_bf16(y * (1.0 + no_scale[0][None, :]))  # the t row
        last_ln = y.copy()
        out = to_bf16(y @ W["proj_out.weight"].T)

        if dump_prefix and step == 0:
            def bits(a_):
                return (to_bf16(a_).view(np.uint32) >> np.uint32(16)).astype("<u2")

            def put(name, arr):
                bits(np.ascontiguousarray(arr)).tofile(f"{dump_prefix}_{name}.bin")
                print(f"  dumped {name}: {arr.shape}")

            put("x", xb)
            put("qkv", last_qkv)
            put("attn", last_attn)
            put("gu", last_gu)
            put("h", last_h)
            put("proj", last_proj)
            put("ln", last_ln)
            put("mod", mod)
            put("no_scale", no_scale)
            put("temb2", temb2)
            put("k0", cache_k[0][:P])
            put("v0", cache_v[0][:P])
            put("out", out)

    # compare against the engine dump
    raw = np.fromfile(dump, dtype="<u2")
    got = (raw.astype(np.uint32) << 16).view(np.float32).copy()
    out = out.ravel()  # the engine's noise_pred is the flat [l_img, in_ch] row-major buffer
    assert got.size == out.size, (got.size, out.size)
    num = np.abs(got - out)
    den = np.maximum(np.abs(out), 1e-2)
    rel = num / den
    cos = float(np.sum(got * out) / (np.linalg.norm(got) * np.linalg.norm(out) + 1e-30))
    l2 = float(np.linalg.norm(got - out) / (np.linalg.norm(out) + 1e-30))
    pct = np.percentile(rel, [50, 90, 99])
    frac2 = float(np.mean(rel < 0.02))
    print(f"reference vs engine: n={out.size} out_rms={np.sqrt(np.mean(out**2)):.4f}")
    print(f"  l2_rel={l2:.6f} cosine={cos:.8f} max_abs={num.max():.6f}")
    print(f"  rel pct50/90/99 = {pct[0]:.4f}/{pct[1]:.4f}/{pct[2]:.4f}  frac(rel<2%)={frac2:.3f}")
    ok = l2 < 0.05 and cos > 0.999 and frac2 > 0.9
    print("comparison:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
