#!/usr/bin/env python3
"""Canonical generator for faf README / docs SVG banners.

Encodes the locked Material You Dark + ice-iris design system from AGENTS.md §10:
  - 880 px wide, floating dual-card split (252 px monolith / 10 px gap / 618 px panel, rx=26)
  - Continuous left-monolith vertical gradient: 0% #ee7798 -> 58% #e0b8f0 -> 100% #a8c4f5
  - Right-panel horizontal ambient bounce + 1 px horizontal gradient border stroke
  - Option A anti-cherry-pick rule: color in symmetric headers only; all figures pure white
  - Hero: evergreen (no model names, no version, no tok/s, no hardcoded RAM size),
    official mascot Laf (pot1_derp_c), 4 warm-peach (#e8b89a) inline icons
  - Fonts: strictly vendored OFL-1.1 Google Sans v14.000 from third_party/fonts/google-sans/,
    baked to pure <path> outlines (<text> count 0) via isolated fontconfig + rsvg-convert.

Usage:
  python3 tools/gen_readme_banners.py --out-dir docs
  python3 tools/gen_readme_banners.py --out-dir /tmp/banner_test --preview
  python3 tools/gen_readme_banners.py --out-dir /tmp/banner_test --live-text
  python3 tools/gen_readme_banners.py --data release_numbers.json --out-dir docs
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
FONT_DIR = REPO_ROOT / "third_party" / "fonts" / "google-sans"
FONT_TTF = FONT_DIR / "GoogleSans[GRAD,opsz,wght].ttf"

# ── Locked Geometry Tokens (AGENTS.md §10.1) ──────────────────────────────────
W = 880
LW = 252
GAP = 10
RX = LW + GAP   # 262
RW = W - RX     # 618
RAD = 26
MIN_H = 240
STACK_GAP = 10  # virtual vertical spacing when sampling continuous monolith gradient

# ── Locked Color Tokens (AGENTS.md §10.2) ─────────────────────────────────────
C_PINK = "#ee7798"
C_LILAC = "#e0b8f0"
C_BLUE = "#a8c4f5"

INK_HERO = "#3f0e22"
INK_DECODE = "#2a1233"
INK_PREFILL = "#171b30"

HERO_AMBIENT = ("#231920", "#18161c")
DECODE_AMBIENT = ("#201a26", "#17161e")
PREFILL_AMBIENT = ("#191d28", "#16171f")

HERO_ICON_COLOR = "#e8b89a"
DECODE_HDR_COLOR = "#e5bef7"
PREFILL_HDR_COLOR = "#b4cbf7"
PREFILL_PILL_BG = "#252630"

# ── Default 3.0.0 Benchmark Data (1 representative config per family) ────────
DEFAULT_DATA: dict[str, Any] = {
    "decode_note_left": "prompt-cache = off",
    "decode_note_right": "bf16 KV · exact",
    "decode_footer_left": "C1 = solo mean (P1–P6) · C16 = aggregate wall tok/s",
    "decode_c1_sub": "1 slot · T = 0.0 · EN mean",
    "decode_c16_sub": "16 slots · T = 0.6 · agg",
    "decode_rows": [
        {"model": "Qwen4-35B-A3B",      "c1": "134.85", "c16": "339.48", "c16_sum": "405.49"},
        {"model": "Mistral 5 Nano ht4", "c1": "110.71", "c16": "279.65", "c16_sum": "333.22"},
        {"model": "Qwen 3.8 FN 125B",   "c1": "95.92",  "c16": "213.29", "c16_sum": "260.22"},
    ],
    "prefill_note_left": "warm RAM · exact",
    "prefill_note_right": "bf16 (default) &amp; q8 KV",
    "prefill_heading": "WARM RAM PREFILL",
    "prefill_cols": ["16k ctx", "32k ctx", "128k ctx"],
    "prefill_rows": [
        {"model": "Qwen4-35B-A3B",      "vals": ["3,604.0", "3,478.3", "3,245.2"], "q8": ["3,891.7", "3,818.9", "3,613.4"], "cold_4k": "3,628.2"},
        {"model": "Mistral 5 Nano ht4", "vals": ["2,915.0", "2,864.0", "2,651.5"], "q8": ["2,906.6", "2,858.1", "2,649.0"], "cold_4k": "2,659.0"},
        {"model": "Qwen 3.8 FN 125B",   "vals": ["1,876.1", "1,815.4", "1,791.6"], "q8": ["2,025.0", "2,020.3", "1,980.5"], "cold_4k": "1,501.9"},
    ],
    "prefill_footer": "Cold 4k (bf16 / q8): Qwen4 3,628 / 3,817 · Mistral 5 2,659 / 2,658 · Qwen 3.8 1,502 / 1,593 tok/s",
}

# ── Hero Icons (24x24 viewBox, exact geometric centers for optical alignment) ─
HERO_ICONS = [
    ('<rect x="3.5" y="3.5" width="17" height="17" rx="4.5"/><path d="M8 9.7h8M8 14.3h8"/>', 12.0, "0-ULP greedy"),
    ('<polygon points="12,3 21,8 12,13 3,8"/><polyline points="3,12.5 12,17.5 21,12.5"/><polyline points="3,17 12,22 21,17"/>', 12.5, "1M native"),
    ('<rect x="3.5" y="3.5" width="7" height="17" rx="2"/><rect x="13.5" y="3.5" width="7" height="7" rx="2"/><rect x="13.5" y="13.5" width="7" height="7" rx="2"/>', 12.0, "WebUI"),
    ('<line x1="8.6" y1="10.4" x2="15.4" y2="6.8"/><line x1="8.6" y1="13.6" x2="15.4" y2="17.2"/><circle cx="6" cy="12" r="2.8"/><circle cx="18" cy="5.5" r="2.8"/><circle cx="18" cy="18.5" r="2.8"/>', 12.0, "OpenAI · Anthropic"),
]

# Official mascot: Laf (pot1_derp_c, diagonal ↙ · · ↗ pupils)
OWL_SVG = f'''  <g transform="translate(744,25.6) scale(1.26)" fill="none" stroke="{C_PINK}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">
    <path d="M13 18 L20 22 Q32 18 44 22 L51 18"/>
    <path d="M13 18 C5 27 5 49 20 53 L44 53 C59 49 59 27 51 18"/>
    <circle cx="22.5" cy="32" r="8.2"/>
    <circle cx="41.5" cy="32" r="8.2"/>
    <circle cx="18.2" cy="35.4" r="1.7" fill="{C_PINK}" stroke="none"/>
    <circle cx="45.8" cy="28.6" r="1.7" fill="{C_PINK}" stroke="none"/>
    <path d="M30 39 L32 42.5 L34 39 Z" fill="{C_PINK}"/>
    <path d="M23 53 L23 57 M20.5 57 L25.5 57 M41 53 L41 57 M38.5 57 L43.5 57"/>
  </g>'''


def _font(size_px: float, weight: int = 400) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(str(FONT_TTF), int(round(size_px * 10)))
    try:
        f.set_variation_by_axes([18.0, float(weight), 0.0])
    except Exception:
        pass
    return f


def _tw(size_px: float, text: str, weight: int = 400) -> float:
    return _font(size_px, weight).getlength(text) / 10.0


def _lerp_hex(c1: str, c2: str, t: float) -> str:
    t = max(0.0, min(1.0, t))
    r1, g1, b1 = int(c1[1:3], 16), int(c1[3:5], 16), int(c1[5:7], 16)
    r2, g2, b2 = int(c2[1:3], 16), int(c2[3:5], 16), int(c2[5:7], 16)
    return f"#{int(round(r1 + (r2 - r1) * t)):02x}{int(round(g1 + (g2 - g1) * t)):02x}{int(round(b1 + (b2 - b1) * t)):02x}"


def _sample_stack_gradient(y: float, total_h: float, p_mid: float = 0.58) -> str:
    p = y / total_h
    if p <= p_mid:
        return _lerp_hex(C_PINK, C_LILAC, p / p_mid)
    return _lerp_hex(C_LILAC, C_BLUE, (p - p_mid) / (1.0 - p_mid))


def _mono_gradient_xml(gid: str, y0: float, y1: float, total_h: float) -> str:
    pts = (0.0, 0.25, 0.5, 0.75, 1.0)
    stops = "".join(
        f'<stop offset="{int(t * 100)}%" stop-color="{_sample_stack_gradient(y0 + t * (y1 - y0), total_h)}"/>'
        for t in pts
    )
    return f'<linearGradient id="{gid}" x1="0" y1="0" x2="0" y2="1">{stops}</linearGradient>'


def _right_panel_defs(tag: str, bg_l: str, bg_r: str, stroke_color: str, stroke_op: str = "0.26") -> str:
    mid_op = "0.09" if stroke_op == "0.26" else "0.10"
    return (
        f'<linearGradient id="{tag}_bg" x1="0" y1="0" x2="1" y2="0">'
        f'<stop offset="0%" stop-color="{bg_l}"/>'
        f'<stop offset="65%" stop-color="{bg_r}"/>'
        f'<stop offset="100%" stop-color="{bg_r}"/>'
        f'</linearGradient>'
        f'<linearGradient id="{tag}_st" x1="0" y1="0" x2="1" y2="0">'
        f'<stop offset="0%" stop-color="{stroke_color}" stop-opacity="{stroke_op}"/>'
        f'<stop offset="45%" stop-color="{stroke_color}" stop-opacity="{mid_op}"/>'
        f'<stop offset="100%" stop-color="#ffffff" stop-opacity="0.06"/>'
        f'</linearGradient>'
    )


def _text_row(x: float, y: float, parts: list[tuple[str, float, str, int]], gap: float = 8.0) -> str:
    cur = x
    out = []
    for txt, sz, col, wt in parts:
        out.append(
            f'<text x="{cur:.1f}" y="{y:.1f}" font-family="Google Sans" '
            f'font-size="{sz}" font-weight="{wt}" fill="{col}">{txt}</text>'
        )
        cur += _tw(sz, txt, wt) + gap
    return "\n  ".join(out)


def _centered_baseline(text: str, sz: float, wt: int, mid_y: float) -> float:
    bb = _font(sz, wt).getbbox(text, anchor="ls")
    return mid_y - (bb[1] + bb[3]) / 20.0


def build_hero(y0: float, h: float, total_h: float) -> str:
    faf_y = _centered_baseline("faf", 130, 700, (32 + 205) / 2.0)

    # Bottom inline icons (optically aligned to cap-height of 13.5 px Medium text)
    y_row = 190.0
    tb = _font(13.5, 500).getbbox("HO", anchor="ls")
    txt_mid_y = y_row + (tb[1] + tb[3]) / 20.0
    scale, iw, ig = 0.72, 17.5, 7.0
    widths = [iw + ig + _tw(13.5, txt, 500) for _, _, txt in HERO_ICONS]
    step_gap = (842 - 302 - sum(widths)) / (len(HERO_ICONS) - 1)
    cur = 302.0
    row_els = []
    for i, (ic, ic_cy, txt) in enumerate(HERO_ICONS):
        ty = txt_mid_y - ic_cy * scale
        row_els.append(
            f'<g transform="translate({cur:.2f},{ty:.2f}) scale({scale})" fill="none" '
            f'stroke="{HERO_ICON_COLOR}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">{ic}</g>'
        )
        row_els.append(
            f'<text x="{cur + iw + ig:.2f}" y="{y_row:.1f}" font-family="Google Sans" '
            f'font-size="13.5" font-weight="500" fill="#efdfe2">{txt}</text>'
        )
        cur += widths[i] + step_gap

    sub_parts = [
        ("gfx1151", 15.5, C_PINK, 700),
        ("·", 15.5, "#756268", 500),
        ("RDNA 3.5", 15.5, "#d5c2c6", 400),
        ("·", 15.5, "#756268", 500),
        ("Multi-agent", 15.5, "#9e8c91", 500),
    ]

    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{int(h)}" viewBox="0 0 {W} {int(h)}" role="img">
  <title>faf — LLM inference engine for AMD Strix Halo</title>
  <defs>
    {_mono_gradient_xml("hero_mono", y0, y0 + h, total_h)}
    {_right_panel_defs("hero", *HERO_AMBIENT, C_PINK, "0.28")}
  </defs>
  <rect x="0" y="0" width="{LW}" height="{int(h)}" rx="{RAD}" fill="url(#hero_mono)"/>
  <text x="{LW / 2:.1f}" y="32" font-family="Google Sans" font-size="10" font-weight="700" fill="{INK_HERO}" letter-spacing="1.4" text-anchor="middle">AMD STRIX HALO</text>
  <text x="{LW / 2:.1f}" y="{faf_y:.1f}" font-family="Google Sans" font-size="130" font-weight="700" fill="{INK_HERO}" letter-spacing="-4.0" text-anchor="middle">faf</text>
  <text x="{LW / 2:.1f}" y="214" font-family="Google Sans" font-size="11" font-weight="500" fill="{INK_HERO}" letter-spacing="1" text-anchor="middle">AGPL-3.0</text>
  <rect x="{RX}" y="0" width="{RW}" height="{int(h)}" rx="{RAD}" fill="url(#hero_bg)"/>
{OWL_SVG}
  <text x="784.3" y="118" font-family="Google Sans" font-size="11" font-weight="500" fill="#9e8c91" opacity="0.82" text-anchor="middle">he&apos;s called Laf btw</text>
  <text x="302" y="84" font-family="Google Sans" font-size="38" font-weight="500" fill="#efdfe2" letter-spacing="-1.0">LLM inference engine</text>
  {_text_row(302, 118, sub_parts, gap=8)}
  <line x1="302" y1="150" x2="842" y2="150" stroke="#342d38" stroke-width="1"/>
  {chr(10).join("  " + e for e in row_els)}
  <rect x="{RX + 0.5}" y="0.5" width="{RW - 1}" height="{int(h) - 1}" rx="{RAD - 0.5}" fill="none" stroke="url(#hero_st)" stroke-width="1"/>
</svg>
'''


def build_decode(data: dict[str, Any], y0: float, h: float, total_h: float) -> str:
    rows = data["decode_rows"]
    c1_l, c1_r = 298, 550
    mid_x = 571
    c16_l, c16_r = 592, 844

    row_els = []
    for i, r in enumerate(rows):
        y = 114 + i * 40
        if i > 0:
            row_els.append(f'<line x1="{c1_l}" y1="{y - 25}" x2="{c1_r}" y2="{y - 25}" stroke="#2e2a38" stroke-width="1"/>')
            row_els.append(f'<line x1="{c16_l}" y1="{y - 25}" x2="{c16_r}" y2="{y - 25}" stroke="#2e2a38" stroke-width="1"/>')
        row_els.append(f'<text x="{c1_l}" y="{y}" font-family="Google Sans" font-size="13.5" font-weight="500" fill="#c7c1cc">{r["model"]}</text>')
        row_els.append(f'<text x="{c1_r}" y="{y + 1}" font-family="Google Sans" font-size="20.5" font-weight="700" fill="#efebf2" text-anchor="end">{r["c1"]}</text>')
        row_els.append(f'<text x="{c16_l}" y="{y}" font-family="Google Sans" font-size="13.5" font-weight="500" fill="#c7c1cc">{r["model"]}</text>')
        row_els.append(f'<text x="{c16_r}" y="{y + 1}" font-family="Google Sans" font-size="20.5" font-weight="700" fill="#efebf2" text-anchor="end">{r["c16"]}</text>')

    sums = " / ".join(r["c16_sum"] for r in rows if r.get("c16_sum"))
    sum_txt = f"C16 sum: {sums}" if sums else ""
    word_y = _centered_baseline("decode", 54, 700, (32 + (h - 38)) / 2.0)
    c1_sub_x = c1_l + _tw(24, "C1", 700) + 9
    c16_sub_x = c16_l + _tw(24, "C16", 700) + 9

    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{int(h)}" viewBox="0 0 {W} {int(h)}" role="img">
  <title>faf — Decode throughput (C1 vs C16 tok/s)</title>
  <defs>
    {_mono_gradient_xml("dec_mono", y0, y0 + h, total_h)}
    {_right_panel_defs("dec", *DECODE_AMBIENT, C_LILAC, "0.26")}
  </defs>
  <rect x="0" y="0" width="{LW}" height="{int(h)}" rx="{RAD}" fill="url(#dec_mono)"/>
  <text x="{LW / 2:.1f}" y="32" font-family="Google Sans" font-size="10" font-weight="700" fill="{INK_DECODE}" letter-spacing="1.4" text-anchor="middle">TOKENS / SEC</text>
  <text x="{LW / 2:.1f}" y="{word_y:.1f}" font-family="Google Sans" font-size="54" font-weight="700" fill="{INK_DECODE}" letter-spacing="-1.8" text-anchor="middle">decode</text>
  <text x="{LW / 2:.1f}" y="{int(h) - 38}" font-family="Google Sans" font-size="10.5" font-weight="600" fill="{INK_DECODE}" text-anchor="middle" opacity="0.78">{data["decode_note_left"]}</text>
  <text x="{LW / 2:.1f}" y="{int(h) - 24}" font-family="Google Sans" font-size="10.5" font-weight="600" fill="{INK_DECODE}" text-anchor="middle" opacity="0.78">{data["decode_note_right"]}</text>

  <rect x="{RX}" y="0" width="{RW}" height="{int(h)}" rx="{RAD}" fill="url(#dec_bg)"/>
  <text x="{c1_l}" y="62" font-family="Google Sans" font-size="24" font-weight="700" fill="{DECODE_HDR_COLOR}">C1</text>
  <text x="{c1_sub_x:.1f}" y="60.5" font-family="Google Sans" font-size="11.5" font-weight="500" fill="#9f98a8">{data["decode_c1_sub"]}</text>
  <line x1="{c1_l}" y1="78" x2="{c1_r}" y2="78" stroke="#4a3957" stroke-width="1"/>
  <line x1="{mid_x}" y1="38" x2="{mid_x}" y2="{int(h) - 38}" stroke="#352f40" stroke-width="1"/>
  <text x="{c16_l}" y="62" font-family="Google Sans" font-size="24" font-weight="700" fill="{DECODE_HDR_COLOR}">C16</text>
  <text x="{c16_sub_x:.1f}" y="60.5" font-family="Google Sans" font-size="11.5" font-weight="500" fill="#b8a5c4">{data["decode_c16_sub"]}</text>
  <line x1="{c16_l}" y1="78" x2="{c16_r}" y2="78" stroke="#4a3957" stroke-width="1"/>
  {chr(10).join("  " + e for e in row_els)}
  <text x="{c1_l}" y="{int(h) - 16}" font-family="Google Sans" font-size="10.5" font-weight="500" fill="#8f8996">{data["decode_footer_left"]}</text>
  <text x="{c16_r}" y="{int(h) - 16}" font-family="Google Sans" font-size="10.5" font-weight="500" fill="#8f8996" text-anchor="end">{sum_txt}</text>
  <rect x="{RX + 0.5}" y="0.5" width="{RW - 1}" height="{int(h) - 1}" rx="{RAD - 0.5}" fill="none" stroke="url(#dec_st)" stroke-width="1"/>
</svg>
'''


def build_prefill(data: dict[str, Any], y0: float, h: float, total_h: float) -> str:
    cols = data["prefill_cols"]
    rows = data["prefill_rows"]
    dual = any(r.get("q8") for r in rows)
    col_x = [582, 713, 844] if dual else [556, 696, 836]

    hdr_els = [
        f'<text x="298" y="{62 if dual else 64}" font-family="Google Sans" font-size="10.5" font-weight="700" fill="#8b8e9c" letter-spacing="1.0">{data["prefill_heading"]}</text>',
    ]
    for cx, label in zip(col_x, cols):
        pw = 98 if dual else 100
        px = cx - (94 if dual else 92)
        py = 40 if dual else 42
        hdr_els.append(f'<rect x="{px}" y="{py}" width="{pw}" height="32" rx="10" fill="{PREFILL_PILL_BG}"/>')
        hdr_els.append(f'<text x="{px + pw / 2:.1f}" y="{py + 20.5:.1f}" font-family="Google Sans" font-size="13" font-weight="700" fill="{PREFILL_HDR_COLOR}" text-anchor="middle">{label}</text>')

    row_els = []
    if dual:
        for i, r in enumerate(rows):
            y_top = 114 + i * 56
            y_bot = y_top + 19
            if i > 0:
                row_els.append(f'<line x1="298" y1="{y_top - 24}" x2="844" y2="{y_top - 24}" stroke="#2e303c" stroke-width="1"/>')
            row_els.append(f'<text x="298" y="{y_top + 7}" font-family="Google Sans" font-size="13.5" font-weight="500" fill="#c7cad6">{r["model"]}</text>')
            row_els.append(f'<text x="476" y="{y_top}" font-family="Google Sans" font-size="10.5" font-weight="700" fill="{PREFILL_HDR_COLOR}" text-anchor="end">bf16</text>')
            row_els.append(f'<text x="476" y="{y_bot}" font-family="Google Sans" font-size="10.5" font-weight="600" fill="#8b8e9c" text-anchor="end">q8</text>')
            q8_vals = r.get("q8") or [""] * len(col_x)
            for cx, vb, vq in zip(col_x, r["vals"], q8_vals):
                row_els.append(f'<text x="{cx}" y="{y_top}" font-family="Google Sans" font-size="19" font-weight="700" fill="#eceef5" text-anchor="end">{vb}</text>')
                if vq:
                    row_els.append(f'<text x="{cx}" y="{y_bot}" font-family="Google Sans" font-size="13.5" font-weight="500" fill="#9aa1b2" text-anchor="end">{vq}</text>')
    else:
        for i, r in enumerate(rows):
            y = 114 + i * 42
            if i > 0:
                row_els.append(f'<line x1="298" y1="{y - 26}" x2="844" y2="{y - 26}" stroke="#2e303c" stroke-width="1"/>')
            row_els.append(f'<text x="298" y="{y}" font-family="Google Sans" font-size="13.5" font-weight="500" fill="#c7cad6">{r["model"]}</text>')
            for cx, val in zip(col_x, r["vals"]):
                row_els.append(f'<text x="{cx}" y="{y + 1}" font-family="Google Sans" font-size="20.5" font-weight="700" fill="#eceef5" text-anchor="end">{val}</text>')

    word_y = _centered_baseline("prefill", 54, 700, (32 + (h - 38)) / 2.0)

    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{int(h)}" viewBox="0 0 {W} {int(h)}" role="img">
  <title>faf — Prefill throughput (16k / 32k / 128k warm RAM tok/s)</title>
  <defs>
    {_mono_gradient_xml("pre_mono", y0, y0 + h, total_h)}
    {_right_panel_defs("pre", *PREFILL_AMBIENT, C_BLUE, "0.28")}
  </defs>
  <rect x="0" y="0" width="{LW}" height="{int(h)}" rx="{RAD}" fill="url(#pre_mono)"/>
  <text x="{LW / 2:.1f}" y="32" font-family="Google Sans" font-size="10" font-weight="700" fill="{INK_PREFILL}" letter-spacing="1.4" text-anchor="middle">TOKENS / SEC</text>
  <text x="{LW / 2:.1f}" y="{word_y:.1f}" font-family="Google Sans" font-size="54" font-weight="700" fill="{INK_PREFILL}" letter-spacing="-1.8" text-anchor="middle">prefill</text>
  <text x="{LW / 2:.1f}" y="{int(h) - 38}" font-family="Google Sans" font-size="10.5" font-weight="600" fill="{INK_PREFILL}" text-anchor="middle" opacity="0.78">{data["prefill_note_left"]}</text>
  <text x="{LW / 2:.1f}" y="{int(h) - 24}" font-family="Google Sans" font-size="10.5" font-weight="600" fill="{INK_PREFILL}" text-anchor="middle" opacity="0.78">{data["prefill_note_right"]}</text>

  <rect x="{RX}" y="0" width="{RW}" height="{int(h)}" rx="{RAD}" fill="url(#pre_bg)"/>
  {chr(10).join("  " + e for e in hdr_els)}
  <line x1="298" y1="{82 if dual else 84}" x2="844" y2="{82 if dual else 84}" stroke="#363847" stroke-width="1"/>
  {chr(10).join("  " + e for e in row_els)}
  <text x="298" y="{int(h) - (15 if dual else 16)}" font-family="Google Sans" font-size="{10.0 if dual else 10.5}" font-weight="500" fill="#8b8e9c">{data["prefill_footer"]}</text>
  <rect x="{RX + 0.5}" y="0.5" width="{RW - 1}" height="{int(h) - 1}" rx="{RAD - 0.5}" fill="none" stroke="url(#pre_st)" stroke-width="1"/>
</svg>
'''


def _bake_to_paths(live_svg: Path, out_svg: Path, fonts_conf: Path) -> None:
    env = os.environ.copy()
    env["FONTCONFIG_FILE"] = str(fonts_conf)
    subprocess.check_call(
        ["rsvg-convert", "-f", "svg", str(live_svg), "-o", str(out_svg)],
        env=env,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate canonical faf README SVG banners.")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "docs", help="Output directory (default: docs/)")
    ap.add_argument("--data", type=Path, default=None, help="Optional JSON file overriding DEFAULT_DATA")
    ap.add_argument("--live-text", action="store_true", help="Skip baking <text> to <path> outlines")
    ap.add_argument("--preview", action="store_true", help="Write stacked preview.png on #0d1117")
    args = ap.parse_args()

    if not FONT_TTF.is_file():
        raise SystemExit(f"Missing vendored OFL font: {FONT_TTF}")

    data = json.loads(args.data.read_text()) if args.data else DEFAULT_DATA
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Dynamic vertical sizing so 5–7 model families work automatically without clipping
    h_hero = MIN_H
    h_dec = max(MIN_H, 120 + len(data["decode_rows"]) * 40)
    has_dual_pre = any(r.get("q8") for r in data["prefill_rows"])
    h_pre = max(MIN_H, (124 + len(data["prefill_rows"]) * 56) if has_dual_pre else (114 + len(data["prefill_rows"]) * 42))
    total_h = h_hero + STACK_GAP + h_dec + STACK_GAP + h_pre

    svgs = {
        "faf-hero.svg":    build_hero(0, h_hero, total_h),
        "faf-decode.svg":  build_decode(data, h_hero + STACK_GAP, h_dec, total_h),
        "faf-prefill.svg": build_prefill(data, h_hero + STACK_GAP + h_dec + STACK_GAP, h_pre, total_h),
    }

    with tempfile.TemporaryDirectory(prefix="faf_banners_") as td:
        tmp = Path(td)
        fonts_conf = tmp / "fonts.conf"
        fonts_conf.write_text(
            f'<?xml version="1.0"?>\n<!DOCTYPE fontconfig SYSTEM "fonts.dtd">\n'
            f'<fontconfig><dir>{FONT_DIR}</dir><cachedir>{tmp / "fc"}</cachedir></fontconfig>\n'
        )
        for fname, content in svgs.items():
            target = args.out_dir / fname
            if args.live_text:
                target.write_text(content)
            else:
                live = tmp / fname
                live.write_text(content)
                _bake_to_paths(live, target, fonts_conf)
            print(f"wrote {target} ({target.stat().st_size} bytes)")

        if args.preview:
            ims = []
            for fname in ("faf-hero.svg", "faf-decode.svg", "faf-prefill.svg"):
                pp = tmp / (fname + ".png")
                env = os.environ.copy()
                if args.live_text:
                    env["FONTCONFIG_FILE"] = str(fonts_conf)
                subprocess.check_call(
                    ["rsvg-convert", "-w", "1760", str(args.out_dir / fname), "-o", str(pp)],
                    env=env,
                )
                ims.append(Image.open(pp).convert("RGBA"))
            px, py, g = 48, 36, 20
            can = Image.new("RGBA", (ims[0].width + px * 2, sum(i.height for i in ims) + g * 2 + py * 2), (13, 17, 23, 255))
            y = py
            for im in ims:
                can.alpha_composite(im, (px, y))
                y += im.height + g
            prev_p = args.out_dir / "preview.png"
            can.convert("RGB").save(prev_p)
            print(f"wrote {prev_p}")


if __name__ == "__main__":
    main()
