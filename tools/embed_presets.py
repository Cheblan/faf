#!/usr/bin/env python3
"""Generate a C++ translation unit embedding uncensor presets into faf-server."""

from __future__ import annotations

import argparse
from pathlib import Path


def format_bytes(data: bytes) -> str:
    lines = []
    for i in range(0, len(data), 16):
        chunk = data[i : i + 16]
        lines.append("    " + ", ".join(f"0x{b:02x}" for b in chunk) + ",")
    return "\n".join(lines)


def ident(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--presets-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("presets", nargs="+")
    args = ap.parse_args()

    pdir = Path(args.presets_dir)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    parts = [
        '#include "serve/builtin_ablit_presets.hpp"',
        "",
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <string>",
        "",
        "namespace faf {",
        "namespace {",
        "",
    ]

    entries = []
    for name in args.presets:
        spec_bytes = (pdir / name / "uncensor_spec.json").read_bytes()
        dir_bytes = (pdir / name / "uncensor_direction.st").read_bytes()
        sym = ident(name)
        parts.append(f"alignas(8) const uint8_t kSpec_{sym}[] = {{")
        parts.append(format_bytes(spec_bytes))
        parts.append("};")
        parts.append(f"alignas(8) const uint8_t kDir_{sym}[] = {{")
        parts.append(format_bytes(dir_bytes))
        parts.append("};")
        parts.append("")
        entries.append((name, sym, len(spec_bytes), len(dir_bytes)))

    parts.append("const BuiltinAblitPreset kPresets[] = {")
    for name, sym, spec_len, dir_len in entries:
        parts.append(
            f'    {{"{name}", reinterpret_cast<const char *>(kSpec_{sym}), {spec_len}u, kDir_{sym}, {dir_len}u}},'
        )
    parts.append("};")
    parts.append("")
    parts.append("}  // namespace")
    parts.append("")
    parts.append("const BuiltinAblitPreset *find_builtin_ablit_preset(const std::string &preset_name) {")
    parts.append("    for (const auto &p : kPresets) {")
    parts.append("        if (preset_name == p.name) return &p;")
    parts.append("    }")
    parts.append("    return nullptr;")
    parts.append("}")
    parts.append("")
    parts.append("}  // namespace faf")
    parts.append("")

    out.write_text("\n".join(parts), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
