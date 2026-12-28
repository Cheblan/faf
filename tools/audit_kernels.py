#!/usr/bin/env python3
import argparse
import hashlib
import subprocess
import os
import sys
import re
import tempfile

def read_fatbin(bin_path):
    # Without an explicit output file llvm-objcopy rewrites the input executable.
    with tempfile.TemporaryDirectory() as scratch:
        fatbin_path = os.path.join(scratch, "fatbin.bin")
        cmd = ["llvm-objcopy", f"--dump-section=.hip_fatbin={fatbin_path}", bin_path,
               os.path.join(scratch, "copy")]
        subprocess.run(cmd, check=True)
        with open(fatbin_path, "rb") as f:
            return f.read()


def audit_binary(bin_path, max_spills=None, same_fatbin_as=None):
    print(f"Auditing kernels in: {bin_path}")
    with tempfile.TemporaryDirectory() as tmpdir:
        data = read_fatbin(bin_path)
        if same_fatbin_as is not None:
            if os.path.samefile(bin_path, same_fatbin_as):
                sys.exit("FAIL: candidate and baseline refer to the same file")
            reference = read_fatbin(same_fatbin_as)
            print(f".hip_fatbin SHA-256: {hashlib.sha256(data).hexdigest()}")
            if data != reference:
                sys.exit(f"FAIL: .hip_fatbin differs from {same_fatbin_as} "
                         f"({hashlib.sha256(reference).hexdigest()})")
            print(f"Identical .hip_fatbin ({len(data)} bytes) to {same_fatbin_as}")

        magic = b"__CLANG_OFFLOAD_BUNDLE__"
        offsets = []
        idx = 0
        while True:
            pos = data.find(magic, idx)
            if pos == -1:
                break
            offsets.append(pos)
            idx = pos + len(magic)
        if not offsets:
            sys.exit("FAIL: no Clang offload bundles in .hip_fatbin")
        offsets.append(len(data))

        all_kernels = {}
        total_kernels = 0
        spilled_kernels = []

        for i in range(len(offsets) - 1):
            chunk = data[offsets[i]:offsets[i+1]]
            b_path = os.path.join(tmpdir, f"b_{i}.bin")
            dev_path = os.path.join(tmpdir, f"dev_{i}.o")
            with open(b_path, "wb") as bf:
                bf.write(chunk)

            cmd_unbundle = [
                "clang-offload-bundler",
                "--type=o",
                "--unbundle",
                f"--input={b_path}",
                "--targets=hip-amdgcn-amd-amdhsa--gfx1151",
                f"--output={dev_path}"
            ]
            subprocess.run(cmd_unbundle, check=True)

            cmd_readelf = ["llvm-readelf", "--notes", dev_path]
            out = subprocess.check_output(cmd_readelf, text=True)
            kernels = re.split(r"^  - (?=\.)", out, flags=re.MULTILINE)[1:]
            if not kernels:
                sys.exit(f"FAIL: no gfx1151 kernel metadata in bundle {i}")
            for k in kernels:
                m_name = re.search(r"^(?:    )?\.name:[ \t]+([^\n]+)", k, flags=re.MULTILINE)
                vgpr = re.search(r"\.vgpr_count:\s+(\d+)", k)
                vgpr_spills = re.search(r"\.vgpr_spill_count:\s+(\d+)", k)
                sgpr_spills = re.search(r"\.sgpr_spill_count:\s+(\d+)", k)
                priv = re.search(r"\.private_segment_fixed_size:\s+(\d+)", k)
                if not (m_name and vgpr and vgpr_spills and sgpr_spills and priv):
                    sys.exit(f"FAIL: incomplete gfx1151 kernel metadata in bundle {i}")
                name = m_name.group(1).strip()
                v = int(vgpr.group(1))
                vs = int(vgpr_spills.group(1))
                ss = int(sgpr_spills.group(1))
                p = int(priv.group(1))
                total_kernels += 1

                cat = "other"
                if "attention" in name: cat = "attention"
                elif "linear_q4_experts" in name: cat = "moe_experts (q4/q5)"
                elif "grouped_wmma" in name: cat = "moe_grouped"
                elif "hc_down" in name: cat = "hc_down"
                elif "linear_q4_kernel" in name: cat = "linear_q4"
                elif "linear_q5_kernel" in name: cat = "linear_q5"
                elif "linear_q6_kernel" in name: cat = "linear_q6"
                elif "linear_q8_kernel" in name: cat = "linear_q8"
                elif "linear_wmma" in name: cat = "linear_wmma"
                elif "delta_rule" in name: cat = "gdn"
                elif "mtp" in name: cat = "mtp"

                if cat not in all_kernels:
                    all_kernels[cat] = {"count": 0, "spills": 0, "max_vgpr": 0, "min_vgpr": 999}
                st = all_kernels[cat]
                st["count"] += 1
                st["max_vgpr"] = max(st["max_vgpr"], v)
                st["min_vgpr"] = min(st["min_vgpr"], v)
                if vs or ss or p:
                    st["spills"] += 1
                    spilled_kernels.append((cat, name, v, vs, ss, p))

        print(f"\n=== COMPREHENSIVE KERNEL AUDIT REPORT ({total_kernels} KERNELS) ===")
        header = f"{'Module / Family':<25} | {'Kernels':>7} | {'Spills':>6} | {'VGPR Range':>12}"
        print(header)
        print("-" * len(header))
        for cat, st in sorted(all_kernels.items()):
            vgpr_str = f"{st['min_vgpr']}..{st['max_vgpr']}"
            print(f"{cat:<25} | {st['count']:>7} | {st['spills']:>6} | {vgpr_str:>12}")

        print("\n--- ALL REMAINING SPILLED KERNELS IN ENTIRE BINARY ---")
        if not spilled_kernels:
            print("NONE! 100% Zero Spills across all compiled kernels!")
        else:
            for cat, name, v, vs, ss, p in spilled_kernels:
                print(f"[{cat}] VGPR: {v:>3} | VGPR spills: {vs} | SGPR spills: {ss} | Private: {p:>3} B | {name[:75]}")

        if max_spills is not None and len(spilled_kernels) > max_spills:
            print(f"\nFAIL: found {len(spilled_kernels)} spilled kernels (max allowed: {max_spills})")
            sys.exit(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit compiled gfx1151 HIP kernels for VGPR usage and spills.")
    parser.add_argument("binary", nargs="?", default="/home/cheblan/faf/build/strix/faf-server",
                        help="Path to ELF binary containing .hip_fatbin")
    parser.add_argument("--max-spills", type=int, default=None,
                        help="Fail with exit code 1 if spilled kernel count exceeds this threshold")
    parser.add_argument("--same-fatbin-as", metavar="BASELINE",
                        help="Require identical .hip_fatbin bytes for host-only changes. "
                             "This does not verify kernel inputs, launches or outputs.")
    args = parser.parse_args()
    try:
        audit_binary(args.binary, max_spills=args.max_spills, same_fatbin_as=args.same_fatbin_as)
    except (OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"FAIL: {exc}")
