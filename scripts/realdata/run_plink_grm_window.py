#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from grm import build_grm_npz_name, build_region_tag, convert_plink_to_npz, detect_grm_mode


def run_cmd(cmd):
    cmd = [str(x) for x in cmd]
    print("[RUN] " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run PLINK GRM or LD-pruned GRM for one real-data window.")
    ap.add_argument("--bcf", required=True, help="Input BCF path")
    ap.add_argument("--out_dir", required=True, help="Output root directory")
    ap.add_argument("--chrom", required=True, help="Chromosome")
    ap.add_argument("--first_bp", type=int, required=True, help="Window start bp")
    ap.add_argument("--last_bp", type=int, required=True, help="Window end bp")
    ap.add_argument("--label", default="sub", help="Optional label for naming")
    ap.add_argument("--ld_pruned", action="store_true", help="Run LD-pruned GRM")
    ap.add_argument("--plink2_bin", default="plink2", help="plink2 executable")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--memory_mb", type=int, default=24000)
    ap.add_argument("--ld_win_kb", type=int, default=200)
    ap.add_argument("--ld_step", type=int, default=50)
    ap.add_argument("--ld_r2", type=float, default=0.2)
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    out_root = os.path.abspath(args.out_dir)
    plink_dir = os.path.join(out_root, "plink")
    matrix_dir = os.path.join(out_root, "matrix")
    os.makedirs(plink_dir, exist_ok=True)
    os.makedirs(matrix_dir, exist_ok=True)

    mode = detect_grm_mode(args.plink2_bin)
    chrom = str(args.chrom)

    common_args = [
        args.plink2_bin,
        "--bcf",
        args.bcf,
        "--double-id",
        "--allow-extra-chr",
        "--chr",
        chrom,
        "--snps-only",
        "just-acgt",
        "--max-alleles",
        "2",
        "--set-all-var-ids",
        "@:#[b37]$r,$a",
        "--threads",
        str(args.threads),
        "--memory",
        str(args.memory_mb),
    ]

    region_tag = build_region_tag(args.first_bp, args.last_bp)
    extra_region = ["--from-bp", str(args.first_bp), "--to-bp", str(args.last_bp)]

    npz_name = build_grm_npz_name(
        chrom=chrom,
        region_tag=region_tag,
        ld_pruned=bool(args.ld_pruned),
        label=str(args.label),
    )
    out_npz = os.path.join(matrix_dir, npz_name)
    if os.path.exists(out_npz) and not args.overwrite:
        print(f"[SKIP] exists: {out_npz}")
        return 0

    base_stem = os.path.splitext(npz_name)[0]
    plink_prefix = os.path.join(plink_dir, base_stem)

    if args.overwrite:
        for suffix in [
            ".grm.bin",
            ".grm.N.bin",
            ".grm.id",
            ".rel",
            ".rel.gz",
            ".rel.id",
            ".prune.in",
            ".prune.out",
            ".log",
        ]:
            p = plink_prefix + suffix
            if os.path.exists(p):
                os.remove(p)
        if os.path.exists(out_npz):
            os.remove(out_npz)

    plink_args = list(common_args) + list(extra_region)

    if args.ld_pruned:
        prune_prefix = plink_prefix + "__prune"
        run_cmd(
            plink_args
            + [
                "--indep-pairwise",
                str(args.ld_win_kb),
                str(args.ld_step),
                str(args.ld_r2),
                "--out",
                prune_prefix,
            ]
        )
        prune_in = prune_prefix + ".prune.in"
        if not os.path.exists(prune_in):
            raise RuntimeError(f"missing prune output: {prune_in}")
        plink_args += ["--extract", prune_in]

    if mode == "grm-bin":
        run_cmd(plink_args + ["--make-grm-bin", "--out", plink_prefix])
    else:
        run_cmd(plink_args + ["--make-rel", "square", "gz", "--out", plink_prefix])

    convert_plink_to_npz(plink_prefix, out_npz)
    print(f"[DONE] wrote: {out_npz}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
