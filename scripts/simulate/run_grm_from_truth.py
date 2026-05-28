#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

RELEASE_ROOT = Path(__file__).resolve().parents[2]
SRC = RELEASE_ROOT / "src"
LEGACY_EXPORT = RELEASE_ROOT / "scripts" / "simulate" / "_legacy" / "export_subset_vcf.py"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from grm import convert_plink_to_npz, detect_grm_mode

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Compute simulation GRMs from selected variant subsets.")
    ap.add_argument("--tree", required=True, help="Input truth .trees")
    ap.add_argument("--varset", required=True, help="Input variant_sets.npz")
    ap.add_argument("--base_dir", required=True, help="Base directory for this scenario/seed run")
    ap.add_argument("--plink2_bin", default="plink2")
    ap.add_argument("--chrom", default="1")
    ap.add_argument(
        "--subsets",
        nargs="+",
        default=["all01", "obss"],
        choices=["all01", "commons", "rares", "obss"],
        help="Variant subsets to export and convert into GRMs",
    )
    ap.add_argument("--ld_prune", action="store_true", help="Also compute LD-pruned observed-site GRM")
    ap.add_argument("--ld_win_kb", type=int, default=50)
    ap.add_argument("--ld_step", type=int, default=5)
    ap.add_argument("--ld_r2", type=float, default=0.1)
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def run_cmd(cmd) -> None:
    cmd = [str(x) for x in cmd]
    print("[RUN] " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def export_subset_vcf(tree: str, varset: str, subset: str, out_vcf: str, chrom: str) -> None:
    run_cmd(
        [
            sys.executable,
            str(LEGACY_EXPORT),
            "--tree",
            tree,
            "--varset",
            varset,
            "--subset",
            subset,
            "--out_vcf",
            out_vcf,
            "--chrom",
            chrom,
        ]
    )


def run_plink_grm(plink2_bin: str, grm_mode: str, vcf: str, prefix: str, extract: str = "") -> None:
    cmd = [plink2_bin, "--vcf", vcf, "--double-id"]
    if extract:
        cmd += ["--extract", extract]
    if grm_mode == "grm-bin":
        cmd += ["--make-grm-bin", "--out", prefix]
    else:
        cmd += ["--make-rel", "square", "gz", "--out", prefix]
    run_cmd(cmd)


def main() -> int:
    args = parse_args()
    base_dir = os.path.abspath(args.base_dir)
    vcf_dir = os.path.join(base_dir, "data", "vcf")
    matrix_dir = os.path.join(base_dir, "matrix", "grm")
    plink_dir = os.path.join(matrix_dir, "_plink")
    os.makedirs(vcf_dir, exist_ok=True)
    os.makedirs(matrix_dir, exist_ok=True)
    os.makedirs(plink_dir, exist_ok=True)

    grm_mode = detect_grm_mode(args.plink2_bin)

    subset_to_vcf = {
        "all01": os.path.join(vcf_dir, "all01.vcf"),
        "commons": os.path.join(vcf_dir, "commons.vcf"),
        "rares": os.path.join(vcf_dir, "rares.vcf"),
        "obss": os.path.join(vcf_dir, "obss.vcf"),
    }
    subset_to_out = {
        "all01": ("grm_all", os.path.join(matrix_dir, "K_grm_all.npz")),
        "commons": ("grm_common", os.path.join(matrix_dir, "K_grm_common.npz")),
        "rares": ("grm_rare", os.path.join(matrix_dir, "K_grm_rare.npz")),
        "obss": ("grm_obs", os.path.join(matrix_dir, "K_grm_obs.npz")),
    }

    for subset in args.subsets:
        out_vcf = subset_to_vcf[subset]
        if args.overwrite or not os.path.exists(out_vcf):
            export_subset_vcf(args.tree, args.varset, subset, out_vcf, args.chrom)

        prefix_tag, out_npz = subset_to_out[subset]
        if not os.path.exists(out_npz) or args.overwrite:
            plink_prefix = os.path.join(plink_dir, prefix_tag)
            run_plink_grm(args.plink2_bin, grm_mode, out_vcf, plink_prefix)
            convert_plink_to_npz(plink_prefix, out_npz)
            print(f"[DONE] wrote: {out_npz}")
        else:
            print(f"[SKIP] exists: {out_npz}")

    if args.ld_prune:
        obs_vcf = subset_to_vcf["obss"]
        if args.overwrite or not os.path.exists(obs_vcf):
            export_subset_vcf(args.tree, args.varset, "obss", obs_vcf, args.chrom)

        prune_prefix = os.path.join(plink_dir, "grm_obs_prune")
        prune_in = prune_prefix + ".prune.in"
        if args.overwrite or not os.path.exists(prune_in):
            run_cmd(
                [
                    args.plink2_bin,
                    "--vcf",
                    obs_vcf,
                    "--double-id",
                    "--indep-pairwise",
                    args.ld_win_kb,
                    args.ld_step,
                    args.ld_r2,
                    "--out",
                    prune_prefix,
                ]
            )

        out_npz = os.path.join(matrix_dir, "K_grm_obs_ldpruned.npz")
        if os.path.exists(out_npz) and not args.overwrite:
            print(f"[SKIP] exists: {out_npz}")
            return 0

        plink_prefix = os.path.join(plink_dir, "grm_obs_ldpruned")
        run_plink_grm(args.plink2_bin, grm_mode, obs_vcf, plink_prefix, extract=prune_in)
        convert_plink_to_npz(plink_prefix, out_npz)
        print(f"[DONE] wrote: {out_npz}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
