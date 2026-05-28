#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

RELEASE_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
REPRO_DIR = RELEASE_ROOT / "scripts" / "reproduce_main"


def ratio_tag(ratio: float) -> str:
    return f"r{int(round(float(ratio) * 100)):03d}"


def tmax_token(raw: str) -> str:
    s = str(raw).strip().lower()
    if s in {"inf", "infty", "infinite", "full", "all"}:
        return "inf"
    return s


def run_cmd(cmd) -> None:
    cmd = [str(x) for x in cmd]
    print("[RUN] " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run the main paper simulation pipeline for one scenario and one seed.")
    ap.add_argument("--scenario", choices=["split100", "split200", "split500", "multiepoch"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out_root", default="Results/Sim_SS5x5_release")
    ap.add_argument(
        "--steps",
        nargs="+",
        default=["all"],
        choices=["all", "truth", "varset", "labels", "grm", "relate", "egrm", "tspk"],
        help="Pipeline steps to run",
    )
    ap.add_argument("--ratio", type=float, default=0.20)
    ap.add_argument("--min_mac", type=int, default=5)
    ap.add_argument("--preseed", type=int, default=2025)
    ap.add_argument(
        "--egrm_times",
        nargs="+",
        default=["50", "100", "200", "1000", "inf"],
        help="eGRM alim cutoffs",
    )
    ap.add_argument(
        "--tspk_tmax_list",
        nargs="+",
        default=["50", "100", "200", "1000", "inf"],
        help="TSPK fixed tmax values",
    )
    ap.add_argument("--B", type=int, default=32)
    ap.add_argument("--ridge", type=float, default=1e-4)
    ap.add_argument("--sample_mode", choices=["auto", "pair"], default="auto")
    ap.add_argument("--egrm_diploid_mode", choices=["pair", "individuals"], default="individuals")
    ap.add_argument("--ld_prune_obs", action="store_true")
    ap.add_argument("--include_grm_common_rare", action="store_true")
    ap.add_argument("--plink2_bin", default="plink2")
    ap.add_argument("--relate_bin", default="Relate")
    ap.add_argument("--relate_ff_bin", default="RelateFileFormats")
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    steps = set(args.steps)
    if "all" in steps:
        steps = {"truth", "varset", "labels", "grm", "relate", "egrm", "tspk"}

    out_root = os.path.abspath(args.out_root)
    base_dir = os.path.join(out_root, args.scenario, f"seed{args.seed}")
    truth_trees = os.path.join(base_dir, "data", "truth", f"{args.scenario}_seed{args.seed}.trees")
    truth_labels = os.path.join(base_dir, "labels", "truth_labels.tsv")
    varset_npz = os.path.join(
        base_dir,
        "data",
        "varset",
        f"{args.scenario}_seed{args.seed}_r{args.ratio}_minmac{args.min_mac}_preseed{args.preseed}.npz",
    )
    rel_ratio_tag = ratio_tag(args.ratio)
    relate_out_dir = os.path.join(base_dir, "infer_relate")
    relate_out_name = f"{args.scenario}_obss_minmac{args.min_mac}_{rel_ratio_tag}_seed{args.seed}"
    lifted_trees = os.path.join(relate_out_dir, f"{relate_out_name}.lifted.trees")
    egrm_out_dir = os.path.join(base_dir, "matrix", "egrm_relate")
    egrm_prefix = f"{args.scenario}__relate__obss_minmac{args.min_mac}__{rel_ratio_tag}__seed{args.seed}"
    tspk_out_dir = os.path.join(base_dir, "matrix", "tspk_relate")

    if "truth" in steps:
        run_cmd(
            [
                sys.executable,
                str(SCRIPT_DIR / "generate_truth_from_scenario.py"),
                "--scenario",
                args.scenario,
                "--seed",
                args.seed,
                "--out_root",
                out_root,
            ]
            + (["--overwrite"] if args.overwrite else [])
        )

    if "varset" in steps:
        run_cmd(
            [
                sys.executable,
                str(SCRIPT_DIR / "preprocess_truth_to_varset.py"),
                "--tree",
                truth_trees,
                "--out_npz",
                varset_npz,
                "--ratio",
                args.ratio,
                "--min_mac",
                args.min_mac,
                "--seed",
                args.preseed,
            ]
            + (["--overwrite"] if args.overwrite else [])
        )

    if "labels" in steps:
        run_cmd(
            [
                sys.executable,
                str(SCRIPT_DIR / "prepare_truth_labels.py"),
                "--tree",
                truth_trees,
                "--out_tsv",
                truth_labels,
            ]
        )

    if "grm" in steps:
        subsets = ["all01", "obss"]
        if args.include_grm_common_rare:
            subsets = ["all01", "commons", "rares", "obss"]
        run_cmd(
            [
                sys.executable,
                str(SCRIPT_DIR / "run_grm_from_truth.py"),
                "--tree",
                truth_trees,
                "--varset",
                varset_npz,
                "--base_dir",
                base_dir,
                "--plink2_bin",
                args.plink2_bin,
                "--subsets",
                *subsets,
            ]
            + (["--ld_prune"] if args.ld_prune_obs else [])
            + (["--overwrite"] if args.overwrite else [])
        )

    if "relate" in steps:
        run_cmd(
            [
                sys.executable,
                str(SCRIPT_DIR / "run_relate_from_truth.py"),
                "--tree",
                truth_trees,
                "--varset",
                varset_npz,
                "--out_dir",
                relate_out_dir,
                "--out_name",
                relate_out_name,
                "--relate_bin",
                args.relate_bin,
                "--relate_ff_bin",
                args.relate_ff_bin,
                "--seed",
                args.seed,
                "--keep_intermediate",
            ]
            + (["--overwrite"] if args.overwrite else [])
        )

    if "egrm" in steps:
        run_cmd(
            [
                sys.executable,
                str(REPRO_DIR / "compute_egrm_from_trees.py"),
                "--tree",
                lifted_trees,
                "--out_dir",
                egrm_out_dir,
                "--prefix",
                egrm_prefix,
                "--times",
                *args.egrm_times,
                "--rlim",
                "0",
                "--diploid_mode",
                args.egrm_diploid_mode,
            ]
        )

    if "tspk" in steps:
        os.makedirs(tspk_out_dir, exist_ok=True)
        for raw_tmax in args.tspk_tmax_list:
            token = tmax_token(raw_tmax)
            out_npz = os.path.join(
                tspk_out_dir,
                f"K_tspk_relate__B{int(args.B)}__tmax{token}__seed{int(args.seed)}.npz",
            )
            cmd = [
                sys.executable,
                str(REPRO_DIR / "compute_tspk_from_trees.py"),
                "--tree",
                lifted_trees,
                "--out_npz",
                out_npz,
                "--B",
                args.B,
                "--tmax",
                str(raw_tmax),
                "--tmax_mode",
                "fixed",
                "--sample_mode",
                args.sample_mode,
                "--ridge",
                args.ridge,
            ]
            if args.overwrite and os.path.exists(out_npz):
                os.remove(out_npz)
            run_cmd(cmd)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
