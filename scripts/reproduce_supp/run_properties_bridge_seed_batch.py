#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

RELEASE_ROOT = Path(__file__).resolve().parents[2]
LEGACY_DIR = RELEASE_ROOT / "scripts" / "reproduce_supp" / "properties"


def run_cmd(cmd) -> None:
    cmd = [str(x) for x in cmd]
    print("[RUN] " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Run the Properties bridge experiment for one or more seeds, "
            "using the in-repo bridge implementation and sourcing simulation "
            "inputs from the release-style Results/Sim_SS5x5_release layout."
        )
    )
    ap.add_argument("--main_root", default="Results/Sim_SS5x5_release")
    ap.add_argument("--out_root", default="Results/Supp_properties_bridge")
    ap.add_argument(
        "--scenario",
        choices=["split100", "split200", "split500", "multiepoch"],
        default="split100",
    )
    ap.add_argument(
        "--seeds",
        nargs="+",
        default=["2011", "2012", "2013", "2014", "2015"],
    )
    ap.add_argument("--min_mac", type=int, default=5)
    ap.add_argument("--ratio", type=float, default=0.20)
    ap.add_argument("--window_bp", type=int, default=5_000_000)
    ap.add_argument("--step_bp", type=int, default=2_500_000)
    ap.add_argument("--start_bp", type=int, default=0)
    ap.add_argument("--chrom_bp", type=int, default=30_000_000)
    ap.add_argument("--B", type=int, default=32)
    ap.add_argument("--tau_ratio", type=float, default=0.25)
    ap.add_argument("--theory_epsilon", type=float, default=0.05)
    ap.add_argument("--sample_mode", choices=["auto", "pair"], default="auto")
    ap.add_argument("--ridge", type=float, default=1e-4)
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    main_root = os.path.abspath(args.main_root)
    out_root = os.path.abspath(args.out_root)

    for seed in args.seeds:
        run_cmd(
            [
                sys.executable,
                str(LEGACY_DIR / "01_prepare_seed_windows_and_design.py"),
                "--results_root",
                out_root,
                "--sim_root",
                main_root,
                "--scenario",
                args.scenario,
                "--seed",
                seed,
                "--min_mac",
                args.min_mac,
                "--ratio",
                args.ratio,
                "--window_bp",
                args.window_bp,
                "--step_bp",
                args.step_bp,
                "--start_bp",
                args.start_bp,
                "--chrom_bp",
                args.chrom_bp,
                "--B",
                args.B,
                "--tau_ratio",
                args.tau_ratio,
                "--theory_epsilon",
                args.theory_epsilon,
                "--overwrite",
                int(args.overwrite),
            ]
        )
        run_cmd(
            [
                sys.executable,
                str(LEGACY_DIR / "02_compute_seed_window_kernels.py"),
                "--results_root",
                out_root,
                "--seed",
                seed,
                "--sample_mode",
                args.sample_mode,
                "--ridge",
                args.ridge,
                "--overwrite",
                int(args.overwrite),
            ]
        )
        run_cmd(
            [
                sys.executable,
                str(LEGACY_DIR / "03_compute_seed_pairs_strict.py"),
                "--results_root",
                out_root,
                "--seed",
                seed,
                "--sample_mode",
                args.sample_mode,
                "--theory_epsilon",
                args.theory_epsilon,
                "--overwrite",
                int(args.overwrite),
            ]
        )

    print(f"[DONE] per-seed bridge results under: {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
