#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[2]
REPRO_MAIN = ROOT / "scripts" / "reproduce_main"


def ratio_tag(ratio: float) -> str:
    return f"r{int(round(float(ratio) * 100)):03d}"


def run_cmd(cmd: Iterable[object]) -> None:
    cmd = [str(x) for x in cmd]
    print("[RUN] " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Run the TSPK frequency-weight ablation on simulation Relate trees."
    )
    ap.add_argument("--main_root", default="Results/Sim_SS5x5_release")
    ap.add_argument("--out_root", default="Results/Supp_freq_weight")
    ap.add_argument(
        "--scenarios",
        nargs="+",
        default=["split100", "split500", "multiepoch"],
    )
    ap.add_argument(
        "--seeds",
        nargs="+",
        default=["2011", "2012", "2013", "2014", "2015"],
    )
    ap.add_argument(
        "--variants",
        nargs="+",
        default=["no_invfreq", "uniform_invfreq"],
        choices=["no_invfreq", "uniform_invfreq"],
    )
    ap.add_argument("--min_mac", type=int, default=5)
    ap.add_argument("--ratio", type=float, default=0.20)
    ap.add_argument("--B", type=int, default=32)
    ap.add_argument("--tmax", default="inf")
    ap.add_argument("--tmax_mode", choices=["fixed", "full"], default="fixed")
    ap.add_argument("--tau_ratio", type=float, default=0.25)
    ap.add_argument("--sample_mode", choices=["auto", "pair"], default="auto")
    ap.add_argument("--ridge", type=float, default=1e-4)
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    main_root = os.path.abspath(args.main_root)
    out_root = os.path.abspath(args.out_root)
    kernels_root = os.path.join(out_root, "kernels")
    logs_root = os.path.join(out_root, "logs")
    os.makedirs(kernels_root, exist_ok=True)
    os.makedirs(logs_root, exist_ok=True)

    rel_ratio_tag = ratio_tag(args.ratio)

    for scenario in args.scenarios:
        for seed in args.seeds:
            base_dir = os.path.join(main_root, scenario, f"seed{seed}")
            tree_path = os.path.join(
                base_dir,
                "infer_relate",
                f"{scenario}_obss_minmac{int(args.min_mac)}_{rel_ratio_tag}_seed{seed}.lifted.trees",
            )
            if not os.path.exists(tree_path):
                raw_tree = tree_path.replace(".lifted.trees", ".trees")
                if os.path.exists(raw_tree):
                    tree_path = raw_tree
                else:
                    print(f"[WARN] missing relate tree, skipping: {tree_path}")
                    continue

            for variant in args.variants:
                out_dir = os.path.join(kernels_root, scenario, f"seed{seed}", variant)
                os.makedirs(out_dir, exist_ok=True)
                out_npz = os.path.join(
                    out_dir,
                    f"K_tspk_relate__B{int(args.B)}__tmaxinf__seed{seed}.npz",
                )
                if os.path.exists(out_npz) and not args.overwrite:
                    print(f"[SKIP] exists: {out_npz}")
                    continue

                run_cmd(
                    [
                        sys.executable,
                        str(REPRO_MAIN / "compute_tspk_from_trees.py"),
                        "--tree",
                        tree_path,
                        "--out_npz",
                        out_npz,
                        "--B",
                        args.B,
                        "--tmax",
                        args.tmax,
                        "--tmax_mode",
                        args.tmax_mode,
                        "--tau_ratio",
                        args.tau_ratio,
                        "--weight_mode",
                        variant,
                        "--sample_mode",
                        args.sample_mode,
                        "--ridge",
                        args.ridge,
                    ]
                )

    print(f"[DONE] kernels under: {kernels_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
