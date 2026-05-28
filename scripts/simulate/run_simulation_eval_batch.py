#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent


def run_cmd(cmd: Iterable[object]) -> None:
    cmd = [str(x) for x in cmd]
    print("[RUN] " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Batch evaluation wrapper for multiple simulation scenarios and seeds."
    )
    ap.add_argument("--out_root", default="Results/Sim_SS5x5_release")
    ap.add_argument(
        "--scenarios",
        nargs="+",
        default=["split100", "split200", "split500", "multiepoch"],
    )
    ap.add_argument(
        "--seeds",
        nargs="+",
        default=["2011", "2012", "2013", "2014", "2015"],
    )
    ap.add_argument("--min_mac", type=int, default=5)
    ap.add_argument("--ratio", type=float, default=0.20)
    ap.add_argument("--B", type=int, default=32)
    ap.add_argument(
        "--egrm_times",
        nargs="+",
        default=["50", "100", "200", "1000", "inf"],
    )
    ap.add_argument(
        "--tspk_tmax_list",
        nargs="+",
        default=["50", "100", "200", "1000", "inf"],
    )
    ap.add_argument("--include_grm_common_rare", action="store_true")
    ap.add_argument("--include_ld_pruned", action="store_true")
    ap.add_argument("--dim_main", type=int, default=10)
    ap.add_argument("--si_k", type=int, default=20)
    ap.add_argument("--knn_k", type=int, default=20)
    ap.add_argument("--max_pcs", type=int, default=20)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    out_root = os.path.abspath(args.out_root)
    summary_root = os.path.join(out_root, "eval_summary")
    os.makedirs(summary_root, exist_ok=True)

    merged_rows: List[dict] = []
    cols: List[str] = []

    for scenario in args.scenarios:
        for seed in args.seeds:
            base_dir = os.path.join(out_root, scenario, f"seed{seed}")
            if not os.path.isdir(base_dir):
                if args.strict:
                    raise RuntimeError(f"missing run directory: {base_dir}")
                print(f"[WARN] missing run directory, skipping: {base_dir}")
                continue

            run_cmd(
                [
                    sys.executable,
                    str(SCRIPT_DIR / "evaluate_simulation_run.py"),
                    "--base_dir",
                    base_dir,
                    "--scenario",
                    scenario,
                    "--seed",
                    str(seed),
                    "--min_mac",
                    args.min_mac,
                    "--ratio",
                    args.ratio,
                    "--B",
                    args.B,
                    "--egrm_times",
                    *args.egrm_times,
                    "--tspk_tmax_list",
                    *args.tspk_tmax_list,
                    "--dim_main",
                    args.dim_main,
                    "--si_k",
                    args.si_k,
                    "--knn_k",
                    args.knn_k,
                    "--max_pcs",
                    args.max_pcs,
                ]
                + (["--include_grm_common_rare"] if args.include_grm_common_rare else [])
                + (["--include_ld_pruned"] if args.include_ld_pruned else [])
                + (["--strict"] if args.strict else [])
                + (["--overwrite"] if args.overwrite else [])
            )

            in_csv = os.path.join(base_dir, "eval", "metrics_all.csv")
            if not os.path.exists(in_csv):
                if args.strict:
                    raise RuntimeError(f"missing evaluation output: {in_csv}")
                print(f"[WARN] missing evaluation output, skipping merge: {in_csv}")
                continue

            with open(in_csv, "r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames is None:
                    continue
                if not cols:
                    cols = list(reader.fieldnames)
                for row in reader:
                    merged_rows.append(dict(row))

    if len(merged_rows) == 0:
        raise RuntimeError(f"no evaluation rows collected under {out_root}")

    out_csv = os.path.join(summary_root, "metrics_all_runs.csv")
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in merged_rows:
            w.writerow({k: row.get(k, "") for k in cols})

    print(f"[DONE] wrote: {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
