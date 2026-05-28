#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

RELEASE_ROOT = Path(__file__).resolve().parents[2]
LEGACY_SIM = RELEASE_ROOT / "scripts" / "simulate" / "_legacy" / "Stepping_Stone_Unified.py"

SCENARIOS = {
    "split100": {
        "split_time": 100,
        "mig_rate": 0.01,
    },
    "split200": {
        "split_time": 200,
        "mig_rate": 0.01,
    },
    "split500": {
        "split_time": 500,
        "mig_rate": 0.01,
    },
    "multiepoch": {
        "split_time": 1500,
        "mig_change_times": [100, 400],
        "mig_epochs": [0.002, 0.05, 0.01],
    },
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate a stepping-stone truth tree sequence for one paper scenario.")
    ap.add_argument("--scenario", choices=sorted(SCENARIOS), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out_root", required=True, help="Root output directory for simulation runs")
    ap.add_argument("--nrow", type=int, default=5)
    ap.add_argument("--ncol", type=int, default=5)
    ap.add_argument("--n_dip", type=int, default=50)
    ap.add_argument("--ne_deme", type=int, default=500)
    ap.add_argument("--ne_ancestral", type=int, default=500)
    ap.add_argument("--seq_len", type=int, default=30000000)
    ap.add_argument("--mu", type=float, default=1.25e-8)
    ap.add_argument("--rec", type=float, default=1e-8)
    ap.add_argument("--model", choices=["dtwf", "hudson"], default="dtwf")
    ap.add_argument("--out_trees", default="", help="Optional explicit output path")
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def run_cmd(cmd) -> None:
    cmd = [str(x) for x in cmd]
    print("[RUN] " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def default_out_trees(out_root: str, scenario: str, seed: int) -> str:
    return os.path.join(
        os.path.abspath(out_root),
        scenario,
        f"seed{seed}",
        "data",
        "truth",
        f"{scenario}_seed{seed}.trees",
    )


def main() -> int:
    args = parse_args()
    out_trees = args.out_trees or default_out_trees(args.out_root, args.scenario, args.seed)
    out_trees = os.path.abspath(out_trees)

    out_dir = os.path.dirname(out_trees)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    if os.path.exists(out_trees) and not args.overwrite:
        print(f"[SKIP] exists: {out_trees}")
        return 0

    scenario = SCENARIOS[str(args.scenario)]
    cmd = [
        sys.executable,
        str(LEGACY_SIM),
        "--nrow",
        args.nrow,
        "--ncol",
        args.ncol,
        "--ne_deme",
        args.ne_deme,
        "--ne_ancestral",
        args.ne_ancestral,
        "--n_dip",
        args.n_dip,
        "--seq_len",
        args.seq_len,
        "--mu",
        args.mu,
        "--rec",
        args.rec,
        "--model",
        args.model,
        "--seed",
        args.seed,
        "--output",
        out_trees,
        "--split_time",
        scenario["split_time"],
    ]

    if "mig_rate" in scenario:
        cmd += ["--mig_rate", scenario["mig_rate"]]
    else:
        cmd += ["--mig_change_times", *scenario["mig_change_times"]]
        cmd += ["--mig_epochs", *scenario["mig_epochs"]]

    run_cmd(cmd)
    print(f"[DONE] wrote: {out_trees}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
