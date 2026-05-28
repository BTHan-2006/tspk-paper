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
            "Merge per-seed Properties bridge outputs, run bootstrap, and "
            "generate Figure 4A / Figure S1 style plots."
        )
    )
    ap.add_argument("--out_root", default="Results/Supp_properties_bridge")
    ap.add_argument(
        "--seeds",
        nargs="+",
        default=["2011", "2012", "2013", "2014", "2015"],
    )
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--bootstrap_seed", type=int, default=20260506)
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    out_root = os.path.abspath(args.out_root)

    run_cmd(
        [
            sys.executable,
            str(LEGACY_DIR / "04_merge_and_bootstrap.py"),
            "--results_root",
            out_root,
            "--seeds",
            *args.seeds,
            "--bootstrap",
            args.bootstrap,
            "--bootstrap_seed",
            args.bootstrap_seed,
            "--overwrite",
            int(args.overwrite),
        ]
    )
    run_cmd(
        [
            sys.executable,
            str(LEGACY_DIR / "05_plot_figure4a_s1.py"),
            "--results_root",
            out_root,
        ]
    )
    print(f"[DONE] merged bridge outputs under: {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
