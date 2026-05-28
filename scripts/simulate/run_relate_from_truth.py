#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

RELEASE_ROOT = Path(__file__).resolve().parents[2]
LEGACY_RELATE = RELEASE_ROOT / "scripts" / "simulate" / "_legacy" / "run_relate.py"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run Relate on one simulation truth .trees + variant_sets.npz pair.")
    ap.add_argument("--tree", required=True)
    ap.add_argument("--varset", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--out_name", required=True)
    ap.add_argument("--relate_bin", default="Relate")
    ap.add_argument("--relate_ff_bin", default="RelateFileFormats")
    ap.add_argument("--mut_rate", type=float, default=1.25e-8)
    ap.add_argument("--rec_rate", type=float, default=1e-8)
    ap.add_argument("--pop_size_hap", type=int, default=1000)
    ap.add_argument("--memory", type=float, default=10)
    ap.add_argument("--chrom", type=int, default=1)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--keep_intermediate", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def run_cmd(cmd) -> None:
    cmd = [str(x) for x in cmd]
    print("[RUN] " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def resolve_executable(name_or_path: str) -> str:
    raw = str(name_or_path).strip()
    if raw == "":
        raise FileNotFoundError("empty executable name/path")
    if os.path.isfile(raw):
        return os.path.abspath(raw)
    hit = shutil.which(raw)
    if hit:
        return os.path.abspath(hit)
    raise FileNotFoundError(
        f"Executable not found: {raw}. Provide an absolute path or ensure it is on PATH."
    )


def main() -> int:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    relate_bin = resolve_executable(args.relate_bin)
    relate_ff_bin = resolve_executable(args.relate_ff_bin)

    lifted_trees = os.path.join(os.path.abspath(args.out_dir), f"{args.out_name}.lifted.trees")
    if os.path.exists(lifted_trees) and not args.overwrite:
        print(f"[SKIP] exists: {lifted_trees}")
        return 0

    print(f"[INFO] Relate={relate_bin}")
    print(f"[INFO] RelateFileFormats={relate_ff_bin}")

    run_cmd(
        [
            sys.executable,
            str(LEGACY_RELATE),
            "--tree",
            args.tree,
            "--varset",
            args.varset,
            "--out_dir",
            args.out_dir,
            "--out_name",
            args.out_name,
            "--relate_bin",
            relate_bin,
            "--relate_ff_bin",
            relate_ff_bin,
            "--mut_rate",
            args.mut_rate,
            "--rec_rate",
            args.rec_rate,
            "--pop_size_hap",
            args.pop_size_hap,
            "--memory",
            args.memory,
            "--chrom",
            args.chrom,
            "--seed",
            args.seed,
            "--lift_metadata",
        ]
        + (["--keep_intermediate"] if args.keep_intermediate else [])
    )
    print(f"[DONE] wrote: {lifted_trees}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
