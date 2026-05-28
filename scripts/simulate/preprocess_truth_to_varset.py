#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

RELEASE_ROOT = Path(__file__).resolve().parents[2]
LEGACY_PREPROC = RELEASE_ROOT / "scripts" / "simulate" / "_legacy" / "preprocess_Unified.py"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Preprocess one simulation truth .trees into variant_sets.npz.")
    ap.add_argument("--tree", required=True, help="Input truth .trees")
    ap.add_argument("--out_npz", required=True, help="Output variant_sets.npz")
    ap.add_argument("--ratio", type=float, default=0.20)
    ap.add_argument("--min_mac", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2025, help="Preprocess sampling seed")
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def run_cmd(cmd) -> None:
    cmd = [str(x) for x in cmd]
    print("[RUN] " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> int:
    args = parse_args()
    out_npz = os.path.abspath(args.out_npz)
    out_dir = os.path.dirname(out_npz)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    if os.path.exists(out_npz) and not args.overwrite:
        print(f"[SKIP] exists: {out_npz}")
        return 0

    run_cmd(
        [
            sys.executable,
            str(LEGACY_PREPROC),
            "--tree",
            args.tree,
            "--out",
            out_npz,
            "--ratio",
            args.ratio,
            "--min_mac",
            args.min_mac,
            "--seed",
            args.seed,
        ]
    )
    print(f"[DONE] wrote: {out_npz}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
