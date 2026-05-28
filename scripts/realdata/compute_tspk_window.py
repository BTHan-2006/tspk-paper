#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tspk import compute_tspk_from_path


def build_default_name(first_bp: int, last_bp: int, B: int, seed: int, kernel_prefix: str) -> str:
    return f"{kernel_prefix}__sub_{int(first_bp)}_{int(last_bp)}__B{int(B)}__full__seed{int(seed)}.npz"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Compute one real-data TSPK window from a .trees file.")
    ap.add_argument("--tree", required=True, help="Input .trees path")
    ap.add_argument("--out_dir", required=True, help="Output directory")
    ap.add_argument("--first_bp", type=int, required=True, help="Window start bp")
    ap.add_argument("--last_bp", type=int, required=True, help="Window end bp")
    ap.add_argument("--B", type=int, default=32, help="Number of time slices")
    ap.add_argument("--seed", type=int, default=0, help="Seed tag used in output filename")
    ap.add_argument("--tmax", type=float, default=float("inf"), help="Fixed tmax or inf")
    ap.add_argument("--tmax_mode", choices=["fixed", "full"], default="fixed")
    ap.add_argument("--tau_ratio", type=float, default=0.25, help="tau / tmax_eff")
    ap.add_argument("--sample_mode", choices=["pair", "auto"], default="pair")
    ap.add_argument("--ridge", type=float, default=1e-4)
    ap.add_argument("--kernel_prefix", default="K_tspk_relate", help="Filename prefix")
    ap.add_argument("--out_npz", default="", help="Explicit output path; overrides default naming")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if args.out_npz:
        out_npz = os.path.abspath(args.out_npz)
    else:
        out_npz = os.path.join(
            os.path.abspath(args.out_dir),
            build_default_name(
                first_bp=args.first_bp,
                last_bp=args.last_bp,
                B=args.B,
                seed=args.seed,
                kernel_prefix=args.kernel_prefix,
            ),
        )

    if os.path.exists(out_npz) and not args.overwrite:
        print(f"[SKIP] exists: {out_npz}")
        return 0

    res = compute_tspk_from_path(
        ts_path=args.tree,
        B=int(args.B),
        tmax=float(args.tmax),
        tmax_mode=str(args.tmax_mode),
        tau_ratio=float(args.tau_ratio),
        sample_mode=str(args.sample_mode),
        ridge=float(args.ridge),
        verbose=0 if args.quiet else 1,
    )
    res["first_bp"] = int(args.first_bp)
    res["last_bp"] = int(args.last_bp)

    np.savez_compressed(out_npz, **res)
    print(f"[DONE] wrote: {out_npz}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
