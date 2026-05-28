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


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Compute TSPK from a .trees file.")
    ap.add_argument("--tree", required=True, help="Input .trees path")
    ap.add_argument("--out_npz", required=True, help="Output .npz path")
    ap.add_argument("--B", type=int, default=32, help="Number of time slices")
    ap.add_argument("--tmax", type=float, default=float("inf"), help="Fixed tmax or inf")
    ap.add_argument(
        "--tmax_mode",
        choices=["fixed", "full"],
        default="fixed",
        help="How to determine tmax",
    )
    ap.add_argument(
        "--tau_ratio",
        type=float,
        default=0.25,
        help="tau / tmax_eff",
    )
    ap.add_argument(
        "--weight_mode",
        choices=["invfreq_orig", "no_invfreq", "uniform_invfreq"],
        default="invfreq_orig",
        help="Cluster weighting mode",
    )
    ap.add_argument("--invfreq_beta", type=float, default=1.0)
    ap.add_argument("--invfreq_eps", type=float, default=1e-9)
    ap.add_argument(
        "--sample_mode",
        choices=["auto", "pair"],
        default="auto",
        help="How haplotypes are grouped into diploids",
    )
    ap.add_argument("--n_dip", type=int, default=None, help="Optional expected diploid count")
    ap.add_argument("--ridge", type=float, default=1e-4, help="Ridge added after normalization")
    ap.add_argument("--quiet", action="store_true", help="Disable progress prints")
    return ap.parse_args()


def main() -> int:
    args = parse_args()

    out_dir = os.path.dirname(os.path.abspath(args.out_npz))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    res = compute_tspk_from_path(
        ts_path=args.tree,
        B=int(args.B),
        tmax=float(args.tmax),
        tmax_mode=str(args.tmax_mode),
        tau_ratio=float(args.tau_ratio),
        weight_mode=str(args.weight_mode),
        invfreq_beta=float(args.invfreq_beta),
        invfreq_eps=float(args.invfreq_eps),
        sample_mode=str(args.sample_mode),
        n_dip=args.n_dip,
        ridge=float(args.ridge),
        verbose=0 if args.quiet else 1,
    )

    np.savez_compressed(args.out_npz, **res)
    print(f"[DONE] wrote: {os.path.abspath(args.out_npz)}")
    print(f"[INFO] K shape={res['K'].shape}, tmax_eff={res['tmax_eff']}, tau={res['tau']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
