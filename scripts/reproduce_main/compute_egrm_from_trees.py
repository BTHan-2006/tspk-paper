#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
import tskit

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from egrm import compute_diploid_egrm, parse_times


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Compute diploid eGRM from a .trees file.")
    ap.add_argument("--tree", required=True, help="Input .trees path")
    ap.add_argument("--out_dir", required=True, help="Output directory")
    ap.add_argument("--prefix", required=True, help="Output file prefix")
    ap.add_argument(
        "--times",
        nargs="+",
        default=["inf"],
        help="alim cutoffs, e.g. 50 100 500 inf",
    )
    ap.add_argument("--rlim", type=float, default=0.0, help="Lower time bound")
    ap.add_argument(
        "--diploid_mode",
        choices=["pair", "individuals"],
        default="pair",
        help="How haplotypes are collapsed to diploids",
    )
    ap.add_argument("--var", action="store_true", help="Request variance output if supported")
    ap.add_argument("--save_hap", action="store_true", help="Also save haploid outputs")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    ts = tskit.load(args.tree)
    times = parse_times(args.times)

    print(f"[INFO] tree={os.path.abspath(args.tree)}")
    print(f"[INFO] hap_samples={ts.num_samples}, individuals={ts.num_individuals}")

    for alim in times:
        res = compute_diploid_egrm(
            ts=ts,
            alim=float(alim),
            rlim=float(args.rlim),
            diploid_mode=str(args.diploid_mode),
            want_var=bool(args.var),
            save_hap=bool(args.save_hap),
        )

        tag = "full" if math.isinf(float(alim)) else f"alim{int(float(alim))}"
        out_npz = os.path.join(args.out_dir, f"{args.prefix}.egrm.{tag}.npz")
        np.savez_compressed(out_npz, source=os.path.abspath(args.tree), **res)
        print(f"[DONE] wrote: {out_npz}  shape={res['K'].shape}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
