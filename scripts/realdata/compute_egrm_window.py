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

from egrm import compute_diploid_egrm


def build_default_name(
    chrom: str,
    label: str,
    first_bp: int,
    last_bp: int,
    alim: float,
    kernel_prefix: str,
) -> str:
    tag = f"{int(first_bp)}_{int(last_bp)}"
    if math.isinf(float(alim)):
        time_tag = "full"
    else:
        time_tag = f"alim{int(float(alim))}"
    label_s = label.strip() if label.strip() != "" else "sub"
    return f"{kernel_prefix}_chr{chrom}_{label_s}_{tag}_{time_tag}.npz"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Compute one real-data eGRM window from a .trees file.")
    ap.add_argument("--tree", required=True, help="Input .trees path")
    ap.add_argument("--out_dir", required=True, help="Output directory")
    ap.add_argument("--chrom", default="5", help="Chromosome label used in output filename")
    ap.add_argument("--label", default="sub", help="Window label used in output filename")
    ap.add_argument("--first_bp", type=int, required=True, help="Window start bp")
    ap.add_argument("--last_bp", type=int, required=True, help="Window end bp")
    ap.add_argument("--alim", type=float, default=float("inf"), help="Upper time cutoff")
    ap.add_argument("--rlim", type=float, default=0.0, help="Lower time cutoff")
    ap.add_argument("--diploid_mode", choices=["pair", "individuals"], default="pair")
    ap.add_argument("--var", action="store_true", help="Request variance output")
    ap.add_argument("--save_hap", action="store_true")
    ap.add_argument("--kernel_prefix", default="K_egrm_relate", help="Filename prefix")
    ap.add_argument("--out_npz", default="", help="Explicit output path; overrides default naming")
    ap.add_argument("--overwrite", action="store_true")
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
                chrom=str(args.chrom),
                label=str(args.label),
                first_bp=args.first_bp,
                last_bp=args.last_bp,
                alim=float(args.alim),
                kernel_prefix=str(args.kernel_prefix),
            ),
        )

    if os.path.exists(out_npz) and not args.overwrite:
        print(f"[SKIP] exists: {out_npz}")
        return 0

    ts = tskit.load(args.tree)
    res = compute_diploid_egrm(
        ts=ts,
        alim=float(args.alim),
        rlim=float(args.rlim),
        diploid_mode=str(args.diploid_mode),
        want_var=bool(args.var),
        save_hap=bool(args.save_hap),
    )
    res["first_bp"] = int(args.first_bp)
    res["last_bp"] = int(args.last_bp)
    res["source"] = os.path.abspath(args.tree)
    np.savez_compressed(out_npz, **res)
    print(f"[DONE] wrote: {out_npz}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
