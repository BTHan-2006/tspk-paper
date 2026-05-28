#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from grm import convert_plink_to_npz


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Convert PLINK GRM output to a unified .npz file.")
    ap.add_argument("--plink_prefix", required=True, help="PLINK output prefix")
    ap.add_argument("--out_npz", required=True, help="Output .npz path")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    out_path = convert_plink_to_npz(args.plink_prefix, args.out_npz)
    print(f"[DONE] wrote: {os.path.abspath(out_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
