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

from arg_utils import rewrite_anc_inplace, rewrite_mut_inplace


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Reindex Relate .mut/.anc outputs in place.")
    ap.add_argument("--mut_path", default="", help="Path to .mut file")
    ap.add_argument("--anc_path", default="", help="Path to .anc file")
    ap.add_argument(
        "--backup_suffix",
        default=".bak_before_reindex",
        help="Suffix for backup files",
    )
    ap.add_argument(
        "--overwrite_backup",
        action="store_true",
        help="Overwrite existing backup files",
    )
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if args.mut_path == "" and args.anc_path == "":
        raise RuntimeError("provide at least one of --mut_path or --anc_path")

    if args.mut_path:
        stats = rewrite_mut_inplace(
            mut_path=args.mut_path,
            backup_suffix=args.backup_suffix,
            overwrite_backup=bool(args.overwrite_backup),
        )
        print(f"[DONE] reindexed mut: {os.path.abspath(args.mut_path)}")
        print(f"[INFO] variants={stats[0]}, old_snp_range=[{stats[1]},{stats[2]}]")

    if args.anc_path:
        stats = rewrite_anc_inplace(
            anc_path=args.anc_path,
            mut_path=args.mut_path,
            backup_suffix=args.backup_suffix,
            overwrite_backup=bool(args.overwrite_backup),
        )
        print(f"[DONE] reindexed anc: {os.path.abspath(args.anc_path)}")
        print(
            "[INFO] trees=%d, old_first_idx=%d, new_idx_range=[%d,%d], clipped=%d"
            % stats
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
