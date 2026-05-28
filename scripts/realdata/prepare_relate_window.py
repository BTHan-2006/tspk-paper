#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import tskit

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from arg_utils import rewrite_anc_inplace, rewrite_mut_inplace


def normalize_prefix(path: str) -> str:
    p = str(path)
    for suffix in [".lifted.trees", ".trees", ".anc.gz", ".anc", ".mut.gz", ".mut"]:
        if p.endswith(suffix):
            p = p[: -len(suffix)]
            break
    return p


def pick_existing(path1: str, path2: str) -> str:
    if os.path.exists(path1):
        return path1
    if os.path.exists(path2):
        return path2
    return ""


def run_and_log(cmd: list[str], log_path: str) -> None:
    print("[RUN] " + " ".join(cmd))
    print(f"[LOG] {log_path}")
    with open(log_path, "w", encoding="utf-8") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Prepare one real-data Relate window: extract subregion, reindex anc/mut, and convert to .trees."
    )
    ap.add_argument(
        "--input_prefix",
        required=True,
        help="Whole-chromosome Relate prefix (without suffix preferred)",
    )
    ap.add_argument("--out_root", required=True, help="Output root directory")
    ap.add_argument("--first_bp", type=int, required=True, help="Window start bp")
    ap.add_argument("--last_bp", type=int, required=True, help="Window end bp")
    ap.add_argument("--label", default="sub", help="Window label for logging only")
    ap.add_argument("--relate_extract_bin", default="RelateExtract")
    ap.add_argument("--relate_ff_bin", default="RelateFileFormats")
    ap.add_argument("--backup_suffix", default=".bak_before_reindex")
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()

    input_prefix = normalize_prefix(os.path.abspath(args.input_prefix))
    anc_in = pick_existing(input_prefix + ".anc", input_prefix + ".anc.gz")
    mut_in = pick_existing(input_prefix + ".mut", input_prefix + ".mut.gz")
    if anc_in == "" or mut_in == "":
        raise FileNotFoundError(
            f"Cannot find anc/mut for prefix {input_prefix}; "
            f"expected {input_prefix}.anc(.gz) and {input_prefix}.mut(.gz)"
        )

    base_name = os.path.basename(input_prefix)
    region_tag = f"sub_{int(args.first_bp)}_{int(args.last_bp)}"
    out_root = os.path.abspath(args.out_root)
    subset_dir = os.path.join(out_root, "subset")
    infer_dir = os.path.join(out_root, "infer_relate")
    log_dir = os.path.join(out_root, "logs")
    os.makedirs(subset_dir, exist_ok=True)
    os.makedirs(infer_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    subset_prefix = os.path.join(subset_dir, f"{base_name}__{region_tag}")
    tree_path = os.path.join(infer_dir, f"{base_name}__{region_tag}.trees")
    meta_path = os.path.join(subset_dir, f"{base_name}__{region_tag}.meta.txt")

    extract_log = os.path.join(log_dir, f"extract_{args.label}_{region_tag}.log")
    convert_log = os.path.join(log_dir, f"convert_{args.label}_{region_tag}.log")
    anc_subset = subset_prefix + ".anc"
    mut_subset = subset_prefix + ".mut"

    if (
        not args.overwrite
        and os.path.exists(anc_subset)
        and os.path.exists(mut_subset)
        and os.path.exists(tree_path)
    ):
        print(f"[SKIP] prepared window exists: {tree_path}")
        return 0

    if args.overwrite:
        for suffix in [
            ".anc",
            ".mut",
            ".dist",
            ".anc.gz",
            ".mut.gz",
            ".region.txt",
            ".meta.txt",
            ".trees",
        ]:
            p = subset_prefix + suffix
            if os.path.exists(p):
                os.remove(p)
        if os.path.exists(tree_path):
            os.remove(tree_path)

    if not (os.path.exists(anc_subset) and os.path.exists(mut_subset)):
        run_and_log(
            [
                str(args.relate_extract_bin),
                "--mode",
                "AncMutForSubregion",
                "--anc",
                anc_in,
                "--mut",
                mut_in,
                "--first_bp",
                str(int(args.first_bp)),
                "--last_bp",
                str(int(args.last_bp)),
                "-o",
                subset_prefix,
            ],
            extract_log,
        )
    else:
        print(f"[SKIP] extracted anc/mut exist: {subset_prefix}.anc/.mut")

    mut_stats = rewrite_mut_inplace(
        mut_subset,
        backup_suffix=str(args.backup_suffix),
        overwrite_backup=True,
    )
    anc_stats = rewrite_anc_inplace(
        anc_subset,
        mut_path=mut_subset,
        backup_suffix=str(args.backup_suffix),
        overwrite_backup=True,
    )
    print(
        "[INFO] mut reindexed:"
        f" variants={mut_stats[0]} old_range=[{mut_stats[1]},{mut_stats[2]}]"
    )
    print(
        "[INFO] anc reindexed:"
        f" trees={anc_stats[0]} first_old_idx={anc_stats[1]}"
        f" new_range=[{anc_stats[2]},{anc_stats[3]}] dropped_overflow={anc_stats[4]}"
    )

    tree_prefix = os.path.splitext(tree_path)[0]
    if not os.path.exists(tree_path):
        run_and_log(
            [
                str(args.relate_ff_bin),
                "--mode",
                "ConvertToTreeSequence",
                "-i",
                subset_prefix,
                "-o",
                tree_prefix,
            ],
            convert_log,
        )
    else:
        print(f"[SKIP] trees exists: {tree_path}")

    if not os.path.exists(tree_path):
        raise FileNotFoundError(f"Expected tree output missing: {tree_path}")

    ts = tskit.load(tree_path)
    with open(meta_path, "w", encoding="utf-8") as f:
        f.write(f"label={args.label}\n")
        f.write(f"input_prefix={input_prefix}\n")
        f.write(f"anc_in={anc_in}\n")
        f.write(f"mut_in={mut_in}\n")
        f.write(f"first_bp={int(args.first_bp)}\n")
        f.write(f"last_bp={int(args.last_bp)}\n")
        f.write(f"subset_prefix={subset_prefix}\n")
        f.write(f"tree_path={tree_path}\n")
        f.write(f"extract_log={extract_log}\n")
        f.write(f"convert_log={convert_log}\n")

    print(f"[DONE] trees={tree_path}")
    print(
        f"[INFO] num_samples={ts.num_samples}, num_trees={ts.num_trees}, "
        f"num_sites={ts.num_sites}, sequence_length={ts.sequence_length}"
    )
    print(f"[INFO] meta={meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
