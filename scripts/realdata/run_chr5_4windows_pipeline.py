#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent


def run_cmd(cmd: Iterable[object]) -> None:
    cmd = [str(x) for x in cmd]
    print("[RUN] " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def normalize_prefix(path: str) -> str:
    p = str(path)
    for suffix in [".lifted.trees", ".trees", ".anc.gz", ".anc", ".mut.gz", ".mut"]:
        if p.endswith(suffix):
            p = p[: -len(suffix)]
            break
    return p


def read_windows(path: str) -> List[Tuple[str, str, str]]:
    out: List[Tuple[str, str, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f, delimiter="\t")
        req = {"label", "first_bp", "last_bp"}
        if r.fieldnames is None or any(x not in set(r.fieldnames) for x in req):
            raise RuntimeError(f"windows header must include {sorted(req)}")
        for rec in r:
            label = str(rec.get("label", "")).strip()
            first_bp = str(rec.get("first_bp", "")).strip()
            last_bp = str(rec.get("last_bp", "")).strip()
            if label == "" or first_bp == "" or last_bp == "":
                continue
            out.append((label, first_bp, last_bp))
    if len(out) != 4:
        raise RuntimeError(
            f"expected exactly 4 chr5 windows in {path}, got {len(out)}"
        )
    return out


def append_method_column(in_csv: str, out_rows: List[dict], method: str) -> None:
    with open(in_csv, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rr = dict(row)
            rr["method"] = method
            out_rows.append(rr)


def parse_args() -> argparse.Namespace:
    default_windows = ROOT / "metadata" / "windows" / "chr5_windows_4x5mb.tsv"
    default_labels = ROOT / "metadata" / "labels" / "1kgp_phase3_superpopulation.tsv"

    ap = argparse.ArgumentParser(
        description="Batch pipeline for the four chr5 windows: GRM, GRM_LD, eGRM, TSPK, and evaluation."
    )
    ap.add_argument("--windows_tsv", default=str(default_windows))
    ap.add_argument("--label_tsv", default=str(default_labels))
    ap.add_argument("--label_col", default="superpopulation")
    ap.add_argument("--out_root", required=True, help="Output root directory")
    ap.add_argument(
        "--methods",
        nargs="+",
        default=["grm", "grm_ld", "egrm", "tspk"],
        choices=["grm", "grm_ld", "egrm", "tspk"],
    )
    ap.add_argument("--skip_eval", action="store_true")

    ap.add_argument("--bcf", default="", help="Required when running grm or grm_ld")
    ap.add_argument("--plink2_bin", default="plink2")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--memory_mb", type=int, default=24000)
    ap.add_argument("--ld_win_kb", type=int, default=200)
    ap.add_argument("--ld_step", type=int, default=50)
    ap.add_argument("--ld_r2", type=float, default=0.2)

    ap.add_argument("--trees_dir", default="", help="Directory containing one .trees file per window")
    ap.add_argument(
        "--tree_template",
        default="1000GP_Phase3_mask_prene_chr{chrom}__sub_{first_bp}_{last_bp}.trees",
        help="Filename template inside trees_dir",
    )
    ap.add_argument(
        "--prepare_relate_windows",
        action="store_true",
        help="Prepare per-window .trees from a whole-chromosome Relate prefix before eGRM/TSPK",
    )
    ap.add_argument(
        "--relate_prefix",
        default="",
        help="Whole-chromosome Relate prefix used when --prepare_relate_windows is set",
    )
    ap.add_argument("--relate_extract_bin", default="RelateExtract")
    ap.add_argument("--relate_ff_bin", default="RelateFileFormats")

    ap.add_argument("--chrom", default="5")
    ap.add_argument("--egrm_alim", type=float, default=float("inf"))
    ap.add_argument("--egrm_rlim", type=float, default=0.0)
    ap.add_argument("--egrm_diploid_mode", choices=["pair", "individuals"], default="pair")

    ap.add_argument("--B", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tmax", type=float, default=float("inf"))
    ap.add_argument("--tmax_mode", choices=["fixed", "full"], default="fixed")
    ap.add_argument("--tau_ratio", type=float, default=0.25)
    ap.add_argument("--sample_mode", choices=["pair", "auto"], default="pair")
    ap.add_argument("--ridge", type=float, default=1e-4)

    ap.add_argument("--dim_main", type=int, default=10)
    ap.add_argument("--si_k", type=int, default=30)
    ap.add_argument("--knn_k", type=int, default=30)
    ap.add_argument("--max_pcs", type=int, default=20)
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    methods = set(args.methods)
    windows = read_windows(args.windows_tsv)

    needs_tree_methods = {"egrm", "tspk"} & methods

    if {"grm", "grm_ld"} & methods and args.bcf == "":
        raise RuntimeError("--bcf is required when running grm or grm_ld")
    if needs_tree_methods:
        if args.prepare_relate_windows:
            if args.relate_prefix == "":
                raise RuntimeError("--relate_prefix is required when --prepare_relate_windows is set")
        elif args.trees_dir == "":
            raise RuntimeError("--trees_dir is required when running egrm or tspk without --prepare_relate_windows")

    out_root = os.path.abspath(args.out_root)
    os.makedirs(out_root, exist_ok=True)

    grm_root = os.path.join(out_root, "grm")
    egrm_root = os.path.join(out_root, "egrm_relate")
    tspk_root = os.path.join(out_root, "tspk_relate")
    eval_root = os.path.join(out_root, "eval")
    os.makedirs(eval_root, exist_ok=True)

    prepared_tree_dir = os.path.join(out_root, "infer_relate")
    relate_base_name = os.path.basename(normalize_prefix(args.relate_prefix)) if args.relate_prefix else ""

    for label, first_bp, last_bp in windows:
        if "grm" in methods:
            run_cmd(
                [
                    sys.executable,
                    str(SCRIPT_DIR / "run_plink_grm_window.py"),
                    "--bcf",
                    args.bcf,
                    "--out_dir",
                    grm_root,
                    "--chrom",
                    args.chrom,
                    "--first_bp",
                    first_bp,
                    "--last_bp",
                    last_bp,
                    "--label",
                    label,
                    "--plink2_bin",
                    args.plink2_bin,
                    "--threads",
                    args.threads,
                    "--memory_mb",
                    args.memory_mb,
                ]
                + (["--overwrite"] if args.overwrite else [])
            )

        if "grm_ld" in methods:
            run_cmd(
                [
                    sys.executable,
                    str(SCRIPT_DIR / "run_plink_grm_window.py"),
                    "--bcf",
                    args.bcf,
                    "--out_dir",
                    grm_root,
                    "--chrom",
                    args.chrom,
                    "--first_bp",
                    first_bp,
                    "--last_bp",
                    last_bp,
                    "--label",
                    label,
                    "--ld_pruned",
                    "--plink2_bin",
                    args.plink2_bin,
                    "--threads",
                    args.threads,
                    "--memory_mb",
                    args.memory_mb,
                    "--ld_win_kb",
                    args.ld_win_kb,
                    "--ld_step",
                    args.ld_step,
                    "--ld_r2",
                    args.ld_r2,
                ]
                + (["--overwrite"] if args.overwrite else [])
            )

        tree_path = ""
        if needs_tree_methods:
            if args.prepare_relate_windows:
                run_cmd(
                    [
                        sys.executable,
                        str(SCRIPT_DIR / "prepare_relate_window.py"),
                        "--input_prefix",
                        args.relate_prefix,
                        "--out_root",
                        out_root,
                        "--first_bp",
                        first_bp,
                        "--last_bp",
                        last_bp,
                        "--label",
                        label,
                        "--relate_extract_bin",
                        args.relate_extract_bin,
                        "--relate_ff_bin",
                        args.relate_ff_bin,
                    ]
                    + (["--overwrite"] if args.overwrite else [])
                )
                tree_path = os.path.join(
                    prepared_tree_dir,
                    f"{relate_base_name}__sub_{first_bp}_{last_bp}.trees",
                )
            else:
                tree_path = os.path.join(
                    os.path.abspath(args.trees_dir),
                    args.tree_template.format(
                        chrom=str(args.chrom),
                        label=label,
                        first_bp=first_bp,
                        last_bp=last_bp,
                    ),
                )

        if "egrm" in methods:
            run_cmd(
                [
                    sys.executable,
                    str(SCRIPT_DIR / "compute_egrm_window.py"),
                    "--tree",
                    tree_path,
                    "--out_dir",
                    egrm_root,
                    "--chrom",
                    args.chrom,
                    "--label",
                    label,
                    "--first_bp",
                    first_bp,
                    "--last_bp",
                    last_bp,
                    "--alim",
                    args.egrm_alim,
                    "--rlim",
                    args.egrm_rlim,
                    "--diploid_mode",
                    args.egrm_diploid_mode,
                ]
                + (["--overwrite"] if args.overwrite else [])
            )

        if "tspk" in methods:
            run_cmd(
                [
                    sys.executable,
                    str(SCRIPT_DIR / "compute_tspk_window.py"),
                    "--tree",
                    tree_path,
                    "--out_dir",
                    tspk_root,
                    "--first_bp",
                    first_bp,
                    "--last_bp",
                    last_bp,
                    "--B",
                    args.B,
                    "--seed",
                    args.seed,
                    "--tmax",
                    args.tmax,
                    "--tmax_mode",
                    args.tmax_mode,
                    "--tau_ratio",
                    args.tau_ratio,
                    "--sample_mode",
                    args.sample_mode,
                    "--ridge",
                    args.ridge,
                ]
                + (["--overwrite"] if args.overwrite else [])
            )

    if args.skip_eval:
        print("[DONE] computation finished; evaluation skipped")
        return 0

    metric_csvs: List[Tuple[str, str]] = []

    if "grm" in methods:
        out_csv = os.path.join(eval_root, "metrics_grm.csv")
        run_cmd(
            [
                sys.executable,
                str(SCRIPT_DIR / "evaluate_windows_from_tsv.py"),
                "--windows_tsv",
                args.windows_tsv,
                "--matrix_dir",
                os.path.join(grm_root, "matrix"),
                "--filename_template",
                "K_grm_chr{chrom}_{label}_{first_bp}_{last_bp}.npz",
                "--chrom",
                args.chrom,
                "--label_tsv",
                args.label_tsv,
                "--label_col",
                args.label_col,
                "--out_csv",
                out_csv,
                "--dim_main",
                args.dim_main,
                "--si_k",
                args.si_k,
                "--knn_k",
                args.knn_k,
                "--max_pcs",
                args.max_pcs,
            ]
        )
        metric_csvs.append(("grm", out_csv))

    if "grm_ld" in methods:
        out_csv = os.path.join(eval_root, "metrics_grm_ld.csv")
        run_cmd(
            [
                sys.executable,
                str(SCRIPT_DIR / "evaluate_windows_from_tsv.py"),
                "--windows_tsv",
                args.windows_tsv,
                "--matrix_dir",
                os.path.join(grm_root, "matrix"),
                "--filename_template",
                "K_grm_chr{chrom}_{label}_{first_bp}_{last_bp}_ldpruned.npz",
                "--chrom",
                args.chrom,
                "--label_tsv",
                args.label_tsv,
                "--label_col",
                args.label_col,
                "--out_csv",
                out_csv,
                "--dim_main",
                args.dim_main,
                "--si_k",
                args.si_k,
                "--knn_k",
                args.knn_k,
                "--max_pcs",
                args.max_pcs,
            ]
        )
        metric_csvs.append(("grm_ld", out_csv))

    if "egrm" in methods:
        out_csv = os.path.join(eval_root, "metrics_egrm.csv")
        run_cmd(
            [
                sys.executable,
                str(SCRIPT_DIR / "evaluate_windows_from_tsv.py"),
                "--windows_tsv",
                args.windows_tsv,
                "--matrix_dir",
                egrm_root,
                "--filename_template",
                "K_egrm_relate_chr{chrom}_{label}_{first_bp}_{last_bp}_full.npz",
                "--chrom",
                args.chrom,
                "--label_tsv",
                args.label_tsv,
                "--label_col",
                args.label_col,
                "--out_csv",
                out_csv,
                "--dim_main",
                args.dim_main,
                "--si_k",
                args.si_k,
                "--knn_k",
                args.knn_k,
                "--max_pcs",
                args.max_pcs,
                "--assume_label_order",
            ]
        )
        metric_csvs.append(("egrm", out_csv))

    if "tspk" in methods:
        out_csv = os.path.join(eval_root, "metrics_tspk.csv")
        run_cmd(
            [
                sys.executable,
                str(SCRIPT_DIR / "evaluate_windows_from_tsv.py"),
                "--windows_tsv",
                args.windows_tsv,
                "--matrix_dir",
                tspk_root,
                "--filename_template",
                f"K_tspk_relate__sub_{{first_bp}}_{{last_bp}}__B{int(args.B)}__full__seed{int(args.seed)}.npz",
                "--chrom",
                args.chrom,
                "--label_tsv",
                args.label_tsv,
                "--label_col",
                args.label_col,
                "--out_csv",
                out_csv,
                "--dim_main",
                args.dim_main,
                "--si_k",
                args.si_k,
                "--knn_k",
                args.knn_k,
                "--max_pcs",
                args.max_pcs,
                "--assume_label_order",
            ]
        )
        metric_csvs.append(("tspk", out_csv))

    merged_rows: List[dict] = []
    for method, path in metric_csvs:
        append_method_column(path, merged_rows, method)

    merged_csv = os.path.join(eval_root, "metrics_all_methods.csv")
    cols = [
        "method",
        "label",
        "first_bp",
        "last_bp",
        "matrix_path",
        "matrix_key",
        "n_samples",
        "SI",
        "KNN",
        "EVR1",
        "EVR2",
    ]
    with open(merged_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in merged_rows:
            w.writerow({k: row.get(k, "") for k in cols})

    print(f"[DONE] merged metrics: {merged_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
