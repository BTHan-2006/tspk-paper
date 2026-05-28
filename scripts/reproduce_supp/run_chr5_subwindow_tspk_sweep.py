#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = ROOT / "scripts" / "realdata"
REPRO_DIR = ROOT / "scripts" / "reproduce_main"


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
    if len(out) != 10:
        raise RuntimeError(f"expected exactly 10 chr5 subwindows in {path}, got {len(out)}")
    return out


def read_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_args() -> argparse.Namespace:
    default_windows = ROOT / "metadata" / "windows" / "chr5_windows_10x0p5mb.tsv"
    default_labels = ROOT / "metadata" / "labels" / "1kgp_phase3_superpopulation.tsv"

    ap = argparse.ArgumentParser(
        description="Run TSPK on each 0.5 Mb subwindow inside chr5 1-5 Mb and evaluate SI/KNN."
    )
    ap.add_argument("--windows_tsv", default=str(default_windows))
    ap.add_argument("--label_tsv", default=str(default_labels))
    ap.add_argument("--label_col", default="superpopulation")
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--trees_dir", default="", help="Directory containing one .trees file per window")
    ap.add_argument(
        "--tree_template",
        default="1000GP_Phase3_mask_prene_chr{chrom}__sub_{first_bp}_{last_bp}.trees",
        help="Filename template inside trees_dir",
    )
    ap.add_argument(
        "--prepare_relate_windows",
        action="store_true",
        help="Prepare per-window .trees from a whole-chromosome Relate prefix",
    )
    ap.add_argument("--relate_prefix", default="")
    ap.add_argument("--relate_extract_bin", default="RelateExtract")
    ap.add_argument("--relate_ff_bin", default="RelateFileFormats")
    ap.add_argument("--chrom", default="5")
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
    windows = read_windows(args.windows_tsv)
    out_root = os.path.abspath(args.out_root)
    os.makedirs(out_root, exist_ok=True)
    tree_root = os.path.join(out_root, "infer_relate")
    matrix_root = os.path.join(out_root, "matrix", "tspk_relate")
    eval_root = os.path.join(out_root, "eval")
    json_root = os.path.join(eval_root, "json")
    os.makedirs(matrix_root, exist_ok=True)
    os.makedirs(json_root, exist_ok=True)

    if args.prepare_relate_windows:
        if args.relate_prefix == "":
            raise RuntimeError("--relate_prefix is required when --prepare_relate_windows is set")
        relate_base_name = os.path.basename(normalize_prefix(args.relate_prefix))
    else:
        if args.trees_dir == "":
            raise RuntimeError("--trees_dir is required unless --prepare_relate_windows is set")
        relate_base_name = ""

    rows: List[dict] = []
    for label, first_bp, last_bp in windows:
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
            tree_path = os.path.join(tree_root, f"{relate_base_name}__sub_{first_bp}_{last_bp}.trees")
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

        out_npz = os.path.join(
            matrix_root,
            f"K_tspk_relate__sub_{first_bp}_{last_bp}__B{int(args.B)}__full__seed{int(args.seed)}.npz",
        )
        run_cmd(
            [
                sys.executable,
                str(SCRIPT_DIR / "compute_tspk_window.py"),
                "--tree",
                tree_path,
                "--out_dir",
                matrix_root,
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
                "--out_npz",
                out_npz,
            ]
            + (["--overwrite"] if args.overwrite else [])
        )

        out_json = os.path.join(json_root, f"{label}.json")
        run_cmd(
            [
                sys.executable,
                str(REPRO_DIR / "evaluate_kernel_npz.py"),
                "--matrix_npz",
                out_npz,
                "--label_tsv",
                args.label_tsv,
                "--label_col",
                args.label_col,
                "--out_json",
                out_json,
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
        res = read_json(out_json)
        rows.append(
            {
                "label": label,
                "window_id": label,
                "first_bp": int(first_bp),
                "last_bp": int(last_bp),
                "SI_global5_dim10_k30": float(res["SI"]),
                "KNN_global5_dim10_k30": float(res["KNN"]),
                "EVR1": float(res["EVR1"]),
                "EVR2": float(res["EVR2"]),
                "dim_main": int(args.dim_main),
                "si_k": int(args.si_k),
                "knn_k": int(args.knn_k),
                "matrix_npz": res["matrix_npz"],
            }
        )

    out_csv = os.path.join(eval_root, "chr5_1-5MB_per0.5MB_TSPK.csv")
    cols = [
        "label",
        "window_id",
        "first_bp",
        "last_bp",
        "SI_global5_dim10_k30",
        "KNN_global5_dim10_k30",
        "EVR1",
        "EVR2",
        "dim_main",
        "si_k",
        "knn_k",
        "matrix_npz",
    ]
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow(row)

    print(f"[DONE] wrote: {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
