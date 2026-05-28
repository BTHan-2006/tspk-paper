#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from metrics import evaluate_kernel

KERNEL_KEY_CANDIDATES = ["K", "K_dip", "K_tmrca", "K_all_dip", "K_grm", "K_egrm", "EK_dip"]
ID_KEY_CANDIDATES = ["ids", "sample_ids", "iid", "iids"]


def norm_text(x: object) -> str:
    if isinstance(x, (bytes, bytearray)):
        return x.decode("utf-8", errors="ignore").strip()
    return str(x).strip()


def parse_ids_array(arr: np.ndarray) -> Optional[List[str]]:
    a = np.asarray(arr, dtype=object)
    if a.ndim == 2 and a.shape[1] >= 2:
        return [norm_text(a[i, 1]) for i in range(a.shape[0])]
    if a.ndim == 1:
        out: List[str] = []
        for x in a:
            if isinstance(x, (tuple, list, np.ndarray)) and len(x) >= 2:
                out.append(norm_text(x[1]))
            else:
                out.append(norm_text(x))
        return out
    return None


def load_kernel_npz(path: str):
    with np.load(path, allow_pickle=True) as d:
        mkey = ""
        for k in KERNEL_KEY_CANDIDATES:
            if k in d.files:
                mkey = k
                break
        if mkey == "":
            raise RuntimeError(f"no kernel key in {path}; keys={list(d.files)}")
        K = np.asarray(d[mkey], dtype=np.float64)
        ids = None
        for k in ID_KEY_CANDIDATES:
            if k in d.files:
                ids = parse_ids_array(np.asarray(d[k], dtype=object))
                if ids is not None:
                    break
    if K.ndim != 2 or K.shape[0] != K.shape[1]:
        raise RuntimeError(f"non-square matrix in {path}: {K.shape}")
    return K, ids, mkey


def read_windows(path: str) -> List[Tuple[str, str, str]]:
    out: List[Tuple[str, str, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f, delimiter="\t")
        req = {"label", "first_bp", "last_bp"}
        if r.fieldnames is None or any(x not in set(r.fieldnames) for x in req):
            raise RuntimeError(f"windows header must include {sorted(req)}")
        for rec in r:
            label = norm_text(rec.get("label", ""))
            first_bp = norm_text(rec.get("first_bp", ""))
            last_bp = norm_text(rec.get("last_bp", ""))
            if label == "" or first_bp == "" or last_bp == "":
                continue
            out.append((label, first_bp, last_bp))
    return out


def load_label_map(path: str, label_col: str):
    sample_ids = []
    labels = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if reader.fieldnames is None:
            raise RuntimeError(f"empty label map: {path}")
        required = {"sample_id", label_col}
        if any(x not in set(reader.fieldnames) for x in required):
            raise RuntimeError(f"label map must include columns {sorted(required)}")
        for rec in reader:
            sid = norm_text(rec.get("sample_id", ""))
            lab = norm_text(rec.get(label_col, ""))
            if sid == "":
                continue
            sample_ids.append(sid)
            labels.append(lab)
    return sample_ids, np.asarray(labels, dtype=object)


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate multiple real-data windows with PCA/SI/KNN.")
    ap.add_argument("--windows_tsv", required=True)
    ap.add_argument("--matrix_dir", required=True)
    ap.add_argument(
        "--filename_template",
        required=True,
        help="Filename template, e.g. K_grm_chr{chrom}_sub_{first_bp}_{last_bp}.npz",
    )
    ap.add_argument("--chrom", default="5", help="Chromosome placeholder used in filename template")
    ap.add_argument("--label_tsv", required=True)
    ap.add_argument("--label_col", default="superpopulation")
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--dim_main", type=int, default=10)
    ap.add_argument("--si_k", type=int, default=30)
    ap.add_argument("--knn_k", type=int, default=30)
    ap.add_argument("--max_pcs", type=int, default=20)
    ap.add_argument("--assume_label_order", action="store_true")
    args = ap.parse_args()

    windows = read_windows(args.windows_tsv)
    label_ids, label_vals = load_label_map(args.label_tsv, args.label_col)
    label_map = {sid: label_vals[i] for i, sid in enumerate(label_ids)}
    matrix_dir = os.path.abspath(args.matrix_dir)

    rows = []
    for label, first_bp, last_bp in windows:
        fname = args.filename_template.format(
            chrom=str(args.chrom),
            label=label,
            first_bp=first_bp,
            last_bp=last_bp,
        )
        matrix_path = os.path.join(matrix_dir, fname)
        K, matrix_ids, matrix_key = load_kernel_npz(matrix_path)

        if matrix_ids is None:
            if not args.assume_label_order:
                raise RuntimeError(
                    f"matrix has no ids: {matrix_path}; pass --assume_label_order if order matches label TSV"
                )
            labels = label_vals
        else:
            missing = [sid for sid in matrix_ids if sid not in label_map]
            if missing:
                raise RuntimeError(f"{len(missing)} ids missing from label map in {matrix_path}")
            labels = np.asarray([label_map[sid] for sid in matrix_ids], dtype=object)

        res = evaluate_kernel(
            K=K,
            labels=labels,
            dim_main=int(args.dim_main),
            si_k=int(args.si_k),
            knn_k=int(args.knn_k),
            max_pcs=int(args.max_pcs),
        )

        evr = res["explained_variance_ratio"]
        rows.append(
            {
                "label": label,
                "first_bp": first_bp,
                "last_bp": last_bp,
                "matrix_path": matrix_path,
                "matrix_key": matrix_key,
                "n_samples": int(K.shape[0]),
                "SI": float(res["SI"]),
                "KNN": float(res["KNN"]),
                "EVR1": float(evr[0]) if evr.size >= 1 else float("nan"),
                "EVR2": float(evr[1]) if evr.size >= 2 else float("nan"),
            }
        )
        print(f"[DONE] {label}: SI={rows[-1]['SI']:.6f} KNN={rows[-1]['KNN']:.6f}")

    out_dir = os.path.dirname(os.path.abspath(args.out_csv))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    cols = ["label", "first_bp", "last_bp", "matrix_path", "matrix_key", "n_samples", "SI", "KNN", "EVR1", "EVR2"]
    with open(args.out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow(row)

    print(f"[DONE] wrote: {os.path.abspath(args.out_csv)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
