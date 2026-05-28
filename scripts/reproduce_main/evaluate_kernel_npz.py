#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import List, Optional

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
    if len(sample_ids) == 0:
        raise RuntimeError(f"empty label map after parsing: {path}")
    return sample_ids, np.asarray(labels, dtype=object)


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate one kernel .npz with PCA/SI/KNN.")
    ap.add_argument("--matrix_npz", required=True, help="Input kernel .npz")
    ap.add_argument("--label_tsv", required=True, help="TSV with sample_id and label column")
    ap.add_argument("--label_col", default="superpopulation", help="Label column name")
    ap.add_argument("--out_json", required=True, help="Output JSON summary")
    ap.add_argument("--out_npz", default="", help="Optional output .npz for PCA coordinates")
    ap.add_argument("--dim_main", type=int, default=10, help="Number of PCs used for SI/KNN")
    ap.add_argument("--si_k", type=int, default=30, help="SI neighborhood size")
    ap.add_argument("--knn_k", type=int, default=30, help="KNN neighborhood size")
    ap.add_argument("--max_pcs", type=int, default=20, help="Maximum PCs to compute")
    ap.add_argument(
        "--assume_label_order",
        action="store_true",
        help="Use label order directly when matrix file has no ids",
    )
    args = ap.parse_args()

    K, matrix_ids, matrix_key = load_kernel_npz(args.matrix_npz)
    label_ids, label_vals = load_label_map(args.label_tsv, args.label_col)

    if matrix_ids is None:
        if not args.assume_label_order:
            raise RuntimeError(
                "matrix file does not contain ids; pass --assume_label_order if label order matches matrix order"
            )
        labels = label_vals
    else:
        label_map = {sid: label_vals[i] for i, sid in enumerate(label_ids)}
        missing = [sid for sid in matrix_ids if sid not in label_map]
        if missing:
            raise RuntimeError(f"{len(missing)} matrix ids missing from label map; first={missing[:5]}")
        labels = np.asarray([label_map[sid] for sid in matrix_ids], dtype=object)

    res = evaluate_kernel(
        K=K,
        labels=labels,
        dim_main=int(args.dim_main),
        si_k=int(args.si_k),
        knn_k=int(args.knn_k),
        max_pcs=int(args.max_pcs),
    )

    out_dir = os.path.dirname(os.path.abspath(args.out_json))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    summary = {
        "matrix_npz": os.path.abspath(args.matrix_npz),
        "matrix_key": matrix_key,
        "n_samples": int(K.shape[0]),
        "label_tsv": os.path.abspath(args.label_tsv),
        "label_col": args.label_col,
        "dim_main": int(args.dim_main),
        "si_k": int(args.si_k),
        "knn_k": int(args.knn_k),
        "max_pcs": int(args.max_pcs),
        "SI": float(res["SI"]),
        "KNN": float(res["KNN"]),
        "EVR1": float(res["explained_variance_ratio"][0]) if res["explained_variance_ratio"].size >= 1 else float("nan"),
        "EVR2": float(res["explained_variance_ratio"][1]) if res["explained_variance_ratio"].size >= 2 else float("nan"),
    }

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    if args.out_npz:
        out_npz_dir = os.path.dirname(os.path.abspath(args.out_npz))
        if out_npz_dir:
            os.makedirs(out_npz_dir, exist_ok=True)
        np.savez_compressed(
            args.out_npz,
            coords=res["coords"],
            explained_variance_ratio=res["explained_variance_ratio"],
            labels=labels,
            matrix_npz=os.path.abspath(args.matrix_npz),
        )

    print(f"[DONE] wrote: {os.path.abspath(args.out_json)}")
    print(f"[INFO] SI={summary['SI']:.6f}, KNN={summary['KNN']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
