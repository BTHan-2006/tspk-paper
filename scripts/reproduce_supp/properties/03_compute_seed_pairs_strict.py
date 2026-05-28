#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    def tqdm(x, **kwargs):
        return x

ROOT = Path(__file__).resolve().parents[3]
BRIDGE_DIR = Path(__file__).resolve().parent
if str(BRIDGE_DIR) not in sys.path:
    sys.path.append(str(BRIDGE_DIR))

from bridge_common import (  # type: ignore
    build_window_summaries,
    delta_lambda_from_base,
    ensure_dir,
    load_global_design,
    pair_base_arrays,
    theory_predictor_B,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Compute all strict pair-level quantities for one seed.")
    ap.add_argument(
        "--results_root",
        default="Results/Supp_properties_bridge",
    )
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--sample_mode", default="auto", choices=["auto", "pair"])
    ap.add_argument("--n_dip", type=int, default=None)
    ap.add_argument("--theory_epsilon", type=float, default=0.05)
    ap.add_argument("--overwrite", type=int, default=0)
    return ap.parse_args()


def read_windows_tsv(path: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with open(path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f, delimiter="\t")
        need = {"window_id", "idx0", "start", "end", "center", "infer_trees"}
        if r.fieldnames is None or (not need.issubset(set(r.fieldnames))):
            raise ValueError(f"windows.tsv missing required columns {sorted(need)}: {path}")
        for rec in r:
            rows.append(
                {
                    "window_id": str(rec["window_id"]),
                    "idx0": int(rec["idx0"]),
                    "start": int(rec["start"]),
                    "end": int(rec["end"]),
                    "center": float(rec["center"]),
                    "infer_trees": str(rec["infer_trees"]),
                }
            )
    rows.sort(key=lambda z: int(z["idx0"]))
    return rows


def offdiag_frobenius(A: np.ndarray, B: np.ndarray) -> float:
    Da = np.asarray(A, dtype=np.float64).copy()
    Db = np.asarray(B, dtype=np.float64).copy()
    np.fill_diagonal(Da, 0.0)
    np.fill_diagonal(Db, 0.0)
    return float(np.linalg.norm(Da - Db, ord="fro"))


def pair_key(a: str, b: str) -> Tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def main() -> int:
    args = parse_args()

    results_root = Path(args.results_root).resolve()
    seed_dir = results_root / f"seed{int(args.seed)}"
    meta_dir = seed_dir / "meta"
    windows_tsv = meta_dir / "windows.tsv"
    design_npz = meta_dir / "global_design.npz"

    if not windows_tsv.exists():
        raise FileNotFoundError(f"missing windows.tsv: {windows_tsv}")
    if not design_npz.exists():
        raise FileNotFoundError(f"missing global design: {design_npz}")

    out_dir = seed_dir / "analysis"
    ensure_dir(str(out_dir))
    out_csv = out_dir / "seed_pairs_strict.csv"

    if (not int(args.overwrite)) and out_csv.exists():
        print(f"[SKIP] exists: {out_csv}")
        return 0

    rows = read_windows_tsv(windows_tsv)
    n_win = len(rows)
    if n_win < 2:
        raise RuntimeError(f"need >=2 windows, got {n_win}")

    design = load_global_design(str(design_npz))
    t_grid = np.asarray(design["t_grid"], dtype=np.float64)
    q_stack = np.asarray(design["q_bins_stack"], dtype=np.float64)
    tau_ratios = np.asarray(design["tau_ratios"], dtype=np.float64)
    tau_values = np.asarray(design["tau_values"], dtype=np.float64)
    B = int(design["B"])

    if tau_ratios.size != 1:
        raise ValueError(f"expect one tau ratio, got {tau_ratios.size}")
    if q_stack.shape != (1, t_grid.size):
        raise ValueError(f"unexpected q_bins_stack shape: {q_stack.shape}")

    q_bins = np.asarray(q_stack[0], dtype=np.float64)
    tau_ratio = float(tau_ratios[0])
    tau_eff = float(tau_values[0])

    kernel_dir = seed_dir / "kernels" / "tau_ratio_0p25"
    if not kernel_dir.exists():
        raise FileNotFoundError(f"missing kernel dir: {kernel_dir}")

    K_raw_map: Dict[str, np.ndarray] = {}
    K_emp_map: Dict[str, np.ndarray] = {}
    infer_map: Dict[str, str] = {}
    start_map: Dict[str, int] = {}
    idx_map: Dict[str, int] = {}

    for rec in rows:
        wid = str(rec["window_id"])
        p = kernel_dir / f"{wid}.npz"
        if not p.exists():
            raise FileNotFoundError(f"missing kernel npz: {p}")
        with np.load(p, allow_pickle=True) as d:
            K_raw_map[wid] = np.asarray(d["K_raw"], dtype=np.float64)
            K_emp_map[wid] = np.asarray(d["K_emp"], dtype=np.float64)
        infer_map[wid] = str(rec["infer_trees"])
        start_map[wid] = int(rec["start"])
        idx_map[wid] = int(rec["idx0"])

    # Build strict summaries once per window.
    cache_map: Dict[str, Dict[str, object]] = {}
    for rec in tqdm(rows, desc=f"seed{args.seed} cache", dynamic_ncols=True):
        wid = str(rec["window_id"])
        ts_path = str(rec["infer_trees"])
        if not os.path.exists(ts_path):
            raise FileNotFoundError(f"missing infer window tree: {ts_path}")
        cache_map[wid] = build_window_summaries(
            ts_path=ts_path,
            t_grid=t_grid,
            sample_mode=str(args.sample_mode),
            n_dip=args.n_dip,
        )

    n_dip_set = sorted(set(int(cache_map[w]["n_dip"]) for w in cache_map))
    if len(n_dip_set) != 1:
        raise RuntimeError(f"inconsistent n_dip across windows: {n_dip_set}")
    n_dip = int(n_dip_set[0])

    # All windows have same kept length by construction.
    L_ref_set = sorted(set(int(rec["end"]) - int(rec["start"]) for rec in rows))
    if len(L_ref_set) != 1:
        raise RuntimeError(f"inconsistent window length set: {L_ref_set}")
    L_ref = float(L_ref_set[0])

    pair_list: List[Tuple[str, str]] = []
    for i in range(n_win):
        wi = str(rows[i]["window_id"])
        for j in range(i + 1, n_win):
            wj = str(rows[j]["window_id"])
            pair_list.append((wi, wj))

    out_rows: List[Dict[str, object]] = []
    for wi, wj in tqdm(pair_list, desc=f"seed{args.seed} pairs", dynamic_ncols=True):
        K_raw_i = K_raw_map[wi]
        K_raw_j = K_raw_map[wj]
        K_emp_i = K_emp_map[wi]
        K_emp_j = K_emp_map[wj]

        x_pre = offdiag_frobenius(K_raw_i, K_raw_j)
        y_post = offdiag_frobenius(K_emp_i, K_emp_j)

        A, C = pair_base_arrays(
            cache_i=cache_map[wi],
            cache_j=cache_map[wj],
            B=B,
            L_ref=L_ref,
        )
        delta2, delta, lam = delta_lambda_from_base(
            A=A,
            C=C,
            q_bins=q_bins,
            L_ref=L_ref,
        )
        Bij = theory_predictor_B(
            delta=float(delta),
            delta2=float(delta2),
            lam=float(lam),
            n_dip=int(n_dip),
            epsilon_theory=float(args.theory_epsilon),
        )

        out_rows.append(
            {
                "seed": int(args.seed),
                "tau_ratio": float(tau_ratio),
                "tau": float(tau_eff),
                "window_i": wi,
                "window_j": wj,
                "idx_i": int(idx_map[wi]),
                "idx_j": int(idx_map[wj]),
                "start_i": int(start_map[wi]),
                "start_j": int(start_map[wj]),
                "genomic_distance": int(abs(start_map[wj] - start_map[wi])),
                "x_pre_off_fro": float(x_pre),
                "y_post_off_fro": float(y_post),
                "Lambda_ij": float(lam),
                "delta_tilde_sq_ij": float(delta2),
                "delta_tilde_ij": float(delta),
                "B_ij": float(Bij),
                "n_dip": int(n_dip),
                "window_bp": int(L_ref),
                "theory_epsilon": float(args.theory_epsilon),
            }
        )

    out_rows.sort(
        key=lambda z: (
            int(z["idx_i"]),
            int(z["idx_j"]),
            str(z["window_i"]),
            str(z["window_j"]),
        )
    )

    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        cols = [
            "seed",
            "tau_ratio",
            "tau",
            "window_i",
            "window_j",
            "idx_i",
            "idx_j",
            "start_i",
            "start_j",
            "genomic_distance",
            "x_pre_off_fro",
            "y_post_off_fro",
            "Lambda_ij",
            "delta_tilde_sq_ij",
            "delta_tilde_ij",
            "B_ij",
            "n_dip",
            "window_bp",
            "theory_epsilon",
        ]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for rec in out_rows:
            w.writerow(rec)

    print(f"[DONE] seed={args.seed} windows={n_win} pairs={len(out_rows)} out={out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
