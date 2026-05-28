#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List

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
    corr_stats,
    ensure_dir,
    ols_with_intercept,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Merge all seeds and run seed-cluster bootstrap.")
    ap.add_argument(
        "--results_root",
        default="Results/Supp_properties_bridge",
    )
    ap.add_argument("--seeds", nargs="*", type=int, default=[2011, 2012, 2013, 2014, 2015])
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--bootstrap_seed", type=int, default=20260506)
    ap.add_argument("--overwrite", type=int, default=0)
    return ap.parse_args()


def read_seed_pairs(path: Path) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    with open(path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for rec in r:
            out.append(
                {
                    "seed": int(rec["seed"]),
                    "window_i": str(rec["window_i"]),
                    "window_j": str(rec["window_j"]),
                    "idx_i": int(rec["idx_i"]),
                    "idx_j": int(rec["idx_j"]),
                    "start_i": int(rec["start_i"]),
                    "start_j": int(rec["start_j"]),
                    "genomic_distance": float(rec["genomic_distance"]),
                    "x_pre_off_fro": float(rec["x_pre_off_fro"]),
                    "y_post_off_fro": float(rec["y_post_off_fro"]),
                    "Lambda_ij": float(rec["Lambda_ij"]),
                    "delta_tilde_sq_ij": float(rec["delta_tilde_sq_ij"]),
                    "delta_tilde_ij": float(rec["delta_tilde_ij"]),
                    "B_ij": float(rec["B_ij"]),
                    "tau_ratio": float(rec["tau_ratio"]),
                    "tau": float(rec["tau"]),
                    "n_dip": int(rec["n_dip"]),
                    "window_bp": int(rec["window_bp"]),
                    "theory_epsilon": float(rec["theory_epsilon"]),
                }
            )
    return out


def ci95(x: np.ndarray) -> tuple[float, float]:
    v = np.asarray(x, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan")
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def summary_assoc(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    alpha, beta, r2 = ols_with_intercept(x, y)
    pear, spear = corr_stats(x, y)
    return {
        "alpha": float(alpha),
        "beta": float(beta),
        "r2": float(r2),
        "pearson": float(pear),
        "spearman": float(spear),
    }


def main() -> int:
    args = parse_args()

    results_root = Path(args.results_root).resolve()
    out_analysis = results_root / "analysis"
    ensure_dir(str(out_analysis))

    out_all = out_analysis / "all_pairs_225.csv"
    out_boot = out_analysis / "bootstrap_seed_cluster_B1000.csv"
    out_stats = out_analysis / "bridge_main_stats.csv"
    out_s1 = out_analysis / "mechanism_s1_stats.csv"

    if (
        (not int(args.overwrite))
        and out_all.exists()
        and out_boot.exists()
        and out_stats.exists()
        and out_s1.exists()
    ):
        print("[SKIP] merged outputs already exist")
        print(f"[INFO] {out_all}")
        print(f"[INFO] {out_stats}")
        return 0

    all_rows: List[Dict[str, object]] = []
    for seed in args.seeds:
        p = results_root / f"seed{int(seed)}" / "analysis" / "seed_pairs_strict.csv"
        if not p.exists():
            raise FileNotFoundError(f"missing per-seed pair file: {p}")
        rows = read_seed_pairs(p)
        if len(rows) == 0:
            raise RuntimeError(f"empty per-seed pair file: {p}")
        all_rows.extend(rows)

    all_rows.sort(
        key=lambda z: (
            int(z["seed"]),
            int(z["idx_i"]),
            int(z["idx_j"]),
            str(z["window_i"]),
            str(z["window_j"]),
        )
    )

    with open(out_all, "w", encoding="utf-8", newline="") as f:
        cols = [
            "seed",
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
            "tau_ratio",
            "tau",
            "n_dip",
            "window_bp",
            "theory_epsilon",
        ]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for rec in all_rows:
            w.writerow(rec)

    x = np.asarray([float(r["x_pre_off_fro"]) for r in all_rows], dtype=np.float64)
    y = np.asarray([float(r["y_post_off_fro"]) for r in all_rows], dtype=np.float64)

    main_stat = summary_assoc(x, y)

    # seed-cluster bootstrap
    seed_ids = np.asarray(sorted(set(int(r["seed"]) for r in all_rows)), dtype=np.int64)
    if seed_ids.size <= 1:
        raise RuntimeError("need >=2 unique seeds for cluster bootstrap")

    by_seed: Dict[int, np.ndarray] = {}
    seed_col = np.asarray([int(r["seed"]) for r in all_rows], dtype=np.int64)
    for s in seed_ids.tolist():
        by_seed[int(s)] = np.where(seed_col == int(s))[0]

    rng = np.random.default_rng(int(args.bootstrap_seed))
    boot_rows: List[Dict[str, object]] = []

    for b in tqdm(range(int(args.bootstrap)), desc="cluster bootstrap", dynamic_ncols=True):
        draw = rng.choice(seed_ids, size=seed_ids.size, replace=True)
        idx_parts = [by_seed[int(s)] for s in draw.tolist()]
        bs_idx = np.concatenate(idx_parts, axis=0)

        xb = x[bs_idx]
        yb = y[bs_idx]
        s = summary_assoc(xb, yb)
        boot_rows.append(
            {
                "bootstrap_id": int(b + 1),
                "alpha": float(s["alpha"]),
                "beta": float(s["beta"]),
                "r2": float(s["r2"]),
                "pearson": float(s["pearson"]),
                "spearman": float(s["spearman"]),
            }
        )

    with open(out_boot, "w", encoding="utf-8", newline="") as f:
        cols = ["bootstrap_id", "alpha", "beta", "r2", "pearson", "spearman"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for rec in boot_rows:
            w.writerow(rec)

    boot_alpha = np.asarray([float(r["alpha"]) for r in boot_rows], dtype=np.float64)
    boot_beta = np.asarray([float(r["beta"]) for r in boot_rows], dtype=np.float64)
    boot_r2 = np.asarray([float(r["r2"]) for r in boot_rows], dtype=np.float64)
    boot_pear = np.asarray([float(r["pearson"]) for r in boot_rows], dtype=np.float64)
    boot_spear = np.asarray([float(r["spearman"]) for r in boot_rows], dtype=np.float64)

    alpha_lo, alpha_hi = ci95(boot_alpha)
    beta_lo, beta_hi = ci95(boot_beta)
    r2_lo, r2_hi = ci95(boot_r2)
    pear_lo, pear_hi = ci95(boot_pear)
    spear_lo, spear_hi = ci95(boot_spear)

    main_row = {
        "n_seeds": int(seed_ids.size),
        "n_pairs_total": int(len(all_rows)),
        "pairs_per_seed": int(len(all_rows) // int(seed_ids.size)),
        "alpha": float(main_stat["alpha"]),
        "beta": float(main_stat["beta"]),
        "r2": float(main_stat["r2"]),
        "pearson": float(main_stat["pearson"]),
        "spearman": float(main_stat["spearman"]),
        "alpha_ci95_lo": float(alpha_lo),
        "alpha_ci95_hi": float(alpha_hi),
        "beta_ci95_lo": float(beta_lo),
        "beta_ci95_hi": float(beta_hi),
        "r2_ci95_lo": float(r2_lo),
        "r2_ci95_hi": float(r2_hi),
        "pearson_ci95_lo": float(pear_lo),
        "pearson_ci95_hi": float(pear_hi),
        "spearman_ci95_lo": float(spear_lo),
        "spearman_ci95_hi": float(spear_hi),
        "bootstrap_B": int(args.bootstrap),
        "bootstrap_seed": int(args.bootstrap_seed),
        "bootstrap_unit": "simulation_seed",
    }

    with open(out_stats, "w", encoding="utf-8", newline="") as f:
        cols = list(main_row.keys())
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerow(main_row)

    # S1 mechanism stats (point estimates)
    s1_rows: List[Dict[str, object]] = []

    d = np.asarray([float(r["genomic_distance"]) for r in all_rows], dtype=np.float64)
    lam = np.asarray([float(r["Lambda_ij"]) for r in all_rows], dtype=np.float64)
    delt = np.asarray([float(r["delta_tilde_ij"]) for r in all_rows], dtype=np.float64)
    bij = np.asarray([float(r["B_ij"]) for r in all_rows], dtype=np.float64)

    for panel, xv, yv in [
        ("S1A_d_vs_Lambda", d, lam),
        ("S1B_d_vs_delta", d, delt),
        ("S1C_B_vs_xpre", bij, x),
    ]:
        s = summary_assoc(xv, yv)
        s1_rows.append(
            {
                "panel": panel,
                "n": int(xv.size),
                "alpha": float(s["alpha"]),
                "beta": float(s["beta"]),
                "r2": float(s["r2"]),
                "pearson": float(s["pearson"]),
                "spearman": float(s["spearman"]),
            }
        )

    with open(out_s1, "w", encoding="utf-8", newline="") as f:
        cols = ["panel", "n", "alpha", "beta", "r2", "pearson", "spearman"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for rec in s1_rows:
            w.writerow(rec)

    print(f"[DONE] merged pairs={len(all_rows)} seeds={seed_ids.size}")
    print(f"[DONE] all_pairs={out_all}")
    print(f"[DONE] main_stats={out_stats}")
    print(f"[DONE] s1_stats={out_s1}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
