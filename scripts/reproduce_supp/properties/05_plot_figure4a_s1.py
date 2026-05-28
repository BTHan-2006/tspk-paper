#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SEED_COLORS = {
    2011: "#4C78A8",
    2012: "#F58518",
    2013: "#54A24B",
    2014: "#E45756",
    2015: "#72B7B2",
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Plot Figure4A and FigureS1 for 2026_5_6 bridge experiment.")
    ap.add_argument(
        "--results_root",
        default="Results/Supp_properties_bridge",
    )
    return ap.parse_args()


def read_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        return [dict(x) for x in r]


def to_f(x: str, default: float = float("nan")) -> float:
    try:
        return float(x)
    except Exception:
        return float(default)


def fit_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    X = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(beta[0]), float(beta[1])


def scatter_by_seed(ax, rows: List[Dict[str, str]], x_key: str, y_key: str, s: float = 18.0, alpha: float = 0.55):
    seeds = sorted(set(int(r["seed"]) for r in rows))
    for seed in seeds:
        sub = [r for r in rows if int(r["seed"]) == seed]
        x = np.asarray([to_f(r[x_key]) for r in sub], dtype=np.float64)
        y = np.asarray([to_f(r[y_key]) for r in sub], dtype=np.float64)
        ax.scatter(
            x,
            y,
            s=s,
            alpha=alpha,
            color=SEED_COLORS.get(seed, "#999999"),
            edgecolors="none",
            label=f"seed{seed}",
        )


def main() -> int:
    args = parse_args()

    results_root = Path(args.results_root).resolve()
    analysis_dir = results_root / "analysis"
    fig_dir = results_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    pairs_csv = analysis_dir / "all_pairs_225.csv"
    stats_csv = analysis_dir / "bridge_main_stats.csv"
    if not pairs_csv.exists():
        raise FileNotFoundError(f"missing pairs csv: {pairs_csv}")
    if not stats_csv.exists():
        raise FileNotFoundError(f"missing stats csv: {stats_csv}")

    rows = read_csv(pairs_csv)
    stats_rows = read_csv(stats_csv)
    if len(rows) == 0:
        raise RuntimeError("empty all_pairs_225.csv")
    if len(stats_rows) == 0:
        raise RuntimeError("empty bridge_main_stats.csv")
    st = stats_rows[0]

    # Figure 4A
    fig, ax = plt.subplots(figsize=(8.2, 6.4), constrained_layout=True)
    scatter_by_seed(ax, rows, "x_pre_off_fro", "y_post_off_fro", s=20.0, alpha=0.6)

    x = np.asarray([to_f(r["x_pre_off_fro"]) for r in rows], dtype=np.float64)
    y = np.asarray([to_f(r["y_post_off_fro"]) for r in rows], dtype=np.float64)
    alpha_hat, beta_hat = fit_line(x, y)
    xx = np.linspace(float(np.nanmin(x)), float(np.nanmax(x)), 200)
    ax.plot(xx, alpha_hat + beta_hat * xx, color="#222222", lw=2.0, label="OLS")

    txt = (
        f"N={int(to_f(st['n_pairs_total']))} pairs (5 seeds x 45)\n"
        f"alpha={to_f(st['alpha']):.4f} [{to_f(st['alpha_ci95_lo']):.4f}, {to_f(st['alpha_ci95_hi']):.4f}]\n"
        f"beta={to_f(st['beta']):.4f} [{to_f(st['beta_ci95_lo']):.4f}, {to_f(st['beta_ci95_hi']):.4f}]\n"
        f"R2={to_f(st['r2']):.4f} [{to_f(st['r2_ci95_lo']):.4f}, {to_f(st['r2_ci95_hi']):.4f}]\n"
        f"Spearman={to_f(st['spearman']):.4f} [{to_f(st['spearman_ci95_lo']):.4f}, {to_f(st['spearman_ci95_hi']):.4f}]"
    )
    ax.text(
        0.03,
        0.97,
        txt,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85),
    )

    ax.set_xlabel("Pre-normalization difference x_ij (off-diagonal Frobenius)")
    ax.set_ylabel("Post-normalization difference y_ij (off-diagonal Frobenius)")
    ax.set_title("Figure 4A: Empirical Bridge from Pre to Post Normalization")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8, ncols=2)

    out4a_png = fig_dir / "Figure4A_pre_post_bridge_seedcluster225.png"
    out4a_pdf = fig_dir / "Figure4A_pre_post_bridge_seedcluster225.pdf"
    fig.savefig(out4a_png, dpi=260)
    fig.savefig(out4a_pdf)
    plt.close(fig)

    # Figure S1 (A/B/C)
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.8), constrained_layout=True)

    # Panel A: d vs Lambda
    ax = axes[0]
    scatter_by_seed(ax, rows, "genomic_distance", "Lambda_ij", s=16.0, alpha=0.55)
    xa = np.asarray([to_f(r["genomic_distance"]) for r in rows], dtype=np.float64)
    ya = np.asarray([to_f(r["Lambda_ij"]) for r in rows], dtype=np.float64)
    a0, a1 = fit_line(xa, ya)
    xx = np.linspace(float(np.nanmin(xa)), float(np.nanmax(xa)), 200)
    ax.plot(xx, a0 + a1 * xx, color="#222222", lw=1.8)
    ax.set_title("S1A: Genomic Distance vs Lambda_ij")
    ax.set_xlabel("d_ij (bp)")
    ax.set_ylabel("Lambda_ij")
    ax.grid(alpha=0.25)

    # Panel B: d vs delta_tilde
    ax = axes[1]
    scatter_by_seed(ax, rows, "genomic_distance", "delta_tilde_ij", s=16.0, alpha=0.55)
    xb = np.asarray([to_f(r["genomic_distance"]) for r in rows], dtype=np.float64)
    yb = np.asarray([to_f(r["delta_tilde_ij"]) for r in rows], dtype=np.float64)
    b0, b1 = fit_line(xb, yb)
    xx = np.linspace(float(np.nanmin(xb)), float(np.nanmax(xb)), 200)
    ax.plot(xx, b0 + b1 * xx, color="#222222", lw=1.8)
    ax.set_title("S1B: Genomic Distance vs delta_tilde_ij")
    ax.set_xlabel("d_ij (bp)")
    ax.set_ylabel("delta_tilde_ij")
    ax.grid(alpha=0.25)

    # Panel C: B_ij vs x_pre
    ax = axes[2]
    scatter_by_seed(ax, rows, "B_ij", "x_pre_off_fro", s=16.0, alpha=0.55)
    xc = np.asarray([to_f(r["B_ij"]) for r in rows], dtype=np.float64)
    yc = np.asarray([to_f(r["x_pre_off_fro"]) for r in rows], dtype=np.float64)
    c0, c1 = fit_line(xc, yc)
    xx = np.linspace(float(np.nanmin(xc)), float(np.nanmax(xc)), 200)
    ax.plot(xx, c0 + c1 * xx, color="#222222", lw=1.8)
    ax.set_title("S1C: B_ij vs x_ij")
    ax.set_xlabel("B_ij")
    ax.set_ylabel("x_ij (off-diagonal Frobenius)")
    ax.grid(alpha=0.25)

    handles, labels = axes[2].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=min(len(handles), 5), frameon=False)

    out_s1_png = fig_dir / "FigureS1_mechanism_triptych_seedcluster225.png"
    out_s1_pdf = fig_dir / "FigureS1_mechanism_triptych_seedcluster225.pdf"
    fig.savefig(out_s1_png, dpi=260)
    fig.savefig(out_s1_pdf)
    plt.close(fig)

    print(f"[DONE] {out4a_png}")
    print(f"[DONE] {out4a_pdf}")
    print(f"[DONE] {out_s1_png}")
    print(f"[DONE] {out_s1_pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
