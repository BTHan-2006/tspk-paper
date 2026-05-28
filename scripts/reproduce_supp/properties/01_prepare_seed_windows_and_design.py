#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import tskit

ROOT = Path(__file__).resolve().parents[3]
BRIDGE_DIR = Path(__file__).resolve().parent
if str(BRIDGE_DIR) not in sys.path:
    sys.path.append(str(BRIDGE_DIR))

from bridge_common import (  # type: ignore
    build_global_design,
    ensure_dir,
    save_global_design,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Prepare per-seed windows (5Mb, step 2.5Mb) and global design. "
            "If a window exceeds inferred sequence_length, drop it."
        )
    )
    ap.add_argument(
        "--results_root",
        default="Results/Supp_properties_bridge",
    )
    ap.add_argument(
        "--sim_root",
        default="",
        help=(
            "Optional simulation results root. If provided together with "
            "--scenario, load truth/inferred trees from the release-style "
            "layout <sim_root>/<scenario>/seed<seed>/..."
        ),
    )
    ap.add_argument(
        "--scenario",
        default="",
        help="Optional release-style scenario name, e.g. split100.",
    )
    ap.add_argument("--tag", default="ss5x5_A_split100_m0p01")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--min_mac", type=int, default=5)
    ap.add_argument("--ratio", type=float, default=0.20)
    ap.add_argument("--window_bp", type=int, default=5_000_000)
    ap.add_argument("--step_bp", type=int, default=2_500_000)
    ap.add_argument("--start_bp", type=int, default=0, help="window start phase offset in bp")
    ap.add_argument("--chrom_bp", type=int, default=30_000_000)
    ap.add_argument("--B", type=int, default=32)
    ap.add_argument("--tau_ratio", type=float, default=0.25)
    ap.add_argument("--theory_epsilon", type=float, default=0.05)
    ap.add_argument("--overwrite", type=int, default=0)
    return ap.parse_args()


def infer_source_paths(tag: str, seed: int) -> tuple[str, str]:
    base = ROOT / "Results" / "Sim_SS5x5_20260127" / str(tag) / f"seed{int(seed)}"
    truth = base / "data" / "truth" / f"{tag}_seed{int(seed)}.trees"
    infer = base / "infer_relate" / f"{tag}_obss_minmac5_r020_seed{int(seed)}.lifted.trees"
    return str(truth), str(infer)


def ratio_tag(ratio: float) -> str:
    return f"r{int(round(float(ratio) * 100)):03d}"


def infer_source_paths_release(
    sim_root: str,
    scenario: str,
    seed: int,
    min_mac: int,
    ratio: float,
) -> tuple[str, str]:
    base = Path(sim_root).resolve() / str(scenario) / f"seed{int(seed)}"
    truth = base / "data" / "truth" / f"{scenario}_seed{int(seed)}.trees"
    rel_ratio_tag = ratio_tag(float(ratio))
    infer = base / "infer_relate" / (
        f"{scenario}_obss_minmac{int(min_mac)}_{rel_ratio_tag}_seed{int(seed)}.lifted.trees"
    )
    return str(truth), str(infer)


def main() -> int:
    args = parse_args()

    results_root = Path(args.results_root).resolve()
    seed_dir = results_root / f"seed{int(args.seed)}"
    meta_dir = seed_dir / "meta"
    truth_win_dir = seed_dir / "windows_truth"
    infer_win_dir = seed_dir / "windows_infer"
    ensure_dir(str(seed_dir))
    ensure_dir(str(meta_dir))
    ensure_dir(str(truth_win_dir))
    ensure_dir(str(infer_win_dir))

    if str(args.sim_root).strip() and str(args.scenario).strip():
        truth_full, infer_full = infer_source_paths_release(
            sim_root=str(args.sim_root),
            scenario=str(args.scenario).strip(),
            seed=int(args.seed),
            min_mac=int(args.min_mac),
            ratio=float(args.ratio),
        )
    else:
        truth_full, infer_full = infer_source_paths(str(args.tag), int(args.seed))
    if not os.path.exists(truth_full):
        raise FileNotFoundError(f"truth tree not found: {truth_full}")
    if not os.path.exists(infer_full):
        raise FileNotFoundError(f"inferred lifted tree not found: {infer_full}")

    ts_truth = tskit.load(truth_full)
    ts_infer = tskit.load(infer_full)
    truth_L = float(ts_truth.sequence_length)
    infer_L = float(ts_infer.sequence_length)

    if truth_L + 1e-9 < float(args.chrom_bp):
        raise ValueError(f"truth sequence length is shorter than chrom_bp: {truth_L} < {args.chrom_bp}")

    if int(args.step_bp) <= 0:
        raise ValueError(f"step_bp must be >0, got {args.step_bp}")
    if int(args.window_bp) <= 0:
        raise ValueError(f"window_bp must be >0, got {args.window_bp}")
    if int(args.start_bp) < 0:
        raise ValueError(f"start_bp must be >=0, got {args.start_bp}")
    if int(args.start_bp) >= int(args.step_bp):
        raise ValueError(f"start_bp must be < step_bp, got start_bp={args.start_bp}, step_bp={args.step_bp}")

    starts = list(range(int(args.start_bp), int(args.chrom_bp - args.window_bp + 1), int(args.step_bp)))
    if len(starts) == 0:
        raise RuntimeError("no candidate windows generated")

    windows_tsv = meta_dir / "windows.tsv"
    dropped_tsv = meta_dir / "windows_dropped.tsv"

    kept_rows: List[Dict[str, object]] = []
    dropped_rows: List[Dict[str, object]] = []

    keep_idx = 0
    for cand_idx, start in enumerate(starts):
        end = int(start + int(args.window_bp))
        center = 0.5 * (float(start) + float(end))

        if float(end) > infer_L + 1e-9:
            dropped_rows.append(
                {
                    "candidate_idx0": int(cand_idx),
                    "start": int(start),
                    "end": int(end),
                    "reason": f"end_gt_infer_length({infer_L:.0f})",
                }
            )
            continue

        keep_idx += 1
        wid = f"w{keep_idx:02d}"
        truth_out = truth_win_dir / f"{wid}.truth.trees"
        infer_out = infer_win_dir / f"{wid}.infer.lifted.trees"

        if int(args.overwrite) or (not truth_out.exists()):
            sub_truth = ts_truth.keep_intervals(
                np.array([[float(start), float(end)]], dtype=np.float64), simplify=False
            ).trim()
            sub_truth.dump(str(truth_out))

        if int(args.overwrite) or (not infer_out.exists()):
            sub_infer = ts_infer.keep_intervals(
                np.array([[float(start), float(end)]], dtype=np.float64), simplify=False
            ).trim()
            sub_infer.dump(str(infer_out))

        kept_rows.append(
            {
                "window_id": wid,
                "idx0": int(keep_idx - 1),
                "candidate_idx0": int(cand_idx),
                "start": int(start),
                "end": int(end),
                "center": float(center),
                "length_bp": int(args.window_bp),
                "truth_trees": str(truth_out),
                "infer_trees": str(infer_out),
            }
        )

    if len(kept_rows) < 2:
        raise RuntimeError(f"too few valid windows after dropping overflow windows: {len(kept_rows)}")

    with open(windows_tsv, "w", encoding="utf-8", newline="") as f:
        cols = [
            "window_id",
            "idx0",
            "candidate_idx0",
            "start",
            "end",
            "center",
            "length_bp",
            "truth_trees",
            "infer_trees",
        ]
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t")
        w.writeheader()
        for row in kept_rows:
            w.writerow(row)

    with open(dropped_tsv, "w", encoding="utf-8", newline="") as f:
        cols = ["candidate_idx0", "start", "end", "reason"]
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t")
        w.writeheader()
        for row in dropped_rows:
            w.writerow(row)

    design = build_global_design(
        full_infer_trees=infer_full,
        B=int(args.B),
        tau_ratios=[float(args.tau_ratio)],
        tmax_mode="full",
        tmax_fixed=float("inf"),
        tmax_q=0.95,
    )
    design["window_bp"] = int(args.window_bp)
    design["step_bp"] = int(args.step_bp)
    design["start_bp"] = int(args.start_bp)
    design["chrom_bp"] = int(args.chrom_bp)
    design["n_windows_kept"] = int(len(kept_rows))
    design["n_windows_dropped"] = int(len(dropped_rows))
    design["theory_epsilon"] = float(args.theory_epsilon)

    design_npz = meta_dir / "global_design.npz"
    save_global_design(str(design_npz), design)

    config = {
        "experiment": "tspk_properties_bridge_20260506",
        "tag": str(args.tag),
        "seed": int(args.seed),
        "truth_full": str(Path(truth_full).resolve()),
        "infer_full_for_tmax": str(Path(infer_full).resolve()),
        "truth_length": truth_L,
        "infer_length": infer_L,
        "window_bp": int(args.window_bp),
        "step_bp": int(args.step_bp),
        "start_bp": int(args.start_bp),
        "chrom_bp": int(args.chrom_bp),
        "window_candidates": len(starts),
        "windows_kept": len(kept_rows),
        "windows_dropped": len(dropped_rows),
        "pair_count": int(len(kept_rows) * (len(kept_rows) - 1) // 2),
        "B": int(args.B),
        "tau_ratio": float(args.tau_ratio),
        "tau_eff": float(np.asarray(design["tau_values"], dtype=np.float64)[0]),
        "theory_epsilon": float(args.theory_epsilon),
        "tmax_eff": float(design["tmax_eff"]),
        "windows_tsv": str(windows_tsv),
        "windows_dropped_tsv": str(dropped_tsv),
        "global_design_npz": str(design_npz),
    }
    with open(meta_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=True)

    print(f"[DONE] seed={args.seed} windows_kept={len(kept_rows)} windows_dropped={len(dropped_rows)}")
    print(f"[DONE] windows_tsv={windows_tsv}")
    print(f"[DONE] design_npz={design_npz}")
    print(f"[INFO] infer_length={infer_L:.0f} tmax_eff={float(design['tmax_eff']):.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
