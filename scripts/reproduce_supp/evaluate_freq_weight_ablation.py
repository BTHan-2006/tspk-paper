#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
REPRO_MAIN = ROOT / "scripts" / "reproduce_main"


def mean_se(vals: List[float]) -> Tuple[float, float, int]:
    arr = [float(v) for v in vals if math.isfinite(float(v))]
    n = len(arr)
    if n == 0:
        return float("nan"), float("nan"), 0
    mu = float(sum(arr) / n)
    if n == 1:
        return mu, float("nan"), 1
    var = sum((x - mu) ** 2 for x in arr) / (n - 1)
    se = math.sqrt(var / n)
    return mu, se, n


def run_cmd(cmd: Iterable[object]) -> None:
    cmd = [str(x) for x in cmd]
    print("[RUN] " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def read_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Evaluate the TSPK frequency-weight ablation on simulation outputs."
    )
    ap.add_argument("--main_root", default="Results/Sim_SS5x5_release")
    ap.add_argument("--abl_root", default="Results/Supp_freq_weight")
    ap.add_argument("--out_dir", default="Results/Supp_freq_weight/eval")
    ap.add_argument(
        "--scenarios",
        nargs="+",
        default=["split100", "split500", "multiepoch"],
    )
    ap.add_argument(
        "--seeds",
        nargs="+",
        default=["2011", "2012", "2013", "2014", "2015"],
    )
    ap.add_argument("--B", type=int, default=32)
    ap.add_argument("--dim_main", type=int, default=10)
    ap.add_argument("--si_k", type=int, default=30)
    ap.add_argument("--knn_k", type=int, default=30)
    ap.add_argument("--max_pcs", type=int, default=20)
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    main_root = os.path.abspath(args.main_root)
    abl_root = os.path.abspath(args.abl_root)
    out_dir = os.path.abspath(args.out_dir)
    json_root = os.path.join(out_dir, "json")
    os.makedirs(json_root, exist_ok=True)

    variants = ["base", "no_invfreq", "uniform_invfreq"]
    rows: List[dict] = []

    for scenario in args.scenarios:
        for seed in args.seeds:
            base_dir = os.path.join(main_root, scenario, f"seed{seed}")
            label_tsv = os.path.join(base_dir, "labels", "truth_labels.tsv")
            if not os.path.exists(label_tsv):
                print(f"[WARN] missing labels, skipping: {label_tsv}")
                continue

            for variant in variants:
                if variant == "base":
                    matrix_npz = os.path.join(
                        base_dir,
                        "matrix",
                        "tspk_relate",
                        f"K_tspk_relate__B{int(args.B)}__tmaxinf__seed{seed}.npz",
                    )
                else:
                    matrix_npz = os.path.join(
                        abl_root,
                        "kernels",
                        scenario,
                        f"seed{seed}",
                        variant,
                        f"K_tspk_relate__B{int(args.B)}__tmaxinf__seed{seed}.npz",
                    )
                if not os.path.exists(matrix_npz):
                    print(f"[WARN] missing kernel, skipping: {matrix_npz}")
                    continue

                out_json = os.path.join(json_root, f"{scenario}__seed{seed}__{variant}.json")
                if args.overwrite or not os.path.exists(out_json):
                    run_cmd(
                        [
                            sys.executable,
                            str(REPRO_MAIN / "evaluate_kernel_npz.py"),
                            "--matrix_npz",
                            matrix_npz,
                            "--label_tsv",
                            label_tsv,
                            "--label_col",
                            "population",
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
                        "scenario": scenario,
                        "seed": int(seed),
                        "variant": variant,
                        "matrix_npz": res["matrix_npz"],
                        "SI": float(res["SI"]),
                        "KNN": float(res["KNN"]),
                    }
                )

    pairs_csv = os.path.join(out_dir, "freq_weight_pairs.csv")
    cols = ["scenario", "seed", "variant", "matrix_npz", "SI", "KNN"]
    os.makedirs(out_dir, exist_ok=True)
    with open(pairs_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow(row)

    summary_rows: List[dict] = []
    for scenario in args.scenarios:
        for variant in variants:
            sub = [r for r in rows if r["scenario"] == scenario and r["variant"] == variant]
            si_mu, si_se, n1 = mean_se([float(r["SI"]) for r in sub])
            knn_mu, knn_se, n2 = mean_se([float(r["KNN"]) for r in sub])
            summary_rows.append(
                {
                    "scenario": scenario,
                    "variant": variant,
                    "n_rep": max(n1, n2),
                    "SI_mean": si_mu,
                    "SI_se": si_se,
                    "KNN_mean": knn_mu,
                    "KNN_se": knn_se,
                }
            )

    summary_csv = os.path.join(out_dir, "freq_weight_summary.csv")
    scols = ["scenario", "variant", "n_rep", "SI_mean", "SI_se", "KNN_mean", "KNN_se"]
    with open(summary_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=scols)
        w.writeheader()
        for row in summary_rows:
            w.writerow(row)

    print(f"[DONE] wrote: {summary_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
