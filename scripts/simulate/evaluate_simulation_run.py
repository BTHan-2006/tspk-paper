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
REPRO_DIR = ROOT / "scripts" / "reproduce_main"


def ratio_tag(ratio: float) -> str:
    return f"r{int(round(float(ratio) * 100)):03d}"


def tmax_token(raw: str) -> str:
    s = str(raw).strip().lower()
    if s in {"inf", "infty", "infinite", "full", "all"}:
        return "inf"
    return s


def egrm_time_tag(raw: str) -> str:
    s = str(raw).strip().lower()
    if s in {"inf", "infty", "infinite", "full", "all"}:
        return "full"
    return f"alim{int(float(raw))}"


def normalize_seed_name(raw: str) -> str:
    s = str(raw).strip()
    return s[4:] if s.startswith("seed") else s


def run_cmd(cmd: Iterable[object]) -> None:
    cmd = [str(x) for x in cmd]
    print("[RUN] " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def read_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Evaluate one simulation run (one scenario, one seed) across available kernels."
    )
    ap.add_argument("--base_dir", required=True, help="Run directory, e.g. .../split100/seed2011")
    ap.add_argument(
        "--label_tsv",
        default="",
        help="Label TSV. Default: <base_dir>/labels/truth_labels.tsv",
    )
    ap.add_argument(
        "--out_dir",
        default="",
        help="Evaluation output directory. Default: <base_dir>/eval",
    )
    ap.add_argument("--scenario", default="", help="Optional scenario tag; inferred from base_dir if omitted")
    ap.add_argument("--seed", default="", help="Optional seed tag; inferred from base_dir if omitted")
    ap.add_argument("--min_mac", type=int, default=5)
    ap.add_argument("--ratio", type=float, default=0.20)
    ap.add_argument("--B", type=int, default=32)
    ap.add_argument(
        "--egrm_times",
        nargs="+",
        default=["50", "100", "200", "1000", "inf"],
        help="Expected eGRM alim cutoffs",
    )
    ap.add_argument(
        "--tspk_tmax_list",
        nargs="+",
        default=["50", "100", "200", "1000", "inf"],
        help="Expected TSPK fixed tmax values",
    )
    ap.add_argument("--include_grm_common_rare", action="store_true")
    ap.add_argument("--include_ld_pruned", action="store_true")
    ap.add_argument("--dim_main", type=int, default=10)
    ap.add_argument("--si_k", type=int, default=30)
    ap.add_argument("--knn_k", type=int, default=30)
    ap.add_argument("--max_pcs", type=int, default=20)
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Fail if an expected kernel is missing",
    )
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    base_dir = os.path.abspath(args.base_dir)
    scenario = args.scenario.strip() if args.scenario.strip() else Path(base_dir).parent.name
    seed = normalize_seed_name(args.seed.strip()) if args.seed.strip() else normalize_seed_name(Path(base_dir).name)

    label_tsv = (
        os.path.abspath(args.label_tsv)
        if args.label_tsv.strip()
        else os.path.join(base_dir, "labels", "truth_labels.tsv")
    )
    out_dir = (
        os.path.abspath(args.out_dir)
        if args.out_dir.strip()
        else os.path.join(base_dir, "eval")
    )
    json_dir = os.path.join(out_dir, "json")
    os.makedirs(json_dir, exist_ok=True)

    matrix_grm = os.path.join(base_dir, "matrix", "grm")
    matrix_egrm = os.path.join(base_dir, "matrix", "egrm_relate")
    matrix_tspk = os.path.join(base_dir, "matrix", "tspk_relate")
    rel_ratio_tag = ratio_tag(args.ratio)
    egrm_prefix = f"{scenario}__relate__obss_minmac{args.min_mac}__{rel_ratio_tag}__seed{seed}"

    kernels: List[Tuple[str, str, str, str]] = [
        ("grm", "all", os.path.join(matrix_grm, "K_grm_all.npz"), "grm_all"),
        ("grm", "obs", os.path.join(matrix_grm, "K_grm_obs.npz"), "grm_obs"),
    ]
    if args.include_grm_common_rare:
        kernels.extend(
            [
                ("grm", "common", os.path.join(matrix_grm, "K_grm_common.npz"), "grm_common"),
                ("grm", "rare", os.path.join(matrix_grm, "K_grm_rare.npz"), "grm_rare"),
            ]
        )
    if args.include_ld_pruned:
        kernels.append(
            ("grm_ld", "obs_ldpruned", os.path.join(matrix_grm, "K_grm_obs_ldpruned.npz"), "grm_obs_ldpruned")
        )

    for raw in args.egrm_times:
        tag = egrm_time_tag(raw)
        kernels.append(
            (
                "egrm",
                tag,
                os.path.join(matrix_egrm, f"{egrm_prefix}.egrm.{tag}.npz"),
                f"egrm_{tag}",
            )
        )

    for raw in args.tspk_tmax_list:
        token = tmax_token(raw)
        primary = os.path.join(matrix_tspk, f"K_tspk_relate__B{int(args.B)}__tmax{token}__seed{seed}.npz")
        fallback = os.path.join(matrix_tspk, f"K_tspk_relate__B{int(args.B)}__tmax{token}.npz")
        path = primary if os.path.exists(primary) or not os.path.exists(fallback) else fallback
        kernels.append(("tspk", f"tmax{token}", path, f"tspk_tmax{token}"))

    rows: List[dict] = []
    missing: List[str] = []

    for method, setting, matrix_npz, stem in kernels:
        if not os.path.exists(matrix_npz):
            msg = f"{method}/{setting}: {matrix_npz}"
            if args.strict:
                raise RuntimeError(f"missing expected kernel: {msg}")
            print(f"[WARN] missing kernel, skipping: {msg}")
            missing.append(msg)
            continue

        out_json = os.path.join(json_dir, f"{stem}.json")
        if args.overwrite or not os.path.exists(out_json):
            run_cmd(
                [
                    sys.executable,
                    str(REPRO_DIR / "evaluate_kernel_npz.py"),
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
                "method": method,
                "setting": setting,
                "matrix_npz": res["matrix_npz"],
                "matrix_key": res["matrix_key"],
                "n_samples": res["n_samples"],
                "SI": res["SI"],
                "KNN": res["KNN"],
                "EVR1": res["EVR1"],
                "EVR2": res["EVR2"],
                "label_tsv": res["label_tsv"],
            }
        )

    if len(rows) == 0:
        raise RuntimeError(f"no kernels evaluated under {base_dir}")

    out_csv = os.path.join(out_dir, "metrics_all.csv")
    cols = [
        "scenario",
        "seed",
        "method",
        "setting",
        "matrix_npz",
        "matrix_key",
        "n_samples",
        "SI",
        "KNN",
        "EVR1",
        "EVR2",
        "label_tsv",
    ]
    os.makedirs(out_dir, exist_ok=True)
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in cols})

    summary_json = os.path.join(out_dir, "summary.json")
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "base_dir": base_dir,
                "scenario": scenario,
                "seed": int(seed),
                "label_tsv": os.path.abspath(label_tsv),
                "n_evaluated": len(rows),
                "n_missing": len(missing),
                "missing": missing,
                "metrics_csv": os.path.abspath(out_csv),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"[DONE] wrote: {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
