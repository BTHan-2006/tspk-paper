#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import os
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
    compute_raw_kernel_from_ts,
    ensure_dir,
    load_global_design,
    postprocess_empirical_kernel,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Compute per-window K_raw and K_emp for one seed.")
    ap.add_argument(
        "--results_root",
        default="Results/Supp_properties_bridge",
    )
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--sample_mode", default="auto", choices=["auto", "pair"])
    ap.add_argument("--n_dip", type=int, default=None)
    ap.add_argument("--ridge", type=float, default=1e-4)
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

    rows = read_windows_tsv(windows_tsv)
    design = load_global_design(str(design_npz))

    t_grid = np.asarray(design["t_grid"], dtype=np.float64)
    tau_ratios = np.asarray(design["tau_ratios"], dtype=np.float64)
    tau_values = np.asarray(design["tau_values"], dtype=np.float64)
    q_stack = np.asarray(design["q_bins_stack"], dtype=np.float64)

    if tau_ratios.size != 1:
        raise ValueError(f"expect exactly one tau ratio, got {tau_ratios.size}")
    if q_stack.shape != (1, t_grid.size):
        raise ValueError(f"unexpected q_bins_stack shape: {q_stack.shape}")

    tau_ratio = float(tau_ratios[0])
    tau_eff = float(tau_values[0])
    q_bins = np.asarray(q_stack[0], dtype=np.float64)

    out_dir = seed_dir / "kernels" / "tau_ratio_0p25"
    ensure_dir(str(out_dir))

    print(f"[INFO] seed={args.seed} windows={len(rows)} tau_ratio={tau_ratio} tau={tau_eff:.6f}")

    for rec in tqdm(rows, desc=f"seed{args.seed} windows", dynamic_ncols=True):
        wid = str(rec["window_id"])
        start = int(rec["start"])
        end = int(rec["end"])
        L_ref = float(end - start)
        ts_path = str(rec["infer_trees"])
        out_npz = out_dir / f"{wid}.npz"

        if (not int(args.overwrite)) and out_npz.exists():
            continue
        if not os.path.exists(ts_path):
            raise FileNotFoundError(f"missing infer window tree: {ts_path}")

        K_raw, n_dip, n_hap = compute_raw_kernel_from_ts(
            ts_path=ts_path,
            t_grid=t_grid,
            q_bins=q_bins,
            sample_mode=str(args.sample_mode),
            n_dip=args.n_dip,
            L_ref=L_ref,
        )
        K_emp = postprocess_empirical_kernel(K_raw, ridge=float(args.ridge))

        np.savez_compressed(
            out_npz,
            K_raw=K_raw,
            K_emp=K_emp,
            window_id=wid,
            idx0=np.int64(int(rec["idx0"])),
            start=np.int64(start),
            end=np.int64(end),
            center=np.float64(float(rec["center"])),
            length_bp=np.int64(int(end - start)),
            tau_ratio=np.float64(tau_ratio),
            tau=np.float64(tau_eff),
            B=np.int64(int(t_grid.size)),
            t_grid=t_grid,
            q_bins=q_bins,
            tmax_eff=np.float64(float(design["tmax_eff"])),
            sample_mode=str(args.sample_mode),
            n_dip=np.int64(int(n_dip)),
            n_hap=np.int64(int(n_hap)),
            ridge=np.float64(float(args.ridge)),
            source_tree=str(ts_path),
            global_design_npz=str(design_npz),
        )

    print(f"[DONE] seed={args.seed} kernels_dir={out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
