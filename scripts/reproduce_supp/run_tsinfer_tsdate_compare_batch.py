#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import tskit

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from arg_utils import (
    build_observed_site_mask,
    build_sample_data_from_truth,
    ensure_dir,
    lift_individuals_and_populations_by_sample_order,
    load_obss_from_varset,
    run_tsdate,
    run_tsinfer,
)
from tspk import compute_tspk_from_path


def ratio_tag(ratio: float) -> str:
    return f"r{int(round(float(ratio) * 100)):03d}"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Run tsinfer+tsdate on simulation observed sites and compute TSPK."
    )
    ap.add_argument("--main_root", default="Results/Sim_SS5x5_release")
    ap.add_argument("--out_root", default="Results/Supp_tsinfer_tsdate_compare")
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
    ap.add_argument("--min_mac", type=int, default=5)
    ap.add_argument("--ratio", type=float, default=0.20)
    ap.add_argument("--preseed", type=int, default=2025)
    ap.add_argument("--mut_rate", type=float, default=1.25e-8)
    ap.add_argument("--tsdate_method", default="variational_gamma")
    ap.add_argument("--rescaling_intervals", type=int, default=20)
    ap.add_argument("--preprocess", action="store_true")
    ap.add_argument("--B", type=int, default=32)
    ap.add_argument("--tmax", type=float, default=float("inf"))
    ap.add_argument("--tmax_mode", choices=["fixed", "full"], default="fixed")
    ap.add_argument("--tau_ratio", type=float, default=0.25)
    ap.add_argument("--sample_mode", choices=["auto", "pair"], default="auto")
    ap.add_argument("--ridge", type=float, default=1e-4)
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    main_root = os.path.abspath(args.main_root)
    out_root = os.path.abspath(args.out_root)
    rel_ratio_tag = ratio_tag(args.ratio)

    try:
        import tsdate  # type: ignore
    except Exception:
        tsdate = None

    for scenario in args.scenarios:
        for seed in args.seeds:
            base_dir = os.path.join(main_root, scenario, f"seed{seed}")
            truth_tree = os.path.join(base_dir, "data", "truth", f"{scenario}_seed{seed}.trees")
            varset_npz = os.path.join(
                base_dir,
                "data",
                "varset",
                f"{scenario}_seed{seed}_r{args.ratio}_minmac{int(args.min_mac)}_preseed{int(args.preseed)}.npz",
            )
            if not os.path.exists(truth_tree) or not os.path.exists(varset_npz):
                print(f"[WARN] missing truth or varset, skipping: {scenario} seed{seed}")
                continue

            prefix = f"{scenario}_obss_minmac{int(args.min_mac)}_{rel_ratio_tag}_seed{seed}"
            tree_dir = os.path.join(out_root, "trees", scenario, f"seed{seed}")
            kernel_dir = os.path.join(out_root, "kernels_tspk_tsinfer_tsdate", scenario, f"seed{seed}")
            ensure_dir(tree_dir)
            ensure_dir(kernel_dir)

            sampledata_path = os.path.join(tree_dir, f"{prefix}.samples")
            tsinfer_out = os.path.join(tree_dir, f"{prefix}.tsinfer.trees")
            tsdate_out = os.path.join(tree_dir, f"{prefix}.tsdate.trees")
            tslift_out = os.path.join(tree_dir, f"{prefix}.tsdate.lifted.trees")
            kernel_out = os.path.join(
                kernel_dir,
                f"K_tspk_tsinfer_tsdate__B{int(args.B)}__tmaxinf__seed{seed}.npz",
            )

            if os.path.exists(tslift_out) and os.path.exists(kernel_out) and not args.overwrite:
                print(f"[SKIP] exists: {kernel_out}")
                continue

            print(f"[RUN] {scenario} seed{seed}")
            ts_truth = tskit.load(truth_tree)
            obss = load_obss_from_varset(varset_npz)
            obs_mask = build_observed_site_mask(ts_truth, obss)
            build_sample_data_from_truth(
                ts_truth=ts_truth,
                obs_mask=obs_mask,
                sampledata_path=sampledata_path,
                overwrite=True,
                show_progress=True,
            )

            ts_inf = run_tsinfer(sampledata_path)
            ts_inf.dump(tsinfer_out)

            ts_simpl = ts_inf.simplify(keep_unary=False, filter_sites=False)
            ts_for_date = ts_simpl
            if args.preprocess and tsdate is not None:
                try:
                    ts_for_date = tsdate.preprocess_ts(
                        ts_simpl,
                        filter_populations=False,
                        filter_individuals=False,
                        filter_sites=False,
                    )
                except Exception as ex:
                    print(f"[WARN] preprocess_ts failed, fallback to simplified TS: {repr(ex)}")
                    ts_for_date = ts_simpl

            ts_dated = run_tsdate(
                ts_simpl=ts_for_date,
                mut_rate=float(args.mut_rate),
                method=str(args.tsdate_method),
                rescaling_intervals=int(args.rescaling_intervals),
            )
            ts_dated.dump(tsdate_out)

            ts_lifted = lift_individuals_and_populations_by_sample_order(ts_truth, ts_dated)
            ts_lifted.dump(tslift_out)

            res = compute_tspk_from_path(
                ts_path=tslift_out,
                B=int(args.B),
                tmax=float(args.tmax),
                tmax_mode=str(args.tmax_mode),
                tau_ratio=float(args.tau_ratio),
                sample_mode=str(args.sample_mode),
                ridge=float(args.ridge),
                verbose=1,
            )
            np.savez_compressed(kernel_out, **res)
            print(f"[DONE] wrote: {kernel_out}")

            try:
                if os.path.exists(sampledata_path):
                    os.remove(sampledata_path)
            except Exception:
                pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
