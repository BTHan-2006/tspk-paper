#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
run_relate.py (Robust version, patched)

Pipeline:
  1) Load truth .trees and varset (.npz with obss indices)
  2) Write Relate input: .haps.gz / .sample / .map
  3) Run Relate --mode All => .anc/.mut
  4) ConvertToTreeSequence => .trees
  5) Lift populations/individuals from truth TS into inferred TS (optional)

Key patches:
  - SNP pos written to .haps is 1-based and clipped to [1, L]
  - Avoid set membership scan; stream through sorted obss with a pointer
  - Lift uses the SAME hap-column order used to write .haps (no silent misalignment)
  - -N is treated as haplotype Ne (commonly 2*Ne_dip in msprime diploid sims)
"""

import os
import sys
import argparse
import subprocess
import numpy as np
import tskit


def run_cmd(cmd, desc, cwd=None):
    cmd = [str(x) for x in cmd]
    print(f"\n[CMD] {desc}")
    if cwd:
        print(f"  [cwd] {cwd}")
    print("  " + " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def ensure_exists(path, kind="file"):
    if kind == "file" and not os.path.isfile(path):
        raise FileNotFoundError(f"Not found: {path}")
    if kind == "dir" and not os.path.isdir(path):
        raise FileNotFoundError(f"Not found: {path}")


def load_varset_npz(path):
    d = np.load(path, allow_pickle=True)
    keys = set(d.files)

    if "obss" not in keys:
        raise KeyError(f"{path} does not contain key 'obss'")

    obss = np.array(d["obss"], dtype=int)
    obss.sort()

    # Prefer bp_pos if exists; else fallback to ceil(positions)
    if "bp_pos" in keys:
        bp_pos_all = np.array(d["bp_pos"], dtype=int)
    elif "positions" in keys:
        bp_pos_all = np.ceil(np.array(d["positions"], dtype=float)).astype(int)
    else:
        raise KeyError(f"{path} must contain 'bp_pos' or 'positions'")

    return obss, bp_pos_all


def get_hap_order_from_truth(ts_truth):
    """
    Return:
      hap_nodes_ordered: list of sample node ids ordered as (ind0_hap0, ind0_hap1, ind1_hap0, ind1_hap1, ...)
      ind_ids: list of individual ids in the same order
    Falls back to ts.samples() pairing if individuals table is not usable.
    """
    samples = ts_truth.samples()
    sample_set = set(samples)
    sample_index = {u: i for i, u in enumerate(samples)}

    hap_nodes_ordered = []
    ind_ids = []

    if ts_truth.num_individuals > 0:
        ok = True
        for ind_id in range(ts_truth.num_individuals):
            ind = ts_truth.individual(ind_id)
            nodes = [n for n in ind.nodes if n in sample_set]
            if len(nodes) != 2:
                ok = False
                break
            nodes.sort(key=lambda x: sample_index[x])  # stable order
            hap_nodes_ordered.extend(nodes)
            ind_ids.append(ind_id)

        if ok and len(hap_nodes_ordered) == ts_truth.num_samples:
            return hap_nodes_ordered, ind_ids

    # fallback
    if ts_truth.num_samples % 2 != 0:
        raise ValueError("Odd number of samples; cannot form diploids.")
    return list(samples), list(range(ts_truth.num_samples // 2))


def write_sample_file(sample_path, n_ind):
    with open(sample_path, "w") as f:
        f.write("ID_1 ID_2 missing\n")
        f.write("0 0 0\n")
        for i in range(n_ind):
            sid = f"IND{i}"
            f.write(f"{sid} {sid} 0\n")


def write_map_file(map_path, seq_len_bp, rec_rate_per_bp):
    """
    Relate expects:
      pos(bp)   recomb_rate(cM/Mb)   genetic_position(cM)

    For constant r (per bp per gen):
      genetic_position(cM) = pos * r * 100
      recomb_rate(cM/Mb)   = r * 100 * 1e6 = r * 1e8
    """
    seq_len_bp = int(seq_len_bp)
    rate_cm_per_mb = rec_rate_per_bp * 1e8

    pts = [0, seq_len_bp]
    with open(map_path, "w") as f:
        f.write("pos COMBINED_rate Genetic_Map\n")
        for p in pts:
            gpos_cm = p * rec_rate_per_bp * 100.0
            f.write(f"{int(p)} {rate_cm_per_mb:.10g} {gpos_cm:.10g}\n")


def lift_individuals_and_populations(ts_truth, ts_inferred, truth_hap_nodes_in_haps_order):
    """
    Copy population & individual tables from truth -> inferred,
    and set each inferred sample node's (population, individual) according to
    the SAME hap order used in .haps columns.

    truth_hap_nodes_in_haps_order: list of truth sample node ids in the haps column order
    """
    truth_tables = ts_truth.dump_tables()
    tables = ts_inferred.dump_tables()

    # copy schemas + clear
    tables.populations.clear()
    tables.populations.metadata_schema = truth_tables.populations.metadata_schema
    tables.individuals.clear()
    tables.individuals.metadata_schema = truth_tables.individuals.metadata_schema

    # copy populations / individuals (metadata must be decoded object)
    for pop in truth_tables.populations:
        tables.populations.add_row(metadata=pop.metadata)

    for ind in truth_tables.individuals:
        tables.individuals.add_row(
            flags=ind.flags,
            location=ind.location,
            parents=ind.parents,
            metadata=ind.metadata,
        )

    inf_samples = ts_inferred.samples()
    if len(truth_hap_nodes_in_haps_order) != len(inf_samples):
        raise ValueError(f"Sample mismatch: truth_order={len(truth_hap_nodes_in_haps_order)} inferred={len(inf_samples)}")

    node_pop = tables.nodes.population
    node_ind = tables.nodes.individual

    for i, inod in enumerate(inf_samples):
        tn = truth_hap_nodes_in_haps_order[i]
        node_pop[inod] = ts_truth.node(tn).population
        node_ind[inod] = ts_truth.node(tn).individual

    tables.nodes.population = node_pop
    tables.nodes.individual = node_ind
    return tables.tree_sequence()


def get_args():
    ap = argparse.ArgumentParser(description="Run Relate inference on msprime+varset observed SNPs.")
    ap.add_argument("--tree", required=True, help="Truth .trees")
    ap.add_argument("--varset", required=True, help="variant_sets*.npz with key 'obss'")
    ap.add_argument("--out_dir", required=True, help="Output directory")
    ap.add_argument("--out_name", required=True, help="Output prefix name inside out_dir")

    ap.add_argument("--relate_bin", default="Relate")
    ap.add_argument("--relate_ff_bin", default="RelateFileFormats")

    ap.add_argument("--mut_rate", type=float, default=1.25e-8, help="Relate -m (per bp per gen)")
    ap.add_argument("--rec_rate", type=float, default=1e-8, help="Used to build constant .map (per bp per gen)")

    # IMPORTANT: recommend using 2*Ne(diploid) for msprime diploid sims
    ap.add_argument("--pop_size_hap", type=int, default=1000, help="Relate -N (haplotypes Ne, recommend 2*Ne_dip)")
    ap.add_argument("--memory", type=float, default=10, help="Relate --memory (GB)")
    ap.add_argument("--seed", type=int, default=2006)

    ap.add_argument("--chrom", type=int, default=1, help="Chromosome number written to .haps")
    ap.add_argument("--keep_intermediate", action="store_true", help="Keep .haps/.sample/.map/.anc/.mut")
    ap.add_argument("--lift_metadata", action="store_true", help="Lift populations/individuals into inferred TS")
    return ap.parse_args()


def main():
    args = get_args()

    ensure_exists(args.relate_bin, "file")
    ensure_exists(args.relate_ff_bin, "file")
    ensure_exists(args.tree, "file")
    ensure_exists(args.varset, "file")

    os.makedirs(args.out_dir, exist_ok=True)

    out_prefix_path = os.path.join(args.out_dir, args.out_name)
    haps_path = out_prefix_path + ".haps"
    haps_gz_path = haps_path + ".gz"
    sample_path = out_prefix_path + ".sample"
    map_path = out_prefix_path + ".map"

    print(f"[INFO] Loading truth TS: {os.path.abspath(args.tree)}")
    ts = tskit.load(args.tree)
    seq_len = int(ts.sequence_length)
    N_hap = ts.num_samples

    print(f"[INFO] Loading varset: {os.path.abspath(args.varset)}")
    obss, bp_pos_all = load_varset_npz(args.varset)
    M_obs = len(obss)
    print(f"[INFO] Observed sites: {M_obs} / total sites: {ts.num_sites}")

    # hap order aligned to diploid individuals (for Relate)
    hap_nodes_ordered, _ = get_hap_order_from_truth(ts)
    if len(hap_nodes_ordered) != N_hap:
        raise RuntimeError("Internal error: hap order length mismatch.")
    if N_hap % 2 != 0:
        raise ValueError("Odd number of hap samples; cannot write diploid .sample.")
    n_ind = N_hap // 2

    samples = ts.samples()
    sample_index = {u: i for i, u in enumerate(samples)}
    hap_col_order = [sample_index[u] for u in hap_nodes_ordered]

    # 1) sample
    print(f"[STEP 1] Writing .sample: {sample_path}")
    write_sample_file(sample_path, n_ind)

    # 2) map
    print(f"[STEP 2] Writing .map (constant): {map_path}")
    write_map_file(map_path, seq_len, args.rec_rate)

    # 3) haps (stream through sorted obss)
    print(f"[STEP 3] Writing .haps: {haps_path}")
    obs_ptr = 0
    with open(haps_path, "w") as f:
        for site_id, v in enumerate(ts.variants()):
            if obs_ptr >= M_obs:
                break
            target_site = int(obss[obs_ptr])
            if site_id < target_site:
                continue
            if site_id != target_site:
                raise RuntimeError(f"Expected site {target_site} but reached {site_id}; obss not consistent?")

            # position: 1-based, clip into [1, L]
            pos_bp = int(bp_pos_all[site_id]) + 1
            if pos_bp < 1:
                pos_bp = 1
            if pos_bp > seq_len:
                pos_bp = seq_len

            snp_id = f"s{site_id}"

            g = v.genotypes[hap_col_order].astype(np.int8)
            if not np.all((g == 0) | (g == 1)):
                raise ValueError(f"Non-binary genotypes at site index {site_id}")

            line = f"{args.chrom} {snp_id} {pos_bp} A T " + " ".join(str(int(x)) for x in g) + "\n"
            f.write(line)
            obs_ptr += 1

    if obs_ptr != M_obs:
        raise RuntimeError(f"Wrote {obs_ptr} observed SNPs but expected {M_obs}")

    # gzip
    if os.path.exists(haps_gz_path):
        os.remove(haps_gz_path)
    run_cmd(["gzip", "-f", haps_path], "Compress .haps => .haps.gz")

    # 4) relate
    print("[STEP 4] Running Relate --mode All ...")
    cmd_relate = [
        args.relate_bin,
        "--mode", "All",
        "-m", args.mut_rate,
        "-N", args.pop_size_hap,
        "--memory", args.memory,
        "--haps", os.path.basename(haps_gz_path),
        "--sample", os.path.basename(sample_path),
        "--map", os.path.basename(map_path),
        "--seed", args.seed,
        "-o", args.out_name,
    ]
    run_cmd(cmd_relate, "Relate", cwd=args.out_dir)

    # 5) convert
    print("[STEP 5] Converting anc/mut => .trees ...")
    cmd_convert = [
        args.relate_ff_bin,
        "--mode", "ConvertToTreeSequence",
        "-i", args.out_name,
        "-o", args.out_name,
    ]
    run_cmd(cmd_convert, "RelateFileFormats ConvertToTreeSequence", cwd=args.out_dir)

    ts_path = out_prefix_path + ".trees"
    if not os.path.exists(ts_path):
        raise FileNotFoundError(f"Expected output not found: {ts_path}")

    ts_relate = tskit.load(ts_path)
    print(f"[INFO] Relate TS: trees={ts_relate.num_trees}, sites={ts_relate.num_sites}, samples={ts_relate.num_samples}")

    # 6) lift
    if args.lift_metadata:
        print("[STEP 6] Lifting populations/individuals from truth into Relate TS ...")
        ts_lifted = lift_individuals_and_populations(ts, ts_relate, hap_nodes_ordered)
        lifted_path = out_prefix_path + ".lifted.trees"
        ts_lifted.dump(lifted_path)
        print(f"[INFO] Saved lifted TS: {lifted_path}")

    # cleanup
    if not args.keep_intermediate:
        for p in [sample_path, map_path, haps_gz_path]:
            if os.path.exists(p):
                os.remove(p)

    print("\n" + "=" * 60)
    print("[SUCCESS] Relate pipeline finished.")
    print(f"Output TS: {ts_path}")
    if args.lift_metadata:
        print(f"Lifted TS: {out_prefix_path}.lifted.trees")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
