#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
export_subset_vcf.py

从 truth .trees + variant_sets.npz 导出指定子集的 VCF，供 PLINK2 计算 GRM / LD-prune。

设计要点：
- 样本列按 ts.individuals 顺序输出（0..N_dip-1），保证和你后续 diploid-level kernel 顺序一致
- 变异 ID 固定为 "s<site_id>"，便于 prune.in 反查
- VCF 的 POS 用 site_id+1（保证唯一，避免 float position 转 int 导致重复位置）
"""

import argparse
import os
import sys
import numpy as np
import tskit


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tree", required=True, help="Input .trees")
    p.add_argument("--varset", required=True, help="variant_sets.npz")
    p.add_argument("--subset", required=True,
                   choices=["all01", "commons", "rares", "obss"],
                   help="Which subset in varset to export")
    p.add_argument("--out_vcf", required=True, help="Output .vcf path (plain text)")
    p.add_argument("--chrom", default="1", help="CHROM field in VCF (default: 1)")
    return p.parse_args()


def main():
    args = get_args()

    if not os.path.exists(args.tree):
        print(f"[ERROR] missing tree: {args.tree}")
        sys.exit(1)
    if not os.path.exists(args.varset):
        print(f"[ERROR] missing varset: {args.varset}")
        sys.exit(1)

    out_dir = os.path.dirname(os.path.abspath(args.out_vcf))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    ts = tskit.load(args.tree)
    d = np.load(args.varset, allow_pickle=True)

    if args.subset not in d.files:
        print(f"[ERROR] subset '{args.subset}' not found in varset. available={d.files}")
        sys.exit(1)

    site_idx = np.asarray(d[args.subset], dtype=np.int64)
    if site_idx.size == 0:
        print(f"[ERROR] subset '{args.subset}' is empty.")
        sys.exit(1)

    # build selected mask over sites
    M = ts.num_sites
    sel = np.zeros(M, dtype=bool)
    sel[site_idx] = True

    # individuals -> (sample_index_0, sample_index_1)
    samples = ts.samples()
    node_to_sampindex = {node: i for i, node in enumerate(samples)}

    n_ind = ts.num_individuals
    if n_ind == 0:
        print("[ERROR] ts.num_individuals=0. Did you simulate with SampleSet(ploidy=2)?")
        sys.exit(1)

    ind_pairs = []
    sample_names = []
    for ind_id in range(n_ind):
        ind = ts.individual(ind_id)
        nodes = list(ind.nodes)
        if len(nodes) != 2:
            print(f"[ERROR] individual {ind_id} has {len(nodes)} nodes, expected 2.")
            sys.exit(1)
        try:
            a = node_to_sampindex[nodes[0]]
            b = node_to_sampindex[nodes[1]]
        except KeyError:
            print(f"[ERROR] individual {ind_id} nodes are not sample nodes.")
            sys.exit(1)

        ind_pairs.append((a, b))
        sample_names.append(f"ind{ind_id}")

    print(f"[INFO] Export subset={args.subset}, #sites={site_idx.size}, #dip={n_ind}")

    with open(args.out_vcf, "w", encoding="utf-8") as f:
        # minimal header
        f.write("##fileformat=VCFv4.2\n")
        f.write(f"##contig=<ID={args.chrom},length={int(ts.sequence_length)}>\n")
        f.write('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n')
        f.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT")
        for s in sample_names:
            f.write("\t" + s)
        f.write("\n")

        # iterate variants in site order
        for site_id, v in enumerate(ts.variants()):
            if site_id >= M:
                break
            if not sel[site_id]:
                continue

            # we assume biallelic01 already, but be defensive
            g = v.genotypes  # per-sample haploid calls
            # VCF fields
            chrom = args.chrom
            pos = site_id + 1  # unique & <= sequence_length
            vid = f"s{site_id}"
            ref = "A"
            alt = "G"
            qual = "."
            flt = "PASS"
            info = "."
            fmt = "GT"

            f.write(f"{chrom}\t{pos}\t{vid}\t{ref}\t{alt}\t{qual}\t{flt}\t{info}\t{fmt}")

            for a, b in ind_pairs:
                ga = int(g[a])
                gb = int(g[b])

                def allele(x):
                    if x in (0, 1):
                        return str(x)
                    return "."

                gt = allele(ga) + "/" + allele(gb)
                f.write("\t" + gt)

            f.write("\n")

    print(f"[DONE] wrote: {args.out_vcf}")


if __name__ == "__main__":
    main()
