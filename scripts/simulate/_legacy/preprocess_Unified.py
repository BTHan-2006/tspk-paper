#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
preprocess_Unified.py

从 .trees 中提取变异信息，生成 variant_sets.npz

改进点：
- MAC 采用 minor allele count（min(#1, N-#1)）
- 兼容缺失值 (-1)
- 位置去重按 bp=floor(position) 处理
- ✅ 输出 all01（所有 biallelic01 位点索引），便于后续 subset=all01
- ✅ observable 的“位置去重”只在候选集合内做，避免同 bp 的不合格位点抢占
"""

import numpy as np
import tskit
import os
import argparse
import sys


def get_args():
    parser = argparse.ArgumentParser(description="Preprocess tree sequence to generate variant sets.")

    parser.add_argument("--tree", type=str, required=True, help="Path to input .trees file")
    parser.add_argument("--out", type=str, required=True, help="Path to output .npz file")

    parser.add_argument("--ratio", type=float, default=0.20,
                        help="Fraction of observable variants to sample as observed (default: 0.20)")
    parser.add_argument("--min_mac", type=int, default=5,
                        help="Minimum minor-allele count (MAC) to be considered observable (default: 5)")
    parser.add_argument("--seed", type=int, default=2025, help="Random seed")

    return parser.parse_args()


def main():
    args = get_args()

    if not os.path.exists(args.tree):
        print(f"[ERROR] Input file not found: {args.tree}")
        sys.exit(1)

    if not (0 < args.ratio <= 1.0):
        print("[ERROR] --ratio must be in (0, 1].")
        sys.exit(1)

    if args.min_mac < 1:
        print("[ERROR] --min_mac must be >= 1.")
        sys.exit(1)

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    rng = np.random.default_rng(args.seed)

    print(f"Loading tree sequence from {args.tree} ...")
    ts = tskit.load(args.tree)

    N_hap_total = ts.num_samples
    N_dip = ts.num_individuals
    print(f"#individuals (diploid): {N_dip}")
    print(f"#samples (hap nodes)  : {N_hap_total}")
    print(f"#sites (ts.num_sites) : {ts.num_sites}")

    # 预分配（ts.num_sites 是上界；variants() 会按 site 走）
    positions = np.empty(ts.num_sites, dtype=np.float64)
    bp_pos = np.empty(ts.num_sites, dtype=np.int64)
    DAC1 = np.empty(ts.num_sites, dtype=np.int64)        # allele 1 count among observed genotypes
    N_obs = np.empty(ts.num_sites, dtype=np.int64)       # number of non-missing genotypes
    MAF = np.empty(ts.num_sites, dtype=np.float64)       # minor allele frequency
    MAC_minor = np.empty(ts.num_sites, dtype=np.int64)   # minor allele count
    biallelic01 = np.empty(ts.num_sites, dtype=bool)     # strict 0/1 biallelic & segregating

    print("Scanning variants and computing DAC/MAC/MAF/biallelic01 ...")
    idx = 0
    for v in ts.variants():
        g = v.genotypes  # allele indexes: 0,1,... or -1 for missing
        pos = float(v.position)

        # missing mask
        mask = (g != tskit.MISSING_DATA)
        n_obs = int(mask.sum())

        positions[idx] = pos
        bp_pos[idx] = int(np.floor(pos))

        if n_obs == 0:
            DAC1[idx] = 0
            N_obs[idx] = 0
            MAF[idx] = 0.0
            MAC_minor[idx] = 0
            biallelic01[idx] = False
            idx += 1
            continue

        g_obs = g[mask]
        # allele 1 count（BinaryMutationModel 下通常就是 0/1）
        dac1 = int(np.sum(g_obs == 1))
        p = dac1 / n_obs
        maf = min(p, 1.0 - p)
        mac_minor = int(min(dac1, n_obs - dac1))

        uniq = np.unique(g_obs)
        # biallelic 0/1 且多态（同时出现 0 和 1）
        is_bial01 = (uniq.size == 2) and np.all(np.isin(uniq, [0, 1]))

        DAC1[idx] = dac1
        N_obs[idx] = n_obs
        MAF[idx] = maf
        MAC_minor[idx] = mac_minor
        biallelic01[idx] = is_bial01

        idx += 1

    # 截断到实际长度（正常 idx == ts.num_sites）
    positions = positions[:idx]
    bp_pos = bp_pos[:idx]
    DAC1 = DAC1[:idx]
    N_obs = N_obs[:idx]
    MAF = MAF[:idx]
    MAC_minor = MAC_minor[:idx]
    biallelic01 = biallelic01[:idx]

    M_total = positions.shape[0]
    print(f"#sites scanned        : {M_total}")
    print(f"#biallelic 0/1 seg    : {int(biallelic01.sum())}")

    # ✅ all01（你后续 subset=all01 要用）
    all01 = np.where(biallelic01)[0].astype(np.int64)

    # commons / rares（用 MAF 和 minor MAC）
    commons = np.where((MAF >= 0.05) & biallelic01)[0].astype(np.int64)
    rares = np.where((MAC_minor >= 2) & (MAC_minor <= 5) & biallelic01)[0].astype(np.int64)
    print(f"#all01 (biallelic01)  : {all01.size}")
    print(f"#commons (MAF>=0.05)  : {commons.size}")
    print(f"#rares   (2<=MAC<=5)  : {rares.size}")

    # ------------------------------------------------------------
    # ✅ observable：只在“候选集合”内部做位置去重（关键修复点）
    # 候选条件：biallelic01 & MAC_minor>=min_mac
    # 位置去重：同 bp_pos 只保留候选集合里的第一个（positions 已排序）
    # ------------------------------------------------------------
    candidate_mask = biallelic01 & (MAC_minor >= args.min_mac)
    candidate = np.where(candidate_mask)[0].astype(np.int64)

    if candidate.size == 0:
        print("[ERROR] No candidate variants found! Try reducing --min_mac.")
        sys.exit(1)

    bp_cand = bp_pos[candidate]
    unique_in_cand = np.concatenate(([True], bp_cand[1:] != bp_cand[:-1]))
    observable = candidate[unique_in_cand].astype(np.int64)

    observable_mask = np.zeros(M_total, dtype=bool)
    observable_mask[observable] = True

    M_observable = observable.size
    print(f"#observable (MAC>={args.min_mac}, unique bp within candidates): {M_observable}")

    # 采样 observed 位点（用 maf*(1-maf) 作为权重，偏好中频信息位点）
    maf_obs = MAF[observable]
    eps = 1e-8
    maf_obs = np.clip(maf_obs, eps, 0.5)  # minor allele freq <= 0.5
    weights = maf_obs * (1.0 - maf_obs)
    wsum = float(weights.sum())
    if not np.isfinite(wsum) or wsum <= 0:
        weights = None  # 退化时均匀采样
    else:
        weights = weights / wsum

    M_obs = int(round(M_observable * args.ratio))
    M_obs = max(1, min(M_obs, M_observable))
    obss = rng.choice(observable, size=M_obs, replace=False, p=weights).astype(np.int64)
    obss.sort()

    print(f"#obs to sample (~{int(args.ratio*100)}%): {M_obs}")

    np.savez_compressed(
        args.out,
        positions=positions,
        bp_pos=bp_pos,
        DAC1=DAC1,
        MAC_minor=MAC_minor,
        MAF=MAF,
        N_obs=N_obs,
        biallelic01=biallelic01,

        # ✅ add all01
        all01=all01,
        commons=commons,
        rares=rares,

        observable=observable,
        observable_mask=observable_mask,
        obss=obss,

        N_hap_total=N_hap_total,
        N_dip=N_dip,
        MAC_MIN_OBS=args.min_mac,
        OBS_RATIO=args.ratio,
        SEED=args.seed,
    )

    print(f"Saved variant sets to {args.out}")


if __name__ == "__main__":
    main()
