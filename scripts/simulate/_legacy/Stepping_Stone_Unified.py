#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stepping_Stone_Unified.py

通用 Stepping-Stone 模型模拟器（msprime）。
特性：
- SampleSet(ploidy=2) 生成 diploid individuals
- 支持固定迁移率（mig_rate）
- 额外支持“分段迁移率”（multi-epoch migration schedule）
"""

import msprime
import argparse
import os


# ==========================
# 1. 参数解析配置
# ==========================

def get_args():
    parser = argparse.ArgumentParser(
        description="Run Stepping-Stone simulations with msprime."
    )

    # 结构参数
    parser.add_argument("--nrow", type=int, default=5, help="Number of rows in the grid (default: 5)")
    parser.add_argument("--ncol", type=int, default=5, help="Number of columns in the grid (default: 5)")

    # 群体参数
    parser.add_argument("--ne_deme", type=int, default=500, help="Ne per deme (default: 500)")
    parser.add_argument("--ne_ancestral", type=int, default=500, help="Ne of ancestral population (default: 500)")
    parser.add_argument("--split_time", type=int, default=100, help="Generations since split (default: 100)")

    # 迁移参数：固定 or 分段
    parser.add_argument("--mig_rate", type=float, default=0.01,
                        help="Constant migration rate between neighbors (default: 0.01)")

    # NEW: 分段迁移率（从现在往过去）
    # 例：--mig_change_times 100 400 --mig_epochs 0.002 0.05 0.01
    parser.add_argument("--mig_change_times", type=int, nargs="*", default=None,
                        help="Times (gens) where migration rate changes, increasing. Example: 100 400")
    parser.add_argument("--mig_epochs", type=float, nargs="*", default=None,
                        help="Migration rate for each epoch (present->past). "
                             "Must have len = len(mig_change_times)+1. Example: 0.002 0.05 0.01")

    # 采样与序列参数
    parser.add_argument("--n_dip", type=int, default=50, help="Diploid samples per deme (default: 50)")
    parser.add_argument("--seq_len", type=int, default=int(30e6), help="Sequence length in bp (default: 30,000,000)")

    # 遗传参数
    parser.add_argument("--mu", type=float, default=1.25e-8, help="Mutation rate (per bp per generation)")
    parser.add_argument("--rec", type=float, default=1e-8, help="Recombination rate (per bp per generation)")

    # 模型/系统参数
    parser.add_argument("--model", type=str, default="dtwf", choices=["dtwf", "hudson"],
                        help="Ancestry model: dtwf or hudson (default: dtwf)")
    parser.add_argument("--seed", type=int, default=2025, help="Random seed")
    parser.add_argument("--output", type=str, required=True, help="Output .trees filename")

    return parser.parse_args()


def validate_args(args):
    if args.nrow <= 0 or args.ncol <= 0:
        raise ValueError("nrow and ncol must be positive integers.")
    if args.ne_deme <= 0 or args.ne_ancestral <= 0:
        raise ValueError("ne_deme and ne_ancestral must be positive.")
    if args.split_time <= 0:
        raise ValueError("split_time must be > 0 (generations).")

    if not (0.0 <= args.mig_rate < 1.0):
        raise ValueError("mig_rate must be in [0, 1).")

    if args.n_dip <= 0:
        raise ValueError("n_dip must be a positive integer.")
    if args.seq_len <= 0:
        raise ValueError("seq_len must be a positive integer (bp).")
    if args.mu < 0 or args.rec < 0:
        raise ValueError("mu and rec must be non-negative.")
    if args.seed < 0:
        raise ValueError("seed must be non-negative.")

    # 分段迁移率合法性
    if (args.mig_change_times is None) != (args.mig_epochs is None):
        raise ValueError("mig_change_times and mig_epochs must be provided together (or both omitted).")

    if args.mig_change_times is not None and args.mig_epochs is not None:
        if len(args.mig_epochs) != len(args.mig_change_times) + 1:
            raise ValueError("len(mig_epochs) must equal len(mig_change_times)+1.")
        if any(t <= 0 for t in args.mig_change_times):
            raise ValueError("All mig_change_times must be > 0.")
        if sorted(args.mig_change_times) != list(args.mig_change_times):
            raise ValueError("mig_change_times must be strictly increasing.")
        if any(r < 0 or r >= 1.0 for r in args.mig_epochs):
            raise ValueError("All mig_epochs rates must be in [0,1).")
        if args.mig_change_times[-1] >= args.split_time:
            raise ValueError("All mig_change_times must be < split_time.")


# ==========================
# 2. 辅助函数
# ==========================

def neighbor_pairs(nrow, ncol):
    """
    返回 i<j 的无向邻接对（4-neighborhood）。
    之后设置迁移时对每个对做双向即可。
    """
    n_demes = nrow * ncol

    def neighbors(idx):
        r, c = divmod(idx, ncol)
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            rr, cc = r + dr, c + dc
            if 0 <= rr < nrow and 0 <= cc < ncol:
                yield rr * ncol + cc

    pairs = []
    for i in range(n_demes):
        for j in neighbors(i):
            if j > i:
                pairs.append((i, j))
    return pairs


def apply_migration_schedule(dem, pairs, mig_rate_at_present, mig_change_times=None, mig_epochs=None):
    """
    在 demography 上设置迁移率：
    - 若 mig_change_times/mig_epochs 为空：使用固定 mig_rate_at_present
    - 否则：按 epoch 设置（present->past），在 change_times 处更新所有邻接边的迁移率
      例：change_times=[100,400], epochs=[0.002,0.05,0.01]
      表示：t in [0,100):0.002; [100,400):0.05; [400,split):0.01
    """
    # 先设置 present 的迁移率
    base_rate = mig_epochs[0] if (mig_epochs is not None) else mig_rate_at_present

    for i, j in pairs:
        dem.set_migration_rate(f"deme_{i}", f"deme_{j}", base_rate)
        dem.set_migration_rate(f"deme_{j}", f"deme_{i}", base_rate)

    if mig_change_times is None or mig_epochs is None:
        return

    # msprime Demography 需要支持 add_migration_rate_change
    if not hasattr(dem, "add_migration_rate_change"):
        raise RuntimeError(
            "Your msprime version does not support Demography.add_migration_rate_change. "
            "Please upgrade msprime to a newer version (>=1.1 typically)."
        )

    # 在每个 change_time 处把邻接边迁移率改为下一段 rate
    for t, rate in zip(mig_change_times, mig_epochs[1:]):
        for i, j in pairs:
            dem.add_migration_rate_change(time=t, rate=rate, source=f"deme_{i}", dest=f"deme_{j}")
            dem.add_migration_rate_change(time=t, rate=rate, source=f"deme_{j}", dest=f"deme_{i}")


# ==========================
# 3. 构建 Demography
# ==========================

def build_demography(args):
    n_demes = args.nrow * args.ncol
    dem = msprime.Demography()

    # 祖先群体
    dem.add_population(name="ancestral", initial_size=args.ne_ancestral)

    # 子群体
    for k in range(n_demes):
        dem.add_population(name=f"deme_{k}", initial_size=args.ne_deme)

    # 迁移设置（固定 or 分段）
    pairs = neighbor_pairs(args.nrow, args.ncol)
    apply_migration_schedule(
        dem,
        pairs=pairs,
        mig_rate_at_present=args.mig_rate,
        mig_change_times=args.mig_change_times,
        mig_epochs=args.mig_epochs,
    )

    # 分裂事件（向过去回溯：在 split_time 合并到 ancestral）
    dem.add_population_split(
        time=args.split_time,
        derived=[f"deme_{k}" for k in range(n_demes)],
        ancestral="ancestral",
    )

    return dem


# ==========================
# 4. 模拟主逻辑
# ==========================

def simulate(args):
    dem = build_demography(args)
    n_demes = args.nrow * args.ncol

    sample_sets = [
        msprime.SampleSet(
            num_samples=args.n_dip,
            population=f"deme_{k}",
            ploidy=2,
            time=0
        )
        for k in range(n_demes)
    ]

    total_dip = n_demes * args.n_dip
    total_hap = total_dip * 2

    print(f"--- Configuration ---")
    print(f"Grid: {args.nrow}x{args.ncol} ({n_demes} demes)")
    print(f"Ne(deme)={args.ne_deme}, Ne(anc)={args.ne_ancestral}")
    print(f"Split time: {args.split_time} gen")
    if args.mig_change_times and args.mig_epochs:
        print(f"Migration schedule:")
        # 例：epochs=[a,b,c], change=[t1,t2]
        # -> [0,t1):a; [t1,t2):b; [t2,split):c
        starts = [0] + list(args.mig_change_times)
        ends = list(args.mig_change_times) + [args.split_time]
        for s, e, r in zip(starts, ends, args.mig_epochs):
            print(f"  [{s},{e}): m={r}")
    else:
        print(f"mig_rate (constant): {args.mig_rate}")
    print(f"Samples: {args.n_dip} diploids/deme -> total {total_dip} diploids ({total_hap} hap nodes)")
    print(f"Seq Len: {args.seq_len/1e6:.1f} Mb, rec={args.rec}, mu={args.mu}")
    print(f"Model: {args.model}, seed={args.seed}")
    print(f"Output: {args.output}")
    print("---------------------")

    print("Simulating ancestry...", flush=True)
    ts_anc = msprime.sim_ancestry(
        samples=sample_sets,
        demography=dem,
        recombination_rate=args.rec,
        sequence_length=args.seq_len,
        model=args.model,
        random_seed=args.seed,
    )

    print("Simulating mutations...", flush=True)
    ts_mut = msprime.sim_mutations(
        ts_anc,
        rate=args.mu,
        model=msprime.BinaryMutationModel(),
        random_seed=args.seed + 1,
    )

    return ts_mut


# ==========================
# 5. 入口
# ==========================

def main():
    args = get_args()
    validate_args(args)

    output_dir = os.path.dirname(args.output)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        print(f"Created directory: {output_dir}")

    ts = simulate(args)
    ts.dump(args.output)

    print(f"\nDone! Saved to {args.output}")
    print(f"#Individuals: {ts.num_individuals}")
    print(f"#Samples(hap nodes): {ts.num_samples}")
    print(f"#Trees: {ts.num_trees}")
    print(f"#Sites: {ts.num_sites}")


if __name__ == "__main__":
    main()
