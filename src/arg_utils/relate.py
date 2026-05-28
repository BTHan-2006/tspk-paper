from __future__ import annotations

import os
import subprocess
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import tskit


def run_cmd(cmd: Sequence[object], desc: str = "", cwd: str | None = None) -> None:
    cmd = [str(x) for x in cmd]
    if desc:
        print(f"[CMD] {desc}")
    if cwd:
        print(f"  [cwd] {cwd}")
    print("  " + " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def ensure_exists(path: str, kind: str = "file") -> None:
    if kind == "file" and not os.path.isfile(path):
        raise FileNotFoundError(f"Not found: {path}")
    if kind == "dir" and not os.path.isdir(path):
        raise FileNotFoundError(f"Not found: {path}")


def load_varset_npz(path: str) -> Tuple[np.ndarray, np.ndarray]:
    d = np.load(path, allow_pickle=True)
    keys = set(d.files)

    if "obss" not in keys:
        raise KeyError(f"{path} does not contain key 'obss'")

    obss = np.array(d["obss"], dtype=int)
    obss.sort()

    if "bp_pos" in keys:
        bp_pos_all = np.array(d["bp_pos"], dtype=int)
    elif "positions" in keys:
        bp_pos_all = np.ceil(np.array(d["positions"], dtype=float)).astype(int)
    else:
        raise KeyError(f"{path} must contain 'bp_pos' or 'positions'")

    return obss, bp_pos_all


def get_hap_order_from_truth(
    ts_truth: tskit.TreeSequence,
) -> Tuple[List[int], List[int]]:
    samples = ts_truth.samples()
    sample_set = set(samples)
    sample_index = {u: i for i, u in enumerate(samples)}

    hap_nodes_ordered: List[int] = []
    ind_ids: List[int] = []

    if ts_truth.num_individuals > 0:
        ok = True
        for ind_id in range(ts_truth.num_individuals):
            ind = ts_truth.individual(ind_id)
            nodes = [n for n in ind.nodes if n in sample_set]
            if len(nodes) != 2:
                ok = False
                break
            nodes.sort(key=lambda x: sample_index[x])
            hap_nodes_ordered.extend(nodes)
            ind_ids.append(ind_id)

        if ok and len(hap_nodes_ordered) == ts_truth.num_samples:
            return hap_nodes_ordered, ind_ids

    if ts_truth.num_samples % 2 != 0:
        raise ValueError("Odd number of samples; cannot form diploids.")
    return list(samples), list(range(ts_truth.num_samples // 2))


def write_sample_file(sample_path: str, n_ind: int) -> None:
    with open(sample_path, "w", encoding="utf-8") as f:
        f.write("ID_1 ID_2 missing\n")
        f.write("0 0 0\n")
        for i in range(int(n_ind)):
            sid = f"IND{i}"
            f.write(f"{sid} {sid} 0\n")


def write_map_file(map_path: str, seq_len_bp: int, rec_rate_per_bp: float) -> None:
    seq_len_bp = int(seq_len_bp)
    rate_cm_per_mb = float(rec_rate_per_bp) * 1e8

    with open(map_path, "w", encoding="utf-8") as f:
        f.write("pos COMBINED_rate Genetic_Map\n")
        for p in (0, seq_len_bp):
            gpos_cm = p * float(rec_rate_per_bp) * 100.0
            f.write(f"{int(p)} {rate_cm_per_mb:.10g} {gpos_cm:.10g}\n")


def write_haps_file(
    ts: tskit.TreeSequence,
    obss: Sequence[int],
    bp_pos_all: Sequence[int],
    haps_path: str,
    chrom: int = 1,
    hap_nodes_ordered: Sequence[int] | None = None,
) -> Dict[str, Any]:
    seq_len = int(ts.sequence_length)
    samples = ts.samples()
    sample_index = {u: i for i, u in enumerate(samples)}

    if hap_nodes_ordered is None:
        hap_nodes_ordered, _ = get_hap_order_from_truth(ts)

    hap_col_order = [sample_index[int(u)] for u in hap_nodes_ordered]

    obss_arr = np.array(obss, dtype=int, copy=True)
    obss_arr.sort()
    bp_pos_arr = np.array(bp_pos_all, dtype=int, copy=False)
    n_expected = int(obss_arr.size)
    obs_ptr = 0

    with open(haps_path, "w", encoding="utf-8") as f:
        for site_id, var in enumerate(ts.variants()):
            if obs_ptr >= n_expected:
                break

            target_site = int(obss_arr[obs_ptr])
            if site_id < target_site:
                continue
            if site_id != target_site:
                raise RuntimeError(
                    f"Expected site {target_site} but reached {site_id}; "
                    "obss not consistent?"
                )

            pos_bp = int(bp_pos_arr[site_id]) + 1
            pos_bp = min(max(pos_bp, 1), seq_len)

            g = var.genotypes[hap_col_order].astype(np.int8, copy=False)
            if not np.all((g == 0) | (g == 1)):
                raise ValueError(f"Non-binary genotypes at site index {site_id}")

            snp_id = f"s{site_id}"
            line = (
                f"{int(chrom)} {snp_id} {pos_bp} A T "
                + " ".join(str(int(x)) for x in g)
                + "\n"
            )
            f.write(line)
            obs_ptr += 1

    if obs_ptr != n_expected:
        raise RuntimeError(f"Wrote {obs_ptr} observed SNPs but expected {n_expected}")

    return {
        "n_written": int(obs_ptr),
        "n_expected": int(n_expected),
        "hap_nodes_ordered": np.array(hap_nodes_ordered, dtype=np.int32),
        "hap_col_order": np.array(hap_col_order, dtype=np.int32),
    }


def run_relate_all(
    relate_bin: str,
    out_dir: str,
    out_name: str,
    mut_rate: float,
    pop_size_hap: int,
    memory: float,
    haps_gz_path: str,
    sample_path: str,
    map_path: str,
    seed: int,
) -> None:
    cmd = [
        relate_bin,
        "--mode",
        "All",
        "-m",
        mut_rate,
        "-N",
        pop_size_hap,
        "--memory",
        memory,
        "--haps",
        os.path.basename(haps_gz_path),
        "--sample",
        os.path.basename(sample_path),
        "--map",
        os.path.basename(map_path),
        "--seed",
        seed,
        "-o",
        out_name,
    ]
    run_cmd(cmd, "Relate", cwd=out_dir)


def convert_to_tree_sequence(
    relate_ff_bin: str,
    out_dir: str,
    out_name: str,
) -> None:
    cmd = [
        relate_ff_bin,
        "--mode",
        "ConvertToTreeSequence",
        "-i",
        out_name,
        "-o",
        out_name,
    ]
    run_cmd(cmd, "RelateFileFormats ConvertToTreeSequence", cwd=out_dir)
