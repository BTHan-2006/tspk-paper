#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os

import tskit


def population_label(ts: tskit.TreeSequence, pop_id: int) -> str:
    if pop_id < 0:
        return "unknown"
    try:
        pop = ts.population(pop_id)
    except Exception:
        return f"pop{pop_id}"
    md = pop.metadata
    if isinstance(md, dict):
        name = md.get("name", "")
        if str(name).strip() != "":
            return str(name).strip()
    return f"pop{pop_id}"


def main() -> int:
    ap = argparse.ArgumentParser(description="Build a simulation label TSV from a truth tree sequence.")
    ap.add_argument("--tree", required=True)
    ap.add_argument("--out_tsv", required=True)
    args = ap.parse_args()

    ts = tskit.load(args.tree)
    sample_set = set(ts.samples())
    out_tsv = os.path.abspath(args.out_tsv)
    out_dir = os.path.dirname(out_tsv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(out_tsv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["sample_id", "population", "superpopulation"])
        for ind_id in range(ts.num_individuals):
            ind = ts.individual(ind_id)
            sample_nodes = [u for u in ind.nodes if u in sample_set]
            if len(sample_nodes) == 0:
                continue
            pop_id = ts.node(sample_nodes[0]).population
            pop_name = population_label(ts, pop_id)
            w.writerow([f"ind{ind_id}", pop_name, pop_name])

    print(f"[DONE] wrote: {out_tsv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
