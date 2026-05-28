#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from typing import Dict, List, Tuple


def fail(msg: str, code: int = 1) -> None:
    print(f"[ERROR] {msg}", file=sys.stderr)
    raise SystemExit(code)


def norm_name(s: str) -> str:
    return s.strip().lower().replace("-", "_")


def parse_panel(panel_path: str) -> Tuple[Dict[str, Tuple[str, str]], Dict[str, object]]:
    with open(panel_path, "r", encoding="utf-8") as f:
        raw = [ln.strip() for ln in f if ln.strip() and (not ln.startswith("#"))]

    if len(raw) == 0:
        fail(f"panel file is empty: {panel_path}")

    first = raw[0].split()
    first_norm = [norm_name(x) for x in first]

    sample_alias = {"sample", "sample_id", "sampleid", "id", "id_1"}
    pop_alias = {"population", "pop"}
    super_alias = {"superpopulation", "super_population", "super_pop", "superpop", "super_pop_code"}

    has_header = any(x in sample_alias for x in first_norm) and (
        any(x in pop_alias for x in first_norm) or any(x in super_alias for x in first_norm)
    )

    if has_header:
        header = first_norm
        rows = [ln.split() for ln in raw[1:]]
    else:
        header = ["sample", "population", "superpopulation"]
        rows = [ln.split() for ln in raw]

    def find_idx(cands: set[str]) -> int | None:
        for i, h in enumerate(header):
            if h in cands:
                return i
        return None

    i_sample = find_idx(sample_alias)
    i_pop = find_idx(pop_alias)
    i_super = find_idx(super_alias)

    if i_sample is None:
        i_sample = 0
    if i_pop is None:
        i_pop = 1 if len(header) > 1 else None
    if i_super is None:
        i_super = 2 if len(header) > 2 else None

    if i_pop is None or i_super is None:
        fail(
            "Cannot locate population/superpopulation columns in panel. "
            f"Header interpreted as: {header}"
        )

    out: Dict[str, Tuple[str, str]] = {}
    dup_conflict = 0
    bad_rows = 0
    need_max = max(i_sample, i_pop, i_super)
    for r in rows:
        if len(r) <= need_max:
            bad_rows += 1
            continue
        sid = r[i_sample].strip()
        pop = r[i_pop].strip()
        sup = r[i_super].strip()
        if sid == "":
            bad_rows += 1
            continue
        if sid in out and out[sid] != (pop, sup):
            dup_conflict += 1
        out[sid] = (pop, sup)

    meta = {
        "panel_has_header": has_header,
        "panel_header_used": header,
        "panel_sample_col_idx": i_sample,
        "panel_population_col_idx": i_pop,
        "panel_superpopulation_col_idx": i_super,
        "panel_bad_rows_skipped": bad_rows,
        "panel_duplicate_conflicts": dup_conflict,
    }
    return out, meta


def get_bcf_samples(bcf_path: str) -> List[str]:
    if shutil.which("bcftools") is None:
        fail(
            "bcftools not found in PATH. Install it first or omit --bcf if BCF-ordered labels are not needed."
        )
    cmd = ["bcftools", "query", "-l", bcf_path]
    try:
        p = subprocess.run(cmd, check=True, text=True, capture_output=True)
    except subprocess.CalledProcessError as e:
        fail(f"bcftools failed on BCF: {bcf_path}\nstdout={e.stdout}\nstderr={e.stderr}")
    sids = [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]
    if len(sids) == 0:
        fail(f"no samples found in BCF: {bcf_path}")
    return sids


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Prepare a lightweight 1000G label TSV from the sample panel, optionally ordered by a BCF sample list."
    )
    ap.add_argument("--panel", required=True, help="integrated_call_samples_v3.20130502.ALL.panel path")
    ap.add_argument("--out_tsv", required=True, help="Output TSV path")
    ap.add_argument(
        "--bcf",
        default="",
        help="Optional BCF path. If provided, output rows follow BCF sample order.",
    )
    ap.add_argument("--expect_n", type=int, default=2504)
    ap.add_argument("--strict", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    panel = os.path.abspath(args.panel)
    out_tsv = os.path.abspath(args.out_tsv)
    out_dir = os.path.dirname(out_tsv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    panel_map, panel_meta = parse_panel(panel)
    panel_ids = list(panel_map.keys())

    missing_in_panel: List[str] = []
    if args.bcf:
        bcf = os.path.abspath(args.bcf)
        bcf_samples = get_bcf_samples(bcf)
        ordered_ids = []
        for sid in bcf_samples:
            if sid in panel_map:
                ordered_ids.append(sid)
            else:
                missing_in_panel.append(sid)
    else:
        bcf = ""
        bcf_samples = []
        ordered_ids = panel_ids

    with open(out_tsv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["sample_id", "population", "superpopulation"])
        for sid in ordered_ids:
            pop, sup = panel_map[sid]
            w.writerow([sid, pop, sup])

    summary = {
        "utc_time": datetime.now(timezone.utc).isoformat(),
        "panel_path": panel,
        "bcf_path": bcf,
        "expect_n": int(args.expect_n),
        "panel_n_samples": len(panel_map),
        "bcf_n_samples": len(bcf_samples),
        "rows_written": len(ordered_ids),
        "ordered_by_bcf": bool(args.bcf),
        "missing_in_panel_n": len(missing_in_panel),
        "panel_parse_meta": panel_meta,
        "output_tsv": out_tsv,
    }
    with open(os.path.splitext(out_tsv)[0] + ".summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"[DONE] wrote: {out_tsv}")
    print(f"[INFO] rows_written={len(ordered_ids)} ordered_by_bcf={bool(args.bcf)}")
    if args.strict:
        ok_n = len(ordered_ids) == int(args.expect_n)
        ok_missing = len(missing_in_panel) == 0
        if not (ok_n and ok_missing):
            fail(
                f"strict checks failed: rows_written={len(ordered_ids)} expect_n={args.expect_n} "
                f"missing_in_panel_n={len(missing_in_panel)}",
                code=2,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
