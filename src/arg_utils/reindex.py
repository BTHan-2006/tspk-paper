from __future__ import annotations

import os
import shutil
from typing import Optional, Tuple


def count_mut_rows(mut_path: str) -> int:
    n = 0
    with open(mut_path, "r", encoding="utf-8") as f:
        first = True
        for raw in f:
            if first:
                first = False
                continue
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            n += 1
    return n


def rewrite_anc(
    anc_path: str,
    tmp_path: str,
    max_idx: Optional[int] = None,
) -> Tuple[int, int, int, int, int]:
    with open(anc_path, "r", encoding="utf-8") as fin:
        lines = fin.readlines()

    if len(lines) < 2:
        raise ValueError(f"anc seems too short: {anc_path}")

    header_hap = lines[0]
    body = lines[2:]

    n_trees = 0
    first_old_idx = None
    min_new_idx = None
    max_new_idx_seen = None
    n_dropped = 0
    offset = None
    kept_lines = []

    for line_no, raw in enumerate(body, start=3):
        line = raw.rstrip("\n")
        if not line:
            continue

        c = line.find(":")
        if c < 0:
            raise ValueError(f"Malformed anc line (missing ':') at line {line_no}")

        idx_str = line[:c].strip()
        try:
            old_idx = int(idx_str)
        except ValueError as exc:
            raise ValueError(
                f"Malformed anc tree index at line {line_no}: '{idx_str}'"
            ) from exc

        if old_idx == -1:
            kept_lines.append(raw if raw.endswith("\n") else raw + "\n")
            continue

        if offset is None:
            offset = old_idx
            first_old_idx = old_idx

        new_idx = old_idx - offset
        if new_idx < 0:
            raise ValueError(
                f"Negative local anc index at line {line_no}: "
                f"old={old_idx}, offset={offset}"
            )

        if max_idx is not None and new_idx > max_idx:
            n_dropped += 1
            continue

        if min_new_idx is None or new_idx < min_new_idx:
            min_new_idx = new_idx
        if max_new_idx_seen is None or new_idx > max_new_idx_seen:
            max_new_idx_seen = new_idx

        kept_lines.append(f"{new_idx}{line[c:]}\n")
        n_trees += 1

    if n_trees <= 0:
        raise ValueError("no valid tree rows left after anc reindex")

    with open(tmp_path, "w", encoding="utf-8") as fout:
        fout.write(header_hap)
        fout.write(f"NUM_TREES {n_trees}\n")
        fout.writelines(kept_lines)

    return n_trees, int(first_old_idx), int(min_new_idx), int(max_new_idx_seen), n_dropped


def rewrite_mut(mut_path: str, tmp_path: str) -> Tuple[int, int, int]:
    n_variants = 0
    first_old = None
    last_old = None

    with open(mut_path, "r", encoding="utf-8") as fin, open(
        tmp_path, "w", encoding="utf-8"
    ) as fout:
        first_line = True
        new_idx = 0
        for raw in fin:
            line = raw.rstrip("\n")

            if first_line:
                first_line = False
                fout.write(raw)
                continue

            if not line:
                fout.write(raw)
                continue

            if line.startswith("#"):
                fout.write(raw)
                continue

            semi = line.find(";")
            if semi < 0:
                raise ValueError(f"Malformed mut line without ';': {line[:120]}")

            old_snp_str = line[:semi]
            try:
                old_snp = int(old_snp_str)
            except ValueError as exc:
                raise ValueError(
                    f"Malformed snp field (expected int), got '{old_snp_str}'"
                ) from exc

            if first_old is None:
                first_old = old_snp
            last_old = old_snp

            fout.write(f"{new_idx}{line[semi:]}\n")
            new_idx += 1
            n_variants += 1

    if first_old is None:
        first_old = -1
        last_old = -1
    return n_variants, first_old, last_old


def rewrite_anc_inplace(
    anc_path: str,
    mut_path: str = "",
    backup_suffix: str = ".bak_before_reindex",
    overwrite_backup: bool = False,
) -> Tuple[int, int, int, int, int]:
    anc_path = os.path.abspath(anc_path)
    tmp_path = anc_path + ".tmp_reindex"
    backup_path = anc_path + backup_suffix

    max_idx = None
    if mut_path:
        max_idx = count_mut_rows(os.path.abspath(mut_path)) - 1
        if max_idx < 0:
            raise ValueError(f"mut has no variant rows: {mut_path}")

    stats = rewrite_anc(anc_path, tmp_path, max_idx=max_idx)

    if os.path.exists(backup_path):
        if overwrite_backup:
            os.remove(backup_path)
        else:
            raise FileExistsError(f"backup exists, refuse to overwrite: {backup_path}")

    shutil.copy2(anc_path, backup_path)
    os.replace(tmp_path, anc_path)
    return stats


def rewrite_mut_inplace(
    mut_path: str,
    backup_suffix: str = ".bak_before_reindex",
    overwrite_backup: bool = False,
) -> Tuple[int, int, int]:
    mut_path = os.path.abspath(mut_path)
    tmp_path = mut_path + ".tmp_reindex"
    backup_path = mut_path + backup_suffix

    stats = rewrite_mut(mut_path, tmp_path)

    if os.path.exists(backup_path):
        if overwrite_backup:
            os.remove(backup_path)
        else:
            raise FileExistsError(f"backup exists, refuse to overwrite: {backup_path}")

    shutil.copy2(mut_path, backup_path)
    os.replace(tmp_path, mut_path)
    return stats
