from __future__ import annotations

import gzip
import os
import subprocess
from typing import Optional, Sequence, Tuple

import numpy as np


def read_ids(path: str) -> np.ndarray:
    ids = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            ids.append((parts[0], parts[1]))
    return np.array(ids, dtype=object)


def load_grm_bin(prefix: str):
    id_path = prefix + ".grm.id"
    grm_path = prefix + ".grm.bin"
    n_path = prefix + ".grm.N.bin"

    if not (
        os.path.exists(id_path)
        and os.path.exists(grm_path)
        and os.path.exists(n_path)
    ):
        return None

    ids = read_ids(id_path)
    n = ids.shape[0]
    tri = n * (n + 1) // 2

    vals = np.fromfile(grm_path, dtype=np.float32)
    if vals.size != tri:
        raise RuntimeError(f"Unexpected grm.bin length: got {vals.size}, expected {tri}")

    K = np.zeros((n, n), dtype=np.float64)
    idx = 0
    for i in range(n):
        K[i, : i + 1] = vals[idx : idx + i + 1]
        idx += i + 1
    K = K + np.tril(K, -1).T

    nvals = np.fromfile(n_path, dtype=np.float32)
    Nmat = None
    if nvals.size == tri:
        Nmat = np.zeros((n, n), dtype=np.float64)
        idx = 0
        for i in range(n):
            Nmat[i, : i + 1] = nvals[idx : idx + i + 1]
            idx += i + 1
        Nmat = Nmat + np.tril(Nmat, -1).T

    return K, ids, "plink2_make-grm-bin", Nmat


def load_rel_square(prefix: str):
    id_path = prefix + ".rel.id"
    rel_path = prefix + ".rel"
    rel_gz_path = prefix + ".rel.gz"

    if not os.path.exists(id_path):
        return None

    if os.path.exists(rel_gz_path):
        opener = lambda p: gzip.open(p, "rt", encoding="utf-8")
        path = rel_gz_path
    elif os.path.exists(rel_path):
        opener = lambda p: open(p, "r", encoding="utf-8")
        path = rel_path
    else:
        return None

    ids = read_ids(id_path)
    n = ids.shape[0]
    rows = []

    def is_float(x: str) -> bool:
        try:
            float(x)
            return True
        except Exception:
            return False

    with opener(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            toks = line.split()

            if len(toks) == n + 1 and (not is_float(toks[0])) and all(
                is_float(x) for x in toks[1:]
            ):
                toks = toks[1:]
            elif len(toks) == n and all(is_float(x) for x in toks):
                pass
            else:
                if any(is_float(x) for x in toks):
                    if len(toks) > 1 and len(toks[1:]) == n and all(
                        is_float(x) for x in toks[1:]
                    ):
                        toks = toks[1:]
                    else:
                        continue
                else:
                    continue

            arr = np.fromiter((float(x) for x in toks), dtype=np.float64, count=n)
            if arr.size == n:
                rows.append(arr)

    if len(rows) != n:
        raise RuntimeError(f"Unexpected rel rows: got {len(rows)} rows, expected {n}")

    K = np.vstack(rows)
    return K, ids, "plink2_make-rel_square", None


def load_plink_matrix(prefix: str):
    res = load_grm_bin(prefix)
    if res is None:
        res = load_rel_square(prefix)
    if res is None:
        raise RuntimeError(
            f"Cannot find PLINK outputs for prefix={prefix}. "
            "Expected .grm.bin/.grm.N.bin/.grm.id or .rel(.gz)/.rel.id"
        )
    return res


def save_plink_matrix_npz(
    out_npz: str,
    K: np.ndarray,
    ids: np.ndarray,
    source: str,
    Nmat: Optional[np.ndarray] = None,
) -> str:
    out_dir = os.path.dirname(os.path.abspath(out_npz))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(out_npz, K=K, ids=ids, source=source, Nmat=Nmat)
    return out_npz


def convert_plink_to_npz(plink_prefix: str, out_npz: str) -> str:
    K, ids, source, Nmat = load_plink_matrix(plink_prefix)
    return save_plink_matrix_npz(
        out_npz=out_npz,
        K=K,
        ids=ids,
        source=source,
        Nmat=Nmat,
    )


def detect_grm_mode(plink2_bin: str = "plink2") -> str:
    res = subprocess.run(
        [plink2_bin, "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    help_text = (res.stdout or "") + "\n" + (res.stderr or "")

    if "--make-grm-bin" in help_text:
        return "grm-bin"
    if "--make-rel" in help_text:
        return "rel-square"
    raise RuntimeError(f"{plink2_bin} missing --make-grm-bin/--make-rel support")


def build_region_tag(first_bp: int, last_bp: int) -> str:
    return f"{int(first_bp)}_{int(last_bp)}"


def build_grm_npz_name(
    chrom: int | str,
    region_tag: Optional[str] = None,
    ld_pruned: bool = False,
    label: Optional[str] = None,
) -> str:
    chrom_s = str(chrom)
    if region_tag is None:
        stem = f"K_grm_chr{chrom_s}_all"
    elif label is None or str(label).strip() in ("", "sub"):
        stem = f"K_grm_chr{chrom_s}_sub_{region_tag}"
    else:
        stem = f"K_grm_chr{chrom_s}_{str(label).strip()}_{region_tag}"

    if ld_pruned:
        stem += "_ldpruned"
    return stem + ".npz"
