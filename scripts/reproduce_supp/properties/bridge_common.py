#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import csv
import math
import os
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np
import tskit

try:
    from scipy import stats  # type: ignore
except Exception:  # pragma: no cover
    stats = None

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SRC_DIR = os.path.join(ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

from tspk.core import (  # type: ignore
    EPS_DIAG,
    INVFREQ_BETA,
    INVFREQ_EPS,
    add_partition_contrib,
    ancestor_at_time,
    diag_normalize_corr,
    exp_bin_weights,
    infer_sample_to_dip,
    infer_tmax_from_ts,
    make_time_grid_log,
)


DEFAULT_TAG = "ss5x5_A_split100_m0p01"
DEFAULT_SEED = 2011
DEFAULT_WINDOW_BP = 900_000
DEFAULT_N_WINDOWS = 30
DEFAULT_B = 32
DEFAULT_TAU_RATIOS = (0.1, 0.25, 1.0, 4.0)
DEFAULT_RIDGE = 1e-4
DEFAULT_XI = 1e-8
DEFAULT_THEORY_EPSILON = 0.05


def ensure_dir(path: str) -> None:
    if path and (not os.path.exists(path)):
        os.makedirs(path, exist_ok=True)


def fmt_ratio_token(x: float) -> str:
    s = ("%.6g" % float(x)).replace("-", "m").replace(".", "p")
    return s


def tau_dir_name(ratio: float) -> str:
    return f"tau_ratio_{fmt_ratio_token(float(ratio))}"


def load_windows_tsv(path: str) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with open(path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f, delimiter="\t")
        need = {"window_id", "idx0", "start", "end", "center"}
        if r.fieldnames is None or not need.issubset(set(r.fieldnames)):
            raise ValueError(f"windows tsv missing columns {sorted(need)}: {path}")
        for rec in r:
            rows.append(
                {
                    "window_id": str(rec["window_id"]).strip(),
                    "idx0": int(rec["idx0"]),
                    "start": int(rec["start"]),
                    "end": int(rec["end"]),
                    "center": float(rec["center"]),
                }
            )
    if len(rows) == 0:
        raise ValueError(f"empty windows list: {path}")
    rows.sort(key=lambda x: int(x["idx0"]))
    return rows


def chunk_indices(n_items: int, chunk_id: int, n_chunks: int) -> List[int]:
    if n_chunks <= 0:
        raise ValueError("n_chunks must be >0")
    if chunk_id < 0 or chunk_id >= n_chunks:
        raise ValueError(f"chunk_id must be in [0,{n_chunks - 1}]")
    return [i for i in range(int(n_items)) if (i % n_chunks) == chunk_id]


def build_global_design(
    full_infer_trees: str,
    B: int,
    tau_ratios: Sequence[float],
    tmax_mode: str = "full",
    tmax_fixed: float = float("inf"),
    tmax_q: float = 0.95,
) -> Dict[str, object]:
    ts = tskit.load(full_infer_trees)
    mode = str(tmax_mode)
    if np.isinf(float(tmax_fixed)) and mode == "fixed":
        mode = "full"
    tmax_eff, tmax_meta = infer_tmax_from_ts(
        ts, mode=mode, tmax_fixed=float(tmax_fixed), q=float(tmax_q)
    )
    t_grid = make_time_grid_log(tmax_eff=float(tmax_eff), B=int(B))
    tau_ratios_arr = np.asarray([float(x) for x in tau_ratios], dtype=np.float64)
    tau_values = tau_ratios_arr * float(tmax_eff)
    q_stack = []
    w_stack = []
    for tau in tau_values:
        q_bins, w_density = exp_bin_weights(t_grid, tau=float(tau))
        q_stack.append(q_bins)
        w_stack.append(w_density)
    return {
        "B": int(B),
        "tmax_eff": float(tmax_eff),
        "tmax_mode": str(tmax_meta.get("tmax_mode", mode)),
        "tmax_q": float(tmax_meta.get("tmax_q", float("nan"))),
        "tmax_max": float(tmax_meta.get("tmax_max", float("nan"))),
        "t_grid": np.asarray(t_grid, dtype=np.float64),
        "tau_ratios": tau_ratios_arr,
        "tau_values": np.asarray(tau_values, dtype=np.float64),
        "q_bins_stack": np.asarray(q_stack, dtype=np.float64),
        "w_density_stack": np.asarray(w_stack, dtype=np.float64),
        "design_source": os.path.abspath(full_infer_trees),
    }


def save_global_design(path: str, design: Dict[str, object]) -> None:
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    np.savez_compressed(path, **design)


def load_global_design(path: str) -> Dict[str, object]:
    with np.load(path, allow_pickle=True) as d:
        out = {
            "B": int(d["B"]),
            "tmax_eff": float(d["tmax_eff"]),
            "tmax_mode": str(d["tmax_mode"]) if "tmax_mode" in d.files else "full",
            "tmax_q": float(d["tmax_q"]) if "tmax_q" in d.files else float("nan"),
            "tmax_max": float(d["tmax_max"]) if "tmax_max" in d.files else float("nan"),
            "t_grid": np.asarray(d["t_grid"], dtype=np.float64),
            "tau_ratios": np.asarray(d["tau_ratios"], dtype=np.float64),
            "tau_values": np.asarray(d["tau_values"], dtype=np.float64),
            "q_bins_stack": np.asarray(d["q_bins_stack"], dtype=np.float64),
            "w_density_stack": np.asarray(d["w_density_stack"], dtype=np.float64)
            if "w_density_stack" in d.files
            else np.asarray(d["q_bins_stack"], dtype=np.float64),
            "design_source": str(d["design_source"]) if "design_source" in d.files else "",
        }
    return out


def compute_raw_kernel_from_ts(
    ts_path: str,
    t_grid: np.ndarray,
    q_bins: np.ndarray,
    sample_mode: str = "auto",
    n_dip: int | None = None,
    L_ref: float | None = None,
) -> Tuple[np.ndarray, int, int]:
    ts = tskit.load(ts_path)
    samples, dip_of_hap, n_d = infer_sample_to_dip(
        ts, mode=str(sample_mode), n_dip=n_dip
    )
    n_hap = int(samples.size)

    L = float(L_ref) if L_ref is not None else float(ts.sequence_length)
    if (not np.isfinite(L)) or L <= 0:
        raise ValueError(f"bad L_ref/sequence_length: {L}")

    K_raw = np.zeros((n_d, n_d), dtype=np.float64)
    for tr in ts.trees():
        span = float(tr.span)
        if span <= 0:
            continue
        span_weight_base = span / L
        for b, tb in enumerate(t_grid):
            anc = np.empty(n_hap, dtype=np.int32)
            tt = float(tb)
            for i, u in enumerate(samples):
                anc[i] = ancestor_at_time(tr, int(u), tt)
            add_partition_contrib(
                K_raw,
                anc,
                dip_of_hap,
                span_weight_base * float(q_bins[b]),
                n_dip=n_d,
                n_hap=n_hap,
            )
    return K_raw, int(n_d), int(n_hap)


def postprocess_empirical_kernel(K_raw: np.ndarray, ridge: float) -> np.ndarray:
    K = diag_normalize_corr(np.asarray(K_raw, dtype=np.float64), eps=EPS_DIAG)
    r = float(ridge)
    if r > 0:
        K = (1.0 - r) * K + r * np.eye(K.shape[0], dtype=np.float64)
        K = 0.5 * (K + K.T)
        np.fill_diagonal(K, 1.0)
    return K


def frobenius_distance(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(A) - np.asarray(B), ord="fro"))


def through_origin_slope(x: np.ndarray, y: np.ndarray) -> float:
    xx = float(np.dot(x, x))
    if xx <= 0:
        return float("nan")
    return float(np.dot(x, y) / xx)


def ols_with_intercept(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
    X = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    alpha = float(beta[0])
    slope = float(beta[1])
    yhat = alpha + slope * x
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return alpha, slope, r2


def bootstrap_origin_slope_ci(
    x: np.ndarray,
    y: np.ndarray,
    n_boot: int = 2000,
    seed: int = 20260420,
) -> Tuple[float, float]:
    n = int(x.size)
    if n <= 1:
        return float("nan"), float("nan")
    rng = np.random.default_rng(int(seed))
    vals = np.empty(int(n_boot), dtype=np.float64)
    idx = np.arange(n, dtype=np.int64)
    for b in range(int(n_boot)):
        bs = rng.choice(idx, size=n, replace=True)
        vals[b] = through_origin_slope(x[bs], y[bs])
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("nan"), float("nan")
    lo = float(np.percentile(vals, 2.5))
    hi = float(np.percentile(vals, 97.5))
    return lo, hi


def corr_stats(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    if stats is None:
        return float("nan"), float("nan")
    if x.size <= 1:
        return float("nan"), float("nan")
    p = float(stats.pearsonr(x, y).statistic)
    s = float(stats.spearmanr(x, y).statistic)
    return p, s


def lowess_curve(
    x: np.ndarray,
    y: np.ndarray,
    frac: float = 0.25,
    iters: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    n = int(x.size)
    if n == 0:
        return x, y
    if n == 1:
        return x, y.copy()
    k = max(2, min(n, int(math.ceil(frac * n))))
    robust = np.ones(n, dtype=np.float64)
    yhat = np.zeros(n, dtype=np.float64)
    for _ in range(max(1, int(iters))):
        for i in range(n):
            d = np.abs(x - x[i])
            h = np.partition(d, k - 1)[k - 1]
            if h <= 0:
                w = (d == 0).astype(np.float64)
            else:
                u = d / h
                w = (1.0 - np.clip(u, 0.0, 1.0) ** 3) ** 3
            w *= robust
            sw = float(np.sum(w))
            if sw <= 0:
                yhat[i] = y[i]
                continue
            xw = float(np.sum(w * x) / sw)
            yw = float(np.sum(w * y) / sw)
            xx = float(np.sum(w * (x - xw) ** 2))
            if xx <= 0:
                yhat[i] = yw
            else:
                b1 = float(np.sum(w * (x - xw) * (y - yw)) / xx)
                b0 = float(yw - b1 * xw)
                yhat[i] = b0 + b1 * x[i]
        resid = y - yhat
        s = float(np.median(np.abs(resid)))
        if s <= 0:
            break
        u = resid / (6.0 * s)
        robust = (1.0 - np.clip(np.abs(u), 0.0, 1.0) ** 2) ** 2
    return x, yhat


def precompute_scale_table(n_hap: int) -> np.ndarray:
    out = np.zeros(int(n_hap) + 1, dtype=np.float64)
    n = max(float(n_hap), 1.0)
    for m in range(1, int(n_hap) + 1):
        f = float(m) / n
        denom = max(float(f * (1.0 - f)), float(INVFREQ_EPS))
        out[m] = float(1.0 / np.power(denom, float(INVFREQ_BETA)))
    return out


def cluster_summary_from_anc(
    anc: np.ndarray,
    dip_of_hap: np.ndarray,
    scale_table: np.ndarray,
) -> Tuple[Dict[bytes, Tuple[float, float]], float]:
    anc = np.asarray(anc, dtype=np.int32)
    _, inv = np.unique(anc, return_inverse=True)
    order = np.argsort(inv, kind="mergesort")
    inv_s = inv[order]
    dips = np.asarray(dip_of_hap, dtype=np.int32)

    out: Dict[bytes, Tuple[float, float]] = {}
    sum_norm2 = 0.0
    i = 0
    while i < inv_s.size:
        j = i + 1
        while j < inv_s.size and inv_s[j] == inv_s[i]:
            j += 1
        haps = np.asarray(order[i:j], dtype=np.uint16)
        if haps.size > 1:
            haps.sort()
        m = int(haps.size)
        if m > 0:
            key = haps.tobytes()
            s = float(scale_table[m])
            c = np.asarray(dips[haps], dtype=np.int32)
            _, cnt = np.unique(c, return_counts=True)
            cntf = np.asarray(cnt, dtype=np.float64)
            x_norm2 = float(np.dot(cntf, cntf))
            out[key] = (s, x_norm2)
            sum_norm2 += float(s * x_norm2)
        i = j
    return out, float(sum_norm2)


def build_window_summaries(
    ts_path: str,
    t_grid: np.ndarray,
    sample_mode: str = "auto",
    n_dip: int | None = None,
) -> Dict[str, object]:
    ts = tskit.load(ts_path)
    samples, dip_of_hap, n_d = infer_sample_to_dip(
        ts, mode=str(sample_mode), n_dip=n_dip
    )
    n_hap = int(samples.size)
    scale_table = precompute_scale_table(n_hap=n_hap)

    rights = []
    lefts = []
    summaries: List[List[Tuple[Dict[bytes, Tuple[float, float]], float]]] = []
    for tr in ts.trees():
        lefts.append(float(tr.interval.left))
        rights.append(float(tr.interval.right))
        cur: List[Tuple[Dict[bytes, Tuple[float, float]], float]] = []
        for tb in t_grid:
            anc = np.empty(n_hap, dtype=np.int32)
            tt = float(tb)
            for i, u in enumerate(samples):
                anc[i] = ancestor_at_time(tr, int(u), tt)
            cur.append(cluster_summary_from_anc(anc, dip_of_hap, scale_table))
        summaries.append(cur)

    if len(summaries) == 0:
        raise RuntimeError(f"no trees found in {ts_path}")
    return {
        "ts_path": os.path.abspath(ts_path),
        "n_hap": int(n_hap),
        "n_dip": int(n_d),
        "lefts": np.asarray(lefts, dtype=np.float64),
        "rights": np.asarray(rights, dtype=np.float64),
        "summaries": summaries,
    }


def _tree_index_for_mid(rights: np.ndarray, mid: float) -> int:
    idx = int(np.searchsorted(rights, float(mid), side="right"))
    if idx >= rights.size:
        idx = int(rights.size - 1)
    return max(idx, 0)


def pair_base_arrays(
    cache_i: Dict[str, object],
    cache_j: Dict[str, object],
    B: int,
    L_ref: float,
) -> Tuple[np.ndarray, np.ndarray]:
    left_i = np.asarray(cache_i["lefts"], dtype=np.float64)
    right_i = np.asarray(cache_i["rights"], dtype=np.float64)
    left_j = np.asarray(cache_j["lefts"], dtype=np.float64)
    right_j = np.asarray(cache_j["rights"], dtype=np.float64)

    bps = np.unique(
        np.concatenate(
            [
                np.array([0.0, float(L_ref)], dtype=np.float64),
                left_i,
                right_i,
                left_j,
                right_j,
            ]
        )
    )
    bps = bps[(bps >= 0.0) & (bps <= float(L_ref))]
    bps.sort()
    if bps.size < 2:
        return np.zeros(B, dtype=np.float64), np.zeros(B, dtype=np.float64)

    A = np.zeros(B, dtype=np.float64)
    C = np.zeros(B, dtype=np.float64)
    sums_i = cache_i["summaries"]
    sums_j = cache_j["summaries"]

    for r in range(int(bps.size - 1)):
        a = float(bps[r])
        b = float(bps[r + 1])
        span = b - a
        if span <= 0:
            continue
        mid = 0.5 * (a + b)
        ti = _tree_index_for_mid(right_i, mid)
        tj = _tree_index_for_mid(right_j, mid)
        row_i = sums_i[ti]
        row_j = sums_j[tj]
        for m in range(int(B)):
            di, sum2_i = row_i[m]
            dj, sum2_j = row_j[m]
            if len(di) <= len(dj):
                small, big = di, dj
                left_small = True
            else:
                small, big = dj, di
                left_small = False
            common = 0
            dot = 0.0
            for key, (s_a, n2_a) in small.items():
                vb = big.get(key)
                if vb is None:
                    continue
                common += 1
                s_b, n2_b = vb
                n2 = n2_a if abs(n2_a - n2_b) <= 1e-9 else 0.5 * (n2_a + n2_b)
                dot += math.sqrt(float(s_a) * float(s_b)) * float(n2)
            del left_small  # keep linter quiet in py<3.11
            delta2_local = max(float(sum2_i + sum2_j - 2.0 * dot), 0.0)
            L_union = int(len(di) + len(dj) - common)
            A[m] += span * delta2_local
            C[m] += span * float(L_union)
    return A, C


def delta_lambda_from_base(
    A: np.ndarray,
    C: np.ndarray,
    q_bins: np.ndarray,
    L_ref: float,
) -> Tuple[float, float, float]:
    delta2 = float(np.dot(np.asarray(q_bins, dtype=np.float64), np.asarray(A, dtype=np.float64)) / float(L_ref))
    lam = float(np.dot(np.asarray(q_bins, dtype=np.float64), np.asarray(C, dtype=np.float64)) / float(L_ref))
    delta = float(np.sqrt(max(delta2, 0.0)))
    return delta2, delta, lam


def theory_predictor_B(
    delta: float,
    delta2: float,
    lam: float,
    n_dip: int,
    epsilon_theory: float,
) -> float:
    eps = max(float(epsilon_theory), 1e-12)
    front = 4.0 * math.sqrt(max(float(n_dip) * float(lam) / eps, 0.0)) * float(delta)
    return float(front + float(delta2))
