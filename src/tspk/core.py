from __future__ import annotations

import os
from typing import Any, Dict, Tuple

import numpy as np
import tskit

EPS_DIAG = 1e-12
INVFREQ_BETA = 1.0
INVFREQ_EPS = 1e-9
WEIGHT_MODE_DEFAULT = "invfreq_orig"


def tree_height_max_root(tr: tskit.Tree) -> float:
    roots = list(tr.roots)
    if len(roots) == 0:
        return 0.0
    return float(max(tr.time(r) for r in roots))


def infer_tmax_from_ts(
    ts: tskit.TreeSequence,
    tmax: float,
    tmax_mode: str = "fixed",
) -> Tuple[float, Dict[str, Any]]:
    mode = str(tmax_mode)

    if np.isinf(float(tmax)) and mode == "fixed":
        mode = "full"

    if mode == "fixed":
        tmax_eff = float(tmax)
        if not np.isfinite(tmax_eff) or tmax_eff <= 0:
            raise ValueError(f"fixed tmax must be finite and > 0, got {tmax_eff}")
        return tmax_eff, {"tmax_mode": "fixed"}

    if mode == "full":
        heights = []
        for tr in ts.trees():
            span = float(tr.span)
            if span <= 0:
                continue
            heights.append(tree_height_max_root(tr))
        if len(heights) == 0:
            return 1.0, {"tmax_mode": "full", "tmax_max": 1.0}
        hmax = float(np.max(heights))
        return max(hmax, 1.0), {"tmax_mode": "full", "tmax_max": hmax}

    raise ValueError(f"unsupported tmax_mode={tmax_mode}; expected 'fixed' or 'full'")


def make_time_grid_log(tmax_eff: float, B: int) -> np.ndarray:
    if int(B) <= 0:
        raise ValueError("B must be > 0")
    tmax_eff = float(tmax_eff)
    if not np.isfinite(tmax_eff) or tmax_eff <= 0:
        raise ValueError(f"tmax_eff must be finite and > 0, got {tmax_eff}")

    t0 = max(1.0, tmax_eff * 1e-3)
    return np.geomspace(t0, tmax_eff, int(B)).astype(np.float64)


def exp_bin_weights(t_grid: np.ndarray, tau: float) -> Tuple[np.ndarray, np.ndarray]:
    t = np.asarray(t_grid, dtype=np.float64)
    tau = max(float(tau), 1e-12)
    w = np.exp(-t / tau)
    w = np.maximum(w, 0.0)
    s = float(w.sum())
    if not np.isfinite(s) or s <= 0:
        raise ValueError("exp weights sum is zero/non-finite; check tau or t_grid")
    q = (w / s).astype(np.float64)
    return q, w


def infer_sample_to_dip(
    ts: tskit.TreeSequence,
    mode: str = "auto",
    n_dip=None,
):
    samples = np.array(ts.samples(), dtype=np.int32)
    n_hap = int(samples.size)

    if mode == "pair":
        if n_hap % 2 != 0:
            raise ValueError("pair mode requires an even number of haploid samples")
        n_d = n_hap // 2 if n_dip is None else int(n_dip)
        if 2 * n_d != n_hap:
            raise ValueError(f"pair mode mismatch: n_hap={n_hap}, n_dip={n_d}")
        dip = np.arange(n_hap, dtype=np.int32) // 2
        return samples, dip, n_d

    inds = np.array([ts.node(int(u)).individual for u in samples], dtype=np.int32)
    if np.all(inds >= 0):
        uniq = np.unique(inds)
        id2idx = {int(x): i for i, x in enumerate(uniq.tolist())}
        dip = np.array([id2idx[int(x)] for x in inds], dtype=np.int32)
        n_d = int(len(uniq))
        if n_dip is not None and int(n_dip) != n_d:
            raise ValueError(f"auto mode n_dip mismatch: inferred {n_d}, got {n_dip}")
        return samples, dip, n_d

    return infer_sample_to_dip(ts, mode="pair", n_dip=n_dip)


def ancestor_at_time(tree: tskit.Tree, u: int, t: float) -> int:
    v = int(u)
    p = tree.parent(v)
    while p != tskit.NULL and tree.time(p) <= t:
        v = p
        p = tree.parent(v)
    return v


def cluster_scale_factor(
    cluster_hap_size: int,
    n_hap: int,
    weight_mode: str = WEIGHT_MODE_DEFAULT,
    invfreq_beta: float = INVFREQ_BETA,
    invfreq_eps: float = INVFREQ_EPS,
) -> float:
    m = float(cluster_hap_size)
    if m <= 0:
        return 0.0
    f = m / max(float(n_hap), 1.0)
    f = min(max(f, 0.0), 1.0)
    beta = float(invfreq_beta)
    eps = float(invfreq_eps)
    mode = str(weight_mode)

    if mode == "invfreq_orig":
        denom = max(f * (1.0 - f), eps)
        return float(1.0 / np.power(denom, beta))
    if mode == "no_invfreq":
        return 1.0
    if mode == "uniform_invfreq":
        denom = max(f, eps)
        return float(1.0 / np.power(denom, beta))
    raise ValueError(f"unsupported weight_mode={weight_mode}")


def cluster_scale_factor_invfreq(cluster_hap_size: int, n_hap: int) -> float:
    return cluster_scale_factor(
        cluster_hap_size=cluster_hap_size,
        n_hap=n_hap,
        weight_mode=WEIGHT_MODE_DEFAULT,
        invfreq_beta=INVFREQ_BETA,
        invfreq_eps=INVFREQ_EPS,
    )


def weight_formula(weight_mode: str) -> str:
    mode = str(weight_mode)
    if mode == "invfreq_orig":
        return "1/(f*(1-f))^beta"
    if mode == "no_invfreq":
        return "1"
    if mode == "uniform_invfreq":
        return "1/f^beta"
    raise ValueError(f"unsupported weight_mode={weight_mode}")


def add_partition_contrib(
    K: np.ndarray,
    anc_hap: np.ndarray,
    dip_of_hap: np.ndarray,
    span_weight: float,
    n_dip: int,
    n_hap: int,
    weight_mode: str = WEIGHT_MODE_DEFAULT,
    invfreq_beta: float = INVFREQ_BETA,
    invfreq_eps: float = INVFREQ_EPS,
    dense_group_threshold: float = 0.6,
) -> None:
    anc = np.asarray(anc_hap, dtype=np.int32)
    dips = np.asarray(dip_of_hap, dtype=np.int32)

    _, inv = np.unique(anc, return_inverse=True)
    order = np.argsort(inv)
    inv_s = inv[order]
    dips_s = dips[order]

    n = int(n_dip)
    i = 0
    while i < inv_s.size:
        j = i + 1
        while j < inv_s.size and inv_s[j] == inv_s[i]:
            j += 1

        cluster_hap_size = int(j - i)
        scale = cluster_scale_factor(
            cluster_hap_size=cluster_hap_size,
            n_hap=int(n_hap),
            weight_mode=str(weight_mode),
            invfreq_beta=float(invfreq_beta),
            invfreq_eps=float(invfreq_eps),
        )
        if scale <= 0:
            i = j
            continue

        seg = dips_s[i:j]
        u, cnt = np.unique(seg, return_counts=True)
        coef = float(span_weight) * float(scale) / 4.0

        if u.size >= int(float(dense_group_threshold) * n):
            c = np.zeros(n, dtype=np.float64)
            c[u] = cnt.astype(np.float64)
            K += coef * np.outer(c, c)
        else:
            cc = cnt.astype(np.float64)
            K[np.ix_(u, u)] += coef * (cc[:, None] * cc[None, :])

        i = j


def diag_normalize_corr(K: np.ndarray, eps: float = EPS_DIAG) -> np.ndarray:
    K = np.asarray(K, dtype=np.float64)
    K = 0.5 * (K + K.T)
    d = np.diag(K).copy()
    d = np.maximum(d, float(eps))
    inv = 1.0 / np.sqrt(d)
    K2 = (K * inv[None, :]) * inv[:, None]
    K2 = 0.5 * (K2 + K2.T)
    np.fill_diagonal(K2, 1.0)
    return K2


def compute_tspk(
    ts: tskit.TreeSequence,
    B: int = 32,
    tmax: float = np.inf,
    tmax_mode: str = "fixed",
    tau_ratio: float = 0.25,
    weight_mode: str = WEIGHT_MODE_DEFAULT,
    invfreq_beta: float = INVFREQ_BETA,
    invfreq_eps: float = INVFREQ_EPS,
    sample_mode: str = "auto",
    n_dip=None,
    ridge: float = 1e-4,
    verbose: int = 1,
) -> Dict[str, Any]:
    tmax_eff, tmax_meta = infer_tmax_from_ts(ts, tmax=float(tmax), tmax_mode=str(tmax_mode))
    t_grid = make_time_grid_log(tmax_eff=float(tmax_eff), B=int(B))

    tau_ratio = float(tau_ratio)
    if not np.isfinite(tau_ratio) or tau_ratio <= 0:
        raise ValueError(f"tau_ratio must be finite and > 0, got {tau_ratio}")
    tau_eff = max(tau_ratio * float(tmax_eff), 1e-12)
    q_bins, w_density = exp_bin_weights(t_grid, tau=tau_eff)
    weight_mode = str(weight_mode)

    samples, dip_of_hap, n_d = infer_sample_to_dip(ts, mode=str(sample_mode), n_dip=n_dip)
    n_hap = int(samples.size)

    if verbose:
        print("[INFO] n_hap :", n_hap)
        print("[INFO] n_dip :", n_d)
        print("[INFO] B     :", int(B), "grid=log")
        print("[INFO] tmax_mode:", tmax_meta.get("tmax_mode", tmax_mode), "tmax_eff=", float(tmax_eff))
        if "tmax_max" in tmax_meta:
            print("[INFO] tmax_max :", tmax_meta["tmax_max"])
        print("[INFO] tau_ratio :", tau_ratio, "| tau =", tau_eff)
        print(
            "[INFO] cluster_weight:",
            weight_mode,
            f"(beta={float(invfreq_beta)}, eps={float(invfreq_eps)})",
        )
        print("[INFO] diag_norm: corr (fixed)")
        print("[INFO] ridge :", float(ridge))

    K = np.zeros((n_d, n_d), dtype=np.float64)
    L = float(ts.sequence_length)
    if not np.isfinite(L) or L <= 0:
        raise ValueError("bad ts.sequence_length")

    for tr in ts.trees():
        span = float(tr.span)
        if span <= 0:
            continue
        span_frac = span / L

        for b, tb in enumerate(t_grid):
            anc = np.empty(n_hap, dtype=np.int32)
            tbb = float(tb)
            for i, u in enumerate(samples):
                anc[i] = ancestor_at_time(tr, int(u), tbb)

            add_partition_contrib(
                K=K,
                anc_hap=anc,
                dip_of_hap=dip_of_hap,
                span_weight=span_frac * float(q_bins[b]),
                n_dip=n_d,
                n_hap=n_hap,
                weight_mode=weight_mode,
                invfreq_beta=float(invfreq_beta),
                invfreq_eps=float(invfreq_eps),
            )

    K = diag_normalize_corr(K, eps=EPS_DIAG)

    r = float(ridge)
    if r > 0:
        K = (1.0 - r) * K + r * np.eye(n_d, dtype=np.float64)
        K = 0.5 * (K + K.T)
        np.fill_diagonal(K, 1.0)

    out: Dict[str, Any] = {
        "K": K,
        "B": int(B),
        "grid": "log",
        "t_grid": t_grid,
        "q_bins": q_bins,
        "w_density": w_density,
        "tmax": float(tmax_eff),
        "tmax_eff": float(tmax_eff),
        "tmax_mode": str(tmax_meta.get("tmax_mode", tmax_mode)),
        "tau": float(tau_eff),
        "tau_ratio": float(tau_ratio),
        "cluster_weight": weight_mode,
        "weight_formula": weight_formula(weight_mode),
        "invfreq_beta": float(invfreq_beta),
        "invfreq_eps": float(invfreq_eps),
        "sample_mode": str(sample_mode),
        "n_dip": int(n_d),
        "diag_norm": "corr",
        "ridge": float(ridge),
    }
    if "tmax_max" in tmax_meta:
        out["tmax_max"] = float(tmax_meta["tmax_max"])
    return out


def compute_tspk_from_path(
    ts_path: str,
    B: int = 32,
    tmax: float = np.inf,
    tmax_mode: str = "fixed",
    tau_ratio: float = 0.25,
    weight_mode: str = WEIGHT_MODE_DEFAULT,
    invfreq_beta: float = INVFREQ_BETA,
    invfreq_eps: float = INVFREQ_EPS,
    sample_mode: str = "auto",
    n_dip=None,
    ridge: float = 1e-4,
    verbose: int = 1,
) -> Dict[str, Any]:
    ts = tskit.load(ts_path)
    out = compute_tspk(
        ts=ts,
        B=int(B),
        tmax=float(tmax),
        tmax_mode=str(tmax_mode),
        tau_ratio=float(tau_ratio),
        weight_mode=str(weight_mode),
        invfreq_beta=float(invfreq_beta),
        invfreq_eps=float(invfreq_eps),
        sample_mode=str(sample_mode),
        n_dip=n_dip,
        ridge=float(ridge),
        verbose=int(verbose),
    )
    out["source"] = os.path.abspath(ts_path)
    return out
