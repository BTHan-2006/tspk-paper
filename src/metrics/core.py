from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import numpy as np


def _norm_label(x: object) -> str:
    if isinstance(x, (bytes, bytearray)):
        return x.decode("utf-8", errors="ignore").strip()
    return str(x).strip()


def center_kernel(K: np.ndarray) -> np.ndarray:
    K = np.asarray(K, dtype=np.float64)
    return K - K.mean(axis=1, keepdims=True) - K.mean(axis=0, keepdims=True) + K.mean()


def kernel_pca(K: np.ndarray, max_pcs: int) -> Tuple[np.ndarray, np.ndarray]:
    K = np.asarray(K, dtype=np.float64)
    if K.ndim != 2 or K.shape[0] != K.shape[1]:
        raise ValueError(f"K must be a square matrix, got shape={K.shape}")
    if int(max_pcs) <= 0:
        raise ValueError(f"max_pcs must be > 0, got {max_pcs}")

    K = 0.5 * (K + K.T)
    Kc = center_kernel(K)
    Kc = 0.5 * (Kc + Kc.T)

    evals, evecs = np.linalg.eigh(Kc)
    idx = np.argsort(evals)[::-1]
    evals = evals[idx]
    evecs = evecs[:, idx]

    pos = np.clip(evals, 0.0, None)
    den = float(np.sum(pos))
    evr = pos / den if den > 0 else np.zeros_like(pos)

    d = min(int(max_pcs), K.shape[0])
    coords = evecs[:, :d] * np.sqrt(pos[:d])[None, :]
    return coords, evr


def encode_labels(labels: Sequence[object]) -> np.ndarray:
    raw = np.asarray(labels, dtype=object)
    uniq = sorted({_norm_label(x) for x in raw.tolist()})
    mp = {u: i for i, u in enumerate(uniq)}
    return np.asarray([mp[_norm_label(x)] for x in raw.tolist()], dtype=np.int32)


def pairwise_dist_sq(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got shape={X.shape}")
    ss = np.sum(X * X, axis=1, keepdims=True)
    D = ss + ss.T - 2.0 * (X @ X.T)
    return np.maximum(D, 0.0)


def si_fixed_k_excl_self(coords: np.ndarray, labels: np.ndarray, k: int) -> float:
    coords = np.asarray(coords, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int32)
    n = int(coords.shape[0])
    if labels.shape[0] != n:
        raise ValueError("coords and labels must have the same number of rows")
    if n <= 1:
        return float("nan")

    k_eff = min(int(k), n - 1)
    if k_eff <= 0:
        return float("nan")

    D = pairwise_dist_sq(coords)
    np.fill_diagonal(D, np.inf)
    vals = []
    for i in range(n):
        nn = np.argpartition(D[i], k_eff - 1)[:k_eff]
        vals.append(float(np.mean(labels[nn] == labels[i])))
    return float(np.mean(vals))


def knn_loo_acc(coords: np.ndarray, labels: np.ndarray, k: int) -> float:
    coords = np.asarray(coords, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int32)
    n = int(coords.shape[0])
    if labels.shape[0] != n:
        raise ValueError("coords and labels must have the same number of rows")
    if n <= 1:
        return float("nan")

    k_eff = min(int(k), n - 1)
    if k_eff <= 0:
        return float("nan")

    D = pairwise_dist_sq(coords)
    np.fill_diagonal(D, np.inf)
    n_classes = int(np.max(labels) + 1)
    pred = np.empty(n, dtype=np.int32)
    for i in range(n):
        nn = np.argpartition(D[i], k_eff - 1)[:k_eff]
        cnt = np.bincount(labels[nn], minlength=n_classes)
        pred[i] = int(np.argmax(cnt))
    return float(np.mean(pred == labels))


def evaluate_kernel(
    K: np.ndarray,
    labels: Sequence[object],
    dim_main: int = 10,
    si_k: int = 30,
    knn_k: int = 30,
    max_pcs: int = 20,
) -> Dict[str, Any]:
    K = np.asarray(K, dtype=np.float64)
    if K.ndim != 2 or K.shape[0] != K.shape[1]:
        raise ValueError(f"K must be a square matrix, got shape={K.shape}")
    if K.shape[0] == 0:
        raise ValueError("K must be non-empty")
    if int(dim_main) <= 0:
        raise ValueError(f"dim_main must be > 0, got {dim_main}")

    y = encode_labels(labels)
    if y.shape[0] != K.shape[0]:
        raise ValueError(
            f"label length mismatch: len(labels)={y.shape[0]} vs K.shape[0]={K.shape[0]}"
        )

    need_pcs = max(int(max_pcs), int(dim_main), 2)
    coords, evr = kernel_pca(K, max_pcs=need_pcs)
    d_eff = min(int(dim_main), coords.shape[1])
    metric_coords = coords[:, :d_eff]

    si = si_fixed_k_excl_self(metric_coords, y, int(si_k))
    knn = knn_loo_acc(metric_coords, y, int(knn_k))
    evr1 = float(evr[0]) if evr.size >= 1 else float("nan")
    evr2 = float(evr[1]) if evr.size >= 2 else float("nan")

    return {
        "coords": coords,
        "metric_coords": metric_coords,
        "evr": evr,
        "explained_variance_ratio": evr,
        "labels_encoded": y,
        "dim_used": int(d_eff),
        "si": float(si),
        "SI": float(si),
        "knn": float(knn),
        "KNN": float(knn),
        "pc1_evr": evr1,
        "pc2_evr": evr2,
    }
