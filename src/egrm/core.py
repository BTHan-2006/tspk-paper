from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import tskit

_EXTERNAL_EGRM = None


def _load_external_egrm():
    global _EXTERNAL_EGRM
    if _EXTERNAL_EGRM is not None:
        return _EXTERNAL_EGRM

    local_init = Path(__file__).resolve().parent / "__init__.py"
    for entry in sys.path:
        try:
            cand = (Path(entry).resolve() / "egrm" / "__init__.py").resolve()
        except Exception:
            continue
        if not cand.exists():
            continue
        if cand == local_init:
            continue

        spec = importlib.util.spec_from_file_location(
            "_external_egrm",
            cand,
            submodule_search_locations=[str(cand.parent)],
        )
        if spec is None or spec.loader is None:
            continue
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        _EXTERNAL_EGRM = mod
        return mod

    raise ImportError("Could not locate external 'egrm' package outside the repository source tree")


def parse_times(times_list: Sequence[object]) -> List[float]:
    out: List[float] = []
    for x in times_list:
        s = str(x).strip().lower()
        if s in ("inf", "infty", "infinite", "full", "all"):
            out.append(float(np.inf))
        else:
            out.append(float(s))
    return out


def call_egrm_vargrm(
    ts: tskit.TreeSequence,
    rlim: float,
    alim: float,
    want_var: bool,
):
    egrm_mod = _load_external_egrm()

    if want_var:
        try:
            return egrm_mod.varGRM(ts, rlim=rlim, alim=alim, var=True)
        except TypeError:
            pass

    try:
        return egrm_mod.varGRM(ts, rlim=rlim, alim=alim)
    except TypeError:
        if (not np.isinf(alim)) or (float(rlim) != 0.0):
            raise RuntimeError(
                "Installed egrm.varGRM does not support rlim/alim, "
                "so time-sliced eGRM cannot be computed."
            )
        return egrm_mod.varGRM(ts)


def unpack_egrm_result(res, want_var: bool):
    if isinstance(res, np.ndarray):
        return res, None

    if isinstance(res, tuple):
        EK = res[0]
        if (not isinstance(EK, np.ndarray)) or EK.ndim != 2:
            raise RuntimeError(
                f"Unexpected egrm tuple result: res[0] is not a 2D matrix (type={type(EK)})"
            )

        Var = None
        if want_var:
            for item in res[1:]:
                if isinstance(item, np.ndarray) and item.ndim == 2 and item.shape == EK.shape:
                    Var = item
                    break
        return EK, Var

    raise RuntimeError(f"Unknown egrm result type: {type(res)}")


def build_diploid_pairs(ts: tskit.TreeSequence, mode: str = "pair"):
    samples = ts.samples()
    node_to_sidx = {node: i for i, node in enumerate(samples)}
    n = len(samples)

    if mode == "pair":
        if n % 2 != 0:
            raise ValueError(f"num_samples={n} is odd; cannot form diploid pairs")
        a = np.arange(0, n, 2, dtype=int)
        b = np.arange(1, n, 2, dtype=int)
        return a, b

    if mode == "individuals":
        a_list = []
        b_list = []
        for ind_id in range(ts.num_individuals):
            ind = ts.individual(ind_id)
            snodes = [u for u in ind.nodes if u in node_to_sidx]
            if len(snodes) == 2:
                a_list.append(node_to_sidx[snodes[0]])
                b_list.append(node_to_sidx[snodes[1]])
        if len(a_list) == 0:
            raise RuntimeError(
                "No diploid individuals found in individuals mode. "
                "Check whether individual metadata was lifted into the tree sequence."
            )
        return np.array(a_list, dtype=int), np.array(b_list, dtype=int)

    raise ValueError("mode must be 'pair' or 'individuals'")


def collapse_hap_to_dip(K_hap: np.ndarray, a: np.ndarray, b: np.ndarray, coef: float) -> np.ndarray:
    K_hap = np.asarray(K_hap, dtype=np.float64)
    K_aa = K_hap[np.ix_(a, a)]
    K_ab = K_hap[np.ix_(a, b)]
    K_ba = K_hap[np.ix_(b, a)]
    K_bb = K_hap[np.ix_(b, b)]
    return float(coef) * (K_aa + K_ab + K_ba + K_bb)


def compute_diploid_egrm(
    ts: tskit.TreeSequence,
    alim: float = np.inf,
    rlim: float = 0.0,
    diploid_mode: str = "pair",
    want_var: bool = False,
    save_hap: bool = False,
) -> Dict[str, Any]:
    a, b = build_diploid_pairs(ts, mode=diploid_mode)
    n_dip = len(a)

    res = call_egrm_vargrm(ts, rlim=float(rlim), alim=float(alim), want_var=bool(want_var))
    EK_hap, Var_hap = unpack_egrm_result(res, want_var=bool(want_var))

    out: Dict[str, Any] = {
        "K": collapse_hap_to_dip(EK_hap, a, b, coef=0.5),
        "rlim": float(rlim),
        "alim": float(alim) if np.isfinite(alim) else np.inf,
        "diploid_mode": str(diploid_mode),
        "N_hap": int(ts.num_samples),
        "N_dip": int(n_dip),
    }

    if Var_hap is not None:
        out["Var"] = collapse_hap_to_dip(Var_hap, a, b, coef=0.25)
        out["Var_note"] = (
            "Var_dip computed by block-averaging with coef=0.25 "
            "(same approximation used in the original pipeline)."
        )

    if save_hap:
        out["EK_hap"] = EK_hap
        if Var_hap is not None:
            out["Var_hap"] = Var_hap

    return out


def compute_diploid_egrm_many(
    ts: tskit.TreeSequence,
    times: Sequence[object],
    rlim: float = 0.0,
    diploid_mode: str = "pair",
    want_var: bool = False,
    save_hap: bool = False,
) -> Dict[float, Dict[str, Any]]:
    out: Dict[float, Dict[str, Any]] = {}
    for alim in parse_times(times):
        out[alim] = compute_diploid_egrm(
            ts=ts,
            alim=float(alim),
            rlim=float(rlim),
            diploid_mode=diploid_mode,
            want_var=bool(want_var),
            save_hap=bool(save_hap),
        )
    return out
