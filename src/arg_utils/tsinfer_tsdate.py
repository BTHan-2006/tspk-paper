from __future__ import annotations

import os
from typing import Any, Dict

import numpy as np
import tskit


def _require_tsinfer():
    import tsinfer

    return tsinfer


def _require_tsdate():
    import tsdate

    return tsdate


def ensure_dir(path: str) -> None:
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def sanitize_alleles(alleles) -> tuple[str, ...]:
    out = []
    for a in alleles:
        if a is None:
            out.append("N")
        else:
            s = str(a)
            out.append(s if s != "" else "N")
    if len(out) < 2:
        out = ["0", "1"]
    return tuple(out)


def load_obss_from_varset(varset_path: str) -> np.ndarray:
    d = np.load(varset_path, allow_pickle=True)
    if "obss" not in d:
        raise KeyError(f"{varset_path} does not contain key 'obss'")
    obss = np.array(d["obss"], dtype=int)
    obss.sort()
    return obss


def build_observed_site_mask(
    ts_truth: tskit.TreeSequence,
    obss: np.ndarray,
) -> np.ndarray:
    obs_mask = np.zeros(ts_truth.num_sites, dtype=bool)
    obs_mask[np.asarray(obss, dtype=int)] = True
    return obs_mask


def build_sample_data_from_truth(
    ts_truth: tskit.TreeSequence,
    obs_mask: np.ndarray,
    sampledata_path: str,
    overwrite: bool = True,
    show_progress: bool = False,
) -> str:
    tsinfer = _require_tsinfer()

    if overwrite and os.path.exists(sampledata_path):
        os.remove(sampledata_path)

    iterator = enumerate(ts_truth.variants())
    if show_progress:
        try:
            from tqdm import tqdm

            iterator = tqdm(
                iterator,
                total=ts_truth.num_sites,
                desc="Adding observed sites",
            )
        except Exception:
            pass

    with tsinfer.SampleData(
        path=sampledata_path,
        sequence_length=ts_truth.sequence_length,
    ) as sample_data:
        for _ in range(ts_truth.num_samples):
            sample_data.add_individual(ploidy=1)
        for site_index, var in iterator:
            if not obs_mask[site_index]:
                continue
            g = var.genotypes
            if g.shape[0] != ts_truth.num_samples:
                raise ValueError(f"Genotype length mismatch at site {site_index}")
            sample_data.add_site(
                position=float(var.position),
                genotypes=g.astype(np.int8, copy=False),
                alleles=sanitize_alleles(var.alleles),
            )

    return sampledata_path


def make_tsinfer_kwargs() -> Dict[str, Any]:
    tsinfer = _require_tsinfer()
    out: Dict[str, Any] = {}
    try:
        out["progress_monitor"] = tsinfer.ProgressMonitor()
    except Exception:
        pass
    return out


def run_tsinfer(sampledata_path: str):
    tsinfer = _require_tsinfer()
    return tsinfer.infer(tsinfer.load(sampledata_path), **make_tsinfer_kwargs())


def run_tsdate(
    ts_simpl: tskit.TreeSequence,
    mut_rate: float,
    method: str = "variational_gamma",
    rescaling_intervals: int = 20,
):
    tsdate = _require_tsdate()

    try:
        return tsdate.date(
            ts_simpl,
            mutation_rate=mut_rate,
            method=method,
            rescaling_intervals=rescaling_intervals,
            progress=True,
        )
    except TypeError:
        pass
    except Exception:
        pass

    try:
        return tsdate.date(
            ts_simpl,
            mutation_rate=mut_rate,
            method=method,
            rescaling_intervals=rescaling_intervals,
            progress_bar=True,
        )
    except TypeError:
        pass
    except Exception:
        pass

    try:
        return tsdate.date(
            ts_simpl,
            mutation_rate=mut_rate,
            method=method,
            progress=True,
        )
    except TypeError:
        pass
    except Exception:
        pass

    return tsdate.date(
        ts_simpl,
        mutation_rate=mut_rate,
        method=method,
        progress_bar=True,
    )
