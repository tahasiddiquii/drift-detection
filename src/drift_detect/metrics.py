"""Drift statistics — PSI and the Kolmogorov-Smirnov statistic, in plain numpy.

No SciPy dependency: PSI and the KS statistic are both a few lines and easy to reason about.
Population Stability Index measures how much a distribution's mass has moved between bins;
the KS statistic is the largest gap between the two empirical CDFs.
"""

from __future__ import annotations

import numpy as np

_EPS = 1e-4


def psi_numeric(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """PSI over quantile bins defined on the reference distribution."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    edges = np.unique(edges)
    ref_frac = np.histogram(ref, edges)[0] / len(ref)
    cur_frac = np.histogram(cur, edges)[0] / len(cur)
    ref_frac = np.clip(ref_frac, _EPS, None)
    cur_frac = np.clip(cur_frac, _EPS, None)
    return float(np.sum((cur_frac - ref_frac) * np.log(cur_frac / ref_frac)))


def ks_statistic(reference: np.ndarray, current: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov statistic: max gap between empirical CDFs."""
    ref = np.sort(np.asarray(reference, dtype=float))
    cur = np.sort(np.asarray(current, dtype=float))
    grid = np.concatenate([ref, cur])
    cdf_ref = np.searchsorted(ref, grid, side="right") / len(ref)
    cdf_cur = np.searchsorted(cur, grid, side="right") / len(cur)
    return float(np.max(np.abs(cdf_ref - cdf_cur)))


def psi_categorical(reference: list[str], current: list[str]) -> float:
    """PSI over category frequencies."""
    categories = sorted(set(reference) | set(current))
    ref = np.array([reference.count(c) for c in categories], dtype=float) / max(1, len(reference))
    cur = np.array([current.count(c) for c in categories], dtype=float) / max(1, len(current))
    ref = np.clip(ref, _EPS, None)
    cur = np.clip(cur, _EPS, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))
