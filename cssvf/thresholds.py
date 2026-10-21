"""Re-threshold a fitted CS-SVF run without refitting (concept log C-012, C-018).

A single q favors whichever method has the looser threshold, so the synthetic
study compares methods on recall against noise over several q, and at matched
subset size. All functions reuse the stored resample scores. ``alt=True``
uses the other relevance statistic from the same fits (absolute when the fit
selected with the signed mean), for ablation A2.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import binom, false_discovery_control

Q_GRID = (0.01, 0.05, 0.20)


def _resamples(sel, alt: bool):
    if alt:
        return sel.alt_relevance_resamples_, sel.alt_shadow_relevance_resamples_
    return sel.relevance_resamples_, sel.shadow_relevance_resamples_


def per_class_pvalues(sel, alt: bool = False) -> np.ndarray:
    """(p, K) binomial p-values of the per-class hit counts."""
    real, shadow = _resamples(sel, alt)                       # (B, p, K), (B, n_s, K)
    thr = -np.sort(-shadow, axis=1)[:, sel.threshold_rank_ - 1, :]   # (B, K)
    hits = (real > thr[:, None, :]).sum(axis=0)
    return binom.sf(hits - 1, real.shape[0], sel.p0_)


def per_class_subsets(sel, q: float, alt: bool = False) -> dict[int, list[int]]:
    """Per-class subsets at level q, with the same argmax fallback as CS-SVF."""
    real, _ = _resamples(sel, alt)
    meanR = real.mean(axis=0)
    pv = per_class_pvalues(sel, alt)
    out = {}
    for k in range(pv.shape[1]):
        adj = false_discovery_control(pv[:, k], method="bh")
        idx = np.flatnonzero(adj <= q)
        out[k] = sorted(int(j) for j in idx) if idx.size else [int(np.argmax(meanR[:, k]))]
    return out


def global_pvalues(sel, weights: np.ndarray, alt: bool = False):
    """One test on the weighted class average of R: (p-values, mean weighted R)."""
    real, shadow = _resamples(sel, alt)
    real, shadow = real @ weights, shadow @ weights           # (B, p), (B, n_s)
    thr = -np.sort(-shadow, axis=1)[:, sel.threshold_rank_ - 1]
    hits = (real > thr[:, None]).sum(axis=0)
    return binom.sf(hits - 1, real.shape[0], sel.p0_), real.mean(axis=0)


def global_subset(sel, weights: np.ndarray, q: float, alt: bool = False) -> list[int]:
    pv, meanR = global_pvalues(sel, weights, alt)
    adj = false_discovery_control(pv, method="bh")
    idx = np.flatnonzero(adj <= q)
    return sorted(int(j) for j in idx) if idx.size else [int(np.argmax(meanR))]


def global_ranking(sel, weights: np.ndarray, alt: bool = False) -> np.ndarray:
    """Feature order for the weighted global test: p-value, then mean relevance (C-018).

    Selection frequency alone takes only B + 1 values and ties too often.
    """
    pv, meanR = global_pvalues(sel, weights, alt)
    return np.lexsort((-meanR, pv))


def global_top(sel, weights: np.ndarray, k: int, alt: bool = False) -> list[int]:
    """The k best features of the global ranking (matched-size comparison)."""
    return sorted(int(j) for j in global_ranking(sel, weights, alt)[:k])
