"""Selector registry used by the runner. Baselines are added here as they are written."""

from __future__ import annotations

import numpy as np

from ..thresholds import global_ranking
from ..thresholds import global_subset as threshold_global
from .baselines import RankingSelector
from .base import Selector
from .baselines import BASELINES
from .cs_svf import CSSVF, CSSVFConfig


class AllFeatures(Selector):
    """Reference row: no selection, every column kept."""

    name = "all"

    def fit(self, X, y, seed):
        self.p_ = X.shape[1]
        return self

    def global_subset(self):
        return list(range(self.p_))


class CSSVFGlobal(CSSVF):
    """Ablation (C-011): one global test on the equal-weight class average of the
    contrast relevance, with the same shadows, binomial test and BH as CS-SVF."""

    name = "cs_svf_global"

    def fit(self, X, y, seed):
        super().fit(X, y, seed)
        K = self.relevance_resamples_.shape[2]
        self.global_selected_ = threshold_global(self, np.full(K, 1.0 / K), self.config.fdr_q)
        return self

    def global_subset(self):
        return list(self.global_selected_)

    def class_subsets(self):
        return None


class CSSVFGlobalRank(RankingSelector):
    """Ablations (b) and (c) of C-018: the cs_svf_global ranking (binomial
    p-value, then mean equal-weight relevance) cut at k features. k comes from
    inner CV over the f grid, or from --k-from cs_svf (matched size)."""

    name = "cs_svf_rank"

    def scores(self, X, y, seed):
        fit = CSSVF(CSSVFConfig(n_jobs=self.n_jobs)).fit(X, y, seed)
        K = fit.relevance_resamples_.shape[2]
        order = global_ranking(fit, np.full(K, 1.0 / K))
        s = np.empty(X.shape[1])
        s[order] = np.arange(X.shape[1], 0, -1, dtype=float)
        return s


def make_selector(name: str, n_jobs: int = -1, k_override: int | None = None) -> Selector:
    if name in BASELINES:
        sel = BASELINES[name](n_jobs=n_jobs)
        if k_override is not None:
            if not hasattr(sel, "k_override"):
                raise ValueError(f"{name} has its own stopping rule; no equal-size variant")
            sel.k_override = k_override
        return sel
    if name == "cs_svf":
        return CSSVF(CSSVFConfig(n_jobs=n_jobs))
    if name == "cs_svf_global":
        return CSSVFGlobal(CSSVFConfig(n_jobs=n_jobs))
    if name == "all":
        return AllFeatures()
    if name == "cs_svf_rank":
        sel = CSSVFGlobalRank(n_jobs=n_jobs)
        sel.k_override = k_override
        return sel
    raise ValueError(f"unknown selector {name!r}")


SELECTORS = ("cs_svf", "cs_svf_global", "cs_svf_rank", "all", *BASELINES)
