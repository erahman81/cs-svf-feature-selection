"""CS-SVF: class-specific Shapley value feature selection.

Implements the specification in paper/04-method.md (concept log v0.6):
shadow features (4.1), a cross-fitted class-balanced GBDT surrogate (4.2),
class-contrast relevance (4.3), and per-class selection against the shadow
null with a binomial test and Benjamini-Hochberg correction (4.4).

Everything here runs on the training fold it is given. The caller is
responsible for never passing test data to ``fit``.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import xgboost as xgb
from scipy.stats import binom, false_discovery_control
from sklearn.model_selection import train_test_split

from .base import Selector


@dataclass
class CSSVFConfig:
    """Defaults from Section 4.8. Changing any of them is a protocol change."""

    n_resamples: int = 10          # B
    alpha: float = 0.05            # per-resample hit level, sets r
    fdr_q: float = 0.05            # BH level, applied per class
    max_shadows: int = 100         # upper bound on n_s
    min_shadows: int = 20          # lower bound on n_s
    n_explain_per_class: int = 500  # N_E, per class and half
    max_depth: int = 6
    n_estimators: int = 300
    learning_rate: float = 0.05
    early_stopping_fraction: float = 0.10
    early_stopping_rounds: int = 30
    n_jobs: int = -1
    relevance: str = "signed"      # "signed" (default, D-001) or "absolute" (ablation A2)
    gbdt_extra: dict = field(default_factory=dict)


def n_shadows(p: int, cfg: CSSVFConfig) -> int:
    """n_s = min(max(p, 20), 100)."""
    return min(max(p, cfg.min_shadows), cfg.max_shadows)


def threshold_rank(n_s: int, alpha: float) -> int:
    """r = max(1, floor(alpha * (n_s + 1)))."""
    return max(1, math.floor(alpha * (n_s + 1)))


def null_hit_probability(n_s: int, alpha: float) -> float:
    """p0 = r / (n_s + 1): exact hit probability of a feature exchangeable with the shadows."""
    return threshold_rank(n_s, alpha) / (n_s + 1)


def contrast_attributions(phi: np.ndarray) -> np.ndarray:
    """Class-contrast attribution, Eq. (2).

    phi has shape (n, K, p): contribution of feature j to the margin of class l.
    Returns c with shape (n, p, K), where
    c[i, j, k] = phi[i, k, j] - mean_{l != k} phi[i, l, j].
    """
    n, K, p = phi.shape
    total = phi.sum(axis=1, keepdims=True)                 # (n, 1, p)
    c = phi - (total - phi) / (K - 1)                      # (n, K, p)
    return np.transpose(c, (0, 2, 1))


def balanced_weights(y: np.ndarray, K: int) -> np.ndarray:
    """omega_i = n / (K * n_{y_i})."""
    counts = np.bincount(y, minlength=K).astype(float)
    return len(y) / (K * counts[y])


def _stratified_explanation_set(y: np.ndarray, cap: int, rng: np.random.Generator) -> np.ndarray:
    idx = []
    for k in np.unique(y):
        members = np.flatnonzero(y == k)
        if len(members) > cap:
            members = rng.choice(members, size=cap, replace=False)
        idx.append(members)
    return np.sort(np.concatenate(idx))


class CSSVF(Selector):
    """Class-specific Shapley value feature selection (Mode U output by default)."""

    name = "cs_svf"

    def __init__(self, config: CSSVFConfig | None = None):
        self.config = config or CSSVFConfig()

    # ------------------------------------------------------------------ fit
    def fit(self, X: np.ndarray, y: np.ndarray, seed: int) -> "CSSVF":
        cfg = self.config
        t0 = time.perf_counter()
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        classes, y_enc = np.unique(y, return_inverse=True)
        K = len(classes)
        if K < 2:
            raise ValueError("CS-SVF needs at least two classes.")
        n, p = X.shape
        rng = np.random.default_rng(seed)

        n_s = n_shadows(p, cfg)
        r = threshold_rank(n_s, cfg.alpha)
        p0 = r / (n_s + 1)

        B = cfg.n_resamples
        R_real = np.zeros((B, p, K))
        R_shadow = np.zeros((B, n_s, K))
        R_real_alt = np.zeros((B, p, K))
        R_shadow_alt = np.zeros((B, n_s, K))
        hits = np.zeros((p, K), dtype=int)
        self.log_: list[str] = []

        for b in range(B):
            seed_b = int(rng.integers(0, 2**31 - 1))
            rng_b = np.random.default_rng(seed_b)
            # 4.1 shadow features
            if p < cfg.min_shadows:
                src = rng_b.choice(p, size=n_s, replace=True)
            elif p <= cfg.max_shadows:
                src = np.arange(p)
            else:
                src = rng_b.choice(p, size=n_s, replace=False)
            shadows = np.empty((n, n_s), dtype=np.float32)
            for s, j in enumerate(src):
                shadows[:, s] = X[rng_b.permutation(n), j]
            Xb = np.hstack([X, shadows])

            # 4.2 cross-fitted halves
            idx1, idx2 = train_test_split(
                np.arange(n), test_size=0.5, stratify=y_enc, random_state=seed_b
            )
            R_halves = []
            for fit_idx, exp_idx in ((idx1, idx2), (idx2, idx1)):
                model, n_trees = self._fit_surrogate(Xb[fit_idx], y_enc[fit_idx], K, seed_b)
                # explanation set from the held-out half
                e_local = _stratified_explanation_set(y_enc[exp_idx], cfg.n_explain_per_class, rng_b)
                e_idx = exp_idx[e_local]
                phi = model.get_booster().predict(
                    xgb.DMatrix(Xb[e_idx]),
                    pred_contribs=True,
                    iteration_range=(0, n_trees),
                )
                phi = self._as_class_contribs(phi, K)[:, :, :-1]   # drop bias column
                c = contrast_attributions(phi)                     # (m, p + n_s, K)
                ye = y_enc[e_idx]
                Rh = np.zeros((2, p + n_s, K))                     # signed, absolute
                for k in range(K):
                    mask = ye == k
                    if mask.any():
                        Rh[0, :, k] = c[mask, :, k].mean(axis=0)
                        Rh[1, :, k] = np.abs(c[mask, :, k]).mean(axis=0)
                R_halves.append(Rh)
            Rboth = 0.5 * (R_halves[0] + R_halves[1])
            # The selection uses cfg.relevance; the other statistic is kept for ablation A2.
            Rb, Ralt = (Rboth[1], Rboth[0]) if cfg.relevance == "absolute" else (Rboth[0], Rboth[1])
            R_real[b] = Rb[:p]
            R_shadow[b] = Rb[p:]
            R_real_alt[b] = Ralt[:p]
            R_shadow_alt[b] = Ralt[p:]

            # 4.4 hit rule: strictly above the r-th largest shadow score, per class
            thr = -np.sort(-R_shadow[b], axis=0)[r - 1]           # (K,)
            hits += (R_real[b] > thr[None, :]).astype(int)

        # 4.4 binomial test and BH within each class
        pvals = binom.sf(hits - 1, B, p0)                          # P(H >= h)
        subsets: dict[int, list[int]] = {}
        fallback = np.zeros(K, dtype=bool)
        meanR = R_real.mean(axis=0)
        for k in range(K):
            adj = false_discovery_control(pvals[:, k], method="bh")
            sel = np.flatnonzero(adj <= cfg.fdr_q)
            if sel.size == 0:
                sel = np.array([int(np.argmax(meanR[:, k]))])
                fallback[k] = True
            subsets[k] = sorted(int(j) for j in sel)

        self.classes_ = classes
        self.n_shadows_ = n_s
        self.threshold_rank_ = r
        self.p0_ = p0
        self.hits_ = hits
        self.selection_frequency_ = hits / B
        self.pvalues_ = pvals
        self.relevance_ = meanR
        self.relevance_resamples_ = R_real
        self.shadow_relevance_resamples_ = R_shadow
        # The other relevance statistic from the same fits ("absolute" when the
        # selection is signed, and vice versa), for ablation A2 (C-018).
        self.alt_relevance_resamples_ = R_real_alt
        self.alt_shadow_relevance_resamples_ = R_shadow_alt
        self.fallback_ = fallback
        self.subsets_ = subsets
        self.union_ = sorted(set().union(*subsets.values()))
        self.fit_time_s_ = time.perf_counter() - t0
        return self

    # ------------------------------------------------------------ helpers
    def _fit_surrogate(self, X: np.ndarray, y: np.ndarray, K: int, seed: int):
        cfg = self.config
        w = balanced_weights(y, K)
        params = dict(
            objective="multi:softprob",
            num_class=K,
            max_depth=cfg.max_depth,
            n_estimators=cfg.n_estimators,
            learning_rate=cfg.learning_rate,
            tree_method="hist",
            n_jobs=cfg.n_jobs,
            random_state=seed,
            **cfg.gbdt_extra,
        )
        counts = np.bincount(y, minlength=K)
        n_es = max(int(math.ceil(cfg.early_stopping_fraction * len(y))), K)
        # Early stopping needs a stratified hold-out with every class in both parts.
        can_stop = counts.min() >= 2 and n_es <= len(y) - K
        if can_stop:
            tr, es = train_test_split(
                np.arange(len(y)), test_size=n_es, stratify=y, random_state=seed
            )
            model = xgb.XGBClassifier(early_stopping_rounds=cfg.early_stopping_rounds, **params)
            model.fit(
                X[tr], y[tr], sample_weight=w[tr],
                eval_set=[(X[es], y[es])], sample_weight_eval_set=[w[es]], verbose=False,
            )
            n_trees = int(model.best_iteration) + 1
        else:
            self.log_.append("early stopping skipped: a class has fewer than 2 samples in this half")
            model = xgb.XGBClassifier(**params)
            model.fit(X, y, sample_weight=w, verbose=False)
            n_trees = cfg.n_estimators
        return model, n_trees

    @staticmethod
    def _as_class_contribs(phi: np.ndarray, K: int) -> np.ndarray:
        """Normalize XGBoost's contribution output to shape (n, K, p+1)."""
        if phi.ndim == 3:
            return phi
        # Single-output models return (n, p+1); not expected with multi:softprob.
        raise ValueError(f"unexpected contribution shape {phi.shape} for K={K}")

    # ----------------------------------------------------------- outputs
    def global_subset(self) -> list[int]:
        return list(self.union_)

    def class_subsets(self) -> dict[int, list[int]]:
        return {k: list(v) for k, v in self.subsets_.items()}
