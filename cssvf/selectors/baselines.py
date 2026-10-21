"""Baseline selectors (paper Section 5.3).

Two kinds:

* Ranking methods score every feature (globally, or per class). The subset
  size is k = max(1, ceil(f p)), with f chosen by inner 3-fold CV on macro-F1
  from F_GRID (D-008). For the equal-size comparison the runner sets
  ``k_override`` to |S*| of CS-SVF in the same fold, and no inner CV is run.
* Selectors with their own stopping rule (Boruta, RFECV) use their defaults.

Inner-CV evaluator (C-016): a class-balanced random forest with 200 trees.
The ranking is computed once on the whole training fold, and only the choice
of f is cross-validated.

Shapley-based baselines use the CS-SVF surrogate settings (CSSVFConfig), so
differences come from the selection rule and not from the model.
"""

from __future__ import annotations

import math

import numpy as np
import xgboost as xgb
from scipy.stats import binom
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFECV, f_classif, mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .base import Selector
from .cs_svf import CSSVF, CSSVFConfig

F_GRID = (0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0)   # D-008: up to all features
INNER_CV = 3
MRMR_POOL = 500          # mRMR searches the top features by relevance only
RELIEFF_NEIGHBORS = 10
RELIEFF_MAX_SAMPLES = 1000


def k_from_fraction(f: float, p: int) -> int:
    return max(1, math.ceil(f * p))


def _inner_evaluator(seed: int, n_jobs: int):
    return RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                  random_state=seed % (2**32 - 1), n_jobs=n_jobs)


def _top(scores: np.ndarray, k: int) -> list[int]:
    # Stable order: ties are broken by column index.
    return sorted(np.argsort(-scores, kind="stable")[:k].tolist())


class RankingSelector(Selector):
    """Global ranking. Subclasses implement ``scores(X, y, seed)``."""

    k_override: int | None = None

    def __init__(self, n_jobs: int = -1):
        self.n_jobs = n_jobs

    def scores(self, X, y, seed) -> np.ndarray:
        raise NotImplementedError

    def subset_for_k(self, k: int) -> list[int]:
        return _top(self.scores_, k)

    def fit(self, X, y, seed):
        self.scores_ = np.nan_to_num(np.asarray(self.scores(X, y, seed), dtype=float), nan=-np.inf)
        p = X.shape[1]
        if self.k_override is not None:
            self.k_, self.f_ = min(int(self.k_override), p), None
        else:
            self.f_ = self._choose_f(X, y, seed)
            self.k_ = k_from_fraction(self.f_, p)
        self.selected_ = self.subset_for_k(self.k_)
        return self

    def _choose_f(self, X, y, seed):
        cv = StratifiedKFold(INNER_CV, shuffle=True, random_state=seed % (2**32 - 1))
        best_f, best = F_GRID[0], -1.0
        for f in F_GRID:
            cols = self.subset_for_k(k_from_fraction(f, X.shape[1]))
            s = []
            for a, b in cv.split(X, y):
                m = _inner_evaluator(seed, self.n_jobs).fit(X[a][:, cols], y[a])
                s.append(f1_score(y[b], m.predict(X[b][:, cols]), average="macro"))
            if np.mean(s) > best + 1e-12:   # ties keep the smaller f
                best_f, best = f, float(np.mean(s))
        return best_f

    def global_subset(self):
        return list(self.selected_)


class ClassRankingSelector(RankingSelector):
    """Per-class rankings; class k keeps its top k features, the union is S*.

    ``class_scores`` returns an array of shape (p, K). For the equal-size
    comparison, k per class is the smallest value whose union reaches |S*|.
    """

    def class_scores(self, X, y, seed) -> np.ndarray:
        raise NotImplementedError

    def scores(self, X, y, seed):
        self.class_scores_ = np.nan_to_num(np.asarray(self.class_scores(X, y, seed), dtype=float),
                                           nan=-np.inf)
        return self.class_scores_.max(axis=1)

    def _per_class(self, k: int) -> dict[int, list[int]]:
        return {c: _top(self.class_scores_[:, c], k) for c in range(self.class_scores_.shape[1])}

    def subset_for_k(self, k: int) -> list[int]:
        return sorted(set().union(*self._per_class(k).values()))

    def fit(self, X, y, seed):
        self.scores_ = self.scores(X, y, seed)
        p = X.shape[1]
        if self.k_override is not None:
            target = min(int(self.k_override), p)
            k = 1
            while k < p and len(self.subset_for_k(k)) < target:
                k += 1
            self.k_, self.f_ = k, None
        else:
            self.f_ = self._choose_f(X, y, seed)
            self.k_ = k_from_fraction(self.f_, p)
        self.per_class_ = self._per_class(self.k_)
        self.selected_ = sorted(set().union(*self.per_class_.values()))
        return self

    def class_subsets(self):
        return {c: list(v) for c, v in self.per_class_.items()}


# --------------------------------------------------------------- reference
class RandomSubset(RankingSelector):
    """Random subset of size |S*|. Without k_override it falls back to inner CV."""

    name = "random"

    def scores(self, X, y, seed):
        return np.random.default_rng(seed).random(X.shape[1])


# ------------------------------------------------------------------ filters
class AnovaF(RankingSelector):
    name = "anova"

    def scores(self, X, y, seed):
        F, _ = f_classif(X, y)
        return F


class MutualInfo(RankingSelector):
    name = "mi"

    def scores(self, X, y, seed):
        return mutual_info_classif(X, y, random_state=seed % (2**32 - 1))


def _discretize(X: np.ndarray, bins: int = 10) -> np.ndarray:
    out = np.empty(X.shape, dtype=np.int16)
    for j in range(X.shape[1]):
        edges = np.unique(np.quantile(X[:, j], np.linspace(0, 1, bins + 1)[1:-1]))
        out[:, j] = np.searchsorted(edges, X[:, j], side="right")
    return out


def _mi_discrete(a: np.ndarray, b: np.ndarray) -> float:
    joint = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(joint, (a, b), 1)
    joint /= joint.sum()
    pa, pb = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    nz = joint > 0
    return float((joint[nz] * np.log(joint[nz] / (pa @ pb)[nz])).sum())


class MRMR(RankingSelector):
    """mRMR, MID criterion (Peng et al. 2005), on features discretized into 10
    quantile bins. Greedy order over the top MRMR_POOL features by relevance;
    the rest follow in relevance order."""

    name = "mrmr"

    def scores(self, X, y, seed):
        D = _discretize(X)
        p = X.shape[1]
        rel = np.array([_mi_discrete(D[:, j], y) for j in range(p)])
        pool = np.argsort(-rel, kind="stable")[: min(MRMR_POOL, p)]
        order = [int(pool[0])]
        red = np.zeros(len(pool))
        remaining = np.ones(len(pool), dtype=bool)
        remaining[0] = False
        while remaining.any():
            last = D[:, order[-1]]
            idx = np.flatnonzero(remaining)
            red[idx] += [_mi_discrete(D[:, pool[i]], last) for i in idx]
            crit = rel[pool[idx]] - red[idx] / len(order)
            pick = idx[int(np.argmax(crit))]
            order.append(int(pool[pick]))
            remaining[pick] = False
        s = np.full(p, -np.inf)
        s[order] = np.arange(len(order), 0, -1, dtype=float) + p
        rest = np.setdiff1d(np.arange(p), order)
        s[rest] = rel[rest]   # below every pooled feature, since rel < p
        return s


class ReliefF(RankingSelector):
    """ReliefF (Robnik-Sikonja & Kononenko 2003) with 10 neighbors, features
    scaled to [0, 1], at most 1000 sampled instances, prior-weighted misses."""

    name = "relieff"

    def scores(self, X, y, seed):
        rng = np.random.default_rng(seed)
        lo, hi = X.min(0), X.max(0)
        Z = (X - lo) / np.where(hi > lo, hi - lo, 1)
        n, p = Z.shape
        classes = np.unique(y)
        prior = np.bincount(y, minlength=classes.max() + 1) / n
        idx = rng.permutation(n)[: min(n, RELIEFF_MAX_SAMPLES)]
        nns = {}
        for c in classes:
            rows = np.flatnonzero(y == c)
            nns[c] = (rows, NearestNeighbors(n_neighbors=min(RELIEFF_NEIGHBORS + 1, len(rows)),
                                             metric="manhattan").fit(Z[rows]))
        W = np.zeros(p)
        for i in idx:
            for c in classes:
                rows, nn = nns[c]
                _, nb = nn.kneighbors(Z[i : i + 1])
                nb = rows[nb[0]]
                nb = nb[nb != i][:RELIEFF_NEIGHBORS]
                if len(nb) == 0:
                    continue
                diff = np.abs(Z[nb] - Z[i]).mean(0)
                if c == y[i]:
                    W -= diff
                else:
                    W += prior[c] / (1 - prior[y[i]]) * diff
        return W / len(idx)


# --------------------------------------------------------- embedded / wrapper
class L1Logistic(RankingSelector):
    """L1 multinomial logistic regression (C = 0.1, standardized, balanced);
    score = max |coefficient| over classes."""

    name = "l1_lr"

    def scores(self, X, y, seed):
        Z = StandardScaler().fit_transform(X)
        m = LogisticRegression(penalty="l1", C=0.1, solver="saga", class_weight="balanced",
                               max_iter=2000, random_state=seed % (2**32 - 1)).fit(Z, y)
        return np.abs(m.coef_).max(axis=0)


class GainImportance(RankingSelector):
    """XGBoost gain importance of the CS-SVF surrogate, fitted on the whole fold."""

    name = "gain"

    def scores(self, X, y, seed):
        model, _ = _surrogate(X, y, seed, self.n_jobs)
        g = model.get_booster().get_score(importance_type="gain")
        s = np.zeros(X.shape[1])
        for key, v in g.items():
            s[int(key[1:])] = v
        return s


class PermutationImp(RankingSelector):
    """Permutation importance (macro-F1, 5 repeats) of the surrogate on a
    stratified 30% hold-out of the training fold."""

    name = "perm"

    def scores(self, X, y, seed):
        a, b = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y,
                                random_state=seed % (2**32 - 1))
        model, _ = _surrogate(X[a], y[a], seed, self.n_jobs)
        r = permutation_importance(model, X[b], y[b], scoring="f1_macro", n_repeats=5,
                                   random_state=seed % (2**32 - 1), n_jobs=1)
        return r.importances_mean


class RFECVForest(Selector):
    """RFECV with a balanced random forest (100 trees), 10% step, 3-fold, macro-F1."""

    name = "rfecv"

    def __init__(self, n_jobs: int = -1):
        self.n_jobs = n_jobs

    def fit(self, X, y, seed):
        s = seed % (2**32 - 1)
        est = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=s,
                                     n_jobs=self.n_jobs)
        r = RFECV(est, step=0.1, cv=StratifiedKFold(INNER_CV, shuffle=True, random_state=s),
                  scoring="f1_macro", min_features_to_select=1).fit(X, y)
        self.selected_ = np.flatnonzero(r.support_).tolist()
        return self

    def global_subset(self):
        return list(self.selected_)


class Boruta(Selector):
    """Boruta (Kursa & Rudnicki 2010): balanced random forest, shadow maximum,
    up to 100 iterations, two-sided binomial test at 0.01 with Bonferroni.
    Tentative features at the end are rejected. If nothing is confirmed, the
    feature with the most hits is kept."""

    name = "boruta"
    max_iter = 100
    alpha = 0.01

    def __init__(self, n_jobs: int = -1):
        self.n_jobs = n_jobs

    def fit(self, X, y, seed):
        rng = np.random.default_rng(seed)
        n, p = X.shape
        status = np.zeros(p, dtype=int)            # 0 tentative, 1 confirmed, -1 rejected
        hits = np.zeros(p, dtype=int)
        it = 0
        for it in range(1, self.max_iter + 1):
            act = np.flatnonzero(status >= 0)
            if not (status == 0).any():
                break
            Xa = X[:, act]
            sh = np.column_stack([rng.permutation(Xa[:, j]) for j in range(Xa.shape[1])])
            rf = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                        random_state=int(rng.integers(2**31)), n_jobs=self.n_jobs)
            rf.fit(np.hstack([Xa, sh]), y)
            imp = rf.feature_importances_
            hits[act] += imp[: len(act)] > imp[len(act):].max()
            tent = np.flatnonzero(status == 0)
            a = self.alpha / p
            status[tent[binom.sf(hits[tent] - 1, it, 0.5) < a]] = 1
            status[tent[binom.cdf(hits[tent], it, 0.5) < a]] = -1
        self.n_iter_ = it
        sel = np.flatnonzero(status == 1)
        self.fallback_ = len(sel) == 0
        self.selected_ = sel.tolist() if len(sel) else [int(np.argmax(hits))]
        return self

    def global_subset(self):
        return list(self.selected_)


# ---------------------------------------------------------- Shapley rankings
def _surrogate(X, y, seed, n_jobs):
    helper = CSSVF(CSSVFConfig(n_jobs=n_jobs))
    helper.log_ = []
    K = int(y.max()) + 1
    return helper._fit_surrogate(X, y, K, seed)


def _shap_values(X, y, seed, n_jobs, X_explain=None):
    """TreeSHAP contributions (n, p, K) of the surrogate, bias column dropped."""
    model, n_trees = _surrogate(X, y, seed, n_jobs)
    Xe = X if X_explain is None else X_explain
    phi = model.get_booster().predict(xgb.DMatrix(Xe), pred_contribs=True,
                                      iteration_range=(0, n_trees))
    return np.transpose(CSSVF._as_class_contribs(phi, int(y.max()) + 1), (0, 2, 1))[:, :-1, :]


class MeanAbsShap(RankingSelector):
    """Global mean |SHAP| over all training samples and classes (prior-weighted)."""

    name = "shap_topk"

    def scores(self, X, y, seed):
        return np.abs(_shap_values(X, y, seed, self.n_jobs)).mean(axis=(0, 2))


class UndersampledShap(RankingSelector):
    """Random undersampling to the smallest class, then global mean |SHAP|."""

    name = "rus_shap_topk"

    def scores(self, X, y, seed):
        rng = np.random.default_rng(seed)
        m = np.bincount(y).min()
        idx = np.concatenate([rng.choice(np.flatnonzero(y == c), m, replace=False)
                              for c in np.unique(y)])
        return np.abs(_shap_values(X[idx], y[idx], seed, self.n_jobs)).mean(axis=(0, 2))


class PerClassShap(ClassRankingSelector):
    """Per class k: mean |SHAP| of class k's output over class-k samples."""

    name = "perclass_shap_topk"

    def class_scores(self, X, y, seed):
        phi = _shap_values(X, y, seed, self.n_jobs)
        return np.column_stack([np.abs(phi[y == c, :, c]).mean(0) for c in range(phi.shape[2])])


class PinedaMI(ClassRankingSelector):
    """Pineda-Bautista et al. (2011) class-specific framework with a
    one-vs-rest mutual-information ranking per class; union output. Their
    ensemble decision rule is approximated by Mode E (C-016)."""

    name = "pineda_mi"

    def class_scores(self, X, y, seed):
        s = seed % (2**32 - 1)
        return np.column_stack([mutual_info_classif(X, (y == c).astype(int), random_state=s)
                                for c in np.unique(y)])


BASELINES = {cls.name: cls for cls in (
    RandomSubset, AnovaF, MutualInfo, MRMR, ReliefF, L1Logistic, GainImportance,
    PermutationImp, RFECVForest, Boruta, MeanAbsShap, UndersampledShap, PerClassShap, PinedaMI,
)}
