"""Downstream classifiers (paper Section 5.4) and the two CS-SVF output modes.

Hyperparameters are fixed and never tuned per selector. The values below are
the defaults proposed for the pilot (concept log C-012); change them only
through the concept log.

Mode U / global: one multi-class classifier on a single subset.
Mode E: per class k, a binary k-vs-rest classifier on S_k, calibrated by
Platt scaling in an inner 3-fold CV (isotonic only if every class has at
least 1,000 training samples), scores normalized to sum to one.
"""

from __future__ import annotations

import time

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

CLASSIFIERS = ("xgb", "rf", "lr")
ISOTONIC_MIN_CLASS = 1000
INNER_CV = 3


def class_weights(y: np.ndarray, K: int) -> np.ndarray:
    """Per-sample weights inversely proportional to class frequency: n / (K n_y)."""
    counts = np.bincount(y, minlength=K).astype(float)
    return (len(y) / (K * counts))[y]


def make_classifier(name: str, n_classes: int, seed: int, n_jobs: int = -1):
    seed = int(seed) % (2**32 - 1)  # sklearn and xgboost need a 32-bit seed
    if name == "xgb":
        return XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=1.0,
            tree_method="hist",
            objective="multi:softprob" if n_classes > 2 else "binary:logistic",
            random_state=seed,
            n_jobs=n_jobs,
            verbosity=0,
        )
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=500, class_weight="balanced", random_state=seed, n_jobs=n_jobs
        )
    if name == "lr":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, random_state=seed),
        )
    raise ValueError(f"unknown classifier {name!r}")


def _fit(model, name: str, X: np.ndarray, y: np.ndarray, K: int):
    # XGBoost has no class_weight argument; the other two set it in the constructor.
    if name == "xgb":
        return model.fit(X, y, sample_weight=class_weights(y, K))
    return model.fit(X, y)


def fit_predict_single(name: str, X_tr, y_tr, X_te, cols: list[int], K: int, seed: int, n_jobs: int = -1):
    """Mode U or a global selector: one multi-class model on columns ``cols``.

    Returns (proba, train seconds, predict seconds).
    """
    t0 = time.perf_counter()
    model = _fit(make_classifier(name, K, seed, n_jobs), name, X_tr[:, cols], y_tr, K)
    t1 = time.perf_counter()
    proba = model.predict_proba(X_te[:, cols])
    return proba, t1 - t0, time.perf_counter() - t1


def fit_predict_mode_e(
    name: str, X_tr, y_tr, X_te, subsets: dict[int, list[int]], K: int, seed: int, n_jobs: int = -1
):
    """Mode E: calibrated one-vs-rest classifiers, one per class subset.

    Returns (proba, train seconds, predict seconds), summed over the K models.
    """
    t_fit = t_pred = 0.0
    counts = np.bincount(y_tr, minlength=K)
    method = "isotonic" if counts.min() >= ISOTONIC_MIN_CLASS else "sigmoid"
    scores = np.zeros((len(X_te), K))
    for k in range(K):
        cols = subsets[k]
        yk = (y_tr == k).astype(int)
        base = make_classifier(name, 2, seed + k, n_jobs)
        if name == "xgb":
            # Class weighting goes into the base learner only. Passing sample
            # weights to the calibrator would calibrate to balanced priors.
            base.set_params(scale_pos_weight=(yk == 0).sum() / max((yk == 1).sum(), 1))
        cal = CalibratedClassifierCV(base, method=method, cv=INNER_CV)
        t0 = time.perf_counter()
        cal.fit(X_tr[:, cols], yk)
        t1 = time.perf_counter()
        scores[:, k] = cal.predict_proba(X_te[:, cols])[:, 1]
        t_fit += t1 - t0
        t_pred += time.perf_counter() - t1
    total = scores.sum(axis=1, keepdims=True)
    # If every calibrated score is zero, fall back to a uniform vector.
    proba = np.where(total > 0, scores / np.where(total > 0, total, 1), 1.0 / K)
    return proba, t_fit, t_pred
