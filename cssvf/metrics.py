"""Evaluation metrics (paper Section 5.5)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    matthews_corrcoef,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize


def minority_classes(class_counts: np.ndarray) -> np.ndarray:
    """Classes with prior below half a balanced share: pi_k < 1/(2K) (concept K16, C-010)."""
    K = len(class_counts)
    pi = class_counts / class_counts.sum()
    return np.flatnonzero(pi < 1.0 / (2 * K))


def expected_calibration_error(y: np.ndarray, proba: np.ndarray, n_bins: int = 15) -> float:
    """Top-label ECE with equal-width bins."""
    conf = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def evaluate(y_true: np.ndarray, proba: np.ndarray, train_class_counts: np.ndarray) -> dict:
    """All metrics for one fold. Labels are 0..K-1; proba has K columns.

    Minority classes are defined from the training fold's class counts.
    """
    K = proba.shape[1]
    labels = np.arange(K)
    y_pred = proba.argmax(axis=1)
    out = {
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "log_loss": log_loss(y_true, np.clip(proba, 1e-15, 1), labels=labels),
        "ece": expected_calibration_error(y_true, proba),
    }
    minority = minority_classes(train_class_counts)
    if minority.size:
        rec = recall_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
        out["minority_recall"] = float(rec[minority].mean())
    else:
        out["minority_recall"] = float("nan")
    present = np.unique(y_true)
    try:
        if len(present) == K:
            out["auc_ovo_macro"] = roc_auc_score(y_true, proba, multi_class="ovo", average="macro", labels=labels)
        else:
            out["auc_ovo_macro"] = float("nan")
    except ValueError:
        out["auc_ovo_macro"] = float("nan")
    Y = label_binarize(y_true, classes=labels)
    ap = [average_precision_score(Y[:, k], proba[:, k]) for k in labels if Y[:, k].any()]
    out["auprc_ovr_macro"] = float(np.mean(ap)) if ap else float("nan")
    return {k: float(v) for k, v in out.items()}
