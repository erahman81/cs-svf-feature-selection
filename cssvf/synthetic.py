"""Synthetic benchmark with known class-specific relevance (paper Section 5.2).

Each class k owns a block of ``block`` Gaussian features whose mean shifts by
``delta`` standard deviations for class-k samples only. One shared block
shifts by a different amount for every class. The remaining features are
noise. Class priors are geometric, so the largest class is ``ir`` times the
smallest, and n is chosen so that the smallest class has ``min_class`` samples.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SyntheticTruth:
    class_features: dict[int, list[int]]   # true relevant set per class (own block + shared)
    own_block: dict[int, list[int]]
    shared: list[int]
    noise: list[int]
    priors: np.ndarray


def geometric_priors(K: int, ir: float) -> np.ndarray:
    if K == 1:
        return np.ones(1)
    pi = ir ** (-np.arange(K) / (K - 1))
    return pi / pi.sum()


def make_class_specific(
    K: int,
    ir: float,
    n_noise: int,
    block: int = 3,
    delta: float = 1.0,
    min_class: int = 50,
    sign_flip_class: int | None = None,
    seed: int = 0,
):
    """Return X, y, truth.

    sign_flip_class: if set, that class's own block shifts by +delta for one
    random half of its samples and -delta for the other half (the
    heterogeneous-effect scenario).
    """
    rng = np.random.default_rng(seed)
    pi = geometric_priors(K, ir)
    n = int(np.ceil(min_class / pi.min()))
    counts = np.maximum(np.round(pi * n).astype(int), min_class)
    y = np.repeat(np.arange(K), counts)
    n = len(y)

    p_signal = K * block + block
    p = p_signal + n_noise
    X = rng.standard_normal((n, p)).astype(np.float32)

    own_block = {k: list(range(k * block, (k + 1) * block)) for k in range(K)}
    shared = list(range(K * block, K * block + block))
    noise = list(range(p_signal, p))

    for k in range(K):
        rows = np.flatnonzero(y == k)
        shift = np.full(len(rows), delta, dtype=np.float32)
        if sign_flip_class is not None and k == sign_flip_class:
            flip = rng.permutation(len(rows))[: len(rows) // 2]
            shift[flip] = -delta
        X[np.ix_(rows, own_block[k])] += shift[:, None]
    shared_shift = np.linspace(-delta, delta, K)
    X[:, shared] += shared_shift[y][:, None].astype(np.float32)

    perm = rng.permutation(n)
    X, y = X[perm], y[perm]
    truth = SyntheticTruth(
        class_features={k: sorted(own_block[k] + shared) for k in range(K)},
        own_block=own_block,
        shared=shared,
        noise=noise,
        priors=pi,
    )
    return X, y, truth


def recovery(selected: dict[int, list[int]], truth: SyntheticTruth) -> dict:
    """Per-class recall, precision and noise fraction of selected subsets."""
    out = {}
    noise = set(truth.noise)
    for k, true in truth.class_features.items():
        sel = set(selected.get(k, []))
        tp = len(sel & set(true))
        out[k] = {
            "recall": tp / len(true),
            "precision": tp / len(sel) if sel else float("nan"),
            "own_block_recall": len(sel & set(truth.own_block[k])) / len(truth.own_block[k]),
            "noise_fraction": len(sel & noise) / len(sel) if sel else 0.0,
            "n_selected": len(sel),
        }
    return out


# Synthetic grid (concept log C-012, agreed Oct 18, 2026). The grid is defined by
# the number of noise features; total p = 3K + 3 + noise.
GRID_DELTA = (0.5, 0.75, 1.0)
GRID_K = (3, 6, 10)
GRID_IR = (1, 10, 50, 200)
GRID_NOISE = (20, 200, 2000)
GRID_MIN_CLASS = 20
GRID_REPLICATES = 5


def grid_cells(sign_flip: bool = False) -> list[dict]:
    """Every (delta, K, IR, noise, replicate) cell. With sign_flip, the smallest
    class's own block has heterogeneous signs (the signed-relevance blind spot)."""
    return [
        dict(delta=d, K=K, ir=ir, n_noise=nn, rep=rep, sign_flip=sign_flip)
        for d in GRID_DELTA
        for K in GRID_K
        for ir in GRID_IR
        for nn in GRID_NOISE
        for rep in range(GRID_REPLICATES)
    ]
