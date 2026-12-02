"""Unit tests for CS-SVF (paper Section 4).

Run with:  conda run -n cs-svf python -m pytest -q
"""

import numpy as np
import pytest
import xgboost as xgb

from cssvf.selectors.cs_svf import (
    CSSVF,
    CSSVFConfig,
    contrast_attributions,
    n_shadows,
    null_hit_probability,
    threshold_rank,
)
from cssvf.synthetic import make_class_specific, recovery

FAST = CSSVFConfig(n_resamples=10, n_estimators=150, n_jobs=2)


# ---------------------------------------------------------------- Section 4.4 constants
@pytest.mark.parametrize(
    "p, n_s, r",
    [(7, 20, 1), (19, 20, 1), (20, 20, 1), (39, 39, 2), (100, 100, 5), (16063, 100, 5)],
)
def test_shadow_count_and_threshold_rank(p, n_s, r):
    cfg = CSSVFConfig()
    assert n_shadows(p, cfg) == n_s
    assert threshold_rank(n_s, cfg.alpha) == r


def test_null_hit_probability_is_exact():
    assert null_hit_probability(20, 0.05) == pytest.approx(1 / 21)
    assert null_hit_probability(100, 0.05) == pytest.approx(5 / 101)


# ---------------------------------------------------------------- Section 3.4 / Eq. (2)
def test_contrast_is_shift_invariant():
    rng = np.random.default_rng(0)
    phi = rng.normal(size=(5, 4, 7))
    shift = rng.normal(size=(5, 1, 7))          # same attribution added to every class
    assert np.allclose(contrast_attributions(phi), contrast_attributions(phi + shift))


def test_contrast_sums_to_contrast_margin():
    """Efficiency: summing c over features (plus bias) gives f_k - mean_{l != k} f_l."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 6)).astype(np.float32)
    y = (X[:, 0] > 0).astype(int) + (X[:, 1] > 0.5).astype(int)
    m = xgb.XGBClassifier(objective="multi:softprob", n_estimators=30, max_depth=3).fit(X, y)
    d = xgb.DMatrix(X[:10])
    phi = m.get_booster().predict(d, pred_contribs=True)       # (10, K, p+1), bias last
    margin = m.get_booster().predict(d, output_margin=True)    # (10, K)
    K = margin.shape[1]
    c = contrast_attributions(phi)                              # (10, p+1, K)
    contrast_margin = margin - (margin.sum(1, keepdims=True) - margin) / (K - 1)
    assert np.allclose(c.sum(axis=1), contrast_margin, atol=1e-4)


# ---------------------------------------------------------------- behavior on synthetic data
def test_recovers_every_class_block():
    X, y, truth = make_class_specific(K=3, ir=10, n_noise=20, seed=1)
    sel = CSSVF(FAST).fit(X, y, seed=0)
    rec = recovery(sel.class_subsets(), truth)
    for k in range(3):
        assert rec[k]["own_block_recall"] == 1.0, (k, rec[k])
    assert not sel.fallback_.any()


def test_few_noise_features_selected():
    X, y, truth = make_class_specific(K=3, ir=10, n_noise=20, seed=2)
    sel = CSSVF(FAST).fit(X, y, seed=0)
    union = set(sel.global_subset())
    assert len(union & set(truth.noise)) <= 2


def test_pure_noise_mostly_selects_nothing():
    """With labels independent of X, almost every class falls back to one feature."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(600, 30)).astype(np.float32)
    y = rng.integers(0, 3, size=600)
    sel = CSSVF(FAST).fit(X, y, seed=0)
    n_tested = 30 * 3
    n_significant = sum(len(v) for k, v in sel.class_subsets().items() if not sel.fallback_[k])
    assert n_significant / n_tested <= 0.10


def test_same_seed_same_result():
    X, y, _ = make_class_specific(K=3, ir=10, n_noise=10, seed=4)
    a = CSSVF(FAST).fit(X, y, seed=7).class_subsets()
    b = CSSVF(FAST).fit(X, y, seed=7).class_subsets()
    assert a == b


def test_small_feature_count_uses_twenty_shadows():
    X, y, _ = make_class_specific(K=3, ir=5, n_noise=2, seed=5)   # p = 14
    sel = CSSVF(FAST).fit(X, y, seed=0)
    assert sel.n_shadows_ == 20 and sel.threshold_rank_ == 1


def test_rethreshold_matches_fit_and_global_variant():
    from cssvf.selectors.registry import CSSVFGlobal
    from cssvf.thresholds import global_subset, per_class_subsets

    X, y, _ = make_class_specific(3, 10, 20, seed=11)
    sel = CSSVFGlobal(FAST).fit(X, y, seed=11)
    assert per_class_subsets(sel, FAST.fdr_q) == sel.subsets_
    assert global_subset(sel, np.full(3, 1 / 3), FAST.fdr_q) == sel.global_subset()
    # A looser q never selects fewer features.
    assert set(sel.union_) <= set().union(*map(set, per_class_subsets(sel, 0.2).values()))


def test_alt_relevance_matches_absolute_fit():
    """The absolute scores stored by a signed fit equal those of an absolute fit (C-018)."""
    import numpy as np
    from cssvf.selectors.cs_svf import CSSVF, CSSVFConfig
    from cssvf.synthetic import make_class_specific
    from cssvf.thresholds import per_class_subsets

    X, y, _ = make_class_specific(K=3, ir=5, n_noise=10, delta=1.0, min_class=40, seed=2)
    s = CSSVF(CSSVFConfig(n_jobs=2, n_resamples=3)).fit(X, y, seed=5)
    a = CSSVF(CSSVFConfig(n_jobs=2, n_resamples=3, relevance="absolute")).fit(X, y, seed=5)
    np.testing.assert_allclose(s.alt_relevance_resamples_, a.relevance_resamples_, rtol=1e-5, atol=1e-7)
    assert per_class_subsets(s, 0.05, alt=True) == per_class_subsets(a, 0.05)


def test_global_rank_selector_matched_size():
    from cssvf.selectors.registry import make_selector
    from cssvf.synthetic import make_class_specific

    X, y, _ = make_class_specific(K=3, ir=5, n_noise=10, delta=1.0, min_class=40, seed=2)
    sel = make_selector("cs_svf_rank", n_jobs=2, k_override=4).fit(X, y, seed=5)
    assert len(sel.global_subset()) == 4


# ---------------------------------------------------------------- code review (Oct 25, 2026)
@pytest.mark.parametrize("n_s", [20, 100])
def test_null_hit_rate_matches_r_over_ns_plus_one(n_s):
    """Under exchangeability a null feature beats the r-th largest of n_s shadows with
    probability exactly r / (n_s + 1); check it by Monte Carlo."""
    rng = np.random.default_rng(0)
    r = threshold_rank(n_s, 0.05)
    draws = 40_000
    scores = rng.standard_normal((draws, n_s + 1))           # column 0 = real null feature
    thr = -np.sort(-scores[:, 1:], axis=1)[:, r - 1]
    rate = float((scores[:, 0] > thr).mean())
    p0 = null_hit_probability(n_s, 0.05)
    assert p0 == r / (n_s + 1)
    assert abs(rate - p0) < 4 * np.sqrt(p0 * (1 - p0) / draws)


def test_global_ranking_orders_by_pvalue_then_mean_relevance():
    """global_ranking: ascending binomial p-value, ties broken by descending mean relevance."""
    from types import SimpleNamespace

    from cssvf.thresholds import global_ranking

    B, n_s, K = 6, 20, 2
    shadow = np.zeros((B, n_s, K))
    real = np.zeros((B, 4, K))
    real[:, 0, :] = 1.0      # always above the shadows, mean 1.0
    real[:, 1, :] = 3.0      # always above, mean 3.0 -> ties feature 0 on p-value, ranks first
    real[:3, 2, :] = 2.0     # above in half the resamples -> larger p-value
    real[:, 3, :] = -1.0     # never above
    sel = SimpleNamespace(relevance_resamples_=real, shadow_relevance_resamples_=shadow,
                          threshold_rank_=1, p0_=1 / 21)
    assert list(global_ranking(sel, np.full(K, 0.5))) == [1, 0, 2, 3]


def test_preprocessor_output_is_dense():
    """CSSVF.fit calls np.asarray on X; the benchmark preprocessing must never emit sparse output."""
    import pandas as pd
    import scipy.sparse as sp

    from cssvf.datasets import make_preprocessor

    X = pd.DataFrame({"a": [1.0, 2.0, None, 4.0], "c": ["x", "y", "x", None]})
    out = make_preprocessor(X).fit_transform(X)
    assert not sp.issparse(out) and isinstance(out, np.ndarray)
