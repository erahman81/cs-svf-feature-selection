import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_d013_ablations import AblationCSSVF  # noqa: E402

from cssvf.selectors.cs_svf import CSSVF, CSSVFConfig
from cssvf.synthetic import make_class_specific


def _fit(**kw):
    X, y, _ = make_class_specific(K=3, ir=10, n_noise=10, delta=1.0, min_class=40, seed=3)
    cfg = CSSVFConfig(n_jobs=2, n_resamples=3)
    return X, y, AblationCSSVF(cfg, **kw).fit(X, y, seed=7), cfg


def test_switches_off_reproduce_cssvf():
    X, y, sel, cfg = _fit()
    ref = CSSVF(cfg).fit(X, y, seed=7)
    assert np.array_equal(sel.relevance_resamples_, ref.relevance_resamples_)


def test_each_switch_changes_relevance():
    _, _, base, _ = _fit()
    for kw in ({"in_sample": True}, {"balanced": False}, {"surrogate": "rf"}):
        _, _, sel, _ = _fit(**kw)
        assert np.abs(sel.relevance_ - base.relevance_).max() > 0, kw
