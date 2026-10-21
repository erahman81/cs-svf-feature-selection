import numpy as np
import pytest

from cssvf.selectors.baselines import BASELINES, ClassRankingSelector, RankingSelector
from cssvf.selectors.registry import make_selector
from cssvf.synthetic import make_class_specific


@pytest.fixture(scope="module")
def data():
    X, y, truth = make_class_specific(K=3, ir=5, n_noise=20, delta=1.5, min_class=40, seed=1)
    return X, y, truth


@pytest.mark.parametrize("name", sorted(BASELINES))
def test_baseline_runs_and_finds_signal(name, data):
    X, y, truth = data
    sel = make_selector(name, n_jobs=2).fit(X, y, seed=3)
    S = sel.global_subset()
    assert S and all(0 <= j < X.shape[1] for j in S) and len(set(S)) == len(S)
    signal = set(range(X.shape[1])) - set(truth.noise)
    if name != "random":
        assert len(set(S) & signal) >= 1
    per = sel.class_subsets()
    if per is not None:
        assert sorted(set().union(*per.values())) == sorted(S)


@pytest.mark.parametrize("name", sorted(n for n, c in BASELINES.items()
                                        if issubclass(c, RankingSelector)))
def test_equal_size(name, data):
    X, y, _ = data
    sel = make_selector(name, n_jobs=2, k_override=7).fit(X, y, seed=3)
    if issubclass(BASELINES[name], ClassRankingSelector):
        assert len(sel.global_subset()) >= 7
    else:
        assert len(sel.global_subset()) == 7


def test_stopping_rule_selectors_refuse_equal_size():
    with pytest.raises(ValueError):
        make_selector("boruta", k_override=5)


def test_runner_selection_records_every_selector(tmp_path, data):
    """run.selection() must handle each selector's bookkeeping (Boruta's scalar fallback_)."""
    import run

    X, y, _ = data
    for name in ("boruta", "cs_svf"):
        union, per, _ = run.selection(name, X, y, 3, tmp_path / f"{name}.json", 2)
        assert union and (tmp_path / f"{name}.json").exists()


def test_error_rows_use_success_modes():
    """Error rows must carry the modes a successful run writes, so reruns replace them."""
    import run
    from cssvf.selectors.registry import SELECTORS

    per_class = {"cs_svf", "perclass_shap_topk", "pineda_mi"}
    for name in SELECTORS:
        assert run.result_modes(name) == (["U", "E"] if name in per_class else ["global"]), name
