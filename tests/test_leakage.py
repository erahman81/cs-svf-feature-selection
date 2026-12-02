import numpy as np
import pandas as pd

from cssvf.datasets import DatasetSpec, clean, leakage_columns, purity_flags


def _data(seed=0):
    rng = np.random.default_rng(seed)
    y = pd.Series(rng.choice(["a", "b", "c"], size=300, p=[0.5, 0.3, 0.2]))
    X = pd.DataFrame({"x1": rng.normal(size=300), "x2": rng.normal(size=300)})
    return X, y


def test_one_hot_target_leak_is_dropped():
    X, y = _data()
    for k in ("a", "b", "c"):                       # one-hot copy of the target
        X[f"is_{k}"] = (y == k).astype(int)
    Xc, yc, rep = clean(X, y, DatasetSpec(0, "toy", "test"))
    assert sorted(rep["leakage_dropped"]) == ["is_a", "is_b", "is_c"]
    assert list(Xc.columns) == ["x1", "x2"]
    assert rep["p"] == 2


def test_constant_and_ordinary_columns_are_kept():
    X, y = _data(1)
    X["const"] = 1.0                                # constant overall: not leakage
    X["coarse"] = (y == "a").astype(int) + (y == "b").astype(int)   # constant per class -> leak
    assert leakage_columns(X, y.to_numpy()) == ["coarse"]


def test_purity_flag_does_not_drop():
    X, y = _data(2)
    near = (y == "c").astype(int).to_numpy().copy()
    near[np.flatnonzero(y.to_numpy() == "c")[0]] = 0   # one class-c row breaks determinism
    X["near"] = near
    assert "near" not in leakage_columns(X, y.to_numpy())
    flags = purity_flags(X, y.to_numpy())
    assert "near" in flags and flags["near"][0][1] >= 10
