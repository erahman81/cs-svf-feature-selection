"""The runner must hand the selector training rows only (expert review, C-018)."""

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

import run
from cssvf.selectors.base import Selector


def test_selector_sees_training_rows_only(tmp_path, monkeypatch):
    n = 60
    rng = np.random.default_rng(0)
    # Column "rowid" carries each row's index, so we can see which rows reach fit().
    X = pd.DataFrame({"rowid": np.arange(n, dtype=float), "x": rng.standard_normal(n)})
    y = np.repeat([0, 1, 2], n // 3)
    train = np.arange(0, n, 2)
    test = np.arange(1, n, 2)
    seen = {}

    class Spy(Selector):
        name = "spy"

        def fit(self, Xf, yf, seed):
            seen["rows"] = set(np.round(Xf[:, 0]).astype(int).tolist())
            seen["y"] = yf.copy()
            return self

        def global_subset(self):
            return [0, 1]

    spec = SimpleNamespace(openml_id=999999, name="fake", capped=False)
    monkeypatch.setattr(run, "BY_ID", {999999: spec})
    monkeypatch.setattr(run, "load_raw", lambda *a, **k: (X, pd.Series(y), None))
    monkeypatch.setattr(run, "clean", lambda Xr, yr, s: (Xr, np.asarray(yr), {"K": 3, "imbalance_ratio": 1.0}))
    monkeypatch.setattr(run, "load_split", lambda *a, **k: {"seed": 1, "train": train.tolist(), "test": test.tolist()})
    monkeypatch.setattr(run, "make_preprocessor", lambda df: SimpleNamespace(
        fit_transform=lambda d: d.to_numpy(), transform=lambda d: d.to_numpy()))
    monkeypatch.setattr(run, "make_selector", lambda *a, **k: Spy())
    monkeypatch.setattr(sys, "argv", ["run.py", "--dataset", "999999", "--selector", "spy",
                                      "--classifiers", "lr", "--folds", "0:0",
                                      "--results-dir", str(tmp_path), "--n-jobs", "1"])
    assert run.main() == 0
    assert seen["rows"] == set(train.tolist())
    assert np.array_equal(seen["y"], y[train])
