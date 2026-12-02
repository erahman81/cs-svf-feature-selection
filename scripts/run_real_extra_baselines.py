"""Powershap and shap-select on the real benchmark (D-013; evaluation only).

Runs run.py's own fold loop (same splits, preprocessing, 50k cap, seeds, classifiers, row
schema and per-fold subset cache) with two extra selectors, each at its own size with its
package's default stopping rule:

  powershap    powershap.PowerShap with default settings (automatic mode, power_alpha 0.01),
               stratified internal splits. The model is an XGBoost classifier with the CS-SVF
               surrogate settings (depth 6, 300 rounds, lr 0.05, hist, early stopping 30).
               Class-balanced sample weights are NOT applied: PowerShap splits the data
               internally and does not split a sample_weight vector with it.
  shap_select  shap_select.shap_select (task="multiclass", threshold 0.05, default alpha):
               a CS-SVF-style surrogate (class-balanced weights, early stopping) is fitted
               on a stratified 80% of the training fold and shap-select runs on the other 20%.

If a package selects nothing, the single top feature (powershap impact, shap-select t-value)
is kept and the fold is marked with fallback_ = True.

Usage:  python scripts/run_real_extra_baselines.py [--datasets ...] [--selectors powershap shap_select]
                                                 [--folds 0:0] [--n-jobs 4]
"""

from __future__ import annotations

import argparse
import io
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run  # noqa: E402
from cssvf.selectors.base import Selector  # noqa: E402
from cssvf.selectors.cs_svf import CSSVF, CSSVFConfig, balanced_weights  # noqa: E402

# Small to large by clean n x encoded p.
DATASETS = [40682, 39, 181, 40691, 2, 35, 40498, 30, 1466, 5, 40707, 182, 1475, 6, 40685,
            1515, 40670, 1476, 1106, 40672, 1113, 1596]


def _frame(X):
    return pd.DataFrame(np.asarray(X, dtype=np.float32), columns=[f"x{j}" for j in range(X.shape[1])])


class PowerShapSelector(Selector):
    name = "powershap"

    def __init__(self, n_jobs: int = 4):
        self.n_jobs = n_jobs

    def fit(self, X, y, seed):
        from powershap import PowerShap
        from xgboost import XGBClassifier
        cfg = CSSVFConfig(n_jobs=self.n_jobs)
        model = XGBClassifier(objective="multi:softprob", max_depth=cfg.max_depth, n_estimators=cfg.n_estimators,
                              learning_rate=cfg.learning_rate, tree_method="hist", n_jobs=self.n_jobs,
                              random_state=int(seed), early_stopping_rounds=cfg.early_stopping_rounds)
        Xd = _frame(X)
        ps = PowerShap(model=model, stratify=True, show_progress=False, verbose=False)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            ps.fit(Xd, np.asarray(y), verbose=False)
        mask = np.asarray(ps._get_support_mask(), dtype=bool)
        sel = np.flatnonzero(mask)
        self.fallback_ = sel.size == 0
        if self.fallback_:
            impact = ps._processed_shaps_df["impact"].reindex(Xd.columns).fillna(-np.inf).to_numpy()
            sel = np.array([int(np.argmax(impact))])
        self.selected_ = sorted(int(j) for j in sel)
        return self

    def global_subset(self):
        return list(self.selected_)


class ShapSelectSelector(Selector):
    name = "shap_select"
    val_share = 0.2          # package usage: fit on 80% of the training fold, test on 20%

    def __init__(self, n_jobs: int = 4):
        self.n_jobs = n_jobs

    def fit(self, X, y, seed):
        from shap_select import shap_select
        from sklearn.model_selection import train_test_split
        from xgboost import XGBClassifier
        y = np.asarray(y)
        K = len(np.unique(y))
        cfg = CSSVFConfig(n_jobs=self.n_jobs)
        Xd = _frame(X)
        tr, va = train_test_split(np.arange(len(y)), test_size=self.val_share, stratify=y,
                                  random_state=int(seed) % (2**32 - 1))
        helper = CSSVF(cfg)
        helper.log_ = []
        _, n_trees = helper._fit_surrogate(Xd.iloc[tr].to_numpy(), y[tr], K, int(seed))   # tree count only
        model = XGBClassifier(objective="multi:softprob", max_depth=cfg.max_depth, n_estimators=n_trees,
                              learning_rate=cfg.learning_rate, tree_method="hist", n_jobs=self.n_jobs,
                              random_state=int(seed))
        model.fit(Xd.iloc[tr], y[tr], sample_weight=balanced_weights(y[tr], K), verbose=False)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            out = shap_select(model, Xd.iloc[va], pd.Series(y[va], index=Xd.index[va]),
                              feature_names=list(Xd.columns), task="multiclass", threshold=0.05)
        pos = {c: j for j, c in enumerate(Xd.columns)}
        sel = [pos[c] for c in out.loc[out["selected"] == 1, "feature name"]]
        self.fallback_ = len(sel) == 0
        if self.fallback_:
            sel = [pos[out.sort_values("t-value", ascending=False)["feature name"].iloc[0]]]
        self.selected_ = sorted(sel)
        return self

    def global_subset(self):
        return list(self.selected_)


class ShapSelectVal50(ShapSelectSelector):
    """D-016 sensitivity arm: validation share 50% instead of 20%."""
    name = "shap_select_val50"
    val_share = 0.5


EXTRA = {"powershap": PowerShapSelector, "shap_select": ShapSelectSelector, "shap_select_val50": ShapSelectVal50}
_orig_make_selector = run.make_selector
_orig_selection = run.selection

# D-016: per-fold selection budget for shap-select. Each fold's selection runs in a child
# process that is killed at BUDGET_S; run.py's own --budget-hours check then writes the
# fold as did_not_finish. If a dataset's first STOP_AFTER folds all hit the budget, the
# remaining folds are written as did_not_finish without running (selection_time_s = inf
# marks "not run").
BUDGET_S = 3600.0
STOP_AFTER = 2
BUDGETED = {"shap_select", "shap_select_val50"}
_state = {"timeouts": 0, "folds_tried": 0, "skip": False}


def _child_fit(name, X, y, seed, n_jobs, conn):
    try:
        sel = EXTRA[name](n_jobs=n_jobs).fit(X, y, seed)
        conn.send(("ok", sel.global_subset(), bool(getattr(sel, "fallback_", False))))
    except Exception as e:  # report the failure to the parent
        conn.send(("error", f"{type(e).__name__}: {e}", False))
    conn.close()


def budgeted_selection(selector_name, X_tr, y_tr, seed, cache, n_jobs, k_override=None):
    import json
    import multiprocessing as mp
    import time
    if selector_name not in BUDGETED:
        return _orig_selection(selector_name, X_tr, y_tr, seed, cache, n_jobs, k_override)
    if cache.exists():
        s = json.loads(cache.read_text())
        return s["union"], None, s["selection_time_s"]
    cache.parent.mkdir(parents=True, exist_ok=True)
    if _state["skip"]:
        cache.write_text(json.dumps({"union": [0], "per_class": None, "selection_time_s": float("inf"),
                                     "seed": seed, "status": "not_run_after_budget"}))
        return [0], None, float("inf")
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe(duplex=False)
    t0 = time.perf_counter()
    proc = ctx.Process(target=_child_fit, args=(selector_name, X_tr, y_tr, seed, n_jobs, child), daemon=True)
    proc.start()
    child.close()
    got = parent.poll(BUDGET_S)
    secs = time.perf_counter() - t0
    _state["folds_tried"] += 1
    if not got:
        proc.kill()
        proc.join()
        _state["timeouts"] += 1
        if _state["folds_tried"] == STOP_AFTER and _state["timeouts"] == STOP_AFTER:
            _state["skip"] = True
        cache.write_text(json.dumps({"union": [0], "per_class": None, "selection_time_s": secs,
                                     "seed": seed, "status": "timeout"}))
        return [0], None, secs
    status, union, fallback = parent.recv()
    proc.join()
    if status != "ok":
        raise RuntimeError(union)
    cache.write_text(json.dumps({"union": union, "per_class": None, "selection_time_s": secs,
                                 "seed": seed, "fallback": fallback}))
    return union, None, secs


def make_selector(name, n_jobs=-1, k_override=None):
    if name in EXTRA:
        if k_override is not None:
            raise ValueError(f"{name} has its own stopping rule; no equal-size variant")
        return EXTRA[name](n_jobs=4 if n_jobs in (None, -1) else n_jobs)
    return _orig_make_selector(name, n_jobs=n_jobs, k_override=k_override)


def complete(results_dir: Path, d: int, label: str) -> bool:
    """Every fold has a final row (ok, or did_not_finish under the D-016 budget)."""
    for c in run.CLASSIFIERS:
        f = results_dir / str(d) / f"{label}__{c}.csv"
        if not f.exists():
            return False
        r = pd.read_csv(f)
        if r[r.status.isin(["ok", "did_not_finish"])][["repeat", "fold"]].drop_duplicates().shape[0] < run.N_FOLDS * run.N_REPEATS:
            return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", type=int, default=DATASETS)
    ap.add_argument("--selectors", nargs="*", default=list(EXTRA))
    ap.add_argument("--folds", nargs="*", default=None)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--results-dir", default=str(ROOT / "results_full"))
    ap.add_argument("--budget-s", type=float, default=BUDGET_S, help="per-fold shap-select budget (D-016: 3600)")
    args = ap.parse_args()
    globals()["BUDGET_S"] = args.budget_s
    run.make_selector = make_selector
    run.selection = budgeted_selection
    for d in args.datasets:
        for label in args.selectors:
            if args.folds is None and complete(Path(args.results_dir), d, label):
                print(f"skip {d} {label} (complete)", flush=True)
                continue
            _state.update(timeouts=0, folds_tried=0, skip=False)
            sys.argv = ["run.py", "--dataset", str(d), "--selector", label, "--n-jobs", str(args.n_jobs),
                        "--results-dir", args.results_dir] + (["--folds", *args.folds] if args.folds else [])
            if label in BUDGETED:
                sys.argv += ["--budget-hours", str(BUDGET_S / 3600)]
            print(f"begin {d} {label}", flush=True)
            try:
                rc = run.main()
            except Exception as e:  # keep going; the failure is logged and the call can be rerun
                print(f"end {d} {label} exit 1 ({type(e).__name__}: {e})", flush=True)
                continue
            print(f"end {d} {label} exit {rc}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
