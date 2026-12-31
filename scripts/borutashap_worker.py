"""Runs in the separate BorutaShap environment (see borutashap_requirements.txt). One call = one selection.

    python borutashap_worker.py <in.npz> <out.json> <arm>

in.npz holds X (float32), y (0..K-1), seed, n_jobs. Arms:
  borutashap      BorutaShap 1.0.17, default options (20 trials, percentile 100, p-value 0.05, 70/30 "test" split,
                  SHAP on all rows, training rows included). The package asks for
                  approximate SHAP in the constructor only, which shap 0.44.1 ignores in shap_values(), so
                  the values are exact TreeSHAP (checked against XGBoost's own). Model: CS-SVF's own surrogate code (_fit_surrogate: depth 6,
                  up to 300 rounds, lr 0.05, hist, early stopping 30 on 10%, class-balanced weights), truncated to
                  the early-stopped tree count. The package's internal split is stratified by class, because XGBoost
                  cannot be fitted when a rare class is missing from the 70% part (Powershap was stratified too).
  borutashap_rf   the package as shipped: its default random forest, no sample weights, unstratified split.
  borutapy        BorutaPy 0.4.3 set to our Boruta's settings (agreement check).
importance_measure is passed as 'shap': the package's own default string 'Shap' raises an error.
Tentative features count as rejected. If nothing is accepted, the feature with the most hits is kept.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def surrogate_model(seed, n_jobs):
    from xgboost import XGBClassifier
    from cssvf.selectors.cs_svf import CSSVF, CSSVFConfig

    class Surrogate(XGBClassifier):
        """XGBClassifier whose fit() is CS-SVF's surrogate fit, keeping only the early-stopped trees."""

        def fit(self, X, y, sample_weight=None, verbose=False):
            y = np.asarray(y)
            helper = CSSVF(CSSVFConfig(n_jobs=n_jobs))
            helper.log_ = []
            K = len(np.unique(y))
            if K != self.expected_K_:
                raise RuntimeError("a class is missing from the package's training part")
            model, n_trees = helper._fit_surrogate(X.to_numpy(dtype=np.float32), y, K, seed)
            booster = model.get_booster()[:n_trees]
            booster.set_attr(best_iteration=None, best_score=None)
            booster.feature_names = [str(c) for c in X.columns]
            self._Booster = booster
            self.n_classes_ = K
            self.n_trees_log_.append(int(n_trees))
            return self

    m = Surrogate(objective="multi:softprob", n_jobs=n_jobs)
    m.n_trees_log_ = []
    return m


def run_borutashap(X, y, seed, n_jobs, arm):
    from BorutaShap import BorutaShap
    from cssvf.selectors.cs_svf import balanced_weights
    Xd = pd.DataFrame(X, columns=[f"x{j}" for j in range(X.shape[1])])
    K = int(y.max()) + 1
    if arm == "borutashap":
        model = surrogate_model(seed, n_jobs)
        model.expected_K_ = K
        fit_kw = dict(sample_weight=balanced_weights(y, K), stratify=y)
    else:
        model, fit_kw = None, {}
    bs = BorutaShap(model=model, importance_measure="shap", classification=True)
    bs.fit(X=Xd, y=y, n_trials=20, random_state=seed, sample=False, train_or_test="test", normalize=True,
           verbose=False, **fit_kw)
    info = dict(n_tentative=len(bs.tentative), n_rejected=len(bs.rejected), hits=[int(h) for h in bs.hits])
    if arm == "borutashap":
        info["n_trees"] = model.n_trees_log_
    return sorted(int(c[1:]) for c in bs.accepted), info


def run_borutapy(X, y, seed, n_jobs):
    from boruta import BorutaPy
    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=n_jobs, random_state=seed)
    b = BorutaPy(rf, n_estimators=200, perc=100, alpha=0.01, two_step=False, max_iter=100, random_state=seed)
    b.fit(X, y)
    # BorutaPy does not expose hit counts, so its ranking gives the fallback feature.
    return [int(j) for j in np.flatnonzero(b.support_)], dict(n_tentative=int(b.support_weak_.sum()),
                                                             hits=[-int(r) for r in b.ranking_])


def main():
    src, dst, arm = sys.argv[1:4]
    d = np.load(src)
    X, y, n_jobs = d["X"], d["y"].astype(int), int(d["n_jobs"])
    seed = int(d["seed"]) % (2**32 - 1)
    out = dict(arm=arm)
    try:
        fn = run_borutapy if arm == "borutapy" else run_borutashap
        args = (X, y, seed, n_jobs) + (() if arm == "borutapy" else (arm,))
        t0 = time.perf_counter()
        sel, info = fn(*args)
        out["selection_time_s"] = time.perf_counter() - t0
        out["fallback"] = len(sel) == 0
        out["union"] = sel if sel else [int(np.argmax(info["hits"]))]
        info.pop("hits") if X.shape[1] > 1000 else None      # keep the logs small on very wide data
        out.update(status="ok", **info)
    except MemoryError as e:
        out.update(status="error", message=f"MemoryError: {e}")
    except Exception as e:
        import traceback
        traceback.print_exc()
        out.update(status="error", message=f"{type(e).__name__}: {e}")
    tmp = dst + ".tmp"
    Path(tmp).write_text(json.dumps(out))
    os.replace(tmp, dst)


if __name__ == "__main__":
    main()
