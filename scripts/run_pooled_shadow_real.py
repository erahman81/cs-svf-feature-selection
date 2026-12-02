"""Review arm B4, real benchmark (Nov 18, 2026; evaluation only, no method change).

CS-SVF's pipeline and shadow stopping rule (q = 0.05) with the score replaced by sample-pooled mean |SHAP|:
the class contrast becomes sum_l |phi_{i,j,l}|, and classes are pooled with the training fold's class priors
instead of equal weights (see run_pooled_shadow_synthetic.py). Same splits, cap, preprocessing, seeds,
classifiers and row schema as run.py, on the CPU with 4 threads (D-015).

Results go to results_review_2026_11_18/<id>/pooled_shadow__<clf>.csv, a separate folder so that
analysis/final_v2/final_analysis_v2.py does not pick the arm up into its Holm families. Subsets are cached per
fold, so a stopped run resumes; a dataset with every fold complete is skipped.

Usage:  python scripts/run_pooled_shadow_real.py [--datasets 40682 39 ...] [--n-jobs 4]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import run  # noqa: E402
import cssvf.selectors.cs_svf as cs_svf_module  # noqa: E402
from cssvf.selectors.cs_svf import CSSVF, CSSVFConfig  # noqa: E402
from cssvf.thresholds import global_subset  # noqa: E402
from run_pooled_shadow_synthetic import pooled_abs_attributions  # noqa: E402

LABEL = "pooled_shadow"
# All 22 datasets, small to large by clean n x encoded p; GCM, fars, KDDCup99, covertype last.
DATASETS = [40682, 39, 181, 40691, 2, 35, 30, 40498, 1466, 5, 40707, 1475, 182, 40685, 6, 1515, 40670, 1476,
            1106, 40672, 1113, 1596]


class PooledShadowGlobal(CSSVF):
    name = LABEL

    def fit(self, X, y, seed):
        super().fit(X, y, seed)
        K = self.relevance_resamples_.shape[2]
        _, y_enc = np.unique(np.asarray(y), return_inverse=True)
        w_prior = np.bincount(y_enc, minlength=K) / len(y_enc)
        self.global_selected_ = global_subset(self, w_prior, self.config.fdr_q)
        return self

    def global_subset(self):
        return list(self.global_selected_)

    def class_subsets(self):
        return None


_orig_make_selector = run.make_selector
_orig_result_modes = run.result_modes


def make_selector(name, n_jobs=-1, k_override=None):
    if name == LABEL:
        return PooledShadowGlobal(CSSVFConfig(n_jobs=n_jobs))
    return _orig_make_selector(name, n_jobs=n_jobs, k_override=k_override)


def result_modes(name):
    return ["global"] if name == LABEL else _orig_result_modes(name)


def complete(results_dir: Path, d: int) -> bool:
    for c in run.CLASSIFIERS:
        f = results_dir / str(d) / f"{LABEL}__{c}.csv"
        if not f.exists():
            return False
        r = pd.read_csv(f)
        if r[r.status == "ok"][["repeat", "fold"]].drop_duplicates().shape[0] < run.N_FOLDS * run.N_REPEATS:
            return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", type=int, default=DATASETS)
    ap.add_argument("--folds", nargs="*", default=None)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--results-dir", default=str(ROOT / "results_review_2026_11_18"))
    args = ap.parse_args()
    orig = cs_svf_module.contrast_attributions
    cs_svf_module.contrast_attributions = pooled_abs_attributions   # this process only
    run.make_selector, run.result_modes = make_selector, result_modes
    try:
        for d in args.datasets:
            if args.folds is None and complete(Path(args.results_dir), d):
                print(f"skip {d} (complete)", flush=True)
                continue
            argv = ["run.py", "--dataset", str(d), "--selector", LABEL, "--n-jobs", str(args.n_jobs),
                    "--results-dir", args.results_dir]
            if args.folds:
                argv += ["--folds", *args.folds]
            sys.argv = argv
            print(f"begin {d}", flush=True)
            rc = run.main()
            print(f"end {d} exit {rc}", flush=True)
    finally:
        cs_svf_module.contrast_attributions = orig
        run.make_selector, run.result_modes = _orig_make_selector, _orig_result_modes
    return 0


if __name__ == "__main__":
    sys.exit(main())
