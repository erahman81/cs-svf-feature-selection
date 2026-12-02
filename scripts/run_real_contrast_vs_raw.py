"""Class contrast vs raw per-class TreeSHAP on the real benchmark (D-011; evaluation only).

Runs run.py's own fold loop (same splits, preprocessing, seeds, classifiers and row schema)
for one extra selector, ``cs_svf_global_raw``: the cs_svf_global subset (equal-weight global
test, q = 0.05) computed with the contrast transform replaced, in this process only, by the
raw per-class attribution. run.py, cs_svf.py and the registry are not changed.

Results go to results_full/<id>/cs_svf_global_raw__<clf>.csv and subsets/ next to the
cs_svf_global files, so the two are directly comparable. Subsets are cached per fold, so a
stopped run resumes from its finished folds; a dataset with every fold complete is skipped.

Usage:  python scripts/run_real_contrast_vs_raw.py [--datasets 39 181 ...] [--folds 0:0] [--n-jobs 4]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run  # noqa: E402
import cssvf.selectors.cs_svf as cs_svf_module  # noqa: E402
from cssvf.selectors.cs_svf import CSSVFConfig  # noqa: E402
from cssvf.selectors.registry import CSSVFGlobal  # noqa: E402

LABEL = "cs_svf_global_raw"
# Every dataset except the five where cs_svf_global keeps all features; small to large by
# clean n x encoded p, with GCM, fars, KDDCup99 and covertype last.
DATASETS = [39, 181, 40691, 2, 35, 40498, 1466, 5, 40707, 40685, 1515, 40670, 1476,
            1106, 40672, 1113, 1596]


def raw_attributions(phi: np.ndarray) -> np.ndarray:
    """Raw per-class attribution in the layout of contrast_attributions: (n, p, K)."""
    return np.transpose(phi, (0, 2, 1))


def make_selector(name, n_jobs=-1, k_override=None):
    if name == LABEL:
        sel = CSSVFGlobal(CSSVFConfig(n_jobs=n_jobs))
        sel.name = LABEL
        return sel
    return _orig_make_selector(name, n_jobs=n_jobs, k_override=k_override)


def complete(results_dir: Path, d: int) -> bool:
    for c in run.CLASSIFIERS:
        f = results_dir / str(d) / f"{LABEL}__{c}.csv"
        if not f.exists():
            return False
        r = pd.read_csv(f)
        if r[r.status == "ok"][["repeat", "fold"]].drop_duplicates().shape[0] < run.N_FOLDS * run.N_REPEATS:
            return False
    return True


_orig_make_selector = run.make_selector


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", type=int, default=DATASETS)
    ap.add_argument("--folds", nargs="*", default=None)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--results-dir", default=str(ROOT / "results_full"))
    args = ap.parse_args()
    orig_contrast = cs_svf_module.contrast_attributions
    cs_svf_module.contrast_attributions = raw_attributions   # this process only
    run.make_selector = make_selector
    try:
        _run_datasets(args)
    finally:
        cs_svf_module.contrast_attributions = orig_contrast
        run.make_selector = _orig_make_selector
    return 0


def _run_datasets(args):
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
