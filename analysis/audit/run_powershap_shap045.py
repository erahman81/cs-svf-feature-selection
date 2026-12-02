"""Audit item 5 (Nov 6, 2026): rerun Powershap under its supported SHAP version, evaluation only.

Powershap 0.1.0.1 requires shap>=0.45.0,<0.46; the benchmark (E8) ran it under shap 0.51.0.
This wrapper runs the unchanged E8 code path (scripts/run_real_extra_baselines.py -> run.py fold
loop: same splits, cap, preprocessing, seeds, classifiers, row schema) in the separate conda env
`ps045` (shap 0.45.1, numpy 1.26.4; every other benchmark package at the same version as the
cs-svf env; see analysis/audit/lock/). Only two things differ from E8:
  - results go to results_powershap_shap045/ (E8 files in results_full/ are not touched);
  - the OpenML data are read from a private copy of openml_cache, so this numpy-1 env never
    rewrites the pickles the main env uses (the parquet source files are identical, hash-checked).

Usage (from the repo root, ps045 env):
    python analysis/audit/run_powershap_shap045.py [--datasets ...] [--folds r:f ...]
"""
import sys
from pathlib import Path

import shap

ROOT = Path(__file__).resolve().parents[2]
assert shap.__version__.startswith("0.45."), f"needs shap 0.45.x, found {shap.__version__}"
OUT = ROOT / "results_powershap_shap045"
CACHE = OUT / "_openml_cache"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import run  # noqa: E402
import run_real_extra_baselines as rx  # noqa: E402

_main = run.main


def main_with_cache():
    sys.argv += ["--cache-dir", str(CACHE)]
    return _main()


run.main = main_with_cache
if __name__ == "__main__":
    sys.argv = [sys.argv[0], "--selectors", "powershap", "--results-dir", str(OUT)] + sys.argv[1:]
    sys.exit(rx.main())
