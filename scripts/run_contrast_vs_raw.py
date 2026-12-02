"""Class contrast vs raw per-class TreeSHAP on the synthetic main design (D-010, C-023;
evaluation only, no method change).

CS-SVF is refitted on every main-design cell of scripts/run_ablations.py (noise in {20, 200},
5 replicates, the same seeds) with the contrast transform replaced, inside this script only,
by the raw per-class attribution phi[i, k, j]. Everything else is the frozen default, with
signed relevance. The contrast rows for comparison are the signed rows of
results/synthetic/ablation_main.csv, which come from the same seeds.

Usage:  python scripts/run_contrast_vs_raw.py [--limit N] [--n-jobs 4]
Rows go to results/synthetic/contrast_raw_main.csv; finished cells are skipped.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import cssvf.selectors.cs_svf as cs_svf_module  # noqa: E402
from cssvf.selectors.cs_svf import CSSVF, CSSVFConfig  # noqa: E402
from cssvf.synthetic import GRID_MIN_CLASS, grid_cells, make_class_specific  # noqa: E402
from cssvf.thresholds import Q_GRID, global_subset, global_top, per_class_subsets  # noqa: E402
from synthetic_seeds import cell_seed  # noqa: E402
from run_ablations import ABLATION_NOISE, block_scores  # noqa: E402
from run_synthetic import KEY  # noqa: E402


def raw_attributions(phi: np.ndarray) -> np.ndarray:
    """Raw per-class attribution in the layout of contrast_attributions: (n, p, K)."""
    return np.transpose(phi, (0, 2, 1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--out", default=str(ROOT / "results" / "synthetic"))
    args = ap.parse_args()
    out = Path(args.out) / "contrast_raw_main.csv"
    done = set()
    if out.exists():
        done = set(map(tuple, pd.read_csv(out)[KEY].drop_duplicates().itertuples(index=False)))
    cells = [c for c in grid_cells(False) if c["n_noise"] in ABLATION_NOISE
             and tuple(c[k] for k in KEY) not in done]
    if args.limit:
        cells = cells[: args.limit]
    print(f"{len(cells)} cells to run, {len(done)} already done")
    orig_contrast = cs_svf_module.contrast_attributions
    cs_svf_module.contrast_attributions = raw_attributions   # this process only
    try:
        _run_cells(cells, out, args)
    finally:
        cs_svf_module.contrast_attributions = orig_contrast
    return 0


def _run_cells(cells, out, args):
    for c in cells:
        K = c["K"]
        seed = cell_seed(c["delta"], K, c["ir"], c["n_noise"], c["rep"])
        X, y, truth = make_class_specific(K, c["ir"], c["n_noise"], delta=c["delta"],
                                          min_class=GRID_MIN_CLASS, sign_flip_class=None, seed=seed)
        t0 = time.perf_counter()
        sel = CSSVF(CSSVFConfig(n_jobs=args.n_jobs)).fit(X, y, seed=seed)
        secs = time.perf_counter() - t0
        w_equal = np.full(K, 1.0 / K)
        rows = []
        for q in Q_GRID:
            U = set().union(*map(set, per_class_subsets(sel, q).values()))
            variants = {"per_class_union": U,
                        "global_equal": set(global_subset(sel, w_equal, q)),
                        "global_equal_matched": set(global_top(sel, w_equal, len(U)))}
            for method, S in variants.items():
                rows.append({**c, "design": "main", "seed": seed, "n": len(y), "p": X.shape[1],
                             "transform": "raw", "relevance": "signed", "q": q, "method": method,
                             "fallback_classes": int(sel.fallback_.sum()), "fit_time_s": round(secs, 1),
                             **block_scores(S, truth, K)})
        pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
        print(f"{c} {secs:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
