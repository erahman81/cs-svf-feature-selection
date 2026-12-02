"""Pre-registered synthetic ablations (concept log C-018).

Each cell is fitted once with CS-SVF (signed relevance); the absolute-relevance
scores come from the same fits. From each fit, at every q in Q_GRID:

  per_class_union      union of the per-class BH subsets
  global_equal         one BH test on the equal-weight class average
  global_equal_matched the top |per_class_union| features of the global
                       ranking (p-value, then mean relevance): matched size
  global_prior         one BH test on the prior-weighted average

each for relevance in {signed, absolute}. Grids: the main and sign-flip
designs with noise in {20, 200} (2000 is left out for run time), plus the
sign-flip design with 100 samples in the smallest class.

Usage:  python scripts/run_ablations.py --design main|signflip|signflip_mc100
Rows go to results/synthetic/ablation_{design}.csv; finished cells are skipped.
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
from cssvf.selectors.cs_svf import CSSVF, CSSVFConfig  # noqa: E402
from cssvf.synthetic import GRID_MIN_CLASS, grid_cells, make_class_specific  # noqa: E402
from cssvf.thresholds import Q_GRID, global_subset, global_top, per_class_subsets  # noqa: E402
from synthetic_seeds import cell_seed  # noqa: E402
from run_synthetic import KEY, scores  # noqa: E402

ABLATION_NOISE = (20, 200)
DESIGNS = {"main": (False, GRID_MIN_CLASS), "signflip": (True, GRID_MIN_CLASS),
           "signflip_mc100": (True, 100)}


def block_scores(S: set[int], truth, K: int) -> dict:
    """Adds shared-block recall and the mean own-block recall (expert point 4)."""
    return dict(shared_recall=len(S & set(truth.shared)) / len(truth.shared),
                **scores(S, truth, K))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", choices=sorted(DESIGNS), required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--out", default=str(ROOT / "results" / "synthetic"))
    args = ap.parse_args()
    flip, min_class = DESIGNS[args.design]
    out = Path(args.out) / f"ablation_{args.design}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = set(map(tuple, pd.read_csv(out)[KEY].drop_duplicates().itertuples(index=False)))
    cells = [c for c in grid_cells(flip) if c["n_noise"] in ABLATION_NOISE
             and tuple(c[k] for k in KEY) not in done]
    if args.limit:
        cells = cells[: args.limit]
    print(f"{len(cells)} cells to run, {len(done)} already done")
    for c in cells:
        K = c["K"]
        # Same seed rule as run_synthetic.py, so signed results can be checked against it.
        seed = cell_seed(c["delta"], K, c["ir"], c["n_noise"], c["rep"])
        X, y, truth = make_class_specific(
            K, c["ir"], c["n_noise"], delta=c["delta"], min_class=min_class,
            sign_flip_class=K - 1 if flip else None, seed=seed)
        t0 = time.perf_counter()
        sel = CSSVF(CSSVFConfig(n_jobs=args.n_jobs)).fit(X, y, seed=seed)
        secs = time.perf_counter() - t0
        w_prior = np.bincount(y, minlength=K) / len(y)
        w_equal = np.full(K, 1.0 / K)
        rows = []
        for alt, rel in ((False, "signed"), (True, "absolute")):
            for q in Q_GRID:
                U = set().union(*map(set, per_class_subsets(sel, q, alt).values()))
                variants = {
                    "per_class_union": U,
                    "global_equal": set(global_subset(sel, w_equal, q, alt)),
                    "global_equal_matched": set(global_top(sel, w_equal, len(U), alt)),
                    "global_prior": set(global_subset(sel, w_prior, q, alt)),
                }
                for method, S in variants.items():
                    rows.append({**c, "design": args.design, "min_class": min_class, "seed": seed,
                                 "n": len(y), "p": X.shape[1], "relevance": rel, "q": q,
                                 "method": method, "fit_time_s": round(secs, 1),
                                 **block_scores(S, truth, K)})
        pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
        print(f"{c} {secs:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
