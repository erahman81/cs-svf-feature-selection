"""Synthetic recovery study (paper Section 5.2, concept log C-011/C-012).

Each cell is fitted once with CS-SVF; per-class selection and the global
prior- and equal-weight variants are then read off the same fit at every q in
Q_GRID, so methods are compared on recall against noise, not at one point.

Usage:  python scripts/run_synthetic.py                 (main grid, 540 cells)
        python scripts/run_synthetic.py --sign-flip     (heterogeneous-effect grid)
        python scripts/run_synthetic.py --limit 3       (quick check)
Rows are appended to results/synthetic/{main|signflip}.csv; finished cells are
skipped on a rerun, so the script can be stopped and restarted.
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
from cssvf.selectors.cs_svf import CSSVF, CSSVFConfig  # noqa: E402
from cssvf.synthetic import GRID_MIN_CLASS, grid_cells, make_class_specific  # noqa: E402
from cssvf.thresholds import Q_GRID, global_subset, per_class_subsets  # noqa: E402
from synthetic_seeds import cell_seed  # noqa: E402

KEY = ["delta", "K", "ir", "n_noise", "rep", "sign_flip"]


def scores(selected: set[int], truth, K: int) -> dict:
    signal = set(range(3 * K + 3))
    noise = set(truth.noise)
    own = [len(selected & set(truth.own_block[k])) / 3 for k in range(K)]
    return dict(
        min_class_own_recall=own[K - 1],         # class K-1 is the smallest
        mean_own_recall=float(np.mean(own)),
        signal_recall=len(selected & signal) / len(signal),
        n_noise_selected=len(selected & noise),
        n_selected=len(selected),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sign-flip", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--out", default=str(ROOT / "results" / "synthetic"))
    args = ap.parse_args()
    out = Path(args.out) / ("signflip.csv" if args.sign_flip else "main.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = set(map(tuple, pd.read_csv(out)[KEY].drop_duplicates().itertuples(index=False)))
    cells = [c for c in grid_cells(args.sign_flip)
             if (c["delta"], c["K"], c["ir"], c["n_noise"], c["rep"], c["sign_flip"]) not in done]
    if args.limit:
        cells = cells[: args.limit]
    print(f"{len(cells)} cells to run, {len(done)} already done")
    for c in cells:
        K = c["K"]
        seed = cell_seed(c["delta"], K, c["ir"], c["n_noise"], c["rep"])
        X, y, truth = make_class_specific(
            K, c["ir"], c["n_noise"], delta=c["delta"], min_class=GRID_MIN_CLASS,
            sign_flip_class=K - 1 if c["sign_flip"] else None, seed=seed)
        t0 = time.perf_counter()
        sel = CSSVF(CSSVFConfig(n_jobs=args.n_jobs)).fit(X, y, seed=seed)
        secs = time.perf_counter() - t0
        w_prior = np.bincount(y, minlength=K) / len(y)
        w_equal = np.full(K, 1.0 / K)
        rows = []
        for q in Q_GRID:
            variants = {
                "per_class_union": set().union(*map(set, per_class_subsets(sel, q).values())),
                "global_equal": set(global_subset(sel, w_equal, q)),
                "global_prior": set(global_subset(sel, w_prior, q)),
            }
            for method, S in variants.items():
                rows.append({**c, "seed": seed, "n": len(y), "p": X.shape[1], "q": q,
                             "method": method, "fit_time_s": round(secs, 1), **scores(S, truth, K)})
        pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
        r = [x for x in rows if x["q"] == 0.05]
        print(f"{c} {secs:.0f}s  " + "  ".join(
            f"{x['method']}=({x['min_class_own_recall']:.2f},{x['signal_recall']:.2f},{x['n_noise_selected']})"
            for x in r), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
