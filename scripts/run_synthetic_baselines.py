"""Main baselines on the synthetic main design (D-010; evaluation only, no method change).

Cells and seeds are the same as scripts/run_ablations.py --design main (noise in {20, 200},
5 replicates). For every cell each baseline is run

  own   at its own size (inner-CV f for ranking methods, its own stopping rule for Boruta)
  @q    at the size of the cs_svf_global subset (signed, equal weights) at q in Q_GRID,
        read from results/synthetic/ablation_main.csv; the ranking is computed once.

Boruta has no ranking, so it runs at its own size only.

Usage:  python scripts/run_synthetic_baselines.py [--limit N] [--n-jobs 4]
Rows go to results/synthetic/baselines_main.csv; finished cells are skipped.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from cssvf.selectors.registry import make_selector  # noqa: E402
from cssvf.synthetic import GRID_MIN_CLASS, grid_cells, make_class_specific  # noqa: E402
from cssvf.thresholds import Q_GRID  # noqa: E402
from synthetic_seeds import cell_seed  # noqa: E402
from run_ablations import ABLATION_NOISE, block_scores  # noqa: E402
from run_synthetic import KEY  # noqa: E402

BASELINES = ("shap_topk", "gain", "mrmr", "anova", "boruta")


def global_sizes() -> dict:
    """|cs_svf_global| per (cell, q), from the C-018 ablation run (same seeds)."""
    a = pd.read_csv(ROOT / "results" / "synthetic" / "ablation_main.csv")
    a = a[(a.relevance == "signed") & (a.method == "global_equal")]
    return {(*tuple(r[k] for k in KEY), r["q"]): int(r["n_selected"]) for _, r in a.iterrows()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--out", default=str(ROOT / "results" / "synthetic"))
    args = ap.parse_args()
    out = Path(args.out) / "baselines_main.csv"
    done = set()
    if out.exists():
        done = set(map(tuple, pd.read_csv(out)[KEY].drop_duplicates().itertuples(index=False)))
    sizes = global_sizes()
    cells = [c for c in grid_cells(False) if c["n_noise"] in ABLATION_NOISE
             and tuple(c[k] for k in KEY) not in done]
    if args.limit:
        cells = cells[: args.limit]
    print(f"{len(cells)} cells to run, {len(done)} already done")
    for c in cells:
        K = c["K"]
        seed = cell_seed(c["delta"], K, c["ir"], c["n_noise"], c["rep"])
        X, y, truth = make_class_specific(K, c["ir"], c["n_noise"], delta=c["delta"],
                                          min_class=GRID_MIN_CLASS, sign_flip_class=None, seed=seed)
        key = tuple(c[k] for k in KEY)
        rows = []
        for name in BASELINES:
            t0 = time.perf_counter()
            sel = make_selector(name, n_jobs=args.n_jobs).fit(X, y, seed=seed)
            secs = time.perf_counter() - t0
            variants = {"own": set(sel.global_subset())}
            if hasattr(sel, "subset_for_k"):
                for q in Q_GRID:
                    variants[f"@{q:g}"] = set(sel.subset_for_k(sizes[(*key, q)]))
            for size_rule, S in variants.items():
                rows.append({**c, "design": "main", "seed": seed, "n": len(y), "p": X.shape[1],
                             "selector": name, "size_rule": size_rule, "fit_time_s": round(secs, 1),
                             **block_scores(S, truth, K)})
        pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
        print(f"{c} done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
