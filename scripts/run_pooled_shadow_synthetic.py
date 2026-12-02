"""Review arm B4, synthetic main design (Nov 18, 2026; evaluation only, no method change).

Question (pre-submission review, Nov 18): how much of CS-SVF's behaviour comes from its shadow stopping
rule alone? This arm keeps CS-SVF's whole pipeline (shadows, cross-fitted class-balanced XGBoost surrogate,
TreeSHAP on held-out halves, B = 10, r, binomial score, BH at q) and replaces only the score: the class
contrast pooled with equal class weights becomes the standard sample-pooled mean |SHAP|,
    I_j = sum_k pi_k R_{j,k},   R_{j,k} = mean over class-k explanation samples of sum_l |phi_{i,j,l}|,
with pi_k the class priors of the data (so I_j is the sample average of sum_l |phi_{i,j,l}| in expectation;
the explanation set is class-capped, so the prior weights restore sample pooling). The same fit also gives
the equal-weight version (secondary). Matched size: the pooled ranking cut at CS-SVF's own subset size from
the CPU default run of the same cell (results/synthetic/d013_ablations_synthetic_cpu.csv, default_cpu).

Pairing: same cells and seeds as the D-013 synthetic-cpu part; runs on the CPU (D-015), so the reference is
default_cpu, not the GPU run. The contrast transform is replaced in this process only.

Usage:  python scripts/run_pooled_shadow_synthetic.py [--limit N] [--n-jobs 4]
Rows go to results_review_2026_11_18/synthetic/pooled_shadow_main.csv; finished cells are skipped.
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
from cssvf.thresholds import Q_GRID, global_subset, global_top  # noqa: E402
from synthetic_seeds import cell_seed  # noqa: E402
from run_ablations import ABLATION_NOISE, block_scores  # noqa: E402
from run_synthetic import KEY  # noqa: E402

CK = ["delta", "K", "ir", "n_noise", "rep"]


def pooled_abs_attributions(phi: np.ndarray) -> np.ndarray:
    """phi (n, K, p) -> (n, p, K) holding sum_l |phi[i, l, j]| in every class slot."""
    s = np.abs(phi).sum(axis=1)                      # (n, p)
    return np.repeat(s[:, :, None], phi.shape[1], axis=2)


def reference_sizes(path: Path) -> dict:
    """CS-SVF's global subset size per cell and q from the CPU default run."""
    A = pd.read_csv(path)
    A = A[(A.variant == "default_cpu") & (A.method == "global") & A.q.notna()]
    return {(tuple(r[k] for k in CK), round(float(r["q"]), 4)): int(r["n_selected"]) for _, r in A.iterrows()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "results_review_2026_11_18" / "synthetic"))
    args = ap.parse_args()
    out = Path(args.out) / "pooled_shadow_main.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    ref = reference_sizes(ROOT / "results" / "synthetic" / "d013_ablations_synthetic_cpu.csv")
    done = set()
    if out.exists():
        done = set(map(tuple, pd.read_csv(out)[KEY].drop_duplicates().itertuples(index=False)))
    cells = [c for c in grid_cells(False) if c["n_noise"] in ABLATION_NOISE and tuple(c[k] for k in KEY) not in done]
    if args.limit:
        cells = cells[: args.limit]
    print(f"{len(cells)} cells to run, {len(done)} already done", flush=True)
    orig = cs_svf_module.contrast_attributions
    cs_svf_module.contrast_attributions = pooled_abs_attributions   # this process only
    try:
        for c in cells:
            K = c["K"]
            seed = cell_seed(c["delta"], K, c["ir"], c["n_noise"], c["rep"])
            X, y, truth = make_class_specific(K, c["ir"], c["n_noise"], delta=c["delta"],
                                              min_class=GRID_MIN_CLASS, sign_flip_class=None, seed=seed)
            t0 = time.perf_counter()
            sel = CSSVF(CSSVFConfig(n_jobs=args.n_jobs)).fit(X, y, seed=seed)
            secs = time.perf_counter() - t0
            w_prior = np.bincount(y, minlength=K) / len(y)
            w_equal = np.full(K, 1.0 / K)
            rows = []
            base = {**c, "design": "main", "seed": seed, "device": "cpu", "fit_time_s": round(secs, 1)}
            for q in Q_GRID:
                variants = {"pooled_prior": set(global_subset(sel, w_prior, q)),
                            "pooled_equal": set(global_subset(sel, w_equal, q))}
                k_ref = ref.get((tuple(c[k] for k in CK), round(q, 4)))
                if k_ref is not None:
                    variants["pooled_prior_matched"] = set(global_top(sel, w_prior, k_ref))
                for method, S in variants.items():
                    rows.append({**base, "method": method, "q": q, "k_reference": k_ref, **block_scores(S, truth, K)})
            pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
            print(f"{c} {secs:.0f}s", flush=True)
    finally:
        cs_svf_module.contrast_attributions = orig
    return 0


if __name__ == "__main__":
    sys.exit(main())
