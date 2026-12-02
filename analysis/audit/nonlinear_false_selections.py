"""False selections on the nonlinear synthetic design, with the correlated decoys kept apart (Nov 13, 2026).
EVALUATION ONLY: reads results/synthetic/nonlinear_main.csv, runs nothing.

In scripts/run_nonlinear_synthetic.py the column n_noise_selected counts the independent noise features
AND the K correlated decoys ("Decoys count as noise"), and n_decoys_selected counts the decoys alone. A
decoy is correlated (rho 0.7) with a relevant feature, so it is not independent noise. This script
separates the two:

  fdp_independent   (n_noise_selected - n_decoys_selected) / max(n_selected, 1), mean over cells
  fdp_with_decoys   n_noise_selected / max(n_selected, 1), mean over cells
  decoy_rate        n_decoys_selected / K (share of the K decoys selected), mean over cells
  min_L, min_I, min_V, min_own   recovery of the smallest class's features, by type and together
  mean_own, shared_recall        recovery of every class's own features; of the shared block

    python analysis/audit/nonlinear_false_selections.py <repo root> [<out dir, default analysis/audit>]
Writes nonlinear_false_selections.csv: one row per method, size rule and q.
"""
import os
import sys

import numpy as np
import pandas as pd

R = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(R, "analysis", "audit")
N = pd.read_csv(os.path.join(R, "results", "synthetic", "nonlinear_main.csv"))
N = N[N.status == "ok"].copy()
den = np.maximum(N.n_selected, 1)
N["fdp_independent"] = (N.n_noise_selected - N.n_decoys_selected) / den
N["fdp_with_decoys"] = N.n_noise_selected / den
N["decoy_rate"] = N.n_decoys_selected / N.K
N["size_rule"] = N.size_rule.fillna("own")
N["q"] = N.q.fillna(-1)
COLS = ["n_selected", "fdp_independent", "fdp_with_decoys", "decoy_rate", "min_L", "min_I", "min_V", "min_own",
        "mean_own", "shared_recall"]
T = N.groupby(["method", "size_rule", "q"]).agg(cells=("rep", "size"), **{c: (c, "mean") for c in COLS}).reset_index()
T.to_csv(os.path.join(OUT, "nonlinear_false_selections.csv"), index=False)
print(T.round(3).to_string())
