"""Fallback bound on synthetic FDP, and per-dataset retained fraction (median over folds)."""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 230, "display.max_rows", 300)
root = Path(sys.argv[1])
A = pd.concat([pd.read_csv(root / "results/synthetic" / f"ablation_{x}.csv") for x in ("main", "signflip", "signflip_mc100")])
A = A[(A.relevance == "signed") & A.method.isin(["global_equal", "per_class_union"])].copy()
A["fdp"] = np.where(A.n_selected > 0, A.n_noise_selected / A.n_selected.clip(lower=1), 0.0)
# The CSV stores counts only, not fallback flags. Global: a fallback means exactly 1 feature selected.
# Per class: up to K fallback features; worst case for the bound = all K are fallbacks and all are noise.
A["fdp_lb"] = np.where(A.method == "per_class_union",
                       np.maximum(A.n_noise_selected - A.K, 0) / np.maximum(A.n_selected - A.K, 1),
                       np.where(A.n_selected <= 1, 0.0, A.fdp))
print("share of cells where global selects <=1 feature (upper bound on global fallback rate):")
print(A[A.method == "global_equal"].assign(one=lambda x: x.n_selected <= 1).groupby(["design", "q"]).one.mean().unstack().round(4).to_string())
print("\nFDP per fixed configuration (delta, K, IR, noise): mean over 5 reps, then summarised over configurations")
c = A.groupby(["design", "method", "q", "n_noise", "delta", "K", "ir"]).agg(
    fdp=("fdp", "mean"), sd=("fdp", "std"), lb=("fdp_lb", "mean")).reset_index()
c["sig_above_q"] = (c.fdp - 2 * c.sd / np.sqrt(5)) > c.q
c["lb_above_q"] = c.lb > c.q
s = c.groupby(["design", "method", "q", "n_noise"]).agg(
    configs=("fdp", "size"), mean_fdp=("fdp", "mean"), median_rep_sd=("sd", "median"),
    mean_fdp_without_fallback_lb=("lb", "mean"), cfg_above_q_2se=("sig_above_q", "sum"),
    cfg_lb_above_q=("lb_above_q", "sum")).round(4)
print(s.to_string())

print("\nresults_full, cs_svf_global: median over folds of k/p, per dataset")
cols = ["dataset_id", "repeat", "fold", "selector", "classifier", "n_selected_union", "p", "status"]
d = pd.concat([pd.read_csv(f, usecols=cols) for f in glob.glob(str(root / "results_full/*/cs_svf_global__xgb.csv"))])
d = d[d.status == "ok"]
cnt = d.groupby("dataset_id").size()
d = d[d.dataset_id.isin(cnt[cnt >= 10].index)]
d["frac"] = d.n_selected_union / d.p
names = dict(pd.read_csv(root / "data_meta/dataset_table.csv")[["openml_id", "name"]].values)
f = d.groupby("dataset_id").agg(median_frac=("frac", "median"), median_k=("n_selected_union", "median"), p=("p", "first"))
f.index = f.index.map(names)
print(f.sort_values("median_frac").round(3).to_string())
print(f"datasets {len(f)}; median {f.median_frac.median():.3f}; IQR {f.median_frac.quantile(.25):.3f}-{f.median_frac.quantile(.75):.3f}")
